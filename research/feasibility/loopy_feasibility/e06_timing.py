"""E06 · one clock for voice and body: a playback-clock model and two accent schedulers.

PlaybackClock predicts when a sample of an utterance becomes audible on the
host monotonic clock. It mirrors reachy_media.BufferedPlayback.push: a new cue
(nothing queued, or the queue ran dry) or >= 200 ms of admitted silence
re-anchors at now + the playback reserve (the app's --playback-reserve-ms default,
800 ms since 2026-09-27; 1600 before), otherwise a buffer follows the previous
one; lead + buffer may not exceed the 2.5 s admitted cap inside 3 s SDK queues.
Media running time is assumed to advance with host time until progress
samples (AudioBridge.stats()['playback_current_lead_ms']) refit that mapping;
a slewing WSL monotonic clock (see install_steady_clock) is the case this
correction exists for. These three settings are fixed here and not exposed.

Arm A starts the gesture when the model chunk containing the accent arrives.
Arm B schedules gesture onset = predicted audible accent − the primitive's
physical lead (curve peak from reachy_expression.GESTURES + actuation), and
commits only motion whose onset lies within the horizon H. On interruption or
generation revocation it cancels pending accents, drops committed ones that
have not started and leaves started ones to brake through the existing writer;
it never commits for a revoked generation. It has no handle on audio, so it
cannot hold speech to buy time: a gesture that cannot reach its anchor is
shortened (nod -> beat_nod) or omitted.

Steps: replay (deterministic simulator + horizon sweep), accents (attended
analysis of annotated acoustic vs physical accents), shadow (B's plan from a
logged event stream, no effects), stop-tail (E04's analysis), record.
Simulated truth reuses the same push rules; it tests the schedulers against
known jitter, delays, queues, drift and cancellations, not the model's fidelity
to GStreamer (that needs the attended run).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import statistics
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from . import audio_analysis, capture, e04_turns, events, manifest, paths

LEAD_MS = float(manifest.app_audio_defaults()["playback_reserve_ms"])  # loopy_app --playback-reserve-ms default
CAP_MS = 2500.0            # reachy_media.MAX_SCHEDULED_AHEAD_MS
QUEUE_MS = 3000.0          # reachy_media.PLAYBACK_QUEUE_NS
REFILL_SILENCE_MS = 200.0  # BufferedPlayback: silence that re-anchors a depleted reserve
REFILL_SLACK_MS = 20.0
RATE = 24000
WRITER_MS = 20.0           # Motion.run: 50 Hz, the only motor writer
PROGRESS_MS = 100.0        # assumed stats() polling period for playback_current_lead_ms
SCHEDULER_MS = 100.0       # B's periodic wake-up (it also wakes on enqueue/proposal)
ACTUATION_MS = 60.0        # assumed command-to-motion latency; e00 calibrate measures command_to_motion_ms
OUTPUT_LATENCY_MS = 120.0  # assumed PTS-to-acoustic latency; e00 calibrate measures heard-minus-predicted
FLUSH_TAIL_MS = 150.0      # assumed audio still heard after an interrupt; E04 stop-tail measures it
BRAKE_DEG_S2 = 60.0        # reachy_motion.Motion.BRAKE for head angles
HORIZONS = (100.0, 250.0, 500.0)
PRIMITIVES = {"nod": 1.3, "beat_nod": 0.35}  # seconds: the tool nod and the short beat nod
CHAIN = ("nod", "beat_nod")
GATES = {"accent_abs_error_p95_ms": "<= 150", "anchor_match_rate": ">= 0.90",
         "added_median_audible_onset_delay_ms": "<= 50 (B vs A)", "stale_pending_accents": "0",
         "cancelled_generation_accents": "0", "restarted_old_gestures": "0",
         "true_interrupt_tail_p95_ms": "<= 300 (attended; missed stops reported separately)",
         "timestamp_uncertainty_ms": "<= 50 else BLOCKED"}


# -- primitives from the app's own gesture curves -------------------------------------------------------

_SHAPES: dict[str, tuple[float, list[float]]] = {}


def _shape(name: str) -> tuple[float, list[float]]:
    """(peak time ms, pitch samples every ms) for a primitive, from reachy_expression.GESTURES."""
    if name not in _SHAPES:
        paths.repo_imports()
        expr = importlib.import_module("loopy.motion.expression")
        gesture, duration_ms = expr.GESTURES[name], PRIMITIVES[name] * 1000
        n = int(duration_ms)
        pitch = [expr.gesture_offsets(gesture, i / n, gesture.max_amp).pitch for i in range(n + 1)]
        peak = max(range(n + 1), key=lambda i: abs(pitch[i]))
        _SHAPES[name] = (float(peak), pitch)
    return _SHAPES[name]


def peak_ms(name: str) -> float:
    return _shape(name)[0]


def brake_ms(name: str, elapsed_ms: float) -> float:
    """Estimated time to rest when braking at BRAKE_DEG_S2 from this point of the curve (model, not measured)."""
    _, pitch = _shape(name)
    i = int(min(max(elapsed_ms, 1), len(pitch) - 2))
    velocity = abs(pitch[i + 1] - pitch[i - 1]) / 2 * 1000  # deg/s
    return velocity / BRAKE_DEG_S2 * 1000


# -- playback clock ------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Segment:
    utterance: str
    generation: int
    start_sample: int
    samples: int
    pts_ms: float  # media running time


class PlaybackClock:
    """When is a given sample of an utterance audible? Host monotonic ms, from enqueue events and progress."""

    def __init__(self, *, output_latency_ms: float = OUTPUT_LATENCY_MS, flush_tail_ms: float = 0.0,
                 media_rate: float = 1.0, window: int = 12):
        if not 0 < LEAD_MS < CAP_MS < QUEUE_MS:
            raise ValueError("reserve must fit inside the admitted cap, inside the SDK queues")
        self.output_latency_ms, self.flush_tail_ms = output_latency_ms, flush_tail_ms
        self.a, self.b = 0.0, media_rate  # media_ms = a + b * host_ms
        self.next_pts: float | None = None
        self.silence_ms = 0.0
        self.segments: list[Segment] = []
        self.cut: dict[int, float] = {}
        self.observations: deque[tuple[float, float]] = deque(maxlen=window)
        self.backlog_flags = 0

    def media(self, host_ms: float) -> float:
        return self.a + self.b * host_ms

    def host(self, media_ms: float) -> float:
        return (media_ms - self.a) / self.b

    def _pts(self, now: float, dur: float, silence: float) -> float:
        pts = self.next_pts
        if pts is None or pts < now:
            return now + LEAD_MS
        if silence >= REFILL_SILENCE_MS and pts < now + LEAD_MS - REFILL_SLACK_MS:
            return now + LEAD_MS
        return pts

    def admission_ms(self, host_ms: float, samples: int, *, silent: bool = False) -> float:
        """Earliest host time >= host_ms at which this push fits under the cap (push_when_ready's wait)."""
        now, dur = self.media(host_ms), samples * 1000 / RATE
        pts = self._pts(now, dur, self.silence_ms + dur if silent else 0.0)
        excess = pts - now + dur - CAP_MS
        return host_ms if excess <= 0 else self.host(now + excess)

    def enqueue(self, host_ms: float, samples: int, *, utterance: str, generation: int, start_sample: int,
                silent: bool = False, lead_ms: float | None = None) -> float:
        """One admitted push (an sdk_enqueue event). Returns the predicted audible time of its first sample."""
        now, dur = self.media(host_ms), samples * 1000 / RATE
        silence = self.silence_ms + dur if silent else 0.0
        pts = self._pts(now, dur, silence) if lead_ms is None else now + lead_ms  # a logged lead beats the model
        if pts - now + dur > CAP_MS + 1e-6:
            self.backlog_flags += 1  # the real push would have waited; this event is not an admission time
        self.segments.append(Segment(utterance, generation, start_sample, samples, pts))
        self.next_pts, self.silence_ms = pts + dur, silence
        return self.host(pts) + self.output_latency_ms

    def progress(self, host_ms: float, current_lead_ms: float) -> None:
        """A playback_current_lead_ms sample: the queued end plays current_lead from now. Refit media vs host."""
        if self.next_pts is None or current_lead_ms <= 0:
            return  # an empty queue says nothing about the clock
        self.observations.append((host_ms, self.next_pts - current_lead_ms))
        hs = [h for h, _ in self.observations]
        ms = [m for _, m in self.observations]
        if len(hs) >= 3 and hs[-1] - hs[0] >= 300:
            h0, m0 = statistics.fmean(hs), statistics.fmean(ms)
            var = sum((h - h0) ** 2 for h in hs)
            self.b = min(1.25, max(0.8, sum((h - h0) * (m - m0) for h, m in zip(hs, ms, strict=True)) / var))
        self.a = statistics.fmean(m - self.b * h for h, m in self.observations)

    def revoke(self, generation: int, host_ms: float) -> None:
        """request_interrupt(): the queue is flushed and the next push is a new cue."""
        self.cut[generation] = host_ms
        self.next_pts, self.silence_ms = None, 0.0

    def audible_ms(self, utterance: str, generation: int, sample: int) -> float | None:
        """Host ms at which ``sample`` is heard; None if not enqueued yet or flushed by a revocation."""
        for seg in reversed(self.segments):
            if (seg.utterance == utterance and seg.generation == generation
                    and seg.start_sample <= sample < seg.start_sample + seg.samples):
                t = self.host(seg.pts_ms + (sample - seg.start_sample) * 1000 / RATE) + self.output_latency_ms
                cut = self.cut.get(generation)
                return None if cut is not None and t >= cut + self.flush_tail_ms else t
        return None

    def queued_end_ms(self) -> float | None:
        return None if self.next_pts is None else self.host(self.next_pts)


# -- schedulers ----------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Accent:
    accent_id: str
    utterance: str
    generation: int
    sample: int
    primitive: str = "nod"


@dataclass(frozen=True, slots=True)
class Commit:
    accent_id: str
    generation: int
    primitive: str
    start_ms: float
    committed_ms: float
    predicted_audible_ms: float | None
    shortened: bool = False


def lead_ms(primitive: str, actuation_ms: float = ACTUATION_MS) -> float:
    return peak_ms(primitive) + actuation_ms


class AccentScheduler:
    """Arm B: commit gestures against predicted audible anchors, within horizon H; never touches audio."""

    audio_hold_ms = 0.0  # B must not add an audio hold; the replay measures audio per arm to prove it

    def __init__(self, clock: PlaybackClock, *, horizon_ms: float, actuation_ms: float = ACTUATION_MS,
                 late_tolerance_ms: float = 40.0):
        self.clock, self.horizon_ms, self.actuation_ms = clock, horizon_ms, actuation_ms
        self.late_tolerance_ms = late_tolerance_ms
        self.pending: dict[str, Accent] = {}
        self.commits: list[Commit] = []
        self.dropped: list[Commit] = []
        self.omitted: list[dict] = []
        self.cancelled: list[dict] = []
        self.revoked: dict[int, float] = {}
        self.audit: list[dict] = []

    def propose(self, accent: Accent, now_ms: float) -> None:
        if accent.generation in self.revoked:
            self.cancelled.append({"accent_id": accent.accent_id, "at_ms": now_ms, "reason": "revoked generation"})
            return
        self.pending[accent.accent_id] = accent

    def revoke(self, generation: int, now_ms: float) -> dict:
        self.revoked[generation] = now_ms
        cancelled = [a for a in self.pending.values() if a.generation == generation]
        for a in cancelled:
            del self.pending[a.accent_id]
            self.cancelled.append({"accent_id": a.accent_id, "at_ms": now_ms, "reason": "pending at revocation"})
        waiting = [c for c in self.commits if c.generation == generation and c.start_ms > now_ms]
        self.commits = [c for c in self.commits if c not in waiting]
        self.dropped += waiting
        row = {"generation": generation, "at_ms": now_ms, "cancelled_pending": len(cancelled),
               "dropped_committed": len(waiting),
               "stale_pending_after": sum(a.generation == generation for a in self.pending.values()),
               "stale_committed_after": sum(c.generation == generation and c.start_ms > now_ms for c in self.commits)}
        self.audit.append(row)
        return row

    def tick(self, now_ms: float) -> list[Commit]:
        made = []
        for a in list(self.pending.values()):
            audible = self.clock.audible_ms(a.utterance, a.generation, a.sample)
            if audible is None:
                continue  # anchor not admitted yet: nothing grounded to schedule against
            chain = CHAIN[CHAIN.index(a.primitive):] if a.primitive in CHAIN else (a.primitive,)
            choice = next(((name, audible - lead_ms(name, self.actuation_ms)) for name in chain
                           if audible - lead_ms(name, self.actuation_ms) >= now_ms - self.late_tolerance_ms), None)
            if choice is None:
                del self.pending[a.accent_id]
                self.omitted.append({"accent_id": a.accent_id, "at_ms": now_ms, "predicted_audible_ms": audible,
                                     "reason": "no primitive reaches its anchor in the admitted time"})
                continue
            name, onset = choice
            if onset <= now_ms + self.horizon_ms:
                del self.pending[a.accent_id]
                made.append(Commit(a.accent_id, a.generation, name, max(onset, now_ms), now_ms, audible,
                                   shortened=name != a.primitive))
        self.commits += made
        return made


# -- deterministic scenarios ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Chunk:
    arrival_ms: float
    utterance: str
    generation: int
    start_sample: int
    samples: int


@dataclass(frozen=True, slots=True)
class Scenario:
    id: str
    kind: str                 # accent | interruption | revision
    family: str
    chunks: tuple[Chunk, ...]
    accents: tuple[tuple[Accent, float], ...]  # (accent, proposal host ms or -1 = at its chunk's receipt)
    words: tuple[tuple[float, float], ...]     # per accent: word window (ms) relative to the acoustic accent
    revokes: tuple[tuple[float, int], ...] = ()
    media_rate: float = 1.0
    true_output_latency_ms: float = OUTPUT_LATENCY_MS
    true_actuation_ms: float = ACTUATION_MS
    wake_jitter_ms: float = 20.0
    stalls: tuple[tuple[float, float], ...] = ()


def _anchor_chunk(sc: Scenario, a: Accent) -> Chunk | None:
    return next((c for c in sc.chunks if c.utterance == a.utterance and c.generation == a.generation
                 and c.start_sample <= a.sample < c.start_sample + c.samples), None)


def _utterance(rng, utt: str, gen: int, t0: float, *, speed: float, jitter: float,
               duration_ms: float | None = None) -> list[Chunk]:
    total = int((duration_ms or rng.uniform(1500, 3500)) * RATE / 1000)
    chunks, start, cum_ms, last = [], 0, 0.0, t0
    while start < total:
        n = min(total - start, int(rng.choice((40, 80, 120, 160, 200)) * RATE / 1000))
        last = max(last, t0 + cum_ms / speed + abs(rng.gauss(0, jitter)))
        chunks.append(Chunk(round(last, 3), utt, gen, start, n))
        start += n
        cum_ms += n * 1000 / RATE
    return chunks


def _accent(rng, utt: str, gen: int, chunks: list[Chunk], aid: str) -> tuple[Accent, tuple[float, float], int]:
    total = chunks[-1].start_sample + chunks[-1].samples
    sample = int(total * rng.uniform(0.3, 0.8))
    k = next(i for i, c in enumerate(chunks) if c.start_sample <= sample < c.start_sample + c.samples)
    word = rng.uniform(250, 450)
    stress = rng.uniform(0.3, 0.5)
    return Accent(aid, utt, gen, sample), (round(-stress * word, 1), round((1 - stress) * word, 1)), k


FAMILIES = ("normal",) * 5 + ("jitter",) * 4 + ("delayed_chunk",) * 3 + ("long_queue",) * 3 \
    + ("late_proposal",) * 3 + ("clock_slew",) * 2
CANCEL_POINTS = ("before_anchor_admitted", "after_admission", "during_gesture", "after_accent", "during_capacity_wait")


def _base(rng, sid: str, family: str, gen: int = 1) -> dict:
    speed, jitter = rng.uniform(1.5, 3.0), 10.0
    rate, pre = 1.0, []
    if family == "jitter":
        speed, jitter = rng.uniform(1.1, 1.6), 60.0
    if family == "clock_slew":
        rate = rng.uniform(1.04, 1.08)
    if family in ("long_queue", "during_capacity_wait"):
        pre = _utterance(rng, f"{sid}-prev", gen, 0.0, speed=8.0, jitter=2.0, duration_ms=1800)
    t0 = 100.0 if pre else 50.0
    chunks = _utterance(rng, f"{sid}-u", gen, t0, speed=4.0 if pre else speed, jitter=jitter)
    accent, word, k = _accent(rng, f"{sid}-u", gen, chunks, f"{sid}-a")
    if family == "delayed_chunk":  # one late packet holds back everything after it (in-order transport)
        at, delay = max(1, k - rng.randint(0, 2)), rng.uniform(1800, 2600)
        chunks = [replace(c, arrival_ms=round(c.arrival_ms + delay, 3)) if i >= at else c for i, c in enumerate(chunks)]
    return {"chunks": pre + chunks, "accent": accent, "word": word, "k": k, "media_rate": rate,
            "true_output_latency_ms": OUTPUT_LATENCY_MS + rng.uniform(-10, 10),
            "true_actuation_ms": ACTUATION_MS + rng.uniform(-10, 20), "jitter": jitter}


def scenarios(seed: int = 20260927) -> list[Scenario]:
    """20 accent utterances + 10 interruptions + 10 revisions, reproducible from the seed."""
    rng = random.Random(seed)
    out: list[Scenario] = []
    for i, family in enumerate(FAMILIES, 1):
        b = _base(rng, f"U{i:02d}", family)
        proposal = -1.0
        if family == "late_proposal":
            truth = _truth(b["chunks"], (), b["media_rate"], b["true_output_latency_ms"])
            proposal = truth.audible_ms(b["accent"].utterance, 1, b["accent"].sample) - rng.uniform(150, 900)
        stalls = ()
        if family == "jitter":
            truth = _truth(b["chunks"], (), b["media_rate"], b["true_output_latency_ms"])
            at = truth.audible_ms(b["accent"].utterance, 1, b["accent"].sample) - lead_ms("nod") - rng.uniform(0, 300)
            stalls = ((round(at, 1), round(rng.uniform(100, 250), 1)),)
        out.append(Scenario(f"U{i:02d}", "accent", family, tuple(b["chunks"]), ((b["accent"], proposal),),
                            (b["word"],), media_rate=b["media_rate"], true_output_latency_ms=b["true_output_latency_ms"],
                            true_actuation_ms=b["true_actuation_ms"], wake_jitter_ms=b["jitter"] / 2, stalls=stalls))
    for kind in ("interruption", "revision"):
        for j in range(10):
            point = CANCEL_POINTS[j % len(CANCEL_POINTS)]
            sid = f"{'I' if kind == 'interruption' else 'R'}{j + 1:02d}"
            b = _base(rng, sid, "during_capacity_wait" if point == "during_capacity_wait" else "normal")
            a = b["accent"]
            truth = _truth(b["chunks"], (), b["media_rate"], b["true_output_latency_ms"])
            audible = truth.audible_ms(a.utterance, 1, a.sample)
            accent_chunk = [c for c in b["chunks"] if c.utterance == a.utterance][b["k"]]
            start = audible - lead_ms("nod")
            revoke_at = {"before_anchor_admitted": accent_chunk.arrival_ms - 30,
                         "after_admission": max(accent_chunk.arrival_ms + 20, start - 150),
                         "during_gesture": start + peak_ms("nod") / 2,
                         "after_accent": audible + 250,
                         "during_capacity_wait": accent_chunk.arrival_ms + 20}[point]
            chunks = [c for c in b["chunks"] if c.arrival_ms < revoke_at]
            accents, words = [(a, -1.0)], [b["word"]]
            if kind == "revision":
                new = _utterance(rng, f"{sid}-v", 2, revoke_at + rng.uniform(250, 600), speed=rng.uniform(1.5, 3.0),
                                 jitter=10.0)
                a2, w2, _ = _accent(rng, f"{sid}-v", 2, new, f"{sid}-b")
                chunks += new
                accents.append((a2, -1.0))
                words.append(w2)
            out.append(Scenario(sid, kind, point, tuple(chunks), tuple(accents), tuple(words),
                                revokes=((round(revoke_at, 1), 1),), media_rate=b["media_rate"],
                                true_output_latency_ms=b["true_output_latency_ms"],
                                true_actuation_ms=b["true_actuation_ms"]))
    return out


# -- simulation ----------------------------------------------------------------------------------------

@dataclass(slots=True)
class Truth:
    clock: PlaybackClock
    stream: list[tuple[float, int, str, dict]] = field(default_factory=list)  # (t, order, kind, payload)

    def audible_ms(self, utterance: str, generation: int, sample: int) -> float | None:
        return self.clock.audible_ms(utterance, generation, sample)


def _truth(chunks, revokes, media_rate: float, output_latency_ms: float, *, hold_ms: float = 0.0) -> Truth:
    """What actually plays: the push rules on the true media clock, capacity waits and interrupt flushes.

    ``hold_ms`` delays each utterance's first push (an audio hold); arms are simulated with their own
    hold so the onset-delay gate measures rather than assumes.
    """
    spk = PlaybackClock(output_latency_ms=output_latency_ms, flush_tail_ms=FLUSH_TAIL_MS, media_rate=media_rate)
    truth = Truth(spk)
    history: list[tuple[float, float | None]] = []
    pending_revokes = sorted(revokes)
    free, seen = 0.0, set()
    for ch in sorted(chunks, key=lambda c: (c.arrival_ms, c.start_sample)):
        h = max(ch.arrival_ms, free)
        if ch.utterance not in seen:
            seen.add(ch.utterance)
            h += hold_ms
        while pending_revokes and pending_revokes[0][0] <= h:
            t, gen = pending_revokes.pop(0)
            spk.revoke(gen, t)
            history.append((t, None))
            truth.stream.append((t, 3, "revoke", {"generation": gen}))
        if ch.generation in spk.cut:
            continue  # the app drops audio of a revoked generation
        admit = spk.admission_ms(h, ch.samples)
        if pending_revokes and pending_revokes[0][0] <= admit and pending_revokes[0][1] == ch.generation:
            continue  # revoked while waiting for capacity (push_when_ready's valid() check)
        spk.enqueue(admit, ch.samples, utterance=ch.utterance, generation=ch.generation, start_sample=ch.start_sample)
        history.append((admit, spk.next_pts))
        truth.stream.append((admit, 1, "enqueue", {"utterance": ch.utterance, "generation": ch.generation,
                                                   "start_sample": ch.start_sample, "samples": ch.samples}))
        free = admit
    for t, gen in pending_revokes:
        spk.revoke(gen, t)
        history.append((t, None))
        truth.stream.append((t, 3, "revoke", {"generation": gen}))
    history.sort(key=lambda x: x[0])
    end = max(t for t, _ in history) + CAP_MS + 1000 if history else 0.0
    k, next_pts, t = 0, None, PROGRESS_MS
    while t <= end:
        while k < len(history) and history[k][0] <= t:
            next_pts = history[k][1]
            k += 1
        if next_pts is not None:
            lead = next_pts - media_rate * t
            if lead > 0:
                truth.stream.append((t, 2, "progress", {"current_lead_ms": round(lead, 1)}))
        t += PROGRESS_MS
    truth.stream.sort(key=lambda e: (e[0], e[1]))
    return truth


def _wakes(sc: Scenario, end_ms: float, seed: int) -> list[float]:
    """B's periodic wake-ups (every SCHEDULER_MS plus jitter)."""
    rng = random.Random(f"{seed}:{sc.id}")
    out, t = [], 0.0
    while t <= end_ms:
        out.append(round(t + rng.uniform(0, sc.wake_jitter_ms), 3))
        t += SCHEDULER_MS
    return out


def run_b(sc: Scenario, stream, *, horizon_ms: float, seed: int, scheduler_cls=AccentScheduler,
          use_progress: bool = True) -> AccentScheduler:
    """Replay the host-visible stream through B: clock + scheduler, waking on events and periodically."""
    clock = PlaybackClock(output_latency_ms=OUTPUT_LATENCY_MS)
    sched = scheduler_cls(clock, horizon_ms=horizon_ms)
    items = list(stream)
    for a, proposal in sc.accents:  # a proposal arrives with its chunk unless the scenario makes it late
        chunk = _anchor_chunk(sc, a)
        if chunk is not None:
            items.append((proposal if proposal >= 0 else chunk.arrival_ms, 2.5, "proposal", {"accent": a}))
    end = max((e[0] for e in items), default=0.0) + CAP_MS + 1500
    items += [(w, 4, "wake", {}) for w in _wakes(sc, end, seed)]
    items.sort(key=lambda e: (e[0], e[1]))
    for t, _, kind, payload in items:
        # Logged data keeps its own timestamp; B only acts once its task runs again after a stall.
        now = next((at + dur for at, dur in sc.stalls if at <= t < at + dur), t)
        if kind == "enqueue":
            clock.enqueue(t, payload["samples"], utterance=payload["utterance"], generation=payload["generation"],
                          start_sample=payload["start_sample"])
        elif kind == "progress":
            if use_progress:
                clock.progress(t, payload["current_lead_ms"])
        elif kind == "revoke":  # the supervisor revokes at once; the writer drops unstarted gestures
            clock.revoke(payload["generation"], t)
            sched.revoke(payload["generation"], t)
            continue
        elif kind == "proposal":
            sched.propose(payload["accent"], now)
        sched.tick(now)
    return sched


def run_a(sc: Scenario) -> list[Commit]:
    """Arm A: start when the chunk containing the accent arrives (or the proposal, if later)."""
    out, revoked = [], dict((g, t) for t, g in sc.revokes)
    for a, proposal in sc.accents:
        chunk = _anchor_chunk(sc, a)
        if chunk is None:
            continue
        trigger = max(chunk.arrival_ms, proposal)
        if a.generation in revoked and trigger >= revoked[a.generation]:
            continue
        out.append(Commit(a.accent_id, a.generation, a.primitive, trigger, trigger, None))
    return out


def _outcome(sc: Scenario, truth: Truth, commit: Commit | None, accent: Accent, word, *, omitted=False) -> dict:
    revoked_at = dict((g, t) for t, g in sc.revokes).get(accent.generation, math.inf)
    acoustic = truth.audible_ms(accent.utterance, accent.generation, accent.sample)
    row = {"scenario": sc.id, "kind": sc.kind, "family": sc.family, "accent_id": accent.accent_id,
           "generation": accent.generation, "acoustic_ms": None if acoustic is None else round(acoustic, 1),
           "revoked_at_ms": None if math.isinf(revoked_at) else revoked_at}
    if commit is None:
        return {**row, "status": "omitted" if omitted else "cancelled", "primitive": None, "error_ms": None,
                "anchor_match": False, "shortened": False}
    start = math.ceil(commit.start_ms / WRITER_MS - 1e-9) * WRITER_MS  # the writer's next 50 Hz tick
    peak = start + peak_ms(commit.primitive) + sc.true_actuation_ms
    row.update(primitive=commit.primitive, shortened=commit.shortened, committed_ms=round(commit.committed_ms, 1),
               start_ms=round(start, 1), physical_ms=round(peak, 1), after_revocation=commit.committed_ms >= revoked_at)
    if start > revoked_at:
        status = "dropped"
    elif peak > revoked_at:
        status = "braked"
        row["brake_to_rest_est_ms"] = round(brake_ms(commit.primitive, revoked_at - start), 1)
    else:
        status = "emitted" if acoustic is not None else "emitted_without_audible_anchor"
    error = peak - acoustic if status == "emitted" else None
    lo, hi = word
    return {**row, "status": status, "error_ms": None if error is None else round(error, 1),
            "anchor_match": error is not None and lo <= error <= hi}


def simulate(scs: list[Scenario], *, horizons=HORIZONS, seed: int = 20260927, scheduler_cls=AccentScheduler,
             ablate_progress: float | None = 250.0) -> dict:
    """Arm A once and arm B per horizon over the same scenarios; per-accent rows and cancellation audits.

    ``ablate_progress`` adds B at that horizon with progress samples ignored, to show what the
    playback_current_lead_ms correction is worth (the card's "fix audio observability first" branch).
    """
    rows, audits, onsets = [], [], {"A": {}}
    for sc in scs:
        truth = _truth(sc.chunks, sc.revokes, sc.media_rate, sc.true_output_latency_ms)
        a_commits = {c.accent_id: c for c in run_a(sc)}
        for (a, _), word in zip(sc.accents, sc.words, strict=True):
            rows.append({"arm": "A", "horizon_ms": None, **_outcome(sc, truth, a_commits.get(a.accent_id), a, word)})
        first = min(sc.chunks, key=lambda c: c.arrival_ms)
        onsets["A"][sc.id] = truth.audible_ms(first.utterance, first.generation, first.start_sample)
        variants = [(f"B@{h:g}", h, True) for h in horizons]
        if ablate_progress is not None:
            variants.append((f"B@{ablate_progress:g}/no-progress", ablate_progress, False))
        for arm, h, use_progress in variants:
            # B's audio is simulated with B's own hold (zero by contract), so the onset gate measures it
            own = _truth(sc.chunks, sc.revokes, sc.media_rate, sc.true_output_latency_ms,
                         hold_ms=scheduler_cls.audio_hold_ms)
            sched = run_b(sc, own.stream, horizon_ms=h, seed=seed, scheduler_cls=scheduler_cls,
                          use_progress=use_progress)
            onsets.setdefault(arm, {})[sc.id] = own.audible_ms(first.utterance, first.generation, first.start_sample)
            made = {c.accent_id: c for c in sched.commits + sched.dropped}
            omitted = {o["accent_id"] for o in sched.omitted}
            for (a, _), word in zip(sc.accents, sc.words, strict=True):
                rows.append({"arm": arm, "horizon_ms": h, **_outcome(sc, own, made.get(a.accent_id), a, word,
                                                                     omitted=a.accent_id in omitted)})
            for audit in sched.audit:
                audits.append({"arm": arm, "scenario": sc.id, "family": sc.family, **audit})
            for gen, t in sched.revoked.items():
                late = [c for c in sched.commits + sched.dropped if c.generation == gen and c.committed_ms >= t]
                kept = [c for c in sched.commits if c.generation == gen and c.start_ms > t]
                audits.append({"arm": arm, "scenario": sc.id, "family": sc.family, "generation": gen,
                               "commits_after_revocation": len(late), "unstarted_commits_kept": len(kept),
                               "check": "no accent committed after revocation; unstarted gestures dropped"})
    return {"rows": rows, "audits": audits, "onsets": onsets}


def metrics(sim: dict) -> dict:
    """Per arm: accent error/anchor match on the 20 accent utterances, onset delay vs A, cancellation checks."""
    pct = paths.kit_tool("common").percentile
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in sim["rows"]):
        rows = [r for r in sim["rows"] if r["arm"] == arm]
        main = [r for r in rows if r["kind"] == "accent"]
        emitted = [r for r in main if r["status"] == "emitted"]
        errors = [abs(r["error_ms"]) for r in emitted]
        p95 = pct(errors, 0.95) if errors else None
        matches = sum(r["anchor_match"] for r in main)
        delays = [sim["onsets"][arm][s] - sim["onsets"]["A"][s] for s in sim["onsets"]["A"]
                  if sim["onsets"][arm].get(s) is not None and sim["onsets"]["A"][s] is not None]
        delay = statistics.median(delays) if delays else None
        cancel = [r for r in rows if r["kind"] != "accent" and r["revoked_at_ms"] is not None
                  and r["generation"] == 1]
        audits = [a for a in sim["audits"] if a["arm"] == arm]
        stale = sum(a.get("stale_pending_after", 0) + a.get("stale_committed_after", 0) for a in audits)
        after = sum(a.get("commits_after_revocation", 0) for a in audits)
        restarted = sum(a.get("unstarted_commits_kept", 0) for a in audits)
        revision = [r for r in rows if r["kind"] == "revision" and r["generation"] == 2]
        m = {
            "accents_planned": len(main), "emitted": len(emitted), "shortened": sum(r["shortened"] for r in main),
            "omitted": sum(r["status"] == "omitted" for r in main),
            "accent_abs_error_ms": {"p50": None if not errors else round(pct(errors, 0.5), 1),
                                    "p95": None if p95 is None else round(p95, 1), "n": len(errors),
                                    "p95_sufficient_n20": len(errors) >= 20},
            "signed_error_median_ms": round(statistics.median(r["error_ms"] for r in emitted), 1) if emitted else None,
            "anchor_match_rate": matches / len(main) if main else None,
            "added_median_audible_onset_delay_ms": None if delay is None else round(delay, 1),
            "cancellation": {
                "revocations": len(cancel), "braked_in_progress": sum(r["status"] == "braked" for r in cancel),
                "dropped_before_start": sum(r["status"] == "dropped" for r in cancel),
                "accents_without_audible_anchor": sum(r["status"] == "emitted_without_audible_anchor" for r in rows),
                "stale_pending_after_cancellation": stale, "cancelled_generation_accents_emitted": after,
                "restarted_old_gestures": restarted,
                "brake_to_rest_est_ms_max": max((r.get("brake_to_rest_est_ms", 0) for r in cancel), default=0),
            },
            "revision_accents": {"n": len(revision), "emitted": sum(r["status"] == "emitted" for r in revision),
                                 "matched": sum(r["anchor_match"] for r in revision)},
        }
        m["gates"] = {
            "accent_abs_error_p95_le_150ms": {"value": m["accent_abs_error_ms"]["p95"], "pass": p95 is not None and p95 <= 150},
            "anchor_match_ge_0_90": {"value": m["anchor_match_rate"], "pass": bool(main) and matches / len(main) >= 0.9},
            "added_median_onset_delay_le_50ms": {"value": m["added_median_audible_onset_delay_ms"],
                                                 "pass": delay is not None and delay <= 50},
            "stale_pending_accents_zero": {"value": stale, "pass": stale == 0},
            "cancelled_generation_accents_zero": {"value": after, "pass": after == 0},
            "restarted_old_gestures_zero": {"value": restarted, "pass": restarted == 0},
        }
        out[arm] = m
    return out


# -- steps ---------------------------------------------------------------------------------------------

def _dump_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n" for r in rows),
                    encoding="utf-8")


def _results_md(m: dict) -> str:
    lines = ["Harness-computed from the deterministic simulator (evidence level 3: tests the schedulers against "
             "modelled jitter, delays, queues, drift and cancellations; not physical synchrony).", "",
             "| Arm | Accent abs error p95 ms | Anchor match | Emitted/shortened/omitted | Onset delay vs A ms "
             "| Stale pending | Cancelled-gen accents | Restarted | Braked |", "|---|---|---|---|---|---|---|---|---|"]
    for arm, x in m.items():
        c = x["cancellation"]
        lines.append(f"| {arm} | {x['accent_abs_error_ms']['p95']} | {x['anchor_match_rate']:.0%} | "
                     f"{x['emitted']}/{x['shortened']}/{x['omitted']} | {x['added_median_audible_onset_delay_ms']} | "
                     f"{c['stale_pending_after_cancellation']} | {c['cancelled_generation_accents_emitted']} | "
                     f"{c['restarted_old_gestures']} | {c['braked_in_progress']} |")
    lines += ["", f"Reserve/queue/cap fixed at {LEAD_MS:.0f}/{QUEUE_MS:.0f}/{CAP_MS:.0f} ms. Physical accent timing, stop tails and "
              "semantic appropriateness are attended (`e06 accents`, `e06 stop-tail`, ratings)."]
    return "\n".join(lines)


def cmd_replay(args) -> int:
    horizons = tuple(float(h) for h in args.horizons.split(","))
    scs = scenarios(args.seed)
    out = paths.run_dir("E06", args.label, args.runs_root)
    man = out / "manifest.json"
    manifest.write(man, manifest.build(
        "E06", out.name, split="dev", random_seed=args.seed, unique_episode_count=len(scs), repetitions_per_episode=1,
        modality="simulated chunk arrival, sdk_enqueue and playback progress", input_data_scope="synthetic simulator",
        case_set_hash=manifest.sha256_text(json.dumps([asdict(s) for s in scs], sort_keys=True, default=str)),
        frozen_gates=dict(GATES)))
    sim = simulate(scs, horizons=horizons, seed=args.seed)
    m = metrics(sim)
    _dump_jsonl(out / "accents.jsonl", sim["rows"])
    _dump_jsonl(out / "cancellations.jsonl", sim["audits"])
    params = {"lead_ms": LEAD_MS, "cap_ms": CAP_MS, "queue_ms": QUEUE_MS, "writer_ms": WRITER_MS,
              "progress_ms": PROGRESS_MS, "scheduler_ms": SCHEDULER_MS, "assumed_actuation_ms": ACTUATION_MS,
              "assumed_output_latency_ms": OUTPUT_LATENCY_MS, "assumed_flush_tail_ms": FLUSH_TAIL_MS,
              "primitives": {k: {"duration_s": v, "peak_ms": peak_ms(k)} for k, v in PRIMITIVES.items()},
              "horizons_ms": list(horizons), "seed": args.seed,
              "scenarios": [{"id": s.id, "kind": s.kind, "family": s.family, "media_rate": round(s.media_rate, 4),
                             "stalls": s.stalls, "revokes": s.revokes} for s in scs]}
    sweep = {"experiment": "E06", "run_id": out.name, "parameters": params, "arms": m, "frozen_gates": GATES,
             "warning": "Simulated; gate checks are computed, the verdict is the operator's."}
    (out / "sweep.json").write_text(json.dumps(sweep, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report.md").write_text(e04_turns.report_md("E06", out.name, status="COMPLETED replay; verdict pending operator "
                                                       "(simulated screen, level 3)", results=_results_md(m), fills={
        "Architecture role being tested": "playback-grounded accent scheduling (B) vs chunk-arrival triggering (A)",
        "Gate values frozen before confirmation": "; ".join(f"{k} {v}" for k, v in GATES.items()),
        "Run manifest path/hash": f"{man.name}; sweep.json parameters",
        "Exact baseline/candidate configuration": f"reserve/queue/cap {LEAD_MS:.0f}/{QUEUE_MS:.0f}/{CAP_MS:.0f} ms; horizons {list(horizons)} ms",
        "Independent scene count; repetitions separately": f"{len(scs)} simulated scenarios (seed {args.seed})",
    }), encoding="utf-8")
    manifest.finish(man, "COMPLETED", evidence_paths=["accents.jsonl", "cancellations.jsonl", "sweep.json", "report.md"])
    print(f"E06 replay -> {out}")
    for arm, x in m.items():
        print(f"  {arm:8s} p95 |err| {x['accent_abs_error_ms']['p95']} ms, anchor match {x['anchor_match_rate']:.0%}, "
              f"onset delay {x['added_median_audible_onset_delay_ms']} ms, stale {x['cancellation']['stale_pending_after_cancellation']}")
    return 0


def shadow(rows: list[dict], *, horizon_ms: float, output_latency_ms: float = OUTPUT_LATENCY_MS) -> dict:
    """B's plan from logged events, without effects.

    sdk_enqueue rows: generation, payload utterance (else episode_id), samples (else duration_ms), start_sample
    (else counted from earlier pushes of that utterance) and lead_ms when logged (app_trace logs it and it
    beats the model). note rows: payload.kind "playback_progress" with current_lead_ms, or "accent_proposal"
    with utterance/sample/primitive/accent_id. generation_revoked rows. Host ms throughout. app_trace logs
    start_sample counted across silent pushes; traces without it are reconstructed (``reconstructed_indices``).
    """
    clock = PlaybackClock(output_latency_ms=output_latency_ms)
    sched = AccentScheduler(clock, horizon_ms=horizon_ms)
    counted: dict[tuple[str, int], int] = {}
    reconstructed = 0
    rows = sorted(rows, key=lambda r: r["t_ms"])
    if rows:  # B also wakes periodically, as in the replay
        t, end = rows[0]["t_ms"], rows[-1]["t_ms"] + CAP_MS + 1000
        wakes = []
        while t <= end:
            wakes.append({"event_type": "wake", "t_ms": t, "payload": {}})
            t += SCHEDULER_MS
        rows = sorted(rows + wakes, key=lambda r: r["t_ms"])
    for r in rows:
        t, p, gen = r["t_ms"], r["payload"], int(r.get("generation") or 0)
        if r["event_type"] == "sdk_enqueue":
            utterance = str(p.get("utterance") or r["episode_id"])
            samples = int(p["samples"]) if "samples" in p else round(float(p["duration_ms"]) * RATE / 1000)
            start = p.get("start_sample")
            if start is None:
                start, reconstructed = counted.get((utterance, gen), 0), reconstructed + 1
            counted[(utterance, gen)] = int(start) + samples
            clock.enqueue(t, samples, utterance=utterance, generation=gen, start_sample=int(start),
                          silent=bool(p.get("silent")), lead_ms=p.get("lead_ms"))
        elif r["event_type"] == "note" and p.get("kind") == "playback_progress":
            clock.progress(t, float(p["current_lead_ms"]))
        elif r["event_type"] == "note" and p.get("kind") == "accent_proposal":
            sched.propose(Accent(str(p.get("accent_id") or r["event_id"]), str(p["utterance"]), gen, int(p["sample"]),
                                 p.get("primitive", "nod")), t)
        elif r["event_type"] == "generation_revoked":
            clock.revoke(gen, t)
            sched.revoke(gen, t)
            continue
        elif r["event_type"] != "wake":
            continue
        sched.tick(t)
    return {"commits": [asdict(c) for c in sched.commits], "dropped": [asdict(c) for c in sched.dropped],
            "omitted": sched.omitted, "cancelled": sched.cancelled, "audit": sched.audit,
            "still_pending": [asdict(a) for a in sched.pending.values()], "backlog_flags": clock.backlog_flags,
            "reconstructed_indices": reconstructed, "effects": "none (shadow)"}


def cmd_shadow(args) -> int:
    rows = events.read_events(Path(args.events))
    out = paths.run_dir("E06", args.label, args.runs_root)
    man = out / "manifest.json"
    manifest.write(man, manifest.build("E06", out.name, split=args.split, modality="logged host events (shadow)",
                                       hashes={"events": manifest.sha256_file(Path(args.events))}))
    plan = shadow(rows, horizon_ms=args.horizon_ms, output_latency_ms=args.output_latency_ms)
    (out / "shadow_plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    enqueues = sum(r["event_type"] == "sdk_enqueue" for r in rows)
    status = "COMPLETED" if enqueues else "BLOCKED"
    manifest.finish(man, status, evidence_paths=["shadow_plan.json"],
                    notes=[] if enqueues else ["no sdk_enqueue events: the app needs a push timestamp hook"])
    print(f"E06 shadow -> {out}: {len(plan['commits'])} commits, {len(plan['omitted'])} omitted"
          + ("" if enqueues else " (BLOCKED: no sdk_enqueue events)"))
    return 0 if enqueues else 2


# -- attended analysis: acoustic vs physical accents ---------------------------------------------------

ACCENT_KINDS = frozenset({"accent", "word"})


def physical_from_trace(rows: list[dict], around_ms: float, *, offset_ms: float, axis: str = "pitch",
                        window_ms: float = 1000.0) -> float | None:
    """Host ms of the largest ``axis`` excursion (pose rows, t in s, actual in rad) near an acoustic accent."""
    pts = [(r["t"] * 1000 + offset_ms, r["actual"][axis]) for r in rows
           if r.get("kind") == "pose" and isinstance(r.get("actual"), dict) and axis in r["actual"]]
    near = [(t, v) for t, v in pts if abs(t - around_ms) <= window_ms]
    if len(near) < 3:
        return None
    base = statistics.median(v for _, v in near)
    return max(near, key=lambda p: abs(p[1] - base))[0]


def accent_rows(labels, sidecar: dict, *, trace=None, trace_offset_ms=0.0, video_labels=None, video_offset_ms=0.0,
                video_slope: float = 1.0, tolerance_ms: float = 150.0) -> list[dict]:
    """Per annotated acoustic accent: the physical accent (video label or trace peak) and their difference."""
    parse = audio_analysis.split_label
    acoustic, words = {}, {}
    for start, end, text in labels:
        kind, aid = parse(text, ACCENT_KINDS)
        if kind == "accent":
            acoustic[aid or f"a{len(acoustic) + 1:02d}"] = capture.sample_to_host_ms(sidecar, start)
        elif kind == "word" and aid:
            words[aid] = (capture.sample_to_host_ms(sidecar, start), capture.sample_to_host_ms(sidecar, end))
    physical = {}
    for start, _end, text in video_labels or []:
        kind, aid = parse(text, ACCENT_KINDS)
        if kind == "accent" and aid:
            physical[aid] = video_offset_ms + video_slope * start * 1000
    out = []
    for aid, t_ac in sorted(acoustic.items(), key=lambda kv: kv[1]):
        t_ph = physical.get(aid)
        if t_ph is None and trace is not None:
            t_ph = physical_from_trace(trace, t_ac, offset_ms=trace_offset_ms)
        err = None if t_ph is None else t_ph - t_ac
        lo, hi = words.get(aid, (t_ac - tolerance_ms, t_ac + tolerance_ms))
        out.append({"accent_id": aid, "acoustic_host_ms": round(t_ac, 1),
                    "physical_host_ms": None if t_ph is None else round(t_ph, 1),
                    "error_ms": None if err is None else round(err, 1), "status": "matched" if t_ph is not None
                    else "missing_physical_accent", "anchor_window": "word label" if aid in words else f"±{tolerance_ms:g} ms",
                    "anchor_match": t_ph is not None and lo <= t_ph <= hi})
    return out


def uncertainty_budget(sidecar: dict, *, reference: str, label_ms: float, offset_ms: float,
                       quantization_ms: float) -> tuple[dict, float | None, str | None]:
    """Root-sum-square timing budget (as e00 calibrate). Returns (terms, total, blocked reason).

    ``reference="recording"``: the physical clock was aligned to markers heard in this same recording
    (e00 calibrate's video_to_host), so the capture latency cancels. ``"host"``: physical times are host
    monotonic (an app trace), so the recording also needs an acoustic calibration.
    """
    terms = {"acoustic_label_ms": label_ms, "recording_fit_residual_ms": float(sidecar.get("fit_residual_p95_ms") or 0),
             "physical_offset_ms": offset_ms, "physical_quantization_ms": quantization_ms}
    if reference == "host":
        cal = sidecar.get("acoustic_offset_uncertainty_ms")
        if cal is None:
            return terms, None, "physical times are host monotonic but the recording has no acoustic calibration"
        terms["capture_calibration_ms"] = float(cal)
    total = math.sqrt(sum(v * v for v in terms.values()))
    return terms, total, None if total <= 50 else f"timestamp uncertainty {total:.1f} ms > 50 ms"


def cmd_accents(args) -> int:
    if not (args.sidecar or args.recording):
        raise SystemExit("e06 accents: give --recording (with its .json sidecar) or --sidecar")
    out = paths.run_dir("E06", args.label, args.runs_root)
    man = out / "manifest.json"
    sidecar = capture.read_sidecar(Path(args.sidecar or args.recording))
    reference = args.physical_clock or ("recording" if args.video_labels else "host")
    if reference == "recording":  # markers heard in this recording aligned the video: no acoustic offset applies
        sidecar = {**sidecar, "acoustic_offset_ms": None}
    elif args.acoustic_offset_ms is not None:
        sidecar = capture.with_calibration(sidecar, args.acoustic_offset_ms, args.acoustic_offset_uncertainty_ms,
                                           "command line (from E00)")
    quant = 1000 / args.video_fps / 2 if args.video_labels else args.trace_period_ms / 2
    terms, total, blocked = uncertainty_budget(sidecar, reference=reference, label_ms=args.label_uncertainty_ms,
                                               offset_ms=args.offset_uncertainty_ms, quantization_ms=quant)
    manifest.write(man, manifest.build("E06", out.name, attended=True, split=args.split,
                                       modality="host-clocked recording + motion trace/video labels",
                                       clock_calibration={"host_clock": "monotonic", "external_offset_ms":
                                                          args.video_offset_ms if args.video_labels else args.trace_offset_ms,
                                                          "uncertainty_ms": None if total is None else round(total, 1)},
                                       frozen_gates=dict(GATES), notes=[f"uncertainty terms (ms): {terms}",
                                                                        f"physical clock reference: {reference}"]))
    if blocked:
        manifest.finish(man, "BLOCKED", notes=[blocked, f"uncertainty terms (ms): {terms}"])
        (out / "report.md").write_text(e04_turns.report_md("E06", out.name, status=f"BLOCKED — {blocked}",
                                                           results="Timing qualification is BLOCKED.", fills={}),
                                       encoding="utf-8")
        print(f"E06 accents BLOCKED: {blocked} -> {out}")
        return 2
    labels = audio_analysis.read_audacity_labels(args.labels)
    trace = [json.loads(line) for line in Path(args.motion_trace).read_text().splitlines() if line.strip()] \
        if args.motion_trace else None
    video = audio_analysis.read_audacity_labels(args.video_labels) if args.video_labels else None
    rows = accent_rows(labels, sidecar, trace=trace, trace_offset_ms=args.trace_offset_ms, video_labels=video,
                       video_offset_ms=args.video_offset_ms, video_slope=args.video_slope,
                       tolerance_ms=args.tolerance_ms)
    pct = paths.kit_tool("common").percentile
    errors = [abs(r["error_ms"]) for r in rows if r["error_ms"] is not None]
    p95 = pct(errors, 0.95) if errors else None
    matches = sum(r["anchor_match"] for r in rows)
    rate = matches / len(rows) if rows else None
    summary = {"accents": len(rows), "with_physical_accent": len(errors),
               "missing_physical_accent": len(rows) - len(errors), "uncertainty_ms": round(total, 1),
               "uncertainty_terms_ms": terms, "physical_clock_reference": reference,
               "abs_error_ms": {"p50": None if not errors else pct(errors, 0.5), "p95": p95,
                                "p95_sufficient_n20": len(errors) >= 20},
               "anchor_match_rate": rate,
               "gates": {"accent_abs_error_p95_le_150ms": {"value": p95, "pass": p95 is not None and p95 <= 150},
                         "anchor_match_ge_0_90": {"value": rate, "pass": rate is not None and rate >= 0.9}}}
    _dump_jsonl(out / "accent_timing.jsonl", rows)
    (out / "score.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    table = "\n".join(["| Accent | Acoustic host ms | Physical host ms | Error ms | Anchor match |", "|---|---|---|---|---|"]
                      + [f"| {r['accent_id']} | {r['acoustic_host_ms']} | {r['physical_host_ms']} | {r['error_ms']} | "
                         f"{r['anchor_match']} |" for r in rows])
    (out / "report.md").write_text(e04_turns.report_md(
        "E06", out.name, status="COMPLETED analysis; verdict pending operator",
        results=f"Uncertainty {total:.1f} ms (RSS of {terms}). p95 abs error {p95} ms over {len(errors)}; anchor "
                f"match {matches}/{len(rows)}; missing physical accents {len(rows) - len(errors)}.\n\n{table}",
        fills={"Run manifest path/hash": man.name}), encoding="utf-8")
    manifest.finish(man, "COMPLETED", evidence_paths=["accent_timing.jsonl", "score.json", "report.md"])
    print(f"E06 accents -> {out}: p95 abs error {p95} ms, anchor match {matches}/{len(rows)}")
    return 0


# -- CLI -----------------------------------------------------------------------------------------------

def add_parser(sub) -> None:
    p = sub.add_parser("e06", help="one clock for voice and body: playback-grounded accent scheduling",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_subparsers(dest="step", required=True)
    s = steps.add_parser("replay", help="offline: deterministic simulator, arms A/B, horizon sweep")
    s.add_argument("--seed", type=int, default=20260927)
    s.add_argument("--horizons", default=",".join(f"{h:g}" for h in HORIZONS), help="ms, comma separated")
    s.add_argument("--label", default="replay")
    s.add_argument("--runs-root", type=Path, default=None)
    s.set_defaults(func=cmd_replay)
    s = steps.add_parser("accents", help="ATTENDED analysis: annotated acoustic vs physical accents (BLOCKED > 50 ms)")
    s.add_argument("--labels", required=True, help="Audacity labels on the recording: 'accent <id>' (+ 'word <id>')")
    s.add_argument("--recording", help="capture.wav (sidecar alongside)")
    s.add_argument("--sidecar", help="capture.json if not next to the recording")
    s.add_argument("--acoustic-offset-ms", type=float, default=None,
                   help="capture offset (only with --physical-clock host)")
    s.add_argument("--acoustic-offset-uncertainty-ms", type=float, default=10.0)
    s.add_argument("--motion-trace", help="JSONL pose rows {t (s), kind: pose, actual{pitch rad}}")
    s.add_argument("--trace-offset-ms", type=float, default=0.0, help="trace t*1000 + offset = host ms")
    s.add_argument("--trace-period-ms", type=float, default=20.0)
    s.add_argument("--video-labels", help="Audacity-format labels on the video timeline: 'accent <id>'")
    s.add_argument("--video-offset-ms", type=float, default=0.0,
                   help="host ms = offset + slope * video ms (e00 calibrate video_to_host for this recording)")
    s.add_argument("--video-slope", type=float, default=1.0)
    s.add_argument("--physical-clock", choices=("recording", "host"), default=None,
                   help="what the physical offset aligns to (default: recording for video, host for a trace)")
    s.add_argument("--video-fps", type=float, default=60.0)
    s.add_argument("--offset-uncertainty-ms", type=float, default=10.0, help="E00 physical-clock offset uncertainty")
    s.add_argument("--label-uncertainty-ms", type=float, default=10.0)
    s.add_argument("--tolerance-ms", type=float, default=150.0, help="anchor window when no word label exists")
    s.add_argument("--split", default="confirm")
    s.add_argument("--label", default="accents")
    s.add_argument("--runs-root", type=Path, default=None)
    s.set_defaults(func=cmd_accents)
    s = steps.add_parser("shadow", help="offline: B's plan from a logged event stream, without effects")
    s.add_argument("--events", required=True)
    s.add_argument("--horizon-ms", type=float, default=250.0)
    s.add_argument("--output-latency-ms", type=float, default=OUTPUT_LATENCY_MS)
    s.add_argument("--split", default="dev")
    s.add_argument("--label", default="shadow")
    s.add_argument("--runs-root", type=Path, default=None)
    s.set_defaults(func=cmd_shadow)
    e04_turns.add_stop_tail_step(steps, "E06")
    capture.add_record_step(steps, "E06")

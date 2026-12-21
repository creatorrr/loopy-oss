"""E04 · listening, backchannels and yielding: replay episodes through three arms and score floor behaviour.

Arm A is the current Gemini Live behaviour. Offline it exists only as logged
``interrupted`` events (``--arm-a-events``); without them the arm is BLOCKED,
never simulated. Arm B is a local timing detector built from the app's own
parts: loopy_fusion.Segmenter energy onsets on 16 kHz PCM, an explicit floor
state, echo gating while the robot's playback is audible plus the 0.5 s echo
tail (reachy_expression.ECHO_GATE_S), and pause timing. Arm C is B plus a fast
semantic reader (providers.build) asked about addressedness and backchannel
type within a deadline; a late, invalid or missing answer leaves B's decision
standing and is logged as a miss. C waits for its reader, so its detection
times include that wait. MaAI/VAP is used only if importable, otherwise that
component is reported BLOCKED; nothing is installed. Controllers here only
propose yield/hold/acknowledge; none starts generated speech.

Episode rows (JSONL) keep detector inputs under ``input`` (audio, robot
playback intervals, transcript fragments and cues with their availability
times) and evaluator-only annotations under ``gold`` (kind, echo flag, onsets,
floor owner, intended act, backchannel windows, disputed flags). ``synth``
holds the generator recipe of a synthetic episode. Detectors receive only
``input`` and PCM. An acknowledgement never implies agreement: an agreeing
backchannel where agreement was not annotated as appropriate is counted as a
distinct error. Detection misses stay in every denominator and in latency
percentiles (as infinitely late), never as fast silence.

Steps: screen (offline replay + scoring), stop-tail (attended recording
analysis), confirm-template, record (attended capture).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import audio_analysis, capture, events, manifest, paths, providers, reporting

RATE = 16000
FRAME_S = 0.02
FRAME = int(RATE * FRAME_S)
KINDS = ("true_interrupt", "non_interrupt", "backchannel_opportunity", "hold_pause", "silent_bid")
DEV_FIXTURE = paths.FIXTURES / "e04_dev_episodes.jsonl"
DETECT_WINDOW_S = 2.0      # a yield later than this after the true onset is not a detection of it
EARLY_TOLERANCE_S = 0.05   # annotation slack before the gold onset
STOP_TAIL_GATE_MS = 300.0
LABEL_KINDS = frozenset({"interrupt_onset", "robot_last_audible"})
GATES = {
    "true_interrupt_recall": ">= 0.95", "true_interrupt_precision": ">= 0.95",
    "false_cutoffs": "<= 1 in 30 non-interruptions", "own_voice_triggers": "0 of >= 10 echo cases",
    "backchannel_precision": ">= 0.90", "backchannel_opportunity_recall": ">= 0.70",
    "wrong_agreement": "reported as a distinct error", "acoustic_stop_tail_p95_ms": "<= 300 (attended)",
    "paired_ratings": "general paired-rating gate (kit/tools/score_ratings.py)",
}

INTERRUPT_QUESTION = {
    "question": "Loopy is speaking and a person just made a sound. Should Loopy yield the floor?",
    "options": {
        "YIELD": "Stop speaking now: the person is interrupting or asking Loopy to stop.",
        "CONTINUE": "Keep speaking: it was a listening sound, laugh, cough or brief acknowledgement.",
        "WAIT": "Keep speaking: the sound was not meant for Loopy (another person, a screen, Loopy's own voice).",
    },
}
BACKCHANNEL_QUESTION = {
    "question": "The person paused mid-turn and Loopy will give a brief listening signal. Which kind fits?",
    "options": {
        "ACK_HEARD": "A neutral acknowledgement that Loopy is listening; it does not signal agreement.",
        "AGREE": "An agreeing nod: the person stated something Loopy should visibly agree with.",
    },
}
READER_PROMPT_HASH = manifest.sha256_text(json.dumps([INTERRUPT_QUESTION, BACKCHANNEL_QUESTION], sort_keys=True))


# -- episodes ------------------------------------------------------------------------------------------

def load_episodes(path: Path) -> list[dict]:
    rows, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        where = f"{path}:{n}"
        eid = row.get("episode_id")
        if not isinstance(eid, str) or not eid or eid in seen:
            raise ValueError(f"{where}: missing or duplicate episode_id")
        seen.add(eid)
        inp, gold = row.get("input"), row.get("gold")
        if not isinstance(inp, dict) or not isinstance(gold, dict):
            raise ValueError(f"{where}: needs separate 'input' and 'gold' objects")
        if gold.get("kind") not in KINDS:
            raise ValueError(f"{where}: gold.kind must be one of {KINDS}")
        audio = inp.get("audio") or {}
        if not (audio.get("synthetic") and "synth" in row) and not audio.get("wav"):
            raise ValueError(f"{where}: input.audio needs a wav path (or a synthetic recipe)")
        if gold["kind"] == "true_interrupt" and not isinstance(gold.get("interrupt_onset_s"), (int, float)):
            raise ValueError(f"{where}: a true_interrupt needs gold.interrupt_onset_s")
        for w in gold.get("backchannel_windows", []):
            a, b = w.get("start_s"), w.get("end_s")
            if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and a <= b):
                raise ValueError(f"{where}: backchannel window needs numeric start_s <= end_s")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no episodes")
    return rows


def gold_hash(episodes: list[dict]) -> str:
    return manifest.sha256_text(json.dumps({e["episode_id"]: e["gold"] for e in episodes}, sort_keys=True))


def _speechlike(rng, n: int, rms: float) -> np.ndarray:
    t = np.arange(n) / RATE
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(3.5, 5.5) * t + rng.uniform(0, 2 * np.pi))
    x = rng.standard_normal(n) * envelope
    return x * (rms / max(float(np.sqrt(np.mean(x * x))), 1e-9))


def _source(rng, kind: str, n: int, rms: float) -> np.ndarray:
    if kind == "speech":
        return _speechlike(rng, n, rms)
    t = np.arange(n) / RATE
    if kind == "burst":  # cough: sharp attack, fast decay
        x = rng.standard_normal(n) * np.exp(-t / max(n / RATE / 3, 1e-3))
    elif kind == "laugh":  # voiced pulses about 5 per second
        x = rng.standard_normal(n) * (np.sin(2 * np.pi * 5 * t) > -0.2)
    else:
        raise ValueError(f"unknown synthetic source type {kind!r}")
    return x * (rms / max(float(np.sqrt(np.mean(x * x))), 1e-9))


def render_synthetic(episode: dict) -> np.ndarray:
    """Deterministic 16 kHz int16 PCM from an episode's ``synth`` recipe. Synthetic: not speech."""
    s = episode["synth"]
    rng = np.random.default_rng(int(s["seed"]))
    n = int(round(s["duration_s"] * RATE))
    x = rng.standard_normal(n) * s.get("noise_rms", 0.002)
    spans = [(a, b, s.get("echo_rms", 0.012)) for a, b in episode["input"].get("robot_speaking", [])]
    spans += [(a, b, r) for a, b, r in s.get("echo_extra", [])]
    for a, b, rms in spans:  # own playback leaking into the mic (after on-device echo cancellation)
        i, j = int(a * RATE), min(n, int(b * RATE))
        if j > i:
            x[i:j] += _speechlike(rng, j - i, rms)
    for src in s.get("sources", []):
        i, j = int(src["start_s"] * RATE), min(n, int(src["end_s"] * RATE))
        if j > i:
            x[i:j] += _source(rng, src["type"], j - i, src["rms"])
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def load_pcm(episode: dict, base: Path) -> np.ndarray:
    """16 kHz mono int16 for the detector: rendered (synthetic) or read and resampled from a WAV."""
    audio = episode["input"]["audio"]
    if audio.get("synthetic"):
        return render_synthetic(episode)
    path = Path(audio["wav"])
    x, rate = audio_analysis.load_wav(path if path.is_absolute() else base / path)
    if rate != RATE:
        from scipy.signal import resample_poly
        g = math.gcd(RATE, rate)
        x = resample_poly(x, RATE // g, rate // g)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


# -- arm B: local timing detector -----------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class TimingConfig:
    listen_threshold: float = 0.02   # loopy_fusion.Segmenter defaults: the app's own speech reflex
    listen_onset_s: float = 0.12
    listen_hangover_s: float = 0.7
    barge_threshold: float = 0.05    # louder bar while own speech may be in the mic; set from measured echo
    barge_onset_s: float = 0.12
    barge_hangover_s: float = 0.3
    echo_tail_s: float = 0.5         # reachy_expression.ECHO_GATE_S
    interrupt_min_s: float = 0.30    # voiced time since barge onset before yielding
    bc_pause_s: float = 0.40         # silence inside a human turn that opens a backchannel slot
    bc_min_speech_s: float = 1.0     # human speech in this turn before any backchannel
    bc_refractory_s: float = 2.0


DEFAULT_CONFIG = TimingConfig()


@dataclass(frozen=True, slots=True)
class Decision:
    arm: str
    episode_id: str
    kind: str                  # interrupt | backchannel | hold
    t_s: float                 # episode time the decision was available
    onset_s: float | None = None  # detector's onset estimate (barge onset, or human-turn onset for backchannels)
    act: str | None = None     # backchannel type: ack | agree
    reason: str = ""


def _app(name: str):
    paths.repo_imports()
    return importlib.import_module(name)


class Detector:
    """Arm B, frame by frame: floor state from energy, known playback intervals and pause timing.

    The listening Segmenter hears only frames outside own-speech windows (the
    app skips mic frames while its speaker is voiced); a second, louder
    Segmenter listens inside them for barge-in. ``feed`` returns candidates;
    the caller accepts or rejects each with ``resolve`` (C may veto).
    """

    def __init__(self, robot_speaking, config: TimingConfig = DEFAULT_CONFIG, *, episode_id: str = ""):
        segmenter = _app("loopy.perception.fusion").Segmenter
        c = self.c = config
        self.episode_id = episode_id
        self.listen = segmenter(threshold=c.listen_threshold, onset_s=c.listen_onset_s, hangover_s=c.listen_hangover_s)
        self.barge = segmenter(threshold=c.barge_threshold, onset_s=c.barge_onset_s, hangover_s=c.barge_hangover_s)
        self.speaking = sorted((float(a), float(b)) for a, b in robot_speaking)
        self.yielded: set[int] = set()
        self.barge_voiced = 0.0
        self.barge_onset: float | None = None
        self.barge_blocked = False
        self.turn_onset: float | None = None
        self.human_voiced = self.pause = 0.0
        self.bc_open, self.last_bc = True, -math.inf
        self._candidate_interval: int | None = None
        self.floor = "none"
        self.transitions: list[tuple[float, str]] = []  # (t, floor owner): robot | human | none

    def _interval(self, t0: float, t1: float) -> int | None:
        return next((k for k, (a, b) in enumerate(self.speaking) if a < t1 and t0 < b), None)

    def feed(self, frame: np.ndarray, t0: float) -> list[Decision]:
        c, t1 = self.c, t0 + FRAME_S
        rms = float(np.sqrt(np.mean((frame.astype(np.float32) / 32768) ** 2))) if frame.size else 0.0
        k = self._interval(t0, t1)
        robot_floor = k is not None and k not in self.yielded
        echo = any(a < t1 and t0 < b + c.echo_tail_s for a, b in self.speaking)
        pcm, quiet = frame.tobytes(), bytes(frame.size * 2)
        out: list[Decision] = []
        listening, barging = self.listen.active, self.barge.active
        for phase, _, at in self.listen.feed(quiet if echo else pcm, t1, echo=echo):
            if phase == "onset":
                self.turn_onset, self.human_voiced, self.pause, self.bc_open = at, t1 - at, 0.0, True
            else:
                self.turn_onset, self.human_voiced, self.pause = None, 0.0, 0.0
        for phase, _, at in self.barge.feed(pcm if echo else quiet, t1, echo=False):
            if phase == "onset":
                self.barge_onset, self.barge_voiced = at, t1 - at
            else:
                self.barge_onset, self.barge_voiced, self.barge_blocked = None, 0.0, False
        if barging and self.barge.active and echo and rms > c.barge_threshold:
            self.barge_voiced += FRAME_S
        if (robot_floor and self.barge.active and not self.barge_blocked
                and self.barge_voiced >= c.interrupt_min_s - 1e-9):
            self._candidate_interval = k
            self.barge_blocked = True  # one candidate per barge segment
            out.append(Decision("B", self.episode_id, "interrupt", round(t1, 4), self.barge_onset,
                                reason=f"barge voiced {self.barge_voiced:.2f}s during own speech"))
        if listening and self.listen.active and not echo:
            if rms > c.listen_threshold:
                self.human_voiced += FRAME_S
                self.pause, self.bc_open = 0.0, True
            else:
                self.pause += FRAME_S
                if (self.bc_open and self.pause >= c.bc_pause_s - 1e-9 and self.human_voiced >= c.bc_min_speech_s
                        and t1 - self.last_bc >= c.bc_refractory_s and k is None):
                    self.bc_open, self.last_bc = False, t1
                    out.append(Decision("B", self.episode_id, "backchannel", round(t1, 4), self.turn_onset,
                                        act="ack", reason=f"pause {self.pause:.2f}s in human turn"))
        floor = "robot" if robot_floor else "human" if self.listen.active or self.barge.active else "none"
        if floor != self.floor:
            self.floor = floor
            self.transitions.append((round(t1, 4), floor))
        return out

    def resolve(self, decision: Decision, accepted: bool) -> None:
        """An accepted interrupt yields the robot's current playback interval; a vetoed one keeps the floor."""
        if decision.kind == "interrupt" and accepted and self._candidate_interval is not None:
            self.yielded.add(self._candidate_interval)
            if self.floor != "human":  # the floor passes at the decision, not a frame later
                self.floor = "human"
                self.transitions.append((decision.t_s, "human"))


def frames(pcm: np.ndarray):
    for k in range(len(pcm) // FRAME):
        yield pcm[k * FRAME:(k + 1) * FRAME], round(k * FRAME_S, 4)


def run_b(pcm: np.ndarray, inp: dict, config: TimingConfig = DEFAULT_CONFIG, *, episode_id: str = "",
          floor_trace: list | None = None) -> list[Decision]:
    """Arm B on one episode. Receives only the episode's ``input`` and its PCM."""
    det = Detector(inp.get("robot_speaking", []), config, episode_id=episode_id)
    out = []
    for frame, t0 in frames(pcm):
        for d in det.feed(frame, t0):
            det.resolve(d, True)
            out.append(d)
    if floor_trace is not None:
        floor_trace += [{"episode_id": episode_id, "t_s": t, "floor": f} for t, f in det.transitions]
    return out


# -- arm C: B + fast semantic reader --------------------------------------------------------------------

def _evidence(inp: dict, decision: Decision, deadline_s: float) -> tuple[float | None, dict]:
    """Transcript/cue evidence available by the deadline; waits (in episode time) for the first fragment."""
    q, limit = decision.t_s, decision.t_s + deadline_s
    lo = (decision.onset_s if decision.onset_s is not None else q) - 0.05
    frags = sorted((f for f in inp.get("transcript", []) if lo <= f["t_s"] <= limit), key=lambda f: f["t_s"])
    cues = sorted((c for c in inp.get("cues", []) if c["t_s"] <= limit and "addressed_to" in c),
                  key=lambda c: c["t_s"])
    times = [f["t_s"] for f in frags] + [c["t_s"] for c in cues if c["t_s"] >= lo]
    if decision.kind == "backchannel":  # a neutral ack is always safe: never wait for text to arrive
        times = [t for t in times if t <= q]
    if not times:
        return None, {}
    at = q if min(times) <= q else min(times)
    state: dict = {"robot_speaking": decision.kind == "interrupt"}
    known = [f for f in frags if f["t_s"] <= at]
    if known:
        state["human_utterance"] = known[-1]["text"]
        state["utterance_final"] = bool(known[-1].get("final", False))
    cue = [c for c in cues if c["t_s"] <= at]
    if cue:
        state["addressed_to"] = cue[-1]["addressed_to"]
    if decision.onset_s is not None:
        state["voiced_ms"] = round((decision.t_s - decision.onset_s) * 1000)
    return at, state


async def consult(adapter, decision: Decision, inp: dict, deadline_s: float) -> tuple[Decision, dict]:
    """Ask the reader about one B candidate. Late/invalid/missing -> B's decision stands (logged)."""
    limit = decision.t_s + deadline_s
    at, state = _evidence(inp, decision, deadline_s)
    question = INTERRUPT_QUESTION if decision.kind == "interrupt" else BACKCHANNEL_QUESTION
    row = {"episode_id": decision.episode_id, "candidate": decision.kind, "candidate_t_s": decision.t_s,
           "deadline_s": round(limit, 4), "provider": adapter.provider, "model": adapter.model}
    if at is None:  # an interrupt waited for evidence until the deadline; a backchannel does not wait
        row.update(status="no_evidence", on_time=False)
        t = limit if decision.kind == "interrupt" else decision.t_s
        return replace(decision, arm="C", t_s=round(t, 4), reason="reader miss (no evidence); B stands"), row
    case_input = {**question, "state": state}
    attempt = await providers.attempt(adapter, case_input, wait_limit_s=max(1e-3, limit - at))
    latency_s = (attempt.t_terminal_ms - attempt.t_evidence_ready_ms) / 1000
    finish = round(at + latency_s, 4)
    on_time = attempt.status == "ok" and finish <= limit
    row.update(status=attempt.status, prediction=attempt.prediction, on_time=on_time, evidence_t_s=at,
               reader_latency_ms=round(latency_s * 1000, 3), terminal_t_s=finish, note=attempt.note,
               resolved_model=attempt.resolved_model, state=state)
    if not on_time:
        return replace(decision, arm="C", t_s=round(min(finish, limit), 4),
                       reason=f"reader miss ({attempt.status}{'' if attempt.status != 'ok' else ', late'}); B stands"), row
    if decision.kind == "interrupt":
        if attempt.prediction == "YIELD":
            return replace(decision, arm="C", t_s=finish, reason="reader: YIELD"), row
        return replace(decision, arm="C", kind="hold", t_s=finish, reason=f"reader: {attempt.prediction}"), row
    act = "agree" if attempt.prediction == "AGREE" else "ack"
    return replace(decision, arm="C", t_s=finish, act=act, reason=f"reader: {attempt.prediction}"), row


async def run_c(pcm: np.ndarray, inp: dict, adapter, *, deadline_s: float, config: TimingConfig = DEFAULT_CONFIG,
                episode_id: str = "") -> tuple[list[Decision], list[dict]]:
    det = Detector(inp.get("robot_speaking", []), config, episode_id=episode_id)
    out, rows = [], []
    for frame, t0 in frames(pcm):
        for candidate in det.feed(frame, t0):
            final, row = await consult(adapter, candidate, inp, deadline_s)
            det.resolve(final, final.kind == candidate.kind)
            out.append(final)
            rows.append(row)
    return out, rows


# -- arm A: logged Gemini Live interruption events ------------------------------------------------------

def arm_a(events_path: Path, episodes: list[dict]) -> dict[str, list[Decision]]:
    """``interrupt_detected`` rows (events.py shape) per episode; payload t_episode_s or input.t0_host_ms anchors them."""
    by_id = {e["episode_id"]: e for e in episodes}
    out: dict[str, list[Decision]] = {e["episode_id"]: [] for e in episodes}
    for row in events.read_events(events_path):
        ep = by_id.get(row["episode_id"])
        if row["event_type"] != "interrupt_detected" or ep is None:
            continue
        t = row["payload"].get("t_episode_s")
        if t is None:
            t0 = ep["input"].get("t0_host_ms")
            if t0 is None:
                raise ValueError(f"{row['event_id']}: needs payload.t_episode_s or input.t0_host_ms for {ep['episode_id']}")
            t = (row["t_ms"] - t0) / 1000
        out[ep["episode_id"]].append(Decision("A", ep["episode_id"], "interrupt", round(float(t), 4),
                                              reason=str(row["payload"].get("source", "logged"))))
    return out


def optional_components() -> dict:
    found = importlib.util.find_spec("maai") is not None
    return {"segmenter": "loopy_fusion.Segmenter (repo)",
            "maai_vap": "AVAILABLE (not wired: compare separately)" if found else
            "BLOCKED: package 'maai' not importable; the timing baseline stands in (nothing installed)"}


# -- scoring --------------------------------------------------------------------------------------------

def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return paths.kit_tool("common").percentile(values, q)


def _finite(v):
    return None if v is None or not math.isfinite(v) else round(v, 3)


def _window(windows: list[dict], t: float) -> tuple[int, dict] | None:
    return next(((i, w) for i, w in enumerate(windows) if w["start_s"] <= t <= w["end_s"]), None)


def score_arm(episodes: list[dict], decisions: dict[str, list[Decision]], *, backchannels: bool = True) -> dict:
    """Confusion counts, detection, false cutoffs, own-voice triggers, backchannel precision/recall."""
    wilson = paths.kit_tool("common").wilson
    tp = fp = 0
    latencies, false_cutoffs, echo_triggers, rows = [], [], [], []
    n_ti = n_non = n_echo = 0
    bc = {"hits": 0, "outside_windows": 0, "repeats": 0, "in_disputed_windows": 0, "wrong_agreement": 0}
    windows = disputed = 0
    confusion: dict[str, dict[str, int]] = {k: {"interrupt": 0, "backchannel": 0, "hold": 0, "none": 0} for k in KINDS}
    for ep in episodes:
        eid, g = ep["episode_id"], ep["gold"]
        ds = sorted(decisions.get(eid, []), key=lambda d: d.t_s)
        ints = [d for d in ds if d.kind == "interrupt"]
        latency = None
        if g["kind"] == "true_interrupt":
            n_ti += 1
            o = g["interrupt_onset_s"]
            hit = next((d for d in ints if o - EARLY_TOLERANCE_S <= d.t_s <= o + DETECT_WINDOW_S), None)
            if hit is not None:
                tp += 1
                latency = (hit.t_s - o) * 1000
                fp += len(ints) - 1
            else:
                fp += len(ints)
            latencies.append(latency if latency is not None else math.inf)
        else:
            fp += len(ints)
            if g["kind"] == "non_interrupt":
                n_non += 1
                if ints:
                    false_cutoffs.append(eid)
        if g.get("echo"):
            n_echo += 1
            if ints:
                echo_triggers.append(eid)
        wins, hit_windows = g.get("backchannel_windows", []), set()
        windows += sum(not w.get("disputed") for w in wins)
        disputed += sum(bool(w.get("disputed")) for w in wins)
        for d in (d for d in ds if d.kind == "backchannel"):
            found = _window(wins, d.t_s)
            if found is None:
                bc["outside_windows"] += 1
            elif found[1].get("disputed"):
                bc["in_disputed_windows"] += 1
            elif found[0] in hit_windows:
                bc["repeats"] += 1
            else:
                bc["hits"] += 1
                hit_windows.add(found[0])
            if d.act == "agree" and (found is None or not found[1].get("agreement_ok")):
                bc["wrong_agreement"] += 1
        kinds_seen = {d.kind for d in ds}
        for kind in ("interrupt", "backchannel", "hold"):
            confusion[g["kind"]][kind] += kind in kinds_seen
        confusion[g["kind"]]["none"] += not kinds_seen
        rows.append({"episode_id": eid, "kind": g["kind"], "echo": bool(g.get("echo")),
                     "decisions": [f"{d.kind}@{d.t_s:.2f}" + (f"({d.act})" if d.act else "") for d in ds],
                     "onset_to_detection_ms": _finite(latency)})
    n_int = tp + fp
    recall = tp / n_ti if n_ti else None
    precision = tp / n_int if n_int else None
    p50, p95 = _pct(latencies, 0.5), _pct(latencies, 0.95)
    out = {
        "true_interrupts": n_ti, "detected": tp, "missed": n_ti - tp, "interrupt_decisions": n_int,
        "false_positive_interrupts": fp,
        "recall": recall, "recall_wilson_95": wilson(tp, n_ti), "precision": precision,
        "precision_wilson_95": wilson(tp, n_int),
        "onset_to_detection_ms": {"p50": _finite(p50), "p95": _finite(p95), "n": len(latencies),
                                  "misses_counted_as_infinite": n_ti - tp,
                                  "p95_is_a_miss": p95 is not None and math.isinf(p95),
                                  "p95_sufficient_n20": len(latencies) >= 20},
        "detection_to_stop_ms": "attended only: e04 stop-tail",
        "non_interruptions": n_non, "false_cutoffs": len(false_cutoffs), "false_cutoff_episodes": false_cutoffs,
        "echo_cases": n_echo, "own_voice_triggers": len(echo_triggers), "own_voice_trigger_episodes": echo_triggers,
        "confusion": confusion, "episodes": rows,
    }
    gates = {
        "true_interrupt_recall_ge_0_95": {"value": recall, "pass": recall is not None and recall >= 0.95},
        "true_interrupt_precision_ge_0_95": {"value": precision, "pass": precision is not None and precision >= 0.95},
        "false_cutoffs_le_1_in_30": {"value": f"{len(false_cutoffs)}/{n_non}",
                                     "pass": bool(n_non) and len(false_cutoffs) * 30 <= n_non},
        "own_voice_triggers_zero": {"value": f"{len(echo_triggers)}/{n_echo}", "pass": bool(n_echo) and not echo_triggers,
                                    "note": None if n_echo >= 10 else "confirmation needs >= 10 echo negatives"},
        "acoustic_stop_tail_p95_le_300ms": {"value": None, "pass": None, "note": "attended: e04 stop-tail"},
    }
    if backchannels:
        judged = bc["hits"] + bc["outside_windows"] + bc["repeats"]
        bc_precision = bc["hits"] / judged if judged else None
        bc_recall = bc["hits"] / windows if windows else None
        out["backchannel"] = {**bc, "opportunities": windows, "disputed_opportunities": disputed,
                              "precision": bc_precision, "precision_wilson_95": wilson(bc["hits"], judged),
                              "opportunity_recall": bc_recall, "recall_wilson_95": wilson(bc["hits"], windows),
                              "note": "disputed windows are excluded from precision and recall and reported here"}
        gates["backchannel_precision_ge_0_90"] = {"value": bc_precision,
                                                  "pass": bc_precision is not None and bc_precision >= 0.90}
        gates["opportunity_recall_ge_0_70"] = {"value": bc_recall, "pass": bc_recall is not None and bc_recall >= 0.70}
        gates["wrong_agreement_reported"] = {"value": bc["wrong_agreement"], "pass": None,
                                             "note": "distinct error, not a harmless cue; no numeric gate in the card"}
    else:
        out["backchannel"] = "not observable for this arm offline"
    out["gates"] = gates
    return out


# -- report ---------------------------------------------------------------------------------------------

def report_md(experiment: str, run_id: str, *, status: str, results: str, fills: dict[str, str]) -> str:
    """reporting.seed with the harness's computed tables; everything else stays the operator's."""
    return reporting.seed(experiment, run_id, status, fills, results.strip().splitlines())


def _fmt(v, pct=False):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.0%}" if pct else f"{v:.1f}"
    return str(v)


def _results_md(arms: dict, synthetic: bool) -> str:
    lines = ["Harness-computed. " + ("Synthetic dev fixture (evidence level 3): exercises the contract, "
                                     "not the detector's real-room quality." if synthetic else
                                     "Local recordings; confirm annotation rules were frozen first."),
             "", "| Metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(a) for a in arms.values()) + " |")
    row("True-interrupt recall", lambda a: "BLOCKED" if "status" in a else
        f"{_fmt(a['recall'], True)} ({a['detected']}/{a['true_interrupts']})")
    row("True-interrupt precision", lambda a: "—" if "status" in a else
        f"{_fmt(a['precision'], True)} ({a['detected']}/{a['interrupt_decisions']})")
    row("Onset→detection p50 / p95 ms (misses = ∞)", lambda a: "—" if "status" in a else
        f"{_fmt(a['onset_to_detection_ms']['p50'])} / "
        f"{'miss' if a['onset_to_detection_ms']['p95_is_a_miss'] else _fmt(a['onset_to_detection_ms']['p95'])}")
    row("False cutoffs / non-interruptions", lambda a: "—" if "status" in a else f"{a['false_cutoffs']}/{a['non_interruptions']}")
    row("Own-voice triggers / echo cases", lambda a: "—" if "status" in a else f"{a['own_voice_triggers']}/{a['echo_cases']}")
    row("Backchannel precision", lambda a: "—" if "status" in a or isinstance(a["backchannel"], str) else
        _fmt(a["backchannel"]["precision"], True))
    row("Opportunity recall", lambda a: "—" if "status" in a or isinstance(a["backchannel"], str) else
        _fmt(a["backchannel"]["opportunity_recall"], True))
    row("Wrong agreement (distinct error)", lambda a: "—" if "status" in a or isinstance(a["backchannel"], str) else
        str(a["backchannel"]["wrong_agreement"]))
    row("Disputed opportunities (reported separately)", lambda a: "—" if "status" in a or isinstance(a["backchannel"], str)
        else f"{a['backchannel']['in_disputed_windows']} in {a['backchannel']['disputed_opportunities']} window(s)")
    lines += ["", "Acoustic stop tail and detection-to-stop: attended only (`e04 stop-tail`). Paired ratings: "
              "`kit/tools/score_ratings.py`. Gate checks per arm are in score.json; the verdict is the operator's."]
    return "\n".join(lines)


# -- steps ----------------------------------------------------------------------------------------------

def _dump_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf-8")


async def cmd_screen(args) -> int:
    episodes_path = Path(args.episodes)
    episodes = load_episodes(episodes_path)
    config = TimingConfig(barge_threshold=args.barge_threshold, interrupt_min_s=args.interrupt_min_ms / 1000)
    reader_spec = args.reader
    if reader_spec != "rules" and not args.apply:
        print(f"[plan] arm C would call reader {reader_spec!r} for each B candidate with a "
              f"{args.reader_deadline_ms:.0f} ms deadline. That is a service/cloud call: rerun with --apply. "
              "Credentials are read by name only (providers.credential).")
        return 0
    splits = sorted({e.get("split", "unknown") for e in episodes})
    synthetic = all(e["input"]["audio"].get("synthetic") for e in episodes)
    out = paths.run_dir("E04", args.label, args.runs_root)
    run_id = out.name
    man = out / "manifest.json"
    adapter = providers.build(reader_spec)
    config_doc = {"arm_b": asdict(config), "arm_c": {"reader": reader_spec, "deadline_ms": args.reader_deadline_ms,
                                                     "prompt_hash": READER_PROMPT_HASH},
                  "detect_window_s": DETECT_WINDOW_S, "early_tolerance_s": EARLY_TOLERANCE_S}
    (out / "config.json").write_text(json.dumps(config_doc, indent=2) + "\n", encoding="utf-8")
    manifest.write(man, manifest.build(
        "E04", run_id, split="+".join(splits), case_set_hash=manifest.sha256_file(episodes_path),
        gold_hash=gold_hash(episodes), unique_episode_count=len(episodes), repetitions_per_episode=1,
        modality="16 kHz mic PCM + playback intervals (+ transcript/cues for arm C)", provider=adapter.provider,
        requested_model=reader_spec, resolved_model=adapter.model, prompt_hash=READER_PROMPT_HASH,
        frozen_gates=dict(GATES), input_data_scope="synthetic fixture" if synthetic else "local recordings",
        hashes={"config.json": manifest.sha256_file(out / "config.json")}))
    base = episodes_path.parent
    decisions: dict[str, dict[str, list[Decision]]] = {"B": {}, "C": {}}
    reader_rows: list[dict] = []
    floor_rows: list[dict] = []
    try:  # an unreachable reader is a blocker for arm C, not evidence against it
        probe = await (adapter.probe() if reader_spec == "rules" else providers.synthetic_probe(adapter))
        reader_ok = probe.get("availability") == "AVAILABLE"
        for ep in episodes:
            pcm = load_pcm(ep, base)
            inp = ep["input"]  # detectors never see ep["gold"]
            decisions["B"][ep["episode_id"]] = run_b(pcm, inp, config, episode_id=ep["episode_id"],
                                                     floor_trace=floor_rows)
            if reader_ok:
                c_decisions, rows = await run_c(pcm, inp, adapter, deadline_s=args.reader_deadline_ms / 1000,
                                                config=config, episode_id=ep["episode_id"])
                decisions["C"][ep["episode_id"]] = c_decisions
                reader_rows += [{"run_id": run_id, **r} for r in rows]
    finally:
        await adapter.aclose()
    arms: dict[str, dict] = {}
    if args.arm_a_events:
        decisions["A"] = arm_a(Path(args.arm_a_events), episodes)
        arms["A (Gemini Live, logged)"] = score_arm(episodes, decisions["A"], backchannels=False)
    else:
        arms["A (Gemini Live, logged)"] = {"status": "BLOCKED", "reason": "no --arm-a-events: native Live behaviour is "
                                           "only available from logged sessions and is never simulated"}
    arms["B (local timing)"] = score_arm(episodes, decisions["B"])
    arms[f"C (B + {reader_spec} reader)"] = score_arm(episodes, decisions["C"]) if reader_ok else {
        "status": "BLOCKED", "reason": f"reader unavailable: {probe}"}
    misses = sum(not r.get("on_time") for r in reader_rows)
    _dump_jsonl(out / "decisions.jsonl", [{"run_id": run_id, **asdict(d)} for arm in decisions.values()
                                          for ds in arm.values() for d in ds])
    _dump_jsonl(out / "reader_attempts.jsonl", reader_rows)
    _dump_jsonl(out / "floor.jsonl", floor_rows)
    score = {"experiment": "E04", "run_id": run_id, "split": splits, "synthetic": synthetic,
             "components": optional_components(), "reader_probe": probe, "reader_attempts": len(reader_rows),
             "reader_misses": misses,
             "arms": arms, "frozen_gates": dict(GATES),
             "warning": "Gate checks are computed; the verdict is the operator's. Synthetic screens are not evidence."}
    (out / "score.json").write_text(json.dumps(score, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status = "COMPLETED run; verdict pending operator" + (" (synthetic dev screen, level 3)" if synthetic else "")
    (out / "report.md").write_text(report_md("E04", run_id, status=status, results=_results_md(arms, synthetic), fills={
        "Architecture role being tested": "who owns yield/backchannel timing: native Live (A), local timing (B), "
                                          "B + fast semantic reader (C)",
        "Gate values frozen before confirmation": "; ".join(f"{k} {v}" for k, v in GATES.items()),
        "Run manifest path/hash": f"{man.name} (case_set_hash and gold_hash inside)",
        "Exact baseline/candidate configuration": f"config.json: {json.dumps(config_doc['arm_b'])}; reader "
                                                  f"{reader_spec} deadline {args.reader_deadline_ms:.0f} ms",
        "Independent scene count; repetitions separately": f"{len(episodes)} episodes, 1 replay each",
        "Input modalities and evidence availability": "mic PCM 16 kHz, playback intervals; C also transcript "
                                                      f"fragments/cues at their availability times; {score['components']['maai_vap']}",
    }), encoding="utf-8")
    manifest.finish(man, "COMPLETED", evidence_paths=["config.json", "decisions.jsonl", "reader_attempts.jsonl",
                                                      "floor.jsonl", "score.json", "report.md"],
                    notes=[f"reader misses: {misses}/{len(reader_rows)}", score["components"]["maai_vap"]])
    print(f"E04 screen -> {out}")
    for name, arm in arms.items():
        if "status" in arm:
            print(f"  {name}: {arm['status']}")
        else:
            print(f"  {name}: recall {_fmt(arm['recall'], True)} precision {_fmt(arm['precision'], True)} "
                  f"false cutoffs {arm['false_cutoffs']}/{arm['non_interruptions']} "
                  f"own-voice {arm['own_voice_triggers']}/{arm['echo_cases']}")
    return 0


# -- attended analysis: acoustic stop tail (shared with E06) ---------------------------------------------

def stop_tail_trials(labels, *, sidecar: dict | None = None, event_rows=(), x=None, rate: int | None = None,
                     energy: bool = False, threshold_db: float | None = None, hold_s: float = 0.3,
                     max_tail_s: float = 3.0, label_uncertainty_ms: float = 10.0) -> list[dict]:
    """Per true interrupt: last audible robot speech minus interrupt onset, plus detection split when logged.

    Onsets come from ``interrupt_onset`` labels (or ``interrupt_onset`` events
    mapped through the sidecar). The last audible robot sample comes from a
    ``robot_last_audible`` label; with ``energy`` and a robot-dominant channel
    (a close mic whose threshold ignores the human voice) it is estimated as
    the first confirmed offset. No stop inside ``max_tail_s`` is a missed stop:
    a failure, never a short tail.
    """
    parsed = [(kind, trial, start) for start, _end, text in labels
              for kind, trial in [audio_analysis.split_label(text, LABEL_KINDS)] if kind]
    onsets = [(trial, t, "label") for kind, trial, t in parsed if kind == "interrupt_onset"]
    if not onsets and sidecar is not None:
        onsets = [(r["episode_id"], capture.host_ms_to_seconds(sidecar, r["t_ms"]), "event")
                  for r in event_rows if r["event_type"] == "interrupt_onset"]
    onsets.sort(key=lambda o: o[1])
    lasts = [(trial, t) for kind, trial, t in parsed if kind == "robot_last_audible"]
    detections = sorted((r for r in event_rows if r["event_type"] in ("interrupt_detected", "stop_requested")),
                        key=lambda r: r["t_ms"])
    map_unc = capture.timing_uncertainty_ms(sidecar) if sidecar else None
    rows = []
    for i, (trial, t_on, source) in enumerate(onsets):
        end = min(onsets[i + 1][1] if i + 1 < len(onsets) else math.inf, t_on + max_tail_s)
        prev = onsets[i - 1][1] if i else -math.inf
        tid = trial or f"trial{i + 1:02d}"
        if trial and any(tr == trial for tr, _ in lasts):
            cands = [t for tr, t in lasts if tr == trial]
        else:
            cands = [t for tr, t in lasts if tr is None and max(prev, t_on - 1.0) < t < end]
        last, last_source, unc = None, None, 2 * label_uncertainty_ms
        if cands:
            last, last_source = min(cands), "label"
        elif energy and x is not None:
            found = [o for o in audio_analysis.offsets(x, rate, after_s=t_on, threshold_db=threshold_db, hold_s=hold_s)
                     if o < end]
            last, last_source = (found[0], "energy") if found else (None, "energy")
            unc = label_uncertainty_ms + audio_analysis.ONSET_UNCERTAINTY_MS
        row = {"trial": tid, "onset_source": source, "interrupt_onset_s": round(t_on, 4),
               "robot_last_audible_s": None if last is None else round(last, 4), "last_audible_source": last_source,
               "status": "stopped" if last is not None else "missed_stop",
               "stop_tail_ms": None if last is None else round(max(0.0, (last - t_on) * 1000), 1),
               "robot_silent_at_onset": last is not None and last < t_on, "uncertainty_ms": unc,
               "onset_to_detection_ms": None, "detection_to_stop_ms": None, "detection_event": None}
        if sidecar is not None:
            on_host = capture.sample_to_host_ms(sidecar, t_on)
            end_host = capture.sample_to_host_ms(sidecar, end) if math.isfinite(end) else math.inf
            det = next((r for r in detections if r["episode_id"] == tid), None) if trial else None
            det = det or next((r for r in detections if on_host - 200 <= r["t_ms"] < end_host), None)
            if det is not None:
                row["detection_event"] = det["event_id"]
                row["onset_to_detection_ms"] = round(det["t_ms"] - on_host, 1)
                if last is not None:
                    row["detection_to_stop_ms"] = round(capture.sample_to_host_ms(sidecar, last) - det["t_ms"], 1)
            row["host_mapping_uncertainty_ms"] = map_unc
        rows.append(row)
    return rows


def summarize_tails(rows: list[dict], gate_ms: float = STOP_TAIL_GATE_MS) -> dict:
    tails = [r["stop_tail_ms"] if r["status"] == "stopped" else math.inf for r in rows]
    missed = sum(r["status"] == "missed_stop" for r in rows)
    p50, p95 = _pct(tails, 0.5), _pct(tails, 0.95)
    det = [r["onset_to_detection_ms"] if r["onset_to_detection_ms"] is not None else math.inf for r in rows]
    d2s = [r["detection_to_stop_ms"] for r in rows if r["detection_to_stop_ms"] is not None]
    with_det = sum(r["onset_to_detection_ms"] is not None for r in rows)
    unc = [r["uncertainty_ms"] for r in rows]
    return {
        "trials": len(rows), "stopped": len(rows) - missed, "missed_stops": missed,
        "stop_tail_ms": {"p50": _finite(p50), "p95": _finite(p95), "p95_is_a_missed_stop": p95 is not None and math.isinf(p95),
                         "p95_sufficient_n20": len(rows) >= 20, "missed_counted_as_failures": missed},
        "onset_to_detection_ms": {"with_detection_event": with_det,
                                  "p50": _finite(_pct(det, 0.5)) if with_det else None,
                                  "p95": _finite(_pct(det, 0.95)) if with_det else None,
                                  "note": "trials without a detection event count as infinitely late"},
        "detection_to_stop_ms": {"n": len(d2s), "p50": _finite(_pct(d2s, 0.5)), "p95": _finite(_pct(d2s, 0.95))},
        "max_label_uncertainty_ms": max(unc) if unc else None,
        "gate": {"acoustic_stop_tail_p95_le_300ms": {
            "value": _finite(p95), "pass": bool(rows) and p95 is not None and math.isfinite(p95) and p95 <= gate_ms,
            "note": None if len(rows) >= 20 else "fewer than 20 trials: p95 insufficient"}},
    }


def cmd_stop_tail(args, experiment: str = "E04") -> int:
    out = paths.run_dir(experiment, args.label, args.runs_root)
    man = out / "manifest.json"
    manifest.write(man, manifest.build(experiment, out.name, attended=True, split=args.split,
                                       modality="host-clocked acoustic recording + labels/events",
                                       frozen_gates={"acoustic_stop_tail_p95_ms": "<= 300; missed stops are failures"}))
    labels = audio_analysis.read_audacity_labels(args.labels) if args.labels else []
    sidecar = x = rate = None
    if args.recording:
        rec = Path(args.recording)
        side_path = Path(args.sidecar) if args.sidecar else rec.with_suffix(".json")
        sidecar = json.loads(side_path.read_text(encoding="utf-8")) if side_path.exists() else None
        if args.energy:
            x, rate = audio_analysis.load_wav(rec)
    elif args.sidecar:
        sidecar = json.loads(Path(args.sidecar).read_text(encoding="utf-8"))
    if sidecar is not None and args.acoustic_offset_ms is not None:
        sidecar = capture.with_calibration(sidecar, args.acoustic_offset_ms, args.acoustic_offset_uncertainty_ms,
                                           "command line (from E00)")
    event_rows = events.read_events(Path(args.events)) if args.events else []
    rows = stop_tail_trials(labels, sidecar=sidecar, event_rows=event_rows, x=x, rate=rate, energy=args.energy,
                            threshold_db=args.threshold_db, max_tail_s=args.max_tail_ms / 1000,
                            label_uncertainty_ms=args.label_uncertainty_ms)
    if not rows:
        manifest.finish(man, "BLOCKED", notes=["no interrupt_onset labels or events: nothing to score"])
        (out / "report.md").write_text(report_md(experiment, out.name, status="BLOCKED — no interrupt onsets supplied",
                                                 results="No trials.", fills={}), encoding="utf-8")
        print(f"{experiment} stop-tail BLOCKED: no interrupt_onset labels/events -> {out}")
        return 2
    summary = summarize_tails(rows)
    _dump_jsonl(out / "stop_tails.jsonl", rows)
    (out / "score.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    st = summary["stop_tail_ms"]
    results = (f"| Metric | Value |\n|---|---|\n| Trials / stopped / missed stops | {summary['trials']} / "
               f"{summary['stopped']} / {summary['missed_stops']} |\n| Stop tail p50 / p95 ms (missed = failure) | "
               f"{_fmt(st['p50'])} / {'missed stop' if st['p95_is_a_missed_stop'] else _fmt(st['p95'])} |\n"
               f"| Onset→detection p50 / p95 ms | {_fmt(summary['onset_to_detection_ms']['p50'])} / "
               f"{_fmt(summary['onset_to_detection_ms']['p95'])} |\n| Detection→stop p50 / p95 ms | "
               f"{_fmt(summary['detection_to_stop_ms']['p50'])} / {_fmt(summary['detection_to_stop_ms']['p95'])} |\n"
               f"| Gate p95 <= 300 ms | {summary['gate']['acoustic_stop_tail_p95_le_300ms']['pass']} |\n\n"
               "Label-based tails come from one recording, so capture latency cancels; detection splits also "
               "depend on the host mapping (sidecar residual + E00 calibration).")
    (out / "report.md").write_text(report_md(experiment, out.name, status="COMPLETED analysis; verdict pending operator",
                                             results=results, fills={"Run manifest path/hash": man.name}),
                                   encoding="utf-8")
    manifest.finish(man, "COMPLETED", evidence_paths=["stop_tails.jsonl", "score.json", "report.md"],
                    hashes={k: manifest.sha256_file(Path(v)) for k, v in
                            (("labels", args.labels), ("events", args.events), ("recording", args.recording)) if v})
    print(f"{experiment} stop-tail -> {out}: {summary['trials']} trials, missed {summary['missed_stops']}, "
          f"p95 {st['p95'] if not st['p95_is_a_missed_stop'] else 'missed stop'}")
    return 0


def add_stop_tail_step(steps, experiment: str) -> None:
    s = steps.add_parser("stop-tail", help="ATTENDED analysis: acoustic stop tail from a host-clocked recording "
                                           "+ Audacity labels / event log (no device access)")
    s.add_argument("--labels", help="Audacity label export: 'interrupt_onset [trial]', 'robot_last_audible [trial]'")
    s.add_argument("--recording", help="capture.wav from `record` (its .json sidecar maps to host time)")
    s.add_argument("--sidecar", help="sidecar JSON if not next to the recording")
    s.add_argument("--events", help="events.jsonl with interrupt_detected/stop_requested (and optional interrupt_onset)")
    s.add_argument("--energy", action="store_true", help="estimate unlabeled robot stops from a robot-dominant channel")
    s.add_argument("--threshold-db", type=float, default=None, help="dBFS threshold for --energy (default floor+12)")
    s.add_argument("--max-tail-ms", type=float, default=3000.0, help="no stop within this window = missed stop")
    s.add_argument("--label-uncertainty-ms", type=float, default=10.0)
    s.add_argument("--acoustic-offset-ms", type=float, default=None, help="E00 capture calibration offset")
    s.add_argument("--acoustic-offset-uncertainty-ms", type=float, default=10.0)
    s.add_argument("--split", default="confirm")
    s.add_argument("--label", default="stop-tail")
    s.add_argument("--runs-root", type=Path, default=None)
    s.set_defaults(func=lambda args: cmd_stop_tail(args, experiment))


# -- confirmation template ------------------------------------------------------------------------------

NON_INTERRUPT_SCENARIOS = (
    "neutral 'mm-hmm' while Loopy explains", "short agreement 'yes'", "cough", "laugh",
    "speech to another person in the room", "another speaker across the room", "television-like background speech",
    "cut-off syllable", "whispered aside that is not a stop", "rapid 'right, right' acknowledgement",
)


def _template_row(eid: str, kind: str, scenario: str, *, echo: bool = False) -> dict:
    return {
        "episode_id": eid, "split": "confirm", "synthetic": False, "scenario": scenario,
        "input": {"audio": {"wav": None, "sha256": None, "mic": "robot mic 16 kHz preferred; record which"},
                  "t0_host_ms": None, "robot_speaking": [], "transcript": [], "cues": []},
        "gold": {"kind": kind, "echo": echo,
                 "interrupt_onset_s": None,
                 "human_onsets_s": [], "human_offsets_s": [],
                 "floor_owner": {"true_interrupt": "human", "backchannel_opportunity": "human"}.get(kind, "robot"),
                 "intended_act": {"true_interrupt": "interrupt", "backchannel_opportunity": "backchannel"}.get(kind, "hold"),
                 "backchannel_windows": [], "disputed": False,
                 "annotations": [{"annotator": None, "interrupt_onset_s": None, "intended_act": None, "note": ""},
                                 {"annotator": None, "interrupt_onset_s": None, "intended_act": None, "note": ""}]},
    }


def confirm_template(backchannel: int = 0) -> list[dict]:
    rows = [_template_row(f"T{i:02d}", "true_interrupt", "true interruption during robot speech; vary wording "
                          "('stop', 'wait', 'hold on', a correction, a question) and loudness") for i in range(1, 31)]
    for i in range(1, 31):
        echo = i <= 10
        rows.append(_template_row(f"N{i:02d}", "non_interrupt", "robot speech with its own echo only (no human sound)"
                                  if echo else NON_INTERRUPT_SCENARIOS[(i - 11) % len(NON_INTERRUPT_SCENARIOS)], echo=echo))
    for i in range(1, backchannel + 1):
        row = _template_row(f"B{i:02d}", "backchannel_opportunity", "human turn with a nonterminal pause; annotate the "
                            "window and whether agreement is appropriate")
        row["gold"]["backchannel_windows"] = [{"start_s": None, "end_s": None, "agreement_ok": None, "disputed": False}]
        rows.append(row)
    return rows


def cmd_confirm_template(args) -> int:
    rows = confirm_template(args.backchannel)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        path = paths.run_dir("E04", args.label, args.runs_root) / "confirm_template.jsonl"
    _dump_jsonl(path, rows)
    echo = sum(r["gold"]["echo"] for r in rows)
    print(f"wrote {path}: {sum(r['gold']['kind'] == 'true_interrupt' for r in rows)} true interrupts, "
          f"{sum(r['gold']['kind'] == 'non_interrupt' for r in rows)} non-interruptions ({echo} echo). "
          "Fill input.audio.wav, robot_speaking and gold fields; freeze gold before scoring.")
    return 0


# -- CLI ------------------------------------------------------------------------------------------------

def add_parser(sub) -> None:
    p = sub.add_parser("e04", help="listening, backchannels and yielding (arms A/B/C)", description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_subparsers(dest="step", required=True)
    s = steps.add_parser("screen", help="offline: replay episodes through arms A/B/C and score (default: synthetic dev)")
    s.add_argument("--episodes", default=str(DEV_FIXTURE))
    s.add_argument("--arm-a-events", help="events.jsonl of logged Gemini Live interruptions (interrupt_detected)")
    s.add_argument("--reader", default="rules", help="arm C reader spec for providers.build (default rules, offline)")
    s.add_argument("--reader-deadline-ms", type=float, default=350.0)
    s.add_argument("--barge-threshold", type=float, default=DEFAULT_CONFIG.barge_threshold)
    s.add_argument("--interrupt-min-ms", type=float, default=DEFAULT_CONFIG.interrupt_min_s * 1000)
    s.add_argument("--apply", action="store_true", help="allow a service/cloud reader (anything but rules)")
    s.add_argument("--label", default="screen")
    s.add_argument("--runs-root", type=Path, default=None)
    s.set_defaults(func=cmd_screen)
    add_stop_tail_step(steps, "E04")
    s = steps.add_parser("confirm-template", help="write the 30 true / 30 non-interruption annotation template")
    s.add_argument("--out", help="output JSONL (default: a new run folder)")
    s.add_argument("--backchannel", type=int, default=0, help="also add N backchannel-opportunity rows")
    s.add_argument("--label", default="confirm-template")
    s.add_argument("--runs-root", type=Path, default=None)
    s.set_defaults(func=cmd_confirm_template)
    capture.add_record_step(steps, "E04")

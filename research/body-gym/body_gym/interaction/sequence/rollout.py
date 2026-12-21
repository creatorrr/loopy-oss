"""Drive the production body arbiter on a virtual clock with a single, simulated 50 Hz writer."""

import argparse
import asyncio
import json
import time
from dataclasses import astuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from loopy.motion.body import Pose
from loopy.motion.body_policy import BodyPolicy
from loopy.motion.reach import WriterCheck
from loopy.runtime.runtime import Scope

from ..evaluate import label
from ..panel import CHECKPOINT, NEUTRAL, initial, mac_worker, request
from ..runtime import knots
from .linkage import controls, initialized
from .scenes import catalog
from .spline import checked

CAMERA = np.zeros((180, 320, 3), np.uint8)
MAC = Path("/mnt/mac/Users") / Path.home().name / "loopy-body-gym" / CHECKPOINT
GATED = {
    "hold-trained",
    "hold-short",
    "hold-long",
    "hold-fixed",
    "hold-adaptive",
    "recovery",
    "resolved",
    "settle",
    "phrase",
    "reflection",
    "closed",
    "word",
    "tempo",
    "repair",
    "revise",
    "style",
    "shared",
    "context",
    "context40",
    "focus",
    "focus-public",
    "expressive",
    "pickup",
    "vivid",
    "boundary",
    "late",
    "deliberate",
    "paired",
    "paired-pause",
    "phrasing",
    "phrasing-pause",
    "inflection",
    "inflection-pause",
    "webrtc",
}
MIXED = GATED | {"mixed", "stoppable", "clause"}


class ReplayWorker:
    uses_listener_tone = uses_conversation = uses_direction = uses_words = True
    uses_phrases = uses_visual_interest = uses_room_impact = uses_celebration = True
    uses_social_gestures = True
    wave_reader = wave_camera = None

    def __init__(self, proc):
        self.proc = proc
        self.speech_clock = json.loads((MAC / "speech-clock.json").read_bytes())

    def call(self, obs):
        d = dict(obs, tracking_face=True)
        if getattr(self.driver.extra, "arm", "") in (
            "context",
            "context40",
            "focus",
            "expressive",
        ):
            d["sequence_context"] = True
        self.pickup = False
        if getattr(self.driver.extra, "pickup", False):
            from .pickup import request as earlier

            self.pickup = earlier(self.driver, obs)
            if self.pickup:
                d["sequence_pickup"] = True
        self.recheck = False
        if getattr(self.driver.extra, "recheck", False):
            from .correction import request as check_prefix

            self.recheck = check_prefix(self.driver.extra, self.driver, obs)
            if self.recheck:
                d["sequence_recheck"] = True
        self.late_read = False
        if getattr(self.driver.extra, "late_read", False):
            from .brief import fresh

            self.late_read = fresh(self.driver, obs, early=self.driver.extra.early_read)
            if self.late_read:
                self.driver.woken.add(obs["playback_turn"])
                d["sequence_late_read"] = True
        self.independent_clause = bool(
            self.driver.extra is not None
            and self.driver.extra.new_evidence(self.driver, obs)
        )
        if self.independent_clause:
            d.update(playback_prior_words="", playback_previous_gesture="")
        if (
            self.driver.extra is not None
            and self.driver.extra.normalize
            and d.get("playback_words")
        ):
            # Preserve the original clock, phrase offsets, interior spaces and tags.
            # Only the text presented to the Gemma readout is canonicalized.
            d["playback_words"] = d["playback_words"].rstrip()
        room, own, rgb = [d.pop(k) for k in ("audio", "own_audio", "rgb")]
        action = request(self.proc, d, room, own, rgb)
        self.style = action.pop("sequence_style", None)
        return action

    async def predict(self, obs):
        driver = self.driver
        t = driver.tick
        start = time.monotonic()
        action = self.call(obs)
        elapsed = time.monotonic() - start
        event = dict(
            t=t,
            ms=round(elapsed * 1000, 2),
            action=action,
            start=t + driver.delay,
            phrase=obs.get("playback_phrase"),
            tail=obs.get("playback_words_tail", False),
            remaining=obs["remaining"][0],
            listener_age=obs.get("listener_turn_age"),
        )
        if driver.extra is not None:
            if getattr(self, "style", None):
                event["speech_style"] = self.style
            if getattr(driver, "next_boundary", None) == t:
                event["boundary"] = True
            if getattr(self, "pickup", False):
                event["pickup"] = True
            if getattr(self, "recheck", False):
                event["recheck"] = True
            if getattr(self, "late_read", False):
                event["late_read"] = True
            if getattr(self, "independent_clause", False):
                event["independent_clause"] = True
            action = driver.extra.before(driver, obs, action, event)
        driver.events.append(event)
        driver.advance(driver.delay)
        if driver.extra is not None:
            if (
                driver.extra.early_read
                and event.get("late_read")
                and action.get("playback_gesture")
            ):
                from .brief import confirm

                confirm(driver, obs, event)
            action = driver.extra.handover(driver, obs, event, action)
        return dict(action)


class Simulator:
    def __init__(
        self,
        worker,
        scene,
        *,
        delay=6,
        span=None,
        extra=None,
        quarter_second=False,
        speech_gestures=None,
    ):
        self.worker = worker
        worker.driver = self
        self.scene = scene
        self.extra = extra
        self.delay = delay
        self.span = span
        self.quarter_second = quarter_second
        self.tick = 0
        self.events = []
        self.woken = set()
        self.endings = set()
        self.pickups = set()
        self.previous_tick = self.next_boundary = -1
        self.w = initialized(Pose(*NEUTRAL))
        self.w.motion.reach = WriterCheck("refined")
        self.w.motion.now = 1.0
        scope = Scope(1, 0)
        host = SimpleNamespace(
            clock=self.now,
            outputs=SimpleNamespace(motion_ready=True),
            motion=self.w.motion,
            connection_mode="simulator",
            runtime=SimpleNamespace(
                is_current=lambda s: s == scope, snapshot=SimpleNamespace(scope=scope)
            ),
        )
        # Older source pins predate the Play setting.
        options = (
            {} if speech_gestures is None else {"speech_gestures": speech_gestures}
        )
        self.body = b = BodyPolicy(
            host, worker, lambda: self.w.measured, camera_fps=4, **options
        )
        b.scope = scope
        if scene.direct_marks:
            # The streaming synthesizer already supplies word-end times.
            # A second application of the provider's learned clock would double the delay.
            b.marked_playback.timing = None
        o = initial()
        b.personality = o["system"]
        b.modes = o["modes"]
        b.instruction = o["instruction"]
        b.affect = o["affect"]
        b.issued = self.now() - 5
        self.w.motion.body_policy = b
        self.commands = [astuple(self.w.motion.pose)]
        self.poses = [astuple(self.w.measured)]
        self.controls = [controls(self.w)]
        self.voice_until = -1
        self.recent = []
        self.timeline = []
        self.hold = False
        for i, (first, n, marks) in enumerate(scene.speaker):
            key = scene.key + "-" + str(i)
            clock = b.marked_playback
            clock.schedule(key, 1 + first / 50, round(n * clock.rate / 16000))
            received = 0
            words = ""
            for ev in marks:
                due = first + int(np.ceil(50 * ev["since_first_audio_s"]))
                samples = round(ev["audio_received_s"] * clock.rate)
                words += ev["text"]
                self.timeline.append((due, key, samples - received, words))
                received = samples
        self.timeline.sort(key=lambda x: x[0])
        self.capture()

    def now(self):
        return 1 + self.tick / 50

    def capture(self):
        b = self.body
        now = self.now()
        if self.tick % 12 == 0:
            b.frames.append((now, CAMERA, astuple(self.w.measured)))
        if self.scene.cut == self.tick:
            b.interrupt_playback()
            if self.extra is not None:
                self.extra.interrupt(self)
        if self.scene.hold and self.scene.hold[0] == self.tick:
            b.clear_plan()
            b.hold_until = 1 + self.scene.hold[1] / 50
            b.playback_revision += 1
            self.hold = True
            if self.extra is not None:
                self.extra.interrupt(self)
        if self.scene.hold and self.scene.hold[1] == self.tick:
            self.hold = False
        while self.timeline and self.timeline[0][0] <= self.tick:
            _, key, n, words = self.timeline.pop(0)
            if self.scene.cut is None or self.tick < self.scene.cut:
                b.marked_playback.receive(key, 2 * n)
                b.marked_playback.words(key, words)

    def advance(self, n, *, between_predictions=False):
        for _ in range(n):
            if self.tick >= len(self.scene.pair) // 320:
                break
            x = self.scene.pair[self.tick * 320 : (self.tick + 1) * 320]
            b = self.body
            if self.extra is not None:
                self.extra.on_tick(self, x)
            self.tick += 1
            now = self.now()
            b.offer_audio(
                SimpleNamespace(
                    sequence=self.tick,
                    captured_at=now,
                    pcm=np.rint(np.clip(x[:, 0] * 32768, -32768, 32767))
                    .astype("<i2")
                    .tobytes(),
                )
            )
            b.playback.append((now - 0.02, x[:, 1]))
            if np.sqrt(np.mean(x[:, 0] ** 2)) > 0.006:
                self.voice_until = self.tick + 10
            b.offer_direction(0.0, self.tick <= self.voice_until)
            self.capture()
            self.w.step(now)
            self.commands.append(astuple(self.w.motion.pose))
            self.poses.append(astuple(self.w.measured))
            self.controls.append(controls(self.w))
            if between_predictions:
                from .brief import boundary, wake

                if wake(self) or (self.extra.boundary and boundary(self)):
                    break
                if self.extra.pickup:
                    from .pickup import wake as earlier

                    if earlier(self):
                        break

    async def play(self):
        b = self.body
        end = len(self.scene.pair) // 320
        step = 0
        while self.tick < end:
            start = self.tick
            self.previous_tick = start
            period = 12 + step % 2 if self.quarter_second else 12
            step += 1
            before = b.admitted, b.discarded, b.rejected
            narration = getattr(b, "narration_beats", 0)
            length = len(self.events)
            if self.extra is not None and self.extra.carry:
                self.extra.continue_phrase(self)
            await b.decide()
            if len(self.events) > length:
                event = self.events[-1]
                if b.admitted > before[0]:
                    event["status"] = "admitted"
                    event["duration"] = len(b.samples) - 1
                    event["source"] = b.last_plan_source
                    if getattr(b, "narration_beats", 0) > narration:
                        event["decision"] = b.last_narration
                    if self.span and (
                        label(event["action"])
                        or "celebration_phase" in event["action"]
                        or "origin" in event
                    ):
                        path = np.array([astuple(p) for p in b.samples])
                        previous = ([self.commands[0]] * 3 + self.commands)[-4:-1]
                        mark = time.perf_counter()
                        chosen = checked
                        if (
                            self.extra is not None
                            and self.extra.stoppable
                            and "origin" in event
                        ):
                            if self.extra.phrasing:
                                from .continuous import checked as chosen
                            else:
                                from .brake import checked as chosen
                        try:
                            y, source = chosen(
                                path,
                                b.plan,
                                self.w.motion.pose,
                                self.w.motion.reach,
                                self.span,
                                previous,
                            )
                        except ValueError as exc:
                            # No sample has been emitted. A path that cannot
                            # pass both checks is withheld and counted.
                            if chosen is checked:
                                raise
                            b.clear_plan()
                            self.extra.reset()
                            event.update(status="rejected", reason=f"shape-{exc}")
                            self.advance(max(1, period - (self.tick - start)))
                            continue
                        event["shape_ms"] = round(
                            (time.perf_counter() - mark) * 1000, 3
                        )
                        assert np.array_equal(path[knots(b.plan)], y[knots(b.plan)])
                        b.samples = tuple(Pose(*row) for row in y)
                        event["shape"] = source
                    if self.extra is not None:
                        self.extra.accepted(self, event)
                elif b.rejected > before[2]:
                    event.update(status="rejected", reason=b.last_rejection)
                elif b.discarded > before[1]:
                    event["status"] = "stale"
                else:
                    event["status"] = "continue"
            if self.extra is not None:
                self.extra.idle(self)
                if self.extra.pickup and self.tick < start + period:
                    from .pickup import wake as earlier

                    if earlier(self):
                        # The signature is consumed in ReplayWorker.call. Even a
                        # skipped query advances the simulated clock below.
                        self.advance(1)
                        continue
                if self.extra.boundary and self.tick < start + period:
                    from .brief import boundary

                    if boundary(self):
                        continue
            self.advance(
                max(1, period - (self.tick - start)),
                between_predictions=getattr(self.extra, "early_read", False),
            )
        result = dict(
            id=self.scene.key,
            role=self.scene.role,
            target=self.scene.target,
            cue=self.scene.cue,
            cut=self.scene.cut,
            hold=self.scene.hold,
            onset=self.scene.onset,
            events=self.events,
            delay=self.delay,
            frames=self.tick,
            cadence_ms=250 if self.quarter_second else 240,
        )
        if self.extra is not None:
            result["extra"] = self.extra.summary()
        return result


def serialize(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def ticks(panel, delay=None):
    expected = {
        "story-quarter": 6,
        "story-120": 6,
        "story-200": 10,
        "story-360": 18,
        "brief-200": 10,
        "brief-360": 18,
    }.get(panel)
    if expected is not None and delay not in (None, expected):
        raise ValueError("Story delay must match its panel")
    if delay is not None and delay < 1:
        raise ValueError("Need a positive delay")
    return expected or delay or 6


def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    if args.mix and (args.readout or any(a not in MIXED for a in args.arms)):
        raise ValueError("Invalid readout for arm")
    if "clause" in args.arms and len(args.arms) > 1:
        raise ValueError("Use a single clause overlay")
    if not args.mix and MIXED.intersection(args.arms):
        raise ValueError("Missing mixed readout")
    paired = bool(GATED.intersection(args.arms))
    if paired and len(args.arms) > 1:
        raise ValueError("Use one shared readout overlay")
    if args.arms[0] in ("focus", "expressive", "pickup", "vivid"):
        name = "focus"
    elif args.arms[0] in ("shared", "context", "context40"):
        name = "shared"
    elif paired:
        name = "paired-pause" if args.arms[0].endswith("-pause") else "paired"
    elif "clause" in args.arms:
        name = "clause"
    else:
        name = "mix" if args.mix else "readout"
    overlay = f"loopy-data/experiments/{args.root.name}/" + name
    if args.readout and any(a in ("v62", "smooth", "gestures") for a in args.arms):
        raise ValueError("Use unmodified v62 for the baseline")
    if not args.readout and any(a in ("words", "trim") for a in args.arms):
        raise ValueError("Missing readout")
    launch = mac_worker
    if args.synthetic_host:
        from functools import partial

        from .forward import synthetic_worker

        launch = partial(
            synthetic_worker,
            args.synthetic_host,
            args.root,
            args.panels,
            gpu=args.synthetic_gpu,
        )
    with launch(
        *([overlay] if args.readout or args.mix else []), paired=paired
    ) as proc:
        try:
            if proc.stdout.readline() != b"READY\n":
                raise RuntimeError("Mac v62 failed to start")
            print("ready", time.monotonic() - start, flush=True)
            worker = ReplayWorker(proc)
            for arm in args.arms:
                for panel in args.panels:
                    delay = ticks(panel, args.delay)
                    output = args.root / panel / arm
                    output.mkdir(exist_ok=True, parents=True)
                    for scene in catalog(panel, args.root, arm):
                        path = output / (scene.key + ".json")
                        if path.is_file():
                            previous = json.loads(path.read_bytes())
                            if (
                                previous["id"] != scene.key
                                or previous.get("forward", "mac")
                                != ("cuda" if args.synthetic_host else "mac")
                                or previous["frames"] * 320 != len(scene.pair)
                                or previous["delay"] != delay
                                or not path.with_suffix(".npz").is_file()
                            ):
                                raise ValueError(
                                    f"Cannot resume a different replay at {path}"
                                )
                            continue
                        extra = None
                        if arm not in ("v62", "smooth", "words"):
                            from .perform import Performer

                            extra = Performer(args.root, arm)
                        sim = Simulator(
                            worker,
                            scene,
                            delay=delay,
                            quarter_second=panel == "story-quarter",
                            span=None if arm in ("v62", "words") else 4,
                            extra=extra,
                        )
                        result = asyncio.run(sim.play())
                        result["forward"] = "cuda" if args.synthetic_host else "mac"
                        result["readout"] = name if args.mix else args.readout
                        actions = [
                            (e["start"], label(e["action"]), e["status"])
                            for e in result["events"]
                            if e["action"]["count"]
                        ]
                        np.savez_compressed(
                            path.with_suffix(".npz"),
                            controls=sim.controls,
                            measured=sim.poses,
                            commands=sim.commands,
                        )
                        draft = path.with_suffix(".writing")
                        draft.write_text(
                            json.dumps(result, default=serialize, allow_nan=False)
                        )
                        draft.replace(path)
                        print(
                            panel,
                            arm,
                            scene.key,
                            round(time.monotonic() - start, 1),
                            actions,
                            flush=True,
                        )
        finally:
            proc.stdin.close()
            proc.wait(timeout=60)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--arms", nargs="+", default=["v62"])
    p.add_argument("--panels", nargs="+", default=["review"])
    p.add_argument("--delay", type=int, help="Proposal delay in 20 ms ticks")
    p.add_argument("--readout", action="store_true")
    p.add_argument("--mix", action="store_true")
    p.add_argument("--synthetic-gpu", type=int, default=0, choices=range(4))
    p.add_argument("--synthetic-host", help="Optional SSH host for synthetic data only")
    run(p.parse_args())

"""Rehearse ownership changes in the actual 50 Hz loop with frozen worker replies.

The room is simulated, including camera exposures. A forced cut suppresses all
subsequent worker replies. This isolates revocation of the trajectory in flight.
"""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from loopy.motion.body_policy import empty_plan
from loopy.perception.attention import Attention, Candidate, GazeFollower, Observation
from loopy.perception.face_movement import FaceMovement
from loopy.perception.mirror_session import MirrorSession, ResponsiveTilt

from ..sequence.play_replay import Recorded
from ..sequence.rollout import Simulator
from . import answer, finals, second
from .report import accent


class Switch(Recorded):
    speech_director = True

    def call(self, obs):
        t = self.driver.tick
        if self.driver.scene.cut is not None and t >= self.driver.scene.cut:
            return empty_plan(9)
        if self.driver.scene.hold and t >= self.driver.scene.hold[0]:
            return empty_plan(9)
        return super().call(obs)


class Camera(Simulator):
    def __init__(self, root, worker, scene, kind, window):
        self.kind = kind
        self.window = window
        self.log = []
        super().__init__(worker, scene, delay=6, speech_gestures="auto")
        self.body.host.connection_mode = "network"
        m = self.w.motion
        m.tracking = m.expression.tracking = True
        m.attention = Attention(responsive=True, conversational=True)
        m.gaze_follower = GazeFollower(max_speed=42, responsive=True)
        m.face_movement = FaceMovement(mirror_distance=True)
        m.puppy_tilt = ResponsiveTilt("mirror")
        m.mirror_session = MirrorSession.load(root / worker.camera_model / "policy.npz")
        self.observe()

    def observe(self):
        visible = self.window[0] <= self.tick < self.window[1]
        kind = self.kind if visible else "rest"
        angle = 21.0 if kind in ("tilt", "crowd") else 0.0
        scale = 1.33 if kind == "lean" else 1.0
        w, h = 0.2 * scale, 0.28 * scale
        item = Candidate(0.5 - 0.5 * w, 0.5 - 0.5 * h, w, h, 0.95, 0.0, 0.0, angle)
        choices = (item, replace(item, x=0.08)) if kind == "crowd" else (item,)
        self.w.motion.observation = Observation(self.tick, self.now(), choices)

    def capture(self):
        super().capture()
        if self.tick and self.tick % 12 == 0:
            self.observe()

    def advance(self, n, *, between_predictions=False):
        for _ in range(n):
            if self.tick >= len(self.scene.pair) // 320:
                break
            m = self.w.motion
            tilts = m.puppy_tilt.responses
            exposures = m.mirror_session.frames
            super().advance(1, between_predictions=between_predictions)
            self.log.append(
                dict(
                    t=self.tick,
                    free=self.body.can_follow_face(self.now()),
                    trigger=m.puppy_tilt.responses > tilts,
                    lean=m.mirror_session.lean,
                    exposed=m.mirror_session.frames > exposures,
                    offset=m.face_movement.offset,
                    performance=self.body.speech_performance is not None,
                    phase=m.puppy_tilt.phase,
                )
            )


def film(root, src, record, mode, kind, focus):
    at = focus["start"]
    pad = 120 if mode == "before" else 0
    hold = cut = None
    pair = np.pad(src.pair, ((pad * 320, 0), (0, 0)))
    if mode.startswith("hold") or mode.startswith("cut"):
        when = at + (-3 if mode.endswith("pending") else 18)
        pair = pair[: (when + 85) * 320]
        if mode.startswith("cut"):
            cut = when
            pair[when * 320 :, 1] = 0.0
        else:
            hold = (when, len(pair) // 320 + 1)
        window = (when, when + 72)
    elif mode == "before":
        window = (48, 132)
    elif mode == "under":
        window = (at + 1, at + min(focus["duration"], 76))
    elif mode == "after":
        end = len(pair) // 320
        window = (end + 12, end + 105)
        pair = np.pad(pair, ((0, 152 * 320), (0, 0)))
    else:
        raise ValueError(mode)
    scene = replace(
        src,
        pair=pair,
        speaker=[(t + pad, n, words) for t, n, words in src.speaker],
        cut=cut,
        hold=hold,
    )
    worker = Switch(record)
    worker.finish_response = record.get("finish_response", False)
    worker.camera_model = record.get("camera_model", "anchored")
    worker.actions = {t + pad: e for t, e in worker.actions.items()}
    sim = Camera(root, worker, scene, kind, window)
    result = asyncio.run(sim.play())
    times = [e["start"] for e in result["events"] if accent(e)]
    trace = sim.log
    invalid = [
        r["t"]
        for r in trace
        if not r["free"]
        and (
            r["trigger"]
            or r["lean"]
            or r["exposed"]
            or r["phase"] != "waiting"
            or abs(r["offset"]) > 1e-5
        )
    ]
    stop = cut if cut is not None else hold[0] if hold else len(trace) + 1
    late = [r["t"] for r in trace if r["t"] >= stop and r["performance"]]
    stale = [e["t"] for e in result["events"] if e["status"] == "stale"]
    data = np.array(sim.poses)
    if not np.isfinite(data).all():
        raise ValueError("Invalid simulated pose")
    return dict(
        id=src.key,
        case=mode,
        sensor=kind,
        stop=stop,
        window=window,
        actions=times,
        expected=at + pad,
        stale=stale,
        triggers=[x["t"] for x in trace if x["trigger"]],
        lean=next((r["t"] for r in trace if r["lean"]), None),
        locked=sum(not r["free"] for r in trace),
        invalid=invalid,
        late=late,
        late_admitted=[t for t in times if t >= stop],
        max_roll=float(abs(data[:, 0]).max()),
        max_x_mm=float(abs(data[:, 6]).max() * 1000),
    )


def run(root, arm="reply", smoke=False):
    results = []
    for panel, module, ids in [
        ("encore", second, (0, 6, 12, 13)),
        ("answer", answer, (0, 2, 6, 8)),
        *([("finals", finals, (0, 5, 6, 7, 8, 9, 10))] if arm == "finished" else []),
    ]:
        for scene in module.scenes(root):
            if scene.key not in {f"{panel}-{k:02d}-0" for k in ids}:
                continue
            record = json.loads(
                (root / panel / arm / (scene.key + ".json")).read_bytes()
            )
            record["camera_model"] = (
                "calibrated"
                if arm in ("evidence", "aligned", "finished")
                else "anchored"
            )
            events = [e for e in record["events"] if accent(e)]
            if not events:
                continue
            for mode in (
                "before",
                "under",
                "hold-pending",
                "hold-active",
                "cut-pending",
                "cut-active",
                "after",
            ):
                focus = events[0] if mode in ("before", "under") else events[-1]
                kinds = (
                    ("tilt", "lean", "crowd")
                    if mode in ("before", "after")
                    else ("tilt", "lean")
                )
                for kind in kinds:
                    r = film(root, scene, record, mode, kind, focus)
                    results.append(r)
                    print(
                        r["id"],
                        mode,
                        kind,
                        r["actions"],
                        r["triggers"],
                        r["lean"],
                        r["locked"],
                        *(len(r[k]) for k in ("invalid", "late", "late_admitted")),
                        flush=True,
                    )
            if smoke:
                return
    (root / (arm + "-ownership.json")).write_text(json.dumps(results, indent=2))
    if not results or any(
        r["invalid"] or r["late"] or r["late_admitted"] for r in results
    ):
        raise ValueError("Investigate ownership failures")
    for kind in ("tilt", "lean"):
        field = "triggers" if kind == "tilt" else "lean"
        if not any(
            r[field] for r in results if r["sensor"] == kind and r["case"] == "before"
        ):
            raise ValueError(f"Missing {kind} positive control")
    if any(r["triggers"] or r["lean"] for r in results if r["sensor"] == "crowd"):
        raise ValueError("Multiple faces triggered motion")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--arm", default="reply")
    p.add_argument("--smoke", action="store_true")
    run(**vars(p.parse_args()))

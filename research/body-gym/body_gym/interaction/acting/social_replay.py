"""Paired camera replays through the app trackers, without motors or images."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from loopy.motion.body import Pose
from loopy.perception.attention import Candidate
from loopy.perception.face_movement import FaceMovement
from loopy.perception.mirror_policy import MirrorPolicy
from loopy.perception.mirror_session import MirrorSession, ResponsiveTilt
from loopy.perception.puppy_tilt import PuppyTilt

from .social_data import schedule


def candidate(take, frame):
    if frame.value is None:
        return None
    s = frame.value
    w = 0.19 * math.exp(s.width or 0.0)
    h = 0.28 * math.exp(s.height or 0.0)
    return Candidate(
        0.0 if frame.clipped else 0.5 - w * 0.5,
        0.5 - h * 0.5,
        w,
        h,
        s.confidence,
        0.0,
        0.0,
        None if s.angle is None else take.neutral + s.angle,
    )


def track(
    take,
    policy=None,
    *,
    direction="mirror",
    trace=False,
    timing=None,
    fit_tilt=None,
    origin=None,
    accepted=None,
):
    learned = policy is not None
    tilt = ResponsiveTilt(direction) if learned else PuppyTilt(direction)
    session = MirrorSession(policy) if learned else None
    movement = FaceMovement(mirror_distance=True)
    frames = take.frames
    index = 0
    current = None
    stamp = -10.0
    begin = [[], []]
    directions = [[], []]
    gesture = []
    pose = origin or Pose()
    peak = [0.0, 0.0]
    finish = [None, None]
    lean_on = 0
    ears = []
    started = []
    samples = []
    stale = 0
    for tick in range(round(take.duration * 50)):
        now = tick / 50
        while index < len(frames) and frames[index].at <= now:
            frame = frames[index]
            if frame.value is not None:
                stamp = frame.value.stamp
            current = candidate(take, frame)
            index += 1
        visible = current is not None and 0 <= now - stamp < 0.35
        if visible:
            movement.observe(current, stamp)
        before = tilt.responses
        if take.occupied(now):
            if session:
                session.reset()
            movement.release()
            tilt.reset()
            target = pose
        else:
            if session:
                new = visible and stamp > session.last
                if new and timing is not None:
                    start = perf_counter_ns()
                session.update(
                    now,
                    current if visible else None,
                    stamp,
                    tilt,
                    movement,
                    listening=take.listening,
                    talking=take.talking,
                )
                if new and timing is not None:
                    timing.append((perf_counter_ns() - start) / 1e6)
            target = tilt.step(
                now,
                pose,
                current if visible else None,
                stamp,
                allowed=True,
                fit_tilt=fit_tilt,
            )
            target = movement.lean(
                now,
                0.02,
                target,
                visible=visible and tilt.phase == "waiting",
                direction=session.lean if session else None,
            )
        if tilt.responses > before:
            if accepted is not None:
                accepted(now, tilt, session)
            begin[0].append(now)
            directions[0].append(int(math.copysign(1, tilt.roll)))
            if not visible:
                stale += 1
        if max(abs(target.right), abs(target.left)) > 0.25 and len(ears) < len(
            begin[0]
        ):
            ears.append(now)
        if abs(target.roll) > 0.25 and len(started) < len(begin[0]):
            started.append(now)
        mm = 1000.0 * target.x
        if abs(mm) > 0.5 and lean_on * mm <= 0.0:
            lean_on = int(math.copysign(1, mm))
            begin[1].append(now)
            directions[1].append(lean_on)
            if not visible:
                stale += 1
        if abs(mm) < 0.1:
            lean_on = 0
        for j, x in enumerate((target.roll, mm)):
            peak[j] = max(peak[j], abs(x))
            if abs(x) > 0.25:
                finish[j] = now
        if trace:
            samples.append(
                [
                    now,
                    target.roll,
                    mm,
                    target.right,
                    target.left,
                    current.tilt - take.neutral
                    if visible and current.tilt is not None
                    else None,
                    (current.width / 0.19 - 1) * 100 if visible else None,
                    tilt.phase,
                    target.pitch,
                ]
            )
    for i in range(2):
        expected = take.invite[i]
        desired = take.sign * (-1 if direction == "opposite" and i == 0 else 1)
        hits = [
            t
            for t, d in zip(begin[i], directions[i], strict=True)
            if expected and take.start <= t <= take.end and d == desired
        ]
        wrong = sum(d != desired for d in directions[i]) if expected else 0
        gesture.append(
            dict(
                expected=expected,
                got=bool(hits),
                starts=begin[i],
                directions=directions[i],
                repeated=max(0, len(begin[i]) - 1),
                wrong=wrong,
                false=len(begin[i]) - len(hits),
                peak=round(peak[i], 3),
                delay=round(hits[0] - take.start, 4) if hits else None,
                release=round(finish[i] - take.end, 4)
                if hits and finish[i] is not None
                else None,
            )
        )
    return dict(gestures=gesture, stale=stale, ear=ears, roll=started, samples=samples)


def middle(xs):
    return round(float(np.median(xs)), 4) if xs else None


def summary(rows, arm):
    out = dict(n=len(rows), stale=sum(row[arm]["stale"] for row in rows))
    for i, name in enumerate(("tilt", "lean")):
        g = [r[arm]["gestures"][i] for r in rows]
        out[name] = dict(
            invited=sum(x["expected"] for x in g),
            hit=sum(x["got"] for x in g),
            other_starts=sum(x["false"] for x in g),
            wrong=sum(x["wrong"] for x in g),
            repeated=sum(x["repeated"] for x in g),
            hit_lag=middle([x["delay"] for x in g if x["got"]]),
            return_after_end=middle(
                [x["release"] for x in g if x["release"] is not None]
            ),
            peak=middle([x["peak"] for x in g if x["got"]]),
        )
        if i == 0:
            for k in ("ear", "roll"):
                out[name][k] = middle(
                    [
                        r[arm][k][0] - r["start"]
                        for r in rows
                        if r[arm]["gestures"][0]["got"] and r[arm][k]
                    ]
                )
    out["quiet"] = sum(not any(g["expected"] for g in r[arm]["gestures"]) for r in rows)
    out["false_quiet"] = sum(
        not any(g["expected"] for g in r[arm]["gestures"])
        and any(g["starts"] for g in r[arm]["gestures"])
        for r in rows
    )
    return out


def summarize(rows):
    result = {a: summary(rows, a) for a in ("reference", "model")}
    result["paired"] = {}
    for i, name in enumerate(("tilt", "lean")):
        matched = [
            (r["reference"]["gestures"][i], r["model"]["gestures"][i])
            for r in rows
            if r["reference"]["gestures"][i]["got"] and r["model"]["gestures"][i]["got"]
        ]
        result["paired"][name] = dict(
            n=len(matched),
            delay_difference=middle([y["delay"] - x["delay"] for x, y in matched]),
        )
    return result


def compare(root, split, n, tag, folder_name="social"):
    folder = root / folder_name
    policy = MirrorPolicy(folder / "policy.npz")
    times = []
    rows = []
    for i, take in enumerate(schedule(split, n)):
        direction = "opposite" if (i // 20) % 3 == 1 else "mirror"
        r = dict(
            i=i,
            kind=take.kind,
            start=take.start,
            end=take.end,
            rate=take.rate,
            size=take.magnitude,
            talking=take.talking,
            listening=take.listening,
            orientation=direction,
            reference=track(take, direction=direction),
            model=track(take, policy, direction=direction, timing=times),
        )
        rows.append(r)
        if i % 250 == 0:
            print("paired", i)
    report = summarize(rows)
    print("events", report)
    report.update(
        latency=dict(
            n=len(times),
            p50_ms=float(np.median(times)),
            p95_ms=float(np.percentile(times, 95)),
        ),
        groups={
            k: summarize([r for r in rows if r["kind"] == k])
            for k in sorted({r["kind"] for r in rows})
        },
        rate4=summarize([r for r in rows if r["rate"] == 4.0]),
        talking=summarize([r for r in rows if r["talking"]]),
        opposite=summarize([r for r in rows if r["orientation"] == "opposite"]),
    )
    (folder / (tag + "-events.json")).write_text(json.dumps(rows))
    (folder / (tag + ".json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=1600)
    p.add_argument("--tag", default="test")
    p.add_argument("--folder-name", default="social")
    compare(**vars(p.parse_args()))

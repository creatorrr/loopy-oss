"""Paired first-proposal simulation. Replay v62's own worker decisions from panel.py."""

import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from body_gym.controller import Writer, body_matrix
from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals

from .attention import state
from .panel import BASE, NEUTRAL, audio, cases
from .runtime import Trial, jerk
from .shape import SCALE

ARMS = ("v62", "A", "curve", "B", "AB")
TAGS = {
    "yes": "nod",
    "no": "shake",
    "unsure": "uncertain",
    "curiosity": "delivery-curiosity",
    "disappointment": "delivery-disappointment",
    "delight": "delivery-delight",
}


def label(a):
    g = a.get("playback_gesture", a.get("listener_tone"))
    return "delivery-delight" if g == "delivery-pleased" else g


def stream(c, x):
    two = np.zeros((len(x), 2), np.float32)
    two[:, int(c["role"] == "own")] = x
    return two


def trace(path, packet, cut=None):
    """Use precisely the validated references with the gym's 50 Hz writer and linkage."""
    w = Writer(asdict(Pose(*path[0])), goal_type=ConversationalGoals)
    w.submit(packet)
    if w.remaining != len(path) - 1:
        raise ValueError("schedule mismatch")
    w.queue = iter(asdict(Pose(*row)) for row in path[1:])
    measured = [path[0]]
    controls = []
    for i in range(len(path) + 12):
        if i == cut:
            w.cancel()
        p = w.measured
        h = body_matrix(p)
        h[2, 3] += w.z
        yaw = np.deg2rad(p.body)
        arms = w.kin.inverse_kinematics(h.tolist(), yaw)
        controls.append([yaw, *arms, *np.deg2rad([-p.right, -p.left])])
        measured.append(w.step((i + 1) * 0.02))
    if not np.isfinite(controls).all():
        raise ValueError("nonfinite actuator controls")
    return np.array(measured), np.array(controls)


def step(trial, pair, end, action, hold=False, revoked=False):
    trial.reset()
    k = 0
    for j in range(0, end, 3840):
        stop = min(j + 3840, end)
        sample = pair[j:stop]
        room, own = np.sqrt(np.mean(sample**2, axis=0)) > 0.006
        sensors = state((0, 0), (0, 0), [1.0, float(room), 0.0], (0.0, 0.0), own, False)
        trial.observe(sample, sensors)
        k = stop
    assert k == end
    return trial.gate(action, held=hold, revoked=revoked)


def evaluate(out, arms=ARMS):
    torch.set_num_threads(1)
    workers = {
        r["id"]: r
        for r in map(json.loads, (out / "worker.jsonl").read_text().splitlines())
    }
    catalog = list(cases())
    assert len(workers) == len(catalog) == 77
    rules = {k: Trial(out / "trial", k) for k in arms}
    room = [audio(c)[round(c["on"] * 16000) :] for c in catalog if c["role"] == "room"]
    prefix = {
        r["text"]: r["label"]
        for f in sorted((BASE / "loopy-speech-commit-v13/prefix/test").glob("*.json"))
        for r in json.loads(f.read_text())["rows"]
    }
    results = []
    (out / "traces").mkdir(exist_ok=True)
    for idx, c in enumerate(catalog):
        key = c["id"]
        x = audio(c)
        pair = stream(c, x)
        h = workers[key]["history"]
        a = h[-1]["action"] if h else {"count": 0}
        t = h[-1]["t"] if h else 0.0
        end = min(len(pair), round(t * 16000))
        desired = (
            prefix["".join(r["text"] for r in c["events"]).strip()]
            if c["role"] == "own"
            else c["label"]
        )
        target = TAGS.get(desired, desired)
        expected = target not in ("wait", "quiet")
        res = dict(
            id=key,
            role=c["role"],
            expected=expected,
            scripted=c["expected"],
            target=target,
            act=label(a),
            start=t,
            arms={},
        )
        for name, trial in rules.items():
            action = dict(started=False)
            res["arms"][name] = action
            if not a["count"] or label(a) is None:
                continue
            at = time.perf_counter()
            action["decision"] = step(trial, pair, end, a)
            if action["decision"] != "pass":
                continue
            try:
                path, b, info = trial.proposal(a, Pose(*NEUTRAL), Pose(*NEUTRAL))
            except ValueError as exc:
                action["rejection"] = str(exc)
                continue
            ms = (time.perf_counter() - at) * 1000
            y, ctrl = trace(path, b)
            action.update(
                started=True,
                correct=expected and label(a) == target,
                generation_ms=ms,
                source=info["source"],
                attempts=info["attempts"],
                jerk=jerk(path),
                measured_jerk=jerk(y),
                amp=float(np.linalg.norm((y - y[0]) / SCALE)),
                visible=bool(
                    np.any(
                        abs(y - y[0])
                        > np.array([2.5, 2.5, 3, 3, 6, 6, 0.003, 0.003, 0.003])
                    )
                ),
            )
            np.savez_compressed(
                out / "traces" / (key + "-" + name + ".npz"),
                path=path,
                measured=y,
                controls=ctrl,
            )
            if name in ("AB", "AB5", "v62"):
                assert step(trial, pair, end, a, hold=True) == "cancel"
                assert step(trial, pair, end, a, revoked=True) == "cancel"
                k = min(12, len(path) // 2)
                stopped, ctrl2 = trace(path, b, cut=k)
                action["cancelled"] = bool(np.ptp(ctrl2[k + 1 :], axis=0).max() < 1e-5)
                if c["role"] == "own":
                    noisy = pair.copy()
                    sample = room[idx % len(room)]
                    overlap = min(end, 9600, len(sample))
                    noisy[end - overlap : end, 0] = sample[:overlap]
                    action["overlap"] = step(trial, noisy, end, a)
        results.append(res)
        if idx % 10 == 0:
            print(idx, key, flush=True)
    (out / "audit.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return results


def summarize(results, arms=ARMS):
    summary = {}
    for arm in arms:
        pairs = [(r, r["arms"][arm]) for r in results]
        ok = [(r, x) for r, x in pairs if x["started"]]
        match = [(r["arms"]["v62"], x) for r, x in ok if r["arms"]["v62"]["started"]]
        summary[arm] = dict(
            positives=sum(r["expected"] for r, _ in pairs),
            negative=sum(not r["expected"] for r, _ in pairs),
            started=len(ok),
            correct=sum(x["correct"] for r, x in ok),
            visible=sum(x["visible"] for r, x in ok),
            false=sum(not r["expected"] for r, x in ok),
            script_false=sum(not r["scripted"] for r, x in ok),
            deferred=sum(x.get("decision") == "defer" for r, x in pairs),
            rejected=sum("rejection" in x for r, x in pairs),
            source=dict(Counter(x["source"] for r, x in ok)),
            cancellation_checks=sum("cancelled" in x for r, x in ok),
            cancel_failure=sum(not x.get("cancelled", True) for r, x in ok),
            overlap=dict(Counter(x["overlap"] for r, x in ok if "overlap" in x)),
            ratios={
                m: float(np.median([x[m] / b[m] for b, x in match if b[m] > 1e-7]))
                if match
                else None
                for m in ["amp", "jerk", "measured_jerk"]
            },
        )
    return summary


if __name__ == "__main__":
    path = Path(sys.argv[1])
    result = summarize(evaluate(path))
    (path / "paired.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)

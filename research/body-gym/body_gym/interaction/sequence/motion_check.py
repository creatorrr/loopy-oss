"""Choose span with archived training motions, then replay the chosen arm on separate sets."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.reach import WriterCheck

from ..panel import BASE, NEUTRAL
from ..runtime import jerk, knots, rehearse
from ..shape import SCALE
from .linkage import motor_jerk, replay
from .spline import checked, smooth


def cases(path):
    for p in sorted(path.glob("*/episode.json")):
        d = json.loads(p.read_bytes())
        for s in d["steps"]:
            if s["action"]["count"]:
                yield (
                    p.parent.name + "-" + str(s["tick"]),
                    Pose(*s["observation"]["state"]),
                    s["action"],
                )


def pilot(parent):
    approved = {
        r["id"]
        for r in json.loads((parent / "audit.json").read_text())
        if r["arms"]["v62"]["started"]
    }
    for d in map(json.loads, (parent / "worker.jsonl").read_text().splitlines()):
        if d["id"] in approved:
            yield d["id"], Pose(*NEUTRAL), d["history"][-1]["action"]


def summarize(rows):
    ok = [r for r in rows if "jerk" in r]
    metrics = {}
    for key in [
        "jerk",
        "writer",
        "command",
        "servo",
        "amplitude",
        "deviation",
        "peak",
        "overshoot",
    ]:
        if not ok or key not in ok[0]:
            continue
        vals = [r[key] for r in ok]
        metrics[key] = [
            round(float(n), 5) for n in np.percentile(vals, [5, 50, 95, 100])
        ]
    return dict(
        n=len(rows),
        eligible=len(ok),
        sources=dict(Counter(r["source"] for r in rows)),
        quantiles=metrics,
    )


def norm(x):
    return np.linalg.norm((x - x[0]) / SCALE)


def compare(x, y, p):
    k = knots(p)
    assert np.array_equal(x[k], y[k])
    for t, end in zip(k[1::2], k[2::2], strict=True):
        assert np.array_equal(x[t : end + 1], y[t : end + 1])
    return dict(
        jerk=jerk(y) / jerk(x),
        amplitude=norm(y) / norm(x),
        deviation=np.linalg.norm((x - y) / SCALE) / norm(x),
        peak=float(np.max(abs(y - y[0]) / SCALE) / np.max(abs(x - x[0]) / SCALE)),
        overshoot=float(np.max(np.abs(y - np.clip(y, x.min(0), x.max(0))) / SCALE)),
    )


def evaluate(panel, spans, full=True, *, conversation=False, options=None):
    out = {span: [] for span in spans}
    check = WriterCheck("refined")
    for key, pose, a in panel:
        try:
            x, b = rehearse(a, pose, pose, check)
            if jerk(x) < 1e-6 or norm(x) < 1e-4:
                raise ValueError("still")
        except ValueError as exc:
            for span in spans:
                out[span].append(dict(key=key, source="base-" + str(exc)))
            continue
        if full:
            ref_cmd, ref, ref_mot = replay(x, b, conversation=conversation)
        for span in spans:
            if span in ("writer", "projected"):
                from .writer_curve import checked as pick

                y, source = pick(x, b, pose, check, **(options or {}))
            elif full:
                y, source = checked(x, b, pose, check, span)
            else:
                y, source = smooth(x, b, span), "candidate"
            info = compare(x, y, b)
            if full:
                command, measured, motors = replay(y, b, conversation=conversation)
                info["command"] = jerk(command) / jerk(ref_cmd)
                info["servo"] = motor_jerk(motors) / motor_jerk(ref_mot)
                info["writer"] = jerk(measured) / jerk(ref)
                info["amplitude"] = norm(measured) / norm(ref)
            out[span].append(dict(key=key, source=source, **info))
    return out


def run(out, prior, conversation=False, adaptive=False, projected=False):
    out.mkdir(parents=True, exist_ok=True)
    clips = BASE / "loopy-new-emotions-v61/episodes"
    gym = BASE / "body-gym-conversation-v1/dataset/corpus"
    # Choose on the training gestures under a shape loss penalty.
    trials = evaluate(
        cases(clips / "train"), [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0], False
    )
    scores = {
        span: np.median(
            [r["jerk"] + 1.25 * r["deviation"] for r in rows if "jerk" in r]
        )
        for span, rows in trials.items()
    }
    selected = "writer" if adaptive else min(scores, key=scores.get)
    options = None
    if projected:
        if not conversation:
            raise ValueError("Use the conversation writer for command projections")
        selected = "projected"
        options = json.loads((out / "selection.json").read_bytes())["args"]
    print("selected", selected, scores, flush=True)
    s = dict(span=selected, scores=scores, conversation=conversation, sets={})
    (out / "span.json").write_text(json.dumps(s, indent=2))
    for name, panel in [
        ("archive", pilot(prior)),
        ("anne-development", cases(clips / "validation")),
        ("anne-test", cases(clips / "test")),
        ("gym-test", cases(gym / "test")),
    ]:
        rows = evaluate(panel, [selected], conversation=conversation, options=options)[
            selected
        ]
        s["sets"][name] = summarize(rows)
        print(name, s["sets"][name], flush=True)
        (out / ("motion-" + name + ".json")).write_text(
            json.dumps(rows, indent=2, allow_nan=False)
        )
        (out / "motion.json").write_text(json.dumps(s, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        "--conversation" in sys.argv,
        "--adaptive" in sys.argv,
        "--projected" in sys.argv,
    )

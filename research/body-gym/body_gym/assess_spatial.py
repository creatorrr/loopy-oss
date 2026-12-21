"""Measure paired spatial and shake behavior on fresh held-out curriculum seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from .curriculum import Lesson, setup
from .evaluate_curriculum import gesture_metrics
from .spatial_corrections import REPEATS, specs


def assess(root, bakes, split, reports):
    curves = json.loads((root / "design.json").read_bytes())["teacher"]["curves"]
    tests = [ep for i in range(REPEATS[split]) for ep in specs(split, i)]
    reference = {}
    for ep in tests:
        if ep["correction_task"] != "shake":
            continue
        env = setup(bakes, ep)
        try:
            lesson = Lesson(env, ep, curves)
            steps = []
            for _ in range(30):
                lesson.update()
                obs = env.observe()
                _, _, _, _, receipt = env.step(lesson.action(obs))
                steps.append(dict(receipt=receipt, observation=obs))
            reference[ep["index"]] = dict(**ep, steps=steps)
        finally:
            env.close()
    metrics = {}
    for path in reports:
        records = json.loads((path / "summary.json").read_bytes())[split]
        assert [r["index"] for r in records] == [ep["index"] for ep in tests]
        shakes = []
        plans = []
        hits = []
        rest = []
        trials = []
        paired = {}
        for ep, r in zip(tests, records, strict=True):
            assert r["seed"] == ep["seed"]
            if r["task"] == "shake":
                shakes.append(
                    gesture_metrics(reference[ep["index"]], np.asarray(r["measured"]))
                )
                plans.append(r["plans"])
                continue
            scores = []
            for i, (side, p) in enumerate(zip(r["side"], r["measured"], strict=True)):
                if i < 1 or side is None or side != r["side"][i - 1]:
                    continue
                right, left = p[4:6]
                if side:
                    hit = (
                        (left >= 20 and abs(right) < 15)
                        if side == 1
                        else (right <= -20 and abs(left) < 15)
                    )
                    hits.append(hit)
                    scores.append(hit)
                else:
                    rest.append(abs(left) < 15 and abs(right) < 15)
            trials.append(
                dict(index=r["index"], speech_steps=len(scores), hits=sum(scores))
            )
            paired[r["index"]] = bool(scores) and np.mean(scores) >= 0.5
        pairs = [v and paired[i + 1] for i, v in paired.items() if i % 2 == 0]
        metrics[path.name] = dict(
            shakes=len(shakes),
            shake_pass=sum(x["matched_motion"] for x in shakes),
            shake_plans_per_episode=float(np.mean(plans)),
            shake_rmse=float(
                np.mean([x["trajectory_rmse_tolerances"] for x in shakes])
            ),
            speech_side_correct=sum(hits),
            speech_side_steps=len(hits),
            relaxed=sum(rest),
            relax_steps=len(rest),
            mirrored_pairs_pass=int(sum(pairs)),
            pairs=len(pairs),
            sound_trials=trials,
        )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "bakes", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    a = p.parse_args()
    result = assess(a.corpus, a.bakes, "test", a.reports)
    a.out.write_text(json.dumps(result, indent=2))
    for name, r in result.items():
        print(name, {k: v for k, v in r.items() if k != "sound_trials"})

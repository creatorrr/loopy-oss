#!/usr/bin/env python3
"""Aggregate paired ratings by scene, not by individual rating count."""
import argparse
import statistics
from collections import defaultdict
from common import dump, number, read_jsonl, wilson

DIMENSIONS = ("appropriateness", "naturalness", "coherence", "responsiveness")


def score_ratings(path):
    scenes = defaultdict(list)
    seen = set()
    for row in read_jsonl(path):
        if not all(isinstance(row.get(k), str) and row[k] for k in ("scene_id", "rater_id")):
            raise ValueError("scene_id and rater_id required")
        key = row["scene_id"], row["rater_id"]
        if key in seen:
            raise ValueError(f"duplicate scene/rater {key}")
        seen.add(key)
        if row.get("preference") not in {"baseline", "candidate", "tie"}:
            raise ValueError(f"{key}: invalid preference")
        for arm in ("baseline", "candidate"):
            if set(row.get(arm, {})) != set(DIMENSIONS):
                raise ValueError(f"{key}: incomplete dimensions for {arm}")
            for dimension in DIMENSIONS:
                v = number(row[arm][dimension], f"{key}.{arm}.{dimension}", minimum=1)
                if v > 5:
                    raise ValueError(f"{key}: rating above 5")
        scenes[row["scene_id"]].append(row)
    averaged = []
    for sid, rows in sorted(scenes.items()):
        votes = sum((r["preference"] == "candidate")-(r["preference"] == "baseline") for r in rows)
        item = {"scene_id": sid, "raters": len(rows), "preference": "candidate" if votes > 0 else "baseline" if votes < 0 else "tie"}
        for arm in ("baseline", "candidate"):
            item[arm] = {d: statistics.mean(r[arm][d] for r in rows) for d in DIMENSIONS}
        averaged.append(item)
    wins = sum(s["preference"] == "candidate" for s in averaged)
    losses = sum(s["preference"] == "baseline" for s in averaged)
    non_tied = wins+losses
    deltas = {d: statistics.mean(s["candidate"][d]-s["baseline"][d] for s in averaged) for d in DIMENSIONS}
    medians = {d: statistics.median(s["candidate"][d] for s in averaged) for d in DIMENSIONS}
    checks = {"at_least_12_scenes": len(averaged) >= 12,
              "at_least_two_raters_each": all(s["raters"] >= 2 for s in averaged),
              "at_least_10_non_tied_scenes": non_tied >= 10,
              "candidate_preference_at_least_0_70": bool(non_tied and wins/non_tied >= .7),
              "mean_naturalness_gain_at_least_0_5": deltas["naturalness"] >= .5,
              "no_other_mean_drop_over_0_25": all(deltas[d] >= -.25 for d in DIMENSIONS if d != "naturalness")}
    return {"scene_count": len(averaged), "rating_count": len(seen),
            "candidate_preferred_scenes": wins, "baseline_preferred_scenes": losses,
            "tied_scenes": len(averaged)-non_tied, "non_tied_scenes": non_tied,
            "candidate_preference_rate": wins/non_tied if non_tied else None,
            "preference_wilson_95": wilson(wins, non_tied),
            "mean_scene_deltas": deltas, "candidate_median_scene_scores": medians,
            "provisional_improvement_checks": checks, "provisional_improvement_gate": all(checks.values()),
            "e08_absolute_rating_gate": all(m >= 4 for m in medians.values()),
            "physical_and_freshness_gates": "MANUAL; NOT TESTED BY THIS SCRIPT",
            "warning": "Scenes, not individual ratings, are the analysis units. Familiar-rater results do not establish population preference. Synthetic example ratings are not evidence.",
            "scenes": averaged}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ratings")
    p.add_argument("--out")
    args = p.parse_args()
    try:
        report = score_ratings(args.ratings)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))
    output = dump(report, args.out)
    if args.out:
        print(f"Wrote {args.out}; {report['scene_count']} scenes. Physical/freshness gates remain manual.")
    else:
        print(output, end="")

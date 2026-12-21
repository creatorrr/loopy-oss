"""Summarize a complete frozen pilot; never select on held-out outcomes."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    summary = json.loads((args.data / "summary.json").read_text())
    if not summary["complete"]:
        raise SystemExit("Refusing to publish an incomplete pilot")
    recipes = [json.loads(s) for s in (args.data / "recipes.jsonl").read_text().splitlines()]
    scores = [json.loads(s) for s in (args.data / "scores.jsonl").read_text().splitlines()]
    by_key = {(r["id"], r["origin"], r["candidate"], r["seed"]): r for r in scores}
    diagnostics = {}
    for arm, key in (("baseline", None), ("selected", "selected_candidate"), ("safety_only", "safety_candidate")):
        rs = []
        for c in summary["comparisons"]:
            candidate = c[key] if key else 0
            rs.extend(by_key.get((c["id"], c["origin"], candidate, s)) for s in (303, 404))
        total = len(rs)
        present = [r for r in rs if r is not None]
        diagnostics[arm] = dict(total=total, missing=total-len(present),
            raw_shell_clear=sum(r["raw"]["min_gap_mm"] >= 3-1e-6 for r in present)/total,
            raw_within_slew=sum(r["raw"]["max_slew_ratio"] <= 1.001 for r in present)/total,
            raw_within_pose_limits=sum(r["raw"]["max_limit_ratio"] <= 1+1e-6 for r in present)/total,
            raw_ik_valid=sum(r["raw"]["ik_failed_frames"] == 0 for r in present)/total,
            emitted_shell_clear=sum(r["played"]["min_gap_mm"] >= 3-1e-6 for r in present)/total,
            emitted_ik_valid=sum(r["played"]["ik_failed_frames"] == 0 for r in present)/total,
            median_head_distortion_deg=float(np.median([r["head_distortion_deg"] for r in present])),
            p95_head_distortion_deg=float(np.percentile([r["head_distortion_deg"] for r in present], 95)),
            mean_raw_safety_severity=float(np.mean([r["raw"]["severity"] for r in present])))
    # Correlated states/seeds/wordings stay together by family in this exploratory CI.
    rng = np.random.default_rng(81)
    intervals = {}
    families = sorted(summary["by_family"])
    for metric in ("useful_safe", "safe", "semantic"):
        deltas = np.array([summary["by_family"][f]["selected"][metric] - summary["by_family"][f]["baseline"][metric] for f in families])
        samples = deltas[rng.integers(0, len(deltas), size=(10000, len(deltas)))].mean(1)
        intervals[metric] = dict(delta=float(deltas.mean()), interval95=np.percentile(samples, [2.5, 97.5]).tolist(), clusters=len(families))
    counts = Counter(c["selected_candidate"] for c in summary["comparisons"])
    unique = {p: len({r["recipe"] for r in recipes if r["id"] == p and r["valid"]}) for p in sorted({r["id"] for r in recipes})}
    result = dict(summary=summary, diagnostics=diagnostics, paired_family_bootstrap=intervals,
                  selected_candidate_counts=dict(counts), unique_recipes_per_prompt=unique,
                  source_artifacts=str(args.data), recipe_seconds=sum(r["seconds"] for r in recipes),
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.data / "recipes.jsonl", args.data / "scores.jsonl", args.data / "manifest.json"]})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    def pct(x):
        return f"{100*x:.1f}%"
    lines = ["# Candidate selection: offline results", "", "Complete pilot: 30 prompts, 8 candidates, 8 settled origins, 2 selection seeds and 2 held-out seeds.",
             "", "No robot was used. 'Safe' below means passing this modeled check, not physical safety.", "",
             "| Held-out metric | Greedy | Selected for useful + safe | Selected for safety only |", "|---|---:|---:|---:|"]
    for key, label in [("safe", "Authored and emitted paths pass all modeled checks"), ("semantic", "Played motion passes gesture predicate"), ("useful_safe", "Useful gesture and modeled-safe paths"), ("emitted_safe", "Emitted path passes all modeled checks"), ("lagged_clear", "Emitted path passes delayed-body clearance stress")]:
        lines.append("| " + label + " | " + " | ".join(pct(summary["overall"][a][key]) for a in ("baseline", "selected", "safety_only")) + " |")
    lines += ["", "Each arm contains 480 held-out outcomes: 30 prompts x 8 origins x 2 evaluation seeds. These are correlated outcomes, not 480 independent tasks.",
              "", "Held-out oracle useful-and-safe coverage: " + pct(summary["overall"]["oracle_useful_safe"]) + ". This chooses the best recipe per prompt/origin using both evaluation seeds and is diagnostic only.",
              "", "## Interpretation", "",
              "Selection improves the tested policy, but the small gap to the hindsight oracle suggests that this eight-recipe pool contains few fully acceptable choices. This is evidence about this pool and protocol, not a ceiling on a trained policy.",
              "Near-perfect IK validity alongside poor shell clearance shows why the local clearance check supplies a different training signal. The controller makes all emitted paths pass the primary modeled checks, often by substantially changing the motion. Rewarding only that guarded output would conceal most upstream violations.",
              "The delayed-body stress result is much worse than the primary emitted-path result. Neither result establishes physical safety; the stress check is a fixed 250 ms body delay, not a full servo-history or dynamics simulation.",
              "For a follow-up training experiment, these results favor state-conditioned examples, feasible gesture targets, and graded violation/distortion penalties before relying on a sparse all-checks-pass reward. Safety-only selection also loses gesture success relative to joint selection, so task success needs its own signal. No training method was tested here.",
              "", "## Failure breakdown", "", "| Authored path check | Greedy pass | Selected pass | Safety-only pass |", "|---|---:|---:|---:|"]
    for key in ("raw_shell_clear", "raw_within_slew", "raw_within_pose_limits", "raw_ik_valid"):
        lines.append("| " + key + " | " + " | ".join(pct(diagnostics[a][key]) for a in ("baseline", "selected", "safety_only")) + " |")
    lines += ["", "## By starting pose", "", "| Origin | Greedy useful + safe | Selected useful + safe | Greedy gesture | Selected gesture |", "|---|---:|---:|---:|---:|"]
    for origin, item in summary["by_origin"].items():
        lines.append(f'| {origin} | {pct(item["baseline"]["useful_safe"])} | {pct(item["selected"]["useful_safe"])} | {pct(item["baseline"]["semantic"])} | {pct(item["selected"]["semantic"])} |')
    lines += ["", "## By gesture family", "", "| Family | Greedy useful + safe | Selected useful + safe | Greedy gesture | Selected gesture |", "|---|---:|---:|---:|---:|"]
    for family, item in summary["by_family"].items():
        lines.append(f'| {family} | {pct(item["baseline"]["useful_safe"])} | {pct(item["selected"]["useful_safe"])} | {pct(item["baseline"]["semantic"])} | {pct(item["selected"]["semantic"])} |')
    lines += ["", "## Uncertainty", "", "Exploratory 95% bootstrap intervals for selected minus greedy, clustered by all ten gesture families (all origins, seeds and paraphrases stay together):", ""]
    for metric, item in intervals.items():
        lo, hi = item["interval95"]
        lines.append(f'- {metric}: {100*item["delta"]:+.1f} percentage points [{100*lo:+.1f}, {100*hi:+.1f}].')
    lines += ["", "## Scope and limitations", "",
              "- The eight candidates are actual 4B model completions: greedy plus seven samples. No retry or repair; invalid outputs count as failure.",
              "- This evaluates state-dependent selection from a state-independent policy. It does not test state-prompting, SFT or RL.",
              "- Both selectors choose using seeds 101/202 only; every reported outcome uses seeds 303/404. Seeds are paired across candidates. Random mirroring is disabled, timing/amplitude/antenna jitter remains.",
              "- Primary checks cover the anchored, faded intended path and actual controller output at 50 Hz, plus a one-second tail: worst-case clearance >=3 mm, pitch cap, pose limits, SLEW limits, analytical IK. No amplitude fitting, speed reduction or antenna retargeting is applied.",
              "- Gesture success uses the pre-existing kinematic predicates; this is not human-rated expression quality. Useful additionally requires both authored and played predicates and duration <=8 s.",
              "- Some fixed predicates are incompatible with some starting poses: look_down and sleepy require at least 10 degrees more downward pitch, which cannot fit below the 17-degree cap from a +10-degree origin. These cases remain in the frozen denominator. A training task should make target feasibility state-dependent; the present pass rates are not estimates of failure on arbitrary feasible requests.",
              "- Delayed-body clearance is separately reported; it is not part of the selection reward. Servo history under the opt-in refined model, cancellation, moving starts, full dynamics and physical overload are outside this pilot.",
              "- Zero modeled violations cannot establish zero mechanical failures. The table is calibrated from earlier recordings, not newly calibrated hardware.",
              "- The GPU run used BF16 Transformers on native MPS, no MTP or FP8. This is not a serving benchmark; inference and CPU scoring overlapped.", "",
              "## Artifacts", "", f"Raw recipes, all motion JSONs, per-trajectory scores, package freeze and manifests: `{args.data}`.",
              "Compact per-case results and hashes: `results.json`. Reproduction code and frozen protocol are alongside this report.", ""]
    (args.out / "results.md").write_text("\n".join(lines))
    print(json.dumps(dict(diagnostics=diagnostics, intervals=intervals, unique_recipes=unique), indent=2))


if __name__ == "__main__":
    main()

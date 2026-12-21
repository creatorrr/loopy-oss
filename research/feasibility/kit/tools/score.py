#!/usr/bin/env python3
"""Score complete E01 result groups. No API, network, device or key access."""
import argparse
from collections import defaultdict
from pathlib import Path

from common import dump, number, percentile, read_jsonl, unique, wilson


def validate_cases(cases, gold):
    if set(cases) != set(gold):
        raise ValueError("case/gold IDs differ")
    for cid, case in cases.items():
        number(case["deadline_ms"], f"{cid}.deadline_ms", minimum=1)
        options = case.get("input", {}).get("options")
        if not isinstance(options, dict) or len(options) < 2:
            raise ValueError(f"{cid}: at least two options required")
        if not all(isinstance(k, str) and isinstance(v, str) and k and v for k, v in options.items()):
            raise ValueError(f"{cid}: option keys and meanings must be nonempty strings")
        acceptable = gold[cid].get("acceptable_choices")
        if not isinstance(acceptable, list) or not acceptable or not set(acceptable) <= set(options):
            raise ValueError(f"{cid}: invalid gold choices")
        if not set(case.get("abstain_choices", [])) <= set(options):
            raise ValueError(f"{cid}: invalid abstain choices")
        if not isinstance(case.get("category"), str) or not isinstance(case.get("split"), str):
            raise ValueError(f"{cid}: category/split required")


def evaluate(row, case, gold):
    cid = row["case_id"]
    status = row.get("status")
    if status not in {"ok", "timeout", "error", "invalid"}:
        raise ValueError(f"{cid}: unknown terminal status")
    if type(row.get("schema_valid")) is not bool:
        raise ValueError(f"{cid}: schema_valid must be boolean")
    prediction = row.get("prediction")
    if prediction is not None and not isinstance(prediction, str):
        raise ValueError(f"{cid}: prediction must be string or null")
    start = number(row.get("t_evidence_ready_ms"), f"{cid}.t_evidence_ready_ms")
    end = number(row.get("t_terminal_ms"), f"{cid}.t_terminal_ms")
    sent = row.get("t_request_sent_ms")
    if sent is None:
        if status != "error":
            raise ValueError(f"{cid}: only a pre-send error may omit request timestamp")
    else:
        number(sent, f"{cid}.t_request_sent_ms")
        if not start <= sent <= end:
            raise ValueError(f"{cid}: timestamps out of order")
    if end < start:
        raise ValueError(f"{cid}: negative duration")
    retry = row.get("retry_count")
    if type(retry) is not int or retry < 0:
        raise ValueError(f"{cid}: retry_count must be nonnegative integer")
    valid = status == "ok" and row["schema_valid"] and prediction in case["input"]["options"]
    correct = valid and prediction in gold["acceptable_choices"]
    elapsed = end - start
    abstained = valid and prediction in case.get("abstain_choices", [])
    return {"case_id": cid, "category": case["category"], "deadline_ms": case["deadline_ms"],
            "valid": valid, "correct": correct, "abstained": abstained,
            "useful": bool(correct and elapsed <= case["deadline_ms"]),
            "elapsed_ms": elapsed, "on_time_valid": bool(valid and elapsed <= case["deadline_ms"]),
            "provider_ms": None if sent is None else end-sent,
            "status": status, "retry_count": retry}


def summarize(items):
    n = len(items)
    count = lambda key: sum(bool(x[key]) for x in items)
    useful, valid, correct = count("useful"), count("valid"), count("correct")
    decisions = [x["elapsed_ms"] for x in items if x["valid"]]
    waits = [x["elapsed_ms"] for x in items]
    answered = [x for x in items if x["valid"] and not x["abstained"]]
    timeouts = sum(x["status"] == "timeout" for x in items)
    return {
        "planned_cases": n, "useful_count": useful, "useful_rate": useful/n,
        "useful_wilson_95": wilson(useful, n),
        "correct_count": correct, "correct_rate_all_planned": correct/n,
        "valid_count": valid, "valid_rate": valid/n,
        "invalid_or_failed_count": n-valid,
        "timeout_count": timeouts, "error_count": sum(x["status"] == "error" for x in items),
        "valid_abstention_count": count("abstained"),
        "nonabstain_coverage": len(answered)/n,
        "nonabstain_selective_accuracy": (sum(x["correct"] for x in answered)/len(answered)) if answered else None,
        "on_time_valid_rate": count("on_time_valid")/n,
        "correct_but_late_count": sum(x["correct"] and not x["useful"] for x in items),
        "conditional_decision_latency_ms": {"n": len(decisions), "p50": percentile(decisions, .5),
            "p95": percentile(decisions, .95, 20), "p95_minimum_n": 20},
        "observed_terminal_wait_ms": {"n": n, "p50": percentile(waits, .5),
            "p95": percentile(waits, .95, 20), "right_censored_timeout_count": timeouts},
        "total_retries": sum(x["retry_count"] for x in items)
    }


def score(cases_path, gold_path, results_path):
    cases = unique(read_jsonl(cases_path), "case_id")
    gold = unique(read_jsonl(gold_path), "case_id")
    validate_cases(cases, gold)
    groups = defaultdict(dict)
    keys = ("run_id", "provider", "model", "condition")
    for row in read_jsonl(results_path):
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in keys):
            raise ValueError("run_id/provider/model/condition must be explicit nonempty strings")
        key = tuple(row[k] for k in keys)
        cid = row.get("case_id")
        if cid not in cases:
            raise ValueError(f"unknown case_id {cid}")
        if cid in groups[key]:
            raise ValueError(f"duplicate case in group {key}: {cid}")
        groups[key][cid] = evaluate(row, cases[cid], gold[cid])
    report = {"schema_version": 1, "experiment_id": "E01", "architecture_verdict": "NOT AUTOMATICALLY DETERMINED",
              "case_splits": sorted({c["split"] for c in cases.values()}),
              "warning": "Synthetic examples are not benchmarks. Conditional latency omits invalid/failed calls; useful-rate includes all planned calls. Timeouts are censored. Intervals assume independent episodes.",
              "groups": []}
    for key, rows in sorted(groups.items()):
        missing = sorted(set(cases)-set(rows))
        if missing:
            raise ValueError(f"incomplete group {key}: missing {missing}")
        items = list(rows.values())
        metrics = summarize(items)
        strata = {category: summarize([x for x in items if x["category"] == category])
                  for category in sorted({x["category"] for x in items})}
        deadlines = {str(d): summarize([x for x in items if x["deadline_ms"] == d])
                     for d in sorted({x["deadline_ms"] for x in items})}
        checks = {"at_least_60_cases": len(items) >= 60,
                  "useful_rate_at_least_0_90": metrics["useful_rate"] >= .9,
                  "valid_rate_at_least_0_98": metrics["valid_rate"] >= .98,
                  "each_category_useful_at_least_0_80": all(m["useful_rate"] >= .8 for m in strata.values())}
        report["groups"].append(dict(zip(keys, key)) | {"metrics": metrics, "by_category": strata,
             "by_deadline_ms": deadlines, "numeric_confirmation_checks": checks,
             "manual_gates_pending": ["fresh representative independent episodes", "no stale effect admission", "same observable evidence", "role-specific p95 target and baseline benefit"]})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases")
    parser.add_argument("results")
    parser.add_argument("--gold", default=str(Path(__file__).resolve().parents[1]/"fixtures/gold/decision_gold.jsonl"))
    parser.add_argument("--out")
    args = parser.parse_args()
    try:
        report = score(args.cases, args.gold, args.results)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    output = dump(report, args.out)
    if args.out:
        print(f"Wrote {args.out}; {len(report['groups'])} groups. No automatic architecture verdict.")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

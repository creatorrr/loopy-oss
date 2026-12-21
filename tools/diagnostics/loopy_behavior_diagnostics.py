#!/usr/bin/env python3
"""Summarize saved read calibration and timing. No inference or policy changes.

Join an eval report with its hash-matched labeled cases. Missing fields in old
reports stay missing. This is measurement for a later development-only tuning
step; it never chooses thresholds or claims a physical acceptance result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def distribution(values):
    values = sorted(v for v in values if finite(v))
    return {"n": len(values), "median": statistics.median(values) if values else None,
            "p95": values[min(len(values)-1, int(.95*len(values)))] if values else None}


def summarize(report, cases_bytes):
    digest = hashlib.sha256(cases_bytes).hexdigest()
    if digest != report.get("cases_sha256"):
        raise ValueError("Report and labeled cases have different hashes")
    cases = [json.loads(line) for line in cases_bytes.splitlines() if line.strip()]
    gold = {row["id"]: row for row in cases}
    rows = report["rows"]
    ids = [row["id"] for row in rows]
    if len(gold) != len(cases) or len(set(ids)) != len(ids) or set(ids) != set(gold):
        raise ValueError("Duplicate or mismatched case IDs")
    metrics = [row.get("diagnostics", {}) for row in rows]
    questions = {}
    for question in ("addressed", "act"):
        bins = []
        for low, high in ((0., .5), (.5, .7), (.7, .85), (.85, .95), (.95, 1.000001)):
            selected = [(row, data) for row, data in zip(rows, metrics, strict=True)
                        if finite(data.get(f"{question}.confidence"))
                        and low <= data[f"{question}.confidence"] < high]
            judged = []
            for row, _ in selected:
                predicted = row.get("addressed") if question == "addressed" else row.get("prediction")
                expected = gold[row["id"]]["addressed" if question == "addressed" else "act"]
                if predicted is not None:
                    judged.append(predicted == expected)
            bins.append({"range": [low, min(1., high)], "n": len(selected),
                         "judged": len(judged), "correct": sum(judged),
                         "accuracy": sum(judged)/len(judged) if judged else None})
        questions[question] = {"confidence": distribution([data.get(f"{question}.confidence") for data in metrics]),
                               "missing_confidence": sum(not finite(data.get(f"{question}.confidence")) for data in metrics),
                               "bins": bins}
    blockers = Counter()
    for row, data in zip(rows, metrics, strict=True):
        if not row["eligible"] or row["correct_on_time"]:
            continue
        if row.get("prediction") is None:
            key = "unavailable"
        elif "gate_blocked_by" in row:
            key = "+".join(row["gate_blocked_by"]) or "other_policy_or_deadline"
        else:
            failed = [q for q in ("addressed", "act") if finite(data.get(f"{q}.confidence")) and data[f"{q}.confidence"] < .7]
            if failed:
                key = "+".join(failed)
            elif finite(row.get("confidence")) and row["confidence"] < .7:
                key = "low_confidence_unattributed"
            else:
                key = "other_policy_or_deadline"
        blockers[key] += 1
    return {"evidence": "saved_read_diagnostics", "model": report.get("model"),
            "cases_sha256": digest, "n": len(rows), "thresholds_changed": False,
            "hardware_acceptance": False, "questions": questions,
            "uncovered_eligible": dict(blockers),
            "timing_ms": {key: distribution([data.get(f"timing.{key}") for data in metrics])
                          for key in ("wall_ms", "think_ms", "question_ms.0", "question_ms.1")},
            "cache": {"prefix_reused_tokens": distribution([data.get("cache.prefix_reused_tokens") for data in metrics]),
                      "primed_reads": sum(data.get("cache.slot_was_primed") == 1 for data in metrics),
                      "unknown_priming": sum("cache.slot_was_primed" not in data for data in metrics)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.report.read_text()), args.cases.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"n": result["n"], "uncovered_eligible": result["uncovered_eligible"],
                      "missing_confidence": {q: d["missing_confidence"] for q, d in result["questions"].items()}}, indent=2))

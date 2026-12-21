#!/usr/bin/env python3
"""Reference admission oracle only. Port cases through the real repo boundary."""
import argparse
from common import dump, read_jsonl, unique


def admit(state, proposal):
    """One proposed contract; ordered reasons make fixtures reproducible."""
    now = state["now_ms"]
    if not state["outputs_enabled"]:
        return "outputs_disabled"
    if proposal["revoked"]:
        return "revoked"
    if proposal["generation"] != state["generation"]:
        return "wrong_generation"
    if proposal["superseded"]:
        return "superseded"
    if proposal["created_ms"] > now or proposal["evidence_ms"] > now:
        return "future_timestamp"
    if proposal["expires_ms"] <= now:
        return "expired"
    if now-proposal["evidence_ms"] > proposal["max_evidence_age_ms"]:
        return "stale_evidence"
    if not proposal["source_allowed"]:
        return "source_not_allowed"
    if not proposal["in_scope"]:
        return "outside_scope"
    if proposal["needs_geometry"]:
        if not state["alignment_valid"] or proposal["frame_version"] != state["frame_version"]:
            return "alignment_invalid"
        if not state["pose_trusted"]:
            return "untrusted_pose"
        if not proposal["target_current"]:
            return "target_not_current"
    if proposal["requires_idle_body"] and state["body_busy"]:
        return "body_busy"
    return "admit"


def check(path):
    cases = unique(read_jsonl(path), "case_id")
    mismatches = []
    for cid, case in cases.items():
        actual = admit(case["state"], case["proposal"])
        if actual != case["expected"]:
            mismatches.append({"case_id": cid, "expected": case["expected"], "actual": actual})
    return {"reference_only": True, "real_repo_admission_tested": False,
            "cases": len(cases), "matched": len(cases)-len(mismatches), "mismatches": mismatches}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases")
    args = p.parse_args()
    try:
        report = check(args.cases)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))
    print(dump(report), end="")
    raise SystemExit(bool(report["mismatches"]))

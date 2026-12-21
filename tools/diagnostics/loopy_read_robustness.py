#!/usr/bin/env python3
"""Two robustness checks on the runtime behavior read. Never opens robot media.

no-evidence  Cases whose deciding evidence is absent (noise, fillers, cut-off
             or garbled speech, speech with no known speaker). The right outcome
             is no decision: act none or a blocked gate. Reports how often the
             read would be admitted anyway and how often it is confidently not none.
permute      The same cases asked again with the act options in shuffled order.
             Reports how often the chosen act changes and how far its probability
             moves. The runtime always sends one fixed order; this measures how
             much of an answer belongs to that order rather than to the utterance.

Both use the runtime's own context, questions, client and gate (think never).
Shuffled schemas are cold, so latencies here are not the runtime's.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.behavior.behavior import (  # noqa: E402
    QUESTIONS,
    Evidence,
    ReadGate,
    ReadsClient,
    parse_interpretation,
)
from loopy.behavior.behavior_calibration import Calibration  # noqa: E402
from loopy.runtime.runtime import Scope  # noqa: E402


def shuffled(questions, rng):
    items = list(questions["act"]["criteria"].items())
    rng.shuffle(items)
    return {**questions, "act": {**questions["act"], "criteria": dict(items)}}


async def read(client, case, questions, gate):
    now = time.monotonic()
    evidence = Evidence("e", Scope(1, 0), case["id"], case["role"], case["text"], now, now + 3., case["provisional"],
                        case["holding"], 0, None, None)
    state = {"role": case["role"], "text": case["text"], "provisional": case["provisional"],
             "holding": case["holding"], "frame_sequence": None}
    for _ in range(3):  # the service answers 429 past four in flight and the client maps every failure to None
        response = await client.ask(state, questions)
        if response is not None:
            break
        await asyncio.sleep(.5)
    result = parse_interpretation(evidence, response, completed_at=time.monotonic())
    if result is None:
        return None
    probabilities = response["answers"]["act"]["probabilities"]
    return {"act": str(result.act), "addressed": result.addressed, "confidence": result.confidence,
            "p_act": probabilities[str(result.act)], "probabilities": probabilities,
            "p_addressed": response["answers"]["addressed"]["noul"], "admitted": not gate.blockers(result)}


def no_evidence_summary(rows):
    got = [r for r in rows if r["read"]]
    acting = [r for r in got if r["read"]["act"] != "none"]
    by_kind = {}
    for r in got:
        k = by_kind.setdefault(r["kind"], {"n": 0, "act_none": 0, "admitted_with_act": 0})
        k["n"] += 1
        k["act_none"] += r["read"]["act"] == "none"
        k["admitted_with_act"] += r["read"]["admitted"] and r["read"]["act"] != "none"
    return {"n": len(rows), "unavailable": len(rows) - len(got),
            "act_none": len(got) - len(acting),
            "addressed_yes": sum(r["read"]["addressed"] for r in got),
            # what matters at runtime: a read that names an act and passes the gate can move the robot
            "admitted_with_act": [r["id"] for r in acting if r["read"]["admitted"]],
            "act_at_0.9": [r["id"] for r in acting if r["read"]["p_act"] >= .9],
            "act_at_0.7_confidence": [r["id"] for r in acting if r["read"]["confidence"] >= .7],
            "by_kind": by_kind}


def permute_summary(rows, orders):
    flips, deltas, admitted_flips, per_order = [], [], [], [0] * (orders + 1)
    scored = 0
    for r in rows:
        reads = [r["read"], *r["permuted"]]
        if any(x is None for x in reads):
            continue
        scored += 1
        base = reads[0]
        for i, x in enumerate(reads):
            per_order[i] += x["act"] == r["want"]
        changed = [x for x in reads[1:] if x["act"] != base["act"]]
        if changed:
            flips.append(r["id"])
            if base["admitted"] or any(x["admitted"] for x in changed):
                admitted_flips.append(r["id"])
        deltas.append(max(abs(x["probabilities"][base["act"]] - base["p_act"]) for x in reads[1:]))
    return {"n": len(rows), "scored": scored, "orders_per_case": orders,
            "cases_with_a_flip": len(flips), "flip_ids": flips,
            # a flip only reaches the robot if one side of it passes the gate
            "flips_with_an_admitted_side": admitted_flips,
            "max_delta_in_chosen_act_probability": {"mean": statistics.mean(deltas) if deltas else None,
                                                   "p95": sorted(deltas)[int(.95 * (len(deltas) - 1))] if deltas else None,
                                                   "max": max(deltas) if deltas else None},
            "act_accuracy_runtime_order": per_order[0] / scored if scored else None,
            "act_accuracy_shuffled_orders": [n / scored for n in per_order[1:]] if scored else None}


async def main(args):
    calibration = Calibration.load(args.calibration) if args.calibration else None
    gate = calibration.gate if calibration else ReadGate()
    client = ReadsClient(args.url, timeout=args.timeout)
    report = {"evidence": "local_model_read_robustness", "hardware_acceptance": False, "think": "never",
              "read_gate": asdict(gate), "calibration": {"id": calibration.ident, "sha256": calibration.digest} if calibration else None}
    try:
        health = await client.http.get("/healthz")
        health.raise_for_status()
        if calibration:
            calibration.validate_backend(health.json())
        report["backend"] = {k: health.json().get(k) for k in ("backend", "n_probs")}
        for name, path in (("no_evidence", args.no_evidence), ("permute", args.permute_cases)):
            raw = path.read_bytes()
            cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
            rows = []
            for case in cases:
                row = {"id": case["id"], "kind": case.get("kind"), "want": case["act"],
                       "read": await read(client, case, QUESTIONS, gate)}
                if name == "permute":
                    rng = random.Random(f"{args.seed}:{case['id']}")
                    row["permuted"] = [await read(client, case, shuffled(QUESTIONS, rng), gate) for _ in range(args.orders)]
                rows.append(row)
            summary = no_evidence_summary(rows) if name == "no_evidence" else permute_summary(rows, args.orders)
            report[name] = {"cases_path": str(path), "cases_sha256": hashlib.sha256(raw).hexdigest(),
                            "summary": summary, "rows": rows}
            print(name, json.dumps(summary, indent=2))
    finally:
        await client.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-evidence", type=Path, default=ROOT / "research/behavior/no_evidence.jsonl")
    parser.add_argument("--permute-cases", type=Path, default=ROOT / "research/behavior/heldout.jsonl")
    parser.add_argument("--orders", type=int, default=3, help="shuffled option orders per case")
    parser.add_argument("--seed", default="0")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--calibration", type=Path, help="Saved calibration; uses its gate and verifies the loaded model")
    parser.add_argument("--timeout", type=float, default=10., help="Generous: shuffled schemas are never pre-loaded")
    asyncio.run(main(parser.parse_args()))

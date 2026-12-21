"""Small offline/live Qwen ablation. Does not modify the endpoint or robot.

saved: screening from rounded historic dev and no-evidence distributions.
live: development temperature fit and frozen small heldout comparison.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(__file__).parent / "evaluations/qwen-pilot-2026-10-11"


def softmax(logits, temperature=1.0):
    m = max(logits)
    weights = [math.exp((x - m) / temperature) for x in logits]
    return [x / sum(weights) for x in weights]


def metrics(rows, temperature=1.0):
    if not rows:
        return {}
    pairs = [(softmax(r["logits"], temperature), r["target"]) for r in rows]
    correct = [max(range(len(p)), key=p.__getitem__) == y for p, y in pairs]
    confidence = [max(p) for p, _ in pairs]
    ece = 0.0
    for b in range(10):
        ids = [i for i, c in enumerate(confidence) if b / 10 < c <= (b + 1) / 10]
        if ids:
            ece += abs(sum(confidence[i] - correct[i] for i in ids)) / len(rows)
    high = [i for i, c in enumerate(confidence) if c >= .9]
    return {
        "n": len(rows), "correct": sum(correct), "accuracy": statistics.mean(correct),
        "nll": statistics.mean(-math.log(max(p[y], 1e-300)) for p, y in pairs),
        "brier": statistics.mean(sum((v - (i == y)) ** 2 for i, v in enumerate(p)) for p, y in pairs),
        "ece_10": ece, "high_confidence_n": len(high),
        "high_confidence_errors": sum(not correct[i] for i in high),
    }


def fit_temperature(rows):
    # Bounded log-space grid then golden-section refinement. Include T=1.
    def loss(x):
        return metrics(rows, math.exp(x))["nll"]
    grid = [math.log(.05) + i / 120 * math.log(400) for i in range(121)]
    best = min(range(len(grid)), key=lambda i: loss(grid[i]))
    low, high = grid[max(0, best - 1)], grid[min(120, best + 1)]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(50):
        left, right = high - ratio * (high - low), low + ratio * (high - low)
        if loss(left) < loss(right):
            high = right
        else:
            low = left
    return math.exp(min([0., grid[best], (low + high) / 2], key=loss))


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def hashed(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def comparison(fit, test):
    temperature = fit_temperature(fit)
    return {"temperature": temperature, "fit_n": len(fit),
            "before": metrics(test), "after": metrics(test, temperature),
            "by_question": {q: {"before": metrics([r for r in test if r["question"] == q]),
                                 "after": metrics([r for r in test if r["question"] == q], temperature)}
                            for q in sorted({r["question"] for r in test})}}


def saved(output):
    base = ROOT / "research/behavior"
    capture = base / "calibration/distill6-text-v1/captures/cap_distill_n64_g04_noprime.json"
    robustness = base / "distill6-robustness.json"
    fit, test = [], []
    for r in json.loads(capture.read_text())["reads"]:
        for q, answer in r["response"]["answers"].items():
            probs = answer["probabilities"]
            want = r["want_act"] if q == "act" else ("yes" if r["want_addressed"] else "no")
            fit.append({"id": r["id"], "question": q, "target": list(probs).index(want),
                        "logits": [math.log(max(p, 1e-6)) for p in probs.values()]})
    for r in json.loads(robustness.read_text())["no_evidence"]["rows"]:
        probs = r["read"]["probabilities"]
        for q, ps, y in [("act", list(probs.values()), list(probs).index("none")),
                         ("addressed", [r["read"]["p_addressed"], 1-r["read"]["p_addressed"]], 1)]:
            test.append({"id": r["id"], "question": q, "target": y,
                         "logits": [math.log(max(p, 1e-6)) for p in ps]})
    report = {"evidence": "historical rounded-response screening; no new inference",
              "sources": [hashed(capture), hashed(robustness)],
              "caveat": "24 development versus 30 all-negative no-evidence cases; clipped rounded zeros at 1e-6",
              "global": comparison(fit, test),
              "per_question": {q: comparison([r for r in fit if r["question"] == q],
                                              [r for r in test if r["question"] == q])
                               for q in ("act", "addressed")}}
    write(output / "saved-screen.json", report)
    print(json.dumps(report, indent=2))


def live(output, url, stage):
    from ar_read import ARReader
    sys.path.insert(0, str(ROOT / "src"))
    from structured_read import parse_questions

    from loopy.behavior.behavior import CONTEXT, QUESTIONS

    class AuditedReader(ARReader):
        def __init__(self):
            super().__init__(url, n_probs=1024, prime=False)
            self.audit = []

        def next_token(self, prompt, cache_prompt=True, slot=-1):
            self.last_request = (prompt, cache_prompt, slot)
            return super().next_token(prompt, cache_prompt, slot)

        def slot_stats(self, body, label_ids):
            def entries(value):
                top = value["completion_probabilities"][0]
                return sorted(top.get("top_logprobs") or top["top_probs"],
                              key=lambda e: e["logprob"], reverse=True)
            top = entries(body)
            simulated = {"completion_probabilities": [{"top_logprobs": top[:64]}]}
            baseline = ARReader.slot_stats(simulated, label_ids)
            fallback = False
            if not set(label_ids) <= {e["id"] for e in top}:
                fallback = True
                self.n_probs = 300000
                try:
                    body = super().next_token(*self.last_request)
                finally:
                    self.n_probs = 1024
                top = entries(body)
            lp = {e["id"]: e["logprob"] for e in top}
            if not set(label_ids) <= lp.keys():
                raise RuntimeError("Exact candidate logits unavailable")
            exact = ARReader.slot_stats(body, label_ids)
            self.audit.append({"label_ids": label_ids, "logits": [lp[i] for i in label_ids],
                               "top64": baseline, "exact": exact, "fallback": fallback})
            return exact

    base = ROOT / "research/behavior"
    dev = read_jsonl(base / "dev.jsonl")
    heldout = read_jsonl(base / "heldout.jsonl")
    pilot = []
    for act in sorted({r["act"] for r in heldout}):
        group = sorted([r for r in heldout if r["act"] == act],
                       key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
        pilot.extend(group[:2])
    selected = pilot if stage == "pilot" else [r for r in heldout if r not in pilot]
    cases = [("fit", c) for c in dev] + [("test", c) for c in selected]
    schema = json.dumps({"context": CONTEXT, "questions": QUESTIONS}, ensure_ascii=False)
    manifest = {"stage": stage, "fit_ids": [c["id"] for c in dev],
                "test_ids": [c["id"] for c in selected],
                "sources": [hashed(base / "dev.jsonl"), hashed(base / "heldout.jsonl")],
                "schema": json.loads(schema), "schema_sha256": hashlib.sha256(schema.encode()).hexdigest(),
                "think": "never", "prime": False, "complete": False}
    write(output / f"{stage}-manifest.json", manifest)
    reader = AuditedReader()
    manifest["props"] = reader.props
    write(output / f"{stage}-manifest.json", manifest)
    records = []
    try:
        reader.read({"text": "warm up", "role": "user", "holding": False, "provisional": False},
                    QUESTIONS, context=CONTEXT)
        for index, (fold, case) in enumerate(cases):
            state = {k: case[k] for k in ("text", "role", "holding", "provisional")}
            for mode in (["chained", "independent"] if index % 2 == 0 else ["independent", "chained"]):
                reader.audit = []
                started = time.perf_counter()
                if mode == "chained":
                    reader.read(state, QUESTIONS, context=CONTEXT)
                else:
                    for q, spec in QUESTIONS.items():
                        reader.read(state, {q: spec}, context=CONTEXT)
                ms = (time.perf_counter() - started) * 1000
                for q, a in zip(parse_questions(QUESTIONS), reader.audit, strict=True):
                    target = case["act"] if q.id == "act" else ("yes" if case["addressed"] else "no")
                    records.append({"id": case["id"], "fold": fold, "mode": mode,
                                    "question": q.id, "target": q.names.index(target),
                                    "names": q.names, "request_ms": ms, **a})
                write(output / f"{stage}-reads.json", records)
            print(f"{fold} {index+1}/{len(cases)} {case['id']}", flush=True)
        report = {}
        for mode in ("chained", "independent"):
            rows = [r for r in records if r["mode"] == mode]
            fit = [r for r in rows if r["fold"] == "fit"]
            test = [r for r in rows if r["fold"] == "test"]
            report[mode] = comparison(fit, test)
            report[mode]["median_request_ms"] = statistics.median(r["request_ms"] for r in test)
            report[mode]["floored_top64_questions"] = sum(r["top64"]["floored"] > 0 for r in rows)
            report[mode]["argmax_changes_from_exact"] = sum(
                max(range(len(r["logits"])), key=r["logits"].__getitem__) !=
                max(range(len(r["logits"])), key=r["top64"]["probs"].__getitem__) for r in rows)
            report[mode]["max_probability_delta"] = max(
                max(abs(x-y) for x, y in zip(r["exact"]["probs"], r["top64"]["probs"], strict=True)) for r in rows)
        write(output / f"{stage}-report.json", report)
        manifest["complete"] = True
        write(output / f"{stage}-manifest.json", manifest)
        print(json.dumps(report, indent=2))
    finally:
        reader.http.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["saved", "live"])
    parser.add_argument("--url", default="http://127.0.0.1:8095")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", choices=["pilot", "followup"], default="pilot")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "saved":
        saved(args.output)
    else:
        live(args.output, args.url, args.stage)

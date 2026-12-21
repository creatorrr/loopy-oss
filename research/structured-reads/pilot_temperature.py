"""Small representative temperature pilot using disjoint transfer-v9 groups.

Fits on 28 decisions, checks 28 others, four per source in each fold. Intended
as development screening, not a new heldout benchmark or endpoint change.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))

import argparse
import hashlib
import json
import time
from pathlib import Path

from ar_read import ARReader
from pilot_decider import DEFAULT_OUTPUT, comparison, hashed, metrics, read_jsonl, write
from structured_read import parse_questions


class CaptureReader(ARReader):
    def slot_stats(self, body, label_ids):
        top = body["completion_probabilities"][0]
        top = sorted(top.get("top_logprobs") or top["top_probs"], key=lambda x: x["logprob"], reverse=True)
        lp = {e["id"]: e["logprob"] for e in top}
        if not set(label_ids) <= lp.keys():
            raise RuntimeError("Increase n_probs: candidate missing; no floored calibration logits allowed")
        result = ARReader.slot_stats(body, label_ids)
        n64 = ARReader.slot_stats({"completion_probabilities": [{"top_logprobs": top[:64]}]}, label_ids)
        self.captured = {"logits": [lp[i] for i in label_ids], "top64": n64, "exact": result}
        return result


def main(args):
    sources = ["mmlu", "mmlu_pro", "emotion", "tweet_offensive", "qnli", "paws", "sciq"]
    data = read_jsonl(args.dataset)
    chosen = []
    seen = set()
    for source in sources:
        candidates = [r for r in data if r["_meta"]["source"] == source and r["_meta"]["variant"] == "clean"]
        candidates.sort(key=lambda r: hashlib.sha256(r["_meta"]["group_id"].encode()).hexdigest())
        selected = []
        for row in candidates:
            group = row["_meta"]["group_id"]
            if group not in seen:
                seen.add(group)
                selected.append(row)
            if len(selected) == 8:
                break
        assert len(selected) == 8
        chosen.extend(("fit" if i < 4 else "test", r) for i, r in enumerate(selected))
    manifest = {"dataset": hashed(args.dataset), "complete": False,
                "selection": "first eight distinct SHA256(group_id)-sorted clean rows per source; first four fit",
                "cases": [{"fold": fold, "source": r["_meta"]["source"], "id": r["_meta"]["id"],
                           "group": r["_meta"]["group_id"]} for fold, r in chosen]}
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "temperature-manifest.json", manifest)
    reader = CaptureReader(args.url, n_probs=1024, prime=False)
    manifest["props"] = reader.props
    write(args.output / "temperature-manifest.json", manifest)
    records = []
    try:
        for index, (fold, case) in enumerate(chosen):
            questions = {k: {a: b for a, b in v.items() if a in {"type", "instructions", "criteria"}}
                         for k, v in case["questions"].items()}
            # Null criterion descriptions mean the option's name, not the string 'None'.
            for spec in questions.values():
                if isinstance(spec.get("criteria"), dict):
                    spec["criteria"] = {k: k if v is None else v for k, v in spec["criteria"].items()}
            qs = parse_questions(questions)
            assert len(qs) == 1
            q = qs[0]
            label = case["questions"][q.id]["label"]
            if isinstance(label, bool):
                label = "yes" if label else "no"
            start = time.perf_counter()
            reader.read(case["state"], questions)
            records.append({"id": case["_meta"]["id"], "source": case["_meta"]["source"],
                            "fold": fold, "question": q.id, "target": q.names.index(label),
                            "names": q.names, "request_ms": (time.perf_counter()-start)*1000,
                            **reader.captured})
            write(args.output / "temperature-reads.json", records)
            print(f"temperature {index+1}/{len(chosen)} {fold} {case['_meta']['source']}", flush=True)
        fit = [r for r in records if r["fold"] == "fit"]
        test = [r for r in records if r["fold"] == "test"]
        report = comparison(fit, test)
        report["fit_before"] = metrics(fit)
        report["fit_after"] = metrics(fit, report["temperature"])
        report["top64_floored_questions"] = sum(r["top64"]["floored"] > 0 for r in records)
        report["max_probability_delta"] = max(max(abs(a-b) for a, b in zip(r["top64"]["probs"],
                                                                                         r["exact"]["probs"], strict=True))
                                              for r in records)
        report["by_source"] = {s: {"before": metrics([r for r in test if r["source"] == s]),
                                   "after": metrics([r for r in test if r["source"] == s], report["temperature"])}
                               for s in sources}
        write(args.output / "temperature-report.json", report)
        manifest["complete"] = True
        write(args.output / "temperature-manifest.json", manifest)
        print(json.dumps({k: v for k, v in report.items() if k not in {"by_source", "by_question"}}, indent=2))
    finally:
        reader.http.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8095")
    parser.add_argument("--dataset", type=Path, default=Path("/home/diwank/src/kev/evals/v9/transfer-v9/development.jsonl"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args())

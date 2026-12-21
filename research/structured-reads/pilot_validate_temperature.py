"""Validate the already-fitted pilot T on remaining Loopy and no-evidence cases."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))

import json
import sys
import time

from pilot_decider import DEFAULT_OUTPUT, ROOT, hashed, metrics, read_jsonl, write
from pilot_temperature import CaptureReader
from structured_read import parse_questions

sys.path.insert(0, str(ROOT / "src"))
from loopy.behavior.behavior import CONTEXT, QUESTIONS  # noqa: E402


def main():
    output = DEFAULT_OUTPUT
    pilot = json.loads((output / "pilot-manifest.json").read_text())
    assert pilot["schema"] == {"context": CONTEXT, "questions": QUESTIONS}, "Schema changed since pilot"
    t = json.loads((output / "pilot-report.json").read_text())["chained"]["temperature"]
    base = ROOT / "research/behavior"
    assert hashed(base / "heldout.jsonl") in pilot["sources"], "Heldout fixture changed"
    held = [r for r in read_jsonl(base / "heldout.jsonl") if r["id"] not in pilot["test_ids"]]
    none = read_jsonl(base / "no_evidence.jsonl")
    manifest = {"complete": False, "temperature": t, "fit": "pilot chained dev only; no refit",
                "heldout_ids": [r["id"] for r in held], "no_evidence_ids": [r["id"] for r in none],
                "sources": [hashed(base / "heldout.jsonl"), hashed(base / "no_evidence.jsonl")]}
    write(output / "validation-manifest.json", manifest)
    reader = CaptureReader("http://127.0.0.1:8095", n_probs=1024, prime=False)
    records = []
    try:
        for index, (fold, case) in enumerate([("remaining", r) for r in held] + [("no_evidence", r) for r in none]):
            captured = []
            original = reader.slot_stats

            def capture(body, labels, original=original, captured=captured):
                result = original(body, labels)
                captured.append(reader.captured)
                return result

            reader.slot_stats = capture
            state = {k: case.get(k, False) for k in ("text", "role", "holding", "provisional")}
            start = time.perf_counter()
            try:
                reader.read(state, QUESTIONS, context=CONTEXT)
            finally:
                reader.slot_stats = original
            ms = (time.perf_counter() - start) * 1000
            for q, a in zip(parse_questions(QUESTIONS), captured, strict=True):
                want = case.get("act", "none") if q.id == "act" else ("yes" if case.get("addressed", False) else "no")
                records.append({"id": case["id"], "fold": fold, "question": q.id,
                                "target": q.names.index(want), "names": q.names,
                                "request_ms": ms, **a})
            write(output / "validation-reads.json", records)
            if index % 10 == 0:
                print(f"validation {index+1}/{len(held)+len(none)}", flush=True)
        report = {fold: {"before": metrics([r for r in records if r["fold"] == fold]),
                         "after": metrics([r for r in records if r["fold"] == fold], t)}
                  for fold in ("remaining", "no_evidence")}
        report["temperature"] = t
        report["floored_top64_questions"] = sum(r["top64"]["floored"] > 0 for r in records)
        write(output / "validation-report.json", report)
        manifest["complete"] = True
        write(output / "validation-manifest.json", manifest)
        print(json.dumps(report, indent=2))
    finally:
        reader.http.close()


if __name__ == "__main__":
    main()

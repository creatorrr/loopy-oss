# Bundle verification

Prepared and checked 27 September 2026.

## What was checked

- Python syntax for the included tools; standard-library imports only.
- Decision/gold joins for 24 original synthetic cases, all allowed answers and deadlines.
- 32 reference admission cases matched their proposed allow/reject outcomes.
- Scoring regression checks: wrong, late, invalid and timed-out answers remain in the denominator; missing/duplicate rows fail validation; all-timeout input does not invent latency; unknown choices remain invalid; deadline equality and invalid timestamps are handled; non-finite JSON is rejected; paired ratings aggregate by scene; all ties cannot qualify a candidate.
- Local Markdown/HTML links and source anchors resolved; JSON/JSONL and SVG syntax parsed.
- Both SVGs were rendered and visually inspected; a heading-overlap issue in the architecture diagram was corrected.
- Repository reference records contain pinned blob hashes and source URLs.
- The archive includes SHA-256 checksums of its content files. Run `python3 tools/validate.py` after extraction to verify them.

## What this does not establish

No new model call, robot session, microphone/camera capture, real-admission integration test or human rating study was run. The artificial example outputs exercise scoring only. The admission oracle expresses intended behavior; its pass result does not prove that the real runtime implements the contract. Final implementation selection remains pending the experiments.

# Result contracts

## Decision results: one terminal row per case

Use the row format in `result_row.example.json`. Required fields:

| Field | Meaning |
|---|---|
| `run_id`, `provider`, `model`, `condition` | Group key; pin actual model and settings through the manifest |
| `case_id` | Joins a case and its separate gold label |
| `status` | `ok`, `timeout`, `error` or `invalid` |
| `schema_valid` | Whether the adapter obtained its complete valid answer; the scorer also checks allowed options |
| `prediction` | Exact option key, or null on a terminal failure |
| `t_evidence_ready_ms` | Host monotonic timestamp before request preparation |
| `t_request_sent_ms` | Same clock; null only if an error occurred before sending |
| `t_terminal_ms` | Same clock, after parsing or at timeout/error |
| `retry_count` | Number of retries included inside the same interval |
| `note` | Optional short failure/condition note; no credentials |

The scorer derives correctness from the separate gold labels and the case's allowed choices. An invalid/failed/timed-out response never earns credit even if its prediction happens to match. A complete valid response arriving after the deadline is correct but not useful-by-deadline. Boundary equality is on-time.

One row summarizes one planned episode, including retries. To rerun a case set, use a new `run_id`; do not make duplicate rows look like independent episodes. Every group must cover the entire provided cases file exactly once. To compare only a subset, produce matching subset case/gold files first. Missing rows are a recording error; add an honest terminal error row rather than silently excluding a planned trial.

`decision_latency` exists only for complete valid responses. Terminal wait duration exists for all attempts. The scorer marks latency percentiles as conditional and timeouts as right-censored. A run with only timeouts has zero useful answers and null decision-latency percentiles.

The stock scorer reports point estimates and Wilson intervals, per-category/per-deadline breakdowns and simple E01 gates. It cannot verify fresh human episodes, actual modality equivalence, identity correctness, effect admission or physical timing. Use the experiment report to complete those gates. It never issues a final architecture verdict automatically.

## Physical/event traces

Use `event_row.example.json` as an extensible logging shape. Record a monotonically timestamped stream with `run_id`, `episode_id`, `event_id`, `event_type`, `clock_id`, relevant evidence/proposal/generation IDs and payload. Keep raw recordings in the run's evidence directory and reference them by hash/path. Mark a receipt timestamp as receipt; do not rename it exposure.

Suggested event types: `capture`, `receipt`, `evidence_ready`, `request_sent`, `decision_ready`, `admission`, `sdk_enqueue`, `acoustic_onset`, `acoustic_offset`, `motion_onset`, `motion_settled`, `interrupt_onset`, `generation_revoked`, `alignment_invalidated`. Rejected proposals need receipts too.

## Paired ratings

Use JSONL rows with `scene_id`, `rater_id`, `baseline` and `candidate` score maps over `appropriateness`, `naturalness`, `coherence`, `responsiveness`, plus `preference` (`baseline`, `candidate`, `tie`) and optional `note`. Keep true condition identities hidden during rating; join them afterward using the counterbalance manifest.

The rating scorer requires at least two independent raters per scene for its provisional gate and averages ratings within each scene first. Equal candidate/baseline preference counts create a scene tie. It returns the exact non-tied scene count, medians, deltas and gate reasons. No population significance claim is produced.

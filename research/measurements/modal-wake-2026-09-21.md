# Wake cloud fanout — 2026-09-21

User requested more parallelism and prioritized retaining progress. The old
full-05 ingest reached its 3600-second deadline; original synthesis and partial
outputs were preserved. No model was trained by that attempt.

Full fanout is dispatched at about 01:13 SGT: app `ap-01vGf0R1IJuF55iu4Ggdhi`,
call `fc-01M2ZWYN2TDKTZASAHVF31TKWG`, group `74b00ac169d34a2aa1b5a5e3866c96c7`. Initial readback confirmed
prepare complete and background running. At 01:16 SGT the next readback showed
all sixteen preprocessing jobs running, with both preceding stages complete.
Sampled shards 0/5/10/15 each had 7–12 durable parts already. This is a dated
snapshot, not a claim that training has completed. A later readback at about
01:19 SGT reported 15/32 complete shards: 30,000/62,500 originals, with no failed
or unresolved jobs. The container API showed seventeen active containers
(sixteen workers plus the coordinator).

- Sixteen containers, four spawned workers each; 64 CPU preprocessing workers.
- 60,000 existing speech originals, 2,500 new background originals, three
  compounded augmentation rounds: 187,500 feature rows.
- 32 logical shards of at most 2,000 originals; 128-original durable parts.
- Original Volume mounted read-only; separate output Volume
  `loopy-wake-fanout-20260921`. No duplicate WAV ingest/copy stage.
- One L40S trains from verified local SSD feature arrays; durable model,
  optimizer, phase, sample cursors, RNG and checkpoint-selection history.
- Detached cloud coordinator, bounded retries, ownership checks and preserved
  failed-attempt reservations. Current reserved training envelope $210.51/$500;
  experiments $14.08/$30. These are admission bounds, not billed spend.

Validation: 1025 repository tests passed, one optional training fixture skipped,
14 existing warnings. The optional training tests separately passed in the real
training environment. Ruff passed. CPU interruption/resume matched untouched
upstream final weights/metrics; the real L40S probe resumed step 5 and completed
step 24. Eight cloud workers each processed four real synthetic clips and then
reused all checkpoints. No robot, household audio or model activation.

Evidence: [CPU cloud probe](modal-wake-fanout-probe-2026-09-21.json),
frozen probe harness (retired; in git history at 139f75a),
[GPU resume probe](modal-wake-fanout-gpu-resume-2026-09-21.json).

Local durable control files:

- `/tmp/reachy-wake-fanout/full-launch.json` contains full source hashes, group
  reservations and cloud identifiers.
- `/tmp/reachy-wake-fanout/full-spec.json` and `input-index.json` bind inputs.
- `/tmp/reachy-wake-modal/ledger.json` is the single spending ledger.
- Frozen source: `/tmp/reachy-wake-modal/sources/fanout-95df31d0c5294b3a9f6fe0f74ca3d5bc`.

Use `scripts/loopy_wake_modal_fanout.py status --state
/tmp/reachy-wake-fanout/full-launch.json` before resuming work. Reconcile terminal
state only; never start a duplicate coordinator or reset the ledger. Cloud
progress lives at `/orchestration/74b00ac169d34a2aa1b5a5e3866c96c7/state.json` in the output
Volume. Stage reports and checkpoints live under `/runs/fanout-01/`.

Synthetic evaluation remains development evidence. Pronunciation review,
household false-wake testing and actual robot deployment are still pending.

# Qwen decision pilot

User authorized small runs for exact candidate probabilities, temperature
calibration and independent questions. No endpoint/default or robot changes.

1. Use the 24 existing development cases to fit temperatures; select two cases
   per act from heldout.jsonl by SHA256(id), before inference, for a 20-case pilot.
   Reserve all other heldout cases for a possible follow-up. Historical fixtures
   have been used before, so this is development evidence, not a new test set.
2. Audit candidate logits using top-1024 output from a single forward pass.
   Compare the exact candidate normalization to simulated top-64 from that same
   output, avoiding numerical drift between two forwards. Retry with the full
   vocabulary if necessary. Record any changed candidates; never treat missing
   logits as exact. This audits scoring, not a candidate-only kernel speedup.
3. Compare chained reads with separate one-question reads, at thinking=never,
   same model/runtime, priming off, alternating order. Independence changes
   prompt composition as well as removing previous answers. Use end-to-end
   direct-reader timings, not claims about production HTTP latency.
4. Fit one positive temperature by NLL on development logits, separately for
   each reading protocol. Report untouched pilot accuracy, NLL, multiclass
   Brier, 10-bin ECE, confident errors and per-question results. Calibration
   preserves argmax. Optional per-question temperatures remain diagnostics.
5. Small saved-response screening may precede live inference; rounded saved
   probabilities and source provenance must be identified explicitly.
6. Expand only if the pilot identifies a promising change. Keep all raw
   candidate logits, fixed IDs, input/source hashes, timings and runtime props.

Reference: build-your-own-jev commit
c34b7464ff8aac1c6083de7108f66d3c806c1f63,
scripts/calibrate-lm-head.py: collect candidate logits, fit positive scalar T by
NLL. Adapt to our heterogeneous schemas and separate fit/evaluation cohorts;
do not load that script's model or overwrite its temperature.json.

After saved-response screening: the easy 24-case fit collapsed to the minimum
T=0.05 and worsened no-evidence NLL and confident errors. Add a separate small
representative check: seven transfer-v9 clean sources, first eight distinct
SHA256(group_id)-ordered examples each, first four fit and next four evaluation
(28+28 decisions). Freeze these IDs before inference. No sibling group appears
in both folds. Fit a new scalar T; do not transfer the Loopy T by assumption.

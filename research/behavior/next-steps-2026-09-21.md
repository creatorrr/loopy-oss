# Current next step: calibrate, try live, tune

User decision, 2026-09-21: the formal fresh 100-case requirement was excessive
for this prototype. Use the development calibration and judge it in an attended
conversation. Tune or switch the gate from the user's observations.

Distill Q6_K / n_probs=64 / think=never remains the local candidate. Gemini owns
speech and deliberate requests. The calibrated gate uses addressed probability
>=0.85 and act concentration >=0.7; the development captures yielded 14–15
appropriate cues out of 20 eligible examples, versus nine with the legacy gate.
These are development measurements, not a claim about the next live session.

```sh
# Existing robot startup and manual-wake flow, with Distill running locally:
uv run loopy_app.py --run --behavior on --behavior-gate distill
# Switch back on the next launch:
uv run loopy_app.py --run --behavior on --behavior-gate legacy
```

No benchmark or extra shadow pass is required before that attended trial.
`--behavior shadow` remains available for observation. The default gate remains
legacy and the default startup mode remains shadow; trial behavior is explicit.
Gate selection does not change the single motor writer, ownership, stale-result
checks, interruption handling, bounded inference or deliberate-tool priority.

[Calibration notes, captures and replay](calibration/distill6-text-v1/README.md)
retain the evidence. `--fresh-only` is optional on the offline evaluator.
The previous numerical acceptance targets remain optional research metrics.
No robot/model session was started to implement this change.

When integrating this branch with main, preserve the newer wake work and the
optimizer's documentation corrections. The next work after integration is the
user's live trial, not another n_probs investigation or a new mandatory dataset.

Validation of the selector change: 64 focused behavior/calibration/diagnostic
tests passed, as did Ruff on changed Python and the diff check. The broader
suite stalled after 475 passes and one skip; its owned process was interrupted
after 175 seconds. This is an incomplete full-suite run, not a reported pass.

# Hey Loopy operator acceptance — 2026-10-11

The user explicitly accepted the current model after a successful attended wake:
“this one is finalized, works well, and should be moved from Trial to ready and
default.” This is operator acceptance, not a newly measured quantitative
held-out household accuracy result.

A fresh read-only live check found Loopy asleep, microphone fresh, wake listener
ready and listening, error null. The manager reported Active / candidate_trial;
no persistent Starting error was reproduced. The UI now names an armed listener
Ready, shows Starting only while its actual audio window warms up, and explains
an awake paused listener as already_awake. Inference and reset behavior are
unchanged.

The explicit `tools/diagnostics/loopy_wake_assets.py accept-operator` path records the
operator evidence in a new ignored manifest, preserving the source manifest,
threshold, metrics, model hash, frontend identity and original evidence scopes.
It instantiates the actual detector to check the model and runtime identity, and
still enforces deployment operating-point requirements. The quantitative
`promote` path retains its separate frozen calibration / held-out gates.

Accepted pair:
- Model: `wake/local/hey-loopy-first-candidate-20260921/hey_loopy.onnx`
- Manifest: `wake/local/hey-loopy-accepted-20261011/hey_loopy.manifest.json`
- SHA256: `e7aa731010890cce93b151e5ab4e6a4d2db3b83fdb24c738a204d4446d72fdf4`
- Threshold: `0.9253780245780945`

The catalog defaults to Configured when this pair is installed, otherwise Off.
Existing saved sessions require Apply to select the accepted manifest. The
normal detector successfully loads the accepted pair with trial false. No
hardware or lifecycle commands were sent by the acceptance work.

Root loaded the accepted manifest through Apply receipt
`15d15642-ca34-49d9-b0c5-6d29163f6537`, revision 15. The completed restart left
Loopy asleep, wake ready/listening, trial false, model status operator_accepted,
and no fault. Session: `20261011T115643Z-managed`. The manager also loaded
plain-language configuration descriptions. 60 focused wake/config tests and
41 Pi panel/feed/extension tests passed; TypeScript build and Ruff passed.

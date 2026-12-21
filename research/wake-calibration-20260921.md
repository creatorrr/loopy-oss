# Streaming calibration and reusable full-window validation — 2026-09-21

> The training scripts named below were retired on 2026-10-11; they are in git history at 139f75a.

The causal-prefix experiment learned better discrimination despite producing no
scores above0.5. Its score scale shifted. Selecting a development threshold at
a predeclared maximum2% confuser-clip hit rate gives:

| Existing small head | Threshold | Target clips | Confuser clips |
|---|---:|---:|---:|
| Control |0.6780567765|14/42|0/70|
| Independent augmentation |0.5839304030|32/42|0/70|
| Causal prefixes |0.3019542396|37/42|1/70|

These are threshold-selected results on the already-inspected112 stock TTS
clips, not an untouched test. Text pronunciation is not human-certified and
phrase ends are not annotated. They are neither room FPPH nor physical
acceptance. Frozen selections are saved locally in
`wake/local/ablation-20260921/calibrated-development-frozen.json`.

The next training run should scale causal negatives and select classifier
weights against streaming development clips, then freeze the model and one
threshold before opening the separately generated held-out voices. Do not
interpret probability0.5 as a universal operating point. Do not tune each voice
or generator independently for deployment.

## Exact frontend cache

`scripts/loopy_wake_stream_eval.py` builds a frozen feature array with one
`16×96` embedding sequence per complete causal32000-sample window, every1280
samples. Every row recomputes the entire mel window. It does not cache short
mel segments. The old112-clip cache contains4435 rows and took46.2s on this
laptop. It is saved at `wake/local/stream-development-cache-20260921/`.

Production `LivekitDetector` parity was bit-exact over all4435 windows for each
of independent and causal classifiers. The local cache uses ORT1.27.0,
NumPy2.2.6, LiveKit0.2.1. Earlier replay manifests used ORT1.30.0/NumPy2.5.3;
parity-only manifests explicitly record both identities. Across environments
the selected midpoint moved less than0.00000006, leaving hit counts unchanged;
the earlier frozen thresholds remain authoritative for later baseline testing.

The cache records source WAV hashes, original manifest hash, frontend model
hashes, package versions, window endpoints, genuine cold-start scored-window
count, and explicitly synthetic leading/trailing silence. Raw files shorter
than2s have no cold-start classifier observations; they are not declared missed.

API for the trainer:

```python
from scripts.loopy_wake_stream_eval import load_cache, evaluate_torch
cache = load_cache(".../cache.json")
result = evaluate_torch(model, cache, max_confuser_rate=0.02)
# result["fixed"], result["selected"], result["calibrated"], result["records"]
```

The scorer uses the model's device and restores its previous train/eval state.
A4435-row CPU benchmark took0.65s with two Torch threads. `selected` uses one
global development threshold; provider and voice breakdowns remain diagnostic.
Held-out caches reject automatic calibration; pass a previously frozen threshold
and `calibrate=False`. Caller must also freeze and match the model hash.

Events simulate the existing evaluation replay's immediate-rearm policy:
after a hit, skip2s, then require another2s of new audio. A test checks this
against the production replay implementation. Real `WakeService` remains
disarmed after wake until the host re-arms it; this simulation explicitly assumes
immediate host rearm. File-relative crossing times are diagnostic only, not
phrase-end latency. Synthetic zeros are never represented as room recording.

Validation:39 focused evaluation/runner/fitter/budget tests passed with the
existing training environment's Torch, including exact checkpoint resume.
App-only environment skips the optional Torch checks.
New classifier-scale runner uses the Modal skill, fixed allowlisted snapshots,
read-only original/feature mounts, recorded FunctionCall handles, durable
checkpoints, no automatic retries and retained aggregate budget reservations.

`loopy_wake_scale.py prepare` supports selected arms and an additional frozen
training feature manifest. With new data it combines old/new positive rows in
the sole positive class, keeps new confusers as hard negatives, and combines old
Piper negatives with new natural negatives as broad negatives. Feature merging
uses chunked memmaps. Development caches enter training explicitly; blind caches
are rejected. Uploads are limited to the frozen source allowlist and verified
feature arrays/metadata, without original speech or credentials.

Public continuous-negative caches can declare
`scope: transcript_screened_public_negative_stream`. Fixed-threshold evaluation
then reports reset/debounce events per scored hour for that public recording.
Negative-only evaluation has no recall or AUC. It is never called household
FPPH; the synthetic snippet metric remains a separate clip-discrimination result.

## First medium-head matrix, combined development results

The first four30k-step jobs completed and their downloaded model hashes were
verified. Each selected its checkpoint on the original112 development clips.
Those selected weights were then evaluated on original112 plus fresh512
MiniMax development clips, choosing one global threshold under the same2%
negative-clip budget:

| Recipe / negative weight | Targets | Negative clips | Clip ROC AUC | Threshold |
|---|---:|---:|---:|---:|
| Causal /10 |196/234|7/390|0.97945|0.9925984740|
| Causal /100 |204/234|6/390|0.98363|0.9850303531|
| Causal /300 |157/234|7/390|0.97732|0.9803025126|
| Independent /100 |204/234|7/390|0.97681|0.9613776803|

Evidence: `wake/local/classifier-scale-matrix-20260921-v2/combined-development/`.
The512-clip cache has22047 full-window rows, with feature SHA256
`cefb45b3ba828b61a0f3ef4e95d857fb3bd3183062d1d808be432e690139204d`.
The untouched Kokoro voices and public speech negatives were not scored while
choosing this matrix or its operating points. These figures remain development
selection results with prompt-derived labels, not a final evaluation.

The next run retains causal weights10/100 and independent100 for loss/recipe
diversity, now adding ASR-screened stock speech and both development caches.
New targets and hard confusers must pass the frozen QC manifest; natural
negatives remain explicitly text-labeled rather than ASR-certified. Additional
features are merged by class and shuffled once with seed20260921, preventing
long blocks of one synthesis source in sequential minibatches.

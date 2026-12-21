# Independent stock-voice corpus — 2026-09-21

> The training scripts named below were retired on 2026-10-11; they are in git history at 139f75a.

Status: generation completed successfully; 7,808 of 7,808 requests returned HTTP 200. This is synthetic development and held-out
model evidence, not real-room acceptance. The user authorized the OpenRouter key
and raised the aggregate wake-word work ceiling to $800; this corpus reserves
$17.55 within that same ledger. Estimated first-pass speech cost is $4.943408.
Retain reservations after failures/ambiguous transport errors until reconciled.

The generation ran as job `2a116ced7e824a68ae682ff6a61bbd38`, completed with
exactly 7,808 requests (no retries), and preserved 7,808 distinct WAV hashes.
No clip was silent by the documented energy check. The originals total 3.2667 h.
Of 1,120 training standalone target clips,1,030 complete WAVs fit 1.8 s and 1,097
energy spans with 50 ms margins fit 1.8 s; these are duration checks, not ASR proof.
Independent pronunciation/alignment QC is a separate sidecar owned by
`loopy_wake_corpus_qc.py`; no recording was cropped by corpus generation.

The terminal full manifest is `wake/local/stock-corpus-20260921-v1/manifest.json`.
Canonical JSON SHA256:
`e0ec039d62ca693faadf4b39b9a87499411ef504c3da016798d4ee66ae881ac5`;
this matches the retained ledger result. Development's basename-only WAV export
and manifest are in the `development/` subdirectory (512 unique clips), with
canonical manifest SHA256
`ff00f150464dd004c90180f8b44375141f02100c6664c6e44f76a0768f1add9a`.
The development export labels its source synthetic explicitly. The original
terminal full manifest predates that redundant per-row field and retains its
original hash; provenance remains established by its frozen plan.

The immutable source plan is ignored/local:
`wake/local/stock-corpus-20260921-v1/plan.json`.
Canonical JSON SHA256:
`adfdcb4952a767fb9062b958c4169fd5a2136fc6f81d3d328e2b8757a5515cd4`.
The catalog snapshot is beside it. Every request records canonical model, stock
voice, input text, text ID, label, repeat index, price estimate, and stable ID.
Assignments were frozen before any paid request or model score inspection:

| Split | Generator | Fresh voices | Requests |
|---|---|---:|---:|
| Train | MiniMax speech-2.8-turbo | 35 | 4,480 |
| Development | MiniMax speech-2.8-turbo | 4 | 512 |
| Blind test | Kokoro-82M | 22 | 2,816 |

All 14 voices in the earlier 112-clip OpenRouter development set are excluded.
Both Qwen voices were already seen and are not reused here. Development shares
the MiniMax generator with training but has disjoint voices. Blind test has both
disjoint voices and a generator absent from this training corpus. Existing Piper
training originals remain available separately. Do not claim all splits are
fully generator independent or treat the already-inspected 112 clips as blind.

Each voice gets 32 standalone target requests (eight phrase/punctuation variants,
four repetitions), 16 wake-plus-command requests, 48 near confusers and 32 natural
non-target requests. Repeated TTS requests are not guaranteed independent audio:
the final manifest records duplicate waveform hashes. Bare Loopy is negative;
any occurrence of the exact spoken Hey Loopy is positive, including in a command.
Punctuation may affect cadence, but no unsupported speed knob is used or counted
as a distinct speaking rate. The static inventory rejects target phonetic forms
from negative texts; actual generated pronunciation still needs review.

`loopy_wake_corpus.py` uses the authorized existing speech request helper and saves
original MP 3, decoded 16 kHz mono PCM 16 WAV, request metadata, hashes, provider
request ID, and every attempt. No microphone audio, human voice sample, cloning,
credentials, or source code is uploaded. Only stock-voice text requests leave the
machine. Provider errors save status/exception class, not response bodies.

A local exclusive lock prevents simultaneous dispatch. Successes are verified by
hash and never repeated on resume. Only explicit HTTP 429 results retry, at most
three attempts total. An interrupted request without a complete record is
ambiguous and is retained without automatic retry. Model concurrency starts at
8 MiniMax + 4 Kokoro, halves and cools down on rate limiting, and slowly recovers
on successes. Failed/ambiguous requests retain their budget reservation.

Positive originals are **never blindly cropped** to fit the classifier. The
manifest reports duration, non-destructive energy bounds, peak/clipping, and
whether the complete WAV fits 1.8 s. Energy bounds are not word alignment. Long
standalone phrases need a reviewed silence trim or a changed window policy;
wake-plus-command positives require word alignment before target-window feature
labeling and are otherwise retained for later streaming evaluation. All text
labels initially carry `pronunciation_review: pending`.

Commands (normal credential loading only; never display `.env`):

```sh
# Public catalog + frozen plan only; no paid request.
.venv/bin/python scripts/loopy_wake_corpus.py \
  --output wake/local/stock-corpus-20260921-v1

# Authorized generation / safe resume from successful per-attempt records.
.venv/bin/python scripts/loopy_wake_corpus.py --execute \
  --output wake/local/stock-corpus-20260921-v1

# Rebuild metadata from originals without any network request.
.venv/bin/python scripts/loopy_wake_corpus.py --manifest-only \
  --output wake/local/stock-corpus-20260921-v1
```

Keep blind-test audio out of weight/threshold selection. Freeze a candidate and
threshold using development first, then evaluate blind voices once. If that
result influences a new model or threshold, the test becomes development and a
fresh independent test is required.

OpenRouter's [official TTS API](https://openrouter.ai/docs/guides/overview/multimodal/tts)
documents stock voice IDs, MP 3/PCM, model discovery, and character-based pricing.
This corpus uses current catalog prices frozen in `models.json` and reserves
three complete passes plus 15% allowance; actual charges await reconciliation.

## Public read-speech negative evaluation

A separate immutable corpus is frozen at
`wake/local/librispeech-negatives-20260921/manifest.json`. It uses the official
[OpenSLR LibriSpeech test-clean](https://www.openslr.org/12/) archive, licensed
CC BY 4.0 (Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur).
Original FLACs, transcripts, LICENSE, source hashes, and archive are retained.
The archive passed the [published checksum](https://www.openslr.org/resources/12/md5sum.txt):
MD5`32fa31d27d2e1cad72775fee3f4849a9`,
SHA256`39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23`.
No source here is admitted to Loopy classifier training or threshold selection.
Overlap with the frozen speech frontend's pretraining data is unknown.

The deterministic speaker-round-robin selection spans all 40 speakers and 398
complete utterances. Six streams total 3608.41525 s:3216.41525 s of original public
read speech, plus 392 s of explicitly inserted one-second silence between
utterances. This is **not** one hour of a naturally continuous conversation or a
household false-positive-rate measurement. The plan was frozen before feature
extraction or classifier scoring. Transcript screening catches HeyLoopy spelling
variants and joined tokens, including across artificial utterance joins.

`loopy_wake_public_negatives.py` feeds the actual past 32000 samples every 1280
samples to the existing verified `FullWindowFrontend`. It retains every complete
utterance, uses no future padding, and does not reset between utterances within
a stream. A bounded 3-worker process pool writes disjoint regions of a memmapped
float 32 feature array. Each stream keeps its real 2 s cold start; no manufactured
warmup scores are present. The final cache is intended for fixed-threshold public
negative event counts, with scored exposure reported explicitly. Do not call its
result household FPPH or promote a threshold on this held-out cache.

```sh
.venv/bin/python scripts/loopy_wake_public_negatives.py prepare \
  --output wake/local/librispeech-negatives-20260921 --seconds 3600

PYTHONPATH=/tmp/reachy-wake-inference .venv/bin/python \
  scripts/loopy_wake_public_negatives.py cache \
  --manifest wake/local/librispeech-negatives-20260921/manifest.json \
  --output wake/local/librispeech-negatives-20260921/cache-v2 --workers 3
```

The inference PYTHONPATH is the same pinned environment used by the development evaluator.
The initial `cache/` attempt failed before frontend output because application
`.venv` lacks LiveKit; its partial array is retained and never called a valid
cache. `cache-v2/` is the corrected build. Completion requires `cache.json` plus
its verified array hash, not merely the presence of a partial `.npy` file.

The first-hour cache completed in 343.67 s, with 44,958 rows of shape(16,96).
`load_cache` verified its complete-window endpoint sequence, immutable input/array
hashes, dimensions, dtype and finite values. Three independent raw-WAV frontend
probes (rows 0,500,1000) match cached features bit-for-bit; saved in
`cache-v2/feature-parity-probe.json`. No classifier was scored by this producer.

- Source manifest file SHA256:
  `abb27a4651d8548fee2811909a474ffee77f3283bbaaf5324efcd7a4127fac9e`.
- Cache metadata file SHA256:
  `1f30dccd4dc7c5b3b82de1fdaed81cc6c923192f809fc0a71e91642030298176`.

The user/primary agent then authorized the remaining test-clean originals as
additional held-out exposure. `wake/local/librispeech-negatives-remaining-20260921`
contains 2,222 other utterances, disjoint by original utterance ID from all 398
first-hour sources, in 31 streams (5.11863 h including declared silence). Combined
original public read-speech audio duration is 5.40347 h; this includes original
recording pauses and is not a VAD estimate of voiced time. The extra join silence
must be reported separately in any event rate/Poisson interval. Zero events in
the first hour alone has an approximately 3/hour one-sided 95% Poisson upper bound;
it cannot establish a low household false-alarm rate.

```sh
.venv/bin/python scripts/loopy_wake_public_negatives.py prepare \
  --all-remaining \
  --source-corpus wake/local/librispeech-negatives-20260921 \
  --exclude-manifest wake/local/librispeech-negatives-20260921/manifest.json \
  --output wake/local/librispeech-negatives-remaining-20260921

PYTHONPATH=/tmp/reachy-wake-inference .venv/bin/python \
  scripts/loopy_wake_public_negatives.py cache \
  --manifest wake/local/librispeech-negatives-remaining-20260921/manifest.json \
  --output wake/local/librispeech-negatives-remaining-20260921/cache --workers 8
```

The remaining cache runs at the explicitly approved eight local CPU workers.
Public negative sources remain evaluation-only. No test-other corpus was fetched.

The remaining cache completed in 442.38 s and passed `load_cache` validation:
229,577 rows, 31 streams, metadata file SHA256
`f936f6555bf2fb63f8ebad68a7e82c81d63dc3124540202cc4b6c53ad4da87a1`,
feature array SHA256
`caa2985fb1945f9e8e0ad72d9c6f865828fb727a5b2af4d304850bedc841cf05`.
Its frozen source manifest file SHA256 is
`5805b812796bee859c6e8ffd2b5abd8f9b08e6fcd103b15d255b3f28f29433c2`.
Both cache builders exited successfully. No worker or paid corpus job remains
running from this workstream. Generation and public feature preparation are
complete; the frozen candidate evaluation is recorded below.

## Frozen public-negative scorer

`loopy_wake_public_negatives.score(model, threshold, cache, freeze)` and its
`score` CLI require a candidate-selection JSON containing:

```json
{
  "role": "frozen_candidate_selection",
  "selection_role": "development_only",
  "model_sha256": "EXACT_MODEL_FILE_SHA256",
  "threshold": 0.5,
  "source_manifest_sha256s": ["EXACT_DECLARED_HELDOUT_SOURCE_MANIFEST_SHA256"]
}
```

The threshold here is a schema example, not a selected operating point. The
scorer checks model, threshold, declared source, held-out role, frontend identity,
waveform hashes, exposure fields and utterance provenance before loading the
classifier. It rejects targets and manufactured context. Static ONNX batch
sizes (including batch1) and final partial batches are handled explicitly.
The model, cache metadata and selection file are verified unchanged afterward.

Reports carry the model/cache/source/selection hashes, evaluation time, public
false-event counts and per-stream event samples. Detection uses the same
2 s debounce followed by 2 s of real warmup as the production replay policy.
Total stream duration, original read-speech audio duration, inserted join
silence, initial warmups and eligible scoring bins are reported separately.
One-sided 95% Poisson rate bounds are calculated against each exposure; zero
observed events has upper count `-log(0.05)`, approximately 2.9957.
Eligible scoring time counts 80 ms score-opportunity bins; original audio duration
is not VAD-filtered voiced time. These rates do not become household FPPH.

Reports also include namespaced `source_utterance_ids` and
`excluded_manifest_sha256`, so the packager can reject duplicated audio hidden
behind differently named stream manifests. First-hour and remaining test-clean
are disjoint by original utterance ID. No classifier was scored during corpus or feature preparation. Synthetic
fixtures exercise the scorer's all-negative, refractory, batch and freeze checks.
Final focused validation: 29 tests passed (corpus,
existing TTS helper, public source/cache/scorer) and Ruff passed.

## Frozen candidate public results

The primary agent froze `independent_w100` before any held-out public scoring:
model SHA256
`e7aa731010890cce93b151e5ab4e6a4d2db3b83fdb24c738a204d4446d72fdf4`,
threshold `0.9253780245780945`, selection file SHA256
`b20abcd1c2a0835920db25c37e1c80ef9fe5f508c7fe5c27a66c071bcd59db77`.
The selection and reports live under
`wake/local/frozen-selection-20260921-v1/`.

Both public partitions produced **zero false wakes**. The combined wrapper,
`public-combined.json`, passed the candidate packager's exposure/identity and
cross-component utterance-deduplication validation. File SHA256:
`2fd4de608a32f8009bb5dc1a9fe6ab0be91ba7ce9d2286e39a5db9bab00f4549`.

| Exposure | Hours | False wakes | One-sided 95% Poisson upper rate |
|---|---:|---:|---:|
| Eligible original read-speech audio | 5.38331 | 0 | 0.5565/hour |
| Eligible scoring bins, including inserted silence | 6.10078 | 0 | 0.4910/hour |

All 2,620 original test-clean utterances are covered exactly once across the two
partitions. Gross original audio duration is 19,452.480625 s, plus 2,583 s of
explicit join silence. The bounds depend on an approximate stationary Poisson
count model and are not household guarantees. No threshold or weights were
changed after the candidate freeze.

The first scoring pass uncovered a report serializer omission: source utterance
IDs were validated but absent from the returned JSON. The serializer was fixed,
and a successful-path test now asserts the IDs, source archive/exclusion hashes
and selection SHA. Initial outputs remain as `*.pre-provenance-fix.json`.
Repeating the exact frozen evaluation produced identical prior metrics and
per-stream maxima/events; only the missing provenance and execution timestamps
were updated. Current per-partition report hashes:

- `public-first-hour.json`:
  `1c02c05ded8a2beb9e7945ff192a7a4b00e91b28bb2cef09fa98b114a1e9a6a4`.
- `public-remaining.json`:
  `d1e0b4f143dc9bed415ae0846d39806add9337b82374a40473ac872e14d681e0`.

No robot, microphone, paid service, or human-private audio was used in this
frozen public evaluation. Both scorer processes exited successfully.

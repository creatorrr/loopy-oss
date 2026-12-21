# OpenRouter stock-voice wake probe — 2026-09-21

User explicitly authorized the repo's OpenRouter key for additional synthetic
data sources under the unchanged experiment ceiling. Normal dotenv loading only;
no credential inspection, human audio upload, cloning or microphone recording.

The [speech API](https://openrouter.ai/docs/guides/overview/multimodal/tts) uses
`/api/v1/audio/speech` and a speech-filtered model catalog. Generic `/models`
discovery alone missed these models. Prices are per input character. MP3 avoids
assuming an undocumented provider PCM rate; decode locally to16kHz mono PCM16.
Retain the MP3, WAV, generation ID, catalog revision, request and both hashes.

| Generator | Stock voices | Successful clips | Initial HTTP429 |
|---|---:|---:|---:|
| `hexgrad/kokoro-82m` | 6 | 48 | 0 |
| `minimax/speech-2.8-turbo` | 6 | 48 | 0 |
| `qwen/qwen-audio-3.0-tts-flash` | 2 | 16 | 9 |

The nine429 responses were explicitly retried once with one worker and2second
spacing. All succeeded. Original failures remain recorded; no success was
overwritten. Catalog estimate for112 clips:$0.033948. Conservative shared
experiment reservations:$0.50 including the retry, retained until billing is
reconciled. These figures are not an invoice claim.

Each voice says three text-positive variants and five negatives: “Hey Loopy.”,
“Hey, Loopy!”, “Hey loo pee.”; “Loopy.”, “Hey Lucy.”, “Hey Ruby.”, “Hey look
here.”, “Hey looney.” Labels require pronunciation review. Same-voice variants
are correlated, so112 clips do not mean112 independent speakers.
All 112 WAV hashes are distinct, with no exact hash overlap against the old
60,000 speech originals. Durations range from 0.848 to 1.896 seconds; no silent
or digitally clipped waveform was observed. This signal check does not certify
pronunciation. Per-clip RMS/peak statistics remain beside the frozen manifest.

## Frozen-model diagnostic

First full-run model SHA256:
`9213a9d469e6bb67d65e47e38e2630ffce321a7e0258405465751db789b31be6`.
Predeclared threshold0.5. Actual `LivekitDetector`; no inference approximation.
Two synthetic seconds of silence precede and follow each original in a separate
fixture. Uninterrupted scores and production reset/debounce events are both
retained. Consecutive qualifying hops are not separate events.

| Generator | Target clips with a crossing | Confuser clips with a crossing |
|---|---:|---:|
| Kokoro |18/18|11/30|
| MiniMax |14/18|13/30|
| Qwen |6/6|6/10|
| Total |38/42|30/70|

By text, confuser crossings were HeyLucy7/14, HeyRuby8/14, Heylookhere5/14,
Heylooney10/14, bareLoopy0/14. This is evidence to improve discrimination,
not a voice-provider ranking. These are text-provisional any-hit counts,
not phrase-complete recall, calibrated confidence intervals, room FPPH or
physical acceptance. No word/phoneme timestamps were fabricated.

All112 originals are shorter than2seconds: raw cold-start replay has no scored
window, which is recorded as unavailable, not a negative classification.
First fixture's aligned production/upstream parity:39 scored hops, maximum
score difference0, p95 step10.34ms on this workstation. Not a CM4 benchmark.

## Reproduction and retained data

Ignored local directories under `wake/local/`:

- `openrouter-tts-20260921-probe/`:112 initial request records;103 successes.
- `openrouter-tts-20260921-retry/`:nine separately admitted retry records.
- `openrouter-validation-20260921/`:112 verified originals and frozen manifest.
- `openrouter-replay-baseline-20260921/`:112 silence fixtures and full report.

```sh
.venv/bin/python scripts/loopy_wake_tts.py --execute --output wake/local/NEW-PROBE
# Only previously rate-limited requests, under a new budget reservation:
.venv/bin/python scripts/loopy_wake_tts.py --execute \
  --retry-failed wake/local/NEW-PROBE/results.json --output wake/local/NEW-RETRY
.venv/bin/python scripts/loopy_wake_tts_replay.py freeze \
  wake/local/NEW-PROBE/results.json wake/local/NEW-RETRY/results.json \
  --output wake/local/NEW-VALIDATION
/tmp/reachy-wake-training/.venv/bin/python scripts/loopy_wake_tts_replay.py replay \
  --model MODEL.onnx --candidate FIXED-0.5.manifest.json \
  --manifest wake/local/NEW-VALIDATION/manifest.json --output wake/local/NEW-REPLAY
```

Use these voices only for this development validation comparison. If later used
for training, create new held-out voices/generators and fresh room recordings.
The recipe comparison (retired; in git history at 139f75a) retains the previous data
and model and does not activate new weights. Its three runs finished; matched
control vs independent augmentation gave39 vs37 target hits and34 vs18 confuser
hits. These sources proved useful for exposing generalization weaknesses, not
for declaring a winning generator. ElevenLabs was not used: its
[current use policy](https://elevenlabs.io/use-policy) excludes ML
training/evaluation datasets. Provider terms and catalog metadata can change;
check them before expanding generation.

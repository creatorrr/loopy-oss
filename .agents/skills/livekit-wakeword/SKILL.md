---
name: livekit-wakeword
description: Add, train, evaluate, or deploy an on-device wake word ("hey reachy", "ok robot", any custom phrase) with the livekit-wakeword library (Apache 2.0, ONNX, openWakeWord-compatible). Use this whenever the user mentions a wake word, hotword, trigger phrase, keyword spotting, "listen for its name", waking the robot from sleep, or gating a paid live-voice session (GPT-Live, Gemini Live) so it only runs after the robot is addressed. Covers the inference contract (16 kHz mono, ~2 s window), a causal production detector that scores a full 2 s window every 80 ms, feeding it from the Reachy Mini SDK microphone instead of PyAudio, and the YAML training pipeline (synthetic TTS data, adversarial negatives, DET/FPPH evaluation). Prefer this over openWakeWord or Porcupine unless the user explicitly asks for those.
---

# livekit-wakeword

Wake word detection for this Reachy Mini hackpad. livekit-wakeword is the 2026
successor to openWakeWord: same frozen Google speech-embedding front end, but a
conv-attention classifier head that cuts false positives about 100x on the
authors' benchmark (0.08 vs 8.5 per hour, recall 86% vs 69%). Models are plain
ONNX files. The inference package depends only on `numpy` and `onnxruntime`.

Verified against livekit-wakeword **0.2.1** on PyPI (source HEAD 2026-08-01).
`livekit.wakeword.__version__` still reports `0.1.0`; check with
`pip show livekit-wakeword` instead.

## When to reach for it, and where it runs

Use a wake word when the robot should be free and cheap while idle and only
open a live model session once addressed. Pollen's own conversation app does
not use one; it relies on server-side VAD. The primary `loopy_app.py` runtime starts ASLEEP,
closes cloud sessions while asleep, and supports manual wake when no evaluated
classifier is installed.

Two places it can run. Pick one, do not do both:

| Location | Audio source | Pros | Cons |
|---|---|---|---|
| Laptop (this repo's app) | `mini.media.get_audio_sample()` over WebRTC, already flowing in `reachy_audio.py` | No robot-side install, one process, easy to test | Needs the laptop and the media stream up to hear its name |
| Robot CM4 (installed app) | Local ALSA / SDK on the CM4 | Wakes with the laptop off | Needs an on-robot app and a signal back to the laptop; not covered by `research/` notes yet |

The CM4 is a Raspberry Pi Compute Module 4: four Cortex-A72 at 1.5 GHz, 4 GB,
no NPU. The XMOS XVF3800 audio board does AEC, beamforming and DoA in hardware
but has **no on-chip keyword spotter**, so detection is a CPU job either way.

## Inference contract (read before writing code)

- Input: **16 kHz mono**, `int16` or `float32` in [-1, 1]. The robot mic is 16 kHz
  **stereo**; average channels. Any other rate must be resampled (use `soxr`,
  already a dependency of this repo).
- `WakeWordModel.predict(chunk)` is **stateless**. It wants a ~2 s window
  (32,000 samples) and recomputes the mel spectrogram and all embeddings every
  call. Shorter than 12,560 samples returns 0.0, not an error.
- The classifier sees the **last 16 embeddings**, one per 80 ms (1,280 samples).
  Positives were trained end-aligned, so the phrase must have *just finished*
  inside the window. Scoring less often than every 320 ms risks missing it.
- Detection = score >= threshold. **Pinned 0.2.1 reports two operating points:**
  `threshold`/`recall`/`fpph` are the fixed 0.5 point, while
  `optimal_threshold`/`optimal_recall`/`optimal_fpph` are the selected point.
  Normalize all three together; never combine a selected threshold with fixed
  metrics. Then calibrate and validate the actual production streaming adapter
  on independent recordings. A non-0.01 threshold does not prove quality.
- Debounce 2 s after a hit and drop the buffered audio, or one utterance fires
  several times.
- The shipped `WakeWordListener` opens the **default PyAudio microphone**. On
  this WSL workstation there is no ALSA card and the robot mic is not a local
  device, so do not use it here. Feed frames yourself.

### Full-window correctness and measurement

Use `loopy_wake.LivekitDetector`: full **32,000-sample causal**
`WakeWordModel.predict()` on each 1,280-sample / 80 ms hop. Pin ORT intra-op and
inter-op threads to one. Its identity includes the algorithm
`full_window_predict_v1`, window, hop, package versions and model/frontend hashes.
Re-evaluate manifests when any of these change.

The previous 785 ms mel-window / cached-embedding optimization was **not
bit-exact**. A 75-hop noise probe happened to match; a synthesized-speech 125-hop
probe had maximum score error 0.0003248453, mel error about 3.96 and embedding
error about 5.17. The bundled mel ONNX uses whole-input `ReduceMax` and top-dB
clipping, so changing the input window changes its feature normalization.
Do not reuse those cached embeddings or claim the old speedup for the corrected
path. The corrected laptop probes matched exactly across 76 noise and 126 speech
hops, with p95 step times about 17.1/16.9 ms during concurrent checks. These are
laptop observations; CM4 feasibility still requires measurement.

Parity must compare the exact production detector to upstream on the same
complete past 2 seconds at every hop. No future 240-sample shift or manufactured
padding is allowed. Include real variable-level speech, silence transitions,
noise, arbitrary chunking and reset/rearm; noise alone missed the defect.
The skill's `scripts/streaming_detector.py` now delegates to production parity
rather than maintaining another inference implementation.

After reset the detector needs 25 hops (2 seconds) of actual audio before its
first prediction. Record real room audio before a steady-state utterance and
report cold-start/rearm separately; zero padding must not hide the blind interval.

## Integrating with this repo's one-writer architecture

The detector is a **producer**, never an actuator. Follow these rules:

1. Tap audio in `AudioBridge.capture()` **before** the 24 kHz resample: the
   `sample` from the SDK is already 16 kHz. Mono-average it and hand it to the
   detector. Do not add a second SDK reader; `get_audio_sample()` is a queue
   drain and a second consumer would starve the live session.
2. Run scoring off the event loop (`asyncio.to_thread` or a single-thread
   executor). Never block `capture()`; a stall there drops mic frames.
3. On detection, publish an event or a frozen `Intent` into the existing queue
   the motion loop and live session already read. The motion loop stays the only
   caller of `set_target()`. A "perk up" gesture is an Intent with a TTL, not a
   direct motor write.
4. Gate the detector while the robot is speaking. The robot's own speaker leaks
   into its mic despite AEC, and a model that says "reachy" in a reply can wake
   itself. Check `motion.energy_at` or the live session's speaking flag.
5. Follow the Supervisor lifecycle: a wake opens a fresh session and preserves
   the bounded first-request audio once, in order. Never replay old requests or
   effects after a disconnect. Wake-word activation does **not** greet over the
   opening request; only a quiet manual wake may greet. Sleep is explicit only.

Use the existing host's `WakeService` for off-loop scoring, speaker suppression,
bounded ingress and event delivery. For offline evaluation, construct the actual
production adapter with the selected-weight manifest; never select a threshold
by copying this example:

```python
from loopy_wake import LivekitDetector

detector = LivekitDetector("models/hey_loopy.onnx", "models/hey_loopy.manifest.json",
                           evaluation=True)
frames = detector.feed_scores(mono_16khz_samples)
# Each frame records end_sample and score, or None during genuine warmup.
```

## Testing without the robot

- Use `tools/diagnostics/loopy_wake_assets.py parity --model MODEL --manifest MANIFEST
  --wav SPEECH.wav` from the repo root. This exercises the production adapter
  and reports aligned full-window score differences and execution time.
- `tools/diagnostics/loopy_wake_assets.py evaluate` uses annotated, frozen datasets to
  measure detections and missed/early/late/duplicate events. See `wake/README.md`.
- The skill helper `scripts/streaming_detector.py` takes `--model`, `--manifest`
  and `--wav` and forwards to the same production parity command. It no longer
  contains the invalid cached detector or a separate speed benchmark. It requires
  this repo worktree; it is not a standalone copyable inference implementation.
- A generic pretrained model may test plumbing with its own clearly labeled
  assets; it cannot substitute for Hey Loopy or validate phrase accuracy.
- Normal application operation saves no audio. Clips deliberately recorded for
  evaluation stay ignored/local and require participants' agreement.

## Training a custom phrase

Training is a YAML plus one command. Full walkthrough, config field reference,
data sizes and GPU notes: `references/training.md`. Starter config for
"hey reachy": `assets/hey_reachy.yaml`.

The short version:

```bash
uv tool install 'livekit-wakeword[train,eval,export]==0.2.1'   # or pip install
sudo apt install espeak-ng libsndfile1 ffmpeg sox      # phonemizer + audio tools
livekit-wakeword setup --config hey_reachy.yaml         # ~18 GB: Piper TTS, ACAV100M features, RIRs, MUSAN
livekit-wakeword run   hey_reachy.yaml                  # generate → augment → train → export → eval
```

Things that decide model quality more than any hyperparameter:

- **Adversarial negatives.** List what actually sounds like the phrase: the bare
  word ("reachy"), near homophones ("peachy", "preachy", "reach me", "richie",
  "hey ricky"), and phrases the robot itself will say. The Vosk-based Reachy
  project found "reach", "richie", "ritchie" were the confusions in practice.
- **Spelling variants in `target_phrases`.** Piper phonemizes text; "reachy" is
  not in CMUDict and gets split. Add "hey reachie" and "hey reechee" so the TTS
  covers both vowel readings.
- **English only with Piper.** Non-English phrases need `tts_backend: voxcpm`
  and currently score worse; the frozen embedding was trained on English.
- **Size.** `small` conv-attention is the right default for the CM4. `medium`
  is what LiveKit used for their published numbers; it is still tiny (128-d).
- Benchmark a local pilot before estimating generation/training time. Discover
  the actual accelerator; do not infer GPU availability from a sandbox or promise
  a duration. `skypilot/train.yaml` upstream is a possible cloud job, not authority
  to rent a GPU. The `--skip-acav` setup
  flag saves 16 GB but trains against far fewer real-speech negatives; use it
  only for a smoke test, never for the model you ship.

Synthetic validation is model-selection evidence, not a final acceptance set.
The current Hey Loopy dataset, local-first training commands, selected-metric
normalization and acceptance gates are in `wake/README.md`. Freeze source/session
splits before augmentation, and freeze model plus threshold before fresh held-out
room testing. Count event-aligned detections and delay, not any hit in a clip.

The user chose voice-agnostic exact-phrase detection: an external TV or quoted
"Hey Loopy" is a true target; suppress Loopy's own speaker separately. Never train
"say hey loopy" as a negative. Check custom **and generated** negatives for target
phrases and pronunciation equivalents. Bare "Loopy" remains a hard negative.
Real voices stay in ignored local datasets; no voice cloning or uploads follow
from permission to synthesize public synthetic training data.

## Pitfalls seen in the wild

- Training a `conv_attention` head and asking for `--format tflite`: only the
  `dnn` head exports to TFLite. Deploy conv-attention via ONNX.
- Treating `hey_livekit.onnx`'s 0.5 threshold as universal. Each model's
  operating point comes from its own eval.
- Feeding 24 kHz audio from the GPT-Live path. Tap the 16 kHz SDK stream, not
  the resampled one.
- Reintroducing cached 785 ms features because noise-only parity passed.
  Whole-window mel normalization makes that cache incorrect for speech. Measure
  full-window 80 ms-hop runtime cost before CM4 acceptance.
- Letting the robot wake itself mid-sentence. Gate on speaking state.
- Forgetting `GST_PLUGIN_PATH` in a noninteractive shell when testing against
  the live robot stream; see `README.md`.

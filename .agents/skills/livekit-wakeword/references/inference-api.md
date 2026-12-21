# livekit-wakeword inference reference (0.2.1)

Package: `pip install livekit-wakeword` (deps: `numpy>=1.24`, `onnxruntime>=1.17`;
Python >= 3.11). Extras: `[listener]` adds PyAudio; training extras are separate.

Upstream: https://github.com/livekit/livekit-wakeword
Docs: `docs/export-and-inference.md`, source `src/livekit/wakeword/inference/`.

## Pipeline

```
16 kHz float32 mono
  → MelSpectrogramFrontend (ONNX, bundled)   n_fft 512, hop 160 (10 ms), win 400, 32 mel bands, 60–3800 Hz
      frames = (n_samples - 400) // 160      (no centering; 12,560 samples → exactly 76 frames)
      post: x / 10 + 2
  → SpeechEmbedding (ONNX, bundled)          input (batch, 76, 32, 1) → (batch, 96); Google speech_embedding, ~330k params
      sliding window of 76 mel frames, stride 8 frames (= 80 ms)
  → classifier (your ONNX)                   input name "embeddings", shape (1, 16, 96); output "score" (1, 1) sigmoid
```

Both frozen models ship inside the wheel (`livekit/wakeword/resources/*.onnx`)
and are shared by every wake word. Only the classifier is per-phrase.

## `WakeWordModel`

```python
from livekit.wakeword import WakeWordModel

model = WakeWordModel(models=["hey_reachy.onnx"])      # list may be empty
model.load_model("other.onnx", model_name="other")     # name defaults to file stem
scores = model.predict(audio_chunk)                    # {"hey_reachy": 0.93, "other": 0.01}
```

- `audio_chunk`: 1-D numpy, 16 kHz mono. `int16` is divided by 32768; `float32`
  is used as-is. Multi-dim input is flattened, so pass mono yourself.
- Needs at least 12,560 samples for one embedding and 16 embeddings for a score:
  minimum useful length is 12,560 + 15 × 1,280 = 31,760 samples. Recommended
  window is 32,000 (2.0 s). Shorter input returns `0.0` for every model.
- Uses the **last 16** embeddings of the window. Positives are trained
  end-aligned (phrase ends at the window end, jitter ±200 ms).
- CPU only (`CPUExecutionProvider`). 0.2.1 has no `sess_options` parameter; the
  Aug 2026 source adds one for thread control. To limit threads on 0.2.1,
  rebuild the sessions as `loopy_wake.LivekitDetector` does; keep both intra-op
  and inter-op thread counts at one.
- Cost: recomputes the complete window every call. Measure the current model
  and runtime on the actual target; old cached-detector timings and inferred
  Cortex-A72 costs are not acceptance evidence.

## `WakeWordListener` (PyAudio; not for the robot mic)

```python
from livekit.wakeword import WakeWordModel, WakeWordListener

async with WakeWordListener(model, threshold=0.5, debounce=2.0) as listener:
    detection = await listener.wait_for_detection()   # Detection(name, confidence, timestamp)
```

Opens the default PyAudio input at 16 kHz mono, 1,280-sample (80 ms) buffers,
keeps a 25-frame deque (2 s), calls `predict()` on every new frame in a
single-thread executor, pauses after a hit until `wait_for_detection()` is
called again, and clears the buffer on detection. It is the reference for
threshold and debounce behaviour, but it cannot read the Reachy WebRTC stream
or an SDK queue. Reproduce its loop with your own frame source instead.

## Production causal detector

`loopy_wake.LivekitDetector` calls upstream `predict()` on the complete latest
32,000 samples every 1,280 samples (80 ms). It waits for 2 seconds of actual input
rather than padding startup. Reset clears history and readiness. Arbitrary
incoming chunks are accumulated into that exact hop schedule.

```python
from loopy_wake import LivekitDetector

detector = LivekitDetector("hey_loopy.onnx", "hey_loopy.manifest.json", evaluation=True)
for frame in detector.feed_scores(mono_16khz_samples):
    print(frame.end_sample, frame.score)  # score=None during warmup
```

The prior 12,560-sample mel ring with a cache of 16 separately computed embeddings
was not equivalent. Whole-input `ReduceMax` / top-dB clipping in bundled mel ONNX
changes features as the window's loudest sound changes. Noise parity accidentally
passed; a synthesized-speech waveform exposed maximum score difference 0.0003248453, mel difference
about 3.96 and embedding difference about 5.17. A 240-sample future alignment also
fails to test the actual causal inference contract. Do not restore that cache.

Inference provenance includes `algorithm: full_window_predict_v1`, the 32,000
sample window, 1,280 sample hop, classifier/frontend hashes, versions and ORT
thread settings. Use the production parity command with speech and noise,
comparing exactly the same past window at each hop. Corrected laptop probes
matched across 76 noise/126 synthesized-speech hops with p95 about 17.1/16.9 ms
during concurrent checks. No CM4 load verdict follows from these measurements
or from the old cached implementation.

The skill helper `scripts/streaming_detector.py` is now only a thin production
parity CLI, taking `--model`, `--manifest`, `--wav` and optional `--output`.
It requires this repo worktree; importing/copying it standalone is not supported.
Application debounce, echo suppression and asynchronous inference remain in the
existing `WakeService`; do not open another microphone or inference owner.

## Threshold and debounce

- Pinned 0.2.1 exposes a fixed `threshold`/`recall`/`fpph` triple at 0.5 and a
  selected `optimal_threshold`/`optimal_recall`/`optimal_fpph` triple. Normalize
  the selected triple together, then calibrate the actual production detector.
  Freeze threshold/model before the final held-out test.
- Raise it if the robot false-wakes in your room; lower it if quiet or distant
  speakers are missed. Re-test after any change with real mic audio.
- Debounce of 2 s and a buffer reset after a hit stop one utterance producing a
  burst of detections as the window slides past it.

## Exporting and quantising

```bash
livekit-wakeword export cfg.yaml                 # ONNX (default), opset 18, dynamic batch
livekit-wakeword export cfg.yaml --quantize      # also writes <name>.int8.onnx (dynamic INT8 weights)
livekit-wakeword export cfg.yaml --format tflite # openWakeWord-compatible TFLite; dnn head only
```

INT8 is worth trying on the CM4; re-run eval on the quantised file
(`livekit-wakeword eval cfg.yaml -m output/<name>/<name>.int8.onnx`) because
the threshold can shift.

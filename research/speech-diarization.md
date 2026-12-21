# Anonymous speech diarization

Implemented 2026-10-10 as an optional laptop worker beside the perception HUD.
The user selected anonymous people IDs for the first preview; audio uses its
own anonymous IDs and does not equate a visible face with a voice.

## Model and runtime

[NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
is a 100M-parameter streaming model with eight arrival-ordered speaker channels,
including overlapping activity. Its speaker cache persists across chunks.
Pinned model revision: `f667ed73aee57d40cc39428eb768b4fd87a0a29e`.
The native [Transformers implementation](https://huggingface.co/docs/transformers/en/model_doc/nemotron3_diarization)
is pinned at `536ecc007387a50e77603bb5d92100e9b07514cc`.

The initial worker uses float32 CPU inference with four threads, preserving GPU
capacity for the existing local services. `very_low_latency` uses a nominal
640 ms input buffer, emitting 480 ms of activity per step; inference and audio
transport add latency. The processor's exact sample counts include analysis
window overlap. Its 10 ms output logits are converted with sigmoid; activity
threshold is 0.5 and the host requires 80 ms after merging adjacent chunks.
These are initial operating thresholds, not calibrated identity confidence.

2026-10-11 tuning: the host additionally requires a merged mean activity score
of 0.65 before publishing an interval to HUD/Live. In the operator-labeled
single-speaker replay, frame104's spurious second channel lasted170ms at0.548,
while its first channel lasted950ms at0.951. The publication gate removes that
weak interval without imposing a one-speaker cap; strong overlap remains.
Raw worker replies are retained in recorder `notes.jsonl` as `diarization_raw`,
along with generation and time origin. This is a conservative operating change
based on one labeled example, not calibrated diarization accuracy; it may omit
quiet real speech. The model's frame threshold/cache are unchanged.

## Integration and limits

- One existing microphone reader and resampler fan out immutable 16 kHz PCM16
  observations. Inference runs in a private child process with local weights,
  bounded pipes and no SDK handle. No microphone audio is saved by this feature.
- Enable with `--diarization preview|on` (default `off`), also exposed as
  **Speaker tracking** in the operator catalog. Preview stays local; `on` sends
  compact timestamped evidence to Gemini at most once per second, only at idle,
  with `turnComplete=false`. Camera delivery does not gate these text updates.
- HUD preview uses uppercase **VOICE 1/2** badges on aligned recent-activity
  lanes; empty activity produces no repeated silence captions. Internal Dn-Sn
  labels and exact intervals remain in local telemetry. HUD `on` includes speaker context only if diarization is
  also `on`; ER receives that same frame bundle when enabled. Optional
  [voice recognition](voice-recognition.md) can name explicitly enrolled voices;
  diarization alone remains anonymous. There is no audio-to-face association, ASR word alignment,
  audio-source localization or motion authority in this slice.
- A new conversation, sequence/timing gap, queue overflow or worker failure
  clears history and resets the cache/ID namespace. Interrupted inference cannot
  publish into a newer generation. The bounded queue retains at most one second;
  results more than two seconds old are discarded. Lost samples are never
  spliced together while pretending IDs stayed continuous.
- During robot speech and a 500 ms echo tail, feed zeros and discard all
  intersecting labels. This also abstains on a person speaking over Loopy;
  it is conservative echo exclusion, not source separation or an acoustic AEC
  acceptance claim. Cache continuity is preserved during this masking.
- Sleep clears observations and closes the worker. Missing assets, inference
  errors and timeouts leave voice/camera operation available. Runtime status
  includes recent anonymous intervals, faults, resets and measured result lag.
- Eight channels are a model limit, not a reliable speaker count. ID stability,
  missed overlap and room/microphone accuracy still need attended acceptance.
  IDs have no persistence across conversations or process restarts.

## Setup and offline replay

Use the separate worker environment; do not install Torch/Transformers into the
robot host environment or run this model on the robot.

```bash
uv venv .venv-diarization --python /usr/bin/python3.12
uv pip install --python .venv-diarization/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
uv pip install --python .venv-diarization/bin/python -r tools/dev/diarization-requirements.txt
.venv-diarization/bin/python tools/diagnostics/loopy_diarization.py fetch
.venv-diarization/bin/python tools/diagnostics/loopy_diarization.py benchmark --audio /path/to/local.wav --output /tmp/diarization-report.json
```

Weights default to `~/loopy-data/models/nemotron-diarization`; the interpreter
and model paths can be selected in advanced setup. Downloads are explicit;
the runtime operates offline. Benchmark reports include source hash, revisions,
CPU/thread settings, inference p50/p95, compute real-time factor and unscored
tail duration. A faster-than-real-time result is capacity evidence, not a
diarization error rate. The benchmark does not flush the final lookahead, matching
the live discontinuity policy, and reports that tail rather than claiming full
file coverage.

## Validation

Focused integration tests cover overlapping tracks, ID resets, staleness, invalid
outputs, echo exclusion, bounded slow inference, cache/window geometry, private
preview, configuration round trips and idle-only upstream text. Hardware
conversation testing is separate: two people alternating and overlapping,
Loopy playback, occluded/off-screen speakers, a pause, then sleep/wake. Verify
IDs are stable within continuous audio and change after lost continuity.

The 320 ms profile was rejected on this laptop's CPU: on the publisher's public
97.6-second example, 406 streaming calls took 123.0 seconds of inference
(real-time factor 1.261), with 310 ms median and 469 ms p95 compute per call.
This exceeds its 240 ms stride and would accumulate audio backlog. The 640 ms
profile processed the same file in 61.7 seconds (real-time factor 0.632), with
331 ms median and 451 ms p95 compute per call over 202 calls. It scored 96.96
seconds and left a reported 0.64-second tail. This is the selected CPU default.
These timings include the fully populated speaker cache, rather than only short
startup chunks.

276 focused regressions passed. Reports and public-input replay artifacts are
in `/tmp/loopy-diarization/`; `benchmark.json` is the 320 ms comparison and
`benchmark-640.json` is the selected profile. The public example SHA-256 is
`a5fe24b583734f019b658b5038adca39fbdb7bd70e85878e0861d2c5be046e16`.
Speaker accuracy and physical microphone/echo behavior remain unassessed.

A separate 45-second, real-time-paced replay through the actual private worker
and host observation owner produced 93 scored chunks, no faults, no additional
continuity resets, and at most 480 ms of queued audio. Publication lag from the
**end of the scored interval** was 621 ms p95; this is not latency from speech
onset. The test also verified child cleanup on cancellation. It used the same
public example, not Loopy's microphone. Details: `paced.json` in that directory.

Preview deployment: saved configuration revision 4, same control/coordinator
sockets, managed recording `~/loopy-data/sessions/20261010T163747Z-managed/`.
The manager was refreshed to expose the new settings. The first restart's
read-only measured-tuck verification timed out and left the old sleeping backend
running; one controlled retry completed. The replacement reports ASLEEP,
`diarization.mode=preview`, `state=waiting_for_wake`, and null host/local/worker
faults. No wake or microphone trial was performed. Cloud speaker context stays
off until the operator selects diarization `on`.

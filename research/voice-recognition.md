# Persistent local voice recognition

Implemented 2026-10-11 at the user's request. Diwank's four-clip enrollment passed
a fresh held-out local check in three of four windows; live acceptance is pending.
See [enrollment measurements](measurements/voice-enrollment-2026-10-11.md).
Nemotron still supplies anonymous speaker intervals; an optional
CPU worker matches isolated speech to explicitly enrolled local profiles.
Voice names do not imply a face-to-voice association or grant control permissions.

## Model and stream contract

Official [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM)
ONNX weights (CC BY 4.0), revision `f0c48c298fd835726c27956a5d617bad7115627e`,
26.53 MB, SHA256 `7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068`.
The worker verifies the hash and uses two ONNX CPU threads. It consumes 16 kHz
mono PCM16, computes 80-bin Kaldi features (25 ms Hamming, 10 ms shift, temporal
mean normalization), and returns normalized 256-dimensional speaker embeddings.
It has no microphone or SDK handle. Audio and embeddings stay on this machine;
configured HUD/text output can include the matched name upstream.

The existing diarizer supplies sample-clock audio and intervals. Voice matching
retains at most 12 seconds of audio and one pending three-second window per
speaker slot. Mean activity must reach 0.65; overlapping raw speaker intervals
are excluded. Robot playback, discontinuity, scope/generation change and unknown
matches invalidate associations. Two successive independent windows must agree;
names expire after 10 seconds. Timeout or worker failure leaves anonymous labels.
Cosine similarity is not an identity probability. The initial 0.65 threshold
and 0.10 competing-profile margin require room-specific validation.

## Setup and enrollment

```sh
uv venv .venv-voice
uv pip install --python .venv-voice/bin/python -r tools/dev/voice-requirements.txt
.venv-voice/bin/python tools/diagnostics/loopy_voice.py fetch
```

With the existing backend asleep and the speaker ready, capture from its recorder:

```sh
.venv/bin/python tools/calibration/loopy_voice_capture.py \
  --session "$SESSION" --output "$VOICE_DIR/sample-1.wav" --seconds 12 --delay 8
```

The capture tails new microphone frames only. Gaps discard the unfinished
segment and retry within a bounded deadline; disconnected audio is never joined.
The WAV and provenance sidecar are private. Record three separate single-speaker
clips, at least nine seconds each, and a fourth held-out clip. Review for other
speakers, clipping and background noise before enrollment. Do not speak the wake
phrase during a sleeping capture. Keep all media/profiles outside Git.

```sh
.venv-voice/bin/python tools/diagnostics/loopy_voice.py enroll --name Diwank \
  --output "$VOICE_DIR/gallery.json" "$VOICE_DIR/sample-1.wav" \
  "$VOICE_DIR/sample-2.wav" "$VOICE_DIR/sample-3.wav"
.venv-voice/bin/python tools/diagnostics/loopy_voice.py check \
  --gallery "$VOICE_DIR/gallery.json" "$VOICE_DIR/held-out.wav"
```

Enrollment rejects duplicate files, quiet/clipped windows and inconsistent
cross-clip embeddings. Configure `voice_gallery` using the session manager's
current revision; `voice_python` and `voice_model` default to the paths above.
Diarization must be enabled. Missing assets disable this optional feature.
Remove `voice_gallery` to disable matching. Deleting the private gallery removes
its persistent profile; original session recordings follow the existing recording
policy independently.

## Evidence and limits

Public SpeechBrain sample smoke: same-speaker cosine 0.7609; two different-speaker
comparisons 0.1289/0.0990. Embedding inference took 20.7–35.1 ms; a real subprocess
round trip took 54.4 ms. This small smoke is neither recognition accuracy nor a
calibrated operating threshold. Initial naming also needs six seconds of eligible
speech plus diarization/transport latency. Diwank's initial held-out check failed;
adding a varied reference improved a fresh check to three of four windows at the
unchanged threshold. Unfamiliar speakers, overlap and real HUD/Pi delivery still
need attended acceptance.

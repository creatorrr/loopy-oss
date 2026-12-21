# Guided local wake-word readings

Run in a WSL terminal from the repository root:

```bash
.venv/bin/python -m tools.diagnostics.loopy_wake_readings
```

No microphone opens until the participant types `RECORD` and presses Enter.
The default eight-line round pairs Hey Loopy with Ruby/look/Lucy/bare-Loopy
confusers. Read normally; no need to remember the sequence.

- Enter begins the displayed reading; speak, then press Enter to finish it.
- While reading, `r` + Enter discards that attempt and repeats the same phrase.
- `s` + Enter skips; `q` + Enter or Ctrl-C saves and stops.
- Short quiet pauses are automatic. Recording stops after the last line plus
  one second, or after the default three-minute limit. Max permitted limit: ten
  minutes. This is continuous recording between prompts, not push-to-talk.
- `--round requests` supplies wake-plus-command and similar non-target requests;
  `--round ordinary` supplies target-free sentences. Each launch asks anew.

Each session creates a fresh ignored `wake/local/readings-TIMESTAMP-ID/` directory
with mono 16 kHz PCM WAV, an append-only marker journal and a final report. The
directory is private; artifacts are mode 0600. Retries and interrupted attempts
remain saved and explicitly excluded from accepted attempts. No model runs while
collecting, so detection feedback cannot influence pronunciation. No uploads,
robot connection or cloud conversation occurs.

Markers store received PCM sample offsets and monotonic key timestamps. These
bound intended readings; they are **not exact acoustic word boundaries**. Pulse
buffering and human key timing remain uncalibrated. Inspect the waveform before
computing phrase-end latency, especially for wake-plus-command utterances. Labels
mean the displayed prompt was marked read, not independently transcribed speech.
The user must retry mistakes. Collection is local development by default; a fresh
session must be reserved before training/tuning for independent acceptance.

The recorder uses only Python's standard library and the existing `parec` tool.
Scoring is a separate local pass using the candidate's pinned inference
environment and production reset/rearm policy. Do not treat complete collection
as successful recognition or flip the model's evaluation-only flag.

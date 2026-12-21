---
name: gemini-live-duplex
description: >
  Build, review or debug Gemini Live Duplex 1 and Live Interactions v1beta,
  including gemini-live-duplex-1, full-duplex speech, simultaneous transcripts,
  PCM keepalives, interaction.requires_reconnection, tool results, camera frames
  and migration from Gemini 3.8 Live. Use for /gemini-live-duplex.
---

# Gemini Live Duplex 1

Start with [Google's Duplex guide](https://aistudio.google.com/docs/live-api/duplex)
and [Live Interactions reference](https://aistudio.google.com/docs/live-api/live-interactions).
Recheck both before changing wire fields. Google's beta protocol can change.

## Choose the conversation model and transport

- Use `gemini-live-duplex-1` for English-first, overlapping conversation. Use the
  [3.8 skill](../gemini-3-8-live/SKILL.md) for Loopy's existing BidiGenerateContent provider.
  The similarly named `gemini-live-1` uses Live Interactions with different turn semantics.
- Prefer WebRTC for browser/mobile media. Mint interaction-scoped tokens on a backend,
  exchange SDP via `:webrtc`, send audio over RTP and JSON on the `events` DataChannel.
  Never send audio append or manual activity events over that channel.
- Use WebSocket for Loopy's Python host, which already owns a PCM clock, media queues,
  and camera. See [wire guide and Python example](references/protocol.md).
- Capture only during an intentional session. Give notice, obtain applicable consent,
  avoid always-on use and complete promptly. Silence consumes billable session time.

## Preserve the shared timeline

1. Keep receiving while sending audio, playing speech and executing tools.
   A slow tool or blocked speaker must never pause the microphone.
2. Let the model distinguish a short acknowledgment from a correction. Do not
   stop playback on local voice activity. Track each transcript independently.
3. Use short, conversational instructions. Ask the model to acknowledge briefly,
   yield to corrections and avoid narrating internal facts. Prompt steering is
   probabilistic. Use local policy for action permissions and hard stops.
4. Check [continuity, commands and failure handling](references/continuity.md)
   before changing context, reconnects or interruption behavior.
5. Validate with synthetic fixtures first. Record observed behavior separately
   from protocol guarantees. Keep keys, raw interaction IDs and recordings out of git.

## Loopy integration

Read the [migration RFC](../../../research/gemini-live-duplex-rfc.md). The simulator
uses `--mode simulator --live-model gemini-live-duplex-1` with Chord and reconstructed
history. Keep body proposals behind supervisor admission and the single motor writer.
Run `.venv/bin/python -m pytest -q tests/test_duplex.py tests/test_live_history_integration.py`.
Only an attended run can establish physical acceptance.

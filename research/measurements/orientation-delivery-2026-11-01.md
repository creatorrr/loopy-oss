# Gemini orientation delivery — 2026-11-01

Conversational orientation now sends changed sections at an idle, input-quiet
boundary, with the existing two-second minimum spacing. It no longer sends an
unchanged full snapshot every 30 seconds or after each completed response.

The conversation projection excludes the current frame payload, frame revision
and background scheduling deadline. Those remain in their owning state; images
and capture-time annotations still use the existing frame delivery path.
Revision bookkeeping and projection-limit metadata alone do not trigger a
message. Event timestamps in retained conversation and memory remain intact.

Recent transcripts are supplied in full startup/recovery checkpoints, not
repeated in ordinary deltas after exchanges Gemini already participated in.
Pending state changes coalesce to the latest applicable view. Separately queued
response opportunities and their applicability checks remain unchanged.

Capability notices compare the current state with the last state actually sent.
A temporary transition that returns to that state while playback is busy does
not produce a redundant notice. Pruning hints still force capability refresh.
Full orientation checkpoints remain at startup, source-epoch change, detected
pruning and the early compression watermark. There is no new summarization or
session reconstruction in this change.

Validation: 267 Python tests passed across Gemini transport, cognition,
projection, host, app and coordination suites. Regressions cover stationary
semantics across changing frames/times and completed turns, latest-only state
deltas, capability reversions, and full recovery of the latest conversation.
Existing frame/HUD pairing, memory invalidation and resumption tests passed.
Targeted Ruff correctness checks and whitespace checks passed. This is offline
evidence; no live provider or robot session was started or restarted.

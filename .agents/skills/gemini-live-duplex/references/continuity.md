# Continuity and control

Sources: [Duplex limitations](https://aistudio.google.com/docs/live-api/duplex#limitations),
[rolling captions](https://aistudio.google.com/docs/live-api/duplex#rolling-captions),
[reconnection](https://aistudio.google.com/docs/live-api/live-interactions#reconnection)
and [tools](https://aistudio.google.com/docs/live-api/live-interactions#tools).

| Event or constraint | Handling |
| --- | --- |
| output.transcript.start / delta / stop | Map transcript_id to source and a bounded buffer. Commit final deltas once. Treat interim text as disposable. A model start can overlap an open user transcript. |
| Continuous audio | No manual VAD, configurable silence threshold or output.interrupted. Separate acoustic playback, transcript completion and tool completion. |
| function_call | Validate name, arguments, call_id, freshness and scope. Execute once. Send function_result with the same name and call_id, result object and is_error. Keep schema types lowercase and item counts numeric. |
| Slow work | Aim below 15–20 s. Return an honest pending receipt if delegating. Calls may be skipped or continue through interruptions. Check real receipts before claiming success. |
| Context | Silent seeding occurs only at creation. A greeting needs explicit instructions and streaming audio. Custom-function tools-only interaction.update is available on API-key sessions. System prompt changes, Search changes and discrete mid-call text are unsupported. Never invent a function_result without a call. |
| Stream drain | On interaction.requires_reconnection detach the old connection, reconnect to the same interaction ID, and retain transcript/call state. A warm socket can resume audio without a start event. One attached transport at a time. |
| Session loss | Detached or idle Duplex expires after 60 seconds. Active memory lasts at most 24 hours and may be lost on restart. No previous_interaction_id or persistent server history. Fresh interactions need local reconstruction. |
| Unknown step events | Ignore unrecognized echoes. Do not treat returned input frames as model output. |

Duplex supports low, medium (Google default) and high thinking. Use a preset voice
such as Fola. Confirm language and voice behavior on real audio. Duplex is English-optimized.
For Loopy, keep raw audio and screenshots local and use synthetic input for unattended tests.

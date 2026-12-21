# Urgent controls and upload stalls — 2026-10-11

Pi refused Sleep because full_stop e7f44f2a-7296-4032-94cf-e5be8d5df502
remained unknown locally. A read-only coordinator receipt lookup confirmed
completed/accepted and reconciled it without replay. Direct Sleep was accepted
and independent robot state confirmed tucked.

Sleep/Interrupt now use the Python control socket when configured. They remain
available alongside other in-flight work or unresolved receipts, and leave
those receipts intact. New non-stop commands remain blocked during an urgent
stop. Existing deduplication and fresh-epoch checks are retained.

The same recording contained another five-second timeout sending 934 bytes of
audio after PNG traffic. This establishes a send stall, not its root cause.
Compression level 6 measured about 45 ms on an earlier sample, insufficient to
explain a five-second stall alone. The sender now drains queued microphone
audio before offering another video frame and defers video while transport
writes remain queued. Image size, format, compression, frame-rate ceilings and
audio playback reserve are unchanged. Diagnostics now include write-buffer
size and time since the last incoming message.

145 coordinator/Pi tests and 65 Gemini tests passed. A final 28-test direct
control check passed after blocking non-stop commands during stop dispatch.
Tests cover urgent direct Sleep with an unresolved physical receipt, Sleep
alongside pending research, audio-before-video ordering and transport backlog.
Live latency improvement remains to be tested.

Loaded with managed restart 32148403-8ae3-47cb-82be-ee1aba36fe3f. Runtime
is asleep and measured tucked, recording 20261011T071004Z-managed. The idle
Pi pane %9 was reloaded. The historical full_stop receipt is resolved.

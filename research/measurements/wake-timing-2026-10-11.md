# Wake-word timing recovery — 2026-10-11

After the GPT-6 Luna configuration restart, Hey Loopy was enabled but did not
wake the robot. Recorded microphone delivery had 42 receipt gaps over 100 ms
in roughly 95 seconds; the ingress treated these as lost audio and repeatedly
reset the detector's two-second window. Live scores peaked around 0.013.
Continuous offline replay of the same captured PCM peaked at 0.99838, above
the unchanged 0.925378 threshold. Replay alone does not establish streaming
correctness or distinguish every true gap from transport delay.

The single capture reader now preserves GStreamer buffer PTS and DISCONT
metadata instead of using the SDK helper that returns only samples. Ingress
uses source continuity when available and retains receipt-based detection for
other backends. Explicit discontinuities, backwards source time and source
gaps still reset DSP and skip a sequence number. The earliest observed receipt
offset maps source timestamps into local time without letting a delayed first
packet create later false jumps. No model, threshold, gains or motor code changed.

Regression coverage includes delayed packets followed by bursts, a delayed
initial packet, actual source gaps, explicit discontinuities, the native
GStreamer reader, and full WakeService readiness. 34 ingress/audio/recorder
checks and 67 wake/playback checks passed; the additional end-to-end jitter
test brings the focused total to 102. Ruff and diff checks passed.

Loaded by managed restart into session `20261011T073935Z-managed`, revision 14.
Startup discontinuities remained visible; during the subsequent observed idle
window the counter stayed at 42 and the listener remained ready. A live phrase
produced one wake hit and transitioned asleep -> opening -> engaged. The user
confirmed it woke up. Final host status: engaged, no primary or current fault,
no wake error. This is one successful attended wake, not a long-duration or
false-positive evaluation. Loopy was left awake for the user.

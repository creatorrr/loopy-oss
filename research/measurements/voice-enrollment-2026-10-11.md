# Diwank voice enrollment — 2026-10-11

User explicitly requested persistent voice recognition and attended recordings
through Loopy's existing microphone while asleep. No second microphone reader
or robot motion was introduced. Media and profiles are outside Git at
`~/loopy-data/voice/diwank-20261011/`.

Three initial 12-second clips (`sample-1.wav` through `sample-3.wav`) had no
capture discontinuities or clipping. Cross-clip centroid cosine similarities
were 0.6563, 0.7124 and 0.7411. The initial profile `gallery.json`, version
`a30aa1aeac044220`, passed enrollment checks but was not enabled.

A separate 12-second test (`held-out.wav`) failed all four three-second windows:
similarities 0.5923, 0.5756, 0.5127 and 0.5306, below the unchanged 0.65 threshold.
The user confirmed this was their voice with changed position or speaking style.
Normal levels and no clipping did not establish recognition reliability.

An additional attended 12-second recording from that changed position/style
(`sample-4-varied.wav`) had normal levels, no clipping and continuous capture.
Its centroid similarities to the original clips were 0.6592, 0.7214 and 0.7415;
its similarity to the failed test's centroid was 0.7088. These are similarity
measurements, not identity probabilities.

The expanded profile `gallery-v2.json`, version `7ea2ee5ead644529`, contains the
four enrollment recordings. The failed test is excluded from its references.
Matching thresholds are unchanged. Since the failed test informed this revision,
a fresh held-out recording was captured (`held-out-v2.wav`). Capture discarded
seven discontinuous candidate segments before saving one continuous 12-second
segment. Three of four nonoverlapping windows matched Diwank: 0.6618, unknown
at 0.6309, 0.6956, 0.7173. The final two consecutive matches meet the naming rule.
This demonstrates a local match on new speech, not general recognition accuracy.
Unfamiliar-speaker rejection and live diarization/HUD delivery remain unvalidated.

Managed activation completed at revision22 (receipt
`10a7424b-23e2-4e7b-82d6-3d769f713189`). Live status verified asleep with no host
or voice fault; voice worker reports Diwank, gallery version `7ea2ee5ead644529`,
and `waiting_for_wake`. Session: `~/loopy-data/sessions/20261011T132548Z-managed/`.
The manager was refreshed while idle, and other saved settings were preserved.

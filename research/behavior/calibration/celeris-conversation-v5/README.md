# Every-delta Celeris behavior — 2026-10-18

The user explicitly requested sending all transcript deltas to Celeris. Both
incoming and outgoing updates now submit their accumulated text immediately;
the Celeris path no longer replaces pending updates with newer ones. Four reads
may run concurrently. Pending work is bounded at 64, with expiry/overflow
counted as dropped; such failures never block audio or motion. Runtime status
exposes submitted, sent and dropped counts. The ordinary local/OpenAI reader
keeps its previous coalescing behavior.

Meaningful partial text can now propose a reaction before transcript completion.
Incoming deltas open reaction opportunities while the person is speaking;
outgoing reactions use audio onset/ongoing playback opportunities. Subsequent
fragments do not keep interrupting or restarting the same gesture. A new user
utterance, corrected text, semantic reversal or runtime interruption still
revokes old effects. Older parallel responses cannot replace newer text's
interpretation. One performance per utterance is retained.

The v4 semantic floors and visible-motion changes remain: act concentration
0.45, incoming addressed probability 0.65, own-provider origin for outgoing
text, surprise/acknowledgment, and face-follow clearance room. Known holding
text is excluded. Partial text may later change meaning; this is the
responsiveness tradeoff the user requested, not a claim of perfect prediction.

220 focused checks passed, including every-update delivery, four-call
concurrency, cancellation, out-of-order replies and pre-final reactions.
In 54 development model cases, 15/16 eligible cases produced the labelled
reaction; one joke produced an acknowledgment instead. No gestures fired on
the 30 no-evidence cases in this pass. These are correlated development checks,
not independent accuracy or physical acceptance.

Raw captures stay outside Git in
`~/loopy-data/calibration/celeris-deltas-20261018/`. The preceding v3/v4 profiles
remain historical. Loading and physical acceptance are tracked in
`agents.local.md`.

A direct API delivery check submitted six rapid incremental prefixes: all six
were sent and returned valid responses, with zero coalesced/dropped updates,
in 1.25 seconds. A real-composer offline check also verifies that subsequent
user deltas do not cancel an in-progress incoming surprise reaction. These
checks did not move hardware. Reload receipt
`31ec6bcd-1716-4757-9a77-aea12814aae4` loaded v5 asleep with wake Ready and no fault.

The subsequent [full-stream calibration](../celeris-stream-v1/) sent 212 updates
and scored 65 utterances with session-level tuning/validation separation. It
retained 0.45/0.65 provisionally; raising the floor did not solve outgoing cue
selection without losing useful reactions. This is recorded policy evidence,
not physical acceptance or a calibrated correctness probability.

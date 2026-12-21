# Outgoing expression cues — 2026-10-18

Celeris conversation v6 uses separate fixed instructions for Loopy's own
speech. Incoming instructions are byte-identical to v5. Both paths still send
the same structured state and choose from the same ordered act labels; Loopy's
spoken replies contain no added control tags. Confidence floors remain 0.45
for act concentration and 0.65 for incoming addressed probability.

Outgoing instructions distinguish active pondering from neutral description
and reports of earlier thinking. They recognize greetings, farewells,
understated appreciation, assent, refusal, humor and surprise. A complete
meaningful clause can react before the transcript ends; ambiguous prefixes
such as “I suppose” wait for enough meaning. Bare vocal fillers remain `none`.
Recent confirmed turns still help identify what a reply acknowledges.

The ordinary local/OpenAI readers are unchanged. No motion mapping, cooldown,
deadline, concurrency, gain or shell-clearance rule is changed by this prompt.
The client reports `celeris-conversation-v6`, and the combined incoming/outgoing
schema has a new hash. Historical v5 captures remain readable only when the
replay caller explicitly identifies their archived schema.

The regression recordings and frozen response captures stay outside Git at
`~/loopy-data/calibration/celeris-outgoing-20261018/`. `attempt-1/` preserves the
first development pass, including its over-eager vocal-filler acknowledgment.
The final prompt is evaluated against the four existing recorded streams plus
22 newly written synthetic streaming cases in `cases.jsonl`. Earlier recordings
are development/regression evidence; the synthetic cases do not establish live
physical acceptance. Cue labels remain a single annotator's preferences, and
reasonable alternative gestures count as mismatches against those labels.

`report.json` records the final comparison and provenance. Runtime load and
current robot state are tracked in `agents.local.md`.

## Comparison

All confidence floors and controller timing stayed fixed. Scores below are
agreement with the frozen cue labels in offline replay, not measured motion.

| Outgoing speech | v5 | v6 |
| --- | ---: | ---: |
| Recorded target cues matched | 13/26 | 18/26 |
| Recorded mismatches | 7 | 1 |
| Recorded matches within 1.5 s | 10 | 13 |
| Fresh synthetic target cues matched | 7/10 | 8/10 |
| Fresh synthetic mismatches | 3 | 1 |

Incoming recorded results stayed at 17/19 target cues, with no mismatches.
The four fresh incoming checks also stayed unchanged. Median request time
was 0.32 s and p95 was 0.91 s across final candidate captures.

The remaining recorded mismatch is a correction using the existing `still`
mapping where the annotation preferred a disagreement gesture. A fresh quote
about amazement still triggered a surprise cue. These remain known limits;
the prompt does not guarantee correct interpretation of quoted emotion.
The existing repeat limit can also delay or suppress an otherwise suitable cue.

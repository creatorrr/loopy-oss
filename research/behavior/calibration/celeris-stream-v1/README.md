# Celeris streaming calibration — 2026-10-18

This experiment evaluates the `celeris-conversation-v5` contract on complete
recorded conversations. Each partial transcript and final update is submitted
through the production four-request broker. Earlier sentence-level development
cases cannot measure premature reactions or the effect of repeated partials.

`report.json` contains aggregate results and provenance hashes. Raw conversation
text, annotations and API responses remain outside Git, under
`~/loopy-data/calibration/celeris-stream-20261018/`.

## Result: keep 0.45 / 0.65 provisionally

Sent 212/212 updates with zero queue drops across four recordings. Seven reads
were canceled or timed out; they remain in the outcome counts. There are 26
tuning and 39 held-out scored utterances after exclusions.

At the current act floor **0.45** and incoming addressed probability **0.65**:

| Held-out speech | Desired reactions | Unexpected/mismatched cues | Median time to a matching cue |
| --- | ---: | ---: | ---: |
| Incoming | 9/10 | 0 across 18 utterances | 0.32 s |
| Outgoing | 9/16 | 5 across 21 utterances | 0.87 s |

All nine matching outgoing cues were within 1.5 s. There were two reactions on
negative outgoing utterances, and one premature outgoing reaction. Counts of
mismatches include that premature reaction; they are not independent totals.

The selection rule chose 0.90 as the only zero-mismatch tuning floor. On the
locked held-out pass it suppressed every reaction, missing all 26 eligible
cues, so it failed promotion. Lowering to 0.35/0.40 added one timely tuning cue
and another mismatch; raising to 0.55 lost a timely cue without removing a
mismatch. A threshold-only change does not resolve this tradeoff.

Keep the existing floors; **no production settings, prompt, motion or daemon
were changed by this calibration**. Outgoing speech-to-gesture interpretation
needs work before another threshold promotion. These cue annotations are one
annotator's preferences: acknowledgments, corrections and narrated thinking
can reasonably map to different gestures. The counts are agreement with frozen
annotations, not independently verified error probabilities.

## Method

- Extract actual host `user_text` / `assistant_text` observations, including
  provisional/final flags, scope changes and interruptions. Preserve the
  recorded SDK enqueue predictions for audio onset and duration.
- Split by entire recording: two October 18 recordings for threshold selection,
  two October 11 recordings for validation. Keep all prefixes of an utterance
  together. Exclude normalized text shared with development/tuning data from
  validation scoring, while retaining it as conversation context. Exclude
  final-only closing flushes from scoring.
- Freeze annotations before looking at model responses: permitted gestures,
  the first prefix that supports them, and a 1.5-second reaction target. Count
  wrong/premature reactions, missed cues and response time **per utterance**,
  separately for incoming and outgoing speech.
- Preserve original timestamps and bursts. Shorten only idle gaps over three
  seconds during API capture; keep the original logical clock for context age,
  expiry and scoring. Preserve failures and cancellations; do not retry them.
- Run the actual `BehaviorController` against captured responses, including
  cooldowns, current-scope checks and response order. Simulate immediate motion
  acceptance/start; do not connect to the robot. This measures policy behavior,
  not actual motion completion or downstream speaker timing.
- Sweep act concentration 0.35–0.90 in 0.05 steps and incoming addressed
  probability 0.55–0.95 in 0.05 steps. Choose fewest wrong utterances, then most
  timely reactions, then most covered cues, then proximity to 0.45/0.65.
  Lock that selection before evaluating validation. Promote only if held-out
  wrong reactions do not increase and timely coverage improves.

This is a small, single-annotator recorded-data pilot. It does not establish a
population false-trigger rate, calibrated correctness probabilities or physical
acceptance. A concentration floor of 0.45 does not mean 45% correctness.

## Reproduce a recording

```bash
.venv/bin/python tools/evaluation/loopy_behavior_stream_eval.py extract \
  --source ~/loopy-data/sessions/RECORDING/app_events.jsonl \
  --output /PRIVATE/stream.fixture.json
# Add/freeze labels and explicit exclusions before inspecting model responses.
.venv/bin/python tools/evaluation/loopy_behavior_stream_eval.py capture \
  --fixture /PRIVATE/stream.fixture.json --output /PRIVATE/stream.capture.json
.venv/bin/python tools/evaluation/loopy_behavior_stream_eval.py replay \
  --fixture /PRIVATE/stream.fixture.json --capture /PRIVATE/stream.capture.json \
  --act-floor 0.45 --addressed-probability 0.65 --output /PRIVATE/report.json
```

Capture uses the existing Celeris key from the local environment file; no raw
transcript or key is printed by the CLI. `test_behavior_stream_eval.py` verifies
timing/denominators, cooldown across utterances, scope cancellation, input
fingerprints, recorded boundaries and every-delta capture.

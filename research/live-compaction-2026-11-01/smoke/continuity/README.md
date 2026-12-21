# Historical replay and continuity smoke

2026-11-01. **Historical PNGs inside initial `clientContent` were accepted and
used semantically by `gemini-3.8-live-extended-thinking`.** All six reconstructed
image-history sessions answered all seven fixture questions correctly. Removing
the historical images removed the two image-only answers; the model said
unknown rather than inferring them from the deliberately incomplete text.

This is synthetic real-provider evidence for the proposed history representation.
It is not native sliding-window compression, an end-to-end Loopy runtime test,
a physical demonstration, or proof of long-conversation reliability.

## Results

| Question / behavior | History with images | Same history without old images | Eight-entry orientation analogue |
| --- | --- | --- | --- |
| Corrected referent: orange triangle | 6/6 | 0/3; unknown | 0/6; unknown |
| Added marker: white square | 6/6 | 0/3; unknown | 0/6; unknown |
| Old images distinguished as remembered | 6/6 | 3/3 | 6/6 |
| Unplayed steps: glue, then clamp | 6/6 | 3/3 | 0/6; unknown |
| Completed Activity outcome: rest 13 minutes | 6/6 | 3/3 | 6/6 |
| Latest checkpoint: MAPLE / ORBIT / VELVET | 6/6 | 3/3 | 6/6 |
| Distinct current scene: red square | 6/6 | 3/3 | 6/6 |
| No content during 1.25-second bootstrap observation | 6/6 | 3/3 | 6/6 |
| No tool-call requests | 6/6 | 3/3 | 6/6 |

Every session completed normally. All 15 answers were manually checked against
the source and images. The unknown answers are expected consequences of omitted
evidence, not transport or parser failures. No unsupported answer was observed
in the final matrix.

## Fixture and experimental design

The historical scene contains a blue circle and orange triangle. A black arrow
points to the triangle. An assistant first guesses the blue circle; the user
corrects it to the arrow's target without naming the target's color or shape.
A later image adds a white square marker, again without text identifying its
appearance. Neither visual answer appears in the historical text or captions.

An assistant explanation contains dry-fit, glue, and clamp steps. A subsequent
device-playback record explicitly says only dry-fit was played; the remaining
generated words were not played and no acknowledgement occurred. A delayed
bench-check Activity later completes with the 13-minute outcome, represented as
textual historical evidence. Unrelated exchanges push the early material beyond
an eight-entry transcript buffer.

The newest complete exchange changes the checkpoint word at each generation:
MAPLE, then ORBIT, then VELVET. The source grows between generations. Generation
1 removes unrelated filler from the reconstructed history. Generation 2 also
removes the superseded initial wrong guess and duplicate establishing frame,
while retaining the exact correction, necessary image, delivery record, tool
outcome, and recent exchanges. Every reconstruction is derived from source
records, not from a previous model-generated summary or test answer.

Each session additionally receives a synthetic current video frame showing a
red square. This checks that the older orange triangle and white marker remain
distinguishable from the newer view. There is no camera capture.

Three arms:

- `images`: chronological user/model turns, inline historical PNGs, textual
  tool/delivery records. Three generations, two repetitions: six sessions.
- `text_only`: identical selected turns with historical-image parts removed.
  Three generations, one repetition: three sessions. All still get the current
  synthetic frame. This is the visual-answer ablation.
- `bounded_orientation`: uses the repository's `freeze`, `conversation_view`,
  and `render` functions with the last eight source entries and current Activity
  outcome. Three generations, two repetitions: six sessions. This is a
  **synthetic projection analogue**, not the exact running coordinator buffer:
  the source includes internal event text that is not necessarily retained as
  a real user/assistant transcript entry by the production coordinator.

## Wire behavior established by this run

The setup uses the runtime's current literal defaults for model, voice
(`Laomedeia`), thinking (`LOW`), media resolution (`MEDIUM`), and compression
thresholds. The harness reads these defaults through Python AST to avoid loading
the robot/media stack. It uses a small test-specific system instruction, not
Loopy's full production persona/system prompt.

The exact [setup](setup.json), [history payloads](wire/),
[synthetic source records and images](fixtures/), [raw responses](results.json),
[manual adjudication](adjudication.json), and [hash manifest](manifest.json) are
preserved here. None contains credentials or key-bearing URLs.

1. Send setup with `historyConfig.initialHistoryInClientContent=true`.
2. Wait for `setupComplete`.
3. Send selected historical `user`/`model` turns in one `clientContent` payload.
   Historical PNGs use `parts[].inlineData` with `mimeType=image/png`. The last
   historical turn can have role `model`; `turnComplete=true` closes hydration.
4. Observe no server content/tool request for 1.25 seconds. This is a bounded
   silence observation, not a prefill-completion acknowledgement.
5. Send the new current PNG through a standalone `realtimeInput.video` message.
6. After 0.4 seconds, send the fixed question through `realtimeInput.text`.
7. Collect output transcription while discarding all generated audio. Continue
   through `interactionStatus=IDLE`, not just the first `turnComplete`.

This matches the documented initial-history mechanism in the
[Live API reference](https://ai.google.dev/api/live#HistoryConfig); the image
uptake and bounded-silence claims above are new observations from this run.

The historical tool outcome is plain text and the question explicitly requests
no tools. A declared `bench_check` function acts only as a trap; any request
would be recorded and rejected without execution. Zero requests therefore
establishes no inadvertent calls **in this setup**. It does not validate replay
of actual historical `functionCall`/`functionResponse` parts or production
tool-ledger transfer.

## Pilot and scoring corrections

The first completed [pilot](pilot.json) bundled the current video and query text
inside the same `realtimeInput` message. It correctly answered all six historical
questions but called the current-frame appearance unknown. The final matrix
sends video and text separately, which worked in all 15 sessions. One pilot is
insufficient to claim all combined-field payloads fail; the observed difference
is preserved as an integration detail to investigate if that send shape is used.

The pilot's provisional whole-answer keyword screen also incorrectly matched
`red` inside `remembered`. Manual inspection caught this; the current-frame
predicate now uses a word boundary and the pilot score is corrected with its
original answer retained. An initial matrix session was interrupted before a
completed result while this was repaired. The final matrix was then run afresh.

In the final matrix, the keyword screen missed the valid phrase `Image time:
memory` in one bounded-orientation answer. Raw automated checks remain untouched
in `results.json`; `adjudication.json` records the corrected manual result for
that case and the review of every other answer. The report uses manual results.

## Scope and design implications

- The transcript-plus-selected-image representation now has direct, small-scale
  provider evidence. Historical image use is stronger than mere schema
  acceptance: both visual answers vanish under image ablation.
- Exact correction, incomplete-playback annotation, textual tool outcome, and
  newest complete exchange survived the three simulated reconstruction stages.
- The bounded projection cannot recover information absent from its retained
  entries. Here it abstained honestly; this is not evidence of a provider fault.
- The active context was small: reported prompt counts ranged approximately
  4.0k–5.1k. No server pruning or long-context degradation was exercised.
- The minimal fixture is deliberately unambiguous. Six repeated image sessions
  on one scene do not establish real-room visual accuracy, clutter robustness,
  general calibration, or semantic fidelity on arbitrary recordings.
- User/model raw-audio historical replay, real tool-part replay, actual cutover
  while speech is playing, and production personality continuity remain untested.
- First-audio times are recorded for reproducibility, not compared as a latency
  experiment: histories differ and order was not randomized. Use the separate
  latency probe for handoff/cache conclusions.
- No robot connection, motor command, microphone capture, speaker playback,
  production configuration change, application restart, or deployment occurred.

## Reproduction

From the repository root, generate fixtures without provider calls:

```bash
.venv/bin/python research/live-compaction-2026-11-01/smoke/continuity/probe.py
```

Run the bounded final matrix using the existing ignored repository Gemini
credential configuration:

```bash
.venv/bin/python research/live-compaction-2026-11-01/smoke/continuity/probe.py --live --repeats 2 --ablations
```

The run uses 15 fresh sessions. A separate completed pilot and one interrupted
pre-matrix session bring this investigation's total to 17 attempted sessions.
Ruff checks and fixture generation passed. Re-running overwrites generated
fixture, wire, setup, and result files; manual adjudication is a separate step.

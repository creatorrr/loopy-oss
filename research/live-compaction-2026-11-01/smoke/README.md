# Live compaction smoke results

2026-11-01. Three delegated probes tested the decisions left open after the
[second consultation](../round-2/README.md). These are bounded synthetic
experiments against real providers. No production app code or settings were
changed; no robot, microphone, camera or speaker was opened. The continuity and
latency probes used separate provider-call windows to avoid experiment-induced
contention between them.

## Decision

Proceed with the first reconstruction representation: chronological exact
dialogue, selected historical images, textual tool outcomes, explicit delivery
status and a protected recent tail. There is now direct provider evidence for
historical-image uptake, including facts that disappear when images are removed.

Implement sequential handoff as the first measurable integration. Preserve the
ability to prepare a replacement session early: the image-heavy timing results
show a modest response-latency benefit, but the extra wait increases sequential
elapsed time. Actual overlapping-session catch-up and audible continuity were
not tested. Do not make correctness or budgeting depend on cache reuse.

Decision-based frame selection is promising enough for the background pipeline,
with an explicit acceptance condition against reintroducing superseded targets.
Keep older-history summarization and raw-audio replay outside the first slice.

## Results at a glance

| Probe | Result | What it decides |
| --- | --- | --- |
| [Historical replay and continuity](continuity/README.md) | 6/6 image-history sessions answered all seven checks across three source-based reconstruction stages; 15 final matrix sessions completed | Exact dialogue plus historical PNGs can carry corrected visual facts, unfinished steps and newest exchanges into fresh sessions |
| [Handoff latency and cache behavior](latency/README.md) | 30 timed fresh sessions plus one warmup; all 60 timed first/established answers correct | Measure actual app cutover next; early preparation may help, but no cache-reuse claim is established |
| [Decision-model frame selection](selection/README.md) | All required evidence in 10/10 cases with 15 images, versus 20 for each fixed baseline; 9/10 clean selections because one extra superseded target survived | Use bounded complementary selection with STOP, and test exclusion of obsolete references |

## Continuity

The historical scene deliberately encoded its corrected orange-triangle target
and added white-square marker only in image pixels. A later current frame showed
a red square. Six image-history sessions correctly distinguished all of these,
retained the explicitly unplayed glue/clamp steps, a completed Activity's result,
and a checkpoint word that changed at each reconstruction stage.

Three full-text sessions with historical images removed correctly answered
unknown for both image-only facts. Six bounded-eight-entry projection analogues
also lacked the older unfinished explanation, while retaining their supplied
recent facts. These are useful evidence-removal controls, not provider failures.
The bounded arm is an analogue, not an end-to-end replay of the production
coordinator buffer.

All 15 matrix sessions had no content during the 1.25-second bootstrap observation
and no tool requests. Tool records were text and the follow-up explicitly asked
for no tools; actual function-part replay remains untested. A pilot returned
unknown for the current frame when video and query text were bundled. Separate
messages with a 0.4-second gap worked in the final matrix; this is a working
probe recipe, not proof that combined messages always fail or that 0.4 seconds
is necessary.

Full synthetic answers and manual adjudication are preserved. Two keyword-screen
issues were caught and documented rather than allowed to determine the results.
The provider contexts were only about 4.0k–5.1k tokens. No actual native pruning,
recursive model-summary quality, raw-audio replay, or physical cutover was tested.

## Timing

The timing harness used current model/voice/thinking/media defaults with a short
synthetic system prompt, no tools, text questions, and discarded output audio.
Returned context sizes were approximately 9k tokens for small text, 34.4k for
large text, and 36.6k for large text plus eight synthetic images. Each condition
had three repeats in seeded mixed order. The established-session follow-up
asked about a distinct matched fact set, counterbalanced against the first query.

Selected medians, in seconds:

| Condition | Query to first received audio | Connection start to first received audio |
| --- | --- | --- |
| Large text, immediate query | 1.213 | 2.651 |
| Large text, 2 s after completed hydration | 0.976 | 4.437 |
| Large text plus images, immediate query | 1.765 | 2.880 |
| Large text plus images, 2 s after completed hydration | 1.271 | 4.659 |
| Large text plus images, 2 s with history open, then close/query | 1.284 | 4.561 |

The image-history median query latency improved by about 0.49 seconds after the
completed-history wait. This is a possible benefit of overlapping preparation,
not a reason to insert a two-second foreground delay. Similar open/closed-history
results do not prove a specific internal prefill mechanism or expose a readiness
acknowledgment. Three repeats do not establish a tail-latency bound.

The cache probe warmed a canonical prefix and used unique early mutations in
comparison trials. Mutation effects were inconsistent: about +0.12 seconds for
large text and -0.13 seconds for large text with images. Cached-token fields were
absent, not zero. This run establishes no dependable cross-session cache benefit.

These times exclude microphone/VAD, the app's admission and playback reserve,
robot transport, and audible output. They cannot by themselves decide whether
an actual conversational handoff sounds awkward.

## Frame selection

OpenAI Decisions `gpt-6-luna` made 28 valid requests: 18 primary sequential choices,
six choices for three input-order permutations, and four choices for two
contact-sheet checks. The corpus and hidden coverage labels were frozen before
calls. The model received images, transcript, IDs, times and prior selections,
not the labels or answer-bearing captions.

With a two-image maximum over ten constructed cases, required evidence/appropriate
zero-image behavior was complete in 10/10 selections, versus 2/10 for uniform
endpoints and 4/10 for the designated speech boundaries. Two verbal-only cases
correctly selected zero images. On the eight visually relevant cases alone,
coverage was 8/8 versus 2/8 and 4/8. The fixed baselines had no verbal-only gate.

One correction case selected the correct frame and then added a solely superseded
wrong-target frame instead of STOP. This repeated under upload permutation.
Thus clean selections were 9/10, not 10/10. A held-out correction-and-stop set
should be part of the selector's next acceptance check. If an obsolete target
is intentionally retained as correction history, it needs explicit historical
labeling rather than being an unqualified extra image.

Median request time was 0.295 seconds, maximum 4.974 seconds; median complete
primary episode time was 0.758 seconds, maximum 6.705 seconds. This supports a
background role in this small run. The fixtures are simple drawn scenes and
cannot establish real robot-camera accuracy or superiority over stronger cheap
heuristics. The three permutations and two contact-sheet cases are limited
representation checks, not general robustness evidence.

## Next implementation boundary

1. Build source-recorded interaction blocks and source-based reconstruction,
   preserving a bounded recent tail and compact unfinished-work records.
2. Keep dynamic orientation after the reusable historical prefix and retain
   deterministic serialization without assuming cache hits.
3. Integrate bounded frame selection with STOP and correction-aware validation.
4. Measure real app cutover and buffered incoming speech. Add warm overlap only
   if the actual interruption justifies it, with explicit N-to-M tail catch-up
   and single ownership of live input and output.

The remaining raw-audio/tool-part fidelity and real-scene evaluations can be
separate follow-ups. They do not block implementing the tested representation.

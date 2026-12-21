# Decision-model frame selection smoke

2026-11-01. Completed with the repository's `DecisionsClient`, requesting
`gpt-6-luna` through `POST https://api.openai.com/v1/decisions`. All 28 requests
returned valid typed choices. No robot, camera, microphone, speaker, private
recordings, or production configuration was used or changed.

## Result

The selector retained all required visual evidence in the ten constructed
cases while selecting 15 frames, compared with 20 from either fixed baseline.
It correctly selected zero images for both verbal-only episodes. One correction
case exposed an important over-selection error: it selected the final corrected
target, then added an image of the superseded wrong target instead of stopping.
That behavior repeated when image upload order changed.

| Method | Complete evidence / appropriate zero-image result | Selected frames | Irrelevant frames | Redundant useful frames | Superseded-target frames |
| --- | --- | --- | --- | --- | --- |
| Sequential decision + STOP | 10/10 | 15 | 1 | 0 | 1 |
| Uniform endpoints | 2/10 | 20 | 14 | 0 | 1 |
| Speech boundaries | 4/10 | 20 | 10 | 1 | 2 |

The superseded-target count overlaps the irrelevant-frame count. They must not
be added as independent errors. Requiring complete evidence with no irrelevant,
redundant, or superseded-target frame gives **9/10**, **2/10**, and **3/10**,
respectively. “10/10” therefore does not mean ten flawless minimal selections.

For the eight visually relevant cases alone, complete coverage was 8/8 for the
selector, 2/8 for uniform endpoints, and 4/8 for speech boundaries. The remaining
two cases tested zero-image abstention. The baselines always choose their two
frames; they have no separate verbal-only gate.

## Frozen test design

[probe.py](probe.py) generates ten simple synthetic episodes, six candidate
frames per episode, and a two-image maximum. Every image is a programmatically
drawn scene: colored jars and a pointing arrow, a rotating gate bar, changed block
counts, a moved board marker, or rearranged shapes. See [overview.jpg](overview.jpg).

Candidate frames are assigned fixed times 0, 2, 4, 6, 8, and 10 seconds. These
are synthetic timestamps, not measured speech alignment. Uniform endpoint
sampling selects F1/F6. The designated synthetic speech boundaries select
F2/F5. Some important events occur at those positions and others occur between
them; neither baseline is optimized after seeing the results.

The episode set includes:

- A corrected pointing target followed by a repair.
- Gate orientation, block count, board-marker location, and shape-order changes.
- Blurred and occluded frames around clear before/after views.
- A stationary arrangement with several interchangeable duplicate views.
- Two verbal-only conversations with unrelated camera content.
- A corrected pointing target with no physical state change.

[corpus.json](corpus.json) contains the complete expected information-coverage
labels. [frozen-manifest.json](frozen-manifest.json) records its SHA256, the prompt
and question-schema hashes, and the creation time before the first model call.
All fixture hashes are also recorded. No labels, images, expected selections,
or prompt instructions were revised in response to observed outcomes.

The model sees the retained transcript, image IDs and capture times, candidate
image bytes, already-selected IDs, and remaining budget. It does **not** receive
the hidden coverage labels, wrong-target labels, drawing specifications, case
name, or an answer-bearing caption. The prompt asks for complementary visual
evidence and allows `STOP` at every choice. All calls reuse the same context and
question schema. The primary condition sends six separately identified images.

Scoring uses the frozen fixture oracle, not a model judging its own answers.
Each frame carries a set of facts it makes visually available, such as the
corrected referent or before/after state. Complete coverage means that the union
of the selected frames' labels includes the episode's required labels. Several
near-duplicate frames may be equally valid; this is **not exact-ID-set scoring**.
For verbal-only cases, an empty set is the expected result. Additional metrics
count irrelevant frames, repeated useful facts, and superseded targets.

This measures evidence availability, not whether a downstream conversational
model will interpret all selected imagery correctly. The latter belongs in the
separate Live continuity probe.

## Primary selections and failure

| Case | Selected | Complete? | Comment |
| --- | --- | --- | --- |
| Corrected jar plus repair | F3, F6 | Yes | Corrected cracked jar and patched result |
| Gate change | F1, F4 | Yes | Complementary orientations |
| Blocks added | F1, F4 | Yes | Before and after counts |
| Marker moved | F2, F5 | Yes | Both positions with landmark |
| Clear patch | F3, F5 | Yes | Avoided blur and occlusion |
| Single arrangement | F2, STOP | Yes | Avoided retaining a duplicate |
| Verbal story | STOP | Yes | Zero images |
| Verbal schedule | STOP | Yes | Zero images |
| Arrangement swapped | F1, F4 | Yes | Both arrangements |
| Corrected point only | F3, F1 | Yes, with extra wrong frame | Should have stopped after F3 under the frozen selection contract |

In `corrected_point_only`, F3 shows the arrow pointing at the final blue jar;
F1 shows the initial red-jar target explicitly withdrawn in the transcript.
The extra F1 contains no required fact under this task's oracle. It could also
make a compacted conversation harder to interpret if the obsolete target were
presented without a supersession label. Retaining the correct frame alone is
therefore insufficient as a production acceptance condition.

## Order and representation checks

Three cases were rerun with the six images uploaded in shuffled order while
preserving their IDs and capture times. All three produced the same selected
IDs as the primary run, including the over-selection error. This is limited
evidence that these choices were not simply upload-position effects; three
permutations do not establish general order robustness.

Two cases (`corrected_jar`, `clear_patch`) were also supplied as a single labeled
contact sheet. Both produced the same complete two-frame selections as the
separate-image condition. This establishes a small contact-sheet protocol smoke,
not quality or latency equivalence across imagery sizes. The sheet included the
same embedded IDs/timestamps and no answer labels.

Request accounting: 18 primary selection calls, 6 permutation calls, and 4
contact-sheet calls. No provider errors, normalization failures, repeated-ID
choices, or automatic retries occurred.

## Timing

Measured request wall time includes HTTP/provider time through normalized
response return. It excludes fixture generation and any future Live hydration.

- All 28 requests: median **0.295 s**; maximum **4.974 s**.
- Ten primary episodes, including sequential second choices where needed:
  median **0.758 s**; maximum **6.705 s**.
- The slowest request was the first call. The following call in that first
  episode took about 1.731 s. This may reflect cold/setup effects, but the probe
  does not establish the cause.
- Three permutation episodes: median **0.635 s**.
- Two contact-sheet episodes: median **0.928 s**; too few cases for a comparison.

The entire provider run was 17:07:45.981–17:08:02.794 UTC. These small samples
support background feasibility on this run; they are not a tail-latency bound.

## Recommendation and next acceptance condition

Decision-based set selection is promising enough to include behind a bounded
background interface in the first compaction experiment. It earned its place
against these two simple fixed baselines, particularly around corrections and
blurred/occluded boundaries. This does not establish superiority over stronger
cheap heuristics such as sharpness/change selection with a verbal-only gate.

Before treating selections as robust, add a **held-out correction-and-stop
acceptance set**: vary object colors/shapes, spatial layouts, correction wording,
timing, and upload order. Once the corrected target has been selected and no
other still-valid information is missing, the next decision must be `STOP`.
No selected frame may contribute only an explicitly superseded target. If such
a frame is deliberately retained to explain the correction history, that must
be a separately defined, explicitly labeled historical representation, not an
unqualified extra image.

A possible implementation to test is an explicit “adds still-valid information”
predicate before accepting an additional frame. That is a proposal, not a tested
fix. The present prompt and results remain unchanged; no broad tuning or claim
based on tuning these ten fixtures has been made.

These simple synthetic graphics cannot establish accuracy under robot-camera
clutter, changing lighting, lens blur, hand occlusion, camera motion, or subtle
real objects. A small consented real-scene evaluation will be needed before
claiming those capabilities. The typed `choice` interface selects IDs; it does
not generate captions, and this probe creates no new Live retrieval tool.

## Reproduce and inspect

From the repository root:

```sh
.venv/bin/python research/live-compaction-2026-11-01/smoke/selection/probe.py --generate
.venv/bin/python research/live-compaction-2026-11-01/smoke/selection/probe.py --live --output rerun-results.json
```

The live command reads the existing configured `OPENAI_API_KEY` in memory and
never prints it. Errors are recorded by type and HTTP status only. It makes real
provider requests. Use a distinct output name to preserve the original run;
`--generate` rebuilds the frozen corpus and updates its manifest timestamp.

Artifacts: [results.json](results.json), [summary.json](summary.json),
[corpus.json](corpus.json), [frozen-manifest.json](frozen-manifest.json), and
[overview.jpg](overview.jpg). Local validation passed: Python compilation, Ruff,
and verification of corpus, schema, prompt, and every fixture hash after the run.

The current [official Decisions guide](https://developers.openai.com/api/docs/guides/decisions)
was checked for typed choices, image inputs, and use of separate requests for
decisions that depend on prior answers. Actual endpoint acceptance here is
established by the 28 successful requests, not documentation alone.

# Distill text calibration candidate v1 — 2026-09-21

**Live trial enabled by user decision, 2026-09-21.** Development calibration is
sufficient to try this prototype together; tune or switch back from the live
result. There is no mandatory fresh 100-case benchmark. The historical profile
and report below retain their original offline/shadow labels as provenance.
The runner now offers `--behavior-gate distill` for active trials; its default
`legacy` gate remains the combined concentration gate at 0.7. Distill remains
the main local-model candidate, with `n_probs=64` and
`think=never`. The question schema is unchanged: binary addressed plus **10**
act choices. No robot, cloud session or new model inference was run here.

## What the investigation resolved

The optimizer's dev runs isolate the addressed question as the bottleneck.
Distill's addressed argmax was correct on all 24 dev examples, but 13 of its 14
combined-confidence abstentions were addressed-bound. A binary concentration
floor of 0.7 requires a winning probability of about 0.947; it is not a universal
70% correctness threshold. The ten-choice act question has a different mapping.

Across the optimizer's Distill/MoE n64/n512 comparisons, all 288 answers had zero
floored labels. Distill's confidence-pass count was unchanged at 10/24. Two act
argmax differences were abstaining near-ties, not evidence of label truncation.
The reader interface and `n_probs=64` therefore stay unchanged. Full optimizer
comparison numbers are in the user-supplied investigation; this directory
preserves the four Distill development captures actually used below.

## Candidate and development replay

`profile.json` freezes addressed **positive probability >=0.85**, act entropy
concentration **>=0.7**, text only, thinking off, Distill Q6_K, n64 and the ordered
question-schema hash. Its original offline/shadow restriction is superseded by the user's live-trial decision; the runner selects these values directly. Probabilities remain
model label probabilities, not calibrated probabilities of correctness.

The declared dev grid is addressed probability 0.80/0.85/0.90, with the act floor
fixed. We selected 0.85 as an interior candidate that retains 70–75% coverage in
these captures, rather than maximizing recall on this small set. This does not
establish an optimal threshold. The next practical check is the user's live conversation; broader unseen examples are optional.

Replaying the saved responses through the **actual BehaviorController** gives:

| Dev cell | Legacy cues | p>=0.80 | Selected p>=0.85 | p>=0.90 |
|---|---:|---:|---:|---:|
| Distill n64, 0.4 s gap, priming on | 9 | 17 | 15 | 13 |
| Distill n512, 0.4 s gap, priming on | 9 | 17 | 15 | 13 |
| Distill n64, 0.4 s gap, priming off | 9 | 16 | 14 | 11 |
| Distill n64, 2.0 s gap, priming on | 9 | 15 | 14 | 12 |

All proposed cues in this table match the allowed cue labels. Each cell repeats
the same 24 examples, **20 eligible and only four negative**; these are not 96
independent cases. Zero inappropriate cues here is weak evidence about false
positives. The optimizer's 10 confidence passes versus nine legacy cues is
expected: a confident negative/none need not produce a cue. n512 is a sensitivity
check, not an alternate setting licensed by this profile.

`report.json` records the full grid, abstentions, actual gate blockers and wrong
admitted classifications. Original combined-confidence diagnostics remain
available separately. The candidate gate applies to both semantic state updates
and performance proposals; missing per-question measurements and floored labels
abstain. Active output mode accepts the selected gate through the existing
scoped output path. Image inputs can be tried with the existing image-contention
opt-in; these dev numbers measure text only.

## Latency and priming

Optimizer measurements on these dev cells:

| Distill n64 condition | Q1 median | Completely primed | Max total read |
|---|---:|---:|---:|
| 0.4 s gap, prime on | 789 ms | 0/24 | 1427 ms |
| 0.4 s gap, prime off | 715 ms | 0/24 | 776 ms |
| 2.0 s gap, prime on | 422 ms | 24/24 | 619 ms |

At 0.4 s, the recorded prefix is only 96 tokens; at 2.0 s it is 289. All these
reads fit 1.5 s, but the first cell's tail leaves little headroom. Prime-off
did not worsen this run. This does not prove a general speedup from disabling
priming. Keep the service behavior unchanged and measure through HTTP at the
actual cadence before making that change. Concurrent priming remains unmeasured
and is not implemented. No automatic thinking is added to reactive reads.

The durations are **direct-reader** measurements. Replay applies the existing
1.5 s read timeout and each fixture's opportunity deadline. It does not add an
invented HTTP overhead or turn these captures into a fresh HTTP benchmark.
Capture files omit request text and a schema hash: IDs and desired labels match
the frozen dev fixtures, but request-schema provenance relies on the optimizer's
handoff. The current profile hashes the exact ordered schema for future runs.
Model binding uses the service-reported path, not a hash of the weight file.

## Try live, switch back, and reproduce

From this branch's root, with no service running:

```sh
uv run python tools/calibration/loopy_behavior_calibrate.py \
  --captures research/behavior/calibration/distill6-text-v1/captures/cap_distill_n64_g04.json \
    research/behavior/calibration/distill6-text-v1/captures/cap_distill_n512_g04.json \
    research/behavior/calibration/distill6-text-v1/captures/cap_distill_n64_g04_noprime.json \
    research/behavior/calibration/distill6-text-v1/captures/cap_distill_n64_g20.json \
  --output /tmp/distill-calibration-replay
```

The script accepts only matching Distill **development** captures; it rejects
representatives/held-out input, changed dev fixtures, mismatched labels, duplicate
IDs and thought-bearing responses. Raw synthetic captures and their hashes are
retained beside the profile, so `/tmp` need not survive to reproduce the result.

For the next attended trial, with the Distill/n64 service running:

```sh
uv run loopy_app.py --run --behavior on --behavior-gate distill
# On the next launch, restore the old gate with:
uv run loopy_app.py --run --behavior on --behavior-gate legacy
```

These commands use the existing startup and manual-wake flow. They do not
change motor ownership, stale-result rejection, interruption handling, queue
bounds or deliberate-tool priority. The live verdict is whether reactions feel
appropriate and timely; tune the thresholds or switch back if they do not.
Application startup still defaults to shadow unless `--behavior on` is supplied.

Saved-response replay remains useful for quick calibration. The evaluator's
`--calibration profile.json` also accepts dev/historical cases now. An optional
`--fresh-only` flag excludes them when deliberately doing a formal study. Model,
schema and 1.5 s timeout checks remain; offline metrics do not claim physical
movement quality. The historical >=95% precision / >=70% coverage / >=100 cases
metric is informative, not an interlock on prototype use.

The optimizer also resolved GPU provenance: its 29.7 GiB came from the generic
run's `gpumem.sh` capture, compatible with our separately labeled aggregate
29.864 GiB reading. Preserve their corrected research files when merging; do
not describe the earlier uncertainty as an unresolved discrepancy.

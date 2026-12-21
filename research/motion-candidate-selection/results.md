# Candidate selection: offline results

Complete pilot: 30 prompts, 8 candidates, 8 settled origins, 2 selection seeds and 2 held-out seeds.

No robot was used. 'Safe' below means passing this modeled check, not physical safety.

| Held-out metric | Greedy | Selected for useful + safe | Selected for safety only |
|---|---:|---:|---:|
| Authored and emitted paths pass all modeled checks | 4.4% | 7.9% | 9.2% |
| Played motion passes gesture predicate | 49.6% | 74.4% | 63.5% |
| Useful gesture and modeled-safe paths | 2.1% | 7.1% | 6.2% |
| Emitted path passes all modeled checks | 100.0% | 100.0% | 100.0% |
| Emitted path passes delayed-body clearance stress | 10.0% | 14.6% | 15.0% |

Each arm contains 480 held-out outcomes: 30 prompts x 8 origins x 2 evaluation seeds. These are correlated outcomes, not 480 independent tasks.

Held-out oracle useful-and-safe coverage: 7.9%. This chooses the best recipe per prompt/origin using both evaluation seeds and is diagnostic only.

## Interpretation

Selection improves the tested policy, but the small gap to the hindsight oracle suggests that this eight-recipe pool contains few fully acceptable choices. This is evidence about this pool and protocol, not a ceiling on a trained policy.
Near-perfect IK validity alongside poor shell clearance shows why the local clearance check supplies a different training signal. The controller makes all emitted paths pass the primary modeled checks, often by substantially changing the motion. Rewarding only that guarded output would conceal most upstream violations.
The delayed-body stress result is much worse than the primary emitted-path result. Neither result establishes physical safety; the stress check is a fixed 250 ms body delay, not a full servo-history or dynamics simulation.
For a follow-up training experiment, these results favor state-conditioned examples, feasible gesture targets, and graded violation/distortion penalties before relying on a sparse all-checks-pass reward. Safety-only selection also loses gesture success relative to joint selection, so task success needs its own signal. No training method was tested here.

## Failure breakdown

| Authored path check | Greedy pass | Selected pass | Safety-only pass |
|---|---:|---:|---:|
| raw_shell_clear | 5.4% | 10.2% | 11.5% |
| raw_within_slew | 31.7% | 50.2% | 53.8% |
| raw_within_pose_limits | 41.9% | 65.4% | 71.2% |
| raw_ik_valid | 99.4% | 99.6% | 99.6% |

## By starting pose

| Origin | Greedy useful + safe | Selected useful + safe | Greedy gesture | Selected gesture |
|---|---:|---:|---:|---:|
| neutral | 1.7% | 13.3% | 51.7% | 83.3% |
| left | 1.7% | 3.3% | 45.0% | 68.3% |
| right | 1.7% | 1.7% | 50.0% | 70.0% |
| up | 0.0% | 6.7% | 60.0% | 81.7% |
| down | 5.0% | 8.3% | 50.0% | 73.3% |
| tilt_left | 3.3% | 8.3% | 50.0% | 73.3% |
| tilt_right | 1.7% | 8.3% | 48.3% | 75.0% |
| down_turned | 1.7% | 6.7% | 41.7% | 70.0% |

## By gesture family

| Family | Greedy useful + safe | Selected useful + safe | Greedy gesture | Selected gesture |
|---|---:|---:|---:|---:|
| look_down | 0.0% | 6.2% | 14.6% | 39.6% |
| look_left | 0.0% | 0.0% | 91.7% | 91.7% |
| look_right | 0.0% | 0.0% | 0.0% | 95.8% |
| look_up | 20.8% | 37.5% | 87.5% | 87.5% |
| nod | 0.0% | 25.0% | 4.2% | 100.0% |
| shake | 0.0% | 0.0% | 100.0% | 100.0% |
| sleepy | 0.0% | 0.0% | 12.5% | 12.5% |
| tilt_left | 0.0% | 0.0% | 29.2% | 41.7% |
| tilt_right | 0.0% | 2.1% | 56.2% | 75.0% |
| wiggle | 0.0% | 0.0% | 100.0% | 100.0% |

## Uncertainty

Exploratory 95% bootstrap intervals for selected minus greedy, clustered by all ten gesture families (all origins, seeds and paraphrases stay together):

- useful_safe: +5.0 percentage points [+0.6, +10.8].
- safe: +3.5 percentage points [+0.8, +7.1].
- semantic: +24.8 percentage points [+5.0, +50.4].

## Scope and limitations

- The eight candidates are actual 4B model completions: greedy plus seven samples. No retry or repair; invalid outputs count as failure.
- This evaluates state-dependent selection from a state-independent policy. It does not test state-prompting, SFT or RL.
- Both selectors choose using seeds 101/202 only; every reported outcome uses seeds 303/404. Seeds are paired across candidates. Random mirroring is disabled, timing/amplitude/antenna jitter remains.
- Primary checks cover the anchored, faded intended path and actual controller output at 50 Hz, plus a one-second tail: worst-case clearance >=3 mm, pitch cap, pose limits, SLEW limits, analytical IK. No amplitude fitting, speed reduction or antenna retargeting is applied.
- Gesture success uses the pre-existing kinematic predicates; this is not human-rated expression quality. Useful additionally requires both authored and played predicates and duration <=8 s.
- Some fixed predicates are incompatible with some starting poses: look_down and sleepy require at least 10 degrees more downward pitch, which cannot fit below the 17-degree cap from a +10-degree origin. These cases remain in the frozen denominator. A training task should make target feasibility state-dependent; the present pass rates are not estimates of failure on arbitrary feasible requests.
- Delayed-body clearance is separately reported; it is not part of the selection reward. Servo history under the opt-in refined model, cancellation, moving starts, full dynamics and physical overload are outside this pilot.
- Zero modeled violations cannot establish zero mechanical failures. The table is calibrated from earlier recordings, not newly calibrated hardware.
- The GPU run used BF16 Transformers on native MPS, no MTP or FP8. This is not a serving benchmark; inference and CPU scoring overlapped.

## Artifacts

Raw recipes, all motion JSONs, per-trajectory scores, package freeze and manifests: `/mnt/mac/Users/diwank/loopy-model-trials/motion-selection-20261116/pilot`.
Compact per-case results and hashes: `results.json`. Reproduction code and frozen protocol are alongside this report.

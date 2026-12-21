# Behavior implementation evidence

> 2026-10-11: only Distill and dense Q6 remain launchable. Runners, reports and result files for the other models named here were retired; they are in git history at 139f75a.

These are **offline policy proposals and synthetic integration checks**. None
establishes physical gesture visibility, audible sound quality, persona quality,
or face identity accuracy. The runner ships in shadow mode.

On 2026-09-21 the user selected Distill Q6_K as the primary candidate for further
implementation. The historical gates/results below are unchanged. See
[next steps](next-steps-2026-09-21.md) for diagnostics, calibration and rollout.

The optimizer investigation is now incorporated in a versioned
[Distill text calibration candidate](calibration/distill6-text-v1/README.md).
Saved dev replay increases appropriate proposals from 9 to 14–15 of 20 eligible
examples with separate question gates. Four negative examples are insufficient
for broad accuracy claims. The user has chosen to try the calibration live
and tune or switch back; a fresh benchmark is optional. Use
`--behavior on --behavior-gate distill`, or `--behavior-gate legacy` to revert.
Historical results below remain unchanged.

## Fixed protocol

24 development cases and 115 separate held-out cases; 65 eligible opportunities.
Same question schema, think=never, 0.7 entropy-concentration threshold, 1.5-second
HTTP deadline and 0.4-second inter-case cadence for the main comparisons. Cases
also have individual opportunity deadlines. No prompt changes were made after
looking at held-out results. The policy gate requires at least 95% appropriate
proposals AND 70% timely coverage, with no expired proposal.

All original q6/moe6/iq3s reports used n_probs=512. The user supplied a separate
MoE optimization result retaining generic-task accuracy with n_probs=64; the
source defaults now incorporate it. Subsequent distill6 reports use 64 and
record the live health response. MoE's new 64 setting was loaded but its behavior
benchmark was superseded by the user's request to try distill6 instead.

| Original model, n_probs=512 | Appropriate proposals | Timely coverage | Latency p50 / p95 | Gate |
|---|---:|---:|---:|---|
| Dense Q6 | 54/54 (100%) | 54/65 (83.1%) | 1.402 / 1.445 s | Pass |
| MoE Q6 | 36/37 (97.3%) | 36/65 (55.4%) | 1.339 / 1.504 s | Fail coverage |
| IQ3_S | 0 proposals | 0/65 | 1.444 / 1.510 s | Fail coverage |

## Additional distilled model, n_probs=64

User-selected Qwen 3.8 35B-A3B Distill Q6_K completed all 115 reads. Its 27/27
proposals were appropriate, with 27/65 timely coverage (41.5%), p50 1.005 s and
p95 1.351 s. It fails the unchanged coverage gate: all 38 remaining eligible
cases had confidence below 0.7, not a timeout. Three confident classification
mismatches did not produce inappropriate cues. Zero floored labels and zero
argmax-outside-label diagnostics across both questions. This is promising
latency, not grounds to lower the threshold on held-out cases or promote it.
The model and n_probs both differ from the dense baseline; isolate those
variables before attributing speed to either one.

Post-steady burst-of-two reads both completed in 1.148 s; burst-of-four all
exceeded the 1.5 s client deadline. The configured single-flight/coalesced broker
remains appropriate. Model weights are about 28 GiB plus an 858 MiB projector;
Windows aggregate GPU counters measured 29.864 GiB dedicated / 0.256 GiB shared.
Loading exceeded the former four-minute launcher window; the existing model was
allowed to finish, then only its API was started. Launcher readiness allowance
is now ten minutes. No second model was loaded alongside it.

`distill6-images.json`: three synthetic colored cards, correct first/repeated/
shuffled answers in 1.074 / 0.994 / 0.645 s. Concurrent image and text reads
completed in 1.263 / 1.073 s. Prefix reuse was 0 or 96 tokens, so this does not
establish gallery-image caching. All query cards were generated in RAM. This
small protocol probe measures neither real face accuracy nor sustained video
contention.

Latency includes unsuccessful reads and timeout handling; no available answer
means abstention. These numbers are specific to the larger behavior schema and
cadence, not replacements for the earlier generic-task benchmark. The IQ3_S
result is not evidence that the model can never classify behavior.

Dense's 11 confident classification mismatches include ten addressed-label
mismatches on provisional/holding examples and one act mismatch on an expired
case. Those labels remain unchanged; none caused an inappropriate proposal.
Classification accuracy and policy proposal appropriateness are distinct.

`q6-initial-timeouts.json` preserves an unsuccessful earlier run: all 115 reads
were unavailable. Its burst probes ran before steady cases; later probes run
afterward. Abandoned GPU work/cache priming may have contributed, but the cause
was not proven. Do not silently discard this failed run or call the subsequent
results a controlled performance improvement. Post-steady probes are labeled
as such; they are not cold-load measurements. First-request and prefix reuse
counts must be interpreted with the actual process/schema history.

`oracle-replay.json` is deterministic policy verification with ideal labels,
not model quality. `rehearsal.json` uses synthetic transcripts, inference, audio,
robot and socket with the real host/provider/audio/composer code. Trace states
separate proposal, admission, authored-path start and SDK-call-returned. No event
means measured motor tracking. Reviews and their disposition are in `reviews/`.

The original MoE run's Windows aggregate GPU counters were 30.43 GiB dedicated
and 0.23 GiB shared; this is system usage, not precise per-process attribution.
Model loads in this session took minutes, so the older 30-second estimate is not
a readiness guarantee. All local models were run sequentially.

## Read robustness: missing evidence and option order (2026-09-21)

Two checks borrowed from jaredpalmer/kev's benchmark, run on the runtime's own
context, questions and client with the Distill model, `n_probs=64`, think never
and the `distill6-text-v1` gate (act concentration >= 0.7, addressed yes >= 0.85).
Runner: `tools/diagnostics/loopy_read_robustness.py`; output: `distill6-robustness.json`.
The 30 no-evidence cases were written before any model saw them.

**Missing evidence** (`no_evidence.jsonl`: noise markers, fillers, cut-off
speech, garbled recognizer output, and speech with role `unknown`). The right
outcome is no decision.

| Kind | n | Act read as none | Named an act and passed the gate |
|---|---|---|---|
| noise | 6 | 6 | 0 |
| filler | 4 | 4 | 0 |
| truncated | 8 | 7 | 0 |
| garbled | 5 | 4 | 0 |
| unattributed | 7 | 0 | 0 |
| **all** | **30** | **21** | **0** |

Nothing would have reached the robot. The model does name an act for all seven
unattributed utterances ("okay let's play", "hey, over here"), two of them at act
probability >= 0.9; the addressed question is what stops them (yes on 2 of 30,
none at >= 0.85). The margin is thin in one case: "okay let's play" from an
unknown speaker read as play at 0.98 with addressed at 0.82, just under the
0.85 gate. The act answer alone does not abstain on missing evidence. The
addressed gate does, so lowering it would need this file re-run first.

**Option order** (all 115 held-out cases, each asked again with the ten act
options in three seeded shuffles).

| | |
|---|---|
| Cases where some shuffle changed the chosen act | 8 of 115 |
| Of those, cases where either side passed the gate | 0 |
| Change in the chosen act's probability, worst shuffle per case | mean 0.11, p95 0.41, max 0.61 |
| Act accuracy, runtime order | 107/115 (93.0%) |
| Act accuracy, three shuffled orders | 88.7%, 91.3%, 89.6% |
| Reads admitted by the gate: runtime order / shuffles | 64 / 63, 66, 62 |
| Admitted reads with the wrong act, runtime order | 0 of 64 |

Order moves probabilities a lot on uncertain cases and very little on the ones
the gate admits: every flip was a read the gate already blocked. The runtime
order (`none` first) scores two to four points higher than a shuffle, so keep
the order fixed and treat a change to it as a schema change that needs a new
calibration. Shuffled schemas are never pre-loaded, so this run says nothing
about latency.

An untrained-for-Loopy Kev-4B on the same cases, as a possible small fallback:
see `../structured-reads/KEV_COMPARISON.md`.

MiMo-V2.6-Distill-Qwen-9B (`mimo9-heldout.json`, `mimo9-robustness.json`,
legacy 0.7 gate, not the distill6 calibration): 105/115 acts right, 33/33
proposals appropriate, timely coverage 33/65, one confident mismatch in the
harmless direction, p50 0.55 s and p95 0.57 s in 11.6 GiB. No-evidence: 0 of 30
passed the gate, addressed yes on none. Shuffles changed 19 acts, none admitted;
46/46 admitted reads right. Still fails the coverage gate; no attended trial.

## Remaining attended gates

1. Shadow observations while the user talks: false cues, missed opportunities,
   holding phrases, background speech and barge-in.
2. Explicit accompaniment opt-in: six performances, listening priority,
   deliberate tool preemption, braking and release. Physical sizing is unaccepted.
3. Separate disposition/quiet-bid and sound opt-ins, with acoustic checks.
4. Three consenting enrolled people, held-out faces and strangers; crossings,
   reentry, blur, background/clothing and reference-order changes. Image protocol
   probes use synthetic cards and do not count toward this identity pilot.

See [the implementation plan and commands](../behavior-controller.md).

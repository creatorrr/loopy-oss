# Measurement and decision rules

All numerical gates below are **proposed product targets**. Record any revision in the run manifest before examining confirmation data. A gate is a feasibility decision aid, not a reliability certificate.

## Evidence hierarchy

1. Source paper/project: a reason to test a mechanism, not proof of our integration.
2. Inherited repo result: useful baseline evidence, scoped to the code/input/conditions actually tested.
3. Synthetic screen: finds contract errors and obvious role mismatches.
4. Fresh held-out local recordings and attended behavior: qualifies a prototype for this environment.
5. Longer deployment: outside this kit; needed before broad reliability claims.

The bundled decision cases and all `examples/synthetic_*` files belong to level 3. They contain no natural camera/audio data. Create a fresh confirmation set without exposing its labels to prompts or tuning. Repeated runs of the same scene are correlated, not additional independent examples.

## Time: separate every boundary

Use one host monotonic clock for host events; record wall time only as run metadata. Log input capture time where available, host receipt, evidence-ready, request-send, complete parse, admission, SDK enqueue, acoustic onset/offset, motion onset and settle. Record uncertainty for estimated capture timestamps. Correlate by run, episode, evidence, proposal and generation IDs.

| Metric | Definition |
|---|---|
| Decision latency | `decision_ready − evidence_ready`; includes serialization, queueing, transport and complete validation |
| Provider time | `decision_ready − request_sent`; diagnostic only, never the headline |
| End-to-end reaction | First appropriate visible/audible behavior minus the annotated human/event anchor |
| Interruption stop tail | Last audible robot speech sample minus true interrupt onset; also record detection-to-stop separately |
| Motion stop | Physical velocity falls below the predeclared settle threshold after interruption; not merely cancellation acknowledgement |
| Accent error | Physical expressive accent time minus the intended acoustic word/prosodic accent time |
| Tracking error | Measured target-to-gaze angular error with calibrated camera/head geometry |
| Retrieval time | Query-ready to complete local memory view; include decode/filtering, not only database lookup |

Calibrate camera/microphone clock offsets using a visible-and-audible marker at the start and end. An acoustic loop recording plus 60 fps external video is preferred for timing; report frame quantization and uncertain onset labels. Avoid letting Loopy's own speaker confuse the human interrupt annotation. Submission to the SDK is not proof that audio was heard or a pose was reached.

## Initial deadlines

| Decision or behavior | Initial target | Why this is useful |
|---|---|---|
| Fast cue decision | p95 ≤350 ms from evidence-ready | Tests suitability for short social opportunities |
| Referent/attention decision | p95 ≤800 ms from evidence-ready | Tests useful redirection during interaction |
| Optional slow semantic proposal | p95 ≤3 s, or narrower explicit expiry | Tests timely enrichment, never a prerequisite for reflexes |
| Local memory view | p95 ≤20 ms on deployment host | Keeps grounding out of the inference bottleneck |
| True interrupt acoustic stop | p95 ≤300 ms from human interrupt onset | Tests actual yield, including detection and playback tail |
| Scheduled accent error | p95 absolute error ≤150 ms | Tests voice/body alignment without extra audio delay |

Do not stop motion by exceeding the accepted acceleration envelope to hit an arbitrary timer. Log onset-of-braking and physical settling against that envelope. Tracking target error proposals are in E02 because geometry and target distance matter.

## Provider scoring

Use identical **observable evidence** and semantic answer options in the text track. Providers may have different wire formats. Keep prompt, memory, output schema and concurrency fixed. Track cold/warm, image/no-image and reasoning settings separately. A raw multimodal track is a different experiment (E03), not a faster variant of the text leaderboard.

Main measure: **useful-by-deadline = valid, correct, on-time answers / all planned cases**. Report correctness, coverage, selective accuracy, abstention and deadline misses separately. A correct abstention on an ambiguous case counts as a correct answer; abstention on a clear action case is a miss. Missing, malformed, failed and timed-out attempts stay in the denominator. Log a timed-out call's wait limit even if no result arrives.

The scorer requires a result row for every planned case in each run/provider/model/condition group; it refuses incomplete groups. It reports p50/p95 for observed valid decisions and for observed terminal waits separately. Timeouts are right-censored: an observed wait percentile is not an estimate of the unknown eventual latency. With fewer than 20 decisions, p95 is marked insufficient. Do not report p99 from these small screens. Latency of successful answers alone cannot qualify a slow/unreliable system.

For E01 confirmation: at least 60 **unique fresh** episodes per surviving condition, useful-by-deadline ≥90%, valid output ≥98%, no admission of known-stale or superseded effects, and no critical stratum below 80% useful. Report the Wilson 95% interval for the point estimate. Treat overlapping intervals and small strata as inconclusive evidence of superiority; never manufacture significance from repeated calls on the same prompt. Interleave candidates with a fixed randomized order and shared network conditions.

If a provider supports retries, count them inside the original deadline and latency. Do not delete the failed first attempt. Pin the retry policy. Benchmark actual deployment contention once finalists exist: local inference must share the realistic camera/audio workload, not only an idle GPU.

## Human evaluation

Use at least 12 paired scene comparisons, randomized and counterbalanced, with identical wording/audio/persona wherever possible. Hide model/condition labels. Obtain independent ratings from two familiar evaluators before discussion. Keep their ratings separate in raw data and average within each scene for the analysis; two ratings do not create two independent scenes.

Rate appropriateness, naturalness, coherence and responsiveness from 1 to 5. Anchor 1 = disruptive/wrong, 3 = usable but visibly artificial, 5 = convincing and context-appropriate. Add forced preference A/B/tie and concrete failure notes. Do not equate motion quantity with expressiveness. Include quiet listening and doing nothing as valid outcomes.

Proposed improvement gate: candidate preferred in ≥70% of non-tied **scene-level** comparisons, at least 10 non-tied scenes, mean naturalness gain ≥0.5/5, and no mean drop >0.25 on another dimension. Also require median candidate score ≥4/5 on each dimension for final E08 acceptance. The rating scorer checks these exact rules and labels its result provisional. Repeat near-threshold findings on fresh scenes; this is local product judgment, not a population study.

## Attribution and stopping

Keep perception, memory representation, provider, scheduling and motion quality as separate factors. If a comparison changes more than one, label it a system comparison and avoid attributing the gain to one component. Budget one repair for a concrete fault, then a fresh confirmation set.

Use these verdicts in the decision register:

- **NOT RUN** — no experimental evidence yet.
- **QUALIFIED FOR PROTOTYPE** — meets the frozen role-specific gates under recorded conditions.
- **DISQUALIFIED FOR ROLE** — tested and failed the intended role; another role may remain feasible.
- **INCONCLUSIVE** — insufficient/ambiguous/confounded evidence or a narrow miss.
- **BLOCKED** — required access, calibration, weights or hardware unavailable.

Do not average an unacceptable stale-effect failure away with good subjective ratings. Fix the contract and rerun the relevant fault cases before resuming attended comparisons. Preserve the repo's normal ownership, clearance and fault controls; changing gains or media reserves would create a new baseline.

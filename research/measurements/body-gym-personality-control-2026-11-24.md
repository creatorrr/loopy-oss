# Personality assignment, delayed instructions and learned listening

Gemma 4 E4B remains the Mac body controller. The optional `trial-v22-roles` checkpoint adds a trained text gate and a second comparison when a system prompt assigns different personalities to Loopy and another character. The major responsiveness change is in the simulator host and gym. Loopy now gets one decision on a current System 2 request that arrived while the preceding inference was in flight. [Mac replay with head-camera feeds](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/request-during-inference.mp4)

## An instruction arriving during inference

The Mac ran the normal Gemma worker, marked-playback interface, System 2 command path, 50 Hz single writer and 1 fps camera in the simulated library. The clock advanced during inference. We issued the new emotion at 0.30 s. When the preceding inference took long enough, the next decision found that the request was over 800 ms old. It skipped the gesture. The original freshness rule used only the time of issue.

The host now identifies each directive, including successive calls using the same effect. A superseded result is discarded. The first usable observation of the current directive carries a flag. The regular eligibility window still applies to later observations, and the worker still checks inference freshness, measured pose and command history. The gym exposes the same flag when a directive arrives during a simulated inference delay. Historical observations use their recorded timestamps.

| Wall-clock test on the Mac | Expected emotion measured | Median onset after the request |
| --- | ---: | ---: |
| Cold role prompts with the earlier checkpoint and original request handling | 8/8 | 0.54 s |
| Same prompts with the new role reader and original request handling | 7/8 | 0.56 s among the seven |
| Same prompts with the new role reader and first opportunity | 8/8 | 0.66 s |
| Previous inference held to 1.30 s, original request handling | 0/8 | No visible response |
| Same 1.30 s delay, first opportunity | 8/8 | 1.26 s |

The controlled delay affected the preceding observation only. Four casting prompts and four canonical prompts shared the starting pose and stimulus. The controller admitted all eight subsequent plans with zero path errors. The median head excursion was 10.3°, and 83% of image pixels changed by more than eight levels on at least one RGB channel at the most changed 1 fps frame. Earlier handling produced zero measured head travel and identical camera frames. [Camera and pose measurements](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/camera-check.json) The natural-latency panel deliberately includes four H100 assignment improvements, two regressions and two controls. Its purpose is to exercise the normal app path. The separate broad language panels below estimate assignment accuracy. The clips use the simulator and synthetic room imagery. [Per-trial timing and measured geometry](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/realtime-results.json)

## Separating Loopy’s role from the visitor’s

The actor has ten demonstrated personalities. On a novel system prompt, the existing E4B resolver scores the ten styles in two different letter orders. We fitted a binary classifier on individual words and adjacent word pairs to recognize notes containing multiple roles. Only on those notes does E4B compare the top two personalities in both letter orders. The new comparison can change the choice when its evidence outweighs the original score gap. Canonical prompts and cache hits take the existing fast path. A separate fix preserves cache hits when new prompts in the same inference batch cause eviction.

Each paired trial exchanges the two roles in otherwise matched language. Success requires correctly selecting Loopy's role in both directions. Both installed checkpoint configurations used the same H100 minibatches.

| Held system prompts | Earlier reader | New reader |
| --- | ---: | ---: |
| Colloquial character names with a guest or former role | 52/135 pairs | 73/135 pairs |
| Independently authored descriptions in longer scene notes | 65/135 pairs | 68/135 pairs |
| New double-act, social and stage directions | 59/90 pairs | 69/90 pairs |
| Single-character movement descriptions | 60/60 | 60/60 |

All three role-swap panels cover each of the 45 personality combinations. The same character descriptions recur under different assignments, so each count describes this finite panel. Some independently generated scene templates add a conflicting adjective to a character description. Those cases are included. Batch size and BF16 precision changed a few borderline selections between the exploratory and installed comparisons.

We also fitted a ten-way classifier, two extractive readers and a shared projection for scoring each of the ten styles against a casting note. None showed a better combination of transfer and preservation of ordinary directions. The selected gate and second comparison use the existing body backbone. The 41 files inherited from the v20 checkpoint matched on installation. The additional gate is 232 KiB. [Installed-reader results](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/installed-evaluation.json)

On ten preselected Mac casts, the nearest of the two canonical role movements was correct in 9/10 cases with either checkpoint. Both correctly reproduced both roles in four of the five pairs. Each preserved all five head holds. Median time for the first observation with an unfamiliar role description rose from 580 to 735 ms. Launching the app with `LOOPY_BODY_PERSONALITY` set lets the normal worker warm that specific prompt. The timed experiment intentionally changed the prompt after startup. [Mac role and interruption results](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/native-results.json)

## Teaching personality through movement

We tried adding a character-specific head and torso turn to the same four emotional beats. The blind comparison varied which character the judge was asked to find and which side it occupied. All four answers had to agree for a role match. Neither visual judge identified both roles consistently in any of the 15 feasible held pairs with either controller. One shared starting pose prevented both controllers from executing all 30 requests issued from it. We retained those rejections in the results.

A second approach gives the character time to react to a room cue before an independent System 2 emotion arrives 1.6 s later. The shy companion checks with one antenna before leaning in. The outgoing explorer opens both antennas and turns forward promptly. The mechanical sidekick swivels after its antenna ripple. The sentry turns head and torso together. The existing admission checks ran before each movement.

We fitted a posture correction on 20 training starts. If the original opening failed rehearsal, the alternate opening drew the head toward a centered, slightly elevated pose across the four waypoints. On ten new test starts crossed with four styles, two strengths and three emotional requests, admitted openings rose from 102/240 to 240/240. In 239/240 sequences both actions passed rehearsal and the final measured shape matched the requested emotion. These 240 sequences include 80 distinct openings.

The exported data describe each decision separately. The attention row contains the observed pose, style, arousal and room cue. The emotional row receives the later request and the new pose. Repeated openings are deduplicated. The splits have disjoint starting-pose seeds. There are **604 training decisions, 123 validation decisions and 319 test decisions**. Rejected or mismatched episodes are listed separately. These are motor demonstrations with explicit cue timing. [Download decisions, weights and replay instructions](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/listening-sft.zip) · [Dataset and units](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/dataset/metadata.json) · [Training rows](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/dataset/train.jsonl)

A supervised numeric head learned four waypoints and their durations from 152 distinct training openings. It fitted separate parameter sets for the original and recovery postures and used validation to select the regularization. On 80 held openings, **78 were admitted, 68 were closest to the intended personality’s teacher trace, and 78 led to the requested measured emotion**. The portable gym policy reproduced all 80 predictions, including the two abstentions. It takes an explicit attention event. Its evaluation does not establish autonomous cue detection. [Learned listening video](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/learned-listening.mp4) · [Gym policy](../body-gym/body_gym/listening_performance.py) · [Fitted weights](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/opening-head-0.01.npz)

The visual results are weaker than the trajectory scores. In twelve full learned performances, Gemini and GPT each recognized seven intended emotions. Both recognized curiosity on 4/4. Gemini recognized delight on 1/4 and GPT on 0/4. Each judge got the same emotion totals from the teacher. On nine admitted comparisons between two characters performing the same emotion, GPT identified both characters in both seat orders on one and Gemini on zero, using the posture-corrected teachers. A shared opening received zero such identifications from either judge. The listening head remains a gym experiment. The Mac checkpoint uses the v20 movement library. There are no new human ratings for these clips. [Blind ratings for learned and teacher motions](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/learned-ratings-gemini,gpt.json)

## Reproduction checks

Setting the personality before worker startup changed first visible motion from 0.82 to 0.30 s and 0.74 to 0.26 s in two matched cold-start comparisons on the Mac. This shifts the role-reading cost into startup. [First-request replays](/home/diwank/loopy-data/experiments/loopy-personality-control-v22/startup.json)

The full application suite passed 1939 tests and skipped 1. The body gym passed 66 tests with its speech, simulation and room fixtures enabled. The first set of 168 rendered paths and another 68 renders covering the learned motor and the deadline replay had finite simulated control inputs, no physics reset and no MuJoCo warnings.

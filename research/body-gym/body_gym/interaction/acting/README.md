# Stage C · Acting a line and answering a face

> [Physical follow-up](../../../../../research/measurements/stage-c-physical-2026-12-21.md) · [Current audit discrepancy](../../../../../docs/report.md#6--when-to-answer-a-face). The comparison below preserves the original experiment.

**Try the small speech director with the camera model. Keep the installed v62 Gemma checkpoint.** The new rank-8 adapter learned the short scripts well, then repeated gestures and lost useful responses on longer lines. The smaller controller matched its short-script score and retained the existing long-line score. It can use the same speech pass that Play already runs.

[Open the local player](https://creatorrr.github.io/loopy-oss/films/watch.html) · [Play settings and rollback](../../../../../docs/operation.md#try-the-learned-speech-and-mirroring-models) · [Reproduce](reproduce.md) · [Original plan](plan.md) · [Changes after evaluation](round2.md)

The release is opt-in. Both files are in `/Users/diwank/loopy-data/experiments/loopy-stage-c-20261221` on the Mac. The simulator drives one virtual writer. No physical acceptance run was performed for this release.

## What to watch

| Film | Where to look |
| --- | --- |
| [Speech · 47 s](https://creatorrr.github.io/loopy-oss/films/speech.mp4) | At 13 s the pilot asks a question. The right side acts it out and then shakes its head in reply. At 19 and 26 s two versions of the same line turn into delight and disappointment. Both sides stay still during the directions at 32 s. |
| [Mirroring · 41 s](https://creatorrr.github.io/loopy-oss/films/mirror.mp4) | The new controller on the right catches the quick opening tilt and answers only once on a sustained tilt. The distance response is subtle, around 7 mm. A fidget at 32 s fools the model. Camera input is scripted. |
| [The four earlier examples · 34 s](https://creatorrr.github.io/loopy-oss/films/four.mp4) | The upside-down double take and stained-glass nod match Playful. Cello gets a brighter reaction at 4.68 s instead of 6.60 s in the source timeline. The library question uses a quoted voice. These were known diagnostics, excluded from fitting. |
| [New endings · 32 s](https://creatorrr.github.io/loopy-oss/films/endings.mp4) | The first two readings differ only in the final adjective. Loopy misses “wonderful” at 18 s and bows for someone else's sadness at 22 s. A mention of “happy” at 28 s gets no extra celebration. |

The two earlier speech films were produced during development. All 13 right-side control, command and measured tracks match the final Mac worker at fixed timing, including the four captured with an earlier controller. The endings film uses fresh worker calls. Rendered measurements are simulated. The clips illustrate the results and include selected failures.

## What changed

The [previous study](../sequence/README.md) explored when to act and how to perform. A and B remain experiments. Here Stage C means learning what a character is doing as the line unfolds. It uses the existing voice provider. No full-duplex voice model was trained.

1. **Speech.** [The director](director.py) uses 7,680 features from the v62 speech adapter. A 144-unit network reads stance, whose words these are and how to play a quote. A second, linear seven-way classifier uses the newly audible clause after a portrayal. It can wait, agree, refuse, hesitate, wonder, brighten or bow. A fresh clause can request another ordinary speech pass. Each decision reuses that pass. The head adds about 0.54 ms median or 0.64 ms for the clause path in 200 Mac trials each.
2. **Timing.** The early version could commit to delight before the word “sad.” For [matched prefix training](contrast.py), the correct action before the distinguishing word is wait. An eligible new clause following a quote can look for speech energy in the half second preceding a word mark up to 250 ms old. The controller accepts one response already requested during speech up to 120 ms past the last natural packet. New reads from silence are excluded. The controller rechecks the words, clause, previous gesture, playback identity and competing controls. A cut, incoming voice, hold, new turn or newer claim takes precedence.
3. **Mirroring.** [The camera model](../../../../../src/loopy/perception/mirror_policy.py) has 1,458 parameters. It scores recent changes in head angle and relative face size on fresh, single-face exposures. Two agreeing samples and the learned score are required. [The tracker](../../../../../src/loopy/perception/mirror_session.py) determines direction, magnitude, return and when another invitation is possible. Confidence blends the current angle with the median on a rising tilt. Ordinary geometric limits and the tilt direction setting still apply. The camera model costs about 0.03 ms median on CPU.
4. **Movement.** [The controller](../../../../../src/loopy/motion/body_policy.py) handles competing actions and checks movement clearance. Speech, tilt, lean, gaze and requested motion all share a single writer. Timing and gesture choice are learned separately from rendering. No language model runs in the 50 Hz writer.

## Training and selection

The first experiment compared an actor without gesture history, a history-aware head on frozen features and the history-aware actor with a rank-8 update to the v62 speech adapter. Three seeds per arm used the same 13,149 training, 1,517 development and 1,800 test prefixes. The set includes 2,556 training examples with weak labels from [reachy-gestures-data](https://huggingface.co/datasets/HuggingFaceM4/reachy-gestures-data). See the source dataset for its mixed provenance. The [earlier motion study](../sequence/README.md) covers the animation libraries. These speech labels and the camera invitations serve different purposes.

| Actor | Development selection score | Held-out prefix decisions |
| --- | ---: | ---: |
| Stateless | 0.94544 | 1,681 / 1,800 |
| Frozen with history | 0.95533 | 1,662 / 1,800 |
| LoRA with history | 0.95535 | 1,703 / 1,800 |

The two history-aware development scores were effectively tied. The predeclared rule selected LoRA seed 937. It trained 2,269,184 LoRA parameters and a 1,262,609-parameter head. The adapter is retained in `lora-937/adapter`. The release uses the later hybrid. The decision to change architecture followed inspection of the first tests.

The [smaller head](mix.py) used 17,776 training and 2,640 development examples, including historical and fictional prefixes. Seed 937, epoch 1 won on development. The [post-quote classifier](reply.py) fit 15,075 examples. On the paired development set it waited on all 49 ambiguous examples and responded correctly on 181 of 198 endings. Versions 3 through 5 of the evidence-based package use identical fitted arrays. Changes in the last two versions address timing. The camera experiment used 6,400 scripted training interactions and 1,200 development interactions. Seed 1061 at epoch 16 won, with tilt and lean cutoffs of 0.775 and 0.75. The release stores the confidence calibration with the camera weights.

## What the simulator found

The table scores the final **gesture family**. A bright reaction counts as pleased, and any portrayed question counts as a quotation. These are authored targets for generated dialogue. A match says nothing by itself about how appealing the performance feels.

| Same scripted audio | Playful | Standalone LoRA | Release |
| --- | ---: | ---: | ---: |
| Correct final family, short scripts | 29 / 88 | 75 / 88 | 75 / 88 |
| Right in both voices | 13 / 44 | 37 / 44 | 36 / 44 |
| Extra gesture on quiet scripts | 1 / 40 | 4 / 40 | 1 / 40 |
| Clips with a repeated family, short scripts | 0 | 7 | 0 |
| Quotation and subsequent reaction in order | 0 / 16 | 7 / 16 | 13 / 16 |
| Final family on longer generated speech | 34 / 59 | 22 / 59 | 34 / 59 |
| Repeated family on longer speech | 1 | 15 | 1 |
| Any gesture on longer quiet controls | 8 / 25 | 12 / 25 | 12 / 25 |

The short-script gain comes mainly from portraying other speakers (2 to 24 of 24) and then responding (0 to 13 of 16). Direct reactions rose from 18 to 21 of 24 and corrections from 9 to 17 of 24. The release matched the exact short-script label on 54 of 88, since it often chooses a different variant. The longer set traded nine gains against nine losses. On those quiet controls both Playful and the release asserted a stance four times. Additional portrayals count as extra activity. These panels were revisited during development. Treat them as diagnostics.

| Subsequent test | Release at fixed timing | Interpretation |
| --- | ---: | --- |
| Answer after a quotation | 21 / 24 | Both gestures in order |
| Same sentence through the decisive word | 24 / 24 | Correct paired reaction only after the word |
| Final word, diagnostic | 23 / 24 | 12 / 24 before accepting a pending result after the last packet |
| New final words, forward check | 21 / 32 | 14 / 32 before that change. Twice the model treated a report about sad actors as its own sadness. |

The forward check used eight sentence stems with two endings and two voices, plus 24 control recordings. Earlier tests informed the fixes. All 96 ending recordings had identical control, command and pose tracks in fresh worker and frozen-response replays. The 406 playback trials in the final comparison used the same worker call times with and without the final acceptance window. Across 240 combined ownership tests, no camera action took an occupied slot and no interrupted action started or remained active after revocation.

The Mac replicated all 109 fixed-timing paths at a 240 ms poll period and a 120 ms simulated response delay. At 250 ms with measured worker times it retained the same family sequence on 94 of 109. The two final-word panels scored 23 / 24 and 23 / 32. No early stance appeared on either panel. All four known clips retained their gestures. Worker time across 2,940 calls was 9.99 ms median and 111.2 ms at the 95th percentile. This excludes time waiting for a poll, playback latency, movement planning and mechanical travel. The Mac comparison varies cadence and inference delay together.

## How the camera model behaved

| 3,200 new synthetic episodes | Existing reflex | Release |
| --- | ---: | ---: |
| Intended tilt | 574 / 969 | 708 / 969 |
| Intended lean | 728 / 972 | 878 / 972 |
| Unwanted response on quiet episodes | 147 / 1,259 | 94 / 1,259 |
| Wrong direction on tilt | 0 | 0 |
| Wrong direction on lean | 79 | 5 |
| Repeated lean | 26 | 10 |

On common successes, tilt started a median 280 ms sooner across 572 pairs and lean 320 ms sooner across 726 pairs. Median peak tilt on successful responses was 13.66° versus 15° previously. A separate 900-episode stress set showed a regression in repeated leans from one to nine. On five local landmark traces, the release started 20 tilts, the current reflex replay started six and the original logs recorded 13. Those traces lack intent labels and usable distance measurements. The model can be too eager in an ordinary room. The most useful next observation is whether the owner likes the extra responses during play.

Full machine-readable [scores](https://huggingface.co/diwank/loopy-controller-research/blob/main/stage-c/acting-results.json) and [release checks](https://huggingface.co/diwank/loopy-controller-research/blob/main/stage-c/verification.json) are local. No data from private robot sessions is included in the player.

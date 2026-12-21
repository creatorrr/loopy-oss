# Making delight visible in Loopy’s simulator

Gemma 4 E4B remains the local System 1 backbone. This experiment changed the celebration Loopy performs after it recognizes delight. On nine new recordings of its own delighted speech, Loopy performed the reference movement nine times, up from five. Five movements began near a cue in the spoken words, up from three. Independent visual judges usually preferred the new gesture in a side-by-side comparison. In isolation Gemini labeled only one of twenty examples as delight. A viewer’s unaided reading remains the open question. [Backbone comparison](body-gym-matched-acting-sft-2026-11-24.md)

The silent, seven-second clip shows the two controllers from the same angle. The second clip pairs an actual file-fed Mac execution with its simulated head camera and outgoing speech. The repair celebration in that clip starts 1.76 seconds after the first cue both word judges identified. [Blind comparison](/home/diwank/loopy-data/experiments/loopy-visible-celebration-v20/blind-celebration.mp4) · [Speech and head camera](/home/diwank/loopy-data/experiments/loopy-visible-celebration-v20/expressive-playback.mp4)

## What was fitted

The operator had identified one earlier performance as “excited (or celebrating?)”. I compared six designs against v18, including a reconstruction of that performance. Claude suggested a gaze-preserving torso shimmy and a two-beat antenna clap. In the selected clap the antennas open together twice as the head rises. Personality, arousal, valence and starting pose condition its timing and amplitude. On eight development comparisons, Gemini preferred the clap in seven and GPT in six. Neither preferred v18 in both presentations of a case. The clap and the sway performed similarly in these comparisons. The clap also passed rehearsal in all 1,170 usable training examples.

Those examples supplied a supervised ridge regression from current pose and state to four waypoints and their durations. Validation used 240 examples from eight additional starting poses. The installed checkpoint replaces the celebration regression and the associated retrieval examples, including 1,018 performances for later speech beats. The other 12,191 entries in the same movement library are identical to v18. Independent SHA-256 checks on the Mac and H100 found exactly two changed files out of 41. This increment trained the motor output. The semantic backbone and the decision about when to gesture came from v18.

## What the robot did

Each controller received the same ten held starting postures, ten personalities and three strengths. A path had to pass the production rehearsal and an independent gym check. Recorded movement came from the 50 Hz writer. The reference score compares six motion channels across the whole gesture, using the original human-reviewed performances.

| Held simulator outcome | Previous E4B | New E4B |
| --- | ---: | ---: |
| System 2 retrieval path admitted | 261/300 | 270/300 |
| System 2 retrieval path matched the delight reference | 239/300 | 270/300 |
| Fitted speech motor path admitted with delight supplied | 238/300 | 270/300 |
| Fitted speech motor path matched the reference | 179/300 | 270/300 |
| Antenna spread increased when only arousal increased | 78/100 | 90/100 |
| Antenna spread speed increased in the same comparisons | 82/100 | 90/100 |

Median antenna spread excursion increased from 46° to 114°. Spread is the difference between the two antenna angles. Median head height excursion was 7.3 mm before and 7.0 mm after. All 30 candidate rejections came from one posture. A stationary sample at that posture passed. Both controllers failed the clearance check on the first sample of every decoded retrieval path from it. The other nine postures passed at every tested personality and strength for the candidate.

## What the visual judges saw

Gemini saw full videos sampled at 12.5 fps. GPT saw twelve chronological high-detail image pairs. Each situation appeared in both left–right orders, with the question asking which performance conveyed happiness more clearly. A win required the same choice in both orders. The twenty held cases included two stationary pairs. [Gemini video sampling](https://aistudio.google.com/docs/video-understanding#custom-frame-rate)

| Held comparison | Judge | New wins | Control wins | Both ties | Order-dependent |
| --- | --- | ---: | ---: | ---: | ---: |
| New versus previous | Gemini | 16 | 0 | 2 | 2 |
| New versus previous | GPT | 18 | 0 | 2 | 0 |
| New versus previous, scaled to approximate new travel | Gemini | 11 | 2 | 2 | 5 |
| Same scaled comparison | GPT | 10 | 1 | 2 | 7 |
| Both paths admitted and total normalized travel within 10% | Gemini | 5 | 2 | 0 | 4 |
| Same eleven closely matched cases | GPT | 7 | 1 | 0 | 3 |

The larger excursions explain some of the preference. A smaller advantage remained among the eleven pairs closely matched for total movement. Each judge also called all six identical calibration pairs ties. Gemini preferred the human-reviewed celebration to four of five other reference clips. GPT did so in two, preferred the other clip once and switched sides twice.

When shown alone without a named target, the candidate received one delight label from Gemini across the twenty clips. V18 received zero. Raising Gemini’s sampling rate from 1 to 12.5 fps also left its score on the six earlier human-labeled performances at four correct. It called the operator’s celebration curious at both rates. The pairwise result supports using the clap as a candidate. It gives little assurance that a new viewer will spontaneously name the intended feeling.

## Speech, interruption and room attention

The Mac ran the regular E4B policy worker against a fixed library perch. The writer sampled the body at 50 Hz, the scheduler offered a new decision every 240 ms when available, and the head camera updated at 1 fps. Three new file-fed Gemini conversations supplied nine personal celebrations and three quotations of somebody else celebrating. The twelve waveforms had distinct hashes across 1,385 earlier waveforms checked. GPT independently labeled the complete utterances. GPT and Gemini separately labeled audible word prefixes with future words hidden. The first prefix they both called delight supplied the timing cue. Prosody can convey the feeling before that word cue.

| New speech recordings | Previous E4B | New E4B |
| --- | ---: | ---: |
| Claimed a delight gesture during Loopy’s own delighted speech | 7/9 | 9/9 |
| Measured motion after the claim matched the delight reference | 5/9 | 9/9 |
| Matching movement began between 0.3 s before and 1.0 s after the word cue, during playback | 3/9 | 5/9 |
| Quotations with no claimed speech gesture | 3/3 | 3/3 |

On the four other new-candidate timing trials, three movements began 0.80–1.92 seconds before the agreed word cue and one began 1.76 seconds after it. The two controllers share the speech heads. These execution counts also depend on path admission and wall-clock scheduling.

On a separate panel, both controllers performed all 14 direct joy requests and four direct curiosity or concern requests. The candidate matched the intended movement on all four earlier delighted recordings, up from two. Both missed the same disappointed utterance, with 14 rejected attempts each. One quiet control showed ambient curious movement without a claimed speech gesture. Across four mid-performance hold commands, both controllers had zero measured head and torso drift after the 500 ms settling interval.

In four additional trials a person started speaking to the side, sometimes during the last 600 ms of Loopy’s speech. With the new controller, the head turned at least 5° in the correct direction after 0.44–1.44 seconds and finished 22–30° toward the source. Its four matched silent controls made no such turn. Both explicit hold controls suppressed the turn. The earlier controller gave the same outcomes. The simulator received a known sound bearing and file-fed PCM. The tests exercised policy response to that input. Physical microphone localization and physical motion were outside this experiment.

## Replaying the candidate

On the Mac simulator, select the checkpoint with the following command. The usual room and file-fed audio options also apply.

```sh
scripts/loopy-sim app --body-controller gemma --body-hud --body-checkpoint '~/loopy-body-gym/trial-v20-celebration'
```

The shared H100 archive is `/lambda/nfs/diwank-reachy-utah/loopy-visible-celebration-v20/`. It contains the standalone checkpoint, a compressed experiment bundle, source snapshots, simulator traces, recorded inputs, blinded ratings and timing analysis. [Trial-level results](/home/diwank/loopy-data/experiments/loopy-visible-celebration-v20/report-data.json) · [Replay instructions](/home/diwank/loopy-data/experiments/loopy-visible-celebration-v20/replay-notes.md)

# Making spoken uncertainty visible

The v37 `baffled` simulator checkpoint changes Loopy's movement during its own uncertain speech. It briefly withdraws, tilts its head to one side and then the other, and folds its antennas in. The learned readout receives the current pose, personality and modes. The existing Gemma E4B speech adapter decides when an utterance warrants a gesture. [Two matched spoken examples, 6.4 seconds](/home/diwank/loopy-data/experiments/loopy-doubt-rehearsal-v37/spoken-doubt-comparison.mp4)

## Training and execution

Each of four candidate readouts was fitted to 1,600 rehearsed demonstrations, with 400 validation demonstrations per movement. Poses came from 576 original training episodes. Situation groups used to train the readouts were kept out of their validation split. An additional training source perturbed the actual start of a previous shell-clearance rejection. In the exact earlier replay the parent missed the gesture after 16 rejected attempts. All four new candidates passed on their first attempt. All four and the parent passed the four-line development panel at the current 4 fps camera rate.

Only `speech-motor/uncertainty.npy` and the uncertainty entry in `speech-motor/action-layout.json` differ in the alternate checkpoint. The portable fitter reproduced both released files byte-for-byte. The Lambda shared volume holds the checkpoint, origin records, 8,000 labelled demonstrations and the training recipe under `/lambda/nfs/diwank-reachy-utah/loopy-doubt-rehearsal-v37`. Run the fitter from the training environment with the following command.

```sh
root=/lambda/nfs/diwank-reachy-utah
python -m body_gym.fit_spoken_uncertainty \
  "$root/loopy-doubt-rehearsal-v37/demonstrations.jsonl.gz" \
  "$root/loopy-object-expression-v32/attentive-checkpoint/speech-motor/action-layout.json" \
  ./reproduced-uncertainty --movement baffled
```

## What viewers recognized

The clips were rendered from the actual simulator trajectories with MuJoCo, showing both antennas. Gemini 3.8 Flash saw silent video at 12.5 fps. GPT-5.4 saw up to 24 ordered frames. Each independently selected one of six labels. The movement family was selected on four development recordings. The eight additional recordings used three voices, new starting poses and paraphrases of uncertainty about the same situation. Two views of one performance give two judgments of that performance.

| Silent uncertainty readings | Parent, development | Baffled, development | Parent, held views | Baffled, held views |
| --- | ---: | ---: | ---: | ---: |
| Gemini | 0/4 | 4/4 | 0/16 | 15/16 |
| GPT | 0/4 | 3/4 | 0/16 | 7/16 |

For seven of the eight held performances Gemini judged both views uncertain. GPT judged both views uncertain for one performance and at least one view for six. Its other held readings of the new movement were curiosity. This comparison has no human emotion labels. [Individual decisions and measured pose excursions](/home/diwank/loopy-data/experiments/loopy-doubt-rehearsal-v37/analysis.json)

## Timing and control

The candidate triggered on all eight held speech clips, on the same decision as the parent. Six triggered 480 ms after audio started and two at 1.44 seconds. Four wall-clock Mac replays also admitted all four gestures. Both explicit hold trials kept the head within half a degree of its eventual held orientation from the first tick. On interruption, the simulated head turned five degrees toward the new speaker in 480 and 580 ms. The separate curiosity, agreement and disagreement recordings triggered their corresponding gestures.

With speech, pose, and visual history fixed across ten personality prompts, every one of 50 personality and mode combinations produced a writer-admissible uncertainty plan. The original v37 fit compressed its intensity range. Median head-roll travel was 16.6°, 16.3° and 16.1° at low, medium and high arousal. A higher arousal value did not reliably produce a larger performance.

A fresh upstream speech test also exposed limits on choosing the gesture. One new voice reproduced the requested lines closely. Five of six novel doubt statements triggered uncertainty. “I wish I knew. That one has me stumped” produced no gesture, while a curious question about bells triggered uncertainty. Neither of two quoted doubt lines triggered it. The second voice often paraphrased the prompt or gave a different answer and one response had no transcript. Intended prompt labels cannot establish what that voice conveyed. [Generated speech and actual transcripts](/home/diwank/loopy-data/experiments/loopy-doubt-rehearsal-v37/transfer-fixtures.json)

## Mac app with Gemini Live

Four file-fed questions reached the ordinary app in an isolated simulator. On
the three uncertain replies, System 1 admitted the gesture 0.65, 0.84 and
0.96 seconds after audible playback began. Measured head roll traveled three
degrees within another 0.53–0.61 seconds. Two replies used the same wording.
The fourth reply expressed pleasure at a safe landing and triggered the pleased
gesture. The worker received 3.99 distinct camera exposures per second and
the final status reported healthy camera and body control. [Transcript, playback times and measured amplitudes](/home/diwank/loopy-data/experiments/loopy-doubt-rehearsal-v37/live-audit.json)

The short replay shows two actual Gemini replies from this session. It
synchronizes the recorded speaker audio with an external view rendered from
the measured simulator poses. [Watch the hidden-cup and safe-landing replies, 7.5 seconds](/home/diwank/loopy-data/experiments/loopy-doubt-rehearsal-v37/gemini-live-replay.mp4)

## Does arousal change what a viewer sees?

With words and starting pose fixed, v37 produced almost the same movement at
low and high arousal. Two v38 fits increased head roll across all ten tested
personalities, but only three of eight development judgments identified doubt
for one fit and zero for the other. In v39, the teacher starts with v37's
recognizable gesture at ordinary arousal and varies its excursion and timing.
The selected `tempo` fit used 150 training demonstrations from 50 starting
examples and 27 validation demonstrations from nine. Requiring all three
strengths to fit the two-second writer budget excluded most of the sampled
starts. Both fitted checkpoint files reproduced byte-for-byte from the archived
demonstrations.

Across ten personas at the same pose, median head-roll travel was 14.2°, 16.3°
and 17.3° at arousal 0.18, 0.55 and 0.86. All ten showed more travel at high
arousal. Both readers then compared low and high arousal in three closed-loop
performances, each with a different persona and starting pose. Both picked the
higher-arousal v39 clip in every pairing, including after swapping sides.
Neither reader picked higher arousal consistently across sides for any of
the three v37 performances. Both readers called each identical-clip control
equal. These are three distinct performance comparisons. [Watch the same spoken line at low and high arousal, 3.2 seconds](/home/diwank/loopy-data/experiments/loopy-doubt-anchor-v39/arousal-comparison.mp4)

On the eight earlier held recordings, silent doubt readings were 13/16 for
Gemini and 7/16 for GPT with v39, compared with 15/16 and 7/16 for v37. All
eight gestures passed the writer checks. The two explicit hold trials settled
within half a degree on the first tick. A new speaker elicited five degrees of
turn in 480 and 600 ms. Agreement, disagreement and curiosity retained their
own gestures. [Per-trial results](/home/diwank/loopy-data/experiments/loopy-doubt-anchor-v39/analysis.json)

In a second Mac app session using v39 and the same four file-fed questions,
Gemini produced different replies. “I can't tell you for certain” and “I can't
say for sure without opening it” triggered the tilt 0.49 and 1.25 seconds into
playback. The head traveled three degrees another 0.57 and 0.58 seconds later.
“I don't see any cups from here” elicited no marked gesture. The successful
landing elicited pleasure. The camera delivered 4.00 distinct exposures per
second. The app logged four rejected plans and ended with healthy body and
camera status. [Playback and pose trace](/home/diwank/loopy-data/experiments/loopy-doubt-anchor-v39/live-audit.json)

## Transfer to different wording

Eight recorded lines in two voices were replayed at eight new starting
scenes and personality settings. Both controllers admitted a doubt gesture for
seven lines, between 0.48 and 3.12 seconds after speech began. All seven
admissions preceded the end of playback. “I wish I knew. That one has me stumped”
elicited no marked gesture. Each reader judged the same trajectories at two
camera angles in silence. The first evaluation window ended three seconds
after speech began, which cut off most or all of four gestures. A second
evaluation included the entire recording and two seconds of follow-through
after speech, including for the missed line. [Per-line timing](/home/diwank/loopy-data/experiments/loopy-doubt-anchor-v39/novel-timing.json)

| Doubt readings on the eight new lines | v37, first 3 s of speech | v39, first 3 s of speech | v37, full clip | v39, full clip |
| --- | ---: | ---: | ---: | ---: |
| Gemini | 6/16 | 4/16 | 8/16 | 6/16 |
| GPT | 3/16 | 2/16 | 2/16 | 3/16 |

In the full clips, most views that GPT could see moving read as curiosity.
The two angles agreed on doubt for four of eight v37 performances for Gemini
and zero for GPT. For v39 those counts were two and zero. Keep v37 as the
first simulator option for spoken doubt and v39 as an alternative for testing
arousal. The largest open issues are distinguishing doubt from investigation
across starting poses and recognizing unfamiliar ways of saying “I don't
know.” [Complete-clip judgments](/home/diwank/loopy-data/experiments/loopy-doubt-anchor-v39/complete-new-readings.json)

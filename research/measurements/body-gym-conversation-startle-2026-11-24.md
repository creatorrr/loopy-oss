# A startle while listening to someone

The selective E4B checkpoint held its gaze on a speaker through all 12 loud impacts in a simulated library. The new controller registers a short recoil and returns to its listening posture on 9 of those same inputs. The room microphone supplies 16 kHz mono. A separate fresh lateral bearing indicates where the speaker is. The impact has no supplied location, category or timestamp. The camera samples the generated room at 4 fps as the head moves.

## What moves

The detector reads the most recent two seconds of microphone audio. A small causal convolutional network estimates whether a knock, clap or glass break has just occurred. It was trained with supervised sound labels on an H100. The E4B backbone and its earlier speech readouts are frozen.

At a detection, the controller retrieves the personality's demonstrated startle and antenna acknowledgement. It applies their offsets around the measured pose, scales them by arousal, and adds a return to the starting pose. The action retains the speaker heading. Both the proposed path and the path from the writer's latest command history go through rehearsal. The simulator's existing Python motion loop writes the targets.

If the speaker moves during that return, the final version rehearses a listening turn that restores neck and antenna axes left free by the turn. The writer communicates ownership only after admitting the original startle. A new directive clears that ownership. An active head hold, marked playback, and a new System 2 directive keep their existing priority.

## Matched trials

Each listening scene had a twin with the same speech, room, initial pose, source bearing and personality. The twin omitted the foreground sound. Visible response required at least three consecutive 50 Hz samples with a paired difference of 3° of pitch or roll, 7° at either antenna, or 3 mm of translation. The sound level is digital. The simulated bearing was supplied to the application.

| Frozen library test | Selective E4B parent | With conversational startle |
| --- | ---: | ---: |
| Visible response to loud impact over speech | 0/12 | 9/12 |
| Visible response to faint versions | 0/12 | 0/12 |
| Visible response to level-matched routine sounds | 0/12 | 0/12 |
| Visible response during an existing head hold | 0/3 | 0/3 |
| Impact-specific response on marked self-echo controls | 0/3 | 0/3 |
| Median time to visible response among loud hits | — | 0.34 s |

On those nine responses the shy companion rolled 4.3°, moved an antenna 20.3° and recoiled 4.3 mm at the median. Its yaw stayed within 0.001° of its speech-only twin. It settled about 7° off the supplied bearing, consistent with the listener's deadband. A mid-gesture hold arrested subsequent head motion on all three additional trials. Each of the 114 final library episodes passed the writer and independent admitted-trajectory checks.

In a separate music-room challenge, the speaker changed sides at three different times during six sound recordings. All 18 turns ended within 10° of the new bearing. Waiting for the flinch to finish added a median 0.36 s to that turn relative to speech alone. Combining recovery and turning brought the median extra delay to zero and the maximum from 0.72 s to 0.28 s. Median time to within 10° was 1.42 s.

## Personality and perceptual evidence

Ten personality prompts each received the same two loud recordings and their speech-only twins at arousal 0.15 and 0.85. The controller produced 38 visible differences in 40 pairs. On the same knock at high arousal, the curious toddler moved its head 11.2° and an antenna 26.5°. The understated goth moved 9.0° and 8.4°. Personality affects which recorded performance is selected, so increasing arousal can change the shape as well as the amplitude. The writer rejected eight early listening proposals in this 80-episode panel. Replaying those eight scenes with the parent reproduced every rejection at 0.72 s, before the impact at 2.62 s. All admitted paths passed the independent rehearsal.

The optional antenna beat made six of seven development personality contrasts visible, compared with five using the neck demonstration's original antenna channels. Two blinded readers compared these variants with both side orders. Gemini preferred the original channels 7 times and the extra beat 3 times, with 2 ties. GPT preferred the extra beat 11 times and the original once. GPT also chose a side on both identical-clip controls. The shipped trial uses the extra beat for its measured responsiveness and the user's stated preference for emotiveness. Human preference on these startles is still open.

## Recognizing sound through speech

ESC-50 source folds 1–3 supplied training recordings, fold 4 selected the epoch and threshold, and fold 5 supplied the acoustic test. Each split used a separate directory of recorded voices. Impacts and routine controls went through the same crop, fade and range of gains. Faint impacts and speech alone served as additional controls. The temporal model got randomized onset, polarity-independent magnitude features, speech level, playback rate and one reflection during training. The selected weights occupy 712 KiB. The compact forest and a supervised readout over Google YAMNet scores were development comparisons. [ESC-50 dataset](https://github.com/karolpiczak/ESC-50) · [Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)

| Fold-5 mixture | Detected impacts | Triggered negative scenes |
| --- | ---: | ---: |
| Frame-feature forest | 15/72 | 11/264 |
| AudioSet tag readout | 18/72 | 0/264 |
| Causal spectrogram readout | 52/72 | 1/264 |

The temporal model recognized 21/24 knocks, 9/24 claps and 22/24 breaking-glass examples. A harder challenge mixed entire five-second source recordings with speech and preserved their natural onset and repetition. It detected 37/48 positive recordings and triggered on 11/240 controls. Rain and appliance sounds accounted for seven of those false alarms. These are recordings from the same held source fold. New microphones, automatic gain and real room acoustics remain unmeasured.

## Mac trial and artifacts

The native Mac policy worker and wall-clock 50 Hz simulated writer ran 12 file-fed episodes. All three loud sounds produced a visible response, with a median of 0.22 s. The faint, routine-sound and settled-hold controls stayed steady. Reacquiring the moved speaker took 0.92 s with and without the knock. All 12 episodes completed with zero discarded or rejected plans. The experiment used recorded audio and the simulator exclusively. The body-policy suite passed 50 tests and the data-backed gym suite passed 92.

Use the existing Gemma simulator command with `--body-checkpoint "$HOME/loopy-body-gym/trial-v41-follow"`. The private shared filesystem contains `loopy-conversation-startle-v41/checkpoint`, the recipe, mixed audio, test outputs and code. Verification matched all 50 parent files against the selective checkpoint used in the running Mac experiment. The earlier v40 archive also contains a scalar-margin trial. The explicitly named `loopy-epistemic-speech-v40/checkpoint-selective` carries the class-specific margins used here.

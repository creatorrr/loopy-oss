# Loopy’s expressive body controller

The E4B simulator candidate produced a clean nod, shake or retreat for 45 of 48 affirmative, negative and uncertain Gemini recordings. Its predecessor produced 12. The largest gain came from identifying what Loopy had actually said and playing one complete, previously admitted movement. A second improvement let a free-form personality description select an appropriate performance.

## Matched simulator results

All runs use measured pose at 50 Hz. The camera follows the simulated head in a locally generated room. Room microphone audio, Loopy's marked playback, a playback interruption, body history and HUD reach the controller through separate observation fields. Speech outcomes compare onset against the end of the key word. The legacy motor suite uses its own fixed decision clock.

| Outcome | Previous E4B SFT | Expressive E4B |
| --- | ---: | ---: |
| Personality closest to its demonstration in the held-out room | 3/8 | 7/8 |
| Arousal change in the demonstrated direction | 0/8 | 7/8 |
| Valence change in the demonstrated direction | 1/8 | 6/8 |
| Complete nod across 16 renditions of the same affirmative line | 3/16 | 16/16 |
| Head kept still on the eight personality hold trials | 2/8 | 8/8 |
| Gemini yes / no / unsure within 600 ms, 16 of each | 2 / 0 / 0 | 13 / 14 / 10 |
| Correct Gemini gesture within 1.2 s | 7/48 | 40/48 |
| Own neutral or quoted clips with a false gesture | 17/48 | 3/48 |
| Mid-stroke hold trials passed | 3/32 | 26/32 |
| Signed tilt reached 80% of requested travel | 0/6 | 5/6 |
| Complete motor trajectories within tolerance | 13/90 | 58/90 |

The frozen speech checkpoint ran 462 scenarios made from the original 96 Gemini test recordings. That set had been inspected in the preceding experiment. Of 48 semantic cues, 44 had a reliable timestamp. In 39 of the 48 episodes the correct gesture began while Loopy was still speaking. Playback cut before the cue succeeded on 66/71, a cut after the cue on 61/71, room-role playback on 89/96 and an existing head hold on 96/96.

A prospectively held-out set used four other synthesized voices, new statements and new surrounding text. Its 48 recordings supplied 212 scored scenarios. Of the 24 semantic cues, 17 had reliable word timing. The candidate got 15/17 within 600 ms, 17/17 within 1.2 seconds and 21/24 correct gesture shapes. All 24 neutral and quoted clips passed. Room-role playback passed 43/48, existing holds 48/48 and cuts before the cue 26/26. In the 16 interruption trials, nine had the head moving when the hold arrived. All nine settled. The analogous Gemini count was 26/26 moving out of 32 trials. The gym correctly counts a stationary head as ineligible for a mid-stroke success.

The original release bar includes at least 12/16 timely gestures in each class, at most 5% false gestures, 29/32 interrupted holds, six signed tilts and 22/90 matched trajectories. The candidate clears the full-trajectory threshold and misses several others. It is available as a simulator option.

## Personality and responsiveness

The model receives the requested system prompt and numeric valence, arousal and exploration strength. The eight-profile comparison holds the auditory event and scene constant. A match is the nearest demonstration across the head, torso, antennas and three translations. A matched affect change requires at least 20% of the demonstrated change projected in the same direction. The test covers one held-out room/perch and one event for the primary style comparison. A person's ability to name the character remains unmeasured.

The first performance library matched free-form text through word overlap. Only one of eight development paraphrases produced the closest measured style. The optional language step asks the resident Gemma to select among ten demonstrated acting styles with two orderings of the choices. The result is cached. The original system text still conditions the multimodal branch. In development this raised matching to 5/8 and preserved all eight holds. Claude Fable 5.2 independently wrote two further prompt sets, one describing character and one describing motion. On the held-out room the respective scores changed from 3/8 to 7/8 and 3/8 to 6/8. The repertoire covers the recorded styles, and these trials establish limited transfer to new wording.

The synthetic visual judge received renderings with no model or profile labels on the images, paired in both orders. GPT-5.4 chose the intended reference demonstration on 11/16 validation comparisons. It chose the expressive candidate's intended performance on 7/16 validation comparisons and 6/16 held-out comparisons. Those results give little basis for using its reward to train recognizable personality. The eight-panel movie lets the operator judge the movement directly.

## Directed motion and looking around

Using 550 admitted training performances for explicit scans, centering and double nods improved “face forward” from 0/16 to 16/16 on the held-out room and requested scans from 3/16 to 10/16. The end-of-window heading score sometimes gave credit for standing still. A separate measurement checks for at least 4° of actual yaw travel inside each unprompted scan window.

The exploration experiment fits a first-scan delay and repeat interval from 200 training episodes and 1,044 admitted scanning performances. A quiet release selects the timing for the active personality and exploration strength. When a scan comes due, the ages of recently viewed sectors determine which side to inspect. A current speaker, marked playback, salient microphone audio or an unfinished movement defers the scan. In a Mac worker probe, reversing only the recorded coverage changed the admitted final yaw displacement from −20° to +18°.

| Unprompted scan measure after a release | Directed controller | With learned scan timing |
| --- | ---: | ---: |
| Validation, at least 4° of measured travel | 0/89 | 67/89 |
| Held-out scene retest, at least 4° of measured travel | 0/89 | 76/89 |
| Fresh scenes, at least 4° of measured travel | 0/83 | 54/83 |
| Fresh scenes, final heading within 4° of the demonstration | 5/83 | 31/83 |

The 16 fresh episodes paired all eight personalities with two new exploration strengths and varied initial yaw, event phase and camera perch. They still use the same simulated-room family. Mean heading coverage on the existing test-room retest rose from 2.63 of five sectors to 4.63. Room-speaking and sound events expose a different limit. Loopy reached the demonstrated speaker heading 56/64 times, startled on 2/8 loud sounds and gave a smaller antenna response on 4/8 repeated sounds. The demonstrations startled on 6/8 and gave the antenna response on 8/8.

An additional candidate tried to start exploring from session onset without waiting for System 2. It used the first-scan onset observed in the training sessions, between 17.76 and 18.72 seconds. In 48-second quiet trials, seven profiles scanned and five looked both ways at high exploration. Only one of eight made more scans at high than at low exploration. Across profiles there were 25 scans at high and 28 at low exploration. All eight held-head controls stayed within 0.48° of yaw travel. The installed option uses the validated release-triggered scanner. Open-ended quiet starts and graded exploration strength remain an open training target.

## Training and runtime

- E4B generates full waypoint plans from a learned distribution over admitted training performances. Its library contains 4,340 listening performances, 181 verified nods, 244 shakes and 226 retreats. Candidate plans still pass through the existing count, range, path and kinematics checks and the app's single motor writer.
- A small classifier on a frozen Whisper-base.en encoder reads only the audible two-second prefix of Loopy's marked playback. The completion model also observes the age of a real playback cut. Training pairs truncate playback before and after a semantic cue. A separate frozen-Gemma language head trained on 2,296 distinct instructions chooses the signed deliberate performance. Its library has 3,072 examples.
- Supplementary synthesis produced 144 training and 48 test recordings across eight disjoint voices overall. One mismatched training example was excluded. The 192 recordings contain 13.4 minutes of audio. The five blinded judge runs used 100 calls with 119,385 input and 29,491 output tokens. Existing Atlas rooms supplied the visuals.
- A native-audio 12B baseline trained on the same 17,464 training decisions. Its regression head got 1/24 timely validation gestures, and its whole-trajectory head got 0/24. E4B with completed-prefix training got 18/24. The earlier PPO runs used directly measured simulator rewards. The selected controller combines supervised training, a learned speech readout and retrieval from verified demonstrations. The evaluation judge provided no training preferences.

## Replay and artifacts

The installed Mac checkpoint is `~/loopy-body-gym/expressive-v2`. The model directory in the experiment archive is `expressive-explore`. Both have the same component hashes. The signed tilt checks exercise the deliberate command branch. A coverage-reversal probe exercises the additional scanning branch. On a matched replay sample, adding style-language and explicit command retrieval reproduced all 32 personality pose traces and all 31 sampled speech pose traces exactly. The startup-only change in the declined experimental variant had no opportunity to affect the short speech panels.

The local experiment directory is `~/loopy-data/experiments/loopy-expressivity-v2/` in the shared development checkout. `validation-selection.json` records the pre-test speech selection and checkpoint hashes. `test-result.json` and `prospective-result.json` record the original and new voice panels. `personality-grid.mp4` shows the learned controller responding to the same input with eight personalities. `speech-comparison.mp4` shows the teacher, previous SFT and expressive controller on the same three own-speech acts and a room-speaker control.

`exploration-comparison.mp4` includes the measured head-mounted view alongside each simulated robot. `final-simulator-selection.json` and `installed-candidate.json` record the scan comparison, quiet-start decision and weight hashes. The release synthesis inputs, training scripts, selection receipts and measured traces accompany the archive.

The shared H100 volume stores the new voice data and episodes under `/lambda/nfs/diwank-reachy-utah/loopy-expressivity-v2/new-voices-and-episodes.tar.zst` and the model and run receipts under `results/`. The prior corpus and the earlier PPO/SFT comparison are documented in the [first speech experiment](body-gym-speech-rl-2026-11-23.md). On the Mac, file-fed requests through the production worker returned in a median 25–28 ms on marked own audio and 371–383 ms on the camera/room path across the final variants. These are worker times. The app also has decision cadence and physical travel time. The exact requests “Tilt your head to your right and hold it” and its leftward counterpart produced accepted +12° and −12° roll targets with zero yaw drift in the native worker. The Mac initially rejected a command tensor because Metal cannot accept float64. Explicit float32 conversion fixed the worker, and the signed checks above ran after the fix. The rollout scores and videos come from simulation. [Simulator launch instructions](../../docs/operation.md)

The gym suite passed 40 tests. The application suite passed 1,923 tests with one skipped. All 19 selected checkpoint files matched their recorded hashes in the native Mac install, and a fresh worker reached READY with a custom personality prompt.

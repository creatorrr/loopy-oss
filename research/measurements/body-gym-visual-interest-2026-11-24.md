# Looking at the moving toy

The optional v31 controller adds a trained visual localizer and a coordinated glance to the Gemma E4B v28 checkpoint. Loopy chooses between two moving toy cars from the last two pose-stamped images. The evaluator knows the toy identities and positions. The policy receives the images, camera calibration, measured body state and its ordinary conversational context. [Six-second Mac gym replay with head detail and camera feed](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/visual-interest.mp4) · [Camera from the running Gemini Live app](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/live-library-camera.mp4)

## Learning from the room camera

Four generated room backgrounds supplied 2,400 supervised image pairs at 1 fps with varied car positions, colors, head angles and exposure. A four-layer convolutional network predicted the moving object's new location after compensation for the camera rotation. Another 2,200 pairs trained a logistic classifier that checks whether a patch shifted between frames. The pottery studio supplied 400 validation pairs. In the withheld library scene the combined detector localized 271 of 356 moving toys and fired on 5 of 244 stationary pairs. The network alone scored 235 of 356 and fired on 19 stationary pairs. A second library sample scored 344 of 451 with 7 false detections in 249 stationary pairs. Correct localization meant a two-dimensional error below 8% of image width. [Pixel results](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/gated-pixels.json)

The controller rehearses coordinated torso, head and antenna waypoints from the measured pose. The torso begins its turn before most of the head movement. Rehearsal on 120 starting configurations supplied candidate motion parameters. A separate search compared six glance policies on the pottery table with a reward for choosing the correct toy, angular accuracy and reaching within 10°. Using 68% of the horizontal distance retained more of the room in view. The localizer learned from labeled image pairs. Simulator rewards selected the gaze settings. The E4B backbone weights came from v28. [Glance policy search](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/coverage-fit.json)

## Closed-loop comparison

The frozen library panel placed two cars in each of eight new arrangements and presented both motion orders. Each episode had two motion events, giving 32 choices. A correct choice means that after settling, the optical axis was closer to the moving car than to the distractor. The tighter measure requires the target to lie within 10° of the optical axis. Response time starts at the first camera exposure showing the change and requires at least 5° of progress with the correct toy closer. Medians include only responses that reached that threshold. [Scoring and individual controls](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/performance.json)

| Measurement | v28 | v31 |
| --- | ---: | ---: |
| Closer to the moving toy | 9/32 | 28/32 |
| First toy / second toy correct | 1/16 · 8/16 | 16/16 · 12/16 |
| Target within 10° | 0/32 | 4/32 |
| Median final angular error | 29.4° | 14.9° |
| Responded within the observation window | 7/32 | 30/32 |
| Correct on the native Mac, six episodes | 4/12 | 11/12 |
| Median exposure-to-response time on Mac | 1.44 s (2 responses) | 1.04 s (11 responses) |

The GPU gym advances the scene clock independently of inference duration. The Mac used wall-clock inference and the ordinary policy worker. Independent MuJoCo dynamics replays of the 12 Mac episodes gave the same 4/12 and 11/12 target-choice counts from the simulated head site. These replays completed without physics warnings. Seven v31 proposals and four v28 proposals were rejected by the writer in the 32-choice panel. All admitted movements passed the independent trajectory checks. [Dynamics replay results](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/render-native-base-native-coverage.json)

## What an observer can read

Blind readers saw the robot and both stationary toys immediately after each movement. The head detail used a second external camera. On the six paired Mac episodes, GPT-5.4 picked the correct toy in 4/12 clips with either controller. It read curiosity in 4/12 v31 clips and 0/12 v28 clips. Gemini 3.8 Flash marked the target unclear in all 24 clips and read curiosity in none. These two readers struggled to identify what caught Loopy’s attention from the external view. [Blind readings](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/readings-native-base-native-coverage.json)

As a positive control, a separate trajectory used the exact world coordinates and aimed directly at each toy from the same six arrangements. All reference paths passed the existing clearance check and completed the dynamics replay. The measured head pointed closer to the correct toy in 12/12 events and came within 10° on 11/12. GPT-5.4 identified the target in 3/12 clips. Gemini marked all 12 unclear. The same readers and framing therefore provide little evidence for training a target-choice reward. Use measured camera error for that reward, and human preferences to establish whether the gesture looks curious. [Known-target reference results](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/reference-results.json)

## Conversation and control

In two Mac trials a person started speaking from across the table during the visual event. With v31, the head moved at least 5° toward the speaker after 0.44 s and 0.46 s. With v28 the corresponding times were 0.48 s and 0.46 s. A late System 2 hold kept head excursion under 0.001° after settling. During replay of the original ginger and strawberry recordings both controllers selected the reviewed celebration and graded pleasure respectively. An earlier implementation let a visual plan continue after speech began. The app now associates an admitted glance with its camera exposure and yields it to new speech or an explicit command. Zero stale-motion cases were observed in the focused admission tests. [Spoken-control and gesture trials](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/performance.json)

The ordinary Mac app also ran two 31-second Gemini Live sessions with local file audio, a mock robot, the library splat and world-anchored animated cars. Both sampled 74 room frames and recorded zero body or camera faults. On the nine movements with the policy awake and nearby exposures, each session ended closer to the moving toy seven times. The respective median errors were 21.4° and 17.1°. These were separate live conversations with different speech timings. In a scripted Spark camera sequence the v31 detector identified all four moving-car events and fired on none of the eight camera-only or stationary pairs. The study covers the two simulated tabletop objects. Generalization to people, other moving objects and physical hardware remains unmeasured. [Live measurements](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/live-metrics.json) · [Renderer-only detections](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/spark-pixels.json)

The installed Mac checkpoint is `~/loopy-body-gym/trial-v31-visual-interest`. It shares the 46 files of the reviewed v28 parent and adds the visual weights. The app checks covered 1,979 collected cases in two segments, with 1,978 passing and one skipped. The monolithic run stalled during a sleep transition. That case passed in isolation and in the resumed segment. All 75 gym tests passed. [Running the trial](../../docs/operation.md) · [Checkpoint verification](/home/diwank/loopy-data/experiments/loopy-visual-interest-v31/install.json)

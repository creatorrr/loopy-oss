# Room diversity, social mirroring and idle yaw damping

The physical robot went to sleep at the operator's request. Measured head height was −43.9 mm and body yaw −1.4°. The writer reported asleep, the daemon reported enabled control, and there was no reported motion fault at the tuck. The following experiments use generated or recorded input and the simulator.

## Generation and data splits

The expansion uses a tabletop viewpoint in a sewing room, plant shop, hotel lobby, apartment dining nook, museum workroom, theater break room, optician's lounge and evening study. The project assigned the theater break room to validation and the lounge and evening study to test before submitting any images. The first five are training settings. These assignments extend the original six-room catalog. A room's lighting, fictional occupants, RGBD views, splat and two calibrated perches stay together. Actual image content can differ from the scene prompt. [Atlas reconstruction workflow](https://docs.atlas.worldlabs.ai/posed-images-to-splats)

The body gym pairs each setting and perch with pursuit, group framing, occlusion, switching targets, interruption, expression, listening and idle behavior. The social clips use KTH actions. Each matched set has a wave, clap, boxing motion and background-only control. The camera sweep, exposure and white balance match within a set. The foreground uses a matte and a tabletop occlusion approximation. These low-resolution grayscale performers are useful for controlled motion experiments. Their composites differ visibly from people filmed at a real desk. The clips store camera intrinsics, pose and timestamps for each exposure, actor presence and a per-frame visible foreground mask. [KTH Action Database](https://www.csc.kth.se/cvap/actions/)

The eight new local SPZ files have 56 corresponding posed RGBD views, each with matching RGB, depth and camera-grid dimensions. Valid depth coverage ranges from 14.7% to 97.8%. Together with the original six rooms, the gym has nine train rooms, two validation rooms and three test rooms. The full audit verified 768 six-second episodes, 12,418 saved camera frames and 18,432 body decisions with causal inputs and valid writer receipts. The training split has 512 episodes and covers all 144 room/perch/scenario combinations three or four times each. The pilot, validation and test splits contain 64, 64 and 128 episodes respectively. [Replay audit](/home/diwank/loopy-data/experiments/loopy-room-expansion-v54/audited/splits.json) · [Depth coverage](/home/diwank/loopy-data/experiments/loopy-room-expansion-v54/view-coverage.json)

The social set contains 336 four-second clips at eight exposures per second, totaling 10,752 frames. Of these clips, 216 belong to train, 48 to validation and 72 to test. Six performers supply 18 underlying takes. All composites of a take and performer stay in the same split. The audit decoded every frame and verified camera matrices, timestamp intervals, masks and coverage of each room/perch/action combination. [Clip catalog](/home/diwank/loopy-data/experiments/loopy-room-expansion-v54/social-clips/clips.json) · [Eight-setting preview](/home/diwank/loopy-data/experiments/loopy-room-expansion-v54/settings-preview.mp4)

## Visual wave fit

The experiment ran the production pose-landmark worker on decoded room pixels at 4 FPS. The actor mask was available only for assigning training labels. To label a window positive, all four frames needed a detected nose and at least one shoulder on the inserted performer. The window also needed usable wrist and elbow features. Only four positive training windows from two room clips met these criteria. There were 260 negative room windows from 36 clips. Each of the two supervised last-layer fits used eight positive and 520 negative examples, with equal aggregate weight for the two classes. The original-only fit drew all examples from KTH. The mixed fit replaced half of each class with room examples. Both used the same frozen hidden layer and validation-based threshold selection.

| Held-out source | Installed reader | Original-only fit | Room-mixed fit |
| --- | ---: | ---: | ---: |
| Room waves recognized | 0/18 | 0/18 | 0/18 |
| False greetings on room controls | 0/54 | 0/54 | 0/54 |
| Original KTH waves recognized | 40/40 | 40/40 | 40/40 |
| False greetings on original KTH controls | 1/80 | 0/80 | 0/80 |

Only three of the 18 held-out room-wave clips produced even one usable landmark window. A greeting requires two consecutive positive windows. This is an offline cue-reader evaluation with face-association and motor arbitration omitted. It exposes the sensitivity of the current wrist-and-elbow input to the background and crop. The contribution of compositing artifacts, camera framing and landmark tracking to the physical miss remains unresolved. The next comparison should measure hand and finger landmarks or hand crops on real desk waves, with both the hand and Loopy's camera moving. [Fit and ablation scores](/home/diwank/loopy-data/experiments/loopy-room-expansion-v54/visual-fit/results.json)

## Idle damping

The idle controller still approaches half the world gaze angle with the torso, letting the neck supply the rest. In the candidate the exponential decay time constant ranges from 6 to 9 seconds and the random rest between damping intervals ranges from 1 to 2.5 seconds. Previously these ranges were 8–12 and 1.5–4 seconds. The 2°/s maximum centering speed, smooth window edges, shell clearance and immediate yielding to other movement owners still apply.

In 60 matched pose/seed replays, each version halved the imbalance in 36 cases within 45 seconds. Among those cases the median time fell from 10.32 to 6.71 seconds. Median residual across all starts fell from 9.7% to 3.6%. Commanded world heading stayed fixed. From two opposed torso starts on the SDK linkage plant, the largest additional measured yaw was 0.016° relative to the old controller. Both yielded on the first interruption tick, with zero subsequent torso excursion during the hold. Hardware feel remains to be assessed at a later attended wake. [Paired damping measurements](/home/diwank/loopy-data/experiments/loopy-room-expansion-v54/damping.json)

## Gesture trajectory loss

Both supervised fits used the same admitted demonstrations and the same deployed four-beat readout architecture. The baseline minimized squared waypoint error with ridge regularization. The candidate used a Huber loss on pitch, roll, height and duration, successive beat differences, endpoint error and cumulative beat timing. The experiment used CPU linear algebra. Gemma's weights stayed frozen.

| Held-out wave metric | Baseline | Fine-grained loss |
| --- | ---: | ---: |
| Roll error between successive beats | 1.328° | 1.267° |
| Height error between successive beats | 0.852 mm | 0.780 mm |
| Writer-admitted waves | 36/40 | 36/40 |
| Writer-admitted waves on the separate reserve | 17/20 | 16/20 |
| Writer-admitted waves on 96 sampled physical poses | 50/96 | 50/96 |

The 96 poses are repeated samples from three previous physical windows. The replay conditioned the policy on measured state and anchored the wave to the last writer command. The fine-grained fit missed an additional held-out nod and gave slightly better beat timing on the scripted examples. It remains an experimental checkpoint. [Full family and axis scores](/home/diwank/loopy-data/experiments/loopy-room-expansion-v54/loss/results.json) · [Physical-pose replay](/home/diwank/loopy-data/experiments/loopy-room-expansion-v54/loss/physical-poses.json)

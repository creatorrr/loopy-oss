# Personality timing and turning toward a speaker

The Gemma 4 E4B simulator trial varies which part of the body leads an expression, then learns how much the torso should help Loopy turn toward a person. The predecessor is `trial-v16-augmented`. The experiment changes motion selection and performance inside the single-writer controller. All recordings use simulated motion and file-fed audio. [Parent checkpoint and human-reviewed gestures](body-gym-reviewed-performances-2026-11-24.md)

## Training the state performances

We auditioned the existing movement and two variations on each of ten acting directions. All 30 auditions began from the same measured pose, at medium arousal, expressing curiosity. For the shy companion, one antenna could peek before the head leaned forward. For the formal character both antennae, the head and the torso could turn together. For the understated goth a single antenna could lead a low, oblique look. Each variation adjusted four learned emotional waypoints. Retiming and the existing trajectory, clearance and linkage checks ran before playback. Smaller accents were tried when a proposal failed. The original performance supplied the fallback.

Gemini Flash judged all six screen orders for each three-way audition. A new performance needed at least three votes and a strict plurality over the alternatives and abstentions. We pooled identical trajectories and divided their votes by their number of seats. The judge selected the moderate goth variation and the stronger formal variation. The other eight retained their prior movements. On ten identical-motion controls it abstained six times and chose a side four times. These rankings are offline preference supervision for the demonstration bank. The E4B text and motion adapters keep their trained weights.

We applied the winners to 3,406 training demonstrations, changing 328 goth and 345 formal state actions. All 10,973 records for other movement types, including speech, stayed identical. A file-by-file comparison of the 40-file personality checkpoint found changes confined to the state demonstration bank.

## What changed on the Mac

The production policy worker received three System 2 emotions at two arousal levels for each of the ten named personality prompts. Both controllers made the intended reference movement on all 60, with zero rejected proposals. All 30 high-vs-low pairs increased the measured amplitude. Each responded on the first scheduled decision. All ten additional mid-expression head holds settled with less than 0.001° of subsequent head travel. The emotion score compares the measured pose trajectory to the previously human-reviewed shape.

Over the six formal-style trials, median maximum yaw was 6.8° at the head and 6.0° at the torso. Both had been stationary on those axes. The head and torso crossed 1° on the same control tick at the median. For goth, the left antenna crossed 3° a median 50 ms before any head rotation crossed 1°. It previously crossed 210 ms afterward. The median final height moved from 1.0 mm above the starting pose to 0.6 mm below. [Side-by-side replay of joy and concern](/home/diwank/loopy-data/experiments/loopy-personality-performance-v17/personality-comparison.mp4)

For a blind identity test, the judge saw two actors expressing the same emotion at the same intensity. It had to identify the requested actor for *both* personality descriptions in *both* screen orders. The test crossed delight and disappointment, two strengths and five pairs of personalities. Half the comparisons were viewed from a new angle. V16 and the new trial each passed 3 of 20 actor identifications. Consistent wrong assignments went from two to three. A separate comparison asked which of two performances of the *same* character conveyed the direction better. Of seven visibly changed pairs, the trial won three, v16 won one and three reversed with seat position. Two duplicate controls tied. The six earlier human readings supplied a separate check of the emotion judge. It agreed with four at each camera angle, recognized all four frozen poses at each angle, and missed the celebration and the slight disappointment at both angles. The new persona clips have yet to receive a human rating.

We also varied the prompt and initial pose independently, using the same one of ten prompts, emotion and arousal for each pair. Both checkpoints reached the intended emotion shape on 10/10 named prompts from a neutral start, 10/10 reworded prompts from neutral, 6/10 named prompts from an off-center start and 8/10 reworded prompts from that start. This isolates a failure that can occur even with a familiar prompt. The independent E4B text probe matched eight of ten reworded prompts on H100 and Mac, in both batch and single-prompt inference. It mapped the astromech description to the teenager and the goth description to the sulking character.

## Learning how much the torso should turn

A longer interaction exposed repeated rejected proposals. After a streamed state change Loopy spoke, then heard a different voice off to one side. The camera updated from the simulated head at 1 fps against a baked room. The room bearing was recomputed in head coordinates. The original personality trial incurred 56 rejections over 36 H100 episodes in the library, compared with 28 for v16. A captured formal example reached 15° of head yaw toward the speaker, then tried to reach 31° with too little torso assistance. That path failed clearance on repeated attempts. Increasing the torso share allowed the same final head yaw from the captured pose. In a goth example the head had already reached the speaker’s side, then a new proposal would pull it back toward center too quickly.

We fit torso assistance using simulated states reached after ten personalities had performed an emotion. Each admitted turn could supply the next starting pose. Five possible torso fractions competed on the same head turn; both the production rehearsal and the gym writer had to admit the action. Training, validation and held-out demonstrations used disjoint originating pose seeds. The conditional fit used the signed difference between head and torso yaw, projected toward the sound. The fit chose a torso fraction of 0.65 when the head was more than 4° behind the torso and 1.20 otherwise. The aligned-gaze option continues the current plan while a voiced speaker is already within the angular tolerance. Fresh System 2 requests retain their usual routing.

| Turn calibration | Training | Validation | Held-out poses |
| --- | ---: | ---: | ---: |
| V16 torso assistance | 695/1,161 | 143/259 | 184/329 |
| Best single fraction | 856/1,161 | 192/259 | 256/329 |
| Assistance conditioned on head lead | 922/1,161 | 215/259 | 279/329 |

The fit maximizes admitted turns. Episode-level tests separately measure how early Loopy responds, how long it faces the speaker and whether it expresses its own speech.

## Following a conversation in two rooms

Each episode begins with a streamed emotional state, continues with Loopy’s recorded speech and timed partial transcript, and ends with speech from the room audio channel. The library had 16 distinct outgoing replies and the pottery studio 15 different replies. Each ran under both changed personalities, with four extra interrupted library episodes and six extra interrupted studio episodes. The views and microphone bearing followed each controller’s own head. The source bearing was 38° in the library and 32° in the studio, with both sides represented. Camera images used rotation of a calibrated, pre-baked room view. This test exercises response to a voiced bearing and does not measure visual face localization.

A facing success requires the average absolute head-direction error over the final half-second of room speech to fall within 15°. A speech success requires the independently labeled gesture to be admitted during its utterance, or no speech gesture when quiet was appropriate. The head can keep moving from a preceding request. A rejection counts every rejected proposal, including retries.

| H100 controller | Library facing / 36 | Studio facing / 36 | Library speech / 32 | Studio speech / 30 | Rejected proposals, library / studio |
| --- | ---: | ---: | ---: | ---: | ---: |
| V16 | 34 | 26 | 29 | 24 | 28 / 31 |
| V16 + aligned gaze | 34 | 35 | 29 | 24 | 25 / 35 |
| V16 + aligned gaze and fitted torso assistance | 35 | 36 | 29 | 24 | 2 / 24 |
| New personality performances | 30 | 27 | 29 | 22 | 56 / 25 |
| New personalities + aligned gaze | 31 | 36 | 29 | 22 | 50 / 27 |
| New personalities + aligned gaze and fitted assistance | 36 | 35 | 29 | 22 | 3 / 28 |

The listening-only checkpoint and v16 produced bit-identical measured body trajectories through the sample immediately before the room speaker arrived in all 72 episodes, including during Loopy’s own speech. We also checked for completed movements in the measured pose, from the admitted gesture through the next gesture or room speaker. Among non-quiet, uninterrupted examples the existing reference-shape and nod/shake/retreat tests passed 25/28 library and 12/26 studio performances for each of those checkpoints. Human recognition could differ substantially from this geometric test. Both checkpoints honored all ten interrupts.

The listening-only checkpoint reached the first 6° of the turn in a median 780 ms in the library and 880 ms in the studio, compared with 720 ms and 860 ms for v16. The medians include episodes that reached the threshold. The fitted controller finished facing the person more consistently. The two studio speech losses in the new-personality trial occurred for the goth character, on a refusal and a disappointment. Their outcomes drove the decision to keep the personality variant separate. [Listen and watch Loopy’s camera through one library conversation](/home/diwank/loopy-data/experiments/loopy-personality-performance-v17/conversation-in-the-library.mp4) · [Trajectory preservation check](/home/diwank/loopy-data/experiments/loopy-personality-performance-v17/speech-preservation.json)

## Native Mac replay and checkpoints

On nine matched library episodes, all four Mac checkpoints ended facing the room speaker and honored the interrupt. V16 and the listening-only checkpoint each admitted all eight expected speech responses and rejected one motion proposal. The personality-only and combined checkpoints each admitted seven of eight and rejected five proposals and one proposal, respectively. For the listening-only checkpoint, the final facing outcome agreed with H100 on all nine episodes. On one refusal the Mac shook its head and the H100 chose the uncertain gesture. The two devices can produce visibly different performances for the same input. [Per-device replay comparison](/home/diwank/loopy-data/experiments/loopy-personality-performance-v17/native-cross-check.json)

For a Gemini Live conversation in the Mac simulator, select `~/loopy-body-gym/trial-v17-listening`. The separate `trial-v17-coordinated` checkpoint includes the formal and goth variations for visual review. All 40 files in each checkpoint matched between the Mac and H100. The body gym passed 56 tests and the renderer, HUD and Robotics ER checks passed 135. The default renderer also reproduced all 31 reference frames pixel for pixel. Experiment scripts, measured poses, checkpoint files and recordings are archived under `/lambda/nfs/diwank-reachy-utah/loopy-personality-performance-v17`. [Mac simulator options](../../docs/operation.md)

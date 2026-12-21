# Rhythm in a listening gesture

Loopy hears one person read “Dogs are sitting by the door” twice, then hears a second person. Both sides of the 21-second film start at the same pose in the same room, receive the same recording and speaker bearing, and get the same instruction to attend. Each robot’s camera updates as its head moves. Each side runs its own E4B body worker. The external view renders its measured simulator trajectory at 25 fps. [Watch with sound](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/listening-comparison.mp4)

In the blinded simulator film the operator judged both listeners close, with a slight preference for B when pressed. B was the earlier single-rise motion. A was the new rhythmic motion. We kept the earlier listener as the preferred setting and recorded one near-tie with a forced preference for B across scenes two and three. [Human comparison](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/human-review.json)

The earlier physical observer saw curiosity and thought pleased listening was plausible given the short run. That observation remains unscored. This experiment uses recorded human speech, simulated bearings, a head-mounted room camera and simulated motors. The two speakers in the film come from RAVDESS and CREMA-D. The broader comparison also uses the Toronto Emotional Speech Set. [Attended observation](body-gym-physical-listener-2026-11-24.md) · [Recording credits and terms](/home/diwank/loopy-data/experiments/loopy-causal-listener-v45/credits.md)

## Motion supervision

We created four ways to acknowledge a pleased speaker while keeping gaze available for tracking. They included a brief double bow, alternating antennas, two vertical bounces and an attenuated version of the gesture the observer liked when Loopy talked about ginger. Transferring that last gesture to listening was an experiment. The earlier preference applied to speaking.

Ten personalities and varied starting poses, valence and arousal produced 1,700 training demonstrations and 480 held demonstrations. Each has two sequential packets, the starting pose for each packet, the system prompt and per-axis masks, targets and durations. The compact version uses the bounce subset, with 430 training and 120 held demonstrations. The download includes the synthetic motion examples and the fitting scripts. [Trajectory corpus](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/listener-trajectory-corpus.tar.gz)

The production interface accepts four waypoints taking at most two seconds. Minimizing mean squared pose error during compression lost the second bounce. We ranked waypoint subsets first by disagreement with the teacher's number of completed rises, then by pose error. A supervised ridge readout predicts the selected targets and timing from personality, modes and initial pose. The E4B backbone and the acoustic listener were frozen. A trial-specific fallback shortens travel on the waypoint clock when rounded durations exceed two seconds. Every proposal still passes the existing path checks. The gym calibration reports the count of completed rises and the median interval between them. It requires a subsequent descent, enough prominence to clear small fluctuations, and separation between peaks.

| Executed on 16 fresh starting poses × 10 personalities × 3 arousal settings | Accepted | Two completed rises |
| --- | ---: | ---: |
| Earlier listening motion | 480/480 | 0/480 |
| Four waypoints fitted to position error | 480/480 | 0/480 |
| Beat count and position error | 472/480 | 455/480 |
| Beat count, position error and duration fitting | 480/480 | 456/480 |

The final gesture lasted 1.76–2.00 seconds. Median antenna travel increased from 36.6° at arousal 0.18 to 45.1° at 0.56 and 47.8° at 0.94. Every one of the 160 matched high/low pairs had greater antenna travel at high arousal. Measured yaw varied by less than 0.001° during these isolated gestures. Twenty-four examples produced one measurable rise. [Per-trial motor measurements](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/final-controls.json)

## Acoustic trigger and interruption

Ten fixed-step conversations exercised the actual body-policy worker, 4 fps camera selection and 50 Hz writer. The two versions admitted a pleased or downcast response on the same tick in every conversation. Four uninterrupted pleased recordings produced two measured rises each with the final readout. A neutral recording, a held pose, a missing bearing and marked self-playback each suppressed the pleased response. A hold issued 240 ms into the response stopped it. All admitted actions passed independent rehearsal.

The real-time Mac replay used five recordings or control conditions. Three uninterrupted pleased responses showed rises 760 ms apart. One began 780 ms before its speaker finished. The other two began 340 and 420 ms after the speaker finished. Those three admission times matched the earlier checkpoint on this run. The separate interruption trial started 180 ms later than its earlier counterpart. Both stopped on a hold, with zero measured pose range from the third writer tick after the hold onward. The recordings used file-fed audio and a simulated robot. [Timing and motion measurements](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/final-outcomes.json)

## What the visual judges could read

Two judges reviewed the candidate gestures anonymously. In development, Gemini preferred the two-packet bounce in both display orders with the actor audible. GPT-5.4 saw ordered frames and the actor's delivery label and rated both versions equal. Across three held recordings, two external camera angles, two movements and two judges, none of the 24 silent readings selected happiness. With the speaker audible to Gemini or described to GPT, neither judge consistently preferred either two-packet performance across orders on any held speaker.

In the deployed four-waypoint comparison, Gemini picked the rhythmic listener in both display orders for the pleased reading by the first speaker. GPT picked the same screen position after the swap. Neither judge reproduced a preference for the second speaker.

We also tested the judges against the observer's earlier preferences, swapping display order and adding or withholding four human-labeled reference clips. Both recovered the ginger preference and recognized identical controls. Both missed the strawberry preference. GPT recovered the near-tie on the curiosity clip. The four reference clips gave neither judge additional consistently correct cases. These results support using human comparisons for emotional meaning and the gym's measured traces for rhythm and timing. [Counterbalanced human-preference checks](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/calibrated-judge.json) · [Blinded readings of the executed final motions](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/actual-final-pair-ratings.json)

The Mac simulator trial is `~/loopy-body-gym/trial-v49-listener-rhythm`. It inherits the v48 timing-only checkpoint. The earlier single-rise listening gesture remains the recommendation for ordinary listening.

## Uninterrupted Gemini Live conversations

Two 39.56-second Mac simulator sessions fed the same three microphone recordings to standard Gemini Live. The films pair the recorded head camera with a MuJoCo view reconstructed from the mock daemon’s measured poses at about 25 Hz. The soundtrack aligns the file-fed microphone and the actual simulated speaker output. In the rhythmic checkpoint session Gemini asked for a hold on the second turn. Incoming speech filled the three-second output queue, the response cut off and the following tilt request reached the simulator microphone but never reached Gemini. In the earlier checkpoint session all three turns received audible replies. The last recording asked for a right tilt and hold. Gemini’s input transcript garbled the tilt, and the body received a hold-only instruction. The two sessions differ in cloud responses, so neither result establishes a latency or reliability difference between motion checkpoints. [Earlier listening motion with three replies](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/live-earlier.mp4) · [Session with an interrupted response](/home/diwank/loopy-data/experiments/loopy-listener-beats-v49/live-conversation.mp4)

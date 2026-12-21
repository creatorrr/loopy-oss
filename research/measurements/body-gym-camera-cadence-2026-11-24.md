# Four-frame-per-second input for visual attention

The moving-toy replay used the published conversation corpus's 1 fps sampler.
The pursuit gym had already sampled active tracking at 4 fps. The v32 attentive
Gemma checkpoint now receives a nominal 4 fps in the simulator. The six-image
input includes four consecutive recent exposures and two older views. Every
exposure travels with the pose at capture. The historical corpus and its
1 fps reproduction remain available.

## Matched moving-toy evaluation

The same frozen v32 checkpoint ran on eight placements in a baked coworking
lounge, with both orders of the moving toys. Both camera settings received an
8 fps source. The simulated head controlled each run's view. The scorer used
the known world positions of both toys. It measured response from the start of
movement until the target's angular error had fallen by at least five degrees
and the target was nearer the gaze axis than the distractor.

| Measurement | 1 fps | 4 fps |
| --- | ---: | ---: |
| Ended closer to the moving toy, 32 changes | 29 | 31 |
| Median response among successful changes | 1.70 s | 1.22 s |
| Median age of newest frame at decision start | 440 ms | 120 ms |
| Ended closer to the moving toy on the Mac, 12 changes | 11 | 12 |
| Median successful response on the Mac | 1.92 s | 1.42 s |

In 12 additional placements with stationary objects and changing brightness,
neither setting produced a visual glance. An early 4 fps detector that also
consulted longer image pairs made a false glance during another stationary
scene. Comparing adjacent exposures removed that glance and produced the same
31 successes. Both rates respected a hold and triggered the two expected
own-speech gestures in the control trials.

Across the 16 moving-toy episodes and eight control episodes, the GPU simulator's
writer rejected 2 proposed trajectories at 1 fps and 14 at 4 fps. Diagnostic
replays traced the 14 to other motor proposals, with 13 pose or rate checks and
one clearance check. Independent trajectory checks passed for every admitted
plan. The smaller wall-clock Mac panel had zero trajectory rejections at either
rate. These counts describe these rooms, toy trajectories and initial poses.

## Camera input in the Mac app

The app ran with Gemini Live, the local body worker, an isolated mock daemon,
the Atlas library room and file-backed audio. The trace recorded all six image
timestamps at the worker boundary and matched each distinct timestamp against
the camera renderer's log. This counts frames that reach the policy, including
frames carried in the history of a later decision. The resulting rates were
0.97 and 3.97 distinct exposures per second with explicit settings. A fresh
launch with the final visual detector and no rate flag delivered 143 distinct
exposures across 35.50 seconds (4.00 fps), with 2.77 decisions per second and
a median newest-frame age of 161 ms. The writer ticked at 50 Hz.

The workstation's raw traces, timestamp summarizer and side-by-side video are
under `~/loopy-data/experiments/loopy-camera-cadence-v36/`. The video shows the
newest frame on each inference call and displays its capture time.

# Kimodo desk waves from Reachy's camera

[Watch the 16-second paired preview](/home/diwank/loopy-data/experiments/loopy-kimodo-wave-pilot/review.mp4). Each row of the table corresponds to four seconds in the video. The left view has a fixed camera. The right view pans through ±9° with the person fixed in the same room. Insets enlarge the hand for inspection. Scoring used the original clean clips.

| Human motion | Fixed-camera wrist travel, horizontal | Fixed / turning usable body-landmark windows | Fixed / turning frames with right hand tracked |
|---|---:|---:|---:|
| Broad wave | 21.6 px | 7 / 0 | 14 / 16 |
| Wrist wave | 8.6 px | 7 / 13 | 21 / 22 |
| Finger wave | 2.3 px | 13 / 6 | 30 / 28 |
| Raised hand held still | 2.3 px | 13 / 6 | 30 / 28 |

Each hand-tracking count is out of 32 frames. The body-landmark reader took 16 samples per clip at its normal 4 Hz. It emitted zero positive windows, zero greetings on six wave clips and zero greetings on two controls. This uses the per-clip rows in the score file. Its standard aggregate only counts the test split, while these eight clips belong to a pilot split. [Body reader output](/home/diwank/loopy-data/experiments/loopy-kimodo-wave-pilot/reader.json)

The separate MediaPipe Hands probe took full frames at 8 Hz. Scoring matched its predicted wrist to the actor within 12 pixels using labels only after inference. With fingers curling, its measured average wrist-to-fingertip distance across the four moving digits shortened relative to the matching control by a median 0.85 px with the camera fixed and 1.16 px with it turning. During extension the respective differences were +0.38 and +0.04 px. Each curl estimate uses nine matched frames. This measures visibility and a small motion signal on one synthetic hand. A test on held-out real desk waves is still needed to measure recognition. [Hand probe](/home/diwank/loopy-data/experiments/loopy-kimodo-wave-pilot/hand-scores.json)

## How the samples were made

Kimodo-SOMA-RP-v1.2 generated three 120-frame takes on the shared GH200 using a text prompt, seated pose constraints, seed 1103 and 100 diffusion steps. The checkpoint revision was `0e3c89024d896064b6851201373f7834784a386b` and the upstream code revision was `e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954`. The normal local text encoder ran with cached weights. We ran the source checkout with the optional motion postprocessor disabled because its native build passes x86 compiler flags on ARM. Upstream's text encoder emitted adapter-loading warnings. This pilot measures the resulting constrained motion and does not isolate the contribution of the prompt. [Motion generator](../body-gym/experiments/social_mirroring/kimodo_motion.py)

The renderer applied the public SOMA mesh to each take, opened the right hand in all conditions, then added authored flexion to four fingers on a copy of the hold take. This provides an exact paired control for the rest of the body. Rendering used the calibrated apartment dining perch from the Atlas training rooms, a manually traced far tabletop edge and a simply shaded actor. The camera rotated around a fixed optical center. The preview and source clips are synthetic. [Renderer](../body-gym/experiments/social_mirroring/kimodo_render.py)

All eight source videos decoded to 32 frames at 320 × 180 and 8 FPS. Their label files contain camera intrinsics and poses, timestamps, projected joints, visible actor masks and visible right-hand masks. The audit checked matched camera paths across actions, identical non-finger joint projections for the finger and hold pair, and visible hand pixels in every frame. When the camera turned, even the held wrist traveled 57.8 pixels horizontally. [Clips and labels](/home/diwank/loopy-data/experiments/loopy-kimodo-wave-pilot/clips) · [Visibility and travel](/home/diwank/loopy-data/experiments/loopy-kimodo-wave-pilot/render-audit.json)

# Posture during visual attention

The optional v34 Gemma E4B simulator controller draws its head slightly back as a toy moves, then lifts and reaches toward the toy. The user’s previous review described the v31 and v32 curiosity performances as good and very similar. Those versions shared little forward movement. The v34 preview shows the simulated body and its actual 1 fps input during a moving-toy event and during Loopy’s own recorded uncertain reply. The toy event is the correctly tracked example nearest the median forward travel among the six filmed arrangements. [Watch the 15-second replay with sound](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/camera-and-body.mp4)

## Learning a movement that fits between turns

The earlier curiosity performances advanced 4.6–5.4 mm. The v32 visual policy preserved its starting horizontal translation during a glance. Transferring the original forward movement to a turning head exceeded the existing shell-clearance check on all 30 sampled v32 development plans. Combining the movement and head rotation more slowly still failed those same checks. The first supervised version produced less than 1 mm median incremental travel in the music room. In a separate kitchen it tracked 28/32 targets against the parent's 30/32 and had 17 rejected proposals against four. [Clearance replays](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/diagnosis.json)

The second round tested three sequences. The version that briefly withdrew before reaching forward preserved gaze accuracy in the music room. Its optional motor head learns from 530 full-scale, writer-approved demonstrations and uses 133 disjoint validation seeds. The other two versions changed the pitch and roll of the gaze as well as translation and missed the development criteria. All variants used the same E4B backbone, camera localizer and motor limits. The data include the shortened demonstrations as well as the full movements. [Development criteria](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/protocol.md) · [Download the 2,446 rehearsed demonstrations](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/peek-demonstrations.jsonl.gz)

To reproduce the selected motor head, supply the v32 attentive head and a new output path in the body gym environment. The reproduced weights matched the Mac trial file byte for byte. The features capture personality and affect, and each proposed movement undergoes a clearance rehearsal at the current posture. [Trainer](../body-gym/body_gym/fit_gaze_posture.py)

```sh
python -m body_gym.fit_gaze_posture peek-demonstrations.jsonl.gz \
  "$HOME/loopy-body-gym/trial-v32-attentive/gaze-expression.npz" \
  ./gaze-expression.npz
```

## Gaze, timing and control

Forward travel measures how far the head advanced from an earlier instant in the same toy event, projected toward the toy’s world position. It includes the return from the brief withdrawal. Latency starts at the 1 Hz camera exposure that revealed the movement and ends once the head has turned at least 5° closer and points nearer the correct toy than the distractor. The GPU gym advanced its scene clock independently of inference duration. The native Mac used elapsed wall time.

| Paired condition | Correct targets, v32 → v34 | Median response, v32 → v34 | Median forward travel, v32 → v34 |
|---|---:|---:|---:|
| Music room, development | 28/32 → 28/32 | 0.68 → 0.68 s | 0.00 → 5.19 mm |
| Coworking room, held-out placements | 29/32 → 30/32 | 0.70 → 0.73 s | 0.00 → 3.11 mm |
| Six coworking cases, native Mac | 11/12 → 10/12 | 1.02 → 1.00 s | 0.00 → 3.69 mm |

An ordinary scan can also finish pointed toward the correct toy. Requiring a visual action to have been admitted in the event window as well as a correct final direction gives 27/32 for both versions in the held-out gym and 10/12 for both on the native Mac. The extra unfiltered native success for v32 occurred after a spontaneous scan. This distinction matters when using final gaze as an RL reward. [Action attribution by condition](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/visual-admissions.json)

Three additional native repetitions on three selected motion sequences reproduced that difference. Both controllers had 12/18 events with an admitted visual action and the correct final direction. V32 ended closer to the correct toy on three additional occasions, always the second movement in the same arrangement. V34 had six rejected nonvisual proposals in those repetitions, all on pose or rate limits. [Matched repeat outcomes and rejections](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/repeat-summary.json)

The changing toy had left the camera view in that arrangement. On both recordings it occupied over 700 pixels on the preceding exposure and zero on the next. Replaying the actual camera inputs yielded no localization on the missed exposure for either controller. Across all native events the moving toy was visible on both exposures in ten cases. Both controllers had a correct final direction and an admitted visual action in nine of those ten. In the held-out gym this measure was 24/28 for v32 and 25/28 for v34. The rebuilt pixels used for visibility matched the recorded inputs to within 0.04 mean absolute pixel levels on a 0–255 scale for every scored frame. [Visibility and action attribution](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/visibility-panel.json) · [Replay of the actual missed exposures](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/observed-decisions.json)

On the held-out panel both versions had two rejected proposals and zero independent path-audit failures. In separate native trials, a new speaker elicited a 5° turn in 0.48 and 0.46 s with v34, versus 0.50 and 0.46 s with v32. The late hold settled, and the ginger and strawberry recordings retained their reviewed celebration and graded pleasure. [Event-level results](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/results.json) · [Interruptions and speech controls](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/performance.json)

Two ordinary Mac app sessions connected to Gemini Live, used file audio and a generated library, and received three scripted calls apiece through the body-tool entry point. Low and high exploration were presented in both orders, followed by a hold. All six calls were accepted. The head advanced a median 0.39 mm across ten low-strength glances and 3.48 mm across twelve high-strength glances, projected along the final head bearing. Median lift increased from 0.34 to 3.01 mm. Both holds had zero settled rotation or translation, and both sessions recorded zero body or camera faults. [Streamed controls and measured motion](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/streamed.json)

## Curiosity and doubt

With the sound and camera context removed, GPT-5.4 labeled five of six original glances curious and four of six new glances curious. Gemini 3.8 Flash labeled three original and two new glances curious. For the uncertain speech control there were three distinct body trajectories across six presentations. The speech controller admitted an uncertainty action on each one. GPT called two of the distinct movements curious and the third still. Gemini’s readings changed on repeat presentations of two identical clips. In paired comparisons with the uncertain performance, GPT picked the investigating robot in both display orders on all three arrangements for either controller. Gemini did so on one arrangement with v32 and two with v34. Both identified a still-frame control. These results establish a controllable change in posture. Human recognition of the new peek and the uncertain response remains open. [Blind readings and duplicate controls](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/perception.json) · [Independent dynamics replay](/home/diwank/loopy-data/experiments/loopy-attention-posture-v34/dynamics.json)

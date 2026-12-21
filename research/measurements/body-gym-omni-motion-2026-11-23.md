# Native-audio backbones controlling Loopy in simulation

The installed expressive Gemma E4B controller met 29 of 40 event objectives in eight held-out episodes. Qwen3-Omni and E4B each met 27 using the same small trajectory head. Liquid met 22 and Nemotron met 20. Qwen is a candidate for further controller training. Nemotron's strength here was the shape of a single movement from a known starting pose.

| Frozen backbone or controller | Correct movement type, macro average | Error in the next 1.6 s of measured motion ↓ | Full-episode objectives | Warm H100 inference |
| --- | ---: | ---: | ---: | ---: |
| Installed expressive E4B, existing heads | — | — | 29/40 | Role-specific Mac timing in replay |
| E4B, existing adapter and common head | 67.1% | 0.659 | 27/40 | 110 ms |
| Qwen3-Omni-30B-A3B Thinker | 74.6% | 0.659 | 27/40 | 94 ms |
| Nemotron-3-Nano-Omni-30B-A3B, fused | 70.7% | 0.584 | 20/40 | 529 ms |
| LFM3-Omni-2B | 73.2% | 0.596 | 22/40 | 44 ms |
| Numeric observations only, common head | 52.2% | 0.689 | 18/40 | 5 ms assumed for replay |

**Qwen** handled all four hold events and both centering requests. It missed the one nod and one shake. Its head also proposed 100 trajectories that exceeded the allowed slew rate. The writer rejected all 100. The installed E4B controller had three such rejections, and performed both speech gestures. The installed controller has specialized speech and command training.

**Nemotron** reproduced the expert trajectory most closely when starting from the expert's measured pose. It achieved 2/14 scan objectives across the full episodes, compared with 6/14 for Qwen and 7/14 for the installed E4B. Its half-second inference contributed to a different control cadence in the simulator. The experiment did not isolate latency from model errors.

**Liquid** oriented toward the speaker on 15/16 events and was fastest on H100. It missed all four held-head objectives. It merits consideration for a small local controller if those failures can be addressed. The earlier Mac timing of 112 ms used the speech probe's inputs. [Speech probe and device measurements](body-gym-omni-backbones-2026-11-23.md)

## Matched training and evaluation

The probe froze six camera frames at 1 fps, two separately marked 16 kHz audio windows ending at the decision, a personality prompt, and the current instruction and affect. Each head also received the same numeric pose history, pending trajectory, sound bearing, mode strengths, and room coverage. Frames and audio changed with each scene and with the controller's own actions in closed loop. Each omni model used its existing pretrained representation. Gemma used the adapter already trained for Loopy, so this is a comparison with the project's current Gemma investment.

The manifest contains 544 training, 136 validation, and 204 test decisions from the pre-existing persona corpus. Each partition includes 13 motion types and a continue decision. Sampling capped examples per type and gave continue four times the quota of a movement type. This produces more examples of motion initiation than continuous deployment does. We selected kernel parameters using validation macro accuracy. The same head learned both the motion type and the normalized waypoint, joint mask and timing descriptor. Within the predicted type it retrieved the closest train-split performance to that predicted descriptor.

For each of the 204 held-out decisions, we replayed the writer's complete preceding action history, checked the restored measured pose, then let the teacher and the candidate each drive the same simulator for 1.6 s. The error column is root mean square deviation across time and nine axes, averaged equally over the 14 decision types. The units are 3° for roll and pitch, 4° for head yaw and torso, 6° for the antennae, and 2 mm for translation. The production rate and linkage checks ran before each proposed path. A rejected action left the pending movement in effect.

The separate full-episode test used eight further persona episodes drawn from four families. None appeared in the 884-decision manifest. The test re-observed the camera, microphones, body and active plan throughout each episode. Inference delay was each encoder's warm H100 median rounded up to the next 20 ms control tick, with the existing role-specific Mac delays used for the installed controller. Network transit is excluded. Each controller could retry a rejected plan on the next decision. The 40 objectives include 16 speaker-attention and 14 scan events, with just one each for nod, shake, startle and repeat-sound ear response. A broad speech comparison has its own 92-recording evaluation. These counts do not establish human-rated emotiveness or hardware performance.

## Reproduction

The manifests, extracted features, action heads, scored traces, and scripts are in the shared experiment at `/lambda/nfs/diwank-reachy-utah/loopy-environment-v3/results/omni-motion`. The companion scripts are in `results/scripts`. The pinned model revisions and fused NVIDIA setup are described in the [earlier comparison](body-gym-omni-backbones-2026-11-23.md).

# Wave recognition with timing labels

Eight public repeat-test participants supplied 9 visually timed smartphone waves. Four other participants supplied 8 timed UTD lab waves. All 219 public test control clips were included (11.75 minutes). The annotated panel includes multi-wave clips. Annotations use a 4 Hz contact sheet on the 8 Hz feature clock, so sub-quarter-second differences in onset need a finer review. Two ambiguous training clips were excluded from timing supervision. The body checkpoint was held at v53.

| Reader | Smartphone event hits / 9 | Lab event hits / 8 | False replies on 219 controls | Median delay on hits, phone / lab |
|---|---:|---:|---:|---:|
| v55 at original threshold | 2 | 4 | 1 | 0.94 / 1.00 s |
| Matched clip labels, seed 155 | 5 | 6 | 10 | 0.63 / 0.44 s |
| Timed labels, seed 155 | 6 | 7 | 3 | 0.50 / 0.75 s |
| Matched clip labels, seed 255 | 5 | 6 | 26 | 0.63 / 0.38 s |
| Timed labels, seed 255 | 5 | 7 | 4 | 0.63 / 0.25 s |

The matched arms used the same clips, hand features, tree capacity, acting-hand proxy, seeds and calibration. Timing supervision includes before/after negatives and doubles the weight of the first three recognizable exposures. Each threshold was selected on separate participants with a maximum of 0.5 false replies per negative minute per source. The original v55 threshold was also retained as the practical reference. Public validation had just four timed phone waves and two lab waves. Timing reduced false replies in both matched seed comparisons. The frozen desk candidate, timed seed 255, produced three false replies on smartphone controls and one on lab controls. The 90th percentile delay on its hits was 0.95 s on phone and 0.85 s in the lab. The scores measure camera cues. Motor execution is outside this experiment. [Event and control results](/home/diwank/loopy-data/experiments/loopy-wave-timing-v56/public-final/results.json) · [Timing labels](../body-gym/experiments/social_mirroring/public_wave_intervals.csv)

On four known smartphone misses and five raised-hand controls, visually corrected crop centers and the original detector recovered zero additional clips. The corrected crops produced 9 and 16 landmark detections on two missed waves, and zero detections on the other two. One clip labeled raised hand shows repeated lateral palm movement and triggered with either crop. Its original label was kept in all reported results. [Crop probe](/home/diwank/loopy-data/experiments/loopy-wave-timing-v56/crop-results.json)

Per-channel contrast normalization inside the hand-marked crops produced the same four misses and the same single control reply. Two dim or tinted clips still produced zero landmarks inside the marked crops. This comparison tests corrected crop proposals through MediaPipe; it does not test a reader that operates directly on RGB motion. [Normalized crop replay](/home/diwank/loopy-data/experiments/loopy-wave-timing-v56/crop-normalized-results.json)

The camera-only capture client connected to the identified physical Reachy and received native WebRTC frames. Its preview showed an obscured view with the head at −45.5 mm and motor control disabled. Both preview connections closed with zero desk-take frames. A local replay using UTD video with an intentionally dropped block retained two missing exposure ticks on its 8 Hz clock. The desk comparison is pending a clear camera view.

## Attended desk replay on December 4

Reachy woke from −45.5 mm to −3.3 mm and held a fixed camera pose. The camera-only client recorded two 50-second takes locally. The first supplied 1,479 frames and was reserved for evaluation. The second supplied 1,453 frames and four visually annotated training gestures. The evaluation clock had 6 missing ticks out of 400, including a gap during the second broad wave. The training clock had 14 missing ticks. Some received frames showed block artifacts around the moving hand. After both takes, the operator requested a tuck. The head settled at −46.0 mm with motor control disabled and an empty move queue.

The adapted model used the second take and the original public training split. The public validation participants supplied its threshold. Its checkpoint and training-interval digest were frozen before the first take was visually annotated or scored. The first take contained three broad waves, including an opposite-hand wave, and one index-finger wave. It also contained a still palm, reaching and idle time. Frozen and rerun public models produced the same desk cues.

| Reader on the reserved take | Waves on time / 4 | Unmatched or duplicate cues | Median delay on hits |
|---|---:|---:|---:|
| v55 at original threshold | 0 | 0 | — |
| Timed reader trained on public clips | 3 | 2 | 1.125 s |
| Timed reader with four desk training gestures | 3 | 1 | 0.375 s |

Both timed models caught the same three broad waves. The public model produced two duplicate cues on those waves and missed the finger movement. The adapted model produced exactly four cues. Its finger cue landed at 21.125 s, one 8 Hz tick before the 21.250 s visually marked onset. The frozen scoring rule counted it as unmatched and the finger wave as missed. On the fitting take its four cues likewise preceded the labeled onsets by one or two ticks. On the reserved take neither timed model fired on the still palm or desk reach. All times refer to software cues. The robot held its pose for filming.

Adding the desk take kept public event recall at 12/17. It raised false replies on the 219 public controls from four to nine, with all five additional replies on the smartphone source. This is a single-operator, fixed-camera transfer test. The adapted reader is an offline checkpoint. [Desk cue traces](/home/diwank/loopy-data/experiments/loopy-wave-timing-v56/desk-1204/acceptance-scores.json) · [Public comparison](/home/diwank/loopy-data/experiments/loopy-wave-timing-v56/desk-1204/models/results.json)

On the smartphone controls the public timed model fired three times on raised hands. The adapted model fired five times on raised hands and three times on stop gestures. A fresh session pairing these movements with otherwise similar waves would target the observed false replies. [False replies by labeled action](/home/diwank/loopy-data/experiments/loopy-wave-timing-v56/desk-1204/smartphone-false-actions.json)

# Recorded Reachy performances in the behavior corpus

Use Anne-Charlotte's target recordings as motor demonstrations for explicit System 2 requests. A name such as `surprise` describes a performance. The author did not supply an aligned startle stimulus, a human wave, or Loopy speech. Keep those learning objectives in the existing paired corpus. [Source recordings](https://huggingface.co/datasets/Anne-Charlotte/new-emotions/tree/f4ff49c51da612b1680816725dc0a181a11a5693/data)

## Experiment

1. Pin and inventory every recording. Keep sleep and wake separate from awake behavior. Reserve sound-dependent and ambiguous routines for later review. Group related recordings before assigning splits.
2. Extract a representative beat from each selected performance. Retain head, torso, antenna and translation channels together. Scale and retime each beat at the new starting pose. Use four or fewer waypoints and check the actual writer, delayed torso, linkage and measured motion before labeling an example.
3. Render measured-pose camera histories at 4 fps in split-disjoint generated rooms. Use explicitly directed requests, paired quiet audio, and continue actions before and after the beat. Train on and evaluate with the same schema as the main conversation corpus. Check that the positive beat survives serialization and ordinary training sampling.
4. Record source hashes, split membership, motion amplitude, and rejection counts. Compare modal performance during subsequent model training on the original conversation suite and on this supplement. Treat successful ingestion as data evidence until a model trained with it demonstrates improvement.

## Matched SFT pilot

Freeze v60 E4B and encode eight observations per episode with the existing conversation sampler. Use 48 original training episodes, 16 original validation episodes, and 24 original test episodes. Include all 128 imported episodes across their assigned splits. Fit the existing nine-axis conversation head at the same initialization, update count, batch size and learning rate for each arm. Replace a quarter of each training batch with supplement rows in the intervention arm. Repeat both arms at two seeds. Select epochs by equal-weight mean validation loss across sources. Compare held-out loss, positive response recall, false responses on continue rows and waypoint target error. These probes measure the conversation head in isolation. The production worker also uses specialized heads.

Before inspecting the SFT scores, add a separate evaluation of the 12 trained performances. Use two new starting conditions per performance, held-out rooms and a third unseen instruction phrasing. The original recording is shared by design. This test measures transfer of a familiar motor performance into a new context. Hanging out and peekaboo in the primary test measure transfer to unfamiliar performances.

## Corpus and reuse

The pinned Apache-2.0 release contains 26 JSON recordings and 20 Ogg sound files. The importer checks each JSON against the pinned Git blob. Sixteen performances supplied eight variants each across 14 room bakes. Training has 96 episodes, validation has 16, and test has 16. Validation holds out the two calls for attention. Test holds out hanging out and peekaboo. The five sleep or wake routines, two additional dizziness takes and three sound-associated performances stay in the inventory. The source sounds supply no model inputs in this experiment.

Each four-second simulation contains a quiet lead-in, a fresh directive, one projected motor packet and continued execution. The camera captures the measured pose at 4 fps, the writer runs at 50 Hz, and the training sampler reads six timestamped images per observation. At 116 of 128 starts, at least one larger projection failed a range, duration or clearance check before a smaller one passed. Replaying every admitted demonstration through `ConversationGym` reproduced the images and measured poses across all 2,176 decision steps. With trajectory rewards the minimum step score was 1.0. Emotion recognition from a human or from Loopy's voice remains a separate objective.

```sh
hf download Anne-Charlotte/new-emotions --repo-type dataset --revision f4ff49c51da612b1680816725dc0a181a11a5693 --include 'data/*.json' --local-dir "$SOURCE"
python -m body_gym.recorded_emotions "$SOURCE/data" "$ROOM_BAKES" "$EMOTION_EPISODES" --jobs 8
python -m body_gym.train_conversation "$MAIN_EPISODES" "$LEGACY_EPISODES" "$CHECKPOINT" "$FRESH_WORK" "$OUTPUT" --extra-episodes "$EMOTION_EPISODES" --bakes "$ROOM_BAKES"
```

The generated root contains the original source hashes, per-projection decisions, simulation measurements and causal input episodes. The gym can replay it with `camera_fps=4` and `reward_mode="trajectory"`. For the matched pilot, run `experiments/compare_recorded_emotions.py` with the main episode root, the supplemental episode root, the v60 checkpoint and a fresh feature directory. Run `experiments/replay_recorded_emotion_heads.py` on that directory to check which held-out predictions the motor writer admits.

## SFT results

Each of the four fits began at the v60 conversation readout. Both 25% mixtures eliminated spurious responses on the 112 continue rows from the two unseen performances. The same fits reduced normalized waypoint error but lost admitted responses. On the original 24 held-out conversation episodes, the change in valid requested motion varied by seed.

| Head | Original requests with an admitted motion, of 88 | Unseen performance requests with an admitted motion, of 16 | Unrequested proposals on unseen continue rows, of 112 | Unseen loss |
| --- | ---: | ---: | ---: | ---: |
| Frozen v60 conversation head | 44 | 8 | 10 | 5.787 |
| Original corpus, seed 17 | 54 | 12 | 10 | 5.044 |
| 25% supplement, seed 17 | 45 | 0 | 0 | 0.879 |
| Original corpus, seed 41 | 47 | 10 | 10 | 5.249 |
| 25% supplement, seed 41 | 51 | 4 | 0 | 0.848 |

An admitted move passed a trajectory rehearsal from the observation's measured pose. It does not measure whether an observer recognized the intended emotion. The four fits are probes of the conversation readout. The v60 live policy routes through its style bank and specialized motor heads.

All 14 rejected positive proposals from the mixed heads on unseen performances failed the writer's pose or rate check. Refitting travel times with the same waypoint targets recovered five of eight rejects for seed 17 and three of six for seed 41. The mixed heads then admitted 5 and 7 of 16 requests. This identifies timing as one contributor. A candidate selector that learns which rehearsed performance to use can also preserve coordinated axis targets.

On 24 new contexts for the 12 trained performances, the mixed heads proposed a movement on 20 and 22 requests. The writer admitted 5 and 7 respectively, compared with 23 and 21 for their controls. Refitting durations raised mixed-head admission to 15 and 14. Unrequested proposals on 168 continue rows fell from 25 to 7 and from 26 to 10. Use the performances as a supervised motor repertoire and retain the writer check when testing selection or duration heads. Lower imitation loss alone did not establish a better physical controller.

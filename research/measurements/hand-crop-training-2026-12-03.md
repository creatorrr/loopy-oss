# Wave reader training on recorded and rendered people

The checkpoint selected on public validation participants is the hand-first reader trained on recorded footage, seed 255. Its operating threshold is 0.7571. It is ready for offline replay on the upcoming desk recording. The low wave recall leaves the current physical runtime in place. [Checkpoint](/home/diwank/loopy-data/experiments/loopy-hand-crop-v55/clean/checkpoints/hand-first-real-255.joblib) · [Selection receipt](/home/diwank/loopy-data/experiments/loopy-hand-crop-v55/clean/selected.json)

| Reader | Smartphone waves out of 25 | False replies out of 107 | UTD waves out of 16 | False replies out of 112 | Kimodo waves out of 6 |
|---|---:|---:|---:|---:|---:|
| Installed v53 wave reader | 0 | 0 | 5 | 31 | 0 |
| Hand-first, recorded, seed 155 | 1 | 0 | 3 | 0 | 0 |
| Hand-first, recorded, seed 255 | 4 | 1 | 6 | 0 | 0 |
| Hand-first, recorded plus Atlas, seed 155 | 5 | 1 | 7 | 0 | 0 |
| Hand-first, recorded plus Atlas, seed 255 | 4 | 0 | 7 | 0 | 0 |
| Hand-first, recorded plus Atlas and Kimodo, seed 155 | 6 | 1 | 8 | 0 | 4 |
| Hand-first, recorded plus Atlas and Kimodo, seed 255 | 2 | 0 | 5 | 0 | 4 |

Both Kimodo-trained hand readers held both rendered controls without a false reply. The two seeds showed the same improvement on rendered waves and different results on recorded waves. The selected recorded-footage reader mistook a raised hand for a wave once. Seven of the 25 smartphone waves never yielded two adjacent usable windows. Median first detections among its hits were 1.94 s into the smartphone clips and 2.25 s into the UTD clips. These are times from clip start. Gesture onset and physical reaction latency were not annotated. [All mixture, split and seed scores](/home/diwank/loopy-data/experiments/loopy-hand-crop-v55/clean/all-scores.json)

## Data and controls

The final manifest has 1,003 clips including paired views and the original eight pilot clips. There are 544 training, 129 validation and 322 test clips. The smartphone data includes full-body-view recordings of waving, holding up a hand, stopping, pointing right and beckoning across 26 participants. Eight people supplied the smartphone test split and four different UTD participants supplied its test split. The original KTH recordings, their Atlas composites and the Kimodo generation seeds each preserve their source partitions. Real desk recordings from Reachy's own camera remain the acceptance set. [Manifest](/home/diwank/loopy-data/experiments/loopy-hand-crop-v55/clean/manifest.json) · [Natural Hand Gestures v3, Rahat et al.](https://data.mendeley.com/datasets/n66hhk695h/3) · [UTD-MHAD, Chen et al.](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html)

The initial run used all 460 smartphone filenames. A SHA-256 audit found 435 distinct files and no identical file crossing participants or splits. One training recording appeared under both stop and wave. The final run excluded both copies of that recording and kept one copy of each other distinct recording. All comparisons in the table use that final manifest. The public test panel was scored during diagnosis before the hand-first correction and cleanup. These are repeat benchmarks. [Exclusions](/home/diwank/loopy-data/experiments/loopy-hand-crop-v55/clean/excluded.json)

## Training and verification

The GH200 generated 24 new seated Kimodo takes across eight seeds. Each seed yielded eight rendered clips including paired fixed and turning cameras and finger articulation on the matched hold. Six seeds supplied training, one validation and one test. The generator varied wave spacing, angular excursion and starting elbow angle. Every take uses the same mannequin and dining-room perch. The other generated source supplied 224 clips from the existing Atlas composite set.

We trained a causal convolutional classifier on 32 × 32 wrist crops and body-relative motion with weak clip-level supervision, 240 AdamW steps per fit. On the smartphone test its six fits recognized zero or one wave each. The hand-first correction runs a hand detector on full frames and uses wrist crops to recover small hands when body landmarks are available. A supervised tree ensemble scores up to 1.5 seconds of finger shape, orientation and wrist travel with a two-window confirmation. The first training pass identifies active windows in positive clips. All comparisons run at 8 Hz, with real-only, 25% Atlas, and 12.5% Atlas plus 12.5% Kimodo sampling using two seeds. The body controller stayed at v53. The installed reader was replayed at 4 Hz on corresponding landmark exposures. Face association, live motor arbitration and physical motion were outside this replay.

Threshold selection used real validation subjects and a false-reply budget of one per 50 controls within each source. Checkpoint selection used the mean of the two real-source validation recalls, with false replies breaking ties. There were only four UTD validation waves and 11 smartphone validation waves before duplicate removal, so the choice is sensitive to a few clips. The strongest test-scoring mixed seed is retained for the first real desk comparison. [Training plan](../body-gym/hand-crop-training-2026-12-03.md) · [Predictions](/home/diwank/loopy-data/experiments/loopy-hand-crop-v55/clean/hand-predictions.json)

Reloading the selected checkpoint reproduced its saved score. Replaying the original UTD validation video `a3_s7_t4_color.avi` through both detectors and the classifier reproduced its first cue at 2.0 s and peak 0.76749. The local replay utility accepts a video, a trusted hand-first checkpoint and an output JSON path. It scores the full recording at 8 Hz and stores a per-exposure trace. The run used MediaPipe 0.10.18 and scikit-learn 1.4.1.post1. [Replay utility](../body-gym/experiments/social_mirroring/replay_wave_video.py) · [Raw video replay](/home/diwank/loopy-data/experiments/loopy-hand-crop-v55/clean/raw-video-replay.json)

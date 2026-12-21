# Reproduce the interaction pilot

Run from the checkout in the Loopy development shell with Python 3.12, Torch, NumPy, SciPy, Reachy Mini 1.11.0 and the existing GStreamer environment. For the archived run use `~/loopy-data/experiments/loopy-ab-20261221`. The installed Mac worker and episode corpora are machine-local dependencies. This package does not load a robot client or change the installed worker.

## Verify the saved run locally

```bash
export PYTHONPATH="$PWD/src:$PWD/research/body-gym"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT="$HOME/loopy-data/experiments/loopy-ab-20261221"
(cd "$OUT/gpu" && sha256sum -c --quiet SHA256SUMS)
.venv/bin/python -m pytest -q research/body-gym/tests/test_interaction.py
.venv/bin/python -m body_gym.interaction.verify "$OUT"
```

The verifier loads all twelve learned audio and motion checkpoints, checks finite timing outputs, recomputes six motion errors, checks split membership, compares the selected weights byte for byte, regenerates the 43 accepted A+B paths and rechecks the recorded overlap decisions. It reports a failed qualification as data. It never enables live use. The original worker fixture is in `worker.jsonl`. The supplementary probe's first log, `probes-original.json`, recorded the next loop timestamp on no-proposal trials. The corrected `probes.json` uses the last actual observation for those trials. The worker actions and decisions are unchanged.

## Rebuild the datasets and fit

Start with a fresh output directory for a new run. The public motion sources are the v61 emotion archive and the seven sources from the [earlier study](../../../measurements/gemma-expression-2026-12-20.md). The pose preparation also uses `loopy-joy-movement-v29` and `body-gym-conversation-v1` under `~/loopy-data/experiments`. To replay without those sources, the prepared motion files are in the archived `gpu/stage_b`.

```bash
OUT="$(mktemp -d "$HOME/loopy-data/experiments/interaction-XXXXXX")"
.venv/bin/python -m body_gym.interaction.prepare_motion "$OUT" \
    "$HOME/loopy-data/experiments/expressive-motion-20261220-XUYjkN"
.venv/bin/python -m body_gym.interaction.attention "$OUT"
```

On a CUDA machine use a working directory with the Python files from this package plus `motion.json` and `motion.npz`. The training environment used Torch 2.7.0, NumPy 1.26.4, SciPy 1.11.4, webrtcvad-wheels 2.0.14.post1, curl, ffprobe and FFmpeg. The archived package inventory is in `gpu/packages.txt`. Copy only code and the derived pose data to the trainer. Leave Loopy audio, videos, transcripts and the Mac worker on the workstation.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir -p gpu/stage_a gpu/stage_b
python fetch.py
python prepare_audio.py
cp sources.json splits.json gpu/stage_a/
cp motion.json motion.npz gpu/stage_b/
python train_a.py gru gpu/stage_a
python train_a.py transformer gpu/stage_a
python train_b.py residual gpu/stage_b
python train_b.py flow gpu/stage_b
python vad_control.py > vad_control.json
```

The four fits are independent. The pilot used separate GPUs. Each command trains three seeds. Retrieval uses the training bank written by the residual fit. Keep the working directory's public audio and derived features for the WebRTC comparison. Copy the resultant `gpu` directory and `vad_control.json` into the fresh local output directory.

## Replay and score

The panel uses the OrbStack `mac` bridge, the Mac `~/loopy-body-gym/trial-v62-wave-visibility` checkpoint and the local numbered v13 playback, v45 listener and v49 style fixtures. Each scene uses a fresh timing history. The panel appends completed cases to its cache and skips those IDs when resumed. Use a fresh directory after changing worker weights or fixtures.

For the supplementary branch, save [Laughter.ogg by ezwa](https://commons.wikimedia.org/wiki/File:Laughter.ogg) to the new output directory. The original file's SHA-256 is `20177435ff9d7a64b778ab731a7d5b60375ae5274ad341a6ca28220468b260cd`. It is also in the local archive.

```bash
ffmpeg -v error -i "$OUT/Laughter.ogg" -ac 1 -ar 16000 "$OUT/laughter.wav"
for task in select_models panel evaluate explore probes sensitivity reel
do
    .venv/bin/python -m "body_gym.interaction.$task" "$OUT" || exit 1
done
```

The primary report is `paired.json`. The separate `followup` folder contains the exploratory quintic variants. The fixed-proposal sensitivity sweep is separate from the Gemma probes. The high-level panel never evaluates events after a deferred first proposal.

For native Mac timing and rendering, from the same working directory on OrbStack, use the Mac path to the output. Replace `dev` for other machine names. Run the timing benchmark independently of the render.

```bash
mac sh -c '
    sdk="$HOME/.local/share/loopy/simulator-venv/lib/python3.12/site-packages"
    gst="$sdk/gstreamer_python/lib"
    export PYTHONPATH="$PWD/src:$PWD/research/body-gym:$gst/python3.12/site-packages"
    export GI_TYPELIB_PATH="$gst/girepository-1.0" LOOPY_SDK_PACKAGES="$sdk"
    "$HOME/loopy-body-gym/env/bin/python" -m body_gym.interaction.benchmark "$HOME/OrbStack/dev$1" &&
    "$HOME/.local/share/loopy/simulator-venv/bin/python" research/body-gym/body_gym/interaction/render.py "$HOME/OrbStack/dev$1"
' sh "$OUT"
ffmpeg -v error -i "$OUT/preview.mp4" -i "$OUT/review.wav" -c:v libx264 \
    -crf 17 -pix_fmt yuv420p -c:a aac -b:a 128k -shortest -movflags +faststart "$OUT/review.mp4"
.venv/bin/python -m body_gym.interaction.review "$OUT"
.venv/bin/python -m body_gym.interaction.verify "$OUT"
```

Open the generated `review.html` locally. Its ratings stay in the tab until exported. The separate `review-key.json` maps each scene's X and Y to the trial arms. All media and model weights stay outside the repository.

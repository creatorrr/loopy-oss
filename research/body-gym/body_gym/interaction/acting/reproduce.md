# Reproducing Stage C

## Public replay

Use the [cookbook](../../../../../notebooks/README.md) environment with Torch. Download `stage-c-replay.tar.zst` from [the research collection](https://huggingface.co/diwank/loopy-controller-research). In the checkout root, set ARCHIVE to the downloaded file and run the following to check speech data, selection, synthetic panels and saved Mac predictions.

```sh
run=$(mktemp -d)
tar --zstd -xf "$ARCHIVE" -C "$run"
tar --zstd -xf notebooks/data/long-panels.tar.zst -C "$run"
PYTHONPATH=src:research/body-gym python -m body_gym.interaction.acting.verify \
  "$run/loopy-stage-c-20261221" "$run/loopy-sequence-20261221" --native
```

The replay packages model features and saved decisions. The instructions below describe the original full training workstation, including local audio generation and optional camera experiments. Lesson 07 runs a compact refit without those dependencies.

Use the Loopy development shell from the checkout root. The saved run depends on the [sequence study](../sequence/reproduce.md), the configured Mac's v62 checkpoint, earlier local speech bakes and the pinned Reachy Mini submodule. No robot connection or live conversation is needed. The release files are also available separately in the Mac experiment folder.

## Check the saved result

```bash
git submodule update --init --recursive
BASE="$HOME/loopy-data/experiments"
L="$BASE/loopy-sequence-20261221"
B="$L/synthetic/loopy-sequence-20261221"
C="$BASE/loopy-stage-c-20261221"
M=/Users/diwank/loopy-data/experiments/loopy-stage-c-20261221
export PYTHONPATH="$L/deps:$PWD/src:$PWD/research/body-gym"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export LOOPY_GYM_BAKES="$BASE/body-gym-v1/bakes"
export LOOPY_CONVERSATION_ROOT="$BASE/body-gym-conversation-v1/dataset"
export LOOPY_SPEECH_RUN="$L/aligned"
run_acting() {
  local module="$1"
  shift
  .venv/bin/python -u -m "body_gym.interaction.acting.$module" "$C" "$@"
}
(cd "$C" && sha256sum --quiet -c archive.sha256)
run_acting verify "$L" --native --release "/mnt/mac$M"
.venv/bin/python -m pytest -q research/body-gym/tests tests/test_body_policy.py tests/test_speech_motion.py tests/test_mirror_policy.py
```

[verify.py](verify.py) regenerates the training inventories, checks model selection, compares a saved batch of predictions, checks exclusions and scores the replays again. It also compares all 96 final-word trajectories with independent runs. The fixed-timing comparison checks the film tracks on all 13 known examples. The recorded release check lives in `verification.json`. The source snapshot under `bundle` captures the files at packaging time. Later changes to the shared working tree can alter timings.

## Train in a fresh folder

Set `C` to a new directory for reconstruction. Use the original folder only for reading archived inputs. The following steps describe the two environments. The helper above takes `C` from the current shell.

1. Use [fresh.py](fresh.py) with the Kokoro environment from the earlier study, using CPU Torch and espeak-ng. Build `audition`, `encore`, `answer`, `forks`, `finals` and `curtain` with `run_acting fresh PANEL`. Keep the catalog and WAVs from each panel together. An exact audio replay uses the existing catalog and waveforms. Copy only those files to `$C/synthetic/$(basename "$C")/PANEL` for the worker bridge. [stimuli.py](stimuli.py) checks each generated text, voice and waveform hash. No camera recordings or live audio enter this path.
2. Collect the earlier synthetic prefixes with `run_acting stimuli "$B"`. Use `run_acting stimuli "$B" --requested audition --name fresh` and the same command with `encore` for both panel and name. Collect new-clause words with `run_acting clauses` and `run_acting contrast`. The later tests were written after these fits. [round2.md](round2.md) gives the order. Do not use those tests for selection.
3. The GPU jobs used the existing `$HOME/loopy-expressive` environment on the allocated host. It has a local `gemma` directory, the installed `speech-motor/adapter` and the pinned helper modules from [the sequence run](../sequence/reproduce.md). Place the acting source files under `$G/src` on that host. The training corpus is under `$HOME/loopy-sequence/variety/corpus`. The remaining inputs for caching are synthetic word lists only. Use a separate output directory `G` in a new experiment.

```bash
cd "$HOME/loopy-expressive"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$G/src:$HOME/loopy-sequence/variety"
.venv/bin/python "$G/src/extract.py" "$G" --batch 64
for arm in stateless frozen
do
  .venv/bin/python "$G/src/learn.py" "$G" --arm "$arm" --epochs 12 --batch 96
done
for seed in 731 937 1061
do
  .venv/bin/python "$G/src/learn.py" "$G" --arm lora --seed "$seed" --epochs 4 --batch 48
done
.venv/bin/python "$G/src/score.py" "$G" --arms stateless frozen lora
for table in prefixes fresh encore
do
  .venv/bin/python "$G/src/score.py" "$G" --table "$table" --arms lora
done
.venv/bin/python "$G/src/cache.py" "$G" prefixes fresh encore responses contrast
```

The original run split the LoRA seeds across three H100s with a fourth for the frozen fits. The commands above are serial equivalents. The input files for the final cache step are `prefixes.json`, `fresh.json`, `encore.json`, `responses.json` and `contrast.json`. Copy the selected models, evaluations, `gemma.npz`, `extract.json`, `selected.json` and `*-x.npz` caches back to the new workstation experiment. Fit the hybrid and the tracker locally.

```bash
run_acting mix "$L"
run_acting handoff "$L"
run_acting reply "$L"
run_acting reply "$L" --contrast
run_acting ending --align
run_acting fit_social --anchors --folder-name anchored
run_acting amplitude --blend
run_acting social_replay --folder-name calibrated --tag audit --split audit --n 3200
run_acting social_replay --folder-name calibrated --tag stress --split stress --n 900
```

[landmarks.py](landmarks.py) replays the five existing eye-angle traces locally. They are optional for training and lack ground truth. The archived camera movie uses `run_acting mirror_movie --output camera --audit`. The local v62 speech checkpoint and mirror package each have an independent activation setting.

## Replay and score

The original `playful` and `actor` comparisons used saved v62 worker replies and [the actor lookup](replay.py) on the same audible words. The main arms are `handoff` (binary decision), `reply` (new clause), `evidence` (ambiguous-prefix training), `aligned` (word-relative energy check) and `finished` (final controller). [report.py](report.py) lists the panels available for each arm. The use of a panel for diagnosis is recorded in [the results](README.md).

For an offline controller replay, point `C` at a working copy with the original `aligned` results and fixture directories. For fresh speech inference use the Mac v62 worker. These examples deliberately write into the working copy.

```bash
run_acting worker_play "$B" --local --director "$M/director.npz" --requested finals --tag verified --finish
run_acting worker_play "$B" --local --director "$M/director.npz" --requested curtain --tag finished --finish
run_acting finish "$B" --all
run_acting combined --arm finished
run_acting report
run_acting native "$B" "$M/director.npz" --folder release --include-endings --finish
```

`--finish` enables the same final handoff as the application. Without it the experiment worker reproduces earlier timing. The frozen replay requires unchanged call times and no change to earlier trajectories. For the forward panel it writes `replayed`, preserving the fresh `finished` run. `native` uses the 13 film keys and 96 ending cases, with `speech/key.json` and `evidence-owner` from the earlier comparisons. Real elapsed worker times vary between runs.

For the player, put the four finished films next to the NPZ files with the names in [verify.FILES](verify.py) and run `run_acting review`. The template uses only relative URLs. Browser tests checked chapter selection, duration, playback, replay and overflow at 320, 360, 390 and 1280 pixels.

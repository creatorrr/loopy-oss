# Reproduce the sequence study

Everything here is offline. There is no SDK connection to a robot. The Linux process owns the virtual writer. The Mac child process reads observations from stdin. The CUDA jobs consume public data. Keep the existing live checkpoint separate.

## Verify the archived run

Use the Loopy development shell from the checkout root. The tests use NumPy, SciPy, Torch, webrtcvad-wheels, MuJoCo, the pinned Reachy Mini submodule and the gym dependencies. The full suite uses the original bakes and speech fixtures. Local paths in the report resolve on the workstation.

```bash
git submodule update --init --recursive
BASE="$HOME/loopy-data/experiments"
A="$BASE/loopy-ab-20261221"
L="$BASE/loopy-sequence-20261221"
F="$L/pin/loopy-sequence-20261221"
B="$L/synthetic/loopy-sequence-20261221"
D=research/body-gym/body_gym/interaction/sequence
export PYTHONPATH="$L/deps:$L/pin/src:$PWD/research/body-gym"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LOOPY_GYM_BAKES="$BASE/body-gym-v1/bakes"
export LOOPY_CONVERSATION_ROOT="$BASE/body-gym-conversation-v1/dataset"
export LOOPY_SPEECH_RUN="$L/aligned"
(cd "$L/pin" && sha256sum --quiet -c source.sha256 assets.sha256)
(cd "$L/gpu" && sha256sum --quiet -c SHA256SUMS HINTSUMS HOLDSUMS PATIENCESUMS)
.venv/bin/python -m pytest -q research/body-gym/tests tests/test_body_policy.py
seqrun() {
    local module="$1"
    shift
    .venv/bin/python -m "body_gym.interaction.sequence.$module" "$@"
}
seqrun verify "$L" --initial-mac
```

The writer is frozen under `$L/pin/src`. The working tree had changes relative to the commit in `$L/pin/HEAD`. The hashes identify the actual inputs. The experiment code is separate under `$L/bundle`. The folder named `$F` has the decisive comparisons. Earlier runs one directory above `pin` were for development. The selected archives contain logged decisions, absolute and relative clocks, 50 Hz controls, poses, public media manifests, model checkpoints and local-only rendered comparisons. They do not contain a complete copy of all original training corpora.

## Refit the public audio models

Start from [the first pilot](../reproduce.md). The working directory on CUDA needs its `audio`, `features` and `splits.json` with the original paths intact. Put `acoustic.py`, `prepare_audio.py` and the files here in the same directory, using the sequence version of `vad_control.py`. For the experiments using AMI add [the manual annotations](https://groups.inf.ed.ac.uk/ami/download/) at the version specified in [ami_laughter.py](ami_laughter.py). The optional laughter probes are independent of all results below. The extra dependencies include PyArrow and Transformers with Mimi support. Supply a local `mimi` directory from [the pinned revision](https://huggingface.co/kyutai/mimi/tree/89091b3e466eb6a9d11e537bf26b144f194978f7). Use a new output directory for a new fit. The following is a serial equivalent of the multi-GPU jobs.

```bash
set -eu
G="$PWD/results"
E="$G/expanded"
mkdir -p "$G/codec" "$G/forecast" "$E"
python make_audio.py "$G/audio.json"
python make_audio.py "$G/ami.json" --transfer
python vad_control.py "$G"
for kind in activity spectrum joint attention
do
    python fit_forecast.py "$kind" "$G/forecast"
done
for split in dev test transfer
do
    python score_forecast.py "$G" "$split"
done
python codec.py "$G/codec" --check
python codec.py "$G/codec" --jobs 1
for kind in local context combined
do
    python fit_codec.py "$kind" "$G/codec"
done
for split in dev test transfer
do
    python fit_codec.py score "$G/codec" --split "$split"
done

python emilia.py data $(seq 610 25 985) --download --out "$E/sources.json"
for setname in aux external
do
    python augment.py "$E" "$setname"
    python augment.py "$E" "$setname" --encode
done
for kind in small-mix small-adapt mimi-mix mimi-adapt
do
    python expanded.py "$kind" "$E"
done
for split in dev test transfer external
do
    python expanded.py small "$E" --split "$split"
    python expanded.py mimi "$E" --split "$split"
done
for kind in teacher soft35 soft65 score
do
    python soft_targets.py "$kind" "$E"
done
for kind in lag1 lag2 lag1-soft lag2-soft score
do
    python lagged.py "$kind" "$E"
done
for kind in frame frame-hint local local-hint score
do
    python hints.py "$kind" "$E"
done
python pauses.py "$E"
python hold.py "$E"
python patience.py "$E"
```

Audit `sources.json` against the archived filenames and SHA-256 values before using new downloads. The three training seeds are 731, 937 and 1061. Always select on dev before scoring the other splits. Float32 precision, batch size and feature alignment matter around the pause thresholds. The margin model checks that the counts from the earlier quartile policy match before writing its evaluation.

## Prepare local assets

The [speech gate](gate.py) can be regenerated from the archived `activation.npz`, `v5.npz`, the original v13 prefix annotations and the training and validation sources in [curriculum.py](curriculum.py). [encode.py](encode.py) rebuilds the two caches using the Mac Python environment below, with the arguments `L CHECKPOINT BASE` and then the same with `--extra`. The original `BASE` references the local experiment tree. `library.py` uses the source catalog from [the earlier Gemma study](../../../../measurements/gemma-expression-2026-12-20.md). The numerical tracks are already in `library.npz`.

For a new run, use a unique basename for both `L` and `F`. Make `$F/gpu`, `$F/library.npz`, `$F/library.json` and `$F/stimuli` point to the corresponding files in `$L`. The archived speaker and listener cases are read by [scenes.py](scenes.py). Synthetic stimuli require Kokoro-82M, its voices and espeak-ng. The saved catalogs include hashes and output word times. Use them for exact comparisons.

```bash
seqrun library "$L"
seqrun commit "$L"
seqrun mixed_readout "$L"
seqrun gate "$L"
seqrun challenge "$L"
for module in holdout clauses prefix brief conversation
do
    seqrun "$module" "$F"
done
```

On the Mac, in the checkout, use a new experiment folder with the same basename. Set `L` to its full path in the OrbStack Linux mount. The following creates two isolated trees. They link unchanged components of v62 and copy the new readout into a distinct directory. The default tree omits the learned phrase gate. The comparison tree retains it.

```bash
sdk="$HOME/.local/share/loopy/simulator-venv/lib/python3.12/site-packages"
gst="$sdk/gstreamer_python/lib"
export PYTHONPATH="$PWD/src:$PWD/research/body-gym:$gst/python3.12/site-packages"
export GI_TYPELIB_PATH="$gst/girepository-1.0" HF_HUB_OFFLINE=1 LOOPY_SDK_PACKAGES="$sdk"
CKPT="$HOME/.local/share/loopy/models/v62/checkpoint"
PY="$HOME/loopy-body-gym/env/bin/python"
"$PY" -m body_gym.interaction.sequence.overlay "$L" "$CKPT" --paired
"$PY" -m body_gym.interaction.sequence.overlay "$L" "$CKPT" --paired-pause
```

## Replay and score

On Linux, `mac` must run the Mac command from the same checkout. Use one worker at a time on the study machine. The launcher resumes at scene boundaries. For different weights or new scenes choose a new output directory. A fresh replay will have different wall-clock costs.

```bash
panels="turns chain clauses review fresh heldout duet stress validation test prospective"
seqrun rollout "$F" --arms v62 --panels $panels prefix
seqrun rollout "$F" --arms inflection --mix --panels $panels prefix
seqrun rollout "$F" --arms webrtc --mix --panels $panels
seqrun score "$F" v62 inflection webrtc paired phrasing deliberate --panels $panels prefix --name initial
```

The archive uses `--initial-mac` for the primary v62, inflection and WebRTC runs. The already active Play process retained the Mac GPU during the follow-up. The following optional Mac reruns require that GPU to be free. Results on the split CUDA worker are reported separately.

```bash
seqrun rollout "$F" --arms inflection-pause --mix --panels turns fresh validation heldout clauses
seqrun rollout "$F" --arms deliberate --mix --panels prefix clauses turns fresh heldout test prospective
seqrun rollout "$F" --arms resolved --mix --panels $panels prefix
seqrun score "$F" v62 inflection webrtc inflection-pause paired phrasing deliberate resolved --panels $panels prefix --name scores
seqrun assessment "$F" --score scores --controls webrtc inflection-pause deliberate --out assessment
seqrun assessment "$F" --score scores --candidate resolved --controls inflection deliberate --panels test prospective fresh heldout clauses prefix --out followup
seqrun articulation "$F" scores v62 inflection deliberate resolved --panels test prospective fresh heldout clauses prefix --out articulation
```

For the archived interruption comparison use `arm=inflection` and `folder=moving-chosen`. The optional Mac rerun uses `arm=resolved` and `folder=moving-resolved`. Match on successful moving examples. Never count an idle baseline as a stop.

```bash
seqrun moving "$F" "$folder" v62 "$arm" --select
seqrun rollout "$F" --arms v62 --panels "$folder"
seqrun rollout "$F" --arms "$arm" --mix --panels "$folder"
seqrun moving "$F" "$folder" v62 "$arm"
seqrun dynamics "$F" --stops "$folder" --arms v62 "$arm"
mkdir -p "$F/projected"
seqrun motion_check "$F/projected" "$A" --conversation --projected
seqrun jitter "$F/projected" "$A"
seqrun dynamics "$F" --prior "$A"
```

For the CPU microbenchmarks, work in the same Mac shell as the overlay step. The study root in these commands is the Linux folder on the mounted filesystem. The extra wheels live under the Mac home. Run with a fresh output tag. The archive uses `concurrent` when another replay ran and `isolated` when the benchmark was the only study job on the Mac. Other applications on the laptop could run in both conditions.

```bash
L="$HOME/OrbStack/dev/home/diwank/loopy-data/experiments/loopy-sequence-20261221"
export PYTHONPATH="$HOME/loopy-data/experiments/${L##*/}/deps:$L/pin/src:$PWD/research/body-gym:$gst/python3.12/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cpu_study() {
    local module="$1"
    shift
    "$HOME/loopy-body-gym/env/bin/python" -m "body_gym.interaction.sequence.$module" "$L" "$@"
}
cpu_study latency --stop --phrasing --inflection --threads 1
cpu_study latency --stop --phrasing --inflection --threads 1 --recovery
cpu_study latency --stop --phrasing --inflection --threads 4 --recovery --codec
cpu_study pipeline --tag isolated
cpu_study boxes --tag isolated
cpu_study boxes --tag isolated --recovery
```

The benchmarks need the first pilot inputs on disk. These are CPU component timings, with no bound on live response time.

## Independent synthetic replay

These additional runs use the [split worker](forward.py) and [its own controls](device-plan.md). On the GPU machine the client expects `~/loopy-expressive/{gemma,adapter,speech-motor/adapter,.venv}` from the first study, plus the same `forward.py` at `~/loopy-sequence/forward.py`. Use the matching frozen adapters, an already verified SSH connection from the Mac and the experiment account in `STUDY_HOST`. Only preprocessed synthetic tensors for the listed panels belong here. The remote service stops on EOF. No recording, transcript or image from a session with a person is required.

Use a new `$B` with the same basename as `$F`. Link the three unchanged resources `gpu`, `library.npz` and `library.json` as for the original study. Copy only each catalog and its matching synthetic WAVs from the folders named below, without any earlier outputs. The authoring steps need the four additional Kokoro voices specified in [extras.py](extras.py).

```bash
mkdir -p "$B"
for item in gpu library.npz library.json
do
    ln -s "$L/$item" "$B/$item"
done
for group in stimuli heldout clauses prefix brief story
do
    mkdir -p "$B/$group"
    cp "$F/$group/catalog.json" "$F/$group/"*.wav "$B/$group/"
done
seqrun extras "$B"
seqrun reflection "$B"
synthetic_replay() {
    local arm="$1"
    shift
    if [ "$arm" = v62 ]
    then
        seqrun rollout "$B" --synthetic-host "$STUDY_HOST" --arms v62 --panels "$@"
    else
        seqrun rollout "$B" --synthetic-host "$STUDY_HOST" --arms "$arm" --mix --panels "$@"
    fi
}
story="story-120 story-200 story-360 story-quarter"
synthetic_replay deliberate prefix
for arm in v62 resolved settle phrase
do
    synthetic_replay "$arm" prefix clauses brief $story
done
seqrun devices "$F" "$B" prefix deliberate v62
for arm in late closed
do
    synthetic_replay "$arm" prefix brief brief-stops
done
seqrun brief "$B" --audit
seqrun brief "$B" --audit --closed
synthetic_replay word brief prefix brief-200 brief-360 word-stops
seqrun brief "$B" --words
for arm in phrase reflection
do
    synthetic_replay "$arm" story-stops
    seqrun interruption "$B" "$arm"
done
for arm in hold-fixed hold-trained hold-adaptive hold-long hold-short
do
    synthetic_replay "$arm" pauses
done
seqrun release_score "$B"
synthetic_replay tempo $story prefix clauses brief brief-200 brief-360 word-stops extras story-stops
seqrun brief "$B" --words tempo
seqrun interruption "$B" tempo
for arm in v62 resolved word phrase
do
    synthetic_replay "$arm" extras
done
for arm in v62 resolved
do
    synthetic_replay "$arm" brief-200 brief-360
done
synthetic_replay repair extras clauses $story story-stops
seqrun interruption "$B" repair
synthetic_replay boundary $story clauses prefix extras
seqrun extras "$B" --score v62 resolved phrase word tempo repair boundary
seqrun conversation "$B" --report
seqrun score "$B" v62 deliberate resolved settle phrase late closed word tempo repair boundary --panels prefix brief clauses extras brief-200 brief-360 --name scores
seqrun articulation "$B" scores v62 resolved settle phrase late closed word tempo --panels prefix brief --out scores-motion
seqrun articulation "$B" scores v62 resolved settle phrase tempo repair boundary --panels clauses --out scores-clauses
seqrun articulation "$B" scores v62 resolved phrase word tempo repair boundary --panels extras --out scores-extras
seqrun articulation "$B" scores v62 resolved word tempo --panels brief-200 brief-360 --out scores-delay
```


## Refit and compare the style choices

The [released classifier](https://huggingface.co/HuggingFaceM4/reachy-gestures/tree/2fc53edfd5a7be4fa2c11d13d1a79ac3e20a6109) uses ONNX Runtime and Tokenizers. Download the four files in `variety.CHECKS` to `$L/variety/model` and `labels.json` plus the five JSONL splits under [splits/merged](https://huggingface.co/datasets/HuggingFaceM4/reachy-gestures-data/tree/268f053e1f321688459b3c492561729665b909a0/splits/merged) to `$L/variety/corpus`. The corpus has mixed source terms. Keep training artifacts local. The archived checksums cover both README files too.

```bash
export V="$L/variety"
seqrun variety "$V"
seqrun style_audit "$L"
.venv/bin/python - <<'PY'
import json, os
from pathlib import Path
from body_gym.interaction.sequence import library
v = Path(os.environ["V"])
labels = json.loads((v / "model/gesture_labels.json").read_bytes())["say"]
library.prepare(v, names_by_source={library.POLLEN: [k for k in labels if k != "none"]})
PY
seqrun palette "$B"
seqrun palette "$B" --transfer
```

On Lambda copy the public corpus to `~/loopy-sequence/variety/corpus`. In its parent put `shared.py`, `fit_style.py`, `fit_focus.py`, `check_focus.py`, `adapters.py` and `research/body-gym/body_gym/speech_stance.py`. Run the following in `~/loopy-expressive`. Model loading is local. The large frozen input matrices can stay on the training machine. Their digests are saved in `features.sha256`.

```bash
V=../loopy-sequence/variety
p=.venv/bin/python
"$p" "$V/adapters.py" . > "$V/cloud-adapters.json"
for kind in base body speech
do
    "$p" "$V/shared.py" "$V" "$kind"
    "$p" "$V/fit_style.py" "$V" "$kind"
    "$p" "$V/shared.py" "$V" "$kind" --check
done
"$p" "$V/fit_focus.py" "$V"
"$p" "$V/check_focus.py" "$V"
(cd "$V" && sha256sum base/frozen.npz body/frozen.npz speech/frozen.npz > features.sha256)
```

Copy the reports and the `prob.npz` and `style.npz` files in each subdirectory back into `$L/variety`. On Linux run `seqrun score_style "$L/variety"`. On the Mac use the same checkout and checkpoint as the `paired` step. Run the `adapters` module on `"$CKPT"` and compare the JSON to `cloud-adapters.json`. Repeat the overlay command with `--shared` and `--focus`. Both build separate directories. To reproduce the component cost comparison use `cpu_study style_latency --tag isolated`. The archived `paired` tag uses the same method with replay clients present.

## Compare the frozen candidates

Run the following on Linux with the earlier shell functions. Finish `tempo` and its reference panels first. The 60 and 24 generated clips are the speaking parts of the original Gemini regression and preference sets. [generated.py](generated.py) checks both the clip files and transcript clocks before use. The original listening examples never go through the remote backend.

```bash
synthetic_replay revise clauses extras revision-stops $story story-stops
seqrun interruption "$B" revise
seqrun interpretations "$B" revise --stops
synthetic_replay tempo palette registers
for arm in shared style context context40 focus focus-public
do
    synthetic_replay "$arm" palette style-stops
done
synthetic_replay context40 registers
synthetic_replay focus-public registers
for arm in shared style focus focus-public
do
    seqrun interpretations "$B" "$arm" --stops
done
seqrun interpretations "$B" context context40 --stops
for arm in expressive pickup
do
    synthetic_replay "$arm" palette style-stops registers extras revision-stops prefix brief clauses $story story-stops
    seqrun interruption "$B" "$arm"
    seqrun interpretations "$B" "$arm" --stops --panel palette
    seqrun interpretations "$B" "$arm" --stops --panel extras
done
seqrun conversation "$B" --report
seqrun extras "$B" --score v62 resolved phrase word tempo repair boundary revise expressive pickup
seqrun score "$B" v62 deliberate resolved settle phrase late closed word tempo repair boundary revise expressive pickup --panels prefix brief clauses extras brief-200 brief-360 --name scores
seqrun articulation "$B" scores v62 resolved settle phrase late closed word tempo expressive pickup --panels prefix brief --out scores-motion
seqrun articulation "$B" scores v62 resolved settle phrase tempo repair boundary revise expressive pickup --panels clauses --out scores-clauses
seqrun articulation "$B" scores v62 resolved phrase word tempo repair boundary revise expressive pickup --panels extras --out scores-extras
seqrun interpretations "$B" tempo shared style context context40 focus focus-public expressive pickup --panel palette
seqrun interpretations "$B" tempo context40 focus-public expressive pickup --panel registers
seqrun delivery "$B" palette tempo focus focus-public expressive pickup
seqrun delivery "$B" registers tempo context40 focus-public expressive pickup
arms="v62 inflection resolved tempo style shared context context40 expressive pickup"
for arm in $arms
do
    synthetic_replay "$arm" generated-prospective generated-test
done
seqrun score "$B" $arms --panels generated-test generated-prospective --name generated
for panel in generated-test generated-prospective
do
    seqrun devices "$F" "$B" "$panel" v62 inflection
    seqrun interpretations "$B" tempo style shared context context40 expressive pickup --panel "$panel"
    seqrun delivery "$B" "$panel" v62 inflection resolved tempo expressive pickup
done
```

## Render a pair

[reel.py](reel.py) takes a folder, two arms and an ordered list of `panel/id` names. [The renderer](../render.py) advances the physics simulation twice per frame. Run it under the Mac simulator environment with the mounted comparison folder as the argument. Back on Linux run [showcase.py](showcase.py) on the folder with `--arms v62 expressive --labels v62 Expressive`. The viewer rebuilds the plotted traces from the rendered controls, verifies their correspondence to the logs and embeds the labelled MP4s. It runs without a server.

```bash
seqrun reel "$B" story-final v62 expressive --fixed --include story-120/orderly story-120/overlap
seqrun reel "$B" highlights v62 expressive --fixed --include extras/change-03-1 extras/change-02-0 extras/change-01-0 extras/finish-03-1 generated-test/own-28-0-adopt-delight generated-prospective/own-02-0-report-curiosity generated-prospective/own-02-0-report-yes extras/change-00-0
# Render both folders on the Mac before the following steps.
for name in story-final highlights
do
    .venv/bin/python "$D/showcase.py" "$B/$name" --arms v62 expressive --labels v62 Expressive
done
seqrun viewer "$F" "$L/quick.html" showcase --synthetic story-final highlights
```

## Vivid and Playful

Use the sequence bundle's commands above with the pinned source for Vivid. Preserve the raw v62 proposal records. Use a new working copy of the output folder to avoid writing over the hash manifest.

```bash
synthetic_replay vivid extras revision-stops brief palette registers style-stops story-120 story-200 story-360 story-quarter story-stops generated-prospective generated-test clauses
seqrun interpretations "$B" vivid --stops --panel extras
seqrun interpretations "$B" vivid --stops --panel palette
seqrun interruption "$B" vivid
seqrun vivid_report "$B"
```

For the actual Playful replay use the later application files captured under `$L/bundle/src`. The earlier pin predates the Playful setting. The working tree can also run the experiment, but subsequent changes may affect the results.

```bash
export PYTHONPATH="$L/bundle/src:$PWD/research/body-gym:$L/deps"
seqrun play_replay "$B" --prefix final --panels generated-test generated-prospective extras prefix brief clauses story-120 story-200 story-360 story-quarter
seqrun play_transfer "$B"
seqrun play_report "$B"
seqrun reel "$B" playful vivid final-brisk --fixed --include extras/change-02-0 generated-test/own-28-0-adopt-delight generated-prospective/own-02-0-report-curiosity generated-prospective/own-02-0-report-yes
seqrun reel "$B" play-session final-original final-brisk --fixed --include story-120/orderly story-120/overlap
# Render those folders with the Mac renderer and mux the matching review.wav as above.
.venv/bin/python "$D/showcase.py" "$B/playful" --arms vivid final-brisk --labels Vivid Playful
.venv/bin/python "$D/showcase.py" "$B/play-session" --arms final-original final-brisk --labels Original Playful
```

Use the Mac simulator environment for `python -m body_gym.interaction.sequence.play_timing "$L" --tag final`. The workstation archive is sealed. To check it, run `sha256sum --quiet -c evidence.sha256` from `$L` and `seqrun verify "$L"` from the checkout with the saved study environment. The next training run has a [separate root and reproduction guide](../acting/README.md).

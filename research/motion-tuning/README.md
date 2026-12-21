# State-conditioned motion planner tuning

Current source imports `loopy` from `src/loopy` and packages that layout for
future runs. Completed experiments used the frozen source archives named in
their reports; use those archives to reproduce their recorded source hashes.
The [recovery guide](RECOVERY.md) locates the preserved environment and builds.

V2 implementation for review: [synthetic augmentation, gesture fidelity and blinded qualitative selection](AUGMENTATION.md). The v1 run and published results below remain historical.

Offline training kit for `binhpham/reachy-mini-motion-planner-4b`, tested on
one host with **8 x A100 40 GB**. Worktree: `reachy-worktree`, branch
`worktree/new`. The [plan](plan.md) records scope. This is a new experiment;
the earlier [candidate selection results](../motion-candidate-selection/results.md)
remain unchanged. Nothing here connects to or controls a robot.

The [Lambda run report](runs/20261116-lambda.md) records the completed full-model
SFT/GRPO pilot. Held-out useful-and-safe success was **5% base, 35% SFT, 52.5%
SFT+GRPO**, with reduced gesture success after RL. The state permutation test
did not establish a benefit from supplying the correct starting pose.

Public release: [merged model](https://huggingface.co/diwank/reachy-mini-motion-planner-4b-safety-grpo-20261116),
[LoRA adapters](https://huggingface.co/diwank/reachy-mini-motion-planner-4b-safety-lora-20261116),
[synthetic dataset](https://huggingface.co/datasets/diwank/reachy-mini-motion-safety-20261116).
The merged BF16 model was tested separately and scored 50.625% useful-and-safe.

## Training contract

The planner receives the desired gesture and all nine components of a **settled
starting pose**. The existing DSL remains relative: its generated clip is
converted to `MoveTake` offsets and anchored to that pose. The prompt describes
that convention explicitly. This does not add velocity, interruption handling,
servo history or closed-loop control.

Only planner LoRA weights train. The flow generator, IK and local controller
remain frozen. We load the planner's text decoder with an explicit checkpoint
key mapping; a test verifies identical logits to the multimodal wrapper. No
vision/MTP weights train. Adapters use this text-decoder layout; evaluate them
through this kit or use `motion_tuning.export` to obtain a standalone merged
text model. They are not drop-in adapters for the original multimodal wrapper.

1. Generate 320 training tasks, 80 dev tasks and 80 final-test tasks across ten
   gesture families. Each split has separate instruction wording, random poses
   and generator seeds. Every task has a checked kinematic witness meeting the
   original gesture predicate and modeled limits. This removes geometrically
   impossible demands without weakening the predicate. A witness is an
   existence check, not evidence that the flow generator will reproduce it.
2. Search bounded seed recipes (optionally adding the original pilot's candidate
   pool) for SFT targets. Accept a target only when both generator draws pass
   useful-and-safe checks **before** correction. Log accepted family counts;
   the default trainer refuses fewer than 32 examples. The SFT set may omit
   families for which no candidate passes; report that coverage before a run.
3. Run a short supervised LoRA warm-up to teach the input contract.
4. Run GRPO with new per-step generator seeds. Every completion in a group uses
   the same two seeds, including groups split across ranks. Reward is computed
   through the actual frozen generator, `MoveTake` and `Motion.step` at 50 Hz.
5. Compare base, SFT and RL policies on dev, choosing checkpoints there. Use
   the final-test split only for the frozen comparison. Base and trained arms
   receive the same state-conditioned prompt. This isolates the weight change;
   it is not the legacy-prompt baseline from the previous pilot.

This first experiment tests new poses and wording **within known gesture
families**. It does not test arbitrary emotional prompts or unseen families.
The initial state distribution is deliberately mild (pitch -7 to +2 degrees,
roll +/-4, head/body yaw offset +/-3, body +/-10, zero translations). It is not
representative of every reachable pose.

## Reward and differences from the previous pilot

`reward.py` contains the versioned scalar reward. Successful useful motion earns
2 points; useful motion whose authored and emitted paths both pass safety earns
another 2. Penalties cover worst-frame clearance, pose/rate limits, IK failures,
the explicit pitch cap, a 250 ms body-delay stress check, controller distortion
and excessive duration. Violation penalties are graded and bounded. Two draws
are aggregated as half their mean plus half their minimum. Invalid JSON,
nonfinite numbers and malformed recipes receive -10. Infrastructure exceptions
stop the run rather than being mislabeled as bad motion.

A stationary clip receives no gesture bonus. Still monitor task success along
with reward: these are numerical gesture proxies, not human-rated naturalness,
and a weighted reward is not a safety guarantee. Raw and guarded path metrics
are preserved in per-rank logs. Runtime guards are never removed.

Unlike the previous pilot, **upstream IK projection is omitted before scoring**,
so its corrections cannot mask raw generator failures. Do not compare these
absolute rates directly to the previous table. The old pilot is development
material and is not a new held-out test. No learning claim follows from unit or
smoke tests.

## Transfer and setup

Create a source-only archive from the worktree; it includes the numerical SDK
source and checksums, and excludes credentials, sessions, model weights and
personal recordings:

```sh
python research/motion-tuning/package.py --out /tmp/reachy-motion-tuning.tar.gz
```

After transferring and extracting it on the rented machine, enter
`reachy-training/`. Choose a **persistent** work directory. `uv` and Git must be
available. Bootstrap creates its own Python environment and downloads the
pinned model and upstream source; it does not modify the instance's base Python.

```sh
TRIAL_DIR=/workspace/motion-tuning
bash research/motion-tuning/bootstrap.sh "$TRIAL_DIR"
bash research/motion-tuning/launch.sh preflight "$TRIAL_DIR"
```

Preflight checks all eight devices, BF16 backward and an NCCL all-reduce. The
current pinned PyTorch wheel uses CUDA 13.2: **its driver compatibility must be
checked on the host**. If it cannot initialize CUDA, select a compatible wheel
and rerun the smoke tests; do not change the host driver automatically. The
version freeze in the work directory records the actual environment.

For efficient Qwen3.5 training, install the pinned optional CUDA kernels after
preflight. `causal-conv1d` needs a compatible compiler. Both kernels have now
passed the full-model GRPO smoke on the A100 host; reference PyTorch kernels
remain a slower fallback. Full-model memory and throughput are measured during
the smoke stage, not inferred from the sum of all GPU memory.

```sh
uv pip install --python "$TRIAL_DIR/venv/bin/python" --no-build-isolation -r research/motion-tuning/requirements-cuda.txt
uv pip freeze --python "$TRIAL_DIR/venv/bin/python" > "$TRIAL_DIR/installed.txt"
```

The Lambda Stack 24.04 host had CUDA 12.8's compiler. For this host, install an
isolated CUDA 13.2 compiler matching the pinned PyTorch wheel, then build:

```sh
uv pip install --python "$TRIAL_DIR/venv/bin/python" -r research/motion-tuning/requirements-cuda-build.txt
CUDA_HOME=$("$TRIAL_DIR/venv/bin/python" -c 'from importlib.metadata import distribution; print(distribution("nvidia-cuda-nvcc").locate_file("nvidia/cu13"))') \
MAX_JOBS=8 uv pip install --python "$TRIAL_DIR/venv/bin/python" --no-build-isolation -r research/motion-tuning/requirements-cuda.txt
uv pip freeze --python "$TRIAL_DIR/venv/bin/python" > "$TRIAL_DIR/installed.txt"
```

That source build took about 15 minutes; the run log identifies the saved wheel
for reuse with the same Python/PyTorch/CUDA environment. Keep the environment
on local SSD and symlink `TRIAL_DIR/venv` to it when NFS small-file installation
is slow. Keep the trial's datasets, checkpoints and logs on persistent storage.

## Run stages explicitly

The launcher defaults to eight independent model replicas with DDP gradient
synchronization. Each replica must fit on **one 40 GB GPU**. It uses BF16,
rank-16 LoRA, microbatch 1 and gradient accumulation 4. GRPO uses groups of four
completions: 32 completions / eight distinct tasks per optimization step across
eight GPUs. The tiny frozen generator shares each rank's GPU. There is no
separate vLLM server or tensor-parallel dependency in this initial path.

```sh
bash research/motion-tuning/launch.sh tasks "$TRIAL_DIR"
bash research/motion-tuning/launch.sh targets "$TRIAL_DIR"
# Optional: append --candidates /path/to/pilot/recipes.jsonl to `targets`.

# Two-step full-model checks first; inspect memory, finite gradients, reward
# variation and the fraction of clipped/invalid completions before continuing.
bash research/motion-tuning/launch.sh sft "$TRIAL_DIR" \
  --config research/motion-tuning/configs/sft-smoke.json --out "$TRIAL_DIR/sft-smoke"
bash research/motion-tuning/launch.sh grpo "$TRIAL_DIR" \
  --config research/motion-tuning/configs/grpo-smoke.json \
  --warm-adapter "$TRIAL_DIR/sft-smoke/final" --out "$TRIAL_DIR/grpo-smoke"

# Bounded pilots: SFT <=100 steps / 30 minutes; GRPO <=100 steps / 60 minutes.
bash research/motion-tuning/launch.sh sft "$TRIAL_DIR"
bash research/motion-tuning/launch.sh grpo "$TRIAL_DIR"
```

Time limits take effect at the next completed optimizer step and include an
across-rank stop decision. They are **not billing limits or instance shutdown**;
loading, setup and a slow/hung step can exceed them. Terminating training leaves
the rented instance running. Change `NPROC` to select fewer replicas; effective
batch size changes accordingly and must remain divisible by group size.

Each run saves config, task/source hashes, dependency versions, checkpoints and
an adapter under `final/`. GRPO also logs every completion, reward component and
seed to `rewards-rankN.jsonl`. Resume with the same configuration and world size:

```sh
bash research/motion-tuning/launch.sh grpo "$TRIAL_DIR" \
  --resume "$TRIAL_DIR/grpo/checkpoint-10"
```

Checkpoint resume restores optimizer, scheduler and policy RNG. Motion seeds
are derived from global step, independent of rank. Partial SFT target generation
requires a fresh output directory; it is not silently treated as complete.

## Evaluate and export

```sh
bash research/motion-tuning/launch.sh eval "$TRIAL_DIR" --out "$TRIAL_DIR/eval-base"
bash research/motion-tuning/launch.sh summary "$TRIAL_DIR" --out "$TRIAL_DIR/eval-base"
bash research/motion-tuning/launch.sh eval "$TRIAL_DIR" \
  --adapter "$TRIAL_DIR/sft/final" --out "$TRIAL_DIR/eval-sft"
bash research/motion-tuning/launch.sh summary "$TRIAL_DIR" --out "$TRIAL_DIR/eval-sft"
bash research/motion-tuning/launch.sh eval "$TRIAL_DIR" \
  --adapter "$TRIAL_DIR/grpo/final" --out "$TRIAL_DIR/eval-grpo"
bash research/motion-tuning/launch.sh summary "$TRIAL_DIR" --out "$TRIAL_DIR/eval-grpo"
```

Default split is dev. Once the policies are fixed, append `--split test` to each
evaluation and summary command, with new output directories. Summarization
requires every expected task exactly once; invalid generations remain failures.
Keep per-task paired comparisons as well as overall rates. A learned-policy
improvement still needs later attended hardware acceptance before deployment.

To test whether the policy benefits from the supplied state, repeat evaluation
with `--prompt-state permuted` and a new output directory. This rotates prompt
poses within each gesture family while keeping the true scoring pose and the
generator seeds fixed. Compare actual versus permuted state results for the
same frozen policy. This ablation measures state sensitivity in this mild pose
distribution; aggregate safety improvement alone does not establish it.

```sh
PYTHONPATH=research/motion-tuning "$TRIAL_DIR/venv/bin/python" -m motion_tuning.export \
  --bundle "$TRIAL_DIR/bundle" --adapter "$TRIAL_DIR/grpo/final" \
  --out "$TRIAL_DIR/exported-text-planner"
```

## Publish the completed pilot

`publish.py` prepares the 2026-11-16 pilot as three separate public artifacts:
the merged text model, LoRA adapters (selected policy plus comparison checkpoints),
and a Parquet dataset with task, SFT, candidate-screening, GRPO and evaluation
configurations. It requires completed evaluation, paired analysis, export
smoke and separate merged-model test receipts. It copies explicit artifact types and checks for private
machine paths and credential-like strings. Trial logs and environments are
excluded. The model/data cards include the measured tradeoffs and limitations.

```sh
"$TRIAL_DIR/venv/bin/python" research/motion-tuning/publish.py prepare \
  --trial "$TRIAL_DIR" --namespace diwank
# Inspect publication/ and publication-plan.json before the explicit upload.
"$TRIAL_DIR/venv/bin/python" research/motion-tuning/publish.py upload \
  --trial "$TRIAL_DIR" --token-file /path/to/private.env
```

The upload command reads `HF_TOKEN` without printing or saving it, verifies
the account owns the namespace, refuses existing unrelated repositories, and
records commit IDs. The current user explicitly authorized public publication.

## Independent v3 evaluation and merging

See [EVAL_V3.md](EVAL_V3.md) for the fresh state-required suite, effective-weight
linear/SLERP sweep, sealed dev selection, group-level uncertainty and blind
gesture review. The v3 experiment preserves earlier training runs and releases.

## Local verification

```sh
MOTION_TUNING_UPSTREAM=/path/to/upstream MOTION_TUNING_BUNDLE=/path/to/bundle \
  python -m pytest -q research/motion-tuning/tests
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  research/motion-tuning/tests/ddp_smoke.py --out /tmp/motion-ddp-check
```

Tests exercise strict parsing, state feasibility, split/seed separation, reward
ordering, deterministic real-generator replay, identical text-decoder logits,
LoRA gradients with frozen base weights, adapter save/reload, and a tiny-model
GRPO update. The distributed smoke uses two CPU processes. See
`validation.json` and the run report for completed local and eight-A100 checks.
These numerical checks do not establish physical robot acceptance.

Primary API references: [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer),
[TRL SFT](https://huggingface.co/docs/trl/sft_trainer),
[PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora).

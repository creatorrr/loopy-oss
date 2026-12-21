#!/usr/bin/env bash
set -euo pipefail
STAGE=${1:?Usage: launch.sh STAGE /workspace/motion-tuning [extra args]}
TRIAL_DIR=${2:?Missing persistent work directory}
shift 2
export PYTHONPATH="$(pwd)/research/motion-tuning${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_DISABLED=true
NPROC=${NPROC:-8}
PY="$TRIAL_DIR/venv/bin/python"
COMMON=(--upstream "$TRIAL_DIR/upstream" --bundle "$TRIAL_DIR/bundle" --tasks "$TRIAL_DIR/tasks.jsonl")
case "$STAGE" in
  preflight) "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m motion_tuning.preflight --out "$TRIAL_DIR/preflight" "$@" ;;
  tasks) "$PY" -m motion_tuning.data tasks --upstream "$TRIAL_DIR/upstream" --out "$TRIAL_DIR/tasks.jsonl" "$@" ;;
  targets) "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m motion_tuning.data sft "${COMMON[@]}" --out "$TRIAL_DIR/targets" "$@" ;;
  sft) "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m motion_tuning.train sft "${COMMON[@]}" --config research/motion-tuning/configs/sft.json --sft-data "$TRIAL_DIR/targets" --out "$TRIAL_DIR/sft" "$@" ;;
  grpo) "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m motion_tuning.train grpo "${COMMON[@]}" --config research/motion-tuning/configs/grpo.json --warm-adapter "$TRIAL_DIR/sft/final" --out "$TRIAL_DIR/grpo" "$@" ;;
  eval) "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m motion_tuning.evaluate "${COMMON[@]}" "$@" ;;
  summary) "$PY" -m motion_tuning.evaluate "${COMMON[@]}" --summarize "$@" ;;
  *) echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac

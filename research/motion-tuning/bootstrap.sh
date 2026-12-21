#!/usr/bin/env bash
set -euo pipefail
# Invoke from the copied repository root, with an external persistent work directory.
TRIAL_DIR=${1:?Usage: bash research/motion-tuning/bootstrap.sh /workspace/motion-tuning}
mkdir -p "$TRIAL_DIR"
if [[ ! -x "$TRIAL_DIR/venv/bin/python" ]]; then
  uv venv --python 3.12 "$TRIAL_DIR/venv"
fi
uv pip install --python "$TRIAL_DIR/venv/bin/python" -r research/motion-tuning/requirements.txt
if [[ ! -d "$TRIAL_DIR/upstream/.git" ]]; then
  git clone https://github.com/pham-tuan-binh/reachy-motion-generator.git "$TRIAL_DIR/upstream"
fi
git -C "$TRIAL_DIR/upstream" checkout --detach 18ff98574a8f0652b21db32f204a8029f8930d88
# The checkout is imported by path; do not pull its optional training dependency stack.
PYTHONPATH=research/motion-tuning "$TRIAL_DIR/venv/bin/python" -m motion_tuning.prepare --work "$TRIAL_DIR"
uv pip freeze --python "$TRIAL_DIR/venv/bin/python" > "$TRIAL_DIR/installed.txt"

# Source this before running anything. No system changes.
# Code lives here; the venv, models, llama.cpp build and logs live in $DGEMMA_HOME (default ~/dgemma-reads).
export DGEMMA_HOME="${DGEMMA_HOME:-$HOME/dgemma-reads}"
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="$DGEMMA_HOME/vendor-rocdxg/roct/opt/rocm/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$DGEMMA_HOME/.venv/bin:$PATH"

# llama.cpp under WSL with no sudo. Build: lemonade-sdk/llamacpp-rocm b1328,
# llama-b1328-ubuntu-rocm-gfx1151-x64.zip unpacked into llamacpp/rocm/.
# Its bundled ROCr and HIP (7.16) want symbols that librocdxg 1.2.2 does not
# export (hsaKmtGetDefaultHostGpu), so the HIP and ROCr libraries from the torch
# wheel (rocm-sdk-core 7.13), which work with librocdxg 1.2.2, are put first.
# Code lives here; the venv, models, llama.cpp build and logs live in $DGEMMA_HOME (default ~/dgemma-reads).
export DGEMMA_HOME="${DGEMMA_HOME:-$HOME/dgemma-reads}"
_sdk="$DGEMMA_HOME/.venv/lib/python3.12/site-packages/_rocm_sdk_core/lib"
mkdir -p "$DGEMMA_HOME/llamacpp/shimB"
for _f in libhsa-runtime64.so.1 libamdhip64.so.7; do ln -sf "$_sdk/$_f" "$DGEMMA_HOME/llamacpp/shimB/$_f"; done
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="$DGEMMA_HOME/llamacpp/shimB:$DGEMMA_HOME/llamacpp/rocm:$DGEMMA_HOME/vendor-rocdxg/roct/opt/rocm/lib:/usr/lib/wsl/lib"
export PATH="$DGEMMA_HOME/llamacpp/rocm:$PATH"

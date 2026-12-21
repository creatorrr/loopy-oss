# Lambda instance recovery — 2026-11-16

The instance is ready for termination. Keep the **reach** filesystem; it contains
the experiment artifacts and the verified environment backup. No new GPU run is
needed before reviewing failures and designing the next state-conditioning and
generator-fidelity experiments.

The original `motion-tuning-20261116/venv` is a symlink to the instance-local SSD
at `/home/ubuntu/venvs/reachy-motion-tuning`. That environment is now archived
under `/lambda/nfs/reach/recovery-20261116/`, including installed CUDA binaries,
the isolated compiler packages, uv/pip caches, Triton kernels, NVIDIA cache and
the Hugging Face model/dataset caches. The custom causal-conv1d wheel already
lives in `motion-tuning-20261116/wheels/`; its checksum is in `backup.json`.
The existing private `.env` remains on NFS. SSH keys and login credentials were
not included in the environment archive.

## Verified backup

- Archive: `instance-environment.tar.zst`, **4,006,003,825 bytes**.
- SHA256: `5032876b204bf2c63e12811840e7911cf549e7da2f248503444909d10a8f2748`.
- **72,767 files and symbolic links** verified after restoration into a separate
  SSD directory. Imported training packages and the compiled convolution module
  came from that restored environment, not the original installation.
- Actual CUDA convolution matched the PyTorch reference with maximum absolute
  error `4.76837158203125e-07` on an A100.
- Restored versions: PyTorch `2.15.0+cu132`, CUDA runtime `13.2`, CPython `3.12.3`.
- `python-packages.txt`, `system-packages.txt`, `os-release`, `nvidia-smi.txt`,
  `gcc.txt`, `files.json`, `restore-test.json` and `ready-to-terminate.json`
  retain the version inventory and verification evidence.
- The final source snapshot, `latest-workspace-source.tar.gz`, contains 260
  checksum-verified source files; SHA256
  `7ecb0f606a31b3a3a7b6e10692cec17934b92d06a6a32335208f94a14a4c7bd4`.
  The v3 report and plot are saved alongside it. Original frozen run sources,
  datasets, checkpoints, model exports, build wheel and logs remain in their
  existing directories on the same filesystem.

## Resume on another instance

Attach the existing **reach** filesystem when launching an instance in the same
region (`europe-central-1`). Lambda requires filesystem attachment at launch;
see the [filesystem documentation](https://docs.lambda.com/public-cloud/filesystems/).

Use a compatible Ubuntu 24.04 x86_64 GPU image with `/usr/bin/python3.12`,
`tar`, `zstd` and a compatible NVIDIA driver. The recovery test used an A100
with driver `580.105.08`. The OS and GPU driver come from the new image; this
archive preserves the Python environment and builds, not a whole disk image.

Run as the normal `ubuntu` user:

```sh
python3 /lambda/nfs/reach/recovery-20261116/restore_instance.py
```

The script verifies archive and file checksums, restores the environment to its
original SSD path, and checks package origins and a compiled CUDA kernel. It
refuses to overwrite an existing environment. Existing NFS `venv` links then
work again, without reinstalling or rebuilding packages on a compatible image.
Restoring the original path also preserves executable shebangs and cache paths.

For an isolated recovery rehearsal, pass `--root /tmp/fresh-recovery-directory`.
Use that restored environment's Python explicitly; its CLI shebangs still name
the original production path. Recovery does not launch training or contact the
robot. CUDA/JIT caches can need regeneration if the hardware or driver changes.

"""Restore the archived Lambda environment without rebuilding Python/CUDA packages."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, manifest):
    checked = 0
    hashes = {}
    for relative, saved in manifest.items():
        path = root / relative
        if saved["type"] == "symlink":
            if not path.is_symlink() or os.readlink(path) != saved["target"]:
                raise ValueError("Restored symlink differs: " + relative)
        else:
            if path.is_symlink() or not path.is_file():
                raise ValueError("Restored file type differs: " + relative)
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if key not in hashes:
                hashes[key] = sha(path)
            if stat.st_size != saved["bytes"] or hashes[key] != saved["sha256"]:
                raise ValueError("Restored file differs: " + relative)
        checked += 1
    return checked


SMOKE = r'''
import importlib, json, pathlib, sys
import torch
from torch.nn import functional as F
prefix = pathlib.Path(sys.prefix).resolve()
origins = {}
for name in ('torch','transformers','peft','trl','datasets','numpy','scipy','fla','causal_conv1d','causal_conv1d_cuda'):
    module = importlib.import_module(name)
    path = pathlib.Path(module.__file__).resolve()
    assert path.is_relative_to(prefix), (name, str(path), str(prefix))
    origins[name] = str(path.relative_to(prefix))
assert torch.cuda.is_available()
from causal_conv1d import causal_conv1d_fn
torch.manual_seed(7361)
x = torch.randn(2, 32, 64, device='cuda', dtype=torch.float32)
w = torch.randn(32, 3, device='cuda', dtype=torch.float32)
b = torch.randn(32, device='cuda', dtype=torch.float32)
actual = causal_conv1d_fn(x, w, b, activation='silu')
expected = F.silu(F.conv1d(x, w[:,None,:], b, padding=2, groups=32)[:,:,:64])
torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
torch.cuda.synchronize()
print(json.dumps(dict(smoke_passed=True, prefix=str(prefix), torch=torch.__version__,
    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), imports=origins,
    causal_conv1d_max_abs_error=float((actual-expected).abs().max()))))
'''


def restore(backup, root):
    backup, root = Path(backup).resolve(), Path(root).resolve()
    receipt = json.loads((backup / "backup.json").read_text())
    if platform.machine() != receipt["machine"]:
        raise ValueError("Use the recorded x86_64 Lambda image")
    subprocess.run(["/usr/bin/python3.12", "-c", "import sys; assert sys.version_info[:2] == (3,12)"], check=True)
    archive = backup / receipt["archive"]
    if sha(archive) != receipt["archive_sha256"] or sha(backup / "files.json") != receipt["manifest_sha256"]:
        raise ValueError("Recovery archive or manifest checksum mismatch")
    environment = root / "home/ubuntu/venvs/reachy-motion-tuning"
    if environment.exists() or environment.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing environment: " + str(environment))
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(root), "--no-same-owner"], check=True)
    manifest = json.loads((backup / "files.json").read_text())
    checked = verify(root, manifest)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TRITON_CACHE_DIR=str(root / "home/ubuntu/.triton/cache"))
    result = subprocess.run([str(environment / "bin/python"), "-I", "-B", "-c", SMOKE],
                            env=env, cwd=root, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError("Restored environment smoke failed: " + result.stderr[-5000:])
    smoke = json.loads(result.stdout.strip().splitlines()[-1])
    final = dict(restore_passed=True, files_verified=checked, archive_sha256=receipt["archive_sha256"],
                 restored_root=str(root), **smoke)
    (root / "home/ubuntu/reachy-restore-verification.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2))
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--root", type=Path, default=Path("/"), help="Default restores original paths; use a fresh directory for a recovery rehearsal")
    args = parser.parse_args()
    restore(args.backup, args.root)


if __name__ == "__main__":
    main()

"""Save the instance-local training environment and compiled caches onto Lambda NFS."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from restore_instance import restore, sha

SOURCES = (
    "home/ubuntu/venvs/reachy-motion-tuning",
    "home/ubuntu/.cache/uv", "home/ubuntu/.cache/pip",
    "home/ubuntu/.cache/huggingface/hub", "home/ubuntu/.cache/huggingface/datasets",
    "home/ubuntu/.triton", "home/ubuntu/.nv", "tmp/torchinductor_ubuntu",
)


def manifest(paths):
    result, inode_hashes = {}, {}
    for directory in paths:
        for base, dirs, files in os.walk(Path("/") / directory):
            for name in dirs + files:
                p = Path(base) / name
                relative = str(p.relative_to("/"))
                if p.is_symlink():
                    result[relative] = dict(type="symlink", target=os.readlink(p))
                elif p.is_file():
                    stat = p.stat()
                    key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                    if key not in inode_hashes:
                        inode_hashes[key] = sha(p)
                    result[relative] = dict(type="file", bytes=stat.st_size, sha256=inode_hashes[key])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(Path("/lambda/nfs/reach")):
        raise ValueError("Recovery bundle must be on the persistent reach filesystem")
    out.mkdir(parents=True, exist_ok=False)
    out.chmod(0o700)
    for filename in ("backup_instance.py", "restore_instance.py"):
        shutil.copyfile(Path(__file__).with_name(filename), out / filename)
    started = time.monotonic()
    python = "/home/ubuntu/venvs/reachy-motion-tuning/bin/python"
    uv = "/lambda/nfs/reach/motion-tuning-20261116/tools/bin/uv"
    for name, command in {
        "python-packages.txt": [uv, "pip", "freeze", "--python", python],
        "system-packages.txt": ["dpkg-query", "-W", "-f=${Package}\t${Version}\n"],
        "nvidia-smi.txt": ["nvidia-smi"],
        "gcc.txt": ["gcc", "--version"],
        "python.txt": [python, "-VV"],
        "mount.txt": ["findmnt", "-T", "/lambda/nfs/reach"],
    }.items():
        with (out / name).open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    shutil.copyfile("/etc/os-release", out / "os-release")
    sources = [p for p in SOURCES if (Path("/") / p).exists()]
    files = manifest(sources)
    (out / "files.json").write_text(json.dumps(files, indent=2) + "\n")
    print(json.dumps(dict(stage="inventoried", entries=len(files))), flush=True)
    partial = out / "instance-environment.tar.zst.partial"
    env = {**os.environ, "ZSTD_CLEVEL": "3", "ZSTD_NBTHREADS": "8"}
    subprocess.run(["tar", "--zstd", "-cf", str(partial), "-C", "/", *sources], env=env, check=True)
    archive = out / "instance-environment.tar.zst"
    partial.rename(archive)
    wheel_dir = Path("/lambda/nfs/reach/motion-tuning-20261116/wheels")
    receipt = dict(created_at=datetime.now(timezone.utc).isoformat(), machine=platform.machine(),
        archive=archive.name, archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
        manifest_sha256=sha(out / "files.json"), entries=len(files), sources=sources,
        existing_nfs_wheels={str(p): sha(p) for p in wheel_dir.glob("*.whl")},
        system_requirement="Ubuntu 24.04 x86_64, /usr/bin/python3.12, zstd/tar, compatible NVIDIA driver; validated on A100",
        credentials="Existing /lambda/nfs/reach/.env stays on NFS; SSH keys and login/token files are not copied",
        scripts_sha256={n: sha(out / n) for n in ("backup_instance.py", "restore_instance.py")})
    (out / "backup.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(stage="archived", bytes=receipt["archive_bytes"], sha256=receipt["archive_sha256"])), flush=True)
    rehearsal = Path("/tmp") / ("reachy-restore-check-" + str(os.getpid()))
    checked = restore(out, rehearsal)
    (out / "restore-test.json").write_text(json.dumps(checked, indent=2) + "\n")
    receipt.update(restore_test_passed=True, elapsed_seconds=time.monotonic() - started,
                   restore_test_sha256=sha(out / "restore-test.json"))
    (out / "backup.json").write_text(json.dumps(receipt, indent=2) + "\n")
    os.sync()
    print(json.dumps(dict(backup_complete=True, path=str(out), bytes=receipt["archive_bytes"],
                         files_verified=checked["files_verified"], seconds=receipt["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    main()

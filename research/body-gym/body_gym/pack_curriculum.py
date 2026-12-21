"""Create and verify split-specific tar.zst archives for the body curriculum."""

import argparse
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .curriculum import SPLITS


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shard(job):
    root, output, split, number, episodes = job
    name = f"{split}-{number:03d}.tar.zst"
    dest = output / "shards" / name
    paths = [p.relative_to(root).as_posix() for p in episodes]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / name
        subprocess.run(
            [
                "tar",
                "--sort=name",
                "--mtime=@0",
                "--owner=0",
                "--group=0",
                "--numeric-owner",
                "-I",
                "zstd -T1 -3",
                "-cf",
                str(part.resolve()),
                "-C",
                str(root),
                "--",
                *paths,
            ],
            check=True,
        )
        members = (
            subprocess.check_output(["tar", "-I", "zstd", "-tf", str(part)])
            .decode()
            .splitlines()
        )
        manifests = [p for p in members if p.endswith("/episode.json")]
        if manifests != [f"{p}/episode.json" for p in paths]:
            raise ValueError("archive episode manifest mismatch")
        record = dict(
            file=f"shards/{name}",
            split=split,
            episodes=len(paths),
            bytes=part.stat().st_size,
            sha256=checksum(part),
        )
        part.rename(dest)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("bakes", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "shards").mkdir()
    shutil.copy2(args.episodes / "design.json", args.output / "design.json")
    audit = json.loads(args.audit.read_text())
    shutil.copy2(args.audit, args.output / "audit.json")
    shutil.copytree(args.bakes, args.output / "bakes")
    jobs = []
    size = 192
    for split in SPLITS:
        paths = sorted(p.parent for p in (args.episodes / split).glob("*/episode.json"))
        if len(paths) != audit[split]["episodes"]:
            raise ValueError("audit and source count differ")
        jobs.extend(
            (args.episodes, args.output, split, i // size, paths[i : i + size])
            for i in range(0, len(paths), size)
        )
    with ThreadPoolExecutor(3) as pool:
        result = list(pool.map(shard, jobs))
    (args.output / "shards.json").write_text(json.dumps(result, indent=2))
    files = [r["file"] for r in result]
    files.extend(["audit.json", "design.json", "shards.json"])
    files.extend(
        p.relative_to(args.output).as_posix()
        for p in sorted((args.output / "bakes").rglob("*"))
        if p.is_file()
    )
    with (args.output / "SHA256SUMS").open("w") as stream:
        for name in files:
            stream.write(f"{checksum(args.output / name)}  {name}\n")
    print(
        len(result),
        "shards,",
        sum(r["episodes"] for r in result),
        "episodes,",
        sum(r["bytes"] for r in result),
        "bytes",
        flush=True,
    )


if __name__ == "__main__":
    main()

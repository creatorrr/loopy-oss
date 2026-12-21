"""Seal the offline experiment, including the source snapshot and viewer.

The original audio and session directories are excluded. The fixture catalogs
record the waveform hashes. Independent training and source manifests are nested.
"""

import argparse
from pathlib import Path

from .verify import BATCHES, sha


def paths(root):
    yield from (root / "gpu" / k for k in BATCHES)
    yield from (root / "pin" / k for k in ("HEAD", "source.sha256", "assets.sha256"))
    yield from (
        root / "variety" / k
        for k in (
            "SHA256SUMS",
            "fit.sha256",
            "agreement.sha256",
            "focus.sha256",
            "library.npz",
            "library.json",
            "adapters.json",
            "cloud-adapters.json",
            "official.json",
            "comparison.json",
            "loopy.json",
        )
    )
    for directory in (
        root / "pin" / root.name,
        root / "synthetic" / root.name,
        root / "bundle",
        root / "stimuli",
    ):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            if (
                path.suffix in {".json", ".npz", ".py", ".md", ".html"}
                or path.name == "loopy.mp4"
            ):
                yield path
    for file in ("loopy.mp4", "highlights.mp4", "vivid.mp4", "playful.mp4", "watch.html"):
        yield root / file
    for pattern in (
        "*.npz",
        "*.pt",
        "latency-*.json",
        "play-timing-*.json",
        "boxes-*.json",
        "pipeline-*.json",
        "style-cost-*.json",
        "gate-validation.json",
        "v5-source.json",
        "library.json",
    ):
        yield from root.glob(pattern)


def seal(root, output):
    rows = []
    for path in sorted(set(paths(root))):
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing file or symlink: {path}")
        relative = path.relative_to(root)
        if any(c in str(relative) for c in ("\r", "\n", "\\")):
            raise ValueError(f"Unexpected filename: {path}")
        rows.append(f"{sha(path)}  {relative}\n")
    with output.open("x") as f:
        f.writelines(rows)
    print(len(rows), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    seal(args.root.resolve(), args.output or args.root / "evidence.sha256")

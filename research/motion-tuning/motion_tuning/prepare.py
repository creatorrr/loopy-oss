"""Fetch pinned weights and verify offline dependencies, without starting training."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

from .core import (
    MODEL,
    REVISION,
    ROOT,
    UPSTREAM,
    attach_upstream,
    evaluator,
    write_json,
)

EXPECTED = {"planner/model.safetensors": "0ecddcfffb90f8386329cb7078872da6d9a693982a3c9f034484d86987c841a2",
            "generator.pt": "703c8b23029bb61021ecbd355295fd4941a39af3297253d88dc647450ec7144b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    portable = ROOT / "portable-manifest.json"
    if portable.exists():
        for name, expected in json.loads(portable.read_text())["files"].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Source archive checksum mismatch: {name}")
    source = args.work / "upstream"
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != UPSTREAM:
        raise ValueError("Upstream revision mismatch")
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Upstream checkout is modified")
    if not (ROOT / "vendor/pollen-robotics/reachy_mini/src/reachy_mini/motion/recorded_move.py").is_file():
        raise FileNotFoundError("Pinned SDK submodule is missing")
    bundle = args.work / "bundle"
    snapshot_download(MODEL, revision=REVISION, local_dir=bundle,
                      allow_patterns=["planner/*", "generator.pt"], ignore_patterns=["*mtp*"])
    hashes = {}
    for name, expected in EXPECTED.items():
        h = hashlib.sha256()
        with (bundle / name).open("rb") as stream:
            for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"Weight mismatch: {name}")
        hashes[name] = h.hexdigest()
    attach_upstream(source)
    table = evaluator().verify_table()
    write_json(args.work / "prepared.json", dict(model=MODEL, revision=REVISION, upstream=actual,
                                                 weights=hashes, clearance_table=table,
        file_stats={str(p.relative_to(bundle)): [p.stat().st_size, p.stat().st_mtime_ns]
                    for p in bundle.rglob("*") if p.is_file() and ".cache" not in p.parts}))
    print("Pinned code, weights and clearance table verified. No training started.")


if __name__ == "__main__":
    main()

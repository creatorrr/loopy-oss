"""Create a source-only upload archive with checksums, excluding sessions and secrets."""
import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", action="append", default=[], help="Exact repository-relative auxiliary file to omit")
    args = ap.parse_args()
    files = set()
    for folder, patterns in {
        "src/loopy": ["**/*.py", "**/*.md"],
        "assets/reach": ["*.npz", "*.json", "*.md"],
        "research/motion-candidate-selection": ["evaluate.py", "config.py"],
        "research/motion-library": ["motion_library.py", "quality.py"],
        "research/motion-tuning": ["**/*.py", "**/*.json", "*.sh", "*.txt", "*.ini", "**/*.md"],
        "vendor/pollen-robotics/reachy_mini/src/reachy_mini": ["**/*.py"],
    }.items():
        for pattern in patterns:
            files.update(p for p in (ROOT / folder).glob(pattern) if p.is_file())
    for name in ("AGENTS.md", "pyproject.toml", "vendor/pollen-robotics/reachy_mini/LICENSE"):
        if (ROOT / name).is_file():
            files.add(ROOT / name)
    excluded = set(args.exclude)
    caches = {"__pycache__", ".pytest_cache", ".ruff_cache"}
    files = {p for p in files if str(p.relative_to(ROOT)) not in excluded
             and not caches.intersection(p.relative_to(ROOT).parts)}
    entries = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    metadata = dict(repo_revision=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                    sdk_revision=subprocess.check_output(["git", "-C", str(ROOT / "vendor/pollen-robotics/reachy_mini"), "rev-parse", "HEAD"], text=True).strip(),
                    files=entries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out, "w:gz") as archive:
        for path in sorted(files):
            archive.add(path, arcname="reachy-training/" + str(path.relative_to(ROOT)))
        payload = json.dumps(metadata, indent=2).encode()
        info = tarfile.TarInfo("reachy-training/portable-manifest.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    print(json.dumps(dict(path=str(args.out), files=len(entries), bytes=args.out.stat().st_size,
                          sha256=hashlib.sha256(args.out.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()

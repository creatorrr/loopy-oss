"""Build the authored personality extension using the same full-path admission and plant."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .conversation_corpus import build
from .personas import PROFILES, name, worlds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bakes", "voices", "candidates", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument(
        "--preview",
        action="store_true",
        help="Build the eight matched free-head and held-head low-arousal examples in one test room.",
    )
    args = p.parse_args()
    specs = list(worlds())
    if args.preview:
        specs = [
            s
            for s in specs
            if s["group"] == 7 and s.get("affect_probe") == "v-high-a-low"
        ]
    keys = [name(s) for s in specs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate personality episode IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(s, args.bakes, args.voices, args.candidates, args.output) for s in specs]
    with ProcessPoolExecutor(args.workers) as pool:
        for n, _ in enumerate(pool.map(build, jobs), 1):
            if n % 64 == 0 or n == len(jobs):
                print(n, len(jobs), flush=True)
    design = dict(
        profiles={key: asdict(p) for key, p in PROFILES.items()},
        episodes=[dict(id=name(s), **s) for s in specs],
        preview=args.preview,
    )
    (args.output / "design.json").write_text(json.dumps(design, indent=2))


if __name__ == "__main__":
    main()

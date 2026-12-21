"""Run parity through the production full-window wake detector.

The earlier cached 785 ms frontend was not equivalent to upstream on speech:
whole-window mel normalization changes its embeddings. This helper deliberately
contains no second inference implementation. It forwards to the repo's actual
causal 2-second/80-ms-hop production detector and requires explicit evaluated
assets plus real WAV input. It never opens a microphone or downloads models.

Use loopy_wake.LivekitDetector directly for library integration, and the existing
WakeService for lifecycle, background inference, gating and debounce.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "src"))
    from tools.diagnostics.loopy_wake_assets import main as production_main

    forwarded = ["parity", "--model", str(args.model), "--manifest", str(args.manifest),
                 "--wav", str(args.wav)]
    if args.output:
        forwarded.extend(("--output", str(args.output)))
    return production_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())

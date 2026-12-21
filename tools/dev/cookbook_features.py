"""Rebuild the compact feature lesson from an extracted Stage C replay archive."""
import argparse
from pathlib import Path

import numpy as np

from body_gym.interaction.acting.mix import source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    args = parser.parse_args()
    x, rows = source(args.archive_root / "loopy-stage-c-20261221",
                     args.archive_root / "loopy-sequence-20261221")
    rng = np.random.default_rng(937)
    out = {}
    for split, n in (("train", 320), ("dev", 96)):
        indices = [i for i, row in enumerate(rows) if row[0] == split and min(row[2:5]) >= 0]
        chosen = rng.choice(indices, n, replace=False)
        out[split] = x[chosen].astype(np.float16)
        out[split + "_labels"] = np.array([rows[i][2:5] for i in chosen])
    target = Path(__file__).resolve().parents[2] / "notebooks/data/speech.npz"
    np.savez_compressed(target, **out)


if __name__ == "__main__":
    main()

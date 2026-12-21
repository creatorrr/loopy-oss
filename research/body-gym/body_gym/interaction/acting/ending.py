"""Package the same late-clause classifier with the optional word-end rule."""

import sys
from pathlib import Path

import numpy as np


def package(root, aligned=False):
    out = root / ("aligned" if aligned else "ending")
    out.mkdir(exist_ok=True)
    with np.load(root / "evidence" / "director.npz", allow_pickle=False) as data:
        if data["version"].item() != 3:
            raise ValueError("Expected a clause classifier")
        np.savez(
            out / "director.npz",
            version=5 if aligned else 4,
            **{k: data[k] for k in data.files if k != "version"},
        )


if __name__ == "__main__":
    package(Path(sys.argv[1]), aligned="--align" in sys.argv[2:])

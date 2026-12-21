"""Rebuild the experimental bundle using only validation measurements."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from .decoder import retrieve


def select(out):
    dest = out / "trial"
    dest.mkdir(exist_ok=True)
    a = out / "gpu/stage_a"
    b = out / "gpu/stage_b"
    pick = {}
    for src, name in [(a, "timing"), (b, "decoder")]:
        scores = {
            p.parent.name: json.loads(p.read_text())["dev"]
            for p in src.glob("*/scores.json")
        }
        assert len(scores) == 6
        if name == "decoder":
            z = np.load(b / "motion.npz")
            idx = z["split"] == "dev"
            bank = torch.load(b / "bank.pt", weights_only=True, map_location="cpu")
            offset = retrieve(torch.from_numpy(z["x"][idx]), bank).numpy()
            scores["retrieval"] = float(
                np.mean(
                    ((z["prior"][idx] + offset - z["y"][idx]) ** 2).mean((1, 2)) ** 0.5
                )
            )
        winner = min(scores, key=scores.get)
        pick[name] = dict(winner=winner, scores=scores)
        if winner == "retrieval":
            raise ValueError("No learned decoder beat retrieval on development")
        shutil.copyfile(src / winner / (name + ".pt"), dest / (name + ".pt"))
    shutil.copyfile(out / "attention.pt", dest / "attention.pt")
    (dest / "selection.json").write_text(json.dumps(pick, indent=2))
    return pick


if __name__ == "__main__":
    print(select(Path(sys.argv[1])))

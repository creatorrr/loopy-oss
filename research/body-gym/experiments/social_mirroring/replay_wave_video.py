"""Score a local camera recording at 8 Hz with a trusted v55 hand-first checkpoint."""

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import wave_crops
import wave_hands
from train_wave_hands import scores, windows


def replay(video, checkpoint):
    saved = joblib.load(checkpoint)
    row = dict(path=str(video), cache="clip.npz")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wave_crops.extract((row, root / "features"), max_ticks=None)
        wave_hands.extract((root, row))
        seq = scores(saved["model"], windows(root, row))
    hits = np.flatnonzero(seq >= saved["threshold"])
    return dict(
        threshold=saved["threshold"],
        fps=8,
        first_s=hits[0] / 8 if len(hits) else None,
        exposures=[
            dict(t=i / 8, score=float(v) if v >= 0 else None) for i, v in enumerate(seq)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(replay(a.video, a.checkpoint), indent=2))

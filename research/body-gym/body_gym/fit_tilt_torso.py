"""Fit the tilt demonstrator's supporting torso target from measured heading."""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .controller import FIELDS, NAMES
from .train_tilts import demo


def fit(episodes):
    rng = random.Random(1026)
    paths = sorted((episodes / "train").glob("*/episode.json"))
    source = FIELDS.index("yaw")
    target = NAMES.index("body_yaw_deg")
    headings, labels = [], []
    for path in rng.sample(paths, min(320, len(paths))):
        steps = json.loads(path.read_bytes())["steps"]
        for row in rng.sample(steps, min(4, len(steps))):
            state = row["observation"]["state"]
            headings.append(state[source])
            labels.append(demo(10, state)["target"][0][target])
    x, y = np.asarray(headings), np.asarray(labels)
    if len(x) < 2 or np.ptp(x) < 1:
        raise ValueError("Tilt torso fitting needs varied measured headings")
    limits = [float(y.min()), float(y.max())]

    def residual(coefficients):
        slope, intercept = coefficients
        return np.clip(slope * x + intercept, *limits) - y

    slope, intercept = least_squares(residual, [0, 0]).x
    return dict(
        input_index=source,
        output_index=target,
        slope=float(slope),
        intercept=float(intercept),
        range=limits,
        seed=1026,
        training_examples=len(x),
        rmse=float(np.mean(residual((slope, intercept)) ** 2) ** 0.5),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "episodes", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if not (args.checkpoint / "directive_head.pt").is_file():
        raise ValueError("The checkpoint needs a trained tilt readout")
    result = fit(args.episodes)
    shutil.copytree(args.checkpoint, args.output)
    (args.output / "tilt_torso.json").write_text(json.dumps(result, indent=2))

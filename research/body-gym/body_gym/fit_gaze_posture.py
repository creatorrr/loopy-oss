"""Fit a visual-attention movement from rehearsed, seed-split demonstrations."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .gaze_expression import GazeExpression, features


def fit(demonstrations, parent, output, movement):
    if parent.resolve() == output.resolve():
        raise ValueError("use a distinct output file for the fitted motor head")
    # Keep the nominal pattern independent of the starting pose. The writer
    # checks the available travel separately at each actual starting pose.
    columns = [0, 1, 2, *range(5, 15)]
    examples = {"train": [], "validation": []}
    opener = gzip.open if demonstrations.suffix == ".gz" else open
    with opener(demonstrations, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["arm"] != movement or row["gain"] != 1.0:
                continue
            split = "train" if row["seed"] < 950 else "validation"
            vector = features(row["state"], row["modes"], row["style"], row["left"])
            target = np.asarray(row["movement"], dtype=float)
            if target.shape != (3, 4) or not np.isfinite(target).all():
                raise ValueError(f"invalid posture at seed {row['seed']}")
            examples[split].append((vector[columns], target.ravel()))
    if not all(examples.values()):
        raise ValueError(
            "the selected movement needs demonstrations in both seed splits"
        )
    x, y = map(np.stack, zip(*examples["train"], strict=True))
    w = np.linalg.solve(x.T @ x + 0.02 * np.eye(len(columns)), x.T @ y)
    weights = np.zeros((33, 12))
    weights[columns] = w
    with np.load(parent, allow_pickle=False) as previous:
        contents = {key: previous[key] for key in previous.files}
    contents["approach_weights"] = weights
    with TemporaryDirectory(dir=output.parent) as temp:
        artifact = Path(temp) / "gaze-expression.npz"
        np.savez(artifact, **contents)
        GazeExpression(artifact)
        artifact.replace(output)
    v, t = map(np.stack, zip(*examples["validation"], strict=True))
    errors = np.abs(v @ w - t).reshape(-1, 4).mean(axis=0)
    return {
        "training_demonstrations": len(x),
        "validation_demonstrations": len(v),
        "mean_absolute_error": dict(
            zip(
                ("reach_mm", "lift_mm", "pitch_deg", "relative_roll_gain"),
                errors,
                strict=True,
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument("parent", type=Path, help="Parent gaze-expression.npz")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--movement", choices=("gather", "uncurl", "extend"), default="gather"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            fit(args.demonstrations, args.parent, args.output, args.movement), indent=2
        )
    )


if __name__ == "__main__":
    main()

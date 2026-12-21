"""Fit an uncertainty gesture to rehearsed, personality-conditioned demonstrations."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .speech_motor import celebration_features
from .style_bank import origin


def fit(demonstrations, parent_layout, output, movement):
    examples = {"train": [], "validation": []}
    sources = {split: set() for split in examples}
    mask = None
    opener = gzip.open if demonstrations.suffix == ".gz" else open
    with opener(demonstrations, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["arm"] != movement:
                continue
            action = row["action"]
            axes = np.asarray(action["axes"])
            target = np.asarray(action["target"])
            seconds = np.asarray(action["seconds"])
            if (
                action["count"] != 4
                or axes.shape != (4, 9)
                or target.shape != axes.shape
                or seconds.shape != (4, 2)
                or not np.isin(axes, [0, 1]).all()
                or not np.isfinite(target).all()
                or not np.isfinite(seconds).all()
            ):
                raise ValueError(f"invalid demonstration at seed {row['seed']}")
            if mask is None:
                mask = axes
            elif not np.array_equal(mask, axes):
                raise ValueError(
                    "the selected movement needs a common four-waypoint axis mask"
                )
            pose = origin(row["state"])
            vector = celebration_features(row["style"], row["modes"], pose)
            if not np.isfinite(vector).all():
                raise ValueError(f"invalid conditioning at seed {row['seed']}")
            # The live decoder adds the current pose back on each active axis.
            label = np.column_stack((target - mask * pose, seconds)).ravel()
            split = row["split"]
            examples[split].append((vector, label))
            sources[split].add(row["source"])
    if not all(examples.values()) or sources["train"] & sources["validation"]:
        raise ValueError("training and validation need distinct source episodes")

    x, y = map(np.stack, zip(*examples["train"], strict=True))
    v, t = map(np.stack, zip(*examples["validation"], strict=True))
    fits = []
    for ridge in (0.01, 0.1, 0.6, 2.0, 5.0):
        weights = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
        fits.append((float(np.mean((v @ weights - t) ** 2)), ridge, weights))
    error, ridge, weights = min(fits, key=lambda trial: trial[:2])
    layout = json.loads(parent_layout.read_bytes())
    act = layout["acts"].index("unsure")
    n_styles = len(layout["counts"][act])
    layout["counts"][act] = [4] * n_styles
    layout["masks"][act] = [mask.tolist() for _ in range(n_styles)]
    layout["offsets"][act] = [1] * 9

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "speech-motor"
        bundle.mkdir()
        np.save(bundle / "uncertainty.npy", weights)
        (bundle / "action-layout.json").write_text(json.dumps(layout))
        try:
            bundle.rename(output)
        except OSError:
            if not output.is_dir() or not all(
                (output / p.name).is_file()
                and (output / p.name).read_bytes() == p.read_bytes()
                for p in bundle.iterdir()
            ):
                raise
    return dict(train=len(x), validation=len(v), ridge=ridge, validation_mse=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument(
        "parent_layout", type=Path, help="Parent speech-motor/action-layout.json"
    )
    parser.add_argument(
        "output", type=Path, help="Directory for the two fitted speech-motor files"
    )
    parser.add_argument("--movement", default="baffled")
    args = parser.parse_args()
    print(
        json.dumps(
            fit(args.demonstrations, args.parent_layout, args.output, args.movement),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

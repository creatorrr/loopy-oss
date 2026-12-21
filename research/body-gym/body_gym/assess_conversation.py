"""Evaluate a saved nine-axis readout on frozen, event-enriched validation features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .policy import Policy, actions_from


def assess(checkpoint, features, paired_rows):
    data = torch.load(features, map_location="cpu", weights_only=True)
    weights = torch.load(
        checkpoint / "conversation.pt", map_location="cpu", weights_only=True
    )
    head = nn.Sequential(
        nn.Linear(data["x"].shape[1], 256),
        nn.LayerNorm(256),
        nn.SiLU(),
        nn.Linear(256, 85),
    )
    head.load_state_dict(weights)
    with torch.inference_mode():
        predicted = actions_from(Policy.unpack(head(data["x"])))
    summaries = {}
    for key, ids in (
        ("conversation", range(paired_rows)),
        ("legacy", range(paired_rows, len(predicted))),
    ):
        confusion = np.zeros((5, 5), int)
        intersection = union = 0
        abs_errors = []
        for i in ids:
            gold = data["y"][i]
            action = predicted[i]
            confusion[gold["count"], action["count"]] += 1
            truth = np.asarray(gold["axes"]).astype(bool)
            selected = np.asarray(action["axes"]).astype(bool)
            intersection += np.sum(truth & selected)
            union += np.sum(truth | selected)
            if (truth & selected).any():
                diff = (action["target"] - np.asarray(gold["target"]))[truth & selected]
                abs_errors.extend(abs(diff))
        summaries[key] = dict(
            rows=len(ids),
            count_confusion=confusion.tolist(),
            event_recall=confusion[1:, 1:].sum() / max(1, confusion[1:, :].sum()),
            quiet_specificity=confusion[0, 0] / max(1, confusion[0].sum()),
            axis_iou=intersection / max(1, union),
            active_axis_mae=float(np.mean(abs_errors)) if abs_errors else None,
        )
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "features", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--paired-rows", type=int, default=768)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(assess(args.checkpoint, args.features, args.paired_rows), indent=2)
    )

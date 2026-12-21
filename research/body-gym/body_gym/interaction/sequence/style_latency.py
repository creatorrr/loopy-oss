"""Mac CPU component costs for styling a positive cue and checking its path."""

import argparse
import json
from dataclasses import astuple
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .boxes import WriterCheck, local_table, stats, validate
from .gate import StyleReadout


@torch.inference_mode()
def run(root, tag, repeats):
    from loopy.motion.body import Pose

    from ..panel import NEUTRAL
    from .accent import STYLES, load, movement
    from .palette import LINES
    from .repertoire import archive, plan

    torch.set_num_threads(1)
    reader, bank = load(root / "variety")
    old = archive(root)
    reach = WriterCheck("refined")
    with np.load(root / "activation.npz") as data:
        features = torch.from_numpy(data["x"][:256]).float().flatten(1)
    head = StyleReadout(root / "variety/speech/style.npz", features.shape[1] // 3)
    rng = np.random.default_rng(731)
    positive = [s.partition("|")[0] for lines in LINES.values() for s in lines[:2]]
    strata = [(k, angle) for k in sorted(set(STYLES.values())) for angle in (0, 8, -8)]
    rows = []
    for i in range(-len(strata), repeats * len(strata)):
        kind, angle = strata[i % len(strata)]
        pose = Pose(angle, *NEUTRAL[1:])
        anchor = np.array(astuple(pose))
        record = dict(label=kind, roll=angle)
        tracks = {}
        for part in rng.permutation(["read", "shared", "tempo", "accent", "reuse"]):
            start = perf_counter()
            if part == "read":
                reader.classify(positive[i % len(positive)])
            elif part == "shared":
                head(features[i % len(features)].unsqueeze(0))
            else:
                change = part != "tempo"
                check = local_table(reach) if part == "reuse" else reach
                style = movement(kind, bank, old) if change else None
                packet, scale = plan(
                    old,
                    "delivery-delight",
                    anchor,
                    pose,
                    pose,
                    check,
                    energy=1.06,
                    responsive=True,
                    stop=True,
                    preflight=change,
                    crossing=True,
                    inflection=True,
                    recovery=True,
                    early_lift=True,
                    accent=style,
                )
                if packet is None:
                    raise ValueError("No proposal")
                x, y, source, _ = validate(
                    packet, pose, check, [anchor] * 3, reuse=part != "reuse"
                )
                if change:
                    tracks[part] = (x, y)
                if part == "reuse":
                    record["box_hits"] = check.table.box_gap.cache_info().hits
                record[part + "_source"] = source
                record[part + "_scale"] = scale
            record[part] = (perf_counter() - start) * 1000
        if (
            record["accent_source"] != record["reuse_source"]
            or record["accent_scale"] != record["reuse_scale"]
            or any(
                not np.array_equal(x, y)
                for x, y in zip(tracks["accent"], tracks["reuse"], strict=True)
            )
        ):
            raise ValueError("Reusing the table changed an output")
        if i >= 0:
            for model in ("read", "shared"):
                record[model + "_delta"] = (
                    record[model] + record["accent"] - record["tempo"]
                )
                record[model + "_reuse_delta"] = (
                    record[model] + record["reuse"] - record["tempo"]
                )
            rows.append(record)
    summary = {
        k: stats([r[k] for r in rows])
        for k in (
            "read",
            "shared",
            "tempo",
            "accent",
            "reuse",
            "read_delta",
            "shared_delta",
            "read_reuse_delta",
            "shared_reuse_delta",
        )
    }
    print(tag, len(rows), summary)
    (root / ("style-cost-" + tag + ".json")).write_text(
        json.dumps(
            dict(tag=tag, n=len(rows), timing_ms=summary, rows=rows),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--repeats", type=int, default=6)
    args = p.parse_args()
    run(args.root, args.tag, args.repeats)

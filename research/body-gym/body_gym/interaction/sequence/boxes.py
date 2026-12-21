"""Interleaved CPU benchmark of exact clearance lookups within a proposal."""

import argparse
import copy
import json
from dataclasses import astuple
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .continuous import checked
from .latency import Hearing, WriterCheck, label, pilot, plan, rehearse, stats


def local_table(reach):
    """Isolated view of a frozen table for this proposal. Never cache a servo decision."""
    if reach.table is None:
        raise ValueError("Need the refined table")
    view = copy.copy(reach)
    # Each path validator deep-copies the servo via rehearsal_check as usual.
    # Keep the query implementation bound to the original read-only table.
    view.table = copy.copy(reach.table)
    view.table.box_gap = lru_cache(maxsize=512)(reach.table.box_gap)
    return view


def validate(proposed, pose, reach, previous, *, reuse):
    start = perf_counter()
    check = local_table(reach) if reuse else reach
    x, packet = rehearse(proposed, pose, pose, check)
    middle = perf_counter()
    y, source = checked(x, packet, pose, check, 4.0, previous)
    end = perf_counter()
    timing = dict(first=(middle - start) * 1000, second=(end - middle) * 1000)
    if reuse:
        cached = check.table.box_gap.cache_info()
        timing.update(hits=cached.hits, misses=cached.misses)
    return x, y, source, timing


def run(args):
    torch.set_num_threads(1)
    root = args.root
    trials = list(pilot(root.parent / "loopy-ab-20261221"))
    if len(trials) != 43:
        raise ValueError("Unexpected pilot")
    with np.load(root / "library.npz") as data:
        bank = dict(data)
    hearing = {a: Hearing(root, expanded="distilled") for a in ("plain", "reuse")}
    reach = WriterCheck("refined")
    rng = np.random.default_rng(731)
    samples = []
    for i in range(12 + len(trials) * args.repeats):
        key, pose, action = trials[i % len(trials)]
        intent = label(action)
        wave = rng.standard_normal((3840, 2)).astype(np.float32) * np.array(
            [0.0001, 0.03], np.float32
        )
        anchor = np.asarray(astuple(pose))
        result = dict(key=key, intent=intent)
        outputs = []
        for arm in rng.permutation(["baseline", "plain", "reuse"]):
            start = perf_counter()
            if arm == "baseline":
                rehearse(action, pose, pose, reach)
            else:
                ears = hearing[arm]
                for chunk in np.split(wave, 12):
                    ears.append(chunk)
                ears.update((i + 1) * 0.24)
                proposed, _ = plan(
                    bank,
                    intent,
                    anchor,
                    pose,
                    pose,
                    reach,
                    0.95,
                    responsive=True,
                    stop=True,
                    template=action,
                    preflight=False,
                    crossing=True,
                    inflection=True,
                    recovery=args.recovery,
                )
                x, y, source, stages = validate(
                    proposed, pose, reach, np.tile(anchor, (3, 1)), reuse=arm == "reuse"
                )
                outputs.append((x, y, source))
                result[arm + "_checks"] = stages
            result[arm] = (perf_counter() - start) * 1000
        a, b = outputs
        if a[2] != b[2] or any(not np.array_equal(a[j], b[j]) for j in (0, 1)):
            raise ValueError("Different output for " + key)
        if i >= 12:
            for arm in ("plain", "reuse"):
                result[arm + "_delta"] = result[arm] - result["baseline"]
            result["saved"] = result["plain"] - result["reuse"]
            samples.append(result)
    record = dict(
        n=len(samples),
        recovery=args.recovery,
        tag=args.tag,
        timing_ms={
            k: stats([r[k] for r in samples])
            for k in (
                "baseline",
                "plain",
                "reuse",
                "plain_delta",
                "reuse_delta",
                "saved",
            )
        },
        **{k: sum(r["reuse_checks"][k] for r in samples) for k in ("hits", "misses")},
    )
    print(record)
    name = (
        "boxes-"
        + ("recovery" if args.recovery else "inflection")
        + "-"
        + args.tag
        + ".json"
    )
    (root / name).write_text(json.dumps(dict(record, measurements=samples), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    run(parser.parse_args())

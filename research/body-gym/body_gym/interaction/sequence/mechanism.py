"""Compare command braking with identical, previously recorded Gemma proposals.

This diagnostic replays decisions only up to an intervention. It isolates the
writer and does not replace the separate two-sided live-worker replays.
"""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from loopy.motion.body_policy import empty_plan
from loopy.motion.motion import antenna_step

from .moving import intervention
from .perform import Performer
from .rollout import ReplayWorker, Simulator
from .scenes import catalog


class Recorded(ReplayWorker):
    def __init__(self, item):
        super().__init__(None)
        self.actions = {e["t"]: e.get("proposed", e["action"]) for e in item["events"]}
        self.independent = {
            e["t"] for e in item["events"] if e.get("independent_clause")
        }

    def call(self, obs):
        self.independent_clause = self.driver.tick in self.independent
        if (
            self.driver.scene.cut is not None
            and self.driver.tick >= self.driver.scene.cut
        ):
            return empty_plan(9)
        return self.actions.get(self.driver.tick, empty_plan(9))


async def play(root, scene, archive, arm):
    extra = None if arm == "v62" else Performer(root, arm)
    driver = Simulator(Recorded(archive), scene, extra=extra, span=4 if extra else None)
    result = await driver.play()
    return result, np.array(driver.commands)


def braking(x, at):
    origin = x[at - 1]
    previous = x[at - 2]
    speed = (origin - previous) * 50
    pos = origin.copy()
    error = 0.0
    for row in x[at : at + 8]:
        before = pos.copy()
        for j, axis in ((4, "right"), (5, "left")):
            pos[j] = antenna_step(pos[j], speed[j], pos[j], 0.02, axis)
        speed = (pos - before) * 50
        error = max(error, float(np.max(abs(row - pos))))
    change = np.flatnonzero(np.max(abs(np.diff(x[at - 1 :], axis=0)), axis=1) > 1.0e-7)
    return dict(
        drift=float(abs(x[at:] - origin).max()),
        braking_error=error,
        still_after_ms=int(change[-1] + 1) * 20 if len(change) else 0,
    )


async def inspect(root, folder, source):
    torch.set_num_threads(1)
    selected = json.loads((source / "moving-v1/paired.json").read_bytes())
    lookup = {
        (panel, s.key): s
        for panel in ("fresh", "validation")
        for s in catalog(panel, source)
    }
    output = []
    for entry in selected:
        key = entry["key"]
        original = lookup[entry["panel"], key]
        archive = json.loads(
            (source / entry["panel"] / "v62" / (key + ".json")).read_bytes()
        )
        for arm in ("v62", "stoppable"):
            full, ref = await play(root, original, archive, arm)
            pair = intervention(full, ref)
            if pair is None:
                raise ValueError(f"No matched motion {key} / {arm}")
            at = pair[0]
            for mode in ("cut", "hold"):
                change = original.pair.copy()
                if mode == "cut":
                    change[at * 320 :, 1] = 0
                    scene = replace(original, pair=change, cut=at)
                else:
                    scene = replace(original, hold=(at, len(change) // 320 + 1))
                info, x = await play(root, scene, archive, arm)
                prefix = float(np.max(abs(x[:at] - ref[:at])))
                later = sum(
                    e["status"] == "admitted" and e["start"] >= at
                    for e in info["events"]
                )
                row = dict(
                    arm=arm,
                    case=mode,
                    id=key,
                    tick=at,
                    prefix=prefix,
                    later=later,
                    **braking(x, at),
                )
                output.append(row)
            print(
                arm,
                key,
                round(output[-1]["drift"], 5),
                round(output[-1]["braking_error"], 6),
                flush=True,
            )
    aggregate = {}
    for arm in ("v62", "stoppable"):
        sel = [r for r in output if r["arm"] == arm]
        aggregate[arm] = dict(
            n=len(sel),
            moved_after_stop=sum(r["drift"] > 1.0e-7 for r in sel),
            **{
                key: max(r[key] for r in sel)
                for key in (
                    "drift",
                    "braking_error",
                    "prefix",
                    "later",
                    "still_after_ms",
                )
            },
        )
    print(aggregate)
    (folder / "mechanism.json").write_text(
        json.dumps(dict(summary=aggregate, rows=output), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    args = p.parse_args()
    asyncio.run(inspect(args.root, args.root, args.source))

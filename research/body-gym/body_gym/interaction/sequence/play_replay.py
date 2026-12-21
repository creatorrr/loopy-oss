"""Replay fixed v62 replies through today's Play code, with no device or network I/O.

Same model decisions, including misses, on both sides. These are counterfactual
controller tests. A changed performance in a live session can affect later decisions.
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from .rollout import MAC, ReplayWorker, Simulator, serialize
from .scenes import catalog


class Recorded(ReplayWorker):
    checkpoint = MAC

    def __init__(self, record):
        super().__init__(None)
        self.actions = {e["t"]: e for e in record["events"]}
        self.extra_calls = []

    def call(self, obs):
        t = self.driver.tick
        if t not in self.actions:
            self.extra_calls.append(t)
            from loopy.motion.body_policy import empty_plan

            return empty_plan(9)
        action = self.actions[t]["action"]
        return action


def run(scene, record, mode):
    player = Recorded(record)
    sim = Simulator(
        player,
        scene,
        delay=record["delay"],
        quarter_second=record["cadence_ms"] == 250,
        speech_gestures=mode,
    )
    # Exercise the hardware writer-origin and retiming branch on a local fake host.
    sim.body.host.connection_mode = "network"
    data = asyncio.run(sim.play())
    data.update(
        forward="recorded",
        readout=record.get("readout", False),
        profile=sim.body.speech_gestures,
        played=sim.body.playful_admissions,
        extra_calls=player.extra_calls,
        continued=sim.body.speech_continuations,
        skipped_calls=sorted(set(player.actions) - {e["t"] for e in data["events"]}),
    )
    assert data["frames"] == record["frames"]
    return data, sim


def replay(root, panels, *, prefix="play", limit=None):
    for panel in panels:
        for i, scene in enumerate(catalog(panel, root, "v62")):
            if limit is not None and i >= limit:
                break
            path = root / panel / "v62" / (scene.key + ".json")
            record = json.loads(path.read_bytes())
            assert record["id"] == scene.key and record["target"] == scene.target
            for suffix, mode in [("original", "checkpoint"), ("brisk", "auto")]:
                folder = root / panel / (prefix + "-" + suffix)
                folder.mkdir(exist_ok=True, parents=True)
                out = folder / path.name
                data, sim = run(scene, record, mode)
                assert data["profile"] == (
                    "playful" if suffix == "brisk" else "checkpoint"
                )
                np.savez_compressed(
                    out.with_suffix(".npz"),
                    controls=sim.controls,
                    measured=sim.poses,
                    commands=sim.commands,
                )
                out.write_text(json.dumps(data, default=serialize, allow_nan=False))
                print(
                    panel,
                    scene.key,
                    mode,
                    data["played"],
                    len(data["extra_calls"]),
                    len(data["skipped_calls"]),
                    [
                        (
                            e["t"],
                            e["action"].get("playback_gesture"),
                            e["status"],
                            e.get("reason"),
                        )
                        for e in data["events"]
                        if e["status"] in ("admitted", "rejected")
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--panels", nargs="+", default=["generated-test", "generated-prospective"]
    )
    p.add_argument("--prefix", default="play")
    p.add_argument("--limit", type=int)
    replay(**vars(p.parse_args()))

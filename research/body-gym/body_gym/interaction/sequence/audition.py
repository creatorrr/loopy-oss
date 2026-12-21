"""Render a design change on recorded decisions. No new model inference or test scoring."""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import torch

from .mechanism import Recorded
from .perform import Performer
from .rollout import Simulator, serialize
from .scenes import catalog


async def run(root, panels, reference="phrasing", compare="inflection"):
    torch.set_num_threads(1)
    for panel in panels:
        out = root / panel / ("try-" + compare)
        out.mkdir(exist_ok=True, parents=True)
        for scene in catalog(panel, root):
            file = root / panel / reference / (scene.key + ".json")
            source = json.loads(file.read_bytes())
            old = np.load(file.with_suffix(".npz"))["commands"]
            for arm in (reference, compare):
                extra = Performer(root, arm)
                sim = Simulator(Recorded(source), scene, span=4, extra=extra)
                info = await sim.play()
                info["fixed_decisions"] = reference
                if arm == reference:
                    np.testing.assert_allclose(old, sim.commands, atol=1e-7, rtol=0)
                else:
                    np.savez_compressed(
                        out / (scene.key + ".npz"),
                        controls=sim.controls,
                        measured=sim.poses,
                        commands=sim.commands,
                    )
                    (out / file.name).write_text(
                        json.dumps(info, default=serialize, allow_nan=False)
                    )
            print(panel, scene.key, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("panels", nargs="+")
    p.add_argument("--reference", default="phrasing")
    p.add_argument("--compare", default="inflection")
    a = p.parse_args()
    asyncio.run(run(a.root, a.panels, a.reference, a.compare))

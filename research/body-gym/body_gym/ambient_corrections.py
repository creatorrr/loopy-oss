"""Collect verified quiet-look corrections from states reached by the student policy."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from pathlib import Path

import cv2
import numpy as np
from .actions import json_action
from .ambient import BODY, YAW, gaze_action
from .conversation import specification
from .conversation_corpus import verify
from .personas import PROFILES, world
from .style_bank import LIMIT, StyleBank, origin


def alternatives(row, state):
    other = np.array([1, 2, 4, 7, 8])
    start = origin(state)
    for gain, tempo in ((1.0, 1.0), (1.0, 1.5), (0.65, 1.3), (0.35, 1.4), (0.0, 1.5)):
        sample = dict(row)
        a = dict(row["action"])
        sample["action"] = a
        targets = np.array(a["target"])
        targets[:, other] *= gain
        # Coordinating torso and head reduces relative twist. Keep the original
        # body phrasing in the first two options.
        if gain < 1:
            targets[:, BODY] = (
                gain * targets[:, BODY]
                + (1 - gain) * targets[:, YAW] * LIMIT[YAW] / LIMIT[BODY] * 0.85
            )
        a["target"] = targets
        seconds = np.array(a["seconds"])
        seconds[:, 0] *= tempo
        a["seconds"] = seconds
        yield gaze_action(sample, state)
    # Use a settled absolute look taught by the same exemplar when its multi-
    # phase version cannot traverse from this pose within the time horizon.
    a = gaze_action(row, state)
    if a["count"]:
        final = a["count"] - 1
        for yaw in (0.9, 0.78, 0.66):
            result = {
                k: v.copy() if isinstance(v, np.ndarray) else v for k, v in a.items()
            }
            result["count"] = 1
            result["axes"][:] = 0
            result["target"][:] = 0
            result["seconds"][:] = 0
            result["axes"][0] = 1
            dest = start.copy()
            dest[other] = 0
            dest[YAW] = a["target"][final, YAW] * yaw
            dest[BODY] = dest[YAW] * LIMIT[YAW] / LIMIT[BODY] * 0.85
            dest[5:7] = a["target"][final, 5:7]
            result["target"][0] = dest
            result["seconds"][0] = [1.56, 0.08]
            yield result


def collect(job):
    cp, bakes, voices, profile, group, strength = job
    cv2.setNumThreads(1)
    bank = StyleBank(cp)
    # The source scene is a training-group scene. Training has different
    # initial headings, affect, perches and directions from the frozen suite.
    s = dict(specification(group, 0), profile=profile, exploration=strength)
    assert s["split"] == "train"
    sim = world(s, bakes, voices)
    sim.expose(0)
    rows = []
    for i in range(7):
        t = i * 150
        o = sim.observe(t)
        side = "positive" if (i + group) % 2 else "negative"
        kind = "ambient-" + side
        template = bank.sample(kind, o)
        state = list(astuple(sim.writer.measured))
        for rank, a in enumerate(alternatives(template, state)):
            if not a["count"]:
                continue
            try:
                admitted = verify(sim, a, t)
            except ValueError:
                continue
            sim.writer.submit(admitted)
            rows.append(
                dict(
                    kind="trained-" + side,
                    system=o["system"],
                    modes=o["modes"],
                    direction=0,
                    origin=origin(state).tolist(),
                    action=json_action(admitted),
                    rank=rank,
                )
            )
            break
        for j in range(150):
            sim.writer.step((t + j + 1) / 50)
            sim.pose_history.append(sim.writer.measured.body)
    return rows


def build(checkpoint, bakes, voices, output):
    jobs = [
        (checkpoint, bakes, voices, profile, g, strength)
        for profile in PROFILES
        for g in (144, 145, 146, 147, 148, 149)
        for strength in (0.25, 0.85)
    ]
    with ProcessPoolExecutor(16) as pool:
        rows = [r for group in pool.map(collect, jobs) for r in group]
    if len({(r["system"], r["kind"]) for r in rows}) != 2 * len(PROFILES):
        raise ValueError("incomplete personality or heading coverage")
    shutil.copytree(checkpoint, output)
    data = json.loads((checkpoint / "ambient.json").read_bytes())
    data["corrections"] = rows
    (output / "ambient.json").write_text(json.dumps(data, separators=(",", ":")))
    print(
        "admitted",
        len(rows),
        "of",
        7 * len(jobs),
        "adjusted",
        sum(r["rank"] > 0 for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "bakes", "voices", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    build(a.checkpoint, a.bakes, a.voices, a.output)

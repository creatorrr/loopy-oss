"""Isolate the natural-release handoff with the original worker replies.

Only a stale, in-flight post-quotation response can change. Re-simulate all
such candidates, and check that the first different decision is precisely
that admission. Use --all to also re-simulate every unaffected recording.
"""

import argparse
import asyncio
import json
import shutil
from pathlib import Path

import numpy as np

from loopy.motion.speech_motion import RESPONSES

from ..sequence.play_replay import Recorded
from ..sequence.rollout import Simulator
from .replay import save
from .report import COUNTS, accent
from .stimuli import panels


class Finish(Recorded):
    speech_director = True
    finish_response = True


def candidate(e):
    return e["status"] == "stale" and e["action"].get("playback_gesture") in RESPONSES


def evaluate(scene, path, dest, *, all_replays=False):
    record = json.loads(path.read_bytes())
    assert (
        record["director"]
        and record["id"] == scene.key
        and record["target"] == scene.target
    )
    starts = [e["t"] for e in record["events"] if candidate(e)]
    proof = dict(id=scene.key, considered=starts, changed=None)
    if not starts and not all_replays:
        dest.parent.mkdir(parents=True, exist_ok=True)
        for f in (path, path.with_suffix(".npz")):
            shutil.copyfile(f, dest.with_suffix(f.suffix))
        return proof
    worker = Finish(record)
    sim = Simulator(
        worker,
        scene,
        delay=record["delay"],
        quarter_second=record["cadence_ms"] == 250,
        speech_gestures="auto",
    )
    sim.body.host.connection_mode = "network"
    data = asyncio.run(sim.play())
    assert data["frames"] == record["frames"]
    data.update(
        director=True,
        finish_response=True,
        local=record["local"],
        model_path=record["model_path"],
        profile=sim.body.speech_gestures,
        continued=sim.body.speech_continuations,
        played=sim.body.playful_admissions,
        extra_calls=worker.extra_calls,
        skipped_calls=sorted(set(worker.actions) - {e["t"] for e in data["events"]}),
    )
    proof.update(extra=data["extra_calls"], skipped=data["skipped_calls"])
    cut = data["frames"]
    for a, b in zip(record["events"], data["events"], strict=False):
        if (a["t"], a["status"], accent(a)) != (b["t"], b["status"], accent(b)):
            assert (
                candidate(a)
                and a["t"] == b["t"]
                and accent(b) == a["action"]["playback_gesture"]
            ), (a, b)
            proof["changed"] = b["t"]
            cut = b["start"]
            break
    if proof["changed"] is None:
        assert len(record["events"]) == len(data["events"])
    with np.load(path.with_suffix(".npz")) as src:
        for name, x in (
            ("controls", sim.controls),
            ("commands", sim.commands),
            ("measured", sim.poses),
        ):
            np.testing.assert_allclose(
                np.asarray(x)[:cut],
                src[name][:cut],
                atol=1e-7,
                rtol=0,
                err_msg=f"{scene.key} {name}",
            )
    save(dest, data, sim)
    return proof


def run(root, previous, requested, all_replays=False):
    for panel in requested:
        rows = []
        source = root / "synthetic" / root.name
        if panel.startswith("generated") or panel.startswith("story"):
            source = previous
        for name, scene in panels(source, previous, [panel]):
            path = root / name / "aligned" / (scene.key + ".json")
            # The independent panel has its own live worker run under finished.
            target = "replayed" if panel == "curtain" else "finished"
            out = root / name / target / path.name
            proof = evaluate(scene, path, out, all_replays=all_replays)
            rows.append(proof)
            if proof["considered"]:
                print(proof, flush=True)
        assert len(rows) == COUNTS[panel]
        (root / name / "finish-proof.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--requested", nargs="+", default=list(COUNTS), choices=list(COUNTS))
    p.add_argument("--all", dest="all_replays", action="store_true")
    run(**vars(p.parse_args()))

"""End-to-end decisions on generated speech through the same policy worker.

The CUDA bridge serves only the verified synthetic panels. Trained readouts and
all replay control stay local, including preparation of sensor observations.
"""

import argparse
import asyncio
import json
from pathlib import Path

from ..panel import mac_worker
from ..sequence.forward import synthetic_worker
from ..sequence.rollout import MAC, ReplayWorker, Simulator
from .replay import beats, save
from .stimuli import REVIEW, panels


class TrainedWorker(ReplayWorker):
    checkpoint = MAC
    # Original decision-time comparison. The separate finish replay tests
    # how the arbiter treats a response already in flight at natural release.
    finish_response = False


def run(
    root,
    previous,
    host,
    director,
    gpu,
    requested,
    tag,
    review=False,
    delay=6,
    limit=None,
    local=False,
    finish=False,
):
    if bool(host) == local:
        raise ValueError("Choose a local worker or a CUDA host")
    own = {"encore", "audition", "answer", "forks", "finals", "curtain"}
    audition = bool(own.intersection(requested))
    if audition and len(requested) != 1 and not local:
        raise ValueError("Use separate audition runs over CUDA")
    source = root / "synthetic" / root.name if audition else previous
    if local:
        process = mac_worker(director=director)
    else:
        process = synthetic_worker(host, source, requested, gpu=gpu, director=director)
    with process as child:
        try:
            if child.stdout.readline() != b"READY\n":
                raise RuntimeError("Failed to start replay")
            worker = TrainedWorker(child)
            worker.speech_director = director
            worker.finish_response = finish
            k = 0
            for name, scene in panels(source, previous, requested):
                if review and scene.key not in REVIEW:
                    continue
                path = root / name / tag / (scene.key + ".json")
                if path.is_file() and path.with_suffix(".npz").is_file():
                    saved = json.loads(path.read_bytes())
                    if (
                        saved.get("director") != bool(director)
                        or saved["delay"] != delay
                        or saved.get("finish_response", False) != finish
                        or saved.get("local", False) != local
                        or saved.get("model_path", director) != director
                    ):
                        raise ValueError("Incompatible partial run")
                    continue
                sim = Simulator(worker, scene, delay=delay, speech_gestures="auto")
                sim.body.host.connection_mode = "network"
                result = asyncio.run(sim.play())
                result.update(
                    director=bool(director),
                    finish_response=finish,
                    local=local,
                    model_path=director,
                    profile=sim.body.speech_gestures,
                    continued=sim.body.speech_continuations,
                    played=sim.body.playful_admissions,
                )
                save(path, result, sim)
                print(
                    name,
                    scene.key,
                    scene.target,
                    beats(result),
                    [
                        (e["t"], e.get("reason"))
                        for e in result["events"]
                        if e["status"] == "rejected"
                    ],
                    flush=True,
                )
                k += 1
                if limit is not None and k >= limit:
                    break
        finally:
            child.stdin.close()
        if child.wait(timeout=45):
            raise RuntimeError("Simulator worker error")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--host")
    group.add_argument("--local", action="store_true")
    p.add_argument("--director")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--requested", nargs="+", required=True)
    p.add_argument("--tag", default="hybrid")
    p.add_argument("--finish", action="store_true")
    p.add_argument("--review", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--delay", type=int, default=6)
    run(**vars(p.parse_args()))

"""Exercise the actual Mac worker, with no robot, no network models and no CUDA bridge."""

import argparse
import asyncio
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np

from ..panel import mac_worker
from ..sequence.rollout import Simulator
from .replay import beats, save
from .report import semantic, stats
from .stimuli import REVIEW, panels
from .worker_play import TrainedWorker


class Measured(TrainedWorker):
    variable = False

    def call(self, obs):
        started = perf_counter()
        decision = super().call(obs)
        if self.variable:
            self.driver.delay = max(1, ceil((perf_counter() - started) * 50))
        return decision


def run(
    root,
    previous,
    director,
    *,
    timed_only=False,
    folder="mac",
    finish=False,
    include_endings=False,
):
    wanted = set(REVIEW) | {
        d["id"] for d in json.loads((root / "speech/key.json").read_bytes())
    }
    extra = ("finals", "curtain") if include_endings else ()
    if include_endings:
        for name in extra:
            wanted.update(p.stem for p in (root / name / "finished").glob("*.json"))
        if len(wanted) != 109:
            raise ValueError("Run both full ending panels before native comparisons")
    cases = {}
    for section, source in (
        (
            ("audition", "encore", "answer", "forks", *extra),
            root / "synthetic" / root.name,
        ),
        (("extras", "generated-test", "generated-prospective"), previous),
    ):
        for name, scene in panels(source, previous, section):
            if scene.key in wanted:
                cases[scene.key] = (name, scene)
    if set(cases) != wanted:
        raise ValueError("Incomplete panel")
    results = {}
    before = perf_counter()
    with mac_worker(director=director) as child:
        try:
            if child.stdout.readline() != b"READY\n":
                raise RuntimeError("Mac worker did not become ready")
            results["init_seconds"] = round(perf_counter() - before, 3)
            print("READY", results["init_seconds"], flush=True)
            worker = Measured(child)
            worker.speech_director = director
            worker.finish_response = finish
            for timed in (True,) if timed_only else (False, True):
                tag = folder + ("-timed" if timed else "-fixed")
                worker.variable = timed
                items = []
                times = []
                for key, (name, scene) in cases.items():
                    ref = "evidence-owner" if key in REVIEW else "evidence"
                    if finish and key not in REVIEW:
                        ref = "finished"
                    expected = json.loads(
                        (root / name / ref / (key + ".json")).read_bytes()
                    )
                    sim = Simulator(
                        worker,
                        scene,
                        delay=6,
                        quarter_second=timed,
                        speech_gestures="auto",
                    )
                    sim.body.host.connection_mode = "network"
                    record = asyncio.run(sim.play())
                    record.update(
                        director=bool(director),
                        finish_response=finish,
                        local=True,
                        model_path=str(director) if director else None,
                    )
                    out = root / name / tag / (key + ".json")
                    save(out, record, sim)
                    track = np.load(out.with_suffix(".npz"))["measured"]
                    old = np.load(root / name / ref / (key + ".npz"))["measured"]
                    same = np.array_equal(track, old)
                    error = float(abs(track[:, :6] - old[:, :6]).max())
                    diff = dict(
                        key=key,
                        expected=beats(expected),
                        observed=beats(record),
                        same_timeline=bool(same),
                        max_angle_delta=error,
                        same_gestures=[semantic(a) for t, a in beats(record)]
                        == [semantic(a) for t, a in beats(expected)],
                    )
                    times.extend(e["ms"] for e in record["events"])
                    items.append(diff)
                    print(
                        tag,
                        key,
                        diff["observed"],
                        diff["same_gestures"],
                        round(error, 2),
                        flush=True,
                    )
                results[tag] = dict(
                    cases=items,
                    worker_ms=stats(times),
                    long=sum(t > 1000 for t in times),
                    same_paths=sum(i["same_timeline"] for i in items),
                    same_gestures=sum(i["same_gestures"] for i in items),
                )
                print(
                    tag,
                    {k: v for k, v in results[tag].items() if k != "cases"},
                    flush=True,
                )
                (root / (folder + "-results.json")).write_text(
                    json.dumps(results, indent=2)
                )
        finally:
            child.stdin.close()
        if child.wait(timeout=45):
            raise RuntimeError("Mac worker error")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("director", type=Path, nargs="?")
    p.add_argument("--finish", action="store_true")
    p.add_argument("--include-endings", action="store_true")
    p.add_argument("--timed-only", action="store_true")
    p.add_argument("--folder", default="mac")
    run(**vars(p.parse_args()))

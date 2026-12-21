"""Replay the selected checkpoint's causal speech choices through the real arbiter.

The frozen stimulus cache includes all prior-action contexts. Only the actual
history at the current simulator tick is used. The 50 Hz loop stays local.
"""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from loopy.motion.body_policy import empty_plan

from ..sequence.play_replay import Recorded, run, serialize
from ..sequence.rollout import Simulator
from .decide import choose, context, eligible, packet
from .scripts import ACTIONS
from .stimuli import PANELS, REVIEW, panels, words


class Predictions:
    def __init__(self, folder, table):
        with np.load(folder / (table + ".npz"), allow_pickle=False) as data:
            if tuple(data["actions"].tolist()) != ACTIONS:
                raise ValueError("Mismatched vocabulary")
            self.lookup = {s: i for i, s in enumerate(data["texts"].tolist())}
            self.probs = tuple(data[k] for k in ("y", "role", "change"))
        if any(
            p.shape[:2] != (len(self.lookup), len(ACTIONS))
            or not np.isfinite(p).all()
            or not np.allclose(p.sum(-1), 1.0, atol=1e-5)
            for p in self.probs
        ):
            raise ValueError("Bad cached speech features")

    def read(self, obs):
        row = self.lookup[words(obs)]
        prior = context(obs)
        return tuple(p[row, prior] for p in self.probs)


class Acting(Recorded):
    chooses_narration = True

    def __init__(self, record, features):
        super().__init__(record)
        self.features = features
        self.choices = []

    def decide(self, obs):
        return choose(obs, self.features.read(obs))

    def call(self, obs):
        t = self.driver.tick
        if not obs.get("playback_turn"):
            # Keep the original off-speech and listener policy proposals.
            action = super().call(obs)
            if action.get("playback_gesture") or "celebration_phase" in action:
                return empty_plan(9)
            return action
        if not eligible(obs):
            return empty_plan(9)
        choice = self.decide(obs)
        event = dict(
            t=t, words=words(obs), prior=ACTIONS[context(obs)], **asdict(choice)
        )
        self.choices.append(event)
        if choice.action == "wait":
            return empty_plan(9)
        state = self.driver.w.motion
        if not state.speech_antennas_available(self.driver.now()):
            event["blocked"] = "ears"
            return empty_plan(9)
        action = packet(choice.action, state.pose)
        if action is None:
            event["blocked"] = "geometry"
            return empty_plan(9)
        return dict(
            action,
            playback_gesture=choice.action,
            playback_phrase=obs["playback_phrase"],
            playback_turn=obs["playback_turn"],
        )


def perform(scene, record, features, *, actor=Acting, mode="auto"):
    worker = actor(record, features)
    sim = Simulator(
        worker,
        scene,
        delay=record["delay"],
        quarter_second=record["cadence_ms"] == 250,
        speech_gestures=mode,
    )
    sim.body.host.connection_mode = "network"
    result = asyncio.run(sim.play())
    if result["frames"] != record["frames"] or sim.body.speech_gestures != "playful":
        raise ValueError("Incompatible replay clock or execution profile")
    result.update(
        choices=worker.choices,
        extra_calls=worker.extra_calls,
        profile=sim.body.speech_gestures,
        played=sim.body.playful_admissions,
        continued=sim.body.speech_continuations,
        skipped_calls=sorted(set(worker.actions) - {e["t"] for e in result["events"]}),
    )
    return result, sim


def save(path, data, sim):
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path.with_suffix(".npz"),
        controls=sim.controls,
        commands=sim.commands,
        measured=sim.poses,
    )
    path.write_text(json.dumps(data, default=serialize, allow_nan=False))


def beats(result):
    return [
        (
            round(e["start"] * 0.02, 3),
            e["action"].get("playback_gesture") or e.get("decision"),
        )
        for e in result["events"]
        if e["status"] == "admitted"
        and (
            e["action"].get("playback_gesture")
            or e.get("decision") in ("quotation", "double-take")
        )
    ]


def first(
    root, previous, requested, review=False, tag="actor", arm=None, run_baseline=True
):
    info = json.loads((root / "selected.json").read_bytes())
    model = info["chosen"][arm] if arm else info["winner"]
    tables = {}
    for panel, scene in panels(root, previous, requested):
        if review and scene.key not in REVIEW:
            continue
        table = {"audition": "fresh", "encore": "encore"}.get(panel, "prefixes")
        if table not in tables:
            tables[table] = Predictions(root / model, table)
        original = (
            root / "synthetic" / root.name
            if panel in ("audition", "encore")
            else previous
        )
        path = original / panel / "v62" / (scene.key + ".json")
        record = json.loads(path.read_bytes())
        if record["id"] != scene.key or record["target"] != scene.target:
            raise ValueError("wrong source")
        folder = root / panel
        old = folder / "playful" / path.name
        if run_baseline:
            base, ref = run(scene, record, "auto")
            save(old, base, ref)
        else:
            base = json.loads(old.read_bytes())
        data, sim = perform(scene, record, tables[table])
        data.update(model=model)
        save(folder / tag / path.name, data, sim)
        print(
            panel,
            scene.key,
            scene.target,
            beats(base),
            beats(data),
            [
                (e["t"], e.get("reason"))
                for e in data["events"]
                if e["status"] == "rejected"
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--requested", nargs="+", default=PANELS)
    p.add_argument("--review", action="store_true")
    p.add_argument("--tag", default="actor")
    p.add_argument("--arm")
    p.add_argument("--no-baseline", dest="run_baseline", action="store_false")
    first(**vars(p.parse_args()))

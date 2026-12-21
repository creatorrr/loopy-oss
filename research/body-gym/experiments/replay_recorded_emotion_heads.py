"""Rehearse held-out SFT decisions from the exact state at each sampled observation."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from body_gym.policy import Policy, actions_from
from body_gym.train_conversation import observations
from body_gym.waypoint_timing import fit_packet_time

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.generated import validate_path
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck


def rejection(action, pose):
    try:
        samples, _ = decode_plan(action, pose, pose, ConversationalGoals)
        validate_path(samples, pose, WriterCheck(), {})
    except ValueError as exc:
        return str(exc).splitlines()[0]
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--new-context", action="store_true")
    a = p.parse_args()
    inputs = json.loads((a.work / "inputs.json").read_bytes())
    sources = ["core", "recordings"]
    if a.new_context:
        inputs["new-context"] = (a.work / "new-context-input.txt").read_text()
        sources.append("new-context")
    weights = {"frozen": Path(inputs["checkpoint"]) / "conversation.pt"}
    weights.update({p.stem: p for p in a.work.glob("*-*.pt")})
    heads = {}
    for name, path in weights.items():
        state = torch.load(path, weights_only=True, map_location="cpu")
        dim, width = state["0.weight"].shape
        head = torch.nn.Sequential(
            torch.nn.Linear(width, dim),
            torch.nn.LayerNorm(dim),
            torch.nn.SiLU(),
            torch.nn.Linear(dim, state["3.weight"].shape[0]),
        )
        head.load_state_dict(state)
        heads[name] = head.eval()
    out = {}
    torch.set_num_threads(2)
    with torch.no_grad():
        for source in sources:
            paths = sorted((Path(inputs[source]) / "test").glob("*/episode.json"))
            if source == "core":
                paths = random.Random(62101 + 24).sample(paths, 24)
            by_family = {}
            for i, path in enumerate(paths):
                episode = json.loads(path.read_bytes())
                family = episode.get("source", episode["family"])
                counts = by_family.setdefault(
                    family, {name: Counter() for name in heads}
                )
                cached = torch.load(
                    a.work / "features" / source / "test" / (path.parent.name + ".pt"),
                    weights_only=True,
                )
                pairs = list(observations([path], True, random.Random(731 + i), 8))
                assert [y for _, y in pairs] == cached["y"]
                for name, head in heads.items():
                    actions = actions_from(Policy.unpack(head(cached["x"])))
                    for (obs, target), action in zip(pairs, actions, strict=True):
                        truth = "positive" if target["count"] else "continue"
                        counts[name][truth + "_rows"] += 1
                        if not action["count"]:
                            continue
                        counts[name][truth + "_proposed"] += 1
                        pose = Pose(*obs["state"])
                        reason = rejection(action, pose)
                        if reason is None:
                            counts[name][truth + "_admitted"] += 1
                        else:
                            counts[name][truth + "_rejected_" + reason] += 1
                            timed = fit_packet_time(action, pose)
                            if timed is not None and rejection(timed, pose) is None:
                                counts[name][truth + "_recovered_by_retiming"] += 1
            out[source] = {
                name: sum((c[name] for c in by_family.values()), Counter())
                for name in heads
            }
            out[source + "_by_family"] = by_family
    (a.work / "writer-replay.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

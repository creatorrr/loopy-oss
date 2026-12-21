"""Paired action/latency deltas, with independent SDK rehearsal of changed proposals."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from body_gym.controller import Writer

from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals


def json_load(path):
    return json.loads(path.read_text())


def metrics(times):
    if not len(times):
        return {}
    return {
        key: float(np.percentile(times, q) * 1000)
        for key, q in (("median_ms", 50), ("p95_ms", 95))
    }


def active(action):
    n = action["count"]
    axes = np.asarray(action["axes"])[:n]
    target = np.asarray(action["target"])[:n]
    return n, axes, axes * target, np.asarray(action["seconds"])[:n]


def rehearse(pose, action):
    writer = Writer(asdict(Pose(*pose)), goal_type=ConversationalGoals)
    for tick in range(30):
        writer.step(tick / 50)
    writer.submit(action)
    return np.stack([writer.step(1 + tick / 50) for tick in range(110)])


def score(folder):
    results = {}
    for path in sorted(folder.glob("*-outputs.json")):
        block, fmt, _ = path.name.split("-")
        ref_block = "b" if block == "prod" else block
        base = folder / f"{ref_block}-bf16-outputs.json"
        if not base.exists():
            continue
        rows, reference = json_load(path), json_load(base)
        memory = json_load(folder / f"{block}-{fmt}-memory.json")
        forwards = memory.pop("forwards_per_input", [])
        assert [r["input"] for r in rows] == [r["input"] for r in reference]
        times = np.array([r["time"] for r in rows])
        calls = np.asarray(forwards)
        data = dict(
            metrics(times),
            memory=memory,
            decisions=len(rows),
            changed=[],
            active=0,
            matched_count=0,
            matched_axes=0,
            matched_cues=0,
            active_in_reference=0,
            with_backbone=metrics(times[1:][calls[1:] > 0])
            if len(calls) == len(times)
            else {},
            backbone_requests=int(sum(calls[1:] > 0)) if len(calls) else None,
        )
        for r, ref in zip(rows, reference, strict=True):
            a, b = r["result"], ref["result"]
            n, axes, target, seconds = active(a)
            m, baxes, btarget, bseconds = active(b)
            data["active"] += n > 0
            data["active_in_reference"] += m > 0
            data["matched_count"] += n == m
            same_axes = n == m and np.array_equal(axes, baxes)
            data["matched_axes"] += same_axes
            keys = set(a) | set(b)
            same_cue = all(
                a.get(k) == b.get(k)
                for k in keys - {"count", "axes", "target", "seconds"}
            )
            data["matched_cues"] += same_cue
            if (
                same_axes
                and same_cue
                and np.allclose(target, btarget, atol=1e-5)
                and np.allclose(seconds, bseconds, atol=1e-5)
            ):
                continue
            changed = dict(
                input=r["input"], count=[m, n], same_axes=same_axes, same_cue=same_cue
            )
            with np.load(folder / "inputs" / r["input"]) as f:
                pose = json.loads(str(f["metadata"]))["state"]
            try:
                delta = abs(rehearse(pose, a) - rehearse(pose, b))
                changed["max_head_deg"] = float(delta[:, :3].max())
                changed["max_body_deg"] = float(delta[:, 3].max())
                changed["max_antenna_deg"] = float(delta[:, 4:6].max())
                changed["max_translation_mm"] = float(delta[:, 6:].max() * 1000)
            except ValueError as exc:
                changed["rehearsal_error"] = str(exc)
            data["changed"].append(changed)
        hidden = folder / f"hidden-{fmt}.npz"
        if block == "b" and hidden.exists() and (folder / "hidden-bf16.npz").exists():
            with np.load(hidden) as current, np.load(folder / "hidden-bf16.npz") as ref:
                data["hidden_cosine"] = {
                    k: float(
                        current[k]
                        @ ref[k]
                        / (np.linalg.norm(current[k]) * np.linalg.norm(ref[k]))
                    )
                    for k in ref.files
                }
        results[f"{block}-{fmt}"] = data
    (folder / "precision-results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    score(p.parse_args().folder)

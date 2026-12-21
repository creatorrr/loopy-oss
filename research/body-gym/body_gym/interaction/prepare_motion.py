"""Derive pose-only conditioning and reference targets. Never serialize speech or video."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from body_gym.recorded_emotions import REQUESTS, source_phrase

from .shape import SCALE, inputs, mirror, resample


def public_curve(p):
    _, _, span = source_phrase(p)
    d = json.loads(p.read_bytes())
    t = np.array(d["time"])
    frames = d["set_target_data"]
    h = np.stack([r["head"] for r in frames])
    y = np.column_stack(
        (
            np.rad2deg(
                np.unwrap(Rotation.from_matrix(h[:, :3, :3]).as_euler("xyz"), axis=0)
            ),
            np.rad2deg(np.unwrap([r["body_yaw"] for r in frames])),
            np.rad2deg([r["antennas"] for r in frames]),
            h[:, :3, 3],
        )
    )
    keep = np.r_[np.diff(t) > 0, True]
    g = np.linspace(*span, int(round(50 * (span[1] - span[0]))) + 1)
    return np.column_stack([np.interp(g, t[keep], col[keep]) for col in y.T])


def build(base, out, shortlist):
    manifest = []
    xs = []
    ys = []
    priors = []
    rng = np.random.default_rng(731)

    def add(tag, split, style, y, v=None, copies=1):
        if not np.isfinite(y).all() or len(y) < 16:
            return
        seq = resample(y)
        if np.max(np.ptp(seq, axis=0) / SCALE) < 0.06:
            return
        for k in range(copies):
            delta = seq - seq[0]
            origin = seq[0]
            vel = v if v is not None else np.zeros(9)
            duration = min(2.0, (len(y) - 1) / 50)
            if k:
                if k % 2:
                    delta = mirror(delta)
                    vel = mirror(vel)
                    origin = mirror(origin)
                origin = origin + SCALE * rng.uniform(-0.14, 0.14, 9)
                delta = delta * rng.uniform(0.50, 1.1)
                duration = np.clip(duration * rng.uniform(0.75, 1.2), 0.40, 2.0)
            x, prior, size = inputs(origin + delta, vel, duration, style)
            target = delta / SCALE / size
            if np.max(abs(target)) > 3.5:
                continue
            xs.append(x)
            ys.append(target)
            priors.append(prior)
            manifest.append(dict(source=tag, split=split, style=style, variant=k))

    for p in sorted(
        (base / "loopy-joy-movement-v29/rehearsed-motion-corpus").glob("*.npz")
    ):
        spec = json.loads(p.with_suffix(".json").read_bytes())
        y = np.load(p)["writer_pose"]
        split = {"hop": "dev", "enthusiastic1": "test"}.get(spec["family"], "train")
        for i, j in zip(
            spec["phase_ticks"], [*spec["phase_ticks"][1:], len(y)], strict=True
        ):
            add(
                "joy/" + p.stem,
                split,
                "joy",
                y[i:j],
                (y[i] - y[max(0, i - 1)]) * 50,
                3 if split == "train" else 1,
            )
    for p in sorted(
        (base / "body-gym-conversation-v1/dataset/corpus/train").glob("*/episode.json")
    ):
        record = json.loads(p.read_bytes())
        y = np.load(p.parent / "measured.npy")
        for s in record["steps"]:
            a = s["action"]
            if not a["count"]:
                continue
            i = s["tick"]
            end = i + round(50 * np.sum(a["seconds"])) + 1
            add(
                "gym/" + p.parent.name,
                "train",
                "other",
                y[i:end],
                (y[i] - y[max(0, i - 1)]) * 50,
                2,
            )
    files = [
        base / "loopy-new-emotions-v61/source" / (name + ".json") for name in REQUESTS
    ]
    files.extend(sorted((shortlist / "sources").glob("*.json")))
    checks = {}
    for p in files:
        name = p.stem
        checks[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        y = public_curve(p)
        y = y - y[0] + np.array([0, 0, 0, 0, -10, 10, 0, 0, 0])
        split = REQUESTS.get(name, ("train",))[0].replace("validation", "dev")
        style = (
            "nod"
            if "nod" in name
            else "turn"
            if "looking" in name
            else "rest"
            if "breathing" in name or name == "chill"
            else "shake"
            if name == "no-way"
            else "surprise"
            if name in ("surprise", "pick-a-boo")
            else "joy"
            if name == "hello"
            else "listen"
        )
        add("public/" + name, split, style, y, copies=48 if split == "train" else 8)
    print(Counter((r["split"], r["source"].split("/")[0]) for r in manifest))
    assert all(
        len({r["split"] for r in manifest if r["source"] == s}) == 1
        for s in set(r["source"] for r in manifest)
    )
    np.savez_compressed(
        out / "motion.npz",
        x=np.array(xs, np.float32),
        prior=np.array(priors, np.float32),
        y=np.array(ys, np.float32),
        split=np.array([r["split"] for r in manifest]),
    )
    (out / "motion.json").write_text(
        json.dumps(dict(sources=checks, examples=manifest))
    )


if __name__ == "__main__":
    out, shortlist = map(Path, sys.argv[1:])
    build(Path.home() / "loopy-data/experiments", out, shortlist)

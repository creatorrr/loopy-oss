"""Verify split integrity, causal frame references and writer receipts; export a benchmark fixture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .corpus import SPLITS, restore
from .scene import room_splits


def audit(root):
    catalog = room_splits(root)
    result = {}
    for split, (first, count) in SPLITS.items():
        expected = set(range(first, first + count))
        families = {}
        rooms = set()
        frames = steps = 0
        trace = hashlib.sha256()
        for path in sorted((root / split).glob("*/episode.json")):
            payload = path.read_bytes()
            trace.update(payload)
            ep = json.loads(payload)
            expected.remove(ep["seed"])
            assert ep["split"] == split
            rooms.add(ep["room"])
            families[ep["family"]] = families.get(ep["family"], 0) + 1
            files = {int(p.stem) for p in path.parent.glob("*.png")}
            frames += len(files)
            for row in ep["steps"]:
                o = row["observation"]
                stamps = [t for t in o["exposure"] if t >= 0]
                assert (
                    len(stamps) > 0
                    and stamps == sorted(stamps)
                    and max(stamps) <= o["time"][0] + 1e-6
                )
                assert all(round(t * 50) in files for t in stamps)
                assert o["issued"][0] <= o["time"][0] and not row["receipt"]["invalid"]
                assert np.isfinite(row["receipt"]["measured"]).all()
                steps += 1
        assert not expected and rooms == set(
            catalog["train" if split == "pilot" else split]
        )
        result[split] = dict(
            episodes=count,
            steps=steps,
            frames=frames,
            rooms=sorted(rooms),
            families=families,
            manifest_sha256=trace.hexdigest(),
            seed_start=first,
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "splits.json").write_text(json.dumps(audit(args.episodes), indent=2))
    path = args.episodes / "test" / "30006"
    row = json.loads((path / "episode.json").read_text())["steps"][7]
    _, waveform = wavfile.read(path / "audio.wav")
    obs = restore(path, row["observation"], waveform)
    np.savez_compressed(args.out / "bench.npz", rgb=obs["rgb"], audio=obs["audio"])
    (args.out / "bench.json").write_text(json.dumps(row["observation"]))

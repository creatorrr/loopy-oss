"""Use the first pilot's train, development and test masks and add an independent transfer split."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

if __package__:
    from ..acoustic import targets
    from ..prepare_audio import detect
    from .frontend import BLOCK, History, Streaming
else:
    from acoustic import targets
    from frontend import BLOCK, History, Streaming
    from prepare_audio import detect

MEETINGS = ("ES2004a", "ES2008a", "IS1002b", "IS1005a", "TS3004a", "TS3007a")
BASE = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"


def build(entry):
    x, v = detect(entry)
    h = History()
    features = np.vstack(
        [
            h.update(x[i : i + BLOCK * 384], v[i // 320 : i // 320 + 5 * 384])
            for i in range(0, len(x), BLOCK * 384)
        ]
    )
    orig = np.load(Path("features") / (entry["key"] + ".npy"))
    assert np.array_equal(v.reshape(-1, 5, 2).transpose(0, 2, 1), features[:, :, :5])
    y = orig[:, :, 30:].transpose(1, 0, 2).reshape(len(orig[0]), 2, 4, 6)
    assert np.array_equal(y[:, 0], targets(v)[:-30])
    emit(entry, features[:-30], y, orig[0, :, 28:30])
    return entry


def emit(entry, x, y, energy):
    if not np.isfinite(x).all() or len(x) != len(y):
        raise ValueError(entry["key"])
    np.savez(Path("matrix") / (entry["key"] + ".npz"), x=x, y=y, energy=energy)
    print(entry["key"], entry["split"], x.shape, flush=True)


def meeting(name):
    paths = []
    for i in range(4):
        file = f"{name}.Headset-{i}.wav"
        path = Path("ami") / file
        url = f"{BASE}/{name}/audio/{file}"
        if not path.is_file():
            partial = path.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--limit-rate",
                    "6M",
                    "--max-time",
                    "300",
                    "-o",
                    str(partial),
                    url,
                ],
                check=True,
            )
            partial.replace(path)
        with path.open("rb") as f:
            paths.append(
                dict(url=url, sha256=hashlib.file_digest(f, "sha256").hexdigest())
            )
    raw = [wavfile.read(Path("ami") / Path(p["url"]).name) for p in paths]
    assert all(sr == 16000 and x.ndim == 1 and x.dtype == np.int16 for sr, x in raw)
    n = min(16000 * 900, min(len(x) for _, x in raw)) // BLOCK * BLOCK
    waves = np.stack([x[:n] for _, x in raw])
    audio = np.column_stack((waves[0], np.rint(waves[1:].mean(0)).astype(np.int16)))
    stream = Streaming()
    features = np.vstack(
        [
            stream.push(audio[i : i + BLOCK * 384])
            for i in range(0, len(audio), BLOCK * 384)
        ]
    )
    v = features[:, :, :5].transpose(0, 2, 1).reshape(-1, 2).astype(bool)
    y = np.stack([targets(v), targets(v[:, ::-1])], axis=1)
    fraction = (
        np.sqrt(
            np.mean(
                (audio.astype(np.float32).reshape(-1, 5, 320, 2) / 32768) ** 2, axis=2
            )
        )
        > 0.006
    ).mean(1)
    entry = dict(
        key=name, split="transfer", source="ami", seconds=n / 16000, files=paths
    )
    emit(entry, features[:-30], y[:-30], fraction[:-30])
    return entry


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transfer", action="store_true")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    Path("matrix").mkdir(exist_ok=True)
    if args.transfer:
        Path("ami").mkdir(exist_ok=True)
        rows = [meeting(name) for name in MEETINGS]
    else:
        with ProcessPoolExecutor(10) as pool:
            rows = list(pool.map(build, json.loads(Path("splits.json").read_bytes())))
    args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

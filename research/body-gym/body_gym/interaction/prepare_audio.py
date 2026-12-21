"""Build speaker-disjoint splits and two causal views of every recording."""

import csv
import hashlib
import json
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import webrtcvad

if __package__:
    from .acoustic import features, targets
else:
    from acoustic import features, targets


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()[:16]


def index():
    root = Path("audio")
    records = []
    for r in map(json.loads, (root / "hive/metadata.jsonl").read_text().splitlines()):
        records.append(
            ("hive", r["file_name"], [s["speaker_id"] for s in r["speakers"]])
        )
    with (root / "perit/metadata.csv").open() as f:
        for r in csv.DictReader(f):
            records.append(("perit", r["file_name"], [r["agent"], r["customer"]]))
    for path in sorted((root / "yap").glob("shard-*.tar")):
        with tarfile.open(path) as tar:
            for obj in tar:
                if not obj.isfile():
                    continue
                stem, kind = obj.name.split(".", 1)
                if not stem.isalnum() and not stem.replace("_", "").isalnum():
                    raise ValueError(obj.name)
                if kind == "json":
                    d = json.load(tar.extractfile(obj))
                    records.append(
                        ("yap", stem, [r["speaker_id"] for r in d["speakers"].values()])
                    )
                if kind in ("a.flac", "b.flac"):
                    (path.parent / obj.name).write_bytes(tar.extractfile(obj).read())
    assert len(records) == 97
    groups = []
    for source, k, persons in sorted(records):
        ids = {digest(source + ":" + str(i)) for i in persons}
        if len(ids) != 2:
            raise ValueError((source, k))
        common = [g for g in groups if g[0] & ids]
        rows = [dict(source=source, name=k, persons=sorted(ids))]
        for g in common:
            ids.update(g[0])
            rows += g[1]
            groups.remove(g)
        groups.append((ids, rows))
    out = []
    for source in sorted({g[1][0]["source"] for g in groups}):
        buckets = [g for g in groups if g[1][0]["source"] == source]
        buckets.sort(key=lambda g: (-len(g[1]), sorted(g[0])))
        total = sum(len(g[1]) for g in buckets)
        sizes = np.zeros(3)
        for _, rows in buckets:
            j = int(np.argmax(np.array([0.70, 0.15, 0.15]) * total - sizes))
            sizes[j] += len(rows)
            for row in rows:
                out.append(dict(row, split=["train", "dev", "test"][j]))
        print(source, sizes, flush=True)
    for a in out:
        assert all(
            a["split"] == b["split"] or not set(a["persons"]) & set(b["persons"])
            for b in out
        )
    return out


def decode(path, n):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-",
        ]
    )
    return np.frombuffer(raw, "<i2").reshape(-1, n)


def detect(row):
    folder = Path("audio", row["source"])
    if row["source"] == "yap":
        channels = [
            decode(folder / (row["name"] + f".{c}.flac"), 1) for c in ("a", "b")
        ]
        audio = np.column_stack([x[: min(map(len, channels))] for x in channels])
    else:
        path = folder / row["name"]
        count = int(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-loglevel",
                    "error",
                    "-show_entries",
                    "stream=channels",
                    "-of",
                    "csv=p=0",
                    str(path),
                ]
            )
        )
        if count != 2:
            raise ValueError("non-stereo source " + str(path))
        audio = decode(path, 2)
    audio = audio[: len(audio) // 1600 * 1600]
    vad = []
    for col in audio.T:
        detector = webrtcvad.Vad(2)
        vad.append(
            np.array(
                [
                    detector.is_speech(buf.tobytes(), 16000)
                    for buf in col.reshape(-1, 320)
                ]
            )
        )
    return audio, np.column_stack(vad)


def prepare(row):
    audio, v = detect(row)
    rows = []
    for view in (0, 1):
        x = audio[:, :: 1 if not view else -1]
        f = np.vstack(
            [
                features(x[i : i + 1600 * 500].astype(np.float32) / 32768)
                for i in range(0, len(x), 1600 * 500)
            ]
        )
        y = targets(v[:, :: 1 if not view else -1])
        # Omit the final three seconds for future silence and backchannel confirmation.
        rows.append(np.c_[f[:-30], y[:-30].reshape(len(f) - 30, -1)])
    key = digest(row["source"] + row["name"])
    np.save(Path("features", key + ".npy"), np.stack(rows))
    return dict(row, key=key, seconds=len(audio) / 16000, activity=v.mean(0).tolist())


if __name__ == "__main__":
    Path("features").mkdir(exist_ok=True)
    records = index()
    with ProcessPoolExecutor(12) as p:
        rows = list(p.map(prepare, records))
    Path("splits.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("seconds", sum(r["seconds"] for r in rows))

"""Audio-only additional training and disjoint AMI transfer data for a frozen comparison."""

import argparse
import concurrent.futures as futures
import hashlib
import io
import json
from pathlib import Path
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

import numpy as np

if __package__:
    from ..acoustic import targets
    from .frontend import BLOCK, Streaming
else:
    from acoustic import targets
    from frontend import BLOCK, Streaming

HOLDOUT = ("IB4003", "IN1008", "EN2001b", "EN2002a", "EN2004a", "EN2005a", "EN2006a")


def external(out):
    from ami_laughter import ARCHIVE, annotations
    from make_audio import MEETINGS, meeting

    with ZipFile(Path(ARCHIVE).name) as z:
        old = {r["name"] for r in annotations(z)} | set(MEETINGS)
        rows = fromstring(z.read("corpusResources/meetings.xml"))
        speakers = {
            m.get("observation"): {
                s.get("global_name") for s in m if s.tag == "speaker"
            }
            for m in rows
        }
    used = {s for r in old for s in speakers[r]}
    for name in HOLDOUT:
        ids = speakers[name]
        if len(ids) != 4 or None in ids or ids & used:
            raise ValueError("Expected a disjoint four-person group")
        used.update(ids)
    with futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(meeting, HOLDOUT))
    for r in results:
        r["split"] = "external"
    (out / "external.json").write_text(json.dumps(results, indent=2))


def arrays(x):
    x = x[: len(x) // BLOCK * BLOCK]
    if x.shape[1:] != (2,) or x.dtype != np.int16 or len(x) < 111 * BLOCK:
        raise ValueError("Invalid stereo")
    h = Streaming()
    f = h.push(x)
    v = f[:, :, :5].transpose(0, 2, 1).reshape(-1, 2).astype(bool)
    y = np.stack([targets(v), targets(v[:, ::-1])], axis=1)
    frac = (
        np.sqrt(
            np.mean((x.astype(np.float32).reshape(-1, 5, 320, 2) / 32768) ** 2, axis=2)
        )
        > 0.006
    ).mean(1)
    return dict(x=f[:-30], y=y[:-30], energy=frac[:-30])


def shard(r):
    import pyarrow.parquet as pq
    import soundfile as sf

    path = Path("emilia") / Path(r["path"]).name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != r["sha256"]:
            raise ValueError("Invalid digest")
    result = []
    names = [
        "session_id",
        "parent_session_id",
        "original_session_id",
        "duration_samples",
        "sample_rate_hz",
        "audio",
        "timing_status",
        "language",
    ]
    for b in pq.ParquetFile(path).iter_batches(batch_size=4, columns=names):
        for row in b.to_pylist():
            if row["language"] != "en" or row["timing_status"] != "training_aligned":
                raise ValueError("Unexpected data")
            x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
            if (
                sr != 16000
                or row["sample_rate_hz"] != sr
                or len(x) != row["duration_samples"]
            ):
                raise ValueError("Unexpected clock")
            if len(x) < 111 * BLOCK:
                raise ValueError("Short conversation")
            k = "em-" + row["session_id"]
            matrix = Path("matrix") / (k + ".npz")
            if not matrix.is_file():
                np.savez(matrix, **arrays(x))
            pcm = Path("emilia/pcm") / (k + ".npy")
            if not pcm.is_file():
                np.save(pcm, x)
            result.append(
                dict(
                    key=k,
                    source="emilia",
                    split="aux",
                    seconds=len(x) / sr,
                    parent=row["parent_session_id"],
                    original=row["original_session_id"],
                    file=r["path"],
                )
            )
    print(path, len(result), flush=True)
    return result


def synthetic(out):
    files = json.loads((out / "sources.json").read_bytes())["files"]
    if len(files) != 16:
        raise ValueError("Incomplete download")
    Path("emilia/pcm").mkdir(exist_ok=True)
    with futures.ProcessPoolExecutor(8) as pool:
        records = [r for block in pool.map(shard, files) for r in block]
    if len(set(r["key"] for r in records)) != len(records):
        raise ValueError("Duplicate session")
    print(
        len(records),
        sum(r["seconds"] for r in records) / 3600,
        len(set(r["parent"] for r in records)),
        len(set(r["original"] for r in records)),
    )
    (out / "aux.json").write_text(json.dumps(records, indent=2))


def encode_all(args):
    import time

    from codec import audio, extract
    from transformers import MimiModel

    files = json.loads((args.out / (args.mode + ".json")).read_bytes())
    model = (
        MimiModel.from_pretrained(
            "mimi", local_files_only=True, attn_implementation="sdpa"
        )
        .eval()
        .encoder.cuda()
    )
    start = time.monotonic()
    for j, r in enumerate(files[args.rank :: args.jobs]):
        dest = Path("coded") / (r["key"] + ".npy")
        if dest.exists():
            continue
        x = (
            np.load(Path("emilia/pcm") / dest.name)
            if r["source"] == "emilia"
            else audio(r)
        )
        with np.load(Path("matrix") / dest.with_suffix(".npz").name) as data:
            n = len(data["x"])
        np.save(dest, extract(model, x, n))
        if j % 10 == 0:
            print(j, r["key"], round(time.monotonic() - start, 2), flush=True)
    print("ok", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=("external", "aux"))
    p.add_argument("--encode", action="store_true")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if args.encode:
        encode_all(args)
    elif args.mode == "external":
        external(args.out)
    else:
        synthetic(args.out)

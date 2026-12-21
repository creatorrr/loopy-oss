"""Select intact English QA shards by public parquet footer, before looking at outcomes."""

import argparse
import concurrent.futures as futures
import hashlib
import io
import json
import subprocess
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq

REPO = "AmphionLive/EmiliaDuplex"
REVISION = "ac3e8aa9ee7166fe6e4cf2bd82290da23481e8fe"
HUB = "https://huggingface.co"
LOCAL = Path("emilia")


def fetch(url, *options):
    return subprocess.check_output(
        ["curl", "--retry", "3", "--max-time", "120", "-fsSL", *options, url]
    )


def index(split):
    url = f"{HUB}/api/datasets/{REPO}/tree/{REVISION}/{split}/qa/p000?limit=1000"
    return [
        dict(path=r["path"], size=r["size"], sha256=r["lfs"]["oid"])
        for r in json.loads(fetch(url))
    ]


def resolve(r):
    return f"{HUB}/datasets/{REPO}/resolve/{REVISION}/" + quote(r["path"])


def examine(r):
    chunk = fetch(resolve(r), "--range", f"{r['size'] - 196608}-")
    if chunk[-4:] != b"PAR1":
        raise ValueError(r["path"])
    size = int.from_bytes(chunk[-8:-4], "little") + 8
    if size > len(chunk):
        chunk = fetch(resolve(r), "--range", f"{r['size'] - size}-")
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + chunk[-size:]))
    info = dict(r, rows=meta.num_rows)
    for j in range(meta.num_row_groups):
        for i in range(meta.num_columns):
            col = meta.row_group(j).column(i)
            name = col.path_in_schema
            if name in ("language", "timing_status", "source_family"):
                span = info.get(name, [])
                stats = col.statistics
                info[name] = sorted(set(span + [stats.min, stats.max]))
    return info


def download(r):
    path = LOCAL / Path(r["path"]).name
    if not path.exists():
        tmp = path.with_suffix(".part")
        fetch(resolve(r), "--output", str(tmp))
        if hashlib.file_digest(tmp.open("rb"), "sha256").hexdigest() != r["sha256"]:
            raise ValueError(r["path"])
        tmp.replace(path)
    elif hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != r["sha256"]:
        raise ValueError(r["path"])
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("data", "validation"))
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    LOCAL.mkdir(exist_ok=True)
    pool = index(args.split)
    selected = [pool[i] for i in args.indices if i < len(pool)]
    with futures.ThreadPoolExecutor(4) as e:
        rows = []
        for r in e.map(examine, selected):
            print(
                Path(r["path"]).name,
                r["rows"],
                r["language"],
                r["source_family"][:2],
                r["timing_status"],
                flush=True,
            )
            if r["language"] == ["en"] and r["timing_status"] == ["training_aligned"]:
                rows.append(r)
        if args.out is not None:
            args.out.write_text(
                json.dumps(dict(dataset=REPO, revision=REVISION, files=rows), indent=2)
            )
        if args.download:
            for f in e.map(download, rows):
                print(f, flush=True)

"""Import only numeric target tracks from the pinned Reachy Mini motion libraries."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..panel import BASE
from ..prepare_motion import public_curve

CATALOG = BASE / "expressive-motion-20261220-XUYjkN"
POLLEN = "pollen-robotics/reachy-mini-emotions-library"
NAMES = {
    POLLEN: (
        "laughing1",
        "laughing2",
        "inquiring1",
        "attentive2",
        "downcast1",
        "sad2",
        "understanding1",
        "relief1",
        "uncertain1",
        "cheerful1",
        "no1",
    ),
    "Anne-Charlotte/new-emotions": (
        "nodding",
        "discovering",
        "surprise",
        "looking-down",
        "waiting",
        "no-way",
    ),
    "Anne-Charlotte/anne-charlotte-moves": ("breathing", "steady-breathing"),
    "stellaaaa/thinking-animations": ("double-nod", "slow-nod"),
}


def prepare(out, *, names_by_source=NAMES):
    folder = out / "tracks"
    folder.mkdir(exist_ok=True)
    with (CATALOG / "moves.csv").open() as f:
        records = {
            (r["library"], r["move"]): r
            for r in csv.DictReader(f)
            if r["library"] in names_by_source
        }
    sources = []
    curves = {}
    for library, names in names_by_source.items():
        for name in names:
            r = records.get((library, name))
            if r is None:
                raise ValueError(f"Missing source for {name}")
            src = r["source"].replace("/blob/", "/resolve/")
            if library == POLLEN:
                if not src.startswith(
                    "https://huggingface.co/datasets/"
                    + POLLEN
                    + "/resolve/873ae49f0b89114b7e535eff0c1f7560d21d9357/"
                ):
                    raise ValueError("Unpinned source")
                file = folder / (name + ".json")
                if not file.exists():
                    raw = subprocess.check_output(
                        ["curl", "-fsSL", "--retry", "2", "--max-time", "40", src]
                    )
                    json.loads(raw)
                    file.write_bytes(raw)
            elif library.endswith("/new-emotions"):
                file = BASE / "loopy-new-emotions-v61/source" / (name + ".json")
            else:
                file = CATALOG / "sources" / (name + ".json")
            x = public_curve(file)
            d = x - x[0]
            curves[name] = d
            sources.append(
                dict(
                    name=name,
                    url=src,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    count=len(d),
                )
            )
            print(
                name,
                len(d),
                np.round(d[abs(d).argmax(0), np.arange(9)][:6], 1),
                flush=True,
            )
    (out / "library.json").write_text(json.dumps(sources, indent=2))
    np.savez_compressed(out / "library.npz", **curves)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

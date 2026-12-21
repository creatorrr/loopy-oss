"""Bake two wide, neutral SPZ reference views and calibrate the supporting tabletop."""

import argparse
import json
import os
import struct
import subprocess
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
K = [[400.0, 0.0, 719.5], [0.0, 400.0, 449.5], [0.0, 0.0, 1.0]]


def bake(room, out):
    out.mkdir(parents=True, exist_ok=True)
    source = json.loads((room / "source-camera.json").read_text())["intrinsics"]
    depth = cv2.imread(str(room / "source-depth.exr"), cv2.IMREAD_UNCHANGED)
    h, w = depth.shape
    # Estimate vertical distance to the support from lower central tabletop rays.
    yy, xx = np.mgrid[
        int(h * 0.82) : int(h * 0.94) : 8, int(w * 0.32) : int(w * 0.68) : 8
    ]
    heights = depth[yy, xx] * (yy - source["cy"]) / source["fy"]
    good = heights[np.isfinite(heights) & (heights > 0.04)]
    if not good.size:
        raise ValueError(f"No tabletop depth in {room}")
    table_y = float(np.median(good))
    data = json.loads((room / "reachy-camera.json").read_text())
    with subprocess.Popen(
        [
            "node",
            str(ROOT / "research/camera-replay/atlas-view/render.mjs"),
            str(room / "room.spz"),
            "live",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as p:
        if p.stdout.readline() != b"READY\n":
            raise RuntimeError("Spark failed to load")
        for name in ["room", "room-offset"]:
            placement = json.loads((room / (name + ".json")).read_text())
            matrix = (
                np.array(placement["world_from_neutral_head"])
                @ data["head_from_optical_rub"]
            )
            job = dict(w=1440, h=900, k=K, matrix=matrix.tolist())
            p.stdin.write(json.dumps(job).encode() + b"\n")
            p.stdin.flush()
            (n,) = struct.unpack(">I", p.stdout.read(4))
            png = p.stdout.read(n)
            if len(png) != n:
                raise EOFError("Incomplete bake")
            (out / (name + ".png")).write_bytes(png)
            (out / (name + ".json")).write_text(
                json.dumps(dict(**placement, camera=data, wide_K=K, table_y=table_y))
            )
        p.stdin.close()
    print(room.name, round(table_y, 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rooms", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--splits", type=Path, help="Install this room split manifest after baking all listed rooms")
    args = ap.parse_args()
    for room in sorted(args.rooms.iterdir()):
        if (room / "room.spz").exists():
            bake(room, args.out / room.name)
    if args.splits:
        from .scene import validate_room_splits

        catalog = validate_room_splits(json.loads(args.splits.read_text()))
        for rooms in catalog.values():
            for room in rooms:
                for perch in ("room", "room-offset"):
                    if not all((args.out / room / (perch + suffix)).is_file() for suffix in (".png", ".json")):
                        raise ValueError(f"Incomplete bake for {room}/{perch}")
        (args.out / "room-splits.json").write_text(json.dumps(catalog, indent=2))

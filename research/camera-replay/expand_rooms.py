"""Generate eight room-disjoint Atlas worlds and two calibrated Reachy perches per world."""

import argparse
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from dotenv import dotenv_values
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
# Split, setting and occupants are fixed before requesting any images.
SETTINGS = {
    "sewing-room": (
        "train",
        "a sewing room with warm task lighting, folded patterned fabric, thread racks and a clean cutting table",
        "a seated adult with glasses 1.4 metres away, right of center",
    ),
    "plant-shop": (
        "train",
        "the plant shop office behind a display of leafy plants, dappled morning light across a pale wooden table",
        "a florist in a green shirt 1.8 metres away near the left edge",
    ),
    "hotel-lobby": (
        "train",
        "a hotel lobby with soft brass lamps, dark upholstery and a wide oak communal worktable",
        "one traveler in a light jacket sitting across the table and a second seated adult farther back",
    ),
    "apartment-dining": (
        "train",
        "a compact apartment dining nook on an overcast day, a matte white table, open shelves and a curtain",
        "the room is empty of people",
    ),
    "museum-workroom": (
        "train",
        "a museum education workroom under fluorescent ceiling lights, a broad birch table and busy shelving",
        "an older seated educator in a burgundy sweater 1.1 metres away just left of center",
    ),
    "rehearsal-breakroom": (
        "validation",
        "a theater rehearsal break room with corkboards, folding chairs, mixed daylight and a sturdy laminate table",
        "a seated adult with dark curly hair at 1.5 metres and a second adult seated in the background",
    ),
    "optician-lounge": (
        "test",
        "an optician's waiting lounge with diffuse skylight, pale blue walls, framed posters and a wide wooden table",
        "an adult in a striped sweater sitting across the table, offset to the right",
    ),
    "evening-study": (
        "test",
        "a quiet study after sunset with a desk lamp, bookshelves and a wide dark wooden desk",
        "the room is empty of people",
    ),
}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def request(client, method, path, **kwargs):
    for attempt in range(6):
        delay = min(30, 2 ** (attempt + 1))
        try:
            response = client.request(method, path, **kwargs)
        except httpx.TransportError:
            if attempt == 5:
                raise
        else:
            if (
                response.status_code not in (408, 429, 500, 502, 503, 504)
                or attempt == 5
            ):
                response.raise_for_status()
                return response
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                delay = max(delay, int(retry_after))
            print(
                f"{method} {path.split('/')[0]} returned {response.status_code}, retrying in {delay}s",
                flush=True,
            )
        time.sleep(delay + random.uniform(0, 1))


def task(client, folder, name, body):
    token = (
        "loopy-room-v2-"
        + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:36]
    )
    path = folder / (name + ".json")
    if path.exists():
        receipt = json.loads(path.read_text())
        if receipt["token"] != token:
            raise ValueError(f"Room request changed for {folder.name}/{name}")
    else:
        response = request(
            client,
            "POST",
            "./tasks:" + name,
            headers={"Idempotency-Key": token},
            json=body,
        )
        receipt = {"token": token, "id": response.json()["id"]}
        write_json(path, receipt)
    while True:
        response = request(client, "GET", "operations/" + receipt["id"])
        op = response.json()
        if op.get("done"):
            if op.get("error"):
                raise RuntimeError(
                    f"{folder.name}/{name}: {op['error'].get('message', 'failed')}"
                )
            return op["response"]
        time.sleep(4)


def download(asset, path):
    if path.is_file():
        return
    tmp = path.with_suffix(path.suffix + ".part")
    with httpx.stream(
        "GET", asset["url"], timeout=180, follow_redirects=True
    ) as response:
        if not response.is_success:
            raise RuntimeError(
                f"Atlas asset download for {path.name} returned HTTP {response.status_code}"
            )
        with tmp.open("wb") as out:
            for chunk in response.iter_bytes():
                out.write(chunk)
    tmp.replace(path)


def posed_frame(frame):
    return {
        "imageAsset": {"assetId": frame["imageAsset"]["assetId"]},
        "depth": {"depthAsset": {"assetId": frame["depth"]["depthAsset"]["assetId"]}},
        "camera": frame["camera"],
    }


def save_views(folder, frames):
    folder.mkdir(exist_ok=True)
    metadata = []
    for i, frame in enumerate(frames):
        image = f"view-{i:02d}.jpg"
        depth = f"view-{i:02d}-depth.exr"
        download(frame["imageAsset"], folder / image)
        download(frame["depth"]["depthAsset"], folder / depth)
        metadata.append(dict(image=image, depth=depth, camera=frame["camera"]))
    write_json(folder / "metadata.json", metadata)


def generate(root, slug, calibration, key):
    split, setting, occupants = SETTINGS[slug]
    seed = 93821 + list(SETTINGS).index(slug)
    prompt = (
        f"A documentary wide-angle interior photograph of {setting}. In this scene {occupants}. "
        "Camera at tabletop height, 25 cm above the near edge of a broad stable table. "
        "Leave the immediate tabletop clear. Realistic textures and natural proportions. "
        "No camera or robot visible."
    )
    folder = root / "rooms" / slug
    receipts = root / "operations" / slug
    receipts.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        base_url="https://api.atlas.worldlabs.ai/api/v2/",
        headers={"WLT-Api-Key": key},
        timeout=120,
    ) as api:
        source = task(
            api,
            receipts,
            "atlasTextToImage",
            dict(
                prompt=prompt,
                seed=seed,
                numSamples=1,
                enhancePrompt=False,
                aspectRatio="16:9",
                returnDepth=True,
            ),
        )["frames"][0]
        href = source["camera"]
        download(source["imageAsset"], folder / "source.png")
        download(source["depth"]["depthAsset"], folder / "source-depth.exr")
        write_json(folder / "source-camera.json", href)
        ext, intr = href["extrinsics"], href["intrinsics"]
        rotation = Rotation.from_quat(ext["quaternion"])
        if ext["coordinateSystem"].lower() == "rdf":
            rotation *= Rotation.from_euler("x", 180, degrees=True)
        base = np.eye(4)
        base[:3, :3], base[:3, 3] = rotation.as_matrix(), ext["position"]
        cameras = []
        for x, y, z, yaw in [
            (-0.20, 0, 0, 27),
            (-0.12, 0, -0.04, 16),
            (-0.05, 0.03, 0, 6),
            (0, 0, 0, 0),
            (0.06, 0, 0.03, -7),
            (0.13, 0.02, 0, -18),
            (0.20, 0, 0, -29),
        ]:
            k = {a: intr[a] * 1280 / intr["width"] for a in ("cx", "fx")}
            k.update({a: intr[a] * 720 / intr["height"] for a in ("cy", "fy")})
            cameras.append(
                dict(
                    extrinsics=dict(
                        position=(base[:3, 3] + rotation.apply([x, y, z])).tolist(),
                        quaternion=(
                            rotation * Rotation.from_euler("y", yaw, degrees=True)
                        )
                        .as_quat()
                        .tolist(),
                        coordinateSystem="rub",
                    ),
                    intrinsics=dict(width=1280, height=720, **k),
                )
            )
        views = task(
            api,
            receipts,
            "atlasGenerate",
            dict(
                contextFrames=[posed_frame(source)],
                targetCameras=cameras,
                returnDepth=True,
                enhancePrompt=False,
                prompt=f"A fixed view of {setting}. {occupants}. "
                "Keep layout, lighting and occupants still.",
                modelParameters={"seed": seed},
            ),
        )["frames"]
        if len(views) != len(cameras):
            raise ValueError(f"Incomplete Atlas views for {slug}")
        result = task(
            api,
            receipts,
            "posedImages2Splats",
            dict(posedFrames=[posed_frame(f) for f in views], refine=False),
        )
        download(result["draftSplat"], folder / "room.spz")
        save_views(folder / "views", views)
    write_json(folder / "reachy-camera.json", calibration)
    for name, x, yaw in [("room", 0, 0), ("room-offset", 0.12, -6)]:
        offset = np.eye(4)
        offset[0, 3] = x
        offset[:3, :3] = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        head = base @ offset @ np.linalg.inv(calibration["head_from_optical_rub"])
        write_json(
            folder / (name + ".json"),
            dict(splat="room.spz", world_from_neutral_head=head.tolist()),
        )
    write_json(
        folder / "generation.json",
        dict(split=split, prompt=prompt, seed=seed, cameras=cameras),
    )
    print(f"Completed {slug} ({split})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "calibration", type=Path, help="Existing Reachy reachy-camera.json"
    )
    parser.add_argument("--rooms", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    args = parser.parse_args()
    key = os.environ.get("WLT_API_KEY") or dotenv_values(ROOT / ".env").get(
        "WLT_API_KEY"
    )
    if not key:
        parser.error("WLT_API_KEY missing")
    camera = json.loads(args.calibration.read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(lambda room: generate(args.output, room, camera, key), args.rooms)
        )
    slugs = [
        slug
        for slug in SETTINGS
        if (args.output / "rooms" / slug / "generation.json").is_file()
    ]
    write_json(
        args.output / "splits.json",
        {
            split: [s for s in slugs if SETTINGS[s][0] == split]
            for split in ("train", "validation", "test")
        },
    )

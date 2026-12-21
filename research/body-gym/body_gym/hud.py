"""Reconstruct the sensor dashboard from camera history available at decision time."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from loopy.perception.dashboard import camera_rays, camera_rulers, render_dashboard
from loopy.perception.fusion import Calibration
from loopy.perception.hud import Body, HudSnapshot

from .scene import FLIP


@lru_cache(maxsize=32)
def geometry(manifest):
    camera = json.loads(manifest.read_text())["camera"]
    width, height = camera["width"], camera["height"]
    mount = np.asarray(camera["head_from_optical_rub"]) @ FLIP
    cal = Calibration(camera["K"], None, width, height, mount)
    horizontal, vertical = camera_rulers(cal)
    return (width, height), camera_rays(cal), horizontal, vertical


def add_dashboard(obs, bakes, room, perch):
    size, rays, horizontal, vertical = geometry(Path(bakes) / room / f"{perch}.json")
    now = float(obs["time"][0])
    exposure = np.asarray(obs["exposure"])
    valid = (exposure >= 0) & (exposure <= now)
    # Approximate the live dashboard's 1 Hz refresh from retained raw exposures.
    candidates = np.flatnonzero(
        valid & (exposure <= int(now)) & (exposure >= now - 1.5)
    )
    if not candidates.size:
        candidates = np.flatnonzero(valid & (exposure >= now - 1.5))
    if not candidates.size:
        # Gymnasium Dict spaces have fixed keys. The encoder skips this entry.
        obs["hud"] = np.zeros((768, 768, 3), np.uint8)
        obs["hud_age"] = np.float32(-1)
        return
    i = candidates[-1]
    stamp = float(exposure[i])
    seq = round(stamp * 50) + 1
    snapshot = HudSnapshot(
        seq,
        seq,
        stamp,
        *size,
        body=Body(tuple(obs["poses"][i]), stamp, "exposure_synchronized"),
        camera_rays=rays,
        horizontal_ruler=horizontal,
        vertical_ruler=vertical,
    )
    source = cv2.resize(obs["rgb"][i, :, :, ::-1], size)
    dashboard, _ = render_dashboard(source, snapshot)
    obs["hud"] = cv2.cvtColor(dashboard, cv2.COLOR_BGR2RGB)
    obs["hud_age"] = np.float32(now - stamp)

"""Record video-only Reachy desk takes with frame receipt times and an operator start cue."""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen

import cv2


def capture(host, hardware_id, folder, seconds):
    from reachy_mini.media.camera_constants import ReachyMiniWirelessCamSpecs
    from reachy_mini.media.media_manager import MediaBackend, MediaManager

    with urlopen(f"http://{host}:8000/api/daemon/status", timeout=4) as response:
        status = json.load(response)
    if status.get("hardware_id") != hardware_id:
        raise ValueError("Unexpected hardware ID")
    folder.mkdir(parents=True, exist_ok=False)
    with closing(
        MediaManager(MediaBackend.WEBRTC, "WARNING", host, ReachyMiniWirelessCamSpecs())
    ) as media:
        for name in ["acceptance", "fit"]:
            take = folder / name
            take.mkdir()
            gate = take / "start"
            timeout = time.monotonic() + 180
            last_preview = 0
            while not gate.exists():
                frame = media.get_frame()
                now = time.monotonic()
                if now >= timeout:
                    raise TimeoutError(f"No start cue for {name}")
                if frame is not None and now - last_preview >= 1:
                    tmp = take / "preview.tmp.jpg"
                    if not cv2.imwrite(str(tmp), cv2.resize(frame, (640, 360))):
                        raise IOError(tmp)
                    tmp.replace(take / "preview.jpg")
                    last_preview = now
            start = time.monotonic()
            with (take / "frames.jsonl").open("x", buffering=1) as seq:
                idx = 0
                while time.monotonic() - start < seconds:
                    frame = media.get_frame()
                    now = time.monotonic()
                    if frame is None:
                        continue
                    path = take / f"{idx:05d}.jpg"
                    if not cv2.imwrite(
                        str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]
                    ):
                        raise IOError(path)
                    seq.write(json.dumps({"t": now - start, "file": path.name}) + "\n")
                    idx += 1
            if idx == 0:
                raise RuntimeError(f"No camera frames received during {name}")
            print(name, idx, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host")
    p.add_argument("hardware_id")
    p.add_argument("output", type=Path)
    p.add_argument("--seconds", type=float, default=42)
    a = p.parse_args()
    capture(a.host, a.hardware_id, a.output, a.seconds)

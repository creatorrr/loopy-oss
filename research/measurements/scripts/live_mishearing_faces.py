"""Face-box width at each Live activity as a speaking-distance proxy (run with the repo's .venv-face).

Uses the app's BlazeFace short-range model on the recorded camera frame nearest 25/50/75 % of each
activity (full frame downscaled to 640 px, plus a full-resolution centre crop). Writes per-activity
widths (private) and group medians for user activities (aggregate) to the analysis directory.
"""

import bisect
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

OUT = Path.home() / "loopy-data" / "analysis" / "mishearing-2026-09-27"
SESSIONS = Path.home() / "loopy-data" / "sessions"
MODEL = Path(__file__).resolve().parents[3] / "assets" / "face" / "blaze_face_short_range.tflite"
GHOST_RMS_DBFS = -38.0


def main():
    segs = [json.loads(line) for line in open(OUT / "segments.jsonl")]
    opts = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, min_detection_confidence=0.5)
    det = mp.tasks.vision.FaceDetector.create_from_options(opts)
    cams, res = {}, {}
    for s in segs:
        d = SESSIONS / s["session"]
        if s["session"] not in cams:
            rows = [json.loads(line) for line in open(d / "camera.jsonl")]
            cams[s["session"]] = ([r["t"] for r in rows], rows)
        ts, rows = cams[s["session"]]
        widths = []
        for frac in (0.25, 0.5, 0.75):
            t = s["cap_start"] + frac * (s["cap_end"] - s["cap_start"])
            img = cv2.imread(str(d / rows[min(bisect.bisect_left(ts, t), len(ts) - 1)]["file"]))
            if img is None:
                continue
            h, w = img.shape[:2]
            best = 0.0
            for view, factor in ((cv2.resize(img, (640, 360)), w / 640), (img[h // 4:3 * h // 4, w // 4:3 * w // 4], 1.0)):
                found = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
                for dd in found.detections:
                    best = max(best, dd.bounding_box.width * factor)
            widths.append(best)
        res[s["id"]] = {"face_width_px_1280": float(np.median(widths)) if widths else 0.0,
                        "face_seen": sum(1 for x in widths if x > 0)}
    json.dump(res, open(OUT / "face_width.json", "w"), indent=1)
    summary = {}
    for group in ("default", "vad500"):
        user = [s for s in segs if s["group"] == group and s["index"] > 0 and s["rms_dbfs"] >= GHOST_RMS_DBFS]
        seen = [res[s["id"]]["face_width_px_1280"] for s in user if res[s["id"]]["face_width_px_1280"] > 0]
        summary[group] = {"user_activities": len(user), "face_seen": len(seen),
                          "face_width_px_median": float(np.median(seen)) if seen else None}
    json.dump(summary, open(OUT / "face_width_summary.json", "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

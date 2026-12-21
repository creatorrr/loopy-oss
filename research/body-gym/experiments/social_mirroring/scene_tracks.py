"""Sample synthetic camera clips at the reader clock and export visible face and ball tracks."""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def frames(path):
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if fps < 8:
        raise ValueError(f"Expected at least 8 fps: {path}")
    tick = 0
    try:
        for i in range(int(video.get(cv2.CAP_PROP_FRAME_COUNT))):
            ok, image = video.read()
            if not ok:
                raise OSError(f"Missing frame {i} in {path}")
            if i == round(tick * fps / 8):
                yield tick, cv2.resize(image, (640, 360))
                tick += 1
    finally:
        video.release()


def ball_center(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (138, 90, 65), (176, 255, 255))
    components, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    options = []
    for component in components:
        x, y, w, h = cv2.boundingRect(component)
        area = cv2.contourArea(component)
        if y > 125 and 30 < area < 3800 and 0.55 < w / h < 1.65 and area > 0.45 * w * h:
            options.append((area, [(x + w / 2) / 640, (y + h / 2) / 360]))
    return max(options, default=(0, None))[1]


def inspect_clip(path, root, masks=False):
    rows, thumbs = [], []
    key = f"{path.parent.name}-{path.stem}"
    sheet_dir = root / "review"
    sheet_dir.mkdir(exist_ok=True, parents=True)
    with mp.solutions.face_detection.FaceDetection(
        min_detection_confidence=0.55
    ) as face:
        pose = (
            mp.solutions.pose.Pose(static_image_mode=True, enable_segmentation=True)
            if masks
            else None
        )
        try:
            for tick, image in frames(path):
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                found = face.process(rgb).detections
                row = dict(tick=tick, face=None, ball=None)
                if found:
                    loc = max(found, key=lambda d: d.score[0]).location_data
                    eyes = np.array([[p.x, p.y] for p in loc.relative_keypoints[:2]])
                    delta = np.diff(eyes * [640, 360], axis=0)[0]
                    box = loc.relative_bounding_box
                    row["face"] = [
                        *np.mean(eyes, axis=0),
                        float(np.degrees(np.arctan2(delta[1], delta[0]))),
                        box.width,
                    ]
                if path.stem == "object":
                    row["ball"] = ball_center(image)
                rows.append(row)
                if pose and 4 <= tick <= 34:
                    seg = pose.process(rgb).segmentation_mask
                    if seg is None:
                        raise ValueError(f"No foreground in {key} at {tick}")
                    folder = root / "mesh-input" / key
                    folder.mkdir(parents=True, exist_ok=True)
                    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
                    rgba[:, :, 3] = np.uint8(np.clip((seg - 0.1) / 0.8, 0, 1) * 255)
                    cv2.imwrite(str(folder / f"{tick:03d}.png"), rgba)
                thumb = cv2.resize(image, (120, 68))
                if row["ball"]:
                    pt = tuple(np.rint(np.array(row["ball"]) * [120, 68]).astype(int))
                    cv2.circle(thumb, pt, 5, (255, 255, 0), 1)
                cv2.putText(
                    thumb,
                    str(tick),
                    (2, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                )
                thumbs.append(thumb)
        finally:
            if pose:
                pose.close()
    pad = -len(thumbs) % 8
    panel = np.vstack(
        [
            np.hstack(row)
            for row in np.array_split(
                thumbs + [np.zeros_like(thumbs[0])] * pad, (len(thumbs) + pad) // 8
            )
        ]
    )
    cv2.imwrite(str(sheet_dir / f"{key}.jpg"), panel)
    (sheet_dir / f"{key}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("clips", type=Path, nargs="+")
    p.add_argument("--masks", action="store_true")
    a = p.parse_args()
    for clip in a.clips:
        inspect_clip(clip, a.root, a.masks)

"""Sprites with alpha for people, pets and objects, and importers that turn filmed clips into them.

A library is a folder of ``<id>/<action>.mp4`` with ``<action>.json`` beside it. The left half of
each picture is colour, the right half alpha. Pixel units in the json refer to the colour half:

    id, kind (person, pet, object), action, licence, source, fps, frames, size [w, h]
    metre       metres per pixel, from an average adult head
    head        [x0, y0, x1, y1] or null per frame (the whole subject for objects)
    hands       two such entries per frame, the subject's right hand first
    roll        head tilt per frame from its start, degrees, positive toward the picture's right
    rest        [x, y] of the head centre while still: the point an actor's path refers to
    onset, evident, end   seconds: first motion, first moment the action can be told apart, back at rest
    colour      mean RGB of the subject, for matching room light
    usable      false when the filmed action never happened

``turns-live.json`` beside the folders holds how each filmed head moves from its rest as Play's own eyes read it, per frame:
{"<id>/<action>": {roll, pitch, yaw, seen, chin, aside}} in degrees, pitch positive down and yaw positive toward the
picture's left, so that all three angles have the signs of a robot that faces the person as a mirror would. ``seen`` is 0
where the eyes could not read the face. ``chin`` and ``aside`` say how far below and beside Loopy the face points at rest.
``python -m body_gym.v70.people turns LIBRARY`` measures pitch and yaw without a Mac, into ``turns.json``. Its angles are
smaller than those of the live eyes, and so is the ``roll`` of the clips. Both are kept to compare with.

To add clips filmed on flat green: ``python -m body_gym.v70.people green RAW LIBRARY``, where RAW
holds ``<id>/<action>.mp4`` with ``<action>.json`` (licence) and optional ``<id>/neutral.jpg``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import subprocess
import tempfile
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .contract import split_of

HEAD_M = 0.235  # chin to crown of an average adult
HEIGHT = 360  # stored picture height before cropping
PETS = {"tabby_cat": 0.42, "small_brown_dog": 0.40, "white_rabbit": 0.30, "black_cat": 0.42, "parrot": 0.34}  # metres tall
# MediaPipe lives in the face worker's own environment.
FACE_PYTHON = os.environ.get("LOOPY_FACE_PYTHON", str(Path.home() / ".local/share/loopy/simulator-face-venv/bin/python"))
FACE_LIBS = os.environ.get("LD_LIBRARY_PATH", "")


@dataclass
class Clip:
    meta: dict
    rgb: np.ndarray  # frames, height, width, 3
    alpha: np.ndarray  # frames, height, width

    @property
    def scale(self):
        """Loaded pixels per stored pixel."""
        return self.rgb.shape[2] / self.meta["size"][0]


class Library:
    """Clips by id and action. Pictures load on first use and the oldest are dropped."""

    def __init__(self, root, height=HEIGHT, keep=48):
        self.root, self.height, self.keep = Path(root), height, keep
        self.meta = {}
        turned = json.loads(path.read_text()) if (path := self.root / "turns-live.json").exists() else {}
        for path in sorted(self.root.glob("*/*.json")):
            row = json.loads(path.read_text())
            if row["usable"]:
                row.update(pitch=[0.0] * row["frames"], yaw=[0.0] * row["frames"], chin=0.0, aside=0.0)
                row.update(turned.get(f"{row['id']}/{row['action']}", {}))
                for axis in ("roll", "pitch", "yaw") if "seen" in row else ():
                    row[axis] = [v if seen else math.nan for v, seen in zip(row[axis], row["seen"], strict=True)]
                row["calm"] = level_run(row["roll"])
                self.meta.setdefault(row["id"], {})[row["action"]] = row
        self._loaded = OrderedDict()

    def ids(self, kind, split=None):
        return [i for i, acts in self.meta.items() if next(iter(acts.values()))["kind"] == kind
                and split in (None, split_of(asset(kind, i)))]

    def clip(self, ident, action) -> Clip:
        key = ident, action
        if key not in self._loaded:
            self._loaded[key] = load(self.root / ident / f"{action}.mp4", self.meta[ident][action], self.height / HEIGHT)
            while len(self._loaded) > self.keep:
                self._loaded.popitem(last=False)
        self._loaded.move_to_end(key)
        return self._loaded[key]


def level_run(roll):
    """The longest stretch without what ``facts.signs_of`` calls a tilt. Idle people use it, because that is something to notice."""
    best, start = (0, 0), None
    for i, level in enumerate([*(abs(r) < 9 for r in roll), False]):
        start = i if level and start is None else start
        if not level and start is not None:
            best, start = max(best, (i - start, start)), None
    return (best[1], best[1] + best[0]) if best[0] >= 24 else (0, len(roll))


def asset(kind, ident):
    """The name that decides a split. Pets share the prefix the filming script used for people. Objects
    are split by kind, so a sealed object is one whose shape was never seen."""
    return f"object:{ident.split('-')[0]}" if kind == "object" else f"person:{ident}"


def load(path, meta, scale):
    w, h = meta["size"]
    size = max(2, round(w * scale)), max(2, round(h * scale))
    video, colour, alpha = cv2.VideoCapture(str(path)), [], []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        rgb, a = frame[:, :w, ::-1], frame[:, w:, 1]
        if size != (w, h):
            rgb, a = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        colour.append(np.ascontiguousarray(rgb))
        alpha.append(np.ascontiguousarray(a))
    video.release()
    if len(colour) != meta["frames"]:
        raise ValueError(f"{path}: {len(colour)} pictures, expected {meta['frames']}")
    # Video compression leaves a faint haze where alpha was zero.
    a = np.clip((np.stack(alpha).astype(np.float32) - 12) * (255 / 231), 0, 255).astype(np.uint8)
    return Clip(meta, np.stack(colour), a)


def save(folder, meta, rgb, alpha):
    """Crop to the subject, fill colour outward past the edge, and write one clip."""
    seen = np.argwhere(alpha.max(0) > 40)
    if len(seen) < 50:
        raise ValueError("no subject")
    (y0, x0), (y1, x1) = seen.min(0), seen.max(0) + 1
    h, w = alpha.shape[1:]
    x0, x1, y0 = max(0, x0 - 4), min(w, x1 + 4), max(0, y0 - 4)
    x1, y1 = x1 - (x1 - x0) % 2, y1 - (y1 - y0) % 2
    rgb, alpha = rgb[:, y0:y1, x0:x1], alpha[:, y0:y1, x0:x1]
    def move(box):
        return None if box is None else [round(float(v), 1) for v in np.subtract(box, (x0, y0, x0, y0))]
    meta = dict(meta, frames=len(rgb), size=[int(x1 - x0), int(y1 - y0)], head=[move(b) for b in meta["head"]],
                hands=[[move(b) for b in pair] for pair in meta["hands"]],
                rest=[round(float(meta["rest"][0] - x0), 1), round(float(meta["rest"][1] - y0), 1)],
                colour=[round(float(v), 1) for v in rgb[::8][alpha[::8] > 200].mean(0)])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{meta['action']}.mp4"
    pipe = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * (x1 - x0)}x{y1 - y0}",
                             "-r", str(meta["fps"]), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", str(path)],
                            stdin=subprocess.PIPE, env={k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"})
    for picture, a in zip(rgb, alpha, strict=True):
        pipe.stdin.write(np.hstack([bleed(picture, a), np.repeat(a[..., None], 3, 2)]).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError(f"ffmpeg failed on {path}")
    path.with_suffix(".json").write_text(json.dumps(meta))
    return meta


def bleed(rgb, alpha):
    """Continue edge colour into the transparent area so scaling never pulls in the old background."""
    solid = (alpha > 200).astype(np.float32)[..., None]
    total, weight = rgb * solid, solid
    for size in (9, 41):
        blur, w = cv2.blur(total, (size, size)), cv2.blur(weight, (size, size))[..., None]
        fill = blur / np.maximum(w, 1e-4)
        total, weight = np.where(weight > 0, total, fill * (w > 1e-3)), np.where(weight > 0, weight, (w > 1e-3).astype(np.float32))
    return np.clip(np.where(alpha[..., None] > 200, rgb, total), 0, 255).astype(np.uint8)


# Keying -----------------------------------------------------------------------------------------


def key_green(frames):
    """Alpha and spill-free colour for RGB frames of a subject on flat green, shadows included."""
    small = frames[::4, ::4, ::4].astype(int)
    used = np.flatnonzero((small[..., 1] - np.maximum(small[..., 0], small[..., 2]) < 25).any((0, 1))) * 4
    if len(used) and used[-1] - used[0] < 0.75 * frames.shape[2]:  # skip the empty sides
        a, b = max(0, used[0] - 40), min(frames.shape[2], used[-1] + 44)
        rgb, alpha = np.zeros_like(frames), np.zeros(frames.shape[:3], np.uint8)
        rgb[:, :, a:b], alpha[:, :, a:b] = _key(frames[:, :, a:b])
        return rgb, alpha
    return _key(frames)


def _key(frames):
    x = frames.astype(np.float32)
    green = x[..., 1] - np.maximum(x[..., 0], x[..., 2])
    chroma = green / (x.sum(-1) + 30)
    sure = green > 0.75 * np.percentile(green, 90)
    # The backdrop is brighter in the middle, so measure it where it shows and spread that.
    count = sure.sum(0).astype(np.float32)
    plate = (x * sure[..., None]).sum(0)
    size = (0, 0), frames.shape[1] / 12
    plate = cv2.GaussianBlur(plate, *size) / np.maximum(cv2.GaussianBlur(count, *size), 1e-3)[..., None]
    g0 = np.maximum(plate[..., 1] - np.maximum(plate[..., 0], plate[..., 2]), 20)
    c0 = g0 / (plate.sum(-1) + 30)
    back = np.clip(green / g0 * 1.7, 0, 1) * np.clip(chroma / c0, 0, 1)
    alpha = 1 - np.clip((back - 0.18) / 0.62, 0, 1)
    out = np.empty_like(frames)
    kernel = np.ones((5, 5), np.uint8)
    for i, a in enumerate(alpha):
        # Green props or reflections well inside the subject stay solid.
        inside = cv2.erode(cv2.morphologyEx((a > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), kernel, iterations=2)
        a = np.where((inside > 0) & (back[i] < 0.75), 1, a)
        a = np.where(a < 0.04, 0, a)
        colour = (x[i] - (1 - a[..., None]) * plate) / np.maximum(a, 0.25)[..., None]
        limit = np.maximum(colour[..., 0], colour[..., 2])
        near = cv2.dilate((a < 0.98).astype(np.uint8), kernel) > 0
        colour[..., 1] = np.where(near, np.minimum(colour[..., 1], 0.5 * limit + 0.5 * (colour[..., 0] + colour[..., 2]) / 2),
                                  np.minimum(colour[..., 1], limit + 12))
        out[i] = np.clip(colour, 0, 255)
        alpha[i] = a
    return out, main_body((alpha * 255).astype(np.uint8))


def main_body(alpha):
    """Drop specks, and strangers who lean in from the side of the picture. Dropped balls stay."""
    for a in alpha:
        n, labels, stats, _ = cv2.connectedComponentsWithStats((a > 60).astype(np.uint8))
        left, area = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_AREA]
        side = (left <= 1) | (left + stats[:, cv2.CC_STAT_WIDTH] >= a.shape[1] - 1)
        most = area[1:].max(initial=0)
        keep = [i for i in range(1, n) if area[i] == most or area[i] > 0.004 * most and not side[i]]
        a[~cv2.dilate(np.isin(labels, keep).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = 0
    return alpha


def key_room(frames, masks):
    """Alpha for a locked shot of someone in an ordinary room, from a person mask and the wall seen behind them."""
    out = np.empty(frames.shape[:3], np.uint8)
    away = cv2.dilate((masks.max(0) > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    sure = np.stack([cv2.dilate((m > 25).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0 for m in masks[::4]])
    pictures = np.ma.array(frames[::4], mask=~np.repeat(sure[..., None], 3, -1))
    plate, known = np.ma.median(pictures, 0).filled(0).astype(np.float32), sure.mean(0) > 0.15
    for i, (picture, mask) in enumerate(zip(frames, masks, strict=True)):
        m = mask.astype(np.float32) / 255
        soft = np.clip((cv2.GaussianBlur(m, (0, 0), 1.2) - 0.35) / 0.4, 0, 1)
        change = np.clip((np.abs(cv2.GaussianBlur(picture, (3, 3), 0) - plate).max(-1) - 14) / 22, 0, 1) * known
        change = cv2.morphologyEx(change, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        change = cv2.morphologyEx(change, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        near = cv2.dilate((m > 0.3).astype(np.uint8), np.ones((31, 31), np.uint8))
        out[i] = 255 * np.where(known, np.maximum(change * near, soft * (change > 0.05)), soft) * away
    return main_body(out)


# Landmarks --------------------------------------------------------------------------------------


def landmark_worker(source, dest, masks):
    """Runs alone in the MediaPipe environment: faces, body points and optional person masks per frame."""
    import cv2
    import mediapipe as mp
    import numpy as np

    pose = mp.solutions.pose.Pose(model_complexity=1, min_detection_confidence=0.4)
    face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.4)
    segment = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) if masks else None
    video, points, faces, person = cv2.VideoCapture(source), [], [], []
    while True:
        ok, bgr = video.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        scale = 640 / w
        rgb = cv2.cvtColor(cv2.resize(bgr, (640, round(h * scale))), cv2.COLOR_BGR2RGB)
        found = pose.process(rgb).pose_landmarks
        points.append([[p.x, p.y, p.visibility] for p in found.landmark] if found else np.full((33, 3), np.nan))
        found = face.process(rgb).detections
        box = max(found, key=lambda d: d.score[0]).location_data.relative_bounding_box if found else None
        faces.append([box.xmin, box.ymin, box.xmin + box.width, box.ymin + box.height] if box else [np.nan] * 4)
        if segment:
            person.append(np.uint8(255 * segment.process(rgb).segmentation_mask))
    np.savez(dest, points=np.array(points, np.float32), faces=np.array(faces, np.float32), masks=np.array(person, np.uint8))


# Read once, so editing this file cannot break an import that is running.
WORKER = inspect.getsource(landmark_worker) + "\nimport sys\nlandmark_worker(sys.argv[1], sys.argv[2], sys.argv[3] == 'True')\n"


def landmarks(path, masks=False):
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "marks.npz"
        env = dict(os.environ, LD_LIBRARY_PATH=FACE_LIBS, PYTHONPATH="", GLOG_minloglevel="3", TF_CPP_MIN_LOG_LEVEL="3")
        done = subprocess.run([FACE_PYTHON, "-c", WORKER, str(path), str(dest), str(masks)], env=env, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr[-800:])
        with np.load(dest) as z:
            return {k: z[k] for k in z.files}


def mesh_worker(source, dest):
    """Runs in the MediaPipe environment. The stiff points of each face in a list of clips or picture stacks."""
    import json
    import sys

    import cv2
    import mediapipe as mp
    import numpy as np

    out = {}
    for name, path, still in json.load(open(source)):
        mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=still, max_num_faces=1, min_detection_confidence=0.4)
        if path.endswith(".npy"):
            pictures = np.load(path)
        else:
            video, pictures = cv2.VideoCapture(path), []
            while (read := video.read())[0]:
                colour, solid = np.split(read[1].astype(np.float32), 2, 1)
                pictures.append(np.uint8(128 + (colour[..., ::-1] - 128) * solid[..., 1:2] / 255))
        rows = []
        for picture in pictures:
            h, w = picture.shape[:2]
            found = mesh.process(np.ascontiguousarray(picture)).multi_face_landmarks
            rows.append([[p.x * w, p.y * h, -p.z * w] for p in (found[0].landmark[i] for i in STIFF)] if found else np.full((len(STIFF), 3), np.nan))
        mesh.close()
        out[name] = np.array(rows, np.float32)
        print(name, file=sys.stderr, flush=True)
    np.savez(dest, **out)


# Points of the face mesh that no expression moves much: eye corners, nose, brow, temples and cheeks.
STIFF = (33, 133, 362, 263, 1, 4, 5, 6, 168, 197, 9, 10, 151, 127, 356, 234, 454, 93, 323)
MESH_WORKER = f"STIFF = {STIFF}\n" + inspect.getsource(mesh_worker) + "\nimport sys\nmesh_worker(sys.argv[1], sys.argv[2])\n"


def meshes(jobs) -> dict[str, np.ndarray]:
    """name -> (frames, points, 3) for (name, path, whether its pictures are unrelated) rows: right, down and toward the camera, in pixels."""
    with tempfile.TemporaryDirectory() as folder:
        source, dest = Path(folder) / "jobs.json", Path(folder) / "mesh.npz"
        source.write_text(json.dumps([[n, str(p), still] for n, p, still in jobs]))
        env = dict(os.environ, LD_LIBRARY_PATH=FACE_LIBS, PYTHONPATH="", GLOG_minloglevel="3", TF_CPP_MIN_LOG_LEVEL="3")
        done = subprocess.run([FACE_PYTHON, "-c", MESH_WORKER, str(source), str(dest)], env=env, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr[-800:])
        with np.load(dest) as z:
            return {k: z[k] for k in z.files}


def turn(roll, pitch, yaw):
    """The matrix that turns a head seen by the camera: right, down and toward the camera."""
    r, p, y = np.radians([roll, pitch, yaw])
    about_up = np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    nod = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    lean = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return about_up @ nod @ lean


def turned(points, rest) -> np.ndarray:
    """(frames, 3) roll, pitch and yaw that carry a face's ``rest`` points onto each frame's. NaN where it was not found."""
    a = rest - rest.mean(0)
    out = np.full((len(points), 3), np.nan)
    for row, now in zip(out, points, strict=True):
        if np.isfinite(now).all():
            u, _, v = np.linalg.svd((now - now.mean(0)).T @ a)
            m = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
            row[:] = np.degrees([math.atan2(m[1, 0], m[1, 1]), math.asin(np.clip(m[1, 2], -1, 1)), math.atan2(-m[0, 2], m[2, 2])])
    return out


def measure_turns(library):
    """Write ``turns.json``. Heads the mesh loses, from behind for example, keep their last angle."""
    paths = sorted(p for p in Path(library).glob("*/*.mp4") if json.loads(p.with_suffix(".json").read_text())["kind"] == "person")
    groups = [paths[i::2] for i in range(2)]
    with ThreadPoolExecutor(2) as pool:
        found = {k: v for part in pool.map(lambda g: meshes([(f"{p.parent.name}/{p.stem}", p, False) for p in g]), groups) for k, v in part.items()}
    out = {}
    for name, points in found.items():
        calm = points[:10][np.isfinite(points[:10, 0, 0])]
        if len(calm) < 3:
            continue
        angles = _smooth(turned(points, np.median(calm, 0)))
        out[name] = dict(pitch=angles[:, 1].round(1).tolist(), yaw=angles[:, 2].round(1).tolist())
    (Path(library) / "turns.json").write_text(json.dumps(out))
    print(f"{len(out)} of {len(paths)} clips")


def moved_centre(half, angles):
    """How far a head's middle shifts, right and down in pixels, when it turns about the neck."""
    arm = np.array([0, -0.85 * half[1], 0.25 * half[1]])
    return (turn(*angles) @ arm - arm)[:2]


def posed(rgb, alpha, head, angles, sway, floor):
    """The same picture with the head turned by roll, pitch and yaw, and the body leaning ``sway`` pixels to the right.

    The front of the head is taken for an ellipsoid on a neck, so a nod moves the nose more than the ears.
    The turn fades out down the neck, and the lean from the head to ``floor``.
    """
    x0, y0, x1, y1 = head
    middle, half = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([x1 - x0, y1 - y0]) / 2
    tall, wide = alpha.shape
    y, x = np.mgrid[:tall, :wide].astype(np.float32)
    x -= sway * np.clip((floor - y) / max(floor - middle[1], 1.0), 0, 1.4)
    shift, pivot = moved_centre(half, angles), middle + [0, 0.85 * half[1]]
    across, down = (x - middle[0] - shift[0]) / (1.05 * half[0]), (y - middle[1] - shift[1]) / (1.05 * half[1])
    deep = half[1] * (0.25 + np.sqrt(np.maximum(0, 1 - across**2 - down**2)))
    back = turn(*angles).T
    right, below = x - pivot[0], y - pivot[1]
    from_x, from_y = (back[k, 0] * right + back[k, 1] * below + back[k, 2] * deep for k in (0, 1))
    low = (y - middle[1]) / half[1]
    beside = np.abs(x - middle[0]) / half[0]
    u = np.clip((1.9 - low) / 0.95, 0, 1) * np.clip((np.interp(low, [0.5, 1.0], [3.4, 2.0]) - beside) / 0.7, 0, 1)  # the shoulders stay
    fade = u * u * (3 - 2 * u)
    at = [(a + fade * (b - a)).astype(np.float32) for a, b in ((x, from_x + pivot[0]), (y, from_y + pivot[1]))]
    return (cv2.remap(rgb, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
            cv2.remap(alpha, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))


def describe(marks, action, fps, shape):
    """Boxes, scale and honest timing from landmarks. Distances are metres at the subject."""
    h, w = shape
    points, faces = marks["points"].astype(float), marks["faces"].astype(float) * [w, h, w, h]
    xy, sure = points[..., :2] * [w, h], points[..., 2]
    calm = slice(0, max(4, round(0.4 * fps)))
    ears = np.nanmedian(np.linalg.norm(xy[calm, 7] - xy[calm, 8], axis=1))
    if not ears > 4:
        raise ValueError("no face at the start")
    metre = 0.15 / ears
    head = _smooth(0.7 * (xy[:, 7] + xy[:, 8]) / 2 + 0.3 * xy[:, 0])
    size = faces[:, 3] - faces[:, 1]
    size = _smooth(size / np.nanmedian(size[calm]) if np.isfinite(size[calm]).any() else np.ones(len(size)), 9)
    eyes = xy[:, 2] - xy[:, 5]
    roll = _smooth(np.degrees(np.arctan2(eyes[:, 1], eyes[:, 0])))
    roll -= np.nanmedian(roll[calm])  # eyes are rarely level, so tilt means a change
    half = np.array([0.36, 0.5]) * HEAD_M / metre
    boxes = [None if np.isnan(c).any() else [*(c - half * s), *(c + half * s)] for c, s in zip(head, size, strict=True)]
    tips = np.stack([_smooth(xy[:, [wrist, a, b]].mean(1)) for wrist, a, b in ((16, 20, 18), (15, 19, 17))], 1)
    reach = 0.09 / metre
    hands = [[[*(p - reach * s), *(p + reach * s)] if v > 0.5 and p[1] < h - 0.3 * reach else None for p, v in zip(pair, seen, strict=True)]
             for pair, seen, s in zip(tips, sure[:, [16, 15]], size, strict=True)]
    onset, evident, end, usable = timing(action, fps, (tips - head[:, None]) * metre, (head - np.nanmedian(head[calm], 0)) * metre,
                                         size, roll, np.linalg.norm(xy[:, [20, 19]] - xy[:, [16, 15]], axis=-1) * metre, calm)
    rest = np.nanmedian(head[calm], 0)
    return dict(metre=round(float(metre), 6), head=boxes, hands=hands, roll=[round(float(r), 1) for r in roll], rest=rest.tolist(),
                onset=round(onset, 2), evident=round(evident, 2), end=round(end, 2), usable=bool(usable))


def _smooth(x, size=5):
    """Fill gaps, then a running median."""
    x = np.array(x, float).reshape(len(x), -1)
    for column in x.T:
        good = np.isfinite(column)
        column[:] = np.interp(np.arange(len(column)), np.flatnonzero(good), column[good]) if good.any() else 1
    pad = np.pad(x, ((size // 2, size // 2), (0, 0)), "edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, size, 0), -1).squeeze()


def turns(x, step):
    """Frames where a signal has come back by ``step`` from its last extreme."""
    found, low, high, way = [], x[0], x[0], 0
    for i, v in enumerate(x):
        low, high = min(low, v), max(high, v)
        if way >= 0 and high - v > step:
            found += [i] if way else []
            way, low = -1, v
        elif way <= 0 and v - low > step:
            found += [i] if way else []
            way, high = 1, v
    return found


def timing(action, fps, hands, head, size, roll, finger, calm):
    """First motion, first moment the action can be told apart from its look-alikes, and back at rest."""
    n, seconds = len(hands), len(hands) / fps
    moved = np.linalg.norm(hands - np.median(hands[calm], 0), axis=-1)
    main = int(np.argmax(np.percentile(moved, 95, axis=0)))
    hand, tip, far = hands[:, main], finger[:, main], moved[:, main]
    raised = hand[:, 1] < 0.36
    sway = np.linalg.norm(head, axis=1)
    pace = _smooth(np.linalg.norm(np.gradient(hands, axis=0), axis=-1).max(1) * fps + np.linalg.norm(np.gradient(head, axis=0), axis=1) * fps, 9)

    def first(test, default=None):
        hits = np.flatnonzero(test)
        return hits[0] if len(hits) else default

    signal, peak = far, np.percentile(far, 97)
    evident, usable = first(far > 0.6 * peak), peak > 0.10
    if action in ("wave", "wave_small"):
        up = first(raised, n - 1)
        back = sorted({up + i for i in turns(hand[up:, 0], 0.022)} | {up + i for i in turns(tip[up:], 0.018)})
        evident, usable = (back[0] if back else None), len(back) >= 2 and raised.mean() > 0.12
    elif action == "wave_stop":
        top = np.minimum.accumulate(hand[:, 1])
        evident, usable = first(raised.cumsum().astype(bool) & (hand[:, 1] > top + 0.06)), raised.any()
    elif action == "scratch":
        evident = first((np.linalg.norm(hand, axis=1) < 0.24) & (hand[:, 1] < 0.12))
        usable = evident is not None
    elif action in ("palm", "stop_sign"):
        evident = min(first(raised, n - 1) + round(0.5 * fps), n - 1)
        usable = raised.mean() > 0.2
    elif action == "tilt":
        signal, evident, usable = np.abs(roll), first(np.abs(roll) > 8), np.abs(roll).max() > 11
    elif action == "lean":
        signal, evident, usable = np.maximum(size - 1, 0), first(size > 1.12), size.max() > 1.16
    elif action == "startle":
        signal, evident, usable = sway, first(sway > 0.5 * sway.max()), sway.max() > 0.025
    elif action == "drop":
        signal = np.maximum(sway, far)
        evident = first(sway > 0.6 * sway.max(), n - 1)
    elif action in ("clap", "conduct"):
        beat = np.linalg.norm(hands[:, 0] - hands[:, 1], axis=-1) if action == "clap" else hand[:, 1]
        back = turns(beat, 0.04)
        evident, usable = (back[2] if len(back) > 2 else None), len(back) >= 5
    elif action in ("talk", "sing", "laugh", "dance"):
        signal = pace
        evident = min(first(pace > 0.3 * pace.max(), 0) + round((1.0 if action == "dance" else 0.5) * fps), n - 1)
        usable = action != "dance" or (hands[..., 1].min(1) < 0.36).mean() > 0.1  # some only shuffle
    elif action in ("listen", "away"):
        return 0.0, 0.0 if action == "listen" else 0.8, seconds, True
    top = np.percentile(signal, 97)
    onset = first(signal > max(0.12 * top, 1e-3), 0)
    last = np.flatnonzero(signal > 0.2 * top)
    evident = onset if evident is None else max(evident, onset)
    return onset / fps, evident / fps, min(seconds, (last[-1] + 2) / fps if len(last) else seconds), usable


# Importers --------------------------------------------------------------------------------------


def pictures(path):
    video, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        out.append(cv2.resize(frame, (round(frame.shape[1] * HEIGHT / frame.shape[0] / 2) * 2, HEIGHT), interpolation=cv2.INTER_AREA)[..., ::-1])
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    return np.stack(out), fps


# Watched by eye: a toy robot stands in front of these people.
ROBOT = {*((p, "dance") for p in ("p003", "p006", "p025", "p031", "p034", "p038")), *(("p006", a) for a in ("listen", "wave_stop", "talk")),
         ("p026", "sing"), ("p038", "tilt"), ("p039", "lean"), ("p011", "lean")}


def green_clip(path, library):
    ident, action = path.parent.name, path.stem
    made = library / ident / f"{action}.json"
    if made.exists() and made.stat().st_mtime > path.stat().st_mtime:
        return "kept"
    frames, fps = pictures(path)
    rgb, alpha = key_green(frames)
    note = path.with_suffix(".json")
    meta = dict(id=ident, action=action, fps=fps, licence=json.loads(note.read_text())["licence"] if note.exists() else "unknown", source=str(path))
    if ident in PETS:
        rgb, alpha, more = pet(rgb, alpha, PETS[ident], action)
        return save(library / ident, dict(meta, kind="pet", **more), rgb, alpha)
    more = describe(landmarks(path), action, fps, alpha.shape[1:])
    more["usable"] &= (ident, action) not in ROBOT
    return save(library / ident, dict(meta, kind="person", **more), rgb, alpha)


def pet(rgb, alpha, tall, action):
    """Pets have no landmarks. A walk is recentred so the actor's path moves it, and cut frames are dropped."""
    seen = alpha > 128
    columns = seen.any(1)
    whole = columns.any(1) & ~columns[:, :3].any(1) & ~columns[:, -3:].any(1) if action == "walk" else columns.any(1)
    if whole.sum() < 12:
        raise ValueError("pet never fully in the picture")
    rgb, alpha, seen = rgb[whole], alpha[whole], seen[whole]
    boxes = []
    for a in seen:
        y, x = np.nonzero(a)
        boxes.append([np.percentile(x, 1), y.min(), np.percentile(x, 99), y.max()])
    boxes, more = np.array(boxes, float), {}
    if action == "walk":
        middle = _smooth((boxes[:, 0] + boxes[:, 2]) / 2, 9)
        more["faces"] = int(np.sign(middle[-1] - middle[0]))  # +1 walks toward the picture's right
        shift = np.round(rgb.shape[2] / 2 - middle).astype(int)
        rgb, alpha = (np.stack([np.roll(v, s, axis=1) for v, s in zip(x, shift, strict=True)]) for x in (rgb, alpha))
        boxes[:, [0, 2]] += shift[:, None]
    metre = tall / np.median(boxes[:, 3] - boxes[:, 1])
    middle = np.median(boxes, 0)
    return rgb, alpha, dict(more, metre=round(float(metre), 6), head=boxes.tolist(), hands=[[None, None]] * len(boxes), roll=[0.0] * len(boxes),
                            rest=[(middle[0] + middle[2]) / 2, (middle[1] + middle[3]) / 2], onset=0.0, evident=0.4, end=len(boxes) / 24, usable=True)


ROOM_ACTIONS = dict(wrist="wave", finger="wave_small", hold="palm", stop="stop_sign", point="point", lower="wave_stop", tilt="tilt")


def room_clip(path, library, ident, action, waves=None):
    """Clips filmed in front of an ordinary room by a locked camera."""
    if (library / ident / f"{action}.json").exists():
        return "kept"
    frames, fps = pictures(path)
    marks = landmarks(path, masks=True)
    alpha = key_room(frames, marks["masks"])
    more = describe(marks, action, fps, alpha.shape[1:])
    if waves:  # reviewed by eye: the first tick at which the wave could be recognised
        more.update(evident=waves[0] + 0.125, usable=True)
    return save(library / ident, dict(id=ident, kind="person", action=action, fps=fps, licence="generated", source=str(path), **more), frames, alpha)


def _attempt(job):
    try:
        result = globals()[job[0]](*job[1:])
        return "kept" if result == "kept" else "ok" if result["usable"] else f"{job[1]} never does it"
    except (ValueError, RuntimeError, TypeError) as exc:
        return f"{job[1]} {type(exc).__name__} {str(exc)[-160:]}"


def run(jobs, workers=3):
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_attempt, jobs))
    print({k: results.count(k) for k in ("ok", "kept")}, *(r for r in results if r not in ("ok", "kept")), sep="\n", flush=True)


# Drawn objects ----------------------------------------------------------------------------------

RED, BLUE, YELLOW, GREEN, WHITE, BLACK, WOOD, PINK, ORANGE = (
    (208, 52, 44), (44, 98, 190), (238, 190, 48), (66, 140, 70), (232, 230, 224), (38, 38, 42), (166, 116, 70), (226, 128, 160), (232, 124, 40))


def ball(r, at=(0, 0, 0), stretch=(1, 1, 1)):
    return lambda p: (np.linalg.norm((p - at) / stretch, axis=-1) - r) * min(stretch)


def box(half, at=(0, 0, 0), soft=0.01):
    def distance(p):
        q = np.abs(p - at) - half + soft
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - soft
    return distance


def tube(r, half, at=(0, 0, 0), axis=2, soft=0.006):
    def distance(p):
        q = p - np.asarray(at, float)
        side = np.linalg.norm(np.delete(q, axis, -1), axis=-1) - r + soft
        d = np.stack([side, np.abs(q[..., axis]) - half + soft], -1)
        return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0) - soft
    return distance


def ring(r, thick, at=(0, 0, 0), axis=0):
    def distance(p):
        q = p - np.asarray(at, float)
        side = np.linalg.norm(np.delete(q, axis, -1), axis=-1) - r
        return np.hypot(side, q[..., axis]) - thick
    return distance


def objects():
    """name -> (height in metres, [(shape, colour)]). x right, y toward the viewer, z up, unit size about one."""
    made = {}
    for name, c in dict(red=RED, blue=BLUE, white=WHITE, black=BLACK).items():
        made[f"mug-{name}"] = 0.10, [(tube(0.34, 0.42), c), (tube(0.29, 0.02, (0, 0, 0.42)), (60, 38, 26)), (ring(0.2, 0.05, (0.42, 0, 0), 1), c)]
    for name, c, d in (("red", RED, WHITE), ("yellow", YELLOW, BLUE), ("orange", ORANGE, BLACK), ("tennis", (205, 222, 70), WHITE)):
        made[f"ball-{name}"] = 0.09, [(ball(0.48), c), (ring(0.485, 0.025, axis=0), d), (ring(0.485, 0.025, axis=2), d)]
    for name, c in dict(yellow=YELLOW, pink=PINK).items():
        made[f"duck-{name}"] = 0.09, [(ball(0.34, (0, 0, -0.18), (1.25, 1, 0.8)), c), (ball(0.24, (-0.2, 0.04, 0.24)), c),
                                      (ball(0.1, (-0.45, 0.08, 0.2), (1.3, 1, 0.5)), ORANGE), (ball(0.035, (-0.28, 0.25, 0.31)), BLACK)]
    for name, c in dict(red=RED, blue=BLUE, green=GREEN).items():
        made[f"car-{name}"] = 0.07, [(box((0.62, 0.28, 0.14), (0, 0, -0.1), 0.05), c), (box((0.32, 0.24, 0.14), (0.05, 0, 0.12), 0.06), (170, 200, 215)),
                                     *((tube(0.14, 0.05, (x, 0.27, -0.24), 1), BLACK) for x in (-0.36, 0.36))]
    for name, c in dict(teal=(40, 150, 150), silver=(170, 172, 178)).items():
        made[f"toy_robot-{name}"] = 0.16, [(box((0.24, 0.18, 0.24), (0, 0, -0.08), 0.03), c), (box((0.2, 0.16, 0.14), (0, 0, 0.32), 0.03), c),
                                           (ball(0.045, (-0.08, 0.17, 0.34)), YELLOW), (ball(0.045, (0.08, 0.17, 0.34)), YELLOW),
                                           *((tube(0.05, 0.17, (x, 0, -0.08)), RED) for x in (-0.31, 0.31)), *((tube(0.07, 0.1, (x, 0, -0.4)), BLACK) for x in (-0.12, 0.12))]
    for name, c in dict(navy=(32, 48, 92), red=(150, 36, 40), green=(40, 96, 72)).items():
        made[f"book-{name}"] = 0.20, [(box((0.34, 0.07, 0.48), soft=0.01), c), (box((0.31, 0.055, 0.485), (0.05, 0, 0), 0.0), (236, 228, 206)),
                                      (box((0.2, 0.02, 0.05), (0, 0.06, 0.2), 0.0), YELLOW)]
    for name, c in dict(brown=WOOD, white=WHITE).items():
        made[f"box-{name}"] = 0.14, [(box((0.5, 0.36, 0.36), soft=0.01), c), (box((0.06, 0.365, 0.365), soft=0.0), (206, 180, 130))]
    for name, c in dict(green=(48, 110, 70), clear=(176, 206, 214)).items():
        made[f"bottle-{name}"] = 0.24, [(tube(0.17, 0.3, (0, 0, -0.18), soft=0.05), c), (tube(0.06, 0.15, (0, 0, 0.26)), c), (tube(0.07, 0.04, (0, 0, 0.44)), RED),
                                        (tube(0.174, 0.1, (0, 0, -0.18)), WHITE)]
    leaves = [(ball(0.2, (0.24 * np.cos(a), 0.2 * np.sin(a), 0.2 + 0.1 * np.sin(3 * a)), (1, 0.7, 1.2)), (58, 124 + 14 * (i % 3), 60)) for i, a in enumerate(np.linspace(0, 5.6, 8))]
    made["plant-clay"] = 0.26, [(tube(0.2, 0.16, (0, 0, -0.32)), (180, 96, 62)), *leaves]
    made["plant-white"] = 0.22, [(tube(0.22, 0.16, (0, 0, -0.32)), WHITE), *leaves]
    for name, c in dict(brown=(140, 92, 56), grey=(150, 150, 156)).items():
        made[f"teddy-{name}"] = 0.18, [(ball(0.28, (0, 0, -0.18)), c), (ball(0.22, (0, 0.04, 0.22)), c), (ball(0.08, (-0.17, 0, 0.4)), c), (ball(0.08, (0.17, 0, 0.4)), c),
                                       (ball(0.09, (0, 0.22, 0.17)), (224, 196, 160)), (ball(0.028, (-0.08, 0.24, 0.28)), BLACK), (ball(0.028, (0.08, 0.24, 0.28)), BLACK),
                                       *((ball(0.11, (x, 0.12, z)), c) for x in (-0.28, 0.28) for z in (-0.1, -0.4))]
    made["phone-black"] = 0.15, [(box((0.24, 0.03, 0.48), soft=0.03), BLACK), (box((0.215, 0.034, 0.44), soft=0.0), (70, 120, 180))]
    for name, c in dict(red=RED, black=BLACK).items():
        made[f"lantern-{name}"] = 0.20, [(tube(0.24, 0.05, (0, 0, -0.42)), c), (tube(0.2, 0.26, (0, 0, -0.1)), (250, 214, 120)), (tube(0.25, 0.05, (0, 0, 0.2)), c),
                                         (ball(0.14, (0, 0, 0.27)), c), (ring(0.14, 0.025, (0, 0, 0.46), 1), c), *((tube(0.02, 0.28, (x, 0.2, -0.1)), c) for x in (-0.12, 0.12))]
    made["tambourine-red"] = 0.18, [(ring(0.4, 0.07, axis=1), RED), *((ball(0.06, (0.4 * np.cos(a), 0.06, 0.4 * np.sin(a))), YELLOW) for a in np.linspace(0, 5.5, 7))]
    return made


def draw(parts, size=192, turn=0.45, lift=0.3):
    """Sphere-trace a few solids under a soft key light. Good enough to stand on a table until real props are filmed."""
    c, s, cl, sl = np.cos(turn), np.sin(turn), np.cos(lift), np.sin(lift)
    spin = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cl, -sl], [0, sl, cl]])
    u = (np.arange(size) + 0.5) / size * 1.6 - 0.8
    start = np.stack(np.broadcast_arrays(u[None], 2.0, -u[:, None]), -1) @ spin.T
    ray = spin @ np.array([0, -1.0, 0])
    def field(p):
        return np.stack([shape(p) for shape, _ in parts])
    far = np.zeros((size, size))
    for _ in range(48):
        far += 0.9 * field(start + far[..., None] * ray).min(0)
        far = np.minimum(far, 4)
    p = start + far[..., None] * ray
    near = field(p)
    hit = near.min(0) < 0.01
    normal = np.stack([field(p + e).min(0) - field(p - e).min(0) for e in np.eye(3) * 0.004], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    key, view = spin @ np.array([-0.5, 0.6, 0.65]) / np.linalg.norm([-0.5, 0.6, 0.65]), -ray
    shade = 0.42 + 0.62 * np.clip(normal @ key, 0, 1) + 0.10 * normal[..., 2]
    shine = np.clip(normal @ ((key + view) / np.linalg.norm(key + view)), 0, 1) ** 40
    colour = np.array([c for _, c in parts], float)[near.argmin(0)]
    return np.uint8(np.clip(colour * shade[..., None] + 70 * shine[..., None], 0, 255)), np.uint8(255 * hit)


VIEWS = 16  # pictures around an upright object, used when it rolls or is carried


def draw_objects(library):
    for name, (tall, parts) in objects().items():
        views = [draw(parts, turn=0.45 + turn) for turn in np.arange(VIEWS) * 2 * np.pi / VIEWS]
        rgb, alpha = (np.stack([cv2.resize(v[k], (96, 96), interpolation=cv2.INTER_AREA) for v in views]) for k in (0, 1))
        boxes = [[float(v) for v in (x.min(), y.min(), x.max(), y.max())] for y, x in (np.nonzero(a > 128) for a in alpha)]
        top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
        save(library / name, dict(id=name, kind="object", action="still", fps=8, licence="drawn", source="people.draw_objects", metre=round(tall / (bottom - top), 6),
                                  head=boxes, hands=[[None, None]] * VIEWS, roll=[0.0] * VIEWS, rest=[48.0, (top + bottom) / 2],
                                  onset=0.0, evident=0.0, end=2.0, usable=True), rgb, alpha)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("green", "earlier", "objects", "turns"))
    parser.add_argument("source", type=Path, help="raw clips, or the library itself for turns")
    parser.add_argument("library", type=Path, nargs="?")
    a = parser.parse_args()
    if a.what == "turns":
        measure_turns(a.source)
    elif a.what == "green":
        run([("green_clip", p, a.library) for p in sorted(a.source.glob("*/*.mp4"))])
    elif a.what == "objects":
        draw_objects(a.library)
    else:  # the v57 and v59 performers, under the experiments folder. The grey v54 ones lose their heads when keyed.
        import csv

        notes = Path(__file__).parents[2] / "experiments/social_mirroring"
        waves = {}
        for name, field in (("generated_wave_intervals.csv", "wave_ticks"), ("matched_palm_intervals.csv", "wave")):
            for row in csv.DictReader((notes / name).open()):
                if row.get(field) and row.get("view", "rgb") == "rgb":
                    waves[row["actor"], row.get("clip") or row["action"]] = [int(v) / 8 for v in row[field].split("|")[0].split("-")]
        shot = [p for folder in ("loopy-generated-waves-v57", "loopy-wave-matched-v59") for p in sorted((a.source / folder / "videos").glob("*/*.mp4"))]
        jobs = [("room_clip", p, a.library, f"g{p.parent.name}", ROOM_ACTIONS[p.stem], waves.get((p.parent.name, p.stem))) for p in shot if p.stem in ROOM_ACTIONS]
        run(jobs)


if __name__ == "__main__":
    main()

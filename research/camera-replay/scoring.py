"""Three-look baseline evaluation. Policies receive only the public observation."""

import json

import cv2
import numpy as np
from camera import ACTIONS, VARIANTS, K, angular_error, write_json

MAX_LOOKS = 3


def image(folder, idx):
    path = folder / f"{idx:04d}.jpg"
    rgb = cv2.imread(str(path))
    if rgb is None:
        raise ValueError(f"Missing observation {path}")
    return rgb


class VisualFinder:
    def __init__(self, rgb, box):
        x0, y0, x1, y1 = box
        crop = rgb[y0:y1, x0:x1]
        self.templates = [cv2.resize(crop, None, fx=s, fy=s) for s in (0.88, 1.0, 1.12)]

    def locate(self, rgb):
        if rgb.max() == rgb.min():
            return None
        best = 0.55
        centre = None
        for crop in self.templates:
            scores = cv2.matchTemplate(rgb, crop, cv2.TM_CCOEFF_NORMED)
            _, quality, _, (x, y) = cv2.minMaxLoc(scores)
            if quality > best:
                best = quality
                centre = [x + (crop.shape[1] - 1) / 2, y + (crop.shape[0] - 1) / 2]
        return centre

    def choose(self, rgb, orientation, bearings, used):
        centre = self.locate(rgb)
        if centre is not None:
            if angular_error(centre) <= 5:
                return None
            ray = orientation @ np.linalg.solve(K, [*centre, 1.0])
            remaining = [name for name in ACTIONS if name not in used]
            if remaining:
                return max(remaining, key=lambda a: np.dot(ray, bearings[a]))
        return next((a for a in ("return", "left", "right") if a not in used), None)


class ReplayEpisode:
    """Endpoint observations for discrete looks. The full traversed clips are on disk."""

    def __init__(self, folder, episode, variant):
        self.folder = folder
        self.edges = episode["edges"][variant]
        self.frames = episode["frames"]
        self.initial = episode["prefix"][0]
        self.frame = episode["prefix"][-1]
        self.node = "away"

    def look(self, action):
        edge = self.edges[f"{self.node}/{action}"]
        self.frame = edge[-1]
        self.node = action

    def rgb(self, blank):
        rgb = image(self.folder, self.frame)
        return np.zeros_like(rgb) if blank else rgb

    def orientation(self, idx):
        return np.array(self.frames[idx]["camera_to_tabletop"])[:3, :3]


class PoseOnly:
    def __init__(self, rgb, box):
        pass

    def choose(self, rgb, orientation, bearings, used):
        return "return" if not used else None


def run_policy(folder, episode, variant, factory, *, blank=False):
    """Run a policy initialized with the first RGB image and user-supplied target box."""
    replay = ReplayEpisode(folder, episode, variant)
    initial = replay.frames[replay.initial]
    planner = factory(image(folder, replay.initial), initial["bounds"])
    bearings = {
        a: replay.orientation(replay.edges[f"away/{a}"][-1])[:, 2] for a in ACTIONS
    }
    used = []
    while len(used) < MAX_LOOKS:
        action = planner.choose(
            replay.rgb(blank), replay.orientation(replay.frame), bearings, tuple(used)
        )
        if action is None:
            break
        if action not in ACTIONS or action in used:
            raise ValueError(f"Unknown or repeated look: {action}")
        replay.look(action)
        used.append(action)
    result = replay.frames[replay.frame]
    error = result["error_deg"]
    return {
        "scene": folder.name.split("-")[0],
        "seed": episode["seed"],
        "split": episode["split"],
        "variant": variant,
        "actions": used,
        "last_frame": replay.frame,
        "success": bool(
            result["visible_pixels"] >= 50 and error is not None and error <= 5
        ),
        "error_deg": error,
        "visible_pixels": result["visible_pixels"],
    }


def summarize(rows):
    groups = {}
    for r in rows:
        kind = "stationary" if r["variant"] == "stationary" else "relocated"
        key = "/".join((r["split"], r["scene"], kind, r["policy"]))
        groups.setdefault(key, []).append(r)
    result = {}
    for k, group in groups.items():
        errors = [r["error_deg"] for r in group if r["error_deg"] is not None]
        result[k] = {
            "success": sum(r["success"] for r in group),
            "episodes": len(group),
            "mean_looks": float(np.mean([len(r["actions"]) for r in group])),
            "median_visible_error_deg": float(np.median(errors)) if errors else None,
            "invisible": len(group) - len(errors),
        }
    return result


def score(output):
    config = json.loads((output / "dataset.json").read_text())
    rows = []
    for scene in config["scenes"]:
        for seed in config["seeds"]:
            folder = output / f"{scene}-{seed:02d}"
            episode = json.loads((folder / "episode.json").read_text())
            for variant in VARIANTS:
                for policy in ("pose_only", "visual", "blank_rgb"):
                    result = run_policy(
                        folder,
                        episode,
                        variant,
                        PoseOnly if policy == "pose_only" else VisualFinder,
                        blank=policy == "blank_rgb",
                    )
                    rows.append({**result, "policy": policy})
    write_json(
        output / "scores.json",
        {"budget": MAX_LOOKS, "rows": rows, "summary": summarize(rows)},
    )
    print(
        json.dumps(
            {k: v for k, v in summarize(rows).items() if k.startswith("held_out")},
            indent=2,
        )
    )

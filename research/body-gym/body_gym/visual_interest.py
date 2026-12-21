"""Locate an independently moving subject using two pose-stamped head-camera images."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


def aligned_pair(previous, current, old_rotation, new_rotation, k):
    """Reproject the old view into the new camera and suppress exposure changes."""
    height, width = current.shape[:2]
    warp = k @ new_rotation.T @ old_rotation @ np.linalg.inv(k)
    warped = cv2.warpPerspective(previous, warp, (width, height))
    common = cv2.warpPerspective(
        np.full((height, width), 255, np.uint8), warp, (width, height)
    )
    size = (160, 96)
    current = cv2.resize(current, size, interpolation=cv2.INTER_AREA)
    previous = cv2.resize(warped, size, interpolation=cv2.INTER_AREA)
    valid = cv2.resize(common, size, interpolation=cv2.INTER_AREA) == 255
    if valid.mean() < 0.50:
        return current, current
    # Robust global exposure correction. Exclude newly revealed image borders.
    a = previous[::3, ::3][valid[::3, ::3]].astype(np.float32)
    b = current[::3, ::3][valid[::3, ::3]].astype(np.float32)
    lo, hi = np.percentile(a, (20, 80), axis=0)
    low, high = np.percentile(b, (20, 80), axis=0)
    gain = np.clip((high - low) / np.maximum(hi - lo, 1), 0.65, 1.55)
    adjusted = np.clip(previous * gain + np.median(b - a * gain, axis=0), 0, 255)
    previous = np.where(valid[..., None], adjusted, current).astype(np.uint8)
    return previous, current


class InterestMap(nn.Module):
    """Predict a spatial score for the current location of an independent change."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(7, 20, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(20, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, pairs):
        old, current = (pairs.float() / 255).chunk(2, dim=1)
        diff = current - old
        inputs = torch.cat(
            (current, diff * 4, diff.abs().amax(dim=1, keepdim=True) * 4), dim=1
        )
        return self.layers(inputs)[:, 0]


def displacement_features(old, current, iy, ix, probability):
    """Check how far the current patch actually moved at three spatial scales."""
    height, width = current.shape[:2]
    y = round((iy + 0.5) * height / 24) + 24
    x = round((ix + 0.5) * width / 40) + 24
    old = cv2.copyMakeBorder(old, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
    current = cv2.copyMakeBorder(current, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
    features = [float(probability)]
    for radius in (4, 8, 12):
        patch = current[y - radius : y + radius + 1, x - radius : x + radius + 1]
        search = old[
            y - radius - 12 : y + radius + 13, x - radius - 12 : x + radius + 13
        ]
        errors = cv2.matchTemplate(search, patch, cv2.TM_SQDIFF)
        dy, dx = np.unravel_index(errors.argmin(), errors.shape)
        normalizer = 255**2 * patch.size
        zero = max(0.0, float(errors[12, 12]) / normalizer)
        best = max(0.0, float(errors[dy, dx]) / normalizer)
        features.extend(
            (
                np.log1p(10000 * zero),
                np.log1p(10000 * best),
                np.hypot(dy - 12, dx - 12) / 12,
                (zero - best) / (zero + 0.0001),
            )
        )
    return np.asarray(features)


class VisualInterest:
    def __init__(self, path):
        self.proposed = None
        self.expression = None
        expression_path = Path(path).with_name("gaze-expression.npz")
        if expression_path.is_file():
            from .gaze_expression import GazeExpression

            self.expression = GazeExpression(expression_path)
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        self.model = InterestMap().eval()
        self.model.load_state_dict(checkpoint["weights"])
        self.mean, self.scale, self.weights = (
            checkpoint[key].numpy() for key in ("mean", "scale", "gate_weights")
        )
        if (
            self.mean.shape != (13,)
            or self.scale.shape != (13,)
            or self.weights.shape != (14,)
            or not all(
                np.isfinite(a).all() for a in (self.mean, self.scale, self.weights)
            )
            or np.any(self.scale <= 0)
        ):
            raise ValueError("invalid displacement weights")
        self.gaze_gain = float(checkpoint["gaze_gain"])
        self.revisit_deg = float(checkpoint["revisit_deg"])
        if not 0 < self.gaze_gain <= 1 or not 0 <= self.revisit_deg <= 180:
            raise ValueError("invalid visual gaze settings")
        self.configs = checkpoint["motion_configs"].numpy()
        if (
            self.configs.ndim != 2
            or self.configs.shape[1] != 4
            or not 1 <= len(self.configs) <= 16
            or not np.isfinite(self.configs).all()
            or np.any(self.configs < [0, 0, 1, 0])
            or np.any(self.configs > [1, 17, 90, 1])
        ):
            raise ValueError("invalid visual motion parameters")
        self.threshold = float(checkpoint["threshold"])
        if not 0 < self.threshold < 1:
            raise ValueError("invalid visual interest threshold")

    def locate(self, obs, offset=0):
        from scipy.spatial.transform import Rotation

        from loopy.perception.fusion import Calibration

        geometry = obs.get("visual_camera")
        end = len(obs["exposure"]) - offset
        stamps = obs["exposure"][:end]
        if not geometry or len(stamps) < 2 or stamps[-2] < 0:
            return None
        if not 0.18 <= stamps[-1] - stamps[-2] <= 1.55:
            return None
        if not 0 <= float(obs["time"][0]) - stamps[-1] <= (1.95 if offset else 0.95):
            return None
        frames = obs["rgb"][:end]
        height, width = frames.shape[1:3]
        k = np.asarray(geometry["k"])
        mount = np.asarray(geometry["mount"])
        poses = np.asarray(obs["poses"][end - 2 : end])
        rotations = (
            Rotation.from_euler("xyz", poses[:, :3], degrees=True).as_matrix()
            @ mount[:3, :3]
        )
        before, after = aligned_pair(frames[-2], frames[-1], *rotations, k)
        inputs = torch.from_numpy(np.concatenate((before, after), axis=2)).permute(
            2, 0, 1
        )
        with torch.inference_mode():
            scores = self.model(inputs[None])[0].sigmoid().numpy()
        if obs.get("tracking_face"):
            box = obs.get("tracked_face_box")
            if offset or box is None:
                return None
            # Suppress the tracked person's head and adjoining shoulders only on
            # the matching exposure. An independently moving object can still win.
            x, y, w, h = box
            rows, cols = scores.shape
            left, top = max(0, int((x-.30*w)*cols)), max(0, int((y-.18*h)*rows))
            right = min(cols, int(np.ceil((x+1.30*w)*cols)))
            bottom = min(rows, int(np.ceil((y+1.48*h)*rows)))
            scores[top:bottom, left:right] = -np.inf
            if not np.isfinite(scores).any():
                return None
        iy, ix = np.unravel_index(np.argmax(scores), scores.shape)
        features = displacement_features(before, after, iy, ix, scores[iy, ix])
        normalized = np.clip((features - self.mean) / self.scale, -8, 8)
        logit = self.weights[0] + np.dot(normalized, self.weights[1:])
        if logit < np.log(self.threshold / (1 - self.threshold)):
            return None
        if offset:
            # The earlier localized patch must still be visible after the head moves.
            current_rotation = (
                Rotation.from_euler(
                    "xyz", obs["poses"][-1][:3], degrees=True
                ).as_matrix()
                @ mount[:3, :3]
            )
            warp = k @ current_rotation.T @ rotations[-1] @ np.linalg.inv(k)
            pos = warp @ [
                (ix + 0.5) * width / scores.shape[1],
                (iy + 0.5) * height / scores.shape[0],
                1.0,
            ]
            if pos[2] <= 0:
                return None
            x, y = np.rint(pos[:2] / pos[2] * [160 / width, 96 / height]).astype(int)
            if not (10 <= x < 150 and 10 <= y < 86):
                return None
            prev, curr = aligned_pair(
                frames[-1], obs["rgb"][-1], rotations[-1], current_rotation, k
            )
            patch = prev[y - 6 : y + 7, x - 6 : x + 7]
            area = curr[y - 9 : y + 10, x - 9 : x + 10]
            distance = cv2.matchTemplate(area, patch, cv2.TM_SQDIFF).min() / patch.size
            if distance > 24**2 or patch.std(axis=(0, 1)).max() < 8:
                return None
        calibration = Calibration(k, None, width, height, mount)
        return calibration.gaze(
            poses[-1],
            1000 * (iy + 0.5) / scores.shape[0],
            1000 * (ix + 0.5) / scores.shape[1],
        )

    def action(self, bank, obs):
        if obs["remaining"][0] > 0.06 or obs.get("playback_turn"):
            return None
        for age in range(min(2, len(obs["exposure"]) - 1)):
            if age and obs["exposure"][-2] < obs["issued"][0]:
                break
            point = self.locate(obs, offset=age)
            if point is None:
                continue
            capture_yaw = obs["poses"][-1 - age][2]
            if (
                age
                and abs(point[0] - capture_yaw) - abs(point[0] - obs["state"][2])
                >= self.revisit_deg
            ):
                return None
            # Leave peripheral room in view after the glance. A subsequent movement
            # can then change which subject gets the next performance.
            yaw = capture_yaw + self.gaze_gain * (point[0] - capture_yaw)
            action = inspect_target(bank, obs, (yaw, point[1]), self.configs)
            if action is not None:
                from .style_bank import action_key

                if self.expression is not None:
                    action = self.expression.apply(
                        action, obs, point[0] >= capture_yaw, bank.style_index(obs)
                    )
                self.proposed = (obs["exposure"][-1], action_key(action))
            return action
        return None


def inspect_target(bank, observation, point, configs):
    """Coordinate the torso and expressive axes while looking at a visible location."""
    from loopy.motion.body import Pose

    from .actions import empty_action
    from .conversation_contract import AXES
    from .style_bank import LIMIT, origin
    from .waypoint_timing import rehearses, retime

    state = observation["state"]
    start = origin(state)
    drive = float(np.clip(observation["modes"][2], 0, 1))
    yaw, pitch, roll, body, height, forward, lateral = (
        AXES.index(k)
        for k in (
            "yaw_deg",
            "pitch_deg",
            "roll_deg",
            "body_yaw_deg",
            "height_mm",
            "forward_mm",
            "lateral_mm",
        )
    )
    if (
        np.linalg.norm(np.asarray(point) - start[[yaw, pitch]] * LIMIT[[yaw, pitch]])
        < 4
    ):
        return None
    source = bank.action("state-delivery-curiosity", observation)
    count = int(source["count"])
    if not count:
        return None
    beats = [0, count // 2, count - 1]
    raw = np.where(source["axes"][beats], source["target"][beats], start)
    measured = Pose(*state)
    for share, pitch_cap, yaw_step, lean in configs:
        target = start + (raw - start) * (0.2 + 0.8 * drive)
        goal = np.array(point) * (0.60 + 0.40 * drive) + start[[yaw, pitch]] * LIMIT[
            [yaw, pitch]
        ] * (0.40 - 0.40 * drive)
        goal[0] = np.clip(goal[0], measured.yaw - yaw_step, measured.yaw + yaw_step)
        goal[1] = np.clip(goal[1], -10, pitch_cap)
        for beat, (gaze, torso) in enumerate(((0.18, 0.34), (0.74, 0.90), (1.0, 1.0))):
            target[beat, [yaw, pitch]] = start[[yaw, pitch]] + gaze * (
                goal / LIMIT[[yaw, pitch]] - start[[yaw, pitch]]
            )
            target[beat, body] = start[body] + torso * (
                share * goal[0] / LIMIT[body] - start[body]
            )
        target[:, height] = max(measured.z * 1000, 1.0) / LIMIT[height]
        target[:, roll] = start[roll] + lean * (target[:, roll] - start[roll])
        target[:, [forward, lateral]] = start[[forward, lateral]]
        action = empty_action(9)
        action["count"] = 3
        action["axes"][:3] = 1
        action["target"][:3] = np.clip(target, -1, 1)
        action["seconds"][:3, 0] = [0.34, 0.38, 0.26]
        action = retime(action, measured, 1.0)
        if action is not None and rehearses(action, state):
            return action
    return None

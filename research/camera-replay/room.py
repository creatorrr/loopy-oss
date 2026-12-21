"""Local view synthesis using the archived metric walkthrough and its observed surfels."""

import json
from pathlib import Path

import cv2
import numpy as np
from camera import H, K, W, digest

WALK = "camera-20261101T062519Z-5a13b6-window32"
HOLDOUT = "camera-20261101T074411Z-f27319"
CALIB = "structures/surfaces-20261101T071208Z-7ab6a5/surfaces.json"
CLOUD = "corrections/trial-20261101T072215Z-e89e6b/comparison-data.npz"


class Room:
    def __init__(self, root):
        self.root = Path(root)
        source = self.root / "results" / WALK
        cal = json.loads((source / CALIB).read_text())
        self.hashes = {
            name: digest(source / name) for name in (CALIB, CLOUD, "predictions.npz")
        }
        if (
            self.hashes["predictions.npz"] != cal["source"]["predictions_sha256"]
            or cal["units"] != "metres"
        ):
            raise ValueError("Walkthrough calibration does not match its predictions")
        self.metric = np.array(cal["raw_to_export"])
        with np.load(source / CLOUD) as data:
            xyz, rgb = data["original_points_m"], data["colors"]
        # One observed sample per 8 mm cell. The source export already applied
        # its confidence filter. Do not insert the inferred floor/wall fills.
        cells = np.floor(xyz / 0.008).astype(np.int32)
        cell_ids = np.ravel_multi_index(
            (cells - cells.min(axis=0)).T, np.ptp(cells, axis=0) + 1
        )
        _, keep = np.unique(cell_ids, return_index=True)
        self.xyz = np.ascontiguousarray(xyz[keep], dtype=np.float32)
        self.rgb = rgb[keep, :3].astype(np.uint8)
        self.base = self.place_base(cal)
        with np.load(source / "predictions.npz") as data:
            self.images = (
                np.rint(data["images"].transpose(0, 2, 3, 1) * 255)
                .clip(0, 255)
                .astype(np.uint8)
            )
            self.z_maps = data["depth"][..., 0]
            self.intrinsics = data["intrinsic"]
            extrinsic = data["extrinsic"]
        self.scale = np.linalg.norm(self.metric[:3, 0])
        self.room_to_source = []
        for raw in extrinsic:
            raw_pose = np.eye(4)
            raw_pose[:3] = raw
            # camera metres = global scale times raw camera coordinates
            metric_view = (raw_pose @ np.linalg.inv(self.metric))[:3] * self.scale
            self.room_to_source.append(metric_view)
        self.room_to_source = np.array(self.room_to_source)
        self.centers = -np.einsum(
            "nji,nj->ni", self.room_to_source[:, :, :3], self.room_to_source[:, :, 3]
        )
        self.forward = self.room_to_source[:, 2, :3]

    def place_base(self, cal):
        raw = np.array([p["raw_xyz"] for p in cal["inputs"]["scale_points"]])
        edge = raw @ self.metric[:3, :3].T + self.metric[:3, 3]
        middle = edge.mean(axis=0)
        along = edge[1] - edge[0]
        along[2] = 0
        along /= np.linalg.norm(along)
        inward = np.cross([0.0, 0.0, 1.0], along)
        nearby = self.xyz[np.abs(self.xyz[:, 2] - middle[2]) < 0.045] - middle
        nearby = nearby[np.abs(np.einsum("ij,j->i", nearby, along)) < 0.46]
        nearby = np.einsum("ij,j->i", nearby, inward)
        if np.sum((nearby < -0.08) & (nearby > -0.9)) > np.sum(
            (nearby > 0.08) & (nearby < 0.9)
        ):
            inward *= -1
        # The initial gaze is ~28 degrees right of the virtual base.
        left = np.cross([0.0, 0.0, 1.0], inward)
        yaw = np.deg2rad(28.0)
        front = inward * np.cos(yaw) + left * np.sin(yaw)
        base = np.eye(4)
        base[:3, :3] = np.column_stack(
            [front, np.cross([0.0, 0.0, 1.0], front), [0.0, 0.0, 1.0]]
        )
        base[:3, 3] = middle + inward * 0.03
        return base

    def texture(self, rgb, depth, camera, k):
        # Sample the source photograph only where its depth agrees with the
        # destination surface. A nearby camera pointed away cannot supply color.
        valid = np.isfinite(depth)
        if not valid.any():
            return rgb
        y, x = np.indices(depth.shape, dtype="float32")
        z = np.where(valid, depth, 0.0)
        local = np.stack(
            [(x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z], axis=-1
        ).astype("float32")
        distance = np.linalg.norm(self.centers - camera[:3, 3], axis=1)
        view_cost = distance + 1.2 * (1 - self.forward @ camera[:3, 2])
        for index in np.argsort(view_cost)[:4]:
            trans = self.room_to_source[index] @ camera
            src = cv2.transform(local, trans.astype("float32"))
            positive_z = np.maximum(src[:, :, 2], 0.001)
            sk = self.intrinsics[index]
            u = src[:, :, 0] * sk[0, 0] / positive_z + sk[0, 2]
            v = src[:, :, 1] * sk[1, 1] / positive_z + sk[1, 2]
            measured = (
                cv2.remap(self.z_maps[index], u, v, cv2.INTER_NEAREST) * self.scale
            )
            match = (
                valid
                & (src[:, :, 2] > 0.035)
                & (measured > 0)
                & (abs(measured - src[:, :, 2]) < np.maximum(0.035, 0.035 * measured))
            )
            color = cv2.remap(self.images[index], u, v, cv2.INTER_LINEAR)
            rgb[match] = color[match]
            valid[match] = False
        return rgb

    def view(self, camera, k=K, size=(W, H), *, photo_color=True):
        """Depth-test observed samples with a bounded metric surfel footprint."""
        width, height = size
        # Transform the cloud with one affine operation (OpenCV native SIMD).
        rot = camera[:3, :3].T
        transform = np.column_stack([rot, -rot @ camera[:3, 3]]).astype("float32")
        pts = cv2.transform(self.xyz.reshape(-1, 1, 3), transform).reshape(-1, 3)
        valid = pts[:, 2] > 0.035
        points = pts[valid]
        x = np.rint(k[0, 0] * points[:, 0] / points[:, 2] + k[0, 2]).astype(int)
        y = np.rint(k[1, 1] * points[:, 1] / points[:, 2] + k[1, 2]).astype(int)
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        ids = y[inside] * width + x[inside]
        z = points[inside, 2]
        depths = np.full(width * height, np.inf, np.float32)
        np.minimum.at(depths, ids, z)
        front = z == depths[ids]
        rgb = np.zeros((height * width, 3), np.uint8)
        rgb[ids[front]] = self.rgb[np.flatnonzero(valid)[inside][front]]
        observed = np.isfinite(depths)
        if observed.any():
            dist, labels = cv2.distanceTransformWithLabels(
                (~observed).reshape(height, width).astype("uint8"),
                cv2.DIST_L2,
                5,
                labelType=cv2.DIST_LABEL_PIXEL,
            )
            sources = np.flatnonzero(observed)[labels.ravel() - 1]
            # A fixed pixel radius leaves a tabletop perforated at eye height.
            # Bound support to 12 mm at the observed depth and eight output pixels.
            radius = np.clip(0.012 * k[0, 0] / depths[sources], 1.5, 8.0)
            supported = dist.ravel() <= radius
            nearest = sources[supported]
            rgb[supported] = rgb[nearest]
            depths[supported] = depths[nearest]
        rgb, depths = rgb.reshape(height, width, 3), depths.reshape(height, width)
        if photo_color:
            rgb = self.texture(rgb, depths, camera, k)
        return rgb, depths

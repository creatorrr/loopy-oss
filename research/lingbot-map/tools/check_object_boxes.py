"""Offline object-box invariants; no reconstruction or private media required."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from annotated_cloud import digest, run as make_trial, to_original
from check_annotated_cloud import fixture
from object_boxes import observed_box, run, select_support, validate_objects


def object_annotations():
    return {"version": 1, "source": {"scan": "synthetic", "predictions_sha256": "a" * 64},
            "image_size": [960, 540], "objects": [
                {"id": "table", "label": "Table", "category": "table", "confidence": "medium", "notes": "Visible surface only",
                 "observations": [{"frame_index": 0, "polygon": [[100, 100], [600, 100], [600, 400], [100, 400]]}]}]}


class ObjectChecks(unittest.TestCase):
    def test_pixel_mapping_and_exact_source_frame(self):
        annotations = object_annotations()
        pixels = np.array([[100, 100], [300, 150], [100, 100], [400, 200]], np.uint16)
        arrays = {"original_points": np.zeros((4, 3)), "source_frame": np.array([0, 0, 1, 0]),
                  "pixel_uv": pixels, "keep_mask": np.array([True, True, True, False])}
        selected, observations, overlaps = select_support(arrays, annotations, [518, 294])
        self.assertEqual(selected[0].tolist(), [0, 1])
        self.assertEqual(observations[0][0]["silhouette_points"], 2)
        self.assertEqual(overlaps, [0])
        original = to_original(pixels, np.array([960, 540]), (294, 518))
        self.assertGreater(original[1, 0], 500)

    def test_separate_and_overlapping_objects(self):
        annotations = object_annotations()
        second = copy.deepcopy(annotations["objects"][0])
        second.update(id="chair", label="Chair", category="chair")
        second["observations"][0]["polygon"] = [[500, 100], [900, 100], [900, 400], [500, 400]]
        annotations["objects"].append(second)
        arrays = {"original_points": np.zeros((3, 3)), "source_frame": np.zeros(3, int),
                  "pixel_uv": np.array([[100, 100], [300, 150], [420, 150]]), "keep_mask": np.ones(3, bool)}
        selected, _, overlaps = select_support(arrays, annotations, [518, 294])
        self.assertEqual(selected[0].tolist(), [0])
        self.assertEqual(selected[1].tolist(), [2])
        self.assertEqual(overlaps, [1, 1])

    def test_right_handed_transformed_box_and_outlier(self):
        rng = np.random.default_rng(10)
        theta = .7
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        # Rotate the room up axis too, so no world-axis convention is assumed.
        tilt = np.array([[1., 0, 0], [0, .8, -.6], [0, .6, .8]])
        rotation = tilt @ rotation
        translation = np.array([7., -4., 3.])
        points = np.einsum("nj,ij->ni", rng.uniform(-.5, .5, (2000, 3)) * [4, 2, 1], rotation) + translation
        points = np.vstack([points, [[1000, 2000, -4000]]])
        original = points.copy()
        result = observed_box(points, rotation[:, 2], rotation[:, 0])
        axes = np.array(result["axes_columns_raw"])
        self.assertTrue(np.allclose(axes.T @ axes, np.eye(3), atol=1e-10))
        self.assertAlmostEqual(np.linalg.det(axes), 1)
        self.assertTrue(np.allclose(axes[:, 2], rotation[:, 2]))
        self.assertLess(np.linalg.norm(np.array(result["center_raw"]) - translation), .15)
        self.assertTrue(np.allclose(result["size_raw"], [4, 2, 1], rtol=.1))
        self.assertFalse(result["retained_mask"][-1])
        self.assertTrue(np.array_equal(points, original))

    def test_degenerate_extent_not_inflated(self):
        u, v = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(-.5, .5, 20))
        points = np.column_stack([u.ravel(), v.ravel(), np.ones(u.size) * 2])
        result = observed_box(points, [0, 0, 1])
        self.assertEqual(result["size_raw"][2], 0)
        self.assertIn(2, result["degenerate_axes"])
        with self.assertRaises(ValueError):
            observed_box(points[:2], [0, 0, 1])

    def test_invalid_schema(self):
        annotations = object_annotations()
        report = {"source": annotations["source"], "image_size": [960, 540], "frame_count": 2}
        validate_objects(annotations, report)
        for key in ("hash", "frame", "outside", "confidence"):
            invalid = copy.deepcopy(annotations)
            if key == "hash":
                invalid["source"]["predictions_sha256"] = "wrong"
            elif key == "frame":
                invalid["objects"][0]["observations"][0]["frame_index"] = 2
            elif key == "outside":
                invalid["objects"][0]["observations"][0]["polygon"][0] = [1000, 0]
            else:
                invalid["objects"][0]["confidence"] = "certain"
            with self.assertRaises(ValueError, msg=key):
                validate_objects(invalid, report)

    def test_versioned_export_and_immutable_transformed_camera_input(self):
        annotations, data, _ = fixture()
        angle = .35
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        translation = np.array([3., -2., 1.])
        extrinsics = np.repeat(np.eye(4)[None], 2, axis=0)
        extrinsics[:, :3, :3] = rotation.T
        extrinsics[:, :3, 3] = -rotation.T @ translation
        with tempfile.TemporaryDirectory(prefix="object-boxes-") as temporary:
            root = Path(temporary)
            source = root / "results" / "synthetic"
            source.mkdir(parents=True)
            confidence = np.full_like(data["confidence"], .1)
            confidence[:, 6:22, 6:22] = 2
            np.savez_compressed(source / "predictions.npz", depth=data["depth"][..., None],
                                depth_conf=confidence, intrinsic=data["intrinsic"], extrinsic=extrinsics,
                                images=data["images"].transpose(0, 3, 1, 2) / 255.)
            annotations["source"]["predictions_sha256"] = digest(source / "predictions.npz")
            annotation_path = root / "surfaces.json"
            annotation_path.write_text(json.dumps(annotations))
            trial, report = make_trial(root, "synthetic", annotation_path)
            objects = object_annotations()
            objects["source"] = annotations["source"]
            objects["image_size"] = [28, 28]
            objects["objects"][0]["observations"] = [
                {"frame_index": frame, "polygon": [[6, 6], [21, 6], [21, 21], [6, 21]]} for frame in (0, 1)]
            object_path = root / "objects.json"
            object_path.write_text(json.dumps(objects))
            hashes = {p.name: digest(p) for p in trial.iterdir() if p.is_file()}
            annotation_before = digest(object_path)
            output, payload = run(trial, object_path)
            again, _ = run(trial, object_path)
            self.assertNotEqual(output, again)
            self.assertEqual(payload["objects"][0]["status"], "observed_extent")
            self.assertEqual(len(payload["objects"][0]["observed_frame_support"]), 2)
            self.assertIsNone(payload["objects"][0]["size_approx_m"])
            self.assertTrue((output / "support.npz").exists())
            self.assertEqual(hashes, {p.name: digest(p) for p in trial.iterdir() if p.is_file()})
            self.assertEqual(digest(object_path), annotation_before)
            self.assertEqual(payload["source"]["predictions_sha256"], annotations["source"]["predictions_sha256"])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--browser"]:
        from check_annotated_cloud import browser_smoke
        browser_smoke(with_objects=True)
    else:
        unittest.main(verbosity=2)

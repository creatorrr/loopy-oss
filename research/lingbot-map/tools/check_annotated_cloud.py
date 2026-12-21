"""Offline invariants and a complete synthetic export; no private-data fixture."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from annotated_cloud import (correct_regions, digest, inside_polygon, make_fill,
                             normal_map, run, validate_annotations, validate_predictions,
                             multiply3, dot3, prepare_arrays, reference_matches)
from annotated_viewer import comparison_points, load_trial


def fixture(curved=False):
    h = w = 28
    v, u = np.indices((h, w))
    base = 2 + (.002 * (u - 14) ** 2 if curved else np.zeros((h, w)))
    depth = np.stack([base, base + .05]).astype(np.float32)
    intrinsic = np.repeat(np.array([[[30., 0, 14], [0, 30, 14], [0, 0, 1]]]), 2, axis=0)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    confidence = np.ones((2, h, w), np.float32)
    images = np.full((2, h, w, 3), 100, np.uint8)
    data = dict(depth=depth, intrinsic=intrinsic, poses=poses, confidence=confidence,
                images=images, threshold=.5, median_depth=2., image_size=np.array([w, h]))
    data["normal_maps"] = [normal_map(d, k, p, 2.)[0] for d, k, p in zip(depth, intrinsic, poses)]
    region = dict(id="surface", label="Surface", kind="plane", constraint="free", frame_index=0,
                  polygon=[[6, 6], [21, 6], [21, 21], [6, 21]],
                  fit_points=[[8, 8], [19, 8], [8, 19]], enabled=True, fill=True, notes="Synthetic")
    annotations = dict(version=1, source=dict(scan="synthetic", predictions_sha256="a" * 64),
                       image_size=[w, h], regions=[region], notes=[])
    uv = np.array([[14, 14], [15, 15], [3, 3], [14, 14], [16, 14]])
    z = np.array([2.05, 2.5, 2.05, 2.06, 2.04])
    rays = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(intrinsic[0]).T
    normals = np.tile([0., 0., 1.], (len(uv), 1))
    normals[-1] = [1, 0, 0]
    arrays = dict(original_points=(rays * z[:, None]).astype(np.float32), normals=normals,
                  source_frame=np.ones(len(uv), np.uint16), colors=np.full((len(uv), 3), 100, np.uint8))
    return annotations, data, arrays


class GeometryChecks(unittest.TestCase):
    def test_non_blas_contractions_match_scalar_under_strict_fp(self):
        # >=2k rows activates the affected Accelerate path on the native Mac.
        values = np.linspace(-1.7, 1.7, 4096 * 3).reshape(4096, 3)
        matrix = np.array([[.75, -.25, .125], [.5, .625, -.375], [-.125, .25, .875]])
        vector = np.array([.25, -.5, .75])
        before = np.geterr().copy()
        for layout in (values, values[::2], values.reshape(64, 64, 3), values[:0], values[0]):
            with np.errstate(all="raise"):
                result = multiply3(layout, matrix)
                dotted = dot3(layout, vector)
            flat = layout.reshape(-1, 3)
            scalar = np.array([[math.fsum(float(row[j]) * float(matrix[j, k]) for j in range(3))
                                for k in range(3)] for row in flat]).reshape(layout.shape)
            scalar_dot = np.array([math.fsum(float(row[j]) * float(vector[j]) for j in range(3))
                                   for row in flat]).reshape(layout.shape[:-1])
            np.testing.assert_allclose(result, scalar, atol=1e-15, rtol=1e-15)
            np.testing.assert_allclose(dotted, scalar_dot, atol=1e-15, rtol=1e-15)
        self.assertEqual(np.geterr(), before, "Arithmetic changed global error settings")
        with self.assertRaises(ValueError):
            multiply3(np.array([[np.inf, 1, 1]]), np.eye(3))
        with self.assertRaises(ValueError):
            dot3(np.array([[1, 1, np.nan]]), vector)

    def test_large_synthetic_arithmetic_path_under_strict_fp(self):
        annotations, data, _ = fixture()
        h = w = 98
        data["depth"] = np.stack([np.full((h, w), 2.), np.full((h, w), 2.04)])
        data["confidence"] = np.ones((2, h, w))
        data["images"] = np.full((2, h, w, 3), 100, np.uint8)
        data["intrinsic"][:] = [[90, 0, 49], [0, 90, 49], [0, 0, 1]]
        data["image_size"] = np.array([w, h])
        region = annotations["regions"][0]
        region.update(polygon=[[5, 5], [92, 5], [92, 92], [5, 92]],
                      fit_points=[[10, 10], [85, 10], [10, 85]])
        annotations["image_size"] = [w, h]
        with np.errstate(all="raise"):
            arrays = prepare_arrays(data, stride=1)
            ids, _, _ = reference_matches(arrays["original_points"], region, data, .2)
            corrected, models, reports, *_ = correct_regions(arrays, annotations, data, cap=.1)
            fill = make_fill(region, models[0], data, .1)
        self.assertGreater(len(ids), 2000)
        self.assertGreater(reports[0]["moved_points"], 2000)
        self.assertTrue(np.isfinite(corrected["corrected_points"]).all())
        self.assertTrue(np.isfinite(fill["vertices"]).all())

    def test_concave_mask(self):
        polygon = [[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]]
        self.assertEqual(inside_polygon([[.5, 3], [3, .5], [3, 3], [5, 5], [1, 2]], polygon).tolist(),
                         [True, True, False, False, True])

    def test_normal_only_cap_nonmember_and_immutable(self):
        annotations, data, arrays = fixture()
        before = {k: v.copy() for k, v in arrays.items()}
        result, models, reports, *_ = correct_regions(arrays, annotations, data, strength=1, cap=.03)
        self.assertEqual(result["region_id"].tolist(), [0, -1, -1, 0, -1])
        self.assertTrue(np.array_equal(result["corrected_points"][[1, 2, 4]], arrays["original_points"][[1, 2, 4]]))
        self.assertTrue(np.array_equal(result["corrected_points"][:, :2], arrays["original_points"][:, :2]))
        self.assertLessEqual(np.linalg.norm(result["corrected_points"] - arrays["original_points"], axis=1).max(), .030001)
        self.assertGreater(reports[0]["moved_points"], 0)
        for key in arrays:
            self.assertTrue(np.array_equal(arrays[key], before[key]), key)
        self.assertLess(reports[0]["rms_after_raw"], reports[0]["rms_before_raw"])

    def test_zero_and_disabled_identity(self):
        annotations, data, arrays = fixture()
        for strength, enabled in [(0, True), (1, False)]:
            annotations["regions"][0]["enabled"] = enabled
            result, *_ = correct_regions(arrays, annotations, data, strength=strength, cap=.1)
            self.assertTrue(np.array_equal(result["corrected_points"], arrays["original_points"]))
            self.assertTrue(result["keep_mask"].all())

    def test_empty_and_partially_unreliable_anchors(self):
        annotations, data, arrays = fixture()
        annotations["regions"][0]["fit_points"] = []
        validate_annotations(annotations, "synthetic", "a" * 64, 2)
        result, _, reports, *_ = correct_regions(arrays, annotations, data, cap=.1)
        self.assertGreater(reports[0]["moved_points"], 0)
        annotations["regions"][0]["fit_points"] = [[8, 8], [19, 8], [8, 19], [19, 19]]
        data["confidence"][0, 19, 19] = .1
        result, _, reports, *_ = correct_regions(arrays, annotations, data, cap=.1)
        self.assertEqual(reports[0]["fit_anchors_dropped"], 1)
        self.assertEqual(len(reports[0]["fit_anchor_confidences"]), 4)
        self.assertGreater(reports[0]["moved_points"], 0)
        data["confidence"][0, 8, 8] = .1
        result, _, reports, *_ = correct_regions(arrays, annotations, data, cap=.1)
        self.assertEqual(reports[0]["status"], "skipped")
        self.assertTrue(np.array_equal(result["corrected_points"], arrays["original_points"]))
        annotations["regions"][0].update(kind="reference_surface", fill=False, fit_points=[])
        validate_annotations(annotations, "synthetic", "a" * 64, 2)

    def test_conflicting_regions_abstain(self):
        annotations, data, arrays = fixture()
        second = copy.deepcopy(annotations["regions"][0])
        second["id"] = "other"
        annotations["regions"].append(second)
        result, _, reports, *_ = correct_regions(arrays, annotations, data, cap=.1)
        self.assertTrue(np.array_equal(result["corrected_points"], arrays["original_points"]))
        self.assertTrue(result["keep_mask"].all())
        self.assertTrue(np.all(result["region_id"] == -1))
        self.assertGreater(int(result["overlap_mask"].sum()), 0)
        self.assertTrue(all(r["overlap_abstentions"] > 0 for r in reports))

    def test_curvature_untouched_and_conservative_cleanup(self):
        annotations, data, arrays = fixture(curved=True)
        region = annotations["regions"][0]
        region.update(kind="reference_surface", fill=False)
        region.pop("fit_points")
        arrays["source_frame"][[0, 3]] = [0, 1]
        arrays["original_points"][0] = [0, 0, 2.]
        result, _, reports, *_ = correct_regions(arrays, annotations, data, cap=.1)
        self.assertTrue(np.array_equal(result["corrected_points"], arrays["original_points"]))
        self.assertTrue(result["keep_mask"][0], "Reference-frame surface was deleted")
        self.assertFalse(result["keep_mask"][3], "Confident close back layer was retained")
        self.assertTrue(result["keep_mask"][[1, 2, 4]].all(), "Distant/outside/normal-inconsistent points deleted")
        self.assertGreater(reports[0]["suppressed_points"], 0)
        zero, *_ = correct_regions(arrays, annotations, data, cap=.1, strength=0)
        self.assertTrue(zero["keep_mask"].all())
        arrays["normals"][3] *= -1
        back, *_ = correct_regions(arrays, annotations, data, cap=.1)
        self.assertTrue(back["keep_mask"][3], "Opposite-facing observed back was suppressed")
        arrays["colors"][:] = 250
        different, *_ = correct_regions(arrays, annotations, data, cap=.1)
        self.assertTrue(different["keep_mask"].all(), "Dissimilar object was suppressed")

    def test_fill_concavity_and_occluder(self):
        annotations, data, arrays = fixture()
        region = annotations["regions"][0]
        region["polygon"] = [[6, 6], [21, 6], [21, 11], [11, 11], [11, 21], [6, 21]]
        region["fit_points"] = [[8, 8], [19, 8], [8, 19]]
        _, models, *_ = correct_regions(arrays, annotations, data, cap=.1)
        data["depth"][0, 7:10, 14:17] = 1.5
        mesh = make_fill(region, models[0], data, .1, stride=1)
        self.assertGreater(len(mesh["faces"]), 0)
        self.assertTrue(np.allclose(mesh["vertices"][:, 2], 2))
        projected = mesh["vertices"] @ data["intrinsic"][0].T
        uv = projected[:, :2] / projected[:, 2, None]
        triangles = uv[mesh["faces"]]
        self.assertTrue(inside_polygon(triangles.mean(axis=1), region["polygon"]).all())
        self.assertFalse(np.any((uv[:, 0] >= 14) & (uv[:, 0] <= 16) & (uv[:, 1] >= 7) & (uv[:, 1] <= 9)))

    def test_schema_and_bad_calibration(self):
        annotations, data, _ = fixture()
        validate_annotations(annotations, "synthetic", "a" * 64, 2)
        for change in ("hash", "bounds", "collinear", "curved_fill"):
            a = copy.deepcopy(annotations)
            if change == "hash":
                a["source"]["predictions_sha256"] = "b" * 64
            elif change == "bounds":
                a["regions"][0]["polygon"][0] = [-1, 2]
            elif change == "collinear":
                a["regions"][0]["fit_points"] = [[7, 7], [8, 8], [9, 9]]
            else:
                a["regions"][0]["kind"] = "reference_surface"
            with self.assertRaises(ValueError, msg=change):
                validate_annotations(a, "synthetic", "a" * 64, 2)
        extrinsic = data["poses"][:, :3].copy()
        validate_predictions(data["depth"], data["confidence"], data["intrinsic"], extrinsic, data["images"])
        extrinsic[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            validate_predictions(data["depth"], data["confidence"], data["intrinsic"], extrinsic, data["images"])

    def test_complete_export_source_hash(self):
        annotations, data, _ = fixture()
        with tempfile.TemporaryDirectory(prefix="annotated-offline-") as temporary:
            root = Path(temporary)
            source = root / "results" / "synthetic"
            source.mkdir(parents=True)
            confidence = np.full_like(data["confidence"], .1)
            confidence[:, 6:22, 6:22] = 2
            np.savez_compressed(source / "predictions.npz", depth=data["depth"][..., None],
                                depth_conf=confidence, intrinsic=data["intrinsic"], extrinsic=data["poses"][:, :3],
                                images=data["images"].transpose(0, 3, 1, 2) / 255.)
            before = digest(source / "predictions.npz")
            annotations["source"]["predictions_sha256"] = before
            path = root / "annotation.json"
            path.write_text(json.dumps(annotations))
            first, report = run(root, "synthetic", path, stride=3)
            second, _ = run(root, "synthetic", path, strength=0)
            self.assertNotEqual(first, second)
            self.assertEqual(digest(source / "predictions.npz"), before)
            self.assertGreater(report["moved_points"], 0)
            self.assertEqual(report["units"], "reconstruction units")
            self.assertIsNone(report["metres_per_raw_unit"])
            self.assertTrue((first / "original.ply").exists())
            self.assertTrue((first / "artifacts.json").exists())
            loaded, _, _, _ = load_trial(first)
            indexes = np.arange(len(loaded["original_points"]))
            original, colors, ghosts = comparison_points(loaded, indexes, set())
            self.assertTrue(np.array_equal(original, loaded["original_points"]))
            self.assertEqual(len(ghosts), 0)
            corrected, _, _ = comparison_points(loaded, indexes, {0})
            self.assertTrue(np.array_equal(corrected, loaded["corrected_points"]))
            with np.load(second / "comparison.npz") as exported:
                self.assertTrue(np.array_equal(exported["original_points"], exported["corrected_points"]))
                self.assertTrue(exported["keep_mask"].all())
            annotations["source"]["predictions_sha256"] = "bad"
            path.write_text(json.dumps(annotations))
            with self.assertRaises(ValueError):
                run(root, "synthetic", path)
            self.assertEqual(len(list((source / "annotation-corrections").iterdir())), 2)


def browser_smoke(with_objects=False):
    """Optional isolated Chrome check; creates synthetic files under /tmp only."""
    import subprocess
    import sys
    import time
    import urllib.request
    import asyncio
    from playwright.async_api import async_playwright

    annotations, data, _ = fixture()
    with tempfile.TemporaryDirectory(prefix="annotated-browser-") as temporary:
        root = Path(temporary)
        source = root / "results" / "synthetic"
        source.mkdir(parents=True)
        confidence = np.full_like(data["confidence"], .1)
        confidence[:, 6:22, 6:22] = 2
        np.savez_compressed(source / "predictions.npz", depth=data["depth"][..., None],
                            depth_conf=confidence, intrinsic=data["intrinsic"], extrinsic=data["poses"][:, :3],
                            images=data["images"].transpose(0, 3, 1, 2) / 255.)
        annotations["source"]["predictions_sha256"] = digest(source / "predictions.npz")
        path = root / "annotations.json"
        path.write_text(json.dumps(annotations))
        trial, _ = run(root, "synthetic", path)
        object_arguments = []
        if with_objects:
            from object_boxes import run as create_boxes
            object_path = root / "objects.json"
            object_path.write_text(json.dumps({"version": 1, "source": annotations["source"],
                "image_size": annotations["image_size"], "objects": [{"id": "observed_surface", "label": "Observed surface",
                "category": "surface", "notes": "Synthetic test only", "confidence": "medium",
                "observations": [{"frame_index": 0, "polygon": annotations["regions"][0]["polygon"]}]}]}))
            directory, _ = create_boxes(trial, object_path)
            object_arguments = ["--objects", str(directory)]
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with (root / "server.log").open("w+") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("annotated_viewer.py")),
                                        "--trial", str(trial), "--port", str(port), *object_arguments], stdout=log, stderr=log)
            try:
                url = f"http://127.0.0.1:{port}"
                for _ in range(100):
                    if process.poll() is not None:
                        log.seek(0)
                        raise AssertionError(log.read())
                    try:
                        urllib.request.urlopen(url, timeout=.5).close()
                        break
                    except OSError:
                        time.sleep(.1)
                async def check_page():
                    playwright = await async_playwright().start()
                    browser = None
                    try:
                        browser = await playwright.chromium.launch(channel="chrome", headless=True, timeout=10000)
                        page = await browser.new_page(viewport={"width": 1300, "height": 900})
                        page.set_default_timeout(5000)
                        errors = []
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        await page.goto(url, wait_until="domcontentloaded")
                        await page.get_by_role("heading", name="Annotated room comparison", exact=True).wait_for(timeout=15000)
                        await page.wait_for_timeout(1000)
                        print("Browser connected; checking scene and controls", flush=True)
                        import io
                        from PIL import Image
                        pixels = np.asarray(Image.open(io.BytesIO(await page.screenshot(timeout=5000))).convert("RGB"))[:, :900]
                        scene_variation = np.ptp(pixels.reshape(-1, 3).astype(float), axis=0).max()
                        assert scene_variation > 20, "Blank scene"
                        for mode in ("Original", "Corrected", "Corrected + inferred fills"):
                            await page.locator("input.mantine-Select-input:visible").first.click()
                            await page.get_by_role("option", name=mode, exact=True).click()
                            await page.wait_for_timeout(200)
                        await page.get_by_label("Highlight changed / suppressed points", exact=True).check()
                        toggle = page.get_by_label("Surface · surface", exact=True)
                        if not await toggle.is_visible():
                            await page.get_by_text("Region corrections", exact=True).click()
                        await page.wait_for_timeout(400)
                        await toggle.uncheck()
                        await toggle.check()
                        if with_objects:
                            all_boxes = page.get_by_label("Show object boxes", exact=True)
                            if not await all_boxes.is_visible():
                                await page.get_by_text("Observed object boxes", exact=True).click()
                            await page.wait_for_timeout(400)
                            await all_boxes.uncheck()
                            await all_boxes.check()
                            await page.get_by_label("Observed surface", exact=True).uncheck()
                            await page.get_by_label("Observed surface", exact=True).check()
                        await page.get_by_role("button", name="Room overview", exact=True).click()
                        assert not errors, errors
                    except BaseException as error:
                        print(f"Browser check failed: {type(error).__name__}: {error}", flush=True)
                        raise
                    finally:
                        if browser is not None:
                            try:
                                await asyncio.wait_for(browser.close(), 3)
                            except (asyncio.TimeoutError, Exception):
                                pass
                        try:
                            await asyncio.wait_for(playwright.stop(), 3)
                        except (asyncio.TimeoutError, Exception):
                            pass
                asyncio.run(asyncio.wait_for(check_page(), 45))
                print("PASS: isolated synthetic Chrome startup, three modes, highlight, region undo and overview; "
                      + ("object box/label toggles; " if with_objects else "") + "no browser errors.")
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--browser"]:
        browser_smoke()
    else:
        unittest.main(verbosity=2)

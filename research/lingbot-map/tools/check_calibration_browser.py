"""Exercise controls and real scene clicks on a public office sample only.

The selected surfaces and entered 150 cm are synthetic UI inputs, not a claim
that the public office is physically calibrated. Geometry accuracy is checked
separately with known synthetic coordinates in check_calibration.py.
"""
import json
from pathlib import Path
import time

import numpy as np
from playwright.sync_api import sync_playwright

from calibration_geometry import apply_transform

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "calibration-test-output-v2"


def draft():
    return json.loads((OUT / "draft.json").read_text())


def wait_for(page, condition):
    end = time.time() + 10
    while time.time() < end:
        page.wait_for_timeout(100)
        if (OUT / "draft.json").exists() and condition(draft()):
            return
    raise AssertionError("Expected draft state not reached")


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 1100})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto("http://localhost:8769")
    page.get_by_role("button", name="Pick A and B", exact=True).wait_for(timeout=15000)
    page.wait_for_timeout(2000)
    assert page.get_by_role("button", name="Save calibrated map", exact=True).is_disabled()
    page.get_by_label("Measured length (cm)", exact=True).fill("150")
    page.get_by_label("Measured length (cm)", exact=True).press("Tab")
    wait_for(page, lambda d: d["inputs"]["distance_cm"] == 150)
    page.get_by_role("button", name="Pick A and B", exact=True).click()
    page.get_by_text("Pick A:", exact=True).wait_for()
    page.mouse.click(430, 500)
    wait_for(page, lambda d: d["inputs"]["scale_points"][0] is not None)
    page.get_by_text("Pick B:", exact=True).wait_for()
    page.mouse.click(730, 400)
    wait_for(page, lambda d: d["inputs"]["scale_points"][1] is not None)
    assert page.get_by_role("button", name="Save calibrated map", exact=True).is_disabled()
    page.get_by_role("button", name="Pick three floor points", exact=True).click()
    page.get_by_text("Pick floor 1:", exact=True).wait_for()
    for count, (x, y) in enumerate([(400, 560), (650, 650), (650, 430)], 1):
        page.mouse.click(x, y)
        wait_for(page, lambda d, n=count: len(d["inputs"]["floor_points"]) == n)
    wait_for(page, lambda d: d["solution"] is not None)
    assert page.get_by_role("button", name="Save calibrated map", exact=True).is_enabled()
    before_flip = np.array(draft()["solution"]["floor_normal_raw"])
    page.get_by_label("Flip up direction", exact=True).check()
    wait_for(page, lambda d: d["inputs"]["flip_up"])
    np.testing.assert_allclose(draft()["solution"]["floor_normal_raw"], -before_flip)
    page.get_by_label("Flip up direction", exact=True).uncheck()
    wait_for(page, lambda d: not d["inputs"]["flip_up"])
    page.get_by_role("button", name="Save calibrated map", exact=True).click()
    page.get_by_text("Saved calibrated map.", exact=True).wait_for(timeout=15000)
    latest = json.loads((OUT / "latest.json").read_text())["directory"]
    saved = OUT / latest
    record = json.loads((saved / "calibration.json").read_text())
    with np.load(saved / "room.npz") as room, np.load(ROOT / "results/loop-16-windowed/cloud.npz") as raw:
        restored = apply_transform(room["points_m"], np.array(record["room_to_raw_similarity"]))
        np.testing.assert_allclose(restored, raw["points"], atol=1e-5)
        pose = room["camera_to_room"]
        np.testing.assert_allclose(pose @ room["room_to_camera"], np.broadcast_to(np.eye(4), pose.shape), atol=1e-10)
        assert len(pose) == 16
    assert record["independent_check"]["status"] == "not_selected"
    assert (saved / "room.ply").stat().st_size > 1000
    page.screenshot(path=str(OUT / "saved.png"))
    page.reload()
    page.get_by_role("button", name="Save calibrated map", exact=True).wait_for(timeout=15000)
    assert page.get_by_role("button", name="Save calibrated map", exact=True).is_enabled()
    page.get_by_role("button", name="Undo last point", exact=True).click()
    wait_for(page, lambda d: len(d["inputs"]["floor_points"]) == 2)
    assert page.get_by_role("button", name="Save calibrated map", exact=True).is_disabled()
    assert not errors, errors
    report = {"status": "passed", "source": "public office sample; synthetic calibration inputs", "browser_errors": errors,
              "checks": ["scale input", "scene clicks", "floor fit", "flip up", "versioned export", "raw coordinate round-trip",
                         "rigid camera poses", "no fabricated check result", "page reload", "undo invalidates incomplete calibration"],
              "export": latest}
    (ROOT / "calibration-browser-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    browser.close()

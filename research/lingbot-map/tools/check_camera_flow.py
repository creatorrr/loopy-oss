"""Browser acceptance using a synthetic webcam containing public office frames."""
import json
import os
from pathlib import Path
import time
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
report = {"fixture": "Public office images through Chrome fake-video capture; no physical camera"}
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="chrome", headless=True, args=[
        "--use-fake-device-for-media-stream",
        "--use-fake-ui-for-media-stream",
        f"--use-file-for-fake-video-capture={ROOT / 'synthetic-camera.y4m'}",
    ])
    context = browser.new_context(permissions=["camera"], viewport={"width": 1250, "height": 1000})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"http://localhost:{os.environ.get('LOOPY_CAPTURE_PORT', '8766')}/")
    assert page.locator("#badge").inner_text() == "Camera off"
    assert page.locator("#build").is_disabled()
    page.locator("#captureRate").select_option("2")
    page.get_by_role("button", name="Enable camera", exact=True).click()
    page.wait_for_function("document.getElementById('badge').textContent.includes('Preview')")
    assert page.evaluate("document.querySelector('video').srcObject.getAudioTracks().length") == 0
    page.get_by_role("button", name="Record scan", exact=True).click()
    page.wait_for_function("Number(document.getElementById('progress').value) >= 8", timeout=15000)
    page.get_by_role("button", name="Stop recording", exact=True).click()
    assert page.locator("#build").is_enabled()
    assert page.evaluate("document.querySelector('video').srcObject.getVideoTracks().every(t=>t.readyState==='ended')")
    report["recorded_frames"] = page.locator("#progress").get_attribute("value")
    page.screenshot(path=str(ROOT / "results" / "camera-capture-synthetic.png"), full_page=True)
    page.get_by_role("button", name="Build 3D scene", exact=True).click()
    deadline = time.time() + 180
    while time.time() < deadline:
        page.wait_for_timeout(1000)
        job = page.evaluate("async()=>api('/status')")
        if job["status"] in ["ready", "failed"]:
            break
    else:
        raise TimeoutError("Synthetic camera reconstruction did not finish")
    report["job"] = job
    assert job["status"] == "ready", job
    page.locator("#viewer").wait_for(state="visible", timeout=10000)
    assert int(page.locator("#progress").get_attribute("value")) == job["frames"]
    assert int(page.locator("#progress").get_attribute("max")) == job["frames"]
    viewer = context.new_page()
    response = viewer.goto(job["viewer_url"])
    assert response.status == 200
    viewer.wait_for_timeout(5000)
    viewer.screenshot(path=str(ROOT / "results" / "camera-viewer-synthetic.png"))
    report["browser_errors"] = errors
    assert not errors, errors
    report["checks"] = ["camera off on initial load", "no audio track", "eight frames recorded",
                        "camera track stopped", "reconstruction finished", "viewer HTTP 200", "no capture-page JS errors"]
    (ROOT / "captures" / job["name"] / "SYNTHETIC_TEST.txt").write_text(report["fixture"] + "\n")
    (ROOT / "camera-flow-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    browser.close()

"""Capture controls with a fake webcam; accelerated sampling tests the stop boundary."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
report = {"fixture": "Public office Chrome fake webcam; no physical camera", "rates": {}}
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="chrome", headless=True, args=[
        "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
        f"--use-file-for-fake-video-capture={ROOT / 'synthetic-camera.y4m'}",
    ])
    context = browser.new_context(permissions=["camera"], viewport={"width": 1280, "height": 900})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto("http://localhost:8769/")
    assert page.locator("#frameLimit").input_value() == "128"
    assert page.locator("#captureRate").input_value() == "1"
    assert "2 min 08 sec" in page.locator("#durationHint").inner_text()
    assert page.locator("#badge").inner_text() == "Camera off"
    page.locator("#frameLimit").select_option("256")
    for rate in (0.5, 1, 2):
        page.locator("#captureRate").select_option(str(rate))
        if rate == 0.5:
            assert "8 min 32 sec" in page.locator("#durationHint").inner_text()
        page.locator("#enable").click()
        page.wait_for_function("!!stream && !opening")
        assert page.evaluate("stream.getAudioTracks().length") == 0
        page.locator("#record").click()
        assert page.locator("#frameLimit").is_disabled()
        assert page.locator("#captureRate").is_disabled()
        page.wait_for_function("frames.length >= 3", timeout=10000)
        page.locator("#stop").click()
        stamps = page.evaluate("timestamps")
        differences = [b-a for a,b in zip(stamps, stamps[1:])]
        assert all(1/rate - 0.001 <= value < 1/rate + 0.5 for value in differences), differences
        report["rates"][str(rate)] = differences
        assert page.evaluate("video.srcObject.getVideoTracks().every(t=>t.readyState==='ended')")
        assert page.locator("#build").is_disabled()
        page.locator("#discard").click()

    # Real sampler and UI at the 256 boundary; clock/media position accelerated.
    page.locator("#captureRate").select_option("1")
    page.locator("#enable").click()
    page.wait_for_function("!!stream && !opening")
    page.locator("#record").click()
    page.evaluate("""() => {
      clearInterval(timer);
      let fakeNow=performance.now(), fakeMedia=video.currentTime;
      performance.now=()=>fakeNow;
      Object.defineProperty(video,'currentTime',{get:()=>fakeMedia});
      while(recording) {fakeNow+=1001;fakeMedia+=1;sample();}
    }""")
    assert page.evaluate("frames.length") == 256
    assert not page.evaluate("recording")
    assert page.locator("#progress").get_attribute("max") == "256"
    assert page.locator("#progress").get_attribute("value") == "256"
    assert page.locator("#build").is_enabled()
    assert page.evaluate("video.srcObject.getVideoTracks().every(t=>t.readyState==='ended')")
    page.screenshot(path=str(ROOT / "results" / "capture-controls-synthetic.png"), full_page=True)
    report["auto_stop_frames"] = 256
    report["browser_errors"] = errors
    assert not errors, errors
    report["status"] = "passed"
    (ROOT / "capture-controls-check.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    browser.close()

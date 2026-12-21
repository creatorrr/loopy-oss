"""Isolated synthetic API checks; --browser also exercises the real editor.

No saved captures, running services or robot resources are used. The optional
browser check needs Pillow, Playwright, and installed Chrome in this interpreter.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import tempfile
import threading

from annotation_workbench import MAX_BODY, Workspace, make_handler, validate_annotations


def fixture(root, browser):
    frames = []
    for index in range(2):
        path = root / f"frame-{index:03d}.jpg"
        if browser:
            from PIL import Image, ImageDraw
            image = Image.new("RGB", (960, 540), "#364d55")
            draw = ImageDraw.Draw(image)
            draw.rectangle((65, 65, 400, 400), fill="#64794f")
            draw.text((450, 180), f"Synthetic source photo {index}", fill="white")
            image.save(path)
        else:
            path.write_bytes(b"\xff\xd8synthetic-image-bytes\xff\xd9")
        frames.append({"frame_index": index, "path": str(path)})
    bundle = {"version": 1, "source": {"scan": "synthetic", "predictions_sha256": "a" * 64},
              "image_size": [960, 540], "frames": frames}
    annotation = {"version": 1, "source": bundle["source"], "image_size": [960, 540],
                  "regions": [{"id": "floor", "label": "Floor", "kind": "plane", "frame_index": 0,
                               "polygon": [[60.125, 70.25], [400, 70], [400, 400], [60, 400]],
                               "fit_points": [[100, 100], [250, 100], [200, 300]],
                               "constraint": "horizontal", "enabled": True, "fill": True, "notes": "Synthetic",
                               "extension": {"preserve": [1, "exact", 1.23456789012345]}}],
                  "scale_reference": {"frame_index": 0, "a": [100, 450], "b": [400, 450],
                                      "length_m": 1.2, "description": "Synthetic reference"}, "notes": []}
    (root / "bundle.json").write_text(json.dumps(bundle))
    (root / "annotations.json").write_text(json.dumps(annotation))
    return bundle, annotation


def check_api(workspace, port, token, annotation):
    def request(method, path, data=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        if isinstance(data, dict):
            data = json.dumps(data)
        base = {"Host": f"localhost:{port}", "Content-Type": "application/json", "X-Annotation-Token": token}
        base.update(headers or {})
        connection.request(method, path, body=data, headers=base)
        response = connection.getresponse()
        status, raw = response.status, response.read()
        connection.close()
        return status, raw

    status, raw = request("GET", "/api/state")
    assert status == 200
    state = json.loads(raw)
    assert state["annotations"] == annotation
    assert request("GET", "/image/0")[0] == 200
    assert request("GET", "/image/../bundle.json")[0] == 404
    assert request("GET", "/image/100")[0] == 404
    assert request("GET", "/api/state", headers={"Host": "evil.example"})[0] == 403
    assert request("GET", "/api/state", headers={"Origin": "http://evil.example"})[0] == 403
    payload = {"revision": state["revision"], "annotations": annotation}
    assert request("POST", "/api/save", payload, {"X-Annotation-Token": ""})[0] == 403
    assert request("POST", "/api/save", payload, {"Origin": "http://evil.example"})[0] == 403
    assert request("POST", "/api/save", payload, {"Content-Type": "text/plain"})[0] == 400
    assert request("POST", "/api/save", "{}", {"Content-Length": str(MAX_BODY + 1)})[0] == 400
    assert request("POST", "/api/save", '{"revision":"a","revision":"b"}')[0] == 400

    invalid = []
    for key, value in [("id", "Invalid ID"), ("frame_index", 2), ("kind", "unknown"), ("enabled", 1),
                       ("polygon", [[960, 0], [0, 100], [100, 100]]),
                       ("polygon", [[True, 0], [0, 100], [100, 100]]),
                       ("polygon", [[10**400, 0], [0, 100], [100, 100]]),
                       ("fit_points", [[1, 2]])]:
        bad = copy.deepcopy(annotation)
        bad["regions"][0][key] = value
        invalid.append(bad)
    bad = copy.deepcopy(annotation)
    bad["regions"].append(copy.deepcopy(bad["regions"][0]))
    invalid.append(bad)
    bad = copy.deepcopy(annotation)
    bad["source"]["scan"] = "wrong-source"
    invalid.append(bad)
    bad = copy.deepcopy(annotation)
    bad["regions"][0]["kind"] = "reference_surface"
    invalid.append(bad)
    for bad in invalid:
        assert request("POST", "/api/save", {**payload, "annotations": bad})[0] == 400, bad
    assert request("POST", "/api/save", '{"annotations":{"version":NaN}}')[0] == 400

    path = workspace.path
    original = path.read_bytes()
    changed = copy.deepcopy(annotation)
    changed["regions"][0]["label"] = "Updated floor"
    status, raw = request("POST", "/api/save", {**payload, "annotations": changed})
    assert status == 200, raw
    saved = json.loads(raw)
    assert saved["revision"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert saved["annotations"] == changed
    assert (workspace.directory / saved["backup"]).read_bytes() == original
    assert request("POST", "/api/save", payload)[0] == 409
    external = copy.deepcopy(changed)
    external["notes"] = ["Written by external CLI"]
    path.write_text(json.dumps(external))
    assert request("POST", "/api/save", {"revision": saved["revision"], "annotations": changed})[0] == 409
    assert json.loads(path.read_text()) == external
    assert json.loads(request("GET", "/api/state")[1])["annotations"] == external
    return ["source and coordinate validation", "host/origin/token checks", "body and duplicate-key limits",
            "image path allowlist", "exact geometry and extension-field round trip", "byte-exact backup",
            "stale revision conflict", "external CLI edits on reload"]


def check_browser(workspace, port, original):
    from playwright.sync_api import sync_playwright

    workspace.path.write_text(json.dumps(original))
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1450, "height": 950})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(f"http://localhost:{port}")
        page.locator('body[data-busy="false"][data-dirty="false"]').wait_for()
        state = lambda: page.evaluate("window.annotationWorkbench.getState()")
        assert state()["annotations"] == original
        assert page.locator("#photoCanvas").get_attribute("viewBox") == "0 0 960 540"
        assert page.locator("#annotationOverlay circle").count() >= 6
        assert page.locator("#regionList button").count() == 1

        page.locator("#regionLabel").fill("Human reviewed floor")
        assert state()["annotations"]["regions"][0]["label"] == "Floor"
        assert page.locator("#saveButton").is_disabled()
        page.locator("#applyEditsButton").click()
        assert state()["annotations"]["regions"][0]["label"] == "Human reviewed floor"
        page.locator("#saveButton").click()
        page.locator('body[data-busy="false"][data-dirty="false"]').wait_for()
        assert json.loads(workspace.path.read_text())["regions"][0]["label"] == "Human reviewed floor"
        page.locator("#undoButton").click()
        assert state()["annotations"]["regions"][0]["label"] == "Floor"
        page.locator("#redoButton").click()
        assert not state()["dirty"]

        page.locator("#addRegionButton").click()
        assert state()["selectedId"] == "region-1"

        def click_pixel(u, v):
            x, y = page.evaluate("([u,v])=>{const s=document.getElementById('photoCanvas'),p=s.createSVGPoint();p.x=u;p.y=v;const q=p.matrixTransform(s.getScreenCTM());return[q.x,q.y]}", [u, v])
            page.mouse.click(x, y)

        for point in [(100, 100), (300, 100), (100, 300)]:
            click_pixel(*point)
        assert len(state()["annotations"]["regions"][-1]["polygon"]) == 3
        page.locator("#editMode").select_option("fit")
        for point in [(140, 130), (230, 130), (150, 230)]:
            click_pixel(*point)
        assert len(state()["annotations"]["regions"][-1]["fit_points"]) == 3
        page.locator("#editMode").select_option("move")
        click_pixel(100, 100)
        click_pixel(110, 110)
        moved = state()["annotations"]["regions"][-1]["polygon"][0]
        assert abs(moved[0] - 110) < 1e-6 and abs(moved[1] - 110) < 1e-6
        page.locator("#undoButton").click()
        assert abs(state()["annotations"]["regions"][-1]["polygon"][0][0] - 100) < 1e-6
        page.locator("#redoButton").click()
        page.keyboard.press("Escape")
        before = state()["annotations"]
        click_pixel(350, 350)
        assert state()["annotations"] == before
        page.locator("#zoomSelect").select_option("2")
        assert page.locator("#photoCanvas").evaluate("n=>n.getBoundingClientRect().width") == 1920
        page.locator("#zoomSelect").select_option("fit")
        page.locator("#nextFrame").click()
        assert state()["frame"] == 1 and page.locator("#editMode").is_disabled()
        page.locator('[data-region-id="floor"]').click()
        assert state()["frame"] == 0

        page.locator("#jsonDetails").evaluate("n=>n.open=true")
        page.locator("#jsonEditor").fill('{"invalid":true}')
        page.locator("#applyJsonButton").click()
        assert state()["annotations"] == before
        assert "version" in page.locator("#status").inner_text().lower()
        page.locator("#resetJsonButton").click()
        edited = state()["annotations"]
        edited["notes"].append("JSON review")
        page.locator("#jsonEditor").fill(json.dumps(edited))
        page.locator("#applyJsonButton").click()
        assert state()["annotations"]["notes"] == ["JSON review"]
        validate_annotations(state()["annotations"], workspace.bundle)

        external = copy.deepcopy(original)
        external["notes"] = ["External version"]
        workspace.path.write_text(json.dumps(external))
        assert state()["annotations"]["notes"] == ["JSON review"]  # No destructive polling.
        page.locator("#saveButton").click()
        page.locator('body[data-busy="false"]').wait_for()
        assert state()["annotations"]["notes"] == ["JSON review"]
        assert "changed on disk" in page.locator("#status").inner_text()
        page.once("dialog", lambda dialog: dialog.accept())
        page.locator("#reloadButton").click()
        page.locator('body[data-busy="false"][data-dirty="false"]').wait_for()
        assert state()["annotations"] == external
        page.set_viewport_size({"width": 1280, "height": 800})
        assert page.locator("#photoCanvas").bounding_box()["height"] > 150
        assert page.locator("#regionList").is_visible()
        assert not errors, errors
        browser.close()
    return ["real browser rendering", "metadata apply/save", "local undo/redo", "polygon and fit-point editing",
            "two-click point movement", "inspect mode never edits", "zoom and frame navigation",
            "JSON validation", "no destructive polling", "conflict retains unsaved draft", "explicit reload"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="annotation-workbench-check-") as temporary:
        root = Path(temporary)
        _, annotation = fixture(root, args.browser)
        workspace = Workspace(root)
        server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        server.RequestHandlerClass = make_handler(workspace, server.server_port)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            connection.request("GET", "/", headers={"Host": f"localhost:{server.server_port}"})
            response = connection.getresponse()
            assert response.status == 200
            html = response.read().decode()
            token = re.search(r"const TOKEN='([^']+)'", html)[1]
            connection.close()
            checks = check_api(workspace, server.server_port, token, annotation)
            if args.browser:
                checks.extend(check_browser(workspace, server.server_port, annotation))
            print(json.dumps({"status": "passed", "evidence": "synthetic isolated workspace; no room geometry verdict", "checks": checks}, indent=2))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    main()

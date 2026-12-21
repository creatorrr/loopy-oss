"""Local, user-operated browser camera capture and one-at-a-time MPS reconstruction."""
import base64
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

ROOT = Path(__file__).resolve().parent
os.umask(0o077)
TOKEN = os.environ.get("LOOPY_CAPTURE_TOKEN") or secrets.token_urlsafe(32)
LOCK = threading.Lock()
JOB = {"status": "idle"}
VIEWER = None
INFERENCE = None
ACTIVE = {"queued", "running", "opening_viewer"}
PORT = int(os.environ.get("LOOPY_CAPTURE_PORT", "8766"))
VIEWER_PORT = int(os.environ.get("LOOPY_CAPTURE_VIEWER_PORT", "8767"))
PROFILE = os.environ.get("LOOPY_CAPTURE_PROFILE", "walkthrough")
if PROFILE not in {"walkthrough", "fixed_base"}:
    raise ValueError("LOOPY_CAPTURE_PROFILE must be walkthrough or fixed_base.")
CONFIG = {"min_frames": 8, "max_frames": 256, "sample_rates": [0.5, 1, 2],
          "frame_limits": [64, 128, 256], "capture_profile": PROFILE}
MAX_BODY_BYTES = 128 * 1024 * 1024
VIEWER_LOG = ROOT / "logs" / ("camera-viewer.log" if PORT == 8766 else f"camera-viewer-{PORT}.log")
VIEWER_PID = ROOT / ("camera-viewer.pid" if PORT == 8766 else f"camera-viewer-{PORT}.pid")
PAGE_FILE = ROOT / os.environ.get("LOOPY_CAPTURE_HTML", "camera_capture.html")


def update(**values):
    with LOCK:
        JOB.update(values)


def open_viewer(name):
    global VIEWER
    if VIEWER is not None and VIEWER.poll() is None:
        VIEWER.terminate()
        try:
            VIEWER.wait(timeout=10)
        except subprocess.TimeoutExpired:
            VIEWER.kill()
            VIEWER.wait()
    with VIEWER_LOG.open("w") as output:
        command = [sys.executable, "-u", str(ROOT / (
            "view_quality.py" if PROFILE == "fixed_base" else "view_trial.py")),
            "--name", name, "--port", str(VIEWER_PORT)]
        if PROFILE == "fixed_base":
            command += ["--name-label", "Fixed-base reconstruction"]
        VIEWER = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    VIEWER_PID.write_text(str(VIEWER.pid) + "\n")
    for _ in range(90):
        if VIEWER.poll() is not None:
            raise RuntimeError(f"The reconstruction succeeded but its viewer exited. See {VIEWER_LOG.name}.")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{VIEWER_PORT}/", timeout=1) as response:
                marker = '"reconstructions"' if PROFILE == "fixed_base" else "Saved reconstruction viewer:"
                if response.status == 200 and marker in VIEWER_LOG.read_text():
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("The reconstruction succeeded but the viewer did not become ready.")


def reconstruct(name, folder, count):
    global VIEWER, INFERENCE
    log = ROOT / "logs" / f"{name}.log"
    try:
        update(status="running")
        with log.open("w") as output:
            command = [
                sys.executable, "-u", str(ROOT / (
                    "run_diagnostic.py" if PROFILE == "fixed_base" else "run_trial.py")),
                "--image-folder", str(folder), "--source-kind", "browser_camera",
                "--frames", str(count), "--mode", "windowed", "--window",
                "32" if PROFILE == "fixed_base" else "8",
                "--name", name,
            ]
            if PROFILE == "fixed_base":
                command += ["--kv-window", "8", "--scale-frames", "2",
                            "--bucket-sdpa", "--clear-mps-cache"]
            INFERENCE = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            try:
                returncode = INFERENCE.wait(timeout=600)
            except subprocess.TimeoutExpired:
                INFERENCE.kill()
                INFERENCE.wait()
                raise RuntimeError("Reconstruction exceeded ten minutes; it was stopped. The images remain saved.")
            finally:
                INFERENCE = None
        if returncode:
            metrics_path = ROOT / "results" / name / "metrics.json"
            detail = json.loads(metrics_path.read_text()).get("error", "") if metrics_path.exists() else ""
            raise RuntimeError(f"Model exited with code {returncode}. {detail}"[:900])
        metrics = json.loads((ROOT / "results" / name / "metrics.json").read_text())
        update(status="opening_viewer")
        open_viewer(name)
        update(status="ready", frames=count,
               inference_seconds=metrics["inference_seconds"],
               viewer_url=f"http://localhost:{VIEWER_PORT}")
    except Exception as exc:
        update(status="failed", error=str(exc))
    finally:
        with LOCK:
            snapshot = dict(JOB)
        (ROOT / "captures" / name / "job.json").write_text(json.dumps(snapshot, indent=2) + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, status, data, content_type="application/json"):
        payload = json.dumps(data).encode() if content_type == "application/json" else data
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(payload)

    def trusted(self):
        hosts = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        return self.headers.get("Host") in hosts

    def authorized(self):
        return self.trusted() and secrets.compare_digest(self.headers.get("X-Capture-Token", ""), TOKEN)

    def do_GET(self):
        if not self.trusted():
            return self.send(403, {"error": "Local requests only."})
        if self.path == "/":
            page = PAGE_FILE.read_text().replace("__CAPTURE_TOKEN__", TOKEN).replace("__CAPTURE_CONFIG__", json.dumps(CONFIG))
            return self.send(200, page.encode(), "text/html; charset=utf-8")
        if self.path == "/status" and self.authorized():
            with LOCK:
                data = dict(JOB)
            if data.get("started"):
                data["elapsed_seconds"] = time.time() - data["started"]
            return self.send(200, data)
        self.send(404, {"error": "Not found."})

    def do_POST(self):
        name = None
        if self.path != "/reconstruct" or not self.authorized():
            return self.send(403, {"error": "Reload the local capture page and try again."})
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            return self.send(403, {"error": "Same-origin requests only."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("Capture must be smaller than 128 MB.")
            self.connection.settimeout(30)
            data = json.loads(self.rfile.read(length))
            frames, timestamps = data["frames"], data["timestamps"]
            if not isinstance(frames, list) or not CONFIG["min_frames"] <= len(frames) <= CONFIG["max_frames"]:
                raise ValueError("Record between 8 and 256 frames.")
            if not isinstance(timestamps, list) or len(timestamps) != len(frames) or any(
                type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in timestamps
            ) or any(b <= a for a, b in zip(timestamps, timestamps[1:])):
                raise ValueError("Capture timestamps must be finite, increasing and match the frames.")
            sample_fps, frame_limit = data.get("sample_fps"), data.get("frame_limit")
            # Older open tabs omit settings; preserve their captured frames.
            if sample_fps is not None and (type(sample_fps) not in (int, float) or sample_fps not in CONFIG["sample_rates"]):
                raise ValueError("Choose a capture rate of 0.5, 1 or 2 frames per second.")
            if frame_limit is not None and (type(frame_limit) is not int or frame_limit not in CONFIG["frame_limits"] or len(frames) > frame_limit):
                raise ValueError("Choose a frame limit of 64, 128 or 256.")
            decoded = []
            dimensions = None
            for encoded in frames:
                raw = base64.b64decode(encoded, validate=True)
                image = Image.open(io.BytesIO(raw))
                if image.format != "JPEG" or image.width > 1920 or image.height > 1920:
                    raise ValueError("Expected JPEG camera frames no larger than 1920 pixels per side.")
                if dimensions is not None and image.size != dimensions:
                    raise ValueError("Camera dimensions changed during recording; please record again.")
                dimensions = image.size
                image.verify()
                decoded.append(raw)
            name = "camera-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)
            with LOCK:
                if JOB["status"] in ACTIVE:
                    return self.send(409, {"error": "A reconstruction is already running."})
                JOB.clear()
                JOB.update(status="queued", name=name, started=time.time(), frames=len(frames))
            folder = ROOT / "captures" / name / "frames"
            folder.mkdir(parents=True, mode=0o700)
            for i, raw in enumerate(decoded):
                (folder / f"{i:06d}.jpg").write_bytes(raw)
            (folder.parent / "capture.json").write_text(json.dumps({
                "source": "browser_camera", "audio": False, "frames": len(frames),
                "capture_profile": PROFILE,
                "reconstruction_profile": "window32" if PROFILE == "fixed_base" else "window8",
                "position_constraint_applied": False,
                "dimensions": dimensions, "timestamps_seconds": timestamps,
                "requested_sample_fps": sample_fps, "requested_frame_limit": frame_limit,
                "duration_seconds": timestamps[-1] - timestamps[0],
                "measured_sample_fps": (len(frames) - 1) / (timestamps[-1] - timestamps[0]),
            }, indent=2) + "\n")
            threading.Thread(target=reconstruct, args=(name, folder, len(frames)), daemon=True).start()
            self.send(202, {"name": name, "status": "queued"})
        except (ValueError, KeyError, TypeError, OSError) as exc:
            with LOCK:
                if name is not None and JOB.get("name") == name and JOB.get("status") == "queued":
                    JOB.update(status="failed", error=str(exc))
            self.send(400, {"error": str(exc)})


if __name__ == "__main__":
    def stop_owned_processes(*_):
        for process in [INFERENCE, VIEWER]:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop_owned_processes)
    signal.signal(signal.SIGINT, stop_owned_processes)
    (ROOT / "captures").mkdir(exist_ok=True, mode=0o700)
    (ROOT / "logs").mkdir(exist_ok=True)
    resume = os.environ.get("LOOPY_CAPTURE_RESUME")
    if resume:
        if not resume.startswith("camera-") or Path(resume).name != resume:
            raise ValueError("Resume must name a saved camera scan.")
        previous = json.loads((ROOT / "captures" / resume / "job.json").read_text())
        if previous.get("status") != "ready":
            raise ValueError("Only a completed scan can be resumed.")
        open_viewer(resume)
        JOB.update(previous, viewer_url=f"http://localhost:{VIEWER_PORT}")
    print(f"Camera capture: http://localhost:{PORT} (camera starts only on user action)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

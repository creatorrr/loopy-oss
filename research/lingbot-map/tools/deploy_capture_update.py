"""Switch the local capture service while preserving its latest completed viewer."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
os.umask(0o077)
with urlopen("http://localhost:8766/") as response:
    page = response.read().decode()
token = re.search(r"const TOKEN='([^']+)'", page).group(1)
request = Request("http://localhost:8766/status", headers={"X-Capture-Token": token})
with urlopen(request) as response:
    job = json.load(response)
if job["status"] in {"queued", "running", "opening_viewer"}:
    raise RuntimeError("A user reconstruction is active; wait for it to finish before switching.")
pid = int((ROOT / "camera-capture.pid").read_text())
command = subprocess.check_output(["ps", "-p", str(pid), "-o", "command="], text=True).strip()
if not command.endswith("python -u camera_capture.py"):
    raise RuntimeError(f"Capture PID {pid} no longer matches the expected command.")
resume = job.get("name") if job["status"] == "ready" else None
if resume is None:
    raise RuntimeError("Expected a completed user scan to preserve.")
os.kill(pid, signal.SIGTERM)
for _ in range(100):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    time.sleep(0.1)
else:
    raise RuntimeError("Previous capture service did not stop; no new process launched.")
# Publish the new HTML only once its matching server is ready to start.
(ROOT / "camera_capture.html").write_bytes((ROOT / "camera_capture_next.html").read_bytes())
with (ROOT / "logs" / "camera-capture.log").open("w") as output:
    process = subprocess.Popen([
        str(ROOT / ".venv/bin/python"), "-u", "camera_capture.py",
    ], cwd=ROOT, env={**os.environ, "LOOPY_CAPTURE_RESUME": resume,
                     "LOOPY_CAPTURE_TOKEN": token},
       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
(ROOT / "camera-capture.pid").write_text(str(process.pid)+"\n")
for _ in range(90):
    if process.poll() is not None:
        raise RuntimeError("Updated capture service exited; inspect its local log.")
    try:
        with urlopen(request, timeout=1) as response:
            restored = json.load(response)
        assert restored["name"] == resume and restored["status"] == "ready", restored
        with urlopen("http://localhost:8766/") as response:
            html = response.read().decode()
        assert "__CAPTURE_CONFIG__" not in html and 'id="captureRate"' in html
        print(json.dumps({"status": "updated", "pid": process.pid,
                          "restored_scan": resume, "restored_frames": restored["frames"],
                          "old_page_token_preserved": True}, indent=2))
        break
    except OSError:
        time.sleep(0.5)
else:
    raise RuntimeError("Updated capture service did not become ready.")

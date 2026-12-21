"""Read-only robot/owner check; no SDK, media, credentials, or motor commands.

Run with Python 3 from any directory. Exit 0 means identity and daemon readiness
were verified, not permission to take over another client. The local lock cannot
detect SDK clients in other workspaces. Request timeout is three seconds each.
"""

import argparse
import fcntl
import ipaddress
import json
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def owner_lock():
    try:
        descriptor = os.open(ROOT / ".reachy-app.lock", os.O_RDONLY)
    except FileNotFoundError:
        return "absent"
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "held"
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return "free"
    finally:
        os.close(descriptor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="reachy-mini.local", type=ipaddress.IPv4Address)
    parser.add_argument("--expected-id", default="configure-your-reachy")
    args = parser.parse_args()
    result = {"checked_at": datetime.now(UTC).isoformat(), "host": str(args.host)}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path):
        with opener.open(f"http://{args.host}:8000{path}", timeout=3) as response:
            return json.load(response)

    try:
        result["local_app_lock"] = owner_lock()
        status = get("/api/daemon/status")
        result["hardware_id"] = status.get("hardware_id")
        result["identity_matches"] = result["hardware_id"] == args.expected_id
        if not result["identity_matches"]:
            print(json.dumps(result, indent=2))
            return 2
        backend = status.get("backend_status") or {}
        result["daemon_state"] = status.get("state")
        result["backend_ready"] = bool(backend.get("ready"))
        result["backend_has_error"] = bool(backend.get("error"))
        result["managed_app_active"] = get("/api/apps/current-app-status") is not None
        result["motor_mode"] = get("/api/state/full").get("control_mode")
        result["speaker_volume"] = get("/api/volume/current").get("volume")
        result["daemon_ready"] = (
            result["daemon_state"] == "running"
            and result["backend_ready"]
            and not result["backend_has_error"]
        )
        print(json.dumps(result, indent=2))
        return 0 if result["daemon_ready"] else 2
    except Exception as exc:
        # No raw server response, environment, key, or exception message.
        result["error_type"] = type(exc).__name__
        print(json.dumps(result, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

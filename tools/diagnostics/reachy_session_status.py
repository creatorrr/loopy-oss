"""Read-only robot/owner check; no SDK, media, credentials, or motor commands.

Run with Python 3 from any directory. Exit 0 means identity and daemon readiness
were verified, not permission to take over another client. The locks show apps of
this account on this computer: local_app_lock those of this checkout, robot_lock
those of any checkout. They cannot detect SDK clients elsewhere. An app from
before robot_lock existed shows only in its own checkout. In the Linux machine
beside a Mac these are not the Mac's locks, and locks_seen says so. Request
timeout is three seconds each.
"""

import argparse
import ipaddress
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.devices.devices import GUEST, lock_state, robot_locks  # noqa: E402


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
        if GUEST:
            result["locks_seen"] = "of the Linux machine only. An app on the Mac does not show here"
        result["local_app_lock"], result["robot_lock"] = map(lock_state, robot_locks(ROOT, args.expected_id))
        status = get("/api/daemon/status")
        result["hardware_id"] = status.get("hardware_id")
        if isinstance(result["hardware_id"], str):  # then the lock of the robot that is there, whichever was expected
            result["robot_lock"] = lock_state(robot_locks(ROOT, result["hardware_id"])[1])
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

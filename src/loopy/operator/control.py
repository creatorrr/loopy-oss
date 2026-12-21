#!/usr/bin/env python3
"""Control Loopy through its private Unix socket. Status never wakes it."""
from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from pathlib import Path

from loopy.operator.sidechannel import default_socket, request  # noqa: E402


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", type=Path, default=default_socket())
    p.add_argument("--id", default=None, help="Reuse this id when retrying an unknown outcome")
    p.add_argument("--epoch", type=int, help="Expected session epoch; otherwise fetched using status")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("status", "wake", "sleep", "interrupt"):
        sub.add_parser(name)
    task = sub.add_parser("task")
    task.add_argument("task_id")
    task.add_argument("prompt")
    task.add_argument("--timeout", type=float, default=30.0)
    task.add_argument("--include-vision", action="store_true")
    cancel = sub.add_parser("cancel")
    cancel.add_argument("task_id")
    revise = sub.add_parser("revise")
    revise.add_argument("task_id")
    revise.add_argument("prompt")
    revise.add_argument("--expected-revision", required=True, type=int)
    revise.add_argument("--include-vision", action="store_true")
    sub.add_parser("er-prompt", help="Submit a typed user turn to standalone Robotics ER").add_argument("text")
    sub.add_parser("body-prompt", help="Send one movement request to the awake System 2 stub").add_argument("text")
    sub.add_parser("body-mirror-direction", help="Choose tilt direction for the next imitation").add_argument("direction", choices=("mirror", "opposite"))
    state = sub.add_parser("body-state", help="Set the local stub’s persistent demeanor")
    from loopy.contracts.embodiment import BODY_AFFECTS, BODY_MODES
    state.add_argument("--affect", choices=BODY_AFFECTS)
    for mode in BODY_MODES:
        state.add_argument("--" + mode, type=float)
    context = sub.add_parser("context")
    context.add_argument("text")
    context.add_argument("--ttl", type=float, default=60.0)
    context.add_argument("--provenance", default="local_operator")
    return p


async def run(args: argparse.Namespace) -> dict:
    payload = {"id": args.id or str(uuid.uuid4()), "command": args.command}
    for key in ("task_id", "prompt", "timeout", "expected_revision", "text", "direction", "ttl", "provenance", "include_vision"):
        if hasattr(args, key):
            payload[key] = getattr(args, key)
    if args.command == "body-state":
        payload.update({k: getattr(args, k) for k in ("affect", "arousal", "exploration", "valence") if getattr(args, k) is not None})
    if args.command != "status":
        epoch = args.epoch
        if epoch is None:
            status = await request(args.socket, {"id": str(uuid.uuid4()), "command": "status"})
            # Hosts may wrap snapshots in status; both shapes are explicit.
            snapshot = status.get("status", status)
            epoch = snapshot["scope"]["epoch"]
        payload["expected_epoch"] = epoch
    return await request(args.socket, payload)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.id = args.id or str(uuid.uuid4())
    try:
        reply = asyncio.run(run(args))
    except (OSError, TimeoutError, ValueError, KeyError):
        print(json.dumps({"ok": False, "error": "control_unavailable_or_unknown_outcome",
                          "id": args.id,
                          "hint": "Inspect status; retry mutations with the same --id."}))
        return 1
    print(json.dumps(reply, indent=2, allow_nan=False))
    return 0 if reply.get("ok", reply.get("accepted", True)) else 1


if __name__ == "__main__":
    raise SystemExit(main())

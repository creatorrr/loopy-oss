"""Read-only pollers beside a recorded Loopy run (record-everything policy, 2026-09-27).

A separate process, so HTTP and socket waits never touch the app's event loop:
  robot_state.jsonl    GET /api/state/full at ``--state-hz`` (daemon's measured joints/pose, the microphone array and the motion sensor in the head)
  daemon_status.jsonl  GET /api/daemon/status every ``--daemon-s`` (control-loop stats, errors)
  app_status.jsonl     the app's private-socket ``status`` every ``--status-s`` (never wakes it)
Nothing here takes the owner lock, opens media or sends a command. Stop it with SIGINT/SIGTERM.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import time
import urllib.request
import uuid
from pathlib import Path


def _get(host: str, path: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(f"http://{host}:8000{path}", timeout=timeout) as response:
        return json.loads(response.read())


async def _poll(out: Path, name: str, period: float, fetch, stop: asyncio.Event) -> None:
    with (out / name).open("a", encoding="utf-8") as handle:
        while not stop.is_set():
            started = time.monotonic()
            row: dict = {"t": started, "wall": time.time()}
            try:
                row["value"] = await fetch()
            except Exception as exc:  # noqa: BLE001 - a failed read is data, not a crash
                row["error"] = type(exc).__name__
            row["latency_s"] = round(time.monotonic() - started, 4)
            handle.write(json.dumps(row, default=str) + "\n")
            handle.flush()
            try:
                await asyncio.wait_for(stop.wait(), max(0.0, period - (time.monotonic() - started)))
            except TimeoutError:
                pass


async def main_async(args) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from loopy.operator.sidechannel import default_socket, request

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    socket = Path(args.socket) if args.socket else default_socket()

    async def state():
        return await asyncio.to_thread(_get, args.host, "/api/state/full?with_doa=true&with_imu=true")

    async def daemon():
        return await asyncio.to_thread(_get, args.host, "/api/daemon/status")

    async def app():
        return await asyncio.wait_for(request(socket, {"id": str(uuid.uuid4()), "command": "status"}), 3)

    await asyncio.gather(_poll(args.out, "robot_state.jsonl", 1 / args.state_hz, state, stop),
                         _poll(args.out, "daemon_status.jsonl", args.daemon_s, daemon, stop),
                         _poll(args.out, "app_status.jsonl", args.status_s, app, stop))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--host", default="reachy-mini.local")
    p.add_argument("--socket")
    p.add_argument("--state-hz", type=float, default=10.0)
    p.add_argument("--daemon-s", type=float, default=5.0)
    p.add_argument("--status-s", type=float, default=2.0)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

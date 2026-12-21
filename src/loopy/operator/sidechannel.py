"""Bounded, same-user Unix control channel; application semantics stay in the host."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
import struct
import sys
from pathlib import Path
from typing import Awaitable, Callable

# Status includes bounded perception, voice and behavior telemetry. Keep the
# same finite bound on the host and its Python/Pi clients.
MAX_PACKET = 262_144


def default_socket() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    # /tmp on macOS is a system symlink; private_directory requires a real path.
    tmp = Path("/private/tmp" if sys.platform == "darwin" else "/tmp")
    return (Path(runtime) / "loopy" if runtime else tmp / f"loopy-{os.getuid()}") / "control.sock"


def private_directory(path: Path, *, create: bool = True) -> None:
    # Reject symlinks in the existing path, including the final directory.
    for part in (path, *path.parents):
        if part.is_symlink():
            raise PermissionError("Control directory must not use symlinks")
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise PermissionError("Control directory must be owned by this user with mode 0700")


def same_user(sock: socket.socket) -> bool:
    if hasattr(socket, "SO_PEERCRED"):
        _, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        return uid == os.getuid()
    if hasattr(sock, "getpeereid"):
        return sock.getpeereid()[0] == os.getuid()
    # Other Unix platforms rely on the private directory and socket modes.
    return True


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def decode_packet(raw: bytes, limit: int = MAX_PACKET) -> dict:
    if not raw.endswith(b"\n") or len(raw) > limit:
        raise ValueError("Invalid packet size or framing")
    def reject_constant(value: str) -> None:
        raise ValueError("Non-finite JSON number")
    value = json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


class Sidechannel:
    """One JSON request/response per connection. Never unlinks somebody else's path.

    Existing sockets (including stale sockets) are refused; inspect their owner
    before removing them manually. The handler owns command deduplication and
    epoch checks. Admission and execution have one total timeout.
    """

    def __init__(self, path: str | Path, handler: Callable[[dict], Awaitable[dict]],
                 *, max_packet: int = MAX_PACKET, max_clients: int = 8, timeout: float = 3.0):
        if not 256 <= max_packet <= 262144 or not 1 <= max_clients <= 64 or not 0 < timeout <= 60:
            raise ValueError("Invalid sidechannel bounds")
        self.path = Path(path).absolute()
        if len(os.fsencode(self.path)) > 100:
            raise ValueError("Unix socket path is too long")
        self.handler, self.max_packet, self.max_clients, self.timeout = handler, max_packet, max_clients, timeout
        self._server: asyncio.Server | None = None
        self._clients: set[asyncio.Task] = set()
        self._identity: tuple[int, int] | None = None
        self._closing = False

    async def start(self) -> None:
        if self._server is not None:
            raise RuntimeError("Sidechannel already started")
        private_directory(self.path.parent)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            # Raw bind refuses existing paths. asyncio's path= variant may
            # remove a pre-existing socket, including an active server's.
            sock.bind(str(self.path))
            info = self.path.lstat()
            self._identity = info.st_dev, info.st_ino
            self.path.chmod(0o600)
            sock.listen(self.max_clients)
            sock.setblocking(False)
            self._closing = False
            self._server = await asyncio.start_unix_server(self._admit, sock=sock, limit=self.max_packet)
        except BaseException:
            sock.close()
            self._unlink_owned()
            raise

    def _admit(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        try:
            allowed = sock is not None and same_user(sock)
        except OSError:
            allowed = False
        if self._closing or not allowed or len(self._clients) >= self.max_clients:
            writer.close()
            return
        task = asyncio.create_task(self._serve(reader, writer), name="loopy-control-client")
        self._clients.add(task)
        task.add_done_callback(self._clients.discard)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(self.timeout):
                try:
                    request = decode_packet(await reader.readline(), self.max_packet)
                except (ValueError, UnicodeError, RecursionError):
                    response = {"ok": False, "error": "invalid_packet"}
                else:
                    try:
                        response = await self.handler(request)
                    except Exception:
                        response = {"ok": False, "error": "command_failed"}
                try:
                    raw = json.dumps(response, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                except (ValueError, TypeError, RecursionError):
                    raw = b'{"ok":false,"error":"invalid_response"}\n'
                if len(raw) > self.max_packet:
                    raw = b'{"ok":false,"error":"response_too_large"}\n'
                writer.write(raw)
                await writer.drain()
        except (TimeoutError, ConnectionError, OSError):
            pass
        finally:
            writer.close()
            try:
                async with asyncio.timeout(0.25):
                    await writer.wait_closed()
            except (TimeoutError, ConnectionError, OSError):
                pass

    def _unlink_owned(self) -> None:
        if self._identity is None:
            return
        try:
            info = self.path.lstat()
            if (info.st_dev, info.st_ino) == self._identity and stat.S_ISSOCK(info.st_mode):
                self.path.unlink()
        except FileNotFoundError:
            pass
        self._identity = None

    async def close(self) -> None:
        self._closing = True
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        tasks = tuple(self._clients)
        for task in tasks:
            task.cancel()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=0.5)
        else:
            pending = set()
        self._unlink_owned()
        if pending:
            raise RuntimeError("Control handlers have not acknowledged cancellation")


async def request(path: str | Path, payload: dict, *, timeout: float = 5.0,
                  max_packet: int = MAX_PACKET) -> dict:
    """Send one bounded request. Timeout has unknown-outcome semantics; reuse id."""
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if not 256 <= max_packet <= 262144 or len(raw) > max_packet:
        raise ValueError("Request too large")
    path = Path(path).absolute()
    private_directory(path.parent, create=False)
    info = path.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
        raise PermissionError("Control socket must be owned by this user with mode 0600")
    async with asyncio.timeout(timeout):
        reader, writer = await asyncio.open_unix_connection(str(path), limit=max_packet)
        try:
            if not same_user(writer.get_extra_info("socket")):
                raise PermissionError("Control server belongs to another user")
            writer.write(raw)
            await writer.drain()
            return decode_packet(await reader.readline(), limit=max_packet)
        finally:
            writer.close()
            await writer.wait_closed()

"""Bounded trace writing and ER usage accounting."""
from __future__ import annotations

import datetime
import json
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path


class Writer:
    """One daemon thread owns all ER file I/O; the event loop only enqueues.

    Appends go to line files; replacements are atomic. A full queue drops trace
    lines (counted) and a failed write is recorded per path for callers to act on.
    """

    def __init__(self, limit: int = 4096):
        self._queue: queue.Queue = queue.Queue(maxsize=limit)
        self._thread: threading.Thread | None = None
        self.dropped = 0
        self.failed: dict[Path, str] = {}

    def put(self, op: str, path: Path, text: str) -> bool:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="er-writer", daemon=True)
            self._thread.start()
        try:
            self._queue.put_nowait((op, path, text))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self) -> None:
        files = {}
        while True:
            item = self._queue.get()
            if item is None:
                break
            op, path, text = item
            try:
                if op == "append":
                    handle = files.get(path)
                    if handle is None:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        handle = files[path] = path.open("a")
                    handle.write(text)
                    if self._queue.empty():
                        handle.flush()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(text)
                    temporary.replace(path)
            except Exception as exc:  # noqa: BLE001 - recorded, never raised into the loop
                self.failed[path] = type(exc).__name__
        for handle in files.values():
            try:
                handle.close()
            except Exception:  # noqa: BLE001
                pass

    def close(self, timeout: float = 2.0) -> None:
        """Called at shutdown; bounded wait for queued writes."""
        if self._thread is not None:
            try:
                self._queue.put(None, timeout=timeout)
            except queue.Full:
                return
            self._thread.join(timeout)


class Budget:
    """Runaway stop persisted across reconnects and restarts. Not a bill."""

    def __init__(self, limit_usd: float, path: Path | None = None,
                 today: Callable[[], datetime.date] = datetime.date.today):
        self.limit, self.path, self._today = limit_usd, path, today
        self._spent: dict[str, float] = {}
        self.integrity: str | None = None  # a ledger we cannot trust stops ER
        self._dirty = False
        self._saved_at = -math.inf
        if path is not None and path.exists():
            try:
                data = json.loads(path.read_text())
                if not isinstance(data, dict) or not all(
                        isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in data.values()):
                    raise ValueError("invalid ledger")
                self._spent = {str(k): float(v) for k, v in data.items()}
            except (ValueError, OSError):
                self.integrity = "budget_ledger_unreadable"
        self.tokens = {"prompt": 0, "response": 0, "thoughts": 0}
        self.writer = Writer(limit=64)

    @property
    def key(self) -> str:
        return self._today().isoformat()

    @property
    def spent(self) -> float:
        return self._spent.get(self.key, 0.0)

    @property
    def exhausted(self) -> bool:
        if self.integrity is None and self.path is not None and self.path in self.writer.failed:
            self.integrity = "budget_ledger_unwritable"
        return self.integrity is not None or self.spent >= self.limit

    def prices(self) -> tuple[float, float]:
        return (1.0, 5.0) if self._today() < datetime.date(2027, 1, 1) else (2.0, 10.0)

    def charge(self, usage: dict) -> float:
        # One usageMetadata per turn, carrying that turn's full prompt: retained
        # context is billed again every turn (measured; see the ring 1 note).
        prompt = int(usage.get("promptTokenCount") or 0)
        response = int(usage.get("responseTokenCount") or usage.get("candidatesTokenCount") or 0)
        thoughts = int(usage.get("thoughtsTokenCount") or 0)
        self.tokens["prompt"] += prompt
        self.tokens["response"] += response
        self.tokens["thoughts"] += thoughts
        price_in, price_out = self.prices()
        cost = (prompt * price_in + (response + thoughts) * price_out) / 1e6
        self._spent[self.key] = self.spent + cost
        self._dirty = True
        return cost

    def save(self, now: float, *, force: bool = False) -> None:
        """Atomic, throttled persistence. A failed write stops ER rather than forgetting spend."""
        if self.path is None or not self._dirty or (not force and now - self._saved_at < 5.0):
            return
        # Off the event loop; a failed or refused write stops ER via `exhausted`.
        if self.writer.put("replace", self.path, json.dumps(self._spent)):
            self._dirty, self._saved_at = False, now
        else:
            self.integrity = "budget_ledger_backlogged"


class Trace:
    """Receipts and derived facts only. Never images, audio or transcript text."""

    def __init__(self, path: Path | None = None, *, clock: Callable[[], float] = time.monotonic,
                 keep: int = 256):
        self.path, self.clock = path, clock
        self.events: deque[dict] = deque(maxlen=keep)
        self.writer = Writer()

    def emit(self, kind: str, **values) -> dict:
        """Never raises: a failing trace disables its file, not ER or Live."""
        event = {"t": round(self.clock(), 4), "kind": kind, **values}
        self.events.append(event)
        if self.path is not None and not self.failed:
            try:
                self.writer.put("append", self.path, json.dumps(event, default=str) + "\n")
            except Exception:  # noqa: BLE001
                pass
        return event

    @property
    def failed(self) -> bool:
        return self.path in self.writer.failed

    def close(self) -> None:
        self.writer.close()

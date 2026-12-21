"""Perceptron Mk1.5 as Loopy's fast pointer: Gemini names the thing, Perceptron finds it.

Gemini Robotics ER (or Live) stays the decider: it chooses what matters and names
it (ER's ``look_at_point`` already carries a required ``label``). This module only
answers "where is <label> in this frame?", in about 0.7 s on Perceptron's own API
against about 1.6 s for an ER turn, and at about 1% of ER's cost
(research/measurements/perceptron-mk15-probe-2026-09-28.md).

Input: one JPEG frame, the target's name and the frame's time. Output: one point
(and a box when the model gives one) in frame pixels and in ER's normalised
[y, x] 0-1000 convention, with latency, provider, model, tokens and cost.

- Perceptron's direct API first, OpenRouter as the fallback. A provider that fails
  is skipped for ``cooldown_s``; each request has one overall deadline, so a hung
  provider (OpenRouter stalled 60 s on 3% of probe requests) costs at most that.
  The deadline is wall-clock (``HttpTransport``): a server that trickles its headers
  or body a byte at a time cannot hold a worker past it.
- An answer is a point only when the completion finished (``finish_reason`` "stop")
  and holds exactly one complete annotation with every coordinate on the grid;
  anything else is ``invalid``, never a motor target.
- No retries beyond the one fallback, and no work on the event loop: ``Pointer``
  runs requests on its own small thread pool and the host polls results, like
  ``loopy_track.ObjectTracker``. It never touches motion; the host decides what an
  answer may do, through the same gates as any ER look.
- Credentials come from ignored configuration and are never logged; errors carry
  an HTTP status or an exception type, never a body or a header.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import math
import re
import socket
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

DIRECT_URL = "https://api.perceptron.inc/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DIRECT_MODEL = "perceptron-mk1.5"
OPENROUTER_MODEL = "perceptron/perceptron-mk1.5"
# Cloudflare in front of api.perceptron.inc rejects library default agents (error 1010).
USER_AGENT = "loopy-pointer/0.1"
PRICE_IN, PRICE_OUT = 0.15, 1.50  # USD per million tokens (model card, 2026-09-28)
_COORD = r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
_OPEN = re.compile(r"<\s*(point_box|point)\b")
_ANNOTATION = re.compile(r"<(point_box|point)\b[^>]*>(.*?)</\1\s*>", re.S)
_PAIRS = re.compile(r"\s*(?:" + _COORD + r"\s*)+")
_PAIR = re.compile(_COORD)
MAX_RESPONSE_BYTES = 1 << 20  # a completion is a few hundred bytes

Transport = Callable[[str, dict, bytes, float], tuple[int, bytes]]


@dataclass(frozen=True, slots=True)
class Provider:
    name: str  # perceptron | openrouter
    url: str
    model: str
    key: str = field(repr=False)
    timeout_s: float = 2.0
    extra: dict = field(default_factory=dict)  # provider-specific request fields


def providers(*, perceptron_key: str | None, openrouter_key: str | None, timeout_s: float = 2.0) -> list[Provider]:
    """Direct API first; OpenRouter only as the fallback. Either may be absent."""
    found = []
    if perceptron_key:
        found.append(Provider("perceptron", DIRECT_URL, DIRECT_MODEL, perceptron_key, timeout_s,
                              {"vision_config": {"annotation_format": "point"}}))
    if openrouter_key:
        found.append(Provider("openrouter", OPENROUTER_URL, OPENROUTER_MODEL, openrouter_key, timeout_s))
    return found


@dataclass(frozen=True, slots=True)
class Answer:
    """One pointing result. ``status``: ok | not_found | invalid | timeout | error | budget | bad_input.

    ``invalid`` is a completion that answered but cannot be a target (truncated, more than
    one result, an incomplete box, a coordinate off the grid); ``reason`` says which.
    """
    status: str
    y: float | None = None  # ER convention: normalised 0-1000, y first
    x: float | None = None
    box: tuple[float, float, float, float] | None = None  # (y1, x1, y2, x2) normalised
    px: tuple[float, float] | None = None  # (x, y) in frame pixels
    box_px: tuple[float, float, float, float] | None = None  # (x1, y1, x2, y2) in frame pixels
    provider: str | None = None
    model: str | None = None
    latency_s: float = 0.0
    fallback: bool = False
    attempts: tuple[dict, ...] = ()
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    content: str | None = None
    reason: str | None = None

    @property
    def found(self) -> bool:
        return self.status == "ok" and self.y is not None

    def record(self) -> dict:
        """Trace fields: receipts only, no image and no credential."""
        return {"status": self.status, "reason": self.reason,
                "point": None if self.y is None else [round(self.y, 1), round(self.x, 1)],
                "box": None if self.box is None else [round(v, 1) for v in self.box],
                "px": None if self.px is None else [round(v, 1) for v in self.px],
                "provider": self.provider, "model": self.model, "latency_s": round(self.latency_s, 3),
                "fallback": self.fallback, "attempts": list(self.attempts), "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "cost_usd": round(self.cost_usd, 7),
                "content": self.content}


def read_answer(content: str | None) -> tuple[str, dict | None, str | None]:
    """Mk1.5 markup, strictly: exactly one complete point or point_box, (x, y) on a 0-1000 grid.

    Returns ("ok", {"y", "x", "box": (y1, x1, y2, x2) | None}, None) in ER's convention (a box
    gives its centre), ("not_found", None, None) when there is no annotation at all, or
    ("invalid", None, reason) for more than one, an unclosed or incomplete one (a box with one
    corner), text inside it that is not coordinates, or any coordinate off the grid.
    """
    text = content or ""
    opened = _OPEN.findall(text)
    if not opened:
        return "not_found", None, None
    if len(opened) > 1:
        return "invalid", None, "multiple_annotations"
    match = _ANNOTATION.search(text)
    if match is None:
        return "invalid", None, "unclosed_annotation"
    kind, inner = match.groups()
    if not _PAIRS.fullmatch(inner):
        return "invalid", None, "malformed_annotation"
    pairs = [(float(a), float(b)) for a, b in _PAIR.findall(inner)]
    if len(pairs) != (2 if kind == "point_box" else 1):
        return "invalid", None, "incomplete_box" if kind == "point_box" and len(pairs) < 2 else "malformed_annotation"
    if not all(math.isfinite(v) and -1 <= v <= 1001 for pair in pairs for v in pair):
        return "invalid", None, "off_grid"
    pairs = [(min(max(x, 0.0), 1000.0), min(max(y, 0.0), 1000.0)) for x, y in pairs]
    if kind == "point_box":
        (x1, y1), (x2, y2) = pairs
        ys, xs = sorted((y1, y2)), sorted((x1, x2))
        return "ok", {"y": (ys[0] + ys[1]) / 2, "x": (xs[0] + xs[1]) / 2, "box": (ys[0], xs[0], ys[1], xs[1])}, None
    (x, y), = pairs
    return "ok", {"y": y, "x": x, "box": None}, None


def parse(content: str | None) -> dict | None:
    """The one point in Mk1.5 markup (see ``read_answer``), or None when there is none or it is invalid."""
    return read_answer(content)[1]


def _cost(data: dict) -> float:
    """OpenRouter reports the cost; the direct API only tokens, priced from the model card."""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    cost = usage.get("cost")
    if isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0:
        return float(cost)
    return (_count(usage.get("prompt_tokens")) * PRICE_IN + _count(usage.get("completion_tokens")) * PRICE_OUT) / 1e6


def _count(value) -> int:
    return int(value) if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 else 0


def _completion(data: dict) -> tuple[str | None, tuple[str, dict | None, str | None]]:
    """(content, read_answer verdict) for one chat completion, strictly.

    One choice, finished ("stop": a truncated "length" answer can end mid-box), with string
    content, or it is ``invalid``. Both providers report finish_reason (live check 2026-09-28).
    """
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None, ("invalid", None, "choices")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return None, ("invalid", None, "content")
    finish = choice.get("finish_reason")
    if finish != "stop":
        return content, ("invalid", None, f"finish_reason:{str(finish)[:24]}")
    return content, read_answer(content)


def ask(label: str) -> str:
    return f"Point to the centre of the {label}. Return one point."


def request_body(provider: Provider, jpeg: bytes, label: str, *, max_tokens: int, reasoning: str | None) -> dict:
    image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    body = {"model": provider.model, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}},
                                                      {"type": "text", "text": ask(label)}]}],
            **provider.extra}
    if reasoning:
        body["reasoning_effort"] = reasoning
    return body


class _Deadline(threading.local):
    """The wall-clock deadline (time.monotonic) of the request this thread is making."""
    at: float = math.inf


class _Stream:
    """A pooled connection whose every blocking step is capped by the caller's deadline.

    httpcore's timeouts bound one socket operation each, so a byte every second restarts
    them indefinitely. Here each read, write and TLS handshake gets at most what is left
    of the thread's deadline, and none starts once it has passed.
    """

    def __init__(self, inner, backend: _DeadlineBackend):
        self._inner, self._backend = inner, backend
        backend.opened(self)

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        import httpcore
        return self._inner.read(max_bytes, self._backend.left(timeout, httpcore.ReadTimeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        # httpcore's own loop re-arms the timeout for every partial send; this one does not.
        import httpcore
        sock, view = self._inner.get_extra_info("socket"), memoryview(buffer)
        try:
            while view:
                sock.settimeout(self._backend.left(timeout, httpcore.WriteTimeout))
                view = view[sock.send(view):]
        except TimeoutError as exc:  # socket.timeout
            raise httpcore.WriteTimeout(str(exc)) from exc
        except OSError as exc:
            raise httpcore.WriteError(str(exc)) from exc

    def close(self) -> None:
        self._backend.closed(self)
        self._inner.close()

    def start_tls(self, ssl_context, server_hostname: str | None = None, timeout: float | None = None):
        import httpcore
        tls = self._inner.start_tls(ssl_context, server_hostname, self._backend.left(timeout, httpcore.ConnectTimeout))
        self._backend.closed(self)  # the socket now belongs to the TLS stream
        return _Stream(tls, self._backend)

    def get_extra_info(self, info: str):
        return self._inner.get_extra_info(info)

    def abort(self) -> None:
        """From another thread: wake a blocked read or write at once (shutdown, not close)."""
        sock = self._inner.get_extra_info("socket")
        if sock is not None:
            try:
                socket.socket.shutdown(sock, socket.SHUT_RDWR)  # the raw socket, under any TLS layer
            except OSError:
                pass


class _DeadlineBackend:
    """httpcore network backend: connects, resolves names and hands out deadline-capped streams."""

    def __init__(self, deadline: _Deadline, lookups: int = 4):
        import httpcore
        self._inner = httpcore.SyncBackend()
        self._deadline = deadline
        self._streams: weakref.WeakSet[_Stream] = weakref.WeakSet()
        self._lock = threading.Lock()
        self._lookups = threading.BoundedSemaphore(lookups)
        self.cancelled = False

    def left(self, timeout: float | None, error: type[Exception]) -> float:
        """The timeout for the next blocking step: what is left of the deadline, at most ``timeout``."""
        if self.cancelled:
            raise error("pointer transport closed")
        remaining = self._deadline.at - time.monotonic()
        if remaining <= 0:
            raise error("pointer request deadline passed")
        return remaining if timeout is None else min(timeout, remaining)

    def opened(self, stream: _Stream) -> None:
        with self._lock:
            self._streams.add(stream)

    def closed(self, stream: _Stream) -> None:
        with self._lock:
            self._streams.discard(stream)

    def cancel(self) -> None:
        """Refuse new steps and wake every blocked one."""
        self.cancelled = True
        with self._lock:
            streams = list(self._streams)
        for stream in streams:
            stream.abort()

    def connect_tcp(self, host: str, port: int, timeout: float | None = None, local_address: str | None = None,
                    socket_options=None):
        import httpcore
        error: Exception = httpcore.ConnectError("no address")
        for address in self._resolve(host, port):
            try:
                stream = self._inner.connect_tcp(address, port, self.left(timeout, httpcore.ConnectTimeout),
                                                 local_address, socket_options)
            except httpcore.ConnectError as exc:  # the next address, while time is left
                error = exc
                continue
            return _Stream(stream, self)
        raise error

    def _resolve(self, host: str, port: int) -> list[str]:
        """Addresses for ``host``; the lookup runs aside so a stalled resolver costs only the deadline."""
        import httpcore
        try:
            ipaddress.ip_address(host)
            return [host]
        except ValueError:
            pass
        wait = self.left(None, httpcore.ConnectTimeout)
        if not self._lookups.acquire(timeout=wait):
            raise httpcore.ConnectTimeout("name lookups backlogged")
        box: dict = {}
        done = threading.Event()

        def lookup():
            try:
                box["infos"] = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            except OSError as exc:
                box["error"] = type(exc).__name__
            finally:
                self._lookups.release()
                done.set()
        threading.Thread(target=lookup, name="pointer-dns", daemon=True).start()
        if not done.wait(self.left(None, httpcore.ConnectTimeout)):
            raise httpcore.ConnectTimeout("name lookup passed the deadline")
        if "error" in box:
            raise httpcore.ConnectError(box["error"])
        return list(dict.fromkeys(str(info[4][0]) for info in box["infos"]))

    def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options=None):
        raise NotImplementedError("the pointer speaks TCP only")

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class HttpTransport:
    """Pooled keep-alive HTTPS (httpcore), thread-safe, with one wall-clock deadline per call.

    ``timeout`` bounds the whole call: name lookup, connect, TLS, sending, the headers and
    every byte of the body. A call returns, or raises TimeoutError, within the deadline plus
    a scheduling slice, however slowly the server trickles. The response is read to the end
    or the connection is dropped, never left half-read in the pool. ``close`` refuses new
    calls and wakes every blocked one at once (shutdown).
    """

    def __init__(self, *, connections: int = 4, max_bytes: int = MAX_RESPONSE_BYTES):
        import httpcore

        self._httpcore = httpcore
        self._deadline = _Deadline()
        self._backend = _DeadlineBackend(self._deadline)
        self._pool = httpcore.ConnectionPool(max_connections=connections, max_keepalive_connections=connections,
                                             keepalive_expiry=30.0, network_backend=self._backend)
        self.max_bytes = max_bytes

    def __call__(self, url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes]:
        httpcore = self._httpcore
        if self._backend.cancelled:
            raise ConnectionError("pointer transport closed")
        self._deadline.at = time.monotonic() + timeout
        steps = {"connect": timeout, "read": timeout, "write": timeout, "pool": timeout}
        try:
            with self._pool.stream("POST", url, headers=headers, content=body,
                                   extensions={"timeout": steps}) as response:
                chunks, size = [], 0
                for chunk in response.iter_stream():
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise ValueError("pointer response too large")
                    chunks.append(chunk)
                return response.status, b"".join(chunks)
        except httpcore.TimeoutException:
            raise TimeoutError("pointer request timed out") from None
        finally:
            self._deadline.at = math.inf

    def close(self) -> None:
        self._backend.cancel()
        self._pool.close()


class PointerClient:
    """Blocking, thread-safe pointing over an ordered provider list. One deadline per request."""

    def __init__(self, providers: list[Provider], *, transport: Transport | None = None,
                 clock: Callable[[], float] = time.perf_counter, deadline_s: float = 3.5,
                 cooldown_s: float = 30.0, budget_usd: float = 2.0, max_tokens: int = 64,
                 reasoning: str | None = "none"):
        if not providers:
            raise ValueError("The pointer needs at least one provider key")
        if not (math.isfinite(deadline_s) and deadline_s > 0 and math.isfinite(budget_usd) and budget_usd > 0):
            raise ValueError("Pointer deadline and budget must be positive")
        self.providers = list(providers)
        self._transport = transport if transport is not None else HttpTransport()
        self._clock = clock
        self.deadline_s, self.cooldown_s, self.budget_usd = deadline_s, cooldown_s, budget_usd
        self.max_tokens, self.reasoning = max_tokens, reasoning
        self._lock = threading.Lock()
        self._down_until: dict[str, float] = {}
        self.spent_usd = 0.0
        self.latencies: deque[float] = deque(maxlen=500)
        self.counts = {"requests": 0, "ok": 0, "not_found": 0, "invalid": 0, "timeout": 0, "error": 0,
                       "budget": 0, "bad_input": 0, "fallbacks": 0, "provider_failures": 0}

    def _order(self, now: float) -> list[Provider]:
        with self._lock:
            up = [p for p in self.providers if self._down_until.get(p.name, -math.inf) <= now]
        return up or self.providers[-1:]  # everything cooling down: still try the last resort once

    def point(self, jpeg: bytes, label: str, *, width: int, height: int) -> Answer:
        """Where ``label`` is in this frame. Never raises; a failure is an Answer too."""
        start = self._clock()
        label = " ".join(str(label or "").split())[:80]
        if not label or not jpeg or width < 2 or height < 2:
            return self._finish(Answer("bad_input"), start)
        with self._lock:
            over = self.spent_usd >= self.budget_usd
        if over:
            return self._finish(Answer("budget"), start, count=False)
        attempts: list[dict] = []
        status = "error"
        for provider in self._order(start):
            left = self.deadline_s - (self._clock() - start)
            timeout = min(provider.timeout_s, left)
            if timeout < .25:
                break
            began = self._clock()
            result, data = self._attempt(provider, jpeg, label, timeout)
            spent = self._clock() - began
            if result == "ok" and self._clock() - start > self.deadline_s:
                result = "timeout"  # arrived after the deadline: too late to act on, but still paid for
                with self._lock:
                    self.spent_usd += _cost(data)
            attempts.append({"provider": provider.name, "status": result, "latency_s": round(spent, 3)})
            if result != "ok":
                status = "timeout" if result == "timeout" else "error"
                with self._lock:
                    self._down_until[provider.name] = self._clock() + self.cooldown_s
                    self.counts["provider_failures"] += 1
                continue
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            prompt, completion = _count(usage.get("prompt_tokens")), _count(usage.get("completion_tokens"))
            cost = _cost(data)
            fallback = provider is not self.providers[0]  # answered by other than the preferred provider
            with self._lock:
                self.spent_usd += cost
                self.counts["fallbacks"] += fallback
            content, (verdict, found, reason) = _completion(data)
            common = dict(provider=provider.name, model=str(data.get("model") or provider.model),
                          fallback=fallback, attempts=tuple(attempts), prompt_tokens=prompt,
                          completion_tokens=completion, cost_usd=cost,
                          content=None if content is None else content[:200], reason=reason)
            if found is None:  # a miss or an unusable answer is still an answer: no fallback
                return self._finish(Answer(verdict, **common), start)
            box = found["box"]
            return self._finish(Answer(
                "ok", y=found["y"], x=found["x"], box=box,
                px=(found["x"] / 1000 * width, found["y"] / 1000 * height),
                box_px=None if box is None else (box[1] / 1000 * width, box[0] / 1000 * height,
                                                 box[3] / 1000 * width, box[2] / 1000 * height),
                **common), start)
        return self._finish(Answer(status, attempts=tuple(attempts)), start)

    def _attempt(self, provider: Provider, jpeg: bytes, label: str, timeout: float) -> tuple[str, dict]:
        body = json.dumps(request_body(provider, jpeg, label, max_tokens=self.max_tokens,
                                       reasoning=self.reasoning)).encode()
        headers = {"Authorization": f"Bearer {provider.key}", "Content-Type": "application/json",
                   "User-Agent": USER_AGENT}
        try:
            code, raw = self._transport(provider.url, headers, body, timeout)
        except TimeoutError:
            return "timeout", {}
        except Exception as exc:  # noqa: BLE001 - a network fault is a result, never an exception
            return f"error:{type(exc).__name__}", {}
        if code != 200:
            return f"http_{code}", {}
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return "error:bad_json", {}
        if not isinstance(data, dict) or "error" in data:
            return "error:provider", {}
        return "ok", data

    def _finish(self, answer: Answer, start: float, *, count: bool = True) -> Answer:
        elapsed = self._clock() - start
        with self._lock:
            self.counts["requests"] += count
            self.counts[answer.status] = self.counts.get(answer.status, 0) + 1
            if answer.status in ("ok", "not_found"):
                self.latencies.append(elapsed)
        return Answer(**{**{f: getattr(answer, f) for f in Answer.__dataclass_fields__}, "latency_s": elapsed})

    def status(self) -> dict:
        with self._lock:
            lat = sorted(self.latencies)
            return {"providers": [p.name for p in self.providers], "counts": dict(self.counts),
                    "spent_usd": round(self.spent_usd, 5), "budget_usd": self.budget_usd,
                    "latency_p50": round(lat[len(lat) // 2], 3) if lat else None,
                    "latency_p90": round(lat[min(len(lat) - 1, int(len(lat) * .9))], 3) if lat else None}

    def close(self) -> None:
        close = getattr(self._transport, "close", None)
        if close is not None:
            close()


@dataclass(frozen=True, slots=True)
class Job:
    ident: str
    label: str
    width: int
    height: int
    jpeg: bytes = field(repr=False)


class Pointer:
    """Non-blocking front end: ``submit`` from the host loop, ``poll`` results later.

    At most ``max_in_flight`` requests run at once on a private thread pool; more
    are refused (never queued), so a slow provider cannot build a backlog.
    """

    def __init__(self, client: PointerClient, *, max_in_flight: int = 3):
        self.client = client
        self.max_in_flight = max_in_flight
        self._pool = ThreadPoolExecutor(max_workers=max_in_flight, thread_name_prefix="pointer")
        self._lock = threading.Lock()
        self._results: deque[tuple[Job, Answer]] = deque(maxlen=64)
        self._in_flight = 0
        self._count = 0
        self._closed = False
        self.refused = 0

    def submit(self, jpeg: bytes, label: str, *, width: int, height: int) -> str | None:
        """A job id, or None when busy or closed. Never blocks."""
        with self._lock:
            if self._closed or self._in_flight >= self.max_in_flight:
                self.refused += 1
                return None
            self._in_flight += 1
            self._count += 1
            job = Job(f"p{self._count}", label, width, height, jpeg)
        try:
            self._pool.submit(self._run, job)
        except RuntimeError:  # shut down between the check and the submit
            with self._lock:
                self._in_flight -= 1
            return None
        return job.ident

    def _run(self, job: Job) -> None:
        try:
            answer = self.client.point(job.jpeg, job.label, width=job.width, height=job.height)
        except Exception as exc:  # noqa: BLE001 - a client bug is an answer, never a dead worker
            answer = Answer("error", attempts=({"status": f"error:{type(exc).__name__}"},))
        with self._lock:
            self._in_flight -= 1
            self._results.append((job, answer))

    def poll(self) -> list[tuple[Job, Answer]]:
        with self._lock:
            results = list(self._results)
            self._results.clear()
        return results

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def status(self) -> dict:
        return {**self.client.status(), "in_flight": self._in_flight, "refused": self.refused}

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.client.close()


_PLACES = frozenset("up upward upwards down downward downwards left right ahead forward forwards there here away "
                    "around back behind above below side far near straight the a to of at that this way over "
                    "look".split())


def nameable(label: str | None) -> bool:
    """Whether a label names a thing Perceptron can find, not a direction or a gesture.

    ER sometimes labels a look "upwards", "far side" or "where fingers are pointing";
    those are decisions only ER can ground. A heuristic: shadow logs every label with
    this flag so it can be tuned; only "on" mode acts on it.
    """
    words = "".join(c.lower() if c.isalnum() or c == "'" else " " for c in str(label or "")).split()
    if not words or len(str(label)) > 80:
        return False
    if words[0] in ("where", "towards", "toward") or {"direction", "pointing", "pointed"} & set(words):
        return False
    return not all(w in _PLACES for w in words)


def build(*, perceptron_key: str | None, openrouter_key: str | None, timeout_s: float = 2.0,
          deadline_s: float = 3.5, budget_usd: float = 2.0) -> Pointer:
    return Pointer(PointerClient(providers(perceptron_key=perceptron_key, openrouter_key=openrouter_key,
                                           timeout_s=timeout_s),
                                 deadline_s=deadline_s, budget_usd=budget_usd))


__all__ = ["Answer", "HttpTransport", "Pointer", "PointerClient", "Provider", "build", "nameable", "parse",
           "providers", "read_answer"]

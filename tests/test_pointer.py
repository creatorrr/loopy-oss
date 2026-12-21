"""Perceptron pointer (--pointer): the client over fake transports, and Embodied's
shadow and "on" modes with a scripted ER socket, a scripted tracker and a scripted
pointer. No robot, camera or cloud."""
from __future__ import annotations

import asyncio
import datetime
import json
import re
import socket
import threading
import time
from types import SimpleNamespace

import pytest

import loopy.providers.pointer as loopy_pointer
from loopy.perception.fusion import Calibration, FrameRef, GeometryPolicy
from loopy.providers.er import RESCUE, RESCUE_WAIT_S, Embodied, ErConfig, Trace
from loopy.providers.pointer import (
    Answer,
    Job,
    Pointer,
    PointerClient,
    Provider,
    nameable,
    parse,
)
from loopy.runtime.runtime import State
from tests.test_er import JPEG, Server, engaged, publish_frame, responses, say
from tests.test_er_tracker import (
    FakeTracker,
    admitted,
    answer_seeds,
    asked,
    cover_poses,
    feed,
    fresh_frame,
    point,
    talk_responder,
)
from tests.test_loopy_host import rig, until

# ----- the client, over fake transports ---------------------------------------------

DIRECT = Provider("perceptron", loopy_pointer.DIRECT_URL, loopy_pointer.DIRECT_MODEL, "direct-secret", 2.0,
                  {"vision_config": {"annotation_format": "point"}})
ROUTER = Provider("openrouter", loopy_pointer.OPENROUTER_URL, loopy_pointer.OPENROUTER_MODEL, "router-secret", 2.0)


def reply(content="<point> (569,56) </point>", *, cost=None, model=None, finish="stop"):
    usage = {"prompt_tokens": 249, "completion_tokens": 14}
    if cost is not None:
        usage["cost"] = cost
    body = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": usage}
    if model:
        body["model"] = model
    return 200, json.dumps(body).encode()


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Transport:
    """Scripted per URL: a (status, body) reply, an exception, or a callable of the timeout."""

    def __init__(self, clock, script):
        self.clock, self.script, self.calls = clock, script, []

    def __call__(self, url, headers, body, timeout):
        self.calls.append({"url": url, "headers": headers, "body": json.loads(body), "timeout": timeout})
        step = self.script[url]
        step = step.pop(0) if isinstance(step, list) else step
        if callable(step):
            step = step(timeout)
        if isinstance(step, BaseException):
            raise step
        return step


def advance(clock, seconds, then):
    def step(_timeout):
        clock.t += seconds
        return then
    return step


def test_parse_reads_points_and_boxes_into_ers_y_x_order():
    assert parse("<point> (569,56) </point>") == {"y": 56.0, "x": 569.0, "box": None}
    box = parse('<point_box mention="mug"> (519,0) (642,117) </point_box>')
    assert box["y"] == 58.5 and box["x"] == 580.5 and box["box"] == (0.0, 519.0, 117.0, 642.0)
    assert parse("I cannot see a mug.") is None and parse(None) is None
    assert parse("<point> (5000, 12) </point>") is None


def test_the_direct_api_goes_first_with_a_normal_agent_point_markup_and_no_reasoning():
    clock = Clock()
    transport = Transport(clock, {DIRECT.url: advance(clock, .7, reply())})
    client = PointerClient([DIRECT, ROUTER], transport=transport, clock=clock)
    answer = client.point(JPEG, "person's face", width=640, height=360)
    call, = transport.calls
    assert call["url"] == loopy_pointer.DIRECT_URL and call["headers"]["User-Agent"].startswith("loopy-pointer/")
    assert call["body"]["vision_config"] == {"annotation_format": "point"}
    assert call["body"]["reasoning_effort"] == "none" and call["body"]["model"] == "perceptron-mk1.5"
    assert "person's face" in call["body"]["messages"][0]["content"][1]["text"]
    assert call["timeout"] == 2.0
    assert answer.found and (answer.y, answer.x) == (56.0, 569.0)
    assert answer.px == pytest.approx((569 / 1000 * 640, 56 / 1000 * 360))
    assert answer.provider == "perceptron" and not answer.fallback and answer.latency_s == pytest.approx(.7)
    assert answer.cost_usd == pytest.approx((249 * .15 + 14 * 1.5) / 1e6)  # the direct API reports no cost
    assert client.status()["counts"]["ok"] == 1


def test_a_stalled_direct_api_falls_back_once_then_cools_down():
    clock = Clock()
    transport = Transport(clock, {
        DIRECT.url: [advance(clock, 2.0, TimeoutError()), advance(clock, .6, reply())],
        ROUTER.url: [advance(clock, .9, reply(cost=7e-5)), advance(clock, .8, reply(cost=7e-5))]})
    client = PointerClient([DIRECT, ROUTER], transport=transport, clock=clock, cooldown_s=30)
    first = client.point(JPEG, "mug", width=640, height=360)
    assert first.found and first.provider == "openrouter" and first.fallback
    assert [a["provider"] for a in first.attempts] == ["perceptron", "openrouter"]
    assert first.attempts[0]["status"] == "timeout" and first.cost_usd == 7e-5
    assert transport.calls[1]["timeout"] == pytest.approx(1.5)  # what is left of the 3.5 s deadline
    second = client.point(JPEG, "mug", width=640, height=360)  # the direct API is cooling down
    assert second.provider == "openrouter" and [c["url"] for c in transport.calls].count(DIRECT.url) == 1
    clock.t += 31
    assert client.point(JPEG, "mug", width=640, height=360).provider == "perceptron"
    assert client.status()["counts"]["fallbacks"] == 2


def test_one_deadline_bounds_the_whole_request_and_a_late_answer_is_a_timeout():
    clock = Clock()
    transport = Transport(clock, {DIRECT.url: advance(clock, 1.9, (503, b"busy")),
                                  ROUTER.url: advance(clock, 1.7, reply())})
    client = PointerClient([DIRECT, ROUTER], transport=transport, clock=clock, deadline_s=3.5)
    answer = client.point(JPEG, "mug", width=640, height=360)
    assert answer.status == "timeout" and not answer.found  # arrived at 3.6 s: too late to act on
    assert [a["status"] for a in answer.attempts] == ["http_503", "timeout"]
    assert transport.calls[1]["timeout"] == pytest.approx(1.6)
    clock.t += 60
    transport.script = {DIRECT.url: advance(clock, 3.4, TimeoutError()), ROUTER.url: reply()}
    client = PointerClient([replace_timeout(DIRECT, 3.4), ROUTER], transport=transport, clock=clock)
    assert client.point(JPEG, "mug", width=640, height=360).status == "timeout"
    assert [c["url"] for c in transport.calls[2:]] == [DIRECT.url]  # no time left for the fallback


def replace_timeout(provider, seconds):
    from dataclasses import replace
    return replace(provider, timeout_s=seconds)


def test_errors_and_misses_are_answers_that_never_carry_a_credential():
    clock = Clock()
    transport = Transport(clock, {DIRECT.url: (403, b'{"error": "bad key direct-secret"}'),
                                  ROUTER.url: ConnectionError("router-secret refused")})
    client = PointerClient([DIRECT, ROUTER], transport=transport, clock=clock)
    answer = client.point(JPEG, "mug", width=640, height=360)
    assert answer.status == "error" and [a["status"] for a in answer.attempts] == ["http_403", "error:ConnectionError"]
    assert "secret" not in json.dumps(answer.record()) and "secret" not in repr(DIRECT)
    transport = Transport(clock, {DIRECT.url: reply("There is no mug in this image.")})
    client = PointerClient([DIRECT, ROUTER], transport=transport, clock=clock)
    miss = client.point(JPEG, "mug", width=640, height=360)
    assert miss.status == "not_found" and len(transport.calls) == 1  # a miss is an answer: no fallback
    assert client.point(JPEG, "  ", width=640, height=360).status == "bad_input" and len(transport.calls) == 1


def test_the_spend_cap_stops_asking():
    clock = Clock()
    transport = Transport(clock, {DIRECT.url: reply(cost=.02)})
    client = PointerClient([DIRECT], transport=transport, clock=clock, budget_usd=.03)
    assert client.point(JPEG, "mug", width=640, height=360).found
    assert client.point(JPEG, "mug", width=640, height=360).found  # 0.04 spent: over the cap now
    assert client.point(JPEG, "mug", width=640, height=360).status == "budget" and len(transport.calls) == 2
    with pytest.raises(ValueError):
        PointerClient([], transport=transport)


@pytest.mark.parametrize("body, reason", [
    # Codex's reproduction: a truncated completion used to come back ok at (x 10, y 20).
    (reply("<point_box>(10, 20)", finish="length"), "finish_reason:length"),
    (reply("<point> (10, 20) </point>", finish="length"), "finish_reason:length"),
    (reply("<point> (10, 20) </point>", finish=None), "finish_reason:None"),
    (reply("<point_box>(10, 20)"), "unclosed_annotation"),
    (reply("<point_box> (10,20) </point_box>"), "incomplete_box"),
    (reply("<point_box> (10,20) (1500,40) </point_box>"), "off_grid"),  # its centre alone looked fine
    (reply("<point> (569,56) (600,60) </point>"), "malformed_annotation"),
    (reply("<point> (569,56) or so </point>"), "malformed_annotation"),
    (reply("<point> (569,56) </point> and <point> (100,900) </point>"), "multiple_annotations"),
    ((200, json.dumps({"choices": [], "usage": {}}).encode()), "choices"),
    ((200, json.dumps({"choices": [{"message": {"content": "<point> (1,2) </point>"}, "finish_reason": "stop"}] * 2,
                       "usage": {}}).encode()), "choices"),
    ((200, json.dumps({"choices": [{"message": {"content": ["<point> (1,2) </point>"]}, "finish_reason": "stop"}],
                       "usage": {}}).encode()), "content"),
])
def test_a_truncated_ambiguous_or_incomplete_answer_is_invalid_never_a_point(body, reason):
    clock = Clock()
    transport = Transport(clock, {DIRECT.url: body, ROUTER.url: reply()})
    client = PointerClient([DIRECT, ROUTER], transport=transport, clock=clock)
    answer = client.point(JPEG, "mug", width=640, height=360)
    assert (answer.status, answer.reason) == ("invalid", reason)
    assert not answer.found and answer.y is None and answer.px is None and answer.box is None
    assert len(transport.calls) == 1  # an answer, however unusable: no fallback
    assert client.status()["counts"]["invalid"] == 1 and answer.record()["reason"] == reason


def test_a_complete_box_gives_its_centre_and_every_corner_is_checked():
    assert loopy_pointer.read_answer('<point_box mention="seal"> (519,0) (642,117) </point_box>') == (
        "ok", {"y": 58.5, "x": 580.5, "box": (0.0, 519.0, 117.0, 642.0)}, None)
    assert loopy_pointer.read_answer("<point> (1000.4, -0.5) </point>")[1] == {"y": 0.0, "x": 1000.0, "box": None}
    assert loopy_pointer.read_answer("There is no seal here.") == ("not_found", None, None)
    clock = Clock()
    client = PointerClient([DIRECT], transport=Transport(clock, {DIRECT.url: reply("no mug")}), clock=clock)
    assert client.point(JPEG, "mug", width=640, height=360).status == "not_found"


# ----- the real transport, against a local server -------------------------------------


class LocalServer:
    """HTTP/1.1 on 127.0.0.1, one scripted behaviour for every connection: answer (keep-alive),
    stay silent, trickle the whole response a byte at a time, or send headers and trickle the body."""

    BODY = json.dumps({"choices": [{"message": {"content": "<point> (569,56) </point>"}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 249, "completion_tokens": 14}}).encode()

    def __init__(self, mode, *, gap=.05):
        self.mode, self.gap = mode, gap
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}/v1/chat/completions"
        self.stop = threading.Event()
        self.connections = self.requests = 0
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        self.listener.settimeout(.05)
        while not self.stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.connections += 1
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        with conn:
            while not self.stop.is_set() and self._read_request(conn):
                self.requests += 1
                head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(
                    self.BODY)
                if self.mode == "silent":
                    self.stop.wait()
                elif self.mode == "slow_headers":
                    self._trickle(conn, head + self.BODY)
                elif self.mode == "trickle_body":
                    conn.sendall(head)
                    self._trickle(conn, self.BODY)
                else:
                    conn.sendall(head + self.BODY)
                    continue
                return

    def _read_request(self, conn):
        data = b""
        try:
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    return False
                data += chunk
            head, _, rest = data.partition(b"\r\n\r\n")
            length = int(re.search(rb"content-length:\s*(\d+)", head, re.I).group(1))
            while len(rest) < length:
                chunk = conn.recv(65536)
                if not chunk:
                    return False
                rest += chunk
        except OSError:
            return False
        return True

    def _trickle(self, conn, data):
        for i in range(len(data)):
            if self.stop.wait(self.gap):
                return
            try:
                conn.sendall(data[i:i + 1])
            except OSError:
                return

    def close(self):
        self.stop.set()
        self.listener.close()


@pytest.fixture
def local():
    servers = []

    def start(mode, **kwargs):
        servers.append(LocalServer(mode, **kwargs))
        return servers[-1]
    yield start
    for server in servers:
        server.close()


def wait_for(predicate, timeout):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > end:
            return False
        time.sleep(.005)
    return True


EPSILON = .25  # scheduling slack on a loaded test machine; the deadline itself is the bound


def test_the_transport_answers_and_keeps_its_connection_alive(local):
    server, transport = local("ok"), loopy_pointer.HttpTransport()
    try:
        for _ in range(2):
            code, body = transport(server.url, {"Content-Type": "application/json"}, b"{}", 1.0)
            assert code == 200 and json.loads(body)["choices"][0]["finish_reason"] == "stop"
        assert server.requests == 2 and server.connections == 1
    finally:
        transport.close()


@pytest.mark.parametrize("mode", ["silent", "slow_headers", "trickle_body"])
def test_a_slow_server_cannot_hold_a_request_past_its_wall_clock_deadline(local, mode):
    """httpx's timeout bounds each socket read, so a byte every 50 ms (7 s for this
    response) used to hold a worker for all of it. The deadline now bounds the call."""
    server, transport = local(mode), loopy_pointer.HttpTransport()
    try:
        began = time.monotonic()
        with pytest.raises(TimeoutError):
            transport(server.url, {}, b"{}", .5)
        assert .5 - .01 <= time.monotonic() - began < .5 + EPSILON
    finally:
        transport.close()


def test_a_stalled_name_lookup_costs_only_the_deadline(monkeypatch):
    def stalled(*_args, **_kwargs):
        time.sleep(3)
        raise OSError("resolver gave up")
    monkeypatch.setattr(socket, "getaddrinfo", stalled)
    transport = loopy_pointer.HttpTransport()
    try:
        began = time.monotonic()
        with pytest.raises(TimeoutError):
            transport("http://pointer.invalid/v1/chat/completions", {}, b"{}", .4)
        assert time.monotonic() - began < .4 + EPSILON
    finally:
        transport.close()


def local_pointer(server, *, deadline_s, max_in_flight=3):
    provider = Provider("perceptron", server.url, loopy_pointer.DIRECT_MODEL, "direct-secret", deadline_s)
    return Pointer(PointerClient([provider], deadline_s=deadline_s), max_in_flight=max_in_flight)


def test_a_saturated_pointer_frees_every_worker_within_the_deadline(local):
    """Three trickling requests hold all three workers; each is freed at its deadline,
    a fourth is refused meanwhile, and the pointer takes new work at once after."""
    server = local("trickle_body")
    pointer = local_pointer(server, deadline_s=.6)
    try:
        began = time.monotonic()
        jobs = [pointer.submit(JPEG, "mug", width=640, height=360) for _ in range(4)]
        assert all(jobs[:3]) and jobs[3] is None and pointer.refused == 1
        assert wait_for(lambda: pointer.in_flight == 0, .6 + EPSILON)
        assert time.monotonic() - began < .6 + EPSILON
        answers = pointer.poll()
        assert len(answers) == 3 and all(a.status == "timeout" and not a.found for _j, a in answers)
        assert pointer.submit(JPEG, "mug", width=640, height=360) is not None  # the workers are free again
    finally:
        pointer.close()


def test_closing_the_pointer_cancels_every_request_in_flight(local):
    server = local("silent")
    pointer = local_pointer(server, deadline_s=5.0)
    try:
        assert all(pointer.submit(JPEG, "mug", width=640, height=360) for _ in range(3))
        assert wait_for(lambda: server.requests == 3, 2.0)
        began = time.monotonic()
        pointer.close()
        assert wait_for(lambda: pointer.in_flight == 0, EPSILON)  # not the 5 s deadline
        assert time.monotonic() - began < EPSILON
        assert all(not a.found for _j, a in pointer.poll())
        assert pointer.submit(JPEG, "mug", width=640, height=360) is None
        with pytest.raises(ConnectionError):
            pointer.client._transport(server.url, {}, b"{}", 1.0)
    finally:
        pointer.close()


async def test_the_pointer_runs_off_the_event_loop_and_refuses_beyond_its_cap():
    release, started = threading.Event(), threading.Semaphore(0)

    def slow(_url, _headers, _body, _timeout):
        started.release()
        release.wait(5)
        return reply()

    pointer = Pointer(PointerClient([DIRECT], transport=slow), max_in_flight=2)
    try:
        jobs = [pointer.submit(JPEG, "mug", width=640, height=360) for _ in range(3)]
        assert jobs[0] and jobs[1] and jobs[2] is None and pointer.refused == 1
        ticks = 0
        for _ in range(20):  # the loop keeps running while both requests block their threads
            await asyncio.sleep(.005)
            ticks += 1
        assert ticks == 20 and pointer.in_flight == 2 and pointer.poll() == []
        release.set()
        await until(lambda: pointer.in_flight == 0)
        results = pointer.poll()
        assert sorted(j.ident for j, _a in results) == sorted(jobs[:2]) and all(a.found for _j, a in results)
    finally:
        release.set()
        pointer.close()
    assert pointer.submit(JPEG, "mug", width=640, height=360) is None  # closed


@pytest.mark.parametrize("label, expected", [
    ("person's face", True), ("red mug", True), ("stuffed animal", True), ("seal pup", True),
    ("upwards", False), ("far side", False), ("where fingers are pointing", False),
    ("the direction the user is pointing", False), ("", False), (None, False)])
def test_nameable_labels_are_things_not_directions(label, expected):
    assert nameable(label) is expected


def test_build_orders_the_direct_api_first_and_needs_a_key():
    pointer = loopy_pointer.build(perceptron_key="a", openrouter_key="b")
    try:
        assert [p.name for p in pointer.client.providers] == ["perceptron", "openrouter"]
    finally:
        pointer.close()
    with pytest.raises(ValueError):
        loopy_pointer.build(perceptron_key=None, openrouter_key=None)


# ----- Embodied: scripted pointer ---------------------------------------------------


class FakePointer:
    """The Pointer interface, answered by the test."""

    def __init__(self):
        self.jobs: list[Job] = []
        self.results: list = []
        self.closed = False

    def submit(self, jpeg, label, *, width, height):
        job = Job(f"p{len(self.jobs) + 1}", label, width, height, jpeg)
        self.jobs.append(job)
        return job.ident

    def answer(self, job, y=None, x=None, *, status="ok", latency=.7):
        found = status == "ok"
        self.results.append((job, Answer(status, y=y if found else None, x=x if found else None,
                                         px=(x * .64, y * .36) if found else None, provider="perceptron",
                                         model="perceptron-mk1.5", latency_s=latency, prompt_tokens=250,
                                         completion_tokens=14, cost_usd=5.9e-5,
                                         content=f"<point> ({x},{y}) </point>" if found else "not here")))

    def poll(self):
        results, self.results = self.results, []
        return results

    def status(self):
        return {"fake": True}

    def close(self):
        self.closed = True


def factory(server, now, *, client, pointer_trace=None, tracker=None, decided=(True,), **changes):
    async def instant(_seconds):
        await asyncio.sleep(0)

    config = ErConfig(**{"mode": "on", "heartbeat_s": 0, "paid_tier": True, "track": tracker is not None,
                         "pointer": "shadow", **changes})

    def build(host):
        return Embodied(host.runtime, host.outputs, host.hub, host.motion, server.open, config=config,
                        calibration=Calibration.pinhole(), clock=lambda: now[0], audible=lambda: False,
                        live_decided=lambda _u: decided[0], session_sleep=instant,
                        today=lambda: datetime.date(2026, 9, 28), tracker=tracker, pointer=client,
                        pointer_trace=pointer_trace or Trace(clock=lambda: now[0]))
    return build


def look(y=500, x=750, label="mug"):
    """ER looks at (y, x) on the newest frame of every turn, once per request."""
    def respond(message):
        parts = message["clientContent"]["turns"][0]["parts"]
        frames = [int(p["text"][7:-1]) for p in parts if p.get("text", "").startswith("[FRAME ")]
        args = {"frame": frames[-1], "y": y, "x": x}
        if label is not None:
            args["label"] = label
        return [("look_at_point", args)]
    return respond


def drain(queue):
    items = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


def rows(trace, kind="pointer"):
    return [e for e in trace.events if e["kind"] == kind]


async def test_shadow_asks_for_each_labelled_look_on_the_frame_er_saw_and_moves_nothing(tmp_path):
    now, server, pointer = [100.0], Server(look()), FakePointer()
    trace = Trace(tmp_path / "er.pointer.jsonl", clock=lambda: now[0])
    async with rig(clock=lambda: now[0], embodied=factory(server, now, client=pointer, pointer_trace=trace)) as (
            host, _a, motion, _c):
        await engaged(host, motion, now)
        video = publish_frame(host, now)
        now[0] += .2
        say(host, "Loopy, look at my mug")
        await until(lambda: pointer.jobs)
        job, = pointer.jobs
        assert (job.label, job.jpeg, job.width, job.height) == ("mug", video.jpeg, 640, 360)  # the exact frame
        assert responses(server.wire)[0]["response"] == {"status": "commanded"}  # ER's own look, unchanged
        await until(lambda: not motion.intents.empty())
        assert [i.action for i in drain(motion.intents)] == ["look_at"]
        now[0] += .7
        pointer.answer(job, 520, 700)
        await until(lambda: rows(trace))
        row, = rows(trace)
        assert row["purpose"] == "er_look" and row["mode"] == "shadow" and row["frame"] == video.sequence
        assert row["er"]["point"] == [500, 750] and row["point"] == [520, 700] and row["label"] == "mug"
        assert row["er"]["outcome"] == "commanded" and row["er"]["request_kind"] == "utterance"
        assert row["er"]["latency_s"] is not None and row["latency_s"] == .7 and row["provider"] == "perceptron"
        assert 0 < row["gap_deg"] < 10 and row["frame_age_s"] > .7 and row["cost_usd"] > 0
        assert row["aim"]["yaw"] < 0 and row["content"] == "<point> (700,520) </point>"  # right of centre
        assert row["request"] == "r1" and row["call"] == "call-1"  # joins the ER trace's tool_call
        await asyncio.sleep(.05)
        assert motion.intents.empty() and host.embodied.counts["commanded"] == 1  # the answer moved nothing
        status = host.status()["embodied"]
        assert status["pointer"]["mode"] == "shadow" and status["counts"]["pointer_found"] == 1
        # A result that arrives after ER stops is dropped, never logged against a new epoch.
        say(host, "and the plate", live_id="e:0:u:2")
        await until(lambda: len(pointer.jobs) == 2)
        host.embodied.stop("test")
        pointer.answer(pointer.jobs[1], 400, 300)
        await asyncio.sleep(.05)
        assert len(rows(trace)) == 1
        await asyncio.to_thread(trace.close)
    lines = [json.loads(line) for line in (tmp_path / "er.pointer.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in lines] == ["pointer"] and "jpeg" not in json.dumps(lines)


async def test_an_unlabelled_look_keeps_ers_behaviour_and_asks_nothing():
    now, server, pointer = [100.0], Server(look(label=None)), FakePointer()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, client=pointer, pointer="on")) as (
            host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        now[0] += .2
        say(host, "Loopy, look at that")
        await until(lambda: not motion.intents.empty())
        assert [i.action for i in drain(motion.intents)] == ["look_at"]
        await asyncio.sleep(.05)
        assert pointer.jobs == [] and host.embodied.counts["pointer_unlabelled"] == 1


async def test_a_pointer_bug_turns_the_pointer_off_and_er_continues():
    now, server = [100.0], Server(look())
    broken = FakePointer()
    broken.submit = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("bug"))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, client=broken)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        now[0] += .2
        say(host, "Loopy, look at my mug")
        await until(lambda: not motion.intents.empty())
        assert host.embodied.pointer is None and host.embodied.pointer_fault.startswith("pointer_local_failed")
        assert host.embodied.fault is None and responses(server.wire)[0]["response"] == {"status": "commanded"}


# ----- tracks: shadow re-grounds by name, and "on" re-grounds while ER is busy ------


async def test_shadow_regrounds_a_live_track_by_its_label_and_compares_with_the_tracker():
    now, server, tracker, pointer = [100.0], Server(talk_responder([])), FakeTracker(), FakePointer()
    trace = Trace(clock=lambda: now[0])
    async with rig(clock=lambda: now[0], embodied=factory(server, now, client=pointer, pointer_trace=trace,
                                                          tracker=tracker, reground_s=0)) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        looks = len(pointer.jobs)  # ER's seed look itself was compared too
        assert [j.label for j in pointer.jobs] == ["seal pup"]
        drain(motion.intents)
        await feed(host, now, tracker, 1.6)
        fresh_frame(host, now)
        await until(lambda: len(pointer.jobs) == looks + 1)
        job = pointer.jobs[-1]
        assert job.label == track.label == "seal pup"
        pointer.answer(job, 505, 655)  # beside the tracker's point (test_er_tracker's default, in reach)
        await until(lambda: any(r["purpose"] == "reground" for r in rows(trace)))
        row = next(r for r in rows(trace) if r["purpose"] == "reground")
        assert row["tracker"]["inside_box"] and row["tracker"]["point"] == [500.0, 650.0]
        assert row["gap_deg"] < 1.5 and row["why"] == "timed" and "action" not in row and row["agrees"] is True
        await asyncio.sleep(.05)
        assert len(tracker.seeds) == 1 and tracker.promoted == [1] and track.regrounds == 0  # nothing acted
        assert motion.intents.empty()


def busy_factory(server, now, tracker, pointer, trace, pointer_mode):
    changes = {"reground_s": 3.0, "track_s": 4.0}
    if pointer_mode == "off":
        return factory(server, now, client=None, pointer_trace=trace, tracker=tracker, pointer="off", **changes)
    return factory(server, now, client=pointer, pointer_trace=trace, tracker=tracker, pointer=pointer_mode,
                   **changes)


@pytest.mark.parametrize("pointer_mode", ["on", "off"])
async def test_on_mode_regrounds_by_name_while_ers_one_socket_is_busy(pointer_mode):
    """The starvation case: talk holds ER's socket for the whole track. Without the
    pointer no re-ground can go and the track ends unconfirmed; with it, Perceptron
    re-grounds the same lease by name every couple of seconds."""
    now, kinds, tracker, pointer = [100.0], [], FakeTracker(), FakePointer()
    trace = Trace(clock=lambda: now[0])
    server = Server(talk_responder(kinds))
    async with rig(clock=lambda: now[0], embodied=busy_factory(server, now, tracker, pointer, trace,
                                                               pointer_mode)) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        started, seeded, answered = now[0], [1], set()
        await until(lambda: host.embodied.session.idle)
        server.hold = True  # ER takes the next spoken turn and never gives the socket back
        for n in range(2, 10):  # about 8 s of talk, twice the give-up window
            fresh_frame(host, now)
            say(host, f"and here is another thing, number {n}", live_id=f"e:0:u:{n}")
            await feed(host, now, tracker, 1.0)
            for job in pointer.jobs:
                if job.ident not in answered and job.label == "seal pup":
                    answered.add(job.ident)
                    pointer.answer(job, 500, 650)  # where the tracker holds it (test_er_tracker's default)
            await asyncio.sleep(.03)
            await answer_seeds(host, now, tracker, seeded)
            if host.embodied._track is None:
                break
        assert not host.embodied.session.idle and asked(server) == 0  # no [TRACKING] turn could go
        if pointer_mode == "off":
            assert host.embodied._track is None
            assert next(e for e in reversed(host.embodied.trace.events)
                        if e["kind"] == "track_end")["reason"] == "unconfirmed"
            return
        assert host.embodied._track is track and now[0] - started > 7, list(host.embodied.trace.events)[-3:]
        assert track.pointer_regrounds >= 3 and track.regrounds == track.pointer_regrounds
        assert host.embodied.counts["tracks"] == 1 and host.runtime.permits(track.effect)
        assert tracker.promoted[0] == 1 and len(tracker.promoted) == 1 + track.pointer_regrounds
        regrounded = [e for e in host.embodied.trace.events if e["kind"] == "track_regrounded"]
        assert regrounded and all(e["source"] == "perceptron" and e["request"].startswith("p") for e in regrounded)
        actions = rows(trace, "pointer_action")
        assert actions and all(a["outcome"] == "commanded" for a in actions)


@pytest.mark.parametrize("case", ["live_moved", "out_of_reach", "lease_revoked", "er_shadow"])
async def test_an_on_mode_reground_passes_the_same_gates(case):
    now, server, tracker, pointer = [100.0], Server(talk_responder([])), FakeTracker(), FakePointer()
    trace = Trace(clock=lambda: now[0])
    mode = "shadow" if case == "er_shadow" else "on"
    async with rig(clock=lambda: now[0], embodied=factory(server, now, client=pointer, pointer_trace=trace,
                                                          tracker=tracker, pointer="on", mode=mode,
                                                          reground_s=0)) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        await feed(host, now, tracker, 1.6)
        fresh_frame(host, now)
        await until(lambda: any(j.label == "seal pup" for j in pointer.jobs[1:]))
        job = pointer.jobs[-1]
        if case == "live_moved":
            host.outputs.last_primary_motion_at = now[0]  # Live moved after the pointer was asked
        elif case == "lease_revoked":
            host.runtime.revoke_effect(track.effect.id)
            await until(lambda: host.embodied._track is None)
        # Agrees with the tracker (500, 650: test_er_tracker's default, inside the head's reach): the
        # other gates decide.
        pointer.answer(job, 500, 645)
        await until(lambda: any(r["purpose"] == "reground" for r in rows(trace)))
        row = next(r for r in rows(trace) if r["purpose"] == "reground")
        if case == "live_moved":
            assert row["action"] == "superseded" and len(tracker.seeds) == 1
        elif case == "lease_revoked":
            assert row["action"] == "track_changed" and host.embodied._track is None
            assert host.embodied.counts["tracks"] == 1 and len(tracker.seeds) == 1  # never a new track
        else:
            assert row["action"] == "seeding" and len(tracker.seeds) == 2
            if case == "out_of_reach":
                host.embodied._gaze = lambda _point: (57.0, 20.0)  # beyond the head's reach at that pitch
            await answer_seeds(host, now, tracker, [1])
            await until(lambda: rows(trace, "pointer_action"))
            action, = rows(trace, "pointer_action")
            if case == "out_of_reach":
                assert (action["outcome"], action["reason"]) == ("rejected", "out_of_reach")
                assert track.regrounds == 0 and tracker.promoted == [1]
                assert motion._track_target is None or motion._track_target.yaw < 40  # never toward yaw 57
            else:
                assert action["outcome"] == "shadow" and track.effect is None and track.regrounds == 1
                assert motion._track_target is None and motion.intents.empty()


async def test_an_er_look_that_takes_the_trackers_slot_wins_over_a_pointer_reground():
    """The tracker has one candidate slot: an ER seed asked for after the pointer's
    replaces it, so the pointer's seed must never be promoted over it."""
    now, kinds, tracker, pointer = [100.0], [], FakeTracker(), FakePointer()
    trace = Trace(clock=lambda: now[0])
    server = Server(talk_responder(kinds, spoken=("look_at_point", {"y": 480, "x": 600, "label": "seal pup"})))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, client=pointer, pointer_trace=trace,
                                                          tracker=tracker, pointer="on", reground_s=0)) as (
            host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        await feed(host, now, tracker, 1.6)
        fresh_frame(host, now)
        await until(lambda: any(j.label == "seal pup" for j in pointer.jobs[1:]))
        pointer.answer(pointer.jobs[-1], 505, 645)
        await until(lambda: len(tracker.seeds) == 2)  # the pointer's re-ground seed
        say(host, "Loopy, look at it again", live_id="e:0:u:2")
        await until(lambda: len(tracker.seeds) == 3)  # ER's own look took the slot
        cover_poses(host, now, .05)
        tracker.emit("seeded", 2, point=point(now, 505, 645))
        await until(lambda: rows(trace, "pointer_action"))
        action, = rows(trace, "pointer_action")
        assert (action["outcome"], action["reason"]) == ("rejected", "replaced") and tracker.promoted == [1]
        tracker.emit("seeded", 3, point=point(now, 480, 600))
        await until(lambda: tracker.promoted == [1, 3])
        assert host.embodied._track is track and track.regrounds == 1 and track.pointer_regrounds == 0


def pointer_rig(server, now, tracker, pointer, trace, **changes):
    return rig(clock=lambda: now[0], embodied=factory(server, now, client=pointer, pointer_trace=trace,
                                                      tracker=tracker, pointer="on", **changes))


async def pointer_reground_asked(host, now, tracker, pointer):
    """Past the pointer's cadence on a fresh frame: its re-ground of the track is in flight."""
    await feed(host, now, tracker, 1.6)
    fresh_frame(host, now)
    await until(lambda: any(j.label == "seal pup" for j in pointer.jobs[1:]))
    return pointer.jobs[-1]


@pytest.mark.parametrize("repick", ["new_label", "same_label", "during_catch_up"])
async def test_a_late_pointer_answer_never_seeds_ers_newer_target(repick):
    """P1, Codex's reproduction: the pointer asks for the seal pup; ER then re-picks the
    target (the mug, or the seal pup somewhere else); the seal pup answer arrives after
    that. It used to seed the old coordinates under the new label (action "seeding")."""
    label = "mug" if repick == "new_label" else "seal pup"
    now, kinds, tracker, pointer = [100.0], [], FakeTracker(), FakePointer()
    trace = Trace(clock=lambda: now[0])
    server = Server(talk_responder(kinds, spoken=("look_at_point", {"y": 400, "x": 300, "label": label})))
    async with pointer_rig(server, now, tracker, pointer, trace, reground_s=0) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        job = await pointer_reground_asked(host, now, tracker, pointer)
        revision = track.revision
        if repick == "during_catch_up":  # the answer agrees and seeds; ER re-picks before it catches up
            pointer.answer(job, 505, 655)
            await until(lambda: len(tracker.seeds) == 2)
        say(host, f"Loopy, look at the {label}", live_id="e:0:u:2")
        await until(lambda: len(tracker.seeds) == 2 + (repick == "during_catch_up"))
        cover_poses(host, now, .05)
        tracker.emit("seeded", len(tracker.seeds), point=point(now, 400, 300))  # ER's own look
        await until(lambda: track.regrounds == 1)
        assert host.embodied._track is track and track.label == label and track.revision != revision
        if repick == "during_catch_up":
            tracker.emit("seeded", 2, point=point(now, 505, 655))
            await until(lambda: rows(trace, "pointer_action"))
            action, = rows(trace, "pointer_action")
            assert (action["outcome"], action["reason"]) == ("rejected", "track_changed")
        else:
            pointer.answer(job, 505, 655)  # where the seal pup was, before ER re-picked
            await until(lambda: any(r["purpose"] == "reground" for r in rows(trace)))
            row = next(r for r in rows(trace) if r["purpose"] == "reground")
            assert row["action"] == "track_changed" and row["label"] == "seal pup"
            await asyncio.sleep(.05)
            assert len(tracker.seeds) == 2 and host.embodied._pointer_seed is None
            assert not rows(trace, "pointer_action")
        assert track.pointer_regrounds == 0 and tracker.promoted == [1, len(tracker.seeds)]


async def test_a_pointer_refresh_never_outvotes_ers_gone():
    """P2, Codex's reproduction: ER's [TRACKING] turn goes out, the pointer re-grounds the
    same target while ER answers, then ER says ack (gone). The refresh used to move
    `grounded` past the request, so the ack no longer ended the track."""
    now, kinds, tracker, pointer = [100.0], [], FakeTracker(), FakePointer()
    trace = Trace(clock=lambda: now[0])
    server = Server(talk_responder(kinds, tracking=[("ack", {})]))
    async with pointer_rig(server, now, tracker, pointer, trace, reground_s=1.0) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        await until(lambda: host.embodied.session.idle)
        server.hold = True
        await feed(host, now, tracker, 1.1)
        fresh_frame(host, now)
        await until(lambda: server.held)  # ER's [TRACKING] turn is out, not yet answered
        asked_at = host.embodied.session.outstanding.created_at
        job = await pointer_reground_asked(host, now, tracker, pointer)
        pointer.answer(job, 505, 655)
        await until(lambda: len(tracker.seeds) == 2)
        await answer_seeds(host, now, tracker, [1])
        await until(lambda: track.pointer_regrounds == 1)
        assert host.embodied._track is track and track.grounded > asked_at  # the refresh landed
        server.release()  # ER: ack, the seal pup is gone
        await until(lambda: host.embodied._track is None)
        end = next(e for e in reversed(host.embodied.trace.events) if e["kind"] == "track_end")
        assert end["reason"] == "er_ack" and host.embodied.counts["tracks"] == 1


@pytest.mark.parametrize("case, answer_at, action", [
    # The tracker holds the seal pup at (500, 650), test_er_tracker's default inside the head's reach.
    ("inside_the_box", (505, 655), "seeding"),
    ("within_5_degrees", (500, 703), "seeding"),  # outside the 64 px box, 4.7 deg from its centre
    ("wrong_object", (400, 300), "disagrees"),  # the person holding the seal pup
    ("just_too_far", (500, 729), "disagrees"),  # 6.9 deg
    ("no_tracker_point", (505, 655), "unverified"),  # nothing to compare with in that frame
])
async def test_an_on_mode_reground_moves_the_track_only_where_the_tracker_agrees(case, answer_at, action):
    """P3: Mk1.5 picks the person over a held toy, so a re-ground by name alone could
    move the track onto the wrong object, where ER's next check might then confirm it."""
    now, tracker, pointer = [100.0], FakeTracker(), FakePointer()
    trace = Trace(clock=lambda: now[0])
    server = Server(talk_responder([]))
    async with pointer_rig(server, now, tracker, pointer, trace, reground_s=0) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        await feed(host, now, tracker, 1.6)  # the tracker holds the seal pup at (500, 650)
        if case == "no_tracker_point":
            cover_poses(host, now, .3)  # the next frame has no tracked point within 0.1 s
        frame = fresh_frame(host, now)
        await until(lambda: any(j.label == "seal pup" for j in pointer.jobs[1:]))
        grounded = track.grounded
        pointer.answer(pointer.jobs[-1], *answer_at)
        await until(lambda: any(r["purpose"] == "reground" for r in rows(trace)))
        row = next(r for r in rows(trace) if r["purpose"] == "reground")
        assert row["action"] == action and row["frame"] == frame.sequence
        if case == "no_tracker_point":
            assert row["agrees"] is None and "tracker" not in row
        else:
            gap = host.embodied._gap(FrameRef(frame.sequence, "f", frame.captured_at, 640, 360, frame.pose.values,
                                              "commanded_target", None), (500, 650), answer_at)
            assert (row["tracker"]["inside_box"], row["gap_deg"]) == (case == "inside_the_box", gap)
            assert row["agrees"] is (action == "seeding") and (gap < 5) is (action == "seeding")
        if action == "seeding":
            await answer_seeds(host, now, tracker, [1])
            await until(lambda: rows(trace, "pointer_action"))
            assert rows(trace, "pointer_action")[0]["outcome"] == "commanded" and track.pointer_regrounds == 1
        else:  # logged only: nothing seeded, moved or refreshed
            await asyncio.sleep(.05)
            assert len(tracker.seeds) == 1 and tracker.promoted == [1] and not rows(trace, "pointer_action")
            assert host.embodied._track is track and track.grounded == grounded and track.pointer_regrounds == 0


# ----- "on": re-aim a look ER named whose frame failed the quiet-head gate ------------


@pytest.mark.parametrize("case", ["commanded", "waits_for_live", "live_moved", "newer_speech", "out_of_reach",
                                  "er_shadow", "no_quiet_frame", "not_nameable"])
async def test_an_on_mode_reaim_passes_every_gate_of_an_er_look(case):
    now, pointer, decided = [100.0], FakePointer(), [case != "waits_for_live"]
    server = Server(look(label="upwards" if case == "not_nameable" else "mug"))
    trace = Trace(clock=lambda: now[0])
    async with rig(clock=lambda: now[0], embodied=factory(server, now, client=pointer, pointer_trace=trace,
                                                          pointer="on", decided=decided,
                                                          mode="shadow" if case == "er_shadow" else "on")) as (
            host, _a, motion, _c):
        embodied = host.embodied
        await engaged(host, motion, now)
        publish_frame(host, now, quiet=False)  # the head was moving when ER's frame was exposed
        now[0] += .2
        say(host, "Loopy, look at my mug")
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"] == {"status": "rejected", "reason": "untrusted_geometry"}
        compared = len(pointer.jobs)  # the same-frame comparison
        if case == "not_nameable":
            publish_frame(host, now, quiet=True)
            await asyncio.sleep(.05)
            assert len(pointer.jobs) == compared and embodied._rescue_wait is None
            return
        await asyncio.sleep(.02)
        assert len(pointer.jobs) == compared  # no quiet frame yet: the re-aim waits
        if case == "no_quiet_frame":
            publish_frame(host, now, quiet=False)
            now[0] += RESCUE_WAIT_S
            await until(lambda: rows(trace, "pointer_skipped"))
            assert rows(trace, "pointer_skipped")[0]["reason"] == "no_quiet_frame"
            assert len(pointer.jobs) == compared and motion.intents.empty()
            return
        quiet = publish_frame(host, now, quiet=True)
        await until(lambda: len(pointer.jobs) == compared + 1)
        job = pointer.jobs[-1]
        assert job.label == "mug"
        if case == "live_moved":
            host.outputs.last_primary_motion_at = now[0]
        elif case == "newer_speech":
            embodied._newest_spoken = now[0]
        elif case == "out_of_reach":
            embodied.policy = GeometryPolicy(reach_yaw=10)
        pointer.answer(job, 500, 980 if case == "out_of_reach" else 700)
        await until(lambda: any(e["kind"] == "pointer_look" for e in embodied.trace.events))
        look_event = next(e for e in embodied.trace.events if e["kind"] == "pointer_look")
        assert look_event["frame"] == quiet.sequence and look_event["call"].endswith(RESCUE)
        expected = {"commanded": ("commanded", ""), "waits_for_live": ("deferred", "waiting_for_primary"),
                    "live_moved": ("rejected", "superseded"), "newer_speech": ("rejected", "superseded"),
                    "out_of_reach": ("rejected", "out_of_reach"), "er_shadow": ("shadow", "")}[case]
        assert (look_event["outcome"], look_event["reason"]) == expected
        if case == "waits_for_live":
            await asyncio.sleep(.03)
            assert motion.intents.empty()
            decided[0] = True
            await until(lambda: not motion.intents.empty())
        if case in ("commanded", "waits_for_live"):
            intent, = drain(motion.intents)
            assert intent.action == "look_at" and intent.effect.source.name == "EMBODIED"
            assert embodied.counts["pointer_looks"] == (case == "commanded")
        else:
            await asyncio.sleep(.03)
            assert motion.intents.empty()
        row = next(r for r in rows(trace) if r["purpose"] == "rescue")
        assert row["request"] == "r1" and row["action"].startswith(expected[0])
        assert row["frame"] == quiet.sequence
        # One re-aim per ER request, whatever became of it.
        publish_frame(host, now, quiet=True)
        await asyncio.sleep(.03)
        assert len(pointer.jobs) == compared + 1


async def test_an_er_cancellation_withdraws_its_reaim():
    now, pointer = [100.0], FakePointer()
    server = Server(look())
    async with rig(clock=lambda: now[0], embodied=factory(server, now, client=pointer, pointer="on")) as (
            host, _a, motion, _c):
        embodied = host.embodied
        await engaged(host, motion, now)
        publish_frame(host, now, quiet=False)
        now[0] += .2
        say(host, "Loopy, look at my mug")
        await until(lambda: responses(server.wire))
        publish_frame(host, now, quiet=True)
        await until(lambda: len(pointer.jobs) == 2)
        embodied.on_cancel(embodied.session.outstanding, ["call-1"])
        pointer.answer(pointer.jobs[-1], 500, 700)
        await asyncio.sleep(.05)
        assert motion.intents.empty() and not any(e["kind"] == "pointer_look" for e in embodied.trace.events)


# ----- configuration and app flags --------------------------------------------------


def test_pointer_config_is_validated_and_off_ignores_a_pointer():
    with pytest.raises(ValueError):
        ErConfig(paid_tier=True, pointer="maybe")
    with pytest.raises(ValueError):
        ErConfig(paid_tier=True, pointer="on", pointer_reground_s=.1)
    host = SimpleNamespace(snapshot=None)
    embodied = Embodied(host, None, None, None, None, config=ErConfig(paid_tier=True), calibration=None,
                        pointer=FakePointer())
    assert embodied.pointer is None


@pytest.mark.parametrize("argv, message", [
    (["--pointer", "perceptron"], "--er shadow or on"),
    (["--er", "shadow", "--er-paid-tier", "--behavior", "off", "--pointer", "perceptron"], "--er-trace or"),
    (["--er", "shadow", "--er-paid-tier", "--behavior", "off", "--er-trace", "t.jsonl", "--pointer", "perceptron",
      "--pointer-reground", ".1"], "0.5 to 30"),
    (["--er", "shadow", "--er-paid-tier", "--behavior", "off", "--pointer-trace", "p.jsonl", "--pointer", "perceptron",
      "--pointer-timeout", "20"], "0.5 to 10"),
])
def test_pointer_flag_validation(argv, message):
    import loopy.runtime.app as loopy_app

    with pytest.raises(ValueError, match=message):
        loopy_app.validate_args(loopy_app.parser().parse_args(argv))


def test_pointer_is_off_by_default_and_reaches_er_with_its_trace_beside_ers(tmp_path):
    import loopy.runtime.app as loopy_app

    args = loopy_app.parser().parse_args([])
    assert args.pointer == "off" and args.pointer_mode == "shadow"
    args = loopy_app.parser().parse_args(["--er", "shadow", "--er-paid-tier", "--behavior", "off",
                                          "--er-trace", str(tmp_path / "er-trace.jsonl"),
                                          "--pointer", "perceptron", "--pointer-reground", "2"])
    loopy_app.validate_args(args)
    assert loopy_app.pointer_trace_path(args) == tmp_path / "er-trace.pointer.jsonl"
    runtime = SimpleNamespace(snapshot=SimpleNamespace(state=State.ASLEEP))
    host = SimpleNamespace(runtime=runtime, outputs=None, hub=None, motion=None, provider=None)
    pointer = FakePointer()
    embodied = loopy_app.embodied_factory(args, "unused", None, pointer=pointer)(host)
    assert embodied.pointer is pointer and embodied.config.pointer == "shadow"
    assert embodied.config.pointer_reground_s == 2 and embodied.pointer_trace.path == tmp_path / "er-trace.pointer.jsonl"
    plain = loopy_app.embodied_factory(loopy_app.parser().parse_args(["--er", "shadow", "--er-paid-tier"]), "unused", None,
                                       pointer=pointer)(host)
    assert plain.pointer is None and plain.config.pointer == "off"
    with pytest.raises(RuntimeError, match="PERCEPTRON_API_KEY or OPENROUTER_API_KEY"):
        loopy_app.pointer_client(args, lambda _name: None)
    client = loopy_app.pointer_client(args, lambda name: "k" if name == "OPENROUTER_API_KEY" else None)
    try:
        assert [p.name for p in client.client.providers] == ["openrouter"]
    finally:
        client.close()


def test_er_review_summarises_pointer_answers():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
    from loopy_feasibility.er_review import pointer_summary

    summary = pointer_summary([
        {"kind": "pointer", "purpose": "er_look", "status": "ok", "latency_s": .7, "gap_deg": 2.0, "cost_usd": 6e-5},
        {"kind": "pointer", "purpose": "er_look", "status": "timeout", "latency_s": 3.5, "cost_usd": 0},
        {"kind": "pointer", "purpose": "reground", "status": "ok", "latency_s": .8, "gap_deg": 7.0,
         "action": "seeding", "cost_usd": 6e-5},
        {"kind": "pointer_action", "purpose": "reground", "outcome": "commanded", "reason": ""},
        {"kind": "pointer_skipped", "purpose": "rescue", "reason": "no_quiet_frame"}])
    assert summary["er_look"]["asked"] == 2 and summary["er_look"]["found"] == 1
    assert summary["er_look"]["within_5deg"] == 1 and summary["er_look"]["latency_s"]["p50"] == .7
    assert summary["reground"]["actions"] == {"seeding": 1, "seeded->commanded": 1}
    assert summary["skipped"] == {"rescue:no_quiet_frame": 1}

"""Offline tests for the feasibility harness core: events, manifest, providers, app tracer."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import manifest as mf  # noqa: E402
from loopy_feasibility import paths, providers  # noqa: E402
from loopy_feasibility.app_trace import TARGETS, AppTracer, TickStats  # noqa: E402
from loopy_feasibility.events import (  # noqa: E402
    EventLog,
    intervals,
    join_report,
    read_events,
)
from loopy_feasibility.providers import rules  # noqa: E402


def test_kit_is_vendored_verbatim():
    validate = paths.kit_tool("validate")
    validate.main()  # raises on a checksum or link mismatch


def test_event_log_round_trip_and_join(tmp_path):
    log = EventLog(tmp_path / "e.jsonl", "run1")
    log.emit("evidence_ready", episode_id="x", t_ms=10, proposal_id="p1")
    log.emit("request_sent", episode_id="x", t_ms=11, proposal_id="p1")
    log.emit("decision_ready", episode_id="x", t_ms=40, proposal_id="p1")
    log.emit("admission", episode_id="x", t_ms=41, proposal_id="p1", admitted=True, reason="claimed")
    log.emit("evidence_ready", episode_id="y", t_ms=50, proposal_id="p2")  # never ends: must be reported
    log.close()
    rows = read_events(tmp_path / "e.jsonl")
    report = join_report(rows)
    assert not report["joined"] and report["unjoined"] == ["run1/y/p2"]
    span = next(s for s in intervals(rows) if s["proposal_id"] == "p1")
    assert span["decision_latency_ms"] == 30 and span["provider_ms"] == 29 and span["admission_delay_ms"] == 1
    with pytest.raises(ValueError):
        log.emit("exposure", episode_id="x")  # a receipt is never renamed; unknown types are refused


def test_manifest_records_repo_and_verified_audio_settings():
    m = mf.build("E01", "r1", split="test")
    assert m["status"] == "IN PROGRESS" and m["repo_commit"]
    base = m["baseline_configuration"]
    import loopy.runtime.app as loopy_app  # the reserve is whatever the app's own parser defaults to, not a number copied here
    assert base["audio_reserve_ms"] == loopy_app.parser().get_default("playback_reserve_ms")
    assert base["sdk_queue_ms"] == 3000 and base["admission_cap_ms"] == 2500
    with pytest.raises(KeyError):
        mf.build("E01", "r1", nonsense=1)


def test_run_dir_is_unique(tmp_path):
    a = paths.run_dir("E02", "x", tmp_path)
    b = paths.run_dir("E02", "x", tmp_path)
    assert a != b and a.exists() and b.exists()
    with pytest.raises(ValueError):
        paths.run_dir("E2", "x", tmp_path)


class Scripted(providers.Adapter):
    provider, model, condition = "fake", "fake-1", "text"

    def __init__(self, reply=None, delay=0.0, error=None):
        super().__init__()
        self.reply, self.delay, self.error = reply, delay, error

    async def _decide(self, case_input, stamp):
        if self.error:
            raise self.error
        stamp.mark()
        await asyncio.sleep(self.delay)
        return self.reply


CASE = {"question": "Q?", "options": {"A": "a", "B": "b"}, "state": {}}


async def test_attempt_statuses_and_timestamps():
    ok = await providers.attempt(Scripted(providers.Reply("A", True)), CASE, wait_limit_s=1)
    assert ok.status == "ok" and ok.t_evidence_ready_ms <= ok.t_request_sent_ms <= ok.t_terminal_ms
    unknown = await providers.attempt(Scripted(providers.Reply("Z", True)), CASE, wait_limit_s=1)
    assert unknown.status == "invalid" and unknown.prediction == "Z"  # claimed valid, but not an option
    slow = await providers.attempt(Scripted(providers.Reply("A", True), delay=1), CASE, wait_limit_s=.05)
    assert slow.status == "timeout" and slow.prediction is None and slow.t_request_sent_ms is not None
    pre = await providers.attempt(Scripted(error=RuntimeError("KEY missing")), CASE, wait_limit_s=1)
    assert pre.status == "error" and pre.t_request_sent_ms is None  # failed before sending


def test_rules_use_state_not_ids():
    case = {"question": "Should this audio trigger an interruption?",
            "options": {"YIELD": "Interrupt.", "WAIT": "Ignore."},
            "state": {"robot_speaking": True, "audio_source": "robot_speaker_echo", "recognized_text": "stop"}}
    assert rules.decide(case) == ("WAIT", "own_echo")
    assert rules.decide({"question": "?", "options": {"X": "x", "Y": "y"}, "state": {}}) == (None, "no_rule")
    assert rules.RulesAdapter().model.endswith(rules.POLICY_HASH[:12])


def test_provider_specs():
    assert providers.build("qwen@auto").condition == "text_think_auto"
    assert providers.build("openai:gpt-5.6-luna@low").condition == "text_reasoning_low"
    with pytest.raises(ValueError):
        providers.build("cerebras")
    with pytest.raises(ValueError):
        providers.build("mystery")
    # an unset Cerebras effort is the provider's default, which still reasons: label it as such
    assert providers.build("cerebras:m").condition == "text_reasoning_provider_default"
    assert providers.build("cerebras:m@high").settings()["reasoning_effort"] == "high"
    with pytest.raises(ValueError):
        providers.build("cerebras:m@max")


def test_typed_request_shapes():
    from loopy_feasibility.providers.qwen import parse_typed, typed_request
    ours = typed_request(CASE, context="c", think="never", model=None)
    assert ours["questions"]["decision"]["criteria"] == {"A": "a", "B": "b"} and ours["think"] == "never"
    strict = typed_request(CASE, context="c", think=None, model="jev-1.13.0", strict=True)
    assert "context" not in strict and strict["state"] == {"context": "c", "input": {}}
    with pytest.raises(ValueError):
        typed_request({**CASE, "images": [{"id": "f", "data": "eA=="}]}, context=None, think=None, model=None,
                      strict=True)
    reply = parse_typed({"model": "m", "answers": {"decision": {"type": "choice", "choice": "B", "confidence": .8}}})
    assert (reply.prediction, reply.schema_valid, reply.confidence) == ("B", True, .8)
    assert not parse_typed({"answers": {}}).schema_valid


def test_tracer_hook_points_exist_in_the_app():
    found, missing = AppTracer.resolve()
    assert not missing and len(found) == len(TARGETS)


class _Bridge:
    def __init__(self):
        self._played_utterance, self._generation = "u1", 3

    def request_interrupt(self):
        return "flushed"


class _Playback:
    rate = 48000

    def push(self, mono):
        return 1.6


class _Runtime:
    def interrupt(self):
        raise RuntimeError("app error passes through")


def test_tracer_logs_after_the_original_and_restores(tmp_path):
    import numpy as np
    module = type(sys)("fake_app")
    module.AudioBridge, module.BufferedPlayback, module.Supervisor = _Bridge, _Playback, _Runtime
    sys.modules["fake_app"] = module
    targets = (("fake_app", "AudioBridge", "request_interrupt"), ("fake_app", "BufferedPlayback", "push"),
               ("fake_app", "Supervisor", "interrupt"))
    log = EventLog(tmp_path / "t.jsonl", "trace")
    tracer = AppTracer(log)
    original = _Bridge.request_interrupt
    tracer.install(targets)
    try:
        assert _Bridge().request_interrupt() == "flushed"
        assert _Playback().push(np.full(960, .2, dtype=np.float32)) == 1.6
        assert _Playback().push(np.zeros(960, dtype=np.float32)) == 1.6  # silence is counted, not logged
        assert _Playback().push(np.full(960, .2, dtype=np.float32)) == 1.6
        with pytest.raises(RuntimeError):
            _Runtime().interrupt()
    finally:
        tracer.uninstall()
        sys.modules.pop("fake_app")
    assert _Bridge.request_interrupt is original
    kinds = [r["event_type"] for r in log.rows]
    assert kinds == ["stop_requested", "sdk_enqueue", "sdk_enqueue"]
    push, after_pause = log.rows[1]["payload"], log.rows[2]["payload"]
    assert push["lead_ms"] == 1600 and push["duration_ms"] == 20 and push["samples"] == 480
    assert (push["start_sample"], after_pause["start_sample"]) == (0, 960)  # the silent push still counts
    assert after_pause["silent_pushes_before"] == 1
    assert log.rows[1]["payload"]["predicted_audible_ms"] - log.rows[1]["t_ms"] == pytest.approx(1600, abs=.01)


def test_the_trace_tells_where_the_body_heard_something():
    from loopy.judgment.live import LiveScene
    log = EventLog(None, "trace")
    tracer = AppTracer(log)
    tracer.install((("loopy.judgment.live", "LiveScene", "toward"),))
    try:
        LiveScene().toward(12.5, -30., True, -41.)
    finally:
        tracer.uninstall()
    (row,) = log.rows
    assert row["event_type"] == "receipt" and row["payload"] == dict(kind="direction", at_ms=12500., heading=-30., off=-41., flag=True)


def test_tracer_refuses_partial_install():
    with pytest.raises(RuntimeError):
        AppTracer(EventLog(None, "x")).install((("loopy.runtime.runtime", "Supervisor", "no_such_method"),))


def test_tick_stats():
    stats = TickStats(late_ms=30, stall_ms=100)
    t = 0.0
    for gap in [20] * 50 + [45, 150] + [20] * 10:
        stats.add(t, t + 1)
        t += gap
    summary = stats.summary()
    assert summary["late_ticks"] == 2 and summary["stalls_over_ms"] == 1 and summary["interval_ms"]["p50"] == 20


def test_run_py_lists_every_experiment():
    import subprocess
    out = subprocess.run([sys.executable, "research/feasibility/run.py", "--help"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1], timeout=60)
    assert out.returncode == 0, out.stderr
    for n in range(10):
        assert f"e0{n}" in out.stdout


def _mock(handler):
    import httpx
    return httpx.MockTransport(handler)


async def test_qwen_and_jev_adapters_over_http():
    import httpx
    from loopy_feasibility.providers.jev import JevAdapter
    from loopy_feasibility.providers.qwen import QwenAdapter
    seen = []

    def handler(request: httpx.Request):
        if request.url.path == "/healthz":
            return httpx.Response(200, json={"status": "ok", "backend": "/models/qwen-q6.gguf"})
        body = json.loads(request.content)
        seen.append((request.url.host, request.headers.get("authorization"), body))
        choice = "YES" if "YES" in body["questions"]["decision"]["criteria"] else "B"  # the synthetic probe
        return httpx.Response(200, json={"model": "openjev-0.1", "answers": {"decision": {
            "type": "choice", "choice": choice, "confidence": .9}}})
    qwen = QwenAdapter(transport=_mock(handler))
    probe = await qwen.probe()
    assert probe["availability"] == "AVAILABLE" and qwen.backend == "qwen-q6.gguf"
    result = await providers.attempt(qwen, CASE, wait_limit_s=2)
    assert result.status == "ok" and result.prediction == "B" and result.resolved_model == "qwen-q6.gguf"
    assert seen[-1][2]["think"] == "never" and seen[-1][2]["questions"]["decision"]["criteria"] == {"A": "a", "B": "b"}
    jev = JevAdapter(transport=_mock(handler))
    jev._key = "k"
    result = await providers.attempt(jev, CASE, wait_limit_s=2)
    host, auth, body = seen[-1]
    assert result.status == "ok" and host == "api.typesafe.ai" and auth == "Bearer k"
    assert body["model"] == "jev-1.13.0" and "think" not in body and "context" in body["state"]
    await qwen.aclose()
    await jev.aclose()


async def test_openai_and_cerebras_adapters_send_strict_schema(monkeypatch):
    import httpx
    from loopy_feasibility.providers.cerebras import CerebrasAdapter
    from loopy_feasibility.providers.openai_luna import LunaAdapter
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("CEREBRAS_API_KEY", "test-key")
    bodies = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        bodies.append((request.url.path, body))
        if request.url.path.endswith("/responses"):
            return httpx.Response(200, json={
                "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6-luna-2026-09-01",
                "status": "completed", "output": [{"type": "message", "id": "m1", "role": "assistant",
                                                   "status": "completed", "content": [
                                                       {"type": "output_text", "text": '{"choice": "A"}',
                                                        "annotations": []}]}],
                "parallel_tool_calls": False, "tool_choice": "auto", "tools": []})
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "some-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": '{"choice": "B"}'}}]})
    luna = LunaAdapter(reasoning="low", transport=_mock(handler))
    result = await providers.attempt(luna, CASE, wait_limit_s=5)
    assert result.status == "ok" and result.prediction == "A" and result.resolved_model == "gpt-6-luna-2026-09-01"
    path, body = bodies[-1]
    assert body["reasoning"] == {"effort": "low"} and body["store"] is False
    assert body["text"]["format"]["schema"]["properties"]["choice"]["enum"] == ["A", "B"]
    cerebras = CerebrasAdapter("some-model", transport=_mock(handler))
    result = await providers.attempt(cerebras, CASE, wait_limit_s=5)
    assert result.status == "ok" and result.prediction == "B" and bodies[-1][1]["response_format"]["type"] == "json_schema"
    images = await providers.attempt(luna, {**CASE, "images": [{"id": "f", "data": "eA=="}]}, wait_limit_s=5)
    assert images.status == "error" and images.t_request_sent_ms is None
    await luna.aclose()
    await cerebras.aclose()

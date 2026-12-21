"""No hardware, account, or wall-clock conversation required."""
import asyncio
import base64
import json
from contextlib import asynccontextmanager

import pytest

from loopy.contracts.observations import ObservationHub
from loopy.providers.duplex import DUPLEX_MODEL, DuplexProvider
from loopy.providers.gemini_contracts import GeminiConfig
from loopy.runtime.arguments import parser, validate_args
from loopy.runtime.runtime import State, Supervisor
from tests.test_gemini_runtime import Outputs, Socket, until, video_fixture
from tests.test_live_history_integration import live_host

CONFIG = GeminiConfig(model=DUPLEX_MODEL, voice="Fola", video_mime="image/jpeg")


class DuplexSocket(Socket):
    def __init__(self):
        super().__init__()
        self.events.get_nowait()
        self.reconnects = 0

    async def create(self, payload):
        self.payload = payload

    async def reconnect(self):
        self.reconnects += 1

    def event(self, kind, **kwargs):
        self.push(dict(event_type=kind, **kwargs))

    def caption(self, role, text):
        self.event("output.transcript.start", transcript_id=role, source=role)
        self.event("output.transcript.delta", transcript_id=role, text=text)

    def stop(self, role):
        self.event("output.transcript.stop", transcript_id=role)

    def sent_as(self, kind):
        return [x for x in self.sent if x["event_type"] == kind]


@asynccontextmanager
async def rig(**kwargs):
    socket, hub = DuplexSocket(), ObservationHub()

    async def opener():
        return socket

    runtime = Supervisor(lambda: provider)
    outputs = Outputs(runtime)
    provider = DuplexProvider(runtime, outputs, hub, opener, config=CONFIG, **kwargs)
    try:
        runtime.wake()
        await runtime.wait_for(lambda state: state.state == State.ENGAGED)
        outputs.revoked = 0  # Exclude the wake scope transition.
        yield provider, socket, outputs
    finally:
        await runtime.aclose()


def test_cli_guards():
    for mode in ("network", "local"):
        with pytest.raises(ValueError, match="simulator"):
            validate_args(parser().parse_args(["--mode", mode, "--live-model", DUPLEX_MODEL]))
    args = parser().parse_args(["--mode", "simulator", "--live-model", DUPLEX_MODEL])
    validate_args(args)
    assert (args.playback_reserve_ms, args.video_format, args.vad_silence_ms) == (250, "jpeg", 0)
    assert parser().parse_args([]).live_model == "gemini-3.8-live-extended-thinking"


async def test_wire_audio_camera_keepalive_and_reconnect():
    async with rig() as (provider, sock, outputs):
        assert sock.payload["store"] is False and sock.payload["input_mode"] == "silent"
        assert "NON_BLOCKING" not in json.dumps(sock.payload["tools"])
        provider.observations.publish_video(video_fixture())
        assert provider.offer_audio(b"\1\0" * 320)
        await until(lambda: sock.sent_as("input.video.append") and len(sock.sent_as("input.audio.append")) >= 2)
        assert base64.b64decode(sock.sent_as("input.audio.append")[1]["data"]) == bytes(3200)
        assert sock.sent_as("input.video.append")[0]["mime_type"] == "image/jpeg"
        sock.event("interaction.requires_reconnection")
        sock.event("step.unknown")
        sock.event("output.audio.append", data=base64.b64encode(b"\1\0" * 32).decode())
        await until(lambda: outputs.spoken)
        assert sock.reconnects == 1 and outputs.revoked == 0
    assert sock.closed == 1


async def test_concurrent_captions_do_not_flush_speech():
    events = []
    async with rig(on_observation=lambda kind, **kw: events.append((kind, kw))) as (provider, sock, outputs):
        sock.caption("model", "I like")
        sock.caption("user", "yeah")
        sock.event("output.transcript.delta", transcript_id="user", text="oops", transcription_type="interim")
        sock.stop("user")
        sock.event("output.transcript.delta", transcript_id="model", text=" coffee")
        sock.stop("model")
        sock.event("interaction.status_update", status="idle")
        await until(lambda: provider.decision_complete(provider._user_utterance) and provider._user_utterance)
        assert [e["text"] for kind, e in events if e.get("provisional") is False] == ["yeah", "I like coffee"]
        assert outputs.revoked == 0


async def test_duplicate_calls_never_repeat_actions():
    async with rig() as (provider, sock, outputs):
        for _ in range(2):
            sock.event("function_call", call_id="test", name="move_view", arguments={"horizontal": 5, "vertical": 0})
        sock.event("function_call", call_id="read", name="read_situation", arguments={})
        await until(lambda: any(r["call_id"] == "read" for r in sock.sent_as("function_result")))
        assert len(outputs.effects) == 1
        read = next(r for r in sock.sent_as("function_result") if r["call_id"] == "read")
        assert "capabilities" in read["result"]
        assert provider.interrupt().accepted
        await until(lambda: provider.rollover_requested)
        assert outputs.revoked


async def test_actual_host_delivers_updates_once_and_buffers_new_speech(tmp_path):
    async with live_host(tmp_path, transport=DuplexSocket, adapter=DuplexProvider, config=CONFIG) as r:
        host = r.host
        old = r.sockets[0]
        old.caption("user", "Check my book club.")
        old.stop("user")
        old.event("interaction.status_update", status="idle")
        await until(lambda: host.provider._decided_user)
        provider = host.provider
        assert provider.enqueue_context("No camera", provenance="sensor", response=False)
        assert provider.enqueue_context("Tuesday", provenance="task:1")
        assert provider.enqueue_context("withdrawn", provenance="task:2")
        provider.invalidate_context_prefix("task:2")
        gate = r.next_open["gate"] = asyncio.Event()
        replacement = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await until(lambda: len(r.sockets) == 2 or replacement.done())
            assert not replacement.done(), replacement.result()
            host.ingest_audio(b"\1\0" * 320)
        finally:
            gate.set()
        outcome = await replacement
        assert outcome["accepted"], outcome
        new = r.sockets[-1]
        seed = json.loads(new.payload["input"])
        assert [item["kind"] for item in seed["updates"]] == ["orientation", "response opportunity"]
        assert "book club" in str(seed["history"]) and "withdrawn" not in str(seed)
        assert host.provider.context_deliveries["task:1"] == "sent"
        await until(lambda: new.sent_as("input.audio.append"))
        assert base64.b64decode(new.sent_as("input.audio.append")[0]["data"]) == b"\1\0" * 320
        assert not host.provider._contexts


async def test_first_silent_update_before_any_transcript_and_no_duplicate_offer(tmp_path):
    async with live_host(tmp_path, transport=DuplexSocket, adapter=DuplexProvider, config=CONFIG) as r:
        host = r.host
        for i in range(3):
            before = host.provider
            assert before.enqueue_context(f"color {i}", provenance=f"color:{i}", response=False)
            before._last_update -= 3
            assert before.reconstruction_requested
            await until(lambda before=before: host.provider is not before and not host._history_hold, timeout=3)
            payload = r.sockets[-1].payload
            assert json.loads(payload["input"])["updates"] == [
                {"kind": "orientation", "content": f"color {i}", "provenance": f"color:{i}"}]
            assert "Wait for the person" in payload["system_instruction"]
            assert not host.provider._contexts
        assert all(sock.closed == 1 for sock in r.sockets[:-1])


async def test_expired_and_withdrawn_evidence_never_enters_next_seed():
    async with rig() as (provider, sock, outputs):
        now = provider.clock()
        assert provider.enqueue_context("expired", expires_at=now+1, provenance="task:old")
        provider.clock = lambda: now+2
        assert provider.enqueue_context("withdrawn", applicable=lambda: False, provenance="task:cancelled")
        assert provider.seal_replacement(lambda *args: False) == ()
        assert provider.context_deliveries == {"task:old": "expired", "task:cancelled": "discarded"}


async def test_server_drain_uses_same_interaction_and_completes_only_on_last_leg(monkeypatch):
    from loopy.providers import duplex
    legs = []

    async def attach(url, **options):
        leg = DuplexSocket()
        leg.event("interaction.connected")
        legs.append(leg)
        return leg

    monkeypatch.setattr(duplex, "connect", attach)
    connection = duplex.LiveSocket("fake")
    connection._id = "same"
    await connection._attach()
    await connection.reconnect()
    assert legs[0].closed == 1
    assert legs[0].sent == legs[1].sent == [{"event_type": "interaction.connect", "id": "same"}]
    await connection.close()
    await connection.close()
    assert legs[1].sent[-1] == {"event_type": "interaction.complete"}
    assert legs[1].closed == 1


async def test_conflicting_tool_id_fails_closed():
    async with rig() as (provider, sock, outputs):
        sock.event("function_call", call_id="one", name="read_situation", arguments={})
        sock.event("function_call", call_id="one", name="move_view", arguments={"horizontal": 5})
        await until(lambda: provider.fault)
        assert provider.fault == "conflicting_duplex_call"
        assert not outputs.effects

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.coordination.coordination import Coordination
from loopy.providers.gemini_contracts import GeminiConfig, ProviderFault
from loopy.providers.gpt_intent import local_request
from loopy.providers.gpt_live import GPTConfig, GPTLiveProvider
from loopy.providers.gpt_media import (
    CameraTrack,
    LivePeer,
    MicrophoneTrack,
    playback_pcm,
)
from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args
from loopy.runtime.runtime import State, Supervisor
from loopy.runtime.tools import runtime_tools
from tests.test_gemini_runtime import Outputs, until, video_fixture
from tests.test_live_history_integration import live_host
from tests.test_loopy_host import frame


class FakePeer:
    def __init__(self):
        self.events, self.pcm = asyncio.Queue(), asyncio.Queue()
        self.sent = []
        self.closed = False
        self.serial = 0

    async def start(self, session, pull, snapshot, on_frame):
        self.session, self.pull = session, pull
        return session

    async def recv(self):
        return await self.events.get()

    def send_event(self, value):
        self.sent.append(value)

    def emit(self, kind, **fields):
        self.serial += 1
        self.events.put_nowait(dict(event_id=str(self.serial), type="session."+kind, **fields))

    def user(self, text, start=0, end=400):
        self.emit("input_transcript.delta", delta=text, start_ms=start, end_ms=end)

    def delegate(self, ident, offset):
        self.emit("delegation.created", delegation=dict(id=ident, target="responses", response_id="r-"+ident),
                  offset_ms=offset)

    def function(self, name, offset, *, ident=None, call_id=None, **args):
        ident = ident or str(self.serial + 1)
        self.delegate(ident, offset)
        item = dict(type="function_call", name=name, arguments=json.dumps(args), call_id=call_id or "c-"+ident)
        self.events.put_nowait(dict(type="response.event", delegation_id=ident,
                                    event=dict(type="response.output_item.done", item=item)))

    @property
    def results(self):
        return [json.loads(e["item"]["output"]) for e in self.sent if e["type"] == "response.item.create"]

    async def audio(self):
        while True:
            yield await self.pcm.get()

    async def close(self):
        self.closed = True


@asynccontextmanager
async def rig(*, recorded_moves=False, **options):
    peer = FakePeer()

    async def connect():
        return peer

    runtime = Supervisor(lambda: provider)
    outputs = Outputs(runtime)
    provider = GPTLiveProvider(runtime, outputs, ObservationHub(), connect,
                               config=GPTConfig(gemma_body=True, conversational_body=True,
                                                recorded_moves=recorded_moves), **options)
    try:
        runtime.wake()
        await runtime.wait_for(lambda s: s.state == State.ENGAGED)
        yield provider, peer, outputs
    finally:
        await runtime.aclose()


@pytest.mark.parametrize("args", [
    [], ["--mode", "local"], ["--mode", "simulator", "--host", "10.0.0.5"],
    ["--mode", "simulator", "--live-history-mode", "shadow"],
    ["--mode", "simulator", "--coordination", "off"], ["--mode", "simulator", "--er", "on"],
])
def test_provider_boundary(args):
    with pytest.raises(ValueError):
        validate_args(parser().parse_args(["--live-model", GPT_LIVE_MODEL, *args]))
    with pytest.raises(ValueError):
        GeminiConfig(model=GPT_LIVE_MODEL)


def test_gpt_play_uses_separate_voice_and_er_credentials():
    from loopy.runtime.app import provider_credentials
    args = parser().parse_args(["--live-model", GPT_LIVE_MODEL, "--host", "reachy.local",
                                "--er", "on", "--er-paid-tier", "--behavior", "off"])
    validate_args(args)
    keys = {"GOOGLE_API_KEY": "vision", "OPENAI_API_KEY": "speech"}
    assert provider_credentials(args, keys.get) == ("speech", "vision")
    del keys["GOOGLE_API_KEY"]
    with pytest.raises(RuntimeError, match="Robotics ER"):
        provider_credentials(args, keys.get)
    args.er = "off"
    assert provider_credentials(args, keys.get) == ("speech", None)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        provider_credentials(args, {}.get)


def test_gpt_mac_sleep_prompt():
    from loopy.operator.partner import SCRIPT
    assert local_request(SCRIPT[4]) == ("runtime_sleep", {})


@pytest.mark.parametrize("failure", ["timeout", "invalid_answer", "denied"])
async def test_session_exchange_does_not_report_credentials_or_sdp(monkeypatch, failure):
    async def response(client, url, *, headers, json):
        if failure == "timeout":
            raise httpx.ReadTimeout("private-offer")
        if failure == "invalid_answer":
            return httpx.Response(200, json={"transport": {"sdp": None}})
        return httpx.Response(401, text="private-key")

    monkeypatch.setattr(httpx.AsyncClient, "post", response)
    peer = LivePeer("private-key")
    try:
        with pytest.raises(ProviderFault) as error:
            await peer.exchange({}, "private-offer")
        assert str(error.value) == {
            "timeout": "gpt_session_http_ReadTimeout",
            "invalid_answer": "gpt_invalid_session_answer",
            "denied": "gpt_session_http_401",
        }[failure]
    finally:
        await peer.close()


def test_marin_level_matches_speaker_without_changing_timing_or_clipping():
    samples = np.arange(-32768, 32768, dtype=np.int16)
    output = np.frombuffer(playback_pcm(samples), '<i2')
    assert len(output) == len(samples) and output[32768] == 0
    assert np.all(np.diff(output) >= 0)
    assert max(abs(int(output.min())), int(output.max())) <= 29500
    assert output[32768+4096] == pytest.approx(4096 * 10**.4, abs=1)
    assert output[32768-4096] == -output[32768+4096]
    assert playback_pcm(samples) == playback_pcm(samples[:305]) + playback_pcm(samples[305:])


async def test_tracks_use_one_input_and_fresh_observations():
    mic = MicrophoneTrack(lambda n: b"\x01\x00" * 100)
    first, second = await mic.recv(), await mic.recv()
    assert second.pts - first.pts == first.samples == 320
    mic.deadline -= .2
    third = await mic.recv()
    assert third.pts - second.pts == 320 and mic.resets == 1
    assert first.to_ndarray().flatten().tolist() == [1]*100 + [0]*220
    hub = ObservationHub()
    frame = hub.publish_video(video_fixture())
    sent = []
    camera = CameraTrack(hub.video_snapshot, sent.append)
    assert (await camera.recv()).width == 8 and sent == [frame]
    hub.withdraw_camera()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(camera.recv(), .05)
    camera.stop()
    mic.stop()


async def test_paced_track_drains_startup_quiet_without_skipping_speech_or_sequence_markers():
    async with rig() as (provider, peer, outputs):
        quiet, words = (b"\x0f\x00" * 320, b"\xff\x20" * 320)
        packets = [quiet] * 30 + [words] * 5 + [quiet] * 20
        for index, pcm in enumerate(packets):
            assert provider.offer_audio(provider.observations.publish_audio(pcm, sequence=index + 1 + int(index >= 15)))
        heard = []
        while provider._input_bytes:
            heard.append(peer.pull(640))
        assert 0 < provider._quiet_compacted == len(packets) - len(heard)
        assert heard.count(words) == 5 and set(heard) == {quiet, words}
        start = heard.index(words)
        assert heard[start - 3:start + 8] == [quiet] * 3 + [words] * 5 + [quiet] * 3
        assert provider.metrics["mic_sequence_gaps"] == 1
        assert provider.last_audio_sequence_sent == 56


@pytest.mark.parametrize("words", ["Okay, go to sleep.", "No, go to sleep, like bye."])
async def test_sleep_requires_function_even_with_an_exact_caption(words):
    calls = []
    def dispatch(name, args, ident):
        calls.append((name, args, ident))
        return {"accepted": True, "reason": "sleep_requested"}

    async with rig(extra_tools=runtime_tools(False), on_tool=dispatch) as (provider, peer, outputs):
        assert peer.session["delegation"]["type"] == "responses"
        backend = peer.session["delegation"]["responses"]
        assert backend["model"] == "gpt-6.2-astra"
        assert backend["service_tier"] == "ultrafast" and backend["reasoning"]["effort"] == "medium"
        assert "runtime_sleep" in provider.functions.validators
        assert "background_task" not in provider.functions.validators
        assert "background_task" not in peer.session["instructions"]
        assert "runtime_sleep" in peer.session["instructions"]
        peer.user(words)
        await until(lambda: provider._decided_user)
        assert not calls
        peer.function("runtime_sleep", 400, ident="one")
        peer.function("runtime_sleep", 400, ident="one")
        peer.function("runtime_sleep", 400, ident="two")
        await until(lambda: len(peer.results) == 2)
        assert calls == [("runtime_sleep", {}, "c-one")]
        assert [r["accepted"] for r in peer.results] == [True, False]
        assert peer.sent[-1]["type"] == "response.create"
        assert not outputs.effects


async def test_native_sleep_closes_the_play_session_and_allows_a_new_wake(tmp_path):
    from functools import partial

    adapter = partial(GPTLiveProvider, extra_tools=runtime_tools(False))
    async with live_host(tmp_path, transport=FakePeer, adapter=adapter, config=GPTConfig()) as session:
        host, peer = session.host, session.sockets[0]
        peer.user("Okay, time for a nap.")
        peer.function("runtime_sleep", 400)
        await until(lambda: host.runtime.snapshot.state == State.ASLEEP and host.runtime.snapshot.resources_closed)
        assert peer.closed and peer.results[0]["result"] == "sleep_requested"
        await host._wake_hit(None)
        await until(lambda: host.runtime.snapshot.state == State.ENGAGED)
        assert len(session.sockets) == 2 and not session.sockets[1].closed


async def test_new_clause_withdraws_pending_sleep():
    calls = []
    async with rig(extra_tools=runtime_tools(False), on_tool=lambda *args: calls.append(args)) as (_, peer, _):
        peer.user("Go to sleep.")
        peer.function("runtime_sleep", 400)
        peer.user("Actually, stay up.", 500, 1400)
        await until(lambda: peer.results)
        assert not calls and peer.results[0]["status"] == "superseded"


async def test_no_caption_can_execute_a_command_or_authorize_an_unrelated_call():
    async with rig() as (provider, peer, outputs):
        peer.user("Nod twice.", 100, 300)
        peer.delegate("late", 300)
        await until(lambda: provider._decided_user)
        peer.user("No, never mind.", 600, 850)
        peer.function("move", 300, ident="late", movement="nod")
        peer.function("move", 850, movement="nod", cycles=42)
        peer.function("dance", 850, routine="level_up")
        await until(lambda: len(peer.results) == 3)
        assert [r["status"] for r in peer.results] == ["superseded", "invalid_or_unavailable", "invalid_or_unavailable"]
        assert not outputs.effects


async def test_only_completed_current_function_can_move():
    async with rig() as (provider, peer, outputs):
        peer.function("move", 400, ident="cancelled", movement="shake")
        peer.events.put_nowait(dict(type="response.event", delegation_id="cancelled",
                                    event=dict(type="response.cancelled")))
        peer.user("Could you do that thing again?")
        peer.function("move", 400, movement="nod", cycles=2, speed="fast")
        await until(lambda: outputs.effects)
        assert len(outputs.effects) == 1 and len(peer.results) == 1
        provider.interrupt()
        peer.pcm.put_nowait(b"\xff\x01"*480)
        await until(lambda: peer.closed)
        assert not outputs.spoken


async def test_spoken_research_revision_and_cancel_keep_one_task_identity():
    calls = []

    def dispatch(name, args, ident):
        calls.append((name, args, ident))
        return {"accepted": True, "reason": "pending_consideration"}

    async with rig(on_tool=dispatch, extra_tools=runtime_tools(True),
                   task_status=lambda _: {"revision": 3}) as (provider, peer, outputs):
        peer.user("Look up the Orion Nebula.", 0, 500)
        peer.function("background_task", 500, prompt="the Orion Nebula")
        await until(lambda: len(calls) == 1)
        task = calls[0][1]["task_id"]
        assert calls[0][1]["prompt"] == "the Orion Nebula"
        peer.user("Actually, research M31.", 800, 1200)
        peer.function("revise_task", 1200, prompt="M31")
        await until(lambda: len(calls) == 2)
        assert calls[1][1] == {"prompt": "M31", "task_id": task, "expected_revision": 3}
        peer.user("Never mind.", 1500, 1800)
        peer.function("cancel_task", 1800)
        await until(lambda: len(calls) == 3)
        assert calls[2][1] == {"task_id": task}
        assert [call[0] for call in calls] == ["background_task", "revise_task", "cancel_task"]
        assert len({call[2] for call in calls}) == 3
        assert provider.last_task is None and not outputs.effects


async def test_disconnect_revokes_motion_and_pending_playback():
    async with rig() as (provider, peer, outputs):
        peer.user("Nod twice.", 100, 300)
        peer.function("move", 300, movement="nod", cycles=2)
        await until(lambda: outputs.effects)
        outputs.gate.clear()
        peer.pcm.put_nowait(b"\xff\x01" * 480)
        await until(outputs.started.is_set)
        peer.emit("closed")
        await until(lambda: peer.closed)
        outputs.gate.set()
        assert not provider.supervisor.permits(outputs.effects[0])
        assert not outputs.spoken
        assert not provider.queued_audio_seconds


@pytest.mark.parametrize("text", ["Sam, nod twice", "Don't nod", 'She said “nod twice”',
                                  "Remember this", "Look up that", "If I ask you to wave", "Nod 17"])
def test_ambiguous_requests_abstain(text):
    assert local_request(text) is None


async def test_chord_book_club_offer_and_withdrawal(tmp_path):
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as rig:
        host, peer = rig.host, rig.sockets[0]
        coord = Coordination(host, launch=False)
        host.activities.start("club", "Find the book club time")
        host.activities.attach("club", task="time")
        request = dict(command="cognition_result", task_id="time", activity_id="club",
                       id="answer", revision=1, text="The book club meets Tuesday at seven PM.")
        assert coord._command(request)["accepted"]
        await until(lambda: any(e["type"] == "session.commentary.append" for e in peer.sent))
        event = next(e for e in peer.sent if "Tuesday" in e["content"])
        peer.emit("commentary.appended", client_event_id=event["event_id"])
        await until(lambda: "acknowledged" in host.provider.context_deliveries.values())
        host.activities.operation(dict(activity_id="club", expected_revision=host.activities.items["club"].revision,
                                       operation_id="withdraw", operation="CANCEL"))
        assert not coord._command(dict(request, id="late"))["accepted"]
        assert not rig.host.provider.metrics["audio_received_bytes"]


async def test_long_chord_result_keeps_sources_and_one_spoken_opportunity(tmp_path):
    from loopy.providers.gpt_context import APPEND_BYTES

    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as session:
        host, peer = session.host, session.sockets[0]
        coord = Coordination(host, launch=False)
        host.activities.start("club", "Find the meeting time")
        host.activities.attach("club", task="time")
        answer = ('The café hosts a 🌱 meeting. ' * 52) + 'Tuesday at seven PM.'
        cite = "https://example.org/books"
        request = dict(command="cognition_result", task_id="time", activity_id="club", citations=[{"url": cite}],
                       id="answer", revision=1, text=answer)
        assert coord._command(request)["accepted"]
        await until(lambda: any("Tuesday" in event["content"] for event in peer.sent))
        sent = [e for e in peer.sent if any(k in e["content"] for k in ('"evidence_source"', '"part"'))]
        assert all(len(e["content"].encode()) <= APPEND_BYTES for e in sent)
        assert all(e["type"] == "session.thinking.append" for e in sent[:-1])
        assert sent[-1]["type"] == "session.commentary.append"
        assert json.loads(sent[0]["content"])["evidence_source"] == cite
        pieces = [json.loads(e["content"]) for e in sent[1:]]
        assert len(pieces) > 1 and "".join(p["text"] for p in pieces) == answer
        assert all(p["more"] for p in pieces[:-1]) and not pieces[-1]["more"]


@pytest.mark.parametrize("operation", ["revise", "cancel"])
async def test_chord_invalidates_task_revision_before_releasing_congested_channel(tmp_path, operation):
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as session:
        host, peer = session.host, session.sockets[0]
        coord = Coordination(host, launch=False)
        host.activities.start("club", "Find the meeting time")
        host.activities.attach("club", task="time")
        peer.congested = True
        request = dict(command="cognition_result", task_id="time", activity_id="club",
                       id="first", revision=1, text="Obsolete time " * 80,
                       citations=[{"url": "https://example.org/Obsolete"}])
        assert coord._command(request)["accepted"]
        assert coord._command(dict(command="cognition_invalidate", id="change", task_id="time",
                                   revision=1, operation=operation))["accepted"]
        assert not coord._command(dict(request, id="stale"))["accepted"]
        peer.congested = False
        if operation == "revise":
            assert coord._command(dict(request, id="new", revision=2, text="New time", citations=[]))["accepted"]
            await until(lambda: any("New time" in event["content"] for event in peer.sent))
        else:
            assert host.activities.items["club"].status == "cancelled"
            assert host.activities.items["club"].outcome is None
        assert all("Obsolete" not in event["content"] for event in peer.sent)
        manifest = await host._prepare_history()
        assert manifest.ready
        assert "Obsolete" not in json.dumps(manifest.blocks)
        if operation == "revise":
            assert "New time" in json.dumps(manifest.blocks)


async def test_chord_memory_recall_projects_complete_matches_without_private_metadata(tmp_path):
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as session:
        host, peer = session.host, session.sockets[0]
        coord = Coordination(host, launch=False)
        host.activities.start("m", "Recall the book club time")
        host.activities.attach("m", task="lookup")
        pending = dict(command="memory_recall", activity_id="m")
        matches = [{"id": "a", "text": "We meet Tuesday.", "evidenceIds": ["local-id"] * 50},
                   {"id": "b", "text": "Long record " * 90}]
        coord._memory_reply("lookup", pending, dict(accepted=True, status="completed_with_matches",
                                                    matches=matches))
        await until(lambda: any("Tuesday" in event["content"] for event in peer.sent))
        content = next(e["content"] for e in peer.sent if "Tuesday" in e["content"])
        assert len(content.encode()) <= 500
        assert json.loads(content)["truncated"]
        assert "local-id" not in content and "Long record" not in content


async def test_clean_history_replacements(tmp_path):
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as rig:
        for number in range(3):
            peer = rig.sockets[-1]
            peer.user(f"My new color is blue {number}.")
            peer.emit("output_transcript.delta", delta="Blue it is.", start_ms=300, end_ms=500)
            await until(lambda: rig.host.provider._utterance_number == 1, timeout=3)
            receipt = await rig.host.request_history_handoff(force=True)
            assert receipt["accepted"], receipt
            assert peer.closed
            assert f"blue {number}" in json.dumps(rig.sockets[-1].session["input"])


async def test_camera_history_reconnects_with_verified_text_and_local_frame_provenance(tmp_path):
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as session:
        host = session.host
        peer = session.sockets[0]
        peer.user("The marker is blue.")
        await until(lambda: "user" in host.provider.captions)
        for level in range(6):
            jpeg = cv2.imencode(".jpg", np.full((8, 8, 3), level * 40, np.uint8))[1]
            host.provider._frame(host.hub.publish_video(jpeg.tobytes()))
        peer.emit("output_transcript.delta", delta="Blue.", start_ms=500, end_ms=700)
        await until(lambda: host.provider.replacement_ready, timeout=2)
        result = await host.request_history_handoff(force=True)
        assert result["accepted"], result
        history = json.dumps(session.sockets[-1].session["input"])
        assert "The marker is blue." in history
        assert "remembered_view" not in history
        assert len([e for e in host.continuity.events if e["kind"] == "media"]) == 6
        assert not host.history_manifest.blocks[0]["selected_image_hashes"]


async def test_handoff_keeps_speech_fifo_and_filters_a_withdrawn_offer(tmp_path):
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as session:
        host, old = session.host, session.host.provider
        session.sockets[0].user("Remember the marker.")
        await until(lambda: old._user_number == 1 and old.replacement_ready, timeout=2)
        gate = session.next_open["gate"] = asyncio.Event()
        handoff = asyncio.create_task(host.request_history_handoff(force=True))
        try:
            await until(lambda: len(session.sockets) == 2 and host._history_hold)
            host.ingest_audio(frame(500), sequence=1)
            host.ingest_audio(frame(900), sequence=2)
            valid = True
            assert old.enqueue_context("Withdrawn", provenance="task", applicable=lambda: valid)
            valid = False
            gate.set()
            assert (await handoff)["accepted"]
            new = session.sockets[-1]
            await until(lambda: host.provider._input_bytes == len(frame(500)) * 2)
            assert not old._pull(1280)
            scope = host.runtime.snapshot.scope
            assert not old.interrupt().accepted
            assert host.runtime.snapshot.scope == scope
            assert new.pull(1280) == frame(500) + frame(900)
            await until(lambda: host.provider.context_deliveries.get("task") == "discarded")
            assert all("Withdrawn" not in e["content"] for e in new.sent)
        finally:
            gate.set()
            await asyncio.gather(handoff, return_exceptions=True)


async def test_new_frame_during_history_preparation_defers_handoff(tmp_path, monkeypatch):
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as session:
        host, peer = session.host, session.sockets[0]
        prepare = host.continuity.prepare_async
        caller = asyncio.current_task()

        async def camera_race(**options):
            manifest = await prepare(**options)
            if asyncio.current_task() is caller:
                host.provider._frame(host.hub.publish_video(video_fixture()))
            return manifest

        with monkeypatch.context() as patch:
            patch.setattr(host.continuity, "prepare_async", camera_race)
            result = await host.request_history_handoff(force=True)
        assert result == {"accepted": False, "reason": "source_changed"}
        assert host.provider.ready and not peer.closed
        assert (await host.request_history_handoff(force=True))["accepted"]
        assert peer.closed


async def test_gap_blocks_handoff_without_revoking_the_current_peer(tmp_path):
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as session:
        host = session.host
        host.continuity._gaps.append(1)
        result = await host.request_history_handoff(force=True)
        assert result == {"accepted": False, "reason": "source_gap"}
        assert host.provider.ready and not session.sockets[0].closed


async def test_expire_while_channel_blocked_and_invalidate_retained_context():
    async with rig() as (provider, peer, outputs):
        peer.congested = True
        assert provider.enqueue_context("Withdraw me", provenance="activity:1", expires_at=provider.clock()+.04)
        await until(lambda: provider.context_deliveries.get("activity:1") == "expired")
        peer.congested = False
        assert provider.enqueue_context("The corrected color is blue.", provenance="memory_receipt:1", response=False)
        await until(lambda: provider.context_deliveries.get("memory_receipt:1") == "sent")
        assert all("Withdraw me" not in e["content"] for e in peer.sent)
        provider.invalidate_context_prefix("memory_receipt:")
        peer.pcm.put_nowait(b"\xff\x01" * 480)
        await until(lambda: peer.closed)
        assert not outputs.spoken


@pytest.mark.parametrize("failure", ["gpt_session_settings_mismatch", "gpt_history_invalidated"])
async def test_peer_closes_on_negotiation_failure(failure):
    peer = FakePeer()

    async def connect():
        return peer

    async def mismatch(session, *args):
        if failure == "gpt_history_invalidated":
            provider.request_context_refresh()
            return session
        return {**session, "delegation": {"type": "client"}}

    peer.start = mismatch
    runtime = Supervisor(lambda: provider)
    provider = GPTLiveProvider(runtime, Outputs(runtime), ObservationHub(), connect, config=GPTConfig())
    try:
        runtime.wake()
        # The peer can finish before the supervisor publishes shutdown.
        await until(lambda: peer.closed and runtime.snapshot.resources_closed)
        assert not provider.ready
        assert failure in runtime.snapshot.primary_fault
    finally:
        await runtime.aclose()


def test_fixed_webcam_tracks_one_bearing_until_loss():
    from loopy.perception.attention import Attention
    from tests.test_attention import candidate, observe

    attention = Attention(fixed_camera=True, responsive=True)
    observe(attention, 1, 1, [candidate(yaw=12)])
    first = observe(attention, 2, 1.2, [candidate(yaw=12)])
    assert first
    # A fixed camera reports the same image error as the head turns. The
    # detector's base-relative target can move despite the stationary face.
    next_face = observe(attention, 3, 1.4, [candidate(yaw=26)])
    assert next_face.yaw == first.yaw
    assert observe(attention, 4, 2.2, []) is None
    observe(attention, 5, 2.4, [candidate(yaw=-16)])
    reacquired = observe(attention, 6, 2.6, [candidate(yaw=-16)])
    assert reacquired.yaw < 0


async def test_direction_correction_revokes_old_effect_and_fences_late_output():
    async with rig() as (provider, peer, outputs):
        peer.user("Turn right", 0, 300)
        peer.function("move", 300, movement="look_right")
        await until(lambda: outputs.effects, timeout=3)
        old = outputs.effects[-1]
        peer.user("Actually, left.", 450, 750)
        peer.function("move", 750, movement="look_left", correction=True)
        await until(lambda: len(outputs.effects) == 2, timeout=3)
        assert not provider.supervisor.permits(old)
        peer.emit("output_transcript.delta", delta="Right", start_ms=320, end_ms=420)
        peer.pcm.put_nowait(b"\xff\x01" * 480)
        await asyncio.sleep(.05)
        assert not outputs.spoken
        peer.emit("output_transcript.delta", delta="Left", start_ms=850, end_ms=950)
        await until(lambda: "model" in provider.captions)
        peer.pcm.put_nowait(b"\xff\x01" * 480)
        await until(lambda: outputs.spoken)


@pytest.mark.parametrize("together", [True, False])
async def test_correction_fences_replayed_intervals_and_updates_what_again_repeats(together):
    async with rig() as (provider, peer, outputs):
        instructions = []
        original = outputs.body_tool

        def record(effect, args, **options):
            instructions.append(args["movement"])
            return original(effect, args, **options)

        outputs.body_tool = record
        peer.user("Turn right.", 10, 320)
        if not together:
            peer.function("move", 320, movement="look_right")
            await until(lambda: outputs.effects)
        peer.user(" Actually, left.", 340, 620)
        peer.function("move", 620, movement="look_left", correction=True)
        expected = [] if together else ["look_right"]
        await until(lambda: len(instructions) == len(expected) + 1, timeout=2)
        peer.user("Turn right.", 10, 320)  # New event ID for an already settled span.
        await asyncio.sleep(.7)
        assert instructions == expected + ["look_left"]
        assert provider.supervisor.permits(outputs.effects[-1])
        peer.user("Do that again.", 1000, 1250)
        peer.function("move", 1250, movement="look_left")
        await until(lambda: len(instructions) == len(expected) + 2)
        assert instructions[-1] == "look_left"


@pytest.mark.parametrize("interrupt", [False, True])
async def test_paired_speech_waits_only_for_caption_and_remains_revocable(interrupt):
    async with rig() as (provider, peer, outputs):
        calls = []
        original = outputs.body_tool

        def record(effect, args, **options):
            calls.append(options.get("playback_turn"))
            return original(effect, args, **options)

        outputs.body_tool = record
        peer.user("Nod twice while saying yes.", 0, 500)
        peer.function("move", 500, movement="nod", paired=True, cycles=2)
        await until(lambda: "user" in provider.captions)
        turn = provider.captions['user'].reserved_turn
        assert turn
        data = b"\xff\x01" * 480
        peer.pcm.put_nowait(data)
        await until(lambda: provider._admission is not None)
        assert not outputs.spoken and not outputs.effects
        if interrupt:
            provider.interrupt()
            await until(lambda: peer.closed)
            assert not outputs.spoken and not outputs.effects
        else:
            await until(lambda: outputs.spoken, timeout=2)
            assert len(outputs.effects) == 1 and [d for _, d in outputs.spoken] == [data]
            assert provider.metrics["paired_speech_wait_s"] > 0
            assert calls == [turn]


async def test_delayed_previous_reply_boundary_cannot_take_the_new_nod():
    from loopy.contracts.playback_words import MarkedPlayback

    marked = MarkedPlayback(phrases=True)
    async with rig(mark=marked.mark, playback_words=marked.words) as (provider, peer, outputs):
        # The last word of the previous reply was still settling when the
        # Mac's next prompt began. Replay that ordering without a timer race.
        provider._delta("model", dict(delta="Again?", start_ms=7600, end_ms=7800))
        previous = provider.captions["model"]
        provider._delta("user", dict(delta="Nod twice", start_ms=9000, end_ms=9200))
        provider._delta("user", dict(delta=" while saying yes.", start_ms=9400, end_ms=10600))
        peer.function("move", 10600, movement="nod", paired=True, cycles=2)
        await until(lambda: provider.captions["user"].reserved_turn)
        provider._settle("model", previous)
        provider._delta("model", dict(delta="Yes.", start_ms=10400, end_ms=10800))
        current = provider.captions["model"].ident
        assert provider.captions["user"].reserved_turn == current
        assert marked.turns[current].expressed and not marked.turns[previous.ident].expressed
        provider._settle("user", provider.captions["user"])
        provider._run_functions(provider.clock())
        assert len(outputs.effects) == 1


async def test_nod_reservation_stays_with_the_reply_that_started_before_settlement():
    from loopy.contracts.playback_words import MarkedPlayback

    marked = MarkedPlayback(phrases=True)
    async with rig(mark=marked.mark, playback_words=marked.words) as (provider, peer, outputs):
        peer.user("Nod twice while saying yes", 0, 500)
        peer.function("move", 500, movement="nod", paired=True, cycles=2)
        peer.emit("output_transcript.delta", delta="Yes.", start_ms=510, end_ms=700)
        await until(lambda: "model" in provider.captions)
        first = provider.captions["model"].ident
        await until(lambda: outputs.effects, timeout=2)
        assert marked.turns[first].expressed
        await until(lambda: "model" not in provider.captions)
        peer.emit("output_transcript.delta", delta="Another reply.", start_ms=1900, end_ms=2200)
        await until(lambda: "model" in provider.captions)
        assert not marked.turns[provider.captions["model"].ident].expressed


def test_momentary_noise_label_is_never_a_license_for_ambiguous_or_persistent_actions():
    from loopy.providers.gpt_live import _incidental_voice

    a = SimpleNamespace(speaker='A', start=0., end=.96)
    b = SimpleNamespace(speaker='B', start=1.38, end=1.61)
    speakers = SimpleNamespace(spans=(a, b), identities=[])
    wave = ("direct_body", {"purpose": "request", "instruction": "Wave goodbye."})
    assert _incidental_voice(speakers, wave)
    for request in (("runtime_sleep", {}), ("remember", {}), ("background_task", {}),
                    ("direct_body", {"purpose": "request", "hold_across_interruptions": True}), None):
        assert not _incidental_voice(speakers, request)
    speakers.identities = [object()]
    assert not _incidental_voice(speakers, wave)
    speakers.identities = []
    b.start, b.end = .89, 1.
    assert not _incidental_voice(speakers, wave)
    b.start, b.end = 1., 1.8
    assert not _incidental_voice(speakers, wave)


@pytest.mark.parametrize("outcome", ["recover", "withdraw", "timeout"])
async def test_pending_research_waits_for_chord_and_discards_stale_requests(outcome):
    ready = False
    calls = []

    def dispatch(name, args, ident):
        calls.append((name, args, ident))
        return {"accepted": True}

    async with rig(on_tool=dispatch, extra_tools=runtime_tools(True, True),
                   coordination_ready=lambda: ready) as (provider, peer, _):
        peer.user("Please look up Neptune.")
        peer.function("background_task", 400, prompt="Neptune")
        await until(lambda: provider._awaiting_coordination is not None)
        assert not calls
        if outcome == "withdraw":
            peer.user("Never mind.", 1000, 1500)
            await until(lambda: provider._awaiting_coordination is None)
        elif outcome == "timeout":
            provider._resume_request(provider.clock() + 5)
            assert peer.results[-1]["status"] == "coordinator_unavailable"
        ready = True
        await until(lambda: provider._awaiting_coordination is None)
        provider._resume_request(provider.clock())
        if outcome == "recover":
            assert len(calls) == 1 and calls[0][0] == "background_task"
        else:
            assert not calls


async def test_hold_release_demeanor_and_combined_gaze_use_the_local_body_path():
    from loopy.perception.attention import Face

    settled = []
    calls = []

    def observe(kind, **fields):
        if kind == "user_text" and not fields["provisional"]:
            settled.append(fields)

    async with rig(on_observation=observe) as (provider, peer, outputs):
        original = outputs.body_tool

        def record(effect, args, **options):
            calls.append((effect.value, args))
            return original(effect, args, **options)

        outputs.body_tool = record
        provider.face = lambda: Face(12, -4, provider.clock())
        for index, text in enumerate(("Keep still while you explain.", "Be more mischievous.",
                                      "You can move again.", "Look at me and tilt your head.")):
            peer.user(text, index * 1000, index * 1000 + 500)
            name, args = [("body_action", dict(action="stop")), ("set_body_state", dict(affect="curious")),
                          ("body_action", dict(action="release")), ("body_action", dict(action="face_tilt"))][index]
            peer.function(name, index * 1000 + 500, **args)
            await until(lambda count=index + 1: len(settled) == count, timeout=2)
        assert [name for name, _ in calls] == ["direct_body", "set_body_state", "direct_body", "direct_body"]
        assert calls[0][1]["hold_across_interruptions"]
        assert calls[1][1] == {"affect": "curious"}
        assert calls[2][1]["purpose"] == "release"
        assert "yaw 12, pitch -4 degrees and tilt" in calls[3][1]["instruction"]
        assert all(settled[i]["body_claimed"] for i in (0, 2, 3))
        provider.face = lambda: Face(12, -4, provider.clock() - 1)
        peer.user("Look at me and tilt.", 5000, 5600)
        peer.function("body_action", 5600, action="face_tilt")
        await until(lambda: len(settled) == 5, timeout=2)
        assert len(calls) == 4


async def test_unfinished_clause_survives_live_transcript_jitter():
    async with rig() as (_, peer, outputs):
        peer.user("Loopy, nod twice", 1000, 1400)
        await asyncio.sleep(.72)
        assert not outputs.effects
        peer.user(", actually don't.", 1600, 1800)
        await asyncio.sleep(.7)
        assert not outputs.effects


def test_explicit_subject_is_bound_locally():
    assert local_request("Remember this: my book club meets on Tuesday.") == (
        "remember", {"content": "my book club meets on Tuesday"})
    assert local_request("Look this up.") is None
    assert local_request(" Loopy , please , go to sleep . ") == ("runtime_sleep", {})
    assert local_request("What did I call my imaginary boat ? ") == (
        "recall_memory", {"query": "my imaginary boat"})
    assert local_request("Nod 2 times while saying yes") == (
        "direct_body", {"instruction": "Nod twice.", "purpose": "request", "movement": "nod",
                        "cycles": 2, "size": "normal", "speed": "normal", "endpoint": "return"})


@pytest.mark.parametrize('words, expected', [
    ('Loopy, nod your head up and down twice, quickly.', ('nod', 2, 'fast', 'normal', 'return')),
    ('Give me three slow small nods.', ('nod', 3, 'slow', 'small', 'return')),
    ('Tilt your head to your right and stay there.', ('tilt_right', 1, 'normal', 'normal', 'hold')),
    ('Turn to your left.', ('look_left', 1, 'normal', 'normal', 'hold')),
    ('Turn right and come back.', ('look_right', 1, 'normal', 'normal', 'return')),
    ('Turn left twice.', ('look_left', 2, 'normal', 'normal', 'return')),
    ("No, turn to your left  ,it's like all the way", ('look_left', 1, 'normal', 'maximum', 'hold')),
])
def test_gpt_deliberate_requests_use_play_movement_contract(words, expected):
    from loopy.contracts.embodiment import valid_body_args

    name, args = local_request(words)
    assert valid_body_args(name, args)
    assert tuple(args[k] for k in ('movement', 'cycles', 'speed', 'size', 'endpoint')) == expected


async def test_followup_edits_only_the_last_accepted_motion():
    async with rig() as (provider, peer, outputs):
        calls = []
        original = outputs.body_tool

        def record(effect, args, **options):
            calls.append(args)
            return original(effect, args, **options)

        outputs.body_tool = record
        for i, words in enumerate(("Nod twice.", "Again, but slower.", "Now three times, bigger and faster.")):
            peer.user(words, i * 1000, i * 1000 + 400)
            peer.function("move", i * 1000 + 400, movement="nod", cycles=[2, 2, 3][i],
                          speed=["normal", "slow", "fast"][i], size=["normal", "normal", "large"][i])
            await until(lambda i=i: len(calls) > i)
        assert [(c['movement'], c['cycles'], c['size'], c['speed']) for c in calls] == [
            ('nod', 2, 'normal', 'normal'), ('nod', 2, 'normal', 'slow'), ('nod', 3, 'large', 'fast')]
        peer.user("Again.", 4100, 4610)
        await until(lambda: provider.settled_end["user"] == 4610)
        assert len(calls) == 3


def test_opposite_preserves_count_pace_and_endpoint():
    from loopy.contracts.spoken_motion import revise_movement
    _, command = local_request('Look left twice slowly and hold it there.')
    revised = revise_movement('Now the other way.', command)
    assert revised['movement'] == 'look_right' and command['movement'] == 'look_left'
    assert (revised['speed'], revised['cycles'], revised['endpoint']) == ('slow', 2, 'hold')


def test_continue_a_turn_preserves_its_direction_and_accepts_an_explicit_hold():
    from loopy.contracts.spoken_motion import revise_movement
    from loopy.providers.gpt_intent import directional_turn

    _, command = local_request('Turn to your left.')
    more = revise_movement('Okay, can you turn a little bit more?', command)
    assert more['movement'] == 'look_left' and more['size'] == 'small'
    assert directional_turn(more['instruction'])
    full = revise_movement('All the way and stay there.', more)
    assert full['size'] == 'maximum' and full['hold_across_interruptions']
    assert revise_movement('Twice.', command)['endpoint'] == 'return'
    assert revise_movement('No more.', command) is None
    assert revise_movement('No further.', command) is None
    assert revise_movement('More about that topic.', command) is None


async def test_silent_motion_receipts_and_notebook_use_actual_acknowledgements():
    from loopy.contracts.situation import freeze

    view = dict(occupation=[dict(id="a", revision=2, kind="imagination", subject="moon", account="blue ice")])
    async with rig(situation=lambda: freeze("db", view), body_context=lambda _: dict(body="attending")) as (
            provider, peer, _):
        await until(lambda: len(provider._orientation_pending) == 2)
        assert provider._orientation_baseline is None
        old = next(e for e in peer.sent if "blue ice" in e["content"])
        view["occupation"][0].update(revision=3, account="red ice")
        provider._next_notebook = 0
        await asyncio.sleep(.08)
        assert not any("red ice" in e["content"] for e in peer.sent)
        peer.emit("thinking.appended", client_event_id=old["event_id"])
        await until(lambda: provider._orientation_baseline is not None)
        assert provider._orientation_baseline.data()["occupation"] == [dict(id="a", revision=2)]
        provider._next_notebook = 0
        await until(lambda: any("red ice" in e["content"] for e in peer.sent))
        event = next(e for e in peer.sent if "red ice" in e["content"])
        peer.emit("thinking.appended", client_event_id=event["event_id"])
        await until(lambda: provider._orientation_baseline.data()["occupation"][0]["revision"] == 3)
        for phase in ("start", "end"):
            assert provider.offer_movement(dict(id=1, movement="nod", phase=phase), provider.clock()+5)
        await until(lambda: provider.context_deliveries.get("movement:end") == "sent")
        for event in peer.sent[-2:]:
            assert event["type"] == "session.thinking.append" and event["delegation_id"] is None
            peer.emit("thinking.appended", client_event_id=event["event_id"])
        await until(lambda: provider.media_status.get("movement_acks") == 2)
        assert [json.loads(e["content"])["phase"] for e in peer.sent[-2:]] == ["start", "end"]
        assert not any("commentary" in e["type"] for e in peer.sent)


def test_snapshot_labels_attribution_and_omits_incomplete_or_withdrawn_reports():
    from loopy.providers.gpt_context import saved_selection

    memory = {"records": [dict(text="A red boat", id="a", source="user_report", evidenceIds=["private"]),
                          dict(text="A red boat", id="b", source="user_correction"),
                          dict(text="May be a hobby.", source="consolidation"),
                          dict(text="Partial [truncated]")]}
    assert saved_selection(memory) == [dict(text="A red boat", source="user correction"),
                                       dict(text="May be a hobby.", source="inference")]
    assert not saved_selection(dict(memory, invalidation_pending=True))


def test_gpt_memory_and_performance_language_is_explicit():
    assert local_request("What do I call my imaginary boat?") == ("recall_memory", {"query": "my imaginary boat"})
    assert local_request("How do I make pancakes?") is None
    assert local_request("Remember this view as my desk.") == ("remember", {"content": "my desk", "include_view": True})
    assert local_request("Do you recognize this view?")[1]["include_view"]
    assert local_request("Please remember my desk.")[1] == {"content": "my desk"}
    assert local_request("Show me how that made you feel.")[0] == "direct_body"
    assert local_request("Wave goodbye.")[0] == "direct_body"
    assert local_request("Loopy, please wave hello.")[0] == "direct_body"
    assert local_request("Stop looking for it; nod your head once.")[1]["movement"] == "nod"
    assert local_request("Stop looking for it; don't nod your head.") is None
    assert local_request("Don't wave goodbye.") is None


async def test_last_save_correction_needs_a_matching_confirmed_receipt():
    calls = []

    def dispatch(name, args, ident):
        calls.append((name, args))
        return {"accepted": True, "request_id": "my-save"}

    async with rig(on_tool=dispatch, extra_tools=runtime_tools(False, True)) as (provider, peer, _):
        correction = "Correct my last saved memory to my boat is called Lime."
        peer.user("Remember that my boat is called Lemon.")
        peer.function("remember", 400, content="my boat is called Lemon")
        await until(lambda: len(calls) == 1)
        assert provider._last_save is None
        for key in ("unrelated", "my-save"):
            content = dict(request_id=key, operation="memory_add", status="committed", committed=True,
                           record={"id": "local-record-id"})
            assert provider.enqueue_context(json.dumps(content), provenance="memory_receipt:" + key)
            if key != "my-save":
                assert provider._last_save is None
        peer.user(correction, 800, 1200)
        peer.function("correct_memory", 1200, correction="my boat is called Lime")
        await until(lambda: len(calls) == 2)
        assert calls[-1] == ("correct_memory", {"record_id": "local-record-id", "correction": "my boat is called Lime"})
        assert provider._last_save is None
        assert "local-record-id" not in json.dumps(peer.sent)


async def test_late_memory_hydration_is_silent_deduplicated_and_obeys_invalidation():
    from loopy.contracts.situation import freeze

    memory = dict(records=[], invalidation_pending=True)
    async with rig(extra_tools=runtime_tools(False, True),
                   situation=lambda: freeze("db", dict(memory=memory))) as (provider, peer, _):
        def updates():
            return [e for e in peer.sent if "newly_available_saved_reports" in e["content"]]

        memory["records"] = [dict(source="user_report", id="secret-id", text="Frosty Tuesday")]
        provider._next_notebook = 0
        await asyncio.sleep(.08)
        assert not updates()
        memory["invalidation_pending"] = False
        provider._next_notebook = 0
        await until(lambda: len(updates()) == 1)
        event = updates()[0]
        assert "Frosty Tuesday" in event["content"] and "secret-id" not in event["content"]
        assert event["type"] == "session.thinking.append"
        peer.emit("thinking.appended", client_event_id=event["event_id"])
        await until(lambda: provider._known_reports)
        provider._next_notebook = 0
        await asyncio.sleep(.08)
        assert len(updates()) == 1


async def test_dance_caption_and_delegation_share_one_performance():
    async with rig(recorded_moves=True) as (provider, peer, outputs):
        calls = []
        original = outputs.body_tool

        def record(effect, args, **options):
            calls.append(args["performance"])
            return original(effect, args, **options)

        outputs.body_tool = record
        peer.user("Ooh, a little bit of a dance would be nice.")
        peer.function("dance", 400, routine="torso_twist")
        await until(lambda: len(calls) == 1)
        peer.user("Do another one.", 6000, 6400)
        peer.function("dance", 6400, routine="little_giant")
        await until(lambda: len(calls) == 2)
        peer.user("Again.", 12000, 12400)
        peer.function("dance", 12400, routine="little_giant")
        await until(lambda: len(calls) == 3)
        assert calls == ["torso_twist", "little_giant", "little_giant"]
        assert local_request("Like a torso twist.")[1]["performance"] == "torso_twist"
        assert local_request("Can you do the Level Up dance?")[1]["performance"] == "level_up"
        assert not local_request("It feels like you're not really able to dance.")
        assert not local_request("Don't do another one.")

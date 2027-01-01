import asyncio
import json
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.coordination.coordination import Coordination
from loopy.prompts.character import GREETING as NEW_GREETING
from loopy.prompts.texts import GREETING
from loopy.providers import gpt_tools
from loopy.providers.gemini_contracts import GeminiConfig, ProviderFault
from loopy.providers.gpt_intent import local_request
from loopy.providers.gpt_live import GPTConfig, GPTLiveProvider
from loopy.providers.gpt_media import (
    CameraTrack,
    LivePeer,
    MicrophoneTrack,
    playback_pcm,
)
from loopy.providers.gpt_tools import Functions, catalog, only_looks
from loopy.runtime import app
from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args
from loopy.runtime.runtime import State, Supervisor
from loopy.runtime.tools import runtime_tools
from tests.test_gemini_runtime import Outputs, until, video_fixture
from tests.test_live_history_integration import live_host
from tests.test_loopy_host import frame
from tests.test_senses import run  # noqa: F401

FACTORY = app.provider_factory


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
async def rig(*, recorded_moves=False, character="classic", own_mind="", own_pictures=False, helper=GPTConfig.helper, **options):
    peer = FakePeer()

    async def connect():
        return peer

    runtime = Supervisor(lambda: provider)
    outputs = Outputs(runtime)
    provider = GPTLiveProvider(runtime, outputs, ObservationHub(), connect,
                               config=GPTConfig(gemma_body=True, conversational_body=True,
                                                recorded_moves=recorded_moves, character=character, own_mind=own_mind, own_pictures=own_pictures, helper=helper), **options)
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


async def test_the_offer_takes_messages_as_large_as_the_session_that_comes_back(monkeypatch):
    """With her long instructions the server's first message had 68,832 bytes, and it hung up, because the offer said 65,536."""
    from loopy.providers import gpt_media
    offers = []

    async def exchange(peer, session, sdp):
        offers.append(sdp)
        raise ProviderFault("far enough")

    monkeypatch.setattr(LivePeer, "exchange", exchange)
    peer = LivePeer("private-key")
    try:
        with pytest.raises(ProviderFault, match="far enough"):
            await peer.start({}, lambda n: b"\0" * n, None, None)
        assert [line for line in offers[0].splitlines() if "max-message-size" in line] == [f"a=max-message-size:{gpt_media.LARGEST}"]
        peer.channel.emit("message", "x" * gpt_media.LARGEST)
        assert not peer.failure and peer.events.qsize() == 1
        peer.channel.emit("message", "x" * (gpt_media.LARGEST + 1))
        assert peer.failure == "gpt_event_overload"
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


@pytest.mark.parametrize("who", ["classic", "new"])
async def test_the_names_of_her_makers_are_with_the_voice_or_with_the_backend(who):
    async with rig(character=who) as (provider, peer, outputs):
        voice, backend = peer.session["instructions"], peer.session["delegation"]["responses"]["instructions"]
        assert ("Pollen Robotics" in voice, "Pollen Robotics" in backend) == ((True, False) if who == "classic" else (False, True))


async def game(provider, peer, *turns):
    """What is said in a quick game, each with the second at which its caption comes, and what the voice is told of it."""
    base, before = provider.clock(), len(peer.sent)
    clock, provider.clock = provider.clock, lambda: base + turns[n][0]
    try:
        for n, (_, who, words) in enumerate(turns):
            spoken = round(1000 * (turns[n][0] + (who == "model") * .4))  # what she says is dated a little earlier than their words
            provider._delta(who, dict(delta=words, start_ms=spoken, end_ms=spoken + 100))
            if who == "user" and (n + 1 == len(turns) or turns[n + 1][1] == "model"):
                provider._settle("user", provider.captions["user"])
    finally:
        provider.clock = clock
    return [e["content"] for e in peer.sent[before:] if e["type"] == "session.thinking.append"]


async def test_an_answer_goes_to_the_question_that_people_had_heard():
    """The next question is out before the answer to the last one comes, and a "no" and a "yes" would go to the wrong ones."""
    async with patient_rig() as (provider, peer, outputs):
        told = await game(provider, peer, (0, "model", "Does it float?"), (3.5, "user", "No."), (3.7, "model", "First clue. Does it float?"), (5.3, "model", " Can it ring?"),
                          (7, "user", "No."), (7.2, "model", "Is it older than the moon?"), (9.1, "user", " Yes"), (12, "model", " So it has to be a kite."))
        assert [re.findall("“(.*?)”", t) for t in told] == [["No", "Can it ring?", "Does it float?", "Can it ring?"],
                                                                ["Yes", "Is it older than the moon?", "Can it ring?", "Is it older than the moon?"]]


async def test_an_answer_in_its_time_and_a_talk_of_other_things_get_no_such_note():
    async with patient_rig() as (provider, peer, outputs):
        assert not await game(provider, peer, (1, "model", "Does it float?"), (4.2, "user", "No."), (4.4, "model", "Can it ring?"), (8.1, "user", "Not quite."),
                              (8.4, "model", " Well?"), (8.6, "model", " Is it round?"), (10, "user", "No, hold on, the goat is up on the roof again."), (13, "user", "Yes."))


async def test_it_may_have_been_answered_in_hindi():
    async with patient_rig() as (provider, peer, outputs):
        told = await game(provider, peer, (0, "model", "Does it float?"), (4, "user", "नहीं।"), (4.2, "model", "Can it ring?"), (5.6, "user", "नहीं, बिल्कुल नहीं।"), (5.9, "model", " Well?"))
        assert [re.findall("“(.*?)”", t)[1:3] for t in told] == [["Can it ring?", "Does it float?"]]


async def test_a_question_that_was_said_twice_needs_no_such_note():
    async with patient_rig() as (provider, peer, outputs):
        assert not await game(provider, peer, (0, "model", "Does it float?"), (3.5, "user", "No."), (3.7, "model", "Does it float?"), (5.3, "user", "Not at all."))


async def test_what_people_add_to_an_answer_is_none_to_the_next_question():
    async with patient_rig() as (provider, peer, outputs):
        told = await game(provider, peer, (0, "model", "Does it float?"), (4, "user", "Sort of."), (4.1, "model", "Is it round?"), (5.7, "user", ". It depends."), (5.8, "model", "Is it loud?"))
        assert [re.findall("“(.*?)”", t) for t in told] == [["It depends", "Is it round?", "Does it float?", "Is it round?"]]


async def test_a_question_that_she_broke_off_has_no_answer_either():
    async with patient_rig() as (provider, peer, outputs):
        told = await game(provider, peer, (0, "model", "Is it a melody?"), (4, "user", "No."), (4.2, "model", " Well?"), (4.2, "model", "Is it something made of glass"), (5.1, "model", " —"),
                          (5.6, "user", "Not at all."), (6, "model", " So — is it"), (6.2, "model", " round?"), (9.4, "user", "Yes."))
        assert [re.findall("“(.*?)”", t)[1:3] for t in told] == [["Is it something made of glass —", "Is it a melody?"]]
        assert [q for q, *_ in provider._posed] == ["Is it a melody?", "Is it something made of glass —", "is it round?"]


async def test_her_next_question_on_an_answer_is_no_reason_for_a_note():
    """Its caption often comes before the one of the answer, because she goes by the sound."""
    async with patient_rig() as (provider, peer, outputs):
        assert not await game(provider, peer, (1, "model", "Does it float?"), (4.5, "model", " Is it a vegetable?"), (5.2, "user", "Yes."))


def _sound(rng, loud, frames):
    return [np.clip(rng.normal(0, loud, 320), -32768, 32767).astype("<i2").tobytes() for _ in range(frames)]


async def test_an_empty_room_that_the_microphone_makes_loud_is_no_reason_to_hear_two_seconds_late():
    rng = np.random.default_rng(0)
    async with rig() as (provider, peer, outputs):
        waiting = _sound(rng, 260, 99)  # what came in while it connected
        for pcm in waiting:
            assert provider.offer_audio(pcm)
        peer.pull(640)
        for pcm in _sound(rng, 260, 10):
            provider.offer_audio(pcm)
            peer.pull(640)
        assert provider._input_bytes < 6000  # and not 64000


async def test_no_word_is_cut_out_of_a_late_line_however_loud_the_room_is():
    rng = np.random.default_rng(1)
    async with rig() as (provider, peer, outputs):
        room, faint, soft, words = _sound(rng, 260, 45), _sound(rng, 330, 3), _sound(rng, 620, 6), _sound(rng, 3000, 9)
        line = faint + soft + words + _sound(rng, 260, 3) + soft + words + faint  # it begins and ends hardly louder than the room, with a gap in the middle, as before a "t"
        came = room + line + _sound(rng, 260, 15)
        for pcm in came:
            assert provider.offer_audio(pcm)
        heard = []
        while provider._input_bytes:
            heard.append(peer.pull(640))
        begins = heard.index(line[0])
        assert heard[begins: begins + len(line)] == line
        assert len(heard) < 66 and provider.metrics.get("mic_sequence_gaps", 0) == 0
        joins = [pcm for pcm in heard if pcm not in came]  # each goes over from the last packet before the cut to the last one cut, without a click
        assert joins and all(any(j[:2] == c[:2] for c in came) and any(j[-2:] == c[-2:] for c in came) for j in joins)


@pytest.mark.parametrize("before, kept", [(((3000, 25), (40, 15)), (420, 30)), ((), (700, 95))], ids=["a soft line in a quiet room", "music"])
async def test_what_is_louder_than_an_empty_room_can_be_is_never_cut(before, kept):
    rng = np.random.default_rng(2)
    async with rig() as (provider, peer, outputs):
        line, heard = _sound(rng, *kept), []
        for pcm in [pcm for part in before for pcm in _sound(rng, *part)] + line:
            assert provider.offer_audio(pcm)
        while provider._input_bytes:
            heard.append(peer.pull(640))
        assert heard[-len(line):] == line


async def test_a_smaller_helper_is_asked_for_and_what_it_costs_is_counted():
    def over(read, kept, stored, wrote):
        return dict(type="response.event", delegation_id="d1", event=dict(type="response.completed", response=dict(id="r1", usage=dict(
            input_tokens=read, output_tokens=wrote, input_tokens_details=dict(cached_tokens=kept, cache_write_tokens=stored)))))

    async with rig(helper=("gpt-6.2-sol", "default")) as (provider, peer, _):
        backend = peer.session["delegation"]["responses"]
        assert (backend["model"], backend["service_tier"], backend["reasoning"]["effort"]) == ("gpt-6.2-sol", "default", "medium")
        assert "helper" not in provider.media_status
        for _ in range(2):
            peer.events.put_nowait(over(24000, 4000, 3000, 100))
        peer.events.put_nowait(dict(type="response.event", delegation_id="d1", event=dict(type="response.completed", response=dict(id="r1"))))  # as our own helper ends one
        await until(lambda: provider.media_status.get("helper", {}).get("requests") == 2)
        told = provider.media_status["helper"]
        assert told["usd"] == pytest.approx(2 * (17000 * 2 + 4000 * .1 + 3000 * 2.5 + 100 * 10) / 1e6, abs=2e-4) and (told["read"], told["kept"], told["wrote"]) == (48000, 8000, 200)
    use = over(24000, 4000, 3000, 100)
    assert gpt_tools.spent(use, None, "gpt-6.2-astra", "ultrafast")["usd"] == pytest.approx(12 * gpt_tools.spent(use, None, "gpt-6.2-sol", "default")["usd"], rel=.01)
    assert gpt_tools.spent(use, None, "one of tomorrow", None)["usd"] == 0 and gpt_tools.spent(dict(type="response.event", event=dict(type="response.created")), None, "gpt-6.2-sol", "default") is None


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
        assert "‘go to sleep’ means now" in peer.session["instructions"]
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


@pytest.mark.parametrize("later,patient,status", [
    # The transcript may add a lone space after the sentence, and the call must not be dropped for that.
    *[(words, True, "queued") for words in (" ", "[laugh]", "Huh.", "Ooh, hey.", "Is dinner ready?", "हाँ, अच्छा")],
    *[(words, True, "superseded") for words in ("No, never mind.", "Stop.", "Wait a second.", "Actually, shake your head.", "रुको", "Don't.")],
    (" ", False, "superseded"),  # the body of today keeps its rule
])
async def test_a_movement_is_still_wanted_when_people_cough_or_talk_on(later, patient, status):
    async with rig() as (provider, peer, outputs):
        provider.functions.patient = patient
        peer.user("Nod twice.", 100, 300)
        peer.delegate("slow", 300)
        await until(lambda: provider._decided_user)
        peer.user(later, 600, 850)
        await until(lambda: peer.events.empty())
        await asyncio.sleep(0)
        assert provider._user_number == (1 if patient and not later.strip() else 2)
        peer.function("move", 300, ident="slow", movement="nod")
        await until(lambda: peer.results)
        assert [r["status"] for r in peer.results] == [status] and bool(outputs.effects) == (status == "queued")


@pytest.mark.parametrize("name, args", [("look_around", dict(part="right", correction=True)), ("follow_person", dict(who="other")), ("move", dict(movement="look_right")),
                                        ("perform", dict(steps=[dict(skill="look", target="direction", name="right")]))], ids=lambda x: x if isinstance(x, str) else "")
@pytest.mark.parametrize("later, done", [(" Not that mast", True), (" No, no, higher up, by the sail", True), (" Up there, on the mast. Thanks, captain.", True), (" Never mind.", False), (" No wait, don't.", False), (" Stop!", False),
                                         (" Actually, no.", False), (" No, thank you.", False), (" Not now.", False)])
async def test_a_look_is_not_put_off_because_people_talk_on(name, args, later, done):
    """People talk on after they have asked for a look. One that is asked about again each time is never done."""
    looked = []
    async with patient_rig(people_tool=lambda: lambda **who: looked.append(who) or dict(accepted=True, status="set")) as (provider, peer, outputs):
        catalogue = Functions(catalog(GPTConfig(gemma_body=True, conversational_body=True, recorded_moves=True, er_looks=True), set(), objects=True, composes=True, people=True, looks=True))
        provider.functions.validators |= {key: catalogue.validators[key] for key in ("look_around", "follow_person", "perform")}
        peer.user("Look over there.", 100, 900)
        peer.delegate("one", 900)
        await until(lambda: provider._decided_user)
        peer.user(later, 2000, 9900)
        await until(lambda: provider._user_number == 2)
        provider.functions.requests["one"].created -= 12  # and the backend has thought for long
        late_call(peer, "one", name, **args)
        await until(lambda: peer.results, timeout=2.5)
        assert (peer.results[0]["status"] != "superseded") is done, peer.results
        assert bool(looked or outputs.effects) is done or name == "perform"  # which the body of this test can't do


@pytest.mark.parametrize("later, taken", [(" Hold still, Ada! Closer, no, the other way.", True), (" Stop laughing, Bruno.", True), (" Wait, not yet!", False), (" No, I don't want to be in your album.", False)])
async def test_a_picture_is_not_put_off_because_people_pose_for_it(later, taken):
    """Whoever poses says "hold still". Asked again whether it is still wanted, the picture would come seconds late."""
    wished = []
    album = SimpleNamespace(wish=lambda what, of, **how: wished.append(how["called_off"]) or dict(accepted=True, status="pending", result="Soon."), forget=lambda called: None, left=lambda called: "")
    async with patient_rig(album=album) as (provider, peer, _):
        peer.user("Take a picture of us.", 100, 900)
        peer.delegate("one", 900)
        await until(lambda: provider._decided_user)
        peer.user(later, 2000, 9900)
        await until(lambda: provider._user_number == 2)
        provider.functions.requests["one"].created -= 12
        late_call(peer, "one", "take_picture", what="take", of="people")
        await until(lambda: peer.results, timeout=2.5)
        assert (peer.results[0]["status"] == "pending") is taken is bool(wished) and not any(off() for off in wished), peer.results


@pytest.mark.parametrize("later", [" No wait, don't.", " Not now.", " No."])
async def test_a_dance_is_taken_back_by_less_than_a_look(later):
    async with patient_rig() as (provider, peer, outputs):
        peer.user("Dance!", 100, 900)
        peer.delegate("one", 900)
        await until(lambda: provider._decided_user)
        peer.user(later, 2000, 2900)
        await until(lambda: provider._user_number == 2)
        late_call(peer, "one", "move", movement="wiggle", cycles=4)
        await until(lambda: peer.results, timeout=2.5)
        assert not peer.results[0]["accepted"] and not outputs.effects


@pytest.mark.parametrize("later", [" No, the wooden canoe.", " No no, it floats over there."])
async def test_a_search_is_asked_about_again_when_somebody_says_no(later):
    """It takes her all round the room, and may be for the wrong thing by then."""
    async with patient_rig() as (provider, peer, outputs):
        catalogue = Functions(catalog(GPTConfig(gemma_body=True, conversational_body=True, recorded_moves=True, er_looks=True), set(), objects=True, composes=True, people=True, looks=True))
        provider.functions.validators |= {"find_object": catalogue.validators["find_object"]}
        peer.user("Find my canoe.", 100, 900)
        peer.delegate("one", 900)
        await until(lambda: provider._decided_user)
        peer.user(later, 2000, 2900)
        await until(lambda: provider._user_number == 2)
        late_call(peer, "one", "find_object", subject="canoe")
        await until(lambda: peer.results, timeout=2.5)
        assert peer.results[0]["status"] == "superseded"


def test_only_a_silent_look_is_done_at_once():
    look, nod = dict(skill="look", target="direction", name="right"), dict(skill="nod")
    assert only_looks(("direct_body", dict(look_around="all"))) and only_looks(("direct_body", dict(perform=dict(steps=[look]))))
    assert only_looks(("direct_body", dict(focus="speaker"))) and only_looks(("follow_person", dict(who="other")))
    assert not only_looks(("direct_body", dict(look_around="all", with_sound="laugh"))) and not only_looks(("direct_body", dict(perform=dict(steps=[look, nod]))))
    assert not only_looks(("direct_body", dict(perform=dict(steps=[])))) and not only_looks(("direct_body", dict(movement="wiggle")))


async def test_the_newer_request_wins_and_an_old_one_is_used_once():
    async with rig() as (provider, peer, outputs):
        provider.functions.patient = True
        peer.user("Nod twice.", 100, 300)
        peer.delegate("slow", 300)
        await until(lambda: provider._decided_user)
        peer.user("Shake your head.", 600, 850)
        peer.function("move", 850, movement="shake")
        peer.function("move", 300, ident="slow", movement="nod")
        await until(lambda: len(peer.results) == 2)
        assert sorted(r["status"] for r in peer.results) == ["queued", "superseded"] and len(outputs.effects) == 1


async def test_who_talks_on_can_still_ask_for_a_movement_of_their_own():
    async with rig() as (provider, peer, outputs):
        provider.functions.patient = True
        peer.user("Nod twice.", 100, 300)
        peer.delegate("slow", 300)
        await until(lambda: provider._decided_user)
        peer.user("Hm. And now shake it.", 600, 850)
        peer.function("move", 300, ident="slow", movement="nod")
        await until(lambda: len(peer.results) == 1)
        peer.function("move", 850, movement="shake")
        await until(lambda: len(peer.results) == 2)
        assert [r["status"] for r in peer.results] == ["queued", "queued"]


def late_call(peer, ident, name, call_id=None, **args):
    """A call in a delegation that was made before."""
    peer.events.put_nowait(dict(type="response.event", delegation_id=ident, event=dict(type="response.output_item.done", item=dict(
        type="function_call", name=name, arguments=json.dumps(args), call_id=call_id or "c-" + ident))))


@asynccontextmanager
async def patient_rig(**options):
    """The provider as the streaming body has it."""
    async with rig(**options) as (provider, peer, outputs):
        provider.functions.patient = True
        yield provider, peer, outputs


@pytest.mark.parametrize("character, hello", [("classic", GREETING), ("new", NEW_GREETING)])
@pytest.mark.parametrize("quiet", [True, False])
async def test_a_quiet_wake_is_greeted_once_and_a_first_word_goes_before_it(quiet, character, hello):
    now = [10.]
    async with rig(clock=lambda: now[0], character=character) as (provider, peer, _):
        provider.request_greeting()
        provider._input_voiced = not quiet
        now[0] = 11.1
        provider._send_ready.set()
        await until(lambda: provider._greeting is None)
        await asyncio.sleep(.05)
        said = [e["content"] for e in peer.sent if e["type"] == "session.commentary.append"]
        assert len(said) == quiet and all(s == hello if character == "classic" else s.startswith(hello) for s in said)


@pytest.mark.parametrize("motion", ["stream", "plans"])
@pytest.mark.parametrize("character, begins, hello", [("classic", "You are Loopy, and people call you she.", GREETING), ("new", "You're Loopy (she/her).", NEW_GREETING)], ids=["classic", "new"])
def test_the_character_gets_from_the_command_line_to_the_voice(run, monkeypatch, tmp_path, caplog, character, begins, hello, motion):  # noqa: F811
    from loopy.devices import devices
    from loopy.providers import gpt_media
    peers = []
    monkeypatch.setattr(app, "provider_factory", FACTORY)
    monkeypatch.setattr(app, "provider_credentials", lambda *_: ("unused-fake-key", None))
    monkeypatch.setattr(gpt_media, "LivePeer", lambda _: peers.append(FakePeer()) or peers[-1])
    monkeypatch.setattr(devices.VerifiedPlayerClear, "__call__", lambda self: setattr(self, "confirmed", True))
    monkeypatch.setattr("tests.test_senses.PLAY", f"--mode simulator --body-controller gemma --body-motion {motion} --er off --no-motion-recovery --live-history-mode reconstruct "
                        f"--coordination chord --coordination-database {tmp_path}/c.db --coordination-socket {tmp_path}/c.sock")
    caplog.set_level("INFO")

    async def serve(host):
        host.coordination = None
        await host.start()
        try:
            assert host.status()["character"] == character and host._request_wake()["accepted"]
            await until(lambda: peers and any(e["type"] == "session.commentary.append" for e in peers[0].sent), timeout=5)
        finally:
            await host.close()
            await host.runtime.aclose()
            await host.wake.close()

    run(serve, "--live-model", "gpt-live-1.2", "--body-checkpoint", str(tmp_path), *([] if character == "classic" else ["--character", character, "--mouth", "cheeky"]))
    peer, = peers
    (said,) = [e["content"] for e in peer.sent if e["type"] == "session.commentary.append"]
    assert peer.session["instructions"].startswith(begins) and said.startswith(hello)
    assert f"Marin, the {character} character, {'cheeky' if character == 'new' else 'clean'} mouth" in caplog.text
    assert ("you live with, you swear." in peer.session["instructions"]) == (character == "new")


async def test_a_call_that_comes_after_a_long_thought_still_gets_its_answer():
    """One call without a result must not stop everything that comes after it."""
    async with patient_rig() as (provider, peer, outputs):
        peer.user("Tell me a long story and nod at the end.", 100, 300)
        peer.delegate("story", 300)
        await until(lambda: provider._decided_user)
        provider.functions.requests["story"].created -= 24
        await asyncio.sleep(.06)
        late_call(peer, "story", "move", movement="nod")
        await until(lambda: peer.results)
        assert peer.results[0]["status"] == "queued" and len(outputs.effects) == 1
        late_call(peer, "nobody knows this one", "move", movement="shake")
        await until(lambda: len(peer.results) == 2, timeout=2)
        assert [e["item"]["call_id"] for e in peer.sent if e["type"] == "response.item.create"] == ["c-story", "c-nobody knows this one"]


async def test_the_voice_may_answer_first_and_pass_the_request_on_later():
    async with patient_rig() as (provider, peer, outputs):
        peer.user("Can you look at that thing again and nod?", 100, 2000)
        await until(lambda: provider._decided_user)
        peer.function("move", 15000, movement="nod")
        await until(lambda: peer.results, timeout=1.8)
        assert peer.results[0]["status"] == "queued" and len(outputs.effects) == 1


@pytest.mark.parametrize("more,again", [(" and the parrot was really green, you know.", False), (" and he said that is not my canoe.", True)])
async def test_words_that_follow_in_the_same_breath_take_nothing_back_or_the_backend_decides(more, again):
    async with patient_rig() as (provider, peer, outputs):
        peer.user("Nod twice,", 100, 300)
        peer.delegate("one", 300)
        peer.user(more, 900, 4000)
        late_call(peer, "one", "move", movement="nod", cycles=2)
        await until(lambda: peer.results, timeout=2.5)
        if again:
            told, = peer.results
            assert not told["accepted"] and not outputs.effects
            assert "Nod twice, and he said that is not my canoe" in told["reason"] and "call the function again" in told["reason"]
            late_call(peer, "one", "move", call_id="second", movement="nod", cycles=2)
            await until(lambda: len(peer.results) == 2, timeout=2.5)
        assert peer.results[-1]["status"] == "queued" and len(outputs.effects) == 1


@pytest.mark.parametrize("before,words,back", [
    ("Dance until I", " say stop.", False), ("Dance", " until I say stop, or till you have enough.", False), ("Turn left", " when I say no.", False), ("नाचो जब", " तक मैं बस न कहूँ।", False),
    ("Dance", ". Stop!", True), ("Nod when I clap", ". No, stop.", True), ("Turn left", " no wait", True), ("Nod", ", and it was not bad", True),
    ("Nod five times.", " Keep still.", True), ("Dance.", " Halt!", True), ("Nod.", " Oh, I changed my mind.", True), ("Nod.", " Let it go.", True), ("Keep still.", " Thank you.", False)])
def test_a_stop_for_later_takes_nothing_back(before, words, back):
    from loopy.providers.gpt_tools import takes_back

    assert takes_back(before, words) is back


@pytest.mark.parametrize("words,then,asked", [("Just look at me for a moment.", None, True), ("Just look at me for a moment.", "answers", False),
                                               ("Just look at me for a moment.", "passes on", False),
                                               ("Just look at me for a moment.", "ends its story", True), ("Is dinner ready?", None, False),
                                               ("Just look at me for a moment.", "passes on in vain", True), ("Just look at me for a moment.", "gets it done", False),
                                               ("Just look at me for a moment.", "they drop it", False), ("[laugh Okay, can you uh... look at the lamp?", None, True), ("Hm. [laugh ].", None, False),
                                               ("The point is, it's my turn to cook, and I will look for the lentils.", None, False), ("Dance for us!", None, False)])
async def test_a_request_that_the_voice_lets_pass_is_brought_up_once(words, then, asked, monkeypatch):
    """In two of 197 requests it neither spoke nor delegated. Nobody would have known why nothing came of them."""
    monkeypatch.setattr("loopy.providers.gpt_live.REACTS_S", .1)
    async with patient_rig() as (provider, peer, _):
        if then == "ends its story":  # which it had begun before
            peer.emit("output_transcript.delta", delta="And so they lived", start_ms=0, end_ms=90)
        peer.user(words, 100, 900)
        if then == "ends its story":
            peer.emit("output_transcript.delta", delta=" happily.", start_ms=950, end_ms=1100)
        await until(lambda: provider._decided_user)
        if then == "answers":
            peer.emit("output_transcript.delta", delta="In a moment.", start_ms=1000, end_ms=1400)
        elif then == "passes on":
            peer.delegate("one", 900)
        elif then == "gets it done":
            peer.function("move", 900, ident="one", movement="look_left")
        elif then == "passes on in vain":  # "Nothing is open", said the backend
            peer.delegate("one", 900)
            peer.events.put_nowait(dict(type="response.event", delegation_id="one", event=dict(type="response.completed")))
        elif then == "they drop it":
            peer.user("Never mind.", 1500, 1900)
        await asyncio.sleep(1. if then == "they drop it" else .3)
        told = [e["content"] for e in peer.sent if e["type"] == "session.instructions.append" and "Nothing has come of this" in e["content"]]
        assert len(told) == asked and (not asked or words in told[0])


async def test_a_word_about_the_beginning_of_a_sentence_is_no_answer_to_the_request_at_its_end(monkeypatch):
    """'My money is on the lamp. Look back at it and give it an evil laugh' got a 'Strong suspect' in between, and half a minute of nothing."""
    monkeypatch.setattr("loopy.providers.gpt_live.REACTS_S", .1)
    async with patient_rig() as (provider, peer, _):
        peer.user("My money is on the lamp.", 100, 900)
        peer.emit("output_transcript.delta", delta="Strong suspect.", start_ms=1100, end_ms=1500)
        peer.user(" Look back at it.", 1600, 2400)
        await until(lambda: any("Look back at it" in e.get("content", "") for e in peer.sent), timeout=3)


@pytest.mark.parametrize("more,seconds,done", [("So, what shall we call the boat?", 14, False), ("So, what shall we call the boat?", 1, True), ("", 14, True)])
async def test_what_comes_very_late_is_only_done_if_they_have_not_gone_on_to_other_things(more, seconds, done):
    """A nod out of nowhere, a quarter of a minute after it was asked for, is worse than none. The backend knows best whether it is still wanted."""
    async with patient_rig() as (provider, peer, outputs):
        peer.user("Nod twice.", 100, 300)
        peer.delegate("one", 300)
        await until(lambda: provider._decided_user)
        provider.functions.requests["one"].created -= seconds
        if more:
            peer.user(more, 14000, 15000)
            await until(lambda: provider._user_number == 2)
        for call in ("first", "second"):
            late_call(peer, "one", "move", call_id=call, movement="nod", cycles=2)
            await until(lambda call=call: len(peer.results) == 1 + (call == "second"), timeout=2)
            assert bool(outputs.effects) == (done or call == "second")
        assert done or "gone on to other things" in peer.results[0]["reason"] and "call the boat" in peer.results[0]["reason"]


async def test_a_stop_that_is_not_written_down_yet_when_the_call_comes_still_counts():
    """Words come a second and a half after they were spoken. "Look around. Stop!" began a sweep after the stop."""
    async with patient_rig() as (provider, peer, outputs):
        peer.user("Look at the door.", 100, 900)
        peer.delegate("one", 1000)
        await until(lambda: provider._decided_user)
        provider._last_sent_voice = provider.clock()
        late_call(peer, "one", "move", movement="look_left")
        await asyncio.sleep(.5)
        assert not peer.results
        peer.user("Stop!", 2000, 2400)
        await until(lambda: peer.results, timeout=2)
        assert not peer.results[0]["accepted"] and "Stop!" in peer.results[0]["reason"] and not outputs.effects


async def test_nobody_is_followed_after_all_when_that_was_taken_back():
    followed = []
    async with patient_rig(people_tool=lambda: lambda **who: followed.append(who) or dict(accepted=True, status="set")) as (provider, peer, _):
        peer.user("Follow her.", 100, 300)
        peer.delegate("one", 300)
        await until(lambda: provider._decided_user)
        peer.user("No, leave her alone.", 2000, 2600)
        await until(lambda: provider._user_number == 2)
        late_call(peer, "one", "follow_person", who="other")
        await until(lambda: peer.results, timeout=2)
        assert not followed and "leave her alone" in peer.results[0]["reason"]


@asynccontextmanager
async def music(provider):
    """It never lets the microphone fall silent, so the app does not see where a turn ends."""
    async def plays():
        while True:
            provider._last_sent_voice = provider.clock()
            await asyncio.sleep(.02)
    task = asyncio.create_task(plays())
    try:
        yield
    finally:
        task.cancel()


@pytest.mark.parametrize("more,then,status", [(" Now look left.", "look_left", "queued"), (" Nod once more.", "nod", "queued"), (" It is so nice.", "nod", "already_handled")])
async def test_with_music_in_the_room_a_second_wish_in_the_same_turn_is_one_of_its_own(more, then, status):
    """On the robot music kept one turn open for over two minutes. All that was asked for during a dance came back as "still under way"."""
    async with patient_rig(body_context=lambda _: dict(body="performing")) as (provider, peer, outputs), music(provider):
        peer.user("Nod for as long as you like.", 100, 900)
        peer.function("move", 1000, ident="one", movement="nod")
        await until(lambda: peer.results, timeout=2)
        peer.user(more, 8000, 9000)
        peer.function("move", 9100, ident="two", movement=then)
        await until(lambda: len(peer.results) == 2, timeout=2)
        assert provider._decided_user is None and [r["status"] for r in peer.results] == ["queued", status]


@pytest.mark.parametrize("last,more,again", [(" sleep.", "", False), (" sleep.", " Good night, sweet dreams!", True)])
async def test_going_to_sleep_is_not_refused_for_its_own_last_word_or_a_good_night(last, more, again):
    """GPT-Live passed "Go to sleep" on before the last word, and that one was then taken for something said later."""
    async with patient_rig(extra_tools=runtime_tools(False), on_tool=lambda *_: dict(accepted=True)) as (provider, peer, _):
        peer.user("Go to", 100, 900)
        peer.delegate("one", 1000)
        peer.user(last, 1050, 1300)
        if more:
            peer.user(more, 2000, 3000)
        late_call(peer, "one", "runtime_sleep")
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["accepted"] is not again
        if again:
            assert "sweet dreams" in peer.results[0]["reason"] and "call the function again" in peer.results[0]["reason"]
            late_call(peer, "one", "runtime_sleep", call_id="second")
            await until(lambda: len(peer.results) == 2, timeout=2)
            assert peer.results[1]["accepted"]


async def test_with_music_in_the_room_other_calls_are_answered_too(monkeypatch):
    """As long as one is not, GPT-Live passes nothing on."""
    monkeypatch.setattr("loopy.providers.gpt_tools.OVER_S", .3)
    async with patient_rig(extra_tools=runtime_tools(False), on_tool=lambda *_: dict(accepted=True)) as (provider, peer, _), music(provider):
        peer.user("Go to sleep.", 100, 900)
        peer.function("runtime_sleep", 1000)
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["accepted"]


async def test_what_the_body_cannot_do_as_asked_comes_back_with_the_way_out():
    async with patient_rig() as (provider, peer, outputs):
        outputs.body_tool = lambda *_, **__: dict(status="rejected", result="Loopy cannot nod without moving her gaze. Leave gaze out of keep.")
        peer.user("Keep looking at me and nod.", 100, 300)
        peer.function("move", 300, ident="one", movement="nod")
        await until(lambda: peer.results)
        assert "Leave gaze out" in peer.results[0]["result"] and "call the function again now" in peer.results[0]["reason"]
        del outputs.body_tool
        late_call(peer, "one", "move", call_id="better", movement="nod")  # the same turn may try once more
        await until(lambda: len(peer.results) == 2)
        assert peer.results[1]["status"] == "queued" and len(outputs.effects) == 1


async def test_two_voices_do_not_stop_a_movement_but_they_do_stop_the_rest():
    from loopy.perception.diarization import SpeakerActivity, SpeakerSpan

    both = SpeakerActivity(1, 0., 2., 2., (SpeakerSpan("A", 0., 1.4, .9), SpeakerSpan("B", 1., 2., .9)))
    async with patient_rig(extra_tools=runtime_tools(False), on_tool=lambda *_: dict(accepted=True)) as (provider, peer, outputs):
        provider.observations.diarization = SimpleNamespace(recent=lambda: both)
        peer.user("Loopy, nod.", 100, 300)
        peer.function("move", 300, movement="nod")
        await until(lambda: peer.results)
        assert peer.results[0]["status"] == "queued" and len(outputs.effects) == 1
        peer.user("Go to sleep.", 5000, 5400)
        peer.function("runtime_sleep", 5400)
        await until(lambda: len(peer.results) == 2)
        assert peer.results[1]["status"] == "multiple_voices"


@pytest.mark.parametrize("name,args,done", [("recall_memory", dict(query="the blue toy"), True), ("remember", dict(content="the toy is blue"), False)])
async def test_what_somebody_wants_to_know_is_looked_up_though_they_talk_on_but_nothing_is_written_down(name, args, done):
    """Allow a late read after a follow-up, while refusing stale writes."""
    calls = []
    tools = runtime_tools(False, True)
    async with patient_rig(extra_tools=tools, on_tool=lambda *a: calls.append(a[0]) or dict(accepted=True)) as (provider, peer, _):
        peer.user("Do you recall the blue toy?", 100, 300)
        peer.delegate("one", 300)
        await until(lambda: provider._decided_user)
        peer.user("Just a moment, please.", 2000, 2400)
        await until(lambda: provider._user_number == 2)
        late_call(peer, "one", name, **args)
        await until(lambda: peer.results, timeout=2)
        assert calls == ([name] if done else []) and peer.results[0]["accepted"] is done
        assert done or "a moment" in peer.results[0]["reason"]


@pytest.mark.parametrize("ending", ["over", "stop", "taken back", "taken back in the same breath"])
async def test_two_movements_of_one_request_come_one_after_the_other(ending):
    body = dict(body="attending")
    async with patient_rig(body_context=lambda _: dict(body)) as (provider, peer, outputs):
        peer.user("Turn left and then nod twice.", 100, 900)
        peer.function("move", 900, ident="both", call_id="one", movement="look_left")
        await until(lambda: peer.results)
        body["body"] = "movement scheduled"
        late_call(peer, "both", "move", call_id="two", movement="nod", cycles=2)
        late_call(peer, "both", "move", call_id="twice", movement="nod", cycles=2)
        await until(lambda: len(peer.results) == 3)
        assert [r["status"] for r in peer.results] == ["queued", "queued", "already_handled"] and len(outputs.effects) == 1
        await asyncio.sleep(.1)
        assert len(outputs.effects) == 1  # the turn is still going on
        breath = ending == "taken back in the same breath"
        if breath:  # as with music in the room
            turn = provider.functions.turn
            turn.pieces.append((2000, " No, never mind."))
            turn.end = 2400
        peer.user("No, never mind." if ending == "taken back" else "Is dinner ready?", 3000, 3600)  # others may talk meanwhile
        await until(lambda: provider._user_number == 2)
        body["body"] = "still requested" if ending == "stop" else "holding target"
        if ending == "over":
            await until(lambda: len(outputs.effects) == 2)
        told = lambda: [json.loads(e["content"]) for e in peer.sent if e["type"] == "session.thinking.append" and "not_done" in e["content"]]  # noqa: E731
        await until(lambda: bool(told()) == (ending != "over"))
        assert len(outputs.effects) == (2 if ending == "over" else 1) and len(peer.results) == 3
        assert ending == "over" or ("told to stop" if ending == "stop" else "never mind") in told()[0]["reason"]


async def test_a_television_that_never_stops_talking_takes_nothing_back_for_good():
    async with patient_rig() as (provider, peer, outputs):
        peer.user("Nod twice.", 100, 300)
        peer.delegate("one", 300)
        for n in range(1, 4):
            peer.user(f" No, not the {n} of them.", n * 1000, n * 1000 + 400)
            late_call(peer, "one", "move", call_id=f"try {n}", movement="nod", cycles=2)
            await until(lambda n=n: len(peer.results) == n, timeout=2)
        assert [r["accepted"] for r in peer.results] == [False, False, True] and len(outputs.effects) == 1


async def test_a_correction_cuts_the_voice_and_not_what_belongs_to_it():
    async with patient_rig(body_context=lambda _: dict(body="attending")) as (provider, peer, outputs):
        peer.user("No, to the right, and then nod.", 100, 900)
        peer.function("move", 900, ident="both", call_id="one", movement="look_right", correction=True)
        await until(lambda: peer.results)
        late_call(peer, "both", "move", call_id="two", movement="nod")
        await until(lambda: len(peer.results) == 2)
        assert [r["status"] for r in peer.results] == ["queued", "queued"]


async def test_the_log_says_what_became_of_a_call_and_why(caplog):
    caplog.set_level("INFO", "loopy.voice")
    async with patient_rig() as (provider, peer, outputs):
        peer.user("Nod twice.", 100, 300)
        peer.function("move", 300, ident="one", movement="nod", cycles=2)
        await until(lambda: peer.results)
        peer.user("Shake it.", 5000, 5200)
        peer.user(" No, stop.", 5400, 5600)
        peer.function("move", 5200, ident="two", movement="shake")
        await until(lambda: len(peer.results) == 2, timeout=2)
        peer.function("move", 5600, ident="three", movement="fly")
        await until(lambda: len(peer.results) == 3)
    nod, shake, fly = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Tool ")]
    assert nod.startswith('Tool move {"movement": "nod", "cycles": 2}: queued, ') and "s after the last word" in nod
    assert "superseded" in shake and "No, stop" in shake and "invalid_or_unavailable" in fly


async def test_the_voice_gets_small_pictures_and_no_news_that_are_none():
    """Every request makes the backend read them again: about a thousand tokens for a whole picture."""
    pixels = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    jpeg = cv2.imencode(".jpg", pixels)[1].tobytes()
    seen = {}
    for glances in (False, True):
        shown = [SimpleNamespace(sequence=n, jpeg=jpeg, context="55 degrees left" if n == 3 else "") for n in (1, 2, 3, 4)]
        track = CameraTrack(lambda shown=shown: shown[0], lambda _, shown=shown: shown.pop(0), glances=glances)
        seen[glances] = [(await track.recv()).width for _ in range(4)]
        track.stop()
    assert seen == {False: [1280] * 4, True: [1280, 640, 1280, 640]}
    async with patient_rig() as (provider, peer, _):
        event = dict(id=1, movement="left antenna gesture", source="autonomous", phase="start")
        assert provider.offer_movement(event, provider.clock() + 5) and provider.offer_movement(dict(event, phase="end"), provider.clock() + 5)
        assert provider.offer_movement(dict(event, source="request", phase="end"), provider.clock() + 5)
        await until(lambda: len([e for e in peer.sent if "antenna" in str(e.get("content"))]) == 2)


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


async def test_after_a_talk_of_an_hour_she_still_wakes_up(tmp_path):
    """The voice takes the newest few exchanges. That there are too many for a voice that takes all of them is no reason to stay in bed."""
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as rig:
        host = rig.host
        for number in range(60):
            host.continuity.record_text("user", f"Story {number}. " + "And then it rained. " * 100, utterance=f"u{number}", final=True)
            host.continuity.close_interaction()
        await until(lambda: None not in host.continuity._finished.values(), timeout=5)
        assert host.status()["live_history"]["estimated_tokens"] > 45000 and host.status()["live_history"]["ready"]
        assert (await host.request_history_handoff(force=True))["accepted"]
        told = json.dumps(rig.sockets[-1].session["input"])
        assert "Story 59." in told and "Story 0." not in told and "Earlier exchanges were omitted" in rig.sockets[-1].session["instructions"]


async def test_she_wakes_up_without_the_talk_when_the_notebook_has_died(tmp_path):
    """Part of the talk was never stored then, so no voice can be told all of it. That is no reason to stay in bed for good."""
    async with live_host(tmp_path, transport=FakePeer, adapter=GPTLiveProvider, config=GPTConfig()) as rig:
        host, talk = rig.host, rig.host.continuity

        async def wakes(sockets):
            rig.sockets[-1].emit("closed")
            await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)
            await host._wake_hit(None)
            await until(lambda: len(rig.sockets) == sockets and host.provider.ready, timeout=3)
            await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)

        async def gone(event):
            return {"accepted": False}

        rig.sockets[0].user("The marker is blue.")
        await until(lambda: talk.cursor and not talk._queue)
        talk.persist, talk.max_pending_bytes = gone, 5000
        for number in range(20):
            talk.record_text("user", "And then it rained. " * 20, utterance=f"u{number}", final=True)
        assert talk.status()["gaps"]
        await wakes(2)
        assert talk.status()["ended"] and "marker" not in json.dumps(rig.sockets[-1].session.get("input", ""))
        await wakes(3)  # and the next talk is a whole one again
        assert host.continuity is not talk
        rig.sockets[-1].user("The marker is red.")
        await until(lambda: host.continuity.cursor and not host.continuity._queue)
        await wakes(4)
        assert "The marker is red." in json.dumps(rig.sockets[-1].session["input"])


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


@pytest.mark.parametrize("stream", [True, False])
async def test_the_camera_reaching_gpt_live_has_the_exposure_line_only_for_stream(stream, monkeypatch, tmp_path):
    from loopy.contracts.embodiment import COMPOSES
    from loopy.perception.voice_view import VoiceView
    from loopy.prompts import SessionCaps
    from loopy.recording.session_recorder import SessionRecorder
    from tests.test_voice_view import POSE, sample_host

    host = sample_host()
    view = VoiceView(host, None, "line").start()
    host.hub.voice_view = view
    source = np.full((720, 1280, 3), 90, np.uint8)
    jpeg = cv2.imencode(".jpg", source)[1].tobytes()
    async def start(peer, session, pull, snapshot, on_frame):
        peer.camera = CameraTrack(snapshot, on_frame, glances=peer.glances, view=peer.view)
        peer.session = session
        return session
    monkeypatch.setattr(FakePeer, "start", start)
    monkeypatch.setattr("tests.test_gpt_live.ObservationHub", lambda: host.hub)
    recorder = SessionRecorder(tmp_path)
    recorder.install([("loopy.providers.gpt_media", "CameraTrack", "submitted", "_voice_frame")])
    try:
        async with rig(capabilities=lambda: SessionCaps(body_reactions=(COMPOSES,) if stream else ())) as (provider, peer, _):
            for instructions in (peer.session["instructions"], peer.session["delegation"]["responses"]["instructions"]):
                assert ("measured posture at exposure" in instructions) is stream
            for seq in (1, 2):
                view.offer(source, seq, 10., (9.6, POSE), True)
                raw = host.hub.publish_video(jpeg, captured_at=10., source_sequence=seq)
                await until(lambda seq=seq: view.ready and view.ready[0].sequence == seq)
                got = await asyncio.wait_for(peer.camera.recv(), 1.)
                actual = got.to_ndarray(format="bgr24")
                assert got.width == (640 if stream and seq == 2 else 1280)
                assert bool(np.ptp(actual[-got.height // 10:])) is stream
                assert np.all(actual[:got.height // 2] == 90)
                assert provider._snapshot() is raw and raw.jpeg == jpeg
            if stream:
                assert view.status()["counts"]["line"] == 2
                assert view.last["exposure"] == 9.6 and view.last["source"] == 2
                assert view.take(SimpleNamespace(context="", sequence=2), source, False)[0] is source
                view.clean_until = 11.
                assert view.take(raw, source, False)[1]["clean"] == "reading"
            peer.camera.stop()
    finally:
        view.close()
        recorder.uninstall()
        recorder.close()
    if not stream:
        assert not list(tmp_path.glob("voice_frames*"))  # what was sent is in cloud_frames already
        return
    entries = [json.loads(line) for line in (tmp_path / "voice_frames.jsonl").read_text().splitlines()]
    assert len(entries) == 2 and entries[0]["view"]["mode"] == "line"
    assert np.ptp(cv2.imread(str(tmp_path / entries[-1]["file"])))


async def test_live_peer_sends_the_posture_through_h264_at_both_sizes(monkeypatch):
    from aiortc import (
        AudioStreamTrack,
        RTCConfiguration,
        RTCPeerConnection,
        RTCSessionDescription,
    )

    from loopy.perception.voice_view import VoiceView
    from tests.test_voice_view import POSE, sample_host

    host = sample_host()
    monkeypatch.setattr("aioice.ice.get_host_addresses", lambda **_: ["127.0.0.1"])
    peer = LivePeer("")
    remote = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    remote.addTrack(AudioStreamTrack())

    @remote.on("datachannel")
    def started(channel):
        channel.send(json.dumps({"type": "session.started", "session": {}}))

    async def exchange(session, sdp):
        await remote.setRemoteDescription(RTCSessionDescription(sdp, "offer"))
        await remote.setLocalDescription(await remote.createAnswer())
        return remote.localDescription.sdp

    peer.exchange, peer.glances = exchange, True
    peer.view = VoiceView(host, None, "line").start()
    source = np.full((720, 1280, 3), 90, np.uint8)
    jpeg = cv2.imencode(".jpg", source)[1].tobytes()
    sent = []
    try:
        await asyncio.wait_for(peer.start({}, bytes, host.hub.voice_snapshot,
                                          lambda obs, view=None: sent.append(view)), 5.)
        video = next(r.track for r in remote.getReceivers() if r.track.kind == "video")
        for seq in range(1, 6):
            peer.view.offer(source, seq, 10., (9.6, POSE), True)
            await until(lambda seq=seq: peer.view.ready and peer.view.ready[0].sequence == seq)
            host.hub.publish_video(jpeg, captured_at=10., source_sequence=seq)
            await until(lambda seq=seq: len(sent) >= seq)
        pts = []
        for width in (1280, 640):
            received = await asyncio.wait_for(video.recv(), 3.)
            pts.append(received.pts)
            pixels = received.to_ndarray(format="bgr24")
            assert received.width == width and np.ptp(pixels[-received.height // 10:]) > 100
            assert np.ptp(pixels[:received.height // 2]) < 10
        assert pts[1] > pts[0] and all(f["line"] for f in sent)
    finally:
        peer.view.close()
        await peer.close()
        await remote.close()

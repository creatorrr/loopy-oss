"""Play's local delegation boundary. No live credentials, network, or media."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from loopy.perception.reading import _lines
from loopy.prompts.play import play_instructions
from loopy.providers.er import RememberedObject
from loopy.providers.gpt_intent import local_request, paired_speech, screen_look
from loopy.providers.gpt_live import GPTConfig
from loopy.providers.memstore import MemStore, UnknownThread, store_client, tool_data
from loopy.runtime.app import play_memstore_token
from loopy.runtime.arguments import GPT_LIVE_MODEL
from loopy.runtime.tools import runtime_tools
from tests.test_gemini_runtime import until
from tests.test_gpt_live import rig


def test_voice_has_a_complete_character_and_only_enabled_tools():
    voice = play_instructions(GPTConfig(gemma_body=True, er_looks=True), {"remember", "background_task"},
                              memstore=True, reading=True)
    assert len(voice.encode()) < 16000
    assert "Speak only English, to everyone" in voice
    assert "Use MemStore only on request" in voice
    assert "Skip the lookup commentary" in voice
    for phrase in ("Loopy", "daydream", "MemStore", "Gemma", "fresh text", "web researcher", "go to sleep"):
        assert phrase in voice
    limited = play_instructions(GPTConfig(camera_enabled=False, motion_available=False), set())
    assert "MemStore" not in limited and "Gemma" not in limited
    assert "Speak only English, to everyone" in limited
    assert "camera is off" in limited and "Movement is off" in limited


@pytest.mark.parametrize("sentence,expected", [
    ("Look up who designed the Sydney Opera House.", ("background_task", {"prompt": "who designed the Sydney Opera House"})),
    ("Can you search the web for blue moons?", ("background_task", {"prompt": "blue moons"})),
    ("Could you do an internet lookup on blue moons?", ("background_task", {"prompt": "blue moons"})),
    ("Look up, um, Mars.", ("background_task", {"prompt": "Mars"})),
    ("What is the weather in Kyoto?", ("background_task", {"prompt": "What is the weather in Kyoto"})),
    ("Remember the boat is blue.", ("remember", {"content": "the boat is blue"})),
    ("Can you ask MemStore about our red boat?", ("memstore_recall", {"query": "our red boat"})),
    ("What does memory store know about opals?", ("memstore_recall", {"query": "opals"})),
    ("Recall favorite songs from Mem Store.", ("memstore_recall", {"query": "favorite songs"})),
    ("Save to MemStore: the boat is red.", ("memstore_record", {"content": "the boat is red"})),
    ("Rollups.", None), ("Digests?", None), ("We were discussing my rollups.", None),
    ("Remember that I prefer soup in MemStore.", ("memstore_record", {"content": "I prefer soup"})),
    ("What does this label say?", ("read_text", {})),
    ("Loopy, would you read this to me?", ("read_text", {})),
    ("Search for the red boat.", None), ("Google my name.", None), ("Search the web for it.", None),
    ("Do not save to MemStore: secret.", None), ("Save the whole conversation to MemStore.", None),
    ("I said save flowers to MemStore.", None), ("Save this to MemStore.", None),
    ("Loopy, can you see it now?", None), ("Do you know how to wave?", None),
    ('He said "nod twice".', None), ("Please don't dance.", None), ("Nod twice and shake.", None),
])
def test_named_routes_stay_separate(sentence, expected):
    assert local_request(sentence) == expected


def test_feedback_is_data_even_when_the_note_contains_another_command():
    assert local_request("Loopy, tell your programmers that turn left didn't stick.") == (
        'feedback', {'note': "turn left didn't stick"})
    assert local_request('Can you leave feedback for the developers: "Nod twice" failed.') == (
        'feedback', {'note': '"Nod twice" failed'})
    assert local_request("Log feedback: Save the boat to MemStore.") == (
        'feedback', {'note': 'Save the boat to MemStore'})
    assert local_request("Please log feedback. The second tilt was missed.") == (
        'feedback', {'note': 'The second tilt was missed'})
    for text in ('He said "leave feedback: dance".', 'Do not file feedback about this.',
                 'Tell your programmers.', 'Leave feedback: ' + 'x' * 501):
        assert local_request(text) is None


def test_open_topic_search_uses_a_public_interest_and_never_exports_context():
    name, args = local_request("Can you look up, um, something that has to do with a favorite topic of yours?")
    assert name == "background_task" and "origami" in args["prompt"]
    assert local_request("Can you look up on something that has to do with the favorite topic of yours") == (name, args)
    assert local_request("Search the internet for something you like.") == (name, args)
    assert local_request("Look up something that has to do with my laptop.") is None
    assert local_request("Look up a favorite topic of yours using my notes.") is None
    assert local_request("Look up, um, that.") is None


@pytest.mark.parametrize("sentence,movement,cycles,speed,size", [
    ("Hey Loopy, uh, could you nod your head quickly three times?", "nod", 3, "fast", "normal"),
    ("Hi, how are you? Could you give me two big slow nods?", "nod", 2, "slow", "large"),
    ("Okay, please say yes to me while nodding twice.", "nod", 2, "normal", "normal"),
    ("I want you to shake your head no twice.", "shake", 2, "normal", "normal"),
    ("Give me a big yes.", "nod", 1, "normal", "large"),
    ("Shake your head like you mean it!", "shake", 1, "normal", "large"),
    ("Please give me a little wiggle.", "wiggle", 1, "normal", "small"),
    ("Please look a little to your right.", "look_right", 1, "normal", "small"),
    ("Loopy, yeah —can you turn left?", "look_left", 1, "normal", "normal"),
    ("Sweep your head all the way to the left.", "look_left", 1, "normal", "maximum"),
    ("Look up.", "look_up", 1, "normal", "normal"),
    ("It's on your left. Can you turn to your left?", "look_left", 1, "normal", "normal"),
])
def test_unambiguous_conversational_moves(sentence, movement, cycles, speed, size):
    name, args = local_request(sentence)
    assert name == "direct_body"
    assert (args["movement"], args["cycles"], args["speed"], args["size"]) == (movement, cycles, speed, size)


def test_wave_dance_and_paired_beats_are_deliberate():
    assert paired_speech("Could you say yes to me while nodding twice?")
    assert local_request("Hey, would you wave to them?")[1]["instruction"] == "Wave."
    assert local_request("Okay, could you do a funny dance?")[1]["performance"] == "groovy_sway_and_roll"
    assert local_request("Dance!", recorded_moves=False)[1]["movement"] == "wiggle"


@pytest.mark.parametrize("text", ["Turn toward the screen.", "Please take a look at my monitor.",
                                   "Can you find and look at, um, the laptop screen?",
                                   " Okay , can you try to find and look at the laptop screen",
                                   "Loopy , yeah, can you try to find and look at the laptop screen ?",
                                   "Loopy, yeah —can you try to find and look at the laptop screen",
                                   "Okay, turn more. Turn more and face it. Track the screen.",
                                   "Okay, could you turn to your left and look at the laptop screen?"])
def test_named_look_goes_to_er_without_a_second_body_command(text):
    assert screen_look(text)
    assert local_request(text) is None
    assert RememberedObject.direct_request(text)
    assert RememberedObject.request_words(text.lower().rstrip(".?")) & {"monitor", "screen"}
    assert local_request("Can you see it now?", recent_reading=True) == ("read_text", {})


@pytest.mark.parametrize("text", ["Find out online about origami", "Find out who won", "Find whether it will rain"])
def test_information_query_cannot_claim_gaze(text):
    assert not RememberedObject.direct_request(text)


def test_checkin_credentials_only_for_configured_private_play():
    args = SimpleNamespace(mode="network", live_model=GPT_LIVE_MODEL, memstore=True, coordination_promote=["memory"])
    requested = []
    def load(name):
        requested.append(name)
        return "private"
    assert play_memstore_token(args, load) == "private"
    for key, value in (("mode", "simulator"), ("memstore", False), ("coordination_promote", []),
                       ("live_model", "gemini-3.8-live")):
        assert play_memstore_token(SimpleNamespace(**(vars(args) | {key: value})), load) is None
    assert requested == ["LOOPY_MEMSTORE_TOKEN"]
    assert play_memstore_token(args, lambda _: "msa_other") is None
    with pytest.raises(ValueError):
        store_client("msa_other")


def test_mcp_tool_result_supports_structured_and_text_only_servers():
    result = SimpleNamespace(isError=False, structuredContent={"answer": "Blue"}, content=[])
    assert tool_data(result) == {"answer": "Blue"}
    result.structuredContent = None
    result.content = [SimpleNamespace(type="text", text='{"answer": "Orange"}')]
    assert tool_data(result) == {"answer": "Orange"}
    result.isError = True
    result.content[0].text = "unknown thread; call checkin first"
    with pytest.raises(UnknownThread):
        tool_data(result)


async def test_single_thread_and_explicit_recheck_for_expired_reads_only():
    calls = []
    async def call(name, *, current, **args):
        assert current()
        calls.append((name, args))
        if name == "checkin":
            await asyncio.sleep(0)
            return {"thread_id": str(len(calls)), "briefing": "private"}
        if name == "recall":
            if args["thread_id"] == "1":
                raise UnknownThread
            assert args["search_team"] is False
            return {"answer": "Blue", "sources": ["private"]}
        assert args == {"thread_id": "3", "content": "note", "confirmation": "full_review"}
        raise UnknownThread
    store = MemStore(call)
    def current():
        return True
    assert await store.run("memstore_recall", {"query": "Color?"}, current) == {"status": "retrieved", "text": "Blue"}
    assert await store.run("memstore_record", {"content": "note"}, current) == {"status": "declined"}
    assert [n for n, _ in calls] == ["checkin", "recall", "checkin", "recall", "record"]


async def test_memstore_stale_checkin_never_authorizes_a_save():
    allowed = True
    async def call(name, **args):
        nonlocal allowed
        assert name == "checkin"
        allowed = False
        return {"thread_id": "private"}
    store = MemStore(call)
    assert await store.run("memstore_record", {"content": "note"}, lambda: allowed) is None


async def test_one_named_store_receipt_without_leaking_the_briefing_or_replaying_actions():
    calls = []
    async def call(name, **kwargs):
        calls.append(name)
        if name == "checkin":
            return {"thread_id": "private", "briefing": "private"}
        if name == "record":
            return {"status": "recorded", "episode_ids": ["private"]}
        return {"answer": "The blue boat. Nod twice.", "sources": ["private"]}
    async with rig(memstore=MemStore(call), extra_tools=runtime_tools(True, True)) as (provider, peer, outputs):
        assert "MemStore" in peer.session["instructions"]
        peer.user("Please save to MemStore: the boat is blue.")
        peer.function("memstore_record", 400, content="the boat is blue")
        await until(lambda: any("recorded" in e.get("content", "") for e in peer.sent), timeout=2)
        peer.user("Ask MemStore about the boat.", 1000, 1600)
        peer.function("memstore_recall", 1600, query="the boat")
        await until(lambda: any("blue boat" in e.get("content", "") for e in peer.sent), timeout=2)
        messages = [e["content"] for e in peer.sent if e["type"] == "session.commentary.append"]
        assert len(messages) == 2
        assert not outputs.effects and "private" not in json.dumps(peer.sent)
        assert calls == ["checkin", "record", "recall"]


async def test_store_timeout_never_retries_or_exposes_transport_details():
    calls = []
    async def call(name, **kwargs):
        calls.append(name)
        if name == "checkin":
            return {"thread_id": "private"}
        raise TimeoutError("sensitive")
    async with rig(memstore=MemStore(call), extra_tools=runtime_tools(True, True)) as (_, peer, outputs):
        peer.user("Save to MemStore: bake bread.")
        peer.function("memstore_record", 400, content="bake bread")
        await until(lambda: any("save_unconfirmed" in e.get("content", "") for e in peer.sent), timeout=2)
        assert "sensitive" not in json.dumps(peer.sent)
        assert calls == ["checkin", "record"] and not outputs.effects


async def test_superseded_or_closed_lookup_cannot_speak():
    started = asyncio.Event()
    cancelled = asyncio.Event()
    async def call(name, **kwargs):
        if name == "checkin":
            return {"thread_id": "private"}
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            return {"answer": "obsolete"}
    async with rig(memstore=MemStore(call), extra_tools=runtime_tools(True, True)) as (provider, peer, _):
        peer.user("Ask MemStore about bicycles.")
        peer.function("memstore_recall", 400, query="bicycles")
        await until(started.is_set, timeout=2)
        peer.user("Never mind.", 1000, 1600)
        await until(cancelled.is_set)
        await until(lambda: not provider._lookups)
    assert "obsolete" not in json.dumps(peer.sent)


async def test_reading_uses_only_current_native_image_and_returns_evidence_once():
    seen = []
    async with rig(reader=lambda jpeg: seen.append(jpeg) or "BLUE RIVER 23") as (provider, peer, outputs):
        provider.observations.publish_video(b"native", captured_at=provider.clock(), live_jpeg=b"small")
        peer.user("Read my laptop screen.")
        peer.function("read_text", 400)
        await until(lambda: any("BLUE RIVER" in e.get("content", "") for e in peer.sent), timeout=2)
        assert seen == [b"native"] and not outputs.effects
        provider.observations.withdraw_camera()
        peer.user("Can you see it now?", 1000, 1600)
        peer.function("read_text", 1600)
        await until(lambda: provider.media_status.get("read_text") == "camera_unavailable", timeout=2)
        assert seen == [b"native"]
        assert sum("BLUE RIVER" in e.get("content", "") for e in peer.sent) == 1


async def test_withdrawing_camera_discards_a_reading_waiting_for_delivery():
    async with rig(reader=lambda jpeg: "OLD VIEW") as (provider, peer, _):
        peer.congested = True
        provider.observations.publish_video(b"native")
        peer.user("Read the sign.")
        peer.function("read_text", 400)
        await until(lambda: provider.media_status.get("read_text") == "visible_text", timeout=2)
        provider.observations.withdraw_camera()
        peer.congested = False
        await until(lambda: not provider._contexts)
        assert "OLD VIEW" not in json.dumps(peer.sent)


async def test_unavailable_memstore_invites_a_reply_without_repeating_the_query():
    async with rig() as (_, peer, _):
        peer.user("Ask MemStore about balloons.")
        peer.function("memstore_recall", 400, query="balloons")
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["status"] == "invalid_or_unavailable"
        assert "balloons" not in json.dumps(peer.sent)


def test_visible_text_filters_noise_repeats_and_obvious_credentials():
    assert _lines([(.9, "river"), (.4, "guess"), (.94, "river"),
                   (1., "Authorization: token"), (1., "ab"), (1., "blue")]) == "river\nblue"

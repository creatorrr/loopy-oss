"""Play's local delegation boundary. No live credentials, network, or media."""
import asyncio
import json
import random
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from loopy.contracts.embodiment import COMPOSES, valid_body_args
from loopy.contracts.own_sound import AHEAD_S, SOUND_WAIT_S
from loopy.contracts.performance import KEEP, read_performance
from loopy.judgment.whom import PICKS
from loopy.perception.keepsake import Keepsake
from loopy.perception.reading import _lines
from loopy.prompts import SessionCaps, play_functions
from loopy.prompts.play import play_instructions
from loopy.providers import gpt_tools
from loopy.providers.er import RememberedObject
from loopy.providers.gpt_intent import local_request, paired_speech, screen_look
from loopy.providers.gpt_live import HEARSAY, PICKED_S, GPTConfig, was_shown
from loopy.providers.memstore import MemStore, UnknownThread, store_client, tool_data
from loopy.providers.talk_notes import TalkNotes
from loopy.runtime.app import play_memstore_token
from loopy.runtime.arguments import GPT_LIVE_MODEL
from loopy.runtime.tools import runtime_tools
from tests.test_gemini_runtime import until
from tests.test_gpt_live import late_call, rig
from tests.test_performance import random_plan


def test_voice_has_a_complete_character_and_only_enabled_tools():
    voice = play_instructions(GPTConfig(gemma_body=True, er_looks=True), {"remember", "background_task"},
                              memstore=True, reading=True)
    assert "Speak only English, to everyone, throughout the conversation." in voice
    assert "Use MemStore only on request" in voice
    assert "Skip the lookup commentary" in voice
    for phrase in ("Loopy", "daydream", "MemStore", "Gemma", "fresh text", "web researcher", "go to sleep"):
        assert phrase in voice
    limited = play_instructions(GPTConfig(camera_enabled=False, motion_available=False), set())
    assert "MemStore" not in limited and "Gemma" not in limited
    assert "Speak only English, to everyone, throughout the conversation." in limited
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


def composing(*, motion=True, reactions=(COMPOSES,), cues=("word", "arrive", "leave")):
    return lambda: SessionCaps(motion=motion, camera=False, body_reactions=reactions, performance_cues=cues)


BOO = [dict(skill="peek", target="speaker"), dict(skill="startle", when="word", word="boo", size="large")]


def record_body(outputs):
    calls, original = [], outputs.body_tool

    def body_tool(effect, args, **options):
        calls.append((effect, args, options))
        return original(effect, args, **options)

    outputs.body_tool = body_tool
    return calls


def play_catalog(**options):
    config = GPTConfig(gemma_body=True, conversational_body=True, recorded_moves=True)
    return {t["name"]: t for t in gpt_tools.catalog(config, {"runtime_sleep"}, **options)}


def test_perform_is_added_only_for_a_body_that_composes_and_changes_only_how_it_dances():
    before, after = play_catalog(), play_catalog(composes=True)
    perform, routines, dance = after.pop("perform"), before.pop("dance"), after.pop("dance")
    for tool in after.values():  # the one thing that such a body adds to the others, see test_own_sound.py
        tool["parameters"]["properties"].pop("with_sound", None)
        tool["strict"] = len(tool["parameters"]["required"]) == len(tool["parameters"]["properties"])
    free, bound = before.pop("body_action"), after.pop("body_action")  # which has perform for what the other calls a gesture
    assert set(free["parameters"]["properties"]) == set(bound["parameters"]["properties"])
    assert before == after and "perform" not in before
    assert routines["description"].startswith("Play one silent routine. Start with torso_twist.")  # ``--body-motion plans`` knows nothing else
    assert dance["parameters"]["properties"]["routine"]["enum"] == ["freestyle", *routines["parameters"]["properties"]["routine"]["enum"]]
    name, body = gpt_tools.normalize("dance", dict(routine="freestyle"))
    (step,) = read_performance(body["perform"]).steps
    assert name == "direct_body" and valid_body_args(name, body) and (step.skill, step.size, step.until) == ("groove", "maximum", "stop")
    assert gpt_tools.normalize("dance", dict(routine="level_up"))[1]["performance"] == "level_up"
    assert gpt_tools.catalog(GPTConfig(), set(), composes=True) == []
    Draft202012Validator.check_schema(perform["parameters"])
    assert len(perform["description"]) <= 1024


@pytest.mark.parametrize("cues", [(), ("word",), ("word", "arrive", "leave"), ("beat", "music_stop", "drop")])
def test_perform_offers_only_cues_that_something_reports(cues):
    perform = play_catalog(composes=True, cues=cues)["perform"]
    fields = perform["parameters"]["properties"]
    step, events = fields["steps"]["items"]["properties"], [c for c in cues if c not in ("word", "beat")]
    assert set(step["when"]["enum"]) == {"now", "after", *cues} and set(step["until"]["enum"]) == {"stop", *events}
    assert ("word" in step) == ("word" in cues) and "who" not in step
    assert ("rules" in fields) == ("cancel_on" in fields) == bool(events)
    for line in perform["description"].splitlines()[1:]:
        assert read_performance(json.loads(line.split(": ", 1)[1])).cues <= set(cues)
    Draft202012Validator.check_schema(perform["parameters"])


async def test_a_live_session_is_offered_the_cues_of_its_own_body():
    async with rig(capabilities=composing()) as (provider, _, _):
        step = provider.functions.validators["perform"].schema["properties"]["steps"]["items"]["properties"]
        assert set(step["when"]["enum"]) == {"now", "after", "word", "arrive", "leave"}


def test_the_advertised_examples_and_schema_agree_with_the_contract():
    perform = play_catalog(composes=True)["perform"]
    schema = Draft202012Validator(perform["parameters"])
    examples = [line.split(": ", 1)[1] for line in perform["description"].splitlines()[1:]]
    assert len(examples) == 5
    for line in examples:
        args = json.loads(line)
        assert schema.is_valid(args)
        name, body = gpt_tools.normalize("perform", args)
        assert name == "direct_body" and body.pop("correction") is False and valid_body_args(name, body)
    for seed in range(200):
        plan = random_plan(random.Random(seed))
        assert schema.is_valid(json.loads(json.dumps(plan.data()))), plan


def test_prompt_teaches_performances_and_labels_only_when_the_body_has_them():
    config = GPTConfig(gemma_body=True, conversational_body=True, recorded_moves=True)
    plain = play_instructions(config, set(), functions=play_catalog())
    voice = play_instructions(config, set(), functions=play_catalog(composes=True))
    assert "doing 'inspect'" in voice and "whenever" in voice
    assert "doing 'inspect'" not in plain and "whenever" not in plain and "until somebody says stop" not in plain
    assert "the app listens for this too" in voice and "the app listens for this too" not in plain  # only that body shares its judgment of who is meant
    assert "is for each other" in voice and "is for each other" not in plain


async def test_a_composed_request_reaches_the_body_once_with_a_lease_that_outlasts_it():
    async with rig(capabilities=composing()) as (provider, peer, outputs):
        assert "perform" in provider.media_status["tools"]
        calls = record_body(outputs)
        peer.user("Peek at me, and when you say boo, jump.")
        peer.function("perform", 400, steps=BOO, style="Sneaky", timeout_s=90)
        peer.function("perform", 400, steps=BOO)
        peer.function("move", 400, movement="nod")
        await until(lambda: len(peer.results) == 3, timeout=2)
        assert [r["status"] for r in peer.results] == ["queued", "already_handled", "already_handled"]
        (effect, args, options), = calls
        assert effect.value == "direct_body" and not options.get("playback_turn")
        assert 90 < effect.expires_at - provider.clock() <= 91
        assert args["perform"] == dict(steps=BOO, style="Sneaky", timeout_s=90)
        assert args["instruction"].startswith("Peek toward the speaker; on the word 'boo'")
        assert set(args) == {"purpose", "instruction", "perform"}


async def test_a_faulty_composition_is_explained_so_the_backend_can_repair_it():
    async with rig(capabilities=composing()) as (_, peer, outputs):
        calls = record_body(outputs)
        peer.user("Dance until I say stop and then bow.")
        peer.function("perform", 400, steps=[dict(skill="groove", until="stop"), dict(skill="bow")])
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["status"] == "invalid_or_unavailable"
        assert "step 2 can never start" in peer.results[0]["reason"] and not calls
        peer.function("perform", 400, steps=[dict(skill="groove", for_s=10), dict(skill="bow")])
        await until(lambda: len(peer.results) == 2, timeout=2)
        assert peer.results[1]["accepted"] and len(calls) == 1


async def test_a_superseded_or_unsupported_composition_never_reaches_the_body():
    async with rig(capabilities=composing()) as (_, peer, outputs):
        peer.user("Peek at me.")
        peer.user("Never mind.", 1000, 1500)
        peer.function("perform", 400, steps=BOO)
        await until(lambda: peer.results, timeout=2)
        assert not peer.results[0]["accepted"] and not outputs.effects
    async with rig(capabilities=composing(reactions=())) as (provider, peer, outputs):
        assert "perform" not in provider.media_status["tools"]
        peer.user("Peek at me.")
        peer.function("perform", 400, steps=BOO)
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["status"] == "invalid_or_unavailable" and not outputs.effects


async def test_a_body_that_loses_the_ability_mid_session_refuses_the_plan():
    reactions = [COMPOSES]
    async with rig(capabilities=lambda: composing(reactions=tuple(reactions))()) as (_, peer, outputs):
        reactions.clear()
        peer.user("Peek at me.")
        peer.function("perform", 400, steps=BOO)
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["status"] == "rejected" and "unavailable" in peer.results[0]["result"]
        assert not outputs.effects


async def test_a_correction_replaces_the_running_performance():
    async with rig(capabilities=composing()) as (provider, peer, outputs):
        calls = record_body(outputs)
        peer.user("No, sneeze instead.")
        before = provider.supervisor.snapshot.scope
        peer.function("perform", 400, steps=[dict(skill="sneeze")], correction=True)
        await until(lambda: calls, timeout=2)
        assert calls[0][0].scope != before and "correction" not in calls[0][1]


@pytest.mark.parametrize("steps,seconds", [([dict(skill="still", for_s=1)], None), ([dict(skill="freeze")], None), ([dict(skill="still", for_s=1), dict(skill="hold", hold_s=1)], None),
                                           ([dict(skill="freeze", for_s=10)], 10), ([dict(skill="freeze", until="music_start")], 0)])
async def test_a_still_of_the_voice_is_a_hold_and_to_say_it_once_more_takes_nothing_back(steps, seconds):
    """The voice may ask for a still of one second only. When people say the same once more, that must not take it back, or she would go on moving."""
    async with rig(capabilities=composing(cues=("word", "arrive", "music_start", "music_stop"))) as (provider, peer, outputs):
        calls = record_body(outputs)
        peer.user("I am setting you on the ledge. Would you not budge an inch", 100, 2000)
        peer.delegate("one", 2000)
        peer.user("Please halt for a while", 3700, 4500)
        late_call(peer, "one", "perform", steps=steps)
        await until(lambda: peer.results and calls, timeout=2)
        assert len(calls) == 1
        effect, asked, *_ = calls[0]
        assert peer.results[0]["accepted"] and valid_body_args("direct_body", asked)
        assert ("perform" in asked) == (seconds is not None) != asked.get("hold_across_interruptions", False)
        assert seconds is not None or effect.expires_at - provider.clock() == pytest.approx(20, abs=1)
        assert not seconds or asked["perform"]["steps"][0]["for_s"] == seconds  # whoever counts gets what they have counted


@pytest.mark.parametrize("name,args", [("perform", dict(steps=[dict(skill="still", for_s=1)])), ("body_action", dict(action="stop"))])
async def test_a_second_of_stillness_is_only_that_when_they_have_told_her_to_carry_on_meanwhile(name, args):
    """The voice asks two to six seconds after the words. Its stop is one whenever it comes."""
    async with rig(capabilities=composing()) as (provider, peer, outputs):
        calls = record_body(outputs)
        peer.user("Would you not budge an inch?", 100, 2000)
        peer.delegate("one", 2000)
        peer.user("Alright, carry on.", 3700, 4500)
        late_call(peer, "one", name, **args)
        await until(lambda: peer.results and calls, timeout=2)
        assert calls[0][1].get("hold_across_interruptions", False) == (name == "body_action")


async def test_a_still_that_follows_something_else_in_one_request_waits_for_that():
    async with rig(capabilities=composing(), body_context=lambda _: dict(body="performing")) as (provider, peer, outputs):
        calls = record_body(outputs)
        peer.user("Look left, and then be still for a second.", 100, 2000)
        peer.delegate("one", 2000)
        late_call(peer, "one", "move", movement="look_left")
        late_call(peer, "one", "perform", call_id="second", steps=[dict(skill="still", for_s=1)])
        await until(lambda: len(peer.results) == 2, timeout=2)
        assert len(calls) == 1 and "follows as soon as" in peer.results[1]["result"]


def test_an_unknown_second_voice_cannot_start_a_performance():
    from loopy.providers.gpt_live import _incidental_voice

    speakers = SimpleNamespace(identities=[], spans=(SimpleNamespace(speaker="A", start=0., end=.96),
                                                     SimpleNamespace(speaker="B", start=1.38, end=1.61)))
    wave = dict(purpose="request", instruction="Wave.")
    assert _incidental_voice(speakers, ("direct_body", wave))
    assert not _incidental_voice(speakers, ("direct_body", dict(wave, perform={"rules": []})))


# Whom Loopy is with


def test_a_person_can_be_chosen_only_where_the_body_can_do_it():
    before, after = play_catalog(composes=True), play_catalog(composes=True, people=True)
    follow = after.pop("follow_person")
    assert "follow_person" not in before and {k: v for k, v in before.items() if k != "body_action"} == {k: v for k, v in after.items() if k != "body_action"}
    actions = [set(tools["body_action"]["parameters"]["properties"]["action"]["enum"]) for tools in (before, after)]
    assert actions[0] - actions[1] == {"follow_face"}  # two ways to say one thing would be one too many
    Draft202012Validator.check_schema(follow["parameters"])
    assert set(follow["parameters"]["properties"]["who"]["enum"]) == set(PICKS) and len(follow["description"]) <= 1024
    assert all(who in follow["description"] for who in PICKS)
    config = GPTConfig(gemma_body=True, conversational_body=True)
    plain, voice = (play_instructions(config, set(), functions=tools) for tools in (before, dict(after, follow_person=follow)))
    assert "Whom you look at" not in plain and "you turn towards the voice" in voice and "only after the result says so" in voice
    assert "Never put a name to a face yourself" in plain and "Never put a name to a face yourself" in voice


@pytest.mark.parametrize("args, valid", [
    (dict(who="speaker"), True), (dict(who="left", for_s=60), True), (dict(who="named", name="Ada"), True), (dict(who="named", name=" "), False),
    (dict(who="Ada"), False), (dict(), False), (dict(who="right", for_s=0), False)])
def test_a_choice_of_a_person_is_checked(args, valid):
    functions = gpt_tools.Functions(list(play_catalog(people=True).values()))
    parsed = functions.parse(dict(name="follow_person", arguments=json.dumps(args)))
    assert parsed == (("follow_person", args) if valid else None)


async def test_a_choice_of_a_person_outlasts_what_is_said_next_and_two_voices_and_comes_with_its_receipt():
    """A choice of a person must not be dropped because somebody speaks right after it, or Loopy says that she is turning and is not."""
    calls, two = [], SimpleNamespace(identities=(), spans=tuple(SimpleNamespace(speaker=s, start=0., end=1.) for s in "AB"))

    def follow(who, **more):
        calls.append((who, more))
        return dict(status="rejected", result="Only one person is in view.") if who == "left" else dict(status="set", result="She is with her.")

    async with rig(capabilities=composing(), people_tool=lambda: follow) as (provider, peer, _):
        provider.observations.diarization = SimpleNamespace(recent=lambda *_: two)
        assert "follow_person" in provider.media_status["tools"]
        peer.user("Pick whoever is wearing the hat.")
        peer.delegate("a", 400)
        await until(lambda: provider.functions.requests, timeout=2)
        peer.user(" The kettle is singing.", 3000, 3600)
        await until(lambda: provider.captions, timeout=2)
        for who in ("speaker", "left", "other"):
            peer.function("follow_person", 400, who=who)
        await until(lambda: len(peer.results) == 3, timeout=4)
        assert [who for who, _ in calls] == ["speaker", "left", "other"]
        assert [(r["accepted"], r["result"]) for r in peer.results] == [(True, "She is with her."), (False, "Only one person is in view."), (True, "She is with her.")]


async def test_without_eyes_or_with_the_fixed_plans_nobody_can_be_chosen():
    async with rig(capabilities=composing()) as (provider, peer, _):
        assert "follow_person" not in provider.media_status["tools"]
        peer.user("Follow her.")
        peer.function("follow_person", 400, who="other")
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["status"] == "invalid_or_unavailable"


async def test_a_look_around_reaches_the_body_and_each_picture_says_where_it_was_taken():
    shown = []
    async with rig(lookout=SimpleNamespace(shown=shown.append)) as (provider, peer, outputs):
        calls = record_body(outputs)
        tools = {t["name"]: t for t in peer.session["delegation"]["responses"]["tools"]}
        assert "look_around" in tools and "take a proper look" in peer.session["instructions"]
        peer.user("Scan the whole room before you choose.")
        peer.function("look_around", 400, also="down")
        await until(lambda: calls, timeout=2)
        (effect, args, _), = calls
        assert args["look_around"] == {"also": "down"} and valid_body_args("direct_body", args)
        assert effect.expires_at - provider.clock() > 60  # it ends by itself long before that
        jpeg = b"\xff\xd8"
        plain = provider.observations.publish_video(jpeg)
        provider._frame(plain)
        still = replace(provider.observations.publish_video(jpeg), context="40 degrees left, looking down")
        for _ in range(3):
            provider._frame(still)
        assert shown == [plain, still, still, still]
        told = [e["content"] for e in peer.sent if "The picture you have now" in e.get("content", "")]
        assert len(told) == 1 and "40 degrees left, looking down" in told[0]


async def test_what_the_voice_has_picked_is_looked_for_in_the_picture_it_was_picked_in(monkeypatch):
    picked = []
    keepsake = Keepsake(gaze=lambda x, y: (0., 0.))
    keepsake.look(0., np.zeros((720, 1280, 3), np.uint8), ())
    lookout = SimpleNamespace(shown=lambda frame: None, chosen=lambda name, frames: picked.append((name, frames)))
    async with rig(lookout=lookout, keepsake=keepsake) as (provider, peer, _):
        then = provider.observations.publish_video(b"\xff\xd8")
        provider._frame(then)
        peer.user("The pen cup is my favourite.")
        await asyncio.sleep(PICKED_S + .1)
        now = provider.observations.publish_video(b"\xff\xd8")  # the head has turned on meanwhile
        provider._frame(now)
        peer.function("keep_in_mind", 400, action="thing", called="pen cup", x=300, y=600)
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["accepted"] and picked == [("pen cup", [then, now])]
        assert keepsake.things[0].name == "pen cup"  # it is known at once, roughly
        monkeypatch.setattr(provider, "view", SimpleNamespace())
        assert provider._keep_in_mind("thing", "red ball", 300, 600, mobile=True)["accepted"]
        assert len(picked) == 1 and not keepsake.things[1].placed  # what is held or moves has no place to look for


async def test_a_thing_that_nobody_can_point_at_is_hearsay_unless_she_spoke_of_it_first(monkeypatch):
    keepsake, talk = Keepsake(gaze=lambda x, y: (0., 0.)), TalkNotes()
    keepsake.look(0., np.zeros((720, 1280, 3), np.uint8), ())
    for who, words in (("Loopy", "The green bottle has the best seat in here."), ("voice 1", "And my father mended the old globe beside it."), ("Loopy", "He mended the globe, too?")):
        talk.hear(time.monotonic(), words, who, words)
    async with rig(lookout=SimpleNamespace(shown=lambda frame: None, chosen=lambda *_: None), keepsake=keepsake, talk=talk) as (provider, peer, _):
        monkeypatch.setattr(provider, "view", SimpleNamespace())
        kept = {name: provider._keep_in_mind("thing", name, **more)["result"] for name, more in (
            ("old globe", {}), ("small green bottle near the door", {}), ("red mug", dict(x=300, y=600)), ("pen", dict(mobile=True)))}
        assert [name for name, told in kept.items() if told == HEARSAY] == ["old globe"] == [t.name for t in keepsake.things if t.told]
        keepsake.found(time.monotonic(), "red lantern", 30., 5.)
        assert provider._keep_in_mind("thing", "Asha's handmade lantern")["result"] == "kept"  # the search has just shown her that one
        monkeypatch.setattr(provider, "view", None)  # as with a body that plans
        assert provider._keep_in_mind("thing", "piano")["result"] == "kept"


@pytest.mark.parametrize("called,said,shown", [
    ("Asha's red mug from her brother", ["This is my mug, the red one. It was a present from my brother."], True),  # she had it before her, and the helper gave no place
    ("music box", ["Look at my music box!"], True), ("red cup", ["Loopy, ये मेरा लाल कप है।"], True), ("red cup", ["ये मेरा लाल कप है।", "मेरी माँ का पियानो वहाँ है।"], False),
    ("piano under the window", ["This is Tobias.", "This is nice. A fine piano, there under the window."], False), ("clock", ["My grandmother's clock stands out in the hall."], False)])
def test_a_thing_that_somebody_shows_her_is_not_hearsay(called, said, shown):
    """"This is my mug" was kept as something she had not seen, because the helper does not always say where in the picture it is."""
    talk = TalkNotes()
    for words in said:
        talk.hear(time.monotonic(), words, "voice 1", words)
    assert was_shown(talk, called) is shown and not was_shown(None, called)


def test_a_pose_can_be_held_with_every_part_of_it_named():
    """"Freeze! Hold that pose for ten seconds" was refused on the robot, because such a hold leaves nothing to move, and came four seconds later."""
    whole = list(KEEP)
    name, body = gpt_tools.normalize("perform", dict(steps=[dict(skill="hold", for_s=10)], keep=whole))
    assert name == "direct_body" and body["perform"]["steps"][0]["skill"] == "hold" and not body["perform"].get("keep")
    with pytest.raises(ValueError, match="nothing to move"):
        gpt_tools.normalize("perform", dict(steps=[dict(skill="nod")], keep=whole))


def test_a_body_that_composes_is_not_offered_the_gesture_that_it_refuses():
    plain, composing_ = (play_catalog(composes=composes)["body_action"]["parameters"]["properties"] for composes in (False, True))
    assert "gesture" in plain["action"]["enum"]
    assert "gesture" not in composing_["action"]["enum"] and set(plain["action"]["enum"]) - {"gesture"} == set(composing_["action"]["enum"])


def test_only_a_body_that_hears_its_own_words_offers_to_wait():
    waits = lambda **options: {n for n, t in play_catalog(**options).items() if "with_sound" in t["parameters"]["properties"]}  # noqa: E731
    assert waits() == waits(composes=True, cues=("arrive",)) == set()
    assert waits(composes=True) == {"move", "body_action", "dance", "perform"}
    for composes in (False, True):
        told = gpt_tools.delegation(list(play_catalog(composes=composes).values()))["responses"]["instructions"]
        assert ("with_sound" in told) == composes
        kept = {t["name"]: t for t in gpt_tools.catalog(GPTConfig(), set(), keepsake=True, composes=composes)}["keep_in_mind"]
        assert ("only been told of" in kept["description"]) == composes  # with plans nothing is kept as hearsay
        assert ("Nothing is open" in told) == composes  # without a word from the backend GPT-Live went on talking and asked it every 2.7 s
    config = GPTConfig(gemma_body=True, conversational_body=True, recorded_moves=True)
    assert "name the sound" in play_instructions(config, set(), functions=play_catalog(composes=True))
    assert "name the sound" not in play_instructions(config, set(), functions=play_catalog())


async def test_the_voice_can_ask_for_a_laugh_together_with_its_own():
    async with rig(capabilities=composing()) as (provider, peer, outputs):
        calls = record_body(outputs)
        peer.user("What about laughing?")
        peer.function("perform", 400, steps=[dict(skill="laugh")], timeout_s=30, with_sound="laugh")
        await until(lambda: peer.results, timeout=2)
        (effect, args, _), = calls
        assert args["perform"]["steps"] == [dict(skill="laugh")] and args["with_sound"] == "laugh"
        wait = SOUND_WAIT_S + AHEAD_S
        assert 30 + wait < effect.expires_at - provider.clock() <= 31 + wait  # the longest wait takes nothing from it


def test_the_wait_is_the_same_for_the_prompt_the_tool_and_the_body():
    assert SOUND_WAIT_S == 5 and "five seconds" in play_functions.SOUNDS
    assert "or after 5 s" in play_catalog(composes=True)["dance"]["parameters"]["properties"]["with_sound"]["description"]

"""Asked about her battery, the Wi-Fi or whether something hurts, she tells what the app knows, and not a number that she has made up."""

import asyncio
import time
from datetime import datetime, timedelta

import pytest

from loopy.providers import gpt_tools
from loopy.providers.gpt_context import APPEND_BYTES
from loopy.providers.gpt_live import GPTConfig
from loopy.providers.outside import message
from loopy.runtime.own_body import ABOUT, NO_BATTERY, TELL, OwnBody

NOW = datetime(2026, 5, 4, 12, 30).astimezone()
WELL = dict(motion_fault=None, health_fault=None, local_fault=None, camera_fault=None, robot_link=dict(state="connected", microphone="fresh"), body_orders=dict(late=0), motion_recovery=dict(faults=0))
DAEMON = dict(backend_status=dict(control_loop_stats=dict(mean_control_loop_frequency=49.0)))


def body(status=WELL, read=lambda path: dict(temperature=31.4) if path.endswith("imu") else DAEMON, minutes=14, **how):
    return OwnBody(lambda: status, read, lambda: NOW - timedelta(minutes=minutes), today=lambda: NOW, **how)


async def told(b, about="everything"):
    found = await b.run("own_body", dict(about=about))
    assert found["status"] == "found" and found["tell"] == TELL and TELL in message("own_body", found)  # what is too long for one piece loses that first
    return found["text"]


async def test_on_a_good_day():
    for about, says in (("everything", "Nothing hurts and everything answers. I've been awake for 14 minutes."), ("battery", NO_BATTERY), ("warmth", "It's 31 degrees Celsius inside me."),
                        ("motors", "My motors keep their pace."), ("senses", "I see well enough. I hear everything."), ("hat", "I can't feel whether I've got a hat on."), ("awake", "I've been awake for 14 minutes.")):
        assert await told(body(), about) == says
    assert (said := await told(body(), "wifi")).startswith("I haven't lost my body") and "which is quick" in said


@pytest.mark.parametrize("wrong, about, says, hurts", [
    (dict(motion_fault="robot_health_unavailable"), "motors", "isn't listening to me", True), (dict(camera_fault="gone"), "senses", "I can't see", True),
    (dict(robot_link=dict(microphone="stale")), "senses", "hardly hear", True), (dict(body_orders=dict(late=9)), "motors", "late 9 times", True),
    (dict(motion_recovery=dict(faults=1)), "wifi", "taken my body once", False), (dict(motion_recovery=dict(faults=3)), "wifi", "3 times so far", False),
    (dict(hat=dict(state="on", battery=88)), "hat", "a hat on. The little sensor in it has 88 percent", None), (dict(hat=dict(state="unknown", battery=None)), "hat", "can't tell whether", None)])
async def test_what_is_wrong_is_said(wrong, about, says, hurts):
    b = body(WELL | wrong)
    assert says in await told(b, about) and (says in await told(b)) == (hurts is not None) and ("Nothing hurts" in await told(b)) == (not hurts)


async def test_everything_at_once_still_fits():
    bad = WELL | dict(motion_fault="x", camera_fault="y", robot_link=dict(microphone="stale"), body_orders=dict(late=99), motion_recovery=dict(faults=12))
    found = await body(bad, minutes=500).run("own_body", dict(about="everything"))
    assert len(message("own_body", found).encode()) <= APPEND_BYTES and "isn't listening" in message("own_body", found)


@pytest.mark.parametrize("answer", [None, {}, dict(temperature=None), dict(temperature=float("nan")), dict(temperature=-40), "nonsense", dict(backend_status="?"), OSError])
async def test_a_body_that_tells_nothing_sensible_gets_no_number(answer):
    def read(path):
        if answer is OSError:
            raise OSError
        return answer
    b = body(read=read)
    assert await told(b, "warmth") == "I can't feel how warm I am just now." and await told(b, "motors") == "I can't feel my motors just now."
    assert ("can't tell how quick" in await told(b, "wifi")) == (answer is OSError)


async def test_nobody_waits_long_for_a_body_that_does_not_answer(monkeypatch):
    monkeypatch.setattr("loopy.runtime.own_body.READS_S", .05)
    began = time.monotonic()
    said = await told(body(read=lambda path: time.sleep(.4)), "wifi")
    assert time.monotonic() - began < .3 and "can't tell how quick" in said
    assert "can't feel how warm" in await told(body(read=None), "warmth")  # nor does anything ask in a simulator
    await asyncio.sleep(.4)


@pytest.mark.parametrize("minutes, span", [(0, "less than a minute."), (1, "1 minute."), (60, "1 hour."), (125, "2 hours and 5 minutes.")])
async def test_how_long_she_has_been_awake(minutes, span):
    assert await told(body(minutes=minutes), "awake") == f"I've been awake for {span}"


def test_she_is_asked_only_for_what_she_can_tell():
    tool = next(t for t in gpt_tools.catalog(GPTConfig(), (), body=True) if t["name"] == "own_body")
    assert tuple(tool["parameters"]["properties"]["about"]["enum"]) == ABOUT and all(hasattr(OwnBody, f"_{about}") for about in ABOUT)


def test_only_who_has_one_is_told_of_it():
    from loopy.prompts.play import play_instructions
    config, names = GPTConfig(gemma_body=True, conversational_body=True, will="on"), {"runtime_sleep"}
    off, on = ({t["name"]: t for t in gpt_tools.catalog(config, names, composes=True, **how)} for how in ({}, dict(body=True)))
    assert on.keys() - off.keys() == {"own_body"} and all(off[n] == on[n] for n in off)
    without, with_it = (play_instructions(config, names, functions=set(those), notes=True) for those in (off, on))
    assert "Your own body:" not in without and "make up no number" in with_it and "how your body is doing" in with_it


async def test_the_answer_goes_to_her_by_itself():
    from tests.test_gpt_live import rig, until
    from tests.test_outside import composing
    from tests.test_outside import told as heard
    async with rig(own_body=body(), capabilities=composing()) as (provider, peer, _):
        assert "own_body" in provider.media_status["tools"]
        peer.user("Is there any soup left in your battery?")
        peer.function("own_body", 400, about="battery")
        await until(lambda: heard(peer), timeout=3)
        assert peer.results[-1]["status"] == "pending" and "feeling for it" in peer.results[-1]["result"]
        assert heard(peer) == [dict(about="own_body", status="found", text=NO_BATTERY, tell=TELL)]

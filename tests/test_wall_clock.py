"""The time of day: how it is written, and when GPT-Live is told of it."""
import asyncio
import json
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import numpy as np
import pytest

from loopy.contracts import wall
from loopy.contracts.situation import freeze
from loopy.prompts.character import HELLOS
from loopy.prompts.play import greeting
from loopy.providers import gpt_live
from loopy.providers.gpt_live import GPTConfig
from loopy.runtime import runtime
from loopy.runtime.arguments import parser, validate_args
from loopy.runtime.tools import runtime_tools
from tests.test_gpt_live import rig
from tests.test_play_tools import composing

VOICE = (np.sin(np.arange(320) / 3) * 6000).astype("<i2").tobytes()


@pytest.fixture
def zone(monkeypatch):
    def set_to(name):
        monkeypatch.setenv("TZ", name)
        time.tzset()
    yield set_to
    monkeypatch.undo()
    time.tzset()
    wall.pretend("")


@pytest.mark.parametrize("place, moment, words", [
    ("America/Los_Angeles", "2026-12-26T00:03", "12:03 AM, Saturday, 26 December 2026 (2026-12-26T00:03:00-08:00)"),
    ("America/Los_Angeles", "2026-12-25T23:58", "11:58 PM, Friday, 25 December 2026 (2026-12-25T23:58:00-08:00)"),
    ("America/Los_Angeles", "2027-07-04T13:11", "1:11 PM, Sunday, 4 July 2027 (2027-07-04T13:11:00-07:00)"),
    ("America/Los_Angeles", "2026-12-26T09:00+01:00", "12:00 AM, Saturday, 26 December 2026 (2026-12-26T00:00:00-08:00)"),
    ("Asia/Kathmandu", "2026-12-26T12:00", "12:00 PM, Saturday, 26 December 2026 (2026-12-26T12:00:00+05:45)"),  # its zone has no letters
])
def test_the_time_is_written_for_people_and_exactly_in_this_computers_zone(zone, place, moment, words):
    zone(place)
    wall.pretend(moment)
    assert wall.exact(wall.wall()) == words


def test_a_pretended_time_passes_as_fast_as_it_is_told_to_also_over_the_change_to_summer(zone, monkeypatch):
    zone("America/Los_Angeles")
    since = time.monotonic()
    monkeypatch.setattr(wall.time, "monotonic", lambda: since)
    wall.pretend("2027-03-14T01:55 x10")
    monkeypatch.setattr(wall.time, "monotonic", lambda: since + 60)
    assert wall.short(wall.wall()) == "3:05 AM, Sunday" and wall.wall().utcoffset() == timedelta(hours=-7)
    wall.pretend("")
    assert abs(wall.wall() - datetime.now().astimezone()) < timedelta(seconds=5)


def test_only_the_simulator_pretends():
    args = ["--host", "127.0.0.2", "--pretend-time", "2026-12-26T23:58 x10"]
    with pytest.raises(ValueError, match="pretend-time"):
        validate_args(parser().parse_args(args))
    validate_args(parser().parse_args([*args[2:], "--mode", "simulator"]))


class Day:
    """A connection, the clock on the wall, and what the voice was told of it."""

    def __init__(self, provider, peer, now):
        self.provider, self.peer, self.now, self.shown, self.read = provider, peer, now, None, 0

    async def later(self, seconds, *, speaks=False):
        self.now[0] += seconds
        self.shown += timedelta(seconds=seconds)
        if speaks:
            self.provider.offer_audio(VOICE)
            assert self.peer.pull(640)
        return await self.told()

    async def told(self):
        await asyncio.sleep(.08)
        new, self.read = self.peer.sent[self.read:], len(self.peer.sent)
        for event in new:
            self.peer.emit(event["type"].split(".")[1] + ".appended", client_event_id=event["event_id"])
        await asyncio.sleep(.03)
        assert all(e["type"] == "session.thinking.append" for e in new if "clock" in e["content"].lower())  # quiet, and never an invitation to speak
        return [e["content"] for e in new if "clock" in e["content"].lower()]


@asynccontextmanager
async def day(monkeypatch, begins, **options):
    now = [100.]
    shown = [datetime.fromisoformat(begins)]
    for module in (gpt_live, runtime):
        monkeypatch.setattr(module, "wall", lambda: one.shown if one else shown[0])
    one = None
    async with rig(clock=lambda: now[0], capabilities=composing(), **options) as (provider, peer, _):
        one = Day(provider, peer, now)
        one.shown = shown[0]
        yield one


async def test_the_voice_gets_all_of_the_time_after_its_hello_and_then_a_word_every_five_minutes(monkeypatch):
    async with day(monkeypatch, "2026-12-26T23:51:00-08:00") as d:
        assert await d.later(5) == []  # she says hello first, and that is not to be a good evening every time
        assert await d.later(6) == ["[APP NOTES] The clock says 11:51 PM, Saturday, 26 December 2026 (2026-12-26T23:51:11-08:00). Loopy has been awake since 11:51 PM, Saturday."]
        assert await d.later(290) == []
        assert await d.later(20) == ['{"clock":"11:56 PM, Saturday"}']
        assert await d.later(310) == ['{"clock":"12:01 AM, Sunday"}']


async def test_whoever_speaks_brings_the_time_with_them_unless_it_was_told_within_the_minute(monkeypatch):
    async with day(monkeypatch, "2026-12-26T09:06:00-08:00") as d:
        assert [t.startswith("[APP NOTES] The clock says 9:06 AM") for t in await d.later(1, speaks=True)] == [True]
        assert await d.later(50, speaks=True) == []
        assert await d.later(20, speaks=True) == ['{"clock":"9:07 AM, Saturday"}']
        assert await d.later(200) == []


async def test_updates_that_find_no_silence_do_not_queue_up(monkeypatch):
    async with day(monkeypatch, "2026-12-26T09:00:00-08:00") as d:
        await d.later(11)
        d.provider.outputs.speech_pending = True  # she is telling a very long story
        assert [await d.later(400) for _ in range(4)] == [[]] * 4
        d.provider.outputs.speech_pending = False
        assert await d.told() == ['{"clock":"9:26 AM, Saturday"}']


@pytest.mark.parametrize("to", ["2026-12-26T12:30:00-08:00", "2026-12-26T06:00:00-08:00", "2026-12-26T10:00:20-07:00"])
async def test_a_clock_that_is_put_forward_or_back_is_told_at_once(monkeypatch, to):
    async with day(monkeypatch, "2026-12-26T09:00:00-08:00") as d:
        await d.later(11)
        d.shown = datetime.fromisoformat(to)
        assert await d.later(1) == [f'{{"clock":"{wall.short(d.shown)}"}}']


async def test_after_a_compaction_the_voice_gets_all_of_the_time_again(monkeypatch):
    from loopy.providers.talk_notes import TalkNotes
    async with day(monkeypatch, "2026-12-26T09:00:00-08:00", talk=TalkNotes()) as d:
        await d.later(11)
        await d.later(1200)
        for share in (.91, .1):
            d.peer.emit("usage.updated", usage=dict(seconds=60), context_window=dict(usage_ratio=share))
        text, = await d.later(30)
        assert re.search(r"9:20 AM, Saturday, 26 December 2026 .*awake since 9:00 AM", text)


async def test_the_body_that_follows_plans_is_told_no_time():
    now = [100.]
    async with rig(clock=lambda: now[0]) as (provider, peer, _):
        now[0] += 400
        provider.offer_audio(VOICE)
        assert peer.pull(640)
        await asyncio.sleep(.1)
        assert not [e for e in peer.sent if "clock" in e.get("content", "").lower()] and "The time:" not in peer.session["instructions"]


@pytest.mark.parametrize("composes, date", [(True, "2026-12-26"), (False, "2026-12-27")])
async def test_what_was_saved_this_evening_was_saved_today_and_plans_reads_what_it_always_did(zone, composes, date):
    zone("America/Los_Angeles")
    evening = datetime.fromisoformat("2026-12-26T18:41:00-08:00").timestamp() * 1000
    report = dict(id="a", source="user_report", text="The tomatoes are planted.", createdAt=evening)
    memory = dict(records=[report])
    async with rig(extra_tools=runtime_tools(False, True), situation=lambda: freeze("db", dict(memory=memory)),
                   **(dict(capabilities=composing()) if composes else {})) as (provider, peer, _):
        assert provider._known_reports[0]["date"] == date and date in str(peer.session["input"])
        memory["records"] = [report, dict(report, id="b", text="The key is next door.")]
        provider._next_notebook = 0
        provider.enqueue_context(json.dumps(dict(operation="memory_search", status="found", matches=[report])), provenance="memory_receipt:1", response=False)
        await asyncio.sleep(.1)
        told = [e["content"] for e in peer.sent if '"date"' in e.get("content", "")]
        assert len(told) == 2 and all(f'"date":"{date}"' in text for text in told)


@pytest.mark.parametrize("moment, part", [("2026-12-26T23:16", "night"), ("2026-12-26T08:07", "morning")])
def test_the_new_character_says_hello_by_the_same_clock(zone, moment, part):
    zone("America/Los_Angeles")
    wall.pretend(moment)
    hellos = [greeting(GPTConfig(character="new", talk=("a run", wake))) for wake in range(len(HELLOS))]
    assert [part in hello and "Saturday" in hello for hello in hellos].count(True) == 1

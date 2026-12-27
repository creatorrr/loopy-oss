"""The line reader answers the newest question about each line, and neither its death nor its silence holds anything up."""

import asyncio
import sys
import textwrap
import time

import pytest

from loopy.judgment.lines import LineReader, asked

FAKE = textwrap.dedent('''
    import json, sys, time
    print(json.dumps({"names": [["loopy", "joke"], ["room", "joke"], ["room", "ask"]], "device": "cpu"}), flush=True)
    for line in sys.stdin:
        ask = json.loads(line)
        if "die" in ask["texts"][0]: sys.exit(1)
        if "stall" in ask["texts"][0]: time.sleep(60)
        time.sleep(.05)
        print(json.dumps({"id": ask["id"], "p": [[float(t.startswith("loopy")), .25, .5 if t.endswith("...") else .75] for t in ask["texts"]]}), flush=True)
''')


@pytest.fixture
def reader(tmp_path):
    (tmp_path / "fake.py").write_text(FAKE)
    return LineReader("", "", command=[sys.executable, "-I", "-u", str(tmp_path / "fake.py")])


async def until(ready, seconds=6.):
    async with asyncio.timeout(seconds):
        while not ready():
            await asyncio.sleep(.01)


async def answers(reader, seconds=3.):
    found, end = [], time.monotonic() + seconds
    while not found and time.monotonic() < end:
        await asyncio.sleep(.01)
        found = reader.answers()
    return found


def test_a_line_is_asked_about_as_it_was_learned():
    assert asked(False, "Hey Loopy", False) == "room: Hey Loopy ..."
    assert asked(True, "Hey you.", True) == "loopy: Hey you."
    assert asked(False, "", False) == "room: ..."


def test_only_the_newest_words_of_a_line_are_read(reader):
    async def session():
        await reader.start()
        await until(lambda: reader.fault is None)
        reader.ask("a", own=False, words="Guess", over=False)
        await asyncio.sleep(.02)  # this one is being read now
        for words in ("Guess what", "Guess what I", "Guess what I did"):
            reader.ask("a", own=False, words=words, over=False)
        reader.ask("b", own=True, words="No idea.", over=True)
        assert await answers(reader) == [("a", dict(joke=.25, ask=.5))]
        assert await answers(reader) == [("a", dict(joke=.25, ask=.5)), ("b", dict(joke=1.))]
        assert reader.answers() == [] and reader.status()["ms"]["p50"] >= 50
        reader.ask("c", own=False, words="", over=False)
        assert not reader.waiting
        await reader.close()

    asyncio.run(session())


def test_what_is_being_read_when_everything_is_forgotten_is_never_told(reader):
    async def session():
        assert reader.ask("a", own=False, words="Hello", over=True) is False  # it has not started
        await reader.start()
        await until(lambda: reader.fault is None)
        assert reader.ask("a", own=False, words="Hello", over=True)
        await asyncio.sleep(.02)
        era = reader.era
        reader.forget()
        assert reader.ask("a", own=False, words="Goodbye", over=False) and reader.era == era + 1
        assert await answers(reader) == [("a", dict(joke=.25, ask=.5))] and reader.answers() == []
        await reader.close()

    asyncio.run(session())


@pytest.mark.parametrize("how", ["die", "stall"])
def test_a_dead_or_stalled_worker_is_replaced_and_asking_never_waits(reader, how):
    async def session():
        reader.ANSWER_S = .3
        await reader.start()
        await until(lambda: reader.fault is None)
        reader.ask("a", own=False, words=how, over=False)
        for _ in range(100):
            await asyncio.sleep(.01)
            began = time.perf_counter()
            reader.ask("a", own=False, words=how if reader.fault is None and reader.process else "fine", over=False)
            assert time.perf_counter() - began < .01
            if reader.fault:
                break
        assert reader.fault and reader.answers() == []
        await until(lambda: reader.fault is None)
        reader.ask("b", own=False, words="Still there?", over=True)
        assert await answers(reader) == [("b", dict(joke=.25, ask=.75))]
        await reader.close()

    asyncio.run(session())


def test_a_model_that_cannot_start_is_tried_again_and_holds_nothing_up(tmp_path):
    async def session():
        reader = LineReader("", "", command=[sys.executable, "-c", "print('{}')"])
        await reader.start()
        reader.ask("a", own=False, words="Hello", over=True)
        assert reader.fault and not reader.waiting and reader.answers() == []
        await until(lambda: reader.fault == "KeyError")
        (tmp_path / "fake.py").write_text(FAKE)
        reader.command = [sys.executable, "-I", "-u", str(tmp_path / "fake.py")]
        await until(lambda: reader.fault is None)
        await reader.close()
        assert reader.process is None

    asyncio.run(session())

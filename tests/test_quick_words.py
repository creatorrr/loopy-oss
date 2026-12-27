"""Quick words tell the newest state of each line, never Loopy's own, and neither their death nor their silence holds the microphone up."""

import asyncio
import sys
import textwrap
import time

import numpy as np
import pytest

from loopy.sound.words import QuickWords
from loopy.sound.words_worker import LOOK, MISHEARD, OWN, QUIET, RATE, VOICE, Listener

FRAME = b"\1\0" * 320
# It hears a word in every voiced frame. A frame of twos kills it and one of threes makes it stall.
FAKE = textwrap.dedent('''
    import json, struct, sys, time
    head, words, key = struct.Struct("<cdI"), [], 1
    print(json.dumps({"ready": True}), flush=True)
    while data := sys.stdin.buffer.read(head.size):
        kind, at, size = head.unpack(data)
        sound = sys.stdin.buffer.read(size)
        if sound[:1] == b"\\2": sys.exit(1)
        if sound[:1] == b"\\3": time.sleep(60)
        lines = []
        if kind == b"f": words, key = [], key + 1
        if kind == b"v":
            words.append(f"w{len(words)}")
            lines = [[key, at, " ".join(words), False, at]]
        elif words:
            lines, words, key = [[key, at, " ".join(words), True, at]], [], key + 1
        print(json.dumps(dict(at=at, n=int(kind != b"f"), looks=len(lines), ms=1., lines=lines)), flush=True)
''')


@pytest.fixture
def words(tmp_path):
    (tmp_path / "fake.py").write_text(FAKE)
    return QuickWords("python", "", command=[sys.executable, "-I", "-u", str(tmp_path / "fake.py")], late_s=0.3, loop_s=0.6)


async def until(true, seconds=5.0):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        await asyncio.sleep(0.01)
    assert true()


def session(body):
    def run(words):
        async def go():
            await words.start()
            try:
                await until(lambda: words.fault is None)
                await body(words)
            finally:
                await words.close()

        asyncio.run(go())

    return run


def test_it_starts_behind_play_and_has_no_words_until_then(words):
    async def go():
        began = time.perf_counter()
        await words.start()
        words.hear(FRAME, 1.0)
        assert time.perf_counter() - began < 0.05 and words.fault and words.lines() == []
        await words.close()

    asyncio.run(go())


def test_a_line_grows_and_ends_and_its_times_are_the_rooms(words):
    @session
    async def body(words):
        voice = [True]
        words.speaking = lambda now: voice[0]
        words.hear(FRAME, 10.0)
        words.hear(FRAME, 10.02)
        await until(lambda: words.lines() and words.lines()[-1].words == "w0 w1")
        first = words.lines()[-1]
        assert not first.over and first.ended == pytest.approx(10.02 - 0.3)
        voice[0] = False
        words.hear(FRAME, 10.04)
        await until(lambda: words.lines()[-1].over)
        voice[0] = True
        words.hear(FRAME, 12.0)
        await until(lambda: len(words.lines()) == 2)
        assert words.lines()[0].key == first.key != words.lines()[1].key
        assert words.status()["fault"] is None and words.status()["ms"]["p50"] == 1.0

    body(words)


def test_its_own_voice_is_not_read_until_the_echo_has_gone(words):
    words.played(np.ones(1600) / 2, 5.0, 1600)  # a second of it, back at the microphone from 5.6 on
    words.played(np.zeros(1600), 6.0, 1600)
    assert [words._own(at) for at in (5.5, 5.6, 6.5, 6.9, 7.0)] == [False, True, True, True, False]
    words.hush(5.2)
    assert [words._own(at) for at in (5.6, 6.1, 6.2)] == [True, True, False]
    words.played(np.ones(1600) / 2, 9.0, 1600)
    words.hush(8.0)
    assert not words._own(9.8)


@pytest.mark.parametrize("over_me", [False, True])
def test_a_guest_who_talks_over_it_is_read_only_if_asked(over_me):
    kinds = []
    words = QuickWords("python", "", speaking=lambda now: now > 5.8, over_me=over_me, loop_s=0.6)
    words._send = lambda kind, at, pcm: kinds.append(kind) or True
    words.played(np.ones(1600) / 2, 5.0, 1600)
    for at in (5.0, 5.7, 6.0, 7.5):
        words.hear(FRAME, at)
    assert kinds == ([QUIET, QUIET, VOICE, VOICE] if over_me else [QUIET, OWN, OWN, VOICE])


def test_waking_forgets_what_was_said_before(words):
    @session
    async def body(words):
        words.hear(FRAME, 10.0)
        await until(words.lines)
        words.hear(FRAME, 10.02)
        words.forget(10.5)
        assert words.lines() == []
        words.hear(FRAME, 11.0)
        await until(words.lines)
        assert [line.words for line in words.lines()] == ["w0"]

    body(words)


@pytest.mark.parametrize("how", [b"\2", b"\3"])
def test_a_dead_or_stalled_worker_is_replaced_and_hearing_never_waits(words, how):
    words.STALE_S = 0.3

    @session
    async def body(words):
        words.hear(FRAME, 1.0)
        await until(words.lines)
        key = words.lines()[0].key
        words.hear(how * 640, 1.02)
        for i in range(500):
            began = time.perf_counter()
            words.hear(FRAME, 1.04 + i / 50)
            assert time.perf_counter() - began < 0.01
            if words.fault:
                break
            await asyncio.sleep(0.01)
        assert words.fault and words.lines()[0].over
        await until(lambda: words.fault is None)
        words.hear(FRAME, 20.0)
        await until(lambda: len(words.lines()) == 2)
        assert words.lines()[1].key != key and words.lines()[1].words == "w0"

    body(words)


def test_frames_are_dropped_when_nobody_reads_them(words):
    words.BEHIND = 1 << 12

    @session
    async def body(words):
        for i in range(6000):  # a pipe holds a megabyte on some machines
            words.hear(b"\3" * 640, i / 50)
        assert words.lost > 1000

    body(words)


class Pieces:
    """A reader that is told what it hears: {look: word}."""

    def __init__(self, script):
        self.script, self.frame, self.said, self.took, self.unfinished = script, 0, [], 0, 0.0

    def forget(self):
        self.said, self.rest = [], 0

    def read(self, sound):
        self.took += len(sound)
        self.rest += len(sound)
        looks, self.rest = self.rest // LOOK, self.rest % LOOK
        for _ in range(looks):
            if self.frame in self.script:
                self.said.append((self.script[self.frame], self.frame))
            self.frame += 1
        return looks

    def words(self):
        return [[w, look, look] for w, look in self.said]


def heard(listener, kinds):
    """Everything the listener tells while the frames arrive one by one."""
    told = []
    for i, kind in enumerate(kinds):
        told += [(line[0], line[2], line[3]) for line in listener.hear([(kind, i * 0.02, FRAME)])[1]]
    return told


def test_a_pause_ends_a_line_even_where_the_room_goes_on():
    listener = Listener(Pieces({2: "Hey", 4: "Lopey", 40: "Look"}))
    assert heard(listener, [VOICE] * 200) == [(1, "Hey", False), (1, "Hey Loopy", False), (1, "Hey Loopy", True), (2, "Look", False)]


def test_its_name_is_known_however_it_was_heard():
    assert MISHEARD.sub("Loopy", "Hey Loop, Lupid. lupa Lopey") == "Hey Loopy, Loopy. Loopy Loopy"
    assert MISHEARD.sub("Loopy", "Loop's a loop, Loops and lupus and lupins") == "Loopy's a loop, Loops and lupus and lupins"


def test_silence_is_not_read_and_what_came_just_before_a_voice_is():
    listener = Listener(Pieces({}))
    heard(listener, [QUIET] * 500)
    assert listener.reader.took == 0
    listener.hear([(VOICE, 10.0, FRAME)])
    assert listener.reader.took == pytest.approx((listener.BEFORE_S + 0.02) * RATE, abs=320)


def test_loopys_own_voice_ends_the_line_and_is_not_read():
    listener = Listener(Pieces({1: "Stop"}))
    assert heard(listener, [VOICE] * 10 + [OWN] * 50) == [(1, "Stop", False), (1, "Stop", True)]
    took = listener.reader.took
    listener.hear([(VOICE, 5.0, FRAME)])
    assert listener.reader.took == took + 320  # nothing from before


def test_a_line_is_told_with_when_it_was_said():
    listener = Listener(Pieces({10: "Good", 20: "morning"}))
    told = []
    for i in range(200):
        told += listener.hear([(VOICE, 100 + i * 0.02, FRAME)])[1]
    _, began, words, over, ended = told[-1]
    assert (words, over) == ("Good morning", True)
    assert began == pytest.approx(100 + 11 * 0.08 - listener.BEGAN_S, abs=0.03)
    assert ended == pytest.approx(100 + 21 * 0.08 - listener.ENDED_S, abs=0.03)


def test_a_word_that_probably_goes_on_waits_a_moment():
    listener = Listener(Pieces({1: "Good", 3: "Loop", 5: "hist"}))
    listener.reader.unfinished = 0.9
    assert heard(listener, [VOICE] * 20) == [(1, "Good Loopy", False)]  # its name is told at once
    assert heard(listener, [VOICE] * 4) == []
    assert heard(listener, [VOICE] * 20) == [(1, "Good Loopy hist", False)]

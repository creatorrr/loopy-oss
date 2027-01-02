"""Whoever looks for words gets the time, and whoever has finished gets the answer at once (``--patience``)."""

import asyncio
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.judgment.meant import NOT_OURS
from loopy.judgment.patience import (
    OPEN_S,
    QUIET_S,
    SURE_S,
    Him,
    goes_on,
    how_open,
    pause,
)
from loopy.providers.first_words import MOST_S, FirstWords, Late
from loopy.sound.turns import Turns

LOUD, QUIET = b"\xff\x11" * 480, bytes(960)  # 20 ms at 24 kHz


@pytest.mark.parametrize("words", ["What would a walrus make of it", "the foghorn is on", "did the gulls polish this", "where at sea are the foghorns from", "why the geese whistling?", "the piano nearly floated yeah", "The geese count what I whistle", "Nobody can tell where the anchor is",
                                   "A walrus never asks how wet the boots are", "Up on the mast every gull can wave at me", "what sort of kazoos do geese like", "guess what", "yes they are", "The captain still has to oil it"])
def test_a_sentence_that_may_end_so(words):
    assert how_open(words) == 0


@pytest.mark.parametrize("words", ["So, as a walrus, I, um", "then for example", "that was a", "but if the kazoo gets soggy", "unless the gulls are kind", "aboard the raft I was like", "The canoe leaks and I'm", "No tuba fits below deck so", "up the mast it's uh", "Somebody should row round the",
                                   "It floats because", "the captain juggles with", "If a walrus comes aboard at high tide, then"])
def test_nobody_ends_like_that(words):
    assert how_open(words) == 2


def test_an_um_after_a_whole_sentence_only_trails_off():
    assert [how_open(w) for w in ("Two kazoos and a harp, uh", "um", "", "okay")] == [1, 1, 0, 0]


def test_what_counts_as_going_on():
    assert goes_on("seven barrels", "seven barrels yeah um") == [] and goes_on("seven barrels", "seven barrels are mine") == ["are", "mine"]


def test_how_long_a_quiet_has_to_be():
    plain, half = Him("Here comes the tuba", tune=.97), Him("so for example", tune=.02)
    assert (pause(plain), pause(half)) == (SURE_S, OPEN_S) and pause(plain, "some") == pause(half, "some") == QUIET_S
    assert pause(Him("Here comes the tuba", tune=.1)) == QUIET_S  # the tune alone keeps nobody waiting: half of the plain ends that sound open were ends
    assert QUIET_S < pause(Him("so for example")) < OPEN_S  # nobody tells the tune


# The beginning of a reply, on the way to the loudspeaker.

class Voice:
    """As much of ``GPTLiveProvider`` as ``FirstWords`` touches, with a clock of its own."""

    def __init__(self, mode="on", tune=.97):
        self.now, self.sent, self.out, self.revoked = 100., [], [], []
        self.scene = SimpleNamespace(lines=[], tune=None)
        self.newest = (0., "loopy", 5., (), 0.)
        self._began_at = self._due = self._replied_at = self._last_remote_voice = -1e9
        self._reply, self.captions, self.silent, self.interaction_status, self._utterance_number = "", {}, True, "IDLE", 0
        self._speech_effect = SimpleNamespace(id="speech")
        self.functions = SimpleNamespace(requests={})
        self.supervisor = SimpleNamespace(revoke_effect=self.revoked.append, note_speaking=lambda *_: None, snapshot=SimpleNamespace(scope=None))
        self.tune = SimpleNamespace(of=lambda ended: tune, ask=lambda *_: None, fault=None)
        self.first = FirstWords(self, mode, self.tune)

    def clock(self):
        return self.now

    def judging(self):
        return SimpleNamespace(scene=self.scene, meant=lambda: self.newest)

    def _append(self, kind, content):
        self.sent.append(content)

    def _bring_up(self, content):
        self.sent.append(content)

    _unheard_note = _bring_up

    def _revoke_pcm(self, *_, **__):
        pass

    _source = _revoke_pcm

    def _current(self):
        return True

    def _delta(self, role, value):
        if self.now - self._replied_at > .6:
            self._began_at, self._reply = self.now, ""
        self._replied_at = self.now
        self._reply += value["delta"]
        self.captions["model"] = SimpleNamespace(ident="a")

    def they(self, words, ago=0., new=False):
        """They have said this so far, and the last word of it ended ``ago``."""
        if new or not self.scene.lines:
            self.scene.lines.append(SimpleNamespace(words="", quick=True, began=self.now - ago - 1., worded=-1e9, voiced=-1e9))
        line = self.scene.lines[-1]
        line.words, line.worded, line.voiced = words, self.now - ago, self.now - ago

    def say(self, caption="", seconds=.02, pcm=LOUD):
        """She goes on for so long. What the loudspeaker gets is in ``out`` as (when, piece)."""
        if caption and not self.first.swallows(dict(delta=caption), self.now):
            self._delta("model", dict(delta=caption))
        for _ in range(round(seconds / .02)):
            if pcm is LOUD:
                if self.now - self._replied_at > .6:
                    self._began_at, self._reply = self.now, ""
                self._replied_at = self.now
            self.out += [(self.now, piece) for piece in self.first.take(pcm, 4607 if pcm is LOUD else 0)]
            self.first.tick(self.now)
            self.now += .02

    @property
    def heard(self):
        return sum(piece is LOUD for _, piece in self.out) * .02


def test_after_a_plain_end_she_begins_at_once():
    voice = Voice()
    voice.they("Here comes the tuba", ago=1.8)
    voice.say("Too loud for the gulls.", .4)
    assert voice.heard == pytest.approx(.4) and not voice.first.counts["waited"]


def test_a_reply_to_a_pause_that_is_over_is_never_heard():
    """Half a second after somebody's last word nothing can be an answer to it. They go on, and the voice hears that nobody has heard it."""
    voice = Voice(tune=.3)
    voice.they("Perhaps I", ago=.5)
    voice.say("Then the canoe", .3)
    assert not voice.out
    voice.they("Perhaps I had better", ago=.1)
    voice.say(" sinks—", .2)
    voice.say(seconds=1., pcm=QUIET)
    assert not voice.heard and len(voice.sent) == 1 and "“Then the canoe sinks—”" in voice.sent[0]
    voice.they("Perhaps I had better row there", ago=1.6)
    voice._delta("model", dict(delta="Mind the gulls."))
    voice.say(seconds=.4)
    assert voice.heard == pytest.approx(.4)


def test_what_the_voice_breaks_off_itself_is_not_heard_either():
    """Its words tell of that before its sound does. Here nobody has gone on, but they had spoken so lately that it was no answer."""
    voice = Voice()
    voice.they("The geese will carry you", ago=.7)
    voice.say("Let us hum as", .2)
    voice.say("—", .5)
    voice.say(seconds=.7, pcm=QUIET)
    voice.say("Agreed.", .3)
    assert voice.heard == pytest.approx(.3) and "“Let us hum as—”" in voice.sent[0]
    voice = Voice()
    voice.they("the geese know the way right", ago=.7)
    voice.say("By night, yes—", .2)
    voice.say("though never on land.", .8)
    voice.say(seconds=1., pcm=QUIET)
    assert voice.heard == pytest.approx(1.) and not voice.sent


def test_an_open_sentence_gets_more_time_and_then_the_answer_whole():
    voice = Voice(tune=.02)
    voice.they("so, for example", ago=1.8)
    start = voice.now
    voice.say("Seven barrels?", .5)
    voice.say(seconds=2., pcm=QUIET)
    assert voice.heard == pytest.approx(.5) and voice.out[0][0] - start == pytest.approx(OPEN_S - 1.8, abs=.05)
    assert Voice("some").first.mode == "some"
    voice = Voice("some", tune=.02)
    voice.they("so, for example", ago=1.8)
    voice.say("Seven barrels?", .5)
    assert voice.out[0][0] == pytest.approx(100.)


def test_a_murmur_keeps_her_waiting_and_is_no_reason_to_drop_it():
    voice = Voice()
    voice.they("Here comes the tuba", ago=.5)
    voice.say("It looks hungry.", .2)
    voice.they("Here comes the tuba yeah", ago=0.)
    voice.say(seconds=.1)
    assert not voice.out
    voice.say(seconds=1.6, pcm=QUIET)
    assert voice.heard == pytest.approx(.3) and not voice.sent


def test_nobody_waits_longer_than_that():
    voice = Voice()
    voice.they("well", ago=0.)
    for _ in range(200):
        voice.scene.lines[-1].voiced = voice.now  # a voice goes on and nobody knows its words
        voice.say(seconds=.02)
    assert voice.out[0][0] - 100. == pytest.approx(MOST_S, abs=.05)


def test_her_own_voice_in_the_room_is_nobody_elses():
    voice = Voice()
    voice.they("Here comes the tuba", ago=1.8)
    voice.say("It looks hungry.", .5)
    voice.scene.lines[-1].voiced = voice.now  # the ears take the end of it for somebody's
    voice.say(seconds=.7, pcm=QUIET)
    voice.say("Terribly hungry.", .3)
    assert voice.heard == pytest.approx(.8) and not voice.first.counts["waited"]


def test_what_nobody_has_heard_yet_is_taken_back():
    """The loudspeaker has it for .4 s before it sounds."""
    voice = Voice()
    voice.they("Was the regatta windy", ago=1.8)
    voice.say("Very. We", .2)
    voice.they("Was the regatta windy apart from the", ago=0.)
    voice.first.tick(voice.now)
    assert voice.revoked == ["speech"] and voice.first.counts["taken_back"] == 1
    voice = Voice()
    voice.they("Was the regatta windy", ago=1.8)
    voice.say("Very. We lost a trumpet.", .6)
    voice.they("Was the regatta windy apart from the", ago=0.)
    voice.say(seconds=.3)
    assert not voice.revoked and voice.heard == pytest.approx(.9)  # and what has begun aloud is the voice's own business


def test_a_reply_that_has_waited_ends_with_the_word_when_they_break_in():
    voice = Voice()
    voice.they("Here comes the tuba", ago=.2)
    word = [LOUD] * 15 + [b"\x40\x00" * 480] * 3
    for pcm in itertools.chain(*[word] * 4):
        voice.say(pcm=pcm)
    sounded = len(voice.out)
    assert sounded
    voice.they("Here comes the tuba I built it myself", ago=0.)
    for pcm in word * 3:
        voice.say(pcm=pcm)
    assert voice.out[-1][1] is not LOUD and voice.out[-2][1] is LOUD and len(voice.out) - sounded < 36 and not voice.sent


def test_if_they_had_finished_after_all_she_is_asked_for_the_answer():
    voice = Voice()
    voice.they("Is the walrus aboard", ago=.4)
    voice.say("Not yet.", .2)
    voice.they("Is the walrus aboard tonight", ago=.1)
    voice.say(seconds=.02)
    voice.say(seconds=4., pcm=QUIET)
    assert [("Nobody heard you" in s, "Is the walrus aboard tonight" in s) for s in voice.sent] == [(True, False), (False, True)]


@pytest.mark.parametrize("words", ["Stop.", "Loopy, be quiet.", "Shh.", "Stop talking, please.", "wait."])
def test_whoever_has_told_her_to_stop_is_owed_no_answer(words):
    voice = Voice()
    voice.they("Is the walrus aboard", ago=.4)
    voice.say("Not yet.", .2)
    voice.they(f"Is the walrus aboard. {words}", ago=.1)
    voice.say(seconds=.02)
    voice.say(seconds=4., pcm=QUIET)
    assert not voice.heard and not any("Give it now" in note for note in voice.sent)


def test_a_dash_in_words_that_had_no_floor_ends_nothing():
    """Its words never came by here, and an exception would end the connection."""
    voice = Voice()
    voice.they("Here comes the tuba", ago=.3)
    voice._reply, voice._replied_at, voice._began_at = "Well then—", voice.now, voice.now
    voice.say(seconds=.1)
    voice.say(seconds=1.5, pcm=QUIET)
    voice.say("Looks hungry.", .3)
    assert voice.first.counts["beginnings"] == 2 and voice.heard == pytest.approx(.3)  # half a sentence is no loss


def test_the_next_reply_keeps_its_first_words_however_early_they_came():
    voice = Voice()
    voice.they("Perhaps I", ago=.5)
    voice.say("Then the canoe", .3)
    voice.they("Perhaps I had better row", ago=0.)
    voice.say(seconds=4., pcm=QUIET)
    said, delta = [], voice._delta
    voice._delta = lambda role, value: said.append(value["delta"]) or delta(role, value)
    voice._began_at, voice._replied_at = voice.now, voice.now  # as the provider notes it with the first of the words
    voice.first.swallows(dict(delta="Mind the"), voice.now)
    voice.now += .3
    voice.first.swallows(dict(delta=" gulls."), voice.now)
    voice._replied_at = voice.now
    voice.now += .3
    voice.say(seconds=.3)
    assert said == ["Mind the", " gulls."] and voice.heard == pytest.approx(.3)


def test_somebody_who_is_stuck_is_given_time_and_not_twice():
    voice = Voice(tune=.02)
    voice.they("So as a walrus I uh", ago=1.8)
    voice.say("Then the walrus has already picked the loudest part.", .8)
    voice.say(seconds=1.5, pcm=QUIET)
    assert not voice.heard and "Give them time" in voice.sent[0]
    voice.now += 20.
    voice.they("and it floats because the", ago=1.8, new=True)
    voice.say("Then the walrus has already picked the loudest part.", .8)
    voice.say(seconds=1.5, pcm=QUIET)
    assert voice.heard and len(voice.sent) == 1


@pytest.mark.parametrize("why", ["song", "others", "asked for", "listens", "nobody"])
def test_when_nobody_waits(why):
    voice, caption = Voice(), "Behold the gull."
    voice.they("seven barrels and the", ago=.2)
    if why == "song":
        voice.scene.tune = dict(quiet=None, proven=True)
    elif why == "others":
        voice.newest = (0., next(iter(NOT_OURS)), -5., (), 0.)
    elif why == "asked for":
        voice._due = voice.now + 5
    elif why == "listens":
        caption = "Mm."
    else:
        voice.scene.lines.clear()
    voice.say(caption, .2)
    assert voice.heard == pytest.approx(.2)


def test_silence_in_a_late_reply_is_what_it_catches_up_with():
    late, now = Late([LOUD] * 50 + [QUIET] * 40 + [LOUD] * 50, 0.), 0.
    out = []
    while late.pieces:
        out += late.due(now)
        now += .02
    assert out.count(LOUD) == 100 and out.count(QUIET) == 8


def test_the_tune_is_listened_to_once_and_a_broken_model_is_none(tmp_path):
    tune = Turns(tmp_path / "none.onnx")
    tune.worker.submit(lambda: None).result(20)
    assert tune.fault and tune.model is None
    seen = []
    tune.model = SimpleNamespace(run=lambda _, given: seen.append(given["input_features"].shape) or [np.array([[.7]], np.float32)])
    for k in range(200):
        tune.hear((np.sin(np.arange(320) / 9) * 5000).astype("<i2").tobytes(), 10. + k * .02 + tune.late_s)
    tune.ask(11., 13.), tune.ask(11., 13.)
    tune.worker.submit(lambda: None).result(20)
    assert seen == [(1, 80, 800)] and tune.of(13.) == pytest.approx(.7) and tune.of(12.) is None
    tune.close()


async def test_the_real_voice_drops_the_beginning_and_goes_on():
    """With the provider itself and its peer: with the switch off she would have begun."""
    from tests.test_gemini_runtime import until
    from tests.test_gpt_live import patient_rig
    from tests.test_meant_for_the_voice import Mind, replies, told

    for mode in ("off", "some"):
        mind = Mind()
        async with patient_rig(judging=lambda mind=mind: mind) as (provider, peer, outputs):
            provider._first = FirstWords(provider, mode) if mode != "off" else None
            clock = provider.clock
            line = SimpleNamespace(words="Perhaps I", quick=True, began=clock() - 2, worded=clock(), voiced=clock())
            mind.scene, mind.newest = SimpleNamespace(lines=[line], tune=None), (clock() - 2, "loopy", 5., (), clock())
            asyncio.get_running_loop().call_later(.15, lambda line=line, clock=clock: vars(line).update(words="Perhaps I had better", worded=clock()))
            await replies(peer, "Then the canoe—", seconds=.4)
            assert bool(outputs.spoken) is (mode == "off")
            if mode == "some":
                assert "model" not in provider.captions
                await until(lambda peer=peer: told(peer, "“Then the canoe—”"), timeout=3)
                line.worded = line.voiced = clock() - 2
                await asyncio.sleep(.4)
                await replies(peer, "Mind the gulls.", 3000)
                assert outputs.spoken and provider.captions["model"].text == "Mind the gulls."


async def test_in_company_all_of_the_beginning_waits():
    """What came before it was known whom they meant is the beginning, too."""
    from tests.test_gpt_live import patient_rig
    from tests.test_meant_for_the_voice import Mind, replies

    for more in (True, False):
        mind = Mind()
        async with patient_rig(judging=lambda mind=mind: mind) as (provider, peer, outputs):
            provider._first, now = FirstWords(provider, "some"), provider.clock()
            line = SimpleNamespace(words="Here comes the tuba", quick=True, began=now - 2, worded=now, voiced=now)
            mind.scene, mind.newest = SimpleNamespace(lines=[line], tune=None), (now - 2, "loopy", 5., (), now)
            mind.may = lambda _, provider=provider, now=now: None if provider.clock() - now < .15 else True
            await replies(peer, "It looks hungry.", seconds=.4)
            assert not outputs.spoken and provider._first.state == "waits"
            if more:
                vars(line).update(words="Here comes the tuba and there goes yours", worded=provider.clock())
            for _ in range(160):
                peer.pcm.put_nowait(QUIET)
                await asyncio.sleep(.01)
            loud = sum(np.abs(np.frombuffer(b"".join(map(bytes, spoken(outputs))), "<i2")) > 16) / 24000 if outputs.spoken else 0.
            assert loud == (0. if more else pytest.approx(.4, abs=.05))


async def test_the_real_voice_says_all_of_a_reply_that_has_waited():
    """It goes on for as long as it had waited when the connection has only silence left."""
    from tests.test_gemini_runtime import until
    from tests.test_gpt_live import patient_rig
    from tests.test_meant_for_the_voice import Mind, replies

    mind = Mind()
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        provider._first, now = FirstWords(provider, "some"), provider.clock()
        mind.scene, mind.newest = SimpleNamespace(lines=[SimpleNamespace(words="Here comes the tuba", quick=True, began=now - 2, worded=now, voiced=now)], tune=None), (now - 2, "loopy", 5., (), now)
        await replies(peer, "It looks hungry.", seconds=.8)
        assert not outputs.spoken and provider.captions["model"].text == "It looks hungry."
        for _ in range(180):
            peer.pcm.put_nowait(QUIET)
            await asyncio.sleep(.01)
        await until(lambda: sum(np.abs(np.frombuffer(b"".join(map(bytes, spoken(outputs))), "<i2")) > 16) >= .8 * 24000, timeout=3)


def spoken(outputs):
    return [x if isinstance(x, bytes) else x[-1] for x in outputs.spoken]

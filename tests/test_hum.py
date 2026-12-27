"""Humming on: a few bars of the song that has just ended, in key and in time, in her own voice, until anybody else is to be heard."""

import asyncio
import math

import numpy as np
import pytest

from loopy.contracts.performance import Seen
from loopy.judgment.mind import LiveMind
from loopy.sound import SoundPlayer
from loopy.sound.hum import MAJOR, MINOR, RATE, Hummer
from loopy.sound.room_worker import Room
from loopy.sound.tune import LONGEST, Note, Tune, catch
from loopy.sound.tune import RATE as HEARS
from tests.test_cheers import Playing, always, mistaken
from tests.test_live_mind import Reader
from tests.test_live_play import Eyes
from tests.test_room_ears import NETS, hiss, listen, needs_nets, seen
from tests.test_stream_body import bank, play, virtual  # noqa: F401

needs_hums = pytest.mark.skipif(not Hummer().available, reason="Optional hums.ogg and hums.json are not distributed")

PERIOD = .5
# (pitch, beats) of an old tune in C, four bars that go round
TUNE = [(64, 1), (64, 1), (65, 1), (67, 1), (67, 1), (65, 1), (64, 1), (62, 1), (60, 1), (60, 1), (62, 1), (64, 1), (64, 1.5), (62, .5), (62, 2)]
CHORDS = (48, 55), (48, 55), (48, 55), (43, 55)


def song(beats=48, tune=TUNE, off=0.):
    """A lead with chords under it and a thump on every beat, from beat 0 on."""
    x, at = np.zeros(int(beats * PERIOD * HEARS)), 0.

    def put(at, pitch, seconds, loud, partials):
        t = np.arange(int(seconds * HEARS)) / HEARS
        y = sum(np.sin(2 * np.pi * 440 * 2 ** ((pitch + off - 69) / 12) * k * t) / k ** 1.3 for k in range(1, partials)) * np.exp(-1.5 * t / seconds) * np.minimum(1, t / .01)
        a = int(at * HEARS)
        x[a:a + len(y)] += loud * y[:len(x) - a]
    while at < beats:
        for pitch, long in tune:
            if at < beats:
                put(at * PERIOD, pitch + 12, long * PERIOD, .3, 8)
            at += long
    for beat in range(beats):
        for pitch in CHORDS[beat // 4 % 4]:
            put(beat * PERIOD, pitch, PERIOD, .12, 5)
        t = np.arange(1600) / HEARS
        a = int(beat * PERIOD * HEARS)
        x[a:a + 1600] += (.5 * np.sin(2 * np.pi * 60 * t) * np.exp(-30 * t))[:len(x) - a]
    return x / np.abs(x).max() * .3


def halves(notes):
    return [round(n.pitch) % 12 for n in notes for _ in range(round(2 * n.beats))]


def test_what_is_caught_is_a_piece_of_the_tune_in_time_and_in_key():
    got = catch(song()[-20 * HEARS:], 0., PERIOD)
    line = halves(got.notes[:-1])
    true = [p % 12 for p, long in TUNE for _ in range(round(2 * long))] * 4
    best = max(np.mean([a == b for a, b in zip(line, true[k:], strict=False)]) for k in range(32))
    assert best > .8 and got.plain > .5 and len(line) <= 2 * LONGEST
    assert set(line) <= {0, 2, 4, 5, 7, 9, 11} and (got.home, got.minor) in ((0, False), (7, False), (9, True))
    assert all(n.at * 2 == round(n.at * 2) for n in got.notes) and got.period == PERIOD


def test_a_song_that_is_out_of_tune_is_hummed_as_it_was():
    got = catch(song(off=.3)[-20 * HEARS:], 0., PERIOD)
    assert np.mean([n.pitch % 1 for n in got.notes]) == pytest.approx(.3, abs=.11)


def test_the_key_goes_with_the_song():
    got = catch(song(off=3.)[-20 * HEARS:], 0., PERIOD)
    assert (got.home, got.minor) in ((3, False), (10, False), (0, True))


def test_where_the_tune_is_not_plain_it_keeps_to_the_chord():
    rng, x = np.random.default_rng(3), song(tune=[(48, 4), (55, 4)])
    got = catch(x + rng.normal(0, .05, len(x)), 0., PERIOD)
    assert set(halves(got.notes)) <= {0, 2, 4, 5, 7, 9, 11}
    assert catch(np.zeros(20 * HEARS), 0., PERIOD) is None and catch(song()[:2 * HEARS], 0., PERIOD) is None


def pitches(x):
    """The pitch of one voice, as MIDI counts it, every 20 ms in which it is plain."""
    out = []
    for i in range(0, len(x) - 1200, 480):
        a = x[i:i + 1200] - np.mean(x[i:i + 1200])
        if np.sqrt(np.mean(a * a)) < .02:
            continue
        alike = np.fft.irfft(np.abs(np.fft.rfft(a, 4096)) ** 2)[:300] / (a @ a) * 1200 / np.arange(1200, 900, -1)
        lag = 60 + int(np.argmax(alike[60:]))
        if alike[lag] > .85:
            out.append(69 + 12 * math.log2(RATE / lag / 440))
    return np.array(out)


@pytest.mark.parametrize("home, minor", [(0, False), (3, False), (7, True), (10, True)])
@needs_hums
def test_a_hum_is_in_the_key_of_the_song_and_none_of_hers_was(home, minor):
    scale = {(home + s) % 12 for s in (MINOR if minor else MAJOR)}
    tune = Tune(tuple(Note(at, 1., 60 + home + p) for at, p in enumerate((0, 7, 5, 3 if minor else 4, 7, 5, 2, 0))) + (Note(8, 2., 60 + home),), PERIOD, home, minor, 1.)
    hummer = Hummer(seed=1)

    def share(x):
        found = pitches(x)
        near = np.round(found)
        return np.mean([p % 12 in scale for p in near[abs(found - near) < .35]])
    ours = [share(hummer.hum(tune).samples) for _ in range(5)]
    assert np.mean(ours) > .8 > .75 > np.mean([share(hum.samples) for hum in hummer.hums])


@needs_hums
def test_a_hum_keeps_the_time_of_the_song_and_dies_away_softly():
    tune = Tune(tuple(Note(at, 1., p) for at, p in enumerate((64, 65, 67, 67, 65, 64, 62, 60))) + (Note(8, 2., 60),), PERIOD, 0, False, 1.)
    hummer = Hummer(seed=1)
    for _ in range(6):
        x, first, beat = hummer.hum(tune)
        assert 2.2 < len(x) / RATE < 8 and 0 <= first < 1.2
        assert min(abs(math.log2(beat / PERIOD * k)) for k in (.5, 1., 2.)) < math.log2(1.31)
        assert np.abs(x).max() < .4 and np.abs(x[-200:]).max() < .005 and np.abs(x[:40]).max() < .02
    assert len({hummer.hum(tune).samples.size for _ in range(6)}) > 3  # and it is not always the same one


@needs_nets
def test_the_ears_tell_the_tune_with_the_end_of_the_song_and_keep_nothing_of_it():
    made = pytest.importorskip("body_gym.v70.music").compose("tune-00246", 40)
    x = .09 * 32767 * made.pcm[:14 * HEARS] / np.sqrt(np.mean(made.pcm ** 2))
    room = Room(NETS)
    answers = listen(room, np.concatenate([x + hiss(14, -60), hiss(4, -60)]))
    assert [kind for kind, _ in seen(answers, "music_start", "music_stop")] == ["music_start", "music_stop"]
    (k,) = [k for k, a in enumerate(answers) if "tune" in a]
    at, period, *_, notes = answers[k]["tune"]
    assert "music_stop" in dict(answers[k - 1]["seen"])  # a freeze does not wait for the tune
    assert period == pytest.approx(np.median(np.diff(made.beats)), abs=.03) and len(notes) > 4
    assert not room.song


@needs_nets
@pytest.mark.parametrize("left", [.04, .015])
@needs_hums
def test_her_ears_take_no_hum_of_hers_for_music_or_for_somebody(left):
    assert mistaken([hum.samples * .1 / np.std(hum.samples) for hum in Hummer().hums], left) == []


class Singing(Playing):
    """Ears that hear a song from the first moment on, and tell its tune when it is over."""

    def __init__(self):
        super().__init__()
        self.sung = None

    def tune(self):
        sung, self.sung = self.sung, None
        return sung


async def after_a_song(bank, during, seconds=20.):  # noqa: F811
    ears, mind, eyes, given = Singing(), LiveMind(Reader()), Eyes(), []

    async def film():
        while True:
            eyes.look()
            await asyncio.sleep(1 / 15)
    filming = asyncio.create_task(film())
    async with play(bank, ears=ears, eyes=eyes, mind=mind) as p:
        player, audio = SoundPlayer(), p.host.audio
        player.attach(audio)
        p.body.player, p.body.cheers = player, always(noises=())
        audio.sound_ahead = lambda: 0.
        hum = p.body.hummer.hum
        p.body.hummer.hum = lambda tune: hum(tune)._replace(beat=.66)  # she did not hum it at quite the pace of the song
        offer = player.mixer.offer
        player.mixer.offer = lambda samples, **about: given.append((p.host.clock(), about["name"], about["at"], len(samples))) or offer(samples, **about)

        async def speaker():
            while True:
                await asyncio.sleep(.02)
                if player.mixer.wants_idle():
                    if np.abs(player.mixer.mix(np.zeros(480, np.float32))).max() > 0:
                        player.mixer.mark_admitted(player.mixer.serial, p.host.clock())
        sounding = asyncio.create_task(speaker())
        ears.found.append(Seen("music_start", p.host.clock()))
        await asyncio.sleep(seconds)
        assert not given
        ears.plays, now = False, p.host.clock()
        ears.found.append(Seen("music_stop", now))
        ears.sung = math.floor(now / PERIOD) * PERIOD, Tune(tuple(Note(k, 1., 60. + k) for k in range(8)) + (Note(8, 2., 60.),), PERIOD, 0, False, 1.)
        await during(p, ears, given)
        sounding.cancel()
    filming.cancel()


@needs_hums
def test_she_hums_on_after_a_moment_of_stillness_and_sways_to_it(bank, virtual):  # noqa: F811
    async def session(p, ears, given):
        await asyncio.sleep(1.5)
        assert not given and p.doing == "freeze"
        await p.until(lambda: given, 3.)
        asked, name, at, size = given[0]
        beats = p.body.humming[1].at / PERIOD
        assert p.body.humming[1].period == .66
        assert name == "hum" and at > asked and abs(beats - round(beats)) < 1e-6  # its first beat is where the song's next would have been
        begins = p.host.clock()
        await asyncio.sleep(2.5)
        assert p.doing == "sway"
        rows = p.robot.since(begins + 2.)
        assert np.ptp(rows[:, 0]) > 5
        await p.until(lambda: p.body.humming is None, 12.)
        assert p.host.clock() - begins > size / RATE - .5 and p.body.player.mixer.last_outcome != "yielded"
        await asyncio.sleep(6.)
        assert len(given) == 1 and p.body.run is None and p.body.stream.status(p.host.clock())["stage"] == "rest"  # once, and then it is over
    virtual(after_a_song(bank, session))


@needs_hums
def test_the_song_after_a_hum_is_danced_to_at_once(bank, virtual):  # noqa: F811
    async def session(p, ears, given):
        await p.until(lambda: p.body.humming, 9.)
        await p.until(lambda: not p.body.humming, 12.)
        assert p.body.player.mixer.last_outcome == "played"
        await asyncio.sleep(.1)
        ears.plays = True
        ears.found.append(Seen("music_start", p.host.clock()))
        await p.until(lambda: p.doing in ("groove", "headbang"), .5)  # and not after the rest that follows a request
    virtual(after_a_song(bank, session))


@pytest.mark.parametrize("what", ["a voice", "a stop", "music", "quiet"])
@needs_hums
def test_anything_else_to_be_heard_ends_her_hum_at_once(bank, virtual, what):  # noqa: F811
    async def session(p, ears, given):
        await p.until(lambda: given, 9.)
        await asyncio.sleep(2.)
        mixer = p.body.player.mixer
        assert mixer.snapshot() == ("play", "hum") and p.body.humming
        if what == "a voice":
            ears.talking = True
        elif what == "music":
            ears.plays = True
        else:
            p.policy.offer_words("u:1", {"a stop": "Loopy, stop!", "quiet": "shh, be quiet please"}[what], p.host.clock())
        await asyncio.sleep(.3)
        assert mixer.snapshot()[0] == "idle"
        await asyncio.sleep(.3)
        assert p.body.humming is None and (p.body.run is None or what == "music")
        ears.talking = False
        await asyncio.sleep(6.)
        assert len(given) == 1  # and she does not begin again
    virtual(after_a_song(bank, session))


@pytest.mark.parametrize("why", ["a short song", "a game", "somebody speaks", "at night"])
@needs_hums
def test_she_does_not_hum(bank, virtual, why):  # noqa: F811
    async def session(p, ears, given):
        if why == "a game":
            p.ask(perform=dict(rules=[dict(when="music_start", skill="groove")]))
        ears.talking = why == "somebody speaks"
        p.body.cheers.quiet_until = math.inf if why == "at night" else -math.inf
        await asyncio.sleep(12.)
        assert not given
    virtual(after_a_song(bank, session, 6. if why == "a short song" else 20.))

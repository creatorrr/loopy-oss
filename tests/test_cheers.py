"""Loopy's little noises: on a big moment and on the beat, few of them, never over anybody, and none at night."""

import asyncio
import math
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from loopy.contracts.performance import Seen
from loopy.devices.audio import SOUND_RESERVE_S, AudioBridge
from loopy.devices.media import BufferedPlayback
from loopy.judgment.mind import LiveMind
from loopy.motion.dance import Beat
from loopy.motion.stream_body import TALKED_S
from loopy.sound import SoundPlayer
from loopy.sound.cheers import (
    APART_S,
    LONG_S,
    MANY,
    MOST,
    NOISES,
    QUIET_S,
    Cheers,
    on_the_beat,
)
from loopy.sound.room import Halt
from loopy.sound.room_worker import QUICK_LATE_S, QUICK_LOOP_S, SPEAKER_S, Room
from tests.test_live_play import Ears, Eyes, Reader
from tests.test_room_ears import NETS, add, hiss, needs_nets
from tests.test_stream_body import bank, play, virtual  # noqa: F401

NOON, NIGHT = (lambda: datetime(2026, 12, 26, 12)), (lambda: datetime(2026, 12, 26, 23, 30))


class Song:
    """A song at a beat, danced to from ``begin`` to ``end``, and all that Loopy lets out."""

    def __init__(self, cheers, period=.5):
        self.cheers, self.period, self.out = cheers, period, []

    def goes(self, begin, end, *, drops=(), dances=True, sure=1., **about):
        for now in np.arange(begin, end, .02):
            drop = max((d for d in drops if d <= now), default=-math.inf)
            beat = Beat(self.period * math.ceil(now / self.period), self.period, drop=drop, sure=sure)
            if noise := self.cheers(now, beat if dances else None, dances, **about):
                self.cheers.made(now, noise)
                self.out.append((round(float(now), 2), noise))
        return self.out


def always(**about):
    cheers = Cheers(seed=1, clock=NOON, **about)
    cheers.rng.random = lambda: 0.
    return cheers


def test_a_drop_is_cheered_at_once_and_only_once():
    out = Song(always()).goes(0., 60., drops=(30.,))
    cheer = [(t, n) for t, n in out if t >= 30]
    assert len(cheer) == 1 and cheer[0][0] < 30.1 and cheer[0][1] in NOISES["drop"]


def test_nothing_is_cheered_to_a_beat_that_may_be_over():
    assert not Song(always()).goes(0., 60., drops=(30.,), sure=.4)


def test_a_groove_is_greeted_with_an_ooh_and_a_slow_song_is_not():
    assert [n in NOISES["liked"] for _, n in Song(always()).goes(0., 20.)] == [True]
    assert not Song(always(), period=.9).goes(0., 20.)


def test_there_are_few_of_them_in_a_song_and_in_a_game():
    drops = tuple(np.arange(20., 300., 5.))
    out = Song(always()).goes(0., 300., drops=drops)
    assert len(out) == MOST and min(np.diff([t for t, _ in out])) >= APART_S
    game, at = Song(always()), 0.
    for _ in range(20):  # dancing, a stop, a freeze that works, and on
        game.goes(at, at + 14.)
        game.cheers.hears(Seen("music_stop", at + 14.))
        at += 20.
    times = np.array([t for t, _ in game.out])
    assert all(a != b for (_, a), (_, b) in zip(game.out, game.out[1:], strict=False))
    assert len(times) >= 6 and max(((times >= t) & (times < t + LONG_S)).sum() for t in times) <= MANY


def test_a_freeze_that_worked_is_cheered_when_the_music_goes_on():
    song = Song(always(), period=.9)
    song.goes(0., 20.)
    song.cheers.hears(Seen("music_stop", 20.))
    out = song.goes(24., 40.)
    assert len(out) == 1 and 27 < out[0][0] < 29 and out[0][1] in NOISES["again"]  # once she is back in it, and not on the first beat


def test_a_bow_after_a_song_gets_a_cheer_and_one_without_a_song_does_not():
    song = Song(always(), period=.9)
    song.goes(0., 20.)
    song.cheers.hears(Seen("music_stop", 20.))
    assert not song.goes(20., 22., dances=False)
    out = song.goes(22., 24., dances=False, bows=True)
    assert len(out) == 1 and out[0][1] in NOISES["over"]
    assert not Song(always()).goes(0., 4., dances=False, bows=True)


def test_somebody_who_speaks_is_never_shouted_over():
    song = Song(always())
    song.goes(0., 10., free=False)
    assert not song.goes(10., 32., drops=(30.,), free=False)
    assert song.goes(30.5, 32., drops=(30.,))[0][1] in NOISES["drop"]  # they have finished, and the moment is not over


def test_the_big_moments_come_before_the_breaks_of_her_own():
    song = Song(always(), period=.9)
    for k in range(10):  # a break every eleven seconds, and later the song comes crashing in
        song.goes(11. * k, 11. * (k + 1), trick=(0, k), drops=(80.,))
    assert [n in NOISES["drop"] for _, n in song.out] == [False, True] or len(song.out) == MOST and any(80 <= t < 81 for t, _ in song.out)


def test_whoever_has_music_on_for_hours_hears_less_and_less_of_her():
    counts = np.zeros(6)
    for seed in range(8):
        cheers, at = Cheers(seed=seed, clock=NOON), 0.
        for _ in range(18):
            song = Song(cheers)
            for k in range(16):
                song.goes(at + 12. * k, at + 12. * (k + 1), trick=(at, k), drops=(at + 60., at + 130.))
            for t, _ in song.out:
                counts[min(5, int(t // 600))] += 1 / 8
            at += 192.
            cheers.hears(Seen("music_stop", at))
            at += 8.
    assert 4 < counts[0] and counts[2:].mean() < .75 * counts[0] and 2 < counts[2:].min()


@pytest.mark.parametrize("words", ["Shh!", "please be quiet", "Loopy, no more noises", "keep it down a bit", "stop humming", "the baby is asleep", "Chup karo",
                                   "Quiet!", "you're too loud", "stop making that noise", "Don't make noise.", "never hum again", "no more shouting, please"])
def test_after_somebody_has_asked_for_quiet_there_is_none(words):
    cheers = always()
    cheers.told(0., 1, words, ours=False)
    assert not Song(cheers).goes(0., 60., drops=(30.,))
    cheers.told(60., 2, "okay, you can be loud again")
    assert Song(cheers).goes(61., 100., drops=(90.,))
    assert QUIET_S > 600


@pytest.mark.parametrize("words", ["please don't stop humming", "why are you so quiet", "there is no sound", "what a quiet evening"])
def test_not_every_word_about_noise_silences_her(words):
    cheers = always()
    cheers.told(0., 1, words)
    assert Song(cheers).goes(0., 60., drops=(30.,))


def test_she_hums_on_only_after_a_song_that_she_has_danced_to_its_end():
    danced, stopped, short = Song(always()), Song(always()), Song(always())
    danced.goes(0., 20.)
    stopped.goes(0., 20.)
    stopped.goes(20., 30., dances=False)  # somebody has told her to stop, and the song goes on
    short.goes(0., 10.)
    for song, end in ((danced, 20.), (stopped, 30.), (short, 10.)):
        song.cheers.hears(Seen("music_stop", end))
    assert danced.cheers.hums(21.) and not danced.cheers.hums(21.1)  # and thinks about it once
    assert not stopped.cheers.hums(31.) and not short.cheers.hums(11.)


def test_a_break_in_the_dance_may_get_one():
    song = Song(always(), period=.9)
    assert not song.goes(0., 20.) and song.goes(20., 20.4, trick=(0, 2))[0][1] in NOISES["trick"]
    assert len(song.goes(20.4, 60., trick=(0, 2))) == 1


def test_at_night_there_is_none():
    cheers = Cheers(seed=1, clock=NIGHT)
    assert not Song(cheers).goes(0., 60., drops=(30.,))


def test_told_that_she_has_won_she_is_pleased_once():
    cheers = always()
    for text in ("okay", "okay you", "okay you win", "okay you win this time"):
        cheers.told(1., 1, text)
    assert cheers(1.1, None, False, free=False) is None  # they are still speaking
    assert cheers(2.5, None, False) in NOISES["won"] and cheers(2.6, None, False) is None
    cheers.told(3., 2, "well done", ours=False)  # to somebody else
    assert cheers(3.1, None, False) is None


@pytest.mark.parametrize("words", ["You won't be coming with us.", "you won\u2019t believe it", "Did you win?", "If you win, I'll cry.", "You did it again, and that hurt.", "I don't think you did it", "you got me worried"])
def test_what_only_sounds_like_praise_gets_no_yay(words):
    cheers, line = always(), ""
    for word in words.split():
        cheers.told(1., 1, line := f"{line} {word}".strip())
    assert cheers(2.5, None, False) is None


def test_the_beat_that_can_still_be_reached():
    assert on_the_beat(Beat(10., .5), 9.) == 10. and on_the_beat(Beat(10., .5), 10.) == 10.
    assert on_the_beat(Beat(10., .5), 10.1) == 10.5 and on_the_beat(Beat(10., .5), 11.) == 11.


class Media:
    """A loudspeaker that keeps what it is given, and when."""

    def __init__(self):
        self.given = []

    def get_input_audio_samplerate(self):
        return 16000

    def get_output_audio_samplerate(self):
        return 16000

    def push_audio_sample(self, sample):
        self.given.append((time.monotonic(), np.array(sample)))


needs_cheers = pytest.mark.skipif(not SoundPlayer().cheers.entries, reason="Optional synthetic cheers are not distributed (assets/sound/cheers)")


def test_missing_cheers_leave_the_standard_player_available(tmp_path, monkeypatch):
    monkeypatch.setattr("loopy.sound.player.CHEERS", tmp_path)
    player = SoundPlayer()
    assert player.library.entries and not player.cheers.entries
    assert not player.cheer("hey", None)


@needs_cheers
async def test_a_shout_lands_on_its_beat_with_its_loud_syllable():
    audio = AudioBridge(Media(), SimpleNamespace(energy=0, expression=None))
    heard, player = [], SoundPlayer()
    audio.room_listener = lambda samples, at, rate: heard.append((at, np.array(samples)))
    audio.sound_permitted, audio.sound_idle = lambda effect: True, lambda: True
    player.attach(audio)
    take = player.cheers.by_name["woohoo"]["takes"]
    player.cheers.preload()  # which the app does as it starts
    task = asyncio.create_task(audio.playback())
    try:
        beat = time.monotonic() + .7
        assert player.cheer("woohoo", SimpleNamespace(start_before=None), at=beat)
        while player.mixer.snapshot()[0] != "idle":
            await asyncio.sleep(.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    begins = next(at + np.flatnonzero(np.abs(x) > .01)[0] / 16000 for at, x in heard if np.abs(x).max() > .01)
    # From one take to the next the loud syllable comes at another moment. One of them has to fit.
    assert min(abs(begins + t["accent"] - .02 - beat) for t in take) < .04
    assert .3 < max(np.abs(x).max() for _, x in heard) <= .81
    assert audio.sounded[0] == pytest.approx(begins, abs=.06) and not audio.sounding(audio.sounded[1]) and audio.sounding(audio.sounded[1] - .1)


@needs_cheers
def test_a_cheer_with_her_bow_is_softer_than_one_in_the_music():
    given, player = [], SoundPlayer()
    player.gate.rng = SimpleNamespace(choice=lambda takes: takes[0])
    player.mixer.offer = lambda samples, **about: given.append(np.abs(samples).max()) or True
    for at in (10., None):
        player._last.clear()
        player.cheer("yay", None, at=at)
    assert .4 < given[1] / given[0] < .7


@needs_cheers
def test_no_take_comes_twice_running_and_none_at_all_when_sounds_are_muted():
    given, player = [], SoundPlayer()
    player.mixer.offer = lambda samples, **about: given.append(len(samples)) or True
    for _ in range(12):
        assert player.cheer("woohoo", None, at=1.)
    assert all(a != b for a, b in zip(given, given[1:], strict=False)) and len(set(given)) == 3
    player.gate.muted = True
    assert not player.cheer("woohoo", None, at=1.)


def test_a_noise_that_somebody_cuts_short_dies_away_within_a_frame():
    mixer, silence = SoundPlayer().mixer, np.zeros(480, np.float32)
    for cut in ("voice", "fade"):
        mixer.eligible_fn = lambda: True
        assert mixer.offer(np.full(24000, .5, np.float32), name="hum", delay_s=0.)
        assert np.abs(mixer.mix(silence)).min() == .5
        if cut == "fade":
            mixer.fade()
        mixer.eligible_fn = lambda cut=cut: cut == "fade"
        assert mixer.wants_idle()
        last = mixer.mix(silence)
        assert last[0] > .45 and last[-1] < .01 and mixer.snapshot()[0] == "idle"  # and not with a click


@needs_cheers
async def test_a_beat_that_has_passed_is_not_shouted_after():
    audio, player = AudioBridge(Media(), SimpleNamespace(energy=0, expression=None)), SoundPlayer()
    audio.sound_permitted, audio.sound_idle = lambda effect: True, lambda: True
    player.attach(audio)
    assert player.cheer("hey", SimpleNamespace(start_before=None), at=time.monotonic() - 1.)
    player.mixer.mix(np.zeros(480, np.float32))
    assert player.mixer.snapshot()[0] == "idle" and player.mixer.last_outcome == "missed_its_beat"


def test_a_sound_of_the_app_is_given_just_ahead_and_speech_after_it_gets_all_its_reserve():
    pytest.importorskip("gi")
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)
    now, buffers = [1_000_000_000], []
    media = Media()
    media.audio = SimpleNamespace(_appsrc=SimpleNamespace(get_current_running_time=lambda: now[0], emit=lambda _, b: buffers.append(b) or Gst.FlowReturn.OK))
    media.get_output_channels = lambda: 1
    speaker, piece = BufferedPlayback(media, lead_ms=800), np.full(320, .2, np.float32)
    assert speaker.ahead(SOUND_RESERVE_S) == pytest.approx(SOUND_RESERVE_S)
    assert speaker.push(piece, SOUND_RESERVE_S) == pytest.approx(SOUND_RESERVE_S)
    now[0] += 20_000_000
    assert speaker.ahead(SOUND_RESERVE_S) == speaker.push(piece, SOUND_RESERVE_S) == pytest.approx(SOUND_RESERVE_S)
    assert speaker.ahead() == speaker.push(piece) == pytest.approx(.8)  # as if nothing had sounded before


class Playing(Ears):
    """Ears that hear a song from the first moment on, until it is over."""

    speaker_s, reports = .31, ("music_start", "music_stop", "drop")

    def __init__(self, period=.5):
        super().__init__()
        self.period, self.plays, self.fell = period, True, -math.inf

    def beat(self, now):
        return Beat(self.period * math.ceil(now / self.period), self.period, (.5,) * 8, 0., self.fell) if self.plays else None


async def dance_with_noises(bank, during):  # noqa: F811
    """A song with somebody there, and what the player was given: (name, when it was asked, when it is to be heard)."""
    ears, mind, given = Playing(), LiveMind(Reader()), []

    async def film(eyes):
        while True:
            eyes.look()
            await asyncio.sleep(1 / 15)
    eyes = Eyes()
    filming = asyncio.create_task(film(eyes))
    async with play(bank, ears=ears, eyes=eyes, mind=mind) as p:
        audio, player = p.host.audio, SoundPlayer()
        player.attach(audio)
        p.body.player = player

        def cheer(name, effect, at=None):
            given.append((name, p.host.clock(), at))
            player.mixer.last_outcome = "played"
            return True
        player.cheer = cheer
        player.cheers.by_name = dict.fromkeys(name for names in NOISES.values() for name in names)
        p.body.cheers = always(noises=tuple(player.cheers.by_name))
        ears.found.append(Seen("music_start", p.host.clock()))
        await during(p, ears, given)
    filming.cancel()
    return given


def test_the_body_shouts_on_the_beat_of_the_room_and_never_while_she_speaks(bank, virtual):  # noqa: F811
    async def session(p, ears, given):
        await asyncio.sleep(8.)
        assert [name in NOISES["liked"] for name, *_ in given] == [True]
        await asyncio.sleep(APART_S)
        p.say(*["words"] * 8)
        ears.fell = p.host.clock()
        await asyncio.sleep(2.5)
        assert len(given) == 1  # she speaks herself
        await asyncio.sleep(3.)
        ears.fell = p.host.clock()
        await asyncio.sleep(1.)
        assert len(given) == 1  # and it may have been "I'm so sorry"
        await asyncio.sleep(TALKED_S)
        ears.fell = p.host.clock()
        await asyncio.sleep(1.)
        assert len(given) == 2 and given[-1][0] in NOISES["drop"]
        for _, asked, at in given:
            beats = (at + ears.speaker_s) / ears.period
            assert .2 < at - asked < 1. and abs(beats - round(beats)) < 1e-6
    virtual(dance_with_noises(bank, session))


def test_a_noise_that_never_came_does_not_count_and_is_not_told(bank, virtual):  # noqa: F811
    async def session(p, ears, given):
        told, p.policy.lookout = [], SimpleNamespace(tell=lambda content, scope, *, response: told.append((content["note"], response)), anew=lambda **_: None, close=lambda: None)
        cheer = p.body.player.cheer

        def missed(*a, **k):
            done = cheer(*a, **k)
            p.body.player.mixer.last_outcome = "missed_its_beat"
            return done
        p.body.player.cheer = missed
        await asyncio.sleep(8.)
        assert len(given) == 1 and not told and not p.body.cheers.times
        p.body.player.cheer, ears.fell = cheer, p.host.clock()
        await asyncio.sleep(1.)
        assert len(given) == 2 and len(told) == 1 and "shout" in told[0][0] and told[0][1] is False and len(p.body.cheers.times) == 1
        assert not any(f" {name}" in told[0][0].lower() for name in p.body.player.cheers.by_name)  # or the voice says it again
        p.policy.lookout = None
    virtual(dance_with_noises(bank, session))


def test_a_song_is_nobody_who_speaks_and_her_head_dances_on_under_a_noise(bank, virtual):  # noqa: F811
    async def session(p, ears, given):
        await asyncio.sleep(8.)
        body, audio, env, now = p.body, p.host.audio, p.motion.expression.env, p.host.clock
        for _ in range(50):  # it is loud, and sung
            env.note_mic_rms(now(), .2, False)
            ears.talking = True
            await asyncio.sleep(.02)
        assert env.is_listening(now()) and body.hears_talk(now()) is False and audio.sound_idle()
        audio.sounded, audio.speaker_voiced = (now(), now() + 1.), True  # a noise of the app's own
        await asyncio.sleep(.9)
        assert body._mine(now()) and body.stream.hush < .01
        audio.speaker_voiced = False
        watcher = body.mind.judge.read.watcher
        watcher.talking = "a", 0.  # somebody who can be told apart from the song
        assert body.hears_talk(now()) and not audio.sound_idle()
        watcher.talking = None
        p.say(*["words"] * 6)
        await asyncio.sleep(1.5)
        assert body.stream.hush > .5  # for her own words it does not
        ears.plays = False
        ears.found.append(Seen("music_stop", now()))
        await asyncio.sleep(3.)
        assert body.hears_talk(now())
    virtual(dance_with_noises(bank, session))


def test_between_what_somebody_says_to_her_and_her_answer_she_keeps_quiet():
    """"Loopy, my grandmother died this morning", said into the music, and a second later she let out a "ha"."""
    cheers = always()
    Song(cheers).goes(0., 30.)
    cheers.told(30., 1, "Loopy, my grandmother died this morning.")
    assert not Song(cheers).goes(30., 38., drops=(30.5, 36.))
    cheers.told(50., 2, "Shall we eat?", ours=False)  # to somebody else
    assert Song(cheers).goes(51., 52., drops=(51.,))


def test_a_noise_for_a_song_does_not_fall_into_the_silence_after_it(bank, virtual):  # noqa: F811
    async def session(p, ears, given):
        await asyncio.sleep(3.)
        cut, p.body.player.mixer.fade = [], lambda: cut.append(1)
        await asyncio.sleep(1.)
        assert not cut
        ears.plays = False
        ears.found.append(Seen("music_stop", p.host.clock()))
        await asyncio.sleep(.1)
        assert cut
    virtual(dance_with_noises(bank, session))


@pytest.mark.parametrize("why", ["somebody is sad", "a stop that only her ear has heard", "she is held"])
def test_a_body_that_is_to_be_still_and_company_that_is_sad_get_no_shout(bank, virtual, why):  # noqa: F811
    async def session(p, ears, given):
        await asyncio.sleep(8. + APART_S)
        assert len(given) == 1
        feel, now = p.body.mind.judge.read.watcher.feel, p.host.clock()
        if why == "somebody is sad":
            feel.grief_until = feel.t + 5.
        elif why == "she is held":
            p.policy.hold_until = now + 5.
        else:
            heard = [Halt(now - .25, "stop", False)]
            ears.stops = lambda: [heard.pop()] if heard else []
        cut, p.body.player.mixer.fade = [], lambda: cut.append(1)
        p.body.offered, p.body.player.mixer.last_outcome = ("hey", "a hey"), "queued"
        ears.fell = now
        for sequence in range(1000, 1050):
            p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=sequence, captured_at=p.host.clock()))
            await asyncio.sleep(.02)
        assert len(given) == 1 and cut  # and one that was on its way is called back
        p.body.offered = None
    virtual(dance_with_noises(bank, session))


def test_the_diarizer_does_not_take_her_noises_for_somebody():
    from loopy.perception.diarization import Diarization

    now = [10.]
    host = SimpleNamespace(hub=SimpleNamespace(), outputs=SimpleNamespace(speech_audible=False), audio=AudioBridge(Media(), SimpleNamespace(energy=0, expression=None)), clock=lambda: now[0])
    diarization = Diarization.for_host(host)
    host.audio.sounded = 10., 11.
    assert diarization.echo()
    now[0] = 11.5
    assert not diarization.echo()


def mistaken(sounds, left):
    """What her ears make of these sounds of hers, one after the other in a quiet room, when ``left`` is the share that comes back into her
    microphone: (when, what) for everything that somebody else might have done."""
    x = np.concatenate([part for y in sounds for part in (y, np.zeros(9600))])
    x = 32767 * resample_poly(x, 2, 3)
    x = x[:len(x) // 320 * 320]
    room, out = Room(NETS, QUICK_LATE_S, QUICK_LOOP_S), []
    mic = add(hiss(len(x) / 16000 + 2, -60), left * x, 1. + SPEAKER_S + QUICK_LATE_S)
    for i in range(len(mic) // 320):
        if 0 <= i - 50 < len(x) // 320:
            room.played(i / 50, x[(i - 50) * 320:(i - 49) * 320], 16000)
        heard = room.hear(i / 50, mic[i * 320:(i + 1) * 320])
        out += [(round(i / 50 - 1, 2), what) for what in (heard["voice"] and "a voice", heard["beat"] and "a beat", heard["stop"] > .85 and "a stop", *heard["seen"]) if what]
    return out


@needs_nets
@pytest.mark.parametrize("left", [.04, .015])
@needs_cheers
def test_her_ears_take_none_of_her_noises_for_a_clap_for_music_or_for_somebody(left):
    """The robot's canceller leaves .005 to .02."""
    player = SoundPlayer()
    assert mistaken([player.cheers.prepared(t["ogg"], primary="joy", name=n) for n, e in player.cheers.by_name.items() for t in e["takes"]], left) == []

"""The room as Play hears it: sudden sounds, music, silence, Loopy's own voice, and a worker that may die."""
import asyncio
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.judgment.live import CERTAIN
from loopy.motion.motion_stream import Beat
from loopy.paths import CHECKOUT_ROOT
from loopy.sound.catalog import library_root
from loopy.sound.hearing import BANDS, HZ, RATE, TICK
from loopy.sound.motors import Expected
from loopy.sound.names import ASK, LAYER, STOP, WINDOW_S, Namer, fetched
from loopy.sound.room import WEIGHTS, Hark, Named, NamerWorker, RoomEars
from loopy.sound.room_worker import (
    FORGET,
    HEADER,
    HUSH,
    LOOP_S,
    MIC,
    MIC_LATE_S,
    MOVED,
    PLAYED,
    QUICK_LATE_S,
    QUICK_LOOP_S,
    Music,
    Own,
    Pitch,
    Room,
    Same,
    Talk,
    Tape,
)
from loopy.sound.stops import LOOK, WORDS, Look, Watch
from tests.test_motion_stream import DT, Robot, reaction

NETS = next((p for p in (WEIGHTS, Path(os.environ.get("LOOPY_EARS", "")), Path.home() / "loopy-gym/live/ears/weights")
             if (p / "room.npz").is_file()), None)
needs_nets = pytest.mark.skipif(NETS is None, reason="ear.npz and room.npz are not installed")
needs_encoder = pytest.mark.skipif(fetched() is None, reason="run python -m loopy.sound.names fetch")
needs_stops = pytest.mark.skipif(not ((WEIGHTS / "stop.npz").is_file() and LOOK.is_file()), reason="The ear for stops is not distributed (assets/sound/stop.npz and stop_look.npz)")
START = 5000.0  # some moment on the writer's clock


def hiss(seconds, level=-55, seed=0):
    return np.random.default_rng(seed).standard_normal(round(seconds * RATE)) * 32768 * 10 ** (level / 20)


def bang(seed=1):
    """A slammed door: everything at once, then a fall over a quarter of a second."""
    t = np.arange(round(0.4 * RATE)) / RATE
    x = np.random.default_rng(seed).standard_normal(len(t))
    x = (x + 6 * np.convolve(x, np.ones(16) / 16, "same")) * np.exp(-t / 0.06)
    return 0.5 * 32767 * x / np.abs(x).max()


def buzz(pitch, seconds, rate=4.0):
    """A voice without words: a pitch in semitones over 100 Hz, and ``rate`` syllables a second."""
    t = np.arange(round(seconds * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(100 * 2 ** (np.interp(t, *pitch) / 12)) / RATE
    x = sum(np.sin(k * phase) / k for k in range(1, 20))
    return 3000 * x * (0.05 + np.sin(np.pi * rate * t) ** 2)


def add(x, y, at):
    a = round(at * RATE)
    x[a:a + len(y)] += y[:len(x) - a]
    return x


def listen(room, x, *, own=None, lost=()):
    """Give a room its frames as Play would, stamped late by the microphone. Answers have times from the start of ``x``."""
    out = []
    for i in range(len(x) // TICK):
        at = START + i / HZ + MIC_LATE_S
        if own is not None:
            room.played(at - LOOP_S, own[i * TICK:(i + 1) * TICK], RATE)
        if not any(a <= i / HZ < z for a, z in lost):
            out.append(room.hear(at, x[i * TICK:(i + 1) * TICK]))
    return out


def seen(answers, *kinds):
    return [(kind, at - START) for a in answers for kind, at in a["seen"] if kind in kinds]


@needs_nets
def test_a_bang_is_told_at_once_with_the_moment_it_happened():
    x = add(hiss(8), bang(), 5.0)
    answers = listen(Room(NETS), x)
    (at,) = [at for _, at in seen(answers, "bang")]
    told = next(a["at"] for a in answers if a["seen"]) - START
    assert at == pytest.approx(5.0, abs=0.03)
    assert told - 5.0 < 0.12


@needs_nets
def test_loopys_own_voice_is_not_the_room_and_does_not_hide_a_bang():
    own = add(np.zeros(12 * RATE), 3 * buzz(([0, 8], [0, 5]), 8), 2.0)
    echo = np.concatenate([np.zeros(round(0.06 * RATE)), own])[:len(own)] * 0.02
    assert not seen(listen(Room(NETS), hiss(12) + echo, own=own), "bang", "clap", "music_start")
    assert [kind for kind, _ in seen(listen(Room(NETS), add(hiss(12) + echo, bang(), 6.0), own=own), "bang")] == ["bang"]


def talk(seconds, lines=4):
    """Loopy's own voice: some of the lines that were spoken for the gym, one after the other."""
    import wave

    folder = Path(os.environ.get("LOOPY_V70_VOICES", ""))
    out = []
    for path in sorted(folder.glob("*.wav"))[::97] if folder.name else ():
        with wave.open(str(path)) as f:
            if f.getframerate() == RATE and f.getnframes() > 2 * RATE:
                out.append(np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(float))
        if len(out) == lines:
            x = np.concatenate(out)[: round(seconds * RATE)]
            return x * 6000 / np.sqrt(np.mean(x[np.abs(x) > 300] ** 2))
    pytest.skip("the gym's voices are not on this computer")


@needs_nets
@pytest.mark.parametrize("late, loop, back", [(MIC_LATE_S, LOOP_S, (.67, .73)), (QUICK_LATE_S, QUICK_LOOP_S, (.40, .467, .52, .57))], ids=["ordinary", "quick"])
def test_loopys_own_voice_is_nobodys_wherever_its_echo_has_been_measured(late, loop, back):
    """``back`` is how long after the time that the SDK gives it is stamped by the microphone. A tenth of a second before it is expected it is a visitor."""
    own = add(np.zeros(12 * RATE), talk(8), 2.0)

    def heard(back):
        room, voices, seen = Room(NETS, late, loop), 0, []
        x = add(hiss(12, -60), .1 * own, back)
        for i in range(len(x) // TICK):
            room.played(START + i / HZ, own[i * TICK:(i + 1) * TICK], RATE)
            answer = room.hear(START + i / HZ, x[i * TICK:(i + 1) * TICK])
            voices, seen = voices + (answer["voice"] is not None), seen + answer["seen"]
        return voices, seen

    assert [heard(at) for at in back] == [(0, [])] * len(back) and heard(loop - .1)[0] > 20


@needs_nets
def test_silence_is_told_once_and_only_after_something():
    assert not seen(listen(Room(NETS), hiss(8)), "silence")
    x = add(hiss(12), buzz(([0, 3], [0, 0]), 3), 1.0)
    (at,) = [at for _, at in seen(listen(Room(NETS), x), "silence")]
    assert at == pytest.approx(4.0 + 2.5, abs=0.4)
    own = add(np.zeros(len(x)), buzz(([0, 3], [0, 0]), 3), 5.0)  # Loopy answers, and nobody goes on
    (at,) = [at for _, at in seen(listen(Room(NETS), x, own=own), "silence")]
    assert at == pytest.approx(8.0 + 2.5, abs=0.4)


def tune(seconds):
    """Sound and beats of a song the gym made, a waltz."""
    song = pytest.importorskip("body_gym.v70.music").compose("tune-00246", 40)
    x = 0.09 * 32767 * song.pcm[: round(seconds * RATE)] / np.sqrt(np.mean(song.pcm**2))
    return x + hiss(len(x) / RATE, -60), song.beats


@needs_nets
def test_the_beat_is_where_the_music_puts_it_and_outlives_lost_sound_and_a_bang():
    (x, beats), bars = tune(14), []
    period = np.median(np.diff(beats))
    answers = listen(Room(NETS), add(x, bang(), 7.3), lost=((9.0, 9.33),))
    assert [kind for kind, _ in seen(answers, "music_start", "music_stop")] == ["music_start"]
    for a in answers:
        if 6 < a["at"] - START < 13:  # then it changes its tempo
            at, gap, heard, build, drop, sure, bar = a["beat"]
            assert gap == pytest.approx(period, abs=0.02)
            assert np.abs(beats - (at - START)).min() < (0.1 if 9.3 < a["at"] - START < 11 else 0.05)  # after a gap it may be a little off for a moment
            assert abs(at - a["at"]) < period and len(heard) == Room.HALVES and 0 <= min(heard) <= max(heard) <= 1
            assert 0 <= build <= 1 and 0 <= sure <= 1 and drop < a["at"]
            bars += [bar - START] if bar else []
    assert len(bars) > 20 and max(np.abs(beats - bar).min() for bar in bars) < 0.1  # it hears that the song counts to three
    music = [Hark(a["at"], *a["room"]).music for a in answers]
    assert max(music[:HZ // 2]) < .5 and min(music[6 * HZ:8 * HZ]) > CERTAIN  # and the judgment is told how certain it is that this is one


def thumps(seconds, every, fill, seed=0):
    """Bright noise at ``fill`` dBFS that gets louder on every beat, as loud guitars out of a small loudspeaker do."""
    x, t = np.diff(hiss(seconds + 1, fill, seed))[:round(seconds * RATE)], np.arange(round(seconds * RATE)) / RATE
    return x * (1 + 4 * np.exp(-(t % every) / .05))


@needs_nets
def test_a_beat_that_anybody_could_count_is_music_though_the_ear_takes_it_for_noise():
    x = np.concatenate([hiss(2), thumps(16, .48, -30), hiss(5)])
    answers = listen(Room(NETS), x)
    (begun,), (over,) = ([at for _, at in seen(answers, kind)] for kind in ("music_start", "music_stop"))
    assert begun < 11 and 17.5 < over < 20
    told = [(i / HZ, a["beat"]) for i, a in enumerate(answers) if a["beat"]]
    assert told[-1][0] < 20
    for at, (beat, period, *_, sure, _) in told[::10]:
        off, beats = (beat - START - 2) / .48, period / .48  # every one or every second one
        assert not 10.5 < at < 18 or sure >= .5 and abs(beats - round(beats)) < .02 and abs(off - round(off)) * .48 < .04


@needs_nets
def test_a_song_goes_on_while_nobody_can_count_it():
    """A roll of the drums may be louder than all of the song before. It is no end, even for ears that have only known the song by its beat."""
    song = np.concatenate([hiss(2), thumps(12, .48, -30), 1.8 * np.diff(hiss(10, -30, seed=3), prepend=0.)])
    known = listen(Room(NETS), np.concatenate([song, hiss(4)]))
    (over,) = [at for _, at in seen(known, "music_stop")]
    assert 23.8 < over < 24.6 and all(a["beat"] for a in known if 14 < a["at"] - START < 23.8)


def test_a_song_is_known_by_its_own_bands_when_it_is_quieter_or_sung_and_nothing_else_passes_for_it():
    bands = -25. - 15 * np.linspace(0, 1, BANDS)
    voice = np.where((np.arange(BANDS) > 3) & (np.arange(BANDS) < 16), -22., -62.)
    hoover = np.interp(np.arange(BANDS), [0, 12, 31], [-27., -14., -28.])  # louder than the song in all of them, but of another colour

    def after(*heard, counted=10):
        """(whether it goes on, whether it is back) after a song with a beat for so many seconds, and after each of these (seconds, bands, music, speech, alone, on)."""
        same, out, beat = Same(), [], SimpleNamespace(on=True, period=50.)
        for seconds, beat.fresh in ((1, False), (counted, True), (0, False)):
            for _ in range(round(seconds * HZ)):
                same(bands, .1, .4, 0., True, beat.fresh, beat)
        for seconds, *what in heard:
            for _ in range(round(seconds * HZ)):
                same(*what, False, beat)
            out.append((same.goes_on, same.back))
        return out

    silence, song = (3, np.full(BANDS, -62.), 0., 0., .5, False), (bands, .1, .4, 0.)
    assert all(goes_on for goes_on, _ in after((2, bands, .05, .75, 0., True), (6, bands - 8, .05, .3, 0., True)))  # sung, and quieter
    assert after((1., voice, .03, .95, 0., True)) == [(False, False)]
    assert after(silence, (.6, *song, False)) == [(False, False), (True, True)]
    for other in ((voice, .03, .95), (hoover, .8, 0.)):
        assert not after(silence, (3, *other, 0., False))[1][1]
    assert after((Same.UNCOUNTED_S - 1, *song, True), (2, *song, True)) == [(True, True), (False, False)]  # nobody dances for ever to what has no beat
    assert after(silence, (3, *song, False), counted=0)[1] == (False, False)


@needs_nets
def test_another_song_that_begins_later_does_not_get_the_tempo_of_the_last_one(monkeypatch):
    monkeypatch.setattr(Music, "KNOWN_S", 8.)
    x = np.concatenate([hiss(2), thumps(12, .48, -30), hiss(11), thumps(14, .62, -30, seed=5)])
    told = [(a["at"] - START, a["beat"]) for a in listen(Room(NETS), x) if a["beat"] and a["at"] - START > 25]
    assert told and all(min(abs(period / .62 - k) for k in (.5, 1, 2)) < .05 for at, (_, period, *_) in told if at > 28.5)
    assert not any(abs(period - .48) < .01 for _, (_, period, *_) in told)


@needs_nets
def test_a_song_that_only_its_beat_gave_away_is_danced_to_again_as_soon_as_it_is_back():
    """Counted anew it took seven seconds, and by then the song was over."""
    x = np.concatenate([hiss(2), thumps(12, .48, -30), hiss(3.5), thumps(8, .48, -30, seed=5), hiss(3)])
    answers = listen(Room(NETS), x)
    assert [kind for kind, _ in seen(answers, "music_start", "music_stop")] == ["music_start", "music_stop"] * 2
    told = [(a["at"] - START, a["beat"]) for a in answers if a["beat"] and 17.5 < a["at"] - START < 25]
    assert told[0][0] < 18.4 and told[-1][0] > 24.9
    for _, (beat, period, *_, sure, _) in told[25::10]:
        off, beats = (beat - START - 17.5) / .48, period / .48
        assert sure >= .5 and abs(beats - round(beats)) < .05 and abs(off - round(off)) * .48 < .08


@needs_nets
def test_a_hoover_after_the_song_is_not_danced_to_for_long():
    """It can be as loud in every band and of the same colour. But nothing in it falls on the beat."""
    song = thumps(12, .48, -30)
    F = np.fft.rfft(song)
    steady = np.fft.irfft(np.abs(F) * np.exp(2j * np.pi * np.random.default_rng(3).random(len(F))), len(song))
    answers = listen(Room(NETS), np.concatenate([hiss(2), song, hiss(3), steady, steady[:8 * RATE]]))
    told = [a["at"] - START - 17 for a in answers if a["beat"] and a["at"] - START > 17]
    assert not told or max(told) < 11  # it went on for as long as the hoover did


def dance(seconds, period):
    """(the poses of a bold dance, one every 20 ms, and the sound of the motors that follow them)"""
    whirr = pytest.importorskip("body_gym.v70.whirr")
    from loopy.motion.dance import Beat as Pulse
    from loopy.motion.dance import Dancer
    dancer, rows = Dancer(), []
    for now in np.arange(0, seconds, 4 * DT):
        dancer.listen(now, Pulse(period * math.ceil(now / period), period), "groove")
        rows.append(dancer.rows(now + DT * np.arange(4)))
    poses = np.concatenate(rows)[: round(seconds * HZ)]
    return poses, whirr.heard(poses, seed=2)


def cut(seconds, gaps=(), after=0.0, dances=True, told=True, own=None):
    """The answers to a song that is cut after ``seconds`` and during ``gaps``, danced to all the time. ``told`` is whether the ears know how the body moves,
    and ``own`` what Loopy says."""
    x, beats = tune(seconds + after)
    t = np.arange(len(x)) / RATE
    for a, b in (*gaps, (seconds, math.inf)):
        x[(t >= a) & (t < b)] = 0
    poses, sound = dance(seconds + after, float(np.median(np.diff(beats))))
    room, motors, out = Room(NETS), Expected(), []
    x = x + hiss(len(x) / RATE, -64) + sound[: len(x)] * dances
    if own is not None:
        x += .05 * np.concatenate([np.zeros(round(.06 * RATE)), own])[:len(x)]
    for i in range(len(x) // TICK):
        if own is not None:
            room.played(START + i / HZ + MIC_LATE_S - LOOP_S, own[i * TICK:(i + 1) * TICK], RATE)
        if told:
            room.moved(START + i / HZ, motors(START + i / HZ, poses[i]))
        out.append(room.hear(START + i / HZ + MIC_LATE_S, x[i * TICK:(i + 1) * TICK]))
    return out


@needs_nets
def test_a_song_that_is_cut_is_over_though_the_motors_of_the_dance_go_on():
    """The body must not dance on to the noise that it makes itself."""
    answers = cut(14, after=9)
    beats = [a["at"] - START for a in answers if a["beat"]]
    assert 0 < max(beats) - 14 < .8  # so soon the body stops to listen
    (over,) = [a["at"] - START for a in answers if any(kind == "music_stop" for kind, _ in a["seen"])]
    assert over < 14 + 2.2
    deaf = [a["at"] - START for a in cut(14, after=9, told=False) if a["beat"]]
    assert max(deaf) > 17  # nobody can tell who does not know how loud the motors are


@needs_nets
@pytest.mark.parametrize("rate", [3., 4.])
def test_a_remark_of_its_own_right_after_the_cut_does_not_bring_the_dance_back(rate):
    """The body had stopped to listen, and danced on under its own "Freeze!" and for some seconds after it, and took that for the song."""
    own = add(np.zeros(20 * RATE), 3 * buzz(([0, 1, 2.5], [2, 9, 0]), 2.5, rate), 12.5).clip(-32767, 32767)
    answers = cut(12, after=8, own=own)
    beats = [a["at"] - START for a in answers if a["beat"]]
    assert 11.9 < max(beats) < 12.8 and [kind for kind, _ in seen(answers, "music_start", "music_stop")] == ["music_start", "music_stop"]


@needs_nets
def test_a_break_in_a_song_stops_the_beat_only_for_as_long():
    answers = cut(20, gaps=((12., 12.8),))
    quiet = [a["at"] - START for a in answers if a["beat"] is None and 6 < a["at"] - START < 19]
    assert 12.2 < min(quiet) < 12.7 and max(quiet) < 13.4


@needs_nets
def test_a_gap_that_a_song_has_again_and_again_does_not_stop_the_dance_each_time():
    """A regularly recurring break should not interrupt each phrase."""
    gaps = [(at, at + .4) for at in np.arange(8., 32., 4.)]
    answers = cut(34, gaps=gaps)
    stops = [any(a["beat"] is None for a in answers if begin < a["at"] - START < end + .3) for begin, end in gaps]
    assert stops[0] and not any(stops[2:])


@needs_nets
def test_a_song_that_comes_back_is_known_at_once_and_the_motors_do_not_bring_it_back():
    answers = cut(24, gaps=((12., 18.),))
    (_, over, again) = [(a["at"] - START, *a["seen"]) for a in answers if any(kind.startswith("music") for kind, _ in a["seen"])]
    assert over[1][0] == "music_stop" and again[1][0] == "music_start" and 18 < again[0] < 18.9


@needs_nets
@pytest.mark.parametrize("every, rings", [(.5, .004), (1., .0125)])
def test_a_clock_that_ticks_after_the_song_is_not_the_song_again(every, rings):
    """In the freeze dance Loopy danced to it for a second or two, again and again, until the next round."""
    x, _ = tune(24)
    x[12 * RATE:] = 0
    tick = 1.4 * hiss(.075, -38, seed=1) * np.exp(-np.arange(1200) / RATE / rings)
    x += hiss(24, -62)
    for at in np.arange(.3, 23.9, every):
        add(x, tick, at)
    assert [kind for kind, _ in seen(listen(Room(NETS), x), "music_start", "music_stop")] == ["music_start", "music_stop"]


@needs_nets
def test_its_own_voice_does_not_end_the_song():
    """Every remark of Loopy's own ended the dance, and with it whatever was to go on until the music stops. The robot turns the room down as it speaks."""
    x, _ = tune(16)
    t = np.arange(len(x)) / RATE
    own = add(np.zeros(len(x)), hiss(3, -12) * (.3 + np.sin(4 * np.pi * t[:3 * RATE]) ** 2), 9.).clip(-32767, 32767)
    room = .2 * x * np.where((t > 9) & (t < 12.1), .35, 1) + .05 * np.concatenate([np.zeros(round(.06 * RATE)), own])[:len(x)]
    answers = listen(Room(NETS), room, own=own)
    assert [kind for kind, _ in seen(answers, "music_start", "music_stop")] == ["music_start"]
    assert all(a["beat"] for a in answers if 9 < a["at"] - START < 12.5)


@needs_nets
@pytest.mark.parametrize("knocks", [True, False])
def test_what_thumps_in_silence_or_goes_on_without_a_beat_is_no_music(knocks):
    x, room = hiss(24) + (0 if knocks else hiss(24, -25)), Room(NETS)
    for i in range(40 * knocks):
        add(x, .5 * bang(), 2 + .5 * i)
    answers = listen(room, x)
    assert not seen(answers, "music_start") and (knocks or not any(a["beat"] and a["beat"][5] >= .5 for a in answers))


def whirr(seconds, level=-50, rate=4.0):
    """Motors that start and stop, or a fan heard through a microphone that opens and shuts."""
    x = np.fft.rfft(hiss(seconds, level)) / np.sqrt(1 + (np.fft.rfftfreq(round(seconds * RATE), 1 / RATE) / 900) ** 2)
    return np.fft.irfft(x, round(seconds * RATE)) * np.clip(3 * np.sin(2 * np.pi * rate * np.arange(round(seconds * RATE)) / RATE), 0, 1) + hiss(seconds, -72, 1)


@needs_nets
def test_a_faint_whirr_is_no_beat_and_a_quiet_song_has_one():
    assert not any(a["beat"] for a in listen(Room(NETS), whirr(10)))
    x, _ = tune(10)
    quiet = [a["beat"] is not None for a in listen(Room(NETS), 10 ** (-22 / 20) * x + hiss(len(x) / RATE, -72))]
    assert any(quiet[: 5 * HZ]) and np.mean(quiet[5 * HZ :]) > 0.9


@needs_nets
def test_in_music_only_what_is_louder_than_its_drums_is_a_bang():
    def told(music):
        x = tune(16)[0] * 0.3 if music else hiss(16)
        for at in (8.0, 9.5, 11.0):
            add(x, 0.5 * bang(int(at)), at)
        room = Room(NETS)
        room.named = lambda v: np.array([v[BANDS:].mean() > 9, 0, 0, 0], float)  # takes every sharp rise for a bang
        return [round(at, 1) for at in (at for _, at in seen(listen(room, add(x, bang(), 13.0)), "bang")) if at > 9]

    assert told(music=True) == [13.0]
    assert told(music=False) == [9.5, 11.0, 13.0]


def test_playback_waits_on_the_tape_until_its_echo_is_due():
    tape, tone = Tape(), np.arange(480.0)
    tape.put(100.0, tone, 24000)
    np.testing.assert_allclose(tape.take(100.0), np.arange(320) * 1.5, atol=1)
    assert not tape.take(100.02).any() and not tape.take(100.0 + tape.LONG / RATE).any()
    tape.put(200.0, np.ones(RATE), RATE)
    tape.hush(200.5)
    assert tape.take(200.4).all() and not tape.take(200.5).any() and not tape.take(200.9).any()
    tape.put(300.0, np.ones(RATE), RATE)
    assert tape.take(300.0).all() and tape.take(300.9).all()  # the frames between were lost
    assert not tape.take(300.5 + tape.LONG / RATE).any()
    tape.put(400.0, np.ones(RATE), RATE)  # said before a sleep, and never heard come back
    tape.put(479.5, 2 * np.ones(TICK), RATE)
    assert not tape.take(480.0).any() and (tape.take(479.5) == 2).all() and not tape.take(480.5).any()


def test_a_voice_has_loudness_pace_and_a_way_up_or_down():
    def say(notes, rate=4.0):
        from loopy.sound.hearing import BANDS, COL, Hearing
        ears, talk, pitch = Hearing(None), Talk(), Pitch()
        x = np.concatenate([hiss(2), buzz(notes, 4, rate) + hiss(4)])
        for i in range(len(x) // TICK):
            row = ears.push(x[i * TICK:(i + 1) * TICK])[0]
            got = talk(i / HZ, 30 * row[COL["outside"]] - 60, float(i >= 2 * HZ), [v[:BANDS] for v in ears.inputs],
                       pitch(x[max(0, (i + 1) * TICK - Pitch.WIN):][:Pitch.WIN]))
        return got

    assert say(([0, 4], [0, 12]))[2] > 2 and say(([0, 4], [12, 0]))[2] < -2 and abs(say(([0, 4], [5, 5]))[2]) < 1
    slow, quick = say(([0, 4], [0, 0]), 2.5)[1], say(([0, 4], [0, 0]), 5.0)[1]
    assert slow == pytest.approx(2.5, abs=0.8) and quick == pytest.approx(5.0, abs=1.2)


@needs_nets
@needs_nets
def test_the_end_of_a_song_is_told_at_once():
    """A dance that goes on into the silence looks deaf."""
    x = np.concatenate([tune(12)[0], hiss(3)])
    answers = listen(Room(NETS), x)
    told = next(a["at"] for a in answers if ("music_stop" in [kind for kind, _ in a["seen"]])) - START
    (at,) = [at for _, at in seen(answers, "music_stop")]
    assert 12 < told < 12.8 and abs(at - 12) < 0.4


@needs_nets
def test_a_build_up_and_a_drop_reach_the_dance_in_play():
    music = pytest.importorskip("body_gym.v70.music")
    for name in music.names("train", 1700)[1500:]:
        song = music.compose(name, 24)
        drop = next((at for (_, kind), (at, then) in zip(song.sections, song.sections[1:], strict=False) if (kind, then) == ("build", "drop") and 8 < at < 18), None)
        if music.compose(name, 4).style == "house" and drop:
            break
    x = 0.09 * 32767 * song.pcm[: round((drop + 3) * RATE)] / np.sqrt(np.mean(song.pcm**2))
    room, ears, robot, tense = Room(NETS), RoomEars(NETS), Robot(), []
    robot.stream.react(0., reaction("groove"))
    for i, answer in enumerate(listen(room, x)):
        ears._take(json.loads(json.dumps(answer)))
        if i % 4 == 0:
            now, at = robot.now, answer["at"] - robot.now
            robot.run(4 * DT, beat=lambda _, late=at: ears.pulse and ears.pulse._replace(at=ears.pulse.at - late, drop=ears.pulse.drop - late))
            tense.append((now + at - START, robot.stream.dancer.tense))
    before = [v for t, v in tense if drop - 0.8 < t < drop]
    assert np.mean(before) > 0.6 and np.mean([v for t, v in tense if 4 < t < drop - 5]) < 0.2
    dancer = robot.stream.dancer
    assert ears.pulse.drop - START == pytest.approx(drop, abs=0.15) and dancer.let_go > 0


def test_the_gym_and_play_hear_with_the_same_code():
    hearing = pytest.importorskip("body_gym.v70.hearing")
    from body_gym.v70 import beat

    from loopy.sound import beat as live_beat
    from loopy.sound import hearing as live
    assert issubclass(hearing.Hearing, live.Hearing) and issubclass(beat.BeatTracker, live_beat.BeatTracker)


@needs_nets
@pytest.mark.parametrize("told", [True, False])
def test_a_sleep_makes_it_a_new_room(told):
    """Music, somebody talking, taps and Loopy's own words from before must not come back after it."""
    room, x = Room(NETS), np.concatenate([tune(12)[0], buzz(([0, 4], [0, 4]), 4) + hiss(4)])
    for at in (12.5, 12.8):
        add(x, 0.3 * bang(), at)
    before = listen(room, x, own=add(np.zeros(len(x)), buzz(([0, 1], [0, 0]), 1), 15.5))
    assert "music_start" in [kind for a in before for kind, _ in a["seen"]]
    later = 1.0 if told else 60.0  # it is told of a wake, and finds out by itself about any other long pause
    if told:
        room.forget()
    quiet = hiss(6, -60)
    after = [room.hear(START + 16 + later + i / HZ + MIC_LATE_S, quiet[i * TICK:(i + 1) * TICK]) for i in range(len(quiet) // TICK)]
    assert not [a for a in after if a["seen"] or a["beat"] or a["taps"] or a["voice"]]


@needs_nets
def test_music_that_goes_on_leaves_no_pile_of_beats():
    room = Room(NETS)
    listen(room, tune(12)[0])
    assert room.beats.predict().size and len(room.beats.marks) <= 1


def test_a_murmur_that_goes_on_leaves_no_pile_of_syllables():
    talk = Talk()
    for i in range(3000):  # it might be speech, and has no pitch
        talk(i / HZ, -20, 0.6, [np.full(BANDS, -35.0 + 10 * np.sin(i / 2))] * 2, (0.1, 0))
    assert 0 < len(talk.syllables) <= 4 * 2 * talk.SPAN_S + 1


class Inline:
    """A worker without its process: what is written is heard at once. It can be full, or broken."""

    def __init__(self, ears):
        self.ears, self.room, self.full, self.broken = ears, Room(NETS, *ears.delays), False, False
        self.stdin = self.transport = self

    def get_write_buffer_size(self):
        return 1 << 20 if self.full else 0

    def write(self, data):
        if self.broken:
            raise BrokenPipeError
        kind, at, rate, size = HEADER.unpack(data[:HEADER.size])
        pcm = np.frombuffer(data[HEADER.size:], "<i2").astype(float)
        if kind == MIC:
            self.ears._take(self.room.hear(at, pcm))
        elif kind == PLAYED:
            self.room.played(at, pcm, rate)
        elif kind == MOVED:
            self.room.moved(at, float(np.frombuffer(data[HEADER.size:], "<f4")[0]))
        elif kind == HUSH:
            self.room.hush(at)
        elif kind == FORGET:
            self.room.forget()


def ears_flung(seconds, at, motors, settled=0.):
    """What her own motors should sound like, in (when, power): nothing, or running for ``settled`` seconds, and once with all their might."""
    return [(i / HZ, 10 ** (motors / 10) if at - .1 - settled < i / HZ < at + .2 else 0.) for i in range(round(seconds * HZ))]


def told_while(moved, x):
    room, out = Room(NETS), []
    for i in range(len(x) // TICK):
        room.moved(START + i / HZ, moved[i][1])
        out.append(room.hear(START + i / HZ + MIC_LATE_S, x[i * TICK:(i + 1) * TICK]))
    return [round(at, 1) for _, at in seen(out, "bang") if at > 1.]


@needs_nets
def test_her_own_ears_are_no_bang_as_long_as_the_microphone_may_be_loud_and_a_real_one_always_is():
    """After a wake they can come to -14 dBFS where the table has -40, and later they do not."""
    burst, still = add(hiss(20), .7 * bang(), 16.0), ears_flung(20, 16.0, -200)
    assert told_while(still, burst) == [16.0]  # with her body at rest it can only be somebody else
    assert told_while(ears_flung(20, 16.0, -40), burst) == []
    assert told_while(ears_flung(20, 16.0, -40), add(hiss(20), 1.9 * bang(), 16.0)) == [16.0]
    heard = add(hiss(20), hiss(16, -42, seed=3), 0.)  # she has moved for a while by now, and was no louder than the table has her
    assert told_while(ears_flung(20, 16.0, -40, settled=16.), add(heard, .7 * bang(), 16.0)) == [16.0]


def test_her_motors_are_taken_to_be_as_loud_as_they_are_heard():
    own, made = Own(), 1e-4
    woken = own(0., made)
    for _ in range(12 * HZ):
        own.alone(-45., made)
    assert own(0., made) == -40 + Own.CLICKS_DB and woken == -40 + Own.WAKES_DB + Own.CLICKS_DB
    for _ in range(12 * HZ):  # the microphone has turned itself up again
        own.alone(-25., made)
    assert own(0., made) > -40 + Own.CLICKS_DB + 12


@needs_nets
def test_the_scene_is_told_how_loud_she_may_be_herself():
    room = Room(NETS)
    for i, (_, power) in enumerate(ears_flung(1, .9, -40)):
        room.moved(START + i / HZ, power)
        answer = room.hear(START + i / HZ + MIC_LATE_S, hiss(1 / HZ, seed=i))
    assert -25 < Hark(answer["at"], *answer["room"]).mine < -5


@needs_nets
def test_the_first_moment_of_her_own_voice_is_no_bang():
    """In it the array has yet to take her out of the room, so she comes back much louder than later."""
    own = add(np.zeros(8 * RATE), 1.9 * bang(), 4.0)
    x = add(hiss(8), .35 * own[4 * RATE:5 * RATE], 4.0 + .67 - MIC_LATE_S)
    assert [round(at, 1) for _, at in seen(listen(Room(NETS), x), "bang")] == [4.3]  # from anybody else it would be one
    room, out = Room(NETS), []
    for i in range(len(x) // TICK):
        room.played(START + i / HZ, own[i * TICK:(i + 1) * TICK], RATE)
        out.append(room.hear(START + i / HZ + MIC_LATE_S, x[i * TICK:(i + 1) * TICK]))
    assert not seen(out, "bang")


@needs_nets
def test_a_loud_word_is_no_bang_and_a_bang_among_words_is():
    """The net for bangs is made to cry one twice a second here, as it may at a loud word."""
    def told(x):
        room, count = Room(NETS), iter(range(10**6))
        room.named = lambda _: np.array([float(next(count) % 50 < 4), 0., 0., 0.])
        room.own.said = 9.  # she has spoken, and the microphone is no longer turned up
        return [at for _, at in seen(listen(room, x), "bang") if at > 3.]
    x = add(hiss(9), .3 * talk(8), 1.)
    assert len(told(x)) <= 3 and len(told(hiss(9, -20))) > 8  # what is softer than that is no bang, whatever the net cries
    assert len([at for at in told(add(x, 1.9 * bang(), 6.0)) if abs(at - 6.) < .1]) == 1


@needs_nets
@pytest.mark.parametrize("plain, told", [(.9, []), (.1, ["bang"])])
def test_what_has_a_plain_pitch_where_it_is_loudest_is_a_word(plain, told):
    """A word may be louder than all the talk before it. By the time it passes for a bang its pitch may have gone again."""
    room = Room(NETS)
    room.named = lambda _: np.array([.9, 0., 0., 0.])
    room.levels.extend([-30.] * 40 + [-5., -3., -8.])
    room.plainly.extend([.1] * 6 + [plain, .1])
    room.rises.extend([0.] * 20 + [30., 5.])
    assert [kind for kind, _ in room._named(1., .95, -math.inf, [np.zeros(BANDS)] * 2)] == told


@needs_nets
def test_a_clap_no_louder_than_the_words_before_it_is_a_bang_all_the_same():
    """Somebody claps while they talk, some 14 dB below the loudest that the microphone can tell. No word begins as loud as that without a pitch."""
    x = add(hiss(9), .3 * talk(8), 1.)
    assert not seen(listen(Room(NETS), x), "bang")
    assert [round(at, 1) for _, at in seen(listen(Room(NETS), add(x, 1.2 * bang(), 6.0)), "bang")] == [6.0]


def blow(kind, level, seed=1):
    """A key of a mechanical keyboard, a knuckle on a table or a clap, by how loud its loudest 50 ms are, in dBFS. Made after recordings of each from 28 December 2026."""
    t, rng = np.arange(round(.3 * RATE)) / RATE, np.random.default_rng(seed)
    air = np.diff(np.convolve(rng.standard_normal(len(t) + 8), np.ones(8) / 8, "valid"))  # around 1500 Hz
    x = dict(key=(np.sin(2 * np.pi * 550 * t) + air) * np.exp(-t / .008),
             knock=np.sin(2 * np.pi * 170 * t) * np.exp(-t / .04) + (np.sin(2 * np.pi * 600 * t) + air) * np.exp(-t / .02),
             clap=air * np.exp(-t / .05))[kind]
    return x * 32768 * 10 ** (level / 20) / math.sqrt(max(np.convolve(x * x, np.ones(800), "valid")) / 800)


def cries(room, *, bang=0., applause=0.):
    """A net that takes everything sharp for a bang, or everything for applause."""
    room.named = lambda v: np.array([bang * (v[BANDS:].mean() > 5), 0., 0., applause], float)
    return room


@needs_nets
def test_a_key_is_no_bang_but_a_knock_as_loud_and_a_clap_are():
    """Or she asks what that was whenever somebody types beside her."""
    def told(kind, level):
        room = cries(Room(NETS), bang=1.)
        room.own.said = 9.
        return [round(at, 1) for _, at in seen(listen(room, add(add(hiss(9), blow(kind, level), 5.), blow(kind, level, 2), 7.)), "bang") if at > 3.]
    assert told("key", -18.) == told("key", -25.) == []
    assert told("knock", -19.) == told("clap", -8.) == [5., 7.]
    assert told("knock", -30.) == []  # that one is not loud, whatever it is
    assert told("key", -9.) == [5., 7.]  # and what is as loud as this is no key


@needs_nets
def test_while_the_microphone_is_still_turned_up_a_key_that_clips_is_no_bang():
    """It turns itself up in the quiet before she wakes, and down again once she has spoken."""
    def told(spoken, kind="key"):
        room = cries(Room(NETS), bang=1.)
        room.own.said = spoken
        return [round(at, 1) for _, at in seen(listen(room, add(hiss(6, -50), blow(kind, -9.), 4.)), "bang") if at > 3.]
    assert told(0.) == [] and told(3.) == [4.]
    assert told(0., "knock") == [4.]


@needs_nets
def test_in_the_middle_of_typing_a_key_has_to_be_louder_than_the_others():
    x = hiss(12)
    for i in range(20):
        add(x, blow("key", -16. - 3 * (i % 3), i), 3. + .25 * i)
    room = cries(Room(NETS), bang=1.)
    room.own.said = 9.
    assert [round(at, 1) for _, at in seen(listen(room, add(add(x, blow("key", -14.), 8.5), blow("knock", -14.), 10.)), "bang") if at > 2.] == [10.]


@needs_nets
@pytest.mark.parametrize("kind, level, claps", [("key", -18., False), ("clap", -10., True)])
def test_quick_typing_is_no_applause(kind, level, claps):
    x, room = hiss(8), cries(Room(NETS), applause=.9)
    room.own.said = 9.
    for i in range(30):
        add(x, blow(kind, level, i), 2. + .15 * i)
    room.applause = 0.
    answers = listen(room, x[:round(1.9 * RATE)])
    room.applause = 0.
    answers += [room.hear(START + i / HZ + MIC_LATE_S, x[i * TICK:(i + 1) * TICK]) for i in range(round(1.9 * HZ), len(x) // TICK)]
    assert bool([at for _, at in seen(answers, "clap") if at > 2.]) == claps


@needs_nets
@pytest.mark.parametrize("why, loud", [("full", 0.05), ("new", 0.08)])
def test_an_echo_whose_playback_was_lost_is_no_bang(why, loud):
    """0.1 s of playback does not reach the worker, or only the one before it did. A bang at any other time still counts."""
    def told(lose, bangs=()):
        ears = RoomEars(NETS)
        ears.process = pipe = Inline(ears)
        own = add(add(np.zeros(6 * RATE), 1.95 * bang(1), 1.0), 1.95 * bang(2), 1.6)
        x = add(hiss(6, -60), loud * own, 0.67)
        for at in bangs:
            add(x, bang(3), at + MIC_LATE_S)
        for i in range(len(x) // TICK):
            now = START + i / HZ
            pipe.full = lose == "full" and 1.6 <= i / HZ < 1.7
            ears.played(own[i * TICK:(i + 1) * TICK] / 32767, now, RATE)
            pipe.full = False
            if lose == "new" and i == round(1.1 * HZ):
                ears.process = pipe = Inline(ears)
            ears.hear(x[i * TICK:(i + 1) * TICK].clip(-32767, 32767).astype("<i2").tobytes(), now)
        return [round(e.at - START, 1) for e in ears.heard(0)], [round(at - START, 1) for at in ears.taps]

    assert told(None) == ([], []) and told(why) == ([], [])
    assert told(why, bangs=(3.5,))[0] == [3.5] and told(None, bangs=(2.3,))[0] == [2.3]


class Answers:
    """A namer's process that answers before the next frame: always the same, or what a net says."""

    def __init__(self, namer, say):
        self.namer, self.say, self.asked, self.stdin, self.transport = namer, say, [], self, self
        namer.process = self

    def get_write_buffer_size(self):
        return 0

    def write(self, data):
        number, since, size = ASK.unpack(data[:ASK.size])
        pcm = np.frombuffer(data[ASK.size:], "<i2")
        assert len(pcm) * 2 == size
        self.asked.append((round(since, 2), len(pcm) / RATE))
        self.namer._take(dict(n=number, ms=1.0, what=self.say(pcm, since)))


def name(x, say, own=None):
    """What the ears tell the names of, with the first moment at which they can, and how the namer was asked."""
    ears = RoomEars(NETS, namer=NamerWorker("no file"))
    ears.process, pipe, out = Inline(ears), Answers(ears.namer, say), []
    for i in range(len(x) // TICK):
        now = START + i / HZ + MIC_LATE_S
        if own is not None:
            ears.played(own[i * TICK:(i + 1) * TICK] / 32767, now - LOOP_S, RATE)
        ears.hear(x[i * TICK:(i + 1) * TICK].clip(-32767, 32767).astype("<i2").tobytes(), now)
        out += [(round(now - START - MIC_LATE_S, 1), n._replace(at=round(n.at - START, 1))) for n in ears.names(now)]
    return out, [question for question in pipe.asked if question[0] != STOP]


@needs_nets
def test_everything_that_begins_is_named_twice_and_not_again_while_it_goes_on():
    x = add(add(hiss(9), bang(), 3.0), hiss(3, -25, seed=1), 5.0)  # a door, and then a tap that runs
    told, asked = name(x, lambda pcm, since: [["odd", 0.7], ["animal", 0.2]])
    assert [n.at for _, n in told] == [3.0, 3.0, 5.0, 5.0] and told[0][1] == Named(3.0, "odd", 0.7, "animal")
    assert [when for when, _ in told] == [3.5, 4.0, 5.5, 6.0]
    assert asked[0] == (0.5, pytest.approx(3.5, abs=0.05)) and asked[2][1] == WINDOW_S  # all there is of the room, up to four seconds


def test_that_something_began_is_told_once_whatever_it_was():
    ears = RoomEars(NETS)
    for at, new in ((START + .1, [START]), (START + .3, [START + .2]), (START + 1.1, [START + 1.])):  # the second is still the first
        ears._take(dict(at=at, beat=None, voice=None, room=[-20., 0., 9.], taps=[], new=new, seen=[]))
    assert ears.begun() == [START, START + 1.] and ears.begun() == []


@needs_nets
@needs_encoder
@pytest.mark.skipif(not (library_root() / "giggle-1.ogg").exists(), reason="Loopy's own sounds are not in this copy")
@pytest.mark.parametrize("take", [0, 1, 2])
def test_loopys_own_giggle_is_nobodys_laugh_however_much_of_it_comes_back(take):
    """The same sound from somebody else is one, also while Loopy speaks."""
    import soxr

    from loopy.sound.library import SoundLibrary
    library, net = SoundLibrary(), Namer(LAYER, fetched())
    entry = library.by_name["giggle"]
    pcm = library.prepared(entry["takes"][take]["ogg"], primary=entry["primary"], name="giggle")
    giggle = add(np.zeros(6 * RATE), 32767 * soxr.resample(pcm, 24000, RATE), 3.0)
    echo, talk = np.concatenate([np.zeros(960), giggle])[: len(giggle)], add(np.zeros(6 * RATE), buzz(([0, 4], [0, 3]), 4), 1.5)

    def say(pcm, since):
        return sorted(net(pcm, since).chances.items(), key=lambda c: -c[1])[:2]

    def laughs(*a, **k):
        return [n for _, n in name(*a, say, **k)[0] if n.what == "laugh"]

    for much in (0.02, 0.1, 0.19):  # -34, -20 and -14 dB
        assert not laughs(hiss(6) + much * echo, own=giggle)
    assert [n.at for n in laughs(hiss(6) + 0.5 * giggle)] == [3.0, 3.0]
    assert laughs(hiss(6) + 0.5 * giggle + 0.02 * talk, own=talk)


def said(words, level=-20):
    """One of the made-up words in ``stop_words.npz``, by voices that no net has learned from. They are Piper's, of VCTK and LibriTTS-R (CC BY 4.0)."""
    if not Path(__file__).with_name("stop_words.npz").is_file():
        pytest.skip("Optional Piper speech fixture tests/stop_words.npz is not distributed")
    with np.load(Path(__file__).with_name("stop_words.npz")) as f:
        x = f[words].astype(float) / 127
    x = np.sign(x) * (256 ** np.abs(x) - 1) / 255
    return x * 32767 * 10 ** (level / 20) / np.sqrt(np.mean(x[np.abs(x) > 0.1 * np.abs(x).max()] ** 2))


def stops(x, say, own=None, frames=None, lost=(0, 0)):
    """[(when it was told, word, whether it is sure)], though the sound between the seconds ``lost`` never came, and what the encoder was asked, [(when, seconds)], twice for a moment in which Loopy itself speaks."""
    ears = RoomEars(NETS, late_s=QUICK_LATE_S, loop_s=QUICK_LOOP_S, namer=NamerWorker("no file"))
    asked, now = [], 0.0

    def answer(pcm, since):
        if since != STOP:
            return [["odd", 0.1], ["animal", 0.1]]
        asked.append((round(now, 2), len(pcm) / RATE))
        return [["stop", say(len(asked))]] if frames is None else say(pcm)

    ears.process, _, out = Inline(ears), Answers(ears.namer, answer), []
    for i in range(len(x) // TICK):
        now, at = i / HZ, START + i / HZ
        if own is not None:
            ears.played(own[i * TICK:(i + 1) * TICK] / 32767, at - QUICK_LOOP_S, RATE)
        if lost[0] <= now < lost[1]:
            continue
        ears.hear(x[i * TICK:(i + 1) * TICK].clip(-32767, 32767).astype("<i2").tobytes(), at)
        out += [(round(now, 2), h.word, h.sure) for h in ears.stops()]
    return out, asked


@needs_nets
def test_what_may_be_a_stop_is_looked_at_until_it_is_sure():
    x = add(hiss(5), said("stop"), 3.0)
    told, asked = stops(x, lambda n: (0.3, 0.8, 0.95)[min(n, 3) - 1])
    assert len(asked) == 3 and all(seconds == Look.SPAN_S for _, seconds in asked) and 0.08 <= asked[2][0] - asked[0][0] <= 0.14
    assert told == [(asked[1][0], "stop", False), (asked[2][0], "stop", True)]
    told, asked = stops(x, lambda n: 0.3)
    assert not told and 5 <= len(asked) <= 15  # and no longer than the word may go on
    assert stops(hiss(5), lambda n: 1.0) == ([], [])


@needs_nets
def test_no_word_of_loopys_own_is_a_stop_and_somebody_elses_is_one_while_it_speaks():
    own = add(np.zeros(6 * RATE), said("stop"), 3.0)
    x = add(add(hiss(6), said("stop"), 3.05), said("freeze"), 5.0)  # far more of its own voice than the robot lets through
    assert not [t for t, *_ in stops(x, lambda n: 0.99, own=own)[0] if t < 4]  # the encoder has found it in what Loopy plays as well
    talking = add(np.zeros(6 * RATE), buzz(([0, 4], [0, 3]), 4), 1.5)
    turn = iter(range(1000))
    assert stops(add(hiss(6) + 0.02 * talking, said("stop"), 3.0), lambda n: (0.01, 0.99)[next(turn) % 2], own=talking)[0]


@needs_nets
@needs_encoder
@needs_stops
@pytest.mark.parametrize("room", ["quiet", "motors", "song"])
def test_every_word_that_tells_loopy_to_stop_is_known_within_a_third_of_a_second_and_no_other(room):
    look, sound = Look(LOOK, fetched()), dict(quiet=hiss(4), motors=whirr(4, level=-34), song=0.2 * tune(4)[0])[room]
    for word in WORDS:
        x = said(word)
        told, _ = stops(add(sound.copy(), x, 2.0), look, frames=True)
        assert told and told[0][1] == word and any(sure for *_, sure in told) and told[0][0] + QUICK_LATE_S < 2.0 + len(x) / RATE + 0.33, word
    for words in ("Don't stop, this is great.", "I'll keep wiggling till you say stop.", "What a lovely shop.", "The bus never came.", "I'm still thinking about it."):
        assert not [t for t in stops(add(sound.copy(), said(words), 1.0), look, frames=True)[0] if t[2]], words


@needs_nets
@needs_encoder
@needs_stops
def test_a_word_of_which_a_tenth_of_a_second_never_came_is_still_known_as_a_rule():
    look, known = Look(LOOK, fetched()), 0
    for word in ("stop", "freeze", "wait", "halt"):
        x = said(word)
        end = 2.0 + len(x) / RATE
        known += bool(stops(add(whirr(4, level=-34), x, 2.0), look, frames=True, lost=(end - 0.3, end - 0.18))[0])
    assert known >= 3  # one before, when all that had come was thrown away


@needs_stops
def test_the_small_net_is_quick_enough_to_run_all_day():
    watch, room = Watch(WEIGHTS / "stop.npz"), np.full(BANDS, -50.0, np.float32)
    began = time.perf_counter()
    for _ in range(800):  # 8 s
        assert watch(room) == 0
    assert time.perf_counter() - began < 0.4  # 4 ms for each 80 ms of sound, on a slow and busy computer


def test_ears_without_the_weights_for_stops_hear_everything_else(tmp_path):
    """The public copy has none. Then no word is a stop to them, and whoever writes down the words has to say so."""
    assert Watch(tmp_path / "stop.npz")(np.zeros(BANDS, np.float32)) == 0
    namer = NamerWorker("encoder")
    assert namer.looks == LOOK.is_file() == (str(LOOK) in namer.command)
    ears = RoomEars(CHECKOUT_ROOT, namer=namer)
    namer.process, namer.looks = object(), False  # it names sounds, and nobody asks it about a stop
    for stop, told in ((.5, []), (.9, ["stop"])):
        ears._take(dict(at=START, beat=None, voice=None, room=[-20., 0., 9.], taps=[], new=[], seen=[], stop=stop))
        assert [h.word for h in ears.stops()] == told and not ears.looks


def test_playback_that_was_cut_leaves_no_doubt():
    ears = RoomEars(CHECKOUT_ROOT)
    ears.played(np.ones(2 * RATE), 100.0, RATE)  # there is no worker to tell
    ears.played(np.ones(RATE), 102.5, RATE)
    ears.process = object()
    assert ears._doubtful(101.9 + LOOP_S - MIC_LATE_S) and ears._doubtful(103.0 + LOOP_S - MIC_LATE_S)
    ears.process = None
    ears.hush(101.0)
    ears.process = object()
    assert ears._doubtful(100.9 + LOOP_S - MIC_LATE_S) and not ears._doubtful(101.9 + LOOP_S - MIC_LATE_S)


async def until(true, seconds=20):
    async with asyncio.timeout(seconds):
        while not true():
            await asyncio.sleep(0.02)


@needs_nets
@pytest.mark.asyncio
async def test_ears_answer_the_writer_quickly_and_go_quiet_when_their_worker_dies():
    ears = RoomEars(NETS)
    await ears.start()
    try:
        await until(lambda: ears.fault is None)
        song, beats = tune(8)
        x = np.concatenate([add(hiss(2), bang(), 1.0), song]).clip(-32767, 32767).astype("<i2")
        begin = time.monotonic() - 10 - MIC_LATE_S  # ten seconds that have just been heard
        for i in range(len(x) // TICK):
            ears.played(np.zeros(320), begin + i / HZ, RATE)
            ears.hear(x[i * TICK:(i + 1) * TICK].tobytes(), begin + i / HZ + MIC_LATE_S)
            if i % 50 == 49:  # this is faster than life, and what the worker cannot take in time is dropped
                await until(lambda i=i: ears.last > begin + i / HZ - 0.5)
        await until(lambda: ears.last > begin + 9.9)
        beat = ears.beat(ears.last)
        assert isinstance(beat, Beat) and beat.period == pytest.approx(np.median(np.diff(beats)), abs=0.02)
        assert len(ears.harks()) == 50 and not ears.harks()
        events = ears.heard(time.monotonic())
        assert {"bang", "music_start"} <= {e.kind for e in events} <= set(ears.reports) and not ears.heard(time.monotonic())
        assert next(e.at for e in events if e.kind == "bang") - begin == pytest.approx(1.0, abs=0.04)
        took = []
        for _ in range(2000):
            now = time.perf_counter()
            ears.beat(now), ears.heard(now), ears.speaking(now), ears.harks()
            took.append(time.perf_counter() - now)
        assert np.percentile(took, 99) < 3e-4

        assert ears.beat(ears.last + 2) is None  # the microphone has stopped
        ears.process.kill()
        await until(lambda: ears.fault)
        ears.hear(bytes(640), time.monotonic())
        assert ears.beat(time.monotonic()) is None and ears.speaking(0) is None
        assert [e.kind for e in ears.heard(time.monotonic())] == ["music_stop"]  # whoever dances must not wait for ever

        await until(lambda: ears.fault is None)  # another worker is there
        ears.hear(bytes(640), time.monotonic())
        await until(ears.harks)
    finally:
        await ears.close()


@pytest.mark.asyncio
async def test_a_worker_that_no_longer_reads_never_holds_up_play():
    class Pipe:
        transport = type("T", (), {"get_write_buffer_size": staticmethod(lambda: 1 << 20)})
        write = None  # calling it would fail

    ears = RoomEars(CHECKOUT_ROOT)
    ears.process = type("P", (), {"stdin": Pipe})
    ears.hear(bytes(640), 1.0)
    assert ears.lost == 1 and math.isinf(ears.last)


@needs_nets
@pytest.mark.asyncio
async def test_a_broken_pipe_fails_nobody_and_the_worker_is_replaced():
    ears = RoomEars(NETS)
    for give in (lambda: ears.hear(bytes(640), 1.0), lambda: ears.played(np.ones(320), 1.0, RATE), lambda: ears.hush(1.0), lambda: ears.forget(1.0)):
        ears.process = pipe = Inline(ears)
        pipe.broken = True
        give()
        assert ears.fault == "BrokenPipeError"
    await ears.start()
    try:
        await until(lambda: ears.fault is None)
        first = ears.process
        first.stdin.write = Inline.write.__get__(pipe)
        ears.hear(bytes(640), time.monotonic())
        assert ears.fault == "BrokenPipeError"
        await until(lambda: ears.fault is None)
        assert ears.process is not first and first.returncode is not None
        ears.hear(bytes(640), time.monotonic())
        await until(ears.harks)
    finally:
        await ears.close()


@needs_nets
@pytest.mark.asyncio
async def test_a_worker_that_stops_answering_is_replaced_and_a_sleep_is_no_fault():
    ears = RoomEars(NETS)
    await ears.start()
    try:
        await until(lambda: ears.fault is None)
        first = ears.process
        ears.hear(bytes(640), time.monotonic())
        await until(ears.harks)
        await asyncio.sleep(1.6)  # nothing is asked, so no answer is due
        assert ears.process is first
        os.kill(first.pid, signal.SIGSTOP)
        slowest, stopped = 0.0, time.monotonic()
        while not ears.fault and time.monotonic() < stopped + 5:
            now = time.monotonic()
            ears.hear(bytes(640), now)
            ears.played(np.zeros(960), now, 48000)
            slowest = max(slowest, time.monotonic() - now)
            await asyncio.sleep(0.02)
        assert ears.fault == "it no longer answers" and slowest < 0.1  # Play never waited for it
        await until(lambda: ears.fault is None)
        assert ears.process is not first and first.returncode is not None
    finally:
        await asyncio.wait_for(ears.close(), 3)


@needs_nets
@pytest.mark.asyncio
async def test_after_a_wake_answers_about_the_old_room_are_dropped():
    ears = RoomEars(NETS)
    await ears.start()
    try:
        await until(lambda: ears.fault is None)
        x = add(hiss(1.5), bang(), 1.0).clip(-32767, 32767).astype("<i2")
        begin = time.monotonic() - 2
        for i in range(len(x) // TICK):
            ears.hear(x[i * TICK:(i + 1) * TICK].tobytes(), begin + i / HZ)
        assert ears.asked == 75
        wake = begin + 1.6
        ears.forget(wake)
        for i in range(40):
            ears.hear(hiss(1 / HZ, seed=i).astype("<i2").tobytes(), wake + 0.1 + i / HZ)
        await until(lambda: not ears.asked)
        harks = ears.harks()
        assert harks and min(h.at for h in harks) >= wake and not ears.heard(wake) and not ears.taps
    finally:
        await ears.close()


SILENT = "import time; time.sleep(60)"
BREAKS_OFF = """print('{"ready": true}', flush=True); print('{', end='', flush=True); """ + SILENT


@needs_nets
@pytest.mark.parametrize("first", [SILENT, BREAKS_OFF, None], ids=["silent", "breaks off", "cannot run"])
@pytest.mark.asyncio
async def test_ears_that_do_not_start_hold_up_nobody_and_are_tried_again(monkeypatch, first):
    launch, tried = asyncio.create_subprocess_exec, []

    async def flaky(*command, **options):
        tried.append(command)
        if len(tried) == 1 and first is None:
            raise OSError("transient")
        tried.append(await launch(*((sys.executable, "-c", first) if len(tried) == 1 else command), **options))
        return tried[-1]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", flaky)
    monkeypatch.setattr(RoomEars, "READY_S", 0.5)
    ears, began = RoomEars(NETS), time.monotonic()
    await ears.start()
    try:
        assert time.monotonic() - began < 0.1 and ears.fault
        for _ in range(400):
            ears.hear(bytes(640), time.monotonic())
            await asyncio.sleep(0.02)
            if ears.harks():
                break
        assert ears.fault is None and sum(isinstance(x, tuple) for x in tried) == 2
    finally:
        await ears.close()
    assert all(x.returncode is not None for x in tried if not isinstance(x, tuple))


ANSWERS = """
import json, struct, sys, time
head = struct.Struct("<IdI")
print(json.dumps({"ready": True}), flush=True)
while data := sys.stdin.buffer.read(head.size):
    n, since, size = head.unpack(data)
    sound = sys.stdin.buffer.read(size)
    if sound[:1] == b"\\2": sys.exit(1)
    if sound[:1] == b"\\3": time.sleep(60)
    print(json.dumps(dict(n=n, ms=1., what=[["laugh", .9], ["odd", .1]])), flush=True)
"""
SOUND = b"\1\0" * round(WINDOW_S * RATE)


@pytest.mark.asyncio
async def test_a_namer_that_dies_or_hangs_holds_up_nobody_and_is_replaced(monkeypatch):
    monkeypatch.setattr(NamerWorker, "STALE_S", 0.4)
    namer = NamerWorker("no file")
    namer.command = [sys.executable, "-c", ANSWERS]
    namer.ask(1.0, 0.5, SOUND)  # there is no process yet
    await namer.start()
    try:
        await until(lambda: namer.fault is None)
        for deadly in (b"\2", b"\3"):
            first, slowest = namer.process, 0.0
            namer.ask(1.0, 0.5, SOUND)
            await until(lambda: namer.told)
            assert namer.told.pop() == (1.0, "laugh", 0.9, "odd") and not namer.asked
            for _ in range(5):  # what it cannot take in is dropped
                began = time.perf_counter()
                namer.ask(2.0, 0.5, deadly + SOUND[1:])
                slowest = max(slowest, time.perf_counter() - began)
            assert slowest < 0.02
            await until(lambda first=first: namer.process not in (None, first))
            assert first.returncode is not None and not namer.told and not namer.about
        namer.ask(3.0, 0.5, SOUND)
        await asyncio.sleep(0.05)
        namer.forget()  # Loopy went to sleep
        namer.ask(4.0, 0.5, SOUND)
        await until(lambda: namer.told)
        assert [about for about, *_ in namer.told] == [4.0]
    finally:
        await asyncio.wait_for(namer.close(), 3)


@needs_nets
@pytest.mark.asyncio
async def test_the_ears_keep_time_without_a_namer_and_forget_what_it_was_asked():
    ears = RoomEars(NETS, namer=NamerWorker("no such file"))  # its process ends at once, again and again
    await ears.start()
    try:
        await until(lambda: ears.fault is None)
        x = add(hiss(2), bang(), 1.0).clip(-32767, 32767).astype("<i2")
        begin = time.monotonic() - 3
        for i in range(len(x) // TICK):
            ears.hear(x[i * TICK:(i + 1) * TICK].tobytes(), begin + i / HZ)
        await until(lambda: not ears.asked)
        assert [e.kind for e in ears.heard(0)] == ["bang"] and ears.names(0) == [] and ears.new and ears.tape
        ears.forget(begin + 2)
        assert not ears.new and not ears.tape
    finally:
        await asyncio.wait_for(ears.close(), 3)
    assert ears.namer.fault

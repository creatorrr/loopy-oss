"""Whose voice she has: Marin as ever, another of GPT-Live's own, or one designed for her that lies on this computer."""
import json

import numpy as np
import pytest

from loopy.providers.gpt_live import GPTConfig
from loopy.providers.live_voice import LiveVoice, chosen
from loopy.runtime.arguments import parser
from loopy.sound.level import AHEAD_S, CEILING, LIKE_DB, RATE, Level
from loopy.sound.tone import Tone


def test_marin_stays_as_she_was(tmp_path):
    marin = chosen("marin", tmp_path)
    assert marin == LiveVoice() == GPTConfig().voice and marin.asked == "marin" and not marin.sound and marin.gain_db == 0
    assert marin.is_it("marin") and not marin.is_it("willow") and not marin.is_it({"id": "voice_12345"}) and not marin.is_it(None)
    assert parser().parse_args(["--run"]).voice == "marin"


def test_a_designed_voice_is_asked_for_by_its_id(tmp_path):
    (tmp_path / "foghorn.json").write_text(json.dumps(dict(id="voice_abc123", prompt="A foghorn\n  with very good manners.", gain_db=-3)))
    horn = chosen("foghorn", tmp_path)
    assert horn.asked == {"id": "voice_abc123"} and horn.sound == "A foghorn with very good manners."
    assert horn.is_it({"id": "voice_abc123", "type": "prompt"}) and not horn.is_it("marin") and not horn.is_it({"id": "voice_other"}) and not horn.is_it(None)


@pytest.mark.parametrize("name, text", [("nobody", None), ("../marin", None), ("Marin", None), ("a", "{"), ("b", "[]"), ("c", '{"id": "voice_abc123"}'),
                                        ("d", '{"id": "marin", "prompt": "x"}'), ("e", '{"id": "voice_abc123", "prompt": "x", "gain_db": 40}'),
                                        ("f", '{"id": "voice_abc123", "prompt": "x", "gain_db": NaN}'), ("g", '{"id": "voice_abc123", "prompt": 3}'),
                                        ("h", '{"id": "voice_abc123", "prompt": "x", "tone": [[2600, 0.9, -40]]}'), ("i", '{"id": "voice_abc123", "prompt": "x", "tone": [2600]}'),
                                        ("j", '{"id": "voice_abc123", "prompt": "x", "tone": [[2600, 0.9, NaN]]}')])
def test_a_voice_that_is_none_is_refused_before_she_should_speak(tmp_path, name, text):
    if text is not None:
        (tmp_path / f"{name}.json").write_text(text)
    with pytest.raises(ValueError):
        chosen(name, tmp_path)


def words(seconds, loud, shout=1.):
    """Something like speech: a tone that comes and goes four times a second, with a loud syllable every two seconds."""
    t = np.arange(int(seconds * RATE)) / RATE
    envelope = np.clip(np.sin(2 * np.pi * 4 * t), 0, 1) * np.where(t % 2 > 1.75, shout, 1.)
    return np.rint(np.clip(loud * envelope * np.sin(2 * np.pi * 220 * t), -1, 1) * 32767).astype("<i2")


def through(level, samples, piece=480):
    return np.frombuffer(b"".join(level(samples[i:i + piece]) for i in range(0, len(samples), piece)), "<i2") / 32768


def speech_db(x):
    pieces = x[:len(x) // 480 * 480].reshape(-1, 480)
    power = (pieces ** 2).mean(1)
    return 10 * np.log10(power[power > 1e-4].mean())


@pytest.mark.parametrize("loud", [.08, .16, .3])
def test_her_own_voice_is_as_loud_in_every_session_and_a_shout_is_not_pressed_flat(loud):
    said = words(24, loud, shout=2.5)
    heard = through(Level(5.), said)
    assert len(heard) == len(said) and abs(speech_db(heard[12 * RATE:]) - LIKE_DB) < 2.5
    assert np.abs(heard).max() <= CEILING + .001
    late = round(AHEAD_S * RATE)
    shout = slice(int(21.76 * RATE), int(21.99 * RATE))  # turned down as a whole: what comes out has the shape of what went in
    here = next(k for k in range(late, late + 13) if np.corrcoef(heard[shout.start + k:shout.stop + k], said[shout])[0, 1] > .99)
    assert here <= late + 12


def test_the_level_does_not_care_how_the_sound_is_cut_and_leaves_silence_alone():
    said, rng = words(6, .25, 2.), np.random.default_rng(5)
    whole, level, at, parts = through(Level(5.), said), Level(5.), 0, []
    while at < len(said):
        n = int(rng.integers(1, 900))
        parts.append(np.frombuffer(level(said[at:at + n]), "<i2"))
        assert len(parts[-1]) == len(said[at:at + n])
        at += n
    assert np.abs(np.concatenate(parts) / 32768 - whole).max() < 1e-3
    assert not through(Level(5.), np.zeros(RATE, "<i2")).any()
    level = Level(5.)
    through(level, words(8, .004))  # a breath, or what comes in while she is silent
    assert level.gain_db == level.usual


def test_only_a_voice_of_her_own_goes_through_it():
    from loopy.providers.gpt_media import LivePeer
    assert LivePeer.level is None


HILLS = ((2600, .9, -4), (250, .7, 3))


def db_at(hz, tone):
    t = np.arange(RATE) / RATE
    x = np.sin(2 * np.pi * hz * t).astype(np.float32)
    y = tone(x)
    return 20 * np.log10(y[RATE // 2:].std() / x[RATE // 2:].std())


def test_a_tone_turns_down_what_it_should_and_leaves_the_rest(tmp_path):
    (tmp_path / "foghorn.json").write_text(json.dumps(dict(id="voice_abc123", prompt="A voice.", gain_db=5, tone=HILLS)))
    assert chosen("foghorn", tmp_path).tone == HILLS and chosen("marin", tmp_path).tone == ()
    for hz, db in ((2600, -4.), (250, 3.), (4000, -2.2), (1000, -.4), (9000, -.1)):  # 4000 tells how narrow it is
        assert abs(db_at(hz, Tone(HILLS)) - db) < .5, hz


def test_a_tone_comes_at_once_in_any_pieces_and_no_tone_changes_no_bit():
    rng, x = np.random.default_rng(3), words(4, .2)
    whole, tone, parts, at = Tone(HILLS)(x.astype(np.float32)), Tone(HILLS), [], 0
    while at < len(x):
        n = int(rng.integers(1, 700))
        parts.append(tone(x[at:at + n].astype(np.float32)))
        at += n
    assert np.abs(np.concatenate(parts) - whole).max() < .1  # of 32768
    click = np.zeros(2000, np.float32)
    click[1000] = 1.
    assert not Tone(HILLS)(click)[:1000].any() and Tone(HILLS)(click)[1000] > .5
    said = words(6, .25, 2.)
    assert (through(Level(5.), said) == through(Level(5., ()), said)).all()


def test_the_tone_does_not_change_how_loud_she_is_taken_to_be_nor_the_ceiling():
    said, plain, hers = words(20, .3, 2.5), Level(5.), Level(5., HILLS)
    through(plain, said)
    assert np.abs(through(hers, said)).max() <= CEILING + .001 and hers.gain_db == plain.gain_db

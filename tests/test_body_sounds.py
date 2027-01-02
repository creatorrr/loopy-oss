"""The noises of her body: on the movement's own clock, seldom, never over anybody, over with a stop, and hers to her own ears."""

import asyncio
import json
import logging
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from loopy.contracts.performance import NOISES, Performance, Step, read_performance
from loopy.judgment import pastime
from loopy.judgment.mind import LiveMind
from loopy.motion import aloud
from loopy.motion.aloud import Aloud
from loopy.motion.motion_stream import MotionStream
from loopy.motion.stream_body import StreamBody
from loopy.prompts.play import play_instructions
from loopy.providers import gpt_tools
from loopy.providers.gpt_live import GPTConfig
from loopy.runtime.arguments import parser, validate_args
from loopy.sound import SoundPlayer, body_sounds
from loopy.sound.body_sounds import (
    APART_S,
    BODILY,
    MOST,
    RATE,
    SAME_S,
    STOPPED_S,
    WITH,
    Cue,
    Piece,
    Seldom,
    Shelf,
    laid,
    moments,
)
from loopy.sound.cheers import Cheers
from loopy.sound.room import Halt, RoomEars
from tests.test_cheers import NIGHT, NOON, always, mistaken
from tests.test_live_mind import Reader
from tests.test_live_play import Ears, Eyes
from tests.test_room_ears import needs_nets
from tests.test_stream_body import bank, play, virtual  # noqa: F401
from tools.dev import body_sounds as tool

SPEAKER_S, AHEAD_S = .31, .15  # how late the loudspeaker is on the robot, and how much of a sound it has in advance
PITCH, Z = 1, 8
SUPPLIED = not Shelf.of("marin").lacks
needs_hers = pytest.mark.skipif(not SUPPLIED, reason="The noises of her body are not distributed (assets/sound/body). tools/dev/body_sounds.py makes them")


def _tone(seconds, hz, to, loud, breath=0., seed=0):
    """A vowel, more or less."""
    t = np.arange(round(seconds * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(np.geomspace(hz, to, len(t))) / RATE
    x = (1 - breath) * sum(np.sin(k * phase) / k for k in range(1, 6)) / 1.6 + breath * np.random.default_rng(seed).normal(0, .5, len(t))
    return loud * x * np.clip(np.minimum(t, t[-1] - t) / .03, 0, 1)


def _hiss(seconds, loud, dull, seed):
    x, t = np.random.default_rng(seed).normal(0, 1, round(seconds * RATE)), np.arange(round(seconds * RATE)) / RATE
    return loud * np.convolve(x, np.ones(dull) / dull**.5, "same") * np.clip(np.minimum(t, t[-1] - t) / .03, 0, 1)


def made_up(out, voice="marin", pitch=1.):
    """Noises out of tones and hiss, which the tool cuts and levels as it does with those of a real voice. Three takes of each, and the whistles.
    The first breath of a sneeze lasts as long as a real one. A shorter one would fit in right behind her last word, even if she did not wait for its end."""
    lines, parts, at = [], [], 0
    for k, hz in enumerate(pitch * hz for hz in (230., 250., 270.)):
        for noise, sound in dict(sneeze=(_tone(.45, hz, 1.2 * hz, .15), .15, _tone(.5, hz, 1.5 * hz, .2), .1, _hiss(.15, .15, 1, k), _tone(.3, 2 * hz, hz, .35)), yawn=(_tone(1.9 + .2 * k, 1.5 * hz, .8 * hz, .25),),
                                 snore=(_hiss(.8, .12, 40, k), .25, _hiss(1.1, .2, 60, k + 9)), hiccup=(_tone(.14 + .02 * k, 1.6 * hz, 2.6 * hz, .3),),
                                 ahem=(_tone(.2, hz, hz, .2), .1, _tone(.35, hz, .9 * hz, .35)), sigh=(_tone(.9 + .1 * k, 1.1 * hz, .8 * hz, .15, .3, k),)).items():
            x = np.concatenate([np.zeros(round(part * RATE)) if isinstance(part, float) else part for part in (.3, *sound, .5)])
            lines.append(dict(name=noise, begin=at, end=at + len(x)))
            parts.append(x)
            at += len(x)
    (out / "raw").mkdir(parents=True)
    sf.write(out / "raw/made1.wav", np.concatenate(parts), RATE, "PCM_16")
    (out / "raw/made1.json").write_text(json.dumps(dict(lines=lines)))
    tool.make(voice, out, {})


@pytest.fixture(scope="module", autouse=True)
def her_noises(tmp_path_factory):
    """Hers if somebody has made some here, and else made-up ones. What a movement does with them is the same."""
    with pytest.MonkeyPatch.context() as patch:
        if not SUPPLIED:
            patch.setattr(body_sounds, "FOLDER", tmp_path_factory.mktemp("body"))
            made_up(body_sounds.FOLDER / "marin")
            made_up(body_sounds.FOLDER / "Kore", "Kore", .85)
        yield body_sounds.FOLDER


@pytest.fixture(scope="module")
def shelf():
    return Shelf.of("marin", seed=1)


# The noises themselves.


@pytest.mark.parametrize("voice", ["marin", "Kore"])
def test_there_are_two_to_six_takes_of_each_as_soft_as_her_humming_and_none_begins_or_ends_with_a_click(her_noises, voice):
    shelf = Shelf.of(voice, seed=1)
    if SUPPLIED and shelf.folder.name != voice:
        pytest.skip(f"Nobody has made them in the voice of {voice} here, so she borrows those of the first")
    assert shelf.folder.name == voice
    for noise in NOISES:
        takes = shelf.takes[noise]
        assert 2 <= len(takes) <= 6
        for pieces in takes.values():
            assert max(np.abs(p.samples).max() for p in pieces.values()) < .5  # she speaks with peaks of .9
            for piece in pieces.values():
                assert max(np.abs(piece.samples[:20]).max(), np.abs(piece.samples[-20:]).max()) < .012
                assert 0 <= piece.mark <= len(piece.samples) / RATE + 1e-3


def test_a_voice_without_noises_of_its_own_gets_those_of_the_first():
    assert Shelf.of("foghorn").folder == Shelf.of("marin").folder


@pytest.mark.parametrize("skill", [*WITH, "perk_up"])
def test_every_clip_says_where_the_head_does_what_a_noise_goes_with(bank, skill):  # noqa: F811
    for clip in bank.clips(skill):
        at, up = moments(clip), lambda s, clip=clip: -clip.sample(s)[PITCH]
        if skill == "sneeze":
            assert len(at["lifts"]) >= 2 and at["lifts"][-1] < at["lets_go"] and up(at["lets_go"] + .4) < up(at["lets_go"]) - 10
        elif skill in ("yawn", "relief"):
            assert at["half"] < at["lets_go"] and up(at["lets_go"]) > 3 and up(at["lets_go"] + .9) < up(at["lets_go"]) - 5
        elif skill == "doze":
            assert up(at["sinks"] - 1.4) < -12 and up(at["sinks"]) > -4 and up(at["sinks"] + 1.) < -8  # she has just caught herself
        elif skill == "hiccup":
            assert len(at["hops"]) == 2 and all(clip.sample(t + .12)[Z] > clip.sample(t - .12)[Z] + .004 for t in at["hops"]) and np.diff(at["hops"])[0] > .7
        else:
            assert .3 < at["rises"] < .9 and up(at["rises"] + .3) > up(at["rises"] - .2)


def test_a_piece_meets_its_moment_and_one_that_is_too_late_is_left_out():
    x, y = np.full(RATE // 4, .1, np.float32), np.full(RATE // 2, .2, np.float32)
    cue = Cue("sneeze", "a", ((1., Piece(x, .25)), (1.2, Piece(y, .1))))
    samples, first = laid(cue, 100., 1., 100.)
    assert first == pytest.approx(100.75) and np.argmax(samples > .15) / RATE == pytest.approx(.35)
    samples, first = laid(cue, 100., .5, 100.)  # at half the pace everything is twice as far away, and as long as it was
    assert first == pytest.approx(101.75) and np.argmax(samples > .15) / RATE == pytest.approx(.55)
    samples, first = laid(cue, 100., 1., 100.95)
    assert first == pytest.approx(101.1) and samples[0] == pytest.approx(.2)  # the breath before it is over
    assert laid(cue, 100., 1., 101.15)[1] == pytest.approx(101.15) and laid(cue, 100., 1., 101.3) is None
    crowded = Cue("sneeze", "a", ((1.2, Piece(x, .1)), (1.2, Piece(y, .1))))
    assert laid(crowded, 0., 1., 0.)[1] < 1.1 - .25 and np.abs(laid(crowded, 0., 1., 0.)[0]).max() == pytest.approx(.2)  # and one after the other


# A fresh checkout has none of them.


def test_a_folder_counts_only_if_it_has_every_noise_and_says_what_it_lacks(her_noises, monkeypatch, tmp_path):
    monkeypatch.setattr(body_sounds, "FOLDER", tmp_path)
    assert Shelf.of("marin").lacks == "noises.ogg and noises.json"
    hers, own = ((her_noises / "marin" / name).read_bytes() for name in body_sounds.FILES), tmp_path / "foghorn"
    own.mkdir()
    for name, data in zip(body_sounds.FILES, hers, strict=True):
        (own / name).write_bytes(data)
    assert not Shelf.of("foghorn").lacks and Shelf.of("foghorn").folder == own and Shelf.of("gleam").lacks  # a voice borrows only from the first
    about = json.loads((own / "noises.json").read_text())
    (own / "noises.json").write_text(json.dumps(about | dict(takes=[take for take in about["takes"] if take["noise"] not in ("hiccup", "sigh")])))
    assert Shelf.of("foghorn").lacks == "hiccup, sigh"
    (own / "noises.json").write_text("{half")
    assert Shelf.of("foghorn").lacks == "a file that can be read (JSONDecodeError)"
    own.rename(tmp_path / "marin")
    assert Shelf.of("foghorn").folder == own  # and nobody borrows from one that lacks something


def test_without_them_she_starts_says_once_what_is_missing_and_moves_in_silence(bank, virtual, monkeypatch, tmp_path, caplog):  # noqa: F811
    monkeypatch.setattr(body_sounds, "FOLDER", tmp_path)

    async def session(p, ears, heard):
        assert p.body.aloud is None and p.body.mind.aloud is None and p.body.mind.pastime.aloud is None
        since = p.host.clock()
        p.perform(dict(skill="sneeze"))
        await asyncio.sleep(4.)
        assert np.ptp(p.robot.since(since)[:, PITCH]) > 8 and not heard
        p.ask(perform=dict(steps=[dict(skill="yawn")]), with_sound="yawn")  # which her voice may still make, as with the switch off
        p.policy.offer_words("u:1", "Loopy, stop!", p.host.clock())
        await asyncio.sleep(1.)
        assert p.body.stream.stopped and p.body.fault is None and not heard
    with caplog.at_level(logging.WARNING, "loopy.stream_body"):
        virtual(in_a_room(bank, session))
    told, = (r.getMessage() for r in caplog.records if "noises" in r.getMessage())
    assert all(word in told for word in ("not supplied", "in silence", "noises.ogg and noises.json", str(tmp_path), "tools/dev/body_sounds.py"))


@pytest.mark.parametrize("there", [True, False])
def test_neither_the_voice_nor_its_helper_is_promised_a_noise_that_is_not_there(monkeypatch, there):
    from loopy.providers import gpt_live
    from loopy.runtime import app
    configs = []
    monkeypatch.setattr(gpt_live, "GPTLiveProvider", lambda *_, config, **more: configs.append(config))
    host = SimpleNamespace(runtime=None, outputs=None, hub=None, motion=SimpleNamespace(expression=None), coordination=None, situation=lambda: None, activity_effect=None, on_tool=None, observe_provider=None,
                           provider_continuation=None, live_body_context=None, wakes=1, body_policy=SimpleNamespace(stream=SimpleNamespace(aloud=object() if there else None), conversation=True))
    app.provider_factory(parser().parse_args(["--live-model", "gpt-live-1.2", "--body-controller", "gemma", "--body-sounds", "on"]), "unused-fake-key")(host)
    config, = configs
    tools = gpt_tools.catalog(config, {"runtime_sleep"}, composes=True)
    told = gpt_tools.delegation(tools)["responses"]["instructions"] + play_instructions(config, {"runtime_sleep"}, functions={t["name"] for t in tools})
    assert ("body_noise" in {t["name"] for t in tools}, "Noises of your body" in told, gpt_tools.ITSELF in told) == (there,) * 3


@pytest.mark.parametrize("there", [True, False])
def test_play_goes_on_without_them_and_tells_what_is_missing(monkeypatch, tmp_path, there):
    from loopy.runtime import config
    from tools.robot import preflight
    if not there:
        monkeypatch.setattr(body_sounds, "FOLDER", tmp_path)
    chosen = config.validate(config.play_defaults() | dict(body_motion="stream", body_sounds="on"))
    missing = config.readiness(chosen)
    assert ("body_sounds" in missing) != there and config.effective(chosen, missing)["body_sounds"] == "on"  # the app finds out for itself, and its log says so too
    assert there or all(word in missing["body_sounds"]["remedy"] for word in ("not supplied", "noises.json", "in silence", "set body_sounds=off"))
    rows = {}
    for row in preflight.local_rows(preflight.choose(body_sounds="on")):  # what comes after that asks the Mac
        rows[row["name"]] = row
        if row["name"] == "Play's own check":
            break
    assert ("noises of her body" in rows) != there and "noises" not in rows["Play's own check"]["detail"]
    assert there or rows["noises of her body"]["ok"] and "not supplied" in rows["noises of her body"]["detail"]


# How often.


def seldom(clock=NOON):
    return Seldom(Cheers(seed=1, clock=clock))


def test_they_are_far_apart_and_none_comes_again_soon():
    s, heard = seldom(), []
    for now in np.arange(0., 4 * 3600., 5.):
        noise = NOISES[int(now) % 7]
        if s.may(now, noise):
            s.made(now, noise)
            heard.append((now, noise))
    times = [t for t, _ in heard]
    assert all(b - a >= APART_S or (x, y) == ("yawn", "snore") for (a, x), (b, y) in zip(heard, heard[1:], strict=False)) and len(times) > 40
    for noise in NOISES:
        mine = [t for t, n in heard if n == noise]
        assert len(mine) >= 2 and min(np.diff(mine)) >= SAME_S[noise] and len(mine) <= MOST.get(noise, math.inf)


@pytest.mark.parametrize("why", ["at night", "quiet", "about to answer", "a stop"])
def test_there_are_moments_for_none(why):
    s = seldom(NIGHT if why == "at night" else NOON)
    assert s.may(100., "sneeze") == (why != "at night")
    if why == "quiet":
        s.cheers.told(100., 1, "Shh, be quiet please, the geese are counting.")
        assert not s.may(1000., "sneeze")
    elif why == "about to answer":
        s.cheers.told(100., 1, "Loopy, my oldest goose died this morning.")
        assert not s.may(106., "sneeze") and s.may(110., "sneeze")
    elif why == "a stop":
        s.stopped = 100.
        assert not s.may(100. + STOPPED_S - 1, "sneeze") and s.may(100. + STOPPED_S + 1, "sneeze")


def test_one_that_somebody_has_asked_for_makes_her_wait_as_well_and_uses_up_none():
    s = seldom()
    for k in range(5):
        s.made(10. * k, "ahem", asked=True)
    assert not s.may(100., "whistle") and s.may(40. + SAME_S["ahem"], "ahem")


# The body with them, in a room.


class Room(Ears):
    speaker_s, reports = SPEAKER_S, ("music_start", "music_stop", "drop")

    def __init__(self):
        super().__init__()
        self.hers = []

    def snaps(self, at, seconds):
        self.hers.append((at, seconds))


async def in_a_room(bank, during, voice="marin"):  # noqa: F811
    """``during(p, ears, heard)`` with everything that comes out of the loudspeaker as (when it is heard in the room, 20 ms)."""
    ears, mind, eyes, heard = Room(), LiveMind(Reader()), Eyes(), []

    async def film():
        while True:
            eyes.look()
            await asyncio.sleep(1 / 15)
    filming = asyncio.create_task(film())
    async with play(bank, ears=ears, eyes=eyes, mind=mind, body_sounds=voice) as p:
        player, audio = SoundPlayer(), p.host.audio
        player.attach(audio)
        audio.sound_ahead = player.mixer.lead_fn = lambda: AHEAD_S
        p.body.player, p.body.cheers = player, always(noises=())
        if p.body.aloud is not None:
            p.body.aloud.seldom.cheers = p.body.cheers

        async def speaker():
            while True:
                await asyncio.sleep(.02)
                if player.mixer.wants_idle():
                    x = player.mixer.mix(np.zeros(480, np.float32))
                    if np.abs(x).max() > 0:
                        player.mixer.mark_admitted(player.mixer.serial, p.host.clock())
                        heard.append((p.host.clock() + AHEAD_S + SPEAKER_S, x))
        sounding = asyncio.create_task(speaker())
        await asyncio.sleep(3.)
        await during(p, ears, heard)
        sounding.cancel()
    filming.cancel()


def asks(p, noise):
    return p.ask(**{k: v for k, v in gpt_tools.normalize("body_noise", dict(noise=noise))[1].items() if k == "perform"})


def loud(heard, share=.3):
    """When it is loud for the first time, and for the last."""
    most = max(np.abs(x).max() for _, x in heard)
    times = [at for at, x in heard if np.abs(x).max() > share * most]
    return times[0], times[-1]


@pytest.mark.parametrize("noise", NOISES)
def test_asked_for_one_she_does_it_with_its_noise_and_says_that_it_was_hers(bank, virtual, noise):  # noqa: F811
    async def session(p, ears, heard):
        told, p.policy.lookout = [], SimpleNamespace(tell=lambda content, scope, *, response: told.append((content, response)), anew=lambda **_: None, close=lambda: None)
        since = p.host.clock()
        assert asks(p, noise)["status"] == "accepted"
        await asyncio.sleep(9.)
        first, last = loud(heard)
        assert .5 < first - since < 4.5 and last - first < 8.
        assert p.body.aloud.seldom.heard[0][1:] == (noise, True) and len(p.body.aloud.seldom.heard) == 1
        (content, response), = told
        assert content["kind"] == "noise_of_your_own" and not response and "Everybody heard it" in content["note"]
        assert ears.hers and all(begins - .1 < heard[0][0] - SPEAKER_S for begins, _ in ears.hers[:1])
        p.policy.lookout = None
    virtual(in_a_room(bank, session))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_sneeze_bursts_as_the_head_goes_down_and_a_yawn_opens_as_it_goes_up(bank, virtual, seed):  # noqa: F811
    async def session(p, ears, heard):
        p.body.aloud.shelf.rng.seed(seed)
        for noise in ("sneeze", "yawn", "sigh"):
            heard.clear()
            since = p.host.clock()
            asks(p, noise)
            await asyncio.sleep(8.)
            rows = p.robot.since(since)
            up = -rows[:, PITCH]
            times = since + np.arange(len(up)) * .02 + aloud.BEHIND_S  # when the head is where it was told to be
            low = int(np.argmin(up[:250]))
            top = int(np.argmax(up[:low]))
            falls = times[top + int(np.argmax(up[top:low] < up[top] - .1 * (up[top] - up[low])))]
            if noise == "sneeze":
                quiet = [b for (a, _), (b, _) in zip(heard, heard[1:], strict=False) if b - a > .021 or b - falls > -.2]
                bursts = min(quiet, key=lambda at: abs(at - falls))
                assert abs(bursts - falls) < .2 and loud(heard)[1] < times[low] + .9
            elif noise == "yawn":
                assert since < loud(heard, .1)[0] < times[top] + .1 and loud(heard, .1)[1] > falls - .6
            else:
                assert abs(loud(heard)[0] - falls) < .3
            await asyncio.sleep(3.)
    virtual(in_a_room(bank, session))


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("how", ["a word", "the ear alone", "the backend"])
def test_a_stop_ends_it_with_the_movement(bank, virtual, noise, how):  # noqa: F811
    async def session(p, ears, heard):
        asks(p, noise)
        mixer = p.body.player.mixer
        await p.until(lambda: mixer.snapshot()[0] == "play" and mixer.admitted, 6.)
        await asyncio.sleep(.06)
        assert mixer.snapshot() == ("play", noise)
        now = p.host.clock()
        if how == "a word":
            p.policy.offer_words("u:1", "Loopy, stop!", now)
        elif how == "the backend":
            p.stop()
        else:
            halts = [Halt(now - .25, "stop", False)]
            ears.stops = lambda: [halts.pop()] if halts else []
        for sequence in range(1000, 1006):
            p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=sequence, captured_at=p.host.clock()))
            await asyncio.sleep(.02)
        assert mixer.snapshot()[0] == "idle" and p.body.stream.stopped
        n, still = len(heard), p.host.clock()
        await asyncio.sleep(1.4)
        assert len(heard) == n and np.abs(heard[-1][1][-1]) < .02  # nor does what was still to come
        assert np.ptp(p.robot.since(still + .5)[:, :3], axis=0).max() < 1.
    virtual(in_a_room(bank, session))


def on_her_own(p, noise):
    """As ``judgment.pastime`` would have it: the reaction, and what it had in mind."""
    step = gpt_tools.NOISY[noise]
    mood, tempo = dict(sneeze=("startled", .6), hiccup=("startled", .6), yawn=("sleepy", .2), doze=("sleepy", .05)).get(step.skill, ("calm", .05 if noise == "ahem" else .2))
    option = pastime._r(step.skill, mood, .6, tempo, 9. if noise == "snore" else 1.)
    from loopy.judgment.reaction import Reaction
    reaction, now = Reaction("start", step.skill, "", None, mood, .6, tempo, hold_s=option.hold, note=pastime.SAYS["dream"]), p.host.clock()
    assert p.body.react(now, reaction, why="by herself")
    p.body.aloud.thought(reaction, (None, pastime.Beat(option, noise="" if step.skill in WITH else noise), now))


async def alone(p):
    """So long after everything that she may."""
    step = p.body.mind.step
    p.body.mind.step = lambda *a, **k: step(*a, **k)._replace(reaction=None, reflex=None)  # and has no ideas of her own meanwhile
    await asyncio.sleep(20.)
    assert p.body.aloud.may("sneeze")


@pytest.mark.parametrize("noise", NOISES)
def test_by_herself_she_can_be_heard_once_and_then_moves_in_silence(bank, virtual, noise):  # noqa: F811
    async def session(p, ears, heard):
        await alone(p)
        on_her_own(p, noise)
        await asyncio.sleep(16.)
        assert heard and [row[1:] for row in p.body.aloud.seldom.heard] == [(noise, False)]
        n = len(heard)
        on_her_own(p, noise)
        await asyncio.sleep(16.)
        assert len(heard) == n
    virtual(in_a_room(bank, session))


@pytest.mark.parametrize("noise", NOISES)
def test_somebody_who_begins_to_speak_just_before_is_not_sneezed_at(bank, virtual, noise):  # noqa: F811
    async def session(p, ears, heard):
        await alone(p)
        on_her_own(p, noise)
        mixer = p.body.player.mixer
        await p.until(lambda: mixer.snapshot()[0] == "wait", 6.)
        ears.talking = True
        await asyncio.sleep(.1)
        assert mixer.snapshot()[0] == "idle"
        ears.talking = False  # one short word, and still she does not go on with it
        await asyncio.sleep(16.)
        assert not heard and not p.body.aloud.seldom.heard
    virtual(in_a_room(bank, session))


@pytest.mark.parametrize("why", ["somebody speaks", "she speaks", "she has just spoken", "music", "somebody is sad", "it is to be quiet", "she was stopped", "sounds are off"])
def test_by_herself_she_keeps_it_in_when_it_does_not_fit(bank, virtual, why):  # noqa: F811
    async def session(p, ears, heard):
        await alone(p)
        body, now = p.body, p.host.clock()
        if why == "somebody speaks":
            ears.talking = True
            await asyncio.sleep(.3)
        elif why in ("she speaks", "she has just spoken"):
            p.say(*["words"] * (12 if why == "she speaks" else 2))
            await asyncio.sleep(.5 if why == "she speaks" else 4.)
        elif why == "music":
            body.music = True
        elif why == "somebody is sad":
            feel = body.mind.judge.read.watcher.feel
            feel.grief_until = feel.t + 60.
        elif why == "it is to be quiet":
            body.cheers.told(now, 1, "please be quiet, the tuba is asleep")
        elif why == "she was stopped":
            body.stopped_at = now
        else:
            body.player = None
        on_her_own(p, "sneeze")
        await asyncio.sleep(5.)
        assert not heard
    virtual(in_a_room(bank, session))


def test_a_sneeze_that_somebody_wanted_comes_as_soon_as_she_has_stopped_speaking(bank, virtual):  # noqa: F811
    async def session(p, ears, heard):
        p.say("okay", gap=.3)
        await asyncio.sleep(.1)
        asks(p, "sneeze")
        await asyncio.sleep(6.)
        assert heard and p.body.aloud.seldom.heard
    virtual(in_a_room(bank, session))


def test_she_snores_with_the_breath_that_she_has_there(bank, virtual):  # noqa: F811
    async def session(p, ears, heard):
        p.body.aloud.rng.choice = lambda _: 2
        since = p.host.clock()
        asks(p, "snore")
        await asyncio.sleep(16.)
        groups = [heard[0][0], *(b for (a, _), (b, _) in zip(heard, heard[1:], strict=False) if b - a > 1.6)]
        assert len(groups) == 3
        for at in groups[1:]:  # each of the later ones begins while her torso is on its way up
            begins, lasts = p.body.stream.breathes(at - .6 * 5.27)
            assert 0 <= at - aloud.BEHIND_S - begins < .3 * lasts and lasts == pytest.approx(1 / .19)
        assert groups[0] - since > 1.5 and len(p.body.aloud.seldom.heard) == 1  # and all of it is one snore
    virtual(in_a_room(bank, session))


def test_another_movement_takes_its_noise_with_it(bank, virtual):  # noqa: F811
    async def session(p, ears, heard):
        asks(p, "yawn")
        mixer = p.body.player.mixer
        await p.until(lambda: mixer.snapshot()[0] == "play", 6.)
        p.perform(dict(skill="nod"))
        await asyncio.sleep(.5)
        assert mixer.snapshot()[0] == "idle"
    virtual(in_a_room(bank, session))


def test_a_fault_of_the_noises_leaves_her_moving_in_silence(bank, virtual):  # noqa: F811
    async def session(p, ears, heard):
        p.body.aloud.shelf.cues = None
        asks(p, "sneeze")
        await asyncio.sleep(3.)
        assert p.body.aloud is None and p.body.fault is None and np.ptp(p.robot.since(p.host.clock() - 3.)[:, PITCH]) > 8 and not heard
    virtual(in_a_room(bank, session))


# Her own ears.


@needs_nets
@needs_hers
@pytest.mark.parametrize("left", [.04, .015])
def test_her_ears_take_none_of_them_for_a_clap_for_music_or_for_somebody(shelf, left):
    """The robot's canceller leaves .005 to .02."""
    assert mistaken([np.concatenate([p.samples for p in take.values()]) for takes in shelf.takes.values() for take in takes.values()], left) == []


def test_what_is_sudden_while_she_sneezes_is_hers_and_a_stop_is_still_a_stop():
    ears = RoomEars(late_s=.37, loop_s=.62)
    ears.since = -math.inf
    ears.snaps(100., 1.5)
    at = 100.6 + ears.delays[1] - ears.delays[0]
    assert ears._doubtful(at) and not ears._doubtful(at, sharp=False)
    assert not ears._somebodys(SimpleNamespace(at=at, what="sneeze")) and not ears._doubtful(at + 3.)


# What she does by herself.


def there(t, **moves):
    from tests.test_live_mind import person
    return person(t, **moves)


class Lets:
    def __init__(self, *noises):
        self.noises = noises

    def may(self, noise):
        return noise in self.noises


def thinks(aloud, seed, choose=None):
    p = pastime.Pastime(seed)
    p.aloud = aloud
    x = SimpleNamespace(arousal=.5, valence=.3, exploration=.5, ease=.9, facing=0., busy=False, eyes=False, company=None, doing=SimpleNamespace(skill="still", left=0.))
    seen = SimpleNamespace(t=5000., sights=[])
    if choose:
        p.rng.choices = lambda kinds, weights: [choose] if choose in kinds and weights[kinds.index(choose)] > 0 else ["dream"]
    p._think(seen, x)
    return p


def test_without_noises_she_has_the_ideas_that_she_always_had():
    for seed in range(40):
        a, b = thinks(None, seed), thinks(Lets(), seed)
        assert (a.kind, [beat.option for beat in a.plan], a.rng.random()) == (b.kind, [beat.option for beat in b.plan], b.rng.random())


def test_she_whistles_looking_up_and_away_and_only_while_it_can_be_heard():
    beat, = thinks(Lets("whistle"), 1, "whistle").plan
    assert beat.noise == "whistle" and beat.option.skill == "daydream"
    assert thinks(Lets("sneeze"), 1, "whistle").kind == "dream"
    assert {thinks(Lets("sneeze"), seed, "odd").plan[0].option.skill for seed in range(12)} == {"sneeze"}


def test_she_clears_her_throat_only_for_somebody_who_has_not_looked_at_her_for_long():
    near = SimpleNamespace(id="a", ago=.1, signs=(), moves={}, kind="person")
    x = SimpleNamespace(company=("a", 10.), busy=True, ease=.9, valence=.3, facing=40.)
    p = pastime.Pastime(1)
    p.somebody = "a", 10., 3000.
    seen = SimpleNamespace(t=3000., sights=[near])
    p.met_at, p.talked_at, p.sound_at = 3000. - pastime.UNSEEN_S - 1, 0., 0.
    assert p._wants_them(seen, x)
    for name, value in dict(met_at=2900., talked_at=2900., sound_at=2995., coughed_at=2800.).items():
        was = getattr(p, name)
        setattr(p, name, value)
        assert not p._wants_them(seen, x), name
        setattr(p, name, was)
    near.signs = ("a hand at the head",)
    assert not p._wants_them(seen, x)
    p._ahem(3000., x)
    assert [beat.noise for beat in p.plan] == ["", "ahem", "", ""] and p.plan[1].option.at == ("a", 10.)


# Off, and what the voice is told.


def test_it_is_off_unless_somebody_asks_for_it_and_needs_the_streaming_body_and_the_player(bank, virtual):  # noqa: F811
    assert parser().parse_args([]).body_sounds == "off" and StreamBody.__init__.__kwdefaults__["body_sounds"] == "" and not GPTConfig().body_sounds
    for more in ([], ["--body-motion", "stream", "--body-controller", "gemma"], ["--sounds"]):
        with pytest.raises(ValueError, match="--body-sounds needs"):
            validate_args(parser().parse_args(["--body-sounds", "on", *more]))

    async def session(p, ears, heard):
        assert p.body.aloud is None and p.body.mind.pastime.aloud is None
        p.perform(dict(skill="sneeze"))
        await asyncio.sleep(5.)
        assert not heard
    virtual(in_a_room(bank, session, voice=""))


def test_the_voice_and_its_helper_hear_of_it_only_when_it_is_on():
    def told(**more):
        config = GPTConfig(gemma_body=True, conversational_body=True, **more)
        tools = gpt_tools.catalog(config, {"runtime_sleep"}, composes=True)
        names = {t["name"] for t in tools}
        return names, gpt_tools.delegation(tools)["responses"]["instructions"], play_instructions(config, {"runtime_sleep"}, functions=names)
    (names, helper, voice), (more, louder, aware) = told(), told(body_sounds=True)
    assert more - names == {"body_noise"} and "sneeze" not in helper.lower() and "body_noise" in louder
    assert "‘sigh’" in voice and "Noises of your body" not in voice and "Noises of your body" in aware and "‘sigh’, " not in aware
    assert louder.replace(gpt_tools.ITSELF, "") == helper


@pytest.mark.parametrize("noise", NOISES)
def test_a_noise_that_was_asked_for_is_a_performance_of_one_step(noise):
    name, args = gpt_tools.normalize("body_noise", dict(noise=noise))
    plan = read_performance(args["perform"])
    assert name == "direct_body" and args["purpose"] == "request" and plan.steps == (gpt_tools.NOISY[noise],) and plan.steps[0].noise == noise
    assert "noise" not in Performance((Step("sneeze"),)).data()["steps"][0]


def test_a_scene_that_begins_with_her_sneeze_does_not_wait_for_her_voice(bank, virtual):  # noqa: F811
    assert all(BODILY.search(name) for name in ("sneeze", "[sigh]", "Haaah", "achoo", "yawning", "ahem", "phew")) and not BODILY.search("laugh")

    async def session(p, ears, heard):
        scene = [dict(skill="sneeze"), dict(skill="side_eye", target="speaker")]
        assert "in 5 s without it" not in p.ask(perform=dict(steps=scene), with_sound="achoo")["result"]
        await asyncio.sleep(3.)
        assert heard
        assert "in 5 s without it" in p.ask(perform=dict(steps=[dict(skill="laugh")]), with_sound="laugh")["result"]
    virtual(in_a_room(bank, session))


def test_the_breath_of_her_rest_is_where_the_engine_says(bank):  # noqa: F811
    stream = SimpleNamespace(idle_at=np.array([.1, .2, .3, 2.]))
    since, lasts = MotionStream.breathes(stream, 50.)
    z = lambda t: math.sin(2 * math.pi * .19 * t + 2.)  # noqa: E731
    assert 50. <= since < 50. + lasts and z(since) == pytest.approx(-1) and z(since + lasts / 2) == pytest.approx(1)


def test_the_noises_are_ready_before_she_moves():
    began = time.perf_counter()
    Aloud(SimpleNamespace(cheers=always(), seed=1), "marin")
    assert time.perf_counter() - began < 3.


# Making them in Kore's voice. Nobody is paid here: a stand-in answers.


class Studio:
    """Gemini Live 1, as far as the tool needs it. ``says`` has the words for a line that she does not say as she should."""

    asked, says, usd = [], {}, 0.

    def __init__(self, key, url):
        self.pcm = bytearray()

    async def start(self, settings):
        assert settings["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore" and "tools" not in settings

    async def send(self, data):
        self.line = data["realtimeInput"]["text"]
        self.asked.append(self.line)
        said = next((words for line, words in self.says.items() if line in self.line), self.line.partition("<say>")[2].partition("</say>")[0])
        self.events = [dict(serverContent=dict(outputTranscription=dict(text=said), modelTurn=dict(parts=[said]))), dict(usageMetadata={}, serverContent=dict(turnComplete=True))]

    async def recv(self):
        return self.events.pop(0)

    def receive_audio(self, part):
        if part == "nothing":
            return False
        self.pcm.extend(np.concatenate([np.zeros(RATE // 2), 9000 * np.ones(RATE // 2), np.zeros(RATE)]).astype("<i2").tobytes())
        return True

    async def close(self):
        pass


@pytest.fixture
def studio(monkeypatch):
    from loopy.providers import live1

    monkeypatch.setattr(live1, "Live1Peer", type("Peer", (Studio,), dict(asked=[], says={})))
    monkeypatch.setattr(tool, "paid_calls", lambda: SimpleNamespace(reserve=lambda *_: None, settle=lambda *_: None))
    monkeypatch.setenv("GEMINI_API_KEY", "nobody-is-asked")
    return live1.Live1Peer


def test_her_short_replies_are_cut_at_their_edges_and_only_what_she_said_rightly_is_kept(studio, monkeypatch, tmp_path, capsys):
    from loopy.sound import kore

    studio.says = {"roll call": "I don't do roll calls, sorry.", "giggle": ""}
    with pytest.raises(SystemExit, match="^These did not come out right: roll. "):
        asyncio.run(tool.replies(tmp_path))
    assert sum("roll call" in line for line in studio.asked) == 3 and sum("Hang on a second." in line for line in studio.asked) == 1
    monkeypatch.setattr(kore, "FOLDER", tmp_path)
    kore.lines.cache_clear()
    assert {*kore.lines()} == {*kore.PAUSES, "giggle"}
    studio.says = {}
    asyncio.run(tool.replies(tmp_path))  # and it asks only for what is missing
    assert "roll call" in studio.asked[-1] and len(studio.asked) == len(kore.WORDS) + 3
    kore.lines.cache_clear()
    assert {*kore.lines()} == {*kore.WORDS} and .5 < len(kore.lines()["wait"][1]) / 2 / RATE < .7
    kore.lines.cache_clear()


def test_a_session_for_her_noises_leaves_out_what_made_no_sound_and_is_not_made_twice(studio, tmp_path):
    studio.says = {"*hic*": "nothing", "Hhic!": "nothing"}
    asyncio.run(tool.record("Kore", tmp_path, 1))
    assert sorted(p.name for p in (tmp_path / "raw").iterdir()) == ["acts1.json", "acts1.wav", "reads1.json", "reads1.wav"]
    lines, (sound, rate) = json.loads((tmp_path / "raw/acts1.json").read_text())["lines"], sf.read(tmp_path / "raw/acts1.wav")
    assert rate == RATE and lines[0]["begin"] == 0 and lines[-1]["end"] == len(sound) and all(a["end"] == b["begin"] for a, b in zip(lines, lines[1:], strict=False))
    assert len(lines) == len(tool.ASKS) - 2 and not any("*hic*" in line["asked"] for line in lines)
    before = len(studio.asked)
    asyncio.run(tool.record("Kore", tmp_path, 1))
    assert len(studio.asked) == before


def test_nothing_is_asked_without_a_key(monkeypatch, capsys):
    for words, name in ((["record", "Kore", "out"], "GEMINI_API_KEY or GOOGLE_API_KEY"), (["replies", "Kore", "out"], "GEMINI_API_KEY"), (["record", "marin", "out"], "OPENAI_API_KEY"), (["replies", "marin", "out"], "Only Kore")):
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setattr("sys.argv", ["body_sounds.py", *words])
        with pytest.raises(SystemExit):
            tool.main()
        assert name in capsys.readouterr().err

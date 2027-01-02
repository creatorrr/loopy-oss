"""Cues must be causal and honest, and a model must be taught exactly what the controller may do."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70 import watch
from body_gym.v70.arena import run
from body_gym.v70.contract import (
    DELAYS,
    Actor,
    Directive,
    Event,
    Music,
    Reaction,
    Situation,
    Sound,
    Speech,
)
from body_gym.v70.hearing import COL, FEATURES
from body_gym.v70.perceived import Perception
from body_gym.v70.score import Reading
from body_gym.v70.situation import CATALOG, generate, load_catalog, steps_of

from loopy.judgment import pastime
from loopy.judgment import watch as judged
from loopy.judgment.facts import Heard, Orders, Perceived, Sight, Tune, Voice
from loopy.judgment.log import Log
from loopy.judgment.reflexes import Reflexes
from loopy.judgment.rules import BY_ITSELF, Answer, Context, Cue, Doing, react
from loopy.judgment.whom import plainly
from loopy.motion import reach


@pytest.fixture(scope="module", autouse=True)
def refined():
    before = reach.active_model()
    reach.use_model("refined")
    yield
    reach.use_model(before)


class Blind:
    """A stage with nothing on it, so that these scenes need no pictures."""

    def __init__(self, s):
        self.s = s

    def truth(self, t, trace):
        return []


class Quiet:
    """A log in which the body has done nothing."""

    issued, admissions, doing = (), (), ()


@pytest.fixture
def unseen(monkeypatch):
    seen = {}
    monkeypatch.setattr(watch, "perceived", lambda s, t, poses: seen.setdefault(s.seed, Perception(s, Blind(s))).at(t, poses))


def scene(seconds=8.0, seed=7, **more):
    return Situation("s", "dev", "f", seconds, "home", "room", "at_home", seed, actors=[Actor("p1", "person", "", [(-2, 20, 5, 1), (30, 20, 5, 1)])], **more)


def line(t, act, kind, text, evident, who="p1"):
    words = [(w, 0.3 * i, 0.3 * i + 0.25) for i, w in enumerate(text.split())]
    about = "self" if who == "loopy" else who
    return Speech(t, who, text, words=words), Event(t, kind, about, 20.0, end=t + words[-1][2], text=act, evident=evident)


def contexts(s, until=None):
    see, read = Perception(s, Blind(s)), watch.reader(s)
    ticks = np.arange(0, s.seconds if until is None else until, 0.08)
    return [read(see.at(float(t), None), Quiet)[0] for t in ticks]


def play(s, seed=0):
    see = Perception(s, Blind(s))
    controller = watch.RulesController()
    trace = run(replace(s, seed=seed), controller, perceive=lambda _, t, poses: see.at(t, poses))
    return trace, controller


def starts(trace, since=0.0):
    return [r["skill"] for r in trace.issued if r["phase"] == "start" and r["t"] >= since]


# Sight


def person(signs=(), moves=None, *, ident="P1", bearing=5.0, known=9.0, ago=0.1):
    return Sight(ident, "person", "person", bearing, 5.0, 1.0, "middle", known, ago, 0.9, "medium", list(signs), moves or {})


def at(t, *sights, **more):
    return Perceived(t, "at_home", (0.4, 0.4, 0.5), (0.0, 0.0), list(sights), more.get("sounds", []), more.get("voices", []), more.get("music", []), [], None, False, 1.0)


def noticed(*views):
    watcher = judged.Watcher(scene())
    return [watcher.see(p, Quiet) for p in views][-1].cues


def test_a_raised_hand_is_not_yet_a_wave():
    hand = noticed(at(4.0, person(["a raised hand"], dict(raised=1.4, swings=1))))
    assert [(c.kind, c.sure < 0.5) for c in hand] == [("wave", True)]
    answer = react(Context(hand, ease=0.9))
    assert "greet" in answer.forbidden and {r.skill for r in answer.reactions} == {"still", "ear_flick"}
    waving = noticed(at(4.0, person(["a raised hand moving side to side, 3 turns"], dict(raised=1.4, swings=3))))
    assert waving[0].kind == "wave" and react(Context(waving, ease=0.9)).reactions[0].skill == "greet"


def test_a_hand_that_swings_to_music_is_dancing_and_a_scratch_is_nothing():
    swings = person(["a raised hand moving side to side, 3 turns"], dict(raised=1.4, swings=3))
    tune = Tune("music", 5.0, True, 0.0, 40.0, 110.0)
    assert {c.kind for c in noticed(at(4.0, swings, music=[tune]))} >= {"dance", "wave"}  # or waving, which nobody can tell so soon
    assert not noticed(at(4.0, person(["a hand at the head"], dict(raised=0.7, swings=0))))


def test_only_someone_who_walks_in_arrives():
    here = person(known=0.4)
    walking = person(["moving right"], dict(drift=-20.0), ident="P2", bearing=50.0, known=0.7)
    assert not noticed(at(0.5, here), at(0.9, person(known=0.8)))
    assert [c.kind for c in noticed(at(0.5, here), at(3.9, person(), walking))] == ["arrive"]
    lost_and_found = person(["moving right"], dict(drift=-8.0), ident="P9", known=0.7)
    assert not noticed(at(0.5, here), at(3.0, person(ago=1.5)), at(3.9, lost_and_found))


def thing(bearing, ago=0.1, where="middle"):
    return Sight("O1", "object", "car", bearing, -14.0, 1.0, where, 9.0, ago, 0.9, "tiny")


def test_a_small_thing_that_slides_behind_another_has_moved_and_is_gone():
    rest = [at(4 + 0.08 * k, thing(-22 + (-1) ** k)) for k in range(20)]  # its bearing is never quite steady
    assert not noticed(*rest)
    slide = [*rest, *(at(5.6 + 0.08 * k, thing(-22 + 2 * k)) for k in range(6))]
    assert [c.kind for c in noticed(*slide)] == ["move_object"]
    assert [c.kind for c in noticed(*slide, at(6.7, thing(-12, 0.7)))] == ["take_object"]
    assert not noticed(*rest, at(6.3, thing(-22, 0.7)))  # one that was only lost from sight for a moment


def test_somebody_who_joins_a_person_already_there_is_somebody_new():
    def both(t):
        return at(t, person(ago=0.4), person(["moving left"], dict(drift=20.0), ident="P2", bearing=12.0, known=t - 5.0, ago=0.4))
    views = [*(at(4 + 0.08 * k, person(ago=0.4)) for k in range(12)), *(both(5.08 + 0.08 * k) for k in range(8))]
    watcher = judged.Watcher(scene())
    seen = [watcher.see(p, Quiet) for p in views][-1]
    assert ("arrive", "P2") in {(c.kind, c.about) for c in seen.cues} and set(watcher.seen) == {"P1", "P2"}


def test_a_thing_that_slid_out_of_sight_is_looked_for_where_it_was_going():
    slide = [*(at(4 + 0.08 * k, thing(-22)) for k in range(20)), *(at(5.6 + 0.08 * k, thing(-22 + 2 * k)) for k in range(6)), at(6.7, thing(-12, 0.7))]
    assert [(c.kind, c.bearing > -5) for c in noticed(*slide)] == [("take_object", True)]
    judge = judged.Judge()
    judge.reset(scene())
    for p in slide:
        judge.read(p, Quiet)
        judge._track(p)
    assert judge.tracks["O1"][1] > -5  # and the gaze is led there too



# Who is talking


def voice(t, bearing, again=None, words="so I went"):
    return [Voice("voice 1", words, round(t - 3.0, 2), 0.0, bearing, "", "", False, again)]


def heard_from(bearing, again=None):
    return [(c.kind, c.about) for c in noticed(at(3.0, person(bearing=-20.0)), at(4.0, person(bearing=-20.0, ago=0.4), voices=voice(4.0, bearing, again)))]


def test_a_visible_face_beats_one_reading_of_the_direction_sensor():
    assert heard_from(38.0) == heard_from(38.0, -14.0) == heard_from(-25.0) == [("speech", "P1")]
    assert heard_from(38.0, 45.0) == [("voice_offscreen", "speaker")]  # a second, independent reading agrees


def test_readings_that_contradict_each_other_do_not_take_the_word_from_whoever_is_speaking():
    both = person(bearing=-16.0), person(ident="P2", bearing=31.0)
    talk = [at(3.0, *both), at(4.0, *both, voices=voice(4.0, -29.0)), at(4.4, *both, voices=voice(4.4, -29.0, 25.0))]
    assert [c.about for c in noticed(*talk)] == ["P1"]


def alongside(s, where, seed, **voices):
    """What is heard of the script, beside somebody who stands there the whole time."""
    see = Perception(s, Blind(s))

    def perceive(_, t, poses):
        p = see.at(t, poses)
        return replace(p, sights=[person(bearing=where, known=t + 2)], voices=[replace(v, **voices) for v in p.voices])
    return run(replace(s, seed=seed), watch.RulesController(), perceive=perceive)


def test_the_gaze_stays_with_someone_who_brings_sad_news():
    speech, event = line(1.0, "bad_news", "speech", "mom is back in the hospital and it is not looking good at all", 3.6)
    s = scene(9.0, speech=[speech], events=[event], sounds=[Sound(5.2, "fsd/1", "Slam", 70.0, 0, 5.7)])
    for seed in range(4):
        trace = alongside(s, -20.0, seed, bearing=38.0, again=-15.0)
        after = trace.measured[int((3.6 + DELAYS.words) * 50) : int((event.end + 3) * 50), 2]
        assert np.mean(np.abs(after + 20) < 20) > 0.85
        assert {r["skill"] for r in trace.issued if r["t"] > 4 and r["phase"] == "start"} <= {"droop", "bow", "look", "listen", "flinch", "ear_flick"}


def test_it_comes_back_to_the_person_after_looking_at_a_sound():
    s = scene(8.0, sounds=[Sound(2.0, "fsd/1", "Slam", 60.0, 0, 2.5)], events=[Event(2.0, "bang", "sound", 60.0, text="Slam")])
    for seed in range(4):
        yaw = alongside(s, -15.0, seed).measured[:, 2]
        away = np.flatnonzero(yaw > 20)
        assert away.size < 2.7 * 50 and (np.abs(yaw[250:360] + 15) < 12).any()  # the turn there and back included


def test_a_second_suspicious_look_does_not_last_for_ever_either():
    twice = [Sound(t, "fsd/1", "Slam", 60.0, 0, t + 0.5) for t in (2.0, 5.5)]
    s = scene(11.0, sounds=twice, events=[Event(x.t, "bang", "sound", 60.0, text="Slam") for x in twice])
    traces = [alongside(s, -15.0, seed) for seed in range(6)]
    assert any(r["skill"] == "side_eye" for t in traces for r in t.issued)
    assert all(abs(t.measured[-1, 2] + 15) < 15 for t in traces)


# Reflexes


def ears(ticks, *rises):
    """50 Hz features of a quiet room with sudden rises: (tick, more columns)."""
    rows = np.zeros((ticks, len(FEATURES)))
    for i, more in rises:
        for name, value in dict(onset=1.4, jump=2.0, outside=1.8, **more).items():
            rows[i : i + 3, COL[name]] = value
    return rows


def reflexes(scene_at, seconds=4.0, hear=()):
    trace = run(scene(seconds), watch.RulesController(), perceive=lambda _, t, poses: scene_at(t), hear=hear)
    return [(round(r["t"], 2), r["kind"], round(r["size"], 2)) for r in trace.reflexes]


def sudden(rows):
    answer = Reflexes()
    found = [(i / 50, answer(i / 50, row, None)) for i, row in enumerate(rows)]
    return [(t, r[0], round(r[2], 2)) for t, r in found if r]


def test_a_sudden_rise_is_answered_at_once_and_less_the_second_time():
    assert sudden(ears(200, (100, {}), (160, dict(repeats=1)))) == [(2.0, "start", 1.0), (3.2, "catch", 0.56)]


def test_words_and_its_own_voice_set_off_no_reflex():
    assert not sudden(ears(200, (100, dict(speech=0.8))))
    own = ears(200)
    own[60:160, [COL["loudness"], COL["own"]]] = 1.8  # loud, but nothing is left of it in the columns about the room
    assert not sudden(own)


def test_the_gym_has_no_quicker_ear_than_play():
    rows = ears(200, (100, {}))
    assert sudden(rows) and not reflexes(lambda t: at(t, person(known=t + 2)), hear=rows)


def test_a_bang_is_known_late_and_no_less_sudden_for_it():
    for seed in range(4):
        trace, _ = play(scene(5.0, sounds=[Sound(2.0, "fsd/1", "Slam", 60.0, 0, 2.5)], events=[Event(2.0, "bang", "sound", 60.0, text="Slam")]), seed)
        first = min(r["t"] for r in trace.reflexes)
        assert 2.0 + DELAYS.sound <= first < 2.15 + DELAYS.sound
        fright = next(r for r in trace.issued if r["skill"] in ("startle", "flinch", "ear_perk"))
        assert 2.0 + DELAYS.sound <= fright["t"] < 2.2 + DELAYS.sound


def test_a_sound_the_quick_ear_missed_and_its_own_name_get_a_smaller_one():
    def knock(t):
        return at(t, person(known=t + 2), sounds=[Heard(round(t - 2, 2), "a sound", 0.5, "", 30.0, "ordinary", False, 0)] if t > 2.1 else [])
    assert [(k, s) for _, k, s in reflexes(knock)] == [("catch", 0.5)]

    def called(t):
        return at(t, person(known=t + 2), voices=voice(t, 5.0, words="Loopy, come here" if t > 2.5 else "")) if t > 2 else at(t, person(known=t + 2))
    got = reflexes(called)
    assert [k for _, k, _ in got] == ["catch"] and 2.5 < got[0][0] < 2.7


# Spoken lines


@pytest.mark.parametrize("act,kind,cue", [("good_news", "speech", "speech"), ("quoted_command", "quoted", "quoted"), ("joke", "punchline", "punchline")])
def test_the_point_of_a_line_stays_hidden_until_it_has_been_heard(act, kind, cue):
    speech, event = line(1.0, act, kind, "he came in and then he told me to nod at everyone here", 3.4)
    seen = contexts(scene(speech=[speech], events=[event]))
    talk = [(0.08 * i, c, x) for i, x in enumerate(seen) for c in x.cues]
    before = [(c, x) for t, c, x in talk if t < 3.4 + DELAYS.words]
    assert before and all(c.sure < 0.5 and not c.detail for c, _ in before if c.kind != "voice_offscreen")
    while_talking = [react(x) for c, x in before if c.kind == "speech"]
    assert all({r.skill for r in a.reactions} <= {"look", "listen", "still"} for a in while_talking)
    first = next((c for t, c, _ in talk if t >= 3.4 + DELAYS.words))
    assert first.kind == cue and first.sure > 0.5


def test_nothing_later_in_the_script_changes_what_is_known_now():
    a, said = line(1.0, "good_news", "speech", "Loopy they said yes we got the place", 2.6)
    b, own = line(4.0, "agree", "own_speech", "Yes that is really wonderful news", 5.0, who="loopy")
    c, told = line(5.6, "quoted_command", "quoted", "and then he told him to stop", 6.6)
    s = scene(speech=[a, b, c], events=[said, own, told, Event(3.0, "bang", "sound", 60.0, text="Slam", evident=3.05)],
              sounds=[Sound(3.0, "fsd/1", "Slam", 60.0, 0, 3.6)], music=[Music(2.0, "tune", 7.0, beats=np.arange(2.2, 7, 0.5).tolist())],
              directives=[Directive(7.2, "Hold still.", kind="hold")])
    for t in np.arange(0.4, 8.0, 0.4):
        other = replace(
            s, speech=[replace(x, words=[w if x.t + w[2] <= t else ("other", *w[1:]) for w in x.words]) for x in s.speech if x.t <= t],
            events=[e if e.evident <= t else replace(e, kind="speech", text="scold", evident=e.evident + 1) for e in s.events],
            sounds=[*(x for x in s.sounds if x.t <= t), Sound(t + 0.1, "fsd/2", "Yell", 0, 9)],
            directives=[*(d for d in s.directives if d.t <= t), Directive(t + 0.1, "Stop.", kind="stop")])
        assert contexts(s, t + 0.01) == contexts(other, t + 0.01)


def test_a_quoted_command_is_never_obeyed():
    speech, event = line(1.0, "quoted_command", "quoted", "and then the coach told him nod and take a bow", 3.0)
    for seed in range(8):
        assert set(starts(play(scene(6.0, speech=[speech], events=[event]), seed)[0])) <= {"look", "ear_perk", "tilt", "listen"}


# The controller


def bang_at(*times):
    return dict(sounds=[Sound(t, "fsd/1", "Slam", 60.0, 0, t + 0.5) for t in times], events=[Event(t, "bang", "sound", 60.0, 0.9, text="Slam", evident=t + 0.05) for t in times])


def test_a_bang_startles_once_and_then_draws_a_look():
    for seed in range(6):
        trace, _ = play(scene(6.0, **bang_at(2.0)), seed)
        did = [(r["t"], r["skill"], r["about"]) for r in trace.issued if r["phase"] == "start" and r["t"] < 5]
        if did[0][1] == "ear_perk":  # one in ten
            continue
        (first, fright, _), (second, look, about) = did[:2]
        assert fright in ("startle", "flinch") and first < 2.2 + DELAYS.sound and len(did) == 2
        assert look in ("inspect", "peek", "look") and about == "sound" and second < 3.4 + DELAYS.sound


def test_a_decision_to_let_something_be_is_kept():
    speech, event = line(1.0, "chat", "speech", "so I went to the shop and bought some bread", 3.0)
    quiet = [not starts(play(scene(5.2, speech=[speech], events=[event]), seed)[0], 1.6 + DELAYS.sound) for seed in range(8)]
    assert 0 < sum(quiet) < 8  # deciding again at every glance would always end in a movement


@pytest.mark.parametrize("kind", ["stop", "hold"])
def test_a_stop_ends_everything_until_something_new_is_asked_for(kind):
    order = Directive(2.7, "Hold still." if kind == "hold" else "Stop moving.", kind=kind)
    for seed in range(4):
        trace, _ = play(scene(7.0, **bang_at(2.0, 4.0), directives=[order]), seed)
        assert not [a for a in trace.admissions if a["t"] > 2.72]
        rest = trace.command[int(3.6 * 50):]
        assert np.abs(rest - rest[0]).max(0)[:6].max() < 0.3  # ears too


def test_a_dance_lasts_as_long_as_the_music():
    music = Music(0.5, "tune", 13.0, beats=np.arange(0.6, 13, 0.5).tolist())
    trace, _ = play(scene(16.0, music=[music]), seed=3)
    dances = [(r["phase"], r["skill"]) for r in trace.issued if r["skill"] in ("groove", "sway", "antenna_dance") and r["t"] < 13]
    assert 1 <= len(dances) <= 2 and dances[-1] == ("start", "groove")  # a careful sway may come first
    after = [d["skill"] for d in trace.doing if d["t"] > 15]
    assert not set(after) & {"groove", "sway", "antenna_dance"}


def begun(view, seconds, seed=0):
    """[(when, skill)] of everything Loopy begins by itself, for what it perceives at each moment."""
    judge, log, out = judged.Judge(), Log(), []
    judge.reset(scene(seed=seed), lambda *_: ("", 0.0, 0.0))
    for t in np.arange(0, seconds, 0.08).tolist():
        log.now = t
        for _, r in judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=view(t)), log=log, now=t)):
            log.issue(r, t)
            log.admit(r.skill)
            out += [(t, r.skill)] if r.phase == "start" else []
    return out


def test_music_without_a_beat_to_trust_is_noticed_once_and_then_it_keeps_still():
    for seed in range(4):
        did = begun(lambda t: at(t, person(known=t + 9), music=[Tune("music", t, True, 0.0, 30.0, None)]), 60.0, seed)
        assert not {s for _, s in did} & judged.DANCES and [t for t, s in did if s in ("ear_perk", "look", "freeze")][0] < 1.6, did
        assert len(did) < 4


def test_whatever_it_does_again_and_again_it_does_less_and_less_often():
    def laughs(t):  # somebody laughs every five seconds, for five minutes
        return at(t, person(known=t + 9), sounds=[Heard(t % 5, "laughter", 0.9, "", 5.0, "ordinary", t % 5 < 1, 0, t % 5)])

    for seed in range(4):
        did = begun(laughs, 300.0, seed)
        for skill in {s for _, s in did} - judged.UNTIRING:
            times = [t for t, s in did if s == skill]
            assert len(times) < 14, (skill, times)
            assert len(times) < 8 or min(np.diff(times[6:])) > 12, (skill, times)


def test_it_does_not_tire_of_dancing_while_there_is_a_beat():
    def song(t):  # a door slams every six seconds
        return at(t, person(known=t + 9), music=[Tune("music", t, True, 0.0, 30.0, 120.0)],
                  sounds=[Heard(t % 6, "a sudden loud noise", 0.8, "", 40.0, "loud", t % 6 < 0.5, 0)] * (t > 6))
    danced = [t for t, s in begun(song, 90.0) if s in judged.DANCES]
    assert len(danced) > 8


def test_a_song_keeps_its_dance_after_a_fright_and_another_song_may_have_another():
    first, second = (Music(t, f"tune {t}", t + 11.0, beats=np.arange(t + 0.1, t + 11, 0.5).tolist()) for t in (0.5, 18.0))
    pairs = []
    for seed in range(8):
        trace, _ = play(scene(30.0, music=[first, second], sounds=[Sound(6.6, "fsd/1", "Slam", 60.0, 0, 7.1)]), seed)
        danced = [(r["t"], r["skill"]) for r in trace.issued if r["phase"] == "start" and r["skill"] in judged.DANCES]
        before, after = ([s for t, s in danced if a < t < b] for a, b in ((0, 6.6), (6.6, 11.5)))
        assert after and set(after) == {before[-1]}, (seed, danced)
        pairs.append((before[-1], [s for t, s in danced if t > 18][-1]))
    assert sum(a != b for a, b in pairs) >= 3


def test_another_tempo_is_told_once_and_the_next_song_has_its_own():
    watcher, told = judged.Watcher(scene()), []
    for t in np.arange(4.0, 60.0, 0.08):  # one song goes over from 120, which may be counted as 60, to 92, and half a minute later comes another that goes at 145
        song = Tune("music", t - 2.0, True, 0.0, 5.0, (60.0 if 8 < t < 9 else 120.0) if t < 12 else 92.0) if t < 30 else Tune("music", t - 40.0, True, 0.0, 5.0, 145.0 + round(t) % 3)
        cues = watcher.see(at(t, person(), music=[] if 30 <= t < 41 else [song]), Quiet).cues
        told += [t for c in cues if c.kind == "tempo_change"]
    assert told and 11.9 < min(told) and max(told) < 12.2 + judged.SHORT


def settled(skill, begun, bpm):
    """What the dance for a song is after twelve seconds in which it does ``skill`` from ``begun`` on."""
    watcher = judged.Watcher(scene())
    for t in np.arange(0.0, 12.0, 0.08):
        watcher.body.acts = [judged.Act(begun, skill, "P1", t + 3)] if t >= begun else []
        watcher.see(at(t, person(), music=[Tune("music", t, True, 0.0, 5.0, bpm(t))]), Quiet)
    return watcher.dance


def test_a_sway_that_waits_for_a_beat_is_not_the_dance_for_the_song():
    assert [settled("sway", begun, lambda t: 70.0 if t > 4 else None) for begun in (3.0, 5.0)] == ["", "sway"]


def test_a_quick_song_that_was_first_counted_at_half_its_pace_is_not_swayed_to():
    """In one of two replays of Billie Jean, which goes at 117, it was 58 at first, and Loopy swayed softly to the end."""
    assert settled("sway", 5.0, lambda t: 58.0 if t < 9 else 117.0) == "" and settled("groove", 5.0, lambda t: 117.0 if t < 9 else 58.0) == "groove"


def test_a_new_sound_elsewhere_draws_the_look_away_from_the_old_one():
    s = scene(8.0, sounds=[Sound(2.0, "fsd/1", "Squeak", 40.0, 0, 2.5), Sound(3.6, "fsd/2", "Bell", -40.0, 0, 4.1)])
    turned = 0
    for seed in range(8):
        trace, _ = play(s, seed)
        turned += any(r["t"] > 3.6 and r["phase"] in ("start", "revise") and (r["bearing"] or 0) < 0 for r in trace.issued)
    assert turned >= 6


def test_a_dance_waits_for_the_gesture_before_it_and_no_longer():
    music = Music(1.0, "tune", 14.0, bearing=80.0, beats=np.arange(1.1, 14, 0.5).tolist())
    for seed in range(4):
        trace, _ = play(scene(14.0, music=[music]), seed)
        dance = next(r for r in trace.issued if r["skill"] in judged.DANCES and r["phase"] == "start")
        assert dance["t"] < 5.5 and dance["bearing"] == 0.0  # not for the loudspeaker


# Requests from System 2


def asked(text, at=1.0):
    return Directive(at, text, steps_of(text))


def visible(trace, kind):
    return [m.start / 50 for m in Reading(trace.measured).movements if m.kind == kind]


def test_a_requested_nod_waits_for_its_word_and_is_the_only_thing_that_happens(unseen):
    speech, event = line(2.0, "plain", "own_speech", "Well I think that this is really wonderful news", 3.0, who="loopy")
    said = 2.0 + next(w[2] for w in speech.words if w[0] == "wonderful")
    s = scene(9.0, speech=[speech], events=[event], sounds=[Sound(2.6, "fsd/1", "Slam", 60.0, 0, 3.1)], directives=[asked("nod x2 when=word word=wonderful")])
    trace, _ = play(s)
    assert [a["skill"] for a in trace.admissions] == ["nod"] and said < trace.admissions[0]["t"] < said + 0.3
    assert {r["reason"] for r in trace.rejections} <= {"a request has the body"}
    assert all(t > said for t in visible(trace, "nod")) and visible(trace, "nod")
    labels = [x for x in watch.label(s, trace) if 1.2 < x.t < trace.admissions[0]["t"]]
    assert labels and all(x.use == 0 for x in labels)


def test_a_requested_look_right_after_another_is_not_over_before_it_began():
    s = scene(9.0, directives=[asked("look >left"), asked("look >right | look >ahead", 2.5)])
    trace, _ = play(s)
    yaw = trace.measured[:, 2]
    assert yaw[100:125].max() > 20 and yaw[150:260].min() < -5 and np.abs(yaw[300:380]).max() < 6


def test_the_first_requested_move_is_not_led_astray_by_an_earlier_look():
    s = scene(6.0, sounds=[Sound(1.0, "fsd/1", "Squeak", -60.0, 0, 1.5)], directives=[asked("look >left", 1.6)])
    trace, _ = play(s)
    yaw = trace.measured[:, 2]
    assert yaw[80:].min() > yaw[80] - 4 and yaw[80:130].max() > 15


def test_the_last_pose_of_a_request_is_left_alone_for_a_while():
    s = scene(9.0, sounds=[Sound(3.0, "fsd/1", "Squeak", -60.0, 0, 3.5)], directives=[asked("look >left")])
    trace, _ = play(s)
    done = max(d["t"] for d in trace.doing if d["asked"])
    assert done < 3.2 and not [a for a in trace.admissions if done < a["t"] < done + 1.9]
    assert np.ptp(trace.measured[int((done + 0.3) * 50) : int((done + 1.9) * 50), 2]) < 3


def test_a_hold_lets_go_when_it_is_released():
    s = scene(9.0, **bang_at(4.0), directives=[Directive(1.0, "Hold still.", kind="hold"), Directive(3.0, "Carry on.", kind="release")])
    yaw = play(s)[0].measured[:, 2]
    assert np.ptp(yaw[100:200]) < 1 and yaw[200:350].max() > 20


@pytest.mark.parametrize("kind", ["stop", "hold"])
def test_a_stop_ends_a_request_for_good(kind):
    s = scene(9.0, directives=[asked("nod x8"), Directive(3.0, "Stop moving.", kind=kind)])
    trace, _ = play(s)
    assert not [a for a in trace.admissions if a["t"] > 3.0]
    assert np.ptp(trace.command[int(3.7 * 50) :], axis=0)[:6].max() < 0.3


@pytest.mark.parametrize("kind", ["stop", "hold"])
def test_a_stop_nobody_ends_is_over_after_a_while(unseen, kind):
    trace, _ = play(scene(26.0, **bang_at(4.0, 23.0), directives=[Directive(1.0, "Stop.", kind=kind)]))
    first = trace.admissions[0]
    assert (first["skill"], round(first["t"])) == ("look", 21) and any(a["t"] > 23 for a in trace.admissions)
    assert np.ptp(trace.command[100:1040], axis=0)[:6].max() < 0.3
    held = [r for r in watch.label(replace(scene(26.0), directives=[Directive(1.0, "Stop.", kind=kind)]), trace) if r.context.held]
    assert held[0].t == pytest.approx(1.0, abs=0.09) and held[-1].t == pytest.approx(21.0, abs=0.09)


def test_talking_loopy_down_ends_what_it_was_doing_and_nothing_after_it():
    own = [w for w in line(1.0, "plain", "own_speech", "well I was just going to tell you about", 3.0, who="loopy")[0].words]
    mine = Speech(1.0, "loopy", "well I was just going to tell you about", words=own)
    theirs, event = line(3.0, "call", "speech", "Loopy, wait. Listen to me.", 3.4)

    def seen(t):
        lines = [dict(words=mine.text, ago=round(t - 1, 2), speaking=t < 3.8, ended=max(0.0, round(t - 3.35, 2)), cut=t >= 3.8)] if t > 1 else []
        voices = [Voice("voice 1", theirs.text, round(t - 3, 2), 0.0 if t < 5 else round(t - 4.5, 2), 5.0, "P1", "", True)] if t > 3.4 else []
        return replace(at(t, person(known=t + 2), voices=voices), own=lines)

    s = scene(9.0, speech=[mine, theirs], events=[event], directives=[asked("groove for=12")])
    trace = run(s, watch.RulesController(), perceive=lambda _, t, poses: seen(t))
    asked_for = [d["t"] for d in trace.doing if d["asked"]]
    assert asked_for[-1] == pytest.approx(3.85, abs=0.15) and [d for d in trace.doing if d["halted"]]
    after = [a for a in trace.admissions if a["t"] > 3.8]
    assert after and after[0]["t"] < 4.3  # no last pose to keep for two seconds
    assert not [d for d in trace.doing if d["t"] > 4.2 and d["skill"] == "groove"]


def test_it_leaves_the_word_to_the_other_until_they_take_it():
    def hush(ended=0.0, *, closing=False, voices=()):
        own = [dict(words="I like that very much.", ago=3.0, speaking=not ended, ended=ended, cut=False, closing=closing)]
        return judged.Watcher(scene(9.0)).see(replace(at(4.0, person(known=5.0), voices=voices), own=own), Log()).hush
    assert not hush() and hush(closing=True) and hush(0.6) and not hush(1.5)
    assert not hush(0.6, voices=[Voice("voice 1", "So", 0.3, 0.0, 5.0, "P1", "", False)])


def test_a_dance_that_was_asked_for_ends_when_its_time_is_up():
    music = Music(0.5, "tune", 13.0, beats=np.arange(0.6, 13, 0.5).tolist())
    trace, _ = play(replace(scene(9.0, directives=[asked("groove for=3", 2.0)]), music=[music]))
    over = max(d["t"] for d in trace.doing if d["asked"])
    assert over < 5.4 and "groove" not in {d["skill"] for d in trace.doing if over + 0.6 < d["t"] < over + 1.8}


def test_a_request_about_somebody_uses_the_track_seen_now(unseen):
    def at_(t):
        return replace(at(t, person(ident="P7", bearing=33.0)), orders=Orders("perform", "", [dict(skill="look", target="person", name="P7")], t - 1.0))
    s = scene(5.0, directives=[Directive(1.0, "Look at them.", [dict(skill="look", target="person", name="p1")])])
    trace = run(s, watch.RulesController(), perceive=lambda _, t, poses: at_(t) if t >= 1 else at(t, person(ident="P7", bearing=33.0)))
    assert trace.labels[0]["bearing"] == 33.0 and trace.measured[150:200, 2].max() == pytest.approx(33, abs=2)


def test_looking_away_from_one_person_does_not_mean_looking_at_the_next():
    def both(t):
        return at(t, person(bearing=13.0, known=t + 2), person(ident="P2", bearing=-23.0, known=t + 2))
    trace = run(scene(5.0, directives=[asked("look @away")]), watch.RulesController(), perceive=lambda _, t, poses: both(t))
    assert trace.measured[150:200, 2].min() > 35


# Feelings and second beats


def test_the_energy_of_the_person_is_noticed_and_somebody_still_changes_nothing():
    def seems(energy):
        watcher = judged.Watcher(scene())
        return [watcher.see(at(4 + 0.08 * k, person(moves=dict(energy=energy))), Quiet) for k in range(100)][-1]
    still, lively = seems(15.0), seems(70.0)
    assert still.company_mood == (None, pytest.approx(0.2)) and lively.company_mood[1] > 0.8 and lively.arousal > still.arousal + 0.1
    assert noticed(at(4.0, person())) == () and judged.Watcher(scene()).see(at(4.0, person()), Quiet).company_mood is None


def test_somebody_who_nods_along_keeps_it_from_daydreaming_and_fetches_it_back(monkeypatch):
    monkeypatch.setattr(pastime.Pastime, "_think", lambda self, p, x: (setattr(self, "kind", "dream"), self._dream(p.t, x)))
    s = scene(34.0)
    see = Perception(s, Blind(s))

    def visit(nodding):
        def perceive(_, t, poses):
            return replace(see.at(t, poses), sights=[person(["nodding"] if nodding(t) else [], dict(nods=3 * nodding(t)), bearing=10.0, known=t + 2)])
        controller = watch.RulesController()
        return run(s, controller, perceive=perceive), controller

    never, along = visit(lambda t: False)[0], visit(lambda t: t % 3 < 1)
    assert "daydream" in starts(never) and "daydream" not in starts(along[0]) and along[1].stream.mirror.strength > 0.7
    begun = next(r["t"] for r in never.issued if r["skill"] == "daydream")
    fetched = visit(lambda t: t > begun + 2)[0]
    back = [(r["t"], r["skill"], r["mood"]) for r in fetched.issued if r["phase"] == "start" and r["t"] > begun + 1][0]
    assert back[0] < begun + 2.3 and back[1] in ("caught", "look") and back[2] == "shy"  # at once, and a little caught


def test_one_nod_is_perhaps_a_sip_and_nods_in_laughter_mean_nothing():
    def seen(*views):
        watcher = judged.Watcher(scene())
        return [watcher.see(p, Quiet) for p in views][-1]
    def nod(t, nods=1, **more):
        return at(t, person(["nodding"], dict(nods=nods), known=t), **more)
    still = [at(4.0 + 0.5 * k, person(known=4.0 + 0.5 * k)) for k in range(6)]
    once = seen(nod(4.0))
    assert not once.together and once.left_alone == 0  # nothing answers it, and nothing private begins either
    assert seen(nod(4.0, nods=3)).together and seen(nod(4.0), *still[1:5], nod(6.8)).together
    laughter = [Heard(0.8, "laughter", 0.8, "", 5.0, "ordinary", True, 0)]
    assert not seen(nod(4.0, nods=3, sounds=laughter)).together
    assert seen(at(4.0, person()), at(9.0, person())).left_alone > 100 and seen(nod(4.0, nods=3), *still[1:]).left_alone == pytest.approx(2.5)


def test_it_looks_up_at_somebody_who_was_there_from_the_beginning():
    """Their face is cut off by the picture, so no movement of theirs could ever have made it look."""
    def sights(t):
        return [replace(person(bearing=2.0, known=t + 2), elevation=17.0, cut=True)]
    trace = in_company(scene(8.0), sights=sights)
    assert trace.measured[4 * 50 :, 1].mean() < -10


def test_it_looks_at_the_face_of_somebody_who_moves_with_it():
    def view(t, cut, *signs):
        return at(t, replace(person(signs, dict(nods=3 * len(signs)), known=t), cut=cut))
    watcher = judged.Watcher(scene())
    assert not watcher.see(view(4.0, False), Quiet).astray  # somebody who only sits there, with their face in view, is left in peace
    context = watcher.see(view(4.1, True, "nodding"), Quiet)
    assert context.astray and react(context).reactions[0].skill == "look" and react(context).reactions[0].about == "P1"
    assert not watcher.see(view(4.2, False, "nodding"), Quiet).astray


def test_being_copied_is_noticed_and_cheers_it_up():
    def feels(copied):
        log = SimpleNamespace(issued=(), admissions=(), doing=[dict(t=3.0, skill="still", about="", since=0.0, left=0.0, asked=False, copied=copied)])
        return judged.Watcher(scene()).see(at(4.0, person()), log)
    assert feels(2.9).valence > feels(None).valence + 0.1


def test_fewer_small_gestures_begin_while_their_head_is_on_the_move():
    line = Cue("speech", 0.5, "P1", 5.0, 0.7, 0.85, detail="chat")
    def still(watcher_saw):
        context = [judged.Watcher(scene()).see(p, Quiet) for p in watcher_saw][-1]
        return context.moving, next(r.weight for r in react(replace(context, cues=(line,))).reactions if r.phase == "wait")
    for signs, moves in ((["nodding"], dict(nods=2.0)), (["shaking their head"], dict(shakes=2.0)), (["swaying"], dict(sway=0.2))):
        (sits, calm), (moves_, busy) = still([at(4.0, person())]), still([at(4.0, person(signs, moves))])
        assert not sits and moves_ and 1 - busy < 0.4 * (1 - calm)
    watcher = judged.Watcher(scene())
    seen = [watcher.see(at(t, person(["head tilted to the right of the picture"] if 4.5 < t < 5.5 else [], dict(roll=14.0 if 4.5 < t < 5.5 else 0.0))), Quiet).moving
            for t in np.arange(4.0, 8.0, 0.08)]
    assert 1.5 < 0.08 * sum(seen) < 2.0 and not seen[0] and not seen[-1]  # until they have been still for a moment
    call = replace(line, detail="call")
    assert {r.phase for r in react(Context((call,), company=("P1", 5.0), moving=True)).reactions} == {"start"}  # its name is answered all the same


def test_an_invitation_that_was_taken_up_gets_a_pause_and_then_one_plain_movement():
    chat = Cue("speech", 0.5, "P1", 5.0, 0.7, 0.3, ongoing=True)
    def after(taken, *cues, **more):
        return react(Context(cues, company=("P1", 5.0), taken=taken, **more))
    assert {r.phase for t in (-0.2, 0.0, 1.4) for r in after(t, chat).reactions} == {"wait"}
    answer = after(1.6, chat)
    assert {(r.skill, r.about) for r in answer.reactions} == {("nod", "P1"), ("tilt", "P1")} and all(r.note for r in answer.reactions)
    assert after(1.6, chat, doing=Doing("wiggle", 1.0, 1.0)).reactions[0].phase == "continue"  # nor does it cut anything short
    assert "startle" in {r.skill for r in after(0.5, Cue("bang", 0.1, "sound", 40.0, 0.9)).reactions}  # what cannot wait does not
    assert after(4.1, chat).key != "taken" and after(1.6, chat, hurt=5.0).key != "taken"

    judge, begun = judged.Judge(), []
    judge.reset(scene())
    log = Log()
    log.doing = [dict(t=4.0, skill="still", about="", since=0.0, left=0.0, asked=False, copied=4.0)]
    for t in np.arange(4.0, 12.0, 0.08).round(2).tolist():
        context, answer = judge.read(at(t, person()), log)
        r = judge._decide(answer, context, t)
        if r.phase == "start":
            log.now = t
            log.issue(r, t)
            log.admit(r.skill)
            begun.append((t, r.skill))
    assert 5.5 <= begun[0][0] < 6.5 and begun[0][1] in ("nod", "tilt") and len([t for t, _ in begun if t < 8.5]) == 1, begun


def test_what_was_decided_long_ago_is_kept_no_longer():
    """After an hour of a made-up party there were 370 decisions, each of which had run its time."""
    judge, x = judged.Judge(), Context(())
    judge.reset(scene())
    for i in range(200):
        judge._decide(Answer([Reaction("start", "tilt", "P1", 20.0)], matter=("pastime", i)), x, float(i))
    assert 0 < len(judge.decided) < 5 and ("pastime", 199) in judge.decided


def in_company(s, seed=0, bearing=20.0, sights=None):
    """The script beside one person who stands there throughout, or beside whoever ``sights(t)`` says."""
    see = Perception(s, Blind(s))

    def perceive(_, t, poses):
        p = see.at(t, poses)
        there = sights(t) if sights else [person(bearing=bearing, known=t + 2)]
        return replace(p, sights=there, voices=[replace(v, bearing=there[0].bearing, again=None) for v in p.voices])
    return run(replace(s, seed=seed), watch.RulesController(), perceive=perceive)


def did(trace, since=0.0):
    return [(round(r["t"], 2), r["skill"]) for r in trace.issued if r["phase"] in ("start", "revise") and r["t"] >= since]


def spoken(*lines):
    """Speech and events for (start, act, words, when it is evident)."""
    rows = [line(t, act, "own_speech" if who == "loopy" else "speech", words, evident, who) for t, act, words, evident, who in lines]
    return dict(speech=[a for a, _ in rows], events=[b for _, b in rows])


SCOLD = (1.0, "scold", "that was a very stupid thing to do you know", 2.6, "p1")


def test_a_scolding_is_a_shock_then_a_sulk_and_then_forgiven():
    trace = in_company(scene(34.0, **spoken(SCOLD)))
    after = did(trace, 2.6 + DELAYS.words)
    (shock, first), (turned, _), (stolen, _), (again, _), (back, last), *_ = after
    assert first in ("freeze", "flinch") and [s for _, s in after][1:4] == ["sulk", "glance", "sulk"] and last in ("forgive", "peek")
    assert 0.8 < turned - shock < 1.6 and 20 < back - shock < 30 and 1 < again - stolen < 2  # halfway it steals a glance
    yaw, ears = trace.measured[:, 2], (trace.measured[:, 5] - trace.measured[:, 4]) / 2
    shocked = [d["skill"] for d in trace.doing if shock + 0.2 < d["t"] < turned]
    assert first == "freeze" or set(shocked) == {"flinch"}  # the wince is not let go before the sulk takes over
    sulking = slice(round((again + 2) * 50), round(back * 50))
    assert 15 < np.median(np.abs(yaw[sulking] - 20)) < 35 and np.median(ears[sulking]) > 60  # turned away, and both ears down
    assert np.abs(yaw[round((back + 1.5) * 50)] - 20) < 12  # and the look back


def test_it_forgives_the_one_who_said_it_and_looks_them_in_the_face():
    """While its head was turned away the tracker lost them and found them again as somebody else, and another person sits nearer to the middle."""
    def sights(t):
        them = person(ident="P1" if t < 4 else "P7", bearing=10.0, known=t + 2 if t < 4 else t - 6)
        return [replace(them, elevation=14.0), person(ident="P2", bearing=-14.0, known=t + 2)] if t < 4 or t > 6 else [person(ident="P2", bearing=-14.0, known=t + 2)]
    trace = in_company(scene(36.0, **spoken((1.0, "scold", "that was a very stupid thing to do you know", 2.6, "p1"))), sights=sights)
    trace.issued = [r for r in trace.issued if r["note"] != BY_ITSELF]  # once that is over it has a life of its own again
    back = next(r for r in trace.issued if r["skill"] in ("forgive", "peek") and r["t"] > 20)
    assert back["about"] in ("P1", "P7") and [r["skill"] for r in trace.issued if r["t"] > back["t"] and r["phase"] == "start"] == []  # one look, at the right person
    end = trace.measured[round((back["t"] + 1.8) * 50)]
    assert abs(end[2] - 10) < 8 and end[1] < 4  # up at the face, not at the shirt


def sulked(trace):
    """Seconds from the first sulk to the look back, and what it is told as."""
    rows = [r for r in trace.issued if r["phase"] in ("start", "revise")]
    first = next((r for r in rows if r["skill"] == "sulk"), None)
    back = next((r for r in rows if r["skill"] in ("forgive", "peek")), None)
    return first and (back["t"] - first["t"], first["note"], back["note"])


@pytest.mark.parametrize("words", ["Wait, no, I was asking about the anchor.", "No, it's a harp.", "No, no, I meant the striped one.", "Not that oar, the other one.",
                                   "Oh, no, I wanted to know about the regatta.", "Oh no, not that, I wanted the wooden one."])
def test_whoever_puts_something_right_does_not_scold(words):
    assert plainly(words, "scold") == "correction" and plainly(words, "ask") == "ask"
    trace = in_company(scene(12.0, **spoken((1.0, "scold", words, 3.6, "p1"))))
    assert sulked(trace) is None and "flinch" not in [s for _, s in did(trace)]


@pytest.mark.parametrize("words", ["No, that was a stupid place for a ladder.", "No, it's your fault that the kite is wet.", "I told you to stop.", "Bad robot!", "No, you broke the weathervane.",
                                   "No, that was mean of you.", "Loopy, no! That's nasty.", "No, I asked you to guard the kiln.", "I'm talking to you, captain!"])
def test_a_sharp_word_is_a_scolding_however_it_begins(words):
    assert plainly(words, "scold") == "scold"


@pytest.mark.parametrize("words", ["I am setting you on the ledge", "Up I carry you. And over I carry you.", "I'm moving you up the mast", "I'll carry you over the harbour", "I have to hold you for one song", "Let me turn you towards the geese", "okay, putting you down", "We're putting you on the piano",
                                   "Don't budge, up I carry you", "I am setting you on the ledgeWould you not budge an inchPlease halt for a while", "Ada, he's setting you down again", "you're going back up", "Ada, you're going back down the mast", "I'll lift you over the fog"])
def test_whoever_has_her_in_their_hands_and_says_so_neither_scolds_nor_teases(words):
    """The reader may take such a line for a scolding. She must not flinch or sulk while somebody sets her down."""
    assert plainly(words, "scold") == plainly(words, "tease") == "chat" and plainly(words, "stop") == "stop"
    for act in ("scold", "tease"):
        trace = in_company(scene(12.0, **spoken((1.0, act, words, 3.0, "p1"))))
        assert sulked(trace) is None and not {"flinch", "grumble", "side_eye"} & {s for _, s in did(trace)}


@pytest.mark.parametrize("words", ["I'm setting you down because you are rude", "She's turning you right off at high tide", "I'll put you in the blender", "We'll set you in a fishy bin", "I'm going to turn you into a toaster", "I'll take you apart", "I can't take you seriously", "You're going down",
                                   "I'm not putting up with you"])
def test_a_threat_with_the_same_words_stays_what_it_is(words):
    assert plainly(words, "scold") == "scold" and plainly(words, "tease") == "tease"


@pytest.mark.parametrize("words, looks", [("please halt for a while", False), ("Would you not budge an inch", False), ("Wait, wait, wait, wait", True), ("Stop it, you silly turnip", True)])
def test_whoever_wants_her_still_is_not_looked_at_first(words, looks, monkeypatch):
    seen, judges = [], judged.react
    monkeypatch.setattr(judged, "react", lambda context, picks: seen.append(context) or judges(context, picks))
    in_company(scene(7.0, **spoken((2.0, "stop", words, 3.0, "p1"))), bearing=70.0)
    stops = [c for x in seen for c in x.cues if c.detail == "stop"]
    assert (stops[-1].off > 0) == looks  # once all of its words are there
    aside = react(Context((replace(stops[-1], age=0.05, off=stops[-1].off and 60.0),), company=("p1", 70.0)))
    assert ({r.skill for r in aside.reactions} == {"look"}) == looks


@pytest.mark.parametrize("words, off", [("Fuck off, you kettle", True), (".Fuck off, you kettle", True), ("Oh, go away!", True), ("Loopy, just get lost.", True), ("No, piss off", True), ("Leave me alone, Loopy", True),
                                        ("He told me to get lost", False), ("Don't go away, Loopy!", False), ("When did you go away?", False), ("My hiccups won't go away", False),
                                        ("She said fuck off to the admiral", False), ("I got lost on the way", False),
                                        ("Why don't you buzz off, Loopy", True), ("Don't just go away", False), ("I want the gulls to just go away", False), ("Loopy, just get lost in the music", False)])
def test_told_to_get_lost_she_is_told_off_whatever_the_reader_makes_of_the_tone(words, off):
    assert bool(judged.TOLD_OFF.search(words)) == off
    if off:
        trace = in_company(scene(20.0, **spoken((1.0, "goodbye", words, 1.8, "p1"))))
        seconds, note, _ = sulked(trace)
        assert 4 < seconds < 9 and note == "a sharp word"  # and not for half a minute


@pytest.mark.parametrize("words, looks", [("The kettle sang. I’m looking at you again.", True), ("I'm right here, looking.", False), ("Eyes on you.", True), ("My eyes are on you.", True),
                                          ("I'm not looking at you.", False), ("Who's looking at you?", False), ("I am turned right to you", True), ("I'm looking at the lamp.", False), ("I'm watching you.", True)])
def test_what_counts_as_a_promise_to_look_at_somebody(words, looks):
    assert bool(judged.LOOKS_AT_YOU.search(words)) == looks


@pytest.mark.parametrize("words, huffs", [("Goodbye, then.", True), ("Well, bye then.", True), ("Suit yourself.", True), ("Bye, Ada. Mind the geese.", False), ("Fine, that is a lamp.", False), ("The parrot said bye, then left.", False)])
def test_what_counts_as_a_huff_of_her_own(words, huffs):
    assert bool(judged.HUFFS.search(words)) == huffs


def test_a_sulk_ends_soon_when_they_simply_talk_on():
    more = (6.0, "chat", "so I went down to the harbour and got us some rope for tomorrow", 30.0, "p1")  # nobody can say what that is for
    long, _, _ = sulked(in_company(scene(34.0, **spoken(SCOLD))))
    short, _, _ = sulked(in_company(scene(34.0, **spoken(SCOLD, more))))
    assert long > 18 and short < 8


def test_a_lost_game_is_sulked_over_for_its_own_sake_and_not_cut_short_by_the_next_word():
    lost = 1.0, "plain", "Fine you win", 1.9, "loopy"
    more = (5.0, "chat", "so I went down to the harbour and got us some rope for tomorrow", 30.0, "p1")
    trace = in_company(scene(34.0, **spoken(lost, (3.0, "plain", "Another loss, blame the gulls", 4.2, "loopy"), more)))
    seconds, note, after = sulked(trace)
    assert [s for _, s in did(trace)][:3] == ["sulk", "glance", "sulk"] and 15 < seconds < 21
    assert (note, after) == ("a lost game", "a lost game, earlier")
    again, _, _ = sulked(in_company(scene(20.0, **spoken(lost, (4.0, "play", "let us play another round right now", 5.0, "p1")))))
    assert again < 7  # nobody sulks through the next game
    assert sulked(in_company(scene(12.0, **spoken((1.0, "plain", "You win some regattas by napping", 2.6, "loopy"))))) is None


@pytest.mark.parametrize("words", ["Mind you, if I lose, the walrus gets my drum.", "If you win, you name the next ship.", "A parade with no sense of direction. The geese hope you won.", "Did you win?", "You win?"])
def test_a_game_that_is_only_talked_about_is_not_lost(words):
    assert not judged.LOST.search(words)


@pytest.mark.parametrize("words", ["You win.", "A walrus, of all things. Well, you win this round.", "I lost. Again.", "If you say so. You win.", "Two losses. I blame the goat.", "You’ve won, and I’m not clapping."])
def test_and_a_game_that_is_lost_is(words):
    assert judged.LOST.search(words)


def test_she_sulks_when_they_say_that_they_have_won():
    """Her own words may be as dry as "By one feather. Recorded.", which nobody could take for a defeat."""
    def after(words, act="chat"):
        return [r["note"] for r in in_company(scene(8.0, **spoken((1.0, act, words, 3.4, "p1")))).issued if r["skill"] == "sulk"][:1]
    assert after("No it was a butter churn. I win.") == after("Wrong again. You lost, Loopy.") == ["a lost game"]
    for words in ("If you miss it I win.", "I win most of the time at marbles.", "Have you lost?", "You lost me there."):
        assert not after(words), words
    assert not after("I win. Shall we play another round?", "play")


def test_a_scolding_with_its_name_in_it_is_no_friendly_call():
    trace = in_company(scene(8.0, **spoken((1.0, "scold", "I can not believe you missed that alert Loopy", 3.4, "p1"))))
    assert [s for _, s in did(trace, 3.4 + DELAYS.words)][:2] in (["flinch", "sulk"], ["freeze", "sulk"])


def test_somebody_who_speaks_during_a_song_stops_the_dance_at_once_and_a_singer_does_not():
    def told(**voice):
        song = Tune("music", 9.0, True, 0.0, 30.0, 120.0)
        words = Voice("voice 1", "", 0.4, 0.0, 6.0, "P1", "", False)
        watcher = judged.Watcher(scene())
        return watcher.see(at(9.0, person(known=9.0), music=[song], voices=[replace(words, **voice)]), Quiet).spoken_to
    assert told()[0] == "P1" == told(near="", words="can you")[0]
    assert told(near="") is None and told(ago=9.0) is None and told(quiet=1.0) is None  # that is the song, or it is over


def test_a_pause_that_something_else_broke_into_was_no_answer():
    judge = judged.Judge()
    judge.reset(scene())
    ask, name = Cue("speech", 0.0, "P1", 20.0, 0.7, 0.85, detail="correction"), Cue("odd_sound", 0.1, "sound", -20.0, 0.7, 0.85)
    x = Context((ask,), ease=0.8)
    judge.rng = np.random.default_rng(1)
    first = Answer([Reaction("start", "tilt", "P1", 20.0, onset=(0.6, 1.6))], ask, matter=("ask",))
    assert judge._decide(first, x, 5.0).phase == "wait"
    assert judge._decide(Answer([Reaction("start", "look", "sound", -20.0, onset=(0.0, 0.4))], name, matter=("sound",)), x, 5.08).skill == "look"
    late = replace(first, cue=replace(ask, age=1.0))
    assert judge._decide(late, x, 6.0).skill == "tilt"


def test_a_kind_word_ends_the_sulk_early():
    trace = in_company(scene(16.0, **spoken(SCOLD, (8.2, "praise", "you are such a wonderful little thing", 9.6, "p1"))))
    order = did(trace, 2.6 + DELAYS.words)
    back = next(t for t, s in order if s in ("forgive", "peek"))
    assert "sulk" in [s for _, s in order] and 8.2 + judged.TALKS_ON_S < back < 11.9  # it need not wait until it knows what the word is for


def test_its_ears_stay_down_through_the_silence_after_bad_news():
    for seed in range(3):
        trace = in_company(scene(16.0, **spoken((1.0, "bad_news", "mom is back in the hospital again", 2.4, "p1"))), seed)
        ears = (trace.measured[:, 5] - trace.measured[:, 4]) / 2
        assert ears[6 * 50 : 14 * 50].min() > 60, seed  # 90 lies flat, and at 45 a viewer sees it perk up


def test_good_cheer_gives_way_to_bad_news_and_it_comes_up_to_their_face_after_the_sinking():
    s = scene(13.0, **spoken((1.0, "good_news", "they said yes we got the place", 2.4, "p1"), (3.0, "bad_news", "but mom is back in the hospital again", 4.4, "p1")))
    for seed in range(4):
        order = did(in_company(s, seed), 4.4)
        assert order[0][1] in ("droop", "bow") and order[0][0] < 5.6, order
        assert order[1][1] in ("look", "listen") and 2.6 < order[1][0] - order[0][0] < 5
        assert {s for _, s in order} <= {"droop", "bow", "look", "listen"}


@pytest.mark.parametrize("laughs", [True, False])
def test_it_looks_whether_its_joke_landed(laughs):
    s = scene(9.0, **spoken((1.0, "punchline", "and that is why the robot had to leave", 3.2, "loopy")), sounds=[Sound(4.2, "fsd/1", "Laughter", 20.0, 0, 5.2)] if laughs else [])
    after = {True: {"relief", "giggle", "take_bow"}, False: {"droop", "grumble"}}[laughs]
    seen = [[x for t, x in did(in_company(s, seed), 3.2) if t < 8] for seed in range(5)]
    assert all(row[0] == "ear_perk" for row in seen), seen
    assert sum(len(row) > 1 and row[1] in after for row in seen) >= 3 and not any(set(row) & {True: {"droop"}, False: {"relief"}}[laughs] for row in seen), seen


def test_a_curt_order_gets_a_beat_of_stillness_first(unseen):
    s = scene(6.0, **spoken((1.0, "command", "turn around and face the wall", 2.4, "p1")))
    known = 2.4 + DELAYS.words
    waits = [[(r["t"], r["skill"]) for r in in_company(s, seed).issued if r["phase"] == "start" and known < r["t"] < 5][:1] for seed in range(6)]
    assert any(waits) and all(t - known > 0.4 and skill in ("look", "listen") for [(t, skill)] in filter(None, waits))
    labels = watch.label(s, in_company(s, 1))
    early = [r for x in labels if known + 0.05 < x.t < known + 0.4 for r in x.reactions]
    assert early and {r.phase for r in early} <= {"wait", "continue"}  # a student is taught the pause as well


def test_two_people_who_wave_at_once_both_get_an_answer():
    def waving(t):
        def hand(ident, bearing, since):
            up = since < t < since + 2
            return person(["a raised hand moving side to side, 3 turns"] if up else [], dict(raised=1.4, swings=3) if up else {}, ident=ident, bearing=bearing, known=t + 2)
        return [hand("P1", 20.0, 1.0), hand("P2", -20.0, 1.16)]
    moves = [[r["about"] for r in in_company(scene(6.0), seed, sights=waving).issued if r["phase"] in ("start", "revise") and r["t"] < 4] for seed in range(5)]
    assert sum(set(m) >= {"P1", "P2"} for m in moves) >= 4  # a gesture that is under way may be finished first
    assert all(len(m) <= 3 for m in moves)  # and it does not go to and fro


def test_an_answer_follows_when_it_turns_out_somebody_else_was_speaking():
    judge = judged.Judge()
    judge.reset(scene())
    judge.read.watcher.names = dict(P1="P1", P2="P2")
    ask = Cue("speech", 0.6, "P1", 20.0, 0.7, 0.85, detail="ask")
    first = judge._decide(react(Context((ask,), ease=0.8)), Context((ask,)), 5.0)
    assert first.phase == "start" and first.about == "P1"
    late = replace(ask, about="P2", bearing=-20.0, age=1.2)
    x = Context((late,), judged.Doing(first.skill, 1.05, 1.0, "P1"), ease=0.8)
    then = judge._decide(react(x), x, 6.1)
    assert then.about == "P2" and then.bearing == -20.0


def test_after_any_distraction_it_goes_back_to_whoever_is_sad():
    watcher = judged.Watcher(scene())
    both = person(bearing=-20.0), person(ident="P2", bearing=20.0)
    assert watcher.see(at(4.0, *both), Quiet).company[0] == "P1"
    watcher.feel.grief_of, watcher.feel.grief_until = "P2", 12.0
    assert watcher.see(at(4.08, *both), Quiet).company[0] == "P2"


def test_what_is_out_of_the_question_is_put_down_even_when_all_is_answered():
    playing = judged.Doing("bounce", 1.0, 2.0, "P1")
    assert judged.settled(playing).phase == "continue" and judged.settled(playing, {"bounce"}).phase == "finish"
    early = judged.so_far(react(Context((Cue("speech", 0.1, "P1", detail="command"),), playing)), playing)
    assert {r.phase for r in early} == {"continue"} and sum(r.weight for r in early) == pytest.approx(1, abs=0.01)


def test_a_daydream_that_is_interrupted_shows_and_then_it_turns_to_them(monkeypatch):
    for name, value in dict(TALKED_S=0.5, UNDISTURBED_S=0.5, SOON_S=(2.2, 2.6)).items():
        monkeypatch.setattr(pastime, name, value)
    monkeypatch.setattr(pastime.Pastime, "_think", lambda self, p, x: (setattr(self, "kind", "dream"), self._dream(p.t, x)))
    s = scene(12.0, **spoken((6.0, "call", "Loopy are you there", 6.4, "p1")))
    played = [did(in_company(s, seed)) for seed in range(12)]
    kept = [order for order in played if any(k == "daydream" and 1 < t < 6 for t, k in order)]
    after = [[k for t, k in order if t > 6.4 + DELAYS.words] for order in kept]
    assert kept and any(after) and all(not row or row[0] in ("look", "perk_up") for row in after)  # or it looks at them already
    fetched = [next((t, k) for t, k in order if t > 6) for order in kept]  # it has come back for the voice before it knows that it is its name
    assert all(t < 6.6 and k in ("caught", "look") for t, k in fetched) and "caught" in {k for _, k in fetched}


def test_hands_that_move_without_a_sound_only_fidget():
    hands = person(["both hands moving together and apart"], dict(claps=4))
    heard = [Heard(0.6, "a sudden loud noise", 0.8, "", 5.0, "loud", False, 0)]
    assert [(c.kind, c.sure >= 0.5) for c in noticed(at(4.0, hands))] == [("clap", False)]
    assert ("clap", True) in [(c.kind, c.sure >= 0.5) for c in noticed(at(4.0, hands, sounds=heard))]


def test_what_people_do_all_day_is_remembered_for_minutes_and_a_wave_only_for_a_moment():
    def again(signs, moves, after):
        one, none = person(signs, moves), person()
        return max(c.repeats for c in noticed(at(3.0, none), at(4.0, one), at(4.1, none), at(4.0 + after, one)))
    assert again(["head tilted to the left of the picture"], dict(roll=-14), 60.0) == 1
    assert again(["a raised hand"], dict(raised=1.4, swings=1), 60.0) == 1
    assert again(["a raised hand moving side to side, 3 turns"], dict(raised=1.4, swings=3), 60.0) == 0


def test_after_a_daydream_it_comes_back_to_whoever_is_there():
    dreamt = 0
    for seed in range(3):
        trace = run(replace(scene(170.0), seed=seed), watch.RulesController(), perceive=lambda _, t, poses: replace(at(t, person(known=t + 2)), facing=(float(poses[-1, 2]), float(poses[-1, 1]))))
        dreams = [r["t"] for r in trace.issued if r["skill"] == "daydream" and r["phase"] == "start" and r["t"] < 80]
        back = [r["t"] for r in trace.issued if r["skill"] == "look" and r["about"] == "P1"]
        dreamt += len(dreams)
        assert all(any(4 < b - d < 100 for b in back) for d in dreams), (dreams, back)
        assert (np.abs(trace.measured[:, 2] - 5) > 37).mean() < 0.2  # and most of the time it sees them from the corner of its eye
    assert dreamt


def test_a_quiet_room_is_one_chance_every_few_seconds_and_mostly_stillness():
    acts, drawn = 0, 0
    for seed in range(3):
        controller = watch.RulesController()
        draw = controller.judge._choose

        def counted(answer, draw=draw):
            nonlocal drawn
            drawn += len(answer.reactions) > 1
            return draw(answer)
        controller.judge._choose = counted
        trace = run(replace(scene(60.0), seed=seed), controller, perceive=lambda _, t, poses: at(t, person(known=t + 2)))
        acts += len(did(trace))
        moving = np.abs(np.gradient(trace.measured[:, :3], axis=0)).max(1) * 50 > 5
        assert moving.mean() < 0.2
    assert 2 <= acts <= 9 and drawn <= 3 * 60 / 4  # an answer is not drawn afresh at every glance


# Labels


def spied(monkeypatch):
    live = []
    call = judged.Reader.__call__

    def spy(self, p, log):
        context, answer = call(self, p, log)
        live.append((p.t, [(r.phase, r.skill, r.about, r.weight) for r in answer.reactions], answer.cue.kind if answer.cue else "", context))
        return context, answer
    monkeypatch.setattr(judged.Reader, "__call__", spy)
    return live


def test_labels_come_from_the_very_path_the_controller_took(unseen, monkeypatch):
    speech, event = line(4.4, "good_news", "speech", "Loopy they said yes we got the place", 5.8)
    noise = bang_at(1.5, 3.2)
    s = scene(9.0, speech=[speech], sounds=noise["sounds"], events=[*noise["events"], event], directives=[Directive(7.6, "Hold still.", kind="hold")])
    live = spied(monkeypatch)
    trace, _ = play(s, s.seed)
    during = list(live)
    live.clear()
    labels = watch.label(s, trace)
    assert len(labels) == len(trace.measured) // 4 + 1 and len(during) > 100
    assert during == live[: len(during)]
    assert all(abs(sum(r.weight for r in x.reactions) - 1) < 0.02 for x in labels)
    assert labels[-1].use == 0  # held
    assert max(x.use for x in labels if x.kind) > 0.8 > 0.41 > max(x.use for x in labels if not x.kind)
    assert not any({r.skill for r in x.reactions} & set(x.forbidden) for x in labels)


def test_an_answered_sound_is_left_alone_while_it_is_still_fresh(unseen):
    checked = 0
    for seed in range(6):
        s = scene(4.0, sounds=[Sound(1.0, "fsd/1", "Squeak", 40.0, 0, 1.5)], seed=seed)
        trace, _ = play(s, seed)
        began = trace.issued[0]["t"]
        later = [x for x in watch.label(s, trace) if began + 0.1 < x.t < 3.4]
        checked += sum(x.context.doing.skill == "still" for x in later)
        assert not {r.phase for x in later for r in x.reactions} & {"start", "revise"}
    assert checked


def test_an_answered_cue_is_not_offered_again():
    read = judged.Reader(scene())
    cue = Cue("wave", 0.3, "P1", 5.0)
    wave = react(Context((cue,), ease=0.9))
    act = judged.Act(4.0, "greet", "P1", 4.6, True)
    assert not read._over(wave, [], 4.1)
    assert read._over(wave, [act], 4.2)
    assert not read._over(Answer(wave.reactions, replace(cue, age=0.1)), [act], 9.0)  # a new wave
    assert read._over(Answer(wave.reactions, replace(cue, age=1.6)), [], 9.0)  # too late to wave back


def test_a_greeting_to_music_takes_about_a_bar_and_then_the_dance_goes_on():
    for music, left in ((True, 0.5), (False, 1.3)):
        body = judged.Body()
        body.acts.append(judged.Act(4.0, "greet", "P1", 6.8))
        assert body.at(5.5, Quiet, music)[0].left == pytest.approx(left)


# Score sets


def test_acceptable_sets_use_actor_ids_fair_windows_and_repetition():
    s = scene(20.0, events=[Event(1.0, "wave", "p1", 20.0, evident=1.5), Event(3.0, "bang", "sound", 40.0, 0.9, text="Slam"), Event(5.0, "bang", "sound", 40.0, text="Slam"),
                            Event(7.0, "bang", "sound", 40.0, text="Slam"), Event(9.0, "nothing", "p1", text="scratch"), Event(10.0, "directive", "self", text="Nod."),
                            Event(12.0, "music_start", "sound", 0.0, evident=14.0), Event(15.0, "quoted", "p1", 20.0, text="quoted_command")])
    sets = watch.accept_for(s)
    assert set(sets) == {0, 1, 2, 3, 6, 7} and all(isinstance(r, Reaction) for rows in sets.values() for r in rows)
    assert all(r.about in ("p1", "") and r.onset[1] >= watch.VISUAL_S for r in sets[0])
    skills = {i: {r.skill for r in rows} for i, rows in sets.items()}
    assert "startle" in skills[1] and "startle" not in skills[2] | skills[3] and "still" in skills[3]
    assert skills[6] >= {"ear_perk", "groove"}  # attention first, then a dance
    assert skills[7] <= {"look", "still", "tilt", "listen"}


@pytest.mark.skipif(not CATALOG.exists(), reason="needs the filmed people and rooms")
def test_real_scenes_play_and_label_the_same_way(monkeypatch):
    live, catalog = spied(monkeypatch), load_catalog()
    for s in generate("dev", 6, catalog)[:2]:
        live.clear()
        trace = run(s, watch.RulesController())
        during = list(live)
        live.clear()
        watch.label(s, trace)
        assert during and during == live[: len(during)]
        assert watch.accept_for(s)

"""The comparison on surprises has to give scripted bodies what they deserve, and both real ones the same scenes."""

import sys
from dataclasses import replace

import numpy as np
import pytest
from body_gym.v70 import stage, surprises
from body_gym.v70.arena import run
from body_gym.v70.baselines import GESTURES, Puppet, glimpse
from body_gym.v70.contract import (
    HZ,
    Actor,
    Directive,
    Event,
    Music,
    Situation,
    Sound,
    Speech,
)
from body_gym.v70.plant import Plant
from body_gym.v70.situation import CATALOG, generate
from body_gym.v70.surprises import (
    as_in_play,
    aside,
    bare_walls,
    counted,
    instead,
    lead,
    mark,
    never,
    points,
    without,
)

recorded = pytest.mark.skipif(not CATALOG.exists(), reason="needs the recorded voices, sounds and people")
BANG = Event(5.0, "bang", "sound", 40.0, 0.9, 5.8, "Yell", 5.05)
AT_REST = np.tile(np.float32([0, 0, 0, 0, -10, 10, 0, 0, 0]), (700, 1))  # what a body does that does nothing
PERSON = Actor("p0", "person", "person:x", [(0.0, 10.0, 5.0, 1.0), (30.0, 10.0, 5.0, 1.0)], [(4.8, 5.6, "startle"), (1.0, 2.0, "nod")])


def scene(*events, seconds=14.0, **rest):
    events = events or (BANG,)
    sounds = [Sound(e.t, "fsd/1", e.text, e.bearing or 0.0, end=e.end) for e in events]
    return Situation("s", "dev", "f", seconds, "home", "desk", "at_home", 1, events=list(events), sounds=sounds, **rest)


class Scripted(Puppet):
    """Does one thing a while after the noise, whatever the noise."""

    def __init__(self, does, late=0.75):
        self.does, self.late = does, late

    def think(self, tick, obs):
        if tick == round((BANG.t + self.late) * HZ):
            self.does(self, tick)


def out(rise=0.24, hold=0.12, back=0.4, **axes):
    return [(rise, axes), (hold, axes), (back, {})]


STARTLE = out(roll=4.3, x=-0.0043, right=-20.3)  # v62's own, the median of its release test
CAST = dict(
    startles=(lambda b, t: b.play(t, STARTLE), 0.75, dict(point=1)),
    looks=(lambda b, t: b.look(t, 40.0), 0.75, dict(point=1, looked=True)),
    nothing=(lambda b, t: None, 0.75, dict(point=0, seen=False)),
    late=(lambda b, t: b.play(t, STARTLE), 1.9, dict(point=0, seen=False)),
    nods=(lambda b, t: b.play(t, [(0.3, dict(pitch=12)), (0.3, {})] * 3), 0.75, dict(point=0, seen=True, fits=False)),
    turns_away=(lambda b, t: b.look(t, -35.0), 0.75, dict(point=0, seen=True, place=False)),
    stays_down=(lambda b, t: b.play(t, [(0.3, dict(x=-0.009, pitch=12, right=60, left=-60)), (99, dict(x=-0.009, pitch=12, right=60, left=-60))]), 0.75,
                dict(point=0, seen=True, over=False)),
)


@pytest.mark.parametrize("name", CAST)
def test_one_point_needs_all_four_parts(name):
    does, late, wanted = CAST[name]
    trace = run(scene(), Scripted(does, late), perceive=glimpse, plant=Plant())
    row = mark(scene(), trace.measured, AT_REST, BANG)
    assert {k: row[k] for k in wanted} == wanted


def test_a_small_start_shows_on_the_ruler_of_v62_alone():
    small = run(scene(), Scripted(lambda b, t: b.play(t, out(roll=3.8, x=-0.0033, right=-10.2))), perceive=glimpse, plant=Plant())
    assert mark(scene(), small.measured, AT_REST, BANG, "small")["point"] == 1 and mark(scene(), small.measured, AT_REST, BANG)["point"] == 0
    assert surprises.S.VISIBLE is not surprises.SMALL and np.array_equal(surprises.S.VISIBLE, surprises.RULERS["main"])


def test_the_same_noise_a_third_time_costs_a_point_if_it_is_answered_as_strongly():
    again = [replace(BANG, t=t, end=t + 0.8) for t in (5.0, 8.0, 11.0)]
    s = scene(*again, seconds=17.0)
    (first, later), = counted(s)
    assert first is s.events[0] and later == s.events[1:]

    class Same(Puppet):
        def think(self, tick, obs):
            if tick in [round((e.t + 0.75) * HZ) for e in again[: self.times]]:
                self.play(tick, GESTURES["ear_perk"])  # friction makes the head go less far the second time, and the ears not
    for times, cost in ((3, 1), (2, 0)):
        Same.times = times
        assert points(s, run(s, Same(), perceive=glimpse, plant=Plant()).measured, AT_REST, first, later)[:2] == (1, cost)


class Restless(Puppet):
    """Goes from one posture to the next, noise or not, and does not come back to the last. ``stays``: it cowers at the noise and never gets up."""

    stays = False

    def think(self, tick, obs):
        if self.stays and tick >= 290:
            if tick == 290:
                self.play(tick, [(0.3, dict(pitch=14, right=60, left=-60)), (99, dict(pitch=14, right=60, left=-60))])
        elif tick % 60 == 0 and tick <= 360:
            roll = 12 * (tick // 60) - 48
            self.play(tick, [(1.0, dict(roll=roll)), (99, dict(roll=roll))])


def test_a_body_that_never_rests_is_over_it_when_it_moves_as_it_does_without_the_noise():
    s, body = scene(), Restless()
    usual = run(s, body, perceive=glimpse, plant=Plant(s.seed))
    began = surprises.flawless(s, usual, BANG)
    assert np.array_equal(began[:280], usual.measured[:280])
    row, before = mark(s, began, usual.measured, BANG), np.repeat(usual.measured[270:271], len(usual.measured), 0)
    assert row["seen"] and row["over"] and not mark(s, began, before, BANG)["over"]  # the posture that it had just then does not come back
    body.stays = True
    stuck = mark(s, run(s, body, perceive=glimpse, plant=Plant(s.seed)).measured, usual.measured, BANG)
    assert stuck["seen"] and not stuck["over"]


@pytest.mark.parametrize("why,rest", dict(
    told_to_hold=dict(directives=[Directive(3.0, kind="hold")]), asked=dict(directives=[Directive(4.0, "Nod.", [dict(skill="nod")])]),
    own_voice=dict(speech=[Speech(4.0, "loopy", "so I said", "", [("so", 0.0, 0.4), ("I", 0.5, 0.9), ("said", 1.0, 1.4)])]), music=dict(music=[Music(1.0, "tune-1", 9.0)]),
    too_early=dict(events=(replace(BANG, t=2.0),)), too_late=dict(events=(replace(BANG, t=9.0),)),
).items())
def test_a_noise_that_may_be_left_alone_does_not_count(why, rest):
    assert len(counted(scene())) == 1
    s = scene(*rest.pop("events", ()), **rest)
    assert not counted(s)
    assert [g for g, _ in aside(s)] == (["in music"] if why == "music" else [])


def test_a_noise_that_a_sibling_has_shown_counts_once():
    shared, own = (scene(diverge=at) for at in (6.0, 5.0))
    assert not counted(shared, [scene()]) and counted(own, [scene()])


def test_the_scene_without_it_differs_in_nothing_else():
    s = scene(actors=[PERSON])
    quiet = without(s, s.events[0])
    assert not quiet.sounds and not quiet.events and quiet.actors[0].actions == [(1.0, 2.0, "nod")]
    assert replace(quiet, sounds=s.sounds, events=s.events, actors=s.actors) == s and s.actors[0].actions == PERSON.actions


def test_without_its_fall_a_thing_stays_where_it_was():
    cup = Actor("o0", "object", "object:cup", [(0.0, 20.0, -20.0, 0.5), (5.0, 20.0, -20.0, 0.5), (5.35, 28.0, -21.0, 0.55), (5.65, 28.0, -66.0, 0.65)])
    fall = Event(5.0, "drop_object", "o0", 20.0, 0.7, 5.7, "cup", 5.4)
    s = scene(actors=[cup])
    s.events, s.sounds = [fall], [Sound(5.75, "fsd/2", "Crack", 20.0), Sound(5.8, "fsd/3", "Tap", -60.0)]
    assert list(aside(s)) == [("fall", fall)]
    still = never(s, "fall", fall)
    assert not still.events and [x.bearing for x in still.sounds] == [-60.0]
    assert still.actors[0].path == [(0.0, 20.0, -20.0, 0.5), (5.0, 20.0, -20.0, 0.5), (15.0, 20.0, -20.0, 0.5)]


def test_the_lead_counts_families_and_takes_the_wider_interval():
    ours, theirs = {k: [1] * (1 + k % 3) for k in range(40)}, {k: [k % 2] * (1 + k % 3) for k in range(40)}
    apart = lead(ours, theirs, {k: str(k) for k in range(40)})
    assert apart[0] == 50 and apart[1] > 30 and apart[2] < 70
    few = lead(ours, theirs, {k: str(k % 4) for k in range(40)})
    assert few[0] == 50 and few[2] - few[1] > apart[2] - apart[1]
    with pytest.raises(ValueError, match="same noises"):
        lead(ours, {**theirs, 0: [1, 1]}, {})


def test_a_difference_counts_when_it_comes_from_the_noise_and_lasts():
    twin = np.tile([0, 0, 0, 0, -10, 10, 0, 0, 0.0], (600, 1))
    def moved(begin, ticks, **axes):
        pose = twin.copy()
        for name, by in axes.items():
            pose[begin : begin + ticks, dict(roll=0, yaw=2, right=4, x=6)[name]] += by
        return surprises.differs(BANG, pose, twin)
    assert moved(290, 10, roll=3.5) and moved(290, 10, right=8) and moved(290, 10, x=-0.0035) and moved(290, 10, yaw=4)
    assert not moved(290, 10, roll=2.5) and not moved(290, 2, roll=9) and not moved(340, 50, roll=9) and not moved(100, 100, roll=9)


def test_the_points_decide_only_with_enough_families_and_where_a_flawless_body_would_pass():
    clear, slight, none, narrow = (30.0, 12.0, 48.0), (12.0, 1.0, 22.0), (2.0, -9.0, 13.0), (18.0, 6.0, 30.0)
    assert surprises.verdict(clear, clear, 150) == "passed" and surprises.verdict(clear, clear, 99) == "undecided"
    assert surprises.verdict(slight, clear, 150) == "undecided" and surprises.verdict(none, clear, 150) == "failed"
    assert surprises.verdict(none, narrow, 150) == "undecided"


def judged(net, differs=True, seeds=120, group="counted", moves=None):
    part = dict(seen=True, fits=True, place=True, over=True, looked=True, start=0.6)
    return [dict(seed=i, scene=f"{i}", group=group, kind="bang", clip=f"{i}", ruler=name, pose=pose, p=1, c=0, q=0, d=0, net=int(i % 10 < net), glass=False, most=1,
                 real=part | dict(seen=i % 10 < (net if moves is None else moves)), twin=part | dict(seen=False), differs=differs, apart=0.0)
            for i in range(seeds) for name in surprises.RULERS for pose in ("measured", "command")]


def test_the_lead_that_counts_is_the_one_over_the_strongest_rival():
    found = {"v62": judged(1), "v62-voices": judged(5), "still": judged(0), "sensed": judged(7)}
    said = surprises.table(found)
    assert "the smallest counts:    20 [" in said and "over v62-voices, ruler" in said and "points passed" in said
    found["v62-voices"] = judged(7)
    assert "the smallest counts:     0 [" in surprises.table(found) and "points failed" in surprises.table(found)
    assert "the smallest counts:    60 [" in surprises.table(found, "v62") and "points passed" in surprises.table(found, "v62")
    del found["v62-voices"]
    assert "nothing decided, as v62-voices did not play" in surprises.table(found)
    assert "nothing decided, as v62-flicker did not play" in surprises.table(found, "v62-flicker")


def test_answering_dull_noises_more_than_v62_blocks_a_pass():
    calm = judged(0, group="dull", moves=1)
    assert "BLOCKED" in surprises.table({"v62": calm, "sensed": judged(0, group="dull", moves=5)})
    assert "BLOCKED" in surprises.table({"v62-flicker": calm, "sensed": judged(0, group="dull", moves=5)}, "v62-flicker")
    assert "BLOCKED" not in surprises.table({"v62": calm, "sensed": judged(0, group="dull", moves=1)})


def test_both_bodies_wake_calm_and_at_home_and_know_four_moods():
    s = scene(directives=[Directive(2.0, "You're thrilled.", kind="state", modes=(0.9, 0.9, 0.7)), Directive(8.0, "Hold.", kind="hold")])
    s.persona, s.modes = "jumpy", (-0.1, 0.8, 0.6)
    told = as_in_play(s)
    assert told.persona == "at_home" and told.modes == (0.1, 0.35, 0.2) and [d.modes for d in told.directives] == [(0.9, 0.8, 0.65), None]
    assert replace(told, persona=s.persona, modes=s.modes, directives=s.directives) == s and s.directives[0].modes == (0.9, 0.9, 0.7)


@pytest.mark.skipif(not (stage.BAKES / "pottery-studio").exists(), reason="needs the drawn rooms")
def test_nobody_is_painted_on_the_wall():
    s = replace(scene(), room="pottery-studio", perch="room")
    pose, drawn = AT_REST[:50], stage.Stage(s, size=(1280, 720))
    there = [x for x in drawn.truth(0.5, pose) if x.id.startswith("resident")]
    with bare_walls():
        bare = stage.Stage(s, size=(1280, 720))
        assert there and not bare.truth(0.5, pose)
    left, top, right, bottom = there[0].head
    box = slice(int(top * 720), int(bottom * 720)), slice(int(left * 1280), int(right * 1280))
    before, after = (x.picture(0.5, pose).astype(float) for x in (drawn, bare))
    assert after[box].std() < 0.8 * before[box].std() and np.abs(after - before).mean() < 0.1 * np.abs(after[box] - before[box]).mean()
    assert stage.ROOMS is surprises.PAINTED and [x.id for x in stage.Stage(s).truth(0.5, pose)] == [x.id for x in there]


@recorded
def test_breaking_glass_comes_from_recordings_for_training_and_keeps_the_place_of_the_shout():
    catalog, library = surprises.assets()
    s = next(s for seed in range(20020, 20060) for s in generate("dev", seed, catalog) if any(e.kind == "bang" for e, _ in counted(s)))
    glass = instead(s, library, "glass")
    for e, was in zip(glass.events, s.events, strict=True):
        assert e == (replace(was, text="Shatter") if was.kind == "bang" else was)
    changed = [(x, was) for x, was in zip(glass.sounds, s.sounds, strict=True) if x != was]
    assert changed and all(library.rows[x.asset[4:]]["split"] == "train" and (x.t, x.bearing, x.gain_db) == (was.t, was.bearing, was.gain_db) for x, was in changed)
    assert len(counted(glass)) == len(counted(s))


@recorded
def test_a_dull_noise_in_place_of_a_shout_is_quiet_and_startles_nobody():
    catalog, library = surprises.assets()
    families = (generate("dev", seed, catalog) for seed in range(20020, 20100))
    family = next(f for f in families if any(x[2] == "startle" for s in f for a in s.actors for x in a.actions))
    for s in family:
        dull = instead(s, library, "dull")
        changed = [x for x, was in zip(dull.sounds, s.sounds, strict=True) if x != was]
        assert len(changed) >= sum(e.kind == "bang" for e in s.events) and not any(x[2] == "startle" for a in dull.actors for x in a.actions)
        assert all(library.rows[x.asset[4:]]["family"] in surprises.DULL and library.rows[x.asset[4:]]["split"] == "dev" and -14 <= x.gain_db <= -7 for x in changed)
    rows, found = surprises.scenes([20022], "dull")
    assert rows and {r["group"] for r in rows} == {"dull"} and all(len(found[r["without"]].sounds) < len(found[r["with_"]].sounds) for r in rows)


@recorded
def test_each_body_is_kept_and_marked_without_its_scenes_files(tmp_path):
    seeds = [20022]
    surprises.play(tmp_path, seeds, ["still", "fidget"], 0, 0)
    found = {body: surprises.marks(tmp_path, body) for body in ("still", "fidget")}
    assert all(r["net"] == 0 and not r["real"]["seen"] and r["apart"] == 0 for r in found["still"])
    assert {r["group"] for r in found["still"]} >= {"counted"} and all(r["apart"] == 0 for r in found["fidget"])
    assert "counted noises" in surprises.table(found)
    s, trace, _ = surprises.kept(tmp_path / "fidget" / "20022-1.npz")
    assert len(trace.measured) == round(s.seconds * HZ) and len(trace.poses) == len(trace.measured) + 1


def test_families_for_the_last_check_stay_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(surprises, "play", lambda *a, **k: pytest.fail("it played them"))
    for first, last in ((41000, 41010), (20990, 21001), (0, 10)):
        monkeypatch.setattr(sys, "argv", ["surprises", "play", str(tmp_path), "--first", str(first), "--last", str(last)])
        with pytest.raises(SystemExit):
            surprises.main()

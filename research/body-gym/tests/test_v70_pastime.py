"""What Loopy does while nobody needs it, and that it drops all of it at once when somebody does."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70 import watch
from body_gym.v70.arena import run
from body_gym.v70.contract import Directive, Situation

from loopy.judgment import pastime as P
from loopy.judgment.facts import Heard, Orders, Perceived, Sight, Voice
from loopy.judgment.log import Log
from loopy.judgment.rules import (
    BY_ITSELF,
    TO_SOMEBODY,
    Context,
    Cue,
    Doing,
    react,
    vetoes,
)
from loopy.judgment.watch import Judge
from loopy.motion import reach
from loopy.perception.curios import Spot

TICK = 0.08
RED, GREEN, BLUE = (Spot(f"spot{i}", bearing, -8.0, 0.6, colour, 0.0) for i, (bearing, colour) in enumerate(((-30.0, "red"), (4.0, "green"), (33.0, "blue"))))
ROOM = (RED, GREEN, BLUE)


@pytest.fixture(scope="module", autouse=True)
def refined():
    before = reach.active_model()
    reach.use_model("refined")
    yield
    reach.use_model(before)


def person(facing=0.0, bearing=12.0, ident="P1", known=99.0):
    return Sight(ident, "person", "person", bearing, 8.0, 0.8, "middle", known, 0.1, 0.9, "medium", [], dict(facing=facing))


def view(t, *sights, spots=ROOM, facing=0.0, **more):
    return Perceived(round(t, 3), "at_home", (0.4, 0.5, 0.6), (facing, 0.0), list(sights), more.get("sounds", []), more.get("voices", []), [], more.get("own", []), more.get("orders"),
                     more.get("held", False), 1.0, spots=spots)


def live(see, seconds=300.0, seed=0):
    """What the judgment asks a body for that does everything it is told: the log, and the judge. ``see(t, yaw)`` is the view."""
    judge, log, yaw = Judge(), Log(), 0.0
    judge.reset(SimpleNamespace(persona="at_home", modes=(0.4, 0.5, 0.6), seed=seed), lambda *_: ("", 0.0, 0.0))
    for k in range(int(seconds / TICK)):
        t = log.now = round(k * TICK, 3)
        for _, r in judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=see(t, yaw)), log=log)):
            log.issue(r, t)
            log.admit(r.skill)
            at = judge.tracks.get(r.about)
            if r.skill != "glance":  # which comes back
                yaw = at[1] if at and r.phase == "start" else r.bearing if r.bearing is not None else yaw
    return log, judge


def began(log, since=0.0, own=True):
    return [r for r in log.issued if r["phase"] == "start" and r["t"] >= since and (r["note"] == BY_ITSELF) >= own]


def mind(judge):
    return judge.read.watcher.pastime


def test_alone_it_daydreams_and_is_curious_and_rests_most_of_the_time():
    kinds, thrice, went = [], 0, []
    for seed in range(6):
        log, judge = live(lambda t, yaw: view(t, facing=yaw), 600.0, seed)
        acts = began(log)
        kinds += [r["skill"] for r in acts]
        assert acts[0]["t"] >= P.TALKED_S and 8 <= len(acts) <= 36  # and it does not begin the moment it wakes
        assert all(sum(a <= t < a + 60 for t in mind(judge).moves) <= P.MOST_MOVES for a in range(0, 600, 5))
        there = [r["about"] for r in acts if r["about"]]
        went += {name.split("~")[0] for name in there}
        did = [d.kind for d in mind(judge).did for _ in range(d.times)]
        thrice += sum(a == b == c for a, b, c in zip(did, did[1:], did[2:], strict=False))
    assert min(went.count(kind) for kind in ("dream", "thing", "walk")) >= 4  # not all of it in every ten minutes
    assert thrice <= 2  # it flits about, and is seldom lost in one thing
    assert set(kinds) >= {"daydream", "inspect", "look"} and kinds.count("daydream") > 6 and kinds.count("inspect") > 6
    assert set(kinds) <= P.DOES


def places(log, judge, since=0.0):
    """[(when, kind of place, yaw)] of every place it turned to, in order and once."""
    out = []
    for r in began(log, since):
        kind = r["about"].split("~")[0]
        if "~" in r["about"] and (not out or out[-1][3] != r["about"]):
            out.append((r["t"], kind, r["bearing"], r["about"]))
    return out


def test_it_looks_at_real_things_and_never_twice_running_at_the_same():
    for seed in range(6):
        log, judge = live(lambda t, yaw: view(t, facing=yaw), 600.0, seed)
        visits = [row for row in places(log, judge) if row[1] == "thing"]
        assert visits and all(yaw in {s.bearing for s in ROOM} for _, _, yaw, _ in visits)
        went = [r["bearing"] for r in began(log) if r["skill"] == "inspect"]
        assert all(a != b for a, b in zip(went, went[1:], strict=False)) and len({v for thing in mind(judge).things.values() for v in thing.visits}) > 3
        dreams = [yaw for _, kind, yaw, _ in places(log, judge) if kind == "dream"]
        assert all(abs(a - b) > 5 for a, b in zip(dreams, dreams[1:], strict=False)) and all(14 < abs(yaw) < 52 for yaw in dreams)
    log, _ = live(lambda t, yaw: view(t, facing=yaw, spots=()), 400.0)
    assert "inspect" not in {r["skill"] for r in began(log)}  # with nothing to be seen it is not curious about some angle


def test_what_is_new_or_was_moved_is_looked_at_before_anything_else():
    first = 0
    for seed in range(10):
        def see(t, yaw):
            moved = replace(BLUE, bearing=20.0, news=200.0) if t > 200 else BLUE
            return view(t, facing=yaw, spots=(RED, GREEN, moved))
        log, _ = live(see, 420.0, seed)
        after = [r["t"] for r in began(log, 200.0) if r["about"].startswith("thing") and r["bearing"] == 20.0]
        first += bool(after) and after[0] < 250.0
    assert first >= 8


def test_a_thing_that_only_the_tracks_know_will_do_and_nobody_is_stared_at():
    mug = Sight("O1", "object", "mug", -24.0, -10.0, 0.6, "left", 50.0, 0.1, 0.9, "small")
    log, judge = live(lambda t, yaw: view(t, mug, person(bearing=4.0), facing=yaw, spots=(GREEN,)), 500.0)
    assert {r["bearing"] for r in began(log) if r["skill"] == "inspect"} == {-24.0}  # the green thing is behind somebody's head
    assert any(d.what.startswith("mug") for d in mind(judge).did)


def test_it_tires_of_a_thing_and_is_curious_again_later():
    pastime = P.Pastime()
    pastime._know("a", 20.0, 0.0, 0.5, "something red", 0.0)
    thing, fresh = pastime.things["a"], pastime.interest(pastime.things["a"], 10.0)
    thing.visits = [10.0]
    assert pastime.interest(thing, 20.0) < 0.3 * fresh < 0.5 * fresh < pastime.interest(thing, 900.0)
    thing.fond = 1.0
    assert pastime.interest(thing, 900.0) > fresh  # an old favourite
    thing.visits, thing.news = [10.0, 60.0], 100.0
    assert pastime.interest(thing, 110.0) > 0.3 * fresh


def test_a_thing_that_the_finder_finds_again_under_another_name_is_no_new_one():
    pastime, calm = P.Pastime(), Context((), quiet_for=99.0)
    pastime(view(30.0), calm, ())
    red = pastime.things["spot0"]
    red.visits, red.fond = [29.0], 1.0
    pastime(view(40.0, spots=(GREEN, BLUE)), calm, ())
    assert pastime.interest(red, 40.0) == 0  # nobody is curious about what is not to be seen
    pastime(view(50.0, spots=(replace(RED, id="spot9", bearing=-28.0), GREEN, BLUE)), calm, ())
    assert pastime.things["spot9"] is red and red.visits == [29.0] and red.bearing == -28.0 and "spot0" not in pastime.things
    beside = replace(GREEN, id="spot10", elevation=-2.0)
    pastime.things["spot1"].visits = [49.0]
    pastime(view(51.0, spots=(RED, GREEN, BLUE, beside)), calm, ())
    assert pastime.interest(pastime.things["spot10"], 51.0) < 0.4 * pastime.interest(pastime.things["spot2"], 51.0)  # another corner of what it has just looked at


# When somebody needs it --------------------------------------------------------------------------


def said(t, begin, end, words="Can you laugh for me?", bearing=None):
    """A voice of somebody who is not in the picture, as the live scene tells of it."""
    return [] if t < begin else [Voice("voice 1", words, round(t - begin, 2), 0.0 if t < end else round(t - end, 2), bearing, "", "", False)]


def test_a_voice_is_company_though_nobody_is_to_be_seen():
    """Audio ahead without a visible face can still be speech to Loopy."""
    lines = [(60.0 + 14 * k, 62.4 + 14 * k) for k in range(8)]
    for seed in range(8):
        def see(t, yaw):
            now = [x for a, b in lines for x in said(t, a, b) if x.quiet < 20]
            own = [dict(words="Ha.", ago=round(t - b - 2, 2), speaking=b + 2 <= t < b + 5, ended=max(0.0, round(t - b - 5, 2)), cut=False) for a, b in lines if t >= b + 2 and t < b + 25]
            return view(t, facing=yaw, voices=now, own=own)
        log, _ = live(see, 220.0, seed)
        last = lines[-1][1] + 5
        assert not [r for r in began(log) if 60.0 <= r["t"] < last + P.TALKED_S - 0.2]
        assert [r for r in began(log) if r["t"] >= last + P.TALKED_S - 0.2]


@pytest.mark.parametrize("bearing", (None, 35.0))
def test_the_first_word_ends_it_and_it_turns_to_the_voice(bearing):
    checked = 0
    for seed in range(8):
        calm, _ = live(lambda t, yaw: view(t, facing=yaw), 200.0, seed)
        act = next((r for r in began(calm, 60.0) if r["about"] and r["hold_s"] > 3), None)
        if act is None:
            continue
        speaks = act["t"] + 3.0
        log, _ = live(lambda t, yaw, speaks=speaks: view(t, facing=yaw, voices=said(t, speaks, speaks + 2, "Loopy look", bearing)), speaks + 12, seed)
        answer = next(r for r in log.issued if r["t"] >= speaks and r["phase"] in ("start", "revise"))
        assert answer["t"] < speaks + 0.3 and answer["skill"] in ("caught", "look", "ear_perk", "tilt", "wake_start", "perk_up")
        assert answer["bearing"] == (0.0 if bearing is None else 35.0)
        assert not began(log, speaks)  # and it stays
        checked += 1
    assert checked >= 5


@pytest.mark.parametrize("skill", ("look", "caught", "wake_start"))
def test_it_turns_to_a_voice_as_soon_as_it_knows_where_that_is(skill):
    """The first word ends a daydream before the microphones can tell a direction, and it went on looking straight ahead at nobody."""
    for cue in (Cue("voice_offscreen", 0.1, "speaker", 40.0, sure=0.8, off=40.0), Cue("speech", 0.1, "speaker", 40.0, sure=0.85, off=40.0, detail="call")):
        nowhere = react(Context((cue,), Doing(skill, 0.3, 1.1))).reactions
        assert not {"continue", "wait"} & {r.phase for r in nowhere} and all(r.about == "speaker" for r in nowhere if r.bearing is not None)
        assert "continue" in {r.phase for r in react(Context((cue,), Doing(skill, 0.3, 1.1, "p1"))).reactions} or cue.kind == "voice_offscreen"  # somebody in view is finished with first


@pytest.mark.parametrize("what", ("bang", "wave", "stop", "arrive"))
def test_anything_that_happens_ends_it_at_once(what):
    """With the real body: from a daydream and from a visit."""
    def world(t, poses):
        yaw, sights, more = float(np.atleast_2d(poses)[-1, 2]), [], {}
        if t > 40.0:
            if what == "bang":
                more["sounds"] = [Heard(round(t - 40.0, 2), "a sudden loud noise", 0.8, "", 50.0, "very loud", t < 40.3, 0)] if t < 46 else []
            elif what == "wave":
                hand = Sight("P1", "person", "person", 12.0, 8.0, 0.8, "middle", t + 5, 0.1, 0.9, "medium", ["a raised hand moving side to side, 3 turns"], dict(raised=1.5, swings=3, facing=1.0))
                sights = [hand] if t < 42 else [person(1.0)]
            elif what == "arrive":
                sights = [replace(person(1.0, known=round(t - 39.2, 2)), signs=["moving right"], moves=dict(facing=1.0, drift=-9.0))]
        return view(t, *sights, facing=yaw, held=what == "stop" and t > 40, orders=Orders("stop", "stop", [], round(t - 40, 2)) if what == "stop" and t > 40 else None, **more)

    checked, told = 0, [Directive(40.0, "stop", kind="stop")] if what == "stop" else []
    for seed in range(12):
        s = Situation("s", "dev", "f", 47.0, "home", "room", "at_home", seed, modes=(0.4, 0.5, 0.6), directives=told)
        trace = run(s, watch.RulesController(), perceive=lambda _, t, poses: world(t, poses))
        before = [r for r in trace.issued if r["phase"] == "start" and r["note"] == BY_ITSELF and r["t"] < 40.0]
        playing = max((r for r in trace.doing if r["t"] < 39.9), key=lambda r: r["t"])["skill"]
        if not before or playing == "still":
            continue
        checked += 1
        after = [r for r in trace.issued if r["t"] > 40.1 and r["phase"] in ("start", "revise")]  # a look goes over from the one to the other
        assert not [r for r in after if r["note"] == BY_ITSELF]
        if what != "stop":
            assert after and after[0]["t"] < 41.0
        else:
            moving = np.abs(np.diff(trace.command[41 * 50 :, :4], axis=0)).max()
            assert not after and moving < 0.02
        if checked == 3:
            break
    assert checked


@pytest.mark.parametrize("skill", ("hiccup", "sneeze", "inspect", "tilt", "lean_in", "look"))
def test_nothing_that_it_does_by_itself_is_finished_first(skill):
    """A hiccup lasts for five seconds, and a clap in the middle of one went unanswered."""
    for cue in (Cue("clap", 0.1, "p1", 30.0, sure=0.7), Cue("wave", 0.1, "p1", 30.0, sure=0.7), Cue("laugh", 0.1, "p1", 30.0, sure=0.6), Cue("speech", 0.1, "p1", 30.0, sure=0.8, detail="call")):
        x = Context((cue,), Doing(skill, 0.4, 4.0, "thing~1"), company=("p1", 30.0), own=True)
        assert not {"continue", "wait"} & {r.phase for r in react(x).reactions}, cue.kind
    log, judge = live(lambda t, yaw: view(t, facing=yaw), 100.0, 3)
    watcher = judge.read.watcher
    assert began(log) and watcher.pastime.act in watcher.body.acts


def test_a_hand_that_may_be_anything_does_not_end_a_daydream():
    dreaming = dict(doing=Doing("daydream", 3.0, 9.0, "dream~1"), company=("P1", 10.0), left_alone=40.0)
    vague, plain = (react(Context((Cue("reach", 0.2, "P1", 10.0, 0.7, sure),), **dreaming)).reactions for sure in (0.35, 0.8))
    assert max(vague, key=lambda r: r.weight).phase == "continue" and "continue" not in {r.phase for r in plain}


def test_what_was_only_thought_of_has_not_been_done():
    """The body may be busy or have no room, and then nothing of it may be told."""
    pastime, calm, ideas = P.Pastime(2), Context((), quiet_for=99.0), set()
    for k in range(4000):
        idea = pastime(view(30.0 + k * TICK), calm, ())
        ideas |= {idea.number} if idea else set()
    assert len(ideas) > 10 and not pastime.did and not pastime.account(400.0) and not pastime.moves
    assert not any(thing.visits or thing.fond for thing in pastime.things.values())


def test_whoever_has_asked_to_be_looked_at_is_looked_at():
    asked = Context((), quiet_for=99.0, company=("P1", 12.0), stays=True)
    for x, any_idea in ((asked, False), (replace(asked, stays=False), True)):
        pastime = P.Pastime()
        assert any(pastime(view(k * TICK, person(1.0)), x, ()) for k in range(2000)) == any_idea


def test_nobody_sad_or_hurt_has_a_robot_beside_them_that_looks_at_mugs():
    pastime, calm = P.Pastime(), Context((), quiet_for=99.0)
    for k in range(400):
        t = k * TICK
        assert pastime(view(t), replace(calm, sorrow=5.0), ()) is None and pastime(view(t), replace(calm, hurt=5.0), ()) is None
    assert any(pastime(view(32.0 + k * TICK), calm, ()) for k in range(800))


# Beside somebody ---------------------------------------------------------------------------------


def test_who_works_gets_a_soft_look_now_and_then_and_is_left_in_peace():
    looks, rest = [], []
    for seed in range(6):
        log, _ = live(lambda t, yaw: view(t, person(), facing=yaw), 600.0, seed)
        mine = began(log)
        looks.append(sum(r["about"] == "P1" for r in mine))
        assert {r["skill"] for r in mine if r["about"] == "P1"} <= {"glance"}  # a face that stays turned to them would want something
        rest += [r for r in mine if r["about"] == "P1" and r["hold_s"] > 5]
        assert all(abs(r["bearing"] - 12.0) > P.PAST_DEG for r in mine if r["skill"] == "daydream")
    assert sum(looks) >= 4 and max(looks) <= 5 and not rest
    watched = [sum(r["about"] == "P1" and r["skill"] == "look" for r in began(live(lambda t, yaw: view(t, person(1.0, 24.0), facing=yaw), 600.0, seed)[0])) for seed in range(6)]
    assert np.mean(looks) < np.mean(watched) <= 20  # who looks at it gets more of them


@pytest.mark.parametrize("bearing", [-30.0, 0.0, 12.0, 34.0])
def test_whoever_is_there_stays_in_the_corner_of_its_eye(bearing):
    """Beside somebody who worked it dreamt past them, and for a minute at a time no wave could have reached it."""
    away = []
    for seed in range(4):
        def see(t, yaw):
            away.append(abs(yaw - bearing) > 34)  # half of its view is 37 degrees
            return view(t, *([person(0.0, bearing)] if not away[-1] else []), facing=yaw)
        live(see, 600.0, seed)
    edges = np.flatnonzero(np.diff(np.r_[0, np.array(away, int), 0])).reshape(-1, 2)
    assert np.mean(away) < 0.2 and max((b - a) * TICK for a, b in edges) < 30


def test_a_face_that_is_there_for_a_moment_is_nobody():
    """Before the real robot the eyes saw somebody in an empty room three times in a quarter of an hour, and each would have been company for minutes."""
    def see(t, yaw):
        k = t % 50.0
        return view(t, *([person(bearing=-20.0, ident=f"P{int(t // 50)}", known=round(k, 2))] if 0.4 < k < 1.4 else []), facing=yaw)
    for seed in range(4):
        log, judge = live(see, 400.0, seed)
        assert not [r for r in began(log) if r["about"].startswith("P")] and mind(judge).somebody is None
        assert not {"company", "miss"} & {d.kind for d in mind(judge).did}


def test_two_faces_that_were_never_there_do_not_end_her_thoughts():
    """Somebody beside her, whom she cannot see, strokes her head now and then, and the eyes take a lamp for a face for a second. She takes that one for
    busy and wants to look aside from somebody, and there has never been anybody. An error there would leave her without any judgment until the next wake."""
    def see(t, yaw):
        k = t % 50.0
        lamp = replace(person(0.0, yaw + 5.0, f"P{int(t // 50)}", round(k, 2)), ago=max(0.1, k - 1.2))
        return replace(view(t, *([lamp] if 0.2 < k < 3.0 else []), facing=yaw), noticed={"pet": 0.9} if 41.0 < k < 45.0 else {})
    for seed in range(4):
        _, judge = live(see, 400.0, seed)
        assert mind(judge).somebody is None and {d.kind for d in mind(judge).did} & {"dream", "wonder", "walk"}


@pytest.mark.parametrize("bearing", [-88.0, -80.0, 80.0, 88.0])
def test_it_daydreams_also_when_somebody_was_last_seen_at_the_very_edge(bearing):
    """Nowhere that it can turn to keeps somebody at 85 degrees in the corner of its eye. An error in the search for such a place would leave her
    without any judgment until the next wake."""
    dreams = 0
    for seed in range(8):
        log, judge = live(lambda t, yaw: view(t, *([person(bearing=bearing)] if t < 4 else []), facing=yaw), 170.0, seed)
        dreams += sum(r["skill"] == "daydream" for r in began(log))
        assert mind(judge).somebody[1] == bearing
    assert dreams >= 3


def test_somebody_who_has_left_is_looked_for_once_and_not_for_minutes():
    looked, told = [], set()
    for seed in range(16):
        last = 12.0 if seed % 2 else 70.0  # they were seen leaving, farther to the side than it can turn
        log, judge = live(lambda t, yaw, last=last: view(t, *([person(bearing=12.0 if t < 99 else last)] if t < 100 else []), facing=max(-48.0, min(48.0, yaw))), 400.0, seed)
        looks = [r for r in began(log, 101.0) if r["about"] == "P1" and r["skill"] == "look"]
        assert len(looks) <= 1 and "company" not in {d.kind for d in mind(judge).did if d.at > 101}  # nobody is told that it saw them
        looked.append(len(looks))
        told |= {d.kind for d in mind(judge).did if d.at > 101}
    assert sum(looked) >= 2 and "miss" in told


def test_nobody_who_only_watches_it_is_stared_at():
    """Somebody who sits there in silence and nods, or seems to, is company, and it looked into their face for up to thirteen minutes."""
    def see(t, yaw):
        nods = replace(person(1.0, 6.0), signs=["nodding"], moves=dict(facing=1.0, nods=1)) if t % 6 < 0.7 else person(1.0, 6.0)
        return view(t, nods, facing=yaw)
    for seed in range(4):
        log, _ = live(see, 400.0, seed)
        aside = [r["t"] for r in began(log) if r["about"].startswith("aside")]
        assert 4 <= len(aside) <= 10 and aside[0] > P.GAZES_S[0] and all(b - a > P.GAZES_S[0] for a, b in zip(aside, aside[1:], strict=False))
        assert not {"daydream", "doze", "inspect"} & {r["skill"] for r in began(log)}  # and no more than that
        back = [next(r for r in log.issued if r["t"] > t and r["phase"] == "start") for t in aside[:-1]]
        assert all(r["about"] == "P1" and r["t"] - t < 7 for r, t in zip(back, aside, strict=False))


def test_being_found_out_is_a_little_moment_and_not_every_time():
    found = 0
    for seed in range(10):
        calm, _ = live(lambda t, yaw: view(t, person(), facing=yaw), 300.0, seed)
        dream = next((r for r in began(calm, 20.0) if r["skill"] == "daydream"), None)
        if dream is None:
            continue
        up = dream["t"] + 4.0
        log, judge = live(lambda t, yaw, up=up: view(t, person(float(t > up)), facing=yaw), up + 60, seed)
        first = [r for r in began(log, up, own=False)][0]
        assert first["t"] < up + 1.0 and first["skill"] in ("caught", "look") and first["about"] == "P1" and first["mood"] == "shy"
        assert sum(r["skill"] == "caught" for r in log.issued) <= 1
        found += first["skill"] == "caught"
    assert found >= 3


def test_after_long_alone_it_is_glad_of_whoever_comes():
    def see(t, yaw, away=300.0):
        new = replace(person(1.0, ident="P9", known=round(t - away, 2)), signs=["moving right"], moves=dict(facing=1.0, drift=-8.0))
        return view(t, *([person()] if t < 60 else [new] if t > away + 0.3 else []), facing=yaw)
    glad = [r for seed in range(14) for r in began(live(see, 305.0, seed)[0], 300.0, own=False) if r["about"] == "P9"]
    usual = [r for seed in range(14) for r in began(live(lambda t, yaw: see(t, yaw, 75.0), 80.0, seed)[0], 75.0, own=False) if r["about"] == "P9"]
    assert {r["skill"] for r in glad} <= {"perk_up", "greet", "wiggle"} and len(glad) >= 12
    assert np.mean([r["intensity"] for r in glad]) > np.mean([r["intensity"] for r in usual]) + 0.1


# What the voice hears of it ----------------------------------------------------------------------


def test_the_account_is_true_and_changes_seldom():
    judge, texts = None, []
    log, judge = Log(), Judge()
    judge.reset(SimpleNamespace(persona="at_home", modes=(0.4, 0.5, 0.6), seed=3), lambda *_: ("", 0.0, 0.0))
    for k in range(int(900 / TICK)):
        t = log.now = round(k * TICK, 3)
        for _, r in judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=view(t)), log=log)):
            log.issue(r, t)
            log.admit(r.skill)
        text = mind(judge).account(t)
        if not texts or texts[-1][1] != text:
            texts.append((t, text))
    told = [row for row in texts if row[1]]
    assert 2 <= len(told) <= 900 / P.TELLS_S + 1 and all(b[0] - a[0] >= P.TELLS_S for a, b in zip(told, told[1:], strict=False))
    looked = {"red" if r["bearing"] < 0 else "green" if r["bearing"] < 20 else "blue" for r in began(log) if r["skill"] == "inspect" and r["t"] <= told[0][0]}
    assert all((colour in told[0][1]) <= (colour in looked) for colour in ("red", "green", "blue"))
    assert max(len(text.encode()) for _, text in told) < 330
    ago, what = mind(judge).lately(900.0)[0]
    assert 0 <= ago < 300 and what
    mind(judge).forget()
    assert not mind(judge).lately(900.0) and not mind(judge).account(901.0)


def test_it_speaks_up_only_to_somebody_who_has_looked_up_after_a_long_quiet():
    def remarks(see, seconds=1200.0, seed=1):
        out, judge, log = [], Judge(), Log()
        judge.reset(SimpleNamespace(persona="at_home", modes=(0.4, 0.5, 0.6), seed=seed), lambda *_: ("", 0.0, 0.0))
        for k in range(int(seconds / TICK)):
            t = log.now = round(k * TICK, 3)
            for _, r in judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=see(t)), log=log)):
                log.issue(r, t)
                log.admit(r.skill)
            if mind(judge).remark:
                out.append(mind(judge).remark)
                mind(judge).remark = None
        return out
    glances = remarks(lambda t: view(t, person(float(t % 40 < 1.0))))
    looks = remarks(lambda t: view(t, person(float(t % 40 < 3.0))))
    assert not glances and not remarks(view) and not remarks(lambda t: view(t, person(0.0)))
    assert 1 <= len(looks) <= 3 and looks[0][0] >= P.HUSHED_S and all(b[0] - a[0] >= P.REMARKS_S for a, b in zip(looks, looks[1:], strict=False))
    assert all(0.0 < t % 40 < 3.2 for t, _ in looks)


# Somebody who is busy ----------------------------------------------------------------------------


def works(t, contact=0.0, aside=16.0):
    """Synthetic desk work with head motion and attention on a nearby display."""
    signs = ["nodding"] if t % 9 < 0.7 else ["head tilted to the left of the picture"] if t % 14 < 1.5 else ["coming closer"] if t % 31 < 1 else []
    moves = dict(facing=1.0, aside=aside, roll=-12.0 if "tilted" in " ".join(signs) else 0.0, growth=1.4 if t % 31 < 1 else 1.0, nods=2.0 * (t % 9 < 0.7))
    return replace(person(1.0), signs=signs, moves=moves | (dict(contact=contact) if contact is not None else {}))


def clicks(t):
    return [Heard(round(t % 7, 2), "a sound", 0.5, "", None, "loud", t % 7 < 0.5, int(t % 40 > 7))] if t % 7 < 5 else []


@pytest.mark.parametrize("contact, aside", ((0.0, 0.0), (None, 16.0)))
def test_whoever_is_busy_gets_no_nods_nor_tilts(contact, aside):
    """Idle bobbing can read as a bid for attention."""
    for seed in range(4):
        log, judge = live(lambda t, yaw: view(t, works(t, contact, aside), facing=yaw, sounds=clicks(t)), 300.0, seed)
        says = [r for r in log.issued if r["phase"] == "start" and r["t"] > 12 and r["skill"] in TO_SOMEBODY and "~" not in r["about"]]
        assert not says and judge.whom.busy == {"P1"} and not [r for r in began(log) if r["skill"] == "doze" and r["about"]]  # nor does it nod off in a daydream
        assert len(began(log, 20.0)) > 5  # and it has a life of its own beside them


def test_whoever_looks_at_it_or_speaks_to_it_is_company_again_at_once():
    from loopy.judgment.with_whom import Company

    speaks = [Voice("voice 1", "Loopy, look at this", 0.4, 0.0, 12.0, "P1", "", False)]
    for more in (dict(contact=0.3), dict(voices=speaks)):
        judge, log, company = Judge(), Log(), Company()
        judge.reset(SimpleNamespace(persona="at_home", modes=(0.4, 0.5, 0.6), seed=0), lambda *_: ("", 0.0, 0.0))
        def partner(t, who, judge=judge, log=log, company=company, **heard):
            log.now, scene = t, view(t, who, facing=12.0, **heard)
            judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=scene), log=log))
            return company.partner(scene, judge.read.watcher.names, judge.whom)
        with_them = [partner(round(k * TICK, 2), works(k * TICK)) for k in range(400)]
        assert set(with_them[20:]) == {""}
        assert partner(32.0, works(32.0, more.get("contact", 0.0)), voices=more.get("voices", [])) == "P1"
        for t in (32.4, 40.0):  # a word counts for longer than a look, and it does not nod with whoever looks down at their work again
            assert partner(t, works(t)) == ("P1" if "voices" in more else "")
        judge.whom.choose("one", "P1", 41.0)
        assert partner(80.0, works(80.0)) == "P1"  # it has been asked to look at them


def test_whoever_nods_at_it_keeps_its_company_though_their_eyes_go_up_and_down():
    """A copying game can continue through intermittent eye contact."""
    for aside, stays in ((lambda t: 6.0, True), (lambda t: 16.0, False), (lambda t: 16.0 if 4.0 < t < 5.0 else 6.0, False)):  # the last has only turned back to a screen behind it
        judge, log = Judge(), Log()
        judge.reset(SimpleNamespace(persona="at_home", modes=(0.4, 0.5, 0.6), seed=0), lambda *_: ("", 0.0, 0.0))
        busy = []
        for k in range(int(40 / TICK)):
            t = log.now = round(k * TICK, 3)
            who = works(t, 1.0 if t < 4 else 0.0, 0.0 if t < 4 else aside(t))
            who.moves["facing"] = float(t < 4 or t % 1.5 > 0.4)  # a chin that goes far down turns the face away for a moment
            judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=view(t, who, facing=12.0)), log=log))
            busy.append(bool(judge.whom.busy))
        during, after = busy[int(5 / TICK):int(16 / TICK)], busy[int(20 / TICK):]
        assert not any(during) if stays else all(during)
        assert all(after)  # and whoever has not looked for so long reads what stands behind it


def test_the_noises_of_whoever_works_do_not_end_what_it_is_doing():
    quiet, noisy = ([r["t"] for r in began(live(lambda t, yaw, n=n: view(t, works(t), facing=yaw, sounds=clicks(t) if n else []), 400.0, 2)[0])] for n in (False, True))
    assert len(noisy) > 0.7 * len(quiet)
    x = Context((), Doing("inspect", 1.0, 3.0, "thing~1"), company=("P1", 12.0), busy=True, own=True)
    here, elsewhere = (react(replace(x, cues=(Cue("odd_sound", 0.1, "sound", at, 0.7, 0.8),))) for at in (None, -50.0))
    assert here.reactions[0].phase == "continue" and "continue" not in {r.phase for r in elsewhere.reactions}


def test_beside_somebody_busy_it_rests_with_its_face_elsewhere():
    """Looking at one person for too long can look like waiting for an answer."""
    for seed in range(4):
        faces = []
        def see(t, yaw, faces=faces):
            faces.append(abs(yaw - 12.0) < P.STARES_DEG)
            return view(t, *([works(t)] if abs(yaw - 12.0) < 37 else []), facing=yaw)
        log, _ = live(see, 900.0, seed)
        assert np.mean(faces[1000:]) < 0.15
        assert not [r for r in began(log) if r["skill"] in ("perk_up", "greet") and r["about"] == "P1"]  # and with nothing to show it does not ask for anybody


def test_nothing_happens_to_it_right_before_somebody_who_works():
    """A hiccup into the face of somebody who had just gone back to work was taken for a wish, and so would a yawn be, and a head that sinks."""
    for facing, here in ((12.0, False), (-14.0, True)):
        kinds = set()
        for seed in range(900):
            pastime = P.Pastime(seed)
            pastime.somebody = "P1", 12.0, 100.0
            pastime._think(view(100.0, works(100.0), spots=()), Context((), Doing(), busy=True, company=("P1", 12.0), facing=facing, arousal=0.1))
            kinds.add(pastime.kind)
        assert ({"odd", "nap"} <= kinds) == here and "dream" in kinds


def test_when_they_go_back_to_work_it_turns_aside_soon():
    """Its eyes stayed on their face for twenty seconds and went up and down with it, as they bent over their work and sat up again."""
    for seed in range(4):
        log, judge = live(lambda t, yaw: view(t, works(t, 3.0 if 50.0 < t < 54.0 else 0.0), facing=yaw), 62.0, seed)
        there = [r for r in log.issued if 50.0 < r["t"] < 54.0 and r["about"] == "P1" and r["phase"] in ("start", "revise")]
        gone = [r["t"] for r in began(log, 54.0) if "~" in r["about"]]
        assert there and gone and gone[0] < 61.0


# Free to look round -------------------------------------------------------------------------------


def test_alone_it_looks_as_far_as_it_can_to_both_sides_high_and_low():
    for seed in range(3):
        log, judge = live(lambda t, yaw: view(t, facing=yaw), 1800.0, seed)
        walks = [r for r in began(log) if r["about"].startswith("walk")]
        assert len(walks) > 8 and max(r["bearing"] for r in walks) > 50 and min(r["bearing"] for r in walks) < -50
        assert all(r["tempo"] < 0.1 for r in walks if r["skill"] == "look")  # and nothing of it is hurried
        when = [r["t"] for r in began(log) if r["skill"] != "ear_flick"]
        gaps = np.diff(when)
        rests = gaps[gaps > 14]
        assert rests.std() > 0.35 * rests.mean() and rests.max() > 60  # no two rests are alike, and now and then it only sits there
        assert len(when) < 30 * 2.5


def test_the_light_in_the_window_is_worth_a_long_look():
    lit = lambda t, yaw: replace(view(t, facing=yaw), light=0.6, window=(48.0, 15.0))  # noqa: E731
    looks = [r for seed in range(4) for r in began(live(lit, 1200.0, seed)[0]) if r["about"].startswith("light") and r["skill"] == "look"]
    assert 3 <= len(looks) <= 10 and all(r["hold_s"] >= 8 and r["bearing"] == 48.0 for r in looks)
    dark = lambda t, yaw: replace(view(t, facing=yaw), light=0.05, window=(48.0, 15.0))  # noqa: E731
    assert not [r for r in began(live(dark, 600.0, 1)[0]) if r["about"].startswith("light")]


# Asking somebody to come and see ------------------------------------------------------------------


def finds(t, yaw, news=100.0, met=(20.0, 24.0), who=works, **more):
    """Somebody who has looked at Loopy once, and since then works. Something new lies on the table from ``news`` on."""
    new = replace(BLUE, bearing=-14.0, news=news) if t > news else BLUE
    there = who(t, 2.0 if met[0] < t < met[1] else 0.0)
    return view(t, *([replace(there, signs=more.pop("signs", there.signs))] if abs(yaw - 12.0) < 37 else []), facing=yaw, spots=(RED, GREEN, new), **more)


def asks(log, since=0.0):
    return [r["t"] for r in began(log, since) if r["skill"] == "perk_up" and r["about"] == "P1"]


def test_it_shows_what_it_has_found_once_and_gives_up():
    asked = 0
    for seed in range(8):
        log, judge = live(finds, 1000.0, seed)
        times = asks(log)
        if not times:
            continue
        asked += 1
        assert times[0] > 100 and times[-1] - times[0] < 12 and len(times) == 2  # it looks from the thing to them and again, and that is all
        row = [r for r in began(log) if times[0] - 8 < r["t"] < times[-1] + 14]
        assert row[0]["bearing"] == -14.0 and row[-1]["bearing"] != 12.0 and row[-1]["about"] != "P1"
        assert mind(judge).showing is None
    assert asked >= 5


@pytest.mark.parametrize("why", ("never met", "types", "telephones", "talks", "just asked"))
def test_nobody_is_asked_who_has_no_time_or_never_had(why):
    def see(t, yaw):
        if why == "never met":
            return finds(t, yaw, met=(-1.0, -1.0))
        if why == "types":
            return finds(t, yaw, sounds=[Heard(1.0, "a sound", 0.5, "", None, "ordinary", False, 3)])
        if why == "telephones":
            return finds(t, yaw, signs=["a hand at the head"])
        if why == "talks":
            return finds(t, yaw, voices=[Voice("voice 1", "no we ship it on Friday", 2.0, round(t % 30, 2), 12.0, "P1", "", False)])
        return finds(t, yaw, news=100.0 if t < 420 else 420.0)
    for seed in range(5):
        times = asks(live(see, 800.0 if why == "just asked" else 500.0, seed)[0])
        assert len(times) <= 2 and times[-1] - times[0] < 12 if why == "just asked" and times else not times


def test_it_asks_no_more_than_once_in_a_quarter_of_an_hour():
    pastime, thing, t = P.Pastime(0), P.Thing("spot9", -14.0, -8.0, 0.6, "something blue", news=1990.0), 2000.0
    pastime.somebody, pastime.met_at = ("P1", 12.0, t), 1980.0
    x = Context((), Doing(), busy=True, company=("P1", 12.0), ease=0.9, valence=0.4)
    for ago, may in ((300.0, False), (850.0, False), (950.0, True)):
        pastime.shown_at = t - ago
        assert pastime._would_show(thing, view(t, works(t)), x) == may


def test_whoever_is_busy_gets_no_bow_whatever_happens_but_a_thing_does():
    assert vetoes(Context((), busy=True)) >= TO_SOMEBODY
    assert not vetoes(Context((), busy=True, own=True)) & TO_SOMEBODY and not vetoes(Context(())) & TO_SOMEBODY


def test_whoever_comes_to_see_hears_what_it_is():
    told = 0
    for seed in range(8):
        first = asks(live(finds, 700.0, seed)[0])
        if not first:
            continue
        up, said_so = first[0] + 1.5, []
        def see(t, yaw, up=up):
            return finds(t, yaw, who=lambda t, c: works(t, c or 3.0 * (t > up)))
        judge, log, yaw = Judge(), Log(), 0.0
        judge.reset(SimpleNamespace(persona="at_home", modes=(0.4, 0.5, 0.6), seed=seed), lambda *_: ("", 0.0, 0.0))
        for k in range(int((up + 8) / TICK)):
            t = log.now = round(k * TICK, 3)
            for _, r in judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=see(t, yaw)), log=log)):
                log.issue(r, t)
                log.admit(r.skill)
                at = judge.tracks.get(r.about)
                yaw = at[1] if at and r.phase == "start" else r.bearing if r.bearing is not None else yaw
            if mind(judge).remark and mind(judge).remark not in said_so:
                said_so.append(mind(judge).remark)
        told += any("something blue" in words for _, words in said_so)
        assert not [r for r in began(log, up + 1.5) if r["about"].startswith("thing")]  # and it stays with them
    assert told >= 4


@pytest.mark.parametrize("words", ("What is the weather like today?", "Yeah.", "I think we should call him tomorrow."))
def test_whom_a_sentence_is_for_does_not_depend_on_where_it_looks(words):
    """It had looked elsewhere for five seconds, and somebody it knew to be there was a voice from nowhere."""
    kinds, turned = set(), []
    for away in (0.0, 3.0, 10.0, 25.0):
        judge, log = Judge(), Log()
        judge.reset(SimpleNamespace(persona="at_home", modes=(0.4, 0.5, 0.6), seed=0), lambda *_: ("", 0.0, 0.0))
        for k in range(int(105 / TICK)):
            t = log.now = round(k * TICK, 3)
            ago = max(0.1, t - 100 + away) if away else 0.1
            who = [replace(person(), known=round(t + 5, 2), ago=round(ago, 2), moves=dict(facing=0.0) if ago < 1.4 else {})] if ago < 5 else []
            heard = said(t, 100.0, 102.0, words, 12.0)
            heard = [replace(v, again=12.0) for v in heard]
            for _, r in judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=view(t, *who, facing=-55.0 if ago > 0.1 else 12.0, voices=heard)), log=log)):
                log.issue(r, t)
                log.admit(r.skill)
        kinds.add(judge.read.watcher.listener.lately(log.now, 60.0)[-1].meant.kind)
        assert judge.whom.who == "P1"
        turned += [[r for r in log.issued if r["t"] < 101.2 and r["phase"] in ("start", "revise")][-1]["about"]] if away else []
    assert kinds == {"loopy"} and set(turned) == {"P1"}

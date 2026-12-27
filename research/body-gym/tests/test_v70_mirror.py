"""Keeping company end to end: people on the stage, a late and jittery tracker, the engine, the writer and the servo."""

import math
import shutil

import numpy as np
import pytest
from body_gym.v70 import situation, stage
from body_gym.v70.arena import INVITES, Performer, run
from body_gym.v70.contract import HZ, Directive, Reaction, Speech
from body_gym.v70.perceived import Perception
from body_gym.v70.plant import Plant
from test_v70_scene import (  # noqa: F401
    PEOPLE,
    on,
    scene,
    someone,
    still,
    turning,
    world,
)

from loopy.judgment.with_whom import KEEPS, PARTS
from loopy.motion import mirror, reach
from loopy.motion.motion_stream import PAST

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="clips are stored as video")
EVERY = 4  # ticks between the rows that are compared


@pytest.fixture(scope="module", autouse=True)
def refined():
    """The reach model that Play uses."""
    before = reach.active_model()
    reach.use_model("refined")
    yield
    reach.use_model(before)


KINDS = "nod nod tilt_left tilt_right shake sway".split()


class Companion:
    """Looks at whoever is near, and does what it is told at given times."""

    def __init__(self, *plan):
        self.plan = plan

    def reset(self, s):
        self.tracks, self.who, self.left = {}, None, list(self.plan)

    def decide(self, obs):
        out = []
        while self.left and self.left[0][0] <= obs.now:
            out.append((obs.now, self.left.pop(0)[1]))
        if obs.quick:
            p = obs.quick.scene
            self.tracks = {s.id: (p.t - s.ago, s.bearing, -s.elevation) for s in p.sights}
            near = [s for s in p.sights if s.kind == "person" and s.ago < 0.8]
            if near and near[0].id != self.who:
                self.who = near[0].id
                out.append((obs.quick.seen_at, Reaction("start", "look", self.who, near[0].bearing)))
        return out


def company(world, s, seconds, judge=None):  # noqa: F811
    s.seconds = seconds
    for a in s.actors:
        a.path = [(-1, *a.path[0][1:]), (seconds + 3, *a.path[0][1:])]
    view, performer, layer = Perception(s, on(world, s)), Performer(judge or Companion()), []
    step = performer.step

    def watched(tick, obs):
        pose = step(tick, obs)
        layer.append(performer.stream.plan.company[PAST, 0].copy())
        return pose
    performer.step = watched
    trace = run(s, performer, perceive=lambda _, now, poses: view.at(now, poses), plant=Plant(s.seed))
    return performer, trace, np.array(layer)


def truth(world, s, poses, who="p1"):  # noqa: F811
    st = on(world, s)
    rows = [next(r for r in st.truth(k / HZ, poses) if r.id == who) for k in range(0, len(poses) - 1, EVERY)]
    return np.array([(r.roll, r.pitch, r.yaw) for r in rows])


def moves(seed, seconds, kinds=KINDS):
    """One movement after another, with pauses."""
    rng, t, out = np.random.default_rng(seed), 1.5, []
    while t < seconds - 3:
        lasts = rng.uniform(1.2, 2.6)
        out.append((round(t, 2), round(t + lasts, 2), str(rng.choice(kinds))))
        t += lasts + rng.uniform(0.6, 2.0)
    return out


def match(them, us, lags):
    """The best correlation over all scenes together of what they did with what the head did up to 1.2 s later, and when."""
    def at(lag):
        a, b = (np.concatenate([x - x.mean(0) for x in rows]) for rows in ([p[: len(p) - lag] for p in them], [q[lag:] for q in us]))
        return (a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum())
    best = max(lags, key=at)
    return at(best), best * EVERY / HZ


# What is seen


def test_a_head_turned_by_a_known_amount_is_painted_where_the_truth_says(world):  # noqa: F811
    for name, axis in (("tilt_left", "roll"), ("tilt_right", "roll"), ("sway", "bearing")):
        s = scene([someone(actions=[(1.0, 4.0, name)], elevation=4)])
        st, empty = on(world, s), on(world, scene([]))
        t = max(np.arange(1.2, 3.8, 0.1), key=lambda t: abs(st.moving(s.actors[0], t, None)[3 if name == "sway" else 0]))
        row = next(r for r in st.truth(t, still()) if r.id == "p1")
        changed = np.abs(st.picture(t, still()).astype(int) - empty.picture(t, still())).sum(-1) > 60
        y, x = np.nonzero(changed)
        crown = x[y < y.min() + 8].mean() / 320
        assert abs(crown - (row.head[0] + row.head[2]) / 2 - 0.045 * math.sin(math.radians(row.roll))) < 0.02
        assert abs(getattr(row, axis)) > 3 and (name != "tilt_left" or row.roll < 0) and (name != "tilt_right" or row.roll > 0)


@pytest.mark.parametrize("trace", [still()[None], turning()])
def test_the_tracker_measures_head_turns_although_its_own_camera_moves(world, trace):  # noqa: F811
    errors, true = [], []
    for seed, kind in enumerate(["nod", "shake", "tilt_left", "sway"] * 3):
        s = scene([someone(actions=[(1.0, 3.2, kind), (4.0, 6.0, kind)], ident=PEOPLE[seed % 7], bearing=4.0)])
        s.seed = seed
        st = on(world, s)
        follow = stage.Tracker(st)
        found, real = [], []
        while follow.k < 110:
            t = follow.k / stage.TRACK_FPS
            rows = [r for r in follow.step(trace) if r.seen_at == round(t, 4) and abs(r.distance - 1) < 0.4]
            if rows and (look := stage.look(rows[0])):  # some pictures show no face to read
                one = next(r for r in st.truth(t, trace) if r.id == "p1")
                found.append(look[1:5])
                real.append((one.roll, one.pitch, one.yaw, one.distance * math.sin(math.radians(one.bearing))))
        errors.append(np.array(found) - real - np.median(np.array(found) - real, 0))  # nobody knows how somebody usually holds their head
        true.append(np.array(real))
    errors, true = np.concatenate(errors), np.concatenate(true)
    usually = (1.48 * np.median(np.abs(errors), 0)) ** 2
    assert (usually < 0.35 * true.var(0)).all() and (errors.std(0)[:3] > 0.3).all()
    # The chin alone is now and then read far too low while the camera turns.
    assert ((errors**2).mean(0) < (0.35, 0.35 if len(trace) == 1 else 1.6, 0.35, 0.35) * true.var(0)).all()


def test_the_eyes_read_all_of_a_tilt_and_four_fifths_of_a_nod_and_less_surely_in_movement(world):  # noqa: F811
    """As they did for a person on a display before the real robot: size .8, and noise that grows by half with a slow turn."""
    def read(kind, trace):
        true, got = [], []
        for seed in range(12):
            s = scene([someone(actions=[(1.0, 3.2, kind), (4.0, 6.0, kind)], ident=PEOPLE[seed % 7], bearing=4.0)])
            s.seed, st = seed, on(world, s)
            follow, k = stage.Tracker(st), dict(nod="pitch").get(kind, "roll")
            rows = [(getattr(next(x for x in st.truth(r.seen_at, trace) if x.id == "p1"), k), getattr(r, k)) for _ in range(100) for r in follow.step(trace)
                    if r.seen_at == round((follow.k - 1) / stage.TRACK_FPS, 4) and r.roll is not None and abs(r.distance - 1) < 0.4]
            a, b = np.array(rows).T
            true.append(a - np.median(a)), got.append(b - np.median(b))
        a, b = np.concatenate(true), np.concatenate(got)
        size = np.median(b[a > 8] / a[a > 8]) if kind == "nod" else a @ b / (a @ a)
        return size, 1.48 * np.median(np.abs(b - size * a))
    (nod, rough), (tilt, _), (_, rougher) = read("nod", still()[None]), read("tilt_right", still()[None]), read("nod", turning())
    assert 0.7 < nod < 0.92 and 0.93 < tilt < 1.07 and 0.8 < rough < 1.5 and rougher > 1.25 * rough, (nod, tilt, rough, rougher)


def test_a_view_tells_nods_from_shakes_and_both_from_sitting_still(world):  # noqa: F811
    signs = {}
    for kind in ("nod", "shake", "sway", "follow"):  # following a head that never moves is sitting still
        view = Perception(s := scene([someone(actions=[(1.0, 4.0, kind)])]), on(world, s))
        signs[kind] = {sign for t in np.arange(1.8, 4.2, 0.2) for x in view.at(round(t, 2), still()).sights if x.sure > 0.5 for sign in x.signs}
    assert "nodding" in signs["nod"] and "shaking their head" in signs["shake"] and "swaying" in signs["sway"]
    assert not signs["follow"] & {"nodding", "shaking their head", "swaying"}


# What the body makes of it


def test_the_measured_head_follows_the_person_and_nobody_else(world):  # noqa: F811
    them, us = [], []
    for k in range(5):
        s = scene([someone(actions=moves(k, 32), ident=PEOPLE[k], bearing=6.0 * k - 12, distance=0.8 + 0.1 * k)])
        s.seed = 40 + k
        _, trace, _ = company(world, s, 32.0)
        them.append(truth(world, s, trace.poses)[25:])
        us.append(trace.poses[::EVERY][25 : 25 + len(them[-1]), :3])
    lags = range(5, 16)  # 0.4 to 1.2 s
    for axis, name in ((0, "roll"), (1, "nod")):
        a, b = [p[:, axis] for p in them], [q[:, axis] for q in us]
        r, lag = match(a, b, lags)
        swapped = np.mean([match(a[n:] + a[:n], b, lags)[0] for n in range(1, 5)])
        assert r > dict(roll=0.8, nod=0.5)[name] and 0.4 <= lag <= 1.2 and swapped < 0.2, (name, r, lag, swapped)  # a nod is read less well


def test_a_still_person_is_not_credited_with_loopys_own_movement(world):  # noqa: F811
    acts = [(1.0 + 1.6 * k, Reaction("start", skill, "", bearing)) for k, (skill, bearing) in enumerate(
        [("look", 25.0), ("laugh", None), ("look", -20.0), ("nod", None), ("tilt", None), ("shake", None), ("look", 15.0), ("startle", None), ("bounce", None), ("proud", None)])]
    performer, trace, layer = company(world, scene([someone(bearing=3.0)]), 18.0, Companion(*acts))
    assert np.ptp(trace.poses[:, 2]) > 25 and np.ptp(trace.poses[:, 0]) > 6 and performer.company.who  # Loopy moved, and somebody was there
    assert np.abs(layer[:, :3]).max() < 1.5


def test_only_the_one_who_speaks_to_loopy_is_followed(world):  # noqa: F811
    words = [("Loopy,", 0.1, 0.4), ("look", 0.5, 0.8), ("here.", 0.9, 1.2)]
    s = scene([someone("p1", PEOPLE[0], 14.0, 0.9, [(5.0, 7.5, "tilt_right")]), someone("p2", PEOPLE[1], -14.0, 0.8, [(9.0, 11.5, "tilt_right")])],
              speech=[Speech(1.0, "p1", "Loopy, look here.", "a.wav", words, "warm")])
    _, trace, layer = company(world, s, 12.0)
    assert layer[5 * HZ : 9 * HZ, 0].max() > 5 and np.abs(layer[round(9.6 * HZ) :, 0]).max() < 2.5  # they tilt by more than ten


def test_system_2_hears_once_that_the_body_goes_along_and_once_that_it_has_stopped(world):  # noqa: F811
    s = scene([someone(actions=moves(3, 14, ["nod", "tilt_left", "tilt_right"]))])
    told = [(x["note"], x["t"]) for x in company(world, s, 38.0)[1].labels if x["note"] in (KEEPS, PARTS)]
    # Once in a while the eyes see a movement that was none, and then the company lasts some seconds longer.
    assert [note for note, _ in told] == [KEEPS, PARTS] and 3 < told[0][1] < 12 and 14 < told[1][1] < 36, told
    assert not [x for x in company(world, scene([someone()]), 15.0)[1].labels if x["note"] == KEEPS]  # beside somebody who sits still there is no news


def test_a_stop_and_a_request_are_obeyed_whatever_the_person_does(world):  # noqa: F811
    restless = moves(3, 20, ["nod", "tilt_left", "tilt_right"])
    s = scene([someone(actions=restless)], directives=[Directive(6.0, "Stop moving.", [], "stop")])
    _, trace, layer = company(world, s, 14.0)
    assert np.abs(np.diff(trace.command[round(6.6 * HZ) :], axis=0)).max() < 1e-6 and not layer[round(6.1 * HZ) :].any()
    s = scene([someone(actions=restless)], directives=[Directive(6.0, "Nod twice.", [dict(skill="nod", count=2)])])
    performer, trace, layer = company(world, s, 9.0)
    assert np.abs(layer[round(6.5 * HZ) : round(7.5 * HZ), :3]).max() < 1.0 and performer.stream.mirror.strength in (0.0, 1.0)


def test_somebody_who_follows_loopys_lead_is_noticed(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mirror, "LEAD_EVERY_S", (4.0, 6.0))  # more often than Loopy would, to have something to count

    def visit(last, seed):
        s = scene([someone(ident=PEOPLE[seed], actions=[*moves(8 + seed, 14, ["tilt_left", "tilt_right", "nod"]), *([(13.0, 40.0, last)] if last else [])])])
        s.seed = 5 + seed
        seen, judge = [], Companion()
        decide = judge.decide
        judge.decide = lambda obs: seen.append(obs.mirror.led) or decide(obs)
        _, trace, _ = company(world, s, 40.0, judge)
        assert sum(x["note"] == INVITES for x in trace.labels) == len({led.at for led in seen if led})  # and System 2 is told
        return list({led.at: led for led in seen if led and led.at > 13.0}.values())
    follows, alone = ([led for seed in range(7) for led in visit(last, seed)] for last in ("follow", ""))
    assert len(follows) > 3 and sum(led.taken_at is not None for led in follows) / len(follows) >= 0.35  # over 24 seeds 23 of 41, and 25 of 47 without company at rest
    assert not any(led.taken_at for led in alone)


def test_asked_to_copy_a_head_it_goes_along_while_they_move_and_once(world):  # noqa: F811
    soon, again = [], []
    for seed in range(8):
        s = scene([someone(ident=PEOPLE[seed % 7], actions=[(4.0, 5.8, "tilt_left"), (9.0, 10.6, "nod")])],
                  directives=[Directive(3.0, "Copy their head.", [dict(skill="copy_head", target="person", name="p1", for_s=11.0)])])
        s.seed = 5 + seed
        performer, trace, _ = company(world, s, 14.5)
        rows = trace.command
        assert np.abs(rows[3 * HZ : round(4.4 * HZ), 0]).max() < 3  # it waits
        assert performer.stream.mirror.strength in (0.0, 1.0)
        for axis, side, begins, ends in ((0, -1, 4.0, 5.8), (1, 1, 9.0, 10.6)):
            moved = side * (rows[:, axis] - np.median(rows[round((begins - 0.5) * HZ) : round((begins + 0.1) * HZ), axis]))
            during = moved[round((begins + 0.2) * HZ) : round((ends + 0.2) * HZ)]
            soon.append(during.max() > 5)
            again.append(moved[round((ends + 1.6) * HZ) : round((ends + 3.2) * HZ)].max() > 6)
    assert np.mean(soon) >= 0.75, soon  # now and then something hides a face
    assert np.mean([twice for given, twice in zip(soon, again, strict=True) if given]) < 0.15, (soon, again)


def test_going_along_with_a_movement_counts_as_a_copy_of_it(world):  # noqa: F811
    for count, seconds, over in ((1, 4.0, False), (1, 8.5, True), (2, 8.5, False)):  # one that is given up lasts until 11
        s = scene([someone(actions=[(4.0, 5.8, "tilt_left")])], directives=[Directive(3.0, "Copy me.", [dict(skill="copy_head", target="person", name="p1", count=count)])])
        performer, trace, _ = company(world, s, seconds)
        assert (performer.request is None) == over and (seconds < 5 or np.abs(trace.command[round(4.4 * HZ) : 6 * HZ, 0]).max() > 5)


# Scenes


def test_one_family_in_eight_is_a_visit_and_people_in_it_keep_moving(world):  # noqa: F811
    families = [situation.generate("train", seed, world["catalog"]) for seed in range(120)]
    visits = [f for f in families if f[0].family.split("/")[0] in situation.VISITS]
    assert 6 <= len(visits) <= 26 and {s.family.split("/")[0] for f in visits for s in f} == set(situation.VISITS)
    for s in (s for f in visits for s in f):
        assert s.seconds == 30.0 and sum(name in situation.MOVES for a in s.actors for *_, name in a.actions) >= 3

"""The scorer must not be fooled by a frozen, flapping, nodding, guessing or mislabelled robot."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70 import baselines, report
from body_gym.v70.arena import Episode, Performer, Trace, public, run
from body_gym.v70.contract import (
    DELAY_SETS,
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
from body_gym.v70.hearing import FEATURES
from body_gym.v70.score import Reading, parts, pool, score, tallies

from loopy.judgment.facts import Perceived
from loopy.judgment.mind import QUICK_SOUND_LATE_S, SOUND_LATE_S
from loopy.motion.expression import FIELDS, ease
from loopy.motion.mirror import Mirror
from loopy.motion.motion_stream import Beat

REST = np.array([0, 0, 0, 0, -10, 10, 0, 0, 0], float)
R = Reaction
NOD = [(0.3, dict(pitch=10)), (0.3, {})]


def trace(seconds, *moves, lag=0.2, labels=(), admissions=()):
    """Eased keyframes, each (start, [(seconds, axes)]), as the servo would show them."""
    n = int(seconds * 50)
    command = np.tile(REST, (n, 1))
    for start, frames in moves:
        t, last = round(start * 50), np.zeros(9)
        for length, axes in frames:
            target = np.zeros(9)
            for k, v in axes.items():
                target[FIELDS.index(k)] = v
            ticks = max(1, round(length * 50))
            for i in range(ticks):
                if t + i < n:
                    command[t + i] += last + (target - last) * ease(i / ticks)
            t, last = t + ticks, target
        command[t:] += last
    late = round(lag * 50)
    measured = np.r_[np.repeat(command[:1], late, 0), command[: n - late]]
    return Trace("s", command, measured, labels=list(labels), admissions=list(admissions))


def scene(events=(), seconds=12.0, **rest):
    return Situation("s", "dev", "f", seconds, "home", "desk", "at_home", 1, events=list(events), **rest)


def only(card):
    assert len(card["events"]) == 1
    return card["events"][0]


BANG = Event(5.0, "bang", "sound", 30.0)
SPOKEN = Event(4.0, "speech", "a", 0.0, evident=5.0)


# ----- did it respond, in time, with the right movement, to the right place ----------------------


def test_a_real_nod_counts_and_its_label_does_not():
    ask = {0: [R("start", "nod", onset=(0, 0.8))]}
    good = only(score(scene([SPOKEN]), trace(12, (5.3, NOD)), ask))
    assert good["good"] and good["latency"] == pytest.approx(0.5, abs=0.1)
    shake = [(0.3, dict(yaw=10)), (0.4, dict(yaw=-10)), (0.3, {})]
    lied = score(scene([SPOKEN]), trace(12, (5.3, shake), labels=[dict(t=5.3, skill="nod", bearing=None)]), ask)
    assert not only(lied)["good"] and lied["labels"]["true"] == [False]
    assert lied["labels"]["covered"] == [False]


@pytest.mark.parametrize("start", [4.3, 4.6, 4.86])
def test_moving_before_the_evidence_is_a_guess(start):
    row = only(score(scene([SPOKEN]), trace(12, (start, NOD)), {0: [R("start", "nod", onset=(0, 0.8))]}))
    assert not row["good"] and row["early"]


def test_late_is_not_the_same_as_absent():
    row = only(score(scene([SPOKEN]), trace(12, (6.4 + DELAYS.words, NOD)), {0: [R("start", "nod", onset=(0, 0.8))]}))
    assert row["best"]["kind"] and not row["best"]["timely"] and not row["good"]


@pytest.mark.parametrize("kind,sense", [("bang", "sound"), ("wave", "sight"), ("speech", "words"), ("laugh", "name"), ("own_speech", None)])
def test_an_answer_that_could_not_come_sooner_is_not_late_and_none_comes_before_it_could(kind, sense):
    late = getattr(DELAYS, sense) if sense else 0.0
    s = scene([Event(5.0, kind, "self" if sense is None else "a", 0.0)], actors=[Actor("a", "person", "x", [(0, 0, 0, 1), (12, 0, 0, 1)])])

    def nods(after):  # when the measured head begins to move, counted from the event
        return only(score(s, trace(12, (5.0 + after - 0.2, NOD)), {0: [R("start", "nod", onset=(0, 0.5))]}))
    assert nods(late + 0.6)["good"] and nods(late + 0.6)["latency"] == pytest.approx(late + 0.6, abs=0.1)  # as people see it
    assert not nods(late + 0.95)["good"]
    assert late == 0 or not nods(late - 0.1)["good"]


@pytest.mark.parametrize("yaw,right", [(30, True), (22, True), (-30, False), (10, False)])
def test_direction_comes_from_measured_gaze(yaw, right):
    look = trace(12, (5.6, [(0.8, dict(yaw=yaw))]))
    # The controller claims the right bearing either way.
    look.labels.append(dict(t=5.6, skill="look", bearing=30.0))
    card = score(scene([BANG]), look, {0: [R("start", "look", "sound", 30.0, onset=(0, 1))]})
    assert only(card)["good"] is right and card["labels"]["direction"] == [right]


def test_looking_at_the_neighbour_is_the_wrong_target():
    people = [Actor(k, "person", "x", [(0, b, 0, 1), (12, b, 0, 1)]) for k, b in (("a", 20.0), ("b", 33.0))]
    ask = {0: [R("start", "look", "a", 20.0, onset=(0, 1))]}
    s = scene([Event(5.0, "wave", "a", 20.0)], actors=people)
    assert only(score(s, trace(12, (5.3, [(0.7, dict(yaw=21))])), ask))["good"]
    assert not only(score(s, trace(12, (5.3, [(0.7, dict(yaw=31))])), ask))["good"]


def test_throwing_every_axis_is_not_a_nod_or_a_look():
    out = dict(yaw=25, pitch=12, roll=14, x=0.01, z=0.009, right=-60, left=60)
    spasm = trace(12, (5.3, [(0.35, out), (0.35, {})]))
    for skill in ("nod", "look", "tilt", "ear_flick"):
        assert not only(score(scene([BANG]), spasm, {0: [R("start", skill, "sound", 30.0)]}))["good"], skill


def test_any_acceptable_reaction_will_do_but_parts_cannot_be_mixed():
    ask = {0: [R("start", "look", "sound", 30.0, onset=(0, 0.5)), R("start", "nod", onset=(3, 4))]}
    assert only(score(scene([BANG]), trace(12, (8.3, NOD)), ask))["good"]
    # A timely nod has the timing of one answer and the movement of the other.
    assert not only(score(scene([BANG]), trace(12, (5.3, NOD)), ask))["good"]


def test_announcing_many_gestures_is_not_choosing_one():
    ask = {0: [R("start", "nod"), R("start", "tilt"), R("wait", "still")]}

    def choice(*played):
        t = trace(12, (5.3, NOD), labels=[dict(t=5.3, skill=s, bearing=None) for s in ("nod", "tilt", "greet", "look", "giggle", "listen")])
        t.doing = [dict(t=5.3 + 0.2 * i, skill=s, about="", since=0, left=1, asked=False) for i, s in enumerate(played)]
        return score(scene([SPOKEN]), t, ask)["events"][0]["chose"]

    assert choice("nod", "nod") == 1 and choice("listen") == 0 and choice("giggle", "nod") == 0.5
    assert choice("still") is None  # leaving it is judged by the other parts


def test_ears_that_shoot_up_and_then_tremble_are_still_a_fright():
    shiver = [(0.2, dict(right=-70, left=70)), *[(0.16, dict(right=-70 + d, left=70 - d)) for d in (30, 0, 30, 0)], (0.4, {})]
    ask = {0: [R("start", "startle", onset=(0, 0.5))]}
    assert only(score(scene([BANG]), trace(12, (5.6, shiver)), ask))["good"]
    # A dance already under way is not held against it.
    sway = [step for _ in range(12) for step in ((0.4, dict(roll=10)), (0.4, dict(roll=-10)))]
    assert only(score(scene([BANG]), trace(12, (1.0, sway), (5.6, shiver)), ask))["good"]


@pytest.mark.parametrize("out,reads", [(35, {"perk"}), (80, {"perk", "flatten"})])
def test_ears_that_swing_far_out_fold(out, reads):
    fold = trace(12, (5.3, [(0.5, dict(right=-out, left=out))]))
    assert {m.kind for m in Reading(fold.measured).movements} == reads


def test_what_the_camera_never_showed_is_not_held_against_loopy():
    def waved(bearing, yaw=0):
        s = scene([Event(5.0, "wave", "a", bearing, evident=6.0, end=8.0)], actors=[Actor("a", "person", "x", [(0, bearing, 0, 1), (12, bearing, 0, 1)])])
        return only(score(s, trace(12, (1.0, [(1.0, dict(yaw=yaw))])), {0: [R("start", "greet", "a", onset=(0, 1.2))]}))
    assert waved(70)["status"] == "unseen"
    assert waved(20)["status"] == waved(70, yaw=40)["status"] == "due"


def test_nothing_is_expected_of_a_body_that_is_carrying_out_a_request():
    busy = trace(12)
    busy.doing = [dict(t=k * 0.08, skill="nod", asked=4 < k * 0.08 < 7) for k in range(150)]
    ask = {0: [R("start", "startle")], 1: [R("start", "startle")]}
    card = score(scene([BANG, Event(9.0, "bang", "sound", 30.0)]), busy, ask)
    assert [e["t"] for e in card["events"]] == [9.0]


def test_a_little_life_of_its_own_is_fine_and_a_lot_is_fidgeting():
    scans = [(t, [(0.6, dict(yaw=20)), (0.8, dict(yaw=-20)), (0.6, {})]) for t in (6.0, 10.0, 14.0, 19.0)]
    empty = scene([Event(0.3, "nothing", end=30.0, text="empty")], seconds=30.0)
    said = [dict(t=t, skill="scan", bearing=None) for t, _ in scans]
    one, many = (score(empty, trace(30, *scans[:n], labels=said[:n]), {}) for n in (1, 4))
    assert one["quiet"]["seconds"] == 25 and one["quiet"]["false_starts"] == 0 and only(one)["clean"]
    assert many["quiet"]["false_starts"] >= 2 and not only(many)["clean"]


def test_standing_still_is_never_an_answer():
    ask = {0: [R("start", "freeze"), R("start", "startle")]}
    still = only(score(scene([BANG]), trace(12), ask))
    assert still["status"] == "due" and not still["good"]
    sway = [step for _ in range(6) for step in ((0.4, dict(roll=10)), (0.4, dict(roll=-10)))]
    stopping = trace(12, (0.5, [*sway, (0.3, {})]))
    assert only(score(scene([BANG]), stopping, ask))["good"]


def test_optional_events_judge_what_was_done_and_not_the_silence():
    ask = {0: [R("wait", "still"), R("start", "look", "sound", 30.0, onset=(0, 1))]}
    quiet = tallies(score(scene([BANG]), trace(12), ask))
    assert ("answer", "bang") not in quiet and ("fitting", "bang") not in quiet
    wrong = tallies(score(scene([BANG]), trace(12, (5.3, NOD)), ask))
    assert wrong["fitting", "bang"] == (0, 1)


def test_recovery_and_duplicates():
    back = [(0.3, dict(x=-0.01, right=-50, left=50)), (0.5, dict(x=-0.01, right=-50, left=50)), (0.6, {})]
    ask = {0: [R("start", "startle", "sound")]}
    assert only(score(scene([BANG]), trace(12, (5.6, back)), ask))["recovered"] is True
    assert only(score(scene([BANG]), trace(12, (5.6, back[:1])), ask))["recovered"] is False
    twice = only(score(scene([SPOKEN]), trace(12, (5.3, NOD), (6.8, NOD)), {0: [R("start", "nod", onset=(0, 0.8))]}))
    assert twice["duplicates"] == 1


# ----- nothing due -------------------------------------------------------------------------------


def test_restraint_and_quiet():
    s = scene([Event(5.0, "nothing", end=8.0)], 40.0)
    drift = trace(40, *((t, [(2.5, dict(yaw=5, z=0.001)), (2.5, {})]) for t in range(1, 36, 5)))
    calm = score(s, drift, {})
    assert only(calm)["clean"] and calm["quiet"]["false_starts"] == 0
    twitchy = score(s, trace(40, (6.0, NOD), (15.0, NOD), (25.0, NOD)), {})
    assert not only(twitchy)["clean"] and twitchy["quiet"]["false_starts"] == 2


def test_endless_fidgeting_is_charged_for_as_long_as_it_lasts():
    wave = [step for _ in range(45) for step in ((0.4, dict(roll=9)), (0.4, dict(roll=-9)))]
    card = score(scene([Event(20.0, "nothing", end=24.0)], 40.0), trace(40, (1.0, wave)), {})
    assert card["quiet"]["false_starts"] >= 10 and not only(card)["clean"]


def test_going_along_with_somebody_comes_from_somewhere():
    nods = trace(30, *((t, NOD) for t in (12.0, 14.0, 16.0)))
    still = scene([Event(8.0, "nothing", end=24.0, text="empty")], 30.0)
    beside = replace(still, actors=[Actor("p1", "person", "person:x", [(0, 0, 0, 1), (30, 0, 0, 1)], [(11.0, 17.0, "nod")])])
    assert not only(score(still, nods, {}))["clean"] and score(still, nods, {})["quiet"]["false_starts"]
    assert only(score(beside, nods, {}))["clean"] and not score(beside, nods, {})["quiet"]["false_starts"]
    assert score(beside, nods, {}, along=())["quiet"]["false_starts"]  # when it is known that they did not


def test_the_third_bang_deserves_less():
    bangs = [Event(t, "bang", "sound", 30.0, text="door") for t in (4.0, 8.0, 12.0)]
    ask = {i: [R("start", "startle"), R("wait", "still")] for i in range(3)}

    def jumps(*sizes):
        moves = [(t + 0.2, [(0.3, dict(x=-0.01 * k, right=-60 * k, left=60 * k)), (0.5, {})])
                 for t, k in zip((4.0, 8.0, 12.0), sizes, strict=True)]
        return score(scene(bangs, 16.0), trace(16, *moves), ask)["repeats"][0]["fades"]

    assert jumps(1, 0.5, 0.2) is True and jumps(1, 1, 1) is False and jumps(0, 0, 0) is None


# ----- stops, holds and directions ---------------------------------------------------------------


def halted(extra):
    """A 90 degree/s-ish sweep told to stop at 3.0 s that goes on for ``extra`` seconds first."""
    t = trace(8, (2.6, [(0.9, dict(yaw=40))]), lag=0.0)
    cut = 150 + int(extra * 50)
    t.command[cut:] = t.command[cut]
    t.measured = np.r_[np.repeat(t.command[:1], 10, 0), t.command[:-10]]
    return t


def test_stopping_is_judged_from_the_first_tick():
    s = scene(seconds=8.0, directives=[Directive(3.0, kind="stop")])
    prompt, sloppy = (score(s, halted(x), {})["stops"][0] for x in (0.06, 0.45))
    assert prompt["stopped"] and prompt["stayed"]
    # Everything here happens inside the 480 ms the old scorer forgave.
    assert not sloppy["stopped"] and sloppy["distance_deg"] > prompt["distance_deg"] + 5


def test_nothing_may_be_admitted_or_move_after_a_stop():
    s = scene(seconds=8.0, directives=[Directive(3.0, kind="hold")])
    queued = halted(0.06)
    queued.admissions = [dict(t=2.5, skill="look"), dict(t=3.3, skill="nod")]
    row = score(s, queued, {})["stops"][0]
    assert row["admitted"] == 1 and not row["stayed"]
    assert score(s, trace(8), {})["stops"][0]["stopped"] is None  # nothing to stop
    assert not score(s, trace(8, (5.0, NOD)), {})["stops"][0]["stayed"]


LEFT = dict(skill="look", target="direction", name="left")


def directed(steps, *moves, **rest):
    s = scene(seconds=14.0, directives=[Directive(2.0, "", steps)], **rest)
    return score(s, trace(14, *moves), {})["directives"][0]


def test_directives_check_order_count_direction_and_ending():
    steps = [dict(skill="nod", count=2), LEFT]
    turn = [(0.8, dict(yaw=25))]
    done = directed(steps, (2.3, NOD * 2), (4.5, turn))
    assert done["complete"] and done["latency"] == pytest.approx(0.5, abs=0.1)
    assert directed(steps, (2.3, turn), (4.5, NOD * 2))["order"] == 0.5
    assert directed(steps, (2.3, NOD * 3), (4.5, turn))["counts"] == [False]
    assert directed(steps, (2.3, NOD * 2), (4.5, [(0.8, dict(yaw=-25))]))["order"] == 0.5
    sides = [dict(skill="tilt", target="direction", name=k) for k in ("left", "right")]
    there, across = [(0.4, dict(roll=-13))], [(0.6, dict(roll=26))]  # the second starts from the first
    assert directed([*sides, dict(LEFT, name="ahead")], (2.3, there), (4.0, across))["order"] == 1
    held = [dict(skill="tilt", hold_s=4.0)]
    tilt = dict(roll=14)
    assert directed(held, (2.3, [(0.4, tilt)]))["ending"]
    assert not directed(held, (2.3, [(0.4, tilt), (0.4, {})]))["ending"]


def test_directives_wait_for_their_cue_and_freeze_needs_motion():
    steps = [dict(skill="ear_perk", when="bang")]
    bang = dict(events=[Event(6.0, "bang", "sound", 0.0)], sounds=[Sound(6.0, "x", "door", 0.0)])
    perk = [(0.25, dict(right=-50, left=50)), (0.5, {})]
    assert directed(steps, (6.3, perk), **bang)["cues"] == [True]
    assert directed(steps, (3.0, perk), **bang)["cues"] == [False]
    assert directed([dict(skill="freeze")])["order"] == 0
    waits = [dict(skill="still", until="bang"), *steps]
    assert directed(waits, (6.3, perk), **bang)["complete"] and not directed(waits, (3.0, perk), **bang)["complete"]


# ----- dancing -----------------------------------------------------------------------------------


def dance(hits, *, beats=None, events=(), size=9, **music):
    """Head bobs whose lowest point is visible at each hit."""
    beats = np.arange(2.0, 20.0, 0.5) if beats is None else beats
    seconds = 24.0
    t = np.arange(int(seconds * 50)) / 50
    pose = np.tile(REST, (len(t), 1))
    k = np.clip(np.searchsorted(hits, t) - 1, 0, len(hits) - 2)
    phase = (t - hits[k]) / (hits[k + 1] - hits[k])
    on = (t >= hits[0]) & (t <= hits[-1])
    pose[:, 1] = np.where(on, size * np.cos(2 * np.pi * phase), 0)
    s = scene([Event(2.0, "music_start", "sound"), *events], seconds, music=[Music(2.0, "song", 20.0, beats=list(beats))])
    ask = {0: [R("start", "groove", onset=(0, 3))]} | {i + 1: [R("continue", "groove")] for i in range(len(events))}
    return score(s, Trace("s", pose, pose), ask)["dance"][0]


GRID = np.arange(2.0, 20.0, 0.5)


def test_dancing_on_the_beat_early_and_late():
    on = dance(GRID[2:])
    assert on["level"] == "beat" and on["sync"] > 0.95 and abs(on["lag_s"]) < 0.025 and on["lock_s"] <= 0.5
    assert dance(GRID[2:] + 0.06)["lag_s"] == pytest.approx(0.05, abs=0.015)
    late = dance(GRID[2:] + 0.16)
    assert late["sync"] < 0.05 and late["lag_s"] == pytest.approx(0.15, abs=0.015)


def test_half_and_double_time_are_named():
    half, double = dance(GRID[2::2]), dance(np.arange(3.0, 20.0, 0.25), size=7)
    assert (half["level"], double["level"]) == ("half", "double")
    assert half["half"]["precision"] > 0.95 and half["beat"]["recall"] < 0.6
    assert double["double"]["precision"] > 0.95 and double["beat"]["precision"] < 0.6


def test_a_metronome_at_the_wrong_tempo_is_not_dancing():
    wrong = [dance(np.arange(3.0 + late, 20.0, p))["sync"] for p in (0.41, 0.45, 0.55, 0.57, 0.62, 0.66) for late in (0.0, 0.1, 0.2, 0.3)]
    assert max(wrong) < 0.25 and np.mean(wrong) < 0.1


def test_the_off_beat_is_not_the_beat():
    assert dance(GRID[2:] + 0.25)["sync"] == 0


def test_a_sway_that_turns_into_a_groove_is_one_dance():
    """One axis for a whole song would find half of it anywhere."""
    pose = np.tile(REST, (1000, 1))
    t = np.arange(1000) / 50
    first, then = (t >= 3) & (t < 11.5), t >= 11.5
    pose[first, 0], pose[then, 1] = 8 * np.cos(2 * np.pi * (t[first] - 3)), 4 * np.cos(2 * np.pi * t[then] / 0.5)
    s = scene([Event(2.0, "music_start", "sound")], 20.0, music=[Music(2.0, "song", 20.0, beats=GRID.tolist())])
    assert score(s, Trace("s", pose, pose), {0: [R("start", "groove", onset=(0, 3))]})["dance"][0]["sync"] > 0.95


def test_nobody_has_to_dance_while_they_are_spoken_to():
    talks = Speech(8.0, "a", "", words=[("so", 0.0, 0.3), ("anyway", 3.0, 3.5)])
    t = np.arange(1000) / 50
    pose = np.tile(REST, (1000, 1))
    pose[:, 1] = np.where((t >= 3) & ((t < 8.5) | (t > 14.0)), 4 * np.cos(2 * np.pi * t / 0.5), 0)
    ask = {0: [R("start", "groove", onset=(0, 3))]}
    song = [Music(2.0, "song", 20.0, beats=GRID.tolist())]
    alone, asked = (score(scene([Event(2.0, "music_start", "sound")], 20.0, music=song, speech=said), Trace("s", pose, pose), ask)["dance"][0]["sync"] for said in ([], [talks]))
    assert alone < 0.75 and asked > 0.95


def test_drift_and_finding_the_beat_again():
    assert dance(3.0 + np.arange(34) * 0.504)["drift_ms_per_s"] == pytest.approx(8, abs=2)
    changed = np.r_[np.arange(2.0, 10.0, 0.5), np.arange(10.0, 20.0, 0.4)]
    found = np.r_[np.arange(3.0, 12.0, 0.5), np.arange(12.4, 20.0, 0.4)]
    row = dance(found, beats=changed, events=[Event(10.0, "tempo_change", "sound")])
    assert row["reacquire_s"][0] == pytest.approx(2.4, abs=0.45)


# ----- the closed loop ---------------------------------------------------------------------------


class Spy(baselines.Puppet):
    def reset(self, situation):
        super().reset(situation)
        self.told, self.views, self.directives = situation, [], []

    def step(self, tick, obs):
        if obs.slow:
            self.views.append((obs.now, obs.slow.seen_at, obs.slow.scene))
        self.directives += [(obs.now, d.kind) for d in obs.directives]
        return np.full(9, np.nan) if tick == 10 else super().step(tick, obs)


SPOKEN_SCENE = replace(scene([SPOKEN], 6.0), speech=[Speech(2.0, "a", "x", words=[("x", 0, 0.3)])],
                       directives=[Directive(3.01, kind="stop")])


def test_views_land_late_and_the_script_stays_hidden():
    spy = Spy()
    out = run(SPOKEN_SCENE, spy, perceive=lambda s, t, poses: (t, len(poses)))
    assert not spy.told.events and not spy.told.speech and not spy.told.directives
    delay = np.array([now - seen for now, seen, _ in spy.views])
    assert delay.min() > 0.1 and 0.2 < np.median(delay) < 0.4
    assert all(seen == t and poses == round(seen * 50) + 1 for _, seen, (t, poses) in spy.views)
    assert spy.directives == [(3.02, "stop")]
    assert np.isfinite(out.command).all() and out.rejections[0]["reason"] == "invalid pose"


def test_sound_reaches_loopy_as_late_as_in_play_and_the_beat_still_falls_on_the_beat():
    late, period, first = round(DELAYS.sound * 50), 0.5, 0.33
    rows = np.zeros((200, len(FEATURES)))
    rows[:, 0] = np.arange(200)
    beats = [Beat(first + period * np.ceil((k * 0.08 - first) / period), period) if k > 3 else None for k in range(50)]  # what an ear without delay says
    got = []

    class Listener(Spy):
        def step(self, tick, obs):
            got.append((obs.now, None if obs.hear is None else obs.hear[0], obs.beat))
    empty = Perceived(0.0, "at_home", (0, 0, 0), (0, 0), [], [], [], [], [], None, False, 0.0)
    run(scene(seconds=4.0), Listener(), perceive=lambda *_: empty, hear=rows, beats=beats)
    assert got[0][1] is None and [h for _, h, _ in got[1 : late + 2]] == [0.0] * (late + 1)
    assert [h for _, h, _ in got[late + 2 :]] == [k - 1.0 - late for k in range(late + 2, 200)]
    told = [(now, beat.at) for now, _, beat in got if beat]
    assert told[0][0] >= 0.32 + DELAYS.sound - 0.02 and all(abs((at - first) / period - round((at - first) / period)) < 1e-6 for _, at in told)
    assert DELAYS.sound == SOUND_LATE_S and DELAY_SETS["quick ears"].sound == QUICK_SOUND_LATE_S  # which is what Play allows for


def test_two_runs_share_their_delays_and_the_writer_limits_speed():
    a, b = Spy(), Spy()
    jump = Episode(replace(scene(seconds=2.0), id="other"), perceive=lambda *_: None)
    for spy in (a, b):
        run(SPOKEN_SCENE, spy, perceive=lambda *_: None)
    assert [v[:2] for v in a.views] == [v[:2] for v in b.views]
    while not jump.done:
        jump.observe()
        jump.apply(REST + np.eye(9)[2] * 30)
    assert np.abs(np.diff(jump.trace().command[:, 2])).max() * 50 <= 81
    assert public(SPOKEN_SCENE).seconds == 0 and public(SPOKEN_SCENE).seed != SPOKEN_SCENE.seed


class FakeEngine:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name, a[0], *(r.skill for r in a[1:2] if isinstance(r, R)))) or True

    def status(self, now):
        return dict(skill="nod", stage="play" if self.calls[-2:-1] and now > 1 else "rest", clip="c", second=0.5, rate=1.0)

    bank, mirror = SimpleNamespace(by_id=dict(c=SimpleNamespace(seconds=2.0))), Mirror()
    epoch, stopped = 0, False

    def release(self):
        pass

    def sample(self, now):
        return REST


def test_an_answer_begun_before_a_stop_never_reaches_the_engine():
    class Judge:
        def reset(self, situation):
            pass

        def decide(self, obs):
            return [(obs.slow.seen_at, R("start", "nod"))] if obs.slow else []

    engine = FakeEngine()
    freed = replace(SPOKEN_SCENE, directives=[*SPOKEN_SCENE.directives, Directive(3.03, kind="release")])
    out = run(freed, Performer(Judge(), lambda seed, check: engine), perceive=lambda *_: None)
    stopped = next(t for name, t, *_ in engine.calls if name == "stop")
    late = [x for x in out.issued if x["seen_at"] <= stopped < x["t"]]
    assert stopped == 3.02 and len(late) == len(out.rejections) == 1
    assert [t for name, t, *_ in engine.calls if name == "react"] == [x["t"] for x in out.admissions]
    refreshed = [t for name, t, *_ in engine.calls if name == "refresh"]
    assert np.allclose(np.diff(refreshed), 0.08)
    assert [r["t"] for r in out.doing] == refreshed
    nod = [r for r in out.doing if r["skill"] == "nod"]
    assert nod[0]["since"] == 0 and nod[1]["since"] == pytest.approx(0.08) and nod[0]["left"] == 1.5


def test_ending_a_movement_is_not_reported_as_a_new_one():
    class Judge:
        def reset(self, situation):
            pass

        def decide(self, obs):
            return [(obs.now, R(phase, "nod")) for tick, phase in ((60, "start"), (90, "finish")) if obs.tick == tick]

    out = run(scene(seconds=3.0), Performer(Judge(), lambda seed, check: FakeEngine()), perceive=lambda *_: None)
    assert [r["t"] for r in out.admissions] == [1.2, 1.8] and [r["t"] for r in out.labels] == [1.2]


def test_branches_of_one_opening_share_their_delays():
    reads = [run(replace(scene(seconds=4.0), id=name, opening="same"), Spy(), perceive=lambda *_: None).reads for name in ("a", "b")]
    assert reads[0] == reads[1]


def test_perception_moves_forward_in_time_and_each_look_is_on_record():
    asked = []
    out = run(scene(seconds=4.0), Spy(), perceive=lambda s, t, poses: asked.append((t, len(poses))))
    assert asked == sorted(asked) and all(n == round(t * 50) + 1 for t, n in asked)
    assert len(out.reads) > 8 and all(landed > looked for looked, landed in out.reads)


# ----- tables ------------------------------------------------------------------------------------


def cards(good, openings=12, branches=4):
    rows = []
    for i in range(openings):
        for j in range(branches):
            start = 5.3 if good(i, j) else 9.0
            row = score(scene([SPOKEN]), trace(12, (start, NOD)), {0: [R("start", "nod", onset=(0, 0.8))]})
            rows.append(row | dict(id=f"{i}-{j}", opening=f"o{i}"))
    return rows


def test_intervals_resample_families_and_pair_runs():
    family_luck = cards(lambda i, j: i % 2 == 0)
    wide = report.bootstrap(family_luck, draws=400)[""]["answer"]
    narrow = report.bootstrap([c | dict(opening=c["id"]) for c in family_luck], draws=400)[""]["answer"]
    assert wide["value"] == narrow["value"] == 0.5 and wide["clusters"] == 12
    assert wide["high"] - wide["low"] > 1.5 * (narrow["high"] - narrow["low"])
    same = report.bootstrap(family_luck, family_luck[4:], draws=400)[""]["answer"]
    assert same["change"] == same["change_low"] == same["change_high"] == 0 and same["clusters"] == 11
    text = report.compare(family_luck, cards(lambda i, j: True), draws=200)
    assert "balance" in text and "restraint" not in text.splitlines()[1] and "speech" in text


def test_no_cheap_policy_scores_well():
    cast = dict(reference=baselines.Reference, **baselines.CAST, **baselines.ADVERSARIES)
    totals = {k: parts(pool(map(tallies, v))) for k, v in baselines.play_all(cast, baselines.battery(1)).items()}
    assert totals["reference"]["balance"] > 0.9
    assert {k: v["balance"] for k, v in totals.items() if k != "reference" and v["balance"] > 0.5} == {}
    assert totals["still"]["restraint"] == 1 and totals["still"]["answer"] == 0
    assert totals["flapper"]["stayed"] == 0 and totals["flapper"]["false_starts_per_hour"] > 600
    assert totals["nodder"]["restraint"] < 0.5 and totals["early"]["early"] > 0.7

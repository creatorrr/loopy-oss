"""One dance for a song: it grows, survives an interruption, changes its moves with the phrases and says nothing it does not know."""

import math

import numpy as np
import pytest

from loopy.motion.dance import (
    BANG,
    BANG_ROUND,
    BODY,
    DANCES,
    FORGET_S,
    LEFT,
    PITCH,
    RIGHT,
    ROLL,
    ROLL_ROUND,
    SHIMMY,
    SLEW,
    STEP,
    SWING_EARLY_S,
    TWIST,
    YAW,
    Beat,
    Dancer,
    Phrase,
    Z,
    _which,
)
from loopy.motion.expression import FIELDS
from tests.test_mirror import Person, company
from tests.test_motion_stream import DT, Robot, reaction, steady

HALF = .5  # seconds from beat to beat in most songs here


def hear(dancer, begin, end, skill="groove", **about):
    """Refresh like the engine does, and return the offsets for the moments that were next."""
    out = []
    for now in np.arange(begin, end, .08):
        at = HALF * math.ceil(now / HALF)
        dancer.listen(now, Beat(at, HALF, **about), skill)
        if skill:
            out.append(dancer.rows(now + DT * np.arange(4)))
    return np.concatenate(out) if out else None


def test_a_dance_grows_and_goes_on_after_an_interruption_where_the_song_is():
    dancer, plain = Dancer(), Dancer()
    begins = hear(dancer, 0., 3.)
    hear(plain, 0., 3.)
    hear(dancer, 3., 5., skill="")  # it looks at somebody
    hear(plain, 3., 5.)
    assert dancer.count == plain.count and dancer.first == plain.first
    later = hear(dancer, 5., 7.)
    assert np.ptp(later[:, PITCH]) > 1.05 * np.ptp(begins[25:75, PITCH]) > 10  # large from the first bar on, and then larger
    np.testing.assert_allclose(later[-50:], hear(plain, 5., 7.)[-50:], rtol=.1, atol=.1)


def test_a_song_that_has_been_over_for_long_is_forgotten():
    dancer = Dancer()
    hear(dancer, 0., 6.)
    dancer.listen(6. + FORGET_S - 1, None, "")
    assert dancer.danced
    dancer.listen(6. + FORGET_S + 1, None, "")
    assert not dancer.danced and dancer.pulse is None


def moves(dancer, begin, seconds, period=HALF, skill="groove"):
    """What each phrase was, in turn."""
    out = []
    for now in np.arange(begin, begin + seconds, .08):
        dancer.listen(now, Beat(period * math.ceil(now / period), period), skill)
        phrase = dancer._phrase(dancer._at(now)).which
        if not out or out[-1][1] != phrase:
            out.append((now, phrase))
    return out


def alone(move, **how):
    """Three bars of one move, as if there were no other."""
    dancer = Dancer()
    hear(dancer, 0., 4.)
    dancer.plan = [Phrase(_which(move), **how)]
    return dancer.rows(4. + DT * np.arange(170))


def test_each_move_is_a_movement_of_its_own():
    def sides(x):
        return (np.diff(np.sign(x[:, ROLL])) != 0).sum()

    step, twist, shimmy, pound, around, wide = map(alone, (STEP, TWIST, SHIMMY, BANG, ROLL_ROUND, BANG_ROUND))
    assert np.ptp(step[:, ROLL]) > 1.4 * np.ptp(shimmy[:, ROLL]) and sides(shimmy) > sides(step) >= 2  # slow and wide, and quick and narrow
    assert np.ptp(twist[:, BODY]) > 1.2 * np.ptp(shimmy[:, BODY]) and np.ptp(pound[:, PITCH]) > 1.3 * np.ptp(step[:, PITCH]) > 14
    turns = np.unwrap(np.arctan2(*(around[:, k] - around[:, k].mean() for k in (PITCH, ROLL))))
    assert abs(turns[-1] - turns[0]) > 5  # the head draws circles
    assert sides(wide) < sides(step) and np.ptp(wide[:, PITCH]) > 14  # from side to side at half the pace, and down on every beat all the same
    ears = [np.corrcoef(x[:, LEFT], -x[:, RIGHT])[0, 1] for x in (step, pound, alone(STEP, swaps=True))]
    assert ears[0] < -.9 and ears[1] > .9 and ears[2] > .9  # in turn, and together
    other = alone(STEP, turned=True)
    assert np.corrcoef(other[:, ROLL], step[:, ROLL])[0, 1] < -.99 and np.allclose(other[:, PITCH], step[:, PITCH])


@pytest.mark.parametrize("skill", ["groove", "headbang"])
@pytest.mark.parametrize("bpm", [96, 116, 145])
def test_no_move_comes_back_within_a_minute_and_the_next_song_has_others(skill, bpm):
    dancer = Dancer()
    first = moves(dancer, 0., 120., 60 / bpm, skill)
    for i, (at, which) in enumerate(first):
        assert not any(other == which and since > at - 50 for since, other in first[:i])
    assert first[0][1] == _which(DANCES[skill].phrases[0][0])
    dancer.forget()
    again = moves(dancer, 124., 40., 60 / bpm, skill)
    assert {which for _, which in again[:3]}.isdisjoint(which for at, which in first if at > 90)
    assert [which for _, which in again] != [which for _, which in first[:len(again)]]


def test_a_verse_begins_with_something_wild_lets_go_and_builds_up():
    wild = {_which(move): w for move, w in DANCES["groove"].phrases}
    verses = np.array([[wild[w] for _, w in moves(Dancer(seed), 0., 63.)][:8] for seed in range(12)])
    big, second, calm, last = verses.reshape(-1, 4).mean(0)
    assert big > 2.3 and last > 2.2 and calm < 1.7 < second < 2.6


@pytest.mark.parametrize("period", [.5, .41])
def test_every_accent_falls_where_the_beat_is_whatever_the_move(period):
    """No move, turn or break may touch when she dips."""
    for move in (*(m for m, _ in DANCES["groove"].phrases), *(m for m, _ in DANCES["headbang"].phrases)):
        dancer = Dancer()
        for now in np.arange(0., 6., .08):
            dancer.listen(now, Beat(period * math.ceil(now / period), period), "groove")
        for how in (dict(), dict(turned=True), dict(swaps=True), dict(ends="pose"), dict(ends="ears")):
            dancer.plan = [Phrase(_which(move), **how), Phrase(_which(move), **how | ({"turned": how.get("ends") == "pose" or move.wide} if "ends" in how else {}))] * 5
            t = 6. + .005 * np.arange(1600)
            low = dancer.rows(t)[:, Z]
            dips = t[1:-1][(low[1:-1] < low[:-2]) & (low[1:-1] <= low[2:]) & (low[1:-1] < low.mean())]
            off = (dips + SWING_EARLY_S * -1 + period / 2) % period - period / 2
            assert len(dips) > 4 and abs(off).max() < .012, (move, how)


def test_a_song_counted_at_half_its_pace_for_a_while_goes_on_with_the_same_phrase():
    """The ears cannot decide between 145 beats a minute and 72, and at each change of mind she jumped to another move and back."""
    dancer, seen = Dancer(), []
    for now in np.arange(0., 60., .08):
        period = .82 if int(now / 3) % 2 and now > 5 else .41
        dancer.listen(now, Beat(period * math.ceil(now / period), period), "groove")
        n = dancer._at(now)
        if not seen or seen[-1] != n:
            seen.append(n)
    assert seen == sorted(seen) and len(seen) >= 7


def test_a_break_is_a_pose_held_on_the_accent_or_a_solo_of_the_ears():
    dancer = Dancer()
    hear(dancer, 0., 4.)
    out = {}
    for ends in ("", "pose", "ears"):
        dancer.plan = [Phrase(_which(STEP), ends=ends), Phrase(_which(TWIST), turned=ends == "pose")]
        out[ends] = dancer.rows(4. + DT * np.arange(400))
    still, solo, usual = (abs(np.diff(out[ends][158:174], axis=0)) / DT for ends in ("pose", "ears", ""))  # the last beat of the phrase, which ends at 8 s
    assert usual[:, PITCH].max() > 30 and still[:, [ROLL, PITCH, YAW]].max() < 8 and still[:, [LEFT, RIGHT]].max() < 8
    assert solo[:, [ROLL, PITCH, YAW]].max() < 8 and solo[:, LEFT].max() > 150
    assert abs(np.diff(out["pose"], axis=0)).max() < 1.25 * abs(np.diff(out[""], axis=0)).max()  # and it neither stops nor goes on with a jerk


@pytest.mark.parametrize("skill", ["groove", "headbang", "sway"])
def test_no_change_of_moves_is_a_jerk(skill):
    for bpm in (62, 93, 116, 145, 174):
        for seed in range(4):
            period, dancer = 60 / bpm, Dancer(seed)
            for now in np.arange(0., 40., .08):
                dancer.listen(now, Beat(period * math.ceil(now / period), period), skill)
            share = abs(np.diff(dancer.rows(40. + DT * np.arange(1500)), axis=0)) / [SLEW[f] * DT for f in FIELDS]
            assert np.delete(share, BODY, 1).max() < 1.45, (bpm, seed)


@pytest.mark.parametrize("seed", range(4))
def test_the_wildest_move_comes_with_the_drop(seed):
    dancer = Dancer(seed)
    for now in np.arange(0., 12., .08):
        dancer.listen(now, Beat(HALF * math.ceil(now / HALF), HALF, drop=10. if now >= 10. else -math.inf), "groove")
    assert dancer._phrase(dancer._at(11.5)).which == _which(BANG)


def test_she_knows_of_a_break_shortly_before_it_comes():
    dancer = Dancer()
    hear(dancer, 0., 6.)
    dancer.plan = [Phrase(_which(STEP), ends="pose")]  # the phrase ends at 8 s, and its break begins a second before that
    assert dancer.trick(6., .5) is None and dancer.trick(6.4, .7) == (0, 0) and dancer.trick(7.1, .7) is None
    dancer.plan = [Phrase(_which(STEP))]
    assert dancer.trick(6.4, .7) is None


@pytest.mark.parametrize("skill", ["groove", "headbang"])
def test_no_move_is_more_than_half_of_a_minute_and_each_has_a_name(skill):
    dancer, names = Dancer(), []
    assert dancer.figure(0., skill)[1] == dict(groove="big side steps", headbang="headbanging")[skill]
    for now in np.arange(0., 60., .08):
        dancer.listen(now, Beat(HALF * math.ceil(now / HALF), HALF), skill)
        names.append(dancer.figure(now, skill))
    share = {name: names.count(name) / len(names) for name in names}
    assert max(share.values()) <= .5 and len(share) >= 5 and all(words and kind in DANCES for kind, words in share)


@pytest.mark.parametrize("skill", sorted(DANCES))
@pytest.mark.parametrize("bpm", [62, 84, 101, 128, 174])
def test_no_move_asks_for_much_more_speed_than_the_body_has(skill, bpm):
    period, dancer = 60 / bpm, Dancer()
    for now in np.arange(0., 12., .08):
        dancer.listen(now, Beat(period * math.ceil(now / period), period), skill)
    rows = dancer.rows(12. + DT * np.arange(600))
    share = abs(np.diff(rows, axis=0)) / [SLEW[f] * DT for f in FIELDS]
    assert np.percentile(share, 90, axis=0).max() < .95 and np.delete(share, BODY, 1).max() < 1.4  # the torso catches up after a change of move
    assert max(np.ptp(rows[:, LEFT]), np.ptp(rows[:, RIGHT])) > 18


def test_it_holds_back_while_the_song_builds_up_and_lets_go_after_the_drop():
    dancer = Dancer()
    hear(dancer, 0., 5.)
    usual = hear(dancer, 5., 7.)
    hear(dancer, 7., 7.5)
    tense = hear(dancer, 7.5, 10., build=.95)[60:]
    assert np.ptp(tense[:, ROLL]) < .5 * np.ptp(usual[:, ROLL]) and tense[:, Z].mean() < usual[:, Z].mean() - .002
    assert (tense[:, LEFT] > 30).all() and (tense[:, RIGHT] < -30).all()  # crouched, with the ears laid out
    after = hear(dancer, 10., 13., drop=10.)
    assert np.ptp(after[40:, PITCH]) > 1.2 * np.ptp(usual[:, PITCH]) and dancer.first == dancer.let_go  # and a phrase begins there


@pytest.mark.parametrize("sure_at", [2., 99.])
def test_without_a_sure_beat_it_only_sways_for_two_bars_at_most_and_then_dances_without_a_stop(sure_at):
    dancer, rows, soft = Dancer(), [], []
    for now in np.arange(0., 8., .08):
        dancer.listen(now, Beat(HALF * math.ceil(now / HALF), HALF, sure=.3 if now < sure_at else .9), "groove")
        rows.append(dancer.rows(np.array([now]))[0])
        soft.append(dancer.soft)
    rows, careful = np.array(rows), sum(soft)
    assert careful * .08 == pytest.approx(min(sure_at, 8 * HALF), abs=HALF + .1) and not any(soft[careful:])
    assert np.ptp(rows[:careful, ROLL]) > 8 and abs(rows[:careful, PITCH]).max() < 5 and dancer.danced > 3
    sides = np.sign(rows[careful - 5:careful + 12, ROLL])
    assert (np.diff(sides) != 0).sum() <= 2  # it does not jump back to the side it came from
    meek = np.ptp(rows[-25:, PITCH])
    assert (meek < 11) == (sure_at > 8)  # as it grows surer so does the dance


@pytest.mark.parametrize("begins", [12., 99.])
def test_to_a_long_soft_beginning_it_sways_for_three_times_as_long(begins):
    """Held notes seem to have a beat too, one in fifty of which is right. It danced to that after two bars."""
    dancer, soft = Dancer(), []
    for now in np.arange(0., 24., .08):
        dancer.listen(now, Beat(math.ceil(now), 1., sure=.02 if now < begins else .9), "groove")
        soft.append(dancer.soft)
    assert sum(soft) * .08 == pytest.approx(12. if begins < 20 else 24., abs=1.2) and soft == sorted(soft, reverse=True)


def test_a_break_or_a_roll_of_the_drums_does_not_throw_it_off_its_beat():
    dancer, plain = Dancer(), Dancer()
    hear(dancer, 0., 6.)
    hear(plain, 0., 9.)
    for now in np.arange(6., 9., .08):  # what is heard now goes at another pace, and nobody is sure of it
        dancer.listen(now, Beat(.37 * math.ceil(now / .37), .37, sure=.1), "groove")
    assert not dancer.soft and dancer.count == plain.count and dancer.pulse.period == plain.pulse.period
    for now in np.arange(9., 14., .08):
        dancer.listen(now, Beat(.37 * math.ceil(now / .37), .37, sure=.1), "groove")
    assert dancer.pulse.period == pytest.approx(.74)  # but it does not hold on to its own for ever


@pytest.mark.parametrize("skill", ["groove", "sway"])
def test_a_waltz_goes_from_bar_to_bar_and_bows_deepest_on_the_first_beat(skill):
    dancer, rows = Dancer(), []
    for now in np.arange(0., 11.6, .08):
        about = dict(bar=1.5 * math.ceil(now / 1.5)) if now > 5 else {}  # after some seconds anybody can tell
        dancer.listen(now, Beat(HALF * math.ceil(now / HALF), HALF, **about), skill)
        rows.append(dancer.rows(now + DT * np.arange(4)))
    rows, t = np.concatenate(rows)[-200:], (11.6 - .08 * 50 + DT * np.arange(200)) / 1.5
    sides, bar = rows[(abs(t - np.round(t)) < .02), ROLL], np.round(t)[abs(t - np.round(t)) < .02]
    assert abs(sides).min() > 9 and (np.sign(sides) == np.sign(sides[0]) * (-1) ** (bar - bar[0])).all()
    low = [rows[abs(t % 1 - part) < .03, Z].mean() for part in (0., 1 / 3, 2 / 3)]
    assert low[0] < min(low[1:]) - .002


def test_a_greeting_bounces_on_the_beat_of_the_song_it_breaks_into():
    dancer = Dancer()
    hear(dancer, 0., 5.)
    t = 5. + DT * np.arange(200)
    z = dancer.bounce(t)[:, Z]
    low = t[1:-1][(z[1:-1] < z[:-2]) & (z[1:-1] <= z[2:])] - SWING_EARLY_S
    assert len(low) >= 6 and abs(low / HALF - np.round(low / HALF)).max() * HALF < .03 and np.ptp(z) > .006
    assert not Dancer().bounce(t).any()  # it has not been dancing


def test_a_dance_does_not_begin_in_the_silence_after_a_song():
    robot, song = Robot(), steady(HALF, until=5.)
    robot.stream.react(0., reaction("groove"))
    robot.run(5.2, beat=song)
    assert not robot.stream.react(robot.now, reaction("sway"))
    robot.run(1.2, beat=song)
    assert robot.stream.react(robot.now, reaction("sway"))  # by now somebody has heard that there is music without a beat


def test_a_dance_asked_for_without_music_keeps_a_beat_of_its_own():
    robot = Robot()
    robot.stream.react(0., reaction("groove"), asked="")
    rows = robot.run(8.)[150:]
    assert np.ptp(rows[:, ROLL]) > 11 and np.ptp(rows[:, YAW]) > 20


@pytest.mark.parametrize("axis, size, cycle", [("pitch", 11, .8), ("roll", 12, 1.3)])
def test_without_music_it_dances_on_the_beat_of_somebody_who_does(axis, size, cycle):
    def path(t):
        return {axis: size * math.cos(2 * math.pi * t / cycle)}  # a nod is down at every whole cycle, and a sway has two ends

    robot = Robot()
    robot.stream.react(0., reaction("look", about="p1"))
    company(6., Person(path), robot=robot)
    robot.stream.react(robot.now, reaction("groove", about="p1"))
    company(8., Person(path), robot=robot)
    pulse, half = robot.stream.dancer.pulse, cycle if axis == "pitch" else cycle / 2
    assert not robot.stream.dancer.soft and min(pulse.period % half, half - pulse.period % half) < .05
    off = (pulse.at / half + .5) % 1 - .5
    assert abs(off) * half < .12

"""People on office chairs in the gym, and whether Loopy rides along with them there."""

import numpy as np
import pytest
from body_gym.v70.contract import HZ
from body_gym.v70.episodes import assets, play
from body_gym.v70.perceived import Perception
from body_gym.v70.riding import along, ordinary, places, rides
from body_gym.v70.situation import CATALOG, CHAIRS, chair_visit, generate
from body_gym.v70.stage import Stage, Tracker
from body_gym.v70.watch import RulesController


@pytest.fixture(scope="module")
def catalog():
    if not CATALOG.is_file():
        pytest.skip("requires the optional scene catalog in LOOPY_V70_CATALOG")
    return assets()[0]


def test_a_chair_keeps_its_height_and_its_place_in_the_room(catalog):
    for kind, seed in ((kind, seed) for kind in CHAIRS for seed in (20300, 20302, 20342)):
        s = chair_visit("dev", seed, catalog, kind)
        path = np.asarray(s.actors[0].path)
        t, bearing, elevation, distance = path.T
        assert (np.diff(t) >= 0).all() and t[-1] > s.seconds
        height = distance * np.sin(np.radians(elevation))
        assert np.ptp(height) < .001  # nobody gets up
        side, ahead = distance * np.sin(np.radians(bearing)), distance * np.cos(np.radians(bearing))
        speed = np.hypot(np.diff(side), np.diff(ahead)) / np.maximum(np.diff(t), .04)
        assert speed.max() < 1.6 and ahead.min() > .4  # and nobody jumps
        assert {x.id for x in s.actors if x.asset} >= ({"p1", "p2"} if kind == "two people" else {"p1"})
        assert s == chair_visit("dev", seed, catalog, kind)


def test_whoever_walks_bobs_and_whoever_rolls_does_not(catalog):
    s = chair_visit("dev", 20300, catalog, "to and fro")
    who, stage = s.actors[0], Stage(s)
    t = np.arange(5., 12., .02)

    def bob():
        rows = [stage.where(who, x) for x in t]
        return np.std([point[2] - distance * np.sin(np.radians(elevation)) for point, _, elevation, distance in rows])
    rolled, who.actions = bob(), [a for a in who.actions if a[2] != "chair"]
    assert rolled < 1e-9 and bob() > .004


def test_a_spin_hides_the_face_and_brings_it_back_on_the_other_side(catalog):
    s = chair_visit("dev", 20301, catalog, "spins")
    begin, end, _ = next(a for a in s.actors[0].actions if a[2].startswith("spin"))
    tracker, seen = Tracker(Stage(s)), []
    while tracker.k / 15 < end + .5:
        seen += [r for r in tracker.step(np.zeros((1, 9))) if r.id == "P1" and r.kind == "person"]
    rows = {r.seen_at: r for r in seen if begin - .5 < r.seen_at < end + .5}
    yaw = {t: r.yaw for t, r in rows.items() if r.yaw is not None}
    times = sorted(yaw)
    lost, back = max(zip(times, times[1:], strict=False), key=lambda x: x[1] - x[0])
    assert back - lost > .5 and min(abs(yaw[lost]), abs(yaw[back])) > 25 and yaw[lost] * yaw[back] < 0
    broad = [r.broad for t, r in rows.items() if r.broad is not None]
    assert max(broad) == pytest.approx(1, abs=.15) and min(broad) < .4


def test_pictures_of_somebody_who_spins_can_be_drawn(catalog):
    s = chair_visit("dev", 20301, catalog, "spins")
    begin, end, _ = next(a for a in s.actors[0].actions if a[2].startswith("spin"))
    stage, still = Stage(s, size=(160, 90)), np.zeros((2, 9))
    front, back = (stage.picture(t, still).astype(int) for t in (begin - .2, (begin + end) / 2))
    assert abs(front - back).mean() > 2


def test_the_eyes_tell_how_broad_the_shoulders_are(catalog):
    s = chair_visit("dev", 20301, catalog, "spins")
    looks = [x for sight in Perception(s).at(3., np.zeros((1, 9))).sights for x in sight.looks]
    assert looks and all(np.isnan(x.broad) or .8 < x.broad < 1.2 for x in looks)


def test_loopy_swings_along_and_is_told_so(catalog):
    s = chair_visit("dev", 20304, catalog, "swings")
    trace = play(s, RulesController())[2]
    row = rides(s, trace)
    assert row["told"]["glide"] == 1 and row["told"]["fro"] >= 1
    assert row["labels"]["rolling along with you"] == 1 and row["labels"]["rolling to and fro together"] >= 1
    there, late = places(s)[:, 0], slice(round(9 * HZ), round(17 * HZ))
    moving = np.zeros(len(trace.measured), bool)
    moving[late] = True
    delay, share = along(there[: len(moving)], trace.measured[:, 2], moving)
    assert delay < .4 and share > .6  # it was a second behind them, or opposite
    assert "someone leaving" not in row["labels"]


def test_a_spin_makes_it_dizzy(catalog):
    s = chair_visit("dev", 20301, catalog, "spins")
    row = rides(s, play(s, RulesController())[2])
    assert row["spins"] == len(row["found"]) == row["told"]["spin"] == 4
    assert row["dizzy"] >= 3  # the last one begins while it is still dizzy from the one before
    assert np.median(row["round"]) > 10


@pytest.mark.parametrize("seed", [20004, 20012, 20057])
def test_people_who_walk_away_do_not_ride(catalog, seed):
    """They sit in front of Loopy and go off to the side, as smoothly as anybody can walk."""
    rows = [ordinary(s, play(s, RulesController())[2]) for s in generate("dev", seed, catalog)[:2]]
    assert any(row["walks"] for row in rows)
    assert not any(row["told"] or row["labels"] for row in rows)

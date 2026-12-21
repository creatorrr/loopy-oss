"""The refined head-shell model: the writer's servo model (reachy_servo), its table and the flag.

No robot. The mesh checks use coal from the app's .venv (research/measurements/head_reach.py).
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

import loopy.motion.reach as reachy_reach
from loopy.motion.expression import CLAMP, Offsets
from loopy.motion.motion import Motion
from loopy.motion.reach import CLEARANCE_MM, PITCH_DOWN_MAX, TableMismatch
from loopy.motion.servo import Box, ServoModel, ServoParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "measurements"))
import head_reach  # noqa: E402
import reach_refined  # noqa: E402

DT = .02
P = ServoParams()


def pose(yaw=0.0, pitch=0.0, roll=0.0, body=0.0, x=0.0, y=0.0, z=0.0) -> dict:
    return {"yaw": yaw, "pitch": pitch, "roll": roll, "body": body, "x": x, "y": y, "z": z}


def drive(model: ServoModel, path, t0=0.0) -> tuple[float, Box]:
    """Commit (t, pose) pairs; returns the last time and box."""
    box = None
    for t, v in path:
        box = model.commit(v, t0 + t)
    return t0 + path[-1][0], box


def ramp(key: str, start: float, end: float, speed: float, t0: float = 0.0, **fixed) -> list:
    n = max(1, int(math.ceil(abs(end - start) / speed / DT)))
    return [(t0 + i * DT, pose(**{**fixed, key: start + (end - start) * i / n})) for i in range(1, n + 1)]


@pytest.fixture(autouse=True)
def _worst_after():
    yield
    reachy_reach.use_model("worst")


# ----- the servo model -----------------------------------------------------------------------------


def test_with_no_history_the_head_may_be_anywhere_in_its_deadband():
    model = ServoModel(P)
    assert model.fresh
    model.reset(pose(yaw=10), 0.0)
    assert model.box(pose(yaw=10), 0.02).yaw == pytest.approx((10 - P.band, 10 + P.band))


def test_after_a_slow_move_out_the_head_is_at_most_its_overshoot_past_the_command():
    model = ServoModel(P)
    model.reset(pose(), 0.0)
    t, box = drive(model, ramp("yaw", 0, 20, 20.0))  # 20 deg/s, as face pursuit
    ahead = P.overshoot(20.0)
    assert ahead < P.band
    assert box.yaw[1] == pytest.approx(20 + ahead, abs=.05)
    assert box.yaw[1] < 20 + P.band  # the worst case's +-7 would put it at 27
    # Held there: nothing moves it, so the box stays (and the delay hull empties to the hold).
    t, box = drive(model, [(i * DT, pose(yaw=20)) for i in range(1, 30)], t)
    assert box.yaw == pytest.approx((20 - P.band, 20 + ahead), abs=.05)


def test_centring_leaves_the_head_out_toward_where_it_came_from():
    """The risky case: after a wide yaw the head may still sit out while the command is centred."""
    model = ServoModel(P)
    model.reset(pose(), 0.0)
    t, _ = drive(model, ramp("yaw", 0, 25, 20.0))
    t, box = drive(model, ramp("yaw", 25, 0, 20.0), t)
    t, box = drive(model, [(i * DT, pose()) for i in range(1, 30)], t)
    assert box.yaw[1] == pytest.approx(P.band)  # still up to the whole deadband out on the + side
    assert box.yaw[0] == pytest.approx(-P.overshoot(20.0), abs=.05)


def test_the_head_never_goes_past_the_widest_command_by_more_than_its_overshoot():
    rng = np.random.default_rng(3)
    model = ServoModel(P)
    model.reset(pose(), 0.0)
    u, t, widest, recent = 0.0, 0.0, 0.0, []
    for _ in range(3000):
        u = float(np.clip(u + rng.normal(0, 0.6), -40, 40))
        t += DT
        box = model.commit(pose(yaw=u), t)
        widest = max(widest, u)
        recent = [*recent[-int(P.window_s / DT):], u]
        assert box.yaw[1] <= max(recent) + P.band + 1e-9  # the box holds the delay window's commands
        # Past the widest command only by an overshoot (the start, with no history, may sit a band out).
        assert box.yaw[1] <= max(widest + P.overshoot_max + P.tail, P.band) + 1e-9


def test_motion_on_other_axes_reseats_the_yaw_toward_its_deadband():
    model = ServoModel(P)
    model.reset(pose(), 0.0)
    t, before = drive(model, ramp("yaw", 0, 20, 20.0))
    t, _ = drive(model, [(i * DT, pose(yaw=20)) for i in range(1, 20)], t)
    t, after = drive(model, ramp("pitch", 0, 12, 30.0, yaw=20), t)
    assert after.yaw[1] > before.yaw[1]
    assert after.yaw[1] <= 20 + P.band + 1e-9


def test_the_box_keeps_recent_commands_for_the_delay_window():
    model = ServoModel(P)
    model.reset(pose(), 0.0)
    t, _ = drive(model, [(i * DT, pose()) for i in range(1, 20)])
    t, box = drive(model, ramp("pitch", 0, 10, 70.0), t)  # a fast pitch move: another axis may lag a little
    assert box.pitch == (pytest.approx(10 - 70 * P.window_s, abs=1.5), pytest.approx(10.0))
    t, box = drive(model, [(i * DT, pose(pitch=10)) for i in range(1, 20)], t)
    assert box.pitch == pytest.approx((10.0, 10.0))


def test_box_reads_without_committing():
    model = ServoModel(P)
    model.reset(pose(), 0.0)
    snapshot = (model.lo, model.hi, len(model._history))
    model.box(pose(yaw=30, pitch=10), 0.02)
    assert (model.lo, model.hi, len(model._history)) == snapshot
    model.commit(pose(yaw=1), 0.02)
    assert (model.lo, model.hi) != snapshot[:2]


def test_the_static_box_is_a_head_come_out_from_the_body():
    model = ServoModel(P)
    box = model.static_box(pose(yaw=20, body=5), 30.0)
    assert box.yaw == pytest.approx((15 - P.band, 15 + P.overshoot(30.0)))
    box = model.static_box(pose(yaw=-20), 30.0)
    assert box.yaw == pytest.approx((-20 - P.overshoot(30.0), -20 + P.band))


# ----- the flag and the tables -------------------------------------------------------------------


def test_worst_is_the_default_and_unchanged():
    assert reachy_reach.active_model() == "worst"
    assert reachy_reach.reach_yaw(0) == pytest.approx(19.23, abs=.01)
    assert reachy_reach.pitch_reach() == reachy_reach.PITCH_REACH == pytest.approx(16.31, abs=.01)
    assert Motion().reach.servo is None
    with pytest.raises(ValueError):
        reachy_reach.use_model("optimistic")


def test_the_refined_table_has_its_own_checksum(tmp_path):
    table = reachy_reach.refined()
    assert table.sha256 == reachy_reach.verify_refined()
    assert table.sha256 != reachy_reach.TABLE.sha256
    readme = tmp_path / "README.md"
    readme.write_text(reachy_reach.TABLE_README.read_text().replace(table.sha256, "0" * 64))
    with pytest.raises(TableMismatch):
        reachy_reach.verify_refined(reachy_reach.REFINED_PATH, readme)
    with pytest.raises(TableMismatch):
        reachy_reach.RefinedTable(reachy_reach.REFINED_PATH, readme)
    reachy_reach.verify_table(reachy_reach.TABLE_PATH, readme)  # the worst-case line is untouched
    readme.write_text("- SHA-256: `" + reachy_reach.TABLE.sha256 + "`\n")
    with pytest.raises(TableMismatch):
        reachy_reach.verify_refined(reachy_reach.REFINED_PATH, readme)


def test_the_refined_table_carries_its_fitted_servo_model():
    import json

    table = reachy_reach.refined()
    fit = json.loads(reach_refined.FIT_JSON.read_text())["final"]
    assert table.meta["servo"] == {**fit["params"], "tail": fit["tail"]}
    assert table.params == ServoParams(**table.meta["servo"])


def test_refined_reach_is_wider_at_the_edges_and_still_clear_of_every_contact():
    reachy_reach.use_model("refined")
    for p in (0, 5, 10):
        assert reachy_reach.reach_yaw(p) > head_reach_worst_reach(p) + 1.0
    # Every commanded contact (the 2026-09-27 sweep extremes and stage B's stall) stays out of reach
    # by a margin, and so do the audition hits' low turned corners.
    for yaw, pitch in ((45.5, 10), (-45.5, 10), (34.5, 15), (-34.5, 15), (25.5, 20), (50, 19.8)):
        assert not reachy_reach.reachable(yaw, pitch)
        assert reachy_reach.reach_yaw(min(pitch, reachy_reach.pitch_reach())) < abs(yaw) - 5


def head_reach_worst_reach(p: float) -> float:
    current = reachy_reach.active_model()
    reachy_reach.use_model("worst")
    try:
        return reachy_reach.reach_yaw(p)
    finally:
        reachy_reach.use_model(current)


def test_both_models_limit_looking_up_where_the_head_sits_higher():
    """Looking up the head sits higher than commanded. The refined model bounds it by the most-up pitch
    measured, the worst case (since 2026-09-28) by a rise of 14 deg: each limits looking up, and
    reachable and reach_clamp respect its limit."""
    worst_up = reachy_reach.pitch_up_reach()
    assert -15 < worst_up < -13 and head_reach_worst_reach(-25) == 0
    reachy_reach.use_model("refined")
    up = reachy_reach.pitch_up_reach()
    assert -30 < up < -10 and up != worst_up
    assert reachy_reach.reach_yaw(-25) == 0
    assert not reachy_reach.reachable(0, -30) and reachy_reach.reachable(0, up + 0.5)
    assert reachy_reach.reach_clamp(0, -30)[1] == pytest.approx(up)
    assert reachy_reach.pose_clear(0, up, 0) and not reachy_reach.pose_clear(0, up - 1, 0)
    # At the limit the reach closes within a degree: a gaze out to the side gives up a little pitch
    # rather than all of its yaw (reachy_reach.ease_up_limit).
    yaw, pitch = reachy_reach.reach_clamp(15, -30)
    assert yaw == 15 and up < pitch < up + reachy_reach.UP_EASE_DEG
    assert reachy_reach.reachable(yaw, pitch)


def test_motion_takes_the_refined_check_from_the_flag():
    assert Motion(reach_model="refined").reach.servo is not None
    reachy_reach.use_model("refined")
    assert Motion().reach.servo is not None
    reachy_reach.use_model("worst")
    assert Motion().reach.servo is None


def test_loopy_app_flag_defaults_to_worst():
    import loopy.runtime.app as loopy_app

    args = loopy_app.parser().parse_args([])
    assert args.reach_model == "worst"
    assert loopy_app.parser().parse_args(["--reach-model", "refined"]).reach_model == "refined"
    with pytest.raises(SystemExit):
        loopy_app.parser().parse_args(["--reach-model", "nominal"])


def test_loopy_app_preview_reports_the_reach_model(capsys):
    import json

    import loopy.runtime.app as loopy_app

    assert loopy_app.main(["--reach-model", "refined"]) == 0
    assert json.loads(capsys.readouterr().out)["reach_model"] == "refined"


# ----- the refined writer ------------------------------------------------------------------------


def settled(model="refined") -> Motion:
    motion = Motion(sway=False, track=False, expressiveness=0.0, reach_model=model)
    for i in range(50):
        motion.step(10 + i * DT, DT)
    return motion


def hold(motion: Motion, ticks: int, **offsets) -> list:
    motion.expression.hold_offsets(Offsets(**offsets), motion.now)
    out = []
    for _ in range(ticks):
        motion.step(motion.now + DT, DT)
        out.append((motion.pose, motion.reach.last_box))
    return out


def table_gap(box) -> float:
    return reachy_reach.refined().box_gap(box)


def test_every_command_the_refined_writer_sends_reads_clear():
    rng = np.random.default_rng(11)
    motion = settled()
    for _ in range(24):
        goal = {k: float(rng.choice([-1, 1]) * rng.uniform(.3, 1) * CLAMP[k]) for k in ("roll", "pitch", "yaw")}
        goal.update(z=float(rng.uniform(-CLAMP["z"], CLAMP["z"])), x=float(rng.uniform(-.008, .008)))
        for p, box in hold(motion, 60, **goal):
            assert p.pitch <= PITCH_DOWN_MAX + 1e-6
            assert table_gap(box) >= CLEARANCE_MM - 1e-6, (goal, p, box)


def test_centring_from_the_edge_then_looking_down_waits_for_the_modelled_head():
    """The risky backlash case: after a wide yaw the head may still sit out. Centring and looking down
    at once, the writer holds the pitch where the whole modelled box stays clear, by the table and by
    the mesh; from a head that came out from the centre the same look goes deeper."""
    reachy_reach.use_model("refined")
    edge = reachy_reach.reach_yaw(0)
    cap = reachy_reach.pitch_reach()
    motion = settled()
    hold(motion, 150, yaw=edge)
    path = hold(motion, 200, yaw=0.0, pitch=cap)
    assert all(table_gap(box) >= CLEARANCE_MM - 1e-6 for _p, box in path)
    assert motion.reach.servo.hi > P.band - 0.5  # the head may still sit out on the + side
    after_edge = motion.pose.pitch
    tight = min(path, key=lambda pb: table_gap(pb[1]))[1]
    model = head_reach.MeshClearance()
    assert reach_refined.box_truth(model, tight, fine=False) >= CLEARANCE_MM
    fresh = settled()
    hold(fresh, 60, yaw=-10.0)
    hold(fresh, 120, yaw=0.0)  # came in from the other side: the + side is not in doubt
    hold(fresh, 200, yaw=0.0, pitch=cap)
    assert fresh.pose.pitch >= after_edge


def glide(motion: Motion, ticks: int, **offsets) -> list:
    """A slow pose move (2.5 s, as the sweep's), then hold."""
    from loopy.motion.expression import FIELDS, PoseSpec

    motion.expression.hold_offsets(Offsets(*(getattr(motion.pose, f) for f in FIELDS)), motion.now)  # absolute mode
    motion.expression.player.goto(PoseSpec("test-glide", Offsets(**offsets), 2.5, True), motion.now)
    out = []
    for _ in range(ticks):
        motion.step(motion.now + DT, DT)
        out.append((motion.pose, motion.reach.last_box))
    return out


def test_the_same_goal_is_clear_or_not_by_the_head_s_history():
    reachy_reach.use_model("refined")
    edge = reachy_reach.reach_yaw(0)
    out_from_centre = settled()
    glide(out_from_centre, 200, yaw=edge)  # out slowly from the centre: the static reach
    assert out_from_centre.pose.yaw == pytest.approx(edge, abs=.2)
    fast = settled()
    hold(fast, 150, yaw=edge)  # the writer's full slew: a bigger overshoot, so it holds short
    assert edge - 3 < fast.pose.yaw < edge - .5
    back_from_wide = settled()
    hold(back_from_wide, 150, yaw=edge + 12)  # clamped at the edge, having come from the centre
    hold(back_from_wide, 100, yaw=-3.0)
    path = hold(back_from_wide, 150, yaw=edge)
    assert all(table_gap(box) >= CLEARANCE_MM - 1e-6 for _p, box in path)


def test_reseed_forgets_the_history():
    from loopy.motion.body import Pose

    motion = Motion(enabled=False, reach_model="refined")
    motion.reseed(Pose(yaw=20.0))
    box = motion.reach.servo.box(pose(yaw=20.0), motion.now + DT)
    assert box.yaw == pytest.approx((20 - P.band, 20 + P.band), abs=1e-6)


def test_refined_lifecycle_paths_never_cross_the_rim_mesh():
    """head_reach's wake and sleep scenarios through the refined writer, scored by the mesh over its boxes."""
    reachy_reach.use_model("refined")
    model = head_reach.MeshClearance()
    scenarios = head_reach.lifecycle_scenarios()
    for name in ("low_head_turned", "reseed_jammed", "from_sleep"):  # all eight: head_reach.py lifecycle --model refined
        report = head_reach.lifecycle_check(scenarios[name](), model, every=15, score=reach_refined._box_score)
        assert report["verdict"] == head_reach.PASS, (name, report)


@pytest.mark.parametrize("interior", [False, True])
def test_the_refined_sweep_sim_is_clean(interior, capsys):
    import reach_sweep

    reachy_reach.use_model("refined")
    assert reach_sweep.simulate(interior) == 0
    if not interior:
        labels = [s.label for s in reach_sweep.plan()]
        assert {"r-down-from+1", "r-down-from-1", "r-edge+1-from-above", "r-edge-1-from-below",
                "r-edge+fast"} <= set(labels)
        assert labels[-1] == "centre"


def test_the_worst_sweep_plan_is_unchanged():
    import reach_sweep

    assert [s.label for s in reach_sweep.plan()] == [s.label for s in reach_sweep.steps()]
    assert not any(s.dynamic or s.move_s for s in reach_sweep.steps())


def test_an_unclear_start_looking_up_escapes_toward_neutral():
    """A writer starting where the refined model reads unclear (looking up at -22.6, turned) with the goal
    left there escapes: toward neutral, never narrowing by more than the table's wobble, and then clear.
    (A replay of 20260927T082525Z held there forever when escapes were judged by this tick's box.)"""
    from loopy.motion.body import Pose

    reachy_reach.use_model("refined")
    motion = Motion(Pose(roll=2.1, pitch=-22.6, yaw=14.1, body=-1.3), track=False, sway=False,
                    expressiveness=0.0, reach_model="refined")
    motion.step(10.0, DT)
    readings = []
    for i in range(60):
        now = 10.0 + (i + 1) * DT
        motion.expression.hold_offsets(Offsets(roll=2.1, pitch=-22.6, yaw=14.1, body=-1.3), now)
        motion.step(now, DT)
        readings.append(motion.reach.escape_gap({k: getattr(motion.pose, k) for k in
                                                 ("roll", "pitch", "yaw", "body", "x", "y", "z")}))
    assert motion.unclear_start is None and motion.reach.clear_hold(
        {k: getattr(motion.pose, k) for k in ("roll", "pitch", "yaw", "body", "x", "y", "z")})
    # It stops at the looking-up limit, a little lower if that keeps its turn (ease_up_limit).
    up = reachy_reach.pitch_up_reach()
    assert up - .3 <= motion.pose.pitch <= up + reachy_reach.UP_EASE_DEG
    assert motion.pose.yaw == pytest.approx(14.1, abs=.3)
    best = -math.inf
    for r in readings:
        assert r >= best - motion.reach.escape_noise - 1e-9 or best >= CLEARANCE_MM
        best = max(best, r)

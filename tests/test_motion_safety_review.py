"""Cross-review 2026-09-28 motion-safety fixes: S3 (lifecycle and unsafe starts), T1 (analyzers), T2 (table).

No robot. The mesh checks use coal from the app's .venv (research/measurements/head_reach.py).
"""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import loopy.motion.reach as reachy_reach
from loopy.motion.body import SLEEP, BodyState, Pose
from loopy.motion.expression import Offsets
from loopy.motion.motion import Motion
from loopy.motion.reach import (
    CLEARANCE_MM,
    PITCH_DOWN_MAX,
    PITCH_REACH,
    TABLE,
    TableMismatch,
    escape_shell,
    head_clearance,
    pose_clear,
    verify_table,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "measurements"))
import head_reach  # noqa: E402

DT = .02
JAMMED = Pose(roll=0.0, pitch=16.0, yaw=-26.0, body=0.0, z=-0.005)  # on the rim, low and turned


def gap(p) -> float:
    return head_clearance(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z)


def test_tracking_relief_is_one_retreat_and_cannot_own_tuck():
    from dataclasses import asdict

    pose = Pose(pitch=-14.0878, roll=-5.7121, yaw=19.1165, body=19.1135)
    motion = Motion(initial=pose, reach_model="refined")
    assert motion.relieve_tracking_error()
    assert not motion.relieve_tracking_error()
    path = [pose, *(p for _, p in run(motion, 20))]
    gaps = [motion.reach.escape_gap(asdict(p)) for p in path]
    assert gaps[-1] > gaps[0]
    assert all(b >= a - .05 for a, b in zip(gaps, gaps[1:], strict=False))
    assert all((p.yaw, p.body) == (pose.yaw, pose.body) for p in path)
    assert abs(path[-1].pitch - pose.pitch) <= 4.00001
    assert abs(path[-1].roll - pose.roll) <= 4.00001
    assert motion.wind_down()
    run(motion, 2)
    assert motion.tracking_relief is None and not motion.relieve_tracking_error()
    assert not Motion().relieve_tracking_error()
    assert not Motion(initial=pose, enabled=False).relieve_tracking_error()


def run(motion, ticks, until=None):
    path = []
    for _ in range(ticks):
        path.append((motion.body.phase, motion.step(motion.now + DT, DT)))
        if until is not None and until(motion):
            break
    return path


def opening_until_clear(gaps: list[float]) -> bool:
    """Never closes while too close; once clear, never back under the clearance."""
    best = -math.inf
    for g in gaps:
        g = max(g, 0.0)
        if best >= CLEARANCE_MM and g < CLEARANCE_MM - 1e-6:
            return False
        if best < CLEARANCE_MM and g < best - 1e-6:
            return False
        best = max(best, g)
    return True


# ----- S3: unsafe starts and lifecycle paths ---------------------------------------------------


def test_the_jammed_pose_is_on_the_rim():
    assert not pose_clear(JAMMED.roll, JAMMED.pitch, JAMMED.yaw, JAMMED.body, JAMMED.x, JAMMED.y, JAMMED.z)


def test_reseed_on_the_rim_latches_logs_and_the_first_motion_only_opens_the_gap(caplog):
    motion = Motion(enabled=False, sway=False)
    motion.step(10, DT)
    with caplog.at_level("WARNING", logger="reachy.motion"):
        motion.reseed(JAMMED)
    assert motion.unclear_start is not None and motion.unclear_start["reason"] == "reseed"
    assert motion.unclear_starts == 1 and "too close to the shell" in caplog.text
    assert motion.body.state == BodyState.HELD
    motion.enabled = True
    held = run(motion, 20)
    assert all(p == JAMMED for _, p in held)  # a hold is a hold: nothing moves on its own
    assert motion.wake_body()
    path = run(motion, 600, lambda m: m.body.state == BodyState.AWAKE)
    assert motion.body.state == BodyState.AWAKE
    gaps = [gap(p) for _, p in path]
    assert gaps[1] >= gaps[0]  # the very first move is away from the shell
    assert opening_until_clear(gaps)
    assert motion.unclear_start is None  # cleared once the head was clear again


@pytest.mark.parametrize("how", ["sleep", "wake"])
def test_a_fault_hold_on_the_rim_leaves_it_only_by_opening_the_gap(how):
    motion = Motion(JAMMED, sway=False)
    motion.step(10, DT)
    motion.hold_body()
    run(motion, 20)
    assert (motion.wind_down() if how == "sleep" else motion.wake_body())
    done = BodyState.ASLEEP if how == "sleep" else BodyState.AWAKE
    path = run(motion, 900, lambda m: m.body.state == done)
    assert motion.body.state == done
    travel = [gap(p) for ph, p in path if ph not in ("tuck", "asleep")]
    assert opening_until_clear(travel)
    assert motion.unclear_starts == 1


def test_an_awake_writer_starting_on_the_rim_escapes_instead_of_keeping_going():
    motion = Motion(JAMMED, sway=False, track=False)
    motion.expression.hold_offsets(Offsets(roll=4, pitch=20, yaw=-30, z=-.008), 10)  # deeper still
    path = [p for _, p in run(motion, 200)]
    gaps = [gap(p) for p in path]
    assert opening_until_clear(gaps)
    assert pose_clear(*(getattr(path[-1], f) for f in ("roll", "pitch", "yaw", "body", "x", "y", "z")))
    assert motion.unclear_starts == 1


def test_escape_shell_takes_only_moves_that_open_the_gap_or_head_for_neutral_in_contact():
    old = {"roll": 0.0, "pitch": 16.0, "yaw": -26.0, "body": 0.0, "x": 0.0, "y": 0.0, "z": -0.005}
    deeper = {**old, "pitch": 18.0, "yaw": -30.0, "z": -0.007}
    held = escape_shell(deeper, old)
    assert all(held[k] == old[k] for k in ("pitch", "yaw", "z"))  # every narrowing move held
    lifting = {**old, "pitch": 14.0, "yaw": -24.0, "z": -0.004}
    moved = escape_shell(lifting, old)
    assert max(head_clearance(*(moved[k] for k in ("roll", "pitch", "yaw", "body", "x", "y", "z"))), 0) >= \
        max(head_clearance(*(old[k] for k in ("roll", "pitch", "yaw", "body", "x", "y", "z"))), 0)
    assert moved["pitch"] == 14.0 and moved["z"] == -0.004


def test_escape_shell_in_contact_looking_up_heads_down_toward_level_never_further_up():
    """Looking up past the limit the worst case reads contact (the head may sit 14 deg higher, on the back
    rim), with no gradient: there only a pitch move toward level counts as toward neutral."""
    old = {"roll": 0.0, "pitch": -22.0, "yaw": 0.0, "body": 0.0, "x": 0.0, "y": 0.0, "z": 0.0}
    assert head_clearance(0, -22, 0) <= 0 and head_clearance(0, -24, 0) <= 0
    assert escape_shell({**old, "pitch": -24.0}, old)["pitch"] == -22.0
    assert escape_shell({**old, "pitch": -21.6}, old)["pitch"] == -21.6


def test_a_low_turned_head_straightens_before_the_tuck_and_every_travel_command_is_clear():
    motion = Motion(sway=False, track=False)
    motion.expression.ease.value = 1
    motion.step(10, DT)
    motion.expression.hold_offsets(Offsets(roll=6, pitch=14, yaw=-20, z=-.006), motion.now)
    run(motion, 150)
    assert motion.wind_down()
    path = run(motion, 900, lambda m: m.body.state == BodyState.ASLEEP)
    phases = [ph for i, (ph, _) in enumerate(path) if i == 0 or path[i - 1][0] != ph]
    assert phases[:3] == ["center", "goodnight_hold", "tuck"]
    assert all(pose_clear(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z) for ph, p in path
               if ph not in ("tuck", "asleep"))
    assert motion.pose == SLEEP


def test_lifecycle_paths_from_the_extremes_never_cross_the_rim_mesh():
    """The real writer, wake and sleep from a turned body, a low turned head, sulk, fault holds on
    the rim and a re-seed on the rim, scored against the raw meshes at the worst case of sag and
    backlash: travel only ever opens the gap from a close start, and the tuck closes onto its
    seat without touching and opening again on the way (head_reach.py lifecycle)."""
    model = head_reach.MeshClearance()
    scenarios = head_reach.lifecycle_scenarios()
    for name in ("turned_body", "sulk", "fault_hold_jammed", "reseed_jammed", "from_sleep"):
        report = head_reach.lifecycle_check(scenarios[name](), model, every=8)
        assert report["verdict"] == head_reach.PASS, (name, report)
        assert report["phases"]["tuck"][0] <= head_reach.CONTACT_MM if "tuck" in report["phases"] else True


@pytest.mark.parametrize("pose", [Pose(pitch=-9.4, right=-21.5, left=21.5), Pose(pitch=-12., yaw=20., body=8., roll=5.), Pose(pitch=4., yaw=-18., z=-.004), Pose(yaw=40., body=33.)])
def test_the_way_to_bed_in_one_movement_goes_into_the_shell_as_the_old_one_does(pose):
    motion = Motion(pose, sway=False, track=False, reach_model="refined")
    motion.step(10, 0.)
    motion.pose, motion.body_policy = pose, SimpleNamespace(streaming=True, clear_demeanor=lambda: None, reset=lambda **_: None, in_doubt=False)
    assert motion.wind_down()
    path = run(motion, 900, lambda m: m.body.state == BodyState.ASLEEP)
    report = head_reach.lifecycle_check(path, head_reach.MeshClearance(), every=4)
    assert report["verdict"] == head_reach.PASS, report
    assert motion.pose == SLEEP and "goodnight_hold" not in report["phases"]


class _Gaps:
    """A fake mesh model: the gap (m) is read off the pose's pitch, so a path can dip on purpose."""

    def __init__(self, by_pitch):
        self.by_pitch = by_pitch

    def __call__(self, T, body=0.0):
        from scipy.spatial.transform import Rotation

        pitch = Rotation.from_matrix(np.asarray(T)[:3, :3]).as_euler("xyz", degrees=True)[1]
        return self.by_pitch(pitch) / 1000


def test_the_lifecycle_check_tells_a_rim_crossing_from_the_seat():
    seat = [("tuck", Pose(pitch=p)) for p in (0, 5, 10, 15, 20, 24)]
    closing = _Gaps(lambda pitch: max(0.0, 12 - pitch / 2))  # a steady approach to the seat
    assert head_reach.lifecycle_check(seat, closing, every=1)["verdict"] == head_reach.PASS
    # Touches the rim in a narrow band on the way down (the model samples pitch +2 and +6), then opens.
    dip = _Gaps(lambda pitch: 0.2 if 13.5 <= pitch <= 16.5 else max(0.0, 8 - pitch / 4))
    assert head_reach.lifecycle_check(seat, dip, every=1)["verdict"] == head_reach.FAIL
    travel = [("center", Pose(pitch=p)) for p in (0, 4, 8, 12)]
    back = _Gaps(lambda pitch: 9.0 if pitch < 10 else 0.5)  # clear, then down on the rim
    assert head_reach.lifecycle_check(travel, back, every=1)["verdict"] == head_reach.FAIL


# ----- T2: the table ---------------------------------------------------------------------------


def test_the_table_is_the_one_the_readme_documents(tmp_path):
    readme = tmp_path / "README.md"
    assert verify_table() == TABLE.sha256
    readme.write_text("- SHA-256: `" + "0" * 64 + "`\n")
    with pytest.raises(TableMismatch):
        verify_table(reachy_reach.TABLE_PATH, readme)
    with pytest.raises(TableMismatch):
        reachy_reach._Table(reachy_reach.TABLE_PATH, readme)  # at load: loud, before any motion
    readme.write_text("no hash here\n")
    with pytest.raises(TableMismatch):
        verify_table(reachy_reach.TABLE_PATH, readme)


def test_the_table_is_the_worst_case_prediction():
    assert TABLE.prediction == {"sag_pitch_deg": (2.0, 6.0), "sag_z_mm": (-3.0, -0.7), "sag_x_mm": (-6.0, 0.0),
                                "backlash_deg": (7.0,), "rise_deg": (14.0, 8.0)}
    assert TABLE.prediction["rise_deg"] == (head_reach.RISE_UP_DEG, head_reach.RISE_LEVEL_DEG)
    assert CLEARANCE_MM == 3.0 and PITCH_DOWN_MAX == 17.0
    assert 16 < PITCH_REACH < PITCH_DOWN_MAX and pose_clear(0, PITCH_REACH, 0)
    # Looking up, the head may sit 14 deg higher than commanded: straight ahead the back rim closes
    # past about -14 deg commanded (CLAMP allows -30).
    assert -15 < reachy_reach.PITCH_UP_REACH < -13 and pose_clear(0, reachy_reach.PITCH_UP_REACH, 0)
    assert not pose_clear(0, reachy_reach.PITCH_UP_REACH - .5, 0)


def test_the_rise_model_takes_the_most_measured_per_regime_and_is_linear_between():
    u = np.array([-20.0, -9.0, -0.5, 0.0, 10.0])
    measured = np.array([-27.0, -20.0, -3.0, -5.0, 11.0])  # rises 7, 11, 2.5, 5, -1
    assert head_reach.rise_model(u, measured) == (11.0, 5.0)  # up: command < 0; level: above -1
    assert list(head_reach._rise_between(np.array([-3.0, -1.0, -0.5, 0.0, 4.0]), 11.0, 5.0)) == [11, 11, 8, 5, 5]


def test_the_rise_is_the_head_sitting_higher_than_commanded_looking_up():
    """head_reach.rise: 14 deg at -1 and further up, 8 deg at 0 and further down, linear between; the
    physical pitch set runs from there to 6 deg deeper."""
    assert [head_reach.rise(p) for p in (-30, -1, -.5, 0, 17)] == [14, 14, 11, 8, 8]
    assert head_reach.pitch_set(-20)[0] == -34 and head_reach.pitch_set(-20)[-1] == -14
    assert list(head_reach.pitch_set(10, None)) == [2, 10, 16]
    # The mesh grid reaches the highest physical pitch the rise asks for.
    assert head_reach.BASE["pitch"][0] == head_reach.FINE["pitch"][0] - head_reach.RISE_UP_DEG


@pytest.mark.parametrize("pose", [
    dict(roll=21), dict(roll=-20.5), dict(z=-0.0125), dict(x=0.021), dict(x=-0.021), dict(y=0.0125),
    dict(pitch=-31), dict(pitch=21), dict(yaw=71),
])
def test_out_of_range_poses_count_as_touching_never_clamped_in(pose):
    assert head_clearance(**{"roll": 0.0, "pitch": 0.0, "yaw": 0.0, **pose}) == 0.0
    assert not pose_clear(**{"roll": 0.0, "pitch": 0.0, "yaw": 0.0, **pose})


def test_in_range_edges_still_read_the_table_and_lifting_earns_no_credit():
    assert head_clearance(20, 0, 0) > 0 and head_clearance(0, 0, 0, z=-0.012) > 0
    assert head_clearance(0, 0, 0, x=0.02) == pytest.approx(TABLE(0, 0, 0, 0, 20))  # read, not the sentinel
    assert head_clearance(0, 0, 0, y=0.012) > 0
    # x, y at CLAMP with the body turned 45 deg is 17 mm along the body: inside the table now.
    assert head_clearance(0, 0, 45, 45, .012, .012, 0) == pytest.approx(TABLE(0, 0, 0, 0, 12 * math.sqrt(2)))
    assert head_clearance(0, 5, 10, z=0.008) == head_clearance(0, 5, 10, z=0.0)


def test_validate_defaults_to_4000_edge_heavy_samples():
    import argparse

    parsed = {}

    def capture(args):
        parsed.update(vars(args))
        return 0

    real = head_reach.validate
    head_reach.validate = capture
    try:
        assert head_reach.main(["validate"]) == 0
    finally:
        head_reach.validate = real
    assert parsed["n"] == 4000 and parsed["edge"] == .75
    poses = head_reach.samples(400, 3)
    near = 0
    for s in poses:
        side = 1.0 if s["yaw"] >= s["body"] else -1.0
        reach = reachy_reach.rel_reach(s["roll"], s["pitch"], s["body"], s["x"] / 1000, s["y"] / 1000,
                                       s["z"] / 1000, side, 50)
        near += abs(abs(s["yaw"] - s["body"]) - reach) < 3
    assert near > .6 * len(poses)
    assert isinstance(argparse.Namespace, type)


def test_worst_case_and_the_interpolation_correction_on_a_synthetic_grid():
    shape = tuple(len(a) for a in head_reach.BASE.values())
    rng = np.random.default_rng(5)
    base = rng.uniform(0, 20, shape).astype(np.float32)
    worst = head_reach.worst_case(base)
    axes = {k: list(np.round(v, 3)) for k, v in head_reach.BASE.items()}

    def g(rel, p, roll, z, x):
        if rel < 0:
            rel, roll = -rel, -roll
        return base[axes["rel_yaw"].index(rel), axes["pitch"].index(p), axes["roll"].index(roll),
                    axes["z_mm"].index(round(z, 3)), axes["x_mm"].index(x)]

    for _ in range(40):
        a, b, c, d, e = (int(rng.integers(len(v))) for v in head_reach.FINE.values())
        r, p, ro, z, x = (head_reach.FINE[k][i] for k, i in zip(head_reach.FINE, (a, b, c, d, e), strict=True))
        rise = 14 if p <= -1 else 8
        direct = min(g(r + dr, p + dp, ro, z + dz, x + dx) for dr in range(-7, 8) for dp in range(-rise, 7)
                     for dz in head_reach.SAG_Z_MM for dx in (-6, -4, -2, 0))
        assert worst[a, b, c, d, e] == pytest.approx(direct)
    nodes, stats = head_reach.build(worst)
    assert stats["optimism_after_mm"] == 0.0 and stats["optimism_before_mm"] > 0


# ----- T1: analyzers ---------------------------------------------------------------------------


def _state(t, z_mm=0.0, pitch=0.0, error=None):
    if error:
        return {"t": t, "error": error}
    return {"t": t, "value": {"head_pose": {"x": 0.0, "y": 0.0, "z": z_mm / 1000, "roll": 0.0,
                                            "pitch": math.radians(pitch), "yaw": 0.0}, "body_yaw": 0.0}}


def _sweep(tmp_path, *, gap_s=None, planned=("a", "b"), steps=(1, 2), holds=(1, 2), extra=(), seated_in_step=False):
    session = tmp_path / "sweep"
    session.mkdir()
    rows = [{"t": 0.0, "kind": "plan", "steps": list(planned)}, {"t": 0.5, "kind": "wake_body"},
            {"t": 2.0, "kind": "awake"}]
    for n in steps:  # a real sweep step: 2.5 s move, 0.8 s settle, 2.5 s hold
        rows.append({"t": 3.0 + 7 * (n - 1), "kind": "step", "n": n, "label": planned[n - 1]})
        if n in holds:
            rows.append({"t": 9.0 + 7 * (n - 1), "kind": "hold", "n": n, "label": planned[n - 1]})
    rows += [{"t": 17.0, "kind": "wind_down"}, {"t": 20.0, "kind": "asleep"}, *extra]
    (session / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    states = []
    for i in range(0, 215):
        t = i * .1
        if gap_s and gap_s[0] <= t < gap_s[1]:
            continue
        z = -30.0 if (t < 1.0 or t > 19.0) else (-30.0 if seated_in_step and 5 < t < 6 else 0.0)
        states.append(_state(t, z_mm=z))
    states.insert(60, _state(6.05, error="TimeoutError"))  # inside step #1
    (session / "robot_state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in states))
    targets = [{"t": i * .02, "head": np.eye(4).tolist(), "body_yaw": 0.0, "antennas": [0, 0]} for i in range(1075)]
    (session / "targets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in targets))
    return session


def _flat(mm):
    return lambda T, body=0.0: mm / 1000


def test_analyzer_passes_a_complete_clear_sweep_and_reports_exclusions(tmp_path):
    report = head_reach.analyze_session(_sweep(tmp_path), _flat(8.0))
    assert report["verdict"] == head_reach.PASS, report
    phases = {s["phase"] for s in report["spans"]}
    assert {"wake", "sweep", "sleep"} <= phases  # lifecycle phases reported apart
    step = next(s for s in report["spans"] if s["label"].startswith("#1"))
    assert step["excluded"] == {"read failed (TimeoutError)": 1}  # counted, never silently dropped
    sleep = next(s for s in report["spans"] if s["phase"] == "sleep")
    assert sleep["seated"] > 0 and sleep["verdict"] == head_reach.PASS  # the seat, reported apart


def test_analyzer_fails_on_a_measured_contact(tmp_path):
    report = head_reach.analyze_session(_sweep(tmp_path), _flat(0.4))
    assert report["verdict"] == head_reach.FAIL


def test_analyzer_is_inconclusive_on_a_telemetry_gap_or_missing_steps(tmp_path):
    gap = head_reach.analyze_session(_sweep(tmp_path, gap_s=(6.0, 6.8)), _flat(8.0))
    assert gap["verdict"] == head_reach.INCONCLUSIVE
    assert any("telemetry gap" in s["why"] for s in gap["spans"])
    (tmp_path / "b").mkdir()
    short = head_reach.analyze_session(_sweep(tmp_path / "b", planned=("a", "b", "c")), _flat(8.0))
    assert short["verdict"] == head_reach.INCONCLUSIVE and any("#3" in m for m in short["missing"])
    (tmp_path / "c").mkdir()
    cut = head_reach.analyze_session(_sweep(tmp_path / "c", holds=(1,)), _flat(8.0))
    assert cut["verdict"] == head_reach.INCONCLUSIVE


def test_analyzer_never_excludes_a_seated_head_outside_a_lifecycle_phase(tmp_path):
    report = head_reach.analyze_session(_sweep(tmp_path, seated_in_step=True), _flat(8.0))
    assert report["verdict"] == head_reach.FAIL
    assert any("seated" in s["why"] for s in report["spans"] if s["phase"] == "sweep")


def test_analyzer_flags_a_rim_contact_above_the_seat_in_a_lifecycle_phase(tmp_path):
    def model(T, body=0.0):
        return 0.0003 if T[2, 3] > -0.025 else 0.0  # 0.3 mm while still above the seat: the rim
    report = head_reach.analyze_session(_sweep(tmp_path), model)
    sleep = next(s for s in report["spans"] if s["phase"] == "sleep")
    assert sleep["verdict"] == head_reach.FAIL and "rim" in sleep["why"]


def test_analyzer_without_clip_markers_scores_the_whole_session(tmp_path):
    session = tmp_path / "app"
    session.mkdir()
    (session / "events.jsonl").write_text(json.dumps({"t": 1.0, "kind": "note"}) + "\n")
    (session / "robot_state.jsonl").write_text("".join(json.dumps(_state(i * .1)) + "\n" for i in range(50)))
    report = head_reach.analyze_session(session, _flat(8.0))
    assert report["kind"] == "session" and report["verdict"] == head_reach.PASS


def test_analyzer_with_no_telemetry_is_inconclusive(tmp_path):
    session = tmp_path / "empty"
    session.mkdir()
    (session / "robot_state.jsonl").write_text("")
    assert head_reach.analyze_session(session, _flat(8.0))["verdict"] == head_reach.INCONCLUSIVE


def test_check_exits_nonzero_unless_every_session_passes(tmp_path, monkeypatch, capsys):
    clear_session = _sweep(tmp_path)
    monkeypatch.setattr(head_reach, "MeshClearance", lambda: _flat(8.0))
    assert head_reach.main(["check", str(clear_session)]) == 0
    monkeypatch.setattr(head_reach, "MeshClearance", lambda: _flat(0.2))
    assert head_reach.main(["check", str(clear_session)]) == 1
    monkeypatch.setattr(head_reach, "MeshClearance", lambda: _flat(8.0))
    (tmp_path / "gap").mkdir()
    assert head_reach.main(["check", str(_sweep(tmp_path / "gap", gap_s=(6.0, 6.8))), str(clear_session)]) == 2
    assert head_reach.worse(head_reach.INCONCLUSIVE, head_reach.FAIL) == head_reach.FAIL
    assert "verdict: INCONCLUSIVE" in capsys.readouterr().out


def test_reach_sweep_analyze_returns_the_verdict(tmp_path, monkeypatch):
    import reach_sweep

    session = _sweep(tmp_path)
    monkeypatch.setattr(head_reach, "MeshClearance", lambda: _flat(8.0))
    assert reach_sweep.analyze(session) == 0
    monkeypatch.setattr(head_reach, "MeshClearance", lambda: _flat(0.2))
    assert reach_sweep.analyze(session) == 1

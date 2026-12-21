"""Declarative pose targets, timing and refusal at the simulator boundary."""
import asyncio
import math
import time
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from loopy.motion.body import Pose
from loopy.motion.generated import (
    GeneratedGestures,
    fit_clip,
    fit_pose_goals,
    limit_goal_speed,
)
from loopy.motion.pose_goals import PoseGoals, suggested_upward_pitch
from loopy.motion.reach import WriterCheck
from loopy.providers.er import ErConfig, setup_message
from loopy.runtime.arguments import parser, validate_args


def goal(**values):
    target = values.pop("target", {"yaw_deg": 17})
    return {"frame": "absolute", "move_s": 1.0,
            "target": [{"axis": axis, "value": val} for axis, val in target.items()], **values}


def check_for(origin):
    check = WriterCheck("worst")
    check.reset(asdict(origin), 0.)
    return check


def test_plain_look_up_keeps_room_at_the_current_pose():
    origin = Pose(yaw=12, roll=1.52, pitch=-1.28)
    check = check_for(origin)
    assert not check.goal_clear(asdict(origin) | {"pitch": -15})
    pitch = suggested_upward_pitch(origin, check.goal_clear)
    assert pitch < origin.pitch - 5 and check.goal_clear(asdict(origin) | {"pitch": pitch - 1})
    assert suggested_upward_pitch(origin, lambda _: False) == origin.pitch


def test_fast_spoken_nod_extends_just_the_two_pitch_reversals():
    origin = Pose()
    goals = PoseGoals.parse({"goals": [goal(frame="start_offset", target={"pitch_deg": pitch},
                                            move_s=.4, hold_s=.2) for pitch in (-10, 10, -10, 0)]})
    fitted = limit_goal_speed(goals, asdict(origin))
    assert [w.travel for w in fitted.waypoints] == [10, 12, 12, 10]
    assert [(w.target, w.hold) for w in fitted.waypoints] == [(w.target, w.hold) for w in goals.waypoints]
    assert fit_pose_goals(fitted, origin, check_for(origin)) is fitted
    assert limit_goal_speed(fitted, asdict(origin)) is fitted


def test_retiming_preserves_the_sixteen_second_limit():
    goals = PoseGoals.parse({"goals": [goal(target={"pitch_deg": 15}, move_s=.04, hold_s=15.96)]})
    with pytest.raises(ValueError, match="pose_or_rate_limit"):
        limit_goal_speed(goals, asdict(Pose()))


def test_repeated_pitch_limit_is_reported_once_at_hud_precision():
    requested = PoseGoals.parse({"goals": [goal(target={"pitch_deg": 25})] * 2})
    accepted = PoseGoals.parse({"goals": [goal(target={"pitch_deg": p}) for p in (14.8511, 14.8574)]})
    assert requested.clamp_warning(accepted) == "Warning: requested pitch +25°, clamped to +14.9°."


def test_two_oversized_neck_lifts_return_to_zero_without_changing_orientation():
    origin = Pose(z=.00002, roll=1.57, pitch=-1, yaw=12)
    writer = Pose(z=0., roll=1.57, pitch=-1, yaw=12)
    goals = PoseGoals.parse({"goals": [goal(target={"height_mm": h}, move_s=.48)
                                       for h in (50, 0, 50, 0)]})
    bounded = goals.clamp_targets(asdict(origin), asdict(writer))
    assert goals.clamp_warning(bounded) == "Warning: requested height +50 mm, clamped to +12 mm."
    assert bounded.clamp_warning(bounded) is None
    schedule = tuple(bounded.schedule(asdict(origin)))
    assert [t["z"] for _, _, _, t in schedule] == pytest.approx([.012, 0, .012, 0])
    assert all(w.target[0][0] == "height_mm" and w.travel == 12 and w.hold == 0 for w in bounded.waypoints)
    assert all(t["roll"] == origin.roll and t["pitch"] == origin.pitch and t["yaw"] == origin.yaw
               for _, _, _, t in schedule)
    assert limit_goal_speed(bounded, asdict(origin)) is bounded
    assert fit_pose_goals(bounded, origin, check_for(origin)) is bounded
    assert fit_clip({"intent": {}, "move": move_for(bounded, origin)}, writer,
                    check_for(writer), schedule).spec.timed_goals


@pytest.mark.parametrize(("measured", "writer", "requested", "expected"),
                         [(.004, .0042, 50, 7.8), (-.004, -.0042, -50, -7.8), (.004, .0042, 5, 5)])
def test_relative_height_respects_both_origins_and_preserves_other_targets(measured, writer, requested, expected):
    goals = PoseGoals.parse({"goals": [
        goal(frame="start_offset", target={"height_mm": requested, "roll_deg": 4}, hold_s=.48),
        goal(target={"yaw_deg": 5}),
        goal(frame="start_offset", target={"height_mm": 0}),
    ]})
    measured_pose, writer_pose = asdict(Pose(z=measured)), asdict(Pose(z=writer))
    bounded = goals.clamp_targets(measured_pose, writer_pose)
    heights = [t["z"] for _, _, _, t in bounded.schedule(asdict(Pose(z=measured)))]
    assert heights == pytest.approx([measured + expected / 1000] * 2 + [measured])
    assert bounded.waypoints[0].target[1] == ("roll_deg", 4)
    assert bounded.waypoints[0].hold == 12 and bounded.waypoints[1:] == goals.waypoints[1:]
    assert bounded.clamp_targets(measured_pose, writer_pose) is bounded


@pytest.mark.parametrize(("frame", "requested", "expected"), [
    ("absolute", 80, 49.8), ("absolute", 60, 49.8), ("absolute", -80, -50),
    ("start_offset", 80, 37.8), ("start_offset", -80, -62),
])
def test_large_yaw_request_reaches_a_safe_endpoint_from_both_origins(frame, requested, expected):
    measured = Pose(yaw=12, pitch=-1.3, roll=1.5)
    writer = Pose(yaw=12.2, pitch=-1.3, roll=1.5)
    goals = PoseGoals.parse({"goals": [goal(frame=frame, target={"yaw_deg": requested}, move_s=1.52, hold_s=.2)]})
    bounded = goals.clamp_targets(asdict(measured), asdict(writer))
    assert dict(bounded.waypoints[0].target)["yaw_deg"] == pytest.approx(expected)
    timed = limit_goal_speed(bounded, asdict(measured))
    fitted = fit_pose_goals(timed, measured, check_for(writer), writer)
    schedule = list(fitted.schedule(asdict(measured)))
    start, _, _, end = schedule[0]
    assert start == 0 and fitted.waypoints[0].hold == 5
    assert (end["yaw"] - measured.yaw) * math.copysign(1, requested) > 5
    assert all(end[k] == v for k, v in asdict(measured).items() if k != "yaw")
    assert goals.clamp_warning(fitted).startswith("Warning: requested yaw")
    assert fit_clip({"intent": {}, "move": move_for(fitted, measured)}, writer,
                    check_for(writer), schedule).spec.timed_goals


@pytest.mark.parametrize("side", [-1, 1])
def test_maximum_whole_robot_turn_reaches_head_and_torso_limits(side):
    origin = Pose(yaw=12, pitch=-1.3, roll=1.5)
    state = asdict(origin)
    goals = PoseGoals.parse({"goals": [goal(target={"yaw_deg": side * 80, "body_yaw_deg": side * 75},
                                            move_s=1.52)]})
    bounded = goals.clamp_targets(state, state)
    timed = limit_goal_speed(bounded, state)
    fitted = fit_pose_goals(timed, origin, check_for(origin))
    schedule = list(fitted.schedule(state))
    assert schedule[-1][3] == state | {"yaw": side * 50, "body": side * 45}
    assert fit_clip({"intent": {}, "move": move_for(fitted, origin)}, origin,
                    check_for(origin), schedule).spec.timed_goals


@pytest.mark.parametrize("frame", ["absolute", "start_offset"])
def test_clearance_clamps_only_the_unreachable_leg_and_preserves_holds(frame):
    origin = Pose(yaw=12, roll=1.52, pitch=-1.28, left=10)
    goals = PoseGoals.parse({"goals": [
        goal(frame=frame, target={"pitch_deg": -22, "left_antenna_deg": 20}, hold_s=.48),
        goal(target={"yaw_deg": 8}),
        goal(frame="start_offset", target={"pitch_deg": 0}, hold_s=.2),
    ]})
    accepted = fit_pose_goals(goals, origin, check_for(origin))
    assert accepted.waypoints[1:] == goals.waypoints[1:]
    requested_steps = list(goals.schedule(asdict(origin)))
    fitted_steps = list(accepted.schedule(asdict(origin)))
    assert [s[:3] for s in fitted_steps] == [s[:3] for s in requested_steps]
    first, second, last = (s[3] for s in fitted_steps)
    assert requested_steps[0][3]["pitch"] < first["pitch"] < -8
    assert first["left"] == requested_steps[0][3]["left"]
    assert first["roll"] == origin.roll and first["yaw"] == origin.yaw
    assert second["pitch"] == first["pitch"] and second["yaw"] == 8
    assert last["pitch"] == origin.pitch
    assert fit_pose_goals(accepted, origin, check_for(origin)) is accepted


async def test_residual_crossing_shell_uses_checked_reference_at_admission():
    origin = Pose(yaw=12, roll=1.5)
    goals = PoseGoals.parse({"goals": [goal(target={"pitch_deg": -10}, move_s=3., hold_s=.4)]})
    reference = move_for(goals, origin)
    generated = move_for(goals, origin)
    for i, frame in enumerate(generated["set_target_data"][:76]):
        delta = -12 * math.sin(math.pi * i / 75)**2
        matrix = np.array(frame["head"])
        matrix[:3, :3] = Rotation.from_euler("y", delta, degrees=True).as_matrix() @ matrix[:3, :3]
        frame["head"] = matrix.tolist()
    async def generate(_, __):
        return {"move": generated, "reference_move": reference, "intent": {"gesture": "pose_goals"}, "generation_s": .01}
    state = {"control_mode": "enabled", "head_pose": dict(roll=math.radians(origin.roll), pitch=0.,
             yaw=math.radians(origin.yaw), x=0., y=0., z=0.), "antennas_position": [0., 0.], "body_yaw": 0.}
    statuses, admitted = [], []
    def start_gesture(_, clip):
        admitted.append(clip)
        return True
    host = SimpleNamespace(motion=SimpleNamespace(pose=origin, reach=check_for(origin), braking=False, take=None),
                           outputs=SimpleNamespace(start_gesture=start_gesture),
                           runtime=SimpleNamespace(permits=lambda _: False))
    er = GeneratedGestures(SimpleNamespace(generate=generate), lambda: state, host,
                           lambda _, status, details: statuses.append(status))
    er.submit(SimpleNamespace(start_before=time.monotonic()+5), goals)
    await asyncio.wait_for(er.task, 5)
    assert "residual_limited" in statuses and "admitted" in statuses and len(admitted) == 1


def move_for(goals, origin):
    frames = []
    for sample in goals.samples(asdict(origin)):
        d = {k: v - getattr(origin, k) for k, v in sample.items()}
        m = np.eye(4)
        m[:3, :3] = Rotation.from_euler("xyz", [d["roll"], d["pitch"], d["yaw"]], degrees=True).as_matrix()
        m[:3, 3] = [d["x"], d["y"], d["z"]]
        frames.append(dict(head=m.tolist(), antennas=np.radians([d["right"], d["left"]]).tolist(),
                           body_yaw=math.radians(d["body"])))
    return {"time": (np.arange(len(frames)) / 25).tolist(), "set_target_data": frames, "description": "test"}


def test_simulator_opt_in_selects_structured_tool_and_preserves_legacy_mode():
    for flags in ([], ["--er-paid-tier"], ["--mode", "simulator"],
                  ["--er-paid-tier", "--mode", "simulator", "--body-assist", "on"]):
        with pytest.raises(ValueError):
            validate_args(parser().parse_args(["--er-pose-goals", *flags]))
    args = parser().parse_args(["--mode", "simulator", "--er-pose-goals", "--er-paid-tier"])
    validate_args(args)
    assert args.er_gestures and args.no_face_tracking and args.er == "on"
    for enable in (False, True):
        setup = setup_message(ErConfig(paid_tier=True, gestures=True, pose_goals=enable), None)["setup"]
        declarations = {d["name"]: d for d in setup["tools"][0]["functionDeclarations"]}
        assert ("center_pose" in declarations) != enable
        assert declarations["perform_gesture"]["parameters"]["required"] == ["goals" if enable else "instruction"]


@pytest.mark.parametrize("bad", [None, {}, {"goals": []}, {"goals": [goal()] * 9},
                                {"goals": [goal(frame="relative")]}, {"goals": [goal(target={})]},
                                {"goals": [goal(target={"x_mm": 3})]}, {"goals": [goal(move_s=0)]},
                                {"goals": [goal(hold_s=float("nan"))]}, {"goals": [goal(move_s=True)]},
                                {"goals": [{**goal(), "target": [{"axis": "yaw_deg", "value": 1}] * 2}]},
                                {"goals": [goal(move_s=9), goal(move_s=9)]}])
def test_invalid_plans(bad):
    with pytest.raises(ValueError, match="invalid_pose_goals"):
        PoseGoals.parse(bad)


@pytest.mark.parametrize("yaw", [6, -8])
def test_absolute_heading_from_two_origins_and_relative_hold(yaw):
    origin = Pose(yaw=yaw, roll=-4, right=-9, body=3)
    goals = PoseGoals.parse({"goals": [goal(), goal(frame="start_offset", target={"roll_deg": 6},
                                                   hold_s=.99), goal(frame="start_offset", target={"yaw_deg": 0})]})
    schedule = list(goals.schedule(asdict(origin)))
    assert [target["yaw"] for _, _, _, target in schedule] == [17, 17, yaw]
    assert [target["roll"] for _, _, _, target in schedule] == [-4, 2, 2]
    assert schedule[1][:3] == (25, 50, 75)
    result = {"intent": {}, "move": move_for(goals, origin)}
    assert fit_clip(result, origin, check_for(origin), schedule).spec.scale == 1.
    # A misplaced pause can still pass all IK, position and slew checks.
    result["move"]["set_target_data"][64]["antennas"][0] = math.radians(1)
    with pytest.raises(ValueError, match="pose_goal_missed"):
        fit_clip(result, origin, check_for(origin), schedule)


def test_antenna_convention_height_and_hold_are_preserved_in_model_conditioning():
    origin = asdict(Pose(right=-10, left=10, z=.002))
    goals = PoseGoals.parse({"goals": [goal(target={"right_antenna_deg": -20, "left_antenna_deg": 30, "height_mm": 5},
                                         hold_s=1)]})
    plan = goals.conditioning(origin)
    assert plan["segments"] == [(0, 25, 50)]
    for key in plan["plan"]["keys"][25:]:
        assert (key["earR"], key["earL"], key["z"]) == (10, 20, 3)


@pytest.mark.asyncio
async def test_misheard_relative_angle_rejected_before_model():
    origin = Pose()
    status = []
    motion = SimpleNamespace(pose=origin, reach=check_for(origin), braking=False)
    state = {"control_mode": "enabled", "head_pose": dict.fromkeys(("roll", "pitch", "yaw", "x", "y", "z"), 0.),
             "body_yaw": 0., "antennas_position": [0., 0.]}
    er = GeneratedGestures(None, lambda: state, SimpleNamespace(motion=motion),
                           lambda _, s, details: status.append((s, details)))
    effect = SimpleNamespace(start_before=time.monotonic()+3)
    er.submit(effect, PoseGoals.parse({"goals": [goal(target={"yaw_deg": 8})]}),
              user_words="Loopy, turn your head by 12 degrees.")
    await asyncio.wait_for(er.task, 3)
    assert status[-1] == ("rejected", {"reason": "angle_constraint_lost"})

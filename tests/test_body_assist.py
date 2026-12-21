"""Body-yaw gaze assist (reachy_assist) inside the one writer. Commanded paths only; no robot."""

import asyncio
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from reachy_mini.motion.recorded_move import RecordedMove
from reachy_mini.utils import create_head_pose

import loopy.motion.assist as reachy_assist
import loopy.runtime.app as loopy_app
from loopy.motion.assist import (
    ACCEL,
    GAZE_YAW_MAX,
    RETURN_DWELL_S,
    SPEED,
    BodyAssist,
    assisted_reachable,
)
from loopy.motion.body import SLEEP, BodyState
from loopy.motion.expression import CLAMP, FIELDS, SLEW, Offsets
from loopy.motion.motion import Motion
from loopy.motion.reach import (
    CLEARANCE_MM,
    PITCH_DOWN_MAX,
    PITCH_REACH,
    head_clearance,
    pose_clear,
    reach_yaw,
    rel_reach,
)
from loopy.perception.attention import Candidate, GazeFollower, Observation
from loopy.perception.fusion import (
    Calibration,
    ErRequest,
    FrameRef,
    GeometryPolicy,
    PoseHistory,
    validate_look,
)
from loopy.providers.er import Embodied
from loopy.runtime.runtime import Channel, Effect, Scope, Source

DT = .02


def rig(assist=True, **kwargs):
    motion = Motion(sway=False, body_assist=assist, **kwargs)
    motion.gaze_follower = GazeFollower(max_speed=18)  # the app's default tracking speed
    motion.object_follower = GazeFollower(max_speed=18)
    motion.expression.ease.value = 1
    permitted = set()
    motion.effect_permitted = lambda effect: effect is None or effect.id in permitted
    motion.step(10, DT)
    return motion, permitted


def face(motion, ticks, yaw, pitch=0.0):
    """One face, fresh every 0.1 s; ``yaw`` may be a function of time since t=10."""
    poses = []
    for _ in range(ticks):
        now = motion.now + DT
        if round(now / DT) % 5 == 0:
            at = yaw(now - 10) if callable(yaw) else yaw
            motion.observation = Observation(round(now * 1000), now, (Candidate(.4, .3, .2, .3, .9, at, pitch),))
        poses.append(motion.step(now, DT))
    return poses


def clear(p):
    return pose_clear(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z)


def er(ident):
    return Effect(ident, Scope(1, 0), Source.EMBODIED, Channel.MOTION, "look_at", 1e9)


def body_moves(poses, threshold=.5):
    """(separate body motions, direction reversals) along a commanded path."""
    v = np.diff([p.body for p in poses]) / DT
    moving = np.abs(v) > threshold
    starts = int(moving[0]) + int(np.sum(moving[1:] & ~moving[:-1]))
    signs = np.sign(v[moving])
    return starts, int(np.sum(signs[1:] != signs[:-1]))


def within_limits(poses):
    for a, b in zip(poses, poses[1:], strict=False):
        assert abs(b.body - a.body) <= SLEW["body"] * DT + 1e-9
        assert abs(b.body) <= CLAMP["body"] + 1e-9
        assert abs(b.yaw - b.body) <= CLAMP["yaw"] + 1e-9  # the head's old relative bound
        assert abs(b.yaw) <= GAZE_YAW_MAX + 1e-9


# ----- facing wide targets ---------------------------------------------------------------


@pytest.mark.parametrize("pitch", [0, 10])
@pytest.mark.parametrize("yaw", [45, 60, -45, -60])
def test_face_tracking_faces_a_wide_target_by_turning_the_body(yaw, pitch):
    motion, _ = rig()
    face(motion, 100, 0, pitch)
    path = face(motion, 400, yaw, pitch)
    assert all(clear(p) for p in path)  # >= 3 mm from the shell on every command
    within_limits(path)
    end = path[-1]
    # Face tracking settles 2 deg short of a face (Attention.RETURN_MARGIN_DEG); head
    # plus body now reach it, the pitch included, out to the assisted reach at that pitch
    # (the worst-case envelope leaves the head ~7 deg at pitch 10, so 60 there is out of it).
    want = math.copysign(min(abs(yaw), reachy_assist.assisted_reach(pitch)), yaw)
    assert end.yaw == pytest.approx(want, abs=2.5) and end.pitch == pytest.approx(pitch, abs=1)
    assert 0 < math.copysign(1, yaw) * end.body <= CLAMP["body"]
    moves, reversals = body_moves(path)
    assert reversals == 0
    # Level, one turn out, then it holds. At pitch 10 the head's own reach is ~5 deg, so a stance
    # can only lead the head's travel by a few degrees: the body steps out with it instead.
    assert moves == 1 if pitch == 0 else moves <= 6

    off, _ = rig(assist=False)
    face(off, 100, 0, pitch)
    stuck = face(off, 400, yaw, pitch)[-1]
    # Without it the head stops at the envelope edge, short of the target (the idle roll
    # of 3 deg gives the -yaw side a few more degrees than the +yaw side).
    assert stuck.body == 0 and abs(stuck.yaw) < abs(yaw) - 3


@pytest.mark.parametrize("yaw,pitch", [(45, 0), (55, 0), (-60, 0), (45, 10), (-50, 10)])
def test_an_embodied_look_is_faced_and_held(yaw, pitch):
    motion, permitted = rig()
    face(motion, 100, 0)
    effect = er("wide-look")
    permitted.add(effect.id)
    assert motion.look_at(yaw, pitch, effect=effect, ttl=6) == "Queued look_at."
    path = face(motion, 250, 0)  # the face straight ahead waits while the look holds
    assert all(clear(p) for p in path)
    within_limits(path)
    faced = [i for i, p in enumerate(path) if abs(p.yaw - yaw) < .5 and abs(p.pitch - pitch) < .5]
    # Head + body reach it in under 2.5 s, brake included (the head waits for the body as
    # commanded 0.25 s earlier while it turns, S4).
    assert faced and faced[0] * DT < 2.5
    assert all(abs(p.yaw - yaw) < .5 for p in path[faced[0]:])  # and hold it


@pytest.mark.parametrize("yaw,pitch", [(55, 0), (45, 10), (-42, 15)])  # inside the assisted reach, idle roll too
def test_an_object_track_is_faced(yaw, pitch):
    motion, permitted = rig()
    face(motion, 100, 0)
    effect = er("wide-track")
    permitted.add(effect.id)
    assert motion.track_at(yaw, pitch, effect=effect, ttl=8) == "Queued track_at."
    path = []
    for _ in range(300):
        motion.update_track(effect, yaw, pitch, motion.now)
        path += face(motion, 1, 0)
    assert motion.tracking_object
    assert all(clear(p) for p in path)
    assert path[-1].yaw == pytest.approx(yaw, abs=.5) and path[-1].pitch == pytest.approx(pitch, abs=.5)


def test_targets_beyond_the_assisted_reach_are_brought_in():
    motion, _ = rig()
    assert motion.gaze_reachable(48, 10) and not rig(assist=False)[0].gaze_reachable(48, 10)
    assert not motion.gaze_reachable(60, 10)  # 43 deg of stance + 7 deg of head at pitch 10
    target = motion._reachable_target(85, 25, 0)
    assert target.pitch == pytest.approx(PITCH_REACH)  # the table's straight-ahead limit, under the cap
    # The furthest stance plus the head's reach there (~0: at that pitch it faces over the body).
    stance = reachy_assist.BODY_MAX - reachy_assist.BODY_EDGE_DEG
    assert target.yaw == pytest.approx(stance + reach_yaw(PITCH_REACH), abs=.1)
    assert not assisted_reachable(0, PITCH_DOWN_MAX) and assisted_reachable(-GAZE_YAW_MAX, -10)
    # ER's reach checks follow the writer.
    assert Embodied._reachable(SimpleNamespace(policy=GeometryPolicy(), motion=motion), 48, 10)
    off = rig(assist=False)[0]
    assert not Embodied._reachable(SimpleNamespace(policy=GeometryPolicy(), motion=off), 48, 10)
    assert not GeometryPolicy().body_assist


# ----- clearance, smoothness, no chatter ----------------------------------------------------


def test_random_wide_gaze_keeps_every_command_clear_and_within_the_profile():
    rng = np.random.default_rng(11)
    motion, permitted = rig()
    face(motion, 50, 0)
    poses = []
    for k in range(24):
        yaw, pitch = rng.uniform(-75, 75), rng.uniform(-15, 25)
        if k % 3 == 2:
            effect = er(f"look-{k}")
            permitted.add(effect.id)
            motion.look_at(yaw, pitch, effect=effect, ttl=2)
            poses += face(motion, 75, 0)
        else:
            poses += face(motion, 75, yaw, pitch)
    assert all(clear(p) for p in poses)
    within_limits(poses)
    speeds = np.diff([p.body for p in poses]) / DT
    assert max(abs(speeds)) <= SPEED + 1e-6
    assert max(abs(np.diff(speeds) / DT)) <= ACCEL * 1.5  # ACCEL, plus the partial last step on arrival
    assert max(abs(p.body) for p in poses) > 30  # it really turned


@pytest.mark.parametrize("pitch,centre", [(0, 29), (0, 31), (10, 16)])
def test_a_target_hovering_at_the_edge_moves_the_body_once_then_it_holds(pitch, centre):
    motion, _ = rig()
    face(motion, 50, 0, pitch)
    path = face(motion, 1250, lambda t: centre + 2.5 * math.sin(2 * math.pi * .4 * t), pitch)
    assert body_moves(path) == (1, 0)
    assert all(clear(p) for p in path)
    last = [p.body for p in path[-750:]]
    assert max(last) - min(last) < 1e-9  # still for the last 15 s
    off, _ = rig(assist=False)
    face(off, 50, 0, pitch)
    assert all(p.body == 0 for p in face(off, 500, lambda t: centre + 2.5 * math.sin(2 * math.pi * .4 * t), pitch))


@pytest.mark.parametrize("back_to", [0, -20])
def test_the_body_returns_once_after_the_gaze_comes_back(back_to):
    motion, _ = rig()
    face(motion, 50, 0)
    out = face(motion, 400, 60)
    assert out[-1].body > 30
    back = face(motion, 400, back_to)
    assert body_moves(out + back) == (2, 1)  # out, hold, back: no drift
    assert back[-1].body == 0 and back[-1].yaw == pytest.approx(back_to, abs=2.5)
    assert all(clear(p) for p in out + back)
    # The head swings back at the tracking speed; the body follows without waiting,
    # since the gaze is heading for the far edge of the turned stance.
    start = next(i for i, p in enumerate(back) if p.body < out[-1].body - .01)
    assert back[start].yaw > back_to + 5


def test_a_gaze_that_settles_in_the_home_comfort_zone_waits_the_dwell_before_the_body_returns():
    motion, _ = rig()
    face(motion, 50, 0)
    # A turn small enough that coming home does not cross the far edge of the turned stance
    # (which starts the body home at once): with the worst-case reach that is well under 60.
    turned = face(motion, 400, 25)[-1].body
    assert turned > 5
    back = face(motion, 400, 5)
    edge = rel_reach(3, 0, side=1)  # the home stance's level reach toward the idle roll (~15 deg)
    zone = edge - reachy_assist.comfort(edge)  # home comfort: the gaze this far in (~7.5 deg)
    comfort = next(i for i, p in enumerate(back) if p.yaw < zone)
    start = next(i for i, p in enumerate(back) if p.body < turned - .01)
    assert RETURN_DWELL_S - .05 <= (start - comfort) * DT <= RETURN_DWELL_S + .3
    assert back[-1].body == 0


def test_a_brief_look_back_does_not_bring_the_body_home():
    motion, _ = rig()
    face(motion, 50, 0)
    face(motion, 400, 55)
    held = motion.pose.body
    path = face(motion, 40, 0) + face(motion, 300, 55)  # 0.8 s at the centre, then back out
    assert min(p.body for p in path) == pytest.approx(held)


# ----- what it must leave alone -------------------------------------------------------------


def test_flag_off_never_consults_the_assist(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("the assist ran with the flag off")

    for name in ("plan", "advance", "stop", "settle"):
        monkeypatch.setattr(BodyAssist, name, boom)
    motion, permitted = rig(assist=False)
    assert motion.expression.yaw_limit == CLAMP["yaw"]
    path = face(motion, 400, 60)
    effect = er("off-look")
    permitted.add(effect.id)
    motion.look_at(60, 10, effect=effect, ttl=3)
    path += face(motion, 200, 0)
    assert all(p.body == 0 and abs(p.yaw) <= CLAMP["yaw"] for p in path)
    assert motion._reachable_target(60, 10, 0).yaw == pytest.approx(reach_yaw(10), abs=.05)  # reach_clamp


def test_a_glance_stays_a_head_turn():
    motion, _ = rig(track=False)
    for glance in (lambda: motion.look_at(45, 0, effect=None, ttl=3), lambda: motion.submit("look_left", 30)):
        assert glance().startswith("Queued")
        path = face(motion, 200, 0)
        # A head turn out to the level edge (~19 deg in the worst-case envelope), never the body.
        assert all(p.body == 0 for p in path) and max(p.yaw for p in path) > 15


def test_a_recorded_take_plays_its_own_body_path_unchanged():
    frames = [{"head": create_head_pose(degrees=True).tolist(), "antennas": [0, 0],
               "body_yaw": math.radians(b)} for b in (0, 12, 0, -8)]
    clip = RecordedMove({"description": "body turn", "time": [.1, .9, 1.7, 2.5], "set_target_data": frames})
    motion, _ = rig(libraries={"emotions": SimpleNamespace(get=lambda _name: clip)})
    face(motion, 50, 0)
    face(motion, 400, 60)
    assert motion.assist.offset > 30 and motion.assist.still and motion.expression.head_is_still
    origin, offset = motion.pose, motion.assist.offset
    assert motion.express("happy").startswith("Queued")
    take = motion.take
    assert take is not None and not motion._braking  # all still: it starts at once, from here
    while motion.take is not None:
        face(motion, 1, 60)
        assert motion.assist.offset == offset  # frozen while the take owns the head
        if motion.take is None:
            break
        # Exactly the path the take authors from the settled command, body included;
        # its swing past CLAMP body is cut there, as it would be without the assist.
        expected = (Offsets(*(getattr(origin, f) for f in FIELDS)) + take.offsets(motion.now)).clamped()
        assert motion.pose.body == pytest.approx(expected.body)
        # The head keeps its world yaw, except where the body swings back under it past the
        # shell envelope: then the writer brings the head in, and only as far as needed.
        p = motion.pose
        assert clear(p)
        assert p.yaw == pytest.approx(origin.yaw) or head_clearance(
            p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z) == pytest.approx(CLEARANCE_MM, abs=.1)
    assert motion.pose.body == pytest.approx(origin.body - 8, abs=.05)  # where the take left it
    # The clip's end pose then holds (it does not keep the gaze), which is not a sustained
    # gaze: the assist leaves the body there too.
    after = face(motion, 250, 60)
    assert max(p.body for p in after) - min(p.body for p in after) < .01


def test_a_head_request_waits_for_the_body_to_stop():
    motion, _ = rig()
    face(motion, 50, 0)
    face(motion, 110, 60)
    assert abs(motion.assist.velocity) > 5  # mid-turn
    assert motion.submit("nod", 10).startswith("Queued")
    face(motion, 1, 60)
    assert motion._braking
    path = []
    while motion._braking:
        path += face(motion, 1, 60)
    speeds = np.diff([p.body for p in path]) / DT
    assert np.all(np.abs(np.diff(speeds)) / DT <= ACCEL * 1.5)  # it stops smoothly
    assert motion.assist.still and len(path) * DT < 1.0


def test_sleep_while_turned_straightens_then_brings_the_body_home_then_tucks():
    """S3: the head straightens over the body where it stands, the body comes home with the head
    straight over it, and only then the tuck. Every command before the tuck keeps 3 mm, and the
    assist is reset, not left holding an offset (replaces a test that only compared two writers)."""
    motion, _ = rig()
    face(motion, 50, 0)
    face(motion, 400, 55)
    turned = motion.pose
    assert turned.body > 25
    assert motion.wind_down()
    phases = []
    while motion.body.state != BodyState.ASLEEP:
        p = motion.step(motion.now + DT, DT)
        phases.append((motion.body.phase, p))
        assert motion.assist.offset == 0 and len(phases) < 1000
    order = [ph for i, (ph, _) in enumerate(phases) if i == 0 or phases[i - 1][0] != ph]
    assert order[:4] == ["center", "home", "goodnight_hold", "tuck"]
    center = [p for ph, p in phases if ph == "center"]
    home = [p for ph, p in phases if ph == "home"]
    assert all(p.body == pytest.approx(turned.body) for p in center)  # the body waits
    assert center[-1].yaw == pytest.approx(turned.body) and center[-1].pitch == pytest.approx(0)
    assert all(abs(p.yaw - p.body) < 1e-6 and p.pitch == pytest.approx(0) for p in home)  # straight over it
    assert home[-1].body == pytest.approx(0)
    tuck = [p for ph, p in phases if ph == "tuck"]
    assert all(p.body == pytest.approx(0) for p in tuck)  # the tuck starts at home
    assert all(clear(p) for ph, p in phases if ph not in ("tuck", "asleep"))
    assert motion.pose == SLEEP
    assert motion.wake_body()
    while motion.body.state != BodyState.AWAKE:
        motion.step(motion.now + DT, DT)
    assert motion.pose.body == 0 and motion.assist.offset == 0 and motion.assist.stance == 0


def test_the_writer_only_ever_calls_set_target():
    motion, _ = rig()
    face(motion, 50, 0)
    face(motion, 150, 60)
    calls = []

    class Mini:
        # The hardware facade exposes this boolean; reading it is not a motor call.
        pause_motion = False

        def set_target(self, **kwargs):
            calls.append(("set_target", kwargs))

        def __getattr__(self, name):
            calls.append((name, None))
            raise AttributeError(name)

    async def run():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(motion.run(Mini()), .3)

    asyncio.run(run())
    assert calls and all(name == "set_target" for name, _ in calls)
    assert calls[-1][1]["body_yaw"] == pytest.approx(math.radians(motion.pose.body))


def test_parameters_stay_inside_the_writer_limits():
    assert reachy_assist.SPEED < SLEW["body"] and reachy_assist.BODY_MAX == CLAMP["body"]
    assert reachy_assist.LEAD_DEG < reachy_assist.COMFORT_DEG  # a hysteresis band exists


def test_the_app_flag_defaults_off():
    assert loopy_app.parser().parse_args([]).body_assist == "off"
    assert loopy_app.parser().parse_args(["--body-assist", "on"]).body_assist == "on"
    with pytest.raises(SystemExit):
        loopy_app.parser().parse_args(["--body-assist", "maybe"])
    assert not Motion().body_assist and Motion().expression.yaw_limit == CLAMP["yaw"]


@pytest.mark.parametrize("yaw,pitch", [(40.0, 0.0), (55.0, 0.0), (40.0, 10.0)])
def test_er_one_shot_looks_past_the_head_reach_pass_only_with_the_assist(yaw, pitch):
    ref = FrameRef(7, "f7", 12.0, 640, 360, (0.0, pitch, yaw, 0.0, 0, 0, 0, 0, 0), "commanded_target", 12.01)
    poses = PoseHistory()
    for i in range(100):
        poses.sample(11.0 + i * .02, 0.0, pitch, yaw)
    request = ErRequest("r", "utterance", "transcript", Scope(1, 0), 1, 11.0, 20.0, "u", 1, True, None,
                        (replace(ref, received_at=12.01),), ())

    def look(policy, sustained=True):
        return validate_look(request, {"frame": 7, "y": 500, "x": 500}, now=12.5, poses=poses,
                             calibration=Calibration.pinhole(), policy=policy, sustained=sustained)

    assert look(GeometryPolicy()).reason == "out_of_reach"
    assert look(GeometryPolicy(body_assist=True)).status == "commanded"  # ER's looks are pinned: sustained
    # A look the assist would not turn for (not pinned) keeps the head's own reach (S6).
    assert look(GeometryPolicy(body_assist=True), sustained=False).reason == "out_of_reach"


# ----- the robot's physical lag, and the head tracking fault -----------------------------------


class LaggedRobot:
    """What the robot does with the commands, as measured (motion auditions, reach sweep 2026-09-27).

    The body follows its command ``LAG_S`` late (9.8 deg at 40 deg/s). The daemon's IK uses the
    commanded body, so the head's pose relative to the body is the commanded one, except that its
    yaw sits up to ``BACKLASH_DEG`` off and it sags ``SAG_DEG``. Measured world head yaw = physical
    body + physical relative yaw. ``worst`` puts the backlash on the side of the body's lag (the
    reviewers' sum, 9.8 + 7 deg); otherwise the head stops short in the direction it last moved.
    """

    LAG_S, BACKLASH_DEG, SAG_DEG = .245, 7.0, 6.0

    def __init__(self, stall_after: float | None = None, worst: bool = False, body_jam_after: float | None = None):
        self.history: list[tuple[float, float]] = []
        self.rel: float | None = None
        self.stall_after = stall_after  # the head jams against something from then on
        self.body_jam_after = body_jam_after  # the body cannot turn from then on
        self.worst = worst

    def body(self, now: float) -> float:
        times = [t for t, _ in self.history]
        at = now - self.LAG_S if self.body_jam_after is None else min(now - self.LAG_S, self.body_jam_after)
        return float(np.interp(at, times, [b for _, b in self.history]))

    def measure(self, now: float, command) -> dict:
        self.history.append((now, command.body))
        rel_cmd = command.yaw - command.body
        body = self.body(now)
        if self.rel is None:
            self.rel = rel_cmd
        elif self.stall_after is not None and now >= self.stall_after:
            pass
        elif self.worst:
            self.rel = rel_cmd + math.copysign(self.BACKLASH_DEG, body - command.body)
        else:
            self.rel = max(rel_cmd - self.BACKLASH_DEG, min(rel_cmd + self.BACKLASH_DEG, self.rel))
        return {"roll": math.radians(command.roll), "pitch": math.radians(command.pitch + self.SAG_DEG),
                "yaw": math.radians(body + self.rel), "body": body}


@pytest.mark.parametrize("worst", [False, True])
def test_body_assist_turns_stay_inside_the_tracking_allowance(worst):
    from loopy.motion.motion import head_error_deg

    motion, permitted = rig()
    robot = LaggedRobot(worst=worst)
    margins = []

    def run(ticks, target):
        for _ in range(ticks):
            now = motion.now + DT
            if round(now / DT) % 5 == 0:
                motion.observation = Observation(round(now * 1000), now, (Candidate(.4, .3, .2, .3, .9, target, 0),))
            p = motion.step(now, DT)
            error = head_error_deg(p, robot.measure(now, p))
            margins.append(motion.tracking_allowance_deg() - error)

    run(100, 0)
    effect = er("wide-look")
    permitted.add(effect.id)
    assert motion.look_at(60, 10, effect=effect, ttl=6).startswith("Queued")
    run(400, 0)  # a pinned look at 60 deg: head and body turn together
    run(400, 60)  # face tracking out there
    run(600, 10)  # the gaze settles at 10 deg; after the dwell the body returns under a still head
    speeds = np.abs(np.diff([b for _, b in robot.history]) / DT)
    assert speeds.max() > 30  # fast turns happened
    assert min(margins) > 2  # never a miss, with room to spare


def test_a_real_stall_still_exceeds_the_tracking_allowance_during_and_after_a_turn():
    from loopy.motion.motion import head_error_deg

    motion, permitted = rig()
    face(motion, 100, 0)
    robot = LaggedRobot(body_jam_after=motion.now + .5)  # the body jams early in the turn
    effect = er("wide-look")
    permitted.add(effect.id)
    motion.look_at(60, 10, effect=effect, ttl=6)
    misses = []
    for _ in range(300):
        now = motion.now + DT
        p = motion.step(now, DT)
        misses.append(head_error_deg(p, robot.measure(now, p)) > motion.tracking_allowance_deg())
    assert any(misses[:100])  # already while the body is commanded to turn
    assert all(misses[-100:])  # and every read once the turn ends


def _against_lagged_body(poses, lag_s=reachy_assist.BODY_LAG_S):
    """Each command's clearance with the body where it was commanded ``lag_s`` earlier."""
    times = np.arange(len(poses)) * DT
    bodies = np.interp(times - lag_s, times, [p.body for p in poses])
    return [head_clearance(p.roll, p.pitch, p.yaw, b, p.x, p.y, p.z) for p, b in zip(poses, bodies, strict=True)]


def _scenario(scenario):
    motion, permitted = rig()
    path = face(motion, 50, 0)
    if scenario.startswith("face"):
        yaw = float(scenario.split()[1])
        path += face(motion, 400, yaw, 10 if "p10" in scenario else 0)
    elif scenario.startswith(("look", "track")):
        _, yaw, *rest = scenario.split()
        pitch = float(rest[0][1:]) if rest else 0.0
        effect = er(scenario)
        permitted.add(effect.id)
        if scenario.startswith("look"):
            motion.look_at(float(yaw), pitch, effect=effect, ttl=6)
        else:
            motion.track_at(float(yaw), pitch, effect=effect, ttl=8)
        path += face(motion, 400, 0)
    elif scenario == "sweep":
        path += face(motion, 1300, lambda t: 10 * t if t < 6 else max(-60.0, 60 - 10 * (t - 6)))
    else:
        path += face(motion, 400, 60) + face(motion, 400, 0)
    assert max(abs(b.body - a.body) for a, b in zip(path, path[1:], strict=False)) / DT > 20  # the body turned
    assert all(clear(p) for p in path)
    return path


@pytest.mark.parametrize("scenario", ["look 45", "look 55", "look -60", "look 45 p10", "look -50 p10"])
def test_a_pinned_look_stays_clear_of_a_lagging_body(scenario):
    """S4: the body trails its command by ~0.2 s (9.8 deg at 40 deg/s). A pinned look, whose head
    waits at the edge while the body turns, keeps 3 mm against the body as it was commanded
    0.25 s earlier too, not only against this tick's body."""
    lagged = _against_lagged_body(_scenario(scenario))
    assert min(lagged) >= CLEARANCE_MM - 1e-6, min(lagged)


@pytest.mark.parametrize("scenario", ["face 45", "face -60 p10", "face 60 p10", "track 55", "track 45 p10",
                                      "sweep", "out and back"])
def test_pursuit_against_a_lagging_body_is_measured_not_clamped(scenario):
    """Face and object pursuit are not clamped against the lagged body: that holds back the gaze the
    stance is planned from and the body stops and restarts. The recorded turns show the head's yaw
    relative to the body trailing by the same 0.17-0.20 s as the body (the daemon's IK uses the
    commanded body), so the lagged body is a margin case. Measured here: never at modelled contact
    (worst case of sag and backlash), even against a body 0.25 s behind its command."""
    lagged = _against_lagged_body(_scenario(scenario))
    assert min(lagged) > 0, min(lagged)


def test_a_sustained_gaze_waits_inside_the_edge_while_the_body_turns():
    motion, permitted = rig()
    face(motion, 50, 0)
    effect = er("wide-look")
    permitted.add(effect.id)
    motion.look_at(55, 0, effect=effect, ttl=6)
    margins = []
    for _ in range(300):
        before = motion.pose.body
        p = motion.step(motion.now + DT, DT)
        lagged = motion._lagged_body
        speed = (p.body - before) / DT
        if lagged is not None and abs(speed) > 5:
            goal = {"roll": p.roll, "pitch": p.pitch, "x": p.x, "y": p.y, "z": p.z}
            edge = reachy_assist.gaze_reach(goal, lagged, p.yaw - lagged)
            margins.append(edge - abs(p.yaw - lagged) - reachy_assist.turn_margin(speed))
    # While the body turns, the head stays inside the lagged body's edge by the speed-ramped margin
    # (the head slews toward its goal, so allow it a slew step behind).
    assert margins and min(margins) >= -.5

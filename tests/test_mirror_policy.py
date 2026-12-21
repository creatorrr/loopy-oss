"""The optional model can invite a response. The trackers decide motion."""

from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.body import BodyState, Pose
from loopy.motion.motion import Motion
from loopy.perception.attention import Attention, Candidate, GazeFollower, Observation
from loopy.perception.face_movement import FaceMovement
from loopy.perception.mirror_policy import LAYERS, History, MirrorPolicy, Sample
from loopy.perception.mirror_session import MirrorSession, ResponsiveTilt
from loopy.runtime.arguments import parser, validate_args


def weights(tmp_path, *, tilt=True, lean=True, bad=None):
    path = tmp_path / "policy.npz"
    data = {
        f"w{j}": np.zeros(shape, dtype=np.float32) for j, shape in enumerate(LAYERS)
    }
    data["w5"][:] = [10 if tilt else -10, 10 if lean else -10]
    np.savez(path, version=1, cut=np.array([0.75, 0.8]), **(data | (bad or {})))
    return path


def face(theta=0.0, s=1.0):
    return Candidate(
        0.5 - 0.1 * s, 0.5 - 0.14 * s, 0.2 * s, 0.28 * s, 0.95, 0.0, 0.0, theta
    )


def test_signs_share_decision_features_and_duplicate_exposures_cannot_count(tmp_path):
    a, b = History(), History()
    for i in range(5):
        x = Sample(0.1 * i, 7.0 * i, 0.06 * i, 0.05 * i, 0.9)
        y = Sample(0.1 * i, -7.0 * i, -0.06 * i, -0.05 * i, 0.9)
        np.testing.assert_array_equal(a.push(x), b.push(y))
        assert a.push(x) is None
    model = MirrorPolicy(weights(tmp_path))
    assert not model.observe(x).tilt
    for _ in range(50):
        assert not model.observe(x).tilt
    assert not model.observe(Sample(1.0, 18.0, 0.31, 0.32, 0.95)).tilt
    r = model.observe(Sample(1.22, 18.0, 0.31, 0.30, 0.95))
    assert r.tilt and r.lean == 1
    assert not model.observe(Sample(1.24, -18.0, -0.31, 0.30, 0.95)).tilt
    assert not model.observe(Sample(1.26, None, 0.31, -0.30, 0.95)).lean
    assert not model.observe(Sample(1.28, float("nan"), 0.31, 0.30, 0.95)).tilt
    assert not model.history.buffer


def test_corrupt_or_missing_weights_raise_before_use(tmp_path):
    with pytest.raises(ValueError):
        MirrorPolicy(weights(tmp_path, bad={"w3": np.zeros(100)}))
    with pytest.raises(ValueError):
        MirrorPolicy(weights(tmp_path, bad={"w1": np.full(32, np.nan)}))
    with pytest.raises(FileNotFoundError):
        MirrorPolicy(tmp_path / "missing.npz")


@pytest.mark.parametrize("direction,sign", [("mirror", 1), ("opposite", -1)])
def test_model_must_rearm_and_yields_to_owner(tmp_path, direction, sign):
    session = MirrorSession.load(weights(tmp_path))
    tilt = ResponsiveTilt(direction)
    pose = Pose()
    stamp = -1
    item = None

    def tick(i, theta, active=True):
        nonlocal stamp, item
        now = i * 0.02
        if i % 5 == 0:
            item = face(theta) if theta is not None else None
            stamp = now
        if active:
            session.update(now, item, stamp, tilt, None)
        else:
            session.reset()
        return tilt.step(now, pose, item, stamp, allowed=active)

    for i in range(45):
        tick(i, 0.0)
    values = [tick(i, 23.0) for i in range(45, 190)]
    assert max(p.roll * sign for p in values) == pytest.approx(15.0)
    assert tilt.responses == 1
    for i in range(190, 235):
        tick(i, 0.0)
    for i in range(235, 258):
        tick(i, -18.0)
    assert tilt.responses == 2
    assert tick(258, -18.0, False) == pose
    assert tilt.phase == "waiting"
    assert not session.lean
    for i in range(259, 320):
        tick(i, None)
    assert session.previous is None


def test_model_can_choose_silence_and_cannot_bypass_both_dimensions(tmp_path):
    session = MirrorSession.load(weights(tmp_path, tilt=False))
    tilt = ResponsiveTilt("mirror")
    move = FaceMovement(mirror_distance=True)
    for i in range(24):
        item = face(0.0 if i < 7 else 25.0, 1.0 if i < 15 else 1.4)
        t = i * 0.1
        move.observe(item, t)
        session.update(t, item, t, tilt, move)
        tilt.step(t, Pose(), item, t, allowed=True)
    assert tilt.responses == 0 and session.lean == 1
    assert move.lean(2.35, 0.02, Pose(), visible=True, direction=session.lean).x > 0
    session.update(2.36, None, 2.35, tilt, move)
    assert session.lean == 0
    with pytest.raises(ValueError):
        move.lean(2.38, 0.02, Pose(), visible=True, direction=8)


def test_long_gap_and_return_to_old_neutral_cannot_start_opposite_motion(tmp_path):
    session = MirrorSession.load(weights(tmp_path))
    t = ResponsiveTilt("mirror")
    t.neutral = 0.0
    for i in range(5):
        session.update(i * 0.1, face(), i * 0.1, t, None)
    t.neutral = 13.0
    for stamp in (0.95, 1.15, 1.35):
        session.update(stamp, face(0.4), stamp, t, None)
        assert not t.permit
    session.update(2.6, None, 1.35, t, None)
    assert session.upright is None


def test_camera_options_preserve_operator_choice(tmp_path):
    path = weights(tmp_path)
    options = [
        "--mode",
        "simulator",
        "--body-controller",
        "gemma",
        "--body-mirror-policy",
        str(path),
    ]
    with pytest.raises(ValueError, match="requires"):
        validate_args(parser().parse_args(options))
    args = parser().parse_args(options + ["--body-mirror-tilt", "opposite"])
    validate_args(args)
    assert args.body_face_follow
    assert args.body_mirror_tilt == "opposite"
    assert not args.body_mirror_distance
    assert args.speech_director is None
    assert parser().parse_args([]).body_mirror_policy is None


def test_motion_uses_one_exposure_once_and_yields_the_entire_slot(tmp_path):
    motion = Motion(track=True, reach_model="refined")
    motion.body.state = BodyState.AWAKE
    motion.attention = Attention(responsive=True, conversational=True)
    motion.gaze_follower = GazeFollower(max_speed=42, responsive=True)
    motion.mirror_session = MirrorSession.load(weights(tmp_path))
    motion.puppy_tilt = ResponsiveTilt("mirror")
    motion.face_movement = FaceMovement(mirror_distance=True)
    motion.body_policy = SimpleNamespace(
        effect=None,
        can_follow_face=lambda now: now < 104.0,
        visual_yields=lambda now: False,
        sample=lambda now, hold: hold,
        ears_in_motion=lambda now: False,
        decision_requested=SimpleNamespace(set=lambda: None),
    )
    values = []
    for i in range(245):
        now = 100 + i * 0.02
        if i % 10 == 0:
            motion.observation = Observation(
                i, now, (face(20.0 if 75 <= i < 170 else 0.0),)
            )
        values.append(motion.step(now, 0.02))
    assert motion.puppy_tilt.responses == 1
    assert max(p.roll for p in values) > 7.0
    assert 3 < motion.mirror_session.frames <= 20
    assert motion.mirror_session.last == -np.inf


def test_calibration_blends_size_without_changing_direction_or_roll_limit(tmp_path):
    path = weights(tmp_path)
    with np.load(path, allow_pickle=False) as z:
        cfg = dict(z)
    assert MirrorPolicy(path).gain(1.0) == 0.0
    np.savez(path, **(cfg | dict(version=2, blend=[0.82, 0.98])))
    policy = MirrorPolicy(path)
    assert (
        policy.gain(0.5) == 0.0
        and policy.gain(0.9) == pytest.approx(0.5)
        and policy.gain(1.0) == 1.0
    )
    tilt = ResponsiveTilt("opposite")
    tilt.neutral = 2.0
    tilt.raw_angle = -30.0
    for confidence, peak in ((0.8, 9.0), (0.9, 12.0), (0.99, 15.0)):
        tilt.gain = policy.gain(confidence)
        assert tilt._magnitude(-12.0) == pytest.approx(peak)
    for values in ([0.9, 0.8], [0.9, 0.9], [0.5, np.nan], [0.8]):
        np.savez(path, **(cfg | dict(version=2, blend=values)))
        with pytest.raises(ValueError):
            MirrorPolicy(path)


def test_play_settings_round_trip_and_absent_models_restore_builtin_controls(tmp_path):
    from loopy.runtime import config

    director = tmp_path / "speech readout.npz"
    mirror = tmp_path / "mirror.npz"
    profile = config.validate(
        dict(
            mode="simulator",
            body_controller="gemma",
            body_mirror_tilt="mirror",
            body_mirror_distance=True,
            body_mirror_policy=str(mirror),
            speech_director=str(director),
        )
    )
    parsed = config.namespace(profile)
    assert parsed.speech_director == director and parsed.body_mirror_policy == mirror
    args = config.app_arguments(
        profile, tmp_path / "socket", tmp_path / "chord", tmp_path
    )
    cli = parser().parse_args(args)
    assert cli.speech_director == director and cli.body_mirror_policy == mirror
    restored = config.imported_settings(args)
    assert restored["speech_director"] == str(director) and restored[
        "body_mirror_policy"
    ] == str(mirror)
    blocked = config.readiness(profile)
    assert (
        blocked["body_mirror_policy"]["reason"]
        == blocked["speech_director"]["reason"]
        == "model_missing"
    )
    default = config.effective(
        profile, {k: blocked[k] for k in ("body_mirror_policy", "speech_director")}
    )
    assert default["body_mirror_policy"] is None and default["speech_director"] is None
    assert default["body_mirror_tilt"] == "mirror" and default["body_mirror_distance"]
    assert (
        config.validate(dict(speech_director="", body_mirror_policy=""))[
            "speech_director"
        ]
        is None
    )

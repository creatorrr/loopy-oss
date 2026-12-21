import math
from random import Random

import pytest
from reachy_mini.motion.recorded_move import RecordedMove
from reachy_mini.utils import create_head_pose

from loopy.motion.expression import FIELDS
from loopy.motion.moves import (
    DANCES,
    EXCLUDED,
    MOVE_PALETTE,
    TOOL_ONLY_EMOTIONS,
    MoveSpec,
    MoveTake,
    analyze_move,
    is_auto_playable,
    pick_move,
)


def fake_move(frames, dt=0.05, t0=0.1):
    times = [t0 + i * dt for i in range(len(frames))]
    data = []
    for roll, pitch, yaw, x, y, z, right, left, body in frames:
        data.append(
            {
                "head": create_head_pose(
                    x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, degrees=True
                ).tolist(),
                "antennas": [math.radians(right), math.radians(left)],
                "body_yaw": math.radians(body),
            }
        )
    return RecordedMove(
        {"description": "fake", "time": times, "set_target_data": data}
    )


def _spec(**kw) -> MoveSpec:
    return MoveSpec("emotions", kw.pop("name", "fake"), **kw)


def _take(move, *, intensity=1.0, expressiveness=1.0, start=0.0, **spec_kw):
    return MoveTake(move, _spec(**spec_kw), intensity, expressiveness, start)


def _hold(n=25, **channels):
    zero = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    keys = ("roll", "pitch", "yaw", "x", "y", "z", "right", "left", "body")
    later = tuple(channels.get(k, 0.0) for k in keys)
    return fake_move([zero] + [later] * (n - 1))


def test_evaluate_at_duration_does_not_raise():
    move = _hold(n=10, pitch=8.0)
    take = _take(move, start=2.0)
    end = 2.0 + (move.timestamps[-1] - move.timestamps[0])
    take.offsets(end)
    analyze_move(move)


def test_no_jump_relative_to_first_frame():
    pose = (12.0, -8.0, 15.0, 0.004, -0.003, 0.005, 40.0, -25.0, 18.0)
    move = fake_move([pose] * 8)
    take = _take(move, start=1.0)
    first = take.offsets(1.001)
    assert first is not None
    for f in FIELDS:
        assert abs(getattr(first, f)) < 1e-6
    later = take.offsets(1.2)
    assert later is not None
    for f in FIELDS:
        assert abs(getattr(later, f)) < 1e-6


def test_intensity_scales_k_two_to_one_at_hold():
    move = _hold(n=25, pitch=10.0)
    lo = _take(move, intensity=0.0, start=0.0)
    hi = _take(move, intensity=1.0, start=0.0)
    a = lo.offsets(0.55)
    b = hi.offsets(0.55)
    assert a is not None and b is not None
    assert abs(a.pitch) > 1.0
    assert b.pitch == pytest.approx(2.0 * a.pitch, rel=0.05)


def test_keep_gaze_weight():
    move = _hold(n=25, yaw=12.0)
    held = _take(move, keep_gaze=True, start=0.0)
    free = _take(move, keep_gaze=False, start=0.0)
    assert held.gaze_weight(0.55) == 1.0
    assert free.gaze_weight(0.55) < 1.0
    assert free.gaze_weight(0.55) == pytest.approx(1.0 - 1.0, abs=0.05)


def test_analyze_huge_antenna_not_auto():
    move = fake_move(
        [
            (0, 0, 0, 0, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0, 170, 170, 0),
        ]
    )
    result = analyze_move(move)
    assert result["fit"] < 0.25
    assert result["auto"] is False


def test_analyze_tiny_nod_fit_near_one():
    frames = []
    for i in range(21):
        pitch = 2.0 * math.sin(math.pi * i / 20)
        frames.append((0, pitch, 0, 0, 0, 0, 0, 0, 0))
    result = analyze_move(fake_move(frames))
    assert result["fit"] == pytest.approx(1.0, abs=0.05)
    assert result["auto"] is True


def test_pick_move():
    spec = pick_move("happy", Random(0))
    assert spec is not None
    assert spec in MOVE_PALETTE["happy"]
    assert pick_move("nope", Random(0)) is None


def test_palette_labels_and_flags():
    assert {"curious", "sad", "laugh"} <= set(MOVE_PALETTE)
    curious1 = next(s for s in MOVE_PALETTE["curious"] if s.name == "curious1")
    assert curious1.keep_gaze is False
    assert all(s.auto for s in MOVE_PALETTE["laugh"])
    assert {s.name for s in MOVE_PALETTE["laugh"]} == {"laughing1", "laughing2"}
    waiting = MOVE_PALETTE["waiting"]
    assert len(waiting) == 1 and waiting[0].name == "waiting"


def test_dances_flags():
    assert all(s.keep_gaze is False and s.auto is False for s in DANCES)
    names = {s.name for s in DANCES}
    assert "side_glance_flick" in names
    assert {"dance1", "dance2", "dance3"} <= names
    by_name = {s.name: s for s in DANCES}
    assert by_name["side_glance_flick"].library == "dances"
    assert by_name["dance1"].library == "emotions"


def test_tool_only_and_excluded():
    assert TOOL_ONLY_EMOTIONS == frozenset(
        {
            "rage1",
            "furious1",
            "reprimand1",
            "reprimand2",
            "reprimand3",
            "contempt1",
            "disgusted1",
            "go_away1",
        }
    )
    assert EXCLUDED == frozenset(
        {
            "sleep1",
            "mini-deep-sleep",
            "wake-mini-up",
            "dying1",
            "toc-toc-toc",
            "boredom2",
            "exhausted1",
            "lonely1",
        }
    )


def test_fade_decays_within_0_3s():
    move = _hold(n=30, pitch=12.0)
    take = _take(move, start=0.0)
    mid = 0.6
    before = take.offsets(mid)
    assert before is not None and abs(before.pitch) > 1
    take.fade(mid, 0.3)
    during = take.offsets(mid + 0.15)
    assert during is not None
    assert abs(during.pitch) < abs(before.pitch)
    later = take.offsets(mid + 0.3)
    assert later is None or abs(later.pitch) < 0.05
    assert not take.active(mid + 0.3)


def test_body_antennas_xyz_in_relative_offsets():
    move = _hold(
        n=20, x=0.006, y=-0.005, z=0.004, right=25.0, left=-18.0, body=20.0
    )
    take = _take(move, start=0.0)
    off = take.offsets(0.55)
    assert off is not None
    assert abs(off.body) > 0.1
    assert abs(off.right) > 0.1
    assert abs(off.left) > 0.1
    assert abs(off.x) > 1e-4
    assert abs(off.y) > 1e-4
    assert abs(off.z) > 1e-4


def test_rage1_not_auto_playable():
    spec = MoveSpec("emotions", "rage1")
    assert is_auto_playable(spec, 1.0) is False


def test_emotion_take_holds_last_frame():
    move = _hold(n=12, pitch=10.0)
    take = _take(move, start=0.0)
    end = take._wall_duration()
    held = take.offsets(end + 0.5)
    assert held is not None
    assert take.active(end + 0.5)
    assert abs(held.pitch) > 1.0


def test_dance_take_returns():
    move = _hold(n=12, pitch=10.0)
    take = _take(move, start=0.0)
    take.hold_end = False
    end = take._wall_duration()
    assert take.offsets(end + 0.05) is None
    assert not take.active(end + 0.05)

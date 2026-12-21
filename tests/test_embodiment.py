import asyncio
import math
from dataclasses import replace

import pytest

from loopy.contracts.embodiment import EMOTIONS, Emotion
from loopy.motion.body import Pose
from loopy.motion.expression import Mood
from loopy.motion.motion import Motion
from loopy.motion.reach import pose_clear
from loopy.motion.view import camera_delta, camera_target, plan_view
from loopy.runtime.runtime import Channel, Effect, Scope, Source


def clear(p):
    return pose_clear(**p)


@pytest.mark.parametrize("roll", [-15, 0, 15])
def test_camera_offsets_round_trip_with_rolled_head(roll):
    origin = Pose(roll=roll, yaw=12, pitch=-5)
    target = camera_target(origin, 20, 10)
    assert camera_delta(origin, target) == pytest.approx(
        {"horizontal": 20, "vertical": 10}
    )
    assert camera_target(origin, 0, 0) == origin


def test_camera_offsets_include_mounting_rotation():
    from scipy.spatial.transform import Rotation

    from loopy.motion.view import OPTICAL_TO_HEAD

    optical = (
        Rotation.from_euler("xyz", (3, -4, 2), degrees=True).as_matrix()
        @ OPTICAL_TO_HEAD
    )
    origin = Pose(roll=8, yaw=15, pitch=-6)
    target = camera_target(origin, -20, 15, optical)
    assert camera_delta(origin, target, optical) == pytest.approx(
        {"horizontal": -20, "vertical": 15}
    )


@pytest.mark.parametrize(
    "h,v", [(20, 0), (-20, 0), (0, 25), (0, -25), (60, 0), (-70, -30)]
)
def test_joint_planner_preserves_request_direction_and_clearance(h, v):
    plan = plan_view(Pose(), h, v, clear)
    assert 0 <= plan.fraction <= 1
    assert camera_delta(plan.origin, plan.target) == pytest.approx(
        {"horizontal": h * plan.fraction, "vertical": v * plan.fraction}
    )
    assert clear(
        {
            k: getattr(plan.target, k)
            for k in ("roll", "pitch", "yaw", "body", "x", "y", "z")
        }
    )
    if abs(h) >= 60:
        assert abs(plan.target.body) > 10
    if v == 25:
        assert plan.result()["clamped"]
        assert plan.result()["result"].startswith("Queued")
        assert "only" in plan.result()["result"]


def make_motion():
    m = Motion(track=True)
    m.effect_permitted = lambda e: True
    m.expression.ease.value = 1.0
    m.expression._booted = True
    return m


def move(m, h, v):
    effect = Effect(
        "test", Scope(1, 0), Source.PRIMARY, Channel.MOTION, "move_view", m.now + 20
    )
    result = m.move_view(h, v, effect)
    for _ in range(400):
        m.step(m.now + 0.02, 0.02)
    return result


@pytest.mark.parametrize("h,v", [(20, 0), (60, 0), (-40, 5), (0, 25)])
def test_writer_reaches_and_holds_across_speech_and_revoke(h, v):
    m = make_motion()
    receipts = []
    m.view_listener = lambda e, r: receipts.append(r)
    result = move(m, h, v)
    assert m._view_hold is not None
    actual = camera_delta(Pose(), m.pose)
    assert actual == pytest.approx(result["accepted"], abs=0.1), receipts
    held = m.pose
    m.revoke_outputs()
    for _ in range(100):
        m.expression.hear_mic(m.now, 0.3)
        m.step(m.now + 0.02, 0.02)
    for k in ("yaw", "pitch", "body"):
        assert getattr(m.pose, k) == pytest.approx(getattr(held, k), abs=0.01)
    assert m.wind_down()
    assert m._view_hold is None


def test_auto_head_yields_but_antennas_and_emotion_remain():
    m = make_motion()
    move(m, 10, 0)
    local = Effect(
        "local", Scope(1, 0), Source.LOCAL_BEHAVIOR, Channel.MOTION, "nod", m.now + 20
    )
    assert not m._can_start(local, "nod")
    assert m._can_start(replace(local, value="antennas"), "antennas")
    m.expression.mood.set_emotion(Emotion("joy", 0.7))
    m.revoke_outputs()
    assert m.expression.mood.emotion == Emotion("joy", 0.7)
    m.wind_down()
    assert m.expression.mood.emotion is None


@pytest.mark.parametrize("emotion", EMOTIONS)
@pytest.mark.parametrize("valence", [-1, 0, 1])
def test_persistent_emotion_has_independent_valence_and_strength(emotion, valence):
    m = Mood()
    m.set_emotion(Emotion(emotion, valence))
    m.mirror("sad", 1)
    for _ in range(1000):
        m.step(0.02)
    assert m.emotion == Emotion(emotion, valence)
    assert m.strength == pytest.approx(0.5)
    assert m.valence == valence
    assert all(math.isfinite(v) for v in (m.offsets.right, m.offsets.left))


async def test_receipts_deduplicate_and_cancellation_during_planning():
    from tests.test_outputs import proposal, rig

    async with rig(playback=False) as (runtime, outputs, _, motion, _):
        effect = proposal(runtime, "view", Channel.MOTION, "move_view")
        prepared = await outputs.prepare_view({"horizontal": 10, "vertical": 0})
        a = outputs.body_tool(
            effect, {"horizontal": 10, "vertical": 0}, prepared=prepared
        )
        b = outputs.body_tool(
            effect, {"horizontal": 10, "vertical": 0}, prepared=prepared
        )
        assert a == b
        assert motion.intents.qsize() == 1
        runtime.revoke_effect(effect.id)
        motion.step(motion.now + 0.02, 0.02)
        assert motion._view_hold is None


async def test_planning_does_not_block_event_loop(monkeypatch):
    import threading
    import time

    import loopy.motion.view as reachy_view
    from tests.test_outputs import rig

    finished = threading.Event()
    original = reachy_view.plan_view

    def slow_plan(*args):
        time.sleep(0.1)
        result = original(*args)
        finished.set()
        return result

    monkeypatch.setattr(reachy_view, "plan_view", slow_plan)
    async with rig(playback=False) as (_, outputs, _, _, _):
        while_planning = []

        async def heartbeat():
            for _ in range(5):
                await asyncio.sleep(0.001)
                while_planning.append(not finished.is_set())

        await asyncio.gather(
            outputs.prepare_view({"horizontal": -70, "vertical": -30}), heartbeat()
        )
        assert all(while_planning)


async def test_inflight_planning_blocks_other_authors_and_respects_cancellation():
    from tests.test_gemini_runtime import nod, rig, until

    async with rig() as (_, provider, socket, outputs, _):
        started, release = asyncio.Event(), asyncio.Event()

        async def prepare(args):
            started.set()
            await release.wait()

        outputs.prepare_view = prepare
        socket.push(nod("cancel-during-plan"))
        await started.wait()
        assert provider._tools.empty()
        assert not provider.decision_complete(None)
        socket.push({"toolCallCancellation": {"ids": ["cancel-during-plan"]}})
        await until(lambda: "cancel-during-plan" in provider._cancelled)
        release.set()
        await until(lambda: not provider._tool_inflight)
        assert not outputs.effects
        assert not any("toolResponse" in m for m in socket.sent)


def test_final_writer_clamp_reports_final_held_view_once(monkeypatch):
    import loopy.motion.motion as reachy_motion

    m = make_motion()
    receipts = []
    m.view_listener = lambda e, r: receipts.append(r)
    effect = Effect(
        "limited", Scope(1, 0), Source.PRIMARY, Channel.MOTION, "move_view", m.now + 20
    )
    result = m.move_view(20, 0, effect)
    assert not result["clamped"]
    original = reachy_motion.pose_clamp

    def reduced_clearance(*args, **kwargs):
        r, p, y, x, yy, z = original(*args, **kwargs)
        return r, p, max(-5, y), x, yy, z

    monkeypatch.setattr(reachy_motion, "pose_clamp", reduced_clearance)
    for _ in range(400):
        m.step(m.now + 0.02, 0.02)
    assert len(receipts) == 1
    assert receipts[0]["reason"] == "writer_clearance_limit"
    assert receipts[0]["physical_completion"] == "unconfirmed"
    assert receipts[0]["accepted"] == pytest.approx(
        camera_delta(Pose(), m.pose), abs=0.01
    )
    assert receipts[0]["accepted"]["horizontal"] < result["accepted"]["horizontal"]
    assert "Requested" in receipts[0]["result"]
    assert m.view_status()["last_move"] == receipts[0]


def test_cancelled_replacement_does_not_resume_superseded_view():
    m = make_motion()
    first = Effect(
        "first", Scope(1, 0), Source.PRIMARY, Channel.MOTION, "move_view", m.now + 20
    )
    second = replace(first, id="second")
    m.move_view(40, 0, first)
    for _ in range(40):
        m.step(m.now + 0.02, 0.02)
    cancelled_at = m.pose.yaw
    speed = abs(m.vel.yaw)
    stopping_distance = speed**2 / (2 * m.BRAKE['yaw']) + speed * .02
    m.move_view(-10, 0, second)
    m.effect_permitted = lambda e: e.id != "second"
    for _ in range(200):
        m.step(m.now + 0.02, 0.02)
    assert m._view_effect is None
    # A faster approach travels farther while braking, but cannot resume the
    # original 40-degree destination after the replacement is revoked.
    assert abs(m.pose.yaw - cancelled_at) <= stopping_distance + .05
    assert abs(m.pose.yaw) < 40 - .1
    held = m.pose
    for _ in range(100):
        m.step(m.now + 0.02, 0.02)
    assert m.pose == held


@pytest.mark.parametrize(
    "value", [True, None, "15", float("nan"), float("inf"), 71, -71]
)
async def test_provider_rejects_invalid_view_values(value):
    from loopy.providers.gemini_runtime import _Call
    from tests.test_gemini_runtime import rig

    async with rig() as (runtime, provider, _, outputs, _):
        result = provider._tool_result(
            _Call(
                "invalid",
                "move_view",
                {"horizontal": value, "vertical": 0},
                runtime.snapshot.scope,
            )
        )
        assert result["status"] == "rejected"
        assert not outputs.effects


async def test_old_gesture_tools_cannot_move_robot():
    from loopy.providers.gemini_runtime import _Call
    from tests.test_gemini_runtime import rig

    async with rig() as (runtime, provider, _, outputs, _):
        result = provider._tool_result(
            _Call(
                "old",
                "robot_motion",
                {"action": "nod", "value": 15},
                runtime.snapshot.scope,
            )
        )
        assert "Unknown tool" in result["result"]
        assert not outputs.effects


def test_new_move_is_relative_to_current_view_and_cancellation_brakes():
    m = make_motion()
    move(m, 20, 0)
    origin = m.pose
    result = move(m, 10, 0)
    assert camera_delta(origin, m.pose) == pytest.approx(result["accepted"], abs=0.1)
    effect = Effect(
        "cancel", Scope(1, 0), Source.PRIMARY, Channel.MOTION, "move_view", m.now + 20
    )
    m.move_view(-40, 0, effect)
    for _ in range(20):
        m.step(m.now + 0.02, 0.02)
    m.effect_permitted = lambda e: False
    m.revoke_invalid_effects()
    for _ in range(150):
        m.step(m.now + 0.02, 0.02)
    stopped = m.pose
    for _ in range(100):
        m.step(m.now + 0.02, 0.02)
    assert m.pose == stopped
    assert m._view_effect is None


def test_valence_styles_automatic_reactions_without_changing_their_meaning():
    from loopy.contracts.embodiment import style_performance

    assert style_performance("play", Emotion("anger", -0.8)) == "still"
    assert style_performance("amused", Emotion("surprise", -0.5)) == "reflect"
    assert style_performance("play", Emotion("joy", 0.8)) == "play"
    assert style_performance("acknowledge", Emotion("anger", -0.8)) == "acknowledge"
    assert style_performance("support", Emotion("joy", 0.8)) == "support"

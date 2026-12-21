"""Ordered model-authored movement with real geometry and the sole writer; no robot I/O."""

from dataclasses import replace

import pytest

from loopy.contracts.embodiment import Emotion, valid_body_args
from loopy.motion.body import Pose
from loopy.motion.view import camera_delta, plan_sequence
from loopy.runtime.runtime import Channel, Effect, Scope, Source
from tests.test_embodiment import clear, make_motion

NOD = [{"horizontal": 0, "vertical": v} for v in (10, -20, 20, -10)]


@pytest.mark.parametrize("origin", [Pose(), Pose(roll=6, yaw=-10, pitch=3)])
def test_nod_has_ordered_extrema_and_returns_to_start(origin):
    plan = plan_sequence(origin, NOD, clear)
    assert plan.fraction == 1
    for leg, vertical in zip(plan.legs, (10, -10, 10, 0), strict=True):
        assert camera_delta(origin, leg.target) == pytest.approx(
            {"horizontal": 0, "vertical": vertical}
        )
    assert plan.legs[-1].target == origin
    assert plan.result()["accepted"] == NOD


def test_clamp_scales_whole_sequence_without_return_drift():
    origin = Pose(pitch=-12)
    plan = plan_sequence(origin, NOD, clear)
    assert 0 < plan.fraction < 1
    assert plan.result()["clamped"]
    assert plan.legs[-1].target == origin
    assert sum(m["vertical"] for m in plan.result()["accepted"]) == pytest.approx(0)
    assert (
        "Requested" in plan.result()["result"]
        and "available" in plan.result()["result"]
    )


def test_cumulative_travel_and_duration_are_bounded_with_torso_return():
    moves = [{"horizontal": h, "vertical": 0} for h in (70, -70) * 4]
    plan = plan_sequence(Pose(), moves, clear)
    assert 0 < plan.fraction < 1
    assert plan.seconds <= 20
    assert plan.legs[-1].target == Pose()
    assert any(abs(leg.target.body) > 0 for leg in plan.legs)
    cumulative = [{"horizontal": 70, "vertical": 0}] * 2
    other = plan_sequence(Pose(), cumulative, clear)
    assert other.fraction <= 0.5


@pytest.mark.parametrize(
    "moves",
    [
        [],
        NOD * 3,
        {},
        None,
        ["Y+10"],
        [{"horizontal": 0, "vertical": True}],
        [{"horizontal": 0, "vertical": float("nan")}],
        [{"horizontal": 0, "vertical": 31}],
        [{"vertical": 10}],
        [{"horizontal": 0, "vertical": 10, "duration": 1}],
    ],
)
def test_invalid_arrays_are_rejected_whole(moves):
    assert not valid_body_args("queue_moves", {"moves": moves})
    with pytest.raises(ValueError):
        plan_sequence(Pose(), moves, clear)


def queue(m, moves=NOD, ident="nod"):
    effect = Effect(
        ident, Scope(1, 0), Source.PRIMARY, Channel.MOTION, "queue_moves", m.now + 30
    )
    return effect, m.queue_moves(moves, effect)


def test_writer_visits_all_nod_legs_and_holds_final_view():
    m = make_motion()
    m.expression.mood.set_emotion(Emotion("joy", 0.7))
    _, result = queue(m)
    extrema = []
    previous = 0
    for _ in range(400):
        m.step(m.now + 0.02, 0.02)
        if m._view_completed > previous:
            extrema.append(camera_delta(Pose(), m.pose)["vertical"])
            previous = m._view_completed
    assert extrema == pytest.approx([10, -10, 10, 0], abs=0.01)
    assert m.view_status()["held"] and not m.view_status()["moving"]
    assert m.view_status()["queued_moves_remaining"] == 0
    assert m.expression.mood.emotion == Emotion("joy", 0.7)
    assert result["physical_completion"] == "unconfirmed"


@pytest.mark.parametrize("dt", [.01, .02, .033, .04])
def test_refined_nod_reversal_replays_history_and_finishes_at_start(dt):
    import copy
    from dataclasses import asdict

    from loopy.motion.reach import WriterCheck

    # Recorded 2026-10-18 nod: the old frozen-history plan completed two legs,
    # then clipped the second upward swing after the yaw envelope widened.
    origin = Pose(roll=.3068391246, pitch=-7.5068981951, yaw=5.9698933088)
    m = make_motion()
    m.pose = origin
    m.reach = WriterCheck('refined')
    m.reach.now = m.now
    m.reach.commit(asdict(origin), m.now)
    m.expression.current_gaze = (origin.yaw, origin.pitch)
    m.expression.current_pose = m._authored_offsets()
    before = copy.deepcopy(m.reach.servo.__dict__)
    corrections = []
    m.view_listener = lambda _effect, result: corrections.append(result)
    _, result = queue(m)
    assert m.reach.servo.__dict__ == before  # Planning must never advance live history.
    assert 0.7 < result['scale'] < 0.78
    extrema = []
    previous = 0
    for _ in range(round(8 / dt)):
        m.step(m.now + dt, dt)
        if m._view_completed > previous:
            extrema.append(camera_delta(origin, m.pose)['vertical'])
            previous = m._view_completed
    amplitude = result['accepted'][0]['vertical']
    assert extrema == pytest.approx([amplitude, -amplitude, amplitude, 0], abs=.01)
    assert not corrections
    assert m.pose.body == pytest.approx(origin.body)
    assert not m.view_status()['moving']


@pytest.mark.parametrize("action", ["cancel", "sleep", "replace"])
def test_sequence_tail_does_not_survive_cancellation_sleep_or_replacement(action):
    m = make_motion()
    effect, _ = queue(m)
    for _ in range(60):
        m.step(m.now + 0.02, 0.02)
    if action == "cancel":
        m.effect_permitted = lambda e: False
        m.revoke_invalid_effects()
    elif action == "sleep":
        m.wind_down()
    else:
        replacement_origin = m.pose
        m.move_view(15, 0, replace(effect, id="replacement", value="move_view"))
    for _ in range(500):
        m.step(m.now + 0.02, 0.02)
    assert not m._view_tail
    assert m._view_effect is None
    if action == "replace":
        assert camera_delta(replacement_origin, m.pose) == pytest.approx(
            {"horizontal": 15, "vertical": 0}, abs=0.1
        )
    if action == "sleep":
        assert not m.view_status()["held"]
    else:
        held = m.pose
        for _ in range(100):
            m.step(m.now + 0.02, 0.02)
        assert m.pose == held


def test_final_writer_clearance_stops_tail_and_reports_once(monkeypatch):
    import loopy.motion.motion as reachy_motion

    m = make_motion()
    _, _ = queue(m)
    receipts = []
    m.view_listener = lambda effect, result: receipts.append((effect, result))
    original = reachy_motion.pose_clamp

    def tighter(*args, **kwargs):
        r, p, y, x, yy, z = original(*args, **kwargs)
        return r, max(-3, p), y, x, yy, z

    monkeypatch.setattr(reachy_motion, "pose_clamp", tighter)
    for _ in range(400):
        m.step(m.now + 0.02, 0.02)
    assert not m._view_tail and m._view_effect is None
    assert len(receipts) == 1
    effect, result = receipts[0]
    assert effect.value == "queue_moves"
    assert result["stopped_during_move"] == 1 and result["cancelled_tail"] == 3
    assert "unfinished steps cancelled" in result["result"]
    assert result["commanded_from_start"] == pytest.approx(
        camera_delta(Pose(), m.pose), abs=0.01
    )


async def test_array_round_trips_as_one_tool_call_and_one_result():
    from tests.test_gemini_runtime import rig, until

    seen = []
    async with rig(
        on_observation=lambda kind, **values: seen.append((kind, values))
    ) as (_, _, socket, outputs, _):
        socket.push(
            {
                "toolCall": {
                    "functionCalls": [
                        {"id": "one-nod", "name": "queue_moves", "args": {"moves": NOD}}
                    ]
                }
            }
        )
        await until(lambda: any("toolResponse" in m for m in socket.sent))
        assert len(outputs.effects) == 1
        assert outputs.effects[0].value == "queue_moves"
        result = next(
            m["toolResponse"]["functionResponses"][0]
            for m in socket.sent
            if "toolResponse" in m
        )
        assert result["id"] == "one-nod" and result["name"] == "queue_moves"
        assert sum(kind == "body_tool_result" for kind, _ in seen) == 1


@pytest.mark.parametrize('model', ['worst', 'refined'])
async def test_outputs_plan_and_admit_one_sequence_with_duplicate_protection(model):
    from dataclasses import asdict

    from loopy.motion.reach import WriterCheck
    from tests.test_outputs import proposal, rig

    async with rig(playback=False) as (runtime, outputs, _, motion, _):
        if model == 'refined':
            motion.pose = Pose(roll=.3068391246, pitch=-7.5068981951, yaw=5.9698933088)
            motion.reach = WriterCheck(model)
            motion.reach.now = motion.now
            motion.reach.commit(asdict(motion.pose), motion.now)
        effect = proposal(runtime, "nod-sequence", Channel.MOTION, "queue_moves")
        prepared = await outputs.prepare_view({"moves": NOD})
        if model == 'refined':
            assert .7 < prepared.fraction < .768  # Frozen-history planning was .7717.
        result = outputs.body_tool(effect, {"moves": NOD}, prepared=prepared)
        assert result["status"] == "queued"
        assert len(result["accepted"]) == 4
        assert outputs.body_tool(effect, {"moves": NOD}, prepared=prepared) == result
        assert motion.intents.qsize() == 1
        runtime.revoke_effect(effect.id)
        motion.step(motion.now + 0.02, 0.02)
        assert not motion.view_status()["held"]

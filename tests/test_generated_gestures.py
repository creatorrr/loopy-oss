"""Opt-in controller contract and playback admission."""
import asyncio
import time
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.body import Pose
from loopy.motion.generated import GeneratedGestures, measured_pose, prepare_clip
from loopy.motion.reach import WriterCheck
from loopy.perception.fusion import GESTURE_SYSTEM, heartbeat_parts
from loopy.prompts import SessionCaps, compose_gemini
from loopy.providers.er import ErConfig, setup_message
from loopy.runtime.arguments import parser, validate_args


def test_gesture_ownership_requires_paid_er_simulator_and_changes_both_prompts():
    for flags in ([], ["--mode", "simulator"]):
        with pytest.raises(ValueError):
            validate_args(parser().parse_args(["--er-gestures", *flags]))
    args = parser().parse_args(["--er-gestures", "--mode", "simulator", "--er-paid-tier"])
    validate_args(args)
    assert (args.er, args.behavior, args.no_face_tracking) == ("on", "off", True)
    for enabled in (False, True):
        setup = setup_message(ErConfig(paid_tier=True, gestures=enabled), None)["setup"]
        names = {tool["name"] for tool in setup["tools"][0]["functionDeclarations"]}
        assert ("perform_gesture" in names) == enabled
        assert (GESTURE_SYSTEM in setup["systemInstruction"]["parts"][0]["text"]) == enabled
        live = compose_gemini(SessionCaps(er_gestures=enabled))
        assert ("queue_moves" in str(live.tools)) != enabled
        assert ("gesture" in heartbeat_parts([], body="still", gestures=enabled)[-1]["text"]) == enabled


def clip_data(translations):
    frames = []
    for x in translations:
        matrix = np.eye(4)
        matrix[0, 3] = x
        frames.append(dict(head=matrix.tolist(), antennas=[0., 0.], body_yaw=0.))
    return dict(time=(np.arange(len(frames)) / 25).tolist(), set_target_data=frames, description="test")


def test_preflight_rejects_interior_spike_and_invalid_measurement():
    origin = Pose()
    reach = WriterCheck("worst")
    reach.reset(asdict(origin), 0.)
    assert prepare_clip(clip_data([0.] * 30), origin, reach).spec.library == "generated"
    with pytest.raises(ValueError, match="pose_or_rate_limit"):
        prepare_clip(clip_data([0.] * 15 + [.1] + [0.] * 14), origin, reach)
    with pytest.raises(KeyError):
        measured_pose({})


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["superseded", "pose_changed", "generation_failed", "angle_constraint_lost"])
async def test_delayed_results_never_start_after_loss_of_ownership(outcome):
    started = asyncio.Event()
    release = asyncio.Event()
    async def generate(instruction, pose):
        started.set()
        await release.wait()
        if outcome == "generation_failed":
            raise RuntimeError("failed")
        return dict(move=clip_data([0.] * 30), intent={"gesture": "nod"}, generation_s=.2)

    revocations, states = [], []
    origin = Pose()
    runtime = SimpleNamespace(revoke_effect=lambda *args, **kw: revocations.append(args))
    motion = SimpleNamespace(braking=False, pose=origin, reach=WriterCheck("worst"))
    host = SimpleNamespace(runtime=runtime, motion=motion)
    state = {"head_pose": dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0.),
             "body_yaw": 0., "antennas_position": [0., 0.], "control_mode": "enabled"}
    gestures = GeneratedGestures(SimpleNamespace(generate=generate), lambda: state, host,
                                 lambda effect, status, details: states.append((status, details)))
    words = "Turn your head by 20 degrees." if outcome == "angle_constraint_lost" else ""
    gestures.submit(SimpleNamespace(start_before=time.monotonic()+5, id="one", scope=1), "nod", user_words=words)
    await asyncio.wait_for(started.wait(), 1)
    if outcome == "superseded":
        gestures.cancel(outcome)
    if outcome == "pose_changed":
        state["body_yaw"] = .3
    release.set()
    await asyncio.gather(gestures.task, return_exceptions=True)
    assert gestures.effect is None
    if outcome == "superseded":
        assert revocations and states[-1][0] == outcome
    elif outcome in {"pose_changed", "angle_constraint_lost"}:
        assert states[-1] == ("rejected", {"reason": outcome})
        assert gestures.last_gesture == "nod"
    else:
        assert states[-1][0] == "unavailable"


def test_visual_heartbeat_only_suppresses_unchanged_scene():
    from loopy.providers.er import same_scene
    scene = np.zeros((18, 32, 3), dtype=np.int16)
    assert same_scene(scene + 1, scene)
    appeared = scene.copy()
    appeared[5:8, 3:7, 2] = 150
    assert not same_scene(appeared, scene)

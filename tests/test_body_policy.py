"""The simulator body-policy boundary and its multimodal observation contract."""

import asyncio
import io
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.embodiment import valid_body_args
from loopy.contracts.observations import AudioObservation, VideoObservation
from loopy.contracts.playback_words import MarkedPlayback
from loopy.motion.body import Pose
from loopy.motion.body_policy import BodyPolicy, PolicyWorker, decode_plan, empty_plan
from loopy.motion.motion import Motion
from loopy.perception.attention import Candidate, Observation
from loopy.prompts import SessionCaps, compose_gemini
from loopy.runtime.arguments import parser, validate_args
from loopy.runtime.runtime import Scope


def turn():
    action = empty_plan()
    action["count"] = 1
    action["axes"][0][0] = 1
    action["target"][0][0] = 0.2
    action["seconds"][0] = [0.20, 0.04]
    return action


@pytest.mark.asyncio
async def test_cancelled_worker_reply_cannot_satisfy_a_later_request(tmp_path):
    worker = PolicyWorker(tmp_path)
    reader = asyncio.StreamReader()
    written = asyncio.Queue()

    class Writer:
        def write(self, message):
            size, = struct.unpack(">I", message[:4])
            assert size == len(message) - 4
            with np.load(io.BytesIO(message[4:])) as data:
                written.put_nowait(json.loads(str(data["metadata"])))

        async def drain(self):
            pass

    worker.process = SimpleNamespace(stdin=Writer(), stdout=reader)
    first = asyncio.create_task(worker.classify_user("Tilt right"))
    old = await written.get()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    second = asyncio.create_task(worker.classify_user("Hold still"))
    current = await written.get()
    for request, label in [(old, "right"), (current, "hold")]:
        body = {"body_request_id": request["body_request_id"], "result": {"spoken_control": label}}
        reader.feed_data((json.dumps(body) + "\n").encode())
    assert await second == "hold"
    assert worker.discarded_replies == 1


def test_live_tool_matches_controller():
    for selected, expected in (
        (False, {"move_view", "queue_moves", "set_emotion"}),
        (True, {"direct_body"}),
    ):
        prompt = compose_gemini(SessionCaps(gemma_body=selected))
        tools = {
            fn["name"] for g in prompt.tools for fn in g.get("functionDeclarations", [])
        }
        assert tools == expected
    assert valid_body_args(
        "direct_body", {"instruction": "Follow the red car.", "affect": "curious"}
    )
    assert not valid_body_args("direct_body", {"instruction": "", "affect": "curious"})


def test_controller_selection_requires_live_and_explicit_hardware_target():
    p = parser()
    for opts in (
        [],
        ["--mode", "local"],
        ["--mode", "simulator", "--er-only"],
        ["--mode", "simulator", "--host", "remote"],
        ["--mode", "simulator", "--no-motion"],
    ):
        with pytest.raises(ValueError):
            validate_args(p.parse_args(["--body-controller", "gemma", *opts]))
    physical = p.parse_args(["--mode", "network", "--host", "reachy-mini.local", "--body-checkpoint", "v48", "--body-controller", "gemma"])
    validate_args(physical)
    assert physical.no_face_tracking and physical.behavior == "off"
    args = p.parse_args(["--mode", "simulator", "--body-controller", "gemma"])
    validate_args(args)
    assert args.no_face_tracking and args.behavior == "off" and not args.er_only
    assert args.hud == "off" and not args.body_hud
    with pytest.raises(ValueError, match="--body-hud requires"):
        validate_args(p.parse_args(["--mode", "simulator", "--body-hud"]))
    with pytest.raises(ValueError, match="--body-camera-fps requires"):
        validate_args(p.parse_args(["--mode", "simulator", "--body-camera-fps", "4"]))
    args = p.parse_args(["--mode", "simulator", "--body-controller", "gemma", "--body-camera-fps", "1"])
    validate_args(args)
    assert args.body_camera_fps == 1
    assert args.body_camera_lag == .36
    with pytest.raises(ValueError, match="--body-camera-lag"):
        validate_args(p.parse_args(["--mode", "simulator", "--body-controller", "gemma", "--body-camera-lag", "nan"]))
    for extra, expected in (([], "preview"), (["--hud", "on"], "on")):
        args = p.parse_args(["--mode", "simulator", "--body-controller", "gemma", "--body-hud", *extra])
        validate_args(args)
        assert args.hud == expected


def test_body_dashboard_matches_lifecycle_and_age():
    host = SimpleNamespace(hub=SimpleNamespace(hud_video=None), clock=lambda: 10.)
    policy = BodyPolicy(host, None, Pose, hud=True)
    frame = np.zeros((180, 320, 3), np.uint8)
    policy.frames.append((9., frame, (0.,) * 9))
    assert "hud_jpeg" not in policy.observation(10.)
    for stamp, rect, expected in (
        (8.75, (0, 0, 320, 180), False),
        (9.5, None, False),
        (9.5, (0, 0, 320, 180), True),
        (10.5, (0, 0, 320, 180), False),
    ):
        host.hub.hud_video = VideoObservation(1, b"raw", stamp, stamp, "receipt_estimate",
                                              live_jpeg=b"HUD", camera_rect=rect)
        obs = policy.observation(10.)
        assert ("hud_jpeg" in obs) is expected
        if expected:
            assert obs["hud_age"] == .5 and obs["hud_jpeg"] == b"HUD"
        assert obs["rgb"].shape == (6, 180, 320, 3)
    host.hub.hud_video = VideoObservation(1, b"raw", 9., 9., "receipt_estimate",
                                          live_jpeg=b"HUD", camera_rect=(0, 0, 320, 180))
    assert "hud_jpeg" not in policy.observation(11.)


@pytest.mark.parametrize("fps, recent", [(1, [2., 3., 4., 5.]), (4, [4.25, 4.5, 4.75, 5.])])
def test_conversation_camera_rate_keeps_images_and_poses_together(fps, recent):
    host = SimpleNamespace(clock=lambda: 0., outputs=SimpleNamespace(motion_ready=True))
    policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose, camera_fps=fps)
    frame = np.zeros((180, 320, 3), np.uint8)
    for index in range(41):
        frame.fill(index)
        stamp = index / 8
        policy.offer_frame(frame, stamp, SimpleNamespace(values=(stamp,) * 9))
        if index == 0:
            assert policy.observation(stamp)["exposure"] == [-1.] * 5 + [0.]
    obs = policy.observation(5.)
    assert obs["exposure"][-4:] == recent and obs["exposure"][0] == 0.
    assert obs["rgb"][:, 0, 0, 0].tolist() == [int(t * 8) for t in obs["exposure"]]
    assert [pose[0] for pose in obs["poses"]] == obs["exposure"]
    assert len(policy.frames) == 5 * fps + 1


def test_visual_checkpoint_samples_jittered_four_fps_and_skips_missed_slots():
    host = SimpleNamespace(clock=lambda: 0., outputs=SimpleNamespace(motion_ready=True))
    visual = SimpleNamespace(uses_conversation=True, uses_visual_interest=True)
    assert BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose).camera_fps == 1
    assert BodyPolicy(host, visual, Pose, camera_fps=1).camera_fps == 1
    policy = BodyPolicy(host, visual, Pose)
    frame = np.zeros((180, 320, 3), np.uint8)
    for stamp in [0., .13, .253, .38, .492, .62, .75, 3.021, 3.04, 3.25]:
        policy.offer_frame(frame, stamp, None)
    assert [f[0] for f in policy.frames] == [0., .253, .492, .75, 3.021, 3.25]


def test_plan_bounds_and_hold():
    measured = Pose(pitch=4)
    samples, feedback = decode_plan(turn(), measured, measured)
    assert len(samples) == 13 and samples[0] == measured
    assert samples[-1].yaw > 0 and samples[-1].pitch == 4
    assert feedback["axes"][0] == [1, 0, 0, 0, 0, 0, 0]
    assert decode_plan(empty_plan(), measured, measured) is None
    for key, value in [
        ("target", np.full((4, 7), np.nan)),
        ("seconds", [[2.0, 1.0]] * 4),
        ("count", 5),
    ]:
        with pytest.raises(ValueError):
            decode_plan(dict(turn(), **{key: value}), measured, measured)


@pytest.mark.asyncio
async def test_live_inputs_and_revocation_while_predicting():
    scope = Scope(1, 0)
    now = [10.0]
    gate = asyncio.Event()
    seen = []

    async def predict(obs):
        seen.append(obs)
        await gate.wait()
        return turn()

    motion = Motion(track=False)
    motion._permits = lambda effect: True
    host = SimpleNamespace(
        clock=lambda: now[0],
        outputs=SimpleNamespace(motion_ready=True),
        motion=motion,
        runtime=SimpleNamespace(
            is_current=lambda s: s == scope, snapshot=SimpleNamespace(scope=scope)
        ),
    )
    policy = BodyPolicy(host, SimpleNamespace(predict=predict), lambda: Pose(pitch=3))
    motion.body_policy = policy
    frame = np.full((180, 320, 3), [0, 0, 255], np.uint8)
    for i in range(8):
        policy.offer_frame(frame, now[0] - (7 - i) * 0.25, None)
    pcm = np.full(320, 16384, dtype="<i2").tobytes()
    policy.offer_audio(AudioObservation(1, pcm, now[0], now[0], "receipt_estimate"))

    def direct(text):
        policy.direct(
            SimpleNamespace(scope=scope), dict(instruction=text, affect="curious")
        )

    direct("Follow the red car.")
    first = asyncio.create_task(policy.decide())
    await asyncio.sleep(0)
    assert seen[0]["instruction"] == "Follow the red car."
    np.testing.assert_array_equal(seen[0]["rgb"][-1, 0, 0], [255, 0, 0])
    assert len(seen[0]["exposure"]) == 6 and len(set(seen[0]["exposure"])) == 6
    assert seen[0]["state"][1] == 3 and all(p[1] == 3 for p in seen[0]["poses"])
    assert np.all(seen[0]["audio"][-320:] == 0.5)
    assert not np.any(seen[0]["audio"][:-320])
    direct("Watch the other car.")
    gate.set()
    await first
    assert not policy.samples and policy.discarded == 1
    await policy.decide()
    assert policy.admitted == 1 and policy.sample(now[0] + 0.24, Pose()).yaw > 0
    motion.revoke_outputs()
    assert policy.sample(now[0], Pose()) == Pose() and not policy.samples
    assert not policy.frames and not policy.audio
    await policy.decide()
    assert len(seen) == 2
    # Revocation drops the gesture and buffered media. Fresh media in the same
    # awake session should still reach the policy.
    policy.offer_frame(frame, now[0], None)
    await policy.decide()
    assert seen[-1]["instruction"] == "Rest quietly." and policy.effect is None
    assert policy.active()


@pytest.mark.asyncio
async def test_expired_directive_and_barge_in_resume_with_fresh_observations():
    now = [2.0]
    snapshot = SimpleNamespace(scope=Scope(1, 0))
    seen = []

    async def predict(obs):
        seen.append(obs["instruction"])
        return empty_plan()

    host = SimpleNamespace(
        clock=lambda: now[0],
        outputs=SimpleNamespace(motion_ready=True),
        motion=SimpleNamespace(
            pose=Pose(), _permits=lambda effect: now[0] < effect.expires
        ),
        runtime=SimpleNamespace(
            snapshot=snapshot, is_current=lambda s: s == snapshot.scope
        ),
    )
    policy = BodyPolicy(host, SimpleNamespace(predict=predict), Pose)
    frame = np.zeros((180, 320, 3), np.uint8)
    policy.direct(
        SimpleNamespace(scope=snapshot.scope, expires=2.5),
        dict(instruction="Tilt your head.", affect="calm"),
    )
    policy.offer_frame(frame, now[0], None)
    await policy.decide()
    for scope in (Scope(1, 0), Scope(1, 1)):
        now[0] += 1
        snapshot.scope = scope
        await policy.decide()
        assert policy.active() and policy.scope == scope and not policy.frames
        policy.offer_frame(frame, now[0], None)
        await policy.decide()
    assert seen == ["Tilt your head.", "Rest quietly.", "Rest quietly."]
    assert policy.status()["continue_decisions"] == 3


def test_numeric_direction_distinguishes_centered_speech_silence_and_missing_readings():
    now = [10.0]
    host = SimpleNamespace(clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True))
    policy = BodyPolicy(host, SimpleNamespace(uses_direction=True), Pose)
    policy.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    def cue():
        return policy.observation(now[0])["sound_direction"]

    assert cue() == [0, 0, 0, 0]
    policy.offer_direction(30, True)
    assert cue() == pytest.approx([1, 1, 0.5, 0])
    policy.offer_direction(0, True)
    assert cue() == [1, 1, 0, 0]
    policy.offer_direction(60, False)
    assert cue() == [1, 0, 0, 0]
    now[0] += .5
    assert cue() == [0, 0, 0, 0]
    policy.offer_direction(float("nan"), True)
    assert cue() == [0, 0, 0, 0]


def test_conversational_policy_decodes_translations_and_honors_playback_interrupts():
    from loopy.motion.pose_goals import ConversationalGoals

    now = [20.0]
    host = SimpleNamespace(clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True))
    policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose)
    policy.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    action = empty_plan(9)
    action["count"] = 1
    action["axes"][0][7] = 1
    action["target"][0][7] = -.2
    action["seconds"][0][0] = .32
    samples, feedback = decode_plan(action, Pose(), Pose(), ConversationalGoals)
    assert samples[-1].x == pytest.approx(-.2 * ConversationalGoals.limits["forward_mm"] / 1000)
    assert feedback["axes"] == action["axes"]
    with pytest.raises(ValueError):
        decode_plan(action, Pose(), Pose())
    policy.offer_playback(np.full(480, .4, np.float32), now[0]+.1)
    obs = policy.observation(now[0])
    assert not np.any(obs["audio"])
    assert obs["preview"] == pytest.approx(.12)
    assert obs["own_audio"][-160] == pytest.approx(.4, abs=.002)
    policy.interrupt_playback()
    assert not policy.observation(now[0])["own_audio"].any()
    assert obs["playback_cut_age"] == -1
    assert policy.observation(now[0] + .15)["playback_cut_age"] == pytest.approx(.15)
    assert policy.observation(now[0] + 2.01)["playback_cut_age"] == -1
    policy.direct(SimpleNamespace(scope=Scope(1,0)), dict(instruction="Keep still.", affect="curious", exploration=.15))
    assert policy.observation(now[0])["modes"][-1] == .15


def test_motion_notes_report_measured_excursions_and_expire_in_scope():
    notes = []
    host = SimpleNamespace(clock=lambda: 1., outputs=SimpleNamespace(motion_ready=True),
                           provider=SimpleNamespace(enqueue_context=lambda text, **kwargs: notes.append((text,kwargs))))
    policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose)
    level = [0.] * 9
    policy.report_motion(0, level)
    policy.report_motion(1, [0.,8.,*level[2:]])
    policy.report_motion(3, level)
    assert len(notes)==1 and "pitch spanned 8°" in notes[0][0]
    assert notes[0][1]["response"] is False and notes[0][1]["expires_at"] == 7
    policy.report_motion(6, level)
    assert len(notes)==1


def test_conversation_modes_are_bounded_and_only_advertised_with_the_new_checkpoint():
    args = dict(instruction="Listen.",affect="curious")
    assert valid_body_args("direct_body",{**args,"valence":-.5,"arousal":.5,"exploration":1})
    assert valid_body_args("direct_body", {**args, "hold_across_interruptions": True})
    assert not valid_body_args("direct_body", {**args, "hold_across_interruptions": 1})
    for name,value in (("arousal",-.1),("exploration",1.1),("valence",True)):
        assert not valid_body_args("direct_body",{**args,name:value})
    for enabled in (False, True):
        prompt = compose_gemini(SessionCaps(gemma_body=True,conversational_body=enabled))
        properties = next(fn for group in prompt.tools for fn in group.get("functionDeclarations",[])
                          if fn["name"]=="direct_body")["parameters"]["properties"]
        assert "valence" not in properties
        state = [fn for group in prompt.tools for fn in group.get("functionDeclarations", [])
                 if fn["name"] == "set_body_state"]
        assert bool(state) is enabled
        if state:
            assert set(state[0]["parameters"]["properties"]) == {"affect", "valence", "arousal", "exploration"}
        assert ("hold_across_interruptions" in properties) is enabled


@pytest.mark.asyncio
@pytest.mark.parametrize("cut,discarded", [(0.01, 1), (0.30, 0)])
async def test_inflight_decision_uses_actual_playback_prefix(cut, discarded):
    now = [1.0]
    scope = Scope(1, 0)
    gate = asyncio.Event()
    async def predict(obs):
        assert obs["preview"] > .1
        await gate.wait()
        return empty_plan(9)
    host = SimpleNamespace(clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True),
                           motion=SimpleNamespace(pose=Pose()), runtime=SimpleNamespace(
                               snapshot=SimpleNamespace(scope=scope), is_current=lambda s:s==scope))
    policy = BodyPolicy(host,SimpleNamespace(uses_conversation=True,predict=predict),Pose)
    policy.offer_frame(np.zeros((180,320,3),np.uint8),now[0],None)
    policy.offer_playback(np.ones(480,np.float32),now[0]+.12)
    job = asyncio.create_task(policy.decide())
    await asyncio.sleep(0)
    now[0] += cut
    policy.interrupt_playback()
    gate.set()
    await job
    assert policy.discarded == discarded
    assert policy.continued == 1-discarded


def test_playback_words_wait_for_scheduled_samples_and_do_not_cross_turns():
    marked = MarkedPlayback()
    marked.receive("a", 960)
    marked.words("a", "I agree")
    marked.schedule("a", 12.0, 480)
    assert marked.observation(11.99) == {}
    assert marked.observation(12.01)["playback_words"] == ""
    assert marked.observation(12.04) == {"playback_words_tail": True}
    marked.schedule("a", 12.1, 480)
    marked.receive("a", 960)
    marked.words("a", "I agree completely")
    assert marked.observation(12.11)["playback_words"] == "I agree"
    marked.mark("a")
    assert marked.observation(12.11)["playback_gesture_done"]
    marked.schedule("b", 12.12, 480)
    assert marked.observation(12.125)["playback_words"] == ""
    assert not marked.observation(12.125)["playback_gesture_done"]
    marked.interrupt(12.13)
    assert marked.observation(12.14) == {"playback_words_tail": True}
    assert marked.observation(14.15) == {}
    marked.clear()
    assert marked.observation(12.125) == {}


def test_spoken_clause_uses_only_its_audible_words_and_can_change_gesture():
    marked = MarkedPlayback(phrases=True)
    marked.receive("a", 960)
    marked.words("a", "Yes, I can.")
    marked.schedule("a", 10, 24000)
    marked.mark("a", 0, "nod")
    marked.receive("a", 23040)
    marked.words("a", "Yes, I can. No,")
    marked.receive("a", 4800)
    marked.words("a", "Yes, I can. No, leave that one.")
    assert marked.observation(10.40)["playback_gesture_done"]
    obs = marked.observation(10.61)
    assert obs["playback_phrase"] == len("Yes, I can. ")
    assert obs["playback_words"] == "No, leave that one."
    assert obs["playback_phrase_age"] == pytest.approx(.11)
    assert obs["playback_previous_gesture"] == "nod"
    assert not obs["playback_gesture_done"]
    marked.mark("a", obs["playback_phrase"], "shake")
    assert marked.observation(10.62)["playback_gesture_done"]
    marked.interrupt(10.63)
    assert marked.observation(10.64) == {"playback_words_tail": True}


@pytest.mark.parametrize(("text", "remaining"), [
    ('The postcard says, “Wow! I love it.” The stamp is blue.', 'The stamp is blue.'),
    ('The postcard says, “Wow! I love it.', 'The postcard says, “Wow! I love it.'),
    ('The postcard says wow! I love it.', 'The postcard says wow! I love it.'),
    ("Please ask Dr. Adams.", "Please ask Dr. Adams."),
    ("I was thrilled, but now I am unsure.", "but now I am unsure."),
])
def test_spoken_quotation_and_abbreviation_boundaries(text, remaining):
    from loopy.contracts.playback_words import phrase_start

    assert text[phrase_start(text):] == remaining


@pytest.mark.asyncio
@pytest.mark.parametrize("reserved", [False, True])
async def test_slow_decision_for_changed_or_reserved_spoken_clause_is_discarded(reserved):
    now = [11.2]
    scope = Scope(1, 0)
    gate = asyncio.Event()

    async def predict(obs):
        assert obs["playback_words"] == "Yes."
        await gate.wait()
        return dict(empty_plan(9), playback_turn="a", playback_phrase=0, playback_gesture="nod")

    host = SimpleNamespace(clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True),
                           motion=SimpleNamespace(pose=Pose()), runtime=SimpleNamespace(
                               snapshot=SimpleNamespace(scope=scope), is_current=lambda s:s==scope))
    policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True, uses_words=True,
                        uses_phrases=True, predict=predict), Pose)
    policy.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    policy.marked_playback.words("a", "Yes.")
    policy.marked_playback.schedule("a", 11., 24000)
    policy.marked_playback.receive("a", 24000)
    policy.marked_playback.words("a", "Yes. No, wait.")
    job = asyncio.create_task(policy.decide())
    await asyncio.sleep(0)
    if reserved:
        policy.marked_playback.mark("a", 0, "nod")
    else:
        now[0] = 11.7
    gate.set()
    await job
    assert policy.discarded == 1
    assert policy.marked_playback.observation(now[0])["playback_gesture_done"] is reserved


def test_fitted_playback_clock_requires_audio_and_receipt_and_preserves_word_order():
    # Make each newly received word approximately 200 ms long.
    marked = MarkedPlayback(phrases=True, timing=dict(bias=0, weights=[0,0,0,.2,.2,0,0,0,0,0]))
    marked.receive("a", 96000)
    marked.schedule("a", 20, 24000)
    assert marked.observation(20.5)["playback_words"] == ""
    marked.words("a", "Yes, really.")
    assert marked.observation(19.5) == {}
    assert marked.observation(20.35)["playback_words"] == ""
    assert marked.observation(20.45)["playback_words"] == "Yes, really."
    marked.words("a", "Yes, really. No.")
    assert marked.observation(20.5)["playback_words"] == "Yes, really."
    assert marked.observation(20.65)["playback_words"] == "No."
    marked.interrupt(20.66)
    assert marked.observation(20.7) == {"playback_words_tail": True}


@pytest.mark.parametrize("text", [
    "The card reads, ‘No! I don't agree.’ I am thrilled.",
    "The card reads, 'No! I don't agree.' I am thrilled.",
])
def test_apostrophe_does_not_end_a_reported_quotation(text):
    from loopy.contracts.playback_words import phrase_start

    partial = text.split(" agree")[0]
    assert phrase_start(partial) == 0
    assert text[phrase_start(text):] == "I am thrilled."


def test_word_clock_releases_only_the_estimated_spoken_prefix_of_a_burst():
    clock = {"word_clock": True, "weights": [0] * 10 + [.20, 0, 0, 0], "bias": .1}
    marked = MarkedPlayback(phrases=True, timing=clock)
    marked.words("a", "Yes. Actually, no.")
    marked.schedule("a", 10, 24000)
    assert marked.observation(10.29)["playback_words"] == ""
    assert marked.observation(10.31)["playback_words"] == "Yes. "
    clause = marked.observation(10.51)
    assert clause["playback_words"] == "Actually, "
    assert clause["playback_phrase"] == len("Yes. ")
    assert marked.observation(10.72)["playback_words"] == "Actually, no."
    marked.interrupt(10.73)
    assert marked.observation(10.74) == {"playback_words_tail": True}


def test_word_clock_retains_the_first_word_of_a_long_queued_update():
    clock = {"word_clock": True, "weights": [0] * 10 + [.20, 0, 0, 0], "bias": 0}
    marked = MarkedPlayback(phrases=True, timing=clock)
    marked.words("a", " ".join(["First"] + ["later"] * 150))
    marked.schedule("a", 10, 24000)
    assert marked.observation(10.21)["playback_words"] == "First "
    marked.schedule("b", 10.3, 480)
    assert marked.observation(10.31)["playback_words"] == ""


@pytest.mark.asyncio
async def test_busy_worker_observes_replacement_directive_once_even_with_same_effect():
    now = [4.0]
    scope = Scope(1, 0)
    effect = SimpleNamespace(scope=scope)
    received = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def predict(observation):
        received.append(observation)
        started.set()
        await release.wait()
        return empty_plan(9)

    motion = Motion(track=False)
    motion._permits = lambda current: current is effect
    host = SimpleNamespace(
        clock=lambda: now[0], motion=motion, outputs=SimpleNamespace(motion_ready=True),
        runtime=SimpleNamespace(is_current=lambda s: s == scope, snapshot=SimpleNamespace(scope=scope)),
    )
    heading = [2.]
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True, predict=predict), lambda: Pose(yaw=heading[0]))
    frame = np.zeros((180, 320, 3), np.uint8)
    body.offer_frame(frame, now[0], None)
    body.direct(effect, dict(instruction="Attend", affect="joyful"))
    busy = asyncio.create_task(body.decide())
    await started.wait()
    now[0] += 0.05
    heading[0] = 11.
    body.direct(effect, dict(instruction="Hold still", affect="calm"))
    release.set()
    await busy
    assert body.discarded == 1

    now[0] += 0.95
    body.offer_frame(frame, now[0], None)
    await body.decide()
    now[0] += 0.25
    heading[0] = 12.
    await body.decide()
    assert [obs["directive_pose"][2] for obs in received] == [2., 11., 11.]
    assert received[-1]["state"][2] == 12.
    assert [obs["system2_first_observation"] for obs in received] == [True, True, False]
    assert received[1]["instruction"] == "Hold still"
    assert received[1]["time"][0] - received[1]["issued"][0] > 0.8
    assert [obs["directive_elapsed"] for obs in received] == [0.0, 0.0, 0.25]
    body.direct(effect, dict(instruction="Hold still", affect="calm"))
    assert body.observation(now[0])["directive_elapsed"] == 0.0
    body.reset()
    body.offer_frame(frame, now[0], None)
    reset = body.observation(now[0])
    assert not reset["system2_first_observation"] and "directive_pose" not in reset


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["cut", "directive", "camera", "new_turn"])
@pytest.mark.parametrize(
    "gesture", ["delivery-delight", "delivery-pleased", "delivery-curiosity", "nod"]
)
async def test_admitted_speech_performance_discards_inflight_decision(
    replacement, gesture
):
    now = [10.0]
    scope = Scope(1, 0)
    started = asyncio.Event()
    release = asyncio.Event()
    one_burst = gesture != "delivery-delight"
    host = SimpleNamespace(
        clock=lambda: now[0],
        outputs=SimpleNamespace(motion_ready=True),
        motion=Motion(enabled=False, track=False, expressiveness=0),
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )

    async def predict(obs):
        action = empty_plan(9)
        action["count"] = 1
        action["axes"][0][0] = 1
        action["seconds"][0][0] = .48
        if "celebration_phase" not in obs:
            if one_burst:
                return dict(action, playback_turn="a", playback_phrase=0, playback_gesture=gesture)
            return dict(action, playback_turn="a", playback_phrase=0,
                        playback_gesture="delivery-delight", celebration_phase=0)
        assert obs["celebration_phase"] == (3 if one_burst else 1)
        started.set()
        await release.wait()
        return dict(action, celebration_phase=1)

    worker = SimpleNamespace(uses_conversation=True, uses_words=True, uses_phrases=True,
                             uses_celebration=True, predict=predict)
    body = BodyPolicy(host, worker, Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    body.marked_playback.words("a", "It worked!")
    body.marked_playback.schedule("a", 10., 24000)
    await body.decide()
    assert body.speech_performance == ("a", 0, 3 if one_burst else 1)
    # Exercise both mid-gesture cuts and a completed gesture with its turn still audible.
    now[0] += 0.60 if gesture == "delivery-pleased" else 0.24
    pending = asyncio.create_task(body.decide())
    await asyncio.wait_for(started.wait(), 1)
    if replacement == "cut":
        body.interrupt_playback()
    elif replacement == "directive":
        body.direct(SimpleNamespace(scope=scope), dict(instruction="Hold still.", affect="calm"))
    elif replacement == "camera":
        now[0] += 1.4
        body.sample(now[0], Pose())
    else:
        body.marked_playback.schedule("b", now[0], 24000)
        now[0] += .04
    release.set()
    await pending
    assert (body.discarded, body.admitted) == (1, 1)
    assert body.status()["speech_celebration_bursts"] == [int(not one_burst), 0, 0]
    if replacement != "new_turn":
        assert not body.samples and body.speech_performance is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("when", "signal"), [
    ("before_admission", "room"), ("after_admission", "room"),
    ("before_admission", "own"), ("after_admission", "own"),
    ("before_admission", "tilt"),
    ("before_admission", "upper_face"), ("after_admission", "upper_face"),
])
async def test_visual_interest_yields_to_speech_or_an_in_flight_face_tilt(when, signal):
    now = [10.0]
    scope = Scope(1, 0)
    arrived = asyncio.Event()
    release = asyncio.Event()
    remaining = []
    action = empty_plan(9)
    action["count"] = 1
    action["axes"][0][0] = 1
    action["seconds"][0][0] = 0.48

    async def predict(obs):
        remaining.append(obs["remaining"][0])
        if len(remaining) == 1:
            arrived.set()
            await release.wait()
            return dict(action, visual_exposure=obs["exposure"][-1])
        return empty_plan(9)

    host = SimpleNamespace(
        clock=lambda: now[0],
        motion=Motion(enabled=False, track=False, expressiveness=0),
        outputs=SimpleNamespace(motion_ready=True),
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    worker = SimpleNamespace(uses_conversation=True, uses_words=True, uses_visual_interest=True, predict=predict)
    body = BodyPolicy(host, worker, Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    pending = asyncio.create_task(body.decide())
    await asyncio.wait_for(arrived.wait(), 1)
    if when == "after_admission":
        release.set()
        await pending
        assert body.visual_owned
    now[0] += 0.10
    if signal == "room":
        body.offer_direction(-25.0, True)
    elif signal == "tilt":
        host.motion.puppy_tilt = SimpleNamespace(phase="tilted")
        assert body.observation(now[0])["mirroring_face_tilt"]
    elif signal == "upper_face":
        m = host.motion
        m.tracking = True
        m.face_pursuit = object()
        person = Candidate(.4, .2, .2, .2, .95, 0., -12.)
        for i, stamp in enumerate((now[0]-.3, now[0])):
            m.observation = Observation(i, stamp, (person,))
            m.attention.step(m.observation, stamp, can_correct=True)
        assert body.observation(now[0])["reacquiring_upper_face"]
    else:
        body.marked_playback.words("a", "Yes.")
        body.marked_playback.schedule("a", now[0] - 0.02, 24000)
    release.set()
    await pending
    await body.decide()
    assert remaining == [0.0, 0.0]
    assert not body.samples and not body.visual_owned
    assert body.discarded == int(when == "before_admission")


@pytest.mark.asyncio
async def test_wave_rotation_advances_only_after_writer_admission():
    scope, now = Scope(1, 0), [10.]
    host = SimpleNamespace(
        clock=lambda: now[0], motion=Motion(enabled=False, track=False, expressiveness=0),
        outputs=SimpleNamespace(motion_ready=True),
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    observations = []
    names = ["peek", "bounce", "sweep", "bounce"]

    async def predict(obs):
        index = len(observations)
        observations.append(obs)
        action = empty_plan(9)
        action["count"] = 1
        action["axes"][0][tuple(body.goal_type.axes).index("right_antenna_deg")] = 1
        action["seconds"][0] = [.36, 0.]
        if index == 1:
            action["seconds"][0][0] = 3.
        if index == 2:
            now[0] += .81
        return dict(action, hand_wave_stamp=obs["exposure"][-1], wave_variant=names[index], wave_shape="full")

    worker = SimpleNamespace(uses_conversation=True, uses_visual_interest=True, uses_social_gestures=True, predict=predict)
    body = BodyPolicy(host, worker, Pose)
    for outcome in ("admitted", "rejected", "stale", "admitted"):
        body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
        await body.decide()
        assert body.last_wave_decision["result"] == outcome
        now[0] += 1.
    assert [o["recent_wave_variants"] for o in observations] == [[], ["peek"], ["peek"], ["peek"]]
    assert list(body.recent_wave_variants) == ["peek", "bounce"]
    now[0] = body.started + .1
    for owner, may_interrupt in (("moving_object", True), ("autonomous", True), ("room_sound", False), ("hand_wave", False)):
        body.last_plan_source = owner
        obs = body.observation(now[0])
        assert obs["wave_plan_owner"] == owner and obs["wave_may_interrupt"] == may_interrupt


@pytest.mark.asyncio
async def test_only_an_admitted_impact_can_share_its_recovery_with_a_turn():
    now = [10.0]
    scope = Scope(1, 0)
    host = SimpleNamespace(
        clock=lambda: now[0],
        motion=Motion(enabled=False, track=False, expressiveness=0),
        outputs=SimpleNamespace(motion_ready=True),
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    action = empty_plan(9)
    action["count"] = 1
    action["axes"][0][1] = 1
    action["seconds"][0][0] = .48
    responses = iter([dict(action, room_impact=True), empty_plan(9), action])
    seen = []

    async def predict(obs):
        seen.append(obs.get("room_impact_owned", False))
        return next(responses)

    worker = SimpleNamespace(uses_conversation=True, uses_room_impact=True, predict=predict)
    body = BodyPolicy(host, worker, Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    for _ in range(3):
        await body.decide()
        now[0] += .08
    assert seen == [False, True, True]
    assert body.admitted == 2 and not body.room_impact_owned
    assert "room_impact_owned" not in body.observation(now[0])


def test_recent_voice_follows_measured_yaw_through_a_short_pause_and_expires():
    now = [10.]
    pose = [Pose(yaw=11)]
    host = SimpleNamespace(
        clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True),
        motion=Motion(enabled=False, track=False, expressiveness=0),
    )
    worker = SimpleNamespace(uses_conversation=True, uses_listener_tone=True)
    body = BodyPolicy(host, worker, lambda: pose[0])
    frame = np.zeros((180, 320, 3), np.uint8)
    body.offer_frame(frame, now[0], None)
    body.offer_direction(9., True)
    now[0] += .2
    pose[0] = Pose(yaw=18)
    body.offer_direction(-40., False)
    bearing = body.observation(now[0])["recent_speaker"]
    assert body.observation(now[0])["listener_turn_age"] == pytest.approx(.2)
    np.testing.assert_allclose(bearing, [1., 1., np.sin(np.deg2rad(2)), .5])
    assert "recent_speaker" not in body.observation(now[0] + .21)
    body.reset()
    body.offer_frame(frame, now[0], None)
    assert "recent_speaker" not in body.observation(now[0])
    assert "listener_turn_age" not in body.observation(now[0])


def test_listening_turn_handles_brief_bearing_noise_and_a_new_voice_after_silence():
    from loopy.contracts.listening_turn import ListeningTurn

    turn = ListeningTurn()
    assert turn.observe(178, 10)
    turn.acknowledged.add("warm")
    assert not turn.observe(-178, 10.1)
    assert not turn.observe(130, 10.2)
    assert not turn.observe(177, 10.3)
    assert turn.pending_heading is None
    assert not turn.observe(131, 10.4)
    assert turn.observe(133, 10.5)
    assert turn.started == 10.5
    assert turn.number == 2 and not turn.acknowledged
    turn.acknowledged.add("downcast")
    assert not turn.observe(135, 11.0)
    assert turn.observe(135, 12.0)
    assert turn.number == 3 and not turn.acknowledged


@pytest.mark.asyncio
async def test_delayed_listening_prediction_yields_to_a_new_room_bearing():
    now = [10.]
    scope = Scope(1, 0)
    started, release = asyncio.Event(), asyncio.Event()
    motion = Motion(enabled=False, track=False, expressiveness=0)
    host = SimpleNamespace(clock=lambda: now[0], motion=motion,
                           outputs=SimpleNamespace(motion_ready=True),
                           runtime=SimpleNamespace(is_current=lambda s: s == scope,
                                                   snapshot=SimpleNamespace(scope=scope)))

    async def predict(obs):
        started.set()
        await release.wait()
        plan = empty_plan(9)
        plan.update(listener_tone="warm", count=1)
        plan["axes"][0][2] = 1
        plan["target"][0][2] = .1
        plan["seconds"][0] = [.32, 0.]
        return plan

    worker = SimpleNamespace(uses_conversation=True, uses_listener_tone=True, predict=predict)
    body = BodyPolicy(host, worker, Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    body.offer_direction(0., True)
    pending = asyncio.create_task(body.decide())
    await started.wait()
    now[0] += .1
    body.offer_direction(32., True)
    now[0] += .1
    body.offer_direction(31., True)
    release.set()
    await pending
    assert body.discarded == 1 and body.admitted == 0
    await body.decide()
    assert body.admitted == 1
    assert body.observation(now[0])["listener_acknowledged"] == ["warm"]
    await body.decide()
    assert body.admitted == 1
    now[0] += .9
    body.offer_direction(31., True)
    assert body.observation(now[0])["listener_acknowledged"] == []
    assert not body.samples


def test_conversational_state_survives_holds_and_interruptions_until_sleep():
    now = [1.]
    scope = Scope(1, 0)
    host = SimpleNamespace(clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True),
                           runtime=SimpleNamespace(is_current=lambda s: True),
                           motion=SimpleNamespace(_permits=lambda e: True))
    policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose)
    hold = SimpleNamespace(scope=scope, expires_at=21.)
    policy.direct(hold, {"instruction": "Hold your head still.", "hold_across_interruptions": True})
    samples, token = policy.samples, policy.directive_token
    assert policy.set_state({"affect": "curious", "arousal": 0.7})["exploration"] == .9
    assert policy.set_state({"exploration": .8})["arousal"] == .7
    assert policy.effect is hold and policy.samples is samples and policy.directive_token is token
    assert policy.hold_until == 21.
    with pytest.raises(ValueError, match="priority"):
        policy.direct(hold, {"purpose": "initiative", "instruction": "Look up."})
    policy.reset(interrupted_scope=Scope(1, 1))
    assert policy.hold_until == 21. and policy.modes == (.45, .7, .8)
    policy.direct(hold, {"instruction": "You can move again.", "purpose": "release"})
    assert policy.effect is None and policy.instruction == "Attend to the conversation and the room."
    assert policy.hold_until == 0. and policy.affect == "curious"
    motion = Motion(enabled=True, track=False, expressiveness=0)
    motion.body_policy = policy
    motion.wind_down()
    policy.reset()
    assert policy.affect == "calm" and policy.modes == (.1, .35, .2)


@pytest.mark.asyncio
@pytest.mark.parametrize("local_first", [False, True])
async def test_same_phrase_gesture_is_admitted_once_and_repeat_starts_fresh(local_first):
    now = [10.]
    scope = Scope(1, 0)
    pose = [Pose()]
    motion = Motion(enabled=False, track=False, expressiveness=0)
    motion._permits = lambda effect: True
    host = SimpleNamespace(clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True),
                           runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
                           motion=motion)
    async def predict(obs):
        action = empty_plan(9)
        action["count"] = 1
        action["axes"][0][1] = 1
        action["target"][0][1] = .4
        action["seconds"][0][0] = .5
        if not obs.get("system2_directed"):
            action.update(playback_turn="reply", playback_phrase=0, playback_gesture="nod")
        return action
    worker = SimpleNamespace(uses_conversation=True, uses_words=True, uses_phrases=True, predict=predict)
    body = BodyPolicy(host, worker, lambda: pose[0])
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    body.marked_playback.words("reply", "Yes, I agree.")
    body.marked_playback.schedule("reply", now[0], 48000)
    effect = SimpleNamespace(scope=scope, expires_at=30.)
    cue = dict(purpose="speech_accent", gesture="nod", phrase="Yes", instruction="Nod.")
    if not local_first:
        assert body.speech_cue(effect, cue, "reply")["status"] == "accepted"
    await body.decide()
    assert body.admitted == 1
    assert body.speech_cue(effect, cue, "reply")["status"] == "admitted"
    body.report_motion(now[0], [0., 0., 10., 0., 10., 0., 0., 0., 0.])
    assert body.speech_cue(effect, cue, "reply")["status"] == "admitted"
    pose[0] = motion.pose = Pose(pitch=4.)
    now[0] += .55
    await body.decide()
    assert body.admitted == 1
    assert body.speech_cue(effect, cue, "reply")["status"] == "observed"
    body.direct(effect, dict(instruction="Nod again.", purpose="request"))
    await body.decide()
    assert body.admitted == 2


def test_cue_anchor_is_unique_scoped_and_within_a_single_clause():
    marked = MarkedPlayback(phrases=True)
    marked.words("first", "Maybe. Yes indeed.")
    marked.words("next", "Yes. Yes.")
    assert marked.cue_phrase("first", "YES indeed") == 7
    assert marked.cue_phrase("next", "Yes") is None
    assert marked.cue_phrase("missing", "Yes") is None
    assert marked.cue_phrase("first", "Maybe. Yes") is None
    marked.interrupt(1.)
    assert marked.cue_phrase("first", "Yes") is None


@pytest.mark.parametrize("model,required", [
    ("gemini-3.8-live", ["instruction"]),
    ("gemini-3.8-live-extended-thinking", ["instruction", "purpose"]),
])
def test_live_request_form_matches_the_selected_model(model, required):
    prompt = compose_gemini(SessionCaps(gemma_body=True, conversational_body=True), model=model)
    assert prompt.model == model
    direct = next(d for group in prompt.tools for d in group.get("functionDeclarations", [])
                  if d["name"] == "direct_body")
    assert direct["parameters"]["required"] == required


def test_physical_playback_starts_at_writer_and_keeps_unrequested_axes():
    measured = Pose(yaw=5.5, z=-.004)
    commanded = Pose()
    physical, _ = decode_plan(turn(), measured, commanded, writer_origin=True)
    measured_path, _ = decode_plan(turn(), measured, commanded)
    assert physical[0] == commanded and measured_path[0] == measured
    assert all(p.z == commanded.z for p in physical)


def test_body_stub_uses_local_session_and_opt_in_face_follow():
    from loopy.runtime.app import provider_factory

    args = parser().parse_args(["--mode", "simulator", "--body-controller", "gemma",
                                "--body-stub", "--body-face-follow"])
    validate_args(args)
    assert args.coordination == "off" and not args.no_face_tracking
    assert provider_factory(args, "") is None
    assert args.head_tracking_watchdog == "stop"


def test_face_follow_yields_to_a_learned_plan_and_directed_hold():
    host = SimpleNamespace(clock=lambda: 10., outputs=SimpleNamespace(motion_ready=True),
                           runtime=SimpleNamespace(is_current=lambda scope: True))
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose)
    body.scope = Scope(1, 0)
    body.frames.append((10., None, None))
    assert body.can_follow_face(10.)
    body.started, body.samples = 10., (Pose(),) * 51
    assert not body.can_follow_face(10.5)
    assert body.can_follow_face(11.)
    body.hold_until = 15.
    assert not body.can_follow_face(11.)
    body.hold_until = 0.
    assert not body.can_follow_face(12.)


def test_counted_requests_preserve_cycles_size_direction_and_speed():
    from loopy.motion.reach import WriterCheck
    from loopy.motion.requests import compile_request

    origin = Pose()
    def poses(**intent):
        assert valid_body_args('direct_body', dict(instruction='Do this.', **intent))
        return compile_request(intent, origin, WriterCheck('worst'))

    fast = poses(movement='nod', cycles=3, speed='fast', size='small')
    slow = poses(movement='nod', cycles=3, speed='slow', size='normal')
    assert len(fast) < len(slow)
    assert max(p.pitch for p in fast) < max(p.pitch for p in slow)
    assert sum(a.pitch == 0 and b.pitch > 0 for a, b in zip(fast, fast[1:], strict=False)) == 3
    assert fast[-1].pitch == 0
    assert poses(movement='tilt_left')[-1].roll < 0
    right = poses(movement='look_right', size='large')[-1]
    assert right.yaw < -35 and right.body < -20
    wide = dict(movement='look_left', size='maximum', endpoint='return')
    turn = poses(**wide, speed='fast')
    assert max(p.yaw for p in turn) > 40 and turn[-1] == origin
    assert len(turn) < len(poses(**wide)) < len(poses(**wide, speed='slow'))
    assert not valid_body_args('direct_body', dict(instruction='nod', movement='nod', cycles=True))


@pytest.mark.parametrize('side', [-1, 1])
def test_a_maximum_turn_crosses_the_desk_from_a_held_screen_bearing(side):
    from dataclasses import asdict

    from loopy.motion.reach import WriterCheck
    from loopy.motion.requests import compile_request

    origin = Pose(yaw=-42.4 * side, body=-42.4 * side, pitch=-2.1)
    check = WriterCheck('refined')
    check.reset(asdict(origin), 100.)
    check.now = 100.25
    request = dict(movement='look_left' if side > 0 else 'look_right', size='maximum', endpoint='hold')
    poses = compile_request(request, origin, check)
    assert poses[-1].yaw == pytest.approx(side * 50.)
    assert side * poses[-1].body >= 36.
    assert max(abs(p.body - p.yaw) for p in poses) <= 13.51


def test_nods_keep_their_depth_when_the_head_is_turned():
    from dataclasses import asdict

    from scipy.signal import find_peaks

    from loopy.motion.reach import WriterCheck
    from loopy.motion.requests import compile_request

    # Desk check on Dec 20. Fitting each downstroke separately faded to 1.4°.
    origin = Pose(roll=1.916, yaw=42.26, body=25.57, x=-.004373, y=-.000431, z=-.001869)
    check = WriterCheck('refined')
    check.reset(asdict(origin))
    samples = compile_request(dict(movement='nod', cycles=3, speed='slow'), origin, check)
    pitch = np.array([p.pitch for p in samples])
    peaks, _ = find_peaks(pitch, prominence=5)
    assert pitch[peaks] == pytest.approx([12., 12., 12.])
    assert np.min(np.diff(peaks)) >= 75
    assert all(p.yaw == origin.yaw for p in samples)
    assert samples[-1] == origin


def test_three_slow_nods_can_temporarily_center_a_lean_without_losing_depth():
    from dataclasses import asdict

    from scipy.signal import find_peaks

    from loopy.motion.reach import WriterCheck
    from loopy.motion.requests import compile_request

    origin = Pose(roll=3.994, pitch=8.001, yaw=40.816, body=40.872, x=-.005111, y=-.004779, z=.001)
    check = WriterCheck('refined')
    check.reset(asdict(origin))
    samples = compile_request(dict(movement='nod', cycles=3, speed='slow'), origin, check)
    peaks, evidence = find_peaks([p.pitch for p in samples], prominence=5)
    assert len(peaks) == 3
    assert min(evidence["prominences"]) > 15.
    assert all(samples[i].yaw == origin.yaw for i in peaks)
    assert samples[-1] == origin


def test_double_nod_can_release_an_incidental_lean_on_the_last_leg():
    from dataclasses import asdict

    from scipy.signal import find_peaks

    from loopy.motion.reach import WriterCheck
    from loopy.motion.requests import compile_request

    origin = Pose(roll=-11.1564, pitch=-12.4258, yaw=30.5886, body=26.5602, z=.001)
    check = WriterCheck('refined')
    # The torso had just unwound from 31 degrees. A cold reset models
    # backlash in both directions and rules out the starting pose itself.
    for tick in range(40):
        check.now = tick * .02
        check.commit(dict(asdict(origin), body=origin.body + 4.7 * max(0, 1 - tick / 32)), check.now)
    samples = compile_request(dict(movement='nod', cycles=2, speed='fast'), origin, check)
    peaks, evidence = find_peaks([p.pitch for p in samples], prominence=5)
    assert len(peaks) == 2 and min(evidence["prominences"]) >= 15.
    assert samples[-1].roll == pytest.approx(0.)
    assert samples[-1].pitch == pytest.approx(origin.pitch)
    assert samples[-1].yaw == pytest.approx(origin.yaw)


def test_find_speaker_uses_recent_cues_until_a_face_or_timeout():
    from loopy.perception.attention import Visibility

    scope = Scope(4, 0)
    motion = Motion(track=True)
    host = SimpleNamespace(clock=lambda: 100., outputs=SimpleNamespace(motion_ready=True), motion=motion)
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True), lambda: motion.pose)
    effect = SimpleNamespace(scope=scope)
    args = dict(instruction='Look back at me.', purpose='release', focus='speaker')
    assert valid_body_args('direct_body', args)
    assert not valid_body_args('direct_body', {**args, 'purpose': 'request'})
    body.voice_headings.extend([(97., 33.), (99., -31.), (99.2, 8.)])
    assert body.direct(effect, args)['status'] == 'released'
    assert (body.speaker_target.yaw, body.speaker_target.pitch) == (0., -13.)
    assert body.seeking_speaker(103.99) and not body.seeking_speaker(104.)
    motion.attention.selected = Candidate(.4, .3, .2, .28, .99, 26., -17., 0.)
    motion.attention.last_seen = 55.
    body.direct(effect, args)
    assert (body.speaker_target.yaw, body.speaker_target.pitch) == (26., -15.)
    body.voice_headings.extend([(99.3, 8.), (99.4, 10.), (99.5, 9.)])
    body.direct(effect, args)
    assert body.speaker_target.yaw == 8.
    motion.attention.visibility = Visibility.VISIBLE
    assert not body.seeking_speaker(100.2) and body.speaker_target is None
    body.direct(effect, args)
    assert body.speaker_target is None


@pytest.mark.parametrize("release", ["object", "voice"])
async def test_high_face_yields_to_nods_and_a_held_turn_until_release(monkeypatch, release):
    from scipy.signal import find_peaks

    from loopy.motion import reach
    from loopy.motion.body import BodyState
    from loopy.perception.attention import Attention, GazeFollower

    monkeypatch.setattr(reach, '_ACTIVE', 'refined')
    scope, now = Scope(4, 0), [100.]
    motion = Motion(track=True, reach_model='refined')
    motion.body.state = BodyState.AWAKE
    motion.attention = Attention(responsive=True, conversational=True)
    motion.gaze_follower = GazeFollower(max_speed=42, responsive=True)
    motion._permits = lambda _: True
    host = SimpleNamespace(
        clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True), motion=motion,
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    body = motion.body_policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True), lambda: motion.pose)
    body.scope = scope
    effect = SimpleNamespace(scope=scope, expires_at=120.)
    frame = np.zeros((180, 320, 3), np.uint8)

    def follow(ticks, yaw, pitch):
        poses = []
        for _ in range(ticks):
            now[0] += .02
            tick = round(now[0] * 50)
            if tick % 4 == 0:
                body.offer_frame(frame, now[0], None)
                face = Candidate(.4, .3, .2, .28, .99, yaw, pitch, 0.)
                motion.observation = Observation(tick, now[0], (face,))
            poses.append(motion.step(now[0], .02))
            assert motion.reach.table.box_gap(motion.reach.last_box) >= reach.CLEARANCE_MM - 1e-6
        return poses

    start = follow(140, 0., -21.)[-1]
    assert -15.1 < start.pitch < -14.5
    body.direct(effect, dict(instruction="Nod twice.", movement="nod", cycles=2))
    await body.decide()
    assert body.samples
    nods = follow(len(body.samples) + 2, 14., -5.)
    peaks, _ = find_peaks([p.pitch for p in nods], prominence=12)
    assert len(peaks) == 2 and all(p.yaw == start.yaw for p in nods)
    await body.decide()
    body.direct(effect, dict(instruction="Look right and stay there.", movement="look_right", endpoint="hold",
                             hold_across_interruptions=True))
    await body.decide()
    assert body.samples
    body.yield_completed_look(now[0] - .1)
    assert body.request_owns_body()
    held = follow(len(body.samples) + 30, 14., -5.)
    await body.decide()
    assert all(p.yaw == pytest.approx(-30.) for p in held[-30:])
    assert not body.can_follow_face(now[0])
    if release == 'object':
        body.yield_completed_look(now[0])
    else:
        body.direct(effect, dict(purpose="release"))
    assert not body.request_owns_body()
    assert follow(100, 14., -5.)[-1].yaw > 8.


@pytest.mark.parametrize('direction', [-1, 1])
def test_tilt_from_high_gaze_clears_the_rim_and_returns(direction):
    from dataclasses import asdict

    from loopy.motion.reach import WriterCheck
    from loopy.motion.requests import compile_request

    origin = Pose(pitch=-14.9, body=4.8)
    check = WriterCheck('refined')
    check.reset(asdict(origin))
    gesture = 'tilt_left' if direction < 0 else 'tilt_right'
    samples = compile_request(dict(movement=gesture, endpoint='return'), origin, check)
    assert max(p.roll * direction for p in samples) >= 8.
    assert max(p.pitch - origin.pitch for p in samples) <= 5.
    assert samples[-1] == origin


async def test_counted_request_survives_camera_gaps_but_still_needs_a_live_effect():
    scope, now = Scope(4, 0), [10.]
    motion = Motion(track=False)
    motion._permits = lambda _: True
    host = SimpleNamespace(
        clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True), motion=motion,
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    now[0] += 1.65
    body.direct(SimpleNamespace(scope=scope), dict(instruction="Nod three times.", movement="nod", cycles=3,
                                                  speed="slow"))
    await body.decide()
    samples = body.samples
    assert samples
    hold = Pose(yaw=-12)
    for i, target in enumerate(samples):
        now[0] = body.started + i / 50
        assert body.sample(now[0], hold) == target
    # Sample halfway between waypoints on a moving part of the nod.
    j = max(range(len(samples)-1), key=lambda i: abs(samples[i+1].pitch - samples[i].pitch))
    midway = body.sample(body.started + (j+.5) / 50, hold)
    assert midway.pitch == pytest.approx((samples[j].pitch + samples[j+1].pitch) / 2)
    motion._permits = lambda _: False
    assert body.sample(now[0], hold) is hold
    motion._permits = lambda _: True
    now[0] += .1
    await body.decide()
    assert not body.samples and body.precise_request is None
    body.samples = samples  # A learned camera-dependent plan must still be discarded.
    assert body.sample(now[0], hold) is hold
    assert not body.samples


@pytest.mark.parametrize("origin", [Pose(), Pose(roll=7, right=-106, left=86)])
async def test_spoken_goodbye_waves_once_even_without_a_fresh_gemma_prediction(origin):
    scope, now = Scope(4, 0), [10.]
    motion = Motion(track=False)
    motion.pose = origin
    motion._permits = lambda _: True
    host = SimpleNamespace(
        clock=lambda: now[0], connection_mode="network", outputs=SimpleNamespace(motion_ready=True), motion=motion,
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True), lambda: origin)
    body.direct(SimpleNamespace(scope=scope), dict(instruction="Wave goodbye."))
    await body.decide()
    assert body.movement.label == 'goodbye wave' and body.movement.axis == 4
    ear = np.abs([p.right - origin.right for p in body.samples])
    assert sum(np.diff((ear >= 30).astype(int)) == 1) == 2
    assert body.samples[-1] == origin
    now[0] += len(body.samples) / 50
    await body.decide()
    assert body.effect is None and not body.samples
    assert body.admitted == 1


async def test_one_reaction_uses_a_fitted_path_then_yields_and_explains_a_missing_camera():
    scope, now = Scope(4, 0), [10.]
    motion = Motion(track=False)
    motion._permits = lambda _: True
    host = SimpleNamespace(
        clock=lambda: now[0], connection_mode="network", outputs=SimpleNamespace(motion_ready=True), motion=motion,
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    seen = []

    async def predict(obs):
        seen.append(obs["instruction"])
        action = empty_plan(9)
        action["count"] = 1
        action["axes"][0][0] = 1
        action["target"][0][0] = .18
        action["seconds"][0] = [.5, .1]
        return action

    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True, predict=predict), Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    body.direct(SimpleNamespace(scope=scope), dict(instruction="Show how you feel with your head and antennas."))
    await body.decide()
    assert body.samples and body.movement.label == 'expressive reaction'
    now[0] += .25
    await body.decide()
    now[0] += .5
    await body.decide()
    assert seen == ["Show how you feel with your head and antennas."] and body.effect is None
    body.direct(SimpleNamespace(scope=scope), dict(instruction="Show how you feel with your head and antennas."))
    now[0] += 4.1
    await body.decide()
    note = motion.movements.recent[-1]
    assert note["phase"] == "timeout" and "camera" in note["reason"]
    assert body.effect is None
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    body.direct(SimpleNamespace(scope=scope), dict(instruction="Show how you feel with your head and antennas."))
    await body.decide()
    motion.movements.written(body.movement, now[0])
    body.frames.clear()
    assert body.sample(now[0] + .1, Pose()) == Pose()
    note = motion.movements.recent[-1]
    assert note["phase"] == "interrupted" and "camera" in note["reason"]
    assert body.single_gesture is None and body.effect is None


@pytest.mark.parametrize("outcome", ["paired", "wireless", "interrupt", "silent"])
async def test_explicit_spoken_nod_uses_only_matching_speaker_clock(outcome):
    scope, now = Scope(5, 0), [10.]
    motion = Motion(track=False)
    motion._permits = lambda _: True
    host = SimpleNamespace(
        clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True), motion=motion,
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose)
    body.direct(SimpleNamespace(scope=scope), dict(instruction="Nod twice.", movement="nod", cycles=2),
                paired_turn="5:0:a:1")
    body.schedule_reply("5:0:a:0", 10.4)
    await body.decide()
    assert not body.samples and body.admitted == 0 and not motion.movements.waiting
    if outcome == "interrupt":
        body.interrupt_playback()
        body.schedule_reply("5:0:a:1", 11.)
        assert body.effect is None and body.waiting_samples is None
        return
    if outcome in ("paired", "wireless"):
        host.connection_mode = "network" if outcome == "wireless" else "simulator"
        body.schedule_reply("5:0:a:1", 11.)
    else:
        now[0] += 2.6
    await body.decide()
    assert body.admitted == 1 and body.samples
    if outcome in ("paired", "wireless"):
        expected = 11.18 if outcome == "wireless" else 10.9
        assert body.started + body.last_movement["planned_onset_s"] == pytest.approx(expected)
        assert body.sample(now[0], Pose()) == Pose() and not motion.movements.recent
    else:
        assert body.started == now[0] and "no matching speech" in body.last_movement["pairing"]


async def test_counted_request_preempts_slow_inference_after_a_timeout():
    scope = Scope(4, 0)
    motion = Motion(track=False)
    motion._permits = lambda _: True
    host = SimpleNamespace(
        clock=lambda: 10., outputs=SimpleNamespace(motion_ready=True), motion=motion,
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope),
    )
    stalled = asyncio.Event()
    attempts = []

    async def predict(_):
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError
        stalled.set()
        await asyncio.Future()

    body = BodyPolicy(host, SimpleNamespace(predict=predict), Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), 10., None)
    running = asyncio.create_task(body.run())
    try:
        await asyncio.wait_for(stalled.wait(), 2)
        body.direct(SimpleNamespace(scope=scope), dict(instruction="Nod twice.", movement="nod", cycles=2))
        async with asyncio.timeout(2):
            while body.last_plan_source != 'request':
                await asyncio.sleep(.01)
        assert body.worker_timeouts == 1 and not body.error
        assert len(attempts) == 2
        assert sum(a.pitch == 0 and b.pitch > 0 for a, b in zip(body.samples, body.samples[1:], strict=False)) == 2
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


def test_grounded_dialogue_affect_respects_explicit_state_and_lease():
    now = 20.
    host = SimpleNamespace(clock=lambda: now, outputs=SimpleNamespace(motion_ready=True))
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), now, None)
    body.observe_dialogue('user_text', 'u1', now, 'Tell me a joke about Project Secret. Turn left.')
    body.observe_dialogue('assistant_text', 'a1', now, 'Here goes.')
    obs = body.observation(now)
    assert 'playful exchange' in obs['system'] and 'Loopy' in obs['system']
    assert 'Secret' not in obs['system'] and 'left' not in obs['system']
    assert obs['affect'] == 'joyful' and obs['modes'][1] > .6 and not obs['system2_directed']
    assert body.observation(now+6.2)['affect'] == 'calm'
    body.observe_dialogue('user_text', 'u2', now, 'I had a hard day.')
    assert body.observation(now)['affect'] == 'concerned'
    body.set_state({'affect': 'calm'})
    assert body.observation(now)['affect'] == 'calm'
    body.direct(SimpleNamespace(scope=Scope(2, 0)), dict(instruction='Turn left.', movement='look_left'))
    assert body.observation(now)['system'] == body.personality
    assert body.observation(now)['instruction'] == 'Turn left.'


def test_speech_emphasis_uses_actual_speaker_schedule_and_expires_on_revocation():
    host = SimpleNamespace(clock=lambda: 1., outputs=SimpleNamespace(motion_ready=True))
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True), Pose)
    body.offer_playback(np.full(480, .2, np.float32), 1.8)
    assert body.dialogue.emphasis(1.1) == 0
    assert body.dialogue.emphasis(1.76) > .95
    body.interrupt_playback()
    assert not body.dialogue.emphasis(1.8)


def moving_camera(yaw, lag, *, fixes=True, **options):
    """A policy at 15 pictures a second whose head follows ``yaw(t)`` over a textured wall."""
    import cv2

    now = [0.]
    host = SimpleNamespace(clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True))
    worker = SimpleNamespace(uses_conversation=True, uses_visual_interest=True)
    body = BodyPolicy(host, worker, lambda: Pose(yaw=yaw(now[0])), camera_fps=4, fixes=fixes, **options)
    body.visual_camera = dict(k=np.eye(3).tolist(), mount=np.eye(4).tolist())
    wall = cv2.GaussianBlur(np.random.default_rng(4).integers(0, 256, (180, 960, 3), np.uint8), (0, 0), 3)

    def run(seconds):
        for _ in range(round(seconds * 15)):
            now[0] += 1 / 15
            left = round(320 - 3.8 * yaw(now[0] - lag))
            body.offer_frame(wall[:, left:left + 320], now[0], None)
        return body.observation(now[0])

    return body, run


def test_pictures_carry_the_pose_at_exposure_and_the_lag_follows_the_session():
    def yaw(t):
        return 14 * np.sin(1.1 * t)

    naive, run = moving_camera(yaw, .28, fixes=False)
    seen = run(6)
    assert abs(seen["poses"][-1][2] - yaw(seen["exposure"][-1])) < .01  # without a lag, receipt as before
    body, run = moving_camera(yaw, .28, camera_lag=.36)
    for seconds in (6, 6):
        seen = run(seconds)
        for received, pose in zip(seen["exposure"], seen["poses"], strict=True):
            assert abs(pose[2] - yaw(received - .28)) < 1.6
    assert body.status()["camera_lag_s"] == pytest.approx(.28, abs=.021)
    exact = SimpleNamespace(values=(0., 0., 33., 0., 0., 0., 0., 0., 0.))
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), body.frames[-1][0] + .3, exact)
    assert body.frames[-1][2] == exact.values  # a simulator's own exposure pose is never second-guessed


def test_nobody_says_where_the_head_was_while_nobody_read_it():
    now, host = [0.], None
    yaw = lambda: min(60 * now[0], 30.)  # noqa: E731
    host = body_host(now)
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True), lambda: Pose(yaw=yaw()), camera_lag=.36, fixes=True)
    blank = np.zeros((180, 320, 3), np.uint8)
    for now[0] in (0., 1.):  # a second without a picture, in which the head turned and came to rest
        body.offer_frame(blank, now[0], None)
    assert body.exposure(1.) == (.64, None)
    for now[0] in np.arange(1.06, 1.5, .06):
        body.note_pose(now[0])
    assert body.exposure(1.45)[1][2] == 30 and body.exposure(1.3)[1] is None  # known again as soon as pictures are from after the gap
    for now[0] in np.arange(1.5, 2.5, .02):
        body.note_pose(now[0])
    assert np.diff([t for t, _ in body.measured_poses][2:]).min() > .05  # no more readings than a camera would bring

    def broken():
        raise AssertionError("no head pose received yet")

    body.read_pose = broken
    now[0] = 2.6
    body.note_pose(now[0])
    assert body.measured_poses[-1][0] < 2.6


def test_the_same_picture_from_another_place_was_taken_before():
    now = [0.]
    body = BodyPolicy(body_host(now), SimpleNamespace(uses_conversation=True), lambda: Pose(yaw=20 * now[0]))
    picture = np.random.default_rng(0).integers(0, 255, (180, 320, 3), np.uint8)
    known = []
    for now[0] in np.arange(0, .4, .05):
        body.note_pose(now[0])
        body.offer_frame(picture, now[0], None)
        known.append(body.exposure(now[0], picture.copy())[1] is not None)
    assert known == [True, True] + [False] * 6  # one degree is as good as nothing
    assert body.exposure(now[0], picture + 1)[1] is not None


def test_moving_object_glances_wait_for_a_steady_head():
    body, run = moving_camera(lambda t: 0. if t < 2 or t > 3 else 20 * (t - 2) * 2.2, .36, camera_lag=.36)
    assert "visual_camera" in run(2)
    assert "visual_camera" not in run(.7)  # the picture shown now was taken in the turn
    assert body.status()["unsteady_views"] == 1
    assert "visual_camera" not in run(.8)  # at rest, but the comparison still reaches back into it
    assert "visual_camera" in run(1.2)


def body_host(now, motion=None):
    scope = Scope(4, 0)
    motion = motion or Motion(track=False)
    motion._permits = lambda _: True
    return SimpleNamespace(
        clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True), motion=motion,
        runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope))


async def test_a_lost_worker_costs_only_gemma_and_comes_back(monkeypatch):
    from loopy.motion import body_policy

    monkeypatch.setattr(body_policy, "RESTART_DELAYS", (.01, .01, .3))
    now, calls = [10.], []

    class Worker:
        uses_conversation = uses_phrases = True
        healthy = False

        async def predict(self, _):
            calls.append("predict")
            if not self.healthy:
                raise RuntimeError("body policy worker exited")
            return empty_plan(9)

        async def start(self):
            calls.append("start")
            self.healthy = calls.count("start") == 3
            if not self.healthy:
                raise OSError("no such file")

        async def close(self):
            calls.append("close")

    host = body_host(now)
    scope = host.runtime.snapshot.scope
    body = BodyPolicy(host, Worker(), Pose, fixes=True)
    host.motion.body_policy = body
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), 10., None)
    running = asyncio.create_task(body.run())
    try:
        async with asyncio.timeout(3):
            while calls.count("start") < 2:
                await asyncio.sleep(.005)
        state = body.status()
        assert state["worker"]["state"] == "restarting" and state["worker"]["last_fault"] == "OSError"
        assert state["fault"] and body.ready() and not body.error and body.can_follow_face(now[0])
        effect = SimpleNamespace(scope=scope, expires_at=30.)
        with pytest.raises(ValueError, match="named movements"):
            body.direct(effect, dict(instruction="Look a bit wistful."))
        with pytest.raises(ValueError):
            body.speech_cue(effect, dict(gesture="nod", phrase="yes"), "turn-1")
        body.direct(effect, dict(instruction="Nod.", movement="nod"))
        async with asyncio.timeout(2):
            while body.last_plan_source != "request":
                await asyncio.sleep(.005)
        assert max(p.pitch for p in body.samples) > 5
        body.direct(effect, dict(instruction="Hold your head still.", hold_across_interruptions=True))
        async with asyncio.timeout(3):
            while body.worker_state != "running":
                await asyncio.sleep(.01)
        assert body.hold_until == 30. and body.effect is effect  # the hold outlived the restart
        before = calls.count("predict")
        async with asyncio.timeout(2):
            while calls.count("predict") == before:
                await asyncio.sleep(.01)
        assert body.status()["fault"] is None and body.status()["inference_ms"]["count"] >= 1
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


async def test_a_crashed_worker_process_is_replaced(tmp_path, monkeypatch):
    import sys

    from loopy.motion import body_policy

    # Stands in for the model's Python. The first process dies on its second question.
    fake = tmp_path / "python"
    fake.write_text(f"""#!{sys.executable}
import io, json, pathlib, struct, sys, zipfile
mark = pathlib.Path({str(tmp_path)!r}) / "died"
print("READY", flush=True)
for n in range(1000):
    header = sys.stdin.buffer.read(4)
    if not header:
        break
    data = sys.stdin.buffer.read(struct.unpack(">I", header)[0])
    if n and not mark.exists():
        mark.touch()
        sys.exit(3)
    raw = zipfile.ZipFile(io.BytesIO(data)).read("metadata.npy")
    meta = json.loads(raw[raw.index(b"\\n") + 1:].decode("utf-32-le"))
    print(json.dumps(dict(body_request_id=meta["body_request_id"], result={empty_plan()!r})), flush=True)
""")
    fake.chmod(0o755)
    (tmp_path / "adapter").mkdir()
    (tmp_path / "head.pt").touch()
    (tmp_path / "adapter/adapter_config.json").touch()
    monkeypatch.setenv("LOOPY_BODY_PYTHON", str(fake))
    monkeypatch.setattr(body_policy, "RESTART_DELAYS", (.05,))
    now = [10.]
    worker = PolicyWorker(tmp_path)
    await worker.start()
    first = worker.process
    body = BodyPolicy(body_host(now), worker, Pose, fixes=True)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), 10., None)
    running = asyncio.create_task(body.run())
    try:
        async with asyncio.timeout(10):
            while body.worker_restarts == 0 or body.worker_state != "running" or body.continued < 3:
                await asyncio.sleep(.02)
        assert first.returncode == 3 and worker.process is not first and worker.process.returncode is None
        assert body.status()["worker"] == dict(state="running", restarts=1, last_fault="RuntimeError")
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await worker.close()


async def test_restarts_are_bounded_and_requests_still_work_afterwards(monkeypatch):
    from loopy.motion import body_policy

    monkeypatch.setattr(body_policy, "RESTART_DELAYS", (.01, .01, .01))
    now, starts = [10.], []

    async def predict(_):
        raise ValueError("Invalid body policy reply ID")

    async def start():
        starts.append(1)

    async def close():
        pass

    host = body_host(now)
    body = BodyPolicy(host, SimpleNamespace(predict=predict, start=start, close=close), Pose, fixes=True)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), 10., None)
    running = asyncio.create_task(body.run())
    try:
        async with asyncio.timeout(5):
            while body.worker_state != "failed":
                await asyncio.sleep(.01)
        await asyncio.sleep(.3)
        assert len(starts) == 3 and not running.done()
        body.direct(SimpleNamespace(scope=host.runtime.snapshot.scope), dict(instruction="Look up.", movement="look_up"))
        async with asyncio.timeout(2):
            while body.last_plan_source != "request":
                await asyncio.sleep(.01)
        assert body.status()["worker"] == dict(state="failed", restarts=3, last_fault="ValueError")
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


async def test_an_unexpected_fault_costs_one_decision():
    now = [10.]

    async def predict(_):
        return empty_plan()

    host = body_host(now)
    body = BodyPolicy(host, SimpleNamespace(predict=predict), Pose, fixes=True)
    body.observation = lambda _: {}["surprise"]
    running = asyncio.create_task(body.run())
    frame = np.zeros((180, 320, 3), np.uint8)
    try:
        body.offer_frame(frame, 10., None)
        async with asyncio.timeout(2):
            while not body.decision_faults:
                await asyncio.sleep(.005)
        assert body.status()["last_decision_fault"].startswith("KeyError at test_body_policy.py")
        assert not running.done() and body.worker_state == "running" and body.ready()
        del body.observation
        async with asyncio.timeout(3):
            while not body.continued:
                body.offer_frame(frame, now[0], None)
                await asyncio.sleep(.02)
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


def test_paths_are_rehearsed_against_where_the_torso_has_been():
    from loopy.motion.generated import rehearsal_check, torso_history, validate_path

    motion = Motion(track=False)
    motion.pose = turned = Pose(pitch=-6, yaw=44, body=24)
    motion.now = 5.
    motion.reach.reset({k: getattr(turned, k) for k in ("roll", "pitch", "yaw", "body", "x", "y", "z")}, 5.)
    motion._body_history.extend((5 - (20 - i) / 50, 8 + .8 * i) for i in range(21))  # the fastest turn allowed
    history = torso_history(motion)
    assert len(history) == 13 and history == sorted(history) and history[0] == pytest.approx(13.6)
    path = [turned] * 10
    validate_path(path, turned, rehearsal_check(motion.reach), {})  # the old assumption, a torso at rest
    validate_path(path, turned, rehearsal_check(motion.reach), {}, torso=[24.] * 13)
    for call in (lambda: validate_path(path, turned, rehearsal_check(motion.reach), {}, torso=np.array(history)),
                 lambda: validate_path(path, turned, rehearsal_check(rehearsal_check(motion.reach, history)), {})):
        with pytest.raises(ValueError, match="clearance"):
            call()


async def test_a_request_during_a_torso_turn_waits_for_it_instead_of_failing(monkeypatch):
    from loopy.motion import requests

    now = [10.]
    host = body_host(now)
    motion = host.motion
    motion.now = 10.
    motion._body_history.extend((10 - (20 - i) / 50, 2. * i) for i in range(21))
    monkeypatch.setattr(requests, "compile_request", lambda *_: (_ for _ in ()).throw(ValueError("clearance")))
    body = BodyPolicy(host, SimpleNamespace(), Pose, fixes=True)
    body.direct(SimpleNamespace(scope=host.runtime.snapshot.scope), dict(instruction="Nod.", movement="nod"))
    await body.decide()
    assert body.precise_request and not body.rejected
    now[0] = motion.now = 10.5
    motion._body_history.extend((10 + i / 50, 40.) for i in range(1, 26))
    await body.decide()
    assert not body.precise_request and body.rejected == 1  # at rest it is an honest no


@pytest.mark.parametrize("folder, declared, director, expected", [
    ("trial-v62-wave-visibility", None, None, "playful"), ("v70", None, None, "checkpoint"),
    ("v70", "playful", None, "playful"), ("trial-v62-wave-visibility", "checkpoint", None, "checkpoint"),
    ("v70", None, "director.npz", "playful")])
def test_checkpoint_declares_its_speech_gestures(tmp_path, caplog, folder, declared, director, expected):
    checkpoint = tmp_path / folder
    checkpoint.mkdir()
    (checkpoint / "backbone.json").write_text(json.dumps({"speech_gestures": declared} if declared else {}))
    worker = PolicyWorker(checkpoint)
    worker.speech_director = director
    host = SimpleNamespace(clock=lambda: 0.)
    with caplog.at_level("INFO", logger="loopy.body_policy"):
        assert BodyPolicy(host, worker, Pose, speech_gestures="auto", fixes=True).speech_gestures == expected
    assert f"Speech gestures: {expected}" in caplog.text
    undeclared = "playful" if director or folder.startswith("trial-v62") else "checkpoint"
    assert BodyPolicy(host, worker, Pose, speech_gestures="auto").speech_gestures == undeclared
    assert BodyPolicy(host, worker, Pose, speech_gestures="checkpoint").speech_gestures == "checkpoint"


async def test_without_the_fixes_the_plans_stay_as_they_were(caplog):
    """The owner was promised that the default does not change until they say so."""
    from loopy.runtime.arguments import parser

    args = parser().parse_args([])
    assert args.body_motion == "plans" and not args.body_fixes

    # Pictures carry the pose at receipt, which is read only for the pictures that are kept.
    now, reads = [0.], []

    def pose():
        reads.append(now[0])
        return Pose(yaw=32 * now[0])

    worker = SimpleNamespace(uses_conversation=True, uses_visual_interest=True)
    body = BodyPolicy(body_host(now), worker, pose, camera_fps=4, camera_lag=args.body_camera_lag)
    body.visual_camera = dict(k=np.eye(3).tolist())
    for i in range(16):
        now[0] = i / 15
        body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    assert len(reads) == len(body.frames) < 8 and body.frames[-1][2][2] == 32 * body.frames[-1][0]
    assert "visual_camera" in body.observation(now[0])

    # A lost worker ends all motion.
    async def predict(_):
        raise EOFError

    closed = []

    async def close():
        closed.append(True)

    now = [10.]
    body = BodyPolicy(body_host(now), SimpleNamespace(predict=predict, close=close), Pose)
    body.offer_frame(np.zeros((180, 320, 3), np.uint8), 10., None)
    running = asyncio.create_task(body.run())
    await asyncio.sleep(.05)
    assert body.error == "EOFError" and closed == [True] and not body.ready() and not running.done()
    assert body.status()["fault"] == "EOFError"
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)

    # And a path is rehearsed with the torso where it is now.
    host = body_host([10.])
    host.motion.now = 10.
    host.motion._body_history.extend((10 - (20 - i) / 50, 2. * i) for i in range(21))
    assert getattr(BodyPolicy(host, worker, Pose)._rehearsal(), "torso", None) is None
    assert len(BodyPolicy(host, worker, Pose, fixes=True)._rehearsal().torso) == 13


async def test_status_says_why_plans_were_dropped_and_how_long_gemma_took():
    now, answers = [10.], []
    host = body_host(now)

    async def predict(_):
        now[0] += answers.pop(0)
        return turn()

    body = BodyPolicy(host, SimpleNamespace(predict=predict), Pose)
    for wait in (1.2, .3):
        answers.append(wait)
        body.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
        await body.decide()
    state = body.status()
    assert state["discard_reasons"] == {"too_late": 1} and state["discarded"] == 1 and state["admitted_plans"] == 1
    assert state["inference_ms"] == dict(p50=750, p95=1155, count=2)
    json.dumps(state)

"""Run the conversational controller against a fake clock and real reach checks."""

import asyncio
from copy import deepcopy
from dataclasses import astuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.body import Pose
from loopy.motion.body_policy import (
    BodyPolicy,
    checked_performance,
    decode_plan,
    empty_plan,
)
from loopy.motion.motion import Motion
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck
from loopy.motion.speech_motion import playful_plan
from loopy.runtime import config
from loopy.runtime.runtime import Scope

V62 = Path("trial-v62-wave-visibility")


def stock(count=4):
    p = empty_plan(9)
    p["count"] = count
    for i in range(count):
        p["axes"][i] = [1] * 9
        p["seconds"][i] = [0.32, 0.0]
        p["target"][i][1] = 0.1 if i % 2 == 0 else 0.0
    return p


@pytest.mark.parametrize(
    "gesture,n,axis,minimum",
    [
        ("nod", 4, "pitch", 18),
        ("shake", 3, "yaw", 27),
        ("delivery-pleased", 4, "roll", 10),
        ("delivery-curiosity", 4, "roll", 14),
        ("delivery-disappointment", 3, "right", 69),
    ],
)
def test_beat_has_visible_range_and_valid_path(gesture, n, axis, minimum):
    origin = Pose(right=-10, left=10)
    decoded = decode_plan(
        stock(n), origin, origin, ConversationalGoals, writer_origin=True
    )
    original = deepcopy(decoded[1])
    (samples, packet), changed = checked_performance(
        decoded, origin, origin, WriterCheck("refined"), gesture
    )
    assert changed and len(samples) <= 101 and samples[0] == origin
    assert np.ptp([getattr(p, axis) for p in samples]) >= minimum - 1e-6
    assert decoded[1] == original
    assert all((p.x, p.y, p.z, p.body) == (0, 0, 0, 0) for p in samples)
    replay = decode_plan(
        packet, origin, origin, ConversationalGoals, writer_origin=True
    )
    assert replay[0] == samples


def test_beat_never_borrows_axes_or_scales_an_unknown_gesture():
    packet = stock()
    packet["axes"][1][1] = 0
    assert playful_plan("nod", packet, Pose()) is None
    assert playful_plan("wave", stock(), Pose()) is None
    assert playful_plan("delivery-delight", stock(), Pose()) is None
    assert playful_plan("nod", stock(3), Pose()) is None
    assert playful_plan("nod", stock(), Pose(pitch=25)) is None


def test_alternate_can_fail_rehearsal_without_contaminating_fallback(monkeypatch):
    from loopy.motion import generated

    origin = Pose()
    plan = decode_plan(stock(), origin, origin, ConversationalGoals)
    attempts = []

    def check(path, start, reach, expected):
        attempts.append(reach.now)
        if max(q.pitch for q in path) > 8:
            reach.now += 1
            raise ValueError("clearance")

    monkeypatch.setattr(generated, "validate_path", check)
    result = checked_performance(plan, origin, origin, WriterCheck("refined"), "nod")
    assert result == (plan, False)
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    monkeypatch.setattr(
        generated,
        "validate_path",
        lambda *args: (_ for _ in ()).throw(ValueError("clearance")),
    )
    with pytest.raises(ValueError, match="clearance"):
        checked_performance(plan, origin, origin, WriterCheck("refined"), "nod")


def make_body(setting="auto", checkpoint=V62):
    now = [10.0]
    scope = Scope(1, 0)
    host = SimpleNamespace(
        clock=lambda: now[0],
        outputs=SimpleNamespace(motion_ready=True),
        motion=Motion(enabled=False, track=False, reach_model="refined"),
        runtime=SimpleNamespace(
            snapshot=SimpleNamespace(scope=scope), is_current=lambda s: s == scope
        ),
        connection_mode="network",
    )
    calls = []

    async def predict(obs):
        calls.append(obs)
        if len(calls) == 1:
            return dict(
                stock(), playback_turn="a", playback_phrase=0, playback_gesture="nod"
            )
        return empty_plan(9)

    worker = SimpleNamespace(
        uses_conversation=True,
        uses_words=True,
        uses_phrases=True,
        uses_celebration=True,
        checkpoint=checkpoint,
        predict=predict,
    )
    b = BodyPolicy(host, worker, Pose, speech_gestures=setting)
    b.offer_frame(np.zeros((180, 320, 3), np.uint8), now[0], None)
    b.marked_playback.receive("a", 960)
    b.marked_playback.words("a", "Yes, I can.")
    b.marked_playback.schedule("a", 10, 48000)
    return b, now, calls


@pytest.mark.parametrize("request_text,gesture", [
    ("Loopy, perform this line with pure joy. Show it in your voice and body.", "bright"),
    ("Now act heartbroken. Use the same words.", "disappointed"),
    ("Can you say that again with wonder?", "wonder"),
    ("Now sound calm and matter-of-fact.", "neutral"),
])
async def test_asked_for_reading_owns_only_one_audible_turn(request_text, gesture):
    body, now, calls = make_body()
    body.observe_dialogue("user_text", "u", 9.5, request_text)
    await body.decide()
    assert not body.samples
    now[0] += .25
    await body.decide()
    if gesture == "neutral":
        assert not body.samples
    else:
        assert body.speech_decisions[-1]["gesture"] == gesture
        assert body.speech_decisions[-1]["result"] == "admitted"
        assert body.speech_performance == ("a", 0, 3)
        assert not calls
    assert body.dialogue.reading_for("b", now[0]) is None
    body.interrupt_playback()
    assert not body.samples and body.dialogue.reading_for("a", now[0]) is None


@pytest.mark.parametrize("text", [
    "I'm heartbroken.", "I heard her say it with joy.", "Say happy birthday.",
    "Don't act surprised.", "Perform the happy dance.", "Look left and hold it.",
])
def test_no_actor_direction_from_incidental_words(text):
    from loopy.motion.dialogue import requested_reading

    assert requested_reading(text) is None


async def test_acting_survives_incidental_turn_until_real_interruption():
    body, now, _ = make_body()
    body.observe_dialogue("user_text", "u", 9.5, "Now act heartbroken.")
    now[0] += .25
    await body.decide()
    samples = body.samples
    assert samples

    async def glance(obs):
        pytest.fail("an incidental sound bearing cannot displace an explicit reading")

    body.worker.predict = glance
    now[0] += .25
    await body.decide()
    assert body.samples is samples and body.admitted == 1
    body.interrupt_playback()
    assert not body.samples


@pytest.mark.parametrize("start", [
    Pose(roll=-.217, pitch=-8.5363, yaw=23.7943, body=30.9094, x=-.0037, y=-.0022, z=-.0022),
    Pose(roll=-5.7121, pitch=-14.0878, yaw=19.1165, body=19.1135),
])
def test_recover_stuck_idle_gaze_then_fit_speech_without_losing_ears(start):
    from loopy.motion.generated import rehearsal_check, validate_path
    from loopy.motion.speech_motion import cache_rehearsal_boxes, directed_plan

    motion = Motion(initial=start, reach_model="refined")
    motion.body_policy = SimpleNamespace(
        can_follow_face=lambda now: True, sample=lambda now, hold: start,
        ears_in_motion=lambda now: False,
    )
    for i in range(25):
        motion.step(i / 50, .02)
    pose = motion.pose
    assert pose.yaw == pytest.approx(start.yaw)
    assert abs(pose.pitch - start.pitch) <= .5
    for gesture in ("bright", "disappointed", "wonder"):
        plan = decode_plan(directed_plan(gesture, pose), pose, pose, ConversationalGoals, writer_origin=True)
        check = cache_rehearsal_boxes(rehearsal_check(motion.reach))
        (samples, feedback), _ = checked_performance(plan, pose, pose, check, gesture, True)
        validate_path(samples, pose, rehearsal_check(motion.reach), {})
        assert np.ptp([p.right for p in samples]) >= 40
        assert np.ptp([p.roll for p in samples]) >= 4
        replay, _ = decode_plan(feedback, pose, pose, ConversationalGoals, writer_origin=True)
        np.testing.assert_allclose(list(map(astuple, replay)), list(map(astuple, samples)),
                                   rtol=0., atol=1e-12)


@pytest.mark.parametrize(
    "mode,checkpoint,changed",
    [
        ("auto", V62, True),
        ("auto", Path("models/v62/checkpoint"), True),
        ("auto", Path("models/v60/checkpoint"), False),
        ("auto", Path("older"), False),
        ("checkpoint", V62, False),
        ("playful", V62, True),
    ],
)
async def test_only_v62_opts_in_by_default(mode, checkpoint, changed):
    b, now, calls = make_body(mode, checkpoint)
    await b.decide()
    assert b.admitted == 1 and b.playful_admissions == int(changed)
    assert max(s.pitch for s in b.samples) == pytest.approx(11 if changed else 3)
    assert b.status()["speech_gestures"] == ("playful" if changed else "checkpoint")


@pytest.mark.parametrize(
    "mode,carry,reason",
    [
        ("auto", True, "ordinary"),
        ("checkpoint", False, "ordinary"),
        ("auto", False, "voice"),
        ("auto", False, "next turn"),
    ],
)
async def test_playback_boundaries_and_immediate_cut(mode, carry, reason):
    b, now, calls = make_body(mode)
    await b.decide()
    path = b.samples
    start = b.started
    b.marked_playback.receive("a", 23040)
    b.marked_playback.words("a", "Yes, I can. Right here.")
    now[0] = 10.61
    if reason == "voice":
        b.last_room_voice = (20.0, now[0])
    if reason == "next turn":
        b.marked_playback.schedule("other", 10.58, 24000)
    await b.decide()
    assert b.speech_continuations == int(carry)
    assert b.admitted == 1
    if carry:
        assert b.samples is path and b.started == start
        assert calls[-1]["celebration_phase"] == 3
        assert b.speech_performance == ("a", len("Yes, I can. "), 3)
        assert not b.marked_playback.observation(now[0])["playback_gesture_done"]
        b.interrupt_playback()
    assert not b.samples and b.speech_performance is None


async def test_cut_during_rehearsal_wins(monkeypatch):
    from loopy.motion import body_policy

    b, now, calls = make_body()
    original = body_policy.checked_performance
    loop = asyncio.get_running_loop()
    done = asyncio.Event()

    def intervene(*args):
        loop.call_soon_threadsafe(b.interrupt_playback)
        loop.call_soon_threadsafe(done.set)
        return original(*args)

    monkeypatch.setattr(body_policy, "checked_performance", intervene)
    await b.decide()
    await asyncio.wait_for(done.wait(), 1)
    assert not b.samples and b.playful_admissions == b.admitted == 0
    assert b.discarded == 1


def test_play_settings_migrate_and_allow_rollback(tmp_path):
    settings = config.play_defaults()
    settings.pop("speech_gestures", None)
    assert config.validate(settings)["speech_gestures"] == "auto"
    assert Path(settings["body_checkpoint"]).parts[-2:] == ("v62", "checkpoint")
    settings["speech_gestures"] = "checkpoint"
    settings["speech_director"] = None
    args = config.app_arguments(
        config.validate(settings), tmp_path / "ctl", tmp_path / "coord", tmp_path
    )
    assert args[args.index("--speech-gestures") + 1] == "checkpoint"


@pytest.mark.parametrize(
    "prior,words,expected",
    [
        ("", "Lin whispered, “What happened", "quotation"),
        ("", 'He shouted: "Come back', "quotation"),
        ("", 'Someone said, "One', None),
        ("", 'He said, "over here!"', None),
        ("Last round. ", "Oops, sorry", "double-take"),
        ("Okay! ", "Oh no, I", "double-take"),
        ("Okay! ", "Oh nowhere near", None),
        ("", "Oh no, wait", None),
        ("", '"I agree,"', None),
        ("", "They asked for help", None),
        ("", "", None),
    ],
)
def test_narration_uses_only_clear_audible_signals(prior, words, expected):
    from loopy.motion.speech_motion import narration

    obs = dict(
        playback_turn="a",
        playback_phrase=len(prior),
        playback_prior_words=prior,
        playback_words=words,
    )
    assert narration(obs) == expected
    assert narration(dict(obs, playback_words_tail=True)) is None
    assert narration(dict(obs, playback_gesture_done=True)) is None


@pytest.mark.parametrize(
    "mode,reason,expected",
    [
        ("auto", "quotation", 1),
        ("auto", "correction", 1),
        ("checkpoint", "quotation", 0),
        ("auto", "room", 0),
        ("auto", "pending", 0),
        ("auto", "hold", 0),
    ],
)
async def test_narration_plays_once_and_yields(mode, reason, expected):
    b, now, calls = make_body(mode)

    async def empty(obs):
        calls.append(obs)
        return empty_plan(9)

    b.worker.predict = empty
    story = 'Alex said, "Here we go'
    if reason == "correction":
        story = "Yes, I can. Oops, wait"
    b.marked_playback.receive("a", 23040)
    b.marked_playback.words("a", story)
    now[0] = 10.6
    if reason == "room":
        b.last_room_voice = (0, now[0])
    if reason == "hold":
        b.spoken_hold = True
    if reason == "pending":
        b.directive_token = object()
    await b.decide()
    assert b.narration_beats == expected
    assert b.admitted == expected
    if not expected:
        return
    assert b.speech_performance[2] == 3
    assert b.last_narration == (
        "double-take" if reason == "correction" else "quotation"
    )
    assert b.marked_playback.observation(now[0])["playback_gesture_done"] == (
        reason == "correction"
    )
    now[0] += 0.24
    await b.decide()
    assert b.admitted == 1
    b.interrupt_playback()
    assert not b.samples and b.speech_performance is None


def test_failed_checkpoint_cannot_be_revived_by_a_livelier_variant(monkeypatch):
    from loopy.motion import generated

    original = decode_plan(stock(), Pose(), Pose(), ConversationalGoals)
    calls = []

    def reject_original(samples, *args):
        calls.append(samples)
        if samples == original[0]:
            raise ValueError("clearance")

    monkeypatch.setattr(generated, "validate_path", reject_original)
    with pytest.raises(ValueError, match="clearance"):
        checked_performance(original, Pose(), Pose(), WriterCheck("refined"), "nod")
    assert calls == [original[0]]


def test_rehearsal_cache_is_private_and_exact():
    from loopy.motion.generated import rehearsal_check
    from loopy.motion.speech_motion import cache_rehearsal_boxes

    live = WriterCheck("refined")
    snapshot = cache_rehearsal_boxes(rehearsal_check(live))
    assert snapshot.table is not live.table and snapshot.servo is not live.servo
    query = dict(roll=1.0, pitch=0.0, yaw=0.0, body=0.0, x=0.0, y=0.0, z=0.0)
    for v in [query, query, dict(query, roll=1.001)]:
        assert snapshot.goal_gap(v) == live.goal_gap(v)
    assert snapshot.table.box_gap.cache_info().hits == 1
    assert not hasattr(live.table.box_gap, "cache_info")


async def test_antenna_accents_yield_to_a_lease_or_hold():
    for kind in ("free", "hold", "lease"):
        b, now, calls = make_body()
        m = b.host.motion
        if kind == "hold":
            m.expression.antenna_until = now[0] + 2
        if kind == "lease":
            m._effects["antennas"] = (object(), object())
            m._permits = lambda owner: True

        async def predict(obs):
            p = stock()
            for axes in p["axes"]:
                axes[5:7] = [0, 0]
            return dict(p, playback_turn="a", playback_phrase=0, playback_gesture="nod")

        b.worker.predict = predict
        await b.decide()
        assert b.playful_admissions == 1
        assert max(p.pitch for p in b.samples) == pytest.approx(11)
        assert any(p.left > 20 for p in b.samples) == (kind == "free")


@pytest.mark.parametrize("reject", [True, False])
async def test_short_speech_decision_survives_until_status_without_words(monkeypatch, reject):
    from loopy.motion import body_policy

    body, now, _ = make_body()
    if reject:
        def blocked(*args):
            raise ValueError("clearance")

        monkeypatch.setattr(body_policy, "checked_performance", blocked)
    await body.decide()
    body.clear_plan()
    assert body.status()["speech_decisions"] == [dict(
        t=now[0], gesture="nod", phrase=0, result="rejected" if reject else "admitted",
        reason="clearance" if reject else None,
    )]


async def test_new_antenna_lease_invalidates_inflight_accompaniment(monkeypatch):
    from loopy.motion import body_policy

    body, now, calls = make_body()
    original = body_policy.checked_performance

    def intervene(*args):
        body.host.motion.expression.antenna_until = now[0] + 5
        return original(*args)

    monkeypatch.setattr(body_policy, "checked_performance", intervene)
    await body.decide()
    assert body.discarded == 1 and not body.samples


@pytest.mark.parametrize(
    "change,allowed",
    [
        ("clean", True),
        ("punctuation", True),
        ("too late", False),
        ("cut", False),
        ("interrupted buffer", False),
        ("room", False),
        ("voice", False),
        ("hold", False),
        ("marked", False),
        ("next turn", False),
        ("queued turn", False),
        ("more audio", False),
        ("more words", False),
        ("already old", False),
        ("new cue", False),
        ("tilting", False),
        ("legacy", False),
        ("not response", False),
    ],
)
async def test_only_an_inflight_response_can_land_after_last_word(change, allowed):
    b, now, requests = make_body()
    b.worker.speech_director = change != "legacy"
    timeline = b.marked_playback
    timeline.clear()
    text = 'She said, "Welcome." That makes me happy'
    timeline.receive("a", 2400 if change == "already old" else 35520)
    timeline.words("a", text)
    timeline.schedule("a", 9.24, 19200)
    timeline.mark("a", 0, "quotation")
    clause = text.index("That")
    assert timeline.observation(now[0])["playback_phrase"] == clause

    async def predict(obs):
        requests.append(obs)
        now[0] += 0.20 if change == "too late" else 0.12
        if change == "cut":
            b.interrupt_playback()
        if change == "interrupted buffer":
            timeline.interrupt(now[0])
        if change == "marked":
            timeline.mark("a", clause, "answer-no")
        if change == "next turn":
            timeline.schedule("b", now[0] + 0.02, 480)
        if change == "queued turn":
            timeline.receive("b", 960)
        if change == "more audio":
            timeline.receive("a", 9600)
        if change == "more words":
            timeline.words("a", text + " for everyone")
        if change == "punctuation":
            timeline.words("a", text + ".")
        if change == "hold":
            b.hold_until = now[0] + 1
        if change == "new cue":
            b.pending_cue = ("a", clause, "double-take")
        if change == "voice":
            b.last_room_voice = (5.0, now[0])
        if change == "room":
            b.room_onset = now[0]
        if change == "tilting":
            b.mirroring_face_tilt = lambda: True
        return dict(
            stock(),
            playback_turn="a",
            playback_phrase=clause,
            playback_gesture="quotation" if change == "not response" else "bright",
        )

    b.worker.predict = predict
    await b.decide()
    assert len(requests) == 1
    assert b.admitted == int(allowed)
    assert timeline.observation(now[0]) == {"playback_words_tail": True}
    if allowed:
        assert timeline.turns["a"].last_phrase == clause
        assert timeline.turns["a"].last_gesture == "bright"
        assert not timeline.just_finished(
            now[0], "a", clause, text[clause:], "quotation", limit=0.12
        )

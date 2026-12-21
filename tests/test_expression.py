from random import Random

import numpy as np
import pytest

from loopy.motion.expression import (
    ANTENNA_LEAD_S,
    CLAMP,
    GESTURES,
    POSES,
    SLEW,
    AtEase,
    BeatSlot,
    CommandPause,
    Cue,
    Envelopes,
    Mood,
    Offsets,
    PosePlayer,
    Prosody,
    SentenceSplitter,
    StartleOrient,
    SulkHold,
    amplitude_gate,
    ant,
    bump,
    ease,
    heuristic_cue,
    mix_led,
    persona_allowed,
    plateau,
)


def test_offsets_add_scale_clamp_and_antenna_sign():
    assert ant(10) == (-10.0, 10.0)
    assert ant(10, 4)[0] == pytest.approx(-14.0)
    summed = Offsets(pitch=2, z=0.001) + Offsets(pitch=3)
    assert summed.pitch == 5 and summed.z == pytest.approx(0.001)
    assert Offsets(yaw=80).clamped().yaw == CLAMP["yaw"]
    assert abs(ease(0) ) < 1e-9 and abs(ease(1) - 1) < 1e-9
    assert bump(0) == 0 and abs(bump(0.5) - 1) < 1e-9
    assert plateau(0.5, 0.2, 0.2) == 1.0


def test_every_pose_within_clamp():
    for spec in POSES.values():
        clamped = spec.offsets.clamped()
        for f in ("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z"):
            assert getattr(spec.offsets, f) == pytest.approx(getattr(clamped, f))


@pytest.mark.parametrize("familiarity", [0.0, 0.2, 0.5, 1.0])
def test_idle_right_antenna_stays_clear_of_vertical_after_scaling(familiarity):
    from loopy.motion.expression import Expression

    expr = Expression(sway=False)
    expr.ease.value = familiarity
    expr.compose(10, .02)
    idle = expr.compose(12, .02)
    assert idle.right >= 12.0
    assert idle.left < -10.0
    assert POSES["rest"].offsets.left == -26.0


def test_antennas_lead_head_and_pose_holds():
    player = PosePlayer()
    player.goto_name("perk", 0.0)
    early = player.offsets(0.05)
    target = POSES["perk"].offsets
    assert abs(early.right) > 1.0
    assert abs(early.pitch) < 0.05 * abs(target.pitch) + 0.05
    assert abs(early.body) < 0.05
    held = player.offsets(2.0)
    assert held.right == pytest.approx(target.right, abs=0.2)
    assert held.pitch == pytest.approx(target.pitch, abs=0.2)
    later = player.offsets(4.0)
    assert later.pitch == pytest.approx(held.pitch, abs=0.05)


def test_mix_led_body_lags_head():
    a, b = Offsets(), Offsets(pitch=-10, body=12, right=-40)
    mid_head = mix_led(a, b, ANTENNA_LEAD_S + 0.08, 0.3)
    assert abs(mid_head.pitch) > 0.2
    assert abs(mid_head.body) < abs(mid_head.pitch)
    assert abs(mid_head.right) > abs(mid_head.pitch)


def test_micro_gestures_return_to_zero():
    dt = 0.02
    for name, gesture in GESTURES.items():
        prev = gesture.curve(0.0, gesture.max_amp)
        last = gesture.curve(1.0, gesture.max_amp)
        assert abs(prev.pitch) < 1.0
        assert abs(last.pitch) < 3.5 or name in ("disagree",)
        t = dt
        while t <= gesture.duration + 1e-9:
            u = t / gesture.duration
            off = gesture.curve(u, gesture.max_amp)
            for f in ("pitch", "yaw", "roll", "right", "left"):
                step = abs(getattr(off, f) - getattr(prev, f))
                limit = SLEW[f] * dt + (1.0 if name == "blink" else 0.1)
                assert step <= limit, (name, f, step, limit)
            prev = off
            t += dt


def test_beat_slot_latest_wins_and_skip_if_busy():
    slot = BeatSlot()
    assert slot.trigger("nod", 0.0, 8.0, "auto")
    assert not slot.trigger("shake", 0.05, 6.0, "auto")
    assert slot.trigger("shake", 1.3, 6.0, "auto")
    assert slot.beat.gesture.name == "shake"
    assert slot.trigger("beat_nod", 1.3, 2.0, "tool")
    slot.clear()
    assert slot.offsets(2.0) == Offsets()


@pytest.mark.parametrize("elapsed", [0.5, 0.8, 1.28])
def test_requested_nod_is_not_replaced_by_automatic_accents(elapsed):
    slot = BeatSlot()
    slot.trigger("nod", 10, 12, "tool")
    assert not slot.trigger("beat_nod", 10 + elapsed, 2, "auto")
    assert not slot.trigger("exhale", 10 + elapsed, 3, "auto")
    assert slot.beat.gesture.name == "nod"
    assert slot.trigger("beat_nod", 11.31, 2, "auto")


def test_speech_onset_preserves_requested_nod_but_revocation_clears_it():
    from loopy.motion.expression import Expression, SpeechSample

    expr = Expression(sway=True)
    expr.tracking = False
    expr.go_pose("rest", 10)
    expr.beats.trigger("nod", 10, 12, "tool")
    expr.compose(10.48, 0.02)
    expr.env.note_audible(10.5, 0.5)
    expr.prosody.samples.append(SpeechSample(10.5, Offsets(), 0.6, onset=True))
    expr.compose(10.5, 0.02)
    assert expr.beats.beat.gesture.name == "nod"
    assert expr.beats.source == "tool"
    expr.revoke_output(10.52)
    assert expr.beats.beat is None


def test_mood_sad_and_happy():
    mood = Mood()
    mood.set("sad", 1.0)
    for _ in range(80):
        mood.step(0.02)
    assert mood.offsets.pitch > 2.0
    assert mood.sway_gain < 0.7
    mood.set("happy", 1.0)
    for _ in range(80):
        mood.step(0.02)
    assert mood.sway_gain > 1.0


def test_envelopes_echo_gate_pause_thinking_turn_end():
    env = Envelopes()
    env.note_voiced(2.0, 0.4)
    w = env.weights(2.1, 0.5)
    assert w["speaking"] > 0.5
    env.note_mic_rms(1.5, 0.5, playing=False)
    assert env.user_voiced_at != 1.5 or env.audible_until >= 2.0
    env = Envelopes()
    env.user_voiced_at = 0.0
    env.last_input_transcript_at = 0.0
    w = env.weights(0.7, 0.5)
    assert w["thinking"] < 0.2
    env = Envelopes()
    env.user_voiced_at = 0.0
    env.last_input_transcript_at = 0.0
    w = env.weights(2.0, 0.5)
    assert w["thinking"] > 0.5
    env = Envelopes()
    env.note_voiced(1.0, 0.1)
    assert not env.turn_end(1.0)
    assert not env.turn_end(1.5)
    assert env.turn_end(1.85)


def test_envelopes_delegation_thinking_only_when_silent():
    env = Envelopes()
    env.delegation_enter()
    env.note_voiced(10.0, 0.2)
    w = env.weights(10.05, 0.5)
    assert w["speaking"] > w["thinking"]
    w = env.weights(1.0, 0.5)
    assert w["thinking"] > 0.5


def test_prosody_sine_onset_boundary_and_hold():
    prosody = Prosody()
    rate = 24000
    t = np.arange(int(rate * 0.4)) / rate
    silence = np.zeros(int(rate * 0.4), dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    now = 1.0
    lead = 0.25
    prosody.feed(silence, now + lead)
    now += 0.4
    prosody.feed(tone, now + lead)
    burst_at = now + lead
    now += 0.4
    prosody.feed(silence, now + lead)
    sample = prosody.at(burst_at + 0.2)
    assert sample is not None
    assert sample.env > 0.05 or abs(sample.sway.pitch) + abs(sample.sway.yaw) > 0
    onsets = [s for s in prosody.samples if s.onset]
    bounds = [s for s in prosody.samples if s.boundary]
    assert onsets
    assert bounds
    last = max(prosody.samples, key=lambda s: s.at)
    held = prosody.at(last.at + 0.05)
    assert held is not None
    decayed = prosody.at(last.at + 0.25)
    assert decayed is not None
    assert decayed.env <= held.env + 1e-6
    prosody.flush()
    assert prosody.at(10.0) is None


def test_sentence_splitter_and_heuristic_cues():
    splitter = SentenceSplitter()
    assert splitter.feed("Hello. ") == ["Hello."]
    assert heuristic_cue("Yes.") == Cue("beat", "nod", 4.0)
    assert heuristic_cue("No way.") == Cue("beat", "shake", 4.0)
    assert heuristic_cue("Wow!") == Cue("pose", "perk", 1.0)
    assert heuristic_cue("What?") == Cue("pose", "notice", 1.0)
    hits = sum(
        1
        for i in range(40)
        if heuristic_cue("Okay.", Random(i)) is not None
    )
    assert 5 <= hits <= 30
    assert heuristic_cue("Hello there") is None
    long = "word " * 40
    parts = splitter.feed(long)
    assert parts


def test_at_ease_child_stranger_and_warmup():
    ease = AtEase()
    assert ease.peeking()
    ease.note_child()
    assert ease.value == 1.0
    assert not ease.peeking()
    ease.note_stranger()
    assert ease.value <= 0.15
    ease.note_friendly(30.0)
    assert 0.5 < ease.value < 0.8
    shy = amplitude_gate(Offsets(pitch=-12, right=-50), 0.1)
    bold = amplitude_gate(Offsets(pitch=-12, right=-50), 1.0)
    assert abs(shy.right) < abs(bold.right)
    assert abs(shy.yaw) > abs(bold.yaw)
    assert persona_allowed(0.2) is False
    assert persona_allowed(0.8) is True


def test_mood_mirror_is_faster_than_set():
    fast, slow = Mood(), Mood()
    fast.mirror("sad", 1.0)
    slow.set("sad", 1.0)
    for _ in range(12):
        fast.step(0.02)
        slow.step(0.02)
    assert fast.strength > slow.strength + 0.15
    assert fast.offsets.pitch > slow.offsets.pitch


def test_startle_then_orient_not_freeze():
    seq = StartleOrient()
    seq.fire(0.0, source_yaw=18.0)
    first = seq.offsets(0.04)
    assert first is not None
    assert abs(first.right) > 30
    mid = seq.offsets(0.55)
    assert mid is not None
    assert mid.x > first.x
    assert abs(mid.yaw) > 4
    late = seq.offsets(1.3)
    assert late is not None
    assert late.x > 0
    assert not seq.active(2.0)


def test_sulk_holds_then_self_ends():
    sulk = SulkHold()
    sulk.start(0.0, duration=25.0)
    held = sulk.offsets(8.0)
    assert held is not None
    assert held.yaw > 15
    assert held.right > 0 or held.left < 0 or abs(held.right) > 10
    assert sulk.offsets(26.0) is None
    assert not sulk.active(26.0)


def test_command_pause_is_a_hold():
    pause = CommandPause()
    pause.start(1.0, hold=0.8)
    assert pause.holding(1.4)
    assert pause.offsets(1.4).pitch < 0
    assert not pause.holding(1.9)


def test_profile_poses_exist():
    for name in (
        "notice",
        "peek",
        "startle",
        "orient",
        "dream",
        "night",
        "detective",
        "explorer",
        "counsel",
        "wistful",
        "command",
        "sigh",
        "check_in",
    ):
        assert name in POSES or name in GESTURES
    rest = POSES["rest"].offsets
    assert rest.roll != 0 or rest.yaw != 0
    assert GESTURES["sigh"].duration == GESTURES["exhale"].duration


def test_scheduled_silence_is_not_speaking():
    env = Envelopes()
    env.note_voiced(11.6, 0.2)
    w = env.weights(10.0, 0.5)
    assert w["speaking"] < 0.2
    w = env.weights(11.65, 0.5)
    assert w["speaking"] > 0.5


def test_prosody_at_preserves_onset_and_boundary_once():
    from loopy.motion.expression import Offsets, SpeechSample

    p = Prosody()
    p.samples.append(
        SpeechSample(1.0, Offsets(pitch=1), 0.8, onset=True, boundary=True)
    )
    first = p.at(1.0)
    second = p.at(1.01)
    assert first.onset and first.boundary
    assert not second.onset and not second.boundary


def test_keep_gaze_false_does_not_face_track():
    from types import SimpleNamespace

    from loopy.motion.expression import Expression

    expr = Expression()
    expr.ease.value = 1.0
    expr.go_pose("lean", 0.0)
    face = SimpleNamespace(yaw=-20.0, pitch=5.0, seen=2.0)
    off = expr.compose(2.0, 0.02, face)
    assert off.yaw > 8
    assert abs(off.yaw + 20) > 10


def test_child_and_stranger_need_complete_sentences():
    from loopy.motion.expression import Expression

    expr = Expression()
    expr.note_user_text(0.0, "she")
    assert expr.ease.value < 0.5
    expr.note_user_text(0.1, "'s six.")
    assert expr.ease.value == 1.0
    shy = Expression()
    shy.note_user_text(0.0, "she's sixty.")
    assert shy.ease.value < 0.5
    known = Expression()
    known.note_user_text(0.0, "it's just me.")
    assert known.ease.value >= 0.55


def test_curt_imperative_starts_command_pause():
    from loopy.motion.expression import Expression

    expr = Expression()
    expr.note_user_text(1.0, "Look at me.")
    assert expr.command.holding(1.4)
    polite = Expression()
    polite.note_user_text(1.0, "Please look at me.")
    assert not polite.command.holding(1.4)


def test_mood_none_releases_sadness():
    mood = Mood()
    mood.mirror("sad", 1.0)
    for _ in range(40):
        mood.step(0.02)
    assert mood.strength > 0.5
    mood.mirror("none", 0.0)
    for _ in range(200):
        mood.step(0.02)
    assert mood.strength < 0.25


@pytest.mark.parametrize("ease", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("listening", [False, True])
def test_requested_nod_keeps_full_amplitude_across_familiarity(ease, listening):
    from loopy.motion.expression import Expression

    control, nod = Expression(), Expression()
    for expr in (control, nod):
        expr.ease.value = ease
        if listening:
            expr.note_user_text(9.0, "Please nod once.")
    nod.beats.trigger("nod", 9.2, 12.0, "tool")
    base = control.compose(9.85, 0.02)
    moved = nod.compose(9.85, 0.02)
    assert moved.pitch - base.pitch == pytest.approx(12.0, abs=0.01)


def test_compose_playback_is_silent_until_audible_at():
    from loopy.motion.expression import Expression

    expr = Expression()
    now = 10.0
    before = expr.compose(now, 0.02)
    pcm = np.full(480, 0.3, dtype=np.float32)
    expr.hear_playback(pcm, audible_at=now + 1.6)
    still = expr.compose(now + 0.05, 0.02)
    later = expr.compose(now + 1.7, 0.02)
    assert abs(still.yaw - before.yaw) < 2
    # After audible_at, sway/env may move the head.
    assert later is not None


def test_partial_speech_cancels_flourishes_without_waiting_for_sentence():
    from loopy.motion.expression import Expression

    expr = Expression()
    expr.beats.trigger("play_invite", 1.0, 6.0)
    expr.pending_take = "laugh"
    expr._armed = (Cue("pose", "perk"), 10.0)
    assert expr.note_user_text(1.2, "Actually") == []
    assert expr.env.is_listening(1.2)
    assert expr.beats.beat is None
    assert expr.pending_take is None and expr._armed is None
    expr.beats.trigger("nod", 1.3, 8.0, "tool")
    expr.note_user_text(1.4, " keep nodding")
    assert expr.beats.beat.gesture.name == "nod"


def test_attention_quiets_motion_but_preserves_tracking():
    from types import SimpleNamespace

    from loopy.motion.expression import Expression

    expr = Expression()
    expr.ease.value = 1.0
    expr.go_pose("lean", 0.0)
    samples = []
    for i in range(200):
        t = 2 + i * 0.02
        expr.hear_mic(t, 0.1)
        face = SimpleNamespace(yaw=-20.0 if i < 100 else 10.0, pitch=5.0, seen=t)
        off = expr.compose(t, 0.02, face)
        if i > 50:
            samples.append(off)
        assert off.yaw == pytest.approx(face.yaw, abs=0.02)
    assert max(s.pitch for s in samples) - min(s.pitch for s in samples) < 0.01
    assert max(s.z for s in samples) - min(s.z for s in samples) < 0.00001
    assert off.right < 0 < off.left  # attention, with asymmetry
    assert abs(off.right) != abs(off.left)
    rest = expr.compose(9.0, 0.5, None)
    assert rest != off


def test_echo_does_not_trigger_attention_but_transcript_barge_in_does():
    from loopy.motion.expression import Expression

    expr = Expression()
    expr.env.note_voiced(1.0, 1.0)
    expr.beats.trigger("play_invite", 1.0, 6.0)
    expr.hear_mic(1.2, 0.5)
    assert not expr.env.is_listening(1.2)
    assert expr.beats.beat is not None
    expr.note_user_text(1.3, "wait")
    assert expr.env.is_listening(1.3)
    assert expr.beats.beat is None


def test_transcript_is_turn_state_but_not_the_listening_cue():
    env = Envelopes()
    env.note_input_transcript(1.0)
    assert env.is_listening(1.0) and not env.is_hearing(1.0)
    assert env.weights(1.1, 0.5)["listening"] == 0.0
    # Thinking still waits THINK_AFTER_S (1.5 s) after the transcript.
    assert env.weights(2.4, 0.5)["thinking"] == 0.0
    assert env.weights(2.6, 0.5)["thinking"] == 1.0
    env.note_mic_rms(5.0, 0.2, playing=False)
    assert env.is_listening(5.0) and env.is_hearing(5.0)
    assert env.weights(5.0, 0.5)["listening"] == 1.0


def _antenna_path(transcript_at=None, speech_s=2.0, total_s=4.0, dt=0.02):
    """Commanded antennas while a person speaks, then goes quiet; optional transcript."""
    from loopy.motion.motion import Motion

    motion = Motion(track=False)
    motion.expression.ease.value = 1.0
    motion.step(10.0, dt)
    for _ in range(150):
        motion.step(motion.now + dt, dt)
    start, path = motion.now, [(0.0, motion.pose.right, motion.pose.left)]
    for i in range(1, round(total_s / dt) + 1):
        now = start + i * dt
        motion.expression.hear_mic(now, 0.2 if i * dt <= speech_s else 0.001)
        if transcript_at is not None and abs(i * dt - transcript_at) < dt / 2:
            motion.expression.note_user_text(now, "Hey Loopy, what is that?")
        pose = motion.step(now, dt)
        path.append((i * dt, pose.right, pose.left))
    return motion, np.array(path)


# Live sends inputTranscription at activityEnd: 0.6 s silence after the last word plus
# latency. 2.3 s lands inside the mic's 0.6 s hold, 2.7 and 3.2 s after it.
@pytest.mark.parametrize("transcript_at", [2.3, 2.7, 3.2])
def test_transcript_arrival_commands_no_antenna_move(transcript_at):
    motion, heard = _antenna_path(transcript_at)
    _, quiet = _antenna_path(None)
    after = heard[1:, 0] >= transcript_at
    speed = np.abs(np.diff(heard[:, 1:], axis=0)).max(axis=1) / 0.02
    # The mishearing analysis counted > 2 rad/s (115 deg/s) as a fast antenna move.
    assert speed[after].max() < np.degrees(2.0)
    # The antennas follow the mic alone: identical with and without the transcript.
    np.testing.assert_array_equal(heard[:, 1:], quiet[:, 1:])
    env = motion.expression.env
    assert env.user_voiced_at == pytest.approx(env.last_input_transcript_at)  # turn state kept
    assert env.last_input_transcript_at - env.user_heard_at == pytest.approx(transcript_at - 2.0)


def test_speech_energy_still_raises_the_listening_cue():
    _, path = _antenna_path(None)
    rest = path[0, 1:]
    speaking = path[(path[:, 0] > 0.5) & (path[:, 0] <= 2.0), 1:]
    # Antennas perk to the attentive pose (right more negative, left more positive).
    assert (speaking[:, 0] < rest[0] - 15).all() and (speaking[:, 1] > rest[1] + 10).all()
    # The cue releases after the mic's 0.6 s hold, and not as a snap.
    assert np.abs(path[-1, 1:] - rest).max() < 3
    after = path[1:, 0] > 2.0
    speed = np.abs(np.diff(path[:, 1:], axis=0)).max(axis=1) / 0.02
    assert speed[after].max() < np.degrees(2.0)


def playful_expression(*, familiar=True, user="Let's play a game.", reply="Ready for a riddle?"):
    from loopy.motion.expression import Expression

    expr = Expression(sway=False)
    expr.ease.value = 1.0 if familiar else 0.1
    expr.compose(0.0, 0.02)
    expr.note_user_text(1.0, user)
    expr.compose(1.0, 0.02)
    expr.note_output_text(1.8, reply)
    expr.env.note_voiced(3.4, 0.6)  # preserve the chosen playback reserve
    return expr


def advance_expression(expr, start=1.82, end=5.0):
    for t in np.arange(start, end, 0.02):
        expr.compose(float(t), 0.02)


def test_play_invitation_waits_for_heard_reply_and_does_not_repeat():
    expr = playful_expression()
    advance_expression(expr, end=4.5)
    assert not expr.play_invited
    advance_expression(expr, start=4.5, end=5.2)
    assert expr.play_invited
    assert expr.beats.beat.gesture.name == "play_invite"
    advance_expression(expr, start=5.2, end=10.0)
    assert expr.beats.beat is None
    assert expr.player.name == "rest"
    expr.note_user_text(11.0, "Let's play a game.")
    expr.note_output_text(11.8, "Ready for a riddle?")
    expr.env.note_voiced(13.4, 0.6)
    advance_expression(expr, start=11.82, end=16.0)
    assert not expr.beats.beat or expr.beats.beat.gesture.name != "play_invite"


@pytest.mark.parametrize("kwargs", [
    {"familiar": False},
    {"user": "Explain game theory."},
    {"user": "I want to play music.", "reply": "Ready to play a song?"},
    {"user": "We can’t play a game."},
    {"user": "I don't want to play."},
    {"reply": "No game now."},
    {"reply": "The weather is fine."},
])
def test_play_invitation_needs_a_clear_playful_exchange(kwargs):
    expr = playful_expression(**kwargs)
    advance_expression(expr, end=12.0)
    assert not expr.play_invited


@pytest.mark.parametrize("blocker", ["delegation", "speech", "antenna_command", "disabled", "interruption"])
def test_play_invitation_expires_instead_of_surprising_user_later(blocker):
    expr = playful_expression()
    if blocker == "delegation":
        expr.env.delegation_enter()
    elif blocker == "speech":
        expr.env.note_voiced(3.4, 10)
    elif blocker == "antenna_command":
        expr.antenna_hold = Offsets(right=-30, left=30)
        expr.antenna_until = 15.0
    elif blocker == "disabled":
        expr.expressiveness = 0.0
    else:
        expr.note_user_text(2.0, "Actually")
    advance_expression(expr, end=12.0)
    assert not expr.play_invited
    expr.env.delegation_leave()
    expr.expressiveness = 1.0
    advance_expression(expr, start=12.0, end=20.0)
    assert not expr.play_invited


def test_play_invitation_requires_actual_audible_turn():
    expr = playful_expression()
    expr.env._voiced.clear()
    expr.env.audible_until = 0.0
    advance_expression(expr, end=12.0)
    assert not expr.play_invited


def test_explicit_invitation_replays_and_respects_composed_motion_limits():
    from loopy.motion.expression import FIELDS
    from loopy.motion.motion import Face, Motion

    motion = Motion(sway=False)
    motion.expression.ease.value = 1.0
    motion.expression.play_invited = True  # automatic budget spent
    motion.step(10.0, 0.02)
    for start in (11.0, 15.0):
        motion.now = start
        assert motion.express("play_invite") == "Queued play_invite."
        started = False
        previous = motion.pose
        for t in np.arange(start, start + 3.6, 0.02):
            motion.face = Face(48.0, 28.0, t)
            pose = motion.step(float(t), 0.02)
            if motion.expression.beats.beat is not None:
                assert motion.expression.beats.beat.gesture.name == "play_invite"
                started = True
            for f in FIELDS:
                assert abs(getattr(pose, f)) <= CLAMP[f] + 1e-9
                assert abs(getattr(pose, f) - getattr(previous, f)) <= SLEW[f] * 0.02 + 1e-9
            assert abs(pose.yaw - pose.body) <= 65
            previous = pose
        assert started  # A moving head brakes first; the invitation then starts.


def test_interrupted_reply_cannot_rearm_automatic_flourishes():
    from loopy.motion.expression import Expression

    expr = Expression()
    expr.note_output_text(1.0, "Wow!")
    expr.note_user_text(1.1, "Actually")
    assert expr.note_output_text(1.2, "Amazing!") == []
    assert expr._armed is None
    assert expr.pending_take is None

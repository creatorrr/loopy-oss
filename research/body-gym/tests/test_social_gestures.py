from unittest.mock import Mock

import numpy as np
import pytest
from body_gym.actions import empty_action
from body_gym.social_gestures import (
    FAMILIES,
    FEATURE_COUNT,
    SocialGestures,
    directed_family,
)
from body_gym.waypoint_timing import rehearses


@pytest.mark.parametrize(
    "text, family",
    [
        ("Could you please wave back?", "wave"),
        ("Can you wave to me?", "wave"),
        ("Show me how happy you are.", "happy"),
        ("Gently nod your head once.", "nod"),
        ("Don't wave back.", None),
        ("They asked me to wave back.", None),
        ("Nod twice.", None),
        ("Wave back but keep your head steady.", None),
    ],
)
def test_directed_gestures_respect_scope(text, family):
    assert directed_family(text) == family


def test_repeated_directive_does_not_append_ordinary_command():
    model = SocialGestures.__new__(SocialGestures)
    policy = Mock()
    obs = dict(
        system2_directed=True, system2_first_observation=False, instruction="Wave back."
    )
    original = dict(empty_action(9), count=1)
    assert model.replace(policy, obs, original)["count"] == 0
    obs.update(system2_first_observation=True, instruction="Do not wave back.")
    assert model.replace(policy, obs, original)["count"] == 0


def test_wave_at_a_pitched_physical_pose_rehearses_from_the_writer(tmp_path):
    weights = np.zeros((len(FAMILIES), FEATURE_COUNT, 16))
    weights[FAMILIES.index("wave"), 0] = [
        -2.8, 8.12, 5.38, .27, 2.47, 1.05, -1.79, .25,
        -2.02, -6.49, 4.04, .27, 0., 0., 0., .29,
    ]
    path = tmp_path / "social-gestures.npz"
    np.savez(path, weights=weights)
    model = SocialGestures(path)
    measured = (-1.09, -13.57, 22.89, 9.49, -28., 20., -.00051, -.00111, -.00099)
    commanded = (-.015, -12.06, 19., 12.35, -28., 20., 0., 0., .001)
    modes = (.45, .85, .90)
    assert model.propose("wave", measured, 8, modes) is None
    wave = model.propose("wave", measured, 8, modes, commanded_state=commanded)
    assert wave is not None and wave["count"] == 4
    assert rehearses(wave, measured, commanded_state=commanded)


def test_graded_pleasure_and_other_owners_keep_their_action():
    model = SocialGestures.__new__(SocialGestures)
    obs = dict(
        system2_directed=False, instruction="Attend to the conversation and the room."
    )
    policy = Mock()
    for original in (
        dict(
            empty_action(9),
            count=3,
            playback_turn="a",
            playback_phrase=1,
            playback_gesture="delivery-delight",
            celebration_phase=0,
        ),
        dict(
            empty_action(9),
            count=2,
            playback_turn="a",
            playback_phrase=1,
            playback_gesture="delivery-pleased",
        ),
        dict(empty_action(9), count=1, room_impact=True),
        dict(empty_action(9), count=1, celebration_yield=True),
    ):
        assert model.replace(policy, obs, original) is original


def test_recovery_wave_preserves_an_elevated_endpoint_and_ordinary_waves(tmp_path):
    from body_gym.social_gestures import CHANNELS, LIMITS

    weights = np.zeros((len(FAMILIES), FEATURE_COUNT, 16))
    weights[-1, 0] = [-3, 8, 5, .28, 2.5, 1, -2, .28, -2, -6, 4, .28, 0, 0, 0, .32]
    recovery = np.zeros((FEATURE_COUNT + 4, 16))
    recovery[0] = [2, 0, 0, .24, 4, 7, 0, .32, 2, -6, 0, .32, 0, 0, 0, .38]
    np.savez(tmp_path / "old.npz", weights=weights)
    np.savez(tmp_path / "new.npz", weights=weights, wave_recovery=recovery)
    old, new = [SocialGestures(tmp_path / name) for name in ("old.npz", "new.npz")]
    modes = (.45, .85, .90)
    neutral = (0., 0., 3., 0., -12., 12., 0., 0., 0.)
    elevated = (0., -14.1, 3.17, 0., -12., 12., 0., 0., -.0000577)
    for kind in ("wave", "nod", "happy"):
        prior = old.propose(kind, neutral, 8, modes)
        trial = new.propose(kind, neutral, 8, modes)
        assert prior is not None
        for key in prior:
            np.testing.assert_array_equal(trial[key], prior[key])
    assert old.propose("wave", elevated, 8, modes, commanded_state=elevated) is None
    wave = new.propose("wave", elevated, 8, modes, commanded_state=elevated)
    assert wave is not None and rehearses(wave, elevated, commanded_state=elevated)
    np.testing.assert_allclose(wave["target"][-1, list(CHANNELS)] * LIMITS,
                               [elevated[1], elevated[0], elevated[8]*1000], atol=1e-6)


@pytest.mark.parametrize("verbal", [True, False])
def test_social_waves_cycle_across_distinct_reachable_phrases(verbal, tmp_path):
    from body_gym.wave_variations import EARS, HEAD, LIMIT

    weights = np.zeros((len(FAMILIES), FEATURE_COUNT, 16))
    weights[FAMILIES.index("wave"), 0] = [-3, 8, 5, .28, 2.5, 1, -2, .28, -2, -6, 4, .28, 0, 0, 0, .32]
    np.savez(tmp_path / "social.npz", weights=weights)
    model = SocialGestures(tmp_path / "social.npz")
    policy = Mock()
    policy.style_bank.request.return_value = "release"
    policy.style_bank.style_index.return_value = 8
    policy.style_bank.language.resolve.return_value = ["shy"]
    state = [0., -4., 2., 0., -12., 12., 0., 0., 0.]
    obs = dict(system="shy", instruction="Wave back." if verbal else "Attend.",
               modes=(.1, .35, .2), state=state, wave_command_origin=state, remaining=[0.])
    if verbal:
        obs.update(system2_directed=True, system2_first_observation=True)
    else:
        # The first greeting interrupts an in-progress idle scan.
        obs.update(hand_wave_stamp=4., remaining=[.3], wave_may_interrupt=True)
    history, actions = [], []
    for _ in range(4):
        wave = model.replace(policy, dict(obs, recent_wave_variants=history[-2:]), empty_action(9))
        history.append(wave["wave_variant"])
        actions.append(wave)
        assert wave["wave_shape"] == "full"
        wire = {key: wave[key] for key in ("count", "axes", "target", "seconds")}
        assert rehearses(wire, state, commanded_state=state)
        assert wave.get("hand_wave_stamp") == (None if verbal else 4.)
        np.testing.assert_allclose(wave["target"][-1, HEAD + EARS] * LIMIT[HEAD + EARS], [-4, 0, 0, -12, 12])
    assert history == ["peek", "bounce", "sweep", "peek"]
    peek, bounce, sweep = actions[:3]
    ear_spans = np.ptp(peek["target"][:, EARS], axis=0)
    assert ear_spans[0] > 3 * ear_spans[1]
    assert np.ptp(bounce["target"][:, HEAD[0]]) > np.ptp(peek["target"][:, HEAD[0]])
    assert np.ptp(sweep["target"][:, HEAD[1]]) > np.ptp(bounce["target"][:, HEAD[1]])
    assert np.corrcoef(bounce["target"][:, EARS].T)[0, 1] < -.9
    assert np.corrcoef(sweep["target"][:, EARS].T)[0, 1] > .9


def test_wave_prefers_requested_tempo_then_current_affect_then_least_recent():
    from body_gym.wave_variations import wave_order

    excited, subdued = (.8, .9, .5), (-.5, .2, .2)
    assert wave_order(excited, 0, [])[0] == "bounce"
    assert wave_order(subdued, 0, [])[0] == "peek"
    assert wave_order(excited, -1, [])[0] == "peek"
    assert wave_order(subdued, 1, [])[0] == "bounce"
    assert wave_order(excited, 0, ["bounce", "peek"]) == ["sweep", "bounce", "peek"]


def test_direct_wave_shortcut_only_claims_fresh_quiet_requests():
    model = SocialGestures.__new__(SocialGestures)
    wave = dict(empty_action(9), count=4, wave_variant="bounce")
    model.replace = Mock(return_value=wave)
    policy = Mock()
    request = dict(instruction="Wave back.", system2_directed=True, system2_first_observation=True, recent_wave_variants=[])
    assert model.fresh_directed_wave(policy, request) is wave
    for change in (dict(system2_first_observation=False), dict(playback_turn="me"), dict(own_audio=np.ones(16)),
                   dict(room_onset_age=0.), dict(celebration_phase=1), dict(instruction="Don't wave back.")):
        assert model.fresh_directed_wave(policy, request | change) is None
    assert model.replace.call_count == 1


def test_wave_requires_a_readable_neck_excursion_and_a_return_to_the_fixation():
    from body_gym.wave_variations import head_greeting

    from loopy.motion.body import Pose

    start = Pose(yaw=18., pitch=-9.)
    assert not head_greeting([start, Pose(yaw=18., pitch=-9., right=-70., left=70.), start])
    assert not head_greeting([start, Pose(yaw=18., pitch=-7., roll=4.), start])
    assert head_greeting([start, Pose(yaw=18., pitch=1., roll=4.), start])
    assert head_greeting([start, Pose(yaw=18., pitch=-9., roll=12.), start])
    assert not head_greeting([start, Pose(yaw=18., pitch=-9., roll=12.), Pose(yaw=18., pitch=-4.)])


def test_wave_can_align_a_split_torso_before_a_visible_greeting():
    from body_gym.wave_variations import AXES, expressive_wave, head_greeting

    from loopy.motion.body import Pose
    from loopy.motion.body_policy import decode_plan
    from loopy.motion.pose_goals import ConversationalGoals

    command = [-.477172, -6.829403, -11.538460, 17.547090, -21.234484, 28.792770, -.000192807, .000048199, .001]
    measured = [-4.85, -11.45, -12.8, 15.82, *command[4:6], -.00086, -.00144, -.00154]
    recent = []
    for expected in ("peek", "bounce", "sweep"):
        wave = expressive_wave(None, measured, (.1, .35, .2), 0, recent[-2:], commanded_state=command)
        assert wave["wave_variant"] == expected and wave["wave_shape"] == "align_then_bow"
        wire = {k: wave[k] for k in ("count", "axes", "target", "seconds")}
        samples, _ = decode_plan(wire, Pose(*measured), Pose(*command), ConversationalGoals, writer_origin=True)
        assert head_greeting(samples)
        assert samples[-1].yaw == samples[0].yaw
        assert abs(samples[-1].body - samples[-1].yaw) < abs(samples[0].body - samples[0].yaw)
        assert wave["axes"][:, AXES.index("body_yaw_deg")].all()
        recent.append(expected)


def test_a_wave_without_a_clear_head_path_is_reported_and_does_not_consume_a_choice(monkeypatch):
    from body_gym import wave_variations

    monkeypatch.setattr(wave_variations, "expressive_wave", lambda *args, **kwargs: None)
    model = SocialGestures.__new__(SocialGestures)
    model.propose = Mock(return_value=None)
    policy = Mock()
    policy.style_bank.request.return_value = "release"
    policy.style_bank.language.resolve.return_value = ["shy"]
    obs = dict(system="shy", instruction="Wave back.", modes=[.1, .4, .2], remaining=[0.],
               state=[0.] * 9, system2_directed=True, system2_first_observation=True, recent_wave_variants=[])
    result = model.fresh_directed_wave(policy, obs)
    assert result["count"] == 0 and result["wave_deferred_reason"] == "no_clear_head_path"
    original = dict(empty_action(9), count=1, visual_exposure=12.)
    result = model.replace(policy, obs | dict(system2_directed=False, hand_wave_stamp=12.), original)
    assert result["visual_exposure"] == 12. and result["wave_deferred_reason"] == "no_clear_head_path"
    assert "wave_variant" not in result and "hand_wave_stamp" not in result


def test_learned_wave_order_keeps_writer_fallback(monkeypatch):
    from body_gym import wave_variations as waves

    pose = (0., -8., 5., 2., -12., 12., 0., 0., 0.)
    rejected, accepted = empty_action(9), empty_action(9)
    for proposal in (accepted, rejected):
        proposal["count"] = 4
        proposal["seconds"][:, 0] = .25
    student = Mock()
    student.output.return_value = np.array([.2, .9])
    monkeypatch.setattr(waves, "wave_candidates", lambda *a, **kw: iter([("full", accepted), ("bow", rejected)]))
    rehearsed = []
    def admissible(action, *args, **kwargs):
        rehearsed.append(action)
        return action is accepted
    monkeypatch.setattr(waves, "rehearses", admissible)
    result = waves.expressive_wave(None, pose, (.1, .35, .2), 0, [], commanded_state=pose, student=student)
    assert rehearsed[0] is rejected and rehearsed[1] is accepted
    assert result["wave_shape"] == "full"

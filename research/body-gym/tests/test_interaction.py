"""CPU-only regression tests. No recordings, model downloads or physical robot."""

import numpy as np
import pytest
import torch
from body_gym.controller import pack
from body_gym.interaction.acoustic import HISTORY, STEP, features, targets
from body_gym.interaction.attention import AttentionForecast
from body_gym.interaction.decoder import Decoder
from body_gym.interaction.evaluate import trace
from body_gym.interaction.panel import window
from body_gym.interaction.runtime import Trial, interpolate, knots
from body_gym.interaction.shape import ANCHORS, SCALE, inputs, mirror
from body_gym.interaction.timing import Timing

from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck


@pytest.mark.parametrize("kind", ["transformer", "gru"])
def test_forecast_cannot_read_future(kind):
    rng = np.random.default_rng(6)
    pcm = rng.normal(size=(STEP * 12, 2)) * 0.01
    x = features(pcm)
    pcm[STEP * 6 :] = 0
    y = features(pcm)
    assert np.array_equal(x[:6], y[:6])
    assert x.shape == (12, 30)
    model = Timing(kind).eval()
    with torch.no_grad():
        a, b = model(torch.from_numpy(np.stack([x, y])))
    torch.testing.assert_close(a[:6], b[:6])
    assert not torch.equal(a[6:], b[6:])


def test_targets_predict_activity_after_audible_prefix():
    vad = np.zeros((400, 2), bool)
    vad[:5, 0] = True
    vad[14:19, 1] = True
    vad[27:32] = True
    y = targets(vad)
    assert y.shape == (80, 4, 6)
    assert y[0, 0, :3].tolist() == [0, 1, 0]
    assert y[0, 0, 5] == 1
    assert y[0, 1, :4].tolist() == [1, 1, 1, 1]
    assert not y[0, 2].any()


def test_window_excludes_queued_audio():
    x = np.arange(100, dtype=np.float32)
    np.testing.assert_array_equal(window(x, 3, 5), [0, 0, 0, 1, 2])
    np.testing.assert_array_equal(window(x, 90, 4), [86, 87, 88, 89])
    np.testing.assert_array_equal(window(x, 102, 4), [98, 99, 0, 0])


def test_irregular_chunks_and_reset(tmp_path):
    torch.save(
        dict(kind="gru", model=Timing("gru").state_dict()), tmp_path / "timing.pt"
    )
    torch.save(AttentionForecast().state_dict(), tmp_path / "attention.pt")
    trial = Trial(tmp_path, "A")
    x = (
        np.random.default_rng(44)
        .normal(size=(STEP * (HISTORY + 2) + 7, 2))
        .astype(np.float32)
    )
    for chunk in np.array_split(x, 39):
        trial.observe(chunk, np.zeros(12))
    assert len(trial.tail) == 7 and len(trial.track) == 32
    np.testing.assert_allclose(trial.history, features(x[:-7])[-HISTORY:])
    assert trial.forecast()[0].shape == (4, 6)
    trial.reset()
    assert trial.forecast() is None and len(trial.tail) == len(trial.track) == 0
    with pytest.raises(ValueError):
        trial.observe(np.full((STEP, 2), np.nan))


def test_interlocks_preempt_proposals(tmp_path, monkeypatch):
    trial = Trial(tmp_path, "v62")
    monkeypatch.setattr(trial, "forecast", lambda: (np.ones((4, 6)), 0.0))
    a = dict(playback_gesture="nod", count=1)
    assert trial.gate(a) == "defer"
    assert trial.gate(dict(count=0)) == "continue"
    assert trial.gate(dict(count=1)) == "pass"
    assert trial.gate(a, revoked=True) == "cancel"
    assert trial.gate(dict(count=0), held=True) == "cancel"


@pytest.mark.parametrize("kind", ["residual", "flow"])
def test_shape_targets_endpoints_and_decoder(kind):
    y = np.random.default_rng(21).normal(size=(51, 9)) * SCALE
    np.testing.assert_array_equal(y, mirror(mirror(y)))
    c, prior, size = inputs(y, np.zeros(9), 1.4, "joy")
    np.testing.assert_allclose(
        prior[ANCHORS] * size * SCALE, (y - y[0])[ANCHORS], atol=1e-7
    )
    with torch.no_grad():
        z = Decoder(kind).eval().sample(torch.from_numpy(c)[None])
    assert z.shape == (1, 51, 9) and z.abs().max() <= 0.25
    torch.testing.assert_close(z[:, [0, -1]], torch.zeros(1, 2, 9), atol=1e-6, rtol=0)


@pytest.mark.parametrize("smooth", [False, True])
def test_stops_are_preserved(smooth):
    packet = dict(count=3, seconds=[[0.32, 0], [0.32, 0.16], [0.32, 0]])
    k = knots(packet)
    x = np.zeros((k[-1] + 1, 9))
    x[k, 2] = [0, 2, 2, 4, 4, 0, 0]
    y = interpolate(x, packet, smooth=smooth)
    np.testing.assert_allclose(y[k], x[k], atol=1e-8)
    np.testing.assert_allclose(y[k[3] : k[4] + 1, 2], 4)
    assert np.all(np.diff(y[: k[3] + 1, 2]) >= 0)
    assert np.all(np.diff(y[k[4] :, 2]) <= 0)


def test_sparse_axis_terminal_target_and_writer_cancel(tmp_path):
    torch.save(
        dict(kind="flow", model=Decoder("flow").state_dict()), tmp_path / "decoder.pt"
    )
    trial = Trial(tmp_path, "B")
    a = pack(
        [
            ({"pitch_deg": 2, "roll_deg": 1}, 0.4, 0.08),
            ({"pitch_deg": 4}, 0.4, 0),
            ({"pitch_deg": 0}, 0.4, 0),
        ],
        goal_type=ConversationalGoals,
    )
    a.update(listener_tone="warm")
    pose = Pose(right=-10, left=10)
    check = WriterCheck("refined")
    before = check.now
    path, packet, _ = trial.proposal(a, pose, pose, check=check)
    assert check.now == before
    np.testing.assert_array_equal(packet["axes"], a["axes"])
    np.testing.assert_allclose(path[-1, :3], [1, 0, 0], atol=1e-6)
    changed = trial.retarget(packet, path, np.zeros(9), "joy")
    assert changed["target"][0][2] == packet["target"][0][2]
    assert changed["target"][2] == packet["target"][2]
    _, ctrl = trace(path, packet, cut=12)
    assert np.ptp(ctrl[13:], axis=0).max() < 1e-5
    with pytest.raises(ValueError):
        trial.proposal(dict(a, target=np.full((4, 9), np.nan)), pose, pose)


def test_rejected_candidate_cannot_change_base_or_writer(tmp_path, monkeypatch):
    from body_gym.interaction import runtime

    a = pack(
        [({"pitch_deg": 2}, 0.40, 0), ({"pitch_deg": 4}, 0.40, 0)],
        goal_type=ConversationalGoals,
    )
    a["listener_tone"] = "warm"
    pose = Pose(right=-10, left=10)
    base, _, _ = Trial(tmp_path, "v62").proposal(a, pose, pose)
    original = runtime.validate_path
    calls = []

    def check(samples, origin, state, expected):
        calls.append(state)
        if len(calls) > 1:
            raise ValueError("clearance")
        return original(samples, origin, state, expected)

    monkeypatch.setattr(runtime, "validate_path", check)
    path, _, info = Trial(tmp_path, "curve").proposal(a, pose, pose)
    assert len(calls) == 2 and calls[0] is not calls[1]
    assert info["source"] == "v62" and info["attempts"] == ["clearance"]
    np.testing.assert_array_equal(path, base)

"""CPU-only stream, gesture and arbitration regression cases for the second pilot."""

import asyncio
from dataclasses import astuple
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from body_gym.controller import pack
from body_gym.interaction.runtime import jerk, knots, rehearse
from body_gym.interaction.sequence import perform, spline
from body_gym.interaction.sequence.augment import arrays
from body_gym.interaction.sequence.codec import align, convert
from body_gym.interaction.sequence.fit_codec import factory
from body_gym.interaction.sequence.forecast import KINDS, Projection
from body_gym.interaction.sequence.frontend import BLOCK, DIM, Streaming, integer_pcm
from body_gym.interaction.sequence.moving import intervention
from body_gym.interaction.sequence.perform import Performer, echo
from body_gym.interaction.sequence.repertoire import packet
from body_gym.interaction.sequence.rollout import ReplayWorker, Simulator
from body_gym.interaction.sequence.scenes import Scene
from body_gym.interaction.sequence.score_laugh import Trigger, bouts
from body_gym.interaction.sequence.stream_codec import RateConverter

from loopy.motion.body import Pose
from loopy.motion.body_policy import empty_plan
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck


def test_feature_stream_boundaries_and_targets():
    pytest.importorskip("webrtcvad")
    rng = np.random.default_rng(13)
    x = rng.normal(0, 0.04, (115 * BLOCK + 37, 2)).astype(np.float32)
    x[2 * BLOCK : 9 * BLOCK, 0] = 0
    stream = Streaming()
    features = np.concatenate([stream.push(piece) for piece in np.array_split(x, 121)])
    assert features.shape == (115, 2, DIM) and len(stream.tail) == 37
    expected = Streaming().push(x)
    np.testing.assert_allclose(features, expected, atol=1.0e-6)
    np.testing.assert_array_equal(features[:35], Streaming().push(x[: 35 * BLOCK]))
    np.testing.assert_array_equal(Streaming().push(x[:, ::-1]), expected[:, ::-1])
    added = arrays(integer_pcm(x))
    np.testing.assert_array_equal(added["x"], expected[:-30])
    np.testing.assert_array_equal(added["y"][:, 0, :, :2], added["y"][:, 1, :, 1::-1])
    assert added["y"].shape == (85, 2, 4, 6)
    with pytest.raises(ValueError):
        stream.push(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        stream.push(np.full((20, 2), np.nan))


def test_fir_causality_and_frame_selection():
    x = np.random.default_rng(9).normal(0, 0.03, (12 * BLOCK, 2)).astype(np.float32)
    expected = convert(x)
    converter = RateConverter()
    samples = [
        converter.push(part) for part in np.split(x, [2, 302, 3840, 7680, 12560])
    ]
    np.testing.assert_array_equal(np.concatenate(samples), expected)
    x[3 * BLOCK :] = 0.7
    np.testing.assert_array_equal(convert(x)[:7200], expected[:7200])
    idx = align(10)
    assert idx[:4].tolist() == [1, 4, 6, 9]
    assert np.all((idx + 1) * 960 <= np.arange(1, 11) * 2400)
    with pytest.raises(ValueError):
        convert(np.zeros((15, 2)))


@pytest.mark.parametrize("kind", [*KINDS, "context"])
def test_both_speaker_orders_and_prefixes(kind):
    net = (factory(kind) if kind == "context" else Projection(kind)).eval()
    x = torch.randn(2, 17, 2, DIM + (1024 if kind == "context" else 0))
    with torch.inference_mode():
        forecast = net(x)
        assert forecast.shape == (2, 17, 2, 4, 6)
        torch.testing.assert_close(
            net(x.flip(2)), forecast.flip(2), atol=2.0e-6, rtol=1.0e-5
        )
        torch.testing.assert_close(
            forecast[:, :, 0, :, :2], forecast[:, :, 1, :, :2].flip(-1)
        )
        torch.testing.assert_close(
            net(x[:, :8]), forecast[:, :8], atol=2.0e-6, rtol=1.0e-5
        )
        x[:, 8:] = torch.randn_like(x[:, 8:]) * 5
        torch.testing.assert_close(
            net(x)[:, :8], forecast[:, :8], atol=2.0e-6, rtol=1.0e-5
        )


def test_simple_delayed_copy_is_not_a_second_speaker():
    rng = np.random.default_rng(8)
    x = rng.normal(0, 0.02, (15040, 2)).astype(np.float32)
    assert not echo(x)
    x[1760:, 0] = 0.3 * x[:-1760, 1]
    assert echo(x)
    x[1760:, 0] += rng.normal(0, 0.08, len(x) - 1760)
    assert not echo(x)
    assert not echo(np.zeros_like(x))


def test_laugh_trigger_suppresses_repeated_peaks():
    t = Trigger(0.6)
    assert t.update(0, 0.8)
    assert not t.update(1, 0.9)
    assert not t.update(3.2, 0.8)
    assert not t.update(3.3, 0.05)
    assert t.update(3.6, 0.7)
    assert bouts([(2, 3), (0, 0.9), (1.0, 1.8)]) == [[0, 3]]


def example():
    a = pack(
        [
            ({"pitch_deg": 2, "roll_deg": 1}, 0.4, 0.08),
            ({"pitch_deg": 4}, 0.4, 0),
            ({"pitch_deg": 0}, 0.4, 0),
        ],
        goal_type=ConversationalGoals,
    )
    return {k: v.tolist() if hasattr(v, "tolist") else v for k, v in a.items()}


def test_spline_pins_holds_and_sparse_axes(monkeypatch):
    pose = Pose(right=-10, left=10)
    check = WriterCheck("refined")
    when = check.now
    x, p = rehearse(example(), pose, pose, check)
    previous = np.tile(x[0], (3, 1))
    y, source = spline.checked(x, p, pose, check, 4, previous)
    assert source == "smooth"
    assert jerk(y) < jerk(x)
    np.testing.assert_array_equal(x[knots(p)], y[knots(p)])
    np.testing.assert_array_equal(x[20:25], y[20:25])
    np.testing.assert_array_equal(x[24:, 0], y[24:, 0])
    np.testing.assert_array_equal(x[:, 2:], y[:, 2:])
    assert check.now == when

    def fail(*args):
        raise ValueError("test-clearance")

    monkeypatch.setattr(spline, "validate_path", fail)
    result, source = spline.checked(x, p, pose, check, 4, previous)
    assert source == "fallback-test-clearance" and result is x and check.now == when
    with pytest.raises(ValueError):
        spline.solve(x, p, 4, np.zeros((5, 9)))
    with pytest.raises(ValueError):
        spline.solve(x, p, -1)


def test_out_of_bounds_proposal_rejected_before_arbitration():
    pose = Pose(right=-10, left=10)
    goals = np.array([astuple(pose)], dtype=float)
    goals[0, 0] = 400
    assert packet(goals, [0.32], [0.08], (0,), pose) is None
    with pytest.raises(ValueError):
        packet(goals, [0.3], [0.1], (), pose)


def test_motion_intervention_ignores_quiet_and_bad_labels():
    evt = dict(
        action={"playback_gesture": "nod"},
        start=10,
        t=4,
        status="admitted",
        duration=50,
    )
    trial = dict(target="nod", events=[evt])
    x = np.zeros((64, 9))
    assert intervention(trial, x) is None
    x[15:22, 0] = np.linspace(0, 8, 7)
    at, pending = intervention(trial, x)
    assert 16 <= at <= 22 and pending == 7
    assert intervention(dict(trial, target="shake"), x) is None


def performer(monkeypatch, arm="mixed"):
    class Dummy:
        def __init__(self, *args, **kwargs):
            self.last_self = 0.0
            self.last_room = self.last_positive = self.room_from = -100.0
            self.past = np.zeros((4800, 2), np.float32)
            self.pending = []

        def update(self, t):
            return dict(
                echo=False,
                room_now=False,
                own_now=True,
                forecast=[[0.01, 0.8, 0.01], [0.01, 0.8, 0.01]],
            )

    monkeypatch.setattr(perform, "Hearing", Dummy)
    monkeypatch.setattr(perform, "archive", lambda _: {})
    return Performer(None, arm)


def context():
    b = SimpleNamespace(
        precise_request=None,
        effect=None,
        active_cue=None,
        hold_until=0.0,
        listening_turn=SimpleNamespace(number=0),
        playback_revision=0,
    )
    d = SimpleNamespace(
        now=lambda: 1.5,
        body=b,
        hold=False,
        w=SimpleNamespace(
            motion=SimpleNamespace(pose=Pose(), reach=None), measured=Pose()
        ),
    )
    o = dict(remaining=[0.0], playback_turn="A", playback_phrase=0)
    return d, o


@pytest.mark.parametrize(
    "key", ["precise_request", "effect", "active_cue", "hold_until", "system2_directed"]
)
def test_directed_action_keeps_ownership(monkeypatch, key):
    p = performer(monkeypatch)
    d, o = context()
    if key == "system2_directed":
        o[key] = True
    else:
        setattr(d.body, key, 10.0)
    a = dict(example(), playback_turn="A", playback_phrase=0, playback_gesture="nod")
    event = dict(action=a)
    assert p.before(d, o, a, event) is a and event["decision"] == "external"
    assert p.handover(d, o, event, a) is a


def test_utterance_can_be_revoked_before_admission(monkeypatch):
    p = performer(monkeypatch)
    d, o = context()
    a = dict(example(), playback_turn="A", playback_phrase=0, playback_gesture="nod")
    event = dict(action=a, origin=[0.0] * 9)
    rng = np.random.default_rng(937)
    p.hearing.pending = list(rng.normal(0, 0.05, (6, 320, 2)).astype(np.float32))
    assert not p.handover(d, o, event, a)["count"]
    assert event["prepared"] is a and p.yielded == ("A", 0)
    proposed = dict(action=a)
    assert not p.before(d, o, a, proposed)["count"]
    assert proposed["deferred"]
    p.interrupt(d)
    assert p.anchor is None and d.body.playback_revision == 1


def test_clause_requires_renewed_evidence(monkeypatch):
    p = performer(monkeypatch)
    d, o = context()
    p.started = 1.3
    p.last_phrase = ("A", 0)
    p.last = "nod"
    o.update(playback_previous_gesture="nod", playback_phrase=9)
    next_action = dict(
        example(), playback_turn="A", playback_phrase=9, playback_gesture="shake"
    )
    e = dict(action=next_action)
    assert not p.before(d, o, next_action, e)["count"]
    assert e["decision"] == "same-turn"
    fresh = dict(next_action, playback_gesture="nod")
    monkeypatch.setattr(perform, "plan", lambda *a, **kw: (example(), 1.0))
    e = dict(action=fresh)
    assert p.before(d, o, fresh, e)["count"] and e["reconfirmed"]
    p.interrupt(d)
    assert p.truncated is None
    assert not p.before(d, o, fresh, dict(action=fresh))["count"]


class Script(ReplayWorker):
    speech_clock = None

    def __init__(self):
        self.heard = []

    def call(self, obs):
        self.heard.append((self.driver.tick, obs.get("playback_words")))
        if self.driver.tick == 24:
            return dict(
                example(),
                playback_turn=obs["playback_turn"],
                playback_phrase=0,
                playback_gesture="nod",
            )
        return empty_plan(9)


@pytest.mark.parametrize(
    "cut,hold,expected",
    [(27, None, "stale"), (42, None, "admitted"), (None, (42, 121), "admitted")],
)
def test_real_arbiter_respects_virtual_cancel(monkeypatch, cut, hold, expected):
    from body_gym.interaction.sequence import rollout

    monkeypatch.setattr(
        rollout,
        "initial",
        lambda: dict(
            system="Test", modes=[0.1, 0.62, 0.5], instruction="Listen", affect="calm"
        ),
    )
    x = np.zeros((320 * 120, 2), np.float32)
    x[: 320 * (cut or 120), 1] = 0.03
    marks = [
        dict(text="Yes", audio_received_s=0.20, since_first_audio_s=0.20),
        dict(text=" indeed.", audio_received_s=1.0, since_first_audio_s=1.0),
    ]
    scene = Scene(
        "test", x, [(0, len(x), marks)], "own", "nod", cut, hold, direct_marks=True
    )
    w = Script()
    sim = Simulator(w, scene, span=4.0)
    info = asyncio.run(sim.play())
    action = next(e for e in info["events"] if e["t"] == 24)
    assert action["status"] == expected
    at = cut or hold[0]
    positions = np.asarray(sim.commands)
    if at >= 42:
        assert np.ptp(positions[:at, 1]) > 0.1
    assert np.max(np.abs(positions[at:] - positions[at - 1])) < 1.0e-7
    assert not any("indeed" in (text or "") for tick, text in w.heard)


@pytest.mark.parametrize("length", [2, 4, 6, 14, 22, 40, 84])
def test_braking_profile_can_stop_on_every_sample(length):
    from body_gym.interaction.sequence.brake import capacity, taper

    from loopy.motion import motion

    if not hasattr(motion, "antenna_step"):
        pytest.skip("requires the conversation writer recorded in the experiment")
    antenna_step = motion.antenna_step

    for gain in (-1.0, -0.28, 0.5, 1.0):
        travel = capacity(length) * gain
        samples = taper(length, travel)
        assert samples[-1] == pytest.approx(travel)
        current = velocity = 0.0
        for target in samples:
            value = antenna_step(current, velocity, target, 0.02, "left")
            assert value == pytest.approx(target, abs=1.0e-9)
            velocity = (value - current) * 50
            current = value
            assert antenna_step(
                current, velocity, current, 0.02, "left"
            ) == pytest.approx(current, abs=1.0e-9)
    with pytest.raises(ValueError):
        taper(length, capacity(length) + 0.01)


def test_limited_antenna_path_preserves_the_rehearsed_knots():
    from body_gym.interaction.sequence import brake

    pose = Pose(right=-10, left=10)
    points = np.tile(np.array(astuple(pose), float), (3, 1))
    points[:, 4] = [-70, -42, -10]
    points[:, 5] = [40, 64, 10]
    bounded = brake.constrained(points, [0.36, 0.32, 0.4], pose, (4, 5))
    a = packet(bounded, [0.36, 0.32, 0.4], [0.04, 0.04, 0.08], (4, 5), pose)
    assert a is not None
    reach = WriterCheck("refined")
    x, plan = rehearse(a, pose, pose, reach)
    prev = np.tile(x[0], (3, 1))
    y, source = brake.checked(x, plan, pose, reach, 4, prev)
    assert source == "brake"
    np.testing.assert_array_equal(y[knots(plan)], x[knots(plan)])
    np.testing.assert_array_equal(y[:, :4], x[:, :4])
    np.testing.assert_array_equal(y[:, 6:], x[:, 6:])
    assert abs(np.diff(y[:, 4:6], axis=0)).max() <= 0.880001
    for t, b in zip(knots(plan)[1::2], knots(plan)[2::2], strict=True):
        np.testing.assert_array_equal(y[t : b + 1], x[t : b + 1])


def test_conversation_writer_ranking_preserves_unowned_axes():
    from loopy.motion import motion

    if not hasattr(motion, "antenna_step"):
        pytest.skip("requires the conversation writer recorded in the experiment")
    from body_gym.interaction.sequence.writer_curve import choose, cost

    pose = Pose(right=-10, left=10)
    x, p = rehearse(example(), pose, pose, WriterCheck("refined"))
    prev = np.tile(x[0], (3, 1))
    y = choose(x, p, prev)
    assert cost(y, prev).sum() < cost(x, prev).sum()
    np.testing.assert_array_equal(y[knots(p)], x[knots(p)])
    np.testing.assert_array_equal(y[:, 2:], x[:, 2:])


def test_early_stop_requires_owned_speech_and_independent_room(monkeypatch):
    p = performer(monkeypatch, arm="paired")
    p.hearing.append = p.hearing.pending.append
    d, o = context()
    b = d.body
    b.speech_performance = ("A", 0, 3)
    p.last_phrase = ("A", 0)
    p.kind = "nod"
    p.started = 1.45
    cleared = []
    b.clear_plan = lambda: cleared.append(1)
    wave = np.random.default_rng(6).normal(0, 0.1, (320, 2))
    for _ in range(3):
        p.on_tick(d, wave)
    assert cleared == [1] and b.playback_revision == 1 and p.last_phrase is None
    assert p.yielded == ("A", 0)
    p.last_phrase = ("A", 0)
    b.effect = object()
    for _ in range(4):
        p.on_tick(d, wave)
    assert cleared == [1]


def test_readout_uses_one_set_of_features():
    from body_gym.interaction.sequence.gate import Gate

    state = dict(
        matrix=torch.zeros(15, 6),
        bias=torch.zeros(15),
        choice=dict(offset=0.0, rule=dict(feature="projection", mid=0.5, scale=2.0)),
    )
    state["matrix"][-1, 0] = 1.0
    state["bias"][1] = 1.0
    state["bias"][7 + 3] = 1.0
    g = Gate(state, 2)
    x = torch.zeros((2, 6))
    x[0, 0] = 1.0
    assert g(x, torch.ones(2, 1)).argmax(1).tolist() == [1, 3]
    with pytest.raises(ValueError):
        Gate(state, 3)


def test_frozen_head_checkpoint_layout(tmp_path):
    from pathlib import Path
    from unittest.mock import patch

    from body_gym.interaction.sequence.overlay import stage

    source = tmp_path / "installed"
    (source / "speech-motor").mkdir(parents=True)
    (source / "speech-beats.json").write_text("{}")
    for name in ("head.pt", "positive-delivery.npz", "speech-commit.pt"):
        (source / "speech-motor" / name).write_bytes(b"original")
    root = tmp_path / "sandbox"
    root.mkdir()
    (root / "gate.pt").write_bytes(b"experiment")
    with patch.object(Path, "home", return_value=tmp_path):
        stage(root, source, "paired")
    location = tmp_path / "loopy-data/experiments/sandbox/paired"
    assert (location / "speech-motor/speech-commit.pt").read_bytes() == b"experiment"
    assert (
        location / "speech-motor/head.pt"
    ).resolve() == source / "speech-motor/head.pt"
    assert not (location / "speech-beats.json").exists()
    assert (source / "speech-motor/speech-commit.pt").read_bytes() == b"original"


@pytest.mark.parametrize("lag", [1, 2])
def test_slow_context_is_causal_and_resets_between_recordings(lag):
    from body_gym.interaction.sequence.forecast import HISTORY
    from body_gym.interaction.sequence.lagged import delay
    from body_gym.interaction.sequence.pipeline import window

    n = 110
    where = [dict(begin=i * n + HISTORY - 1, end=(i + 1) * n) for i in range(2)]
    x = torch.randn(n * 2, 2, DIM + 1024)
    old = x.clone()
    delay(x, where, lag)
    torch.testing.assert_close(x[:, :, :-512], old[:, :, :-512])
    for i in (0, n):
        assert not torch.count_nonzero(x[i : i + lag, :, -512:])
        torch.testing.assert_close(
            x[i + lag : i + n, :, -512:], old[i : i + n - lag, :, -512:]
        )
        for j in (lag, lag + 1, 28, n):
            raw = old[i : i + j, :, :DIM].numpy()
            past = old[i : i + j - lag, :, -512:].numpy()
            got = window(raw, past, lag)
            ref = x[max(i, i + j - HISTORY) : i + j, :, -512:].numpy()
            np.testing.assert_array_equal(got[:, :, -512:], ref)
            if len(past):
                assert window(raw, past[:-1], lag) is None
            more = np.concatenate([past, np.full((4, 2, 512), np.nan)])
            np.testing.assert_array_equal(window(raw, more, lag), got)


def test_bounded_fit_has_hard_limits_and_preserves_holds():
    from body_gym.interaction.sequence import continuous
    from body_gym.interaction.sequence.brake import SPEED

    pose = Pose(right=-10, left=10)
    pts = np.tile(np.array(astuple(pose), float), (3, 1))
    pts[:, 4] = [-25, -48, -35]
    pts[:, 5] = [8, 21, 26]
    a = packet(pts, [0.44, 0.68, 0.44], [0, 0.12, 0.04], (4, 5), pose)
    check = WriterCheck("refined")
    x, p = rehearse(a, pose, pose, check)
    y, source = continuous.checked(x, p, pose, check, 4, np.tile(x[0], (3, 1)))
    assert source == "continuous"
    assert np.max(np.abs(np.diff(y[:, 4:6], axis=0))) <= SPEED + 1e-7
    hard = spline.pins(x, p)
    np.testing.assert_array_equal(y[hard], x[hard])
    assert abs(y[knots(p)[1], 4] - y[knots(p)[1] - 1, 4]) > 0.1


def test_fresh_clause_only_after_short_interruption(monkeypatch):
    p = performer(monkeypatch, "inflection")
    d, o = context()
    p.started = 1.3
    p.last_phrase = ("A", 0)
    p.last = "uncertain"
    o.update(
        playback_previous_gesture=p.last,
        playback_phrase=12,
        playback_prior_words="I have doubts. ",
        playback_words="I am uncertain",
    )
    assert p.new_evidence(d, o)
    for kw in (
        dict(playback_phrase=0),
        dict(playback_turn="B"),
        dict(playback_words=" "),
        dict(playback_words_tail=True),
        dict(remaining=[0.9]),
        dict(system2_directed=True),
        dict(playback_gesture_done=True),
        dict(playback_previous_gesture="nod"),
    ):
        assert not p.new_evidence(d, {**o, **kw})
    d.body.active_cue = ("a",)
    assert not p.new_evidence(d, o)
    d.body.active_cue = None
    p.started = 0.6
    assert not p.new_evidence(d, o)
    p.last_phrase = None
    p.truncated = (("A", 12), "uncertain", 1.3)
    assert p.new_evidence(d, o)
    d.now = lambda: 3.4
    assert not p.new_evidence(d, o)


def test_reconfirm_requires_independent_read_and_keeps_clock(monkeypatch):
    from body_gym.interaction.sequence import rollout

    p = performer(monkeypatch, "phrasing")
    d, o = context()
    p.started = 1.3
    p.last_phrase = ("A", 0)
    p.last = "nod"
    d.extra = p
    o.update(
        playback_previous_gesture="nod",
        playback_phrase=4,
        playback_prior_words="Yes. ",
        playback_words="I agree ",
        audio=None,
        own_audio=None,
        rgb=None,
    )
    read = {}

    def capture(proc, meta, *args):
        read.update(meta)
        return dict(
            example(), playback_turn="A", playback_phrase=4, playback_gesture="nod"
        )

    monkeypatch.setattr(rollout, "request", capture)
    worker = ReplayWorker.__new__(ReplayWorker)
    worker.proc = None
    worker.driver = d
    action = worker.call(o)
    assert worker.independent_clause
    assert (
        read["playback_words"],
        read["playback_previous_gesture"],
        read["playback_prior_words"],
    ) == ("I agree", "", "")
    assert (
        o["playback_previous_gesture"] == "nod" and o["playback_prior_words"] == "Yes. "
    )
    e = dict(action=action)
    assert not p.before(d, o, action, e)["count"]
    monkeypatch.setattr(perform, "plan", lambda *a, **kw: (example(), 1.0))
    e = dict(action=action, independent_clause=True)
    assert p.before(d, o, action, e)["count"] and e["reconfirmed"]


def test_braking_inverse_replays_reachable_steps():
    from loopy.motion import motion

    if not hasattr(motion, "antenna_step"):
        pytest.skip("requires the conversation writer recorded in the experiment")
    from body_gym.interaction.sequence.writer_curve import inverse

    speeds = [0.0, 0.9, 1.6, 2.5, 2.3, 1.4, 0.6, -0.1, -1.05, -1.4, -0.6, 0.0]
    positions = np.cumsum(speeds)[:, None]
    requests = inverse(positions)
    for i in range(1, len(speeds)):
        actual = motion.antenna_step(
            positions[i - 1, 0], speeds[i - 1] * 50, requests[i, 0], 0.02, "left"
        )
        assert actual == pytest.approx(positions[i, 0], abs=1.0e-7)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", False),
        ("  Maybe  ", True),
        ("We’ll ", True),
        ("Definitely.", False),
        ("Why?", False),
        ("Of course", False),
        ("Yes, ", False),
        ("not-yet ", True),
    ],
)
def test_only_wait_for_one_open_word(text, expected):
    obs = dict(playback_turn="A", playback_words=text)
    assert perform.unfinished_word(obs) is expected
    assert not perform.unfinished_word(dict(obs, playback_turn=None))
    assert not perform.unfinished_word(dict(obs, playback_words_tail=True))


@pytest.mark.parametrize("arm", ["deliberate", "resolved"])
def test_no_action_queued_during_uncertain_opening(monkeypatch, arm):
    p = performer(monkeypatch, arm)
    assert p.recovery == (arm == "resolved")
    assert p.inflection and p.phrasing and p.stoppable
    d, o = context()
    o["playback_words"] = "Certainly "
    a = dict(example(), playback_turn="A", playback_phrase=0, playback_gesture="nod")
    event = dict(action=a)
    assert not p.before(d, o, a, event)["count"]
    assert event["decision"] == "unfinished-word"
    assert p.last_phrase is None and p.anchor is None
    d.body.precise_request = "yes"
    assert p.before(d, o, a, dict(action=a)) is a
    d.body.precise_request = None
    p.interrupt(d)
    o["playback_words"] += "not."
    b = dict(a, playback_gesture="shake")
    assert not p.before(d, o, b, dict(action=b))["count"]
    assert p.last_phrase is None and p.anchor is None


def test_chapter_alignment_and_blind_labels(tmp_path):
    import json
    import wave

    from body_gym.interaction.sequence.showcase import chapters

    timeline = [dict(scene=1, start_s=0, duration_s=0.04, title="Listen")]
    key = [dict(scene=1, id="speaker", X="a", Y="b", seconds=0.04)]
    (tmp_path / "timeline.json").write_text(json.dumps(timeline))
    (tmp_path / "key.json").write_text(json.dumps(key))
    with wave.open(str(tmp_path / "review.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(1280))
    assert chapters(tmp_path, "a", "b") == [(0, 40, "Listen")]
    with pytest.raises(ValueError, match="fixed order"):
        chapters(tmp_path, "b", "a")
    timeline[0]["start_s"] = 0.02
    (tmp_path / "timeline.json").write_text(json.dumps(timeline))
    with pytest.raises(ValueError, match="audio edit"):
        chapters(tmp_path, "a", "b")


def test_count_missed_and_new_starts_separately():
    from body_gym.interaction.sequence.assessment import difference

    q = dict(
        id="a",
        role="own",
        target="nod",
        quiet=False,
        first="nod",
        start=1.0,
        labels=["nod"],
        setup=["open"],
    )
    lost = dict(q, first=None, start=None, labels=[], setup=[])
    other = dict(q, id="b")
    delayed = dict(other, start=1.24)
    result = difference([q, other], [delayed, lost])
    c = result["counts"]
    assert c["cases"] == 2 and c["loss"] == 1 and c["first"] == 1
    assert c["later"] == 1 and c["onset_or_availability"] == 2
    with pytest.raises(ValueError):
        difference([q, q], [delayed, lost])
    with pytest.raises(ValueError):
        difference([q], [dict(q, role="room")])


@pytest.mark.parametrize("kind", ["frame", "frame-hint", "local", "local-hint"])
def test_acoustic_student_is_causal_and_exchanges_roles(kind, tmp_path):
    from body_gym.interaction.sequence.hints import Student

    torch.manual_seed(731)
    model = Student(kind).eval()
    x = torch.randn(2, 31, 2, DIM)
    with torch.no_grad():
        original = model(x)
        torch.testing.assert_close(
            original[:, :18], model(x[:, :18]), atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(original.flip(2), model(x.flip(2)))
        changed = x.clone()
        changed[:, :, 1] += 3
        torch.testing.assert_close(
            model.features(x)[:, :, 0], model.features(changed)[:, :, 0]
        )
        torch.save({"model": model.state_dict(), "kind": kind}, tmp_path / "net")
        torch.testing.assert_close(original, Student.load(tmp_path / "net")(x))


def test_natural_moments_select_once_and_follow_the_speaker():
    from body_gym.interaction.sequence.pauses import metrics, moments

    x = torch.zeros(9, 2, DIM)
    x[:4, 0, :3] = 1
    x[2:5, 1, :3] = 1
    x[8, 0, :3] = 1
    rows = torch.arange(4, 18)
    groups = moments(x, rows)
    assert groups["overlap"][0].tolist() == [5]
    assert groups["pause"][0].tolist() == [13]
    rev = moments(x.flip(1), rows)
    assert rev["overlap"][0].tolist() == [4]
    assert rev["pause"][0].tolist() == [12]
    assert metrics([0, 1], [0.5, 0.5])["auroc"] == 0.5
    high = metrics([0, 0, 1, 1], [0.1, 0.3, 0.8, 0.9])
    assert high["auroc"] == 1 and high["fpr"] == 0 and high["recall"] == 1
    with pytest.raises(ValueError):
        metrics([1, 1], [0.1, 0.1])


def test_retiming_keeps_source_arrays_and_sweep_direction():
    from body_gym.interaction.sequence.recovery import score

    x = np.zeros((4, 9))
    x[:, 2] = [8.0, -12.0, 9.0, 0.0]
    backup = x.copy()
    v, t, h = score("shake", x, [0.4] * 4, [0.04] * 4)
    assert len(v) == len(t) == len(h) == 3
    assert np.sign(v[:, 2]).tolist() == [1.0, -1.0, 0.0]
    assert sum(t) + sum(h) <= 2.00001
    np.testing.assert_array_equal(x, backup)
    same, _, _ = score("return", x, [0.4] * 4, [0.04] * 4)
    np.testing.assert_array_equal(same, x)


def test_movie_markers_use_admission_clock_and_never_count_a_stale_action():
    from body_gym.interaction.sequence.viewer import events

    row = {
        "events": [
            {"start": 10, "status": tag, "action": {"playback_gesture": "shake"}}
            for tag in ["stale", "rejected", "admitted"]
        ]
    }
    assert events(row, 200, 920) == [[400, "shake"]]
    assert events(row, 200, 400) == []
    assert events(row, -220, 1000) == []


def test_room_pause_is_role_relative_and_future_is_scored_separately():
    from body_gym.interaction.sequence.hold import effect, eligible, outcomes, wait

    active = np.zeros((220, 2), bool)
    active[75:78, 0] = True
    active[175:178, 1] = True
    ids = np.array([156, 158, 159, 160, 358, 359, 360])
    chosen, groups = eligible(active, ids, [100, 220])
    assert chosen.tolist() == [158, 359]
    assert groups.tolist() == [0, 1]
    assert not len(eligible(active, np.array([158]), [89, 220])[0])
    active[84, 0] = True
    active[183] = True
    np.testing.assert_array_equal(eligible(active, ids, [100, 220])[0], chosen)
    assert outcomes(active, chosen).tolist() == [500, 0]
    active[82, 1] = True
    assert outcomes(active, chosen).tolist() == [0, 0]
    delays = wait(np.array([0.1, 0.2, 0.8, 0.9]), [0.2, 0.8])
    assert delays.tolist() == [240, 480, 480, 720]
    report = effect(np.array([400, 400, 0, 0]), delays)
    assert report["early"] == 1 and report["random_expected"] == 0.5
    with pytest.raises(ValueError):
        wait(np.asarray([0.1]), [0.8, 0.2])


@pytest.mark.parametrize(
    "adaptive,prob,delay",
    [(True, 0.91, 720), (False, 0.91, 480), (True, 0.1, 240), (True, 0.5, 480)],
)
def test_release_uses_finished_blocks_and_cancels_on_sound(adaptive, prob, delay):
    from body_gym.interaction.sequence.release import Clock

    def forecast(x):
        assert x.shape == (1, 80, 2, DIM)
        assert (x[0, -1, :, :5] == 0).all()
        return torch.full((1, 1, 2, 4, 2), torch.logit(torch.tensor(prob)).item())

    x = np.zeros((81, 2, DIM), np.float32)
    x[75:78, 0, :3] = 1.0
    c = Clock([0.2, 0.8], adaptive=adaptive)
    c.receive(list(x[:78]), x[78:79], 9.0, 0, forecast)
    assert c.last is None
    c.receive(list(x[:79]), x[79:], 9.12, 320, forecast)
    assert c.last == dict(quiet_at=9.0, prob=prob, wait_ms=delay)
    at = 9.0 + delay / 1000
    assert not c.ready(at - 0.01, 8.75) and c.ready(at, 8.75)
    assert not c.ready(at, at - 0.20)
    assert c.ready(at + 0.29, at - 0.20)
    x[-1, 1, :3] = 1.0
    c.receive(list(x[:80]), x[80:], 9.1, 0, forecast)
    assert c.last is None
    c.receive(list(x[:78]), x[78:], 9.1, 0, forecast)
    assert c.last is None


def test_late_mark_requires_new_audio_in_the_same_turn_and_no_other_owner():
    from body_gym.interaction.sequence.brief import fresh

    d, o = context()
    d.extra = SimpleNamespace(last_interruption=-10.0)
    d.tick = 48
    d.events = []
    x = np.zeros(32000, np.float32)
    x[-5000] = 0.14
    o.update(
        playback_turn="A",
        playback_turn_age=0.96,
        playback_words_age=0.18,
        playback_phrase=0,
        playback_words="Yes",
        own_audio=x,
    )
    assert fresh(d, o)
    for changes in (
        dict(playback_words_age=0.25),
        dict(playback_words_tail=True),
        dict(playback_gesture_done=True),
        dict(system2_directed=True),
        dict(playback_words="Another word"),
        dict(playback_phrase=3),
        dict(playback_turn_age=0.25),
        dict(own_audio=np.zeros_like(x)),
        dict(playback_turn=None),
        dict(own_audio=np.roll(x, 4200)),
        dict(own_audio=np.roll(x, -3000)),
    ):
        assert not fresh(d, dict(o, **changes))
    d.events.append(dict(t=36, status="admitted"))
    assert not fresh(d, o)
    d.events = [dict(t=36, status="continue", late_read=True)]
    assert not fresh(d, o)
    d.events = []
    d.extra.last_interruption = d.now() - 0.3
    assert not fresh(d, o)


def test_pause_readout_separates_proposals_from_admissions():
    from body_gym.interaction.sequence.release_score import first

    events = [
        dict(t=340, start=346, status="admitted", decision="orient"),
        dict(
            t=420,
            start=426,
            status="stale",
            decision="return",
            pause=dict(quiet_at=9.2, prob=0.2, wait_ms=240),
        ),
        dict(
            t=432,
            start=438,
            status="continue",
            decision="in-flight-yield",
            release_check=True,
        ),
        dict(t=456, start=462, status="admitted", decision="return"),
    ]
    row = dict(id="p", onset=326, cue=9, events=events)
    info = first(row, 10.8)
    assert not info["early"] and info["yielded"] == 1 and info["return_count"] == 1
    assert info["pauses"][0]["at"] == pytest.approx(8.2)
    events[1]["status"] = "admitted"
    assert first(row, 10.8)["early"]
    events[1]["pause"]["quiet_at"] = 9.5
    with pytest.raises(ValueError):
        first(row, 10.8)


def test_delay_class_is_the_margin_not_the_partner_or_the_tail():
    from body_gym.interaction.sequence.patience import (
        adjacent,
        calibrate,
        policy,
        target,
    )

    assert target(np.arange(0, 1100, 100)).tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 0, 0, 0]
    assert adjacent(np.array([300, 500, 800]), np.full(3, 360)) == 2.5
    p = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    w = policy(p, calibrate(p))
    assert w.tolist() == [240, 720, 480]


def test_release_current_history_matches_offline_features_and_both_sides():
    from body_gym.interaction.sequence.patience import inputs
    from body_gym.interaction.sequence.release import Clock

    z = np.zeros((1, 24))
    x = np.zeros((81, 2, DIM), np.float32)
    x[75:78, 0, :4] = 1
    x[80, 0, :5] = 1
    a = x[..., :5].mean(-1)
    v = inputs(a, np.array([158]), z)
    flipped = inputs(a[:, ::-1], np.array([159]), z)
    assert v["both"].shape == (1, 36)
    np.testing.assert_array_equal(v["both"], flipped["both"])
    np.testing.assert_array_equal(v["both"], inputs(a[:80], np.array([158]), z)["both"])
    assert v["both"][0, 1] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        inputs(a, np.array([156]), z)
    head = dict(bias=np.zeros(3), weights=np.zeros((36, 3)), price=0.35)
    head["weights"][1, 2] = 7
    c = Clock([0.2, 0.8], adaptive=False, head=head)
    c.receive(list(x[:78]), x[78:80], 9.0, 0, lambda v: torch.zeros(1, 1, 2, 4, 6))
    assert c.last["wait_ms"] == 720
    c.receive(list(x[:80]), x[80:], 9.10, 0, lambda v: None)
    assert c.last is None


def test_conversation_stress_clock_is_unambiguous():
    from body_gym.interaction.sequence.rollout import ticks

    assert ticks("test") == 6 and ticks("test", 9) == 9
    assert ticks("story-120") == 6 and ticks("story-360") == 18
    with pytest.raises(ValueError):
        ticks("story-200", 6)


def test_synthetic_backend_rejects_recorded_panels_and_shared_output(tmp_path):
    from body_gym.interaction.sequence.forward import synthetic_worker

    with pytest.raises(ValueError, match="generated dialogue"):
        synthetic_worker(
            "invalid", tmp_path / "synthetic" / "study", ["prefix", "test"]
        )
    with pytest.raises(ValueError, match="generated dialogue"):
        synthetic_worker("invalid", tmp_path / "pin" / "study", ["prefix"])
    root = tmp_path / "synthetic" / "study"
    root.mkdir(parents=True)
    (root / "prefix").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="separate"):
        synthetic_worker("invalid", root, ["prefix"])


def test_ssh_tensor_frame_round_trip_and_partial_read():
    import io

    from body_gym.interaction.sequence.forward import encode, read, write

    f = io.BytesIO()
    original = dict(
        ids=torch.tensor([[1, 2]], dtype=torch.int64),
        x=torch.eye(3, dtype=torch.bfloat16),
    )
    write(f, b"s", encode(original))
    f.seek(0)
    tag, out = read(f)
    assert tag == b"s"
    torch.testing.assert_close(out, original)
    assert read(f) == (None, None)
    with pytest.raises(EOFError):
        read(io.BytesIO(f.getvalue()[:-1]))


def test_experiment_audit_rejects_leakage_and_bad_digests(tmp_path):
    import hashlib

    from body_gym.interaction.sequence.verify import audit_sums, validate_speakers

    rows = [
        dict(split=sub, persons=[sub + str(i), sub + "p"])
        for sub, n in [("train", 66), ("dev", 18), ("test", 13)]
        for i in range(n)
    ]
    assert validate_speakers(rows) == 100
    rows[-1]["persons"][0] = rows[0]["persons"][0]
    with pytest.raises(ValueError, match="multiple splits"):
        validate_speakers(rows)
    (tmp_path / "sample").write_text("a")
    (tmp_path / "index").write_text(hashlib.sha256(b"a").hexdigest() + "  sample\n")
    assert audit_sums(tmp_path, ["index"]) == 1
    (tmp_path / "sample").write_text("b")
    with pytest.raises(ValueError, match="Checksum"):
        audit_sums(tmp_path, ["index"])


@pytest.mark.parametrize(
    "condition",
    [
        "clear",
        "new",
        "earlier",
        "reserved",
        "busy",
        "silent",
        "expiry",
        "voice",
        "directed",
        "phase",
        "hold",
        "another",
    ],
)
def test_carry_advances_only_the_cancellation_reference(monkeypatch, condition):
    p = performer(monkeypatch, "phrase")
    d, o = context()
    p.kind = p.last = "nod"
    p.last_phrase = ("A", 2)
    p.started, p.end = 0.8, 2.8
    b = d.body
    b.pending_cue = b.directive_token = None
    path = b.samples = (Pose(pitch=2),)
    b.speech_performance = ("A", 2, 3)
    o.update(playback_phrase=7, playback_previous_gesture="nod")
    b.marked_playback = SimpleNamespace(observation=lambda t: o)
    if condition == "new":
        o["playback_turn"] = "B"
    if condition == "earlier":
        o["playback_phrase"] = 1
    if condition == "reserved":
        o["playback_gesture_done"] = True
    if condition == "busy":
        b.pending_cue = object()
    if condition == "silent":
        o["playback_words_tail"] = True
    if condition == "expiry":
        d.now = lambda: 2.9
    if condition == "voice":
        p.hearing.last_room = 1.45
    if condition == "directed":
        b.effect = object()
    if condition == "phase":
        b.speech_performance = ("A", 2, 1)
    if condition == "hold":
        b.hold_until = 5.0
    if condition == "another":
        o["playback_previous_gesture"] = "shake"
    before = b.speech_performance
    p.continue_phrase(d)
    assert b.samples is path and p.started == 0.8 and p.end == 2.8
    if condition == "clear":
        assert b.speech_performance == ("A", 7, 3) and p.carrying
        assert not o.get("playback_gesture_done")
        p.hearing.append = p.hearing.pending.append
        cleared = []
        b.clear_plan = lambda: cleared.append(1)
        for wave in np.random.default_rng(49).normal(0, 0.05, (3, 320, 2)):
            p.on_tick(d, wave)
        assert cleared == [1] and b.playback_revision == 1 and p.yielded == ("A", 7)
    else:
        assert b.speech_performance == before and not p.carrying


@pytest.mark.parametrize(
    "condition", ["clear", "new", "active", "quiet", "hold", "early"]
)
def test_recover_posture_only_after_partial_nod(monkeypatch, condition):
    p = performer(monkeypatch, "settle")
    d, o = context()
    p.kind = p.last = "nod"
    p.last_phrase = ("A", 0)
    p.started, p.end = 0.8, 2.8
    p.anchor = np.asarray(astuple(Pose()))
    d.w.motion.pose = Pose(pitch=8)
    p.axes = {1}
    o.update(playback_phrase=7, playback_previous_gesture="nod")
    a = empty_plan(9)
    if condition == "new":
        o["playback_turn"] = "B"
    if condition == "active":
        a = dict(
            example(), playback_turn="A", playback_phrase=7, playback_gesture="shake"
        )
    if condition == "quiet":
        d.w.motion.pose = Pose()
    if condition == "hold":
        d.hold = True
    if condition == "early":
        p.started = 1.2
    event = dict(action=a)
    out = p.before(d, o, a, event)
    assert bool(event.get("clause_release")) == (condition == "clear")
    if condition == "clear":
        assert event["decision"] == "return" and event["release_check"]
        assert out["count"] and not out.get("playback_gesture")


@pytest.mark.parametrize(
    "new,allowed",
    [
        ("Yes.", True),
        ("Yes!", True),
        ("Yes?  ", True),
        ("Yes", False),
        ("yes!", False),
        ("Yes, ", False),
        ("Yes. But", False),
        ("No.", False),
    ],
)
def test_closed_late_read_uses_only_the_current_word(new, allowed):
    from body_gym.interaction.sequence.brief import closed

    _, o = context()
    o.update(playback_words="Yes")
    incoming = dict(o, playback_words=new)
    assert closed(o, incoming) == allowed
    assert not closed(o, dict(incoming, playback_gesture_done=True))
    assert not closed(o, dict(incoming, playback_words_tail=True))
    assert not closed(o, dict(incoming, playback_phrase=1))
    assert not closed(o, dict(incoming, playback_turn="other"))


@pytest.mark.parametrize(
    ("ending", "at", "hold", "approved", "wait"),
    [
        (".", 50, False, True, 80),
        (" not.", 50, False, False, 80),
        (".", 60, False, False, 120),
        (".", 50, True, False, 40),
        ("!", 46, False, True, 0),
    ],
)
def test_word_can_wait_only_inside_the_original_slot(
    monkeypatch, ending, at, hold, approved, wait
):
    from body_gym.interaction.sequence.brief import confirm, wake

    p = performer(monkeypatch, "word")
    d, o = context()
    d.extra = p
    d.tick = 40
    d.now = lambda: 1 + d.tick / 50
    d.body.pending_cue = None
    d.scene = SimpleNamespace(pair=np.zeros((32000, 2)))
    d.woken = set()
    o.update(playback_words="Yes", playback_words_age=0.0, playback_turn_age=0.8)

    def heard(now):
        return dict(
            o,
            playback_words="Yes" + (ending if d.tick >= at else ""),
            playback_turn=None if d.hold else "A",
        )

    d.body.marked_playback = SimpleNamespace(observation=heard)
    assert wake(d) and not wake(d)

    def advance(n):
        d.tick += n
        d.hold = hold and d.tick >= 48

    d.advance = advance
    a = dict(example(), playback_turn="A", playback_phrase=0, playback_gesture="nod")
    ev = dict(late_read=True, action=a, t=40, start=46)
    d.advance(6)
    confirm(d, o, ev)
    out = p.handover(d, o, ev, a)
    assert bool(out.get("playback_gesture")) == approved
    assert ev["wait_ms"] == wait and ev["start"] == 46 + wait // 20


@pytest.mark.parametrize("lag", [0, 960, 9600])
def test_reflection_needs_quiet_residual_and_common_delay(lag):
    from body_gym.interaction.sequence.reflection import copied

    rng = np.random.default_rng(905)
    audio = rng.normal(0.0, 0.1, (12800, 2))
    audio[:, 0] = 0
    assert not copied(audio)
    audio[-960:, 0] = 0.64 * audio[
        len(audio) - lag - 960 : len(audio) - lag, 1
    ] + rng.normal(0, 0.001, 960)
    assert copied(audio)
    audio[-960:, 0] += rng.normal(0, 0.015, 960)
    assert not copied(audio)
    assert not copied(audio[:900])


@pytest.mark.parametrize(
    "other",
    [
        "no-word",
        "emphasis",
        "directive",
        "room",
        "new-word",
        "later",
        "tracker",
        "turnless",
    ],
)
def test_tempo_defers_only_unclaimed_pre_word_movement(monkeypatch, other):
    p = performer(monkeypatch, "tempo")
    d, o = context()
    o.update(playback_turn_age=1.0, playback_words="")
    a = example()
    if other == "emphasis":
        a["room_impact"] = True
    elif other == "directive":
        o["system2_directed"] = True
    elif other == "room":
        o["room_onset_age"] = 0.0
    elif other == "new-word":
        o["playback_words"] = "Hello"
    elif other == "later":
        o["playback_turn_age"] = 2.0
    elif other == "tracker":
        o["new_tracker_update"] = True
    elif other == "turnless":
        o.pop("playback_turn")
    e = dict(action=a)
    proposed = p.before(d, o, a, e)
    assert bool(proposed["count"]) == (other != "no-word")
    assert (e["decision"] == "before-first-word") == (other == "no-word")


@pytest.mark.parametrize("bad", [None, "infinite", "fast", "clearance"])
def test_reusing_boxes_preserves_checks_and_servo_history(bad):
    from body_gym.interaction.sequence.boxes import local_table

    from loopy.motion.generated import rehearsal_check, validate_path

    reach = WriterCheck("refined")
    duplicate = local_table(reach)
    assert duplicate.table is not reach.table
    assert not hasattr(reach.table.box_gap, "cache_info")
    curve = [
        Pose(roll=2 * np.sin(i / 20), pitch=np.cos(i / 18) - 1) for i in range(101)
    ]
    if bad == "infinite":
        curve[-1] = Pose(roll=np.inf)
    elif bad == "fast":
        curve[-1] = Pose(roll=18)
    elif bad == "clearance":
        curve.extend(
            Pose(roll=curve[-1].roll + 0.35, pitch=curve[-1].pitch + 0.3)
            for _ in range(110)
        )

    def simulate(check):
        trial = rehearsal_check(check)
        try:
            validate_path(curve, Pose(), trial, {})
        except ValueError as err:
            return str(err), trial.last_box, trial._last_clear
        return None, trial.last_box, trial._last_clear

    result = simulate(reach)
    assert simulate(duplicate) == result
    assert result[0] is None if bad is None else result[0] is not None
    info = duplicate.table.box_gap.cache_info()
    assert info.hits and info.misses
    assert local_table(reach).table.box_gap.cache_info().currsize == 0
    assert reach.last_box is None


@pytest.mark.parametrize(
    "change",
    [
        "ok",
        "new",
        "effect",
        "done",
        "other",
        "directive",
        "voice",
        "cut",
        "hold",
        "word",
        "expiry",
        "phase",
        "alone",
    ],
)
def test_revision_uses_only_a_live_carried_own_plan(monkeypatch, change):
    from body_gym.interaction.sequence import correction

    p = performer(monkeypatch, "repair")
    d, o = context()
    b = d.body
    p.kind = p.last = "nod"
    p.last_phrase = ("A", 7)
    p.carrying = True
    p.started, p.end = 0.8, 2.8
    b.pending_cue = b.directive_token = None
    b.speech_performance = ("A", 7, 3)
    o.update(
        remaining=[1.3],
        celebration_phase=3,
        playback_phrase=7,
        playback_previous_gesture="nod",
        playback_words="No",
    )
    current = dict(o, playback_words="No, wait")
    b.marked_playback = SimpleNamespace(observation=lambda t: current)
    assert correction.request(p, d, o)
    assert not correction.request(p, d, o)
    a = dict(example(), playback_turn="A", playback_phrase=7, playback_gesture="shake")
    e = dict(action=a, recheck=True)
    monkeypatch.setattr(perform, "plan", lambda *args, **kw: (example(), 1.0))
    proposed = p.before(d, o, a, e)
    assert e["revision_of"] == "nod" and e["decision"] == "shake"
    if change == "new":
        current["playback_turn"] = "B"
    if change == "effect":
        b.effect = object()
    if change == "done":
        current["playback_gesture_done"] = True
    if change == "other":
        b.pending_cue = object()
    if change == "directive":
        b.directive_token = object()
    if change == "voice":
        p.hearing.last_room = 1.49
    if change == "cut":
        p.interrupt(d)
    if change == "hold":
        d.hold = True
    if change == "word":
        current["playback_words"] = "Nobody"
    if change == "alone":
        current["playback_words"] = "No"
    if change == "expiry":
        d.now = lambda: 2.8
    if change == "phase":
        b.speech_performance = ("A", 7, 1)
    after = p.handover(d, o, e, proposed)
    assert bool(after["count"]) == (change == "ok")
    assert p.revised is None
    if change == "ok":
        e["duration"] = 70
        p.accepted(d, e)
        assert p.revised == "A"
        p.carrying = True
        assert not correction.request(
            p, d, dict(current, playback_previous_gesture="shake")
        )


@pytest.mark.parametrize(
    "other",
    ["none", "same", "busy", "voice", "explicit", "unmarked", "yield", "unrelated"],
)
def test_revision_requires_independent_opposite_and_no_external_priority(other):
    from body_gym.interaction.sequence.correction import reconsider
    from body_gym.playback_words import PlaybackWords

    args = []

    def propose(policy, o):
        args.append(o)
        return example(), {"unrelated": "uncertain", "same": "nod"}.get(other, "shake")

    original = example() if other == "busy" else empty_plan(9)
    if other == "yield":
        original["celebration_yield"] = True
    policy = SimpleNamespace(
        speech_motor=SimpleNamespace(propose=propose),
        style_bank=SimpleNamespace(
            request=lambda x: "other" if other == "explicit" else "release",
            speaker_overlap=SimpleNamespace(present=lambda o: other == "voice"),
        ),
    )
    o = dict(
        celebration_phase=3,
        instruction="",
        sequence_recheck=other != "unmarked",
        playback_prior_words="Yes. ",
        playback_words="No.",
        playback_previous_gesture="nod",
        playback_turn="A",
        playback_phrase=5,
    )
    response = reconsider(original, policy, o, PlaybackWords.mark)
    assert (response is original) == (other != "none")
    if other == "none":
        assert (
            response["playback_gesture"] == "shake" and response["playback_phrase"] == 5
        )
    assert (
        o["playback_prior_words"] == "Yes. " and o["playback_previous_gesture"] == "nod"
    )
    assert len(args) == (1 if other in ("none", "same", "unrelated") else 0)
    if args:
        assert (
            args[0]["playback_prior_words"]
            == args[0]["playback_previous_gesture"]
            == ""
        )


@pytest.mark.parametrize(
    "condition",
    [
        "clear",
        "other",
        "old",
        "busy",
        "ongoing",
        "brief",
        "blocked",
        "long",
        "later",
        "done",
        "previous",
        "cut",
        "directed",
        "waiting",
        "held",
        "voice",
    ],
)
def test_boundary_once_on_new_punctuation(monkeypatch, condition):
    from body_gym.interaction.sequence.brief import boundary

    p = performer(monkeypatch, "boundary")
    d, o = context()
    assert p.boundary and p.carry and p.tempo and not p.recheck
    d.extra = p
    d.previous_tick, d.tick = 10, 16
    d.endings = set()
    b = d.body
    b.pending_cue = b.directive_token = None
    o.update(
        playback_words="We did it!", playback_turn_age=1.1, playback_words_age=0.04
    )
    b.marked_playback = SimpleNamespace(observation=lambda _: o)
    if condition == "other":
        o["playback_turn"] = None
    if condition == "old":
        o["playback_words_age"] = 0.12
    if condition == "busy":
        p.end = 1.6
    if condition == "ongoing":
        o["playback_words"] = "We did"
    if condition == "brief":
        o["playback_words"] = "Agreed."
    if condition == "blocked":
        b.precise_request = object()
    if condition == "long":
        o["playback_words"] = "Six words are already too many."
    if condition == "later":
        o["playback_phrase"] = 4
    if condition == "done":
        o["playback_gesture_done"] = True
    if condition == "previous":
        o["playback_previous_gesture"] = "nod"
    if condition == "cut":
        p.last_interruption = 1.3
    if condition == "directed":
        b.directive_token = object()
    if condition == "waiting":
        d.tick = 10
    if condition == "held":
        d.hold = True
    if condition == "voice":
        p.hearing.last_room = 1.3
    assert boundary(d) == (condition == "clear")
    assert not boundary(d)
    assert d.endings == ({"A"} if condition == "clear" else set())


def test_auxiliary_vocabulary_is_for_approved_positive_speech_only():
    from body_gym.interaction.sequence import accent

    o = dict(playback_turn="x", playback_phrase=4, playback_words="Wonderful!")
    a = dict(playback_turn="x", playback_phrase=4, playback_gesture="delivery-pleased")
    reader = SimpleNamespace(read=lambda text: ("loving1", 0.90, "loving1"))

    def style(**kw):
        return accent.select(reader, dict(o, **kw), "delivery-delight", a)

    assert style()["accent"] == "fondness"
    for k in ("playback_gesture_done", "playback_words_tail", "system2_directed"):
        assert not style(**{k: True})
    assert not style(playback_phrase=3)
    assert not style(playback_turn="y")
    assert not style(playback_words="")
    assert not accent.select(reader, o, "delivery-curiosity", a)
    assert not accent.select(reader, o, "delivery-delight", {})
    reader.read = lambda text: ("loving1", 0.79, "loving1")
    assert style()["accent"] is None
    reader.read = lambda text: ("fear1", 0.99, "fear1")
    assert style()["accent"] is None


def test_unsupported_style_never_suppresses_a_gemma_proposal(monkeypatch):
    from body_gym.interaction.sequence import accent

    monkeypatch.setattr(
        accent,
        "load",
        lambda x: (SimpleNamespace(read=lambda x: ("amazed1", 0.91, "amazed1")), {}),
    )
    monkeypatch.setattr(accent, "movement", lambda *args: ("style",))
    p = performer(monkeypatch, "tempo")
    p.styles = accent.load(None)
    called = []

    def propose(*a, **kw):
        called.append(kw["accent"])
        return (None, "no-compatible-accent") if kw["accent"] else (example(), 1.0)

    monkeypatch.setattr(perform, "plan", propose)
    d, o = context()
    o.update(playback_words="How wonderful!")
    action = dict(
        example(),
        playback_turn="A",
        playback_phrase=0,
        playback_gesture="delivery-delight",
    )
    event = dict(action=action)
    assert p.before(d, o, action, event)["playback_gesture"] == "delivery-delight"
    assert event["withheld_accent"] == "wonder" and "accent" not in event
    assert called == [("style",), None]


def test_prefix_classification_and_acceptance_are_different():
    from body_gym.interaction.sequence.variety import (
        first,
        ids,
        metrics,
        normalized,
        pick,
        prefixes,
        score,
    )

    assert ids(list(range(105))).tolist() == [[0, *range(42, 105)]]
    assert ids(list(range(5))).tolist() == [list(range(5))]
    assert first(["a", "none", "b", "b"], 2) == "b"
    assert first(["a", "none", "b"], 2) == "none"
    assert prefixes(" Not  so sure. ") == [" Not", " Not  so", " Not  so sure."]
    assert normalized(" Sure   É ") == "sure é"
    vote = score([0.45, 0.03, 0.52], ["a", "b", "none"])
    assert pick(vote) == "a" and pick(vote, None) == "none"
    results = metrics(
        [
            dict(best="a", ok=["a", "none"]),
            dict(best="a", ok=["a"]),
            dict(best="none", ok=["none"]),
        ],
        ["none", "b", "x"],
    )
    assert (
        results["ok"],
        results["started"],
        results["hit"],
        results["must"],
        results["false"],
    ) == (1, 1, 0, 1, 1)


def test_generated_playback_rejects_unverified_audio_and_directories(tmp_path):
    import hashlib
    import json

    from body_gym.interaction.sequence.generated import check

    sample = tmp_path / "test" / "one"
    sample.mkdir(parents=True)
    raw = json.dumps(
        dict(model="gemini-3.8-live", voice="Kore", clips=[{"act": "fake"}])
    ).encode()
    (sample / "clips.json").write_bytes(raw)
    audio = sample / "fake.wav"
    audio.write_bytes(b"sample")
    fp = hashlib.sha256(
        b"one" + hashlib.sha256(raw).digest() + hashlib.sha256(b"sample").digest()
    ).hexdigest()
    check(tmp_path, "test", 1, fp)
    audio.write_bytes(b"different")
    with pytest.raises(ValueError, match="differs"):
        check(tmp_path, "test", 1, fp)
    audio.rename(tmp_path / "outside")
    audio.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="Aliased"):
        check(tmp_path, "test", 1, fp)


def test_shared_style_preserves_the_gate_and_cannot_carry_over(tmp_path):
    from body_gym.interaction.sequence.accent import select
    from body_gym.interaction.sequence.gate import Gate

    hidden = 4
    state = dict(
        matrix=torch.zeros(15, 3 * hidden),
        bias=torch.zeros(15),
        choice=dict(rule=dict(feature="constant", mid=0.5), offset=0),
    )
    state["bias"][[5, 12]] = 2.0
    path = tmp_path / "speech-commit.pt"
    torch.save(state, path)
    plain = Gate.load(path, hidden)
    bias = np.zeros(23, dtype=np.float32)
    bias[0] = 12
    np.savez(
        tmp_path / "sequence-style.npz",
        weight=np.zeros((23, 3 * hidden), np.float32),
        bias=bias,
        names=["amazed1", *map(str, range(21)), "none"],
    )
    styled = Gate.load(path, hidden)
    seq = torch.randn(1, 3, hidden)
    mask = torch.tensor([[False, True, True]])
    obs = dict(playback_turn="A", playback_phrase=3, playback_words="Wow!")
    action = dict(
        playback_turn="A", playback_phrase=3, playback_gesture="delivery-delight"
    )
    assert styled.choose(seq, mask, obs) == plain.choose(seq, mask, obs) == 5
    assert plain.interpretation is None
    evidence = styled.interpretation

    def use(what):
        return select(None, what, "delivery-delight", action, evidence)

    assert use(obs)["accent"] == "wonder"
    assert use(dict(obs, playback_words="Wow! No,")) is None
    assert use(dict(obs, playback_turn="B")) is None
    assert use(dict(obs, playback_phrase=2)) is None
    assert use(dict(obs, playback_gesture_done=True)) is None
    assert styled.choose(seq, mask, dict(obs, playback_prior_words="Maybe. ")) == 5
    assert styled.interpretation is None
    styled.bias[0] = 12
    assert styled.choose(seq, mask, obs) == 0 and styled.interpretation is None


def test_bad_style_weights_do_not_load(tmp_path):
    from body_gym.interaction.sequence.gate import StyleReadout

    path = tmp_path / "broken.npz"
    np.savez(
        path,
        weight=np.full((23, 12), np.nan),
        bias=np.zeros(23),
        names=[*map(str, range(22)), "none"],
    )
    with pytest.raises(ValueError, match="Invalid"):
        StyleReadout(path, 4)


def test_return_yaw_only_if_previous_shake_owned_it():
    from body_gym.conversation_contract import FIELD
    from body_gym.interaction.sequence.correction import refresh

    angle = FIELD.index(2)
    source = Pose(yaw=5)
    points = np.zeros((2, 9))
    points[0, 1] = 5
    result = packet(points, [0.52, 0.5], [0.04, 0], [0, 1, 4, 5], source)
    result.update(playback_turn="A", playback_phrase=7, playback_gesture="nod")
    for previous, owned, expected in [
        ("shake", {1, 2}, True),
        ("nod", {1, 2}, False),
        ("shake", {1}, False),
    ]:
        updated = refresh(result, np.zeros(9), source, previous, owned)
        assert updated["playback_gesture"] == "nod" and updated["playback_turn"] == "A"
        assert bool(updated["axes"][0][angle]) == expected
        assert updated["target"][0][angle] == 0
    assert not result["axes"][0][angle]
    result["axes"][1][angle] = 1
    with pytest.raises(ValueError, match="ownership"):
        refresh(result, np.zeros(9), source, "shake", {1, 2})


def test_reversal_travel_starts_after_admission_and_obeys_sign():
    from body_gym.interaction.sequence.extras import consequence

    x = np.zeros((100, 9))
    x[6, 1] = -6
    x[30:50, 1] = 4
    assert consequence(x, None, "delivery-disappointment") is None
    assert not consequence(x, 20, "delivery-delight")["visible"]
    assert consequence(x, 20, "delivery-disappointment")["onset_ms"] == 200
    assert consequence(x, 20, "nod")["visible"]
    assert not consequence(x, 20, "shake")["visible"]


def test_word_range_is_a_prefix_of_the_real_input(monkeypatch):
    from body_gym.interaction.sequence import focus

    obs = dict(
        system="body",
        playback_prior_words="Lovely! ",
        playback_words="Your",
        playback_phrase_age=0.12,
    )
    mask = torch.tensor([[False, True, True, True, False]])
    terminal = torch.tensor([[False, True, True, False]])

    def encode(tokenizer, items, device, *, locate_words):
        if items[0][1] == "Lovely!":
            return {"input_ids": torch.tensor([[0, 1, tokenizer, 4]])}, terminal
        return {"input_ids": torch.tensor([[0, 1, 2, 3, 4]])}, mask

    monkeypatch.setattr(focus, "encode_words", encode)
    words = "Lovely! Your"
    chosen, used = focus.locate(2, obs, words, mask)
    assert used and chosen.tolist() == [[False, True, True, False, False]]
    assert not focus.locate(7, obs, words, mask)[1]
    assert not focus.locate(2, obs, "Late", mask)[1]
    with pytest.raises(ValueError, match="Inconsistent"):
        focus.locate(2, obs, words, ~mask)
    torch.manual_seed(13)
    sequence = torch.randn(1, 5, 6)
    a, _ = focus.features(2, obs, words, sequence, mask)
    sequence[:, 3:] += 11
    b, _ = focus.features(2, obs, words, sequence, mask)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert mask.sum() == 3


@pytest.mark.parametrize(
    "change",
    [
        {"playback_previous_gesture": "shake"},
        {"playback_phrase_age": 1.01},
        {"playback_gesture_done": True},
        {"playback_words_tail": True},
        {"system2_directed": True},
        {"playback_prior_words": "Long ago"},
        {"playback_prior_words": "Too. Many! "},
        {"playback_words": "I can count to five now."},
    ],
)
def test_only_a_recent_opening_in_this_turn(change):
    from body_gym.interaction.sequence.focus import opening

    base = dict(
        playback_prior_words="Delightful! ",
        playback_words="This",
        playback_phrase_age=0.44,
    )
    assert opening(base) == "Delightful!"
    assert opening(dict(base, **change)) is None


def test_picked_up_gesture_requires_fresh_unblocked_evidence_and_ownership():
    from body_gym.interaction.sequence import pickup

    d, o = context()
    d.pickups = set()
    d.body.pending_cue = d.body.directive_token = d.body.speech_performance = None
    d.extra = SimpleNamespace(
        pickup=True, end=0, hearing=SimpleNamespace(last_room=-1), last_interruption=-1
    )
    o.update(
        playback_phrase=9,
        playback_words="The",
        playback_prior_words="Perfect! ",
        playback_phrase_age=0.05,
        playback_turn_age=1.0,
    )
    assert pickup.request(d, o)
    assert not pickup.request(d, o)
    assert pickup.current(d, o, o)
    for change in (
        dict(playback_turn="B"),
        dict(playback_phrase=10),
        dict(playback_words="New"),
        dict(playback_prior_words="Wonderful! "),
        dict(playback_previous_gesture="shake"),
        dict(playback_gesture_done=True),
        dict(playback_words_tail=True),
        dict(playback_phrase_age=0.47),
        dict(playback_words="The new"),
    ):
        assert not pickup.current(d, o, dict(o, **change))
    d.body.effect = object()
    assert not pickup.current(d, o, o)
    d.body.effect = None
    d.extra.hearing.last_room = 1.4
    assert not pickup.current(d, o, o)
    d.extra.hearing.last_room = -1
    d.hold = True
    assert not pickup.current(d, o, o)


def test_quick_read_can_only_return_an_approved_first_positive(monkeypatch):
    from body_gym import streaming_speech
    from body_gym.interaction.sequence.pickup import proposal

    monkeypatch.setattr(
        streaming_speech, "audible_prefix", lambda obs: np.full(3200, 0.1)
    )
    words = SimpleNamespace(mark=lambda plan, turn, obs, gesture: gesture)
    motor = SimpleNamespace(propose=lambda p, o: (dict(count=1), "delivery-delight"))
    policy = SimpleNamespace(
        speech_motor=motor, style_bank=SimpleNamespace(request=lambda txt: "release")
    )
    o = dict(
        sequence_pickup=True,
        instruction="listen",
        playback_turn="u",
        playback_phrase=7,
        remaining=[0.0],
        playback_words="Now",
        playback_prior_words="Great! ",
        playback_phrase_age=0.03,
    )
    original = dict(count=0)
    assert proposal(words, policy, o, original) == "delivery-delight"
    assert proposal(words, policy, o, None) is None
    for change in (
        dict(remaining=[0.04]),
        dict(playback_phrase_age=0.21),
        dict(system2_directed=True),
        dict(playback_previous_gesture="nod"),
        dict(sequence_pickup=False),
    ):
        assert proposal(words, policy, dict(o, **change), original) is original
    for tag in ("nod", "shake", "uncertain", "delivery-disappointment"):
        motor.propose = lambda p, o, act=tag: (dict(count=1), act)
        assert proposal(words, policy, o, original) is original
    policy.style_bank.speaker_overlap = SimpleNamespace(present=lambda obs: True)
    motor.propose = lambda p, o: pytest.fail("No new proposal during overlap")
    assert proposal(words, policy, o, original) is original


def test_visible_motion_stops_at_the_next_gesture_and_ignores_single_ticks():
    from body_gym.interaction.sequence.delivery import visible

    x = np.zeros((32, 9))
    x[0, 0] = 8
    x[7, 0] = 5
    x[13:16, 4] = -10
    x[17:, 1] = 4
    assert visible(x, 1, 15) is None
    assert visible(x, 1, 23) == 13
    assert visible(x, 16, 32) == 17
    assert visible(x, 1, 2) is None


def test_viewer_uses_json_times_and_cuts_off_future_words():
    import json

    from body_gym.interaction.sequence.viewer import captions

    words = [
        dict(text="Wait.", since_first_audio_s=0.15),
        dict(text=" Not yet.", since_first_audio_s=0.55),
    ]
    scene = SimpleNamespace(
        cut=np.int64(16),
        speaker=[(np.int64(6), np.int64(10000), words)],
        room_text=[(np.int64(20), 8000, "Okay.")],
    )
    result = captions(scene, 200, 750)
    assert json.loads(json.dumps(result)) == [
        [320, 520, "Loopy", "Wait."],
        [600, 750, "Room", "Okay."],
    ]


def test_archive_preserves_existing_checksums_and_refuses_aliases(
    tmp_path, monkeypatch
):
    from body_gym.interaction.sequence import seal, verify

    src = tmp_path / "inputs.json"
    src.write_text("{}")
    link = tmp_path / "alias"
    link.symlink_to(src)
    target = tmp_path / "evidence.sha256"
    monkeypatch.setattr(seal, "paths", lambda root: [link])
    with pytest.raises(ValueError, match="symlink"):
        seal.seal(tmp_path, target)
    assert not target.exists()
    monkeypatch.setattr(seal, "paths", lambda root: [src])
    seal.seal(tmp_path, target)
    assert verify.audit_sums(tmp_path, (target.name,)) == 1
    src.write_text("[]")
    with pytest.raises(FileExistsError):
        seal.seal(tmp_path, target)
    with pytest.raises(ValueError, match="Checksum"):
        verify.audit_sums(tmp_path, (target.name,))


@pytest.mark.parametrize(
    "kind,n",
    [
        ("nod", 4),
        ("shake", 4),
        ("delivery-curiosity", 4),
        ("delivery-disappointment", 3),
    ],
)
def test_vivid_keeps_shape_and_unrelated_axes(kind, n):
    from body_gym.interaction.sequence.vivid import project

    base = np.arange(n * 9, dtype=float).reshape(n, 9) * 0.05
    before = base.copy()
    out = project(kind, base)
    assert out.shape == base.shape and not np.shares_memory(out, base)
    np.testing.assert_equal(base, before)
    np.testing.assert_equal(out[:, [3, 6, 7, 8]], base[:, [3, 6, 7, 8]])
    if kind == "nod":
        assert np.ptp(out[:, 1]) == 18
    elif kind == "shake":
        assert np.ptp(out[:, 2]) == pytest.approx(np.ptp(base[:, 2]) * 1.46)
    with pytest.raises(ValueError):
        project(kind, np.full_like(base, np.nan))

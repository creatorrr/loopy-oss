"""Causality, vocabulary and ownership tests for the two Stage C candidates."""

import numpy as np
import pytest
import torch
from body_gym.interaction.acting import decide, director
from body_gym.interaction.acting.learn import Actor, metrics
from body_gym.interaction.acting.scripts import ACTIONS, BLOCK, canonical, corpus
from body_gym.interaction.acting.social_data import schedule
from body_gym.interaction.acting.social_replay import track
from body_gym.interaction.acting.stimuli import prefixes
from body_gym.interaction.sequence.forward import synthetic_worker
from body_gym.interaction.sequence.scenes import Scene

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.speech_motion import ACCENTS, directed_plan


def observation(**overrides):
    return {
        **dict(
            playback_words="Could this really",
            playback_turn="a",
            playback_phrase=0,
            playback_prior_words="",
            state=[0.0] * 9,
            remaining=[0.0],
        ),
        **overrides,
    }


def scores(intent=4, voice=1, tone=4, handoff=None):
    p = np.r_[np.eye(7)[intent], np.eye(3)[voice], np.eye(7)[tone]]
    return np.append(p, int(handoff)) if handoff is not None else p


def test_reserved_topics_and_prefix_splits():
    split = {}
    seen = set()
    rows = corpus()
    assert len(rows) > 10000
    for row in rows:
        key = canonical(row["text"])
        assert split.setdefault(key, row["split"]) == row["split"]
        assert not BLOCK.search(row["text"])
        assert (row["text"], row["prior"]) not in seen
        seen.add((row["text"], row["prior"]))
    assert set(split.values()) == {"train", "dev", "test"}


def test_choices_account_for_audible_state():
    model = Actor()
    model.eval()
    x = torch.zeros((2, 7680))
    prior = torch.tensor([0, 1])
    a, b, c = model(x, prior)
    assert a.shape == (2, 9) and b.shape == c.shape == (2, 4)
    assert not torch.equal(c[0], c[1])
    single = Actor(state=False).eval()
    assert torch.equal(*single(x, prior)[2])
    rows = [dict(y=0, role=0, change=0), dict(y=1, role=1, change=1)]
    report = metrics(rows, [np.eye(k)[:2] for k in (9, 4, 4)])
    assert report["score"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        metrics(rows, [np.eye(k)[:2] for k in (8, 4, 4)])


def test_no_future_words_or_labels_in_feature_keys():
    wave = np.zeros((16000 * 3, 2), dtype=np.float32)

    def replay(end):
        marks = [
            dict(text=w, since_first_audio_s=t, audio_received_s=t)
            for w, t in (("Yes, ", 0.4), (end, 1.5))
        ]
        s = Scene("same", wave, [(0, len(wave), marks)], "own", end, direct_marks=True)
        return dict(prefixes(s))

    a = replay("I agree.")
    b = replay("no, wait.")
    assert a[44]["playback_words"].strip() == "Yes,"
    assert all(t >= 75 or a[t] == b[t] for t in a)
    assert a[100]["playback_words"] != b[100]["playback_words"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("playback_gesture_done", True),
        ("playback_words", ""),
        ("playback_words_tail", True),
        ("playback_turn", None),
        ("playback_phrase", None),
        ("remaining", [0.3]),
        ("celebration_phase", 2),
    ],
)
def test_silent_while_another_action_owns_the_turn(field, value):
    obs = observation(**{field: value})
    assert director.proposal(obs, scores()) is None
    assert not decide.eligible(obs)


def test_speaker_and_tone_are_distinct_from_stance():
    assert director.proposal(observation(), scores()) == "quotation-question"
    assert director.proposal(observation(), scores(0, 1, 5)) == "quotation-elated"
    assert director.proposal(observation(), scores(1, 0, 4), "nod") is None
    assert director.proposal(observation(), scores(1, 0, 4)) == "answer-yes"
    obs = observation(
        playback_previous_gesture="quotation",
        playback_phrase=16,
        playback_prior_words="A voice said yes. ",
    )
    assert director.proposal(obs, scores(4, 0, 5, True)) == "wonder"
    assert director.proposal(obs, scores(4, 0, 5, False)) is None
    assert director.proposal(obs, scores(4, 1, 5, True)) is None
    assert director.proposal(obs, scores(4, 2, 5, False)) == "double-take"
    assert director.proposal(observation(), scores(4, 2, 5, False)) is None


@pytest.mark.parametrize("name", ACCENTS)
def test_packets_are_well_formed_and_bounded(name):
    pose = Pose(right=-10.0, left=10.0)
    cmd = directed_plan(name, pose)
    path, _ = decode_plan(cmd, pose, pose, ConversationalGoals, writer_origin=True)
    assert len(path) > 8
    assert np.all(np.isfinite(cmd["target"]))
    assert max(abs(p.roll) for p in path) <= 20.0
    assert all(p.body == 0.0 for p in path)


def test_no_access_to_unverified_media(tmp_path):
    with pytest.raises(ValueError):
        synthetic_worker("example.invalid", tmp_path, ["encore"])
    folder = tmp_path / "synthetic/session"
    folder.mkdir(parents=True)
    with pytest.raises(ValueError):
        synthetic_worker("example.invalid", folder, ["encore", "prefix"])


def test_actor_requires_a_real_transition_and_prior_to_correct():
    p = [np.eye(9)[8], np.eye(4)[3], np.eye(4)[3]]
    assert decide.choose(observation(), p).action == "wait"
    obs = observation(
        playback_previous_gesture="delivery-delight", playback_prior_words="Great. "
    )
    assert decide.context(obs) == ACTIONS.index("delivery-pleased")
    assert decide.choose(obs, p).action == "double-take"
    p[-1] = np.eye(4)[2]
    assert decide.choose(obs, p).action == "wait"


def test_director_round_trip_and_optional_parameters(tmp_path):
    torch.manual_seed(71)
    head = director.Director(None).eval()
    x = torch.randn(2, 7680)
    path = tmp_path / "d.npz"
    weights = {k: p.detach().numpy() for k, p in head.state_dict().items()}
    np.savez(path, **weights, version=1)
    loaded = director.Director(path)
    for a, b in zip(head(x), loaded(x), strict=True):
        torch.testing.assert_close(a, b)
    np.savez(
        path,
        **weights,
        version=2,
        center=np.zeros(7680),
        opinion=np.ones(7680),
        intercept=np.array([0.0]),
        alpha=1.0,
        cutoff=0.6,
    )
    final = director.Director(path)
    reading = final.read(torch.randn(1, 6, 2560), torch.ones(1, 6, dtype=torch.bool))
    assert len(reading) == 18
    assert reading[-1] in (0.0, 1.0)
    weights["out.bias"][0] = np.nan
    np.savez(path, **weights, version=1)
    with pytest.raises(ValueError):
        director.Director(path)


def test_new_readout_does_not_replace_positive_stance_without_narration():
    base = ({"count": 1}, "nod")
    model = director.Director(None)
    model.uses_handoff = True

    def evaluate(obs):
        return model.apply_to_speech(obs, scores(5, 0, 5, True), base)

    assert evaluate(observation()) is base
    prior = observation(playback_previous_gesture="nod")
    assert evaluate(prior)[0]["count"] == 0
    after = observation(playback_previous_gesture="quotation")
    assert evaluate(after)[1] == "bright"


def test_tracker_simulation_has_distinct_trials_directions_and_lost_faces():
    a = list(schedule("dev", 24))
    b = list(schedule("test", 24))
    assert a != b
    assert a == list(schedule("dev", 24))
    assert any(f.value is None for case in b for f in case.frames)
    for case in b[:12]:
        result = track(case)
        assert result["stale"] == 0
        assert result["gestures"][0]["peak"] <= 15.0
        assert result["gestures"][1]["peak"] <= 7.0


def test_clause_classifier_uses_only_the_current_words_and_ignores_truncated_prefixes(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from body_gym import speech_motor

    head = director.Director(None).eval()
    with torch.no_grad():
        head.out.weight.zero_()
        head.out.bias.zero_()
        head.out.bias[7] = 10.0
    path = tmp_path / "clause.npz"
    package = {k: p.detach().numpy() for k, p in head.state_dict().items()}
    package.update(
        version=3,
        answer_weight=np.zeros((7, 7680), np.float32),
        answer_center=np.zeros(7680, np.float32),
        answer_bias=np.eye(7, dtype=np.float32)[2],
    )
    np.savez(path, **package)
    restored = director.Director(path)
    assert not restored.training
    sequence = torch.randn(1, 7, 2560)
    mask = torch.ones(1, 7, dtype=torch.bool)
    assert restored.read(sequence, mask).shape == (17,)
    y = restored.read(sequence, mask, clause=True)
    assert y.shape == (18,) and y[-1] == 1 and y[:7].argmax() == 2
    context = observation(
        system="speech",
        playback_words=" No thanks. ",
        playback_prior_words='She asked, "Have a drink?" ',
        playback_previous_gesture="quotation-question",
        playback_phrase=28,
    )
    assert restored.new_clause(context)
    assert not restored.new_clause(context | {"playback_phrase": 0})
    calls = []

    class Backbone:
        active_adapter = "default"
        config = SimpleNamespace(
            text_config=SimpleNamespace(_attn_implementation="eager")
        )

        def set_adapter(self, name):
            self.active_adapter = name

        def __call__(self, **kw):
            calls.append(self.active_adapter)
            return SimpleNamespace(last_hidden_state=sequence)

    policy = SimpleNamespace(
        backbone=Backbone(),
        processor=SimpleNamespace(tokenizer=None),
        device=torch.device("cpu"),
    )
    motor = SimpleNamespace(director=restored, stance=None)
    for length, known in (
        (7, True),
        (7, False),
        (speech_motor.MAX_SPEECH_TOKENS, True),
    ):

        def encode(tok, inputs, device, *, locate_words, length=length, known=known):
            assert inputs == [("speech", "No thanks.")] and locate_words
            return {"input_ids": torch.zeros(1, length)}, mask & known

        monkeypatch.setattr(speech_motor, "encode_words", encode)
        packet, name = speech_motor.SpeechMotor.propose(motor, policy, context)
        if length == 7 and known:
            assert name == "answer-no" and packet["count"] == 3
        else:
            assert name == "plain" and not packet["count"]
        assert policy.backbone.active_adapter == "default"
    assert calls == ["speech_motor"]
    for k, v in (
        ("answer_bias", np.zeros(8)),
        ("answer_center", np.full(7680, np.nan)),
        ("version", 99),
    ):
        np.savez(path, **(package | {k: v}))
        with pytest.raises(ValueError):
            director.Director(path)


def test_summary_counts_the_admitted_accent_and_detects_a_premature_correct_guess(
    tmp_path,
):
    import json

    from body_gym.interaction.acting import report

    track = np.zeros((41, 9))
    track[28:, 0] = 4.0
    f = tmp_path / "forks-00-0.json"
    d = dict(
        id=f.stem,
        target="delivery-pleased",
        cue=0.42,
        delay=6,
        cadence_ms=240,
        frames=40,
        events=[
            dict(
                t=20,
                start=26,
                status="admitted",
                action={"playback_gesture": "bright"},
                phrase=16,
            ),
            dict(
                t=32,
                start=38,
                status="admitted",
                action={"celebration_phase": 1},
                phrase=16,
            ),
            dict(t=33, start=39, status="stale"),
        ],
    )
    f.write_text(json.dumps(d))
    np.savez(f.with_suffix(".npz"), measured=track)
    item = report.describe("forks", f)
    assert item["early"] and item["last_hit"] and not item["after_cue"]
    assert len(item["moves"]) == 1 and item["moves"][0]["delay_ms"] == 160
    metrics = report.summary([item])
    assert metrics["premature"] == metrics["stale"] == 1
    assert not metrics["repeat"] and metrics["first_motion_s"]["median"] == 0.56

    # Measured Mac times belong to a separate comparison. They may only
    # enter that comparison if the provenance and cadence both match.
    with pytest.raises(ValueError, match="Incompatible playback"):
        report.describe("forks", f, timed=True)
    for local in (False, True):
        d.update(delay=2, cadence_ms=250, local=local)
        f.write_text(json.dumps(d))
        with pytest.raises(ValueError, match="Incompatible playback"):
            report.describe("forks", f)
        if local:
            assert report.describe("forks", f, timed=True) == item
        else:
            with pytest.raises(ValueError, match="Incompatible playback"):
                report.describe("forks", f, timed=True)


def test_ambiguous_training_prefixes_are_neutral_and_disjoint_from_the_new_speech(
    tmp_path,
):
    import json

    from body_gym.interaction.acting import contrast

    (tmp_path / "response-labels.json").write_text("[]")
    contrast.prepare(tmp_path)
    rows = json.loads((tmp_path / "contrast-labels.json").read_bytes())
    assert all(r["y"] == 0 for r in rows if r["source"] == "unknown")
    assert any(r["y"] == 5 for r in rows)
    assert any(r["y"] == 6 for r in rows)
    sets = [
        {canonical(r["text"]) for r in rows if r["split"] == part}
        for part in ("train", "dev")
    ]
    assert sets[0].isdisjoint(sets[1])
    assert (sets[0] | sets[1]).isdisjoint(contrast.reserved())


def test_version_five_compares_acoustic_evidence_at_the_word_mark(tmp_path):
    from types import SimpleNamespace

    from body_gym.actions import empty_action
    from body_gym.interaction.acting import ending
    from body_gym.playback_words import PlaybackWords

    head = director.Director(None)
    folder = tmp_path / "evidence"
    folder.mkdir()
    np.savez(
        folder / "director.npz",
        version=3,
        answer_center=np.zeros(7680),
        answer_weight=np.zeros((7, 7680)),
        answer_bias=np.zeros(7),
        **{k: p.detach().numpy() for k, p in head.state_dict().items()},
    )
    ending.package(tmp_path)
    ending.package(tmp_path, aligned=True)
    earlier = director.Director(folder / "director.npz")
    polling = director.Director(tmp_path / "ending" / "director.npz")
    model = director.Director(tmp_path / "aligned" / "director.npz")
    for k, v in earlier.state_dict().items():
        torch.testing.assert_close(v, model.state_dict()[k], rtol=0, atol=0)
    events = []

    def propose(policy, o):
        events.append(o["playback_words"])
        return empty_action(9), "plain"

    reader = PlaybackWords.__new__(PlaybackWords)
    reader.beat = None
    reader.audio = None
    motor = SimpleNamespace(director=model, propose=propose, commit=object())
    policy = SimpleNamespace(
        style_bank=SimpleNamespace(request=lambda _: "release", room_sound=None),
        speech_motor=motor,
    )
    obs = observation(
        playback_phrase=22,
        playback_previous_gesture="quotation",
        playback_prior_words='He said, "Come in." ',
        playback_words="I was happy",
        playback_turn_age=3.5,
        playback_phrase_age=0.8,
        playback_words_age=0.16,
        instruction="release",
    )
    assert (
        earlier.lookback(obs) == 3200
        and polling.lookback(obs) == 8000
        and model.lookback(obs) == 10560
    )
    for override in (
        dict(playback_words_age=0.251),
        dict(playback_words_age=-0.01),
        dict(playback_words_tail=True),
        dict(playback_phrase=0),
        dict(playback_gesture_done=True),
        dict(playback_previous_gesture="nod"),
        dict(playback_words="Yes"),
        dict(playback_turn=None),
    ):
        assert model.lookback(obs | override) == 3200
    # An update 160 ms old. The last strong sound ended 400 ms before
    # the mark. The delayed poll can still evaluate it.
    wave = np.zeros(32000, np.float32)
    wave[-8960] = 0.2
    for variant in (earlier, polling):
        motor.director = variant
        assert reader.action(policy, obs | {"own_audio": wave})["count"] == 0
    assert not events
    motor.director = model
    for other in (
        dict(own_audio=np.zeros_like(wave)),
        dict(own_audio=wave, playback_gesture_done=True),
        dict(own_audio=wave, remaining=[0.4]),
        dict(own_audio=wave, playback_words_age=0.3),
    ):
        reader.action(policy, obs | other)
    future = np.zeros_like(wave)
    future[-100] = 0.2
    reader.action(policy, obs | dict(own_audio=future, preview=0.2))
    assert not events
    reader.action(policy, obs | dict(own_audio=wave))
    assert events == ["I was happy"]


def test_compact_edit_never_shortens_the_motion_or_the_last_word():
    from body_gym.interaction.sequence.reel import quiet_end

    wave = np.zeros((160 * 320, 2))
    first = np.zeros((160, 9))
    second = first.copy()
    second[50, 4] = 0.08
    wave[40 * 320, 1] = 0.1
    stop = quiet_end(wave, [first, second])
    assert 60 <= stop < 100
    wave[123 * 320, 1] = 0.1
    assert quiet_end(wave, [first, second]) >= 136
    first[158, 2] = 1.0
    assert quiet_end(wave, [first, second]) == 160

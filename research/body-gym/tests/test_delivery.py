import numpy as np
from body_gym.delivery import DeliveryReadout, prosody


def test_state_retrieval_prefers_a_reachable_first_leg_within_the_selected_style(tmp_path):
    import json

    from body_gym.actions import empty_action, json_action
    from body_gym.style_bank import StyleBank, action_key

    rows = []
    for style, yaw, arousal in (("Shy", 0.9, 0.5), ("Shy", 0.1, 0.6), ("Bold", 0, 0.5)):
        plan = empty_action(9)
        plan["count"] = 1
        plan["axes"][0, 0] = 1
        plan["target"][0, 0] = yaw
        plan["seconds"][0, 0] = 0.32
        rows.append(
            dict(kind="state-delivery-delight", system=style, origin=[0] * 9,
                 direction=0, modes=[0, arousal, 0.5], action=json_action(plan))
        )
    (tmp_path / "style-bank.json").write_text(
        json.dumps(dict(requests={}, prototype_kinds=[], samples=[]))
    )
    (tmp_path / "delivery-performances.json").write_text(json.dumps(rows))
    observation = dict(system="Shy", modes=[0, 0.5, 0.5], state=[0] * 9)
    kind = rows[0]["kind"]
    assert StyleBank(tmp_path).sample(kind, observation) == rows[0]
    (tmp_path / "state-retrieval.json").write_text(json.dumps(dict(weights=[1, 0, 0, 0, 12, 0])))
    fitted = StyleBank(tmp_path)
    assert fitted.sample(kind, observation) == rows[1]
    assert action_key(fitted.action(kind, observation)) in fitted.delivery_plans
    assert fitted.sample(kind, dict(observation, system="Bold")) == rows[2]
    (tmp_path / "state-retrieval.json").write_text(
        json.dumps(dict(weights=[1, 0, 0, 0, 12, 0], rehearsal_candidates=4))
    )
    rehearsed = StyleBank(tmp_path)
    assert rehearsed.sample(kind, observation) == rows[1]
    # Starting close to the rapid turn makes the original performance feasible.
    aligned = dict(observation, state=[0, 0, 42, 40, 0, 0, 0, 0, 0])
    assert rehearsed.sample(kind, aligned) == rows[0]


def test_playback_attribution_guard_preserves_older_checkpoints(tmp_path):
    wave = np.zeros(32000, dtype=np.float32)
    width = len(prosody(wave)) + 1
    weights = dict(
        mean=np.zeros(width),
        scale=np.ones(width),
        coef=np.zeros((width, 4)),
        bias=np.array([5.0, 0.0, 0.0, 0.0]),
        threshold=0.75,
    )
    baseline = tmp_path / "original.npz"
    np.savez(baseline, **weights)
    emb = np.array([[-1.0], [1.0]])
    assert DeliveryReadout(baseline).classify(emb, [wave, wave]) == [
        "delight",
        "delight",
    ]
    guarded = tmp_path / "guarded.npz"
    np.savez(
        guarded,
        **weights,
        guard=np.r_[1.0, np.zeros(width - 1)],
        guard_threshold=0.5,
        guard_bias=0.0,
    )
    assert DeliveryReadout(guarded).classify(emb, [wave, wave]) == [None, "delight"]


def test_directed_affect_can_select_its_own_interruptible_performance(tmp_path):
    import json
    from types import SimpleNamespace

    from body_gym.actions import empty_action, json_action
    from body_gym.expressive_policy import realize
    from body_gym.style_bank import StyleBank, action_key

    (tmp_path / "style-bank.json").write_text(
        json.dumps(dict(requests={"Attend": "release"}, prototype_kinds=[], samples=[]))
    )
    rows = []
    observation = dict(
        system="Shy",
        state=[0.0] * 9,
        instruction="Attend",
        affect="joyful",
        time=[1.0],
        issued=[1.0],
        remaining=[0.0],
        system2_directed=True,
    )
    for kind, amplitude in (("delivery-delight", 0.1), ("state-delivery-delight", 0.2)):
        action = empty_action(9)
        action["count"] = 1
        action["axes"][0, 0] = 1
        action["target"][0, 0] = amplitude
        action["seconds"][0, 0] = 0.4
        rows.append(
            dict(
                kind=kind,
                system="Shy",
                modes=[0.0, 0.5, 0.5],
                direction=0.0,
                origin=[0.0] * 9,
                action=json_action(action),
            )
        )
        (tmp_path / "delivery-performances.json").write_text(json.dumps(rows))
        bank = StyleBank(tmp_path)
        policy = SimpleNamespace(
            style_bank=bank, trajectory_policy=None, command_memory=None, device="cpu"
        )
        _, _, targets, _ = realize(policy, [observation])
        np.testing.assert_allclose(targets[0, 0, 0], amplitude)

        from body_gym.playback_words import PlaybackWords

        overlap = dict(
            observation,
            system2_first_observation=True,
            own_audio=np.ones(32000, np.float32) * 0.05,
            playback_turn="ongoing",
            playback_words="That was lovely!",
            remaining=[0.6],
        )
        words = PlaybackWords.__new__(PlaybackWords)
        assert words.action(policy, overlap) is None
        _, _, targets, _ = realize(policy, [overlap])
        np.testing.assert_allclose(targets[0, 0, 0], amplitude)
        assert action_key(bank.action(kind, observation)) in bank.delivery_plans
        np.testing.assert_allclose(
            bank.action("delivery-delight", observation)["target"][0, 0], 0.1
        )


def test_quote_tail_allows_a_new_speaker_or_directive_to_interrupt():
    from types import SimpleNamespace

    from body_gym.playback_words import PlaybackWords

    readout = PlaybackWords.__new__(PlaybackWords)
    bank = SimpleNamespace(request=lambda text: text, room_sound=None)
    policy = SimpleNamespace(style_bank=bank)
    observation = dict(
        playback_words_tail=True,
        instruction="release",
        time=[4.0],
        issued=[3.6],
        audio=np.zeros(32000, np.float32),
    )
    assert readout.action(policy, observation)["count"] == 0
    assert (
        readout.action(policy, dict(observation, sound_direction=(1, 1, 0.5, 0.1)))
        is None
    )
    assert readout.action(policy, dict(observation, system2_directed=True)) is None
    assert readout.action(policy, dict(observation, instruction="hold")) is None


def test_second_speech_beat_uses_completed_pauses_within_the_audible_prefix():
    from body_gym.playback_words import beat_features

    sound = np.full(16000, 0.1, np.float32)
    sound[9600:14400] = 0
    observed = beat_features(sound, 0.4)
    assert len(observed) == 8
    assert observed[4] == 1
    assert abs(observed[5] - 0.1) < 0.001
    # A pause still in progress cannot count as the next vocal onset.
    assert beat_features(sound[:14001], 0.4)[4] == 0


def test_phrase_nod_leaves_a_low_pose_before_pitching_farther_down():
    from types import SimpleNamespace

    from body_gym.actions import empty_action
    from body_gym.style_bank import LIMIT, StyleBank

    direct = empty_action(9)
    direct["count"] = 1
    direct["axes"][0, 1] = 1
    direct["target"][0, 1] = 20 / LIMIT[1]
    leveled = empty_action(9)
    bank = SimpleNamespace(
        groups={"phrase-nod", "level-nod"},
        action=lambda name, observation: direct if name == "phrase-nod" else leveled,
    )
    slumped = [0.0, 13.9, 0.0, 0.0, -67.0, 65.0, -0.0035, 0.0, -0.005]
    assert StyleBank.phrase_action(bank, "nod", {"state": slumped}) is leveled
    direct["target"][0, 1] = 5 / LIMIT[1]
    assert StyleBank.phrase_action(bank, "nod", {"state": [0.0] * 9}) is direct


def test_disappointment_requires_fitted_positive_evidence_when_enabled():
    from types import SimpleNamespace

    import torch
    from body_gym.playback_words import PlaybackWords

    class Inputs(dict):
        def to(self, device):
            return self

    class Classifier:
        device = "cpu"
        config = SimpleNamespace(id2label={0: "curiosity", 1: "disappointment"})
        label = 1

        def __call__(self, *, output_hidden_states):
            assert output_hidden_states
            logits = torch.full((1, 2), -5.0)
            logits[0, self.label] = 5.0
            return SimpleNamespace(
                logits=logits, hidden_states=[torch.tensor([[[1.0, 0.0]]])]
            )

    readout = PlaybackWords.__new__(PlaybackWords)
    readout.classifier = Classifier()
    readout.tokenizer = lambda *args, **kwargs: Inputs()
    readout.threshold = 0.5
    readout.disappointment_threshold = 0.5
    readout.disappointment_cutoff = 0.4
    readout.disappointment_weights = torch.tensor([0.0, 1.0])
    assert readout.classify("A fact") is None
    readout.classifier.label = 0
    assert readout.classify("A question") == "delivery-curiosity"
    readout.classifier.label = 1
    readout.disappointment_weights = torch.tensor([1.0, 0.0])
    assert readout.classify("A disappointment") == "delivery-disappointment"


def test_spoken_uncertainty_respects_current_plan_and_checkpoint():
    from types import SimpleNamespace

    from body_gym.actions import empty_action
    from body_gym.playback_words import PlaybackWords
    from body_gym.style_bank import action_key

    readout = PlaybackWords.__new__(PlaybackWords)
    readout.classify = lambda text: "uncertain"
    bank = SimpleNamespace(
        request=lambda text: text,
        language=None,
        groups={"recover-uncertain"},
        delivery_plans=set(),
        action=lambda kind, obs: {"count": 1, "selected": kind},
    )
    policy = SimpleNamespace(style_bank=bank)
    obs = dict(
        instruction="release",
        playback_words="I'm unsure.",
        playback_turn="reply",
        playback_turn_age=1,
        own_audio=np.full(16000, 0.1, np.float32),
        remaining=[0.0],
        plan=empty_action(9),
    )
    assert readout.action(policy, obs)["selected"] == "uncertain"
    bank.groups.add("spoken-uncertain")
    assert readout.action(policy, obs)["selected"] == "spoken-uncertain"
    assert readout.action(policy, dict(obs, instruction="hold")) is None
    active = dict(obs, remaining=[0.3])
    assert readout.action(policy, active)["count"] == 0
    bank.delivery_plans.add(action_key(active["plan"]))
    assert readout.action(policy, active)["selected"] == "recover-uncertain"


def test_learned_speech_motor_only_controls_the_first_free_audible_phrase():
    from types import SimpleNamespace

    from body_gym.actions import empty_action
    from body_gym.playback_words import PlaybackWords

    calls = []

    def propose(policy, observation):
        calls.append(observation["playback_words"])
        return {"count": 1}, "delivery-delight"

    readout = PlaybackWords.__new__(PlaybackWords)
    readout.beat = None
    readout.audio = None
    readout.classify = lambda _: "nod"
    bank = SimpleNamespace(
        request=lambda text: text,
        groups=set(),
        language=None,
        delivery_plans=set(),
        action=lambda name, _: {"count": 1, "selected": name},
    )
    policy = SimpleNamespace(
        style_bank=bank,
        speech_motor=SimpleNamespace(propose=propose, owns=lambda *_: False),
    )
    obs = dict(
        instruction="release",
        playback_words="We did it!",
        playback_turn="reply",
        playback_turn_age=0.8,
        playback_phrase=0,
        own_audio=np.full(16000, 0.1, np.float32),
        remaining=[0.0],
        plan=empty_action(9),
    )
    assert readout.action(policy, obs) == dict(
        count=1,
        playback_turn="reply",
        playback_phrase=0,
        playback_gesture="delivery-delight",
    )
    assert readout.action(policy, dict(obs, playback_turn=None)) is None
    assert readout.action(policy, dict(obs, instruction="hold")) is None
    for change in (
        dict(playback_turn_age=0.2),
        dict(playback_gesture_done=True),
        dict(own_audio=np.zeros(16000)),
        dict(remaining=[0.4]),
    ):
        assert readout.action(policy, dict(obs, **change))["count"] == 0
    assert (
        readout.action(policy, dict(obs, playback_phrase=1, playback_phrase_age=0.5))[
            "selected"
        ]
        == "nod"
    )
    assert calls == ["We did it!"]

    # A commitment checkpoint can reconsider a previously unclaimed turn as
    # later words arrive. An already-claimed phrase still goes through the
    # established follow-up gesture policy.
    policy.speech_motor.commit = object()
    later = dict(
        obs, playback_phrase=12, playback_phrase_age=0.5, playback_words="Me too!"
    )
    assert readout.action(policy, later)["playback_gesture"] == "delivery-delight"
    assert calls == ["We did it!", "Me too!"]
    readout.action(policy, dict(later, playback_previous_gesture="nod"))
    assert calls == ["We did it!", "Me too!"]

    policy.speech_motor.commit = None
    policy.speech_motor.positive_delivery = object()
    assert readout.action(policy, later)["playback_gesture"] == "delivery-delight"
    readout.action(policy, dict(later, playback_previous_gesture="delivery-pleased"))
    assert calls == ["We did it!", "Me too!", "Me too!"]

    # A transcript packet can contain the end of the evidence and the
    # beginning of the next sentence before the first movement has started.
    early = dict(later, playback_phrase_age=0.05, playback_words="That one")
    policy.speech_motor.epistemic = SimpleNamespace(first_across_clauses=True)
    results = iter([None, ({"count": 1}, "uncertain")])

    def first_only(_, observation, *, evidence_only):
        assert evidence_only
        assert observation["playback_words"] == "That one"
        return next(results)

    policy.speech_motor.propose = first_only
    for blocked in ({"remaining": [0.4]}, {"playback_previous_gesture": "nod"}):
        assert readout.action(policy, dict(early, **blocked))["count"] == 0
    assert readout.action(policy, early)["count"] == 0
    assert readout.action(policy, early)["playback_gesture"] == "uncertain"


def test_epistemic_speech_can_require_stronger_evidence_for_doubt(tmp_path):
    import torch
    from body_gym.epistemic_speech import EpistemicSpeech

    path = tmp_path / "epistemic.npz"
    sequence = torch.ones(1, 2, 3)
    mask = torch.ones(1, 2, dtype=torch.bool)
    for bias, expected in (([0, 0.2, 0, 0], None), ([0, 0, 0.2, 0], 4)):
        np.savez(
            path,
            weights=np.zeros((9, 4), np.float32),
            bias=np.array(bias, np.float32),
            margin=np.array([0.07, 0.34, 0.07, 0.07], np.float32),
            first_across_clauses=True,
        )
        head = EpistemicSpeech(path, hidden=3)
        assert head.choose(sequence, mask, original=0) == expected
        assert head.choose(sequence, mask, original=1) is None


def test_speech_stance_uses_only_the_marked_words_and_ignores_left_padding(tmp_path):
    import re

    import torch
    from body_gym.speech_stance import StanceReadout, encode_words, stance_features

    class Tokens(dict):
        def to(self, device):
            return self

    def tokenize(prompts, **kwargs):
        offsets = [[m.span() for m in re.finditer(r"\S+", text)] for text in prompts]
        width = max(map(len, offsets))
        offsets = [[(0, 0)] * (width - len(row)) + row for row in offsets]
        result = Tokens(input_ids=torch.zeros((len(offsets), width), dtype=torch.long))
        if kwargs["return_offsets_mapping"]:
            result["offset_mapping"] = torch.tensor(offsets)
        return result

    examples = [
        ("She said yes. Stay attentive.", "She said yes."),
        ("Watch.", "I'm excited!"),
    ]
    tokens, mask = encode_words(tokenize, examples, "cpu", locate_words=True)
    assert set(tokens) == {"input_ids"}
    assert mask.sum(1).tolist() == [3, 2]
    sequence = torch.zeros((*mask.shape, 2))
    sequence[mask] = torch.tensor([1.0, 0.0])
    sequence[~mask] = torch.tensor([0.0, 1.0])
    sequence[1, mask[1]] *= -1
    features = stance_features(sequence, mask)
    assert torch.equal(features[0], torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]))
    weights = np.zeros((3, 2), np.float32)
    weights[2, 0] = 1
    path = tmp_path / "attribution.npz"
    np.savez(path, weights=weights, bias=np.float32(-0.5))
    gate = StanceReadout(path, hidden=2)
    assert gate.reported(sequence, mask).tolist() == [True, False]
    assert gate.reported(sequence, torch.zeros_like(mask)).all()
    _, no_offsets = encode_words(tokenize, examples, "cpu", locate_words=False)
    assert no_offsets is None


def test_speech_forward_restores_adapter_and_attention_on_failure(monkeypatch):
    from types import SimpleNamespace

    import pytest
    from body_gym import speech_motor

    monkeypatch.setattr(
        speech_motor, "encode_words", lambda *args, **kwargs: ({}, None)
    )

    class Backbone:
        active_adapter = "default"
        config = SimpleNamespace(
            text_config=SimpleNamespace(_attn_implementation="sdpa")
        )

        def __init__(self, expected):
            self.expected = expected

        def set_adapter(self, adapter):
            self.active_adapter = adapter

        def __call__(self, **kwargs):
            assert self.active_adapter == "speech_motor"
            assert self.config.text_config._attn_implementation == self.expected
            raise RuntimeError("interrupted forward")

    for device, expected in (("mps", "eager"), ("cuda", "sdpa")):
        policy = SimpleNamespace(
            device=SimpleNamespace(type=device),
            processor=SimpleNamespace(tokenizer=None),
            backbone=Backbone(expected),
        )
        with pytest.raises(RuntimeError, match="interrupted forward"):
            speech_motor.SpeechMotor.propose(
                SimpleNamespace(stance=None),
                policy,
                {"system": "", "playback_words": "Yes"},
            )
        assert policy.backbone.active_adapter == "default"
        assert policy.backbone.config.text_config._attn_implementation == "sdpa"


def test_conditioned_shapes_load_only_checkpoint_gestures(tmp_path):
    import pytest
    from body_gym.speech_motor import load_conditioned_shapes

    celebration = np.ones((86, 44), np.float32)
    np.save(tmp_path / "celebration.npy", celebration)
    assert set(load_conditioned_shapes(tmp_path)) == {"delivery-delight"}
    uncertainty = celebration * 2
    path = tmp_path / "uncertainty.npy"
    np.save(path, uncertainty)
    shapes = load_conditioned_shapes(tmp_path)
    np.testing.assert_array_equal(shapes["uncertain"], uncertainty)
    np.testing.assert_array_equal(shapes["delivery-delight"], celebration)
    for scale, label in enumerate(("curiosity", "disappointment"), start=3):
        np.save(tmp_path / f"{label}.npy", celebration * scale)
        shapes = load_conditioned_shapes(tmp_path)
        np.testing.assert_array_equal(shapes["delivery-" + label], celebration * scale)
    uncertainty[0, 1] = np.nan
    np.save(path, uncertainty)
    with pytest.raises(ValueError, match="uncertain"):
        load_conditioned_shapes(tmp_path)


def test_commit_readout_uses_only_played_audio_and_returns_wait_on_ties():
    import torch
    from body_gym.speech_commit import CommitReadout, evidence_features
    from body_gym.streaming_speech import audible_prefix

    obs = {
        "own_audio": np.r_[np.zeros(28800), np.ones(3200)].astype(np.float32),
        "preview": 0.2,
        "playback_words": "I agree",
        "playback_turn_age": 0.5,
    }
    expected = evidence_features(obs, np.zeros(32000, np.float32))
    np.testing.assert_allclose(evidence_features(obs, audible_prefix(obs)), expected)
    head = CommitReadout(8)
    for param in head.parameters():
        torch.nn.init.zeros_(param)
    seq = torch.ones(1, 2, 8)
    mask = torch.tensor([[True, True]])
    assert head.choose(seq, mask, obs) == 0


def test_positive_delivery_uses_only_the_audible_part_of_self_playback(tmp_path):
    from types import SimpleNamespace

    import torch
    from body_gym.positive_delivery import PositiveDelivery

    widths = [6, 1, 51]
    coef = np.zeros((sum(widths), 3), np.float32)
    coef[6, 2] = 1
    path = tmp_path / "positive-delivery.npz"
    np.savez(path, widths=widths, mean=np.zeros(sum(widths)), scale=np.ones(sum(widths)),
             coef=coef, bias=[0, 0.1, 0])
    reader = PositiveDelivery(path, hidden=2)
    policy = SimpleNamespace(playback_encoder=lambda waves: torch.tensor([[np.max(waves[0])]]))
    observation = {"own_audio": np.r_[np.zeros(28800), np.ones(3200)].astype(np.float32)}
    assert reader.choose(policy, None, None, dict(observation, preview=0.2)) == 1
    assert reader.choose(policy, None, None, observation) == 2

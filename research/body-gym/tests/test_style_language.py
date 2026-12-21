import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from body_gym.style_language import RoleReranker, StyleLanguage


class RoleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.choices = [
            dict(name=name, detail=name, system=name) for name in ("formal", "playful")
        ]
        self.path = self.root / "style-language.json"
        self.path.write_text(json.dumps(self.choices))
        self.role_path = self.root / "style-roles.json"
        self.role_path.write_text(
            json.dumps(
                dict(
                    weights={"the guest": 2},
                    intercept=-1,
                    threshold=0,
                    rerank_weight=0.5,
                )
            )
        )

    def test_two_roles_reconsider_only_the_relevant_row_in_both_orders(self):
        reader = RoleReranker(self.role_path)
        scores = torch.tensor([[7.0, 6.0], [7.0, 6.0]])
        with patch(
            "body_gym.style_language.option_scores",
            side_effect=[torch.tensor([[0.0, 4.0]]), torch.tensor([[3.0, 0.0]])],
        ) as score:
            ids = reader.choose(
                None,
                ["THE Guest is shy, Loopy is bold.", "Shy."],
                scores,
                self.choices,
                torch.eye(2),
            )
        self.assertEqual(ids, [1, 0])
        self.assertEqual(score.call_count, 2)
        prompts = [call.args[1] for call in score.call_args_list]
        self.assertTrue(all(len(batch) == 1 for batch in prompts))
        self.assertIn("A. formal.", prompts[0][0])
        self.assertIn("A. playful.", prompts[1][0])

    def test_overflow_preserves_hit_and_canonical_rows_in_the_same_batch(self):
        self.role_path.unlink()
        language = StyleLanguage(self.path)
        language.cache.update({str(i): "playful" for i in range(128)})
        policy = SimpleNamespace(
            processor=SimpleNamespace(
                tokenizer=SimpleNamespace(encode=lambda *a, **kw: [0])
            ),
            backbone=SimpleNamespace(
                get_input_embeddings=lambda: torch.nn.Embedding(1, 2)
            ),
        )
        with patch(
            "body_gym.style_language.option_scores",
            side_effect=[torch.tensor([[5.0, 0.0]]), torch.tensor([[0.0, 5.0]])],
        ) as score:
            output = language.resolve(policy, ["0", "new", "formal", "new", "0"])
        self.assertEqual(output, ["playful", "formal", "formal", "formal", "playful"])
        self.assertEqual(len(language.cache), 128)
        self.assertEqual(score.call_count, 2)
        self.assertEqual(
            language.resolve(None, ["new", "formal"]), ["formal", "formal"]
        )


def test_fresh_directive_in_delayed_and_recorded_observations():
    from body_gym.conversation_contract import fresh_directive

    late = dict(time=[12.0], issued=[11.0], system2_directed=True)
    assert not fresh_directive(late)
    assert fresh_directive(dict(late, system2_first_observation=True))
    assert not fresh_directive(
        dict(late, system2_first_observation=True, system2_directed=False)
    )
    assert fresh_directive(dict(late, issued=[11.5]))


def test_directed_gesture_runs_once_when_first_seen_after_camera_delay():
    from body_gym.actions import empty_action
    from body_gym.style_bank import StyleBank

    action = empty_action(9)
    action["count"] = 1
    bank = SimpleNamespace(directed={"Nod twice.": "double"}, action=lambda *args: action)
    obs = dict(instruction="Nod twice.", system2_directed=True, system2_first_observation=True,
               time=[4.5], issued=[3.0], plan=empty_action(9))
    assert StyleBank.directed_action(bank, "double", obs) is action
    obs["system2_first_observation"] = False
    assert StyleBank.directed_action(bank, "double", obs)["count"] == 0


def test_command_sequence_starts_on_first_decision_and_keeps_its_later_phases():
    import numpy as np
    from body_gym.actions import empty_action
    from body_gym.command_policy import CommandMemory

    first, later = empty_action(9), empty_action(9)
    for action, target in ((first, .2), (later, -.2)):
        action["count"] = 1
        action["axes"][0, 0] = 1
        action["target"][0, 0] = target
    row = dict(tempo=1, amount=1, actions=[(0, first), (.50, later)])
    memory = SimpleNamespace(examples={"tilt": [row]}, origins={"tilt": np.zeros((1, 9))})
    obs = dict(time=[4.5], issued=[3.0], exposure=[3.0], poses=[[0] * 9], state=[0] * 9,
               system2_directed=True, directive_elapsed=0, plan=empty_action(9))
    def act():
        return CommandMemory.action(memory, ("tilt", 1, 1), obs)

    assert act() is first
    obs.update(time=[4.75], directive_elapsed=.25, plan=first)
    assert act()["count"] == 0
    obs.update(time=[5.0], directive_elapsed=.50)
    assert act() is later
    obs.update(time=[5.25], directive_elapsed=.75, plan=later)
    assert act()["count"] == 0


def test_tilt_uses_fitted_torso_once_from_the_new_instruction_pose():
    import numpy as np
    from body_gym.actions import empty_action
    from body_gym.command_policy import CommandMemory

    action = empty_action(9)
    action["count"] = 1
    action["axes"][0, 2:4] = 1
    action["target"][0, 2] = .6
    row = dict(tempo=1, amount=1, actions=[(0, action)])
    fit = dict(input_index=2, output_index=3, slope=1/45, intercept=0., range=[-.6, .6])
    memory = SimpleNamespace(examples={"sequence/1": [row]}, origins={"sequence/1": np.zeros((1, 9))}, tilt_torso=fit)
    pose = [0., 0., 11., 6., 0., 0., 0., 0., 0.]
    obs = dict(time=[1.], issued=[1.], exposure=[.8], poses=[[0.]*9], state=pose,
               directive_pose=pose, system2_directed=True, directive_elapsed=0., plan=empty_action(9))
    key = ("sequence/1", 1, 1)
    selected = CommandMemory.action(memory, key, obs)
    assert np.isclose(selected["target"][0][3], 11/45)
    assert selected["target"][0][2] == action["target"][0][2] and action["target"][0][3] == 0.
    obs.update(state=[0.]*9, plan=selected, directive_elapsed=.3)
    assert CommandMemory.action(memory, key, obs)["count"] == 0

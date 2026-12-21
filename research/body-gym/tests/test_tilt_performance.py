import copy
from types import SimpleNamespace

import numpy as np
import torch

from body_gym.actions import empty_action, json_action
from body_gym.command_policy import CommandMemory, read_tilts
from body_gym.conversation_contract import AXES
from body_gym.tilt_performance import fit


def test_slow_tilt_uses_complete_examples_and_holds_through_later_decisions():
    roll = AXES.index("roll_deg")
    torso = 3
    rows = []
    for start in (-.2, .2):
        initial = [0.] * 9
        initial[roll] = start
        actions = []
        for t, progress in enumerate((.25, .75, 1.)):
            a = empty_action(9)
            a["count"] = 1
            a["axes"][0, [roll, torso]] = 1
            a["seconds"][0, 0] = .5
            a["target"][0, roll] = start + progress * (.6 - start)
            actions.append((t, json_action(a)))
        rows.append(dict(initial=initial, label="tilt/1", tempo="slow", amount="medium", actions=actions))
    interrupted = dict(rows[0], label="sequence/1", actions=rows[0]["actions"][:1])
    original = copy.deepcopy(rows)
    profiles = fit([*rows, interrupted])
    profile = profiles["1/medium"]
    assert profile["examples"] == 2 and len(profile["packets"]) == 3
    calibration = dict(input_index=2, output_index=torso, slope=.01, intercept=0, range=[-.5, .5])
    memory = SimpleNamespace(
        slow_tilts=profiles, tilt_torso=calibration, examples={"sequence/1": [interrupted]},
        origins={"sequence/1": np.asarray([interrupted["initial"]])},
    )
    pose = [0., 0., 12., 0., 0., 0., 0., 0., 0.]
    obs = dict(time=[1.], issued=[1.], exposure=[], poses=[], state=pose, directive_pose=pose,
               system2_directed=True, directive_elapsed=0., plan=empty_action(9))
    key = ("sequence/1", "slow", "medium")
    first = CommandMemory.action(memory, key, obs)
    np.testing.assert_allclose(first["target"][0, [roll, torso]], [.15, .03])
    obs.update(plan=first, directive_elapsed=.25, state=[0.]*9)
    assert CommandMemory.action(memory, key, obs)["count"] == 0
    obs.update(directive_elapsed=2.)
    final = CommandMemory.action(memory, key, obs)
    np.testing.assert_allclose(final["target"][0, [roll, torso]], [.6, .12])
    obs.update(plan=final, directive_elapsed=5.4)
    assert CommandMemory.action(memory, key, obs)["count"] == 0
    obs.update(plan=empty_action(9), directive_elapsed=0., directive_pose=[0.]*9)
    replacement = CommandMemory.action(memory, key, obs)
    np.testing.assert_allclose(replacement["target"][0, [roll, torso]], [.15, 0.])
    memory.slow_tilts = {}
    assert CommandMemory.action(memory, key, obs)["count"] == 1
    assert rows == original


def test_auxiliary_reader_defers_and_can_refine_an_existing_tilt():
    weights = torch.tensor([[0., 1., 0., 0., 1., 1., 0., 0.],
                            [2., 0., 1., 0., 0., 0., 0., 1.]])
    reader = dict(weight=weights, yes=.48, no=-.5, mean=torch.zeros(2), scale=torch.ones(2),
                  intent=torch.eye(2), tempos=["quick", "normal", "slow"], amounts=["small", "medium", "large"])
    original = [("other", "normal", "medium"), ("double", "normal", "medium"),
                ("sequence/-1", "normal", "medium"), ("tilt/1", "normal", "medium")]
    x = torch.tensor([[3., 0.], [0., 2.], [0., 1.], [0., 1.]])
    intent = torch.tensor([[0., 1.], [1., 0.], [1., 1.], [1., 0.]])
    assert read_tilts(x, intent, reader, original, ["other", "double", "other", "double"]) == [
        ("tilt/1", "slow", "small"), original[1], ("tilt/-1", "quick", "large"), ("double", "normal", "medium")
    ]

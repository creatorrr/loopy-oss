"""Selection cannot trade a family failure or safety regression for higher reward."""
from copy import deepcopy

from run_eval_merge_v3 import choose

CONFIG = {"selection": {"baseline": "linear-0", "max_family_joint_success_regression": .1}}


def candidate(name, weight, joint=.5, raw=.8, robust=.4, families=(.5, .5)):
    return dict(name=name, weight=weight, metrics=dict(joint_success=joint, raw_safe=raw,
        robust_success=robust, by_family={f: {"joint_success": v} for f, v in zip(("a", "b"), families, strict=True)}))


def test_selection_rejects_raw_safety_and_family_regressions():
    base = candidate("linear-0", 0)
    safety = candidate("linear-0.5", .5, .7, .79)
    family = candidate("linear-0.75", .75, .7, .9, families=(.39, 1))
    winner, gates = choose([base, safety, family], CONFIG)
    assert winner == base
    assert gates[safety["name"]]["raw_safe"] is False
    assert gates[family["name"]]["family_floors"] is False


def test_selection_prioritizes_joint_then_robust_then_safety_then_smallest_weight():
    base = candidate("linear-0", 0)
    first = candidate("linear-0.25", .25, .6, .8, .5)
    second = candidate("linear-0.5", .5, .6, .8, .5)
    original = deepcopy([base, first, second])
    assert choose([base, first, second], CONFIG)[0] == first
    assert [base, first, second] == original
    second["metrics"]["raw_safe"] = .9
    assert choose([base, first, second], CONFIG)[0] == second
    first["metrics"]["robust_success"] = .6
    assert choose([base, first, second], CONFIG)[0] == first
    second["metrics"]["joint_success"] = .7
    assert choose([base, first, second], CONFIG)[0] == second


def test_family_floor_inclusive_and_baseline_is_always_available():
    base = candidate("linear-0", 0)
    edge = candidate("linear-0.1", .1, .6, families=(.4, .8))
    assert choose([edge, base], CONFIG)[0] == edge
    assert choose([base], CONFIG)[0] == base

import copy
import os

import numpy as np
import pytest
from motion_tuning.core import FAMILIES, SEEDS
from motion_tuning.eval_suite_v3 import (
    GENERATOR_SEEDS,
    _specs,
    build_suite,
    evaluate_path,
    interval_gap,
    offset_interval,
    validate_suite,
    witness_path,
)

FIELDS = ["roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z"]
DT = .02
ORIGIN = dict(roll=0., pitch=-8., yaw=0., body=0., right=-10., left=10., x=0., y=0., z=0.)


def task(family, cycles=2, track="natural"):
    natural, explicit, compatibility = _specs(family, np.random.default_rng(1), 0)
    spec = copy.deepcopy(natural if track == "natural" else explicit)
    if family in ("nod", "shake", "wiggle"):
        spec["exact_cycles"] = cycles
    return dict(family=family, track=track, eval_spec=spec, gesture_spec=compatibility)


@pytest.mark.parametrize("family", ["nod", "shake", "wiggle"])
@pytest.mark.parametrize("requested", [1, 2, 3])
def test_counted_cycles_reject_too_few_or_too_many(family, requested):
    target = task(family, requested)
    for performed in (1, 2, 3, 4):
        spec = {**target["eval_spec"], "exact_cycles": performed}
        path = witness_path(ORIGIN, FIELDS, DT, spec)
        report = evaluate_path(path, FIELDS, DT, len(path), target)
        assert report["complete_cycles"] == performed
        assert report["success"] is (performed == requested)
        assert report["checks"]["count"] is (performed == requested)


def test_cyclic_phase_sign_amplitude_and_incomplete_return():
    nod = task("nod", 2)
    path = witness_path(ORIGIN, FIELDS, DT, nod["eval_spec"])
    wrong = path.copy()
    wrong[:, 1] = 2 * ORIGIN["pitch"] - wrong[:, 1]
    assert not evaluate_path(wrong, FIELDS, DT, len(wrong), nod)["success"]
    incomplete = path[:230]
    result = evaluate_path(incomplete, FIELDS, DT, len(incomplete), nod)
    assert result["incomplete_excursion"] and not result["success"]
    weak_second = path.copy()
    weak_second[140:, 1] = ORIGIN["pitch"] + .7 * (weak_second[140:, 1] - ORIGIN["pitch"])
    result = evaluate_path(weak_second, FIELDS, DT, len(weak_second), nod)
    assert result["complete_cycles"] == 2 and not result["checks"]["amplitude"]
    shake = task("shake", 2)
    path = witness_path(ORIGIN, FIELDS, DT, shake["eval_spec"])
    path[:, 2] = 2 * ORIGIN["yaw"] - path[:, 2]
    report = evaluate_path(path, FIELDS, DT, len(path), shake)
    assert report["success"] and report["signed_excursions"] == [-1, 1, -1, 1]


def test_natural_directional_request_has_no_hidden_absolute_target():
    natural = task("tilt_left")
    explicit = task("tilt_left", track="explicit")
    spec = {**explicit["eval_spec"], "absolute_target_deg": -25.}
    path = witness_path(ORIGIN, FIELDS, DT, spec)
    assert evaluate_path(path, FIELDS, DT, len(path), natural)["success"]
    assert not evaluate_path(path, FIELDS, DT, len(path), explicit)["success"]
    # Changing the compatibility target cannot change natural primary metrics.
    altered = copy.deepcopy(natural)
    altered["gesture_spec"]["absolute_target_deg"] = 30.
    assert evaluate_path(path, FIELDS, DT, len(path), altered) == evaluate_path(path, FIELDS, DT, len(path), natural)


def test_hold_wrong_direction_and_return_to_neutral_controls_fail():
    target = task("tilt_left")
    hold = np.tile(list(ORIGIN.values()), (301, 1))
    assert not evaluate_path(hold, FIELDS, DT, len(hold), target)["success"]
    explicit = task("tilt_left", track="explicit")["eval_spec"]
    wrong = witness_path(ORIGIN, FIELDS, DT, {**explicit, "absolute_target_deg": 15.})
    assert not evaluate_path(wrong, FIELDS, DT, len(wrong), target)["checks"]["direction"]
    returned = witness_path(ORIGIN, FIELDS, DT, {**explicit, "absolute_target_deg": -15.})
    returned[-50:, 0] = np.linspace(returned[-50, 0], 0., 50)
    assert not evaluate_path(returned, FIELDS, DT, len(returned), target)["success"]


def test_disjoint_offsets_close_the_previous_four_degree_gap():
    spec = task("tilt_right", track="explicit")["eval_spec"]
    overlap = [offset_interval({**ORIGIN, "roll": roll}, spec) for roll in (-2., 2.)]
    assert interval_gap(*overlap) < 0
    disjoint = [offset_interval({**ORIGIN, "roll": roll}, spec) for roll in (-5., 5.)]
    assert interval_gap(*disjoint) == 4.


@pytest.fixture(scope="module")
def full_suite():
    upstream = os.environ.get("MOTION_TUNING_UPSTREAM")
    if not upstream:
        pytest.skip("MOTION_TUNING_UPSTREAM required for real kinematic witness checks")
    return build_suite(upstream)


def test_all_default_groups_have_safe_witnesses_and_disjoint_state_solutions(full_suite):
    tasks, groups = full_suite
    assert len(tasks) == 400 and len(groups) == 100
    for split in ("dev", "test"):
        selected = [t for t in tasks if t["split"] == split]
        assert len(selected) == 200
        assert {t["family"] for t in selected} == set(FAMILIES)
    validate_suite(tasks)
    for t in tasks:
        assert t["witness_metrics"]["safe"] and t["witness"]["lagged_clear"]
        explicit = next(s for s in tasks if s["group_id"] == t["group_id"] and s["state"] == t["state"] and s["track"] == "explicit")
        path = witness_path(t["origin"], FIELDS, DT, explicit["eval_spec"])
        assert evaluate_path(path, FIELDS, DT, len(path), t)["success"]
        if t["state_required"]:
            assert not t["witness"]["cross_state_task_success"]
        else:
            assert t["track"] == "natural" or t["eval_spec"]["mode"] == "cyclic"
    assert not set(GENERATOR_SEEDS["dev"]) & set(GENERATOR_SEEDS["test"])
    assert not {s for seeds in GENERATOR_SEEDS.values() for s in seeds} & {s for seeds in SEEDS.values() for s in seeds}
    assert not {s for seeds in GENERATOR_SEEDS.values() for s in seeds} & {611003, 611027, 622003, 622027, 633013, 633029}


def test_suite_validation_rejects_pose_leakage_and_overlapping_solutions(full_suite):
    tasks, _ = full_suite
    with pytest.raises(ValueError, match="excluded"):
        validate_suite(tasks, excluded_tasks=[{**tasks[0], "id": "old/train/task"}])
    changed = copy.deepcopy(tasks)
    pair = [t for t in changed if t["group_id"] == "v3/dev/tilt_left/0000" and t["track"] == "explicit"]
    pair[1]["origin"]["roll"] = pair[0]["origin"]["roll"] + 4
    with pytest.raises(ValueError, match="overlap"):
        validate_suite(changed)


def test_suite_validation_rejects_track_mismatch_and_hidden_state_labels(full_suite):
    tasks, _ = full_suite
    changed = copy.deepcopy(tasks)
    changed[0]["origin"] = {**changed[0]["origin"], "roll": 6.99999}
    with pytest.raises(ValueError, match="different starting poses"):
        validate_suite(changed)
    changed = copy.deepcopy(tasks)
    changed[1]["state_required"] = True  # Cyclic explicit labels are invariant.
    with pytest.raises(ValueError, match="state-required"):
        validate_suite(changed)
    old_phrase = {**tasks[0], "id": "old/task", "group_id": "old/group", "generator_seeds": [],
                  "origin": {**tasks[0]["origin"], "roll": 99.}}
    with pytest.raises(ValueError, match="instruction overlaps excluded"):
        validate_suite(tasks, excluded_tasks=[old_phrase])


def test_suite_rebuild_is_deterministic():
    upstream = os.environ.get("MOTION_TUNING_UPSTREAM")
    if not upstream:
        pytest.skip("MOTION_TUNING_UPSTREAM required for real kinematic witness checks")
    assert build_suite(upstream, groups_per_family=1) == build_suite(upstream, groups_per_family=1)

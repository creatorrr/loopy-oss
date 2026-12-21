import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
from motion_tuning.eval_scoring_v3 import (
    CORRECTION_TOLERANCES,
    V3Scorer,
    correction_metrics,
    selected_seeds,
)


def test_seed_selection_is_explicit_and_does_not_mutate_task():
    task = dict(generator_seeds=[11, 23, 37, 53])
    before = copy.deepcopy(task)
    assert selected_seeds(task) == [11, 23, 37, 53]
    assert selected_seeds(task, [23, 53]) == [23, 53]
    assert task == before
    for override in ([], [11, 11], [11, 999], [-1, 11], [True, 23], [11., 23]):
        with pytest.raises(ValueError):
            selected_seeds(task, override)


def test_correction_proxy_preserves_clip_tail_and_physical_units():
    fields = list(CORRECTION_TOLERANCES)
    raw = np.zeros((6, len(fields)))
    played = raw.copy()
    played[1, fields.index("pitch")] = .6
    played[2, fields.index("x")] = .0006
    played[5, fields.index("body")] = 2.
    trace = dict(raw=raw.tolist(), played=played.tolist(), fields=fields, clip_ticks=4, dt=.02)
    before = copy.deepcopy(trace)
    result = correction_metrics(trace)
    assert result["clip"]["fraction_proxy"] == .5
    assert result["hold_tail"]["fraction_proxy"] == .5
    assert result["full"]["fraction_proxy"] == .5
    assert result["clip"]["axes"]["x"]["max"] == pytest.approx(.6)
    assert result["clip"]["axes"]["x"]["unit"] == "mm"
    assert result["clip"]["axes"]["pitch"]["rms"] == pytest.approx(.3)
    assert trace == before
    trace["played"][0][0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        correction_metrics(trace)


@pytest.fixture
def real_inputs():
    upstream, bundle, tasks = (os.environ.get(name) for name in
        ("MOTION_TUNING_UPSTREAM", "MOTION_TUNING_BUNDLE", "MOTION_EVAL_V3_TASKS"))
    if not all((upstream, bundle, tasks)):
        pytest.skip("Set MOTION_TUNING_UPSTREAM, MOTION_TUNING_BUNDLE and MOTION_EVAL_V3_TASKS for real replay")
    task = next(json.loads(line) for line in Path(tasks).read_text().splitlines()
                if json.loads(line)["family"] == "nod")
    assert len(task["generator_seeds"]) == 4
    return upstream, bundle, task


def test_real_generator_matches_legacy_replay_and_spawn_workers(real_inputs):
    from motion_tuning.reward import TrajectoryScorer
    upstream, bundle, task = real_inputs
    original = copy.deepcopy(task)
    text = json.dumps(dict(idea="Two deliberate nods", recipe="go 1 p=6 E=0 | go 1 p=0 | go 1 p=6 | go 1 p=0 | hold 1"))
    seeds = task["generator_seeds"][:2]
    legacy = TrajectoryScorer(upstream, bundle, "cpu", capture=True).score(text, task, seeds=seeds)
    with V3Scorer(upstream, bundle, replay_workers=0) as sequential:
        reference = sequential.score(text, task, seeds=seeds, capture=True)
        invalid = sequential.score("not JSON", task)
        assert not invalid["valid"] and invalid["rows"] == []
        assert invalid["expected_seeds"] == task["generator_seeds"]
        four = sequential.score(text, task)
    with pytest.raises(RuntimeError, match="closed"):
        sequential.score(text, task)
    with V3Scorer(upstream, bundle, replay_workers=2) as parallel:
        pooled = parallel.score(text, task, seeds=seeds, capture=True)
    assert reference == pooled
    assert len(four["rows"]) == 4 and four["expected_seeds"] == task["generator_seeds"]
    assert all("trajectory" not in row for row in four["rows"])
    for old, new in zip(legacy["rows"], reference["rows"], strict=True):
        assert old["raw"] == new["raw"] and old["played"] == new["played"]
        assert old["trajectory"] == new["trajectory"]
        assert old["semantic_raw"] == new["semantic_raw"]
        assert old["semantic_played"] == new["semantic_played"]
        assert old["distortion"] == new["distortion"]
        assert isinstance(new["joint_success"], bool) and isinstance(new["robust_success"], bool)
    assert task == original

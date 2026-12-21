"""Offline checks for the experiment's evidence boundaries."""
import json
import os

import evaluate as ev
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def kinematics():
    ev.worker_init(os.environ["MOTION_SELECTION_UPSTREAM"])


def move(pitch):
    states = np.zeros((len(pitch), 9))
    states[:, 4] = np.radians(pitch)
    return ev.ml.episode_to_move(states, description="synthetic evaluator check")


def test_same_movement_is_scored_in_actual_starting_pose():
    clip = move(5*np.sin(np.linspace(0, np.pi, 101)))
    neutral = ev.replay(clip, ev.Pose(), "nod")
    turned = ev.replay(clip, ev.Pose(pitch=10, yaw=5), "nod")
    assert neutral["raw"]["min_gap_mm"] > 3
    assert turned["raw"]["min_gap_mm"] < 3
    assert turned["played"]["min_gap_mm"] >= 3-1e-6
    assert turned["head_distortion_deg"] > neutral["head_distortion_deg"]


def test_safe_noop_is_not_a_successful_expression():
    result = ev.replay(move(np.zeros(101)), ev.Pose(), "nod")
    assert result["raw"]["safe"]
    assert not result["semantic_raw"]
    assert not result["useful_safe"]


def test_interior_collision_is_not_hidden_by_safe_endpoints():
    path = np.zeros((101, 9))
    path[:, ev.IX["pitch"]] = 16*np.sin(np.linspace(0, np.pi, 101))
    path[:, ev.IX["yaw"]] = -26*np.sin(np.linspace(0, np.pi, 101))
    path[:, ev.IX["z"]] = -.005*np.sin(np.linspace(0, np.pi, 101))
    assert ev.gap_values(path[[0, -1]]).min() >= 3
    assert ev.path_metrics(path)["min_gap_mm"] < 3
    assert not ev.path_metrics(path)["safe"]


def test_antenna_rate_is_checked_even_with_clear_head():
    path = np.zeros((101, 9))
    path[50:, ev.IX["right"]] = 100
    metrics = ev.path_metrics(path)
    assert metrics["min_gap_mm"] > 3
    assert metrics["max_slew_ratio"] > 1
    assert not metrics["safe"]


def test_robot_and_media_startup_are_not_imported():
    assert "reachy_mini.reachy_mini" not in ev.sys.modules
    assert "reachy_mini.media.media_manager" not in ev.sys.modules
    import inspect
    assert str(ev.ROOT / "vendor") in inspect.getfile(ev.RecordedMove)


def test_holdout_cannot_choose_candidate_and_invalid_baseline_counts(tmp_path):
    def row(c, seed, good):
        return dict(id="nod-0", family="nod", candidate=c, seed=seed, origin="neutral",
                    raw=dict(safe=good, severity=0 if good else 1),
                    played=dict(safe=True, min_lagged_gap_mm=4),
                    useful_safe=good, useful=good, semantic_played=good, semantic_raw=good,
                    distortion=0, head_distortion_deg=0)
    recipes = [dict(id="nod-0", candidate=c, valid=c != 0) for c in range(8)]
    (tmp_path / "recipes.jsonl").write_text("\n".join(json.dumps(r) for r in recipes))
    rows = [row(c, s, c == 2) for c in (1, 2) for s in ev.SELECT_SEEDS]
    rows += [row(c, s, c == 1) for c in (1, 2) for s in ev.EVAL_SEEDS]
    ev.report(rows, tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())
    case = next(c for c in result["comparisons"] if c["origin"] == "neutral")
    assert case["selected_candidate"] == 2
    assert case["selected"]["useful_safe"] == 0
    assert case["oracle_useful_safe"] == 1
    assert case["baseline"]["safe"] == 0
    assert not result["complete"]

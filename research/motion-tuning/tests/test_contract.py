import copy
import json
import os
from pathlib import Path

import pytest
from motion_tuning.core import SEEDS, attach_upstream, parse_completion
from motion_tuning.data import make_tasks
from motion_tuning.reward import MotionReward, reward_from_replay


@pytest.fixture
def upstream():
    path = os.environ.get("MOTION_TUNING_UPSTREAM")
    if not path:
        pytest.skip("Set MOTION_TUNING_UPSTREAM for pinned source integration tests")
    attach_upstream(path)
    return Path(path)


def test_strict_parser(upstream):
    valid = json.dumps(dict(idea="nod", recipe="osc 2 p 6 1 | hold .5"))
    assert parse_completion(valid)
    for bad in [valid + " junk", '{"recipe":"hold 1"}',
                json.dumps(dict(idea="bad", recipe="osc 2 p nan 1")),
                json.dumps(dict(idea="bad", recipe="osc 2 p inf 1")),
                json.dumps(dict(idea="bad", recipe="go 1000000000 p=1")),
                json.dumps(dict(idea="bad", recipe="go 1 p=80"))]:
        assert parse_completion(bad) is None


def test_reward_does_not_reward_stationary_or_guard_masked_motion():
    row = dict(raw=dict(min_gap_mm=4, max_limit_ratio=.8, max_slew_ratio=.5,
                        ik_failed_frames=0, min_lagged_gap_mm=4, safe=True),
               played=dict(safe=True), useful=True, ticks=200, distortion=0, duration_s=4)
    good = reward_from_replay(row)
    idle = copy.deepcopy(row)
    idle["useful"] = False
    assert good == 4 and reward_from_replay(idle) == 0
    collision = copy.deepcopy(row)
    collision["raw"].update(min_gap_mm=-1, safe=False)
    assert reward_from_replay(collision) < good
    worse = copy.deepcopy(collision)
    worse.update(pitch_excess_deg=10, distortion=6)
    assert reward_from_replay(worse) < reward_from_replay(collision)


def test_disjoint_feasible_tasks(upstream):
    rows = make_tasks(upstream, (1, 1, 1))
    assert len(rows) == 30
    assert len({r["id"] for r in rows}) == 30
    assert all(r["witness_metrics"]["safe"] for r in rows)
    split_words = {s: {r["instruction"] for r in rows if r["split"] == s} for s in SEEDS}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert not split_words[a] & split_words[b]
        assert not set(SEEDS[a]) & set(SEEDS[b])


def test_prompt_state_ablation_preserves_scoring_tasks():
    from motion_tuning.evaluate import prompt_tasks
    tasks = [dict(id=f"{family}/{i}", family=family, origin={"pitch": i + shift})
             for family, shift in (("nod", 0), ("tilt_left", 10)) for i in range(3)]
    original = copy.deepcopy(tasks)
    mapped = prompt_tasks(tasks, "permuted")
    assert tasks == original
    assert prompt_tasks(tasks, "actual") == {t["id"]: t for t in tasks}
    for task in tasks:
        replacement = mapped[task["id"]]
        assert replacement["family"] == task["family"]
        assert replacement["origin"] != task["origin"]
        assert replacement["origin"] in [t["origin"] for t in tasks if t["family"] == task["family"]]
    with pytest.raises(ValueError, match="at least two"):
        prompt_tasks(tasks[:1], "permuted")


def test_reward_pairs_seeds_and_rejects_eval_tasks(tmp_path):
    class Scorer:
        seen = []
        def score(self, text, task, seeds):
            self.seen.append(seeds)
            return dict(reward=1., valid=True, rows=[])
    scorer = Scorer()
    callback = MotionReward(scorer, [dict(id="a", split="train"), dict(id="b", split="test")], tmp_path / "scores.jsonl")
    assert callback(["a", "b"], ["a", "a"]) == [1., 1.]
    assert scorer.seen[0] == scorer.seen[1]
    assert not set(scorer.seen[0]) & set(SEEDS["test"])
    with pytest.raises(ValueError, match="Evaluation"):
        callback(["x"], ["b"])


def test_frozen_generator_replay(upstream):
    bundle = os.environ.get("MOTION_TUNING_BUNDLE")
    if not bundle:
        pytest.skip("Set MOTION_TUNING_BUNDLE for the real 21.8M generator replay")
    import torch
    from motion_tuning.reward import TrajectoryScorer
    torch.set_num_threads(1)
    scorer = TrajectoryScorer(upstream, bundle)
    task = dict(split="train", family="nod", instruction="Nod twice.",
                origin=dict(roll=0., pitch=-4., yaw=0., body=0., right=-10., left=10., x=0., y=0., z=0.))
    text = json.dumps(dict(idea="nod", recipe="go .6 e=15 E=0 | osc 3 p 7 1.1 | go .7 p=0 | hold .4"))
    before = torch.random.get_rng_state().clone()
    one = scorer.score(text, task)
    two = scorer.score(text, task)
    assert one == two and one["valid"]
    assert torch.equal(before, torch.random.get_rng_state())
    assert len(one["rows"]) == 2
    assert not any(p.requires_grad for p in scorer.net.parameters())


def test_partial_sft_shards_are_rejected(tmp_path):
    from motion_tuning.core import digest
    from motion_tuning.train import load_sft_targets
    task = dict(id="train/nod/0", split="train")
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(json.dumps(task) + "\n")
    target = tmp_path / "sft-rank0.jsonl"
    target.write_text(json.dumps(dict(task=task, completion="{}")) + "\n")
    details = tmp_path / "sft-candidates-rank0.jsonl"
    details.write_text("{}\n")
    with pytest.raises(ValueError, match="no completion"):
        load_sft_targets(tmp_path, tasks_path, [task])
    receipt = dict(rank=0, world_size=2, tasks=1, tasks_sha256=digest(tasks_path),
                   target_sha256=digest(target), details_sha256=digest(details))
    proof = tmp_path / "sft-summary-rank0.json"
    proof.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Incomplete"):
        load_sft_targets(tmp_path, tasks_path, [task])
    receipt["world_size"] = 1
    proof.write_text(json.dumps(receipt))
    rows, _ = load_sft_targets(tmp_path, tasks_path, [task])
    assert len(rows) == 1
    target.write_text("changed\n")
    with pytest.raises(ValueError, match="changed"):
        load_sft_targets(tmp_path, tasks_path, [task])

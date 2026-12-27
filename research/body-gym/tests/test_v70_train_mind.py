"""A short fit learns cue from noise, and the report separates misses from false starts."""

import numpy as np
import pytest

pytest.importorskip("torch")
from body_gym.v70 import mind as M  # noqa: E402
from body_gym.v70.contract import EVENT_KINDS, MAX_TRACKS, PHASES, SKILLS  # noqa: E402
from body_gym.v70.train_mind import evaluate, fit  # noqa: E402


def episode(seed, t=40):
    """A loud tick means startle toward the sound for the next few ticks. Otherwise leave things be."""
    r = np.random.default_rng(seed)
    d = dict(hear=r.normal(0, 0.1, (t, 4 * M.HEAR)).astype(np.float32), tracks=np.zeros((t, MAX_TRACKS, M.TRACK), np.float32),
             me=np.zeros((t, M.SELF), np.float32), slow=np.zeros((t, M.SLOW + 2), np.float32), accept=np.full((t, 2, 4), -1),
             weight=np.zeros((t, 2), np.float32), shape=np.full((t, 2, 3), 0.8, np.float32), forbid=np.zeros((t, len(SKILLS)), bool),
             kind=np.full(t, -1), use=np.ones(t, np.float32), family=str(seed))
    d["accept"][:, 0] = PHASES.index("wait"), SKILLS.index("still"), M.NOTHING, 0
    d["weight"][:, 0] = 1
    at = int(r.integers(5, t - 6))
    d["hear"][at, :20] += 2
    d["accept"][at : at + 4, 0] = PHASES.index("start"), SKILLS.index("startle"), M.SOUND, 5
    d["kind"][at : at + 4] = EVENT_KINDS.index("bang")
    d["use"][at : at + 4] = 4
    return d


def test_short_fit_starts_on_the_cue_and_rests_otherwise():
    net, best = fit([episode(i) for i in range(64)], [episode(1000 + i) for i in range(12)], steps=120, size=16, window=40, device="cpu", log=lambda s: None)
    r = evaluate(net, [episode(2000 + i) for i in range(24)], "cpu")
    assert r["kinds"]["bang"]["aimed"] > 0.9 and r["false_start_rate"] < 0.03
    assert best["loss"] < 0.2


def test_gemmas_reading_reaches_training_only_after_it_landed(tmp_path):
    from body_gym.v70.train_mind import load

    d = episode(0)
    (tmp_path / "e/train").mkdir(parents=True)
    (tmp_path / "slow/train").mkdir(parents=True)
    np.savez(tmp_path / "e/train/a.npz", reads=np.array([[0.4, 0.8]]), **d)
    np.save(tmp_path / "slow/train/a.npy", np.ones((1, M.SLOW)))
    row = load(tmp_path / "e", "train", tmp_path / "slow")[0]["slow"]
    assert not row[:9].any() and (row[9:, : M.SLOW] == 1).all() and (row[9:, M.SLOW + 1] == 1).all()  # row 9 is decided at 0.8 s
    assert not load(tmp_path / "e", "train")[0]["slow"].any()
    (tmp_path / "slow/train/a.npy").unlink()
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "e", "train", tmp_path / "slow")

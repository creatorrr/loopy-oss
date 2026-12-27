"""The network must meet in the arena exactly what it was trained on, and must never need the script."""

import numpy as np
import pytest

pytest.importorskip("torch")
from body_gym.v70 import episodes, mind  # noqa: E402
from body_gym.v70.arena import Performer
from body_gym.v70.player import Player, controller  # noqa: E402
from body_gym.v70.situation import CATALOG, generate  # noqa: E402

from loopy.judgment.watch import Judge

pytestmark = pytest.mark.skipif(not CATALOG.exists(), reason="needs the recorded voices, sounds and people")


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    import torch

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("w") / "mind.npz"
    mind.export(mind.network(), path)
    return path


def test_live_rows_equal_the_rows_in_a_training_file(weights):
    scene, kept = generate("train", 3, episodes.assets()[0])[0], []

    class Shadow(Judge):
        """The rules act. The player only watches and notes what it would have been given."""

        def reset(self, situation):
            super().reset(situation)
            self.player = Player(weights)
            self.player.reset(situation)

        def decide(self, obs):
            self.player.poses.append(np.array(obs.measured))
            self.player.heard.append(obs.hear)
            if obs.quick is not None and (rows := self.player.rows(obs)) is not None:
                kept.append((round(obs.quick.scene.t / 0.08) - 1, rows))
            return super().decide(obs)

    _, hear50, trace = episodes.play(scene, Performer(Shadow()))
    file = episodes.episode(scene, trace, hear50)
    assert len(kept) > 0.8 * len(file["hear"])
    for k, (hear, tracks, me, _) in kept:
        if k < len(file["hear"]):
            np.testing.assert_allclose(hear, file["hear"][k], atol=1e-5, err_msg=f"hear {k}")
            np.testing.assert_allclose(tracks, file["tracks"][k], atol=1e-5, err_msg=f"tracks {k}")
            np.testing.assert_allclose(me, file["me"][k], atol=1e-4, err_msg=f"me {k}")


def test_an_untrained_network_drives_a_scene_without_the_script_and_repeats_itself(weights):
    scene = generate("train", 5, episodes.assets()[0])[0]
    c = controller(weights)
    assert not c.privileged
    a, b = (episodes.play(scene, controller(weights))[2] for _ in range(2))
    assert np.array_equal(a.command, b.command) and np.isfinite(a.measured).all()


def test_nothing_is_decided_during_a_stop_however_much_the_network_wants_to(weights):
    """A finish sent then would count as a new decision and could release what the stop has frozen."""
    from types import SimpleNamespace

    from body_gym.v70.contract import PHASES

    from loopy.judgment.rules import Doing

    player = Player(weights)
    player.reset(SimpleNamespace(seed=0))
    out = {k: np.zeros(n) for k, n in mind.HEADS.items()}
    out["phase"][PHASES.index("finish")] = 9
    player.net = SimpleNamespace(step=lambda *_: out)
    player.rows = lambda obs: (None, None, None, Doing("bounce", 1.0, 1.0))

    def told(held):
        p = SimpleNamespace(t=1.0, sights=[], held=held)
        return player.decide(SimpleNamespace(measured=np.zeros(9), hear=None, quick=SimpleNamespace(scene=p, seen_at=1.0)))

    assert [r.phase for _, r in told(False)] == ["finish"]
    assert told(True) == []

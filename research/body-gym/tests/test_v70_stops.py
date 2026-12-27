"""The teacher of the ear for stops: what its lines mean, and that Play hears with the very nets that were taught."""
import random

import numpy as np
import pytest
from body_gym.v70 import stop_lines

from loopy.sound.names import fetched
from loopy.sound.stops import WORDS, Look, Watch


def test_every_line_says_which_of_its_words_is_an_order():
    assert stop_lines.marks("(Stop) by, no [stop] it, hold [still] and don't wait") == [("stop", "maybe"), ("stop", "order"), ("still", "order"), ("wait", "not")]
    rng = random.Random(3)
    for word in stop_lines.WORDS:
        lines = [stop_lines.order(rng, word) for _ in range(50)]
        assert all((word, "order") in stop_lines.marks(line) for line in lines) and "[" not in stop_lines.plain(lines[0])
    assert not [line for line in (stop_lines.other(rng) for _ in range(500)) if "order" in dict(stop_lines.marks(line)).values()]
    assert [w.split()[-1] for w in WORDS] == list(stop_lines.WORDS)


def test_play_hears_with_the_small_net_that_was_taught(tmp_path):
    torch = pytest.importorskip("torch")
    from body_gym.v70.stops import Small
    torch.manual_seed(1)
    small, x = Small(24), np.random.default_rng(1).uniform(-65, -10, (300, 32)).astype(np.float32)
    small.out.bias.data += 5.0
    np.savez(tmp_path / "stop.npz", **small.numbers(), bar=0.0)
    watch = Watch(tmp_path / "stop.npz")
    taught = torch.sigmoid(small(torch.from_numpy(x)[None]))[0].amax(1).detach().numpy()
    assert np.allclose([watch(row) for row in x], taught, atol=1e-5)


@pytest.mark.skipif(fetched() is None, reason="run python -m loopy.sound.names fetch")
def test_play_looks_with_the_changes_that_were_taught(tmp_path):
    torch = pytest.importorskip("torch")
    from body_gym.v70.stops import SPAN, Sure
    torch.manual_seed(1)
    sure = Sure(layers=2).eval()
    for p in sure.up.parameters():
        torch.nn.init.normal_(p, std=0.02)
    np.savez(tmp_path / "look.npz", **sure.numbers())
    pcm = (3000 * np.random.default_rng(2).standard_normal(SPAN)).clip(-32768, 32767).astype("<i2")
    chances = sure(torch.from_numpy(pcm.astype(np.float32) / 32768)[None]).softmax(1)[0].detach().numpy()
    (word, likely), = Look(tmp_path / "look.npz", fetched())(pcm)
    assert word == WORDS[int(chances[1:].argmax())] and likely == pytest.approx(1 - chances[0], abs=1e-4)

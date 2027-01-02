"""The quick words without MLX: the same spectrum, every look with what lies behind it, however the sound comes in."""

import math

import numpy as np
import pytest

from loopy.sound.words_onnx import Mel, Reader

SOUND = np.sin(2 * np.pi * (100 * np.arange(48000) / 16000 + 1200 * (np.arange(48000) / 16000) ** 2)).astype(np.float32) * 0.3
PIECES = ["\u2581", "l", "oo", "p", "y", "\u2581L", "\u2581go"]


def pushed(mel, *cuts):
    return np.concatenate([mel.push(x) for x in np.split(SOUND, cuts)])


def test_the_spectrum_is_that_of_mlx():
    """The numbers are MLX's own for this sound, by mlx-audio 0.6.13."""
    rows = pushed(Mel())
    assert rows.shape == (299, 128)
    theirs = [
        [-5.6968, -9.0884, -10.4901, -11.5449, -12.6852, -13.6872],
        [-16.6210, -16.6254, -13.6733, -14.2134, -16.6352, -16.6355],
        [-16.6354, -16.6355, -16.6354, -16.6317, -14.3925, -16.6355],
    ]
    assert rows[[0, 50, 150]][:, [0, 20, 40, 64, 90, 127]] == pytest.approx(np.array(theirs), abs=1e-3)


def test_it_does_not_matter_in_which_pieces_sound_comes():
    assert np.abs(pushed(Mel()) - pushed(Mel(), 1, 300, 301, 5000, 5000, 20011)).max() < 1e-5


class Encoder:
    """Notes what every look is given. A look's keys hold its number, from 1."""

    def __init__(self):
        self.looks, self.asked = [], []

    def run(self, _, ask):
        n = (ask["mel"].shape[1] - 1) // 8 + 1 - int(ask["skip"][0])
        now = len(self.looks) + 1
        kept = ask["keys"][0, 0, :, 0]
        assert (now - kept == ask["ages"]).all()  # each place says how long ago it was written
        assert sorted(ask["ages"]) == list(range(1, min(now - 1, 70) + 1))  # the last 70 looks, each once
        self.asked.append(n)
        for i in range(n):
            end = ask["mel"].shape[1] - 8 * (n - 1 - i)
            self.looks.append(ask["mel"][0, max(0, end - 9) : end])
        new = np.zeros((24, 8, n, 128), np.float32) + np.arange(now, now + n, dtype=np.float32)[:, None]
        return np.zeros((n, 640), np.float32), new, new, ask["tail"]


class Next:
    """Writes the pieces of ``says`` one after another, each at the look that stands with it."""

    def __init__(self, reader, says=()):
        self.reader, self.says = reader, list(says)

    def run(self, _, ask):
        odds = np.zeros((1, len(PIECES) + 1), np.float32)
        odds[0, -1] = 1.0
        if self.says and self.reader.frame >= self.says[0][1]:
            odds[0, self.says.pop(0)[0]] = 2.0
        return odds, ask["h"] + 1, ask["c"]


@pytest.fixture
def reader():
    reader = Reader.__new__(Reader)
    reader.pieces, reader.blank, reader.names, reader.boost = PIECES, len(PIECES), [], ()
    reader.inside = np.array([p.isalnum() for p in PIECES] + [False])
    reader.net, reader.next = Encoder(), Next(reader)
    reader.begin()
    return reader


@pytest.mark.parametrize("step", [320, 1280, 3333, 9000])
def test_every_look_sees_its_own_rows_and_the_last_seventy_looks(reader, step):
    long = np.tile(SOUND, 3)
    looks = sum(reader.read(long[i : i + step]) for i in range(0, len(long), step))
    rows = Mel().push(long)
    assert looks == len(reader.net.looks) == reader.frame == (len(rows) - 1) // 8 + 1
    assert max(reader.net.asked) == min(Reader.MOST, math.ceil(step / 1280))  # what has waited is taken together
    for k, seen in enumerate(reader.net.looks):
        assert np.abs(seen - rows[max(0, 8 * k - 8) : 8 * k + 1]).max() < 1e-5


def test_words_come_with_their_looks_and_go_when_she_wakes(reader):
    reader.next = Next(reader, [(5, 2), (2, 2), (3, 3), (4, 5), (6, 9)])
    reader.read(SOUND[:16000])
    assert reader.words() == [["Loopy", 2, 5], ["go", 9, 9]]
    assert reader.hidden[0][0, 0, 0] == 5  # its memory moves on with a piece, and not with a look that gives none
    looks = reader.frame
    reader.forget()
    assert reader.words() == [] and reader.last == reader.blank and not reader.hidden[0].any()
    reader.read(SOUND[16000:])
    assert reader.frame > looks  # and the sound before stays

"""The motors as the gym makes them, and songs that are cut while Loopy dances and hears itself."""

import numpy as np
import pytest
from body_gym.v70 import music
from body_gym.v70.contract import HZ, RATE
from body_gym.v70.hearing import TICK
from body_gym.v70.whirr import EAR, Whirr, heard

from loopy.sound.hearing import HANN, HOP, MEL, WIN
from loopy.sound.room import WEIGHTS

needs_nets = pytest.mark.skipif(not (WEIGHTS / "room.npz").is_file(), reason="the ears are not installed")


def bands(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP]
    return 10 * np.log10((np.abs(np.fft.rfft(frames * HANN)) ** 2 @ MEL).mean(0))


def test_the_motors_are_as_loud_and_as_bright_as_they_were_measured():
    poses = np.zeros((40 * HZ, 9))
    poses[:, 4] = 100 / HZ * np.arange(len(poses))  # one ear at 100 degrees a second
    level = np.mean([bands(heard(poses, seed)) for seed in range(6)], axis=0)
    assert np.abs(level - EAR - np.mean([Whirr(seed).gain for seed in range(6)])).max() < 3
    assert not heard(np.zeros((HZ, 9))).any()  # and at rest there is nothing
    slow, fast = (bands(heard(poses * k, 1)).mean() for k in (0.5, 2.0))
    assert fast - slow == pytest.approx(15 * np.log10(4), abs=1.5)


@needs_nets
def test_a_scene_has_the_sound_of_the_body_that_moves_in_it():
    from body_gym.v70.episodes import Ears
    from body_gym.v70.soundscape import mix

    quiet = mix([], 4.0, room="here", seed=3)
    still, moves = Ears(quiet, 0), Ears(quiet, 0)
    for k in range(4 * HZ):
        still.listen(np.zeros(9))
        moves.listen(np.eye(9)[4] * 60 * np.sin(2 * np.pi * k / HZ))
    assert (still.room.reshape(-1) == quiet.room).all() and len(moves.beats) == len(still.beats) == HZ + 1
    level = [20 * np.log10(ears.room[HZ:].std() / 32768) for ears in (still, moves)]
    assert level[1] > level[0] + 6 and ears_outside(moves) > ears_outside(still) + 4


def ears_outside(ears):
    return 30 * float(ears.hear[HZ:, 2].mean())


@needs_nets
def test_it_stops_when_the_song_is_cut_and_dances_again_when_it_is_back():
    """On the robot it danced on for 24 s, and in the gym as well as soon as that can hear the motors."""
    hall = pytest.importorskip("body_gym.v70.hall")
    song = music.compose("tune-00043", 40.0)
    first, back, last = 14.0, 20.0, 26.0
    x = hall.cut_song(song.pcm[: 31 * RATE], [(first, back), (last, 99)], level=-30)
    out = hall.perform(x, seed=3)
    go = hall.dancing(out)
    t = np.arange(len(go)) / HZ
    assert len(go) == len(x) // TICK and go[(t > 4) & (t < first)].mean() > 0.9
    assert hall.frozen(out, first) < 1.3 and hall.frozen(out, last) < 1.3
    assert not go[(t > first + 1.3) & (t < back)].any() and not go[t > last + 1.3].any()
    assert t[go & (t > back)][0] - back < 2

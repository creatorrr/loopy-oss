"""A stale frame or a competing owner must cancel a learned gaze immediately."""

import numpy as np
import pytest

from loopy.perception.attention import Candidate, Observation
from loopy.perception.face_pursuit import FacePursuit


def test_pursuit_yields_and_does_not_replay_consumed_exposure(tmp_path):
    assert FacePursuit.from_checkpoint(tmp_path) is None
    path = tmp_path / "face-pursuit.npz"
    np.savez(
        path,
        w1=np.zeros((4, 39)),
        b1=np.zeros(4),
        w2=np.eye(4),
        b2=np.zeros(4),
        w3=np.zeros((3, 4)),
        b3=[2.0, 0.25, -0.1],
        mask=np.ones(39),
        threshold=0.0,
    )
    head = FacePursuit.from_checkpoint(tmp_path)
    face = Candidate(0.4, 0.4, 0.2, 0.2, 0.95, 10.0, -3.0)
    obs = Observation(0, 2.0, (face,))

    def step(obs, now, allowed=True):
        return head.step(obs, now, (1.0, 2.0), (0.0, 0.0), 4.0, allowed)

    output = step(obs, 2.0)
    assert output.yaw == pytest.approx(8.5)
    assert output.pitch == pytest.approx(0.0)
    assert step(obs, 2.02, False) is None
    assert step(obs, 2.04) is None
    assert step(Observation(1, 2.25, (face,)), 2.25) is not None
    assert step(Observation(2, 2.3, ()), 2.30) is None
    assert step(Observation(3, 2.55, (face,)), 3.30) is None
    ambiguous = Observation(4, 4.0, (face, face))
    assert head.prefer_association(ambiguous, 4.0)
    assert head.prefer_association(Observation(5, 4.5, (face,)), 4.5)
    assert not head.prefer_association(Observation(6, 5.0, (face,)), 5.0)

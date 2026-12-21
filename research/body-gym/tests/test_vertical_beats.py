import numpy as np

from body_gym.reward_calibration import cue_motion, vertical_beats
from body_gym.actions import empty_action
from body_gym.conversation_contract import AXES
from body_gym.waypoint_timing import fit_packet_time, retime
from loopy.motion.body import Pose


def test_two_lifts_require_two_returns_and_ignore_isolated_spikes():
    time = np.arange(125) / 50
    height = 4 * np.exp(-((time - .50) / .13) ** 2) + 3 * np.exp(-((time - 1.30) / .14) ** 2)
    height[102] = 5
    np.testing.assert_array_equal(vertical_beats(7 + height), [25, 65])
    assert not len(vertical_beats(np.linspace(0, 9, 100)))
    assert not len(vertical_beats(height / 5))
    trace = np.zeros((150, 9))
    trace[25:, 8] = height / 1000
    metrics = cue_motion(trace, 25, [1, 0, 0])
    assert metrics["vertical_beat_count"] == 2
    assert metrics["vertical_beat_interval_ms"] == 800


def test_rounding_can_be_repaired_while_preserving_holds_and_slew_limits():
    action = empty_action(9)
    action["count"] = 4
    axis = AXES.index("right_antenna_deg")
    action["axes"][:, axis] = 1
    action["target"][:, axis] = [-.1, .1, -.1, .1]
    action["seconds"][:, 0] = [.44, .52, .52, .48]
    action["seconds"][-1, 1] = .08
    assert retime(action, Pose(), 1) is None
    fitted = fit_packet_time(action, Pose())
    assert fitted["seconds"].sum() <= 2
    np.testing.assert_array_equal(fitted["seconds"][:, 1], action["seconds"][:, 1])
    np.testing.assert_array_equal(fitted["target"], action["target"])
    assert np.all(fitted["seconds"][:, 0] >= retime(action, Pose(), 0)["seconds"][:, 0])
    action["target"][:, axis] = [-1., 1., -1., 1.]
    assert fit_packet_time(action, Pose()) is None

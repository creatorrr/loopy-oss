import json

import numpy as np
from body_gym.recorded_emotions import source_phrase
from scipy.spatial.transform import Rotation


def test_look_up_keeps_peak_and_right_left_order_with_duplicate_timestamps(tmp_path):
    path = tmp_path / "looking-above.json"
    times = [0, 0.2, 0.2, 0.4, 0.6, 0.8, 1.0]
    rows = []
    for pitch in [0, 6, -3, -12, -22, -10, 0]:
        head = np.eye(4)
        head[:3, :3] = Rotation.from_euler("y", pitch, degrees=True).as_matrix()
        rows.append(
            dict(
                head=head.tolist(),
                antennas=np.deg2rad([2 * pitch, -pitch]).tolist(),
                body_yaw=0,
            )
        )
    path.write_text(json.dumps(dict(time=times, set_target_data=rows)))
    seconds, poses, window = source_phrase(path)
    assert len(seconds) <= 5 and np.all(np.diff(seconds) > 0)
    np.testing.assert_allclose(window, [0.0, 0.6])
    np.testing.assert_allclose(poses[-1, [1, 4, 5]], [-22, -44, 22], atol=1e-6)

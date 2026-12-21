"""Fixed-size action packing shared by the simulator and standalone policy."""

import numpy as np


def empty_action(n_axes=7):
    return dict(
        count=0,
        axes=np.zeros((4, n_axes), np.int8),
        target=np.zeros((4, n_axes), np.float32),
        seconds=np.zeros((4, 2), np.float32),
    )


def json_action(action):
    return {k: np.asarray(v).tolist() for k, v in action.items()}


def nine(action):
    result = json_action(action)
    for key in ("axes", "target"):
        a = np.asarray(action[key])
        result[key] = np.pad(a, ((0, 0), (0, 9 - a.shape[1]))).tolist()
    return result

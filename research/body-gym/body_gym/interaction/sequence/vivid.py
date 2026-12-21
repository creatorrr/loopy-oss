"""A more legible beat inside a selected gesture. Angles are relative degrees."""

import numpy as np


def project(act, delta, style=None):
    """Keep the recording's timing and ownership. Leave the release to the planner."""
    z = delta.copy()
    ears = z[:, 4:6]
    if act == "nod":
        # Readable from the front as well as in profile. Let the antennas
        # open on the first lift, dip and rebound with the head.
        z[:, 1] = [11.0, -7.0, 10.5, -3.5]
        z[:, 0] *= 1.75
        ears[:, 0] -= [4, 18, 4, 12]
        ears[:, 1] += [5, 12, 0, 6]
    elif act == "shake":
        # The ears used to point to one side for the whole shake.
        z[:, 2] *= 1.46
        z[:, 0] *= 1.42
        ears[0] *= 1.42
        ears[1] *= -1.04
    elif act == "delivery-curiosity":
        z[:, 0] *= [1.72, 1.30, 1.10, 0.9]
        z[:, 1] *= 1.70
        ears[:, 0] *= 1.50
        ears[:, 1] += [6, 13, 6, 1]
    elif act == "delivery-disappointment":
        # Keep the existing antenna droop. Start the bow before the line ends.
        z[:, 1] = [0.45 * z[2, 1], 0.89 * z[2, 1], z[2, 1]]
        z[:, 0] *= [1.35, 1.15, 1.0]
    elif act == "delivery-delight":
        if style == "fondness":
            # Tip toward the subject early and hold the lean through the release.
            peak = z[2, 0]
            z[:, 0] = [0.69 * peak, 1.15 * peak, 1.06 * peak, 0.55 * peak]
            z[:, 1] = [2.0, 2.5, 0.0, 1.0]
            ears *= [1.68, 1.29]
        elif style == "wonder":
            z[:, 0] *= [1.80, 1.13, 0.96, 1.42]
            z[:, 1] *= [1.44, 0.91, 1.05, 1.16]
            ears[:, 0] *= 1.44
            ears[:, 1] *= [0.20, 0.38, -1.4, -0.2]
        elif style == "achievement":
            z[:, 0] *= [1.45, 1.22, 1.18, 1.25]
            z[:, 1] = [4.0, -8.0, -12.0, -4.0]
            ears[0] *= 1.54
            ears[2] *= 1.57
        elif style == "gratitude":
            z[:, 0] *= 1.40
            z[:, 1] = [9.0, 11.5, -3.0, -1.0]
            ears[1] *= 1.48
        elif style == "amusement":
            z[:, 0] *= 1.62
            z[:, 1] *= [1.8, 1.95, 1.42, 1.32]
            ears[1::2, 1] -= 8
            ears[::2, 1] += 5
        elif style == "relief":
            z[:, 0] *= 1.88
            z[:, 1] *= [1.92, 1.7, 1.48, 1.12]
            ears[0] = 0.45 * ears[1]
        else:
            z[:, :2] *= [1.24, 1.11]
            ears[2] *= 1.80
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite expressive target")
    return z

"""Compare measured gesture onsets against an independent cue on the playback clock."""

import argparse
import json
import math
from pathlib import Path


def compare_onsets(left_s, right_s, *, cue_s=None, quiet=False, resolution_s=0.0):
    """Return a timing preference for two otherwise matched performances.

    Times are seconds from the same origin. A missing onset means the gesture
    was never observed. A quiet example has a known negative speech label.
    An unlocalized positive or uncertain label supplies no timing preference.
    """
    if resolution_s is None:
        raise ValueError("resolution_s must be specified")
    for value in (left_s, right_s, cue_s, resolution_s):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("timestamps and resolution must be finite and nonnegative")
    if quiet and cue_s is not None:
        raise ValueError("quiet examples cannot have a positive cue")

    onsets = (left_s, right_s)
    lags = [None if t is None or cue_s is None else t - cue_s for t in onsets]
    if quiet:
        costs = [float(t is not None) for t in onsets]
        tolerance = 0.0
    elif cue_s is None:
        return {"preference": None, "lag_s": lags}
    else:
        costs = [math.inf if lag is None else abs(lag) for lag in lags]
        tolerance = resolution_s

    left, right = costs
    gap = abs(left - right) if left != right else 0.0
    if gap <= tolerance or math.isclose(gap, tolerance, abs_tol=1e-12):
        preference = "tie"
    else:
        preference = "left" if left < right else "right"
    return {"preference": preference, "lag_s": lags}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pairs", type=Path, help="JSONL of measured onsets and speech cues"
    )
    args = parser.parse_args()
    with args.pairs.open() as stream:
        for line in stream:
            row = json.loads(line)
            result = compare_onsets(
                row["left_s"],
                row["right_s"],
                cue_s=row.get("cue_s"),
                quiet=row.get("quiet", False),
                resolution_s=row.get("resolution_s", 0.0),
            )
            print(json.dumps({**row, **result}, allow_nan=False))


if __name__ == "__main__":
    main()

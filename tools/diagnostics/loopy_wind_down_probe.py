"""Offline command-path replay; no robot, media, credentials or cloud access.

Run with .venv/bin/python tools/diagnostics/loopy_wind_down_probe.py.
The initial pose is the first center-phase command from the September27 trial.
The historical comparison changes only this simulation, never runtime defaults.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from loopy.motion.body import BodyState, Pose  # noqa: E402
from loopy.motion.motion import Motion  # noqa: E402

START = Pose(roll=1.56, pitch=-8.081820794518812, yaw=5.105219661027185,
             right=3.750805460820202, left=-19.898768929043243)


def replay(hold_seconds=None):
    motion = Motion(START, track=False, sway=False)
    motion.now = 0.0
    motion.wind_down()
    # Deliberate private seam for an isolated trajectory comparison.
    if hold_seconds is not None:
        motion.body._segments = [
            replace(segment, duration=hold_seconds) if segment.name == "goodnight_hold"
            else segment for segment in motion.body._segments
        ]
    previous_velocity = Pose()
    phases = {}
    for _ in range(500):
        phase = motion.body.phase
        motion.step(motion.now + .02, .02)
        stats = phases.setdefault(phase, dict(seconds=0.0, pitch_speed_deg_s=0.0,
                                            antenna_speed_deg_s=0.0,
                                            antenna_acceleration_deg_s2=0.0))
        stats["seconds"] += .02
        stats["pitch_speed_deg_s"] = max(stats["pitch_speed_deg_s"], abs(motion.vel.pitch))
        for field in ("right", "left"):
            speed = getattr(motion.vel, field)
            acceleration = (speed - getattr(previous_velocity, field)) / .02
            stats["antenna_speed_deg_s"] = max(stats["antenna_speed_deg_s"], abs(speed))
            stats["antenna_acceleration_deg_s2"] = max(
                stats["antenna_acceleration_deg_s2"], abs(acceleration))
        previous_velocity = motion.vel
        if motion.body.state == BodyState.ASLEEP:
            return phases
    raise RuntimeError("Offline wind-down failed to complete")


if __name__ == "__main__":
    print(json.dumps({"evidence": "20ms offline command replay, not physical validation",
                      "previous_0_3s": replay(.3), "current": replay()}, indent=2))

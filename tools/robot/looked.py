"""When somebody last looked at the robot.

"The robot is clear" is true for a few minutes. As a bare word in a command it can be copied into a script and still say so
when nobody is there: on 25 December 2026 a test script that had lost its folder switched the motors on like that. So the word
takes the time at which somebody looked, and an old one is refused:

    ladder.py --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --rung 4
"""

import argparse
import re
import time

WITHIN = 5  # minutes


def just_now(text, now=None):
    """For argparse: the time of day, as 13:52, at which somebody saw nothing and nobody within the robot's reach."""
    there = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", text)
    if not there:
        raise argparse.ArgumentTypeError("takes the time at which somebody looked at the robot, as 13:52")
    now = now or time.localtime()
    if (now.tm_hour * 60 + now.tm_min - int(there[1]) * 60 - int(there[2])) % 1440 > WITHIN:
        raise argparse.ArgumentTypeError(f"says {text}, and it is {now.tm_hour}:{now.tm_min:02}. Look at the robot again and give that time")
    return text

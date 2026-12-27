"""That the robot is clear is true for a few minutes, and no command from before can say it."""
import argparse
import time

import pytest

from tools.robot.looked import just_now


def at(clock):
    return time.strptime(f"2026-12-25 {clock}", "%Y-%m-%d %H:%M")


@pytest.mark.parametrize("said,now", [("13:52", "13:52"), ("13:52", "13:57"), ("23:58", "0:02"), ("9:05", "09:06")])
def test_whoever_looked_a_moment_ago_may_start(said, now):
    assert just_now(said, at(now)) == said


@pytest.mark.parametrize("said,now", [("13:52", "13:58"), ("13:52", "13:51"), ("13:52", "9:00"), ("yes", "13:52"), ("", "13:52"), ("25:00", "13:52"), ("--rung", "13:52")])
def test_an_old_word_or_none_at_all_moves_nothing(said, now):
    with pytest.raises(argparse.ArgumentTypeError):
        just_now(said, at(now))


@pytest.mark.parametrize("tool", ["ladder", "delays", "stage", "preflight"])
def test_a_command_copied_from_an_older_script_is_refused(tool, monkeypatch, capsys):
    """As on 25 December 2026, when one switched the motors on with nobody there."""
    import importlib

    module = importlib.import_module(f"tools.robot.{tool}")
    monkeypatch.setattr("subprocess.run", lambda *_, **__: pytest.fail("it went on"))
    words = ["--robot", "192.0.2.42", "--yes-the-robot-is-clear", "3:07"]
    now = time.localtime()
    if (now.tm_hour, now.tm_min // 13) == (3, 0):
        words[-1] = "15:07"
    with pytest.raises(SystemExit) as refused:
        dict(ladder=lambda: module.main(words), delays=lambda: module.arguments(words)).get(tool, lambda: module.arguments().parse_args(words))()
    assert refused.value.code == 2 and "Look at the robot again" in capsys.readouterr().err

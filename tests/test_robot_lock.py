"""One robot and several checkouts: two locks, taken by the real app, the real launch.sh and the tools. Nothing here asks for a robot."""
import asyncio
import contextlib
import fcntl
import http.client
import importlib
import io
import json
import os
import pwd
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import loopy.runtime.config as config
import loopy.runtime.session as session
from loopy.devices import devices
from loopy.devices.devices import (
    RobotTaken,
    lock_state,
    robot_locks,
    robot_owner,
    shared_lock_path,
)
from tools.diagnostics import reachy_session_status
from tools.robot import preflight as day

ROOT = Path(__file__).resolve().parents[1]
account_folder = devices.shared_locks  # as it is outside of the tests, which get another one
ROBOT = "feed0123456789ab"  # no robot has this ID
GIT = "git", "-c", "user.name=x", "-c", "user.email=x@example.invalid", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", "-C"


def repository(folder, commit=True):
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([*GIT, folder, "init", "-q"], check=True)
    if commit:
        subprocess.run([*GIT, folder, "add", "-A"], check=True)
        subprocess.run([*GIT, folder, "commit", "-qm", "one", "--allow-empty"], check=True)
    return folder


@pytest.fixture
def two(tmp_path):
    """Checkouts of two different repositories."""
    return repository(tmp_path / "one"), repository(tmp_path / "another")


@contextlib.contextmanager
def old_app(root):
    """An app from before the second lock. It takes the checkout's alone."""
    with (root / ".reachy-app.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def taken(locks):
    with pytest.raises(RobotTaken) as said, robot_owner(*locks):
        pass
    return str(said.value)


# The two locks ------------------------------------------------------------------------------------


def test_no_test_can_reach_the_lock_of_an_app_that_is_running(the_robots_locks):
    assert shared_lock_path(ROBOT).parent == the_robots_locks
    assert account_folder() not in (the_robots_locks, *the_robots_locks.parents)


@pytest.mark.parametrize("home", ("/another/home", "", None))
def test_nothing_that_somebody_sets_moves_the_robots_own_lock(monkeypatch, home):
    """Two apps with another HOME each would look at two locks, and both would drive her."""
    if home is None:
        monkeypatch.delenv("HOME", raising=False)
    else:
        monkeypatch.setenv("HOME", home)
    assert account_folder() == Path(pwd.getpwuid(os.getuid()).pw_dir) / ".local/share/loopy/locks"


@pytest.mark.parametrize("identity, name", [
    ("0c4-ab.C_d", "robot-0c4-ab.C_d.lock"), (" padded\n", "robot-padded.lock"), ("../../etc/x y", "robot-.._.._etc_x_y.lock"), ("é/\0", "robot-___.lock"),
    ("", "robot-unnamed.lock"), ("  ", "robot-unnamed.lock"), ("configure-your-reachy", "robot-unnamed.lock"), ("a" * 999, f"robot-{'a' * 100}.lock")])
def test_the_file_is_named_after_the_robot_and_stays_in_its_folder(identity, name, the_robots_locks):
    path = shared_lock_path(identity)
    assert path.name == name and path.parent == the_robots_locks
    with robot_owner(path):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_the_placeholder_is_the_one_of_the_settings():
    assert getattr(config, "NO_ROBOT", "configure-your-reachy") in devices.UNNAMED


def test_two_repositories_have_one_robot(two):
    here, there = (robot_locks(root, ROBOT) for root in two)
    assert here == (two[0] / ".reachy-app.lock", shared_lock_path(ROBOT)) and here[0] != there[0] and here[1] == there[1]
    with robot_owner(*here):
        said = taken(there)
        assert str(shared_lock_path(ROBOT)) in said and "Stop that application" in said and "never a stale one" in said  # or somebody deletes the file
        with robot_owner(*robot_locks(two[1], "another-robot")):  # which may well be driven meanwhile
            pass
    with robot_owner(*there):
        taken(here)
    with robot_owner(*here):
        pass


@pytest.mark.parametrize("names", [("", ""), ("configure-your-reachy", ""), ("configure-your-reachy", "configure-your-reachy")])
def test_two_apps_that_cannot_name_their_robot_do_not_both_get_one(two, names):
    with robot_owner(*robot_locks(two[0], names[0])):
        taken(robot_locks(two[1], names[1]))


def test_an_older_app_is_noticed_from_its_own_repository_and_only_from_there(two, tmp_path):
    linked = tmp_path / "worktree"
    subprocess.run([*GIT, two[0], "worktree", "add", "-q", "--detach", linked], check=True)
    with old_app(two[0]):
        for root in (two[0], linked):
            assert str(two[0] / ".reachy-app.lock") in taken(robot_locks(root, ROBOT))
        with robot_owner(*robot_locks(two[1], ROBOT)):  # the limit: it says nothing to others, so every checkout has to be updated
            pass
    with robot_owner(*robot_locks(linked, ROBOT)), pytest.raises(BlockingIOError), old_app(two[0]):
        pass


def test_whoever_does_not_get_both_keeps_neither(two):
    project, shared = robot_locks(two[0], ROBOT)
    with robot_owner(shared):
        taken((project, shared))
        assert lock_state(project) == "free"
    with old_app(two[0]):
        taken((project, shared))
        assert lock_state(shared) == "free"  # it was not even tried, since the project's comes first
    shared.unlink()
    shared.symlink_to(two[1] / "elsewhere")
    with pytest.raises(OSError), robot_owner(project, shared):
        pass
    assert lock_state(project) == "free" and lock_state(shared) == "unreadable" and not (two[1] / "elsewhere").exists()
    shared.unlink()
    with pytest.raises(KeyError), robot_owner(project, shared):
        assert lock_state(project) == lock_state(shared) == "held"
        raise KeyError("whatever goes wrong while it drives")
    assert lock_state(project) == lock_state(shared) == "free"


# The Linux machine beside a Mac -------------------------------------------------------------------

needs_perl = pytest.mark.skipif(not Path("/usr/bin/perl").exists(), reason="the Mac's own perl takes the lock there")


@needs_perl
def test_in_the_linux_machine_each_lock_is_taken_on_the_mac_too(two, the_mac):
    locks = robot_locks(two[0], ROBOT)
    there = [the_mac.path(lock) for lock in locks]
    with robot_owner(*locks):
        assert [lock_state(lock) for lock in (*locks, *there)] == ["held"] * 4
        assert stat.S_IMODE(there[1].stat().st_mode) == 0o600 and stat.S_IMODE(there[1].parent.stat().st_mode) == 0o700
    assert [lock_state(lock) for lock in (*locks, *there)] == ["free"] * 4
    for one in there:  # Play on the Mac, from this checkout and from another repository
        with robot_owner(one):
            assert "on the Mac" in taken(locks)
            assert [lock_state(lock) for lock in (*locks, *there) if lock != one] == ["free"] * 3
    with robot_owner(*locks):
        pass


@needs_perl
def test_whoever_goes_on_on_the_mac_or_has_a_stand_in_for_a_robot_does_not_ask_it(two, the_mac, rehearsal):
    real = robot_locks(two[0], ROBOT)
    with robot_owner(*map(the_mac.path, real)):
        with robot_owner(*real, here_only=True):  # as stage.py, whose app takes them there
            assert [lock_state(lock) for lock in real] == ["held"] * 2
        with robot_owner(*robot_locks(two[0], ROBOT, mode="simulator")):
            pass
        rehearsal()
        with robot_owner(*robot_locks(two[0], ROBOT, host="127.0.0.1")):
            pass
    assert the_mac.asked() == 0


@needs_perl
@pytest.mark.parametrize("name", ("reachy_known_good_nod", "reachy_motor_readings"))
async def test_a_tool_in_the_linux_machine_does_not_start_while_play_runs_on_the_mac(two, the_mac, monkeypatch, name):
    monkeypatch.syspath_prepend(str(ROOT / "tools/diagnostics"))
    tool = importlib.import_module(f"tools.diagnostics.{name}")
    monkeypatch.setattr(tool, "ROOT", two[0])
    monkeypatch.setattr(http.client.HTTPConnection, "connect", lambda _: pytest.fail("it asked the robot"))
    if name.endswith("nod"):
        monkeypatch.setattr(tool, "HOST", "192.0.2.7")
        monkeypatch.setattr(tool, "IDENTITY", ROBOT)
        start = tool.run(None, io.StringIO(), expressions=True)
    else:
        start = tool.collect("192.0.2.7", ROBOT)
    with robot_owner(*map(the_mac.path, robot_locks(two[1], ROBOT))), pytest.raises(RobotTaken, match="on the Mac"):
        await start


def test_the_launcher_makes_no_lock_for_a_robot_that_it_cannot_name(monkeypatch, capsys, the_robots_locks):
    for nameless in devices.UNNAMED:
        monkeypatch.setattr(day, "HARDWARE", nameless)
        with pytest.raises(SystemExit) as end:
            day.lock_part()
        out, err = capsys.readouterr()
        assert end.value.code == 2 and not out and "LOOPY_HARDWARE_ID" in err
    assert not the_robots_locks.exists()
    monkeypatch.setattr(day, "HARDWARE", ROBOT)
    day.lock_part()
    assert capsys.readouterr().out == f"{shared_lock_path(ROBOT)}\n" and lock_state(shared_lock_path(ROBOT)) == "free"


# Robots that are none -----------------------------------------------------------------------------


@pytest.fixture
def rehearsal(monkeypatch, tmp_path):
    """The environment that the launcher gives the apps of a dry run."""
    def begin():
        monkeypatch.setenv("GIT_DIR", day.NOWHERE)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "rehearsal"))
    return begin


def test_a_rehearsal_and_the_robot_do_not_wait_for_each_other(two, rehearsal, tmp_path):
    assert day.NOWHERE == devices.NOWHERE
    real = robot_locks(two[0], ROBOT)
    rehearsal()
    own = robot_locks(two[0], ROBOT, mode="network", host="127.0.0.1")
    assert own == (tmp_path / f"rehearsal/loopy-{ROBOT}.lock",)
    with robot_owner(*real), robot_owner(*own):
        taken(own)  # its own second app has to wait for its first
    assert shared_lock_path(ROBOT) in robot_locks(two[0], ROBOT, mode="network", host="192.0.2.7")  # nobody gets past it to a robot by those words
    assert shared_lock_path(ROBOT) in robot_locks(two[0], ROBOT, mode="local", host="127.0.0.1")  # nor on the robot itself


def test_the_simulator_leaves_the_robots_own_lock_alone(two):
    from loopy.runtime import arguments

    args = arguments.parser().parse_args(["--mode", "simulator", "--hardware-id", ROBOT])
    arguments.validate_args(args)
    assert args.hardware_id == devices.SIMULATED
    assert robot_locks(two[0], ROBOT, mode="simulator") == robot_locks(two[0], args.hardware_id, mode=args.mode, host=args.host) == (two[0] / ".reachy-app.lock",)


# The manager, when it stops an app ----------------------------------------------------------------


@pytest.fixture
def manager(monkeypatch, tmp_path, two):
    for name in ("CONFIG_HOME", "RUNTIME_DIR", "SESSION_ROOT"):
        monkeypatch.setenv(f"LOOPY_{name}", str(tmp_path / name.lower()))
    monkeypatch.setattr(session, "ROOT", two[0])
    made = session.SessionManager(paths := session.Paths())
    session.private_directory(paths.runtime)
    made.config["settings"].update(mode="network", host="192.0.2.7", hardware_id=ROBOT)
    yield made
    made.db.close()


def test_the_manager_knows_when_an_app_has_let_go(manager, two):
    project, shared = robot_locks(two[0], ROBOT)
    assert not manager.owner_released()  # no app has ever made the first, so nobody can say
    with old_app(two[0]):
        assert not manager.owner_released()
    assert not shared.exists() and manager.owner_released()  # an older app never made the second
    with robot_owner(project, shared):
        assert not manager.owner_released() and not manager.owner_released(str(project))
    assert manager.owner_released() and manager.owner_released(str(project))
    there = robot_locks(two[1], ROBOT)
    assert not manager.owner_released(str(there[0]))
    with robot_owner(*there):  # somebody else has the robot by now, which says nothing of the app that was here
        assert manager.owner_released() and not manager.owner_released(str(there[0]))
    project.unlink()
    project.symlink_to(two[1] / "elsewhere")
    assert not manager.owner_released()


class Running:
    """An app that the manager may stop. Its socket is gone when it is told to, and its locks when its process ends."""

    def __init__(self, manager, monkeypatch, mode, locks, tells):
        self.locks, self.up = contextlib.ExitStack(), True
        self.locks.enter_context(robot_owner(*locks))
        self.said = dict(state="asleep", connection_mode=mode, configuration={}, scope=dict(epoch=1), hardware=None if mode == "simulator" else {}, resources_closed=True)
        if tells:
            self.said["owner_lock"] = str(locks[0])

        async def status(_):
            return self.said if self.up else None

        async def stop(*_, **__):
            self.up = False
            return dict(accepted=True)

        async def nothing(*_, **__):
            return {}

        monkeypatch.setattr(session, "runtime_status", status)
        monkeypatch.setattr(session, "request", stop)
        monkeypatch.setattr(manager, "hardware", nothing)
        monkeypatch.setattr(manager, "start_backend", nothing)
        manager.set_state("backend", dict(process=dict(pid=0)))
        manager.set_state("dependencies", [dict(owned=False)])


def commanded(manager, command, **settings):
    """What the manager does for a command, settings and all, and what comes of it."""
    async def perform():
        await manager.perform(dict(id="x", command=command, adopt=True, settings=manager.config["settings"] | settings), "x")
        return manager.receipt("x")[1]
    return perform()


@pytest.mark.parametrize("which", ("the simulator", "an app from before the second lock", "an app that tells"))
async def test_a_stop_is_over_although_another_repository_has_the_robot(manager, two, monkeypatch, which):
    """The lock that an app of here had is free, and the robot's own has been somebody else's all along or is by now."""
    project, shared = robot_locks(two[0], ROBOT)
    simulator = which == "the simulator"
    if simulator:
        manager.config["settings"].update(mode="simulator")
    app = Running(manager, monkeypatch, "simulator" if simulator else "network", (project,), which != "an app from before the second lock")
    with robot_owner(*robot_locks(two[1], ROBOT)):
        ends = asyncio.create_task(commanded(manager, "apply" if simulator else "stop", mode="network"))
        await asyncio.sleep(.3)
        assert not ends.done()  # it still has its lock
        app.locks.close()
        assert (await asyncio.wait_for(ends, 5))["status"] == "completed"
        assert lock_state(shared) == "held"
    assert manager.get_state("backend") is None and manager.get_state("dependencies") == []


@pytest.mark.parametrize("command, settings", [("stop", {}), ("apply", dict(mode="simulator")), ("apply", dict(hardware_id="another"))])
async def test_an_adopted_app_has_the_robot_until_it_lets_go_whatever_was_saved_meanwhile(manager, two, monkeypatch, command, settings):
    with old_app(two[0]):  # an app of here once made its lock, and nobody has it now
        pass
    app = Running(manager, monkeypatch, "network", robot_locks(two[1], ROBOT), True)
    ends = asyncio.create_task(commanded(manager, command, **settings))
    await asyncio.sleep(.6)
    assert not app.up and not ends.done()  # it doesn't answer any more, and it still has her
    app.locks.close()
    assert (await asyncio.wait_for(ends, 5))["status"] == "completed"


def test_the_manager_of_a_rehearsal_asks_for_the_rehearsals_lock_alone(manager, two, rehearsal):
    real = robot_locks(two[0], ROBOT)
    rehearsal()
    manager.config["settings"].update(host="127.0.0.1")
    with robot_owner(*real):
        assert not manager.owner_released()
        with robot_owner(*robot_locks(two[0], ROBOT, host="127.0.0.1")):
            assert not manager.owner_released()
        assert manager.owner_released()


# Real processes -----------------------------------------------------------------------------------

APP = """
import sys

import loopy.devices.health as health
from loopy.runtime import app


class Asked:
    def __init__(self, host):
        pass

    def __enter__(self):  # what the app does first when it has its locks
        print("has the robot", flush=True)
        sys.stdin.readline()
        raise ConnectionError("there is none")

    def __exit__(self, *_):
        pass


health.RobotHealth = Asked
raise SystemExit(app.main(sys.argv[1:]))
"""


@pytest.fixture
def home(tmp_path):
    """The home folder of the processes that are started here."""
    folder = tmp_path / "home"
    folder.mkdir()
    return folder


def moved(root, home):
    """The robot's own lock lies in the account's home folder, whatever a process is told. So the copy of the source that a test starts gets another
    one, or it would take the real lock. It is in the Linux machine only when the test says so, wherever the test runs."""
    with (root / "src/loopy/devices/devices.py").open("a") as source:
        source.write(f"""

def shared_locks():
    return Path({str(home)!r}) / SHARED_LOCKS


GUEST = "THE_TEST_HAS_A_MAC" in os.environ
""")


@pytest.fixture
def started():
    """Starts processes, and leaves none behind."""
    made = []

    def start(command, **options):
        made.append(subprocess.Popen(list(map(str, command)), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True, **options))
        return made[-1]

    yield start
    for process in made:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate()


@pytest.fixture
def checkouts(tmp_path, home):
    """Two repositories that both have the whole app."""
    for name in ("here", "there"):
        shutil.copytree(ROOT / "src", tmp_path / name / "src", ignore=shutil.ignore_patterns("__pycache__"))
        moved(tmp_path / name, home)
        (tmp_path / name / "assets").symlink_to(ROOT / "assets")
        repository(tmp_path / name, commit=False)
    return tmp_path / "here", tmp_path / "there"


def test_the_second_of_two_real_apps_is_refused(home, tmp_path, started, checkouts):
    """The app of ``loopy play`` from checkouts of two repositories, up to its first question to the robot."""
    roots = checkouts

    def play(root, **more):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LOOPY_", "GIT_DIR"))}
        env |= dict(HOME=str(home), XDG_RUNTIME_DIR=str(tmp_path / "runtime"), PYTHONPATH=os.pathsep.join([str(root / "src"), *sys.path]), GEMINI_API_KEY="not-used")
        words = ["--run", "--mode", "network", "--host", "127.0.0.1", "--hardware-id", ROBOT, "--no-motion", "--no-camera", "--no-face-tracking", "--coordination", "off"]
        return started([sys.executable, "-c", APP, *words], cwd=root, env=env | more)

    def refused(app):
        out, err = app.communicate(timeout=120)
        return app.returncode == 1 and "has the robot" not in out and "RobotTaken" in err

    shared = home / devices.SHARED_LOCKS / f"robot-{ROBOT}.lock"
    first = play(roots[0])
    assert first.stdout.readline() == "has the robot\n", first.communicate()[1]
    assert lock_state(roots[0] / ".reachy-app.lock") == lock_state(shared) == "held"
    second, rehearsal = play(roots[1]), play(roots[1], GIT_DIR=day.NOWHERE)
    assert refused(second)
    assert rehearsal.stdout.readline() == "has the robot\n"  # the one that it brought along
    assert lock_state(roots[1] / ".reachy-app.lock") == "free"

    os.killpg(first.pid, signal.SIGKILL)  # a crash gives both back
    first.wait(10)
    third = play(roots[1])
    assert third.stdout.readline() == "has the robot\n", third.communicate()[1]
    third.communicate("\n", timeout=60)
    assert lock_state(roots[1] / ".reachy-app.lock") == lock_state(shared) == "free"


@needs_perl
def test_the_app_itself_does_not_start_in_the_linux_machine_beside_one_on_the_mac(home, tmp_path, started, checkouts, the_mac):
    """As ``LOOPY_LOCAL=1`` starts it in there."""
    root = checkouts[0]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LOOPY_", "GIT_DIR"))}
    env |= dict(HOME=str(home), XDG_RUNTIME_DIR=str(tmp_path / "runtime"), PYTHONPATH=os.pathsep.join([str(root / "src"), *sys.path]), GEMINI_API_KEY="not-used", THE_TEST_HAS_A_MAC="1")
    words = ["--run", "--mode", "network", "--host", "127.0.0.1", "--hardware-id", ROBOT, "--no-motion", "--no-camera", "--no-face-tracking", "--coordination", "off"]
    with robot_owner(the_mac.path(shared_lock_path(ROBOT))):
        app = started([sys.executable, "-c", APP, *words], cwd=root, env=env)
        out, err = app.communicate(timeout=120)
    assert app.returncode == 1 and "has the robot" not in out and "RobotTaken" in err and "owned_on_the_mac" in err
    assert lock_state(root / ".reachy-app.lock") == lock_state(home / devices.SHARED_LOCKS / f"robot-{ROBOT}.lock") == "free"


async def test_loopy_play_does_not_get_an_app_up_beside_that_of_another_repository(manager, home, checkouts, monkeypatch):
    """From the step in which the manager starts the app. Before it Play only asks the robot how it lies there."""
    monkeypatch.setattr(devices, "shared_locks", lambda: home / devices.SHARED_LOCKS)
    monkeypatch.setattr(session, "ROOT", checkouts[0])
    monkeypatch.setattr(session, "readiness", lambda _: {})
    for name, value in dict(HOME=home, PYTHONPATH=os.pathsep.join([str(checkouts[0] / "src"), *sys.path]), GEMINI_API_KEY="not-used", OPENAI_API_KEY="not-used").items():
        monkeypatch.setenv(name, str(value))
    manager.config["settings"].update(host="127.0.0.1", recording=False, behavior="off", identity_gallery=None)
    with robot_owner(*robot_locks(checkouts[1], ROBOT)):
        with pytest.raises(RuntimeError, match="did not become ready"):
            await manager.start_backend()
    assert "RobotTaken" in (manager.paths.runtime / "backend.log").read_text()
    assert manager.children[-1].wait(10) == 1 and manager.owner_released()


@pytest.fixture
def stand_ins(home, tmp_path):
    """A folder in front of the path with the words that launch.sh asks for, and the environment with it."""
    folder = tmp_path / "bin"
    folder.mkdir()

    def add(name, text):
        (folder / name).write_text("#!/bin/sh\n" + text)
        (folder / name).chmod(0o700)

    for silent in ("node", "netstat", "route", "ifconfig"):
        add(silent, "")
    add("pmset", "echo AC Power\n")
    add("sysctl", "echo 50\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LOOPY_", "GIT_DIR"))}
    return SimpleNamespace(add=add, env=env | dict(HOME=str(home), PATH=f"{folder}{os.pathsep}{env['PATH']}", XDG_RUNTIME_DIR=str(tmp_path / "runtime"),
                                                   LOOPY_HOST="192.0.2.7", LOOPY_HARDWARE_ID=ROBOT))


@pytest.mark.skipif(not shutil.which("flock"), reason="the Linux machine's side")
def test_launch_sh_in_the_linux_machine_is_refused_from_another_repository(home, tmp_path, started, stand_ins):
    stand_ins.add("uname", "echo Linux\n")
    stand_ins.add("mac", 'echo "on the Mac: $*"\nexec cat\n')  # as long as that runs, launch.sh keeps its locks
    roots = []
    for name in ("one", "another"):
        root = tmp_path / name
        for part in ("tools/robot/launch.sh", "tools/robot/preflight.py", "src/loopy/__init__.py", "src/loopy/devices/__init__.py", "src/loopy/devices/devices.py"):
            (root / part).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / part, root / part)
        moved(root, home)
        (root / "coordinator").mkdir()
        (root / "coordinator/package.json").write_text("{}")
        (root / ".gitignore").write_text(".venv\n.reachy-app.lock\n")
        roots.append(repository(root))
        (root / ".venv").symlink_to(sys.prefix)

    clear = "--robot", "192.0.2.7", "--yes-the-robot-is-clear", time.strftime("%H:%M")

    def launch(root, *words):  # copies are named after the second, so each start has a folder for its own
        return started(["bash", root / "tools/robot/launch.sh", *words], env=stand_ins.env | dict(LOOPY_COPIES=str(tmp_path / f"copies-{time.monotonic_ns()}")))

    first = launch(roots[0], *clear)
    assert first.stdout.readline().startswith("on the Mac: bash tools/robot/launch.sh --robot"), first.communicate()[1]
    (shared,) = (home / devices.SHARED_LOCKS).iterdir()
    assert shared.name.startswith("robot-") and stat.S_IMODE(shared.stat().st_mode) == 0o600 and stat.S_IMODE(shared.parent.stat().st_mode) == 0o700
    assert lock_state(roots[0] / ".reachy-app.lock") == lock_state(shared) == "held"
    second = launch(roots[1], *clear)
    out, err = second.communicate(timeout=60)
    assert second.returncode == 2 and "holds the robot's lock" in err and "on the Mac" not in out
    dry = launch(roots[1], "--dry-run")
    assert "on the Mac" in dry.communicate(timeout=60)[0] and dry.returncode == 0
    first.communicate(timeout=10)
    third = launch(roots[1], *clear)
    assert "on the Mac" in third.communicate(timeout=60)[0] and third.returncode == 0


def test_launch_sh_on_the_mac_tells_of_an_app_of_another_repository(home, checkouts, started, stand_ins, monkeypatch):
    """The check that stands before every start. A rehearsal does not even look."""
    here, there = checkouts
    shutil.copytree(ROOT / "tools", here / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("research", "coordinator"):
        (here / name).symlink_to(ROOT / name)
    stand_ins.add("uname", "echo Darwin\n")
    (home / ".local/share/loopy").mkdir(parents=True)
    (home / ".local/share/loopy/simulator-venv").symlink_to(sys.prefix)
    monkeypatch.setattr(devices, "shared_locks", lambda: home / devices.SHARED_LOCKS)
    shared = shared_lock_path(day.HARDWARE if day.HARDWARE not in devices.UNNAMED else ROBOT)

    def look(*words):
        out, err = started(["bash", here / "tools/robot/launch.sh", *words, "--skip-parts"], env=stand_ins.env).communicate(timeout=120)
        assert "NOT READY" in out, out + err  # nothing of what Play needs is in that home folder, so nothing starts
        return re.findall(r"^(ok |NO ) the robot's own lock: (\w+)", out, re.M)

    assert look("--check") == [("ok ", "absent")] and not shared.exists()
    with robot_owner(*robot_locks(there, shared.stem.removeprefix("robot-"))):
        assert look("--check") == [("NO ", "held")]
        assert look("--dry-run") == []
    assert look("--check") == [("ok ", "free")]


# What else looks at the locks ---------------------------------------------------------------------


def test_the_copy_that_the_launcher_makes_still_finds_the_keys_of_the_checkout(two, tmp_path, monkeypatch):
    (two[0] / ".gitignore").write_text(".env\n")
    (two[0] / ".env").write_text("OPENAI_API_KEY=from-the-checkout\n")
    copy = day.copy_tree(two[0], tmp_path / "copies")
    assert not (copy / ".env").exists()
    for key in (*day.KEYS, "LOOPY_MEMSTORE_TOKEN", "LOOPY_MEMSTORE_SERVICE_TOKEN", "PERCEPTRON_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(key, "from-the-shell")
    monkeypatch.setattr(day, "ROOT", copy)
    assert day.lend_keys() == ["OPENAI_API_KEY"] and os.environ["OPENAI_API_KEY"] == "from-the-checkout"
    assert robot_locks(copy, ROBOT) == robot_locks(two[0], ROBOT)


def test_what_the_checkout_says_about_billing_counts_in_a_copy_and_a_worktree(two, tmp_path, monkeypatch):
    (two[0] / ".gitignore").write_text(".env\n")
    (two[0] / ".env").write_text("LOOPY_ER_PAID_TIER=1\n")
    worktree = tmp_path / "beside"
    subprocess.run(["git", "-C", str(two[0]), "worktree", "add", "-q", "--detach", str(worktree)], check=True)
    for place in (two[0], day.copy_tree(two[0], tmp_path / "copies"), worktree):
        monkeypatch.setattr(day, "ROOT", place)
        monkeypatch.setenv("LOOPY_ER_PAID_TIER", "")
        monkeypatch.delenv("LOOPY_ER_PAID_TIER")
        day.lend_billing()
        assert os.environ["LOOPY_ER_PAID_TIER"] == "1"
        assert day.choose(live_model="gemini-live-1")["er_paid_tier"] and day.choose(decide="shadow")["er_paid_tier"]
    monkeypatch.delenv("LOOPY_ER_PAID_TIER")
    (worktree / ".env").write_text("LOOPY_ER_PAID_TIER=0\n")
    day.lend_billing()
    assert os.environ["LOOPY_ER_PAID_TIER"] == "0"  # what is nearer
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", "1")
    day.lend_billing()
    assert os.environ["LOOPY_ER_PAID_TIER"] == "1"


def test_the_status_tells_of_the_robot_that_is_there(two, monkeypatch, capsys):
    from io import StringIO

    monkeypatch.setattr(reachy_session_status, "ROOT", two[0])
    monkeypatch.setattr(reachy_session_status.urllib.request, "build_opener", lambda *_: SimpleNamespace(open=lambda *_, **__: StringIO(json.dumps(dict(hardware_id=ROBOT)))))
    monkeypatch.setattr(sys, "argv", ["status", "--host", "192.0.2.7", "--expected-id", "configure-your-reachy"])

    mac = []

    def told():
        assert reachy_session_status.main() == 2  # that is not the robot that was expected
        found = json.loads(capsys.readouterr().out)
        mac[:] = [found["locks_seen"]] if "locks_seen" in found else []
        return found["local_app_lock"], found["robot_lock"]

    assert told() == ("absent", "absent") and not mac
    monkeypatch.setattr(reachy_session_status, "GUEST", True)
    assert told() == ("absent", "absent") and "An app on the Mac does not show here" in mac.pop()
    with robot_owner(*robot_locks(two[1], ROBOT)):
        assert told() == ("absent", "held")
    with old_app(two[0]):
        assert told() == ("held", "free")


def test_nobody_takes_the_checkouts_lock_alone():
    """A tool that takes only the first would run beside another repository's app."""
    listed = subprocess.run(["git", "-C", ROOT, "ls-files", "-z", "*.py", "*.sh"], check=True, capture_output=True, text=True).stdout.split("\0")
    alone = re.compile(r"""robot_owner\(\s*(owner_lock_path\([^()]*\)|the_lock\(\)|\*project_locks\(\))\s*\)|reachy-app\.lock["']\)\.open""")
    sources = {name: (ROOT / name).read_text(errors="replace") for name in listed if name and not name.startswith(("vendor/", "tests/")) and (ROOT / name).is_file()}
    assert not [name for name, text in sources.items() if alone.search(text)]
    assert [name for name, text in sources.items() if "here_only=True" in text] == ["tools/robot/stage.py"]  # everybody else in the Linux machine asks the Mac too

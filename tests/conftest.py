"""What holds for every test in this folder."""
import itertools
import os
from types import SimpleNamespace

import pytest

from loopy.devices import devices

_numbers = itertools.count()


@pytest.fixture(scope="session")
def _locks(tmp_path_factory):
    return tmp_path_factory.mktemp("robot-locks")


@pytest.fixture(autouse=True)
def the_robots_locks(_locks):
    """Somebody may be playing with Loopy while the tests run on the same computer. No test takes her own lock or has to wait for it, and in the
    Linux machine beside a Mac none asks that Mac.

    This holds for what a test does in this process. A test that starts another one does the same to the copy of the source that it starts.
    """
    folder = _locks / str(next(_numbers))
    with pytest.MonkeyPatch.context() as patch:  # apart from the test's own, which it may undo
        patch.setattr(devices, "shared_locks", lambda: folder)
        patch.setattr(devices, "GUEST", False)
        yield folder


@pytest.fixture
def the_mac(monkeypatch, tmp_path, the_robots_locks):
    """This is the Linux machine now, and what stands in for the Mac around it is a shell. It sees the same files at another place, since no lock
    is seen from the other side, and its account has another home folder. ``path`` finds a lock of here there, and ``asked`` tells how often it was called."""
    words, disk, home, calls = tmp_path / "words", tmp_path / "the Mac's disk", tmp_path / "the Mac's home", tmp_path / "calls"
    words.mkdir()
    home.mkdir()
    calls.touch()
    (words / "mac").write_text(f"""#!/bin/sh
echo asked >> "{calls}"
here="$PWD"
mkdir -p "{disk}$here" && cd "{disk}$here" || exit 1
[ ! -e "$here/.reachy-app.lock" ] || touch .reachy-app.lock
PERL5LIB="{words}" PERL5OPT=-MAccount exec "$@"
""")
    (words / "mac").chmod(0o700)
    (words / "Account.pm").write_text(f'package Account; BEGIN {{ *CORE::GLOBAL::getpwuid = sub {{ (0) x 7, "{home}" }} }} 1;')
    monkeypatch.setenv("PATH", f"{words}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(devices, "GUEST", True)

    def path(lock):
        return home / devices.SHARED_LOCKS / lock.name if lock.parent == the_robots_locks else disk / str(lock).lstrip("/")
    return SimpleNamespace(path=path, asked=lambda: len(calls.read_text().splitlines()), words=words)

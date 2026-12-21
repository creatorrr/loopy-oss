"""Recorder endpoint wiring, using fake app/poller processes and no hardware."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def launcher(tmp_path):
    repo = tmp_path / "fake checkout"
    script = repo / "research/feasibility/record_session.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "research/feasibility/record_session.sh", script)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = bin_dir / "git"
    git.write_text(f"#!{sys.executable}\n" + """
import os
import sys
if '--git-common-dir' in sys.argv:
    print(os.environ['FAKE_GIT_COMMON'])
elif 'HEAD' in sys.argv:
    print('a' * 40)
""")
    git.chmod(0o700)
    python = bin_dir / "fake-python"
    python.write_text(f"#!{sys.executable}\n" + """
import json
import os
from pathlib import Path
import sys
import time
out = Path(os.environ['CAPTURE_CALLS'])
args = sys.argv[1:]
if args[0].endswith('session_pollers.py'):
    (out / 'poller.json').write_text(json.dumps(args))
elif 'app-trace' in args:
    deadline = time.monotonic() + 3
    while not (out / 'poller.json').exists() and time.monotonic() < deadline:
        time.sleep(.01)
    (out / 'app.json').write_text(json.dumps(args[args.index('--') + 1:]))
else:
    raise AssertionError('Unexpected recorder subprocess')
""")
    python.chmod(0o700)
    env = {**os.environ, 'PY': str(python), 'CAPTURE_CALLS': str(tmp_path),
           'PATH': str(bin_dir) + os.pathsep + os.environ['PATH'],
           'FAKE_GIT_COMMON': str(repo / '.git'),
           'LOOPY_SESSION_ROOT': str(tmp_path / 'sessions'),
           'LOOPY_HOST': 'environment.example',
           'XDG_RUNTIME_DIR': str(tmp_path / 'different-runtime')}

    def run(app_args):
        result = subprocess.run(['bash', str(script), 'endpoint-test', '--no-laptop-mic', '--',
                                 *app_args], env=env, text=True, capture_output=True, timeout=10)
        return result, tmp_path

    return run


@pytest.mark.parametrize(('app_args', 'expected_host', 'expected_socket'), [
    (['--host', '192.0.2.10', '--socket', '/tmp/private path/control.sock'],
     '192.0.2.10', '/tmp/private path/control.sock'),
    (['--host=192.0.2.11', '--socket=/tmp/other/control.sock'],
     '192.0.2.11', '/tmp/other/control.sock'),
    (['--host=192.0.2.11', '--host', '192.0.2.12', '--socket=/tmp/first.sock',
      '--socket', '/tmp/final.sock'], '192.0.2.12', '/tmp/final.sock'),
    ([], 'reachy-mini.local', None),
    (['--mode=simulator', '--socket=/tmp/sim.sock'], '127.0.0.1', '/tmp/sim.sock'),
    (['--mode=local', '--socket=/tmp/local.sock'], '127.0.0.1', '/tmp/local.sock'),
])
def test_poller_uses_app_endpoints_without_changing_arguments(
    launcher, app_args, expected_host, expected_socket,
):
    # Other flags and whitespace must pass through unchanged to the actual app.
    original = ['--run', *app_args, '--coordination-database', '/tmp/data with spaces.sqlite']
    result, root = launcher(original)
    assert result.returncode == 0, result.stderr
    poller = json.loads((root / 'poller.json').read_text())
    assert poller[poller.index('--host') + 1] == expected_host
    if expected_socket is None:
        assert '--socket' not in poller  # Both processes inherit the same XDG fallback.
    else:
        assert poller[poller.index('--socket') + 1] == expected_socket
    assert json.loads((root / 'app.json').read_text()) == original
    session = next((root / 'sessions').iterdir())
    assert json.loads((session / 'session.json').read_text())['host'] == expected_host
    assert json.loads((session / 'exit.json').read_text())['app_exit'] == 0


@pytest.mark.parametrize('flag', ['--host', '--socket', '--mode'])
def test_missing_endpoint_value_stops_before_starting_helpers(launcher, flag):
    result, root = launcher(['--run', flag])
    assert result.returncode == 2
    assert f'missing value for {flag}' in result.stderr
    assert not (root / 'poller.json').exists()
    assert not (root / 'app.json').exists()
    assert not (root / 'sessions').exists()

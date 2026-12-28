"""Installed-layout and Node-to-Python boundaries; no device or provider I/O."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import pytest

from loopy.operator.sidechannel import Sidechannel
from loopy.paths import CHECKOUT_ROOT


def test_direct_module_preview_from_another_directory(tmp_path):
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, '-m', 'loopy'], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=True, timeout=15)
    preview = json.loads(result.stdout)
    assert preview['mode'] == 'preview'
    assert preview['robot_connected'] is False
    assert preview['cloud_open'] is False


def test_a_child_process_has_one_gstreamer_registry_and_one_scanner():
    """The wheels put their paths before the inherited ones at every start. "a:a" is no file, and in a child GStreamer crashed for want of it."""
    from loopy import one_gstreamer

    env = {'GST_REGISTRY_1_0': '/v/registry.bin:/v/registry.bin', 'GST_PLUGIN_SCANNER_1_0': '/v/scanner:/v/scanner:/v/scanner',
           'GST_PLUGIN_PATH_1_0': '/v/b:/v/a:/v/b:/v/a:/own', 'GST_DEBUG': '3', 'PATH': '/bin:/bin'}
    one_gstreamer(env)
    assert env == {'GST_REGISTRY_1_0': '/v/registry.bin', 'GST_PLUGIN_SCANNER_1_0': '/v/scanner', 'GST_PLUGIN_PATH_1_0': '/v/b:/v/a:/own',
                   'GST_DEBUG': '3', 'PATH': '/bin:/bin'}
    said = subprocess.run([sys.executable, '-c', 'import loopy, os; print(os.environ["GST_REGISTRY_1_0"])'], capture_output=True, text=True, check=True,
                          env=os.environ | {'GST_REGISTRY_1_0': '/v/r:/v/r', 'PYTHONPATH': str(CHECKOUT_ROOT / 'src')})
    assert said.stdout == '/v/r\n'


def test_the_download_brings_the_face_detector_that_play_may_not_fetch_itself(monkeypatch):
    """scripts/loopy keeps the Hub offline for Play."""
    import huggingface_hub

    from loopy.perception.puppy_tilt import SDKFaceDetector

    asked = []
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', lambda **where: asked.append(where) or '/cache/face.onnx')
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda **where: None)
    try:
        assert SDKFaceDetector.model_file() is None and not asked
    except ModuleNotFoundError as exc:
        pytest.skip(f'the SDK needs {exc.name} for it')
    assert SDKFaceDetector.model_file(download=True) == '/cache/face.onnx' and asked[0]['filename'].endswith('.onnx')


@pytest.mark.asyncio
async def test_pi_fallback_and_basic_control_use_packaged_cli(tmp_path):
    """Exercise real compiled Pi subprocess calls against one fake control socket."""
    module = CHECKOUT_ROOT / 'coordinator/dist/operator/pi-session.js'
    if not module.is_file():
        pytest.skip('Build the optional Node coordinator first')
    runtime = tmp_path / 'runtime'
    runtime.mkdir(mode=0o700)
    commands = []

    async def handle(payload):
        commands.append(payload['command'])
        if payload['command'] == 'status':
            return {'state': 'asleep', 'scope': {'epoch': 1}}
        assert payload['command'] == 'sleep'
        return {'accepted': True}

    channel = Sidechannel(runtime / 'control.sock', handle)
    await channel.start()
    env = os.environ | {
        'LOOPY_CONFIG_HOME': str(tmp_path / 'config'),
        'LOOPY_RUNTIME_DIR': str(runtime),
        'LOOPY_SESSION_ROOT': str(tmp_path / 'sessions'),
    }
    env.pop('PYTHONPATH', None)
    source = f'''
        import {{ SessionPanel }} from {json.dumps(module.as_uri())};
        const panel = new SessionPanel({json.dumps(str(runtime / 'absent-manager.sock'))});
        await panel.refresh();
        await panel.basic('sleep');
        console.log(JSON.stringify({{state: panel.snapshot.runtime?.state,
                                    fresh: panel.runtimeFresh(), notice: panel.notice}}));
    '''
    try:
        process = await asyncio.create_subprocess_exec(
            'node', '--input-type=module', '-e', source, cwd=tmp_path, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), 20)
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise
        assert process.returncode == 0, stderr.decode()
        reply = json.loads(stdout)
        assert reply['state'] == 'asleep'
        assert reply['fresh'] is True
        assert reply['notice'].startswith('Sleep requested')
        assert commands.count('sleep') == 1
    finally:
        await channel.close()


def test_wake_skill_imports_checkout_tool_from_another_directory(tmp_path, monkeypatch):
    import runpy

    from tools.diagnostics import loopy_wake_assets

    forwarded = []
    monkeypatch.setattr(loopy_wake_assets, 'main', lambda args: forwarded.extend(args) or 0)
    monkeypatch.chdir(tmp_path)
    skill = runpy.run_path(str(CHECKOUT_ROOT / '.agents/skills/livekit-wakeword/scripts/streaming_detector.py'))
    assert skill['main'](['--model', 'model.onnx', '--manifest', 'manifest.json', '--wav', 'input.wav']) == 0
    assert forwarded == ['parity', '--model', 'model.onnx', '--manifest', 'manifest.json', '--wav', 'input.wav']


def test_research_import_setup_is_idempotent(monkeypatch):
    from research.feasibility.loopy_feasibility.paths import repo_imports

    roots = (str(CHECKOUT_ROOT), str(CHECKOUT_ROOT / 'src'))
    monkeypatch.setattr(sys, 'path', [p for p in sys.path if p not in roots])
    repo_imports()
    repo_imports()
    assert all(sys.path.count(root) == 1 for root in roots)

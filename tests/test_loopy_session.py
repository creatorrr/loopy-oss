"""Session management tests use temporary state and fake devices/processes."""
import asyncio
import json
import os
import sqlite3
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

import loopy.runtime.config as config
import loopy.runtime.session as session
from loopy.runtime.hardware import HardwareController


def test_session_selects_its_own_recording_when_the_side_camera_starts(tmp_path):
    expected = tmp_path / 'earlier-managed'
    candidates = [tmp_path / 'later-posture-side', tmp_path / 'other-managed',
                  tmp_path / 'incomplete-managed', expected]
    for folder, pid in zip(candidates, [os.getpid(), -1, '', os.getpid()], strict=True):
        folder.mkdir()
        (folder / 'app.pid').write_text(str(pid))
    assert session.managed_recording(candidates, os.getpgrp()) == str(expected)
    assert session.managed_recording(candidates, -1) is None


def test_feedback_reader_is_local_read_only_and_shows_newest_first(tmp_path, monkeypatch):
    from loopy.operator.cli import feedback_notes

    path = tmp_path / 'play state.sqlite'
    monkeypatch.setenv('LOOPY_PLAY_DATABASE', str(path))
    assert feedback_notes(5) == [] and not path.exists()
    for limit in (0, 101):
        with pytest.raises(ValueError):
            feedback_notes(limit)
    db = sqlite3.connect(path)
    try:
        db.execute('CREATE TABLE objects(kind TEXT, data TEXT)')
        for i, source in enumerate(('conversation', 'loopy')):
            note = dict(id=str(i), source=source, note=f'Missed tilt {i}', at=1000 * i, evidenceIds=['private'])
            db.execute('INSERT INTO objects VALUES (?,?)', ('feedback', json.dumps(note)))
        db.execute('INSERT INTO objects VALUES (?,?)', ('memory', '{}'))
        db.commit()
    finally:
        db.close()
    assert feedback_notes(1) == [dict(id='1', source='loopy', note='Missed tilt 1', at='1970-01-01T00:00:01+00:00')]
    assert [n['id'] for n in feedback_notes(10)] == ['1', '0']


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setenv('LOOPY_CONFIG_HOME', str(tmp_path / 'config'))
    monkeypatch.setenv('LOOPY_RUNTIME_DIR', str(tmp_path / 'runtime'))
    monkeypatch.setenv('LOOPY_SESSION_ROOT', str(tmp_path / 'sessions'))
    return session.Paths()


@pytest.mark.parametrize('managed', [False, True])
async def test_doctor_only_expects_live_sockets_during_a_session(paths, monkeypatch, managed):
    from loopy.operator import cli

    async def manager(*args):
        return session.envelope({'manager': {'managed': managed}, 'runtime': None})

    monkeypatch.setattr(cli, 'manager_request', manager)
    monkeypatch.setattr(cli, 'readiness', lambda _: {})
    report = (await cli.doctor(paths, no_robot=True))['result']
    sockets = [c for c in report['checks'] if c['name'].endswith('_socket')]
    assert len(sockets) == 2
    assert all(c['ok'] is False for c in sockets) if managed else all(c.get('state') == 'idle' for c in sockets)


class Daemon:
    """What answers at the configured address."""
    says: object = {}

    def __init__(self, host):
        self.host = host

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def get(self, path):
        if isinstance(self.says, Exception):
            raise self.says
        return self.says


@pytest.mark.parametrize('says, revision, told', [
    (urllib.error.URLError('nodename nor servname provided'), 0, ['does not answer at desk.example', 'switched on', 'set LOOPY_HOST=ADDRESS in .env']),
    (TimeoutError('timed out'), 3, ['does not answer', "loopy apply --revision 3 --set 'host=\"ADDRESS\"'"]),
    (urllib.error.HTTPError('u', 404, 'Not Found', None, None), 0, ['not a Reachy']),
    (json.JSONDecodeError('x', 'x', 0), 0, ['not a Reachy']),
    ({'hardware_id': '00ff'}, 0, ['has the hardware ID 00ff', 'set LOOPY_HARDWARE_ID=00ff in .env']),
    ({'hardware_id': '00ff'}, 2, ["--set 'hardware_id=\"00ff\"'"]),
    ({'hardware_id': 'mine', 'state': 'stopped'}, 0, ['Robot daemon unavailable'])])
async def test_what_is_wrong_with_the_robot_is_said_in_plain_words(paths, monkeypatch, says, revision, told):
    """And a robot with another ID is refused as before."""
    from loopy.devices import health
    from loopy.operator import cli

    monkeypatch.setattr(health, 'RobotHealth', Daemon)
    monkeypatch.setattr(Daemon, 'says', says)
    settings = config.defaults() | dict(host='desk.example', hardware_id='mine')
    with pytest.raises(RuntimeError) as found:
        session.find_robot(dict(revision=revision, settings=settings))
    assert all(words in str(found.value) for words in told)
    monkeypatch.setattr(cli, 'load_config', lambda _: dict(revision=revision, settings=settings, control_socket=str(paths.runtime / 'c'), coordination_socket=str(paths.runtime / 'd')))
    monkeypatch.setattr(cli, 'readiness', lambda _: {})
    report = (await cli.doctor(paths))['result']
    text = cli.doctor_message(report)
    assert not report['ready'] and f'NO  robot identity: {found.value}' in text and text.endswith('to mend, marked NO.')
    assert cli.doctor_message(dict(ready=True, checks=[dict(name='a_b', ok=True, hint='x'), dict(name='c', ok=None, hint='later')])) == 'ok  a b\n--  c: later\nReady.'


def test_nobody_is_asked_before_a_robot_is_named():
    with pytest.raises(RuntimeError, match='set LOOPY_HOST=ADDRESS in .env'):
        session.find_robot(dict(revision=0, settings=config.defaults()))


async def test_the_robot_in_env_counts_until_somebody_applies_settings(paths, tmp_path, monkeypatch):
    """Whoever starts Play first and corrects .env afterwards was left with the example for good."""
    monkeypatch.setattr(session, 'sys', SimpleNamespace(platform='darwin', executable=sys.executable))
    monkeypatch.setenv('LOOPY_HOST', 'reachy-mini.local')
    monkeypatch.setenv('LOOPY_HARDWARE_ID', '')
    asked, manager = [], session.SessionManager(paths)

    def find_robot(settings):
        asked.append(tuple(settings['settings'][k] for k in ('host', 'hardware_id')))
        raise RuntimeError('not today')

    monkeypatch.setattr(session, 'find_robot', find_robot)
    try:
        for host, ident in (('', ''), ('192.0.2.7', '00ff')):
            monkeypatch.setenv('LOOPY_HOST', host or 'reachy-mini.local')
            monkeypatch.setenv('LOOPY_HARDWARE_ID', ident)
            with pytest.raises(RuntimeError, match='not today'):
                await manager.play()
        assert asked == [('reachy-mini.local', config.NO_ROBOT), ('192.0.2.7', '00ff')]
        assert json.loads(paths.config.read_text())['settings']['host'] == '192.0.2.7'
        monkeypatch.setenv('LOOPY_HOST', '192.0.2.8')
        Path(manager.config['control_socket']).parent.mkdir(exist_ok=True)
        Path(manager.config['control_socket']).touch()  # an app runs, with the robot that it has
        assert session.load_config(paths)['settings']['host'] == '192.0.2.7'
        Path(manager.config['control_socket']).unlink()
        assert session.load_config(paths)['settings']['host'] == '192.0.2.8'
        session.atomic_json(paths.config, manager.config | {'revision': 1})
        assert session.load_config(paths)['settings']['host'] == '192.0.2.7'  # from then on the saved profile has the word
    finally:
        manager.db.close()


@pytest.mark.parametrize('version, good', [(None, False), ('1.9.1', True), ('1.10.0', False), ('2.0', False)])
def test_play_is_not_started_without_the_bodys_own_packages(tmp_path, monkeypatch, version, good):
    """scikit-learn 1.10 cannot open the wave reader of the checkpoint, and then the app does not come up."""
    python = tmp_path / 'env/bin/python'
    python.parent.mkdir(parents=True)
    monkeypatch.setenv('LOOPY_BODY_PYTHON', str(python))
    if version:
        (tmp_path / f'env/lib/python3.12/site-packages/scikit_learn-{version}.dist-info').mkdir(parents=True)
    assert not config.body_installed()  # there is no Python yet
    python.touch()
    assert config.body_installed() is good
    for name in ('head.pt', 'adapter/adapter_config.json'):
        (tmp_path / 'checkpoint' / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / 'checkpoint' / name).touch()
    monkeypatch.setenv('OPENAI_API_KEY', 'x')
    blocked = config.readiness(config.play_defaults() | dict(body_checkpoint=str(tmp_path / 'checkpoint'), coordination='off'))
    assert ('session' not in blocked) is good and (good or 'setup-body-policy' in blocked['session']['remedy'])


def test_a_web_address_in_place_of_the_host_is_explained():
    with pytest.raises(ValueError, match='without http://'):
        config.validate(config.defaults() | {'host': 'http://192.0.2.7'})


async def test_mac_partner_waits_for_a_planned_memory_refresh_only(monkeypatch):
    from loopy.operator import partner

    reconnect = {'state': 'fault', 'fault': 'peer_revoked', 'provider_reconnecting': True}
    states = iter([reconnect, {'state': 'engaged'}, reconnect | {'motion_fault': 'lost'},
                   {'state': 'fault', 'fault': 'failed'}])
    async def snapshot(_):
        return next(states)
    monkeypatch.setattr(partner, 'runtime_status', snapshot)
    manager = SimpleNamespace(config={})
    assert (await partner.checked_status(manager))['state'] == 'engaged'
    with pytest.raises(RuntimeError, match='host'):
        await partner.checked_status(manager)
    with pytest.raises(RuntimeError, match='provider'):
        await partner.checked_status(manager)


@pytest.mark.parametrize("new_task", [True, False])
async def test_mac_partner_leaves_room_for_the_real_web_answer_after_a_progress_update(
        tmp_path, monkeypatch, new_task):
    import numpy as np

    from loopy.operator import partner

    now, chunks = [0.], []

    async def snapshot(_):
        tasks = [dict(id='research-old', answer='pending', status='waiting')]
        if new_task and now[0] > 2:
            tasks.append(dict(id='research-new', answer='pending' if now[0] < 10 else 'offered',
                              status='waiting' if now[0] < 10 else 'active'))
        return {'state': 'engaged', 'situation': {'activities': tasks}}

    async def advance(seconds):
        now[0] += seconds
        chunks.append(np.zeros(10))

    monkeypatch.setattr(partner, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(partner, 'asyncio', SimpleNamespace(sleep=advance, to_thread=asyncio.to_thread))
    monkeypatch.setattr(partner, 'runtime_status', snapshot)
    monkeypatch.setattr(partner, 'synthesize', lambda *a, **kw: b'')
    monkeypatch.setattr(partner, 'recent_rows', lambda *_: [
        {'t': t, 'peak': .8} for t in (3., 18.) if t < now[0]])
    monkeypatch.setattr(partner, 'evidence', lambda *_: {'audio': {}, 'prompt_end_t': 1.15})
    manager = SimpleNamespace(config={}, get_state=lambda _: tmp_path)
    audio = SimpleNamespace(chunks=chunks, play=lambda _: None)
    await partner.turn(audio, None, 'Can you look that up?', manager)
    if new_task:
        assert 20 < now[0] < 22
    else:
        assert 5 < now[0] < 7


async def test_mac_partner_does_not_count_a_notebook_revision_as_spoken_initiative(tmp_path, monkeypatch):
    from loopy.operator import partner

    now = [0.]
    async def snapshot(_):
        return {'state': 'engaged', 'situation': {'source_revisions': {'notebook': int(now[0] > 60)}}}
    async def advance(seconds):
        now[0] += seconds
    monkeypatch.setattr(partner, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(partner, 'asyncio', SimpleNamespace(sleep=advance))
    monkeypatch.setattr(partner, 'runtime_status', snapshot)
    manager = SimpleNamespace(config={}, get_state=lambda _: tmp_path)
    result = await partner.listen_for_initiative(SimpleNamespace(chunks=[]), manager)
    assert result['notebook_revisions'] == [0, 1]
    assert result['seconds'] == 100 and result['heard'] == ''
    assert 'mic_reply_samples' not in result


def test_catalog_covers_all_launch_flags_and_marks_effect():
    keys = {row['key'] for row in config.catalog()}
    assert set(vars(config.parser().parse_args([]))) - config.SPECIAL <= keys
    assert all(row['effect'] == 'restart' for row in config.catalog())
    assert all(row['effect'] == 'live' for row in config.LIVE_CONTROLS)
    assert config.validate(config.defaults())['motion'] is True


@pytest.mark.parametrize('fps', [None, 1, 4])
def test_managed_body_camera_rate_round_trips_the_launch_command(fps, tmp_path):
    settings = config.validate(dict(mode='simulator', body_controller='gemma', body_camera_fps=fps))
    choices = next(r['choices'] for r in config.catalog() if r['key'] == 'body_camera_fps')
    assert choices == [None, 1, 4]
    flags = config.app_arguments(settings, tmp_path/'control', tmp_path/'coordination', tmp_path)
    assert config.imported_settings(flags)['body_camera_fps'] == fps
    with pytest.raises(ValueError, match='body_camera_fps'):
        config.validate(settings | {'body_camera_fps': 1.0})


def test_bundled_expired_worker_card_upgrades_without_replacing_custom_cards():
    old = str(config.ROOT/'coordinator/config/research-pricing-gpt-6.1-sol-2026-10-18.json')
    assert config.validate({'coordination_research_pricing': old})['coordination_research_pricing'] == config.defaults()['coordination_research_pricing']
    custom = '/tmp/operator-owned-rate-card.json'
    assert config.validate({'coordination_research_pricing': custom})['coordination_research_pricing'] == custom


@pytest.mark.asyncio
async def test_dependency_shutdown_waits_before_forgetting_owner(paths, monkeypatch):
    manager = session.SessionManager(paths)
    identity = {'pid': 123}
    manager.set_state('dependencies', [{'owned': True, 'process': identity}])
    signals, polls = [], []
    def matches(value):
        assert value == identity
        if signals:
            polls.append(True)
            assert manager.get_state('dependencies')
        return len(polls) < 3
    monkeypatch.setattr(session, 'matches_process', matches)
    monkeypatch.setattr(session.os, 'killpg', lambda pid, sig: signals.append((pid, sig)))
    await manager.stop_dependencies()
    assert signals == [(123, session.signal.SIGTERM)]
    assert len(polls) == 3
    assert manager.get_state('dependencies') == []
    manager.db.close()


@pytest.mark.asyncio
async def test_dependency_shutdown_retains_owner_on_timeout(paths, monkeypatch):
    manager = session.SessionManager(paths)
    owner = [{'owned': True, 'process': {'pid': 123}}]
    manager.set_state('dependencies', owner)
    monkeypatch.setattr(session, 'matches_process', lambda identity: True)
    monkeypatch.setattr(session.os, 'killpg', lambda pid, sig: None)
    times = iter([0., 31.])
    monkeypatch.setattr(session, 'time', SimpleNamespace(monotonic=lambda: next(times)))
    with pytest.raises(RuntimeError, match='shutdown is not confirmed'):
        await manager.stop_dependencies()
    assert manager.get_state('dependencies') == owner
    manager.db.close()


@pytest.mark.asyncio
async def test_dependency_shutdown_never_signals_a_reused_pid(paths, monkeypatch):
    manager = session.SessionManager(paths)
    manager.set_state('dependencies', [{'owned': True, 'process': {'pid': 123}}])
    monkeypatch.setattr(session, 'matches_process', lambda identity: False)
    def unexpected_signal(*args):
        pytest.fail('A stale owner must never be signaled')
    monkeypatch.setattr(session.os, 'killpg', unexpected_signal)
    await manager.stop_dependencies()
    assert manager.get_state('dependencies') == []
    manager.db.close()


def test_config_preserves_blocked_wake_intent_and_rejects_invalid_types():
    desired = config.validate(config.defaults() | {'wake': 'trial'})
    assert desired['wake'] == 'trial'
    with pytest.raises(ValueError, match='boolean'):
        config.validate({'motion': 'false'})
    with pytest.raises(ValueError):
        config.validate({'arbitrary_shell': 'hello'})
    with pytest.raises(ValueError, match='not available'):
        config.validate({'recorded_moves': True})


def test_effective_configuration_keeps_unblocked_memory():
    desired = config.defaults() | {'wake': 'trial', 'autonomy': True}
    actual = config.effective(desired, {'wake': {}, 'cognition': {}})
    assert actual['wake'] == 'off'
    assert actual['cognition'] is False
    assert actual['autonomy'] is False
    assert actual['memory'] is True
    assert desired['autonomy'] is True


def test_asleep_does_not_mean_disabled_and_stale_does_not_mean_active():
    desired = config.defaults()
    observed = {'state': 'asleep', 'coordination': {'healthy': True}}
    rows = {r['key']: r for r in config.feature_rows(desired, desired, observed)}
    assert rows['motion']['state'] == 'Ready'
    assert rows['autonomy']['state'] == 'Off'
    stale = config.feature_rows(desired, desired, None)
    assert next(r for r in stale if r['key'] == 'motion')['state'] == 'Unknown'


@pytest.mark.parametrize('more', [{}, {'body_motion': 'stream'}, {'body_motion': 'stream', 'live_model': 'gemini-3.8-flash-live-preview'}, {'body_motion': 'stream', 'held': 'off', 'web': 'off'},
                                  {'held': 'off', 'keeps_looking': 'off', 'web': 'off'}], ids=['plans', 'stream', 'another voice', 'stream, two off', 'plans, all off'])
def test_what_is_on_auto_is_listed_as_the_app_has_it(more):
    from loopy.runtime.arguments import validate_args
    settings = config.play_defaults() | more
    validate_args(args := config.namespace(settings))
    rows = {r['key']: r for r in config.feature_rows(settings, settings, {'state': 'engaged'})}
    switches = [r['key'] for r in config.catalog() if r['choices'] and {'auto', 'off'} <= set(r['choices']) and r['key'] != 'quick_ears']
    assert {'held', 'keeps_looking', 'web', 'decide'} <= set(switches)
    assert {key: rows[key]['state'] for key in switches} == {key: 'Off' if getattr(args, key) == 'off' else 'Active' for key in switches}
    assert all(rows[key]['applied'] == settings[key] for key in switches)  # what was chosen stays to be read
    assert rows['quick_ears']['state'] == ('Active' if settings['body_motion'] == 'stream' else 'Off')  # the app looks at the body when it opens them


@pytest.mark.asyncio
@pytest.mark.parametrize('broken', [None, '{', '{"id": "marin", "prompt": "x"}'])
async def test_a_saved_voice_that_is_gone_stops_play_with_its_reason_and_no_other_command(paths, tmp_path, monkeypatch, broken):
    """Or nobody could put her away or choose another voice."""
    from loopy.providers import live_voice
    monkeypatch.setattr(live_voice, 'folder', lambda: tmp_path)
    monkeypatch.setattr(config, 'credentials', lambda: dict.fromkeys(('OPENAI_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY', 'CELERIS_API_KEY', 'PERCEPTRON_API_KEY', 'OPENROUTER_API_KEY'), True))
    file = tmp_path / 'foghorn.json'
    file.write_text('{"id": "voice_abc123", "prompt": "A foghorn with good manners."}')
    chosen = config.validate(config.defaults() | dict(mode='simulator', live_model='gpt-live-1.2', voice='foghorn', speech_eagerness=None, wake='off'))
    (tmp_path / 'coordinator/dist').mkdir(parents=True)
    (tmp_path / 'coordinator/dist/main.js').touch()
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    assert 'session' not in config.readiness(chosen)
    session.SessionManager(paths).db.close()
    session.atomic_json(paths.config, session.load_config(paths) | dict(revision=1, settings=chosen))
    file.unlink() if broken is None else file.write_text(broken)
    manager = session.SessionManager(paths)
    monkeypatch.setattr(session.subprocess, 'Popen', lambda *_, **__: pytest.fail('nothing may start'))

    async def asks(**payload):
        reply = await manager.handle(dict(payload, id=(ident := str(len(answers)))))
        answers.append(reply)
        if manager.operation:
            await manager.operation
        return reply if not reply['ok'] else manager.receipt(ident)[1]
    answers = []
    try:
        played = await asks(command='play')
        assert played['status'] == 'failed' and 'foghorn.json' in played['hint'] and '--set voice=marin' in played['hint']
        assert (await asks(command='end'))['status'] == 'completed'
        for voice in ('foghorn', 'nobody'):  # whoever chooses one still has to choose one that is there
            refused = await asks(command='apply', expected_revision=1, settings=session.load_config(paths)['settings'] | dict(voice=voice))
            assert refused['error'] == 'invalid_configuration' and voice in refused['hint']
        monkeypatch.setattr(manager, 'start_backend', lambda: asyncio.sleep(0, dict(state='asleep')))
        assert (await asks(command='apply', expected_revision=1, settings=session.load_config(paths)['settings'] | dict(voice='marin')))['status'] == 'completed'
        assert session.load_config(paths)['settings']['voice'] == 'marin' and 'session' not in config.readiness(manager.config['settings'])
    finally:
        manager.db.close()


def test_private_config_roundtrip(paths):
    mgr = session.SessionManager(paths)
    assert paths.config.stat().st_mode & 0o777 == 0o600
    assert session.load_config(paths)['revision'] == 0
    mgr.db.close()


@pytest.mark.asyncio
async def test_cloud_only_reads_do_not_start_local_model(paths, monkeypatch):
    manager = session.SessionManager(paths)
    def unexpected(*args, **kwargs):
        pytest.fail('Cloud reads must not start or probe a local model')
    monkeypatch.setattr('urllib.request.urlopen', unexpected)
    await manager.start_dependencies(config.defaults() | {'behavior': 'shadow',
        'behavior_provider': 'openai', 'identity_provider': 'celeris', 'identity_gallery': '/external/gallery.json'})
    assert manager.get_state('dependencies', []) == []
    manager.db.close()


@pytest.mark.asyncio
async def test_celeris_reads_do_not_start_local_model(paths, monkeypatch):
    manager = session.SessionManager(paths)
    def unexpected(*args, **kwargs):
        pytest.fail('Celeris reads must not start or probe a local model')
    monkeypatch.setattr('urllib.request.urlopen', unexpected)
    monkeypatch.setattr(session.subprocess, 'Popen', unexpected)
    await manager.start_dependencies(config.defaults() | {'behavior': 'shadow',
        'behavior_provider': 'celeris', 'identity_provider': 'celeris',
        'identity_gallery': '/external/gallery.json'})
    assert manager.get_state('dependencies', []) == []
    manager.db.close()


@pytest.mark.asyncio
async def test_face_only_local_dependency_blocks_only_face_matching(paths, monkeypatch):
    import io
    manager = session.SessionManager(paths)
    monkeypatch.setattr('urllib.request.urlopen', lambda *args, **kwargs:
                        io.StringIO(json.dumps({'status': 'ok', 'backend': '/wrong-model.gguf'})))
    await manager.start_dependencies(config.defaults() | {'behavior': 'off',
        'identity_provider': 'local', 'identity_gallery': '/external/gallery.json'})
    assert manager.blocked['identity_gallery']['reason'] == 'model_mismatch'
    assert 'behavior' not in manager.blocked
    manager.db.close()


@pytest.mark.asyncio
async def test_resume_disabled_autonomy_explains_enable_and_apply_without_rpc(paths, monkeypatch):
    manager = session.SessionManager(paths)
    async def unexpected_rpc(*args, **kwargs):
        pytest.fail('Disabled autonomy must not send a coordinator mutation')
    monkeypatch.setattr(session, 'coordinator_request', unexpected_rpc)
    result = await manager.handle({'id': 'resume-disabled', 'command': 'autonomy_resume'})
    assert result['ok']
    await manager.operation
    receipt = manager.receipt('resume-disabled')[1]
    assert receipt['status'] == 'failed'
    assert 'Enable Autonomous work in Features, then Apply' in receipt['hint']
    manager.db.close()


def test_runtime_directory_stays_stable_while_backend_socket_is_absent(paths, monkeypatch):
    manager = session.SessionManager(paths)
    manager.db.close()
    monkeypatch.delenv('LOOPY_RUNTIME_DIR')
    monkeypatch.setenv('XDG_RUNTIME_DIR', '/tmp/different-xdg-directory')
    assert not (paths.runtime / 'control.sock').exists()
    assert session.Paths().runtime == paths.runtime


@pytest.mark.asyncio
async def test_apply_revision_and_durable_deduplication(paths, monkeypatch):
    mgr = session.SessionManager(paths)
    calls = []
    async def stop_backend(**kwargs):
        calls.append('stop')
    async def start_backend():
        calls.append('start')
        return {'state': 'asleep'}
    monkeypatch.setattr(mgr, 'stop_backend', stop_backend)
    monkeypatch.setattr(mgr, 'start_backend', start_backend)
    desired = config.defaults() | {'sounds': True}
    req = {'id': 'apply-once', 'command': 'apply', 'expected_revision': 0, 'settings': desired}
    accepted = await mgr.handle(req)
    assert accepted['ok']
    await mgr.operation
    assert calls == ['stop', 'start']
    replay = await mgr.handle(req)
    assert replay['result']['status'] == 'completed'
    assert calls == ['stop', 'start']
    conflict = await mgr.handle(req | {'settings': config.defaults()})
    assert conflict['error'] == 'request_id_conflict'
    stale = await mgr.handle(req | {'id': 'another'})
    assert stale['error'] == 'revision_conflict'
    mgr.db.close()
    recovered = session.SessionManager(paths)
    assert recovered.receipt('apply-once')[1]['status'] == 'completed'
    assert recovered.config['settings']['sounds'] is True
    recovered.db.close()


@pytest.mark.asyncio
async def test_external_owner_requires_explicit_adoption(paths, monkeypatch):
    mgr = session.SessionManager(paths)
    async def status(_):
        return {'state': 'asleep', 'resources_closed': True, 'body': {'state': 'asleep'}}
    monkeypatch.setattr(session, 'runtime_status', status)
    with pytest.raises(RuntimeError, match='externally'):
        await mgr.stop_backend()
    assert (await mgr.start_backend())['attached']
    mgr.db.close()


def test_process_identity_rejects_pid_reuse(monkeypatch):
    old = {'pid': 55, 'start': '1', 'cmdline': 'aaa', 'boot': 'old'}
    monkeypatch.setattr(session, 'process_identity', lambda pid: old | {'start': '2'})
    assert not session.matches_process(old)


def test_pricing_expiry_is_a_specific_block(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'credentials', lambda: {'OPENAI_API_KEY': True, 'GEMINI_API_KEY': True, 'GOOGLE_API_KEY': False})
    path = tmp_path / 'price.json'
    path.write_text(json.dumps({'verifiedAt': '2020-01-01T00:00:00Z', 'validUntil': '2020-02-01T00:00:00Z'}))
    problems = config.readiness(config.defaults() | {'coordination_research_pricing': str(path)})
    assert problems['cognition']['reason'] == 'pricing_expired'


def test_released_antennas_receive_no_targets():
    targets = []
    mini = SimpleNamespace(set_target=lambda **kw: targets.append(kw))
    controller = HardwareController(SimpleNamespace(), mini, 'example', 'identity')
    controller.antennas_released = True
    controller.set_target(head='head', antennas=[1, 2], body_yaw=0)
    assert targets == [{'head': 'head', 'body_yaw': 0}]
    controller.busy = True
    controller.set_target(head='another')
    assert len(targets) == 1


@pytest.mark.asyncio
async def test_overload_never_enables_torque(monkeypatch):
    motion = SimpleNamespace(enabled=True)
    host = SimpleNamespace(motion=motion, motion_fault=None, health_fault=None, local_fault=None)
    control = HardwareController(host, SimpleNamespace(), 'example', 'identity')
    called = []
    async def healthy(): return {}
    async def motors(): return [{'error': 33}]
    async def enable(mode): called.append(mode)
    monkeypatch.setattr(control, 'verified_state', healthy)
    monkeypatch.setattr(control, 'read_motors', motors)
    monkeypatch.setattr(control, 'set_mode', enable)
    await control.queue.put(('op', 'enable_motors'))
    runner = asyncio.create_task(control.run())
    for _ in range(50):
        if control.current['status'] == 'failed':
            break
        await asyncio.sleep(.001)
    runner.cancel()
    await asyncio.gather(runner, return_exceptions=True)
    assert called == []
    assert not motion.enabled
    assert 'latched' in control.current['reason']


@pytest.mark.asyncio
@pytest.mark.parametrize('status, reason, told', [
    ('completed', None, None), ('failed', 'Motor fault remains latched', 'Motor fault remains latched'), ('pending', None, 'the motors did not answer in time')])
async def test_a_wake_word_hears_what_became_of_the_motors(status, reason, told):
    control = HardwareController(SimpleNamespace(_reply=lambda accepted, reason, **more: dict(accepted=accepted, reason=reason, **more)), SimpleNamespace(), 'example', 'identity')

    async def answers():
        ident, action = await control.queue.get()
        assert action == 'enable_motors'  # the one that looks at each motor and at the ears first
        control.current |= dict(operation=ident, status=status, reason=reason)

    answer = asyncio.create_task(answers())
    assert await control.motors_on(limit=.2) == told
    await answer
    control.busy = True
    assert await control.motors_on(limit=.2) == 'hardware_busy'


@pytest.mark.asyncio
async def test_direct_retry_keeps_original_epoch(paths, monkeypatch):
    epochs = iter([3, 4])
    async def status(_): return {'scope': {'epoch': next(epochs)}}
    sent = []
    async def send(path, payload):
        sent.append(payload)
        if len(sent) == 1:
            raise TimeoutError()
        return {'accepted': True}
    monkeypatch.setattr(session, 'runtime_status', status)
    monkeypatch.setattr(session, 'request', send)
    settings = session.load_config(paths)
    first = await session.basic_control(settings, 'wake', 'same-id')
    second = await session.basic_control(settings, 'wake', 'same-id')
    assert first['error'] == 'outcome_unknown'
    assert second['ok']
    assert sent[0] == sent[1]
    assert sent[1]['expected_epoch'] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize('configured', [True, False])
async def test_motor_enable_pins_then_reseeds_then_resumes(monkeypatch, configured):
    import loopy.motion.motion as reachy_motion
    events = []
    motion = SimpleNamespace(enabled=False, reseed=lambda pose: events.append(('reseed', pose)))
    host = SimpleNamespace(motion=motion, motion_fault='old', health_fault=None, local_fault=None, motion_configured=configured)
    control = HardwareController(host, SimpleNamespace(), 'example', 'identity')
    async def healthy(): return {'antennas_position': [-3.04, 3.04]}
    async def motors(): return [{'id': i, 'error': 1, 'torque': True} for i in range(10, 19)]
    async def mode(value):
        assert control.busy
        assert not motion.enabled
        events.append(('mode', value))
    monkeypatch.setattr(control, 'verified_state', healthy)
    monkeypatch.setattr(control, 'read_motors', motors)
    monkeypatch.setattr(control, 'set_mode', mode)
    monkeypatch.setattr(reachy_motion, 'initial_pose', lambda mini, state: 'measured-pose')
    await control.queue.put(('enable', 'enable_motors'))
    task = asyncio.create_task(control.run())
    for _ in range(50):
        if control.current['status'] == 'completed':
            break
        await asyncio.sleep(.001)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert events == [('mode', 'enabled'), ('reseed', 'measured-pose')]
    assert motion.enabled is configured
    assert host.motion_fault is None


@pytest.mark.asyncio
async def test_manager_crash_preserves_independent_backend_and_fallback(paths, tmp_path):
    """Real child processes and sockets, but no SDK, media or network robot."""
    import os
    import subprocess
    import sys

    from loopy.operator.sidechannel import request

    paths.runtime.mkdir(mode=0o700)
    fixture = tmp_path / 'fake_backend.py'
    fixture.write_text('''import asyncio, json, os, signal
from pathlib import Path
from loopy.operator.sidechannel import Sidechannel
async def main():
    stop = asyncio.Event()
    state = {"state": "asleep", "scope": {"epoch": 1}}
    async def handle(value):
        if value['command'] == 'status': return state
        if value['command'] in ('wake', 'sleep'):
            state['state'] = 'engaged' if value['command'] == 'wake' else 'asleep'
            return {"accepted": True}
        return {"accepted": False}
    channel = Sidechannel(Path(os.environ['LOOPY_RUNTIME_DIR']) / 'control.sock', handle)
    await channel.start()
    for sig in (signal.SIGINT, signal.SIGTERM): asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    await stop.wait()
    await channel.close()
asyncio.run(main())
''')
    env = os.environ | {'PYTHONPATH': str(session.ROOT / 'src')}
    backend = subprocess.Popen([sys.executable, str(fixture)], env=env)
    manager = None
    try:
        for _ in range(100):
            if (paths.runtime / 'control.sock').exists():
                break
            await asyncio.sleep(.03)
        manager = subprocess.Popen([sys.executable, '-m', 'loopy.operator.cli', 'manager'], env=env)
        for _ in range(100):
            if paths.socket.exists():
                break
            await asyncio.sleep(.03)
        response = await request(paths.socket, {'id': 'status', 'command': 'status'}, max_packet=262144)
        assert response['result']['runtime']['state'] == 'asleep'
        manager.kill()
        await asyncio.to_thread(manager.wait, 5)
        assert backend.poll() is None
        result = await session.basic_control(session.load_config(paths), 'wake', 'fallback')
        assert result['result']['accepted']
        assert (await session.runtime_status(session.load_config(paths)))['state'] == 'engaged'
        # A new manager safely reclaims the dead socket and observes the same backend.
        manager = subprocess.Popen([sys.executable, '-m', 'loopy.operator.cli', 'manager'], env=env)
        for _ in range(100):
            try:
                result = await request(paths.socket, {'id': 'restart-status', 'command': 'status'}, max_packet=262144)
                if result['result']['runtime']['state'] == 'engaged':
                    break
            except (OSError, TimeoutError):
                pass
            await asyncio.sleep(.03)
        assert backend.poll() is None
        assert result['result']['runtime']['state'] == 'engaged'
    finally:
        for child in (manager, backend):
            if child and child.poll() is None:
                child.terminate()
                await asyncio.to_thread(child.wait, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize('host_control', [True, False])
async def test_stop_ack_loss_is_verified_without_replaying(paths, monkeypatch, host_control):
    manager = session.SessionManager(paths)
    calls = []
    async def stop_request(*args, **kwargs):
        calls.append('stop')
        raise asyncio.IncompleteReadError(b'', 4)
    async def gone(_): return None
    monkeypatch.setattr(session, 'coordinator_request', stop_request)
    monkeypatch.setattr(session, 'request', stop_request)
    monkeypatch.setattr(session, 'runtime_status', gone)
    monkeypatch.setattr(manager, 'owner_released', lambda: True)
    await manager.finish_stop({'configuration': {} if host_control else None, 'scope': {'epoch': 1}}, None, False)
    assert calls == ['stop']
    assert manager.get_state('backend') is None
    manager.db.close()


def test_wake_row_distinguishes_ready_warmup_pause_and_fault():
    settings = config.defaults() | {'wake': 'configured'}
    def row(wake, state='asleep'):
        runtime = {'state': state, 'wake': wake}
        return next(r for r in config.feature_rows(settings, settings, runtime) if r['key'] == 'wake')
    assert row({'listening': True, 'ready': True})['state'] == 'Ready'
    assert row({'listening': True, 'ready': False})['state'] == 'Starting'
    assert row({'listening': False, 'ready': False}, 'engaged')['reason'] == 'already_awake'
    assert row({'listening': False, 'error': 'InferenceError'})['state'] == 'Fault'


@pytest.mark.asyncio
async def test_large_status_keeps_sleep_available(paths):
    from loopy.operator.sidechannel import Sidechannel
    snapshot = {'state': 'engaged', 'scope': {'epoch': 42},
                'perception': {'telemetry': 'x' * 24000}}
    calls = []
    async def handle(payload):
        calls.append(payload)
        return snapshot if payload['command'] == 'status' else {'accepted': True}
    channel = Sidechannel(paths.runtime / 'control.sock', handle)
    await channel.start()
    try:
        cfg = session.load_config(paths)
        assert await session.runtime_status(cfg) == snapshot
        result = await session.basic_control(cfg, 'sleep', 'large-status-sleep')
        assert result['ok'] and result['result']['accepted']
        assert calls[-1]['expected_epoch'] == 42
    finally:
        await channel.close()


@pytest.mark.asyncio
async def test_error_status_never_starts_duplicate_backend(paths):
    from loopy.operator.sidechannel import Sidechannel
    async def handle(payload):
        return {'ok': False, 'error': 'response_too_large'}
    channel = Sidechannel(paths.runtime / 'control.sock', handle)
    await channel.start()
    manager = session.SessionManager(paths)
    try:
        with pytest.raises(RuntimeError, match='response_too_large'):
            await manager.start_backend()
        with pytest.raises(RuntimeError, match='response_too_large'):
            await manager.stop_backend()
        assert manager.children == []
    finally:
        manager.db.close()
        await channel.close()


@pytest.fixture
def verified_pricing(tmp_path):
    """Synthetic current dates isolate settings tests from archived card expiry."""
    from datetime import datetime, timedelta, timezone

    source = config.Path(config.defaults()['coordination_research_pricing'])
    card = json.loads(source.read_text())
    now = datetime.now(timezone.utc)
    card.update(verifiedAt=(now - timedelta(days=1)).isoformat(),
                validUntil=(now + timedelta(days=1)).isoformat())
    path = tmp_path / 'synthetic-current-pricing.json'
    path.write_text(json.dumps(card))
    return path


@pytest.mark.parametrize('effort', ['low', 'medium', 'high', 'xhigh', 'max'])
@pytest.mark.parametrize('speed', ['default', 'fast', 'ultrafast'])
def test_research_controls_round_trip_and_pricing(effort, speed, monkeypatch, verified_pricing):
    monkeypatch.setattr(config, 'credentials', lambda: {'OPENAI_API_KEY': True, 'GEMINI_API_KEY': True, 'GOOGLE_API_KEY': False})
    settings = config.validate(config.defaults() | {'coordination_research_pricing': str(verified_pricing),
                              'worker_model': 'gpt-6.2-astra',
                              'worker_effort': effort, 'worker_speed': speed})
    args = config.app_arguments(settings, config.ROOT / 'c.sock', config.ROOT / 'd.sock', config.ROOT / 'traces')
    parsed = config.parser().parse_args(args)
    assert (parsed.worker_model, parsed.worker_effort, parsed.worker_speed) == ('gpt-6.2-astra', effort, speed)
    assert 'cognition' not in config.readiness(settings)
    rows = {r['key']: r for r in config.catalog()}
    assert rows['worker_effort']['advanced'] and rows['worker_speed']['advanced']
    assert rows['worker_effort']['description'] and rows['worker_speed']['description']


def test_research_speed_without_verified_multiplier_is_blocked(monkeypatch, tmp_path, verified_pricing):
    monkeypatch.setattr(config, 'credentials', lambda: {'OPENAI_API_KEY': True, 'GEMINI_API_KEY': True, 'GOOGLE_API_KEY': False})
    settings = config.defaults()
    card = json.loads(verified_pricing.read_text())
    card.pop('speedMultipliers')
    path = tmp_path / 'standard-only.json'
    path.write_text(json.dumps(card))
    settings.update(coordination_research_pricing=str(path), worker_speed='fast')
    assert config.readiness(settings)['cognition']['reason'] == 'pricing_speed_unverified'
    settings['worker_speed'] = 'default'
    assert 'cognition' not in config.readiness(settings)
    with pytest.raises(ValueError, match='worker_effort'):
        config.validate(settings | {'worker_effort': 'none'})


@pytest.mark.asyncio
async def test_busy_manager_names_operation_and_never_saves_rejected_draft(paths):
    manager = session.SessionManager(paths)
    release = asyncio.Event()
    async def slow_start():
        manager.progress = 'starting local model'
        await release.wait()
        return {'state': 'asleep'}
    manager.start_backend = slow_start
    try:
        await manager.handle({'id': 'running-start', 'command': 'start'})
        await asyncio.sleep(0)
        reply = await manager.handle({'id': 'rejected-apply', 'command': 'apply',
                                      'expected_revision': manager.config['revision'],
                                      'settings': manager.config['settings'] | {'sounds': True}})
        assert reply['error'] == 'operation_in_progress'
        assert reply['operation'] == {'id': 'running-start', 'command': 'start'}
        assert 'starting local model' in reply['hint']
        assert 'No changes applied' in reply['hint']
        assert manager.receipt('rejected-apply') is None
        assert (await manager.status())['manager']['operation']['id'] == 'running-start'
        release.set()
        await manager.operation
        assert (await manager.status())['manager']['operation'] is None
    finally:
        release.set()
        await manager.operation
        manager.db.close()


def test_play_without_optional_services(tmp_path, monkeypatch):
    for key in ("LOOPY_ER_PAID_TIER", "LOOPY_MEMSTORE_TOKEN", "LOOPY_HARDWARE_ID"):
        monkeypatch.setenv(key, "")
    settings = config.play_defaults()
    assert settings["er"] == settings["er_track"] == "off"
    assert not settings["memstore"]
    assert settings["hardware_id"] == "configure-your-reachy"
    assert Path(settings["speech_director"]).name == "director.npz"
    assert Path(settings["body_mirror_policy"]).name == "mirror.npz"


def test_play_profile_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOPY_HOST", "reachy.example")
    monkeypatch.setenv("LOOPY_HARDWARE_ID", "test-robot")
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", "1")
    monkeypatch.setenv("LOOPY_MEMSTORE_TOKEN", "test")
    s = config.play_defaults()
    args = config.app_arguments(s, tmp_path / 'control', tmp_path / 'coord', tmp_path)
    parsed = config.parser().parse_args(args)
    config.validate_args(parsed)
    assert parsed.live_model == "gpt-live-1.2" and parsed.speech_eagerness == "high"
    assert parsed.character == "classic"
    assert parsed.body_motion == "plans" and parsed.host == "reachy.example"
    streamed = config.app_arguments(config.validate(s | {"body_motion": "stream"}), tmp_path / "control", tmp_path / "coord", tmp_path)
    stream = config.parser().parse_args(streamed)
    config.validate_args(stream)
    assert stream.body_motion == "stream" and stream.character == "classic"
    args = config.app_arguments(config.validate(s | {"character": "new"}), tmp_path / 'control', tmp_path / 'coord', tmp_path)
    assert config.parser().parse_args(args).character == "new"
    assert config.validate(s | {"live_model": "gemini-3.8-live-extended-thinking"})["er"] == "on"
    assert parsed.body_controller == 'gemma' and parsed.er == parsed.er_track == 'on'
    assert parsed.body_face_follow and parsed.recorded_moves and not parsed.body_stub
    assert parsed.memstore and parsed.media_resolution == "high"
    assert (parsed.worker_model, parsed.worker_effort, parsed.worker_speed) == ("gpt-6.2-astra", "high", "ultrafast")
    assert "gpt-6.2-astra" in str(parsed.coordination_research_pricing)
    assert parsed.live_history_mode == 'reconstruct' and parsed.coordination == 'chord'
    assert parsed.tracking_speed > 30
    assert set(parsed.coordination_promote) == {'interaction', 'memory', 'autonomy', 'cognition'}
    with pytest.raises(ValueError):
        config.validate(s | {'er_gestures': True})
    with pytest.raises(RuntimeError, match='left'):
        session.verify_fold({'antennas_position': [-3.04, -3.08]})
    with pytest.raises(RuntimeError, match='left antenna encoder.*switch off'):
        session.verify_fold({'antennas_position': [-.1503, -6.093]})
    with pytest.raises(RuntimeError, match='Missing antenna'):
        session.verify_fold({'antennas_position': None})


@pytest.mark.asyncio
@pytest.mark.parametrize('wrong', [None, 'the left antenna is folded the wrong way round'])
async def test_everything_is_loaded_only_for_a_robot_that_can_get_up(paths, monkeypatch, wrong):
    """She may lie there for hours before somebody says her name, so a wrong fold has to be told now."""
    from loopy.devices import health
    from loopy.runtime import app
    manager, did = session.SessionManager(paths), []
    manager.config = manager.config | {'revision': 1, 'settings': manager.config['settings'] | {'mode': 'network', 'host': '127.0.0.2', 'hardware_id': 'a robot'}}

    def fold(state):
        did.append(state)
        if wrong:
            raise RuntimeError(wrong)

    async def start():
        did.append('started')

    async def snapshot(_):
        return {'state': 'asleep'}

    monkeypatch.setattr(health, 'RobotHealth', Daemon)
    monkeypatch.setattr(Daemon, 'says', {'hardware_id': 'a robot'})
    monkeypatch.setattr(app, 'health_snapshot', lambda health, ident: (health.host, ident))
    monkeypatch.setattr(session, 'verify_fold', fold)
    monkeypatch.setattr(session, 'runtime_status', snapshot)
    monkeypatch.setattr(manager, 'start_backend', start)
    monkeypatch.setattr(manager, 'owned_backend', dict)
    try:
        if wrong:
            with pytest.raises(RuntimeError, match='wrong way round'):
                await manager.load()
        else:
            assert await manager.load() == {'state': 'asleep'}
        assert did == [('127.0.0.2', 'a robot'), 'started'][:1 if wrong else 2]
    finally:
        manager.db.close()


async def test_play_and_end_observe_completion_and_own_the_backend(paths, monkeypatch):
    manager = session.SessionManager(paths)
    actions = []
    status = {'state': 'asleep', 'body': {'state': 'asleep'}, 'scope': {'epoch': 1}}
    async def snapshot(_):
        return status.copy()
    async def hardware(payload):
        actions.append(payload['action'])
        if payload['action'] == 'release_all':
            status.update(state='asleep', scope={'epoch': 2},
                          hardware={'operation': payload['id'], 'status': 'completed'})
    async def control(config, name, ident):
        actions.append(name)
        status.update(state='engaged', body={'state': 'awake'})
        return session.envelope({'accepted': True})
    async def stop(runtime, *_):
        assert runtime['scope']['epoch'] == 2
        actions.append('stop')
    monkeypatch.setattr(session, 'runtime_status', snapshot)
    monkeypatch.setattr(session, 'basic_control', control)
    monkeypatch.setattr(manager, 'hardware', hardware)
    monkeypatch.setattr(manager, 'finish_stop', stop)
    try:
        with pytest.raises(RuntimeError, match='does not own'):
            await manager.play()
        with pytest.raises(RuntimeError, match='does not own'):
            await manager.end()
        assert not actions
        monkeypatch.setattr(manager, 'owned_backend', lambda: {'process': {}})
        assert (await manager.play())['body'] == 'awake'
        assert (await manager.play())['attached']
        status['motion_fault'] = 'sdk_connection_lost'
        with pytest.raises(RuntimeError, match='reported a fault'):
            await manager.play()
        status['motion_fault'] = None
        status['body'] = {'state': 'waking'}
        with pytest.raises(RuntimeError, match='body is not awake'):
            await manager.play()
        status['body'] = {'state': 'awake'}
        assert (await manager.end())['torque'] == 'disabled'
        assert actions == ['enable_motors', 'wake', 'release_all', 'stop']
        actions.clear()
        await manager.end(bare=True)  # somebody has looked: she has no hat on
        assert actions == ['bare_head', 'release_all', 'stop']
    finally:
        manager.db.close()


def test_mac_partner_restores_speaker_pauses_and_ignores_batched_pushes(tmp_path):
    import numpy as np

    from loopy.operator.partner import speaker_reference

    rows = [dict(file='speaker.wav', rate=100, offset=i*10, samples=10, t=t, lead_s=lead)
            for i, (t, lead) in enumerate(((1., .8), (1., .9), (1.7, .8)))]
    (tmp_path / 'speaker.wav').write_bytes(bytes(44) + np.full(30, 16384, '<i2').tobytes())
    assert list(speaker_reference(tmp_path, rows)) == [.5] * 20 + [0.] * 50 + [.5] * 10


async def test_cancel_partner_during_motor_preparation_still_ends_session():
    from loopy.operator.partner import run_check

    begun, ready = asyncio.Event(), asyncio.Event()
    events = []

    async def play():
        begun.set()
        await ready.wait()
        events.append('ready')

    async def end():
        events.append('end')

    manager = SimpleNamespace(play=play, end=end)
    task = asyncio.create_task(run_check(None, None, SimpleNamespace(mode='scripted'), manager, None))
    await begun.wait()
    task.cancel()
    ready.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert events == ['ready', 'end']


async def test_invalid_optional_telemetry_does_not_strand_controls(paths):
    from loopy.operator.sidechannel import Sidechannel
    from tests.test_loopy_host import rig

    async with rig() as (host, audio, _motion, _):
        audio.stats = lambda: {'bad_sample': float('nan')}
        channel = Sidechannel(paths.runtime / 'control.sock', host.handle)
        await channel.start()
        try:
            cfg = session.load_config(paths)
            state = await session.runtime_status(cfg)
            assert state['telemetry_error'] == 'invalid_response'
            assert state['scope']['epoch'] == host.runtime.snapshot.scope.epoch
            assert state['state'] == 'asleep' and 'hardware' in state
            assert (await session.basic_control(cfg, 'wake', 'test-wake'))['result']['accepted']
        finally:
            await channel.close()


def test_partner_can_locate_a_short_reply_with_polarity_inversion_but_not_two_copies():
    import numpy as np

    from loopy.operator.partner import RATE, waveform_onset

    rng = np.random.default_rng(4)
    sample = rng.normal(size=RATE // 3) * .05
    room = rng.normal(size=RATE * 4) * .001
    room[100:100+len(sample)] = sample  # the pre-trigger copy must not match
    assert waveform_onset(room, sample, 1.) is None
    offset = int(RATE * 2.25)
    room[offset:offset+len(sample)] -= sample * .2
    match = waveform_onset(room, sample, 1.)
    assert match['reference_start_s'] == match['voice_start_s'] == 2.25
    room[RATE:RATE+len(sample)] -= sample * .2
    assert waveform_onset(room, sample, 1.) is None
    assert waveform_onset(room, np.zeros(len(sample)), 1.) is None


def test_partner_measures_only_the_commanded_window_without_inventing_peaks():
    import math

    from loopy.operator.partner import movement_evidence

    states = [{'t': 100 + i * .25, 'value': {'head_pose': {'pitch': math.radians(v)}}}
              for i, v in enumerate((0, 10, 0, 8, 0, 7, 0, 0, 0, 18, 0))]
    movement = dict(movement='nod', status='admitted', issued_at=99.9, started_at=100.,
                    duration_s=1.5, cycles=5)
    report = movement_evidence(states, movement, 99.)
    assert report['observed_pitch_peaks_s'] == [.25, .75, 1.25]
    assert report['first_nod_interval_s'] == [0., .25]
    assert report['pitch_span_deg'] == 10
    assert report['cycles'] == 5
    assert movement_evidence(states, movement, 101.) is None
    assert 'observed_pitch_peaks_s' not in movement_evidence([], movement, 99.)
    assert 'observed_pitch_peaks_s' not in movement_evidence(states, dict(movement, status='rejected'), 99.)
    wave = dict(movement, movement='wave')
    assert 'antenna_span_deg' not in movement_evidence(states, wave, 99.)
    for row in states:
        angle = row['value']['head_pose']['pitch']
        row['value']['antennas_position'] = [-angle * 4, angle]
    assert movement_evidence(states, wave, 99.)['antenna_span_deg'] == {'right': 40., 'left': 10.}


def test_play_cli_distinguishes_shutdown_evidence_and_live_readiness():
    from loopy.operator.cli import play_message

    assert 'already awake' in play_message('play', {'attached': True})
    assert 'All nine motors are off' in play_message('end', {'torque': 'disabled'})
    assert 'unconfirmed' in play_message('end', {'torque': 'unknown'})
    assert 'simulator' in play_message('end', {'torque': 'simulator'})
    assert 'unreachable' in play_message('status', {'manager': {'managed': True}})
    status = {'manager': {'managed': True}, 'runtime': {'state': 'asleep', 'wake': {'ready': True}}}
    assert 'Hey Loopy' in play_message('status', status)
    status['runtime']['wake']['ready'] = False
    assert 'Hey Loopy' not in play_message('status', status)

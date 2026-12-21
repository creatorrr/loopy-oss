"""Authority and real-process coordination tests. Never opens a robot or provider."""
from __future__ import annotations

import asyncio
import json
import socket
import struct
import sys
from types import SimpleNamespace

import pytest
from jsonschema import ValidationError

from loopy.coordination.coordination import Coordination, PolicyLease
from loopy.coordination.coordination_protocol import decode, encode, read_message


class Clock:
    def __init__(self): self.now = 100.
    def __call__(self): return self.now
    def step(self, seconds): self.now += seconds


def qualified(policy, clock):
    gen = policy.connect()
    assert policy.grant(gen, 1, ['primary', 'embodied', 'local_behavior'])
    for _ in range(13):
        clock.step(.25)
        policy.heartbeat()
    assert policy.healthy
    return gen


@pytest.mark.parametrize('gap', [.3, .9, 1.5, 5])
def test_stalls_never_transfer_an_existing_utterance(gap):
    clock = Clock()
    policy = PolicyLease(mode='chord', promoted=['interaction'], clock=clock)
    qualified(policy, clock)
    assert policy.permits('embodied', utterance='old')
    clock.step(gap)
    assert policy.permits('embodied', utterance='old') == (gap < .5)
    if gap >= 2:
        qualified(policy, clock)
        assert not policy.permits('embodied', utterance='old')
    else:
        policy.heartbeat()
        if gap >= .5:
            assert not policy.permits('embodied', utterance='old')


def test_fallback_binds_for_whole_utterance_even_when_coordinator_recovers():
    clock = Clock()
    policy = PolicyLease(mode='chord', promoted=['interaction'], clock=clock)
    assert policy.permits('primary', utterance='degraded')
    assert not policy.permits('embodied', utterance='degraded')
    qualified(policy, clock)
    assert not policy.permits('embodied', utterance='degraded')
    assert policy.permits('embodied', utterance='next')


def test_stalled_heartbeat_allows_granted_primary_to_release_a_hold():
    clock = Clock()
    policy = PolicyLease(mode='chord', promoted=['interaction'], clock=clock)
    gen = qualified(policy, clock)
    policy.begin('look')
    clock.step(.7)
    assert policy.permits('primary', utterance='look')
    assert not policy.permits('embodied', utterance='look')
    policy.heartbeat()
    assert policy.permits('primary', utterance='look')
    assert policy.grant(gen, 2, ['embodied'])
    assert not policy.permits('primary', utterance='look')


@pytest.mark.parametrize('loss', ['disconnect', 'heartbeat', 'reconnect'])
def test_primary_takes_over_lost_coordinator_without_regranting_old_utterance(loss):
    clock = Clock()
    policy = PolicyLease(mode='chord', promoted=['interaction'], clock=clock)
    qualified(policy, clock)
    assert policy.permits('embodied', utterance='old')
    if loss == 'heartbeat':
        clock.step(2)
    elif loss == 'reconnect':
        policy.connect()
    else:
        policy.withdraw('peer_closed')
    # No status poll or non-primary call is needed to trigger the fallback.
    assert policy.permits('primary', utterance='old')
    assert not policy.permits('embodied', utterance='old')
    qualified(policy, clock)
    assert policy.permits('primary', utterance='old')
    assert not policy.permits('embodied', utterance='old')
    assert policy.permits('embodied', utterance='new')


def test_lease_fences_stale_grants_and_cannot_reanimate_after_expiry():
    clock = Clock()
    policy = PolicyLease(mode='chord', promoted=['interaction'], clock=clock)
    generation = qualified(policy, clock)
    clock.step(2)
    assert not policy.healthy
    policy.heartbeat()
    assert not policy.healthy
    assert not policy.grant(generation, 2, ['primary'])
    policy.connect()
    assert not policy.grant(generation, 3, ['primary'])
    assert not policy.grant(policy.generation, 1, ['shell'])


@pytest.mark.parametrize('raw', [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}', b'[]', b'{"x":1}\n{}'])
def test_strict_json_rejects_ambiguous_packets(raw):
    with pytest.raises(ValueError):
        decode(raw, envelope=False)


def test_shared_schema_and_length_contract():
    message = {'version':1, 'kind':'heartbeat', 'id':'h', 'boot':'b', 'generation':1,
               'sequence':0, 'payload':{}}
    packet = encode(message)
    assert struct.unpack('!I', packet[:4])[0] == len(packet)-4
    assert decode(packet[4:]) == message
    with pytest.raises(ValidationError):
        encode({**message, 'version':2})
    with pytest.raises(ValueError):
        encode({**message, 'payload':{'text':'x'*65536}})


def fake_host():
    revoked=[]
    pose = SimpleNamespace(_embodied_gaze=(SimpleNamespace(id='track'), 0), tracking_object=True)
    host=SimpleNamespace(runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=SimpleNamespace(epoch=1,revision=0),state='asleep'),
                                                 revoke_effect=revoked.append),
                         outputs=SimpleNamespace(_motion=pose,speech_pending=False,speech_audible=False), provider=None)
    host.status=lambda:{'state':'asleep','scope':{'epoch':1,'revision':0}}
    host.command=lambda request:{'accepted':True,'command':request.get('command')}
    return host,revoked


@pytest.mark.parametrize('promoted,expected', [([],[]),(['interaction'],['track'])])
def test_only_promoted_coordination_withdraws_open_ended_behavior(promoted,expected):
    host,revoked=fake_host()
    coord=Coordination(host,promoted=promoted,launch=False)
    coord.policy.connect()
    coord.disconnect('test')
    assert revoked==expected


def test_forget_purges_spool_and_requests_owned_provider_rollover():
    host,_=fake_host()
    calls=[]
    host.provider=SimpleNamespace(invalidate_context_prefix=lambda p:calls.append(p),request_context_refresh=lambda:calls.append('refresh'))
    coord=Coordination(host,mode='chord',launch=False)
    coord.event('observation', text='private forgotten evidence')
    result=coord._command({'id':'forget','command':'memory_invalidated','revision':2})
    assert result['accepted'] and not coord._spool
    assert calls==['cognition:','task_receipt:','activity:','memory_receipt:','development:','refresh']
    assert 'private forgotten evidence' not in json.dumps(coord._requests)
    assert coord._command({'id':'forget','command':'memory_invalidated','revision':2})==result
    assert len(calls)==6


def test_memory_revision_cannot_regress_or_repeat_provider_refresh():
    host, _ = fake_host()
    calls = []
    host.provider = SimpleNamespace(invalidate_context_prefix=calls.append,
                                    request_context_refresh=lambda: calls.append('refresh'))
    coord = Coordination(host, mode='chord', launch=False)
    assert coord._command({'id': 'new', 'command': 'memory_invalidated', 'revision': 7})['accepted']
    for ident, revision in [('old', 6), ('bool', True), ('zero', 0), ('float', 7.5), ('none', None)]:
        assert not coord._command({'id': ident, 'command': 'memory_invalidated', 'revision': revision})['accepted']
    assert coord._memory_revision == 7 and coord._memory_stale
    assert coord._command({'id': 'same', 'command': 'memory_invalidated', 'revision': 7})['accepted']
    assert calls.count('refresh') == 1
    coord._memory_stale = False
    assert coord._command({'id': 'again', 'command': 'memory_invalidated', 'revision': 7})['reason'] == 'provider_context_refreshed'
    assert coord.status()['memory_context_revision'] == 7
    assert calls.count('refresh') == 1


def live_receipt_fixture():
    clock = Clock()
    host, _ = fake_host()
    host.runtime.snapshot.state = 'engaged'
    notices = []
    host.provider = SimpleNamespace(enqueue_context=lambda text, **meta: notices.append((json.loads(text), meta)))
    coord = Coordination(host, mode='chord', promoted=['cognition'], launch=False, clock=clock)
    coord._utterance = 'u1'
    qualified(coord.policy, clock)
    coord._send = lambda *args, **kwargs: True
    request = {'id': 'tool:1:call', 'command': 'task', 'task_id': 't1', 'prompt': 'private question'}
    assert coord.submit(request)['reason'] == 'pending_consideration'
    return coord, host, notices, clock


def test_live_task_reply_delivers_sanitized_revision_once_without_blocking():
    coord, host, notices, clock = live_receipt_fixture()
    coord._live_reply('tool:1:call', {'accepted': True, 'task': {
        'id': 't1', 'revision': 1, 'status': 'queued', 'prompt': 'private question'}})
    notice, meta = notices[0]
    assert notice == {'kind': 'task_receipt', 'request_id': 'tool:1:call', 'command': 'task',
                      'accepted': True, 'outcome': 'acknowledged', 'task_id': 't1',
                      'revision': 1, 'task_status': 'queued'}
    assert meta['provenance'] == 'task_receipt:t1:tool:1:call'
    assert meta['user_utterance'] == 'u1'
    assert 'private question' not in json.dumps(notices)
    coord._live_reply('tool:1:call', {'accepted': True})
    assert len(notices) == 1 and not coord._live_requests


@pytest.mark.parametrize('status', ['committed', 'pending', None])
def test_spoken_feedback_requires_a_durable_receipt_and_never_repeats_the_note(status):
    coord, _, notices, _ = live_receipt_fixture()
    request = {'id': 'tool:1:note', 'command': 'feedback', 'note': 'private detail'}
    assert coord.submit(request)['reason'] == 'pending_consideration'
    assert not notices
    coord._live_reply(request['id'], {'accepted': True, 'status': status, 'note': request['note']})
    notice, meta = notices[0]
    assert notice['command'] == 'feedback' and notice['accepted'] == (status == 'committed')
    assert notice.get('task_status') == ('committed' if status == 'committed' else None)
    assert not meta['response'] and request['note'] not in json.dumps(notices)


@pytest.mark.parametrize('change', ['epoch', 'utterance', 'sleep', 'forget'])
def test_stale_live_receipts_never_enter_provider_context(change):
    coord, host, notices, clock = live_receipt_fixture()
    if change == 'epoch':
        host.runtime.snapshot.scope.epoch += 1
    elif change == 'utterance':
        coord._utterance = 'u2'
    elif change == 'sleep':
        host.runtime.snapshot.state = 'asleep'
    else:
        coord._memory_stale = True
    coord._live_reply('tool:1:call', {'accepted': True, 'task': {'id': 't1', 'revision': 1}})
    assert not notices and not coord._live_requests


def test_live_receipt_capacity_timeout_and_rejection_are_bounded():
    coord, host, notices, clock = live_receipt_fixture()
    for i in range(63):
        assert coord.submit({'id': f'tool:1:{i}', 'command': 'task', 'task_id': f't{i}'})['accepted']
    assert not coord.submit({'id': 'tool:1:overflow', 'command': 'task'})['accepted']
    clock.step(31)
    coord._live_reply('tool:1:call', {'accepted': True, 'task': {'revision': 1}})
    assert notices[-1][0]['outcome'] == 'rejected_or_unknown'
    assert 'revision' not in notices[-1][0]
    coord._live_reply('tool:1:0', {'ok': False, 'error': 'sensitive provider failure'})
    assert notices[-1][0]['accepted'] is False
    assert 'sensitive provider' not in json.dumps(notices)


async def test_private_peer_control_gap_withdraws_but_host_survives(tmp_path):
    tmp_path.chmod(0o700)
    host,_=fake_host()
    coord=Coordination(host,mode='chord',path=tmp_path/'c.sock',launch=False)
    await coord.start()
    reader,writer=await asyncio.open_unix_connection(coord.path)
    writer.write(encode({'version':1,'kind':'hello','id':'hello','boot':'','generation':0,'sequence':0,'payload':{'instance':'test'}}))
    welcome=await asyncio.wait_for(read_message(reader),1)
    assert welcome['kind']=='welcome'
    assert host.status()['state']=='asleep'
    writer.write(encode({'version':1,'kind':'grant','id':'g','boot':coord.boot,'generation':coord.policy.generation,
                         'sequence':2,'payload':{'version':1,'allowed_sources':['primary']}}))
    async with asyncio.timeout(1):
        while coord._client is not None:
            await asyncio.sleep(.01)
    assert not coord.policy.connected
    assert coord._task is not None and not coord._task.done()
    writer.close()
    await writer.wait_closed()
    await coord.close()
    assert not coord.path.exists()


async def test_killed_socket_owner_can_restart_without_manual_unlink(tmp_path):
    tmp_path.chmod(0o700)
    path = tmp_path/'coord.sock'
    script = '''
import asyncio, sys
from loopy.coordination.coordination import Coordination
from tests.test_coordination import fake_host
async def main():
    host, _ = fake_host()
    coord = Coordination(host, mode='chord', path=sys.argv[1], launch=False)
    await coord.start()
    print('ready', flush=True)
    await asyncio.Event().wait()
asyncio.run(main())
'''
    child = await asyncio.create_subprocess_exec(sys.executable, '-c', script, str(path),
                                                 stdout=asyncio.subprocess.PIPE)
    host, _ = fake_host()
    coord = Coordination(host, mode='chord', path=path, launch=False)
    try:
        assert await asyncio.wait_for(child.stdout.readline(), 5) == b'ready\n'
        child.kill()  # Only this test's socket owner; no SDK or robot process.
        await child.wait()
        assert path.is_socket()
        await coord.start()
        reader, writer = await asyncio.open_unix_connection(path)
        writer.close()
        await writer.wait_closed()
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
        await coord.close()
    assert not path.exists()


async def test_live_coordinator_lock_refuses_competing_start(tmp_path):
    host, _ = fake_host()
    first = Coordination(host, mode='chord', path=tmp_path/'c.sock', launch=False)
    second = Coordination(host, mode='chord', path=first.path, launch=False)
    await first.start()
    identity = first.path.stat().st_ino
    try:
        with pytest.raises(BlockingIOError):
            await second.start()
        assert first.path.stat().st_ino == identity
        assert first._task is not None and not first._task.done()
    finally:
        await second.close()
        await first.close()


async def test_socket_startups_cannot_steal_path_before_owner_binds(tmp_path, monkeypatch):
    host, _ = fake_host()
    first = Coordination(host, mode='chord', path=tmp_path/'c.sock', launch=False)
    second = Coordination(host, mode='chord', path=first.path, launch=False)
    entered, proceed = asyncio.Event(), asyncio.Event()
    async def pause_before_bind():
        entered.set()
        await proceed.wait()
    monkeypatch.setattr(first, '_remove_stale_socket', pause_before_bind)
    starting = asyncio.create_task(first.start())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        with pytest.raises(BlockingIOError):
            await second.start()
        proceed.set()
        await starting
        assert first.path.is_socket()
    finally:
        proceed.set()
        await starting
        await second.close()
        await first.close()


async def test_live_socket_without_owner_lock_is_not_unlinked(tmp_path):
    host, _ = fake_host()
    path = tmp_path/'external.sock'
    coord = Coordination(host, mode='chord', path=path, launch=False)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as owner:
        owner.bind(str(path))
        path.chmod(0o600)
        owner.listen(1)
        identity = path.stat().st_ino
        with pytest.raises(FileExistsError, match='active owner'):
            await coord.start()
        assert path.stat().st_ino == identity
        assert coord._socket_lock is None


@pytest.mark.parametrize('kind', ['file', 'symlink', 'permissions'])
async def test_stale_socket_cleanup_refuses_untrusted_paths(tmp_path, kind):
    path = tmp_path/'c.sock'
    host, _ = fake_host()
    coord = Coordination(host, mode='chord', path=path, launch=False)
    if kind == 'file':
        path.write_text('preserve')
        path.chmod(0o600)
    elif kind == 'symlink':
        path.symlink_to(tmp_path/'absent')
    else:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as dead:
            dead.bind(str(path))
        path.chmod(0o666)
    identity = path.lstat()
    with pytest.raises(PermissionError):
        await coord.start()
    assert path.lstat() == identity
    assert coord._socket_lock is None


async def test_stale_socket_cleanup_refuses_replacement_during_probe(tmp_path, monkeypatch):
    path = tmp_path/'c.sock'
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as dead:
        dead.bind(str(path))
    path.chmod(0o600)
    async def replaced(*_):
        path.unlink()
        path.write_text('new owner')
        raise ConnectionRefusedError()
    monkeypatch.setattr(asyncio.get_running_loop(), 'sock_connect', replaced)
    host, _ = fake_host()
    coord = Coordination(host, mode='chord', path=path, launch=False)
    with pytest.raises(RuntimeError, match='changed during validation'):
        await coord.start()
    assert path.read_text() == 'new owner'
    assert coord._socket_lock is None


@pytest.mark.parametrize('error', [PermissionError, TimeoutError])
async def test_uncertain_socket_probe_never_removes_path(tmp_path, monkeypatch, error):
    path = tmp_path/'c.sock'
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as dead:
        dead.bind(str(path))
    path.chmod(0o600)
    identity = path.lstat()
    async def uncertain(*_):
        raise error()
    monkeypatch.setattr(asyncio.get_running_loop(), 'sock_connect', uncertain)
    host, _ = fake_host()
    coord = Coordination(host, mode='chord', path=path, launch=False)
    with pytest.raises(error):
        await coord.start()
    assert path.lstat() == identity
    assert coord._socket_lock is None


async def test_control_overflow_is_explicit_withdrawal_not_silent_eviction(tmp_path):
    host,_=fake_host()
    coord=Coordination(host,mode='chord',launch=False)
    closed=[]
    coord._writer=SimpleNamespace(is_closing=lambda:bool(closed),close=lambda:closed.append(True))
    coord.policy.connect()
    for _ in range(100):
        coord._send('event',{'text':'x'*24000})
    assert closed and coord.last_fault=='control_overflow'
    assert not coord._control and coord._bytes==0


async def test_transport_drain_failure_keeps_supervision_alive():
    host,_=fake_host()
    coord=Coordination(host,mode='chord',launch=False)
    closed=[]
    async def fail(): raise ConnectionError('test')
    coord._writer=SimpleNamespace(is_closing=lambda:bool(closed),close=lambda:closed.append(True),write=lambda _:None,drain=fail)
    coord.policy.connect()
    task=asyncio.create_task(coord._run())
    await asyncio.sleep(.1)
    assert closed and not task.done()
    task.cancel()
    await asyncio.gather(task,return_exceptions=True)


def test_same_utterance_allows_multiple_primary_effects_but_not_late_embodied_duplicate():
    host,_=fake_host()
    clock=Clock()
    coord=Coordination(host,mode='chord',promoted=['interaction'],launch=False,clock=clock)
    qualified(coord.policy,clock)
    effect=SimpleNamespace(id='nod',source='primary',value='nod')
    assert coord.admit(effect)
    coord.receipt(effect,'Queued nod.')
    assert coord.admit(SimpleNamespace(id='nod2',source='primary',value='nod'))
    assert not coord.admit(SimpleNamespace(id='echo',source='embodied',value='nod'))


async def test_duplicate_inflight_request_cannot_replace_an_existing_waiter():
    host, _ = fake_host()
    coord = Coordination(host, mode='chord', launch=False)
    waiting = asyncio.get_running_loop().create_future()
    coord._pending['same'] = waiting
    assert (await coord.request({'id': 'same', 'command': 'task'}))['reason'] == 'request_in_flight'
    assert coord._pending['same'] is waiting and not waiting.done()


def test_degraded_spool_is_byte_bounded_and_reports_gaps():
    host, _ = fake_host()
    coord = Coordination(host, mode='chord', launch=False)
    for _ in range(256):
        coord.event('observation', text='a'*8000)
    assert coord._spool_bytes <= 262144 and coord.spool_gaps > 0
    assert len(coord._spool) < 256


def test_coordination_flags_preserve_default_and_require_explicit_capability_promotion():
    from loopy.runtime.app import parser, validate_args
    defaults = parser().parse_args([])
    assert (defaults.coordination, defaults.coordination_promote) == ('chord', [])
    for flags in (['--coordination', 'off', '--coordination-promote', 'interaction'],
                  ['--coordination', 'chord', '--coordination-promote', 'autonomy']):
        with pytest.raises(ValueError):
            validate_args(parser().parse_args(flags))
    validate_args(parser().parse_args(['--coordination', 'chord']))


async def test_spawn_forwards_worker_model_effort_and_speed(tmp_path, monkeypatch):
    host, _ = fake_host()
    coord = Coordination(host, path=tmp_path/'c.sock', database=tmp_path/'db'/'state.sqlite',
                         model='gpt-6.1-sol', effort='max', speed='ultrafast')
    calls = []
    async def spawn(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    try:
        await coord._spawn()
        args = calls[0]
        assert args[args.index('--model') + 1] == 'gpt-6.1-sol'
        assert args[args.index('--worker-effort') + 1] == 'max'
        assert args[args.index('--worker-speed') + 1] == 'ultrafast'
    finally:
        if coord._log:
            coord._log.close()

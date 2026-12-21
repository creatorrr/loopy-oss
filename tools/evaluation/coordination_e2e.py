#!/usr/bin/env python3
"""Offline integration with real Python/Node/SQLite/Pi and fake provider transports.

Build coordinator first, then run with the project Python environment. This
starts only an owned Node child and private Unix sockets, never the robot. The
Node preload blocks internet sockets and answers Responses requests locally;
Gemini's real adapter runs against an in-memory transport. Temporary stores and
synthetic prompts are removed on exit. --output saves only the verdict summary.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import struct
import sys
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from loopy.coordination.coordination_protocol import decode, encode  # noqa: E402
from loopy.motion.motion import Motion  # noqa: E402
from loopy.providers.gemini_runtime import GeminiConfig, GeminiProvider  # noqa: E402
from loopy.runtime.host import LoopyHost, runtime_tools  # noqa: E402
from loopy.runtime.runtime import State  # noqa: E402
from tests.test_gemini_runtime import Socket  # noqa: E402
from tests.test_loopy_host import Audio  # noqa: E402


async def wait_for(predicate, label, timeout=12):
    try:
        async with asyncio.timeout(timeout):
            while not predicate():
                await asyncio.sleep(.01)
    except TimeoutError:
        raise AssertionError(f'Timed out: {label}') from None


async def operator(path, command, *, ident=None, **fields):
    reader, writer = await asyncio.open_unix_connection(path)
    try:
        writer.write(encode({'id': ident or str(uuid.uuid4()), 'command': command, **fields}, envelope=False))
        await writer.drain()
        async with asyncio.timeout(10):
            size, = struct.unpack('!I', await reader.readexactly(4))
            return decode(await reader.readexactly(size), envelope=False)
    finally:
        writer.close()
        await writer.wait_closed()


def row(database, kind, ident):
    with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as connection:
        item = connection.execute('SELECT data FROM objects WHERE kind=? AND id=?', (kind, ident)).fetchone()
    return json.loads(item[0]) if item else None


def audit(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class RespondingSocket(Socket):
    async def send(self, text):
        await super().send(text)
        if json.loads(text).get('realtimeInput', {}).get('text'):
            # A requested response occupies the provider until its own terminal report.
            self.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})


def context_messages(socket):
    for message in socket.sent:
        text = message.get('realtimeInput', {}).get('text', '')
        if text.startswith('{'):
            yield json.loads(text)
        for turn in message.get('clientContent', {}).get('turns', []):
            for part in turn.get('parts', []):
                value = part.get('text', '')
                if value.startswith('{'):
                    yield json.loads(value)


def delivered(socket, task=None):
    found = []
    for value in context_messages(socket):
        provenance = value.get('provenance', '')
        if provenance.startswith(('cognition:', 'activity:')) and (task is None or provenance.startswith((f'cognition:{task}:', f'activity:{task}:'))):
            found.append(value)
    return found


def task_receipts(socket, task):
    found = []
    for value in context_messages(socket):
        if value.get('provenance', '').startswith(f'task_receipt:{task}:'):
            found.append(json.loads(value['content']))
    return found


def tool_reply(socket, ident):
    return next((reply['response'] for message in socket.sent
                 for reply in message.get('toolResponse', {}).get('functionResponses', [])
                 if reply['id'] == ident), None)


@asynccontextmanager
async def runtime(directory):
    now = datetime.now(timezone.utc)
    pricing = json.loads((ROOT/'coordinator/config/research-pricing-gpt-6.2-astra-2026-12-21.json').read_text())
    # The preload blocks external requests. Use synthetic rates low enough
    # to reserve the full cost of several interrupted requests in one day.
    pricing.update(inputMicrosPerMillion=100000, outputMicrosPerMillion=400000,
                   verifiedAt=(now-timedelta(days=1)).isoformat(), validUntil=(now+timedelta(days=1)).isoformat())
    pricing_path = directory/'offline-pricing.json'
    pricing_path.write_text(json.dumps(pricing))
    sockets = []

    def factory(host):
        socket = RespondingSocket()
        sockets.append(socket)

        async def open_transport():
            return socket

        return GeminiProvider(host.runtime, host.outputs, host.hub, open_transport,
                              config=GeminiConfig(camera_enabled=False, motion_available=False),
                              capabilities=lambda: host.capabilities, on_tool=host.on_tool,
                              extra_tools=runtime_tools(True, True), situation=host.situation,
                              activity_effect=host.activity_effect, on_observation=host.observe_provider)

    audio = Audio()
    host = LoopyHost(audio, Motion(track=False), factory, history_media_root=directory/'continuity',
        supervisor_options={'initial_epoch': 0}, coordination_options={
            'mode': 'chord', 'promoted': ('cognition', 'memory'),
            'path': directory/'coord.sock', 'database': directory/'state.sqlite', 'pricing': pricing_path,
            'credentials': {'OPENAI_API_KEY': 'offline-e2e-not-a-key',
                            'LOOPY_EMBEDDINGS': 'off',
                            'NODE_OPTIONS': '--import='+(ROOT/'coordinator/test/e2e-provider-preload.mjs').as_uri(),
                            'LOOPY_E2E_AUDIT': str(directory/'fetch.jsonl')}})
    await host.start()
    observer = asyncio.create_task(host.outputs.watch())
    try:
        yield host, sockets
    finally:
        await host.close()
        await host.runtime.aclose()
        await host.wake.close()
        await audio.finish_flush()
        observer.cancel()
        await asyncio.gather(observer, return_exceptions=True)


async def run():
    if not (ROOT/'coordinator/dist/main.js').exists():
        raise RuntimeError('Build coordinator first: pnpm --dir coordinator build')
    started = time.monotonic()
    passed = []
    with tempfile.TemporaryDirectory(prefix='loopy-coordination-e2e-') as temp:
        directory = Path(temp)
        os.chmod(directory, 0o700)
        database, fetch_log = directory/'state.sqlite', directory/'fetch.jsonl'
        async with runtime(directory) as (host, sockets):
            coordination = host.coordination
            await wait_for(lambda: coordination.policy.healthy, 'coordinator handshake')
            assert not sockets and host.runtime.snapshot.state == State.ASLEEP

            async def op(command, **fields):
                response = await operator(coordination.console_path, command, **fields)
                assert response['ok'], response
                return response['result']

            async def wake(label):
                await op('wake', expected_epoch=host.runtime.snapshot.scope.epoch)
                await wait_for(lambda: host.runtime.snapshot.state == State.ENGAGED and host.provider.ready, label)
                socket = sockets[-1]
                socket.push({'serverContent': {'inputTranscription': {'text': 'Synthetic research request.', 'finished': True},
                                               'interactionStatus': 'IN_PROGRESS'}})
                await wait_for(lambda: coordination._utterance == host.provider._user_utterance
                               and bool(coordination._utterance), 'user provenance')
                return socket

            async def task_done(ident, status='completed', revision=1):
                await wait_for(lambda: (value := row(database, 'task', ident))
                               and value['status'] == status and value['revision'] == revision, f'{ident} {status}')
                return row(database, 'task', ident)

            def idle(socket):
                socket.push({'serverContent': {'turnComplete': True, 'interactionStatus': 'IDLE'}})

            socket = await wake('operator wake')
            # Console requests use a recent Python snapshot, just as the terminal UI does.
            await wait_for(lambda: row(database, 'memory', 'unused') is None, 'database ready')
            await asyncio.sleep(.6)
            memory = await op('memory_add', text='E2E saved blue lantern observation.', source='synthetic_e2e', category='observation')
            await op('task', task_id='simple', prompt='E2E first bounded search')
            await task_done('simple')
            await wait_for(lambda: any(c.provenance == 'cognition:simple:1' for c in host.provider._contexts), 'queued evidence')
            assert not delivered(socket, 'simple'), 'Evidence interrupted an active Live turn'
            idle(socket)
            await wait_for(lambda: bool(delivered(socket, 'simple')), 'idle evidence sent through real Gemini sender')
            evidence = json.loads(delivered(socket, 'simple')[0]['content'])
            evidence = evidence.get('content', evidence)
            assert evidence['sources'] == [{'url': 'https://example.org/offline-evidence'}]
            passed += ['operator_wake', 'console_task_admission', 'durable_completion', 'live_idle_evidence_delivery']

            epoch, provider = host.runtime.snapshot.scope.epoch, host.provider
            rejected = await operator(coordination.console_path, 'revise', task_id='simple', expected_revision=999, prompt='Must reject')
            assert not rejected['ok']
            await asyncio.sleep(.1)
            assert host.provider is provider and not provider._context_refresh_requested
            assert host.runtime.snapshot.scope.epoch == epoch and 'cognition:simple:1' in provider._external_context_sent
            passed.append('invalid_revision_preserves_live_context')

            # Exercise real Live tool wiring, not a console substitute. The model
            # must learn the durable revision before it can safely revise work.
            async def live_tool(name, ident, args):
                socket.push({'serverContent': {'interactionStatus': 'IN_PROGRESS'}})
                socket.push({'toolCall': {'functionCalls': [{'id': ident, 'name': name, 'args': args}]}})
                await wait_for(lambda: tool_reply(socket, ident) is not None, f'{name} synchronous receipt')
                assert tool_reply(socket, ident)['reason'] == 'pending_consideration'

            note = 'The second tilt was missed.'
            await live_tool('feedback', 'local-note', {'note': note})
            idle(socket)
            await wait_for(lambda: any(r.get('command') == 'feedback' for r in task_receipts(socket, 'unknown')),
                           'feedback commit visible')
            confirmation = next(r for r in task_receipts(socket, 'unknown') if r.get('command') == 'feedback')
            assert confirmation['accepted'] and confirmation['task_status'] == 'committed'
            assert note not in json.dumps(list(context_messages(socket)))
            with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as connection:
                entries = connection.execute("SELECT data FROM objects WHERE kind = 'feedback'").fetchall()
            assert len(entries) == 1 and json.loads(entries[0][0])['note'] == note
            passed.append('private_feedback_after_sqlite_commit')

            await live_tool('background_task', 'live-start', {'task_id': 'live-task', 'prompt': '[E2E_SLOW] Live request'})
            await wait_for(lambda: any(c.provenance.startswith('task_receipt:live-task:')
                                      for c in host.provider._contexts), 'durable Live task receipt queued')
            assert not task_receipts(socket, 'live-task'), 'Task admission interrupted a Live turn'
            idle(socket)
            await wait_for(lambda: bool(task_receipts(socket, 'live-task')), 'durable Live revision visible')
            receipt = task_receipts(socket, 'live-task')[-1]
            assert receipt['accepted'] and receipt['revision'] == 1
            assert not delivered(socket, 'live-task'), 'Slow request completed before the revision probe'
            epoch, provider = host.runtime.snapshot.scope.epoch, host.provider
            await live_tool('revise_task', 'live-revise', {'task_id': 'live-task',
                            'expected_revision': receipt['revision'], 'prompt': 'E2E Live corrected request'})
            await task_done('live-task', revision=2)
            assert host.provider is provider and host.runtime.snapshot.scope.epoch == epoch
            idle(socket)
            await wait_for(lambda: len(task_receipts(socket, 'live-task')) == 2, 'Live revised revision visible')
            assert task_receipts(socket, 'live-task')[-1]['revision'] == 2
            await wait_for(lambda: bool(delivered(socket, 'live-task')), 'Live task result delivered')
            assert [value['provenance'] for value in delivered(socket, 'live-task')] == ['activity:live-task:live-task:2']
            await live_tool('revise_task', 'live-rejected', {'task_id': 'live-task',
                            'expected_revision': 999, 'prompt': 'E2E rejected Live revision'})
            idle(socket)
            await wait_for(lambda: len(task_receipts(socket, 'live-task')) == 3, 'Live rejection visible')
            assert task_receipts(socket, 'live-task')[-1]['accepted'] is False
            assert host.provider is provider and not provider._context_refresh_requested
            with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as connection:
                assert connection.execute('SELECT COUNT(*) FROM reservations WHERE task=?', ('live-task',)).fetchone()[0] >= 1
            passed += ['live_tool_task_admission_receipt_at_idle', 'live_tool_revision_uses_acknowledged_revision',
                       'live_tool_rejection_visible_without_context_rollover', 'live_tasks_use_autonomous_budget']

            await op('task', task_id='complex', prompt='[E2E_COMPLEX] Research with saved evidence.', complex=True)
            complex_task = await task_done('complex')
            assert memory['id'] in complex_task['evidenceIds']
            assert complex_task['result']['citations'][0]['url'] == 'https://example.org/offline-evidence'
            await wait_for(lambda: bool(delivered(socket, 'complex')), 'Pi evidence delivery')
            requests = [item['body'] for item in audit(fetch_log) if item['kind'] == 'fetch']
            synthesis = [body for body in requests if body.get('stream')]
            assert len(synthesis) == 3, synthesis
            assert any('E2E saved blue lantern' in json.dumps(body['input']) for body in synthesis)
            assert all({tool['name'] for tool in body.get('tools', [])} <= {'research', 'memory_read'} for body in synthesis)
            passed.append('real_pi_agent_memory_tool_nested_search_and_synthesis')

            # Cancellation and revision must stop an actual in-flight mocked HTTP request.
            before = len(audit(fetch_log))
            await op('task', task_id='revised', prompt='[E2E_SLOW] Obsolete answer')
            await wait_for(lambda: len(audit(fetch_log)) > before, 'revision request in flight')
            await op('revise', task_id='revised', expected_revision=1, prompt='E2E corrected answer')
            changed = await task_done('revised', revision=2)
            assert changed['result']['text'] == 'E2E evidence: E2E corrected answer'
            await wait_for(lambda: bool(delivered(socket, 'revised')), 'revised result delivered')
            assert [v['provenance'] for v in delivered(socket, 'revised')] == ['cognition:revised:2']
            before = len(audit(fetch_log))
            await op('task', task_id='cancelled', prompt='[E2E_SLOW] Cancel this answer')
            await wait_for(lambda: len(audit(fetch_log)) > before, 'cancel request in flight')
            await op('cancel', task_id='cancelled', expected_revision=1)
            await task_done('cancelled', 'cancelled', revision=2)
            assert not delivered(socket, 'cancelled')
            assert sum(item['kind'] == 'aborted' for item in audit(fetch_log)) >= 2
            passed += ['inflight_revision_aborts_obsolete_result', 'inflight_cancellation']

            # Forget reaches actual Gemini idle rollover and tombstones dependent cognition.
            old_provider, old_epoch = host.provider, host.runtime.snapshot.scope.epoch
            await op('memory_forget', memory_id=memory['id'])
            await wait_for(lambda: host.provider is not old_provider and host.runtime.snapshot.state == State.ENGAGED,
                           'real provider refresh after forgetting')
            assert host.runtime.snapshot.scope.epoch > old_epoch and socket.closed == 1
            await wait_for(lambda: not coordination._memory_stale
                           and (row(database, 'meta', 'contextStale') or {}).get('stale') is False,
                           'exact context revision acknowledged')
            assert row(database, 'memory', memory['id']) is None
            forgotten = row(database, 'task', 'complex')
            assert forgotten['status'] == 'forgotten' and forgotten['prompt'] == '' and forgotten['result'] is None
            assert not delivered(sockets[-1])
            passed.append('memory_forget_lineage_and_real_live_epoch_refresh')

            # Python's existing private control routing reaches the same durable Node task service.
            response = await host.handle({'id': 'python-durable-task', 'command': 'task', 'task_id': 'sleeping',
                                          'prompt': '[E2E_SLOW] Finish quietly during sleep',
                                          'expected_epoch': host.runtime.snapshot.scope.epoch})
            assert response['accepted'], response
            await op('sleep', expected_epoch=host.runtime.snapshot.scope.epoch)
            await wait_for(lambda: host.runtime.snapshot.state == State.ASLEEP, 'sleep closes Live')
            await task_done('sleeping')
            count = len(sockets)
            assert all(item.closed == 1 for item in sockets)
            await wait_for(lambda: (row(database, 'delivery', 'sleeping:1') or {}).get('status') == 'returned',
                           'retained sleep result')
            assert row(database, 'delivery', 'sleeping:1')['result']['accepted'] is False
            passed += ['python_control_cognition_route', 'research_survives_explicit_sleep_without_live']

            generation, process = coordination.policy.generation, coordination._process
            process.kill()  # Only the test's own child, with no real provider or robot access.
            await process.wait()
            await wait_for(lambda: coordination.policy.healthy and coordination.policy.generation > generation,
                           'coordinator recovery', timeout=15)
            assert host.runtime.snapshot.state == State.ASLEEP and len(sockets) == count
            assert (await op('tasks'))['total'] >= 3
            assert row(database, 'task', 'sleeping')['status'] == 'completed'
            assert row(database, 'task', 'revised')['revision'] == 2
            passed.append('node_crash_recovery_keeps_durable_tasks_and_sleep')

            socket = await wake('wake after durable task completion')
            idle(socket)
            await asyncio.sleep(.4)
            assert not delivered(socket), 'Old completed tasks were replayed into a new conversation'
            passed.append('no_old_result_replay_on_wake')
            await op('full_stop')
            assert coordination.stop_requested.is_set()
        assert coordination._process.returncode is not None and not coordination.path.exists()
        assert all(item.closed == 1 for item in sockets)
        events = audit(fetch_log)
        assert not any(item['kind'] == 'forbidden_network' for item in events)
        passed.append('full_stop_and_owned_resource_cleanup')
        return {'passed': passed, 'scenario_count': len(passed), 'seconds': round(time.monotonic()-started, 3),
                'mocked_responses_requests': sum(item['kind'] == 'fetch' for item in events),
                'real_components': ['LoopyHost', 'GeminiProvider', 'Python/Node private Unix framing', 'Node main',
                                    'Chord services', 'SQLite worker', 'research worker', 'Pi Agent', 'OpenAI SDK'],
                'fake_components': ['audio device', 'motion device (writer never started)', 'Gemini transport',
                                    'Responses fetch transport (JSON and SSE)'],
                'internet_transport_blocked': True, 'robot_or_cloud_contact': False, 'physical_acceptance': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    arguments = parser.parse_args()
    result = asyncio.run(run())
    encoded = json.dumps(result, indent=2)+'\n'
    if arguments.output:
        arguments.output.write_text(encoded)
    print(encoded, end='')

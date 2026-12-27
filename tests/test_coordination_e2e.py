"""Cross-language integration; requires the separately built optional coordinator."""
import shutil
from pathlib import Path

import pytest

from tools.evaluation.coordination_e2e import run

pytestmark = pytest.mark.skipif(
    shutil.which('node') is None
    or not (Path(__file__).resolve().parents[1]/'coordinator/dist/main.js').exists(),
    reason="Build the optional Node coordinator before running its process integration tests",
)


async def test_real_host_node_sqlite_and_pi_with_offline_provider_transports():
    result = await run()
    assert result['internet_transport_blocked']
    assert result['robot_or_cloud_contact'] is False
    assert result['physical_acceptance'] is False
    assert 'live_tool_revision_uses_acknowledged_revision' in result['passed']
    assert 'memory_forget_lineage_and_real_live_epoch_refresh' in result['passed']
    assert 'node_crash_recovery_keeps_durable_tasks_and_sleep' in result['passed']


async def test_terminal_activity_history_survives_a_real_host_restart(tmp_path):
    from tools.evaluation.coordination_e2e import row, runtime, wait_for
    tmp_path.chmod(0o700)
    async with runtime(tmp_path) as (host, sockets):
        await wait_for(lambda: host.coordination.policy.healthy and host.activities.ready, 'initial activity recovery')
        for n in range(80):
            activity = host.activities.start(f'cancelled-{n}', 'Synthetic old purpose')
            host.activities.operation({'operation_id': f'cancel-{n}', 'operation': 'CANCEL',
                                       'activity_id': activity.id, 'expected_revision': activity.revision})
        await wait_for(lambda: (row(tmp_path/'state.sqlite', 'activity', 'cancelled-79') or {}).get('status') == 'cancelled',
                       'durable cancellation history')
        assert not sockets  # Recovery and journaling do not open a Live session.
    async with runtime(tmp_path) as (host, sockets):
        await wait_for(lambda: host.coordination.policy.healthy and host.activities.ready, 'paged activity recovery')
        assert len(host.activities.items) == 80
        result = host.on_tool('start_activity', {'activity_id': 'cancelled-79', 'purpose': 'Synthetic old purpose'}, 'retry')
        assert not result['accepted'] and 'terminal' in result['reason']
        assert host.activities.items['cancelled-79'].status == 'cancelled'
        assert not sockets


async def test_selected_media_survives_restart_and_forget_removes_owned_bytes(tmp_path):
    import sqlite3

    from tools.evaluation.coordination_e2e import operator, row, runtime, wait_for
    tmp_path.chmod(0o700)
    inbox = tmp_path/'media-inbox'
    inbox.mkdir(mode=0o700)
    name = 'd'*32 + '.media'
    selected = inbox/name
    selected.write_bytes(b'synthetic selected image, no provider transport')
    selected.chmod(0o600)
    async with runtime(tmp_path) as (host, sockets):
        await wait_for(lambda: host.coordination.policy.healthy, 'media handshake')
        saved = await operator(host.coordination.console_path, 'memory_add', text='synthetic blue lantern',
                               media=[{'file': name, 'mimeType': 'image/png', 'capturedAt': 1234}])
        assert saved['ok'] and saved['result']['status'] == 'committed'
        memory_id = saved['result']['id']
        asset_id = row(tmp_path/'state.sqlite', 'memory', memory_id)['media'][0]['id']
        assert not selected.exists() and not sockets
    async with runtime(tmp_path) as (host, sockets):
        await wait_for(lambda: host.coordination.policy.healthy, 'media restart')
        recalled = await operator(host.coordination.console_path, 'memory_recall', query='lantern')
        assert recalled['result']['matches'][0]['media'][0]['id'] == asset_id
        assert recalled['result']['semantic']['available'] is False
        forgotten = await operator(host.coordination.console_path, 'memory_forget', memory_id=memory_id)
        assert forgotten['result']['status'] == 'committed'
        with sqlite3.connect(tmp_path/'state.sqlite') as db:
            assert db.execute('SELECT data FROM assets WHERE id=?', (asset_id,)).fetchone() is None
        assert not sockets


async def test_usage_watermark_reconstructs_from_acknowledged_chord_history(tmp_path):
    from types import SimpleNamespace

    from loopy.runtime.runtime import State
    from tests.test_live_history_integration import exchange, history_text
    from tools.evaluation.coordination_e2e import runtime, wait_for

    async with runtime(tmp_path) as (host, sockets):
        await wait_for(lambda: host.coordination.policy.healthy, 'coordinator handshake')
        await host._wake_hit(None)
        await wait_for(lambda: host.runtime.snapshot.state == State.ENGAGED and host.provider.ready, 'wake')
        await exchange(SimpleNamespace(host=host, sockets=sockets), 'It is the blue cup.', 'I see the blue cup.')
        sockets[0].push({'usageMetadata': {'promptTokenCount': host.provider.config.compression_checkpoint_tokens}})
        await wait_for(lambda: (host.history_status()['last_handoff'] or {}).get('result') == 'activated', 'automatic handoff')
        assert len(sockets) == 2
        handoff = host.history_status()['last_handoff']
        assert handoff['reason'] == 'watermark'
        assert 0 < handoff['final_m'] <= host.continuity.acknowledged_cursor
        assert 'It is the blue cup.' in history_text(sockets[1])

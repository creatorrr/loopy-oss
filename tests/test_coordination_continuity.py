import asyncio
from types import SimpleNamespace

import pytest

from loopy.coordination.coordination import Coordination
from loopy.coordination.coordination_protocol import encode, read_message


def bridge():
    return Coordination(SimpleNamespace(), launch=False)


@pytest.mark.asyncio
async def test_unavailable_and_timed_out_source_never_acknowledged():
    coord = bridge()
    assert (await coord.continuity_append({'cursor': 1}))['accepted'] is False
    coord._writer = SimpleNamespace(is_closing=lambda: False)
    coord._send = lambda *args, **kwargs: True
    result = await coord.continuity_request('append', {'event': {'cursor': 1}}, timeout=.001)
    assert result == {'accepted': False, 'reason': 'continuity_outcome_unknown'}
    assert not coord._continuity_pending
    assert coord._continuity_ack == {}


@pytest.mark.asyncio
async def test_bridge_preserves_immutable_event_and_waits_for_matching_ack():
    coord = bridge()
    coord._writer = SimpleNamespace(is_closing=lambda: False)
    sent = []

    def send(kind, payload):
        sent.append((kind, payload))
        future = coord._continuity_pending[payload['request_id']]
        asyncio.get_running_loop().call_soon(future.set_result, {'acknowledged_cursor': 1})
        return True

    coord._send = send
    event = {'conversation_id': 'c', 'cursor': 1, 'payload': {'text': 'exact source'}}
    assert await coord.continuity_append(event) == {'acknowledged_cursor': 1}
    assert sent[0][0] == 'continuity'
    assert sent[0][1]['event'] == event
    assert sent[0][1]['operation'] == 'append'
    assert not coord._continuity_pending


@pytest.mark.asyncio
async def test_disconnect_releases_waiter_without_inventing_ack():
    coord = bridge()
    coord._writer = SimpleNamespace(is_closing=lambda: False, close=lambda: None)
    coord._send = lambda *args, **kwargs: True
    request = asyncio.create_task(coord.continuity_request('end', {'conversation_id': 'c'}))
    await asyncio.sleep(0)
    coord.disconnect('test')
    assert (await request)['accepted'] is False
    assert not coord._continuity_pending


@pytest.mark.asyncio
async def test_private_socket_roundtrip_acknowledges_only_matching_durable_response(tmp_path):
    from tests.test_coordination import fake_host
    host, _ = fake_host()
    coord = Coordination(host, path=tmp_path / 'continuity.sock', launch=False)
    await coord.start()
    reader, writer = await asyncio.open_unix_connection(coord.path)
    writer.write(encode({'version': 1, 'kind': 'hello', 'id': 'hello', 'boot': '',
                         'generation': 0, 'sequence': 0, 'payload': {'instance': 'test'}}))
    welcome = await asyncio.wait_for(read_message(reader), 1)
    assert welcome['kind'] == 'welcome'
    event = {'version': 1, 'conversation_id': 'c', 'cursor': 1, 'event_id': 'c:1',
             'kind': 'transcript_final', 'payload': {'role': 'user', 'text': 'exact'}}
    request = asyncio.create_task(coord.continuity_append(event))
    try:
        async with asyncio.timeout(1):
            while True:
                message = await read_message(reader)
                if message['kind'] == 'continuity':
                    break
        assert message['payload']['event'] == event
        ack = {'conversation_id': 'c', 'acknowledged_cursor': 1, 'contiguous_cursor': 1,
               'revision': 0, 'incomplete': False}
        writer.write(encode({'version': 1, 'kind': 'continuity_ack', 'id': 'ack',
                             'boot': coord.boot, 'generation': coord.policy.generation,
                             'sequence': 1, 'payload': {'request_id': message['payload']['request_id'],
                                                       'result': ack}}))
        assert await asyncio.wait_for(request, 1) == ack
        assert coord._continuity_ack == ack
    finally:
        writer.close()
        await writer.wait_closed()
        await coord.close()

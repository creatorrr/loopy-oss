"""Whatever goes wrong with the notebook, it is back within seconds and nothing said meanwhile is missing. No robot and no network."""
import asyncio
import json
import logging
import math
import os
import shutil
import signal
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from loopy.coordination.coordination import Coordination
from loopy.recording.continuity import ContinuityRecorder
from tests.test_coordination import Clock, fake_host
from tools.evaluation.coordination_e2e import row, runtime, wait_for

real = pytest.mark.skipif(shutil.which('node') is None or not (Path(__file__).resolve().parents[1]/'coordinator/dist/main.js').exists(),
                          reason='Build the optional Node coordinator first')


def linked(host, **options):
    """With a peer that takes everything."""
    coord, sent, closed = Coordination(host, launch=False, **options), [], []

    async def drain(): pass
    coord._writer = SimpleNamespace(is_closing=lambda: bool(closed), close=lambda: closed.append(True), write=sent.append, drain=drain)
    coord.policy.connect()
    return coord, sent, closed


async def running(coord, seconds=.4):
    task = asyncio.create_task(coord._run())
    await asyncio.sleep(seconds)
    alive = not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return alive


async def test_a_number_without_a_word_in_json_costs_that_number_and_nothing_else(caplog):
    host, _ = fake_host()
    host.status = lambda: {'state': 'asleep', 'voices': [{'name': 'Ada', 'matched_at': -math.inf}], 'odd': object()}
    coord, sent, closed = linked(host)
    assert await running(coord) and not closed
    told = [json.loads(p[4:]) for p in sent]
    status = [m['payload']['value'] for m in told if m['kind'] == 'telemetry']
    assert len(status) >= 2 and status[0] == {'state': 'asleep', 'voices': [{'name': 'Ada', 'matched_at': None}], 'odd': None}
    assert [r.getMessage().split(',')[0] for r in caplog.records] == ['The notebook is not told status.voices[0].matched_at', 'The notebook is not told status.odd']  # once
    coord.event('observation', score=math.nan)  # nor does whoever tells it something get to feel it
    assert coord._spool[-1]['score'] is None


async def test_what_fails_beside_the_link_does_not_end_it(caplog):
    host, _ = fake_host()
    coord, sent, closed = linked(host)

    def wrong(): raise RuntimeError('something said in the room')
    coord._drain_cognitive_cues = host.status = wrong
    assert await running(coord) and not closed
    kinds = [json.loads(p[4:])['kind'] for p in sent]
    assert kinds.count('heartbeat') >= 2 and 'event' in kinds
    assert len(caplog.records) == 2 and 'said' not in caplog.text


def test_a_message_that_cannot_be_sent_is_left_out_and_the_next_one_leaves_no_gap():
    host, _ = fake_host()
    coord, _, closed = linked(host)
    assert not coord._send('event', {'text': 'x' * 70_000}) and not coord._send('event', {}, ident='x' * 200) and not closed
    assert coord._send('event', {'text': 'short'})
    assert json.loads(coord._control[-1][4:])['sequence'] == 1


def test_the_first_reason_stays():
    host, _ = fake_host()
    coord, _, _ = linked(host)
    coord.disconnect('peer_backpressure')
    coord.disconnect('peer_closed')  # what the reader makes of a link that was closed from here
    assert coord.last_fault == coord.policy.status()['reason'] == 'peer_backpressure'


async def test_after_three_starts_in_a_minute_it_waits_and_then_goes_on(tmp_path, monkeypatch):
    host, _ = fake_host()
    clock = Clock()
    coord = Coordination(host, database=tmp_path/'db'/'state.sqlite', clock=clock)
    starts = []

    async def spawn(*args, **kwargs):
        starts.append(clock.now)
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    for _ in range(700):
        await coord._watch_process()
        clock.step(.1)
        if len(starts) == 3 and clock.now > starts[-1] + 2:
            assert coord.status()['restart_exhausted']
    assert [round(s - starts[0]) for s in starts] == [0, 1, 2, 60, 61, 62]


@real
@pytest.mark.parametrize('how', ['closed', 'killed', 'stuck'])
async def test_it_comes_back_and_knows_what_was_said_meanwhile(tmp_path, caplog, how):
    caplog.set_level(logging.INFO, 'loopy.coordination')
    tmp_path.chmod(0o700)
    async with runtime(tmp_path) as (host, _):
        coord = host.coordination
        await wait_for(lambda: coord.policy.healthy, 'first handshake')
        first = coord._process.pid
        before = coord.event('observation', kind='user_text', text='before')
        if how == 'closed':
            coord.disconnect('peer_backpressure')
        else:
            os.kill(first, signal.SIGKILL if how == 'killed' else signal.SIGSTOP)
        await wait_for(lambda: not coord.policy.connected, 'the loss')
        meanwhile = coord.event('observation', kind='user_text', text='meanwhile')
        await wait_for(lambda: coord.policy.healthy, 'the way back', timeout=14)
        assert coord._process.pid != first and coord.policy.generation == 2 and coord.last_fault is None
        for ident in (before, meanwhile):
            await wait_for(lambda ident=ident: row(tmp_path/'state.sqlite', 'evidence', 'observation:' + ident), 'what was said')
        said = [r.getMessage() for r in caplog.records]
        assert len(said) == (3 if how == 'stuck' else 2) and 'is closed' in said[0] and 'is back after' in said[-1]
    log = (tmp_path/'coordinator.log').read_text()
    assert log.count('Closing: ') == (2 if how == 'closed' else 1) and 'Closing: the app' in log


@real
async def test_a_bad_event_is_left_out_by_itself_and_the_log_says_so(tmp_path):
    tmp_path.chmod(0o700)
    async with runtime(tmp_path) as (host, _):
        coord = host.coordination
        await wait_for(lambda: coord.policy.healthy, 'handshake')
        coord.event('observation', kind='user_text', text='private words', evidenceIds=[{'not': 'an id'}])
        good = coord.event('observation', kind='user_text', text='the next one')
        await wait_for(lambda: row(tmp_path/'state.sqlite', 'evidence', 'observation:' + good), 'the next event')
        assert coord.policy.healthy and coord.policy.generation == 1
        log = (tmp_path/'coordinator.log').read_text()
        assert 'An event is left out: ' in log and 'private' not in log
        with sqlite3.connect(f'file:{tmp_path}/state.sqlite?mode=ro', uri=True) as db:
            assert not db.execute("SELECT 1 FROM events WHERE data LIKE '%private words%'").fetchone()


async def test_what_is_said_while_the_store_is_away_is_stored_later_however_many_pictures_come(tmp_path):
    """Without a limit the pictures fill the queue ten seconds after the loss."""
    away, stored = [True], []

    async def persist(event):
        if away[0]:
            return {'accepted': False, 'reason': 'continuity_unavailable'}
        stored.append(event)
        return {'acknowledged_cursor': event['cursor'], 'revision': 1}
    recorder = ContinuityRecorder(media_root=tmp_path/'media', persist=persist)
    for n in range(60):
        recorder.offer_media(bytes([n]) * 200_000, captured_at=float(n), frame_id=n)
        assert recorder.record_text('user', f'line {n}', utterance=f'u:{n}', final=True)
        await asyncio.sleep(0)
    status = recorder.status()
    assert not status['gaps'] and not status['discarded_events'] and status['left_out_pictures'] > 40
    away[0] = False
    await recorder.flush()
    assert [e['payload']['text'] for e in stored if e['kind'] == 'transcript_final'] == [f'line {n}' for n in range(60)]
    assert recorder.status()['reason'] is None and recorder.acknowledged_cursor == recorder.cursor

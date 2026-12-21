#!/usr/bin/env python3
"""Capture/replay ordered behavior observations, without opening robot devices.

Raw transcripts and API responses belong outside Git. Replay uses the production
controller with an immediate, simulated writer: its reactions are policy evidence,
not measured motion. SDK enqueue timestamps supply recorded audio opportunities.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.behavior.behavior import (  # noqa: E402
    BehaviorController,
    CelerisReadGate,
    DeltaReadBroker,
    celeris_read_prompt,
    parse_interpretation,
    read_state,
)
from loopy.behavior.behavior_calibration import schema_sha256  # noqa: E402
from loopy.motion.expression import Expression  # noqa: E402
from loopy.runtime.runtime import Scope, State  # noqa: E402


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def extract(path):
    """Use recorded host observations, never reconstruct sentence boundaries."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    events, active_users, counter, seen_audio = [], {}, 0, set()
    for row in rows:
        payload = row.get('payload', {})
        if row.get('clock_id') != 'host_monotonic':
            continue
        episode = row['episode_id']
        if row['event_type'] == 'receipt':
            kind = payload.get('kind')
            if kind not in ('user_text', 'assistant_text', 'interrupted'):
                continue
            at = payload.get('provider_at_ms', row['t_ms']) / 1000
            scope = ':'.join(episode.split(':')[:2])
            if kind == 'interrupted':
                events.append({'kind': 'interrupt', 'at': at, 'scope': scope})
                active_users.clear()
                continue
            if 'text' not in payload:
                raise ValueError('Recording omitted transcript text; cannot calibrate this file')
            if kind == 'user_text':
                if scope not in active_users:
                    counter += 1
                    active_users[scope] = f'{scope}:u:{counter}'
                utterance = active_users[scope]
                if not payload['provisional']:
                    active_users.pop(scope)
            else:
                utterance = episode
            events.append({'kind': 'text', 'at': at, 'scope': scope,
                           'utterance': utterance, 'role': kind.split('_')[0],
                           'text': payload['text'], 'provisional': payload['provisional'],
                           'holding': payload.get('holding', False)})
        elif row['event_type'] == 'sdk_enqueue' and payload.get('utterance'):
            at = payload['predicted_audible_ms']/1000
            utterance = payload['utterance']
            # Keep spans as well as onset. Predicted audibility excludes device latency.
            events.append({'kind': 'audio', 'at': at, 'utterance': utterance,
                           'end': at + payload['duration_ms']/1000,
                           'onset': utterance not in seen_audio})
            seen_audio.add(utterance)
    events.sort(key=lambda row: row['at'])
    if not events:
        raise ValueError('No recorded observations')
    start = events[0]['at']
    for index, event in enumerate(events):
        event['at'] -= start
        if 'end' in event:
            event['end'] -= start
        event['id'] = f'e{index:05d}'
    return {'version': 1, 'source_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'source': str(path), 'events': events, 'labels': {}}


class Authority:
    def __init__(self, clock):
        self.clock, self.revoked = clock, set()
        self.snapshot = SimpleNamespace(scope=Scope(1, 0), state=State.ENGAGED)

    def is_current(self, scope):
        return scope == self.snapshot.scope

    def permits(self, effect):
        return self.is_current(effect.scope) and effect.id not in self.revoked and effect.expires_at > self.clock()

    def revoke_effect(self, ident):
        self.revoked.add(ident)


class Replay:
    def __init__(self, gate, events=()):
        self.now = 100.
        self.authority = Authority(lambda: self.now)
        self.output = SimpleNamespace(motion_ready=True, speech_pending=False, speech_audible=False,
                                      motion=self.motion)
        self.controller = BehaviorController(self.authority, self.output, Expression(), mode='on',
                                             clock=lambda: self.now, gate=gate, stream_deltas=True)
        self.audio_until = 0.
        self.scope = None
        self.revoked_audio_scopes = set()
        self.evidence = {}
        self.reactions = []
        self.audio_ends = {}
        for event in events:
            if event['kind'] == 'audio':
                self.audio_ends[event['utterance']] = max(event['end'], self.audio_ends.get(event['utterance'], 0.))

    def motion(self, effect, **kwargs):
        # Immediate simulated start. Never connect an SDK here.
        request = self.controller.requests[effect.id]
        self.reactions.append({'utterance': request.utterance, 'name': request.name,
                               'at': self.now-100., 'evidence': request.evidence})
        self.controller.started(effect, self.now)
        return 'Queued in offline replay'

    def tick(self, at):
        self.now = 100. + at
        self.output.speech_audible = self.output.speech_pending = self.now < self.audio_until
        self.controller.tick()

    def feed(self, event):
        self.tick(event['at'])
        if 'scope' in event and event['scope'] != self.scope:
            self.scope = event['scope']
            self.authority.snapshot.scope = Scope(self.authority.snapshot.scope.epoch + 1, 0)
            self.controller.tick()
        if event['kind'] == 'interrupt':
            self.revoked_audio_scopes.add(event['scope'])
            self.authority.snapshot.scope = Scope(self.authority.snapshot.scope.epoch, 1)
            self.controller.tick()
            self.audio_until = 0.
        elif event['kind'] == 'audio':
            audio_scope = ':'.join(event['utterance'].split(':')[:2])
            if audio_scope in self.revoked_audio_scopes or (self.scope is not None and audio_scope != self.scope):
                return
            self.audio_until = max(self.audio_until, 100. + event['end'])
            self.output.speech_audible = self.output.speech_pending = True
            if event['onset']:
                self.controller.opportunity('onset', event['utterance'], ttl=1.2)
        elif event['kind'] == 'text':
            item = self.controller.observe(event['role'], event['text'], utterance=event['utterance'],
                                           provisional=event['provisional'], holding=event['holding'],
                                           ttl=8. if event['role'] == 'assistant' else 3.)
            self.evidence[event['id']] = item
            if not event['provisional'] and not event['holding']:
                if event['role'] == 'user':
                    self.controller.opportunity('listening', event['utterance'], ttl=2.)
                else:
                    # The host emits end when scheduled playback has drained.
                    self.controller.opportunity('end', event['utterance'],
                                                at=max(self.now, 100.+self.audio_ends.get(event['utterance'], 0.)), ttl=2.)
        self.controller.tick()


async def capture(fixture, client, *, idle_cap=3., schema_digest=None):
    """Preserve bursts/queue limits; shorten only idle gaps longer than timeout."""
    if idle_cap < 2.:
        raise ValueError('Idle cap must exceed the 1.5 s read timeout')
    replay = Replay(CelerisReadGate(), fixture['events'])
    rows, event_by_evidence = {}, {}
    offset, start = 100., time.monotonic()

    def clock():
        return offset + time.monotonic() - start

    async def read(item):
        key = event_by_evidence[item.id]
        row = rows[key]
        row.update(status='sent', sent_at=clock()-100.)
        try:
            context, questions = celeris_read_prompt(item.role)
            row['response'] = await client.ask(read_state(item, conversational=True), questions, context=context)
            row['status'] = 'complete'
        except asyncio.CancelledError:
            row['status'] = 'cancelled_or_timeout'
            raise
        except Exception as exc:
            row['status'] = type(exc).__name__
        finally:
            row['completed_at'] = clock()-100.
        return None

    # Observe first, then submit explicitly, so capture IDs cannot race assignment.
    broker = DeltaReadBroker(read, lambda *_: None, clock=clock)
    previous_at = 0.
    try:
        for event in fixture['events']:
            gap = event['at'] - previous_at
            if gap > idle_cap:
                await asyncio.sleep(idle_cap)
                offset += gap-idle_cap
            delay = 100. + event['at'] - clock()
            if delay > 0:
                await asyncio.sleep(delay)
            old_scope = replay.authority.snapshot.scope
            replay.feed(event)
            if old_scope != replay.authority.snapshot.scope or event['kind'] == 'interrupt':
                broker.invalidate()
            if event['kind'] == 'text' and not event['holding']:
                item = replay.evidence[event['id']]
                event_by_evidence[item.id] = event['id']
                rows[event['id']] = {'status': 'not_sent', 'state_sha256': digest(read_state(item, conversational=True))}
                broker.submit(item)
            previous_at = event['at']
            await asyncio.sleep(0)
        if broker.tasks:
            await asyncio.gather(*tuple(broker.tasks), return_exceptions=True)
        return {'version': 1, 'schema_sha256': schema_digest or schema_sha256(provider='celeris_decisions'),
                'fixture_sha256': digest(fixture['events']), 'idle_cap_s': idle_cap,
                'submitted': broker.submitted, 'sent': broker.sent, 'dropped': broker.dropped,
                'rows': rows}
    finally:
        await broker.close()


def replay(fixture, captured, gate, *, expected_schema=None):
    """An archival comparison must explicitly identify its frozen schema hash."""
    if captured['schema_sha256'] != (expected_schema or schema_sha256(provider='celeris_decisions')):
        raise ValueError('Captured responses use a different schema')
    if captured['fixture_sha256'] != digest(fixture['events']):
        raise ValueError('Capture does not match the frozen transcript stream')
    observed = {e['utterance'] for e in fixture['events'] if e['kind'] == 'text' and e['text'].strip()}
    if observed - fixture['labels'].keys() - fixture.get('excluded_utterances', {}).keys():
        raise ValueError('Every nonempty utterance needs a label or an explicit exclusion')
    run = Replay(gate, fixture['events'])
    timeline = [(event['at'], 0, event) for event in fixture['events']]
    timeline += [(row['completed_at'], 1, (key, row)) for key, row in captured['rows'].items()
                 if row['status'] == 'complete']
    for at, kind, event in sorted(timeline, key=lambda item: item[:2]):
        # Production ticks at 50 Hz. Tick through empty spans for expiry/cooldown.
        while run.now-100. + .02 < at:
            run.tick(run.now-100. + .02)
        if kind == 0:
            run.feed(event)
        else:
            key, row = event
            run.tick(at)
            item = run.evidence[key]
            if row['state_sha256'] != digest(read_state(item, conversational=True)):
                raise ValueError('Replay context differs from captured model input')
            result = parse_interpretation(item, row.get('response'), completed_at=run.now)
            run.controller._read_done(item, result)
            run.controller.tick()
    # A final text read may arrive before the last scheduled audio sample.
    # Let its end opportunity open even if no later transcript packet exists.
    until = max([run.now + 2., *(op.opens_at + .02 for op in run.controller.opportunities.values())])
    while run.now < until:
        run.tick(min(run.now + .02, until)-100.)
    labels = fixture['labels']
    scored = []
    for utterance, label in labels.items():
        reactions = [r for r in run.reactions if r['utterance'] == utterance]
        windows = label['windows']
        supported = [w['from'] for w in windows if w['allowed']]
        first_supported = min(supported, default=math.inf)
        good, wrong, premature = [], [], []
        for reaction in reactions:
            allowed = {name for w in windows if w['from'] <= reaction['at'] < w.get('until', math.inf)
                       for name in w['allowed']}
            (good if reaction['name'] in allowed else wrong).append(reaction)
            if supported and reaction['at'] < first_supported:
                premature.append(reaction)
        latency = min((r['at'] for r in good), default=math.inf) - first_supported if supported else None
        scored.append({'id': utterance, 'role': label['role'], 'eligible': bool(supported),
                       'fired': bool(reactions), 'wrong': bool(wrong), 'premature': bool(premature),
                       'covered': bool(good), 'timely': bool(good) and latency <= label.get('deadline_s', 1.5),
                       'latency_s': latency if good else None, 'reactions': reactions})
    return scored


def summarize(rows):
    eligible = [row for row in rows if row['eligible']]
    negative = [row for row in rows if not row['eligible']]
    fired = [row for row in rows if row['fired']]
    latency = sorted(row['latency_s'] for row in rows if row['latency_s'] is not None)
    return {'utterances': len(rows), 'eligible': len(eligible), 'negative': len(negative),
            'fired': len(fired), 'wrong': sum(row['wrong'] for row in rows),
            'premature': sum(row['premature'] for row in rows),
            'false_positive': sum(row['fired'] for row in negative),
            'missed': sum(not row['covered'] for row in eligible),
            'timely': sum(row['timely'] for row in eligible),
            'precision': sum(not row['wrong'] for row in fired)/len(fired) if fired else None,
            'coverage': sum(row['covered'] for row in eligible)/len(eligible) if eligible else None,
            'p50_reaction_s': statistics.median(latency) if latency else None,
            'p95_reaction_s': latency[min(len(latency)-1, int(.95*len(latency)))] if latency else None}


async def main(args):
    if args.command == 'extract':
        value = extract(args.source)
    else:
        fixture = json.loads(args.fixture.read_text())
        if args.command == 'capture':
            from dotenv import dotenv_values

            from loopy.providers.decisions import CelerisDecisionsClient
            key = dotenv_values(ROOT/'.env').get('CELERIS_API_KEY')
            if not key:
                raise RuntimeError('CELERIS_API_KEY is required')
            client = CelerisDecisionsClient(key, timeout=1.5)
            try:
                value = await capture(fixture, client)
            finally:
                await client.close()
        else:
            captured = json.loads(args.capture.read_text())
            gate = CelerisReadGate(act_floor=args.act_floor, addressed_probability=args.addressed_probability)
            rows = replay(fixture, captured, gate, expected_schema=args.expected_schema)
            value = {'gate': asdict(gate), 'summary': summarize(rows), 'rows': rows,
                     'hardware_acceptance': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2)+'\n')
    print(json.dumps(value.get('summary', {'events': len(value.get('events', [])),
                                          'sent': value.get('sent'), 'dropped': value.get('dropped')})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('extract', 'capture', 'replay'):
        command = commands.add_parser(name)
        command.add_argument('--output', type=Path, required=True)
        if name == 'extract':
            command.add_argument('--source', type=Path, required=True)
        else:
            command.add_argument('--fixture', type=Path, required=True)
        if name == 'replay':
            command.add_argument('--capture', type=Path, required=True)
            command.add_argument('--act-floor', type=float, default=.45)
            command.add_argument('--addressed-probability', type=float, default=.65)
            command.add_argument('--expected-schema', help='Explicit frozen schema hash for an archival replay')
    asyncio.run(main(parser.parse_args()))

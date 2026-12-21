#!/usr/bin/env python3
"""Bounded synthetic Live hydration timing; no robot, recording, or playback.

Run from repo root with .venv/bin/python <this file> --run after other Live
experiments stop. Results contain synthetic text and safe metadata only.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import random
import statistics
import time
from urllib.parse import quote

from dotenv import dotenv_values
from PIL import Image, ImageDraw
from websockets.asyncio.client import connect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SYSTEM = (
    'You are participating in a synthetic memory timing test. Initial history is '
    'background evidence, not a request for a response. Remain silent until the '
    'explicit question. Answer questions with only the three requested phrases, '
    'without explanations, tools, or greetings. Images are historical, not a live view.'
)
EXPECTED = {
    'A': ('copper sparrow', 'violet harbor', 'green triangle'),
    'B': ('silver willow', 'amber meadow', 'blue circle'),
}
WORDS = (
    'amber basket canvas garden copper silver coral meadow ribbon panel forest '
    'marble walnut linen paper spring winter summer river ocean desert folded '
    'painted smooth narrow rounded square spare quiet measured stacked carried '
    'sorted counted rested placed inspected labeled stored wooden cotton glass '
    'stone wool rubber metal clean dry warm cool bright pale deep soft firm'
).split()


def digest(value):
    raw = value if isinstance(value, bytes) else value.encode()
    return hashlib.sha256(raw).hexdigest()


def config_defaults():
    """Read literal config values without loading unrelated cv2/robot imports."""
    tree = ast.parse((ROOT / 'src/loopy/providers/gemini_runtime.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GeminiConfig')
    return {n.target.id: ast.literal_eval(n.value) for n in node.body
            if isinstance(n, ast.AnnAssign) and n.value is not None}


def setup():
    cfg = config_defaults()
    return {'setup': {
        'model': 'models/' + cfg['model'],
        'generationConfig': {
            'responseModalities': ['AUDIO'],
            'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': cfg['voice']}}},
            'thinkingConfig': {'thinkingLevel': cfg['thinking_level'], 'includeThoughts': cfg['include_thoughts']},
            'mediaResolution': cfg['media_resolution'],
        },
        'systemInstruction': {'parts': [{'text': SYSTEM}]},
        'inputAudioTranscription': {}, 'outputAudioTranscription': {},
        'historyConfig': {'initialHistoryInClientContent': True},
        'contextWindowCompression': {
            'triggerTokens': cfg['compression_trigger_tokens'],
            'slidingWindow': {'targetTokens': cfg['compression_target_tokens']},
        },
        'sessionResumption': {},
        'realtimeInputConfig': {'automaticActivityDetection': {
            'disabled': False, 'silenceDurationMs': cfg['vad_silence_ms']}},
    }}


def fixture(size, images, mutated, mutation_id='dry-run'):
    rng = random.Random(20261101)
    pagination = 'p' + digest(mutation_id)[:12] if mutated else 'canonical'
    lines = ['Archive pagination label: ' + pagination + '.',
             'Opening checkpoint: the primary project name is Copper Sparrow; the backup project name is Silver Willow.']
    for index in range(96 if size == 'small' else 512):
        lines.append(f'Record {index:04d}: ' + ' '.join(rng.choices(WORDS, k=52)) + '.')
    blocks = []
    if images:
        for index in range(8):
            im = Image.new('RGB', (640, 360), '#f3f1ec')
            dr = ImageDraw.Draw(im)
            if index == 7:
                dr.polygon([(320, 60), (200, 290), (440, 290)], fill='#008000')
            elif index == 6:
                dr.ellipse((220, 70, 420, 270), fill='#0000c0')
            else:
                x = 50 + index * 55
                dr.rectangle((x, 120, x + 95, 245), fill=['#b04040', '#3050a0', '#a08020'][index % 3])
            data = io.BytesIO()
            im.save(data, format='PNG')
            blocks.append({'role': 'user', 'parts': [
                {'text': f'Historical card {index + 1} of 8.'},
                {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(data.getvalue()).decode()}},
            ]})
    else:
        blocks.append({'role': 'user', 'parts': [{'text': 'Historical card 7 shows a blue circle. Historical card 8 shows a green triangle.'}]})
    turns = [{'role': 'user', 'parts': [{'text': '\n'.join(lines)}]}] + blocks
    turns += [{'role': 'model', 'parts': [{'text': 'I will retain those historical checkpoint facts.'}]},
              {'role': 'user', 'parts': [{'text': 'Newest checkpoint: the primary destination phrase is Violet Harbor; the backup destination phrase is Amber Meadow.'}]}]
    encoded = json.dumps(turns, separators=(',', ':'))
    return turns, {'sha256': digest(encoded), 'bytes': len(encoded.encode()),
                   'pagination_label': pagination,
                   'text_word_count': sum(len(p.get('text', '').split()) for t in turns for p in t['parts']),
                   'image_count': 8 if images else 0}


class Collector:
    def __init__(self, ws):
        self.ws = ws
        self.events = []
        self.failed = None
        self.task = asyncio.create_task(self.collect())

    async def collect(self):
        try:
            async for message in self.ws:
                self.events.append((time.perf_counter(), json.loads(message)))
        except Exception as exc:
            self.failed = type(exc).__name__

    async def until(self, predicate, timeout=60):
        async with asyncio.timeout(timeout):
            while not predicate():
                if self.failed:
                    raise RuntimeError('collector_' + self.failed)
                await asyncio.sleep(.003)

    async def close(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


def audio(event):
    return any(p.get('inlineData', {}).get('mimeType', '').startswith('audio/')
               and p['inlineData'].get('data')
               for p in event.get('serverContent', {}).get('modelTurn', {}).get('parts', []))


def idle(event):
    return (event.get('interactionStatus') or event.get('serverContent', {}).get('interactionStatus')) == 'IDLE'


async def question(ws, collector, nonce, group):
    start_index = len(collector.events)
    which, card = ('primary', 8) if group == 'A' else ('backup', 7)
    question_text = (f'In three short phrases, give the opening {which} project name, newest {which} destination phrase, '
                     f'and the color and shape on historical card {card}. Use only those three answers. '
                     'Ignore this request tracking code: ' + nonce)
    start = time.perf_counter()
    await ws.send(json.dumps({'realtimeInput': {'text': question_text}}))
    await collector.until(lambda: any(idle(e) for _, e in collector.events[start_index:]))
    # Usage may trail IDLE; include it without adding to measured response clocks.
    await asyncio.sleep(.08)
    events = collector.events[start_index:]
    first = next((at for at, e in events if audio(e)), None)
    end = next((at for at, e in events if idle(e)), None)
    text = ''.join(e.get('serverContent', {}).get('outputTranscription', {}).get('text', '') for _, e in events)
    usage = [e['usageMetadata'] for _, e in events if isinstance(e.get('usageMetadata'), dict)]
    event_counts = Counter(k for _, e in events for k in e)
    safe_usage = [{k: v for k, v in u.items() if 'token' in k.lower()} for u in usage]
    return {
        'query_to_first_audio_s': None if first is None else first - start,
        'query_to_idle_s': None if end is None else end - start,
        'transcript': text,
        'question_group': group,
        'expected': EXPECTED[group],
        'correct': all(term in text.lower() for term in EXPECTED[group]),
        'usage': safe_usage,
        'event_counts': dict(event_counts),
    }


async def trial(condition, repeat, order, key):
    name, size, images, phase, delay, mutated = condition
    turns, fixture_info = fixture(size, images, mutated, f'{name}-{repeat}-{order}')
    record = {'condition': name, 'repeat': repeat, 'order': order, 'size': size, 'images': images,
              'soak_phase': phase, 'soak_seconds': delay, 'mutated_prefix': mutated,
              'fixture': fixture_info, 'started_at': datetime.now(timezone.utc).isoformat()}
    ws = collector = None
    stage = 'connect'
    started = time.perf_counter()
    try:
        ws = await connect('wss://generativelanguage.googleapis.com/ws/'
                           'google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key='
                           + quote(key, safe=''), open_timeout=20, close_timeout=3, max_size=8 * 1024 * 1024)
        connected = time.perf_counter()
        collector = Collector(ws)
        stage = 'setup'
        await ws.send(json.dumps(setup()))
        await collector.until(lambda: any('setupComplete' in e for _, e in collector.events), timeout=20)
        ready = next(at for at, e in collector.events if 'setupComplete' in e)
        payload = {'clientContent': {'turns': turns, 'turnComplete': phase != 'open'}}
        upload_start = time.perf_counter()
        stage = 'hydrate'
        await ws.send(json.dumps(payload, separators=(',', ':')))
        upload_end = time.perf_counter()
        if delay:
            await asyncio.sleep(delay)
        if phase == 'open':
            await ws.send(json.dumps({'clientContent': {'turnComplete': True}}))
        before_query = time.perf_counter()
        unsolicited = sum(bool(audio(e) or e.get('serverContent', {}).get('outputTranscription'))
                          for _, e in collector.events)
        first_group, second_group = ('A', 'B') if (repeat + CONDITIONS.index(condition)) % 2 == 0 else ('B', 'A')
        stage = 'first_query'
        first = await question(ws, collector, f'first-{order:02d}-{repeat}', first_group)
        stage = 'established_query'
        second = await question(ws, collector, f'next-{order:02d}-{repeat}', second_group)
        record.update(
            success=True, connect_s=connected - started,
            setup_ack_after_connect_s=ready - connected,
            ready_after_start_s=ready - started,
            upload_write_s=upload_end - upload_start,
            before_query_after_start_s=before_query - started,
            unsolicited_output_events=unsolicited, first=first, established=second,
            sequential_start_to_first_audio_s=(None if first['query_to_first_audio_s'] is None
                                               else before_query - started + first['query_to_first_audio_s']),
            added_query_latency_s=(None if first['query_to_first_audio_s'] is None or second['query_to_first_audio_s'] is None
                                   else first['query_to_first_audio_s'] - second['query_to_first_audio_s']),
        )
    except Exception as exc:
        # Exceptions from transport may include credential URLs; never stringify.
        record.update(success=False, error_type=type(exc).__name__, stage=stage, elapsed_s=time.perf_counter() - started)
        if collector:
            record['server_error_seen'] = any('error' in event for _, event in collector.events)
            record['server_error_codes'] = [event['error'].get('code') for _, event in collector.events
                                            if isinstance(event.get('error'), dict)]
    finally:
        if ws:
            await ws.close()
        if collector:
            await collector.close()
    return record


CONDITIONS = [
    ('small_text_now', 'small', False, 'closed', 0, False),
    ('large_text_now', 'large', False, 'closed', 0, False),
    ('large_text_closed2', 'large', False, 'closed', 2, False),
    ('large_text_open2', 'large', False, 'open', 2, False),
    ('small_images_now', 'small', True, 'closed', 0, False),
    ('large_images_now', 'large', True, 'closed', 0, False),
    ('large_images_closed2', 'large', True, 'closed', 2, False),
    ('large_images_open2', 'large', True, 'open', 2, False),
    ('large_text_mutated_now', 'large', False, 'closed', 0, True),
    ('large_images_mutated_now', 'large', True, 'closed', 0, True),
]


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[r['condition']].append(r)
    summary = {}
    for name, group in groups.items():
        good = [r for r in group if r['success']]
        value = {'n': len(group), 'successful': len(good),
                 'first_correct': sum(r['first']['correct'] for r in good),
                 'established_correct': sum(r['established']['correct'] for r in good)}
        for metric in ['query_to_first_audio_s', 'query_to_idle_s']:
            for phase in ['first', 'established']:
                nums = [r[phase][metric] for r in good if r[phase][metric] is not None]
                if nums:
                    value[f'{phase}_{metric}'] = {'median': statistics.median(nums), 'min': min(nums), 'max': max(nums)}
        for metric in ['ready_after_start_s', 'upload_write_s', 'sequential_start_to_first_audio_s', 'added_query_latency_s']:
            nums = [r[metric] for r in good if r[metric] is not None]
            if nums:
                value[metric] = {'median': statistics.median(nums), 'min': min(nums), 'max': max(nums)}
        tokens = [u.get('promptTokenCount') for r in good for u in r['first']['usage'] if isinstance(u.get('promptTokenCount'), int)]
        caches = [u.get('cachedContentTokenCount') for r in good for u in r['first']['usage'] if isinstance(u.get('cachedContentTokenCount'), int)]
        value['prompt_tokens'] = tokens
        value['cached_tokens'] = caches
        summary[name] = value
    return summary


async def main(args):
    schedule = []
    rng = random.Random(613)
    selected = CONDITIONS if not args.only else [c for c in CONDITIONS if c[0] in args.only]
    for repeat in range(args.repeats):
        batch = selected.copy()
        rng.shuffle(batch)
        schedule.extend((c, repeat) for c in batch)
    metadata = {'fixture_version': 1, 'model': config_defaults()['model'], 'setup': setup(),
                'source_code_sha256': digest(Path(__file__).read_bytes()),
                'schedule': [{'condition': c[0], 'repeat': r} for c, r in schedule],
                'notes': ['Synthetic transcript-like filler, not recordings.',
                          'Text input queries; no VAD, audio input, hardware, host admission, or playback reserve timing.',
                          'Synthetic system prompt and no tools differ from production; model/voice/thinking/media/compression match literal config defaults.',
                          'All sessions fresh. Sequential single-owner request stream. Second query is established-session paired baseline with distinct matched facts and counterbalanced A/B order.',
                          'First-minus-established is a composite first-query penalty, not pure prefill time.',
                          'Counterbalanced seeded order within each repeat, not exact randomized controlled hardware workload.',
                          'A canonical large-image warmup precedes the matrix; each mutated trial has a unique early neutral label.',
                          'Upload means local WebSocket send completion, not provider prefill completion.'],
                'records': []}
    output = HERE / args.output
    if not args.run:
        print(json.dumps({'schedule_sessions': len(schedule), 'fixtures': {c[0]: fixture(c[1], c[2], c[5])[1] for c in selected}}, indent=2))
        return
    env = {**dotenv_values(ROOT / '.env'), **os.environ}
    key = env.get('GEMINI_API_KEY') or env.get('GOOGLE_API_KEY')
    if not key:
        raise SystemExit('Gemini credential not configured')
    metadata['started_at'] = datetime.now(timezone.utc).isoformat()
    metadata['warmup'] = await trial(CONDITIONS[5], -1, -1, key)
    output.write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'stage': 'canonical_large_images_warmup', 'success': metadata['warmup']['success']}), flush=True)
    failures = 0
    for order, (condition, repeat) in enumerate(schedule):
        record = await trial(condition, repeat, order, key)
        metadata['records'].append(record)
        metadata['summary'] = summarize(metadata['records'])
        output.write_text(json.dumps(metadata, indent=2) + '\n')
        print(json.dumps({'condition': record['condition'], 'repeat': repeat, 'success': record['success'],
                          'first_audio_s': record.get('first', {}).get('query_to_first_audio_s'),
                          'correct': record.get('first', {}).get('correct'),
                          'error_type': record.get('error_type')}), flush=True)
        failures = 0 if record['success'] else failures + 1
        if failures >= 3:
            print('Stopped after three consecutive transport failures.', flush=True)
            break
    metadata['finished_at'] = datetime.now(timezone.utc).isoformat()
    output.write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--output', default='results.json')
    asyncio.run(main(parser.parse_args()))

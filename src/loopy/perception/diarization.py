"""Observe-only anonymous speaker tracks from the existing 16 kHz ingress.

The child owns model state; this loop owns immutable observations. Lost audio
starts a new ID namespace rather than silently reusing speaker identities.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from loopy.paths import CHECKOUT_ROOT

ROOT = CHECKOUT_ROOT
MODEL_ID = 'nvidia/Nemotron-3-Diarization'
MODEL_REVISION = 'f667ed73aee57d40cc39428eb768b4fd87a0a29e'
DEFAULT_MODEL = Path.home() / 'loopy-data/models/nemotron-diarization'
MIN_ACTIVITY_SCORE = .65


@dataclass(frozen=True, slots=True)
class SpeakerSpan:
    speaker: str
    start: float
    end: float
    score: float


@dataclass(frozen=True, slots=True)
class SpeakerActivity:
    generation: int
    audio_start: float
    audio_end: float
    available_at: float
    spans: tuple[SpeakerSpan, ...]
    identities: tuple = ()

    def data(self):
        return {**asdict(self), 'model': MODEL_ID, 'identity': 'voice_match' if self.identities else 'anonymous',
                'clock': 'local_monotonic', 'time_provenance': 'receipt_estimate_sample_offsets',
                'scope': 'uninterrupted conversation audio', 'face_association': 'unknown',
                'score_meaning': 'mean model activity probability; not identity confidence',
                'interpretation': 'recent audio intervals; not necessarily speaking now'}


def filtered_activity(activity):
    """Publish sustained, stronger activity; preserve raw worker/history evidence."""
    if activity is None:
        return None
    spans = tuple(s for s in activity.spans if s.end-s.start >= .0799 and s.score >= MIN_ACTIVITY_SCORE)
    speakers = {span.speaker for span in spans}
    return replace(activity, spans=spans,
                   identities=tuple(i for i in activity.identities if i.speaker in speakers))


class Worker:
    """One private pipe child, no ports, microphone handles or runtime secrets."""
    def __init__(self, python: Path, model: Path):
        self.python, self.model, self.process = python, model, None

    async def start(self):
        import os
        source = json.loads((self.model / 'source.json').read_text())
        if source != {'model': MODEL_ID, 'revision': MODEL_REVISION}:
            raise ValueError('Install the pinned diarization release')
        env = {k: v for k, v in os.environ.items() if k in
               ('PATH', 'HOME', 'LANG', 'LD_LIBRARY_PATH', 'SYSTEMROOT')}
        env.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        self.process = await asyncio.create_subprocess_exec(
            str(self.python), str(ROOT / 'tools/diagnostics/loopy_diarization_worker.py'),
            '--model', str(self.model), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            limit=262144, env=env)
        async with asyncio.timeout(120):
            ready = json.loads(await self.process.stdout.readline())
        if ready != {'ready': True}:
            raise RuntimeError('Diarization worker unavailable')

    async def infer(self, pcm, reset):
        async with asyncio.timeout(3):
            self.process.stdin.write((json.dumps({'pcm': base64.b64encode(pcm).decode(),
                                                  'reset': reset}) + '\n').encode())
            await self.process.stdin.drain()
            return json.loads(await self.process.stdout.readline())

    async def close(self):
        if self.process is not None:
            if self.process.returncode is None:
                try:
                    self.process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(self.process.wait(), 2)
                except TimeoutError:
                    self.process.kill()
            await self.process.wait()
            self.process = None


class Diarization:
    def __init__(self, hub, *, mode='preview', active=lambda: True, lifecycle=lambda: 0,
                 echo=lambda: False, clock=time.monotonic, worker_factory=None,
                 python=ROOT / '.venv-diarization/bin/python',
                 model=DEFAULT_MODEL, voice=None):
        if mode not in ('preview', 'on'):
            raise ValueError('Invalid diarization mode')
        self.hub, self.mode, self.active, self.lifecycle = hub, mode, active, lifecycle
        self.echo, self.clock = echo, clock
        self.worker_factory = worker_factory or (lambda: Worker(python, model))
        self.queue, self.echoes = deque(), deque(maxlen=256)
        self.ready = asyncio.Event()
        self.generation, self.key = 0, None
        self.last = self.origin = None
        self.echo_until = -math.inf
        self.history = deque(maxlen=64)
        self.fault = None
        self.state = 'waiting_for_wake'
        self.resets = self.results = 0
        self.latencies = deque(maxlen=300)
        self.hub.diarization = self
        self.voice = voice

    @classmethod
    def for_host(cls, host, **kwargs):
        return cls(host.hub, active=lambda: host.runtime.snapshot.state == 'engaged',
                   lifecycle=lambda: (host.runtime.snapshot.scope.epoch,
                                      host.runtime.snapshot.state == 'engaged'),
                   echo=lambda: host.outputs.speech_audible or getattr(host.audio, "sounding", lambda now: False)(host.clock()), clock=host.clock, **kwargs)

    def reset(self):
        self.generation += 1
        self.resets += 1
        self.queue.clear()
        self.history.clear()
        self.echoes.clear()
        self.last = self.origin = None
        if self.voice is not None:
            self.voice.reset(self.generation)

    def sync(self):
        key = (self.lifecycle(), self.active())
        if key != self.key:
            self.key = key
            self.reset()
        return key[1]

    def offer(self, observation):
        if not self.sync():
            return
        if (self.last is not None and (observation.sequence != self.last.sequence + 1
                or abs(observation.captured_at - self.last.captured_at - self.last.duration) > .08)):
            self.reset()
        # At most one second retained; never hold up live audio for inference.
        if len(self.queue) >= 50 or sum(o.duration for o, _ in self.queue) + observation.duration > 1:
            self.reset()
        if self.echo():
            self.echo_until = self.clock() + .5
        masked = self.clock() < self.echo_until
        if self.origin is None:
            self.origin = observation.captured_at
        self.last = observation
        self.queue.append((observation, masked))
        self.ready.set()

    def recent(self, at=None):
        if not self.sync() or not self.history:
            return None
        at = self.clock() if at is None else at
        candidates = [a for a in self.history if 0 <= at - a.audio_end <= 2]
        if not candidates:
            return None
        latest = candidates[-1]
        # Merge adjacent chunks for compact context while retaining real overlap.
        merged = {}
        for a in candidates:
            for span in a.spans:
                if span.end < at - 2:
                    continue
                previous = merged.setdefault(span.speaker, [])
                if previous and abs(previous[-1].end - span.start) < .011:
                    old = previous[-1]
                    score = (old.score*(old.end-old.start) + span.score*(span.end-span.start)) / (span.end-old.start)
                    previous[-1] = SpeakerSpan(span.speaker, old.start, span.end, score)
                else:
                    previous.append(span)
        spans = tuple(sorted((s for items in merged.values() for s in items if s.end-s.start >= .0799),
                             key=lambda s: (s.start, s.speaker)))
        return filtered_activity(SpeakerActivity(self.generation, candidates[0].audio_start, latest.audio_end,
                               latest.available_at, spans[-64:],
                               self.voice.identities(at) if self.voice is not None else ()))

    def between(self, begin, end):
        """The same of the time in which something was said, or None. Its text comes two or three seconds later, when ``recent`` has forgotten it.
        Whose voices those are is told as it is known by now."""
        chunks = [a for a in self.history if a.audio_end > begin and a.audio_start < end] if self.sync() else ()
        if not chunks:
            return None
        spans = tuple(replace(s, start=max(s.start, begin), end=min(s.end, end)) for a in chunks for s in a.spans if s.end > begin and s.start < end)
        return filtered_activity(SpeakerActivity(self.generation, chunks[0].audio_start, chunks[-1].audio_end, chunks[-1].available_at, spans[-256:],
                                                 self.voice.identities(self.clock()) if self.voice is not None else ()))

    def status(self):
        value = self.recent()
        return {'mode': self.mode, 'state': self.state, 'fault': self.fault,
                'model': MODEL_ID, 'revision': MODEL_REVISION, 'device': 'cpu',
                'streaming_mode': 'very_low_latency', 'input_buffer_ms': 640,
                'min_published_activity_score': MIN_ACTIVITY_SCORE,
                'generation': self.generation, 'resets': self.resets, 'results': self.results,
                'voice_recognition': self.voice.status() if self.voice is not None else None,
                'lag_p95_ms': sorted(self.latencies)[int(.95 * (len(self.latencies)-1))]
                    if self.latencies else None,
                'recent': value.data() if value else None}

    def accept(self, reply, generation, origin, total_samples):
        if not self.sync() or generation != self.generation:
            return
        rows = reply['chunks']
        if not isinstance(rows, list) or len(rows) > 8:
            raise ValueError('Invalid diarization output')
        parsed = []
        previous_end = self.history[-1].audio_end - origin if self.history else 0
        for row in rows:
            start, end = row['start'], row['end']
            if not all(math.isfinite(x) for x in (start, end)) or not 0 <= start < end <= total_samples / 16000 + .02:
                raise ValueError('Invalid diarization interval')
            if start < previous_end - .00001:
                raise ValueError('Out-of-order diarization interval')
            previous_end = end
            spans = []
            if not isinstance(row['spans'], list) or len(row['spans']) > 256:
                raise ValueError('Invalid diarization spans')
            for slot, lo, hi, score in row['spans']:
                if (type(slot) is not int or not 0 <= slot < 8
                        or not all(math.isfinite(x) for x in (lo, hi, score))
                        or not start <= lo < hi <= end + .00001 or not 0 <= score <= 1):
                    raise ValueError('Invalid diarization span')
                # Abstain throughout robot speech, including simultaneous people.
                if any(origin + lo < b and origin + hi > a for a, b in self.echoes):
                    continue
                spans.append(SpeakerSpan(f'D{generation}-S{slot+1}', origin+lo, origin+hi, score))
            parsed.append(SpeakerActivity(generation, origin+start, origin+end, self.clock(), tuple(spans)))
        for value in parsed:
            if self.clock() - value.audio_end > 2:
                continue
            self.history.append(value)
            if self.voice is not None:
                self.voice.observe(value)
            self.results += 1
            self.latencies.append(max(0, self.clock() - value.audio_end) * 1000)

    async def run(self):
        worker = None
        sent_generation, samples = -1, 0
        try:
            while True:
                if not self.sync():
                    self.state = 'waiting_for_wake'
                    if worker is not None:
                        await worker.close()
                        worker = None
                    await asyncio.sleep(.1)
                    continue
                try:
                    if worker is None:
                        self.state = 'loading'
                        worker = self.worker_factory()
                        await worker.start()
                        self.reset()  # Loading must not replay a microphone backlog.
                    self.state = 'listening'
                    self.fault = None
                    try:
                        await asyncio.wait_for(self.ready.wait(), .1)
                    except TimeoutError:
                        continue
                    self.ready.clear()
                    if not self.sync() or not self.queue:
                        continue
                    generation, origin = self.generation, self.origin
                    reset = sent_generation != generation
                    if reset:
                        samples = 0
                    parts = []
                    while self.queue:
                        observation, masked = self.queue.popleft()
                        lo = origin + samples / 16000
                        samples += len(observation.pcm) // 2
                        if masked:
                            self.echoes.append((lo, origin + samples / 16000))
                        if self.voice is not None:
                            self.voice.feed(observation.pcm, lo, masked)
                        parts.append(bytes(len(observation.pcm)) if masked else observation.pcm)
                    reply = await worker.infer(b''.join(parts), reset)
                    sent_generation = generation
                    self.accept(reply, generation, origin, samples)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.fault, self.state = type(exc).__name__, 'unavailable'
                    self.reset()
                    if worker is not None:
                        await worker.close()
                        worker = None
                    await asyncio.sleep(5)
        finally:
            self.reset()
            self.state = 'stopped'
            if worker is not None:
                await worker.close()

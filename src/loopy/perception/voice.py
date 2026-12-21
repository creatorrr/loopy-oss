"""Local voice profiles and bounded, observe-only named speaker matching."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from loopy.paths import CHECKOUT_ROOT

ROOT = CHECKOUT_ROOT
MODEL_ID = 'Wespeaker/wespeaker-voxceleb-resnet34-LM'
REVISION = 'f0c48c298fd835726c27956a5d617bad7115627e'
MODEL_FILE = 'voxceleb_resnet34_LM.onnx'
MODEL_SHA = '7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068'
DEFAULT_MODEL = Path.home() / 'loopy-data/models/wespeaker-resnet34'
DEFAULT_PYTHON = ROOT / '.venv-voice/bin/python'
WINDOW_BYTES = 3 * 32000


def unit(value):
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (256,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-6:
        raise ValueError('Invalid speaker embedding')
    return vector / np.linalg.norm(vector)


def external(path):
    path = Path(path).resolve()
    if path.is_relative_to(ROOT) or any((p / '.git').exists() for p in path.parents):
        raise ValueError('Voice enrollment must be outside Git checkouts')
    return path


class VoiceGallery:
    def __init__(self, data):
        if data.get('version') != 1 or data.get('model_sha256') != MODEL_SHA:
            raise ValueError('Voice profile model/version mismatch')
        self.threshold, self.margin = data.get('threshold', .65), data.get('margin', .1)
        if (not isinstance(self.threshold, (int, float)) or not .5 <= self.threshold <= 1
                or not isinstance(self.margin, (int, float)) or not .05 <= self.margin <= .5):
            raise ValueError('Invalid voice matching thresholds')
        profiles = data.get('profiles')
        if not isinstance(profiles, list) or not 1 <= len(profiles) <= 24:
            raise ValueError('Use 1 to 24 enrolled voices')
        self.profiles = {}
        for profile in profiles:
            name, vectors = profile['name'], profile['embeddings']
            if (not isinstance(name, str) or not 1 <= len(name) <= 32 or name.strip() != name
                    or any(not c.isprintable() for c in name) or name in ('unknown', 'unclear')
                    or name in self.profiles or not 3 <= len(vectors) <= 15):
                raise ValueError('Invalid voice enrollment')
            self.profiles[name] = np.stack([unit(v) for v in vectors])
        self.version = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def load(cls, path):
        path = external(path)
        if path.stat().st_size > 2_000_000:
            raise ValueError('Voice gallery too large')
        return cls(json.loads(path.read_text()))

    def match(self, vector):
        query = unit(vector)
        # Require agreement with multiple reference clips, not a lucky single hit.
        scores = sorted(((float(np.sort(refs @ query)[-2:].mean()), name)
                         for name, refs in self.profiles.items()), reverse=True)
        score, name = scores[0]
        if score < self.threshold or (len(scores) > 1 and score - scores[1][0] < self.margin):
            return None, score
        return name, score


@dataclass(frozen=True, slots=True)
class VoiceIdentity:
    speaker: str
    name: str
    similarity: float
    audio_end: float
    matched_at: float
    gallery_version: str


class VoiceWorker:
    def __init__(self, python=DEFAULT_PYTHON, model=DEFAULT_MODEL):
        self.python, self.model, self.process = python, model, None

    async def start(self):
        import os
        env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'LANG', 'LD_LIBRARY_PATH', 'SYSTEMROOT')}
        self.process = await asyncio.create_subprocess_exec(
            str(self.python), str(ROOT / 'tools/diagnostics/loopy_voice_worker.py'), '--model', str(self.model),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=262144, env=env)
        async with asyncio.timeout(20):
            ready = json.loads(await self.process.stdout.readline())
        if ready != {'ready': True, 'model_sha256': MODEL_SHA}:
            raise RuntimeError('Voice worker unavailable')

    async def embed(self, pcm):
        async with asyncio.timeout(3):
            self.process.stdin.write((json.dumps({'pcm': base64.b64encode(pcm).decode()}) + '\n').encode())
            await self.process.stdin.drain()
            result = json.loads(await self.process.stdout.readline())
        if result.get('embedding') is None:
            return None
        return unit(result['embedding'])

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


class VoiceRecognition:
    """Consumes the diarizer's sample clock. No microphone, socket or motor owner."""
    def __init__(self, gallery, *, active=lambda: True, clock=time.monotonic, worker_factory=VoiceWorker):
        self.gallery, self.active, self.clock, self.worker_factory = gallery, active, clock, worker_factory
        self.ready = asyncio.Event()
        self.generation = -1
        self.fault = None
        self.state = 'waiting_for_wake'
        self.latencies = deque(maxlen=100)
        self.reset(-1)

    def reset(self, generation):
        self.generation = generation
        self.audio = deque(maxlen=1000)
        self.buffers, self.last_end, self.pending = {}, {}, {}
        self.matches, self.candidates, self.invalid_after = {}, {}, {}
        self.masked_until = -math.inf
        self.ready.clear()

    def feed(self, pcm, start, masked):
        end = start + len(pcm) / 32000
        if masked:
            self.masked_until = max(self.masked_until, end)
            for key in set(self.buffers) | set(self.candidates) | set(self.matches) | set(self.pending):
                self.invalid_after[key] = end
            self.buffers.clear()
            self.pending.clear()
            self.candidates.clear()
            self.matches.clear()
        self.audio.append((start, end, bytes(len(pcm)) if masked else pcm))
        while self.audio and end - self.audio[0][0] > 12:
            self.audio.popleft()

    def segment(self, start, end):
        pieces, cursor = [], start
        for lo, hi, pcm in self.audio:
            if hi <= cursor or lo >= end:
                continue
            if lo - cursor > .002:
                return None
            a, b = max(cursor, lo), min(end, hi)
            pieces.append(pcm[round((a-lo)*16000)*2:round((b-lo)*16000)*2])
            cursor = b
            if cursor >= end - .0001:
                return b''.join(pieces)
        return None

    def observe(self, activity):
        if activity.generation != self.generation:
            return
        for span in activity.spans:
            if span.score < .65:
                continue
            key = span.speaker
            overlap = any(s.speaker != key and s.start < span.end and s.end > span.start
                          for s in activity.spans)
            if overlap:
                self.buffers.pop(key, None)
                self.pending.pop(key, None)
                self.matches.pop(key, None)
                self.candidates.pop(key, None)
                self.invalid_after[key] = activity.audio_end
                continue
            if span.start - self.last_end.get(key, span.start) > 2:
                self.buffers.pop(key, None)
                self.candidates.pop(key, None)
                self.matches.pop(key, None)
                self.invalid_after[key] = span.start
            self.last_end[key] = span.end
            pcm = self.segment(span.start, span.end)
            if pcm is None:
                self.buffers.pop(key, None)
                continue
            buffer = self.buffers.setdefault(key, bytearray())
            buffer.extend(pcm)
            if len(buffer) >= WINDOW_BYTES:
                # At most one latest window per anonymous slot, never an unbounded queue.
                self.pending[key] = (self.generation, bytes(buffer[:WINDOW_BYTES]), span.end)
                self.buffers[key] = buffer[WINDOW_BYTES:]
                self.ready.set()

    def identities(self, at):
        if not self.active():
            return ()
        return tuple(value for value in self.matches.values() if 0 <= at-value.audio_end <= 10)

    def accept(self, key, generation, end, vector):
        if (generation != self.generation or not self.active() or self.clock()-end > 4
                or end <= max(self.masked_until, self.invalid_after.get(key, -math.inf))):
            return
        name, score = self.gallery.match(vector) if vector is not None else (None, 0.)
        previous = self.candidates.get(key)
        self.matches.pop(key, None)
        if name is None:
            self.candidates.pop(key, None)
            return
        # Two non-overlapping windows must agree; unknown/overlap/reset breaks the chain.
        self.candidates[key] = (name, end)
        if previous and previous[0] == name and 0 < end-previous[1] <= 12:
            self.matches[key] = VoiceIdentity(key, name, score, end, self.clock(), self.gallery.version)

    def status(self):
        return {'state': self.state, 'fault': self.fault, 'profiles': list(self.gallery.profiles),
                'gallery_version': self.gallery.version, 'model': MODEL_ID,
                'score_meaning': 'cosine similarity, not probability',
                'threshold': self.gallery.threshold, 'margin': self.gallery.margin,
                'matched_speakers': len(self.identities(self.clock())),
                'inference_p95_ms': sorted(self.latencies)[int(.95*(len(self.latencies)-1))] if self.latencies else None}

    async def run(self):
        worker = None
        try:
            while True:
                if not self.active():
                    if worker:
                        await worker.close()
                        worker = None
                    self.state = 'waiting_for_wake'
                    await asyncio.sleep(.1)
                    continue
                try:
                    if worker is None:
                        self.state = 'loading'
                        worker = self.worker_factory()
                        await worker.start()
                    self.state, self.fault = 'listening', None
                    try:
                        await asyncio.wait_for(self.ready.wait(), .1)
                    except TimeoutError:
                        continue
                    self.ready.clear()
                    if not self.pending:
                        continue
                    key = min(self.pending, key=lambda k: self.pending[k][2])
                    generation, pcm, end = self.pending.pop(key)
                    if self.pending:
                        self.ready.set()
                    if self.clock()-end > 2:
                        continue
                    started = self.clock()
                    vector = await worker.embed(pcm)
                    self.latencies.append((self.clock()-started)*1000)
                    self.accept(key, generation, end, vector)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.fault, self.state = type(exc).__name__, 'unavailable'
                    self.reset(self.generation)
                    if worker:
                        await worker.close()
                        worker = None
                    await asyncio.sleep(5)
        finally:
            self.reset(self.generation)
            self.state = 'stopped'
            if worker:
                await worker.close()

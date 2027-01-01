"""Whose voice that is. Worked out on this computer, only for people who have said yes, from a file of numbers of this user's.

The diarizer tells voices apart and does not know anybody. Each time one of them has the word, its sound of that turn goes to a small
network, first after ``SOON_S`` of it and again whenever there is twice as much, and how much that is like everybody in the gallery is
written down. One turn may be too short to tell. Then it is whoever that voice of the diarizer's has been before.

People pause, so nobody is asked to speak for three seconds in one go. And a profile has to come from Loopy's own microphones, since one that was
recorded another way fits much less well. The limits below lie between how alike a voice is to its own profile from another day and how alike
strangers are to it. About 2 in 100 strangers would be taken for somebody in the gallery after a second of speech, and about 5 in 100 after three
(research/voice-recognition.md). ``tools/dev/voices.py`` makes the profiles.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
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
RATE = 16000
LIKE, LIKE_LONG, LEAD = .27, .32, .1  # a turn is theirs from so much on, the second after ``LONG_S``, and so much more like them than like anybody else
UNLIKE = .15  # and who is less like everybody than that is nobody in the gallery, after ``LONG_S`` of it
SOON_S, LONG_S, MOST_S = .6, 1.5, 6.  # of speech before anybody is asked, before that is worth much, and the most that is looked at
TURN_S = 1.5  # a voice that comes back after a longer silence has another turn
DONE_S = .4  # and after so long a one it has had its say, so what is there is looked at
VOTES = 1.5, 3.  # so many seconds of turns that were somebody's, and so many times those of anybody else, make a voice of the diarizer's theirs
LATE_S = 4.  # what is known later than this after a turn is no news for it


def place():
    """Beside the gallery of faces, for this user alone."""
    return Path.home() / '.local/share/loopy/voices/voices.json'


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
    """Who may be known by their voice. Numbers, and no sound."""

    def __init__(self, data):
        if data.get('version') not in (1, 2) or data.get('model_sha256') != MODEL_SHA:
            raise ValueError('Voice profile model/version mismatch')
        profiles = data.get('profiles')
        if not isinstance(profiles, list) or not 1 <= len(profiles) <= 24:
            raise ValueError('Use 1 to 24 enrolled voices')
        self.profiles = {}
        for profile in profiles:
            name, vectors = profile['name'], profile['embeddings']
            if (not isinstance(name, str) or not 1 <= len(name) <= 32 or name.strip() != name
                    or any(not c.isprintable() for c in name) or name in ('unknown', 'unclear')
                    or name in self.profiles or not 3 <= len(vectors) <= 40):
                raise ValueError('Invalid voice enrollment')
            if data['version'] == 2 and not str(profile.get('consent', '')).strip():
                raise ValueError('Nobody is known by their voice without having said yes')
            self.profiles[name] = unit(np.sum([unit(v) for v in vectors], 0))
        self.version = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def load(cls, path):
        path = external(path)
        if path.stat().st_size > 2_000_000:
            raise ValueError('Voice gallery too large')
        return cls(json.loads(path.read_text()))

    def scores(self, vector):
        """{name: how alike}, from -1 to 1."""
        query = unit(vector)
        return {name: float(middle @ query) for name, middle in self.profiles.items()}

    @staticmethod
    def whose(scores, seconds):
        """The name of whoever has said that, "" while that is not sure, or None for somebody who is not in the gallery."""
        (score, name), *others = sorted(((v, k) for k, v in scores.items()), reverse=True)
        if score >= (LIKE if seconds < LONG_S else LIKE_LONG) and all(score - v >= LEAD for v, _ in others):
            return name
        return None if score < UNLIKE and seconds >= LONG_S else ''


@dataclass(frozen=True, slots=True)
class VoiceIdentity:
    speaker: str
    name: str
    similarity: float
    audio_end: float
    matched_at: float | None  # None while this turn has its name only from the ones before it
    gallery_version: str


@dataclass(eq=False)
class Turn:
    """What one voice of the diarizer's says until it rests."""

    speaker: str
    start: float
    end: float
    pcm: bytearray = field(default_factory=bytearray)  # the last of it
    seconds: float = 0.  # of speech in it
    asked: float = 0.  # how many of them were there when it was last looked at
    scores: dict = field(default_factory=dict)
    known: str | None = ''  # whose it is by its own sound, as ``VoiceGallery.whose``
    known_at: float | None = None

    def add(self, pcm, end):
        self.pcm.extend(pcm)
        del self.pcm[:-int(MOST_S * RATE) * 2]
        self.end, self.seconds = end, self.seconds + len(pcm) / 2 / RATE

    def due(self, now):
        """Whether there is enough that is new. ``now`` is how far the sound has been taken in."""
        return self.seconds >= max(SOON_S, 2 * self.asked) or now - self.end > DONE_S and self.seconds >= max(SOON_S - .2, 1.2 * self.asked)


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
    def __init__(self, gallery, *, active=lambda: True, clock=time.monotonic, worker_factory=VoiceWorker, hides=lambda name: False):
        """``hides`` says of a name that somebody does not want it used, or that it is not theirs."""
        self.gallery, self.active, self.clock, self.worker_factory, self.hides = gallery, active, clock, worker_factory, hides
        self.ready = asyncio.Event()
        self.fault = None
        self.state = 'waiting_for_wake'
        self.latencies = deque(maxlen=100)
        self.lately = deque(maxlen=12)  # the last turns that were looked at, for the status
        self.heard = self.named = 0  # turns looked at, and those that were somebody's by their own sound
        self.reset(-1)

    def reset(self, generation):
        """Some sound was lost, so the diarizer counts its voices anew."""
        self.generation = generation
        self.audio, self.until = deque(maxlen=1000), -math.inf
        self.turns = {}  # {voice of the diarizer's: its newest turn}
        self.votes = {}  # {(voice of the diarizer's, name): {when a turn began: how many seconds of it were theirs}}
        self.ready.clear()

    def feed(self, pcm, start, masked):
        """``masked`` is what Loopy may have said herself."""
        end = start + len(pcm) / 32000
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
        self.until = activity.audio_end
        for span in sorted(activity.spans, key=lambda s: s.start):
            if span.score < .65:
                continue
            for start, end in alone(span, activity.spans):
                pcm = self.segment(start, end)
                if pcm is None:
                    continue
                turn = self.turns.get(span.speaker)
                if turn is None or start - turn.end > TURN_S:
                    turn = self.turns[span.speaker] = Turn(span.speaker, start, end)
                turn.add(pcm, end)
        if self._next() is not None:
            self.ready.set()

    def _next(self):
        """The newest turn that is worth a look."""
        return max((t for t in self.turns.values() if t.due(self.until)), key=lambda t: t.end, default=None)

    def accept(self, turn, seconds, generation, vector):
        """What a turn sounded like when there were so many ``seconds`` of it."""
        if generation != self.generation or not self.active():
            return
        self.heard += not turn.asked
        turn.asked = seconds
        if vector is None:  # too faint, or too loud
            return
        before = turn.known
        turn.scores = self.gallery.scores(vector)
        turn.known, turn.known_at = self.gallery.whose(turn.scores, seconds), self.clock()
        self.named += bool(turn.known) - bool(before)
        for name in self.gallery.profiles:
            self.votes.setdefault((turn.speaker, name), {}).pop(turn.start, None)
        if turn.known:
            self.votes[turn.speaker, turn.known][turn.start] = min(seconds, 3.)
        row = dict(voice=turn.speaker, began=round(turn.start, 2), seconds=round(seconds, 2), scores={k: round(v, 3) for k, v in turn.scores.items()}, known=turn.known,
                   taken_for=self.name(turn), late=round(self.clock() - turn.end, 2))
        if self.lately and (self.lately[-1]['voice'], self.lately[-1]['began']) == (row['voice'], row['began']):
            self.lately.pop()
        self.lately.append(row)

    def owner(self, speaker):
        """Whose this voice of the diarizer's has been in its other turns, or ''."""
        ranked = sorted(((sum(turns.values()), name) for (voice, name), turns in self.votes.items() if voice == speaker), reverse=True)
        return ranked[0][1] if ranked and ranked[0][0] >= VOTES[0] and (len(ranked) == 1 or ranked[0][0] >= VOTES[1] * ranked[1][0]) else ''

    def name(self, turn):
        """Whose turn that is: by its own sound, or else by the voice of the diarizer's, unless it does not sound like them at all. None is for
        somebody who is not in the gallery."""
        name, owner = turn.known, self.owner(turn.speaker)
        if not name and owner and (turn.scores.get(owner, 1.) >= UNLIKE or turn.asked < LONG_S / 2):
            name = owner
        return '' if name and self.hides(name) else name

    def says(self, at):
        """[(voice of the diarizer's, from, until, name)] of the newest turn of each, of the last ten seconds."""
        return [(t.speaker, t.start, t.end, self.name(t)) for t in self.turns.values() if at - t.end <= 10] if self.active() else []

    def identities(self, at):
        rows = [(t, self.name(t)) for t in self.turns.values() if 0 <= at - t.end <= 10] if self.active() else ()
        return tuple(VoiceIdentity(t.speaker, name, t.scores.get(name, 0.), t.end, t.known_at, self.gallery.version) for t, name in rows if name)

    def status(self):
        return {'state': self.state, 'fault': self.fault, 'profiles': list(self.gallery.profiles),
                'gallery_version': self.gallery.version, 'model': MODEL_ID,
                'score_meaning': 'cosine similarity, not probability',
                'threshold': [LIKE, LIKE_LONG], 'margin': LEAD, 'turns': self.heard, 'named_turns': self.named,
                'matched_speakers': len(self.identities(self.clock())), 'lately': list(self.lately),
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
                    if (turn := self._next()) is None:
                        continue
                    generation, seconds, pcm = self.generation, turn.seconds, bytes(turn.pcm)
                    if self.clock() - turn.end > LATE_S:
                        turn.asked = seconds
                    else:
                        started = self.clock()
                        vector = await worker.embed(pcm)
                        self.latencies.append((self.clock()-started)*1000)
                        self.accept(turn, seconds, generation, vector)
                    if self._next() is not None:
                        self.ready.set()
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


def alone(span, spans):
    """[(from, until)] of the parts of a span in which nobody else speaks."""
    parts = [(span.start, span.end)]
    for other in spans:
        if other.speaker != span.speaker:
            parts = [p for lo, hi in parts for p in ((lo, min(hi, other.start)), (max(lo, other.end), hi)) if p[1] - p[0] > .02]
    return parts

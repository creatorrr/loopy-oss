"""Private stdin/stdout worker that writes down what people say while they say it. No network, microphone, robot or files but its model.

    python -I -u words_worker.py MODEL_FOLDER

It reads HEADER and then 16-bit sound at 16 kHz, a frame at a time, and answers with lines of JSON: {"at": stamp of the
newest frame, "n": frames since the last answer, "looks": 80 ms pieces read, "ms": of work, "lines": [[key, began, words,
over, ended], ..]} with every line that has changed. It needs Apple silicon and mlx-audio.
"""

import json
import os
import re
import struct
import sys
import threading
import time
from collections import deque

import numpy as np

HEADER = struct.Struct("<cdI")  # kind, when the frame reached Play, bytes to follow
VOICE, QUIET, OWN, FORGET = b"v", b"q", b"o", b"f"  # somebody speaks, nobody does, it is Loopy that does, and Loopy woke up
RATE, LOOK = 16000, 1280  # samples, 80 ms
NAMES = ("Loopy",)
# The final vowel can arrive later or be mistranscribed. Keep ordinary lowercase uses of loop.
MISHEARD = re.compile(r"\b(?:Loop|[Ll]up(?!us|in)[a-z]*|(?i:loopey|loopie|loopi|loobie|looby|lopey|lubi|luby))\b")


class Reader:
    """Nemotron Speech Streaming. It looks at every 80 ms of sound once and never takes back a piece of a word."""

    MOST = 7  # looks taken in together after a wait. The model was taught with 1, 2, 7 and 14
    NAME = (3.0, 3.0, 3.0, 5.0)  # how much likelier each piece of its name is than the model thinks

    def __init__(self, folder, name=NAME):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        import mlx.core as mx
        from mlx_audio.stt import load
        from mlx_audio.stt.models.nemotron_asr.audio import StreamingLogMelSpectrogram
        from mlx_audio.stt.models.nemotron_asr.streaming import ConformerStreamingState

        self.mx, self.net = mx, load(str(folder))
        mx.set_cache_limit(64 << 20)
        args = self.net.encoder_config
        self.front = lambda: StreamingLogMelSpectrogram(self.net.preprocessor_config)
        self.encoder = lambda: ConformerStreamingState(self.net.encoder, att_context_size=[args.att_context_size[0][0], 0], first_chunk_mel=1)
        self.pieces, self.blank = self.net.vocabulary, self.net.blank_id
        self.names, self.boost = [self._spell("\u2581" + n) for n in NAMES], name
        self.inside = np.array([p.isalnum() for p in self.pieces] + [False])  # pieces that go on with a word
        self.ear, self.enc, self.mel, self.frame = self.front(), self.encoder(), None, 0
        self.forget()

    def _spell(self, word):
        """The pieces the model writes a word with: the longest first, except that a name begins with its capital alone."""
        ids, rest = [self.pieces.index(word[:2])], word[2:]
        while rest:
            piece = max((p for p in self.pieces if rest.startswith(p)), key=len)
            ids.append(self.pieces.index(piece))
            rest = rest[len(piece) :]
        return ids

    def forget(self):
        """What was written is gone. The sound of the last voice stays: with it the next words come a tenth of a second sooner."""
        self.said, self.last, self.hidden, self.guess = [], None, None, None  # said: (piece, look)
        self.unfinished = 0.0  # the chance that the next piece, whenever it comes, belongs to the last word

    def read(self, sound):
        """Samples from -1 to 1, any number. Returns how many looks were taken."""
        mx = self.mx
        mel, looks = self.ear.push(mx.array(sound)), 0
        self.mel = mel if self.mel is None else mx.concatenate([self.mel, mel], axis=1)
        while True:
            first = self.enc.consumed == 0
            n = min(self.MOST, (self.mel.shape[1] - 1) // 8 + 1 if first else self.mel.shape[1] // 8)
            if n < 1:
                return looks
            take = 8 * n - 7 * first
            self.enc.first_chunk_mel = self.enc.chunk_mel = take
            now, self.mel = self.mel[:, :take], self.mel[:, take:]
            (seen,) = self.enc.push(now, emit_partial=True)
            seen = self.net.apply_prompt(seen, "en-US")
            self.enc.materialize(seen)
            for i in range(seen.shape[1]):
                self._write(seen[:, i : i + 1])
                self.frame += 1
            looks += n

    def _write(self, seen):
        mx = self.mx
        for _ in range(10):
            if self.guess is None:
                self.guess = self.net.decoder(None if self.last is None else mx.array([[self.last]], dtype=mx.int32), self.hidden)
            out, (h, c) = self.guess
            piece = self._pick(np.array(self.net.joint(seen, out.astype(seen.dtype)).astype(mx.float32)).ravel())
            if piece is None:
                break
            self.said.append((piece, self.frame))
            self.last, self.hidden, self.guess = piece, (h.astype(seen.dtype), c.astype(seen.dtype)), None

    def _pick(self, odds):
        """The likeliest piece, with the push for a name, or None for nothing more in this look."""
        for name in self.names:
            k = self._spelled(name)
            odds[name[k]] += self.boost[k]
        piece = int(odds.argmax())
        if piece != self.blank:
            return piece
        odds[self.blank] = -np.inf
        odds = np.exp(odds - odds.max())
        self.unfinished = float(odds[self.inside].sum() / odds.sum())
        return None

    def _spelled(self, name):
        """How many pieces of the name have just been written."""
        wrote = [p for p, _ in self.said[-len(name) + 1 :]]
        return next((k for k in range(len(name) - 1, 0, -1) if wrote[-k:] == name[:k]), 0)

    def words(self):
        """[[word, looks in which its first and last piece were written], ..]"""
        out = []
        for piece, look in self.said:
            text = self.pieces[piece]
            if text.startswith("<") or not out and not text.startswith("\u2581"):  # nothing, or the full stop of the line before
                continue
            if text.startswith("\u2581"):
                out.append([text.lstrip("\u2581"), look, look])
            else:
                word, first, last = out[-1]
                out[-1] = [word + text, first, look if text.isalnum() else last]  # a full stop comes long after the word
        return [w for w in out if w[0]]


class Listener:
    """Decides which sound is read, and what a line is: words without a pause as long as PAUSE_S."""

    BEFORE_S = 0.6  # RoomEars needs a moment to know a voice, and by then the first word may be over
    PAUSE_S = 1.2  # as in judgment/live.py
    BEGAN_S, ENDED_S = 0.35, 0.07  # the first piece of a word is written this long after it began, and the last after it ended
    SETTLE, UNSURE = 2, 0.5  # a last word that probably goes on is held back for so many looks

    def __init__(self, reader):
        self.reader, self.key = reader, 0
        self.forget()

    def forget(self):
        """Loopy woke up."""
        self.recent, self.on, self.told = deque(maxlen=round(self.BEFORE_S * RATE / 320)), False, ""
        self.reader.forget()

    def hear(self, frames):
        """Every (kind, stamp, sound) that waited. Returns how many looks they took and the lines that have changed."""
        self.changed, self.looks, sound = {}, 0, []
        for kind, at, pcm in frames:
            if kind == FORGET:
                self.forget()
                self.changed, sound = {}, []
            elif kind == OWN:  # whatever is heard now may be Loopy's own voice
                sound = self._stop(sound)
                self.recent.clear()
            else:
                pcm = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
                if kind == VOICE:
                    if not self.on:
                        self.on, sound = True, [*self.recent]
                        self.recent.clear()
                    self.heard = at
                if self.on:
                    sound.append(pcm)
                    self.at = at
                    if at - self.heard > self.PAUSE_S:
                        sound = self._stop(sound)
                else:
                    self.recent.append(pcm)
        self._read(sound)
        return self.looks, [*self.changed.values()]

    def _stop(self, sound):
        if self.on:
            self._read(sound)
            self._tell(True)
            self.on = False
        return []

    def _read(self, sound):
        if sound:
            self.looks += self.reader.read(np.concatenate(sound))
            words = self.reader.words()
            self._tell(bool(words) and self._ago(words[-1][2]) > self.PAUSE_S)

    def _ago(self, look):
        return (self.reader.frame - 1 - look) * LOOK / RATE

    def _tell(self, over):
        words = [(MISHEARD.sub("Loopy", w), first, last) for w, first, last in self.reader.words()]
        young = words and self.reader.frame - 1 - words[-1][2] < self.SETTLE and words[-1][0] not in NAMES
        if young and self.reader.unfinished > self.UNSURE and not over:
            words.pop()
        text = " ".join(w for w, *_ in words)
        if text and (over or text != self.told):
            self.key += not self.told
            begin, end = self.at - self._ago(words[0][1]) - self.BEGAN_S, self.at - self._ago(words[-1][2]) - self.ENDED_S
            self.changed[self.key] = [self.key, round(begin, 3), text, over, round(end, 3)]
            self.told = text
        if over:
            self.told = ""
            self.reader.said.clear()


def main(reader=Reader):
    listener = Listener(reader(sys.argv[1]))
    for looks in (*range(1, Reader.MOST + 1), *[1] * 20):  # the first of each size is slow
        listener.reader.read(np.zeros(looks * LOOK, np.float32))
    waiting, more = deque(), threading.Event()

    def take():
        while head := sys.stdin.buffer.read(HEADER.size):
            kind, at, size = HEADER.unpack(head)
            waiting.append((kind, at, sys.stdin.buffer.read(size)))
            more.set()
        os._exit(0)  # Play has gone

    threading.Thread(target=take, daemon=True).start()
    print(json.dumps({"ready": True}), flush=True)
    asked = 0  # frames not yet answered. Silence is answered twice a second
    while True:
        more.wait()
        more.clear()
        frames = [waiting.popleft() for _ in range(len(waiting))]
        began = time.perf_counter()
        looks, lines = listener.hear(frames)
        asked += sum(kind != FORGET for kind, _, _ in frames)
        if looks or lines or asked >= 25:
            print(json.dumps(dict(at=frames[-1][1], n=asked, looks=looks, ms=round(1000 * (time.perf_counter() - began), 2), lines=lines)), flush=True)
            asked = 0


if __name__ == "__main__":
    main()

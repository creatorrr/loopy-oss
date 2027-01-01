"""Play's ears: what just happened in the room, the next beat of its music, and how somebody speaks.

``RoomEars`` never blocks and never raises. Microphone frames and Loopy's own playback go to ``room_worker`` in a
process of its own, and whatever comes back is kept until the writer asks for it. Until that process is ready, and
again when it dies or no longer answers, ``fault`` says why nothing is heard, and another takes its place. ``NamerWorker``
is one more process, which takes longer and says what a sound was. Give the ears everything from Play's event loop:

    await ears.start()                       returns at once
    ears.hear(pcm, captured_at)              every 20 ms frame that MicrophoneIngress makes
    ears.played(samples, audible_at, rate)   every buffer the speaker takes, sound effects included
    ears.hush(now)                           playback was cut: what was to come will not sound
    ears.moved(power, now)                   how strong the sound of its motors should be, by ``sound.motors``
    ears.forget(now)                         Loopy wakes: nothing from before now will be told

Every time given back is the writer's clock, and says when it happened in the room and not when it was noticed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import numpy as np

from loopy.contracts.performance import Seen
from loopy.motion.motion_stream import Beat
from loopy.paths import CHECKOUT_ROOT
from loopy.sound.names import ASK, LAYER, STOP, WINDOW_S
from loopy.sound.room_worker import (
    FORGET,
    HEADER,
    HOLE_S,
    HUSH,
    LOOP_S,
    MIC,
    MIC_LATE_S,
    MOVED,
    PLAYED,
    RATE,
    SPEAKER_S,
    Tape,
)
from loopy.sound.stops import LOOK, Look
from loopy.sound.tune import Note, Tune

LOG = logging.getLogger("loopy.room")
WEIGHTS = CHECKOUT_ROOT / "assets/sound"  # ear.npz and room.npz
THREADS = "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"
FRAME_S = 0.02


class Hark(NamedTuple):
    """One 20 ms of the room without Loopy's own voice, as ``Mirror.hear`` takes it."""

    at: float
    level: float  # dBFS
    speech: float  # how likely it is somebody speaking, 0 to 1
    rise: float  # dB over the moment before, averaged over the spectrum
    mine: float = -math.inf  # dBFS that Loopy's own motors and voice may come to just then
    music: float = 0.  # how likely it is music, 0 to 1, over the last second or so
    over: float = math.inf  # dB by which the loudest of the last 0.15 s is louder than a bang has to be, by ``room_worker.Blows``
    key: bool = False  # whether that may be a key of a keyboard


class Voice(NamedTuple):
    """How somebody is speaking, never what."""

    at: float
    loud: float  # 0 to 1, from this room's quiet to the loudest anybody has spoken in it
    pace: float  # syllables a second over the last two seconds, 0 before there is enough to tell
    lift: float  # semitones a second, positive while the voice rises


class Named(NamedTuple):
    """What a sound was, by the names of ``sound.names``."""

    at: float  # when it began
    what: str
    sure: float
    maybe: str  # the next likeliest


class Halt(NamedTuple):
    """A word that tells Loopy to stop, or sounds like one, by ``sound.stops``."""

    at: float  # when it had been heard, in the room
    word: str
    sure: bool


class Worker:
    """A process that only tells. It starts behind Play, and another takes its place when it dies or leaves a question unanswered."""

    NAME = "The worker"
    READY_S, STALE_S = 15.0, 1.0
    BEHIND = 1 << 16  # bytes waiting for a worker that no longer reads: two seconds of sound

    def __init__(self, module, *arguments):
        self.command = [sys.executable, "-P", "-u", "-m", module, *map(str, arguments)]
        self.process = self.reader = None  # the worker while it listens, and the task that keeps one
        self.why = "it has not started yet"
        self.lost = 0  # questions not given to a worker that had fallen behind
        self.asked = 0  # and those it has yet to answer

    @property
    def fault(self) -> str | None:
        """Why nothing is told now."""
        return self.why if self.process is None else None

    async def start(self):
        """Does not wait for the worker. One that fails to start is tried again like one that stops."""
        self.reader = asyncio.create_task(self._keep(), name=self.NAME)

    async def close(self):
        if self.reader is not None:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        self.reader = None

    async def _open(self):
        # This checkout, and nothing of the SDK's or anybody's keys. Matrices this small gain nothing from more threads.
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH") if k in os.environ}
        env |= {"PYTHONPATH": str(Path(__file__).resolve().parents[2]), **dict.fromkeys(THREADS, "1")}
        process = await asyncio.create_subprocess_exec(*self.command, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            ready = await asyncio.wait_for(process.stdout.readline(), self.READY_S)
            if json.loads(ready or "{}") != {"ready": True}:
                raise RuntimeError(f"{self.NAME} did not start")
        except BaseException:
            await self._kill(process)
            raise
        return process

    @staticmethod
    async def _kill(process):
        if process.returncode is None:
            process.kill()  # it holds nothing worth saving
        await process.wait()

    async def _keep(self):
        """Start a worker, read what it says, and start another when it has gone."""
        wait = 1.0
        while True:
            began, process = time.monotonic(), None
            try:
                process = self.process = await self._open()
                self.asked = 0
                LOG.info("%s: ready", self.NAME)
                self.why = await self._read(process)
            except Exception as exc:
                self.why = type(exc).__name__
            finally:
                self.process = None
                self._lose()
                if process is not None:
                    await self._kill(process)
            wait = 1.0 if time.monotonic() - began > 60 else min(60.0, 2 * wait)
            LOG.error("%s: stopped (%s). Starting again in %.0f s", self.NAME, self.why, wait)
            await asyncio.sleep(wait)

    def _give(self, head, data=b"", behind=None):
        """Whether the worker got it. The microphone, the speaker and interruptions call this, so it must not fail them."""
        if self.process is None:
            return False
        try:
            pipe = self.process.stdin
            if data and pipe.transport.get_write_buffer_size() > (self.BEHIND if behind is None else behind):
                self.lost += 1
                return False
            pipe.write(head + data)
        except Exception as exc:
            self.process, self.why = None, type(exc).__name__  # and _keep starts another
            return False
        return True

    async def _read(self, process):
        """Until the worker ends, breaks off or leaves a question unanswered. Returns why."""
        silent = 0
        while self.process is process:
            try:
                line = await asyncio.wait_for(process.stdout.readline(), self.STALE_S / 4)
            except TimeoutError:
                silent = silent + 1 if self.asked > 0 else 0  # while Loopy sleeps nothing is asked
                if silent == 4:
                    return "it no longer answers"
                continue
            if not line:
                return "its process ended"
            silent = 0
            self._take(json.loads(line))
        return self.why

    def _take(self, line):
        """One answer."""

    def _clear(self):
        """Whatever was still to be told is no longer true."""

    def _lose(self):
        """The worker has gone, and with it all it knew."""
        self._clear()


class NamerWorker(Worker):
    """Says what a sound was. It takes longer than a frame lasts, so the ears cannot do it themselves."""

    NAME, STALE_S = "The names for sounds", 3.0
    BEHIND = 0  # one question may wait. By the time another had its turn, nobody would want the answer

    def __init__(self, encoder, layer=LAYER):
        self.looks = LOOK.is_file()  # whether it can also say if a word was a stop
        super().__init__("loopy.sound.names", layer, encoder, *([LOOK] if self.looks else []))
        self.number, self.took, self.lag = 0, deque(maxlen=100), deque(maxlen=200)
        self._clear()

    def _clear(self):
        self.about, self.told, self.stops = {}, deque(maxlen=16), deque(maxlen=16)

    def ask(self, about, since, pcm: bytes):
        """``since`` is how long ago it began, and ``pcm`` the last seconds of the microphone. ``about`` comes back with the answer.
        With STOP the question is whether somebody has just told Loopy to stop, and the answer is in ``stops``."""
        self.number += 1
        self.about[self.number] = about, since == STOP
        if self._give(ASK.pack(self.number, since, len(pcm)), pcm, 1 << 17 if since == STOP else None):  # which is worth waiting for a name
            self.asked += 1
        else:
            del self.about[self.number]

    def _take(self, line):
        self.asked -= 1
        self.took.append(line["ms"])
        about, stop = self.about.pop(line["n"], (None, False))
        if stop:
            self.stops.append((about, *line["what"][0]))
        elif about is not None:
            (what, sure), (maybe, _) = line["what"]
            self.told.append((about, what, sure, maybe))

    def forget(self):
        """What is still being worked out is no longer wanted."""
        self._clear()


class RoomEars(Worker):
    """An ``Ears`` for ``StreamBody``."""

    NAME = "The room's ears"
    # A name is here only if it held up on recordings it was not made from. Laughter did not.
    reports = ("bang", "clap", "music_start", "music_stop", "drop", "silence")
    # When nothing has come back for STALE_S, or there is no microphone, a beat would be a guess.
    ECHO_S = 0.4  # an echo begins up to 0.2 s later than at the earliest, and then has to fade
    ECHO_DB = -14.0  # and is no louder than this beside what was played, as ``hearing`` has it
    ASKED_S = 0.5, 1.0  # after a sound began the namer is asked what it was. The later answer counts
    APART_S = 0.5  # what begins sooner after another sound than this is a part of it
    LOOKS_S = 0.0, 0.06, 0.12, 0.18, 0.24  # once something sounds like a stop the encoder has a look, and again while the word may go on
    MAYBE, SURE = 0.7, 0.9  # how likely the encoder has to find it to tell of it, and to be sure
    ALONE = 0.85  # and the small net while there is no encoder
    AGAIN_S = 0.6  # and after a sure one so long until the next
    MINE, MINE_S = 0.2, 0.7  # when it finds that Loopy itself may be saying one, nothing is one for so long

    def __init__(self, weights: Path = WEIGHTS, *, late_s=MIC_LATE_S, loop_s=LOOP_S, speaker_s=SPEAKER_S, namer: NamerWorker | None = None):
        """``late_s`` is how old a sound is when its frame arrives, ``loop_s`` how soon playback comes back at the earliest, and ``speaker_s`` how
        much later than the SDK says it is heard in the room."""
        super().__init__("loopy.sound.room_worker", weights, late_s, loop_s)
        self.weights, self.delays, self.speaker_s, self.namer = weights, (late_s, loop_s), speaker_s, namer
        self.since = -np.inf  # nothing from before this is told
        self.lag = deque(maxlen=200)  # how old the room was in each of the last answers. The namer has the same for its names
        self.sounds = deque(maxlen=32)  # [begin, end, the worker that knows, dBFS at its loudest] of what Loopy played
        self.mine = Tape()  # and the sound itself, for the encoder
        self.snapped = -np.inf, -np.inf  # from when until when a sharp little sound of Loopy's own was the latest
        self._clear()

    def _clear(self):
        self.pulse, self.voice, self.last = None, None, -np.inf
        self.taps: tuple[float, ...] = ()  # the latest run of claps or knocks, when each was made
        self.seen, self.room, self.levels = deque(maxlen=16), deque(maxlen=50), deque(maxlen=150)
        self.tape, self.taped = deque(maxlen=round(WINDOW_S / FRAME_S)), -np.inf  # the microphone's last seconds, for the namer
        self.new = deque(maxlen=4)  # [when a sound began, how often the namer was asked about it]
        self.fresh = deque(maxlen=16)  # when each of them began, until somebody asks
        self.halts, self.looks = deque(maxlen=4), ()  # words that tell Loopy to stop, and when the encoder is to have a look whether there was one
        self.told = self.said = -np.inf  # when there was last a sure one, and when Loopy last said one itself
        self.playing = False  # whether music was told to have begun, and not to have ended
        self.sung = None  # (when its last beat was, the ``Tune``) of the song that has just ended

    def _lose(self):
        """Another worker will not know of the music that this one heard. If it goes on, it begins again."""
        over = [Seen("music_stop", self.last)] if self.playing else []
        self._clear()
        self.seen.extend(over)

    async def start(self):
        await super().start()
        if self.namer is not None:
            await self.namer.start()

    async def close(self):
        await super().close()
        if self.namer is not None:
            await self.namer.close()

    # What Play gives.

    def hear(self, pcm: bytes, captured_at: float):
        self.asked += self._send(MIC, captured_at, RATE, pcm)
        if self.namer is not None:
            self._wonder(pcm, captured_at)
            self._look_for_stops()

    def _wonder(self, pcm, at):
        """Ask what every new sound was, once there is enough of it to tell."""
        lost = at - self.taped - FRAME_S
        if HOLE_S <= lost < self.APART_S:
            self.tape.extend([bytes(len(pcm))] * round(lost / FRAME_S))
        elif not -HOLE_S < lost < HOLE_S:
            self.tape.clear()  # so much was lost that what is left does not fit together
        self.taped = at
        self.tape.append(pcm)
        for sound in self.new:
            since = at - self.delays[0] - sound[0]
            due = sum(since >= s for s in self.ASKED_S)
            if due > sound[1]:
                sound[1] = due
                self.namer.ask(sound[0], since, b"".join(self.tape))

    def _look_for_stops(self):
        """Ask the encoder about the last two seconds whenever a look is due."""
        if self.looks and self.taped >= self.looks[0]:
            self.looks, ticks = [t for t in self.looks if t > self.taped], round(Look.SPAN_S / FRAME_S)
            if any(end + self.delays[1] + self.MINE_S > self.taped for _, end, *_ in self.sounds):
                own = np.concatenate([self.mine.take(self.taped - i * FRAME_S) for i in range(ticks)[::-1]])
                self.namer.ask((self.taped - self.delays[0], True), STOP, own.astype("<i2").tobytes())
            self.namer.ask((self.taped - self.delays[0], False), STOP, b"".join(list(self.tape)[-ticks:]))

    def played(self, samples, audible_at: float, rate: int):
        """Mono samples from -1 to 1 and when the SDK says they become audible."""
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        given = self._send(PLAYED, audible_at, rate, pcm.tobytes())
        if not len(samples) or np.abs(samples).max() < 1e-3:
            return
        self.mine.put(audible_at + self.delays[1], pcm.astype(float), rate)
        knows, end, last = self.process if given else None, audible_at + len(samples) / rate, self.sounds[-1] if self.sounds else None
        loud = 10 * math.log10(2 * float(np.mean(np.square(samples))) + 1e-9)  # a full tone reads 0 dB, as in ``hearing``
        if last and last[2] is knows and abs(last[1] - audible_at) < 0.1:
            last[1], last[3] = end, max(last[3], loud)
        else:
            self.sounds.append([audible_at, end, knows, loud])

    def snaps(self, audible_at: float, seconds: float):
        """Loopy is about to make a sharp little sound herself, a click for example. Its echo can be as loud and as sudden as anybody's, so whatever is
        sharp just then is hers. With no ``seconds`` it has been called off."""
        self.snapped = (audible_at, audible_at + seconds) if seconds else (-np.inf, -np.inf)

    def hush(self, now: float):
        while self.sounds and self.sounds[-1][0] >= now:
            self.sounds.pop()
        for sound in self.sounds:
            sound[1] = min(sound[1], now)
        self.mine.hush(now + self.delays[1])
        self._send(HUSH, now, RATE, b"")

    def moved(self, power: float, now: float):
        self._send(MOVED, now, RATE, np.float32(power).tobytes())

    def forget(self, now: float):
        """For the worker too this is a new room. What it still has to say about the old one is dropped."""
        self._clear()
        self.since = now
        self._send(FORGET, now, RATE, b"")
        if self.namer is not None:
            self.namer.forget()

    def _send(self, kind, at, rate, data):
        return self._give(HEADER.pack(kind, at, rate, len(data)), data)

    def _take(self, line):
        self.asked -= 1
        if line["at"] < self.since:
            return
        self.last = line["at"]
        self.lag.append(time.monotonic() - self.last)
        self.pulse = Beat(*line["beat"][:2], tuple(line["beat"][2]), *line["beat"][3:]) if line["beat"] else None
        self.voice = Voice(line["at"], *line["voice"]) if line["voice"] else None
        self.room.append(Hark(line["at"], *line["room"]))
        self.levels.append((line["at"], line["room"][0]))
        self.taps = tuple(at for at in line["taps"] if not self._doubtful(at))
        for at in line["new"]:
            if not self._doubtful(at) and (not self.new or at > self.new[-1][0] + self.APART_S):
                self.new.append([at, 0])
                self.fresh.append(at)
        self.seen.extend(Seen(kind, at) for kind, at in line["seen"] if kind not in ("bang", "clap") or not self._doubtful(at))
        if (stop := line.get("stop", 0)) and not self._doubtful(line["at"], sharp=False):  # no click sounds like that, and whoever says it as she clicks means it
            if self.namer is None or self.namer.fault is not None or not self.namer.looks:
                self.halts.extend([Halt(line["at"], "stop", False)] if stop > self.ALONE else ())
            elif not self.looks and self.taped > self.told + self.AGAIN_S:
                self.looks = [self.taped + s for s in self.LOOKS_S]
                self._look_for_stops()
        if tune := line.get("tune"):
            at, period, home, minor, plain, notes = tune
            self.sung = at, Tune(tuple(Note(*n) for n in notes), period, home, minor, plain)
        for kind, _ in line["seen"]:
            self.playing = kind == "music_start" or self.playing and kind != "music_stop"

    def _doubtful(self, at, sharp=True):
        """Whether a sound is older than the wake, or may be an echo of playback that this worker never got, or of a ``sharp`` little sound of hers."""
        return at < self.since or any(knows is not self.process for *_, knows, _ in self._own(at)) or sharp and self._snapped(at)

    def _snapped(self, at):
        return self.snapped[0] - .15 < at + self.delays[0] - self.delays[1] < self.snapped[1] + self.ECHO_S + .1

    def _own(self, at):
        """Everything Loopy played that may still echo at ``at``."""
        played = at + self.delays[0] - self.delays[1]
        return [sound for sound in self.sounds if sound[0] - 0.05 < played < sound[1] + self.ECHO_S]

    def _somebodys(self, sound):
        """Whether it cannot have been Loopy itself. The namer also hears a voice in what is left of Loopy's own."""
        own = self._own(sound.at)
        if self._snapped(sound.at):
            return False
        loud = max((level for at, level in self.levels if sound.at - 0.05 < at < sound.at + self.ASKED_S[-1]), default=-math.inf)
        return not own or sound.what != "speech" and loud > max(level for *_, level in own) + self.ECHO_DB

    # What the writer asks.

    def beat(self, now: float) -> Beat | None:
        """The next expected beat, or one that has just passed, or None without music."""
        return self.pulse if now - self.last < self.STALE_S else None

    def heard(self, now: float) -> list[Seen]:
        """What happened since the last call. It is Loopy's own doing only where the echo was louder than expected."""
        return self._drain(self.seen)

    def tune(self) -> tuple[float, Tune] | None:
        """Once after a song: when its last beat was, and what there is to hum of it."""
        sung, self.sung = self.sung, None
        return sung

    def names(self, now: float) -> list[Named]:
        """What sounds turned out to be since the last call, the likeliest name however unlikely. A sound is named twice."""
        told = [] if self.namer is None else self._drain(self.namer.told)
        if told:
            self.namer.lag.extend(now - at for at, *_ in told)
        return [sound for sound in (Named(*row) for row in told) if self._somebodys(sound)]

    def begun(self) -> list[float]:
        """When something that stands out began, whatever it was, since the last call."""
        return self._drain(self.fresh)

    def stops(self) -> list[Halt]:
        """Every word since the last call that may tell Loopy to stop, perhaps again once it is sure. None is Loopy's own."""
        for (at, mine), word, likely in () if self.namer is None else self._drain(self.namer.stops):
            if mine:
                self.said = at if likely > self.MINE else self.said
            elif likely > self.MAYBE and at > max(self.since, self.said + self.MINE_S):
                self.halts.append(Halt(at, word, likely > self.SURE))
                self.looks, self.told = ((), self.taped) if likely > self.SURE else (self.looks, self.told)
        return self._drain(self.halts)

    def harks(self) -> list[Hark]:
        """Every 20 ms of the room since the last call, for mirroring."""
        return self._drain(self.room)

    def speaking(self, now: float) -> Voice | None:
        """How somebody speaks now, or None while nobody does."""
        return self.voice if now - self.last < self.STALE_S else None

    @staticmethod
    def _drain(queue):
        out = list(queue)
        queue.clear()
        return out

"""What people are saying, a quarter of a second after they say it. For Loopy's body only: the conversation has its own ears.

    words = QuickWords(python, speaking=ears.speaking)
    await words.start()                       returns at once
    words.hear(pcm, captured_at)              every 20 ms frame that MicrophoneIngress makes, after ``ears.hear``
    words.played(samples, audible_at, rate)   every buffer the speaker takes, so that Loopy's own words are not taken for a guest's
    words.hush(now)                           playback was cut: what was to come will not sound
    words.forget(now)                         Loopy wakes: nothing from before now will be told
    words.lines()                             the newest state of the last few lines, oldest first

A model writes them down in ``words_worker``, on this computer, in a process and a Python of its own. Until that is
ready, and while it is being replaced, ``fault`` says why there are no words. Then the cloud's come, a second later.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import numpy as np

from loopy.sound.room_worker import LOOP_S, MIC_LATE_S
from loopy.sound.words_worker import FORGET, HEADER, OWN, QUIET, VOICE

LOG = logging.getLogger("loopy.words")
WORKER = Path(__file__).with_name("words_worker.py")
MODEL = "animaslabs_nemotron-speech-streaming-en-0.6b-mlx-8bit"


class Line(NamedTuple):
    key: int
    began: float  # when it was said, by the writer's clock, as RoomEars gives times
    words: str  # so far. The last one may still grow
    over: bool  # nothing will be added
    ended: float  # when the last of these words had been said


class QuickWords:
    READY_S = 60.0
    STALE_S = 3.0  # frames left unanswered for this long
    BEHIND = 1 << 16  # bytes waiting for a worker that no longer reads: two seconds
    KEPT = 8  # lines
    ECHO_S = 0.35  # an echo begins up to 0.2 s later than at the earliest, and then has to fade

    def __init__(self, python, model=None, *, speaking=None, over_me=False, late_s=MIC_LATE_S, loop_s=LOOP_S, command=None):
        """``python`` has mlx-audio. ``model`` is a folder, by default the one in ``models`` beside that Python's environment.

        ``speaking(now)`` says whether somebody other than Loopy speaks. Without it every sound is read, music too.
        ``over_me`` reads what is said over Loopy's own voice as well and trusts ``speaking`` to tell the two apart. That
        finds the guest who interrupts, and now and then takes a word of Loopy's own for a guest's.
        ``late_s`` and ``loop_s`` are those of ``RoomEars``.
        """
        model = model or Path(python).parent.parent.parent / "models" / MODEL
        self.command = command or [str(python), "-I", "-u", str(WORKER), str(model)]
        self.speaking, self.over_me, self.late_s, self.loop_s = speaking, over_me and speaking is not None, late_s, loop_s
        self.process = self.task = None  # the worker while it listens, and the task that keeps one
        self.why, self.lost, self.asked, self.since, self.run = "it has not started yet", 0, 0, -np.inf, 0
        self.sounds, self.recent, self.took = deque(maxlen=32), {}, deque(maxlen=200)
        self.lag = deque(maxlen=200)  # how long ago each of the last words had been said when it was written down

    @property
    def fault(self) -> str | None:
        """Why there are no words now."""
        return self.why if self.process is None else None

    async def start(self):
        """Does not wait for the model. One that fails to load is tried again like one that stops."""
        self.task = asyncio.create_task(self._keep(), name="quick-words")

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.task = None

    # What Play gives.

    def hear(self, pcm: bytes, captured_at: float):
        voice, own = self.speaking is None or self.speaking(captured_at), not self.over_me and self._own(captured_at)
        self.asked += self._send(OWN if own else VOICE if voice else QUIET, captured_at, pcm)

    def played(self, samples, audible_at: float, rate: int):
        if not len(samples) or np.abs(samples).max() < 1e-3:
            return
        end, last = audible_at + len(samples) / rate, self.sounds[-1] if self.sounds else None
        if last and abs(last[1] - audible_at) < 0.1:
            last[1] = end
        else:
            self.sounds.append([audible_at, end])

    def hush(self, now: float):
        while self.sounds and self.sounds[-1][0] >= now:
            self.sounds.pop()
        for sound in self.sounds:
            sound[1] = min(sound[1], now)

    def forget(self, now: float):
        self.since = now
        self.recent.clear()
        self._send(FORGET, now, b"")

    # What the body asks.

    def lines(self) -> list[Line]:
        return list(self.recent.values())

    def status(self) -> dict:
        took = sorted(self.took)
        return dict(fault=self.fault, lost=self.lost, ms=dict(p50=took[len(took) // 2], worst=took[-1]) if took else None)

    def _own(self, at):
        """Whether Loopy's own voice may be in the sound that arrives now."""
        return any(begin + self.loop_s - 0.05 < at < end + self.loop_s + self.ECHO_S for begin, end in self.sounds)

    def _send(self, kind, at, data):
        """Whether the worker got it. The microphone calls this, so it must not fail it."""
        if self.process is None:
            return False
        try:
            pipe = self.process.stdin
            if data and pipe.transport.get_write_buffer_size() > self.BEHIND:
                self.lost += 1
                return False
            pipe.write(HEADER.pack(kind, at, len(data)) + data)
        except Exception as exc:
            self.process, self.why = None, type(exc).__name__  # and _keep starts another
            return False
        return True

    async def _open(self):
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}  # nobody's keys
        process = await asyncio.create_subprocess_exec(*self.command, env=env, stdin=asyncio.subprocess.PIPE,
                                                       stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            if json.loads(await asyncio.wait_for(process.stdout.readline(), self.READY_S) or "{}") != {"ready": True}:
                raise RuntimeError("The model did not load")
        except BaseException:
            await self._kill(process)
            raise
        return process

    @staticmethod
    async def _kill(process):
        if process.returncode is None:
            process.kill()
        await process.wait()

    async def _keep(self):
        """Start a worker, read what it says, and start another when it has gone."""
        wait = 1.0
        while True:
            began, process = time.monotonic(), None
            try:
                process = self.process = await self._open()
                self.asked, self.run = 0, self.run + 1
                LOG.info("The body has ears for words")
                self.why = await self._read(process)
            except Exception as exc:
                self.why = type(exc).__name__
            finally:
                self.process = None
                self.recent = {key: line._replace(over=True) for key, line in self.recent.items()}  # nobody will finish them
                if process is not None:
                    await self._kill(process)
            wait = 1.0 if time.monotonic() - began > 60 else min(60.0, 2 * wait)
            LOG.error("The body's ears for words stopped (%s). Starting them again in %.0f s", self.why, wait)
            await asyncio.sleep(wait)

    async def _read(self, process):
        """Until the worker ends, breaks off or leaves frames unanswered. Returns why."""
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

    def _take(self, told):
        self.asked -= told["n"]
        if told["looks"]:
            self.took.append(told["ms"])
        if told["at"] < self.since:
            return
        for number, began, words, over, ended in told["lines"]:
            key = 1000 * self.run + number  # another worker counts from one again
            if words and (key not in self.recent or self.recent[key].words != words):
                self.lag.append(time.monotonic() - ended + self.late_s)
            self.recent[key] = Line(key, began - self.late_s, words, over, ended - self.late_s)
            while len(self.recent) > self.KEPT:
                del self.recent[next(iter(self.recent))]

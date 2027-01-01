"""What kind of line somebody is saying, asked again with every new word. A model answers in a process of its own.

    reader = LineReader(model_folder, python)
    await reader.start()
    reader.ask(key, own=False, words="Guess what", over=False)    at once. Only the newest question about a line waits
    reader.answers()                                              [(key, {act: chance})] since the last call

It says what a line is for, such as a joke, bad news or a call, and never what to do about it. While there is no worker,
or before it answers, nothing is known, and Loopy only listens.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from collections import deque
from pathlib import Path

LOG = logging.getLogger("loopy.lines")
WORKER = Path(__file__).with_name("lines_worker.py")


def asked(own, words, over):
    """The line as the model learned to read it. One that goes on ends in dots."""
    return f"{'loopy' if own else 'room'}: {words or '...'}{'' if over or not words else ' ...'}"


class LineReader:
    NAME = "line reader"
    READY_S, ANSWER_S = 60., 3.
    MANY = 8  # lines in one question

    def __init__(self, model, python, *, command=None):
        self.command = command or [str(python), "-I", "-u", str(WORKER), str(model)]
        self.process = self.task = self.device = None
        self.fault = "starting"
        self.names, self.waiting, self.found, self.took = [], {}, deque(maxlen=64), deque(maxlen=100)
        self.more = asyncio.Event()
        self.era = 0  # goes up when whatever was asked before is never going to be answered

    async def start(self):
        """Does not wait for the model. One that does not get ready in a minute is tried again like one that stops."""
        self.task = asyncio.create_task(self._keep(), name=self.NAME)

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.task = None
        await self._kill()

    def ask(self, key, *, own, words, over):
        """Whether the question was taken. While there is no worker it is not, and has to be asked again."""
        if not words or self.fault:
            return False
        self.waiting.pop(key, None)
        self.waiting[key] = own, words, over
        while len(self.waiting) > self.MANY:
            del self.waiting[next(iter(self.waiting))]
        self.more.set()
        return True

    def answers(self):
        found, self.found = list(self.found), deque(maxlen=64)
        return found

    def forget(self):
        """Whatever is still being worked out is no longer wanted. The worker may finish it, but nobody will hear of it."""
        self.waiting, self.found, self.era = {}, deque(maxlen=64), self.era + 1

    async def _open(self):
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH") if k in os.environ}  # nobody's keys
        self.process = await asyncio.create_subprocess_exec(*self.command, env=env, stdin=asyncio.subprocess.PIPE,
                                                            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=1 << 20)
        try:
            ready = json.loads(await asyncio.wait_for(self.process.stdout.readline(), self.READY_S) or "{}")
            self.names, self.device = [tuple(n) for n in ready["names"]], ready["device"]
        except BaseException:
            await self._kill()
            raise
        self.fault = None

    async def _kill(self):
        process, self.process = self.process, None
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()

    async def _keep(self):
        wait = 1.
        while True:
            began = time.monotonic()
            try:
                if self.process is None:
                    await self._open()
                while True:
                    await self._answer()
            except Exception as exc:
                self.fault = type(exc).__name__
            self.forget()
            await self._kill()
            wait = 1. if time.monotonic() - began > 60 else min(60., 2 * wait)
            LOG.error("The %s stopped (%s). Starting it again in %.0f s", self.NAME, self.fault, wait)
            await asyncio.sleep(wait)

    async def _answer(self):
        await self.more.wait()
        self.more.clear()
        lines, self.waiting = self.waiting, {}
        if not lines:
            return
        began, era = time.monotonic(), self.era
        rows = await self._reply(dict(id=0, texts=[asked(*q) for q in lines.values()]))
        self.took.append(time.monotonic() - began)
        if era != self.era:
            return
        for (key, (own, _, _)), row in zip(lines.items(), rows, strict=True):
            who = "loopy" if own else "room"
            self.found.append((key, {act: p for (w, act), p in zip(self.names, row, strict=True) if w == who}))

    async def _reply(self, question):
        self.process.stdin.write((json.dumps(question) + "\n").encode())
        await self.process.stdin.drain()
        reply = await asyncio.wait_for(self.process.stdout.readline(), self.ANSWER_S)
        if not reply:
            raise EOFError
        return json.loads(reply)["p"]

    def status(self):
        took = sorted(self.took)
        return dict(device=self.device, fault=self.fault, ms=dict(p50=round(1000 * took[len(took) // 2], 1), worst=round(1000 * took[-1], 1)) if took else None)

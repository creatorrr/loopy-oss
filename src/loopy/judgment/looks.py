"""What only pictures can tell: that somebody pets Loopy, shows it something, points, reaches, comes closer, arrives, looks away or conducts.

    reader = LookReader(model_folder, python)
    await reader.start()
    reader.see(frame, taken_at, pose)                 every camera picture and where the head was. One each quarter of a second is kept
    reader.hear(pcm, captured_at)                     every 20 ms of the microphone, and .played(..) and .hush(..) as for ``RoomEars``
    reader.know(asked, said)                          what System 2 asked for last, and Loopy's own words of the last seconds
    reader.answers()                                  [(when the newest picture was taken, {kind: chance})] since the last call

A model answers in a process of its own and is asked again with every picture kept, or as soon as it can. It says what is
happening and never what to do about it. While there is no worker, or before it answers, nothing is known.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import time
from collections import deque
from pathlib import Path

import numpy as np

from loopy.sound.room_worker import LOOP_S, MIC_LATE_S, RATE, Tape

LOG = logging.getLogger("loopy.looks")
WORKER = Path(__file__).with_name("looks_worker.py")
AGO = (4., 2., 1., .5, .25, 0.)  # seconds before the newest picture for each. Close together for motion, further back for what changed
EVERY_S, SOUND_S, SIZE = .25, 4., (320, 180)
IMAGE, AUDIO = "<|image|>", "<|audio|>"  # where a picture or a sound belongs in the question

KINDS = frozenset(("pet", "show_object", "point", "reach", "approach", "arrive", "look_away", "conduct", "dance", "clap", "laugh", "wave"))
SURE = .7  # a chance above which something is believed: about one false name a minute in ordinary scenes
STALE_S = 1.  # an answer older than this says nothing about now


def pointing(pose):
    """Where the head was, for the question: "head 12° left 3° down 5° tilted right"."""
    def side(v, more, less):
        return f" {abs(v):.0f}° {more if v > 0 else less}" if abs(v) >= 1.5 else ""
    return "head" + (side(pose[2], "left", "right") + side(pose[1], "down", "up") + side(pose[0], "tilted right", "tilted left") or " level")


def question(poses, asked="", said="", image=IMAGE, audio=AUDIO):
    """The text around the pictures and sounds, as the model learned to read it. ``poses`` say where the head was in each picture,
    so that what only Loopy's own movement moved is not taken for somebody who comes or goes."""
    pictures = " ".join(f"{f'{ago:.2g}s ago' if ago else 'now'}, {pointing(pose)} {image}" for ago, pose in zip(AGO, poses, strict=True))
    lines = ["Loopy is a small desk robot.", *([f"Direction: {asked}"] if asked else []), *([f'Loopy has just said: "{said[-240:]}"'] if said else [])]
    return "\n".join([*lines, f"Camera: {pictures}", f"Room sound: {audio}", f"Loopy's own voice: {audio}", "What is happening right now?"])


def six(pictures):
    """Of (when taken, picture, pose) rows the newest and those nearest to ``AGO`` before it, oldest first. A scene that has just begun repeats its first."""
    return [min(pictures, key=lambda p, at=pictures[-1][0] - ago: abs(p[0] - at)) for ago in AGO]


def spoken(scene):
    """What the question says of a ``Perceived``: the request System 2 has just made, and Loopy's own latest words."""
    orders = scene.orders
    return orders.text if orders and orders.ago < 12 else "", " ".join(o["words"] for o in scene.own if o["ago"] < 12)


class Noticed:
    """What the newest answer is sure of. Something that has been noticed goes on until it is no longer half as likely."""

    def __init__(self):
        self.now, self.at = {}, -math.inf

    def land(self, at, chances):
        """``at`` is when the answer arrived."""
        before = self(at)
        self.now, self.at = {k: p for k, p in chances.items() if k in KINDS and p >= (SURE / 2 if k in before else SURE)}, at

    def __call__(self, now):
        return self.now if now - self.at < STALE_S else {}


class _Sound(Tape):
    """The last seconds of the room or of Loopy's own voice, by when they sounded in the room."""

    HOLE, BURST = .06, .3  # stamps jitter, and several frames may arrive at once. Then a sound goes on where the one before ended

    def put(self, at, pcm, rate=RATE):
        end = self.end / RATE
        super().put(end if -self.BURST < at - end < self.HOLE else at, pcm, rate)

    def last(self, until):
        where = round(until * RATE) + np.arange(-round(SOUND_S * RATE), 0)
        return np.where((where >= self.end - self.LONG) & (where < self.end), self.pcm[where % self.LONG], 0).astype("<i2").tobytes()


class LookReader:
    READY_S, ANSWER_S = 90., 3.

    def __init__(self, model, python, *, late_s=MIC_LATE_S, loop_s=LOOP_S, roll_gain=1., command=None):
        """``late_s`` and ``loop_s`` are the delays of the microphone and of the echo, as for ``RoomEars``, and ``roll_gain`` is as for ``Watching``."""
        self.command = command or [str(python), "-I", "-u", str(WORKER), str(model)]
        self.late_s, self.loop_s, self.roll_gain = late_s, loop_s, roll_gain
        self.process = self.task = None
        self.fault, self.names, self.took, self.lag = "starting", [], deque(maxlen=100), deque(maxlen=100)  # the last is how old its newest sound was each time
        self.more, self.known = asyncio.Event(), ("", "")
        self.forget(-math.inf)

    async def start(self):
        """Does not wait for the model. One that does not get ready in time is tried again like one that stops."""
        self.task = asyncio.create_task(self._keep(), name="look-reader")

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.task = None
        await self._kill()

    # What Play gives.

    def see(self, frame, taken_at, pose):
        """``frame`` is BGR as the camera gives it, ``pose`` as for ``Watching``. The first one in each quarter of a second is kept."""
        if self.pictures and taken_at // EVERY_S <= self.pictures[-1][0] // EVERY_S or taken_at < self.since:
            return
        import cv2

        self.pictures.append((taken_at, cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB), (pose[0] * self.roll_gain, *pose[1:3])))
        self.more.set()

    def hear(self, pcm, captured_at):
        if captured_at - self.late_s >= self.since:
            self.room.put(captured_at - self.late_s, np.frombuffer(pcm, "<i2").astype(float))

    def played(self, samples, audible_at, rate):
        self.own.put(audible_at + self.loop_s - self.late_s, np.clip(samples, -1, 1) * 32767., rate)

    def hush(self, now):
        self.own.hush(now + self.loop_s - self.late_s)

    def know(self, asked, said):
        self.known = asked.replace("<|", ""), said.replace("<|", "")  # which would pass for a picture or a sound

    def forget(self, now):
        """Loopy wakes. Nothing from before now is shown again, and what is still being worked out is no longer wanted."""
        self.since, self.pictures, self.found = now, deque(maxlen=round(max(AGO) / EVERY_S) + 2), deque(maxlen=16)
        self.room, self.own = _Sound(), _Sound()

    def answers(self):
        found = list(self.found)
        self.found.clear()
        return found

    # The worker.

    async def _open(self):
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}  # nobody's keys
        self.process = await asyncio.create_subprocess_exec(*self.command, env=env, stdin=asyncio.subprocess.PIPE,
                                                            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        self.shown = set()  # pictures this worker has
        self.names = json.loads(await asyncio.wait_for(self.process.stdout.readline(), self.READY_S) or "{}")["names"]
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
                await self._open()
                LOG.info("The look reader is ready")
                while True:
                    await self._answer()
            except Exception as exc:
                self.fault = type(exc).__name__
            self.found.clear()
            await self._kill()
            wait = 1. if time.monotonic() - began > 60 else min(60., 2 * wait)
            LOG.error("The look reader stopped (%s). Starting it again in %.0f s", self.fault, wait)
            await asyncio.sleep(wait)

    async def _answer(self):
        await self.more.wait()
        self.more.clear()
        if not self.pictures:
            return
        began, chosen, found = time.monotonic(), six(self.pictures), self.found
        newest = chosen[-1][0]
        new = {at: picture for at, picture, _ in chosen if at not in self.shown}
        gone = self.shown.difference(at for at, *_ in self.pictures)
        self.shown = self.shown - gone | set(new)
        until = max(newest, self.room.end / RATE)
        ask = dict(pictures=[at for at, *_ in chosen], new=list(new), gone=list(gone), size=SIZE[::-1], samples=round(SOUND_S * RATE),
                   text=question([pose for *_, pose in chosen], *self.known))
        self.process.stdin.write(b"".join([json.dumps(ask).encode(), b"\n", *(p.tobytes() for p in new.values()), self.room.last(until), self.own.last(until)]))
        await self.process.stdin.drain()
        reply = await asyncio.wait_for(self.process.stdout.readline(), self.ANSWER_S)
        if not reply:
            raise EOFError
        self.took.append(time.monotonic() - began)
        self.lag.append(began - self.room.end / RATE)
        found.append((newest, dict(zip(self.names, json.loads(reply)["p"], strict=True))))  # into what ``forget`` has let go, if it has

    def status(self):
        took = sorted(self.took)
        return dict(fault=self.fault, ms=dict(p50=round(1000 * took[len(took) // 2], 1), worst=round(1000 * took[-1], 1)) if took else None)

"""The screen on Loopy's chest, for whoever has a picture for it: the real one, and one that only pretends.

    screen = Sticky(command, dict(host="192.0.2.60"))      or Pretended(folder)
    await screen.run()                                       for as long as Play runs. It ends with it, and never by itself
    await screen.show(picture, "a3", keep=False)             whether the glass shows it now. Takes some seconds
    screen.up, screen.battery, screen.why                    what is known of it
    screen.own                                               how often it has put up a picture of its own, so that ours is gone

The real one is a Seeed reTerminal Sticky behind ``chest_link``, a process of its own. When that dies or the screen is gone it is tried again, later each time,
and nobody waits for it: ``show`` says no, and that's all.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from pathlib import Path

from loopy.operator.chest_cards import greys, packed

LOG = logging.getLogger("loopy.chest")
LINK = Path(__file__).with_name("chest_link.py")
AGAIN_S = 60.  # the longest wait before the process is started again
ANSWERS_S = 15.  # so long the screen may take to fetch a picture and to show it
BUSY_S, TRIES = 3., 5  # when it is still at the picture before
SOON_S, LAST_S = .5, 6.  # at the end of Play, for the last picture, which often has to wait for the one before
LOW = 15  # percent


class Pretended:
    """Writes what it is shown into a folder, upright, for the simulator and the tests."""

    battery, why, up, own = 100, "", True, 0

    def __init__(self, folder, *, takes_s=0.):
        self.folder, self.takes_s, self.count = Path(folder), takes_s, 0
        self.touched = lambda x, y: None

    async def run(self):
        await asyncio.Event().wait()

    async def show(self, picture, ident, *, keep=False):
        await asyncio.sleep(self.takes_s)
        if not self.up:
            return False
        if picture is not None:
            self.count += 1
            self.folder.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(picture.save, self.folder / f"{self.count:03}.png")
        return True

    async def last(self, picture, ident, *, keep=False):
        await self.show(picture, ident, keep=keep)


class Sticky:
    def __init__(self, command, where):
        """``where`` is the address of the screen, and the key to it if it has one: dict(host=.., key=..)."""
        self.command, self.where = command, where
        self.process, self.waiting = None, {}  # {id: a future of what the screen says to it}
        self.up, self.battery, self.why, self.own = False, None, "not started", 0
        self.then = {}  # {id: whether there are greys once that is shown, and if the screen was busy}
        self.greyed = True  # whether what stands there has greys, or nobody knows. A quick picture in black and white after that would leave a ghost of it
        self.touched = lambda x, y: None

    async def run(self):
        wait = 1.
        while True:
            began = asyncio.get_running_loop().time()
            try:
                await self._listen()
                self.why = "its process ended"
            except FileNotFoundError:
                self.why = f"there is no Python with aioesphomeapi at {self.command[0]}"
            except Exception as wrong:
                self.why = type(wrong).__name__
            wait = 1. if asyncio.get_running_loop().time() - began > AGAIN_S else min(AGAIN_S, 2 * wait)
            LOG.warning("Nobody speaks with the screen on her chest (%s). Trying again in %.0f s", self.why, wait)
            await asyncio.sleep(wait)

    async def _listen(self):
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}  # nobody's keys
        self.process = process = await asyncio.create_subprocess_exec(*self.command, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                                      stderr=asyncio.subprocess.DEVNULL)
        try:
            self._say({k: v for k, v in self.where.items() if k in ("host", "key")})
            while line := await process.stdout.readline():
                self._take(json.loads(line))
        finally:
            self.up, self.process = False, None
            self._none()
            if process.returncode is None:
                process.kill()
            await process.wait()

    def _say(self, row):
        if self.process is None or self.process.stdin.is_closing():
            return False
        self.process.stdin.write(json.dumps(row).encode() + b"\n")
        return True

    def _none(self):
        for one in self.waiting.values():
            if not one.done():
                one.set_result("failed")

    def _take(self, row):
        for what in ("shown", "failed", "busy"):
            if what in row and (one := self.waiting.get(row[what])) is not None and not one.done():
                one.set_result(what)
                if what != "failed":
                    self.greyed = self.then[row[what]][what == "busy"]
        if row.get("shown") in ("resting", "blank"):
            self.own, self.greyed = self.own + 1, True
        if "link" in row:
            self.up, self.why = row["link"] == "up", row.get("why", "")
            LOG.info("The screen on her chest is %s", "there" if self.up else f"not there ({self.why})")
            if not self.up:
                self._none()
        if "battery" in row:
            if row["battery"] <= LOW < (self.battery or 100):
                LOG.warning("The screen on her chest has %d percent left", row["battery"])
            self.battery = row["battery"]
        if "touched" in row:
            self.touched(*row["touched"])

    async def show(self, picture, ident, *, keep=False, tries=TRIES, busy_s=BUSY_S):
        """``picture`` None says that what stands there under this ``ident`` is still true."""
        grey, file = (False, None) if picture is None else await asyncio.to_thread(lambda: (greys(picture), base64.b64encode(packed(picture)).decode()))
        for _ in range(tries):
            if not self.up:
                return False
            answer = self.waiting[ident] = asyncio.get_running_loop().create_future()
            before = self.greyed
            try:
                if not self._say(dict(show=file, id=ident, grey=grey or file is not None and before, keep=keep)):
                    return False
                self.then[ident], self.greyed = (before if file is None else grey, before), True  # until it says what stands there
                said = await asyncio.wait_for(answer, ANSWERS_S)
            except TimeoutError:
                return False
            finally:
                self.waiting.pop(ident, None)
                self.then.pop(ident, None)
            if said != "busy":
                return said == "shown"
            await asyncio.sleep(busy_s)
        return False

    async def last(self, picture, ident, *, keep=False):
        """At the end of Play. Nobody waits longer for it than for a moment."""
        if self.up:
            try:
                await asyncio.wait_for(self.show(picture, ident, keep=keep, tries=99, busy_s=SOON_S), LAST_S)
            except TimeoutError:
                pass

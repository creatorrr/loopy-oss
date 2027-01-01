"""The hat in Play: keeps the ear for its sensor going, and holds back a sleep until it is off. Nothing here can stop Play or hold up the body.

The ear is a process of its own (``devices/hat_radio``) in a Python of its own. When it dies, is refused Bluetooth or falls silent it is started
again, later each time, and until then nobody knows about the hat. What was last known still counts for her movements: see ``perception/hat``.

One sensor is known, by its address, in ``sensor.json`` under ``~/.local/share/loopy/hats``. ``loopy hats`` learns it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from pathlib import Path

from loopy.devices.hat_radio import DENIED, ON, decode
from loopy.perception.hat import Hat
from loopy.providers.gpt_context import encode

LOG = logging.getLogger("loopy.hats")
RADIO = Path(__file__).parents[1] / "devices/hat_radio.py"
QUIET_S = 8.  # the ear says something every two seconds
AGAIN_S = 60.  # the longest wait before it is started again, and the wait when Bluetooth is not allowed
ASKS_S = 60.  # she asks for the hat to be taken off, and the talk goes on for so long. Then only the body waits
REPLY_S = 8.  # an invitation to say something is no longer one after this
REFUSED = "Bluetooth is not allowed for this app. Allow it in System Settings, Privacy & Security, Bluetooth, and start this again"
KILLED = "macOS ended it, as it does when whoever started this may not use Bluetooth. Start it from Terminal"
UP = "She stays up and still because her hat is on, and lies down as soon as it is taken off."
LAST = "Nobody hears the hat's sensor now, but it was on when last heard of. "


def folder():
    return Path.home() / ".local/share/loopy/hats"


def command():
    return str(folder().parent / "hats-venv/bin/python"), "-I", "-u", str(RADIO)


def read(name):
    try:
        found = json.loads((folder() / name).read_text())
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def write(name, value):
    folder().mkdir(parents=True, exist_ok=True, mode=0o700)
    fresh = folder() / (name + ".new")
    fresh.write_text(json.dumps(value))
    os.replace(fresh, folder() / name)


def wear(host, motion, body, *, script=None):
    """Give her a hat with a sensor. The host, the writer and the streaming ``body`` all know of it from here on. Returns what has to run for that."""
    host.hats = Hats(host, command=command(), script=script)
    motion.hat = host.hats.hat
    body.wear(host.hats.hat)
    return host.hats.run


async def listen(command, take):
    """Give ``take`` every line of one ear until it ends or falls silent. Returns why."""
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}  # nobody's keys
    process = await asyncio.create_subprocess_exec(*command, env=env, stdin=asyncio.subprocess.DEVNULL,
                                                   stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        while line := await asyncio.wait_for(process.stdout.readline(), QUIET_S):
            take(json.loads(line))
        return KILLED if await asyncio.wait_for(process.wait(), QUIET_S) == -signal.SIGABRT else "its process ended"
    except TimeoutError:
        return "it no longer answers"
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()


class Hats:
    ASK = "Not yet: your hat is still on. Ask for it to be taken off, in a few words. You fall asleep by yourself once it is off."

    def __init__(self, host, *, command=None, script=None, wall=time.time):
        """``script`` is a file of reports to play instead of listening, each a line with ``at`` and ``raw`` or ``window``."""
        self.host, self.command, self.script, self.clock, self.wall = host, command, script, host.clock, wall
        self.hat, self.address = Hat(), None
        self.radio, self.why, self.kept = None, "not started", None
        self.asked_at = None  # when a sleep began to wait for the hat

    # Listening.

    async def run(self):
        if self.script is not None:
            return await self.play(self.script)
        if read("last.json").get("on") is True:
            self.hat.was_on()
        self.kept, wait = self.hat.on, 1.
        while True:
            began = self.clock()
            try:
                self.address = read("sensor.json").get("address")
                self.why = await listen(self.command, self.take)
            except FileNotFoundError:
                self.why = f"there is no Python with CoreBluetooth at {self.command[0]}"
            except Exception as exc:
                self.why = type(exc).__name__
            self.hat.lost()
            denied, self.radio = self.radio == DENIED, None
            if denied:
                self.why = REFUSED
            wait = AGAIN_S if denied else 1. if self.clock() - began > AGAIN_S else min(AGAIN_S, 2 * wait)
            LOG.warning("Nobody listens for the hat (%s). Trying again in %.0f s", self.why, wait)
            await asyncio.sleep(wait)

    async def play(self, script):
        rows = [json.loads(line) for line in Path(script).read_text().splitlines() if line.strip()]
        began, self.radio, self.why = self.clock(), ON, ""
        for row in rows:
            await asyncio.sleep(max(0., row["at"] - rows[0]["at"] - (self.clock() - began)))
            if row.get("lost"):
                self.hat.lost()
            elif (said := decode(row["raw"]) if "raw" in row else row) is not None and "window" in said:
                self.hat.report(self.clock(), said["window"] == 0, said.get("packet"), said.get("battery"))
        await asyncio.Event().wait()

    def take(self, row):
        """One line of the ear."""
        if "radio" in row:
            if row["radio"] != self.radio:
                self.radio = row["radio"]
                self.why = "" if self.radio == ON else REFUSED if self.radio == DENIED else f"Bluetooth is not on ({self.radio})"
            if self.radio != ON:
                self.hat.lost()
            if self.address is None:  # ``loopy hats`` may have learned it by now
                self.address = read("sensor.json").get("address")
        elif self.address is not None and row.get("address") == self.address:
            ago = min(5., max(0., self.wall() - row["at"]))
            self.hat.report(self.clock() - ago, row["window"] == 0, row.get("packet"), row.get("battery"))
            self.keep()

    def keep(self):
        """For the next start: if it is on now, nobody may take it to be off then."""
        on = bool(self.hat.on and not self.hat.bare)
        if on != self.kept:
            self.kept = on
            try:
                write("last.json", dict(on=on))
            except OSError as exc:
                LOG.warning("Cannot write down whether the hat is on (%s)", type(exc).__name__)

    # A sleep that waits.

    def in_the_way(self):
        return self.hat.keeps_her_up(self.clock())

    def ask(self):
        """She asks aloud. Whoever has just told her to sleep gets that as the answer already (``ASK``)."""
        self.tell(dict(kind="your_hat", now="You are about to be put to bed, and your hat is still on. You can't lie down in it.",
                       delivery="Ask for it to be taken off, in a few words of your own."), response=True)

    def holds_back(self):
        """Whether a sleep that was asked for has to wait. False once the hat is off, or after ``ASKS_S``. None if somebody wants something else by now."""
        now = self.clock()
        if self.asked_at is not None and not self.hat.waited_for and not self.hat.bare:
            self.asked_at = None
            return None
        if not self.in_the_way() or self.asked_at is not None and now - self.asked_at > ASKS_S:
            self.asked_at, self.hat.waited_for = None, False
            return False
        if self.asked_at is None:
            self.asked_at, self.hat.waited_for = now, True
        return True

    def forget_sleep(self):
        """She was woken, or fell asleep some other way."""
        if self.asked_at is not None:
            self.asked_at, self.hat.waited_for = None, False

    def look(self):
        """Somebody has looked: her head is bare."""
        self.hat.look()
        self.keep()

    # Telling.

    def say(self, content, aloud):
        """What has become of the hat, once the body has answered it. She may say something of her own accord only while that is so."""
        on = self.hat.on
        return self.tell(content, response=aloud, applicable=lambda: self.hat.on is on and not self.hat.waited_for)

    def tell(self, content, *, response, applicable=lambda: True):
        """One quiet fact for the voice, or an invitation to say something about it."""
        provider, runtime = self.host.provider, self.host.runtime
        if provider is None or not hasattr(provider, "enqueue_context"):
            return False
        scope = runtime.snapshot.scope
        return provider.enqueue_context(encode(dict(kind="response_opportunity", content=content) if response else content),
                                        provenance=f"hat:{self.clock():.1f}", response=response, expires_at=self.clock() + REPLY_S,
                                        applicable=lambda: runtime.is_current(scope) and applicable())

    def status(self):
        now = self.clock()
        out = dict(self.hat.status(now), listening=not self.why, **({"why": self.why} if self.why else {}))
        if self.script is None and self.address is None:
            out["why"] = "No sensor is known yet. Run loopy hats and bring the magnet to it"
        if self.hat.waited_for or getattr(self.host.motion, "waits_for_hat", False):
            out["stays_up"] = (LAST if self.hat.state(now) == "unknown" else "") + UP
        return out

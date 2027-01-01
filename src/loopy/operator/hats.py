"""``loopy hats``: in big letters, what the sensor in her hat says. It moves nothing and needs neither Play nor the robot.

The first time it learns which sensor is hers: the one close by that feels a magnet and then no more, or the other way round.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from types import SimpleNamespace

from loopy.runtime import hats

LETTERS = dict(O=(" ### ", "#   #", "#   #", "#   #", " ### "), N=("#   #", "##  #", "# # #", "#  ##", "#   #"),
               F=("#####", "#    ", "###  ", "#    ", "#    "), Q=(" ### ", "#   #", "  ## ", "     ", "  #  "))
SHOWS = dict(on=("ON", "42"), off=("OFF", "41"), unknown=("Q", "43"))  # letters, and the colour behind them
NEAR_DBM = -70  # weaker than this it is somebody else's door


class Bench(hats.Hats):
    def __init__(self, *, clock=time.monotonic, wall=time.time, **how):
        super().__init__(SimpleNamespace(clock=clock, provider=None, motion=None, runtime=None), wall=wall, **how)
        self.seen, self.changes = {}, 0

    def keep(self):
        """What Play writes down is Play's."""

    def take(self, row):
        if self.address is None and "window" in row and row.get("rssi", -99) >= NEAR_DBM:
            before = self.seen.get(row["address"])
            self.seen[row["address"]] = row["window"]
            if before is not None and before != row["window"]:
                hats.write("sensor.json", dict(address=row["address"]))
                self.address = row["address"]
        was = self.hat.on
        super().take(row)
        self.changes += was is not None and self.hat.on is not was

    def page(self):
        """The whole window as text."""
        now = self.clock()
        state, about = self.hat.state(now), self.status()
        word, colour = SHOWS[state]
        out = ["", "   LOOPY'S HAT", ""]
        blank = " " * (4 + 7 * len(word))
        for line in (blank, *("  " + "".join(LETTERS[c][i] + "  " for c in word) + "  " for i in range(5)), blank):
            out.append(f"   \033[1;30;{colour}m{line.replace('#', '█')}\033[0m")
        out += ["", "   " + dict(on="It is on: the sensor feels the magnet.", off="It is off: no magnet near the sensor.",
                                 unknown="Nobody knows." + (f" When last heard of it was {about['last_word']}." if about["last_word"] else ""))[state]]
        if self.address is None:
            out.append("   No sensor is known yet. Bring the magnet to the hat and take it away again." if self.radio == hats.ON else "   No sensor is known yet.")
        elif about["heard_s_ago"] is not None:
            since = f"for {about['for_s']} s, " if about["for_s"] is not None else ""
            out.append(f"   {since}last heard {about['heard_s_ago']} s ago, changed {self.changes} times, battery {about['battery']} %")
        if self.why:
            out.append(f"   Not listening: {self.why}.")
        elif about["flickers"]:
            out.append("   It changes fast. If nobody moves anything, shift the magnet a little.")
        return "\n".join([*out, "", "   Ctrl-C ends this."])


async def watch(bench, show):
    listening = asyncio.create_task(bench.run())
    try:
        while not listening.done():
            show("\033[H\033[2J" + bench.page())
            await asyncio.sleep(.2)
    finally:
        listening.cancel()
        await asyncio.gather(listening, return_exceptions=True)


def main(*, forget=False):
    if forget:
        (hats.folder() / "sensor.json").unlink(missing_ok=True)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(watch(Bench(command=hats.command()), lambda page: print(page, flush=True)))

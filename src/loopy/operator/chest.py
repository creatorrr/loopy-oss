"""``loopy chest``: tells the app where the screen on her chest is, and tries it. It moves nothing and needs neither Play nor the robot.

    loopy chest --at 192.0.2.60         from now on it is there. Asks for its key, if it has one, and shows nobody that
    loopy chest                         shows her lighthouse on it, and then says where somebody touches it
    loopy chest --show "Soup at eight"  as a message, --word TOASTER as in the game, --asleep as when she sleeps

Which way up it hangs it knows itself: "socket up" among its own switches.
"""

from __future__ import annotations

import asyncio
import contextlib
import getpass
import json
import os
from datetime import datetime

from loopy.operator import chest_cards as cards
from loopy.runtime import chest

COMES_S, TOUCHES_S = 30., 60.


def learn(where, key):
    chest.put(chest.private_place() / "screen.json", json.dumps(dict(host=where, **(dict(key=key) if key else {}))))


async def attempt(screen, picture, *, waits_s=TOUCHES_S, say=print):
    """Shows one picture and says what comes back. Returns whether it stands there."""
    clock = asyncio.get_running_loop().time
    screen.touched = lambda x, y: say(f"Touched {x} to the right and {y} down")
    running = asyncio.create_task(screen.run())
    try:
        end = clock() + COMES_S
        while not screen.up and clock() < end:
            await asyncio.sleep(.1)
        if not screen.up:
            say(f"The screen doesn't answer: {screen.why}")
            return False
        began = clock()
        shown = await screen.show(picture, f"try-{os.getpid()}", keep=False)
        say(f"It stands there after {clock() - began:.1f} s" if shown else f"It didn't take the picture. {screen.why}")
        if screen.battery is not None:
            say(f"Its battery has {screen.battery} percent")
        if shown and waits_s:
            say(f"Touch its four corners. This ends after {waits_s:.0f} s, or with Ctrl-C")
            await asyncio.sleep(waits_s)
        return shown
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


def main(args):
    if args.at:
        learn(args.at, getpass.getpass("The key of its API, or nothing if it has none: ").strip())
    now = datetime.now().astimezone()
    picture = cards.message(args.show, now) if args.show else cards.word(args.word) if args.word else cards.not_in() if args.asleep else cards.rest()
    if picture is None:
        print("That is too long for it, or has letters that it hasn't got")
        return 1
    with contextlib.suppress(KeyboardInterrupt):
        return 0 if asyncio.run(attempt(chest.screen_for(chest.private_place(), False), picture)) else 1
    return 0

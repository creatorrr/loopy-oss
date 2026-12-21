"""Temporary visual targets on the MacBook screen, visible to Reachy's camera."""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
import select
import sys
import time
from contextlib import asynccontextmanager


@asynccontextmanager
async def target(folder, *, initial='right'):
    """Keep Cocoa on its own main thread and out of the robot process."""
    process = await asyncio.create_subprocess_exec(
        sys.executable, '-m', 'loopy.operator.mac_target', str(os.getpid()),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        with (folder / 'partner-target.jsonl').open('x') as log:
            async def show(position):
                process.stdin.write((position + '\n').encode())
                await process.stdin.drain()
                line = await asyncio.wait_for(process.stdout.readline(), 5)
                if not line or json.loads(line)['position'] != position:
                    raise RuntimeError('Built-in Mac display target unavailable')
                log.write(line.decode())
                log.flush()

            await show(initial)
            yield show
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 2)
        except TimeoutError:
            process.kill()
            await process.wait()


def display(parent):
    import AppKit as ui
    from Quartz import CGDisplayIsBuiltin

    app = ui.NSApplication.sharedApplication()
    app.setActivationPolicy_(ui.NSApplicationActivationPolicyAccessory)
    screen, = [s for s in ui.NSScreen.screens() if CGDisplayIsBuiltin(int(s.deviceDescription()['NSScreenNumber']))]
    area = screen.visibleFrame()
    width, height = area.size.width, area.size.height * .65
    rect = ((area.origin.x, area.origin.y + area.size.height * .10), (width, height))

    class Ball(ui.NSView):
        position = .8
        sign = None

        def drawRect_(self, _):
            ui.NSColor.blackColor().setFill()
            ui.NSRectFill(self.bounds())
            if self.sign:
                for line, size, middle in zip(self.sign, (.32, .17), (.65, .29), strict=True):
                    text = ui.NSString.stringWithString_(line)
                    style = {ui.NSFontAttributeName: ui.NSFont.boldSystemFontOfSize_(height * size),
                             ui.NSForegroundColorAttributeName: ui.NSColor.whiteColor()}
                    extent = text.sizeWithAttributes_(style)
                    text.drawAtPoint_withAttributes_(((width - extent.width) / 2,
                                                       height * middle - extent.height / 2), style)
                return
            if self.position is None:
                return
            x, y, r = self.position * width, height / 2, min(height * .39, width * .15)
            ui.NSColor.redColor().setFill()
            ui.NSBezierPath.bezierPathWithOvalInRect_(((x-r, y-r), (2*r, 2*r))).fill()
            # A contrasting shape gives the tracker corners on the ball itself.
            star = ui.NSBezierPath.bezierPath()
            for i in range(10):
                a, d = i * math.pi / 5, r * (.30 if i % 2 else .72)
                point = x + d * math.sin(a), y + d * math.cos(a)
                (star.lineToPoint_ if i else star.moveToPoint_)(point)
            star.closePath()
            ui.NSColor.whiteColor().setFill()
            star.fill()

    panel = ui.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        rect, ui.NSWindowStyleMaskNonactivatingPanel, ui.NSBackingStoreBuffered, False)
    panel.setLevel_(ui.NSFloatingWindowLevel)
    panel.setHidesOnDeactivate_(False)
    view = Ball.alloc().initWithFrame_(((0, 0), (width, height)))
    panel.setContentView_(view)
    panel.orderFrontRegardless()
    started = time.monotonic()
    sweep = None
    while time.monotonic() - started < 300:
        os.kill(parent, 0)
        event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
            ui.NSEventMaskAny, ui.NSDate.dateWithTimeIntervalSinceNow_(.03), ui.NSDefaultRunLoopMode, True)
        if event:
            app.sendEvent_(event)
        if select.select([sys.stdin], [], [], 0)[0]:
            position = sys.stdin.readline().strip()
            if not position:
                break
            sweep = time.monotonic() if position == 'sweep' else None
            view.position = {'left': .2, 'right': .8, 'hidden': None, 'sweep': .8, 'sign': None}[position]
            # Generate the answer here. The app and the spoken prompt
            # have no access to the words or the number.
            view.sign = None
            if position == 'sign':
                view.sign = (random.choice(('MANGO', 'TULIP', 'LEMON', 'RAVEN')),
                             f"{random.choice(('HARBOR', 'TRAIL', 'FERRY', 'ISLAND'))} {random.randint(12, 98)}")
            view.display()
            entry = dict(position=position, t=time.monotonic())
            if view.sign:
                entry['lines'] = view.sign
            print(json.dumps(entry), flush=True)
        if sweep:
            progress = min(1., (time.monotonic() - sweep) / 5)
            view.position = .8 - .6 * progress
            view.display()
            if progress >= 1.:
                sweep = None
    panel.orderOut_(None)


if __name__ == '__main__':
    display(int(sys.argv[1]))

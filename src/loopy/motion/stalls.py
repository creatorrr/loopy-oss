"""Whether the robot gets its orders in time, and who was at work when it did not.

An order goes out every 10 or 20 ms, and the robot smooths nothing. While one is late the head stands still, then it jumps. The writer lives beside
everything else that this process does, so whatever keeps the interpreter or the event loop to itself holds the body up. That can be a thousand times
in an hour, and nothing else shows why. So it is counted while she is up, with what was at work meanwhile.
"""
from __future__ import annotations

import gc
import logging
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

LOG = logging.getLogger("loopy.body_orders")
LATE_S = .03
LOOK_S, AGAIN_S = .016, .005  # so long after the last order somebody looks who is at work, and again until the next one
MANY = 10  # in one minute are said in the log at once, one time while she is up
OURS = str(Path(__file__).resolve().parents[1]), "body_gym"
BEGINS = {"events.py", "thread.py", "threading.py"}  # where the event loop calls a task, and a thread its work
WAITING = {"threading.py", "selectors.py", "queue.py", "thread.py", "base_events.py", "socket.py", "connection.py"}  # a thread in there has nothing to do


class Stalls:
    def __init__(self, clock=time.monotonic):
        self.clock, self.at, self.closed, self.thread = clock, None, False, None
        self.seen = None, set()  # after which order somebody looked, and who was at work
        self.looks, self.usual, self.late_at = 0, Counter(), 0.  # where threads are when nothing is late
        self.collecting = self.collected = 0., 0.  # when the garbage collector last went through everything
        self._begin()

    def _begin(self):
        self.up_since, self.count, self.worst, self.lost, self.places = None, 0, 0., 0., Counter()
        self.lately, self.told = deque(maxlen=MANY), False

    def start(self):
        gc.callbacks.append(self._collector)
        self.thread = threading.Thread(target=self._look, name="body-orders", daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.closed = True
        self.rest(over=True)
        if self._collector in gc.callbacks:
            gc.callbacks.remove(self._collector)
        if self.thread is not None:
            self.thread.join(1)

    def order(self, up=True):
        """One has just gone out. In bed nobody sees whether it was late."""
        if not up:
            return self.rest(over=True)
        now = self.clock()
        if self.up_since is None:
            self.up_since = now
        if self.at is not None and now - self.at > LATE_S:
            self._late(now, now - self.at)
        self.at = now

    def rest(self, *, over=False):
        """None goes out for now, because the motors are off or the link is lost, or she is in bed."""
        self.at = None
        if over and self.up_since is not None:
            if self.count:
                LOG.info("%s", self)
            self._begin()
            if self.thread is not None and not self.closed:  # what an hour has left behind is looked through now, when nobody sees it, and not in a movement
                gc.unfreeze()
                gc.collect()
                gc.freeze()

    def _late(self, now, gap):
        self.count, self.worst, self.lost, self.late_at = self.count + 1, max(self.worst, gap), self.lost + gap, now
        began, ended = self.collected
        if began >= self.at and ended - began > gap / 3:
            self.places["the garbage collector"] += 1
        else:
            who = self._working() | (self.seen[1] if self.seen[0] == self.at else set())  # the writer may be the first that gets the interpreter back
            self.places.update(who or ("nobody seen",))
        self.lately.append(now)
        if len(self.lately) == MANY and now - self.lately[0] < 60 and not self.told:
            self.told = True
            LOG.warning("%s", self)

    def __str__(self):
        s = self.status()
        return (f"The body's orders were late {s['late']} times in {s['minutes']} minutes, by up to {s['worst_ms']} ms. "
                "At work meanwhile: " + ", ".join(f"{place} {n}" for place, n in s["at_work"].items()))

    def status(self):
        return dict(late=self.count, minutes=0. if self.up_since is None else round((self.clock() - self.up_since) / 60, 1),
                    worst_ms=round(1000 * self.worst), waited_s=round(self.lost, 2), at_work=dict(self.places.most_common(5)))

    # Who it was.

    def _collector(self, phase, info):
        if info["generation"] == 2:
            if phase == "start":
                self.collecting = self.clock()
            else:
                self.collected = self.collecting, self.clock()

    def _look(self):
        calm = 0.
        while not self.closed:
            at, now = self.at, self.clock()
            if at is not None and now >= at + LOOK_S:
                self.seen = at, self._working() | (self.seen[1] if self.seen[0] == at else set())
            elif at is not None and now - calm > 1 and now < at + LOOK_S / 2 and now - self.late_at > .2:  # just after one, whoever held it up is still there
                calm = now
                self.looks += 1
                self.usual.update(where for _, where in self._places())
                if self.looks >= 60:  # what was seen once does not stay for ever
                    self.looks, self.usual = 30, Counter({where: n // 2 for where, n in self.usual.items() if n > 1})
            time.sleep(.1 if at is None else max(AGAIN_S, at + LOOK_S - self.clock()))

    def _working(self):
        """What each thread has been asked to do, as the first function of this project in it, "app.py motor_writer" for the writer itself.
        Without the places where a thread is found as well when nothing is late: there it waits."""
        return {name for name, where in self._places() if self.usual[where] <= self.looks / 4}

    def _places(self):
        out = []
        for ident, top in sys._current_frames().items():
            if ident == threading.get_ident() or top.f_code.co_filename == __file__ or Path(top.f_code.co_filename).name in WAITING:
                continue
            code, frame = top.f_code, top
            while frame is not None and Path(frame.f_code.co_filename).name not in BEGINS:
                if any(where in frame.f_code.co_filename for where in OURS):
                    code = frame.f_code
                frame = frame.f_back
            out.append((f"{Path(code.co_filename).name} {code.co_name}", (top.f_code, top.f_lasti)))
        return out

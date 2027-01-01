"""The orders to the robot that go out late are counted, with who was at work."""
import asyncio
import gc
import logging
import sys
import threading
import time
import weakref

from loopy.motion.motion import Motion
from loopy.motion.stalls import Stalls
from loopy.providers.history import canonical


class Clock:
    now = 100.

    def __call__(self):
        return self.now


def orders(stalls, clock, *gaps, up=True):
    for gap in gaps:
        clock.now += gap
        stalls.order(up)


def test_only_a_late_order_counts_and_only_while_she_is_up(monkeypatch):
    monkeypatch.setattr(sys, "_current_frames", dict)  # whoever runs the tests may have threads of its own
    stalls = Stalls(clock := Clock())
    orders(stalls, clock, 0., .01, .02, .02, .048, .01, .09)
    assert stalls.status() == dict(late=2, minutes=0., worst_ms=90, waited_s=.14, at_work={"nobody seen": 2})
    stalls.rest()  # the motors were off for a while
    orders(stalls, clock, 5., .01)
    assert stalls.status()["late"] == 2
    orders(stalls, clock, .05, .05, up=False)
    assert stalls.status()["late"] == 0


def test_the_log_hears_of_many_at_once_and_of_all_when_she_goes_to_bed(caplog):
    caplog.set_level(logging.INFO, "loopy.body_orders")
    stalls = Stalls(clock := Clock())
    orders(stalls, clock, 0., *[.04, .01] * 9)
    assert not caplog.records
    orders(stalls, clock, *[.04, .01] * 30)
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    orders(stalls, clock, .02, up=False)
    orders(stalls, clock, .02, up=False)
    assert [r.levelname for r in caplog.records] == ["WARNING", "INFO"]
    assert "late 39 times" in caplog.text and "up to 40 ms" in caplog.text


def test_what_an_hour_has_left_behind_is_cleared_away_in_bed():
    class Thing:
        pass

    left, stalls = Thing(), Stalls().start()
    left.itself, gone = left, weakref.ref(left)
    try:
        stalls.order()
        gc.collect()
        gc.freeze()
        frozen = gc.get_freeze_count()
        del left
        stalls.order()
        assert gone() is not None
        stalls.order(up=False)
        assert gone() is None and gc.get_freeze_count() > frozen / 2  # a full collection freezes some hundred things by itself
    finally:
        stalls.close()
        gc.unfreeze()


def test_who_holds_the_interpreter_is_named():
    def works():
        while not done:
            canonical(talk)  # one call of C, which nobody can interrupt
            time.sleep(.05)

    def waits(gate):
        while not done:
            gate.acquire(timeout=.05)

    stalls, done, before = Stalls().start(), [], 0
    talk = [{"n": i, "words": "well you know " * 5} for i in range(250000)]
    others = [threading.Thread(target=works), threading.Thread(target=waits, args=(threading.Lock(),))]
    others[1].start()
    try:
        for i in range(400):
            stalls.order()
            time.sleep(.01)
            if i == 200:  # until then it has seen what is usual
                before = stalls.count
                others[0].start()
        assert stalls.count >= before + 3 and stalls.places.most_common(1)[0][0] == "history.py canonical" and not any("waits" in p for p in stalls.places), stalls.status()
    finally:
        done.append(True)
        stalls.close()
        for other in others:
            other.join()
    assert not stalls.thread.is_alive()


async def test_the_writer_tells_of_each_order():
    class Robot:
        sent = 0

        def set_target(self, **_):
            self.sent += 1

    motion, robot = Motion(track=False, halfway=True), Robot()
    told = []
    motion.stalls = type("Told", (), dict(order=lambda _, up=True: told.append(up), rest=lambda _: told.append(None)))()
    writing = asyncio.create_task(motion.run(robot))
    await asyncio.sleep(.2)
    motion.enabled = False
    await asyncio.sleep(.1)
    writing.cancel()
    assert told.count(True) == robot.sent > 5 and told[-1] is None

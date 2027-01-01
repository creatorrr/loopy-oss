"""Whether she has her hat on, from what the switch in it says. No radio here, no robot, and nothing that decides what she does about it.

A small door sensor lies in the hat and a magnet on her head. The switch closes when the two come nearer than about 25 mm and opens again at about 30,
so it says "on" while somebody still sets the hat down, and it says so about a second late. The sensor sends each report many times over for one or two
seconds, and now and then one without a change. On 27 December 2026 an untouched one was heard again after 302 seconds, a tilted one every 5.

    hat.report(now, on, packet, battery)    one report of the switch, as it comes. Its repeats count once
    hat.lost()                              nobody listens any more, so nothing newer can be known
    hat.state(now)                          "on", "off" or "unknown", and unknown is never off
    hat.worn(now)                           whether to move as if it were on: it is, or it was when last heard of
    hat.still(now)                          whether to keep still: hands are at it, or a sleep waits for it to come off
    hat.keeps_her_up(now)                   whether she must not lie down
    hat.news(now)                           "on" or "off", once, when a change that was heard as it happened has stood for a moment
    hat.look()                              somebody has looked, and her head is bare whatever the switch says
"""

from __future__ import annotations

from collections import deque

HANDS_S = 4.  # so long after a change somebody's hands are still at her head
HANDS_MOST_S = 20.  # and no longer than this in one go: a switch that flickers for a minute is no hand
SETTLED_S = 1.5  # a change that has stood for so long is one, and not the hat being shifted
BURST_S = 10.  # a number that comes again within this time is the same report
SILENT_S = 620.  # an untouched sensor is heard every 302 s, so this is two that never came
FLICKERS, FLICKER_S = 4, 12.  # so many changes in so long: the magnet sits at the edge of what the switch feels


class Hat:
    def __init__(self):
        self.on = None  # the last word of the switch, or None if there has never been one
        self.since = None  # when that changed, or None if nobody heard it change
        self.heard = None  # when the last report came
        self.battery = None
        self.listening = False  # whether the last word can still be trusted to be the last
        self.bare = False  # somebody has looked and said so. It holds until the switch closes anew
        self.waited_for = False  # a sleep waits for it to come off
        self.packets, self.changes, self.told = deque(maxlen=8), deque(maxlen=FLICKERS), None
        self.hands_since = None  # when somebody's hands came to it last

    def report(self, now, on, packet=None, battery=None):
        if packet is not None:
            if any(p == packet and now - t < BURST_S for t, p in self.packets):
                return
            self.packets.append((now, packet))
        first, heard_it = self.on is None, self.on is not None and self.listening
        self.heard, self.listening = now, True
        self.battery = self.battery if battery is None else battery
        if on == self.on:
            return
        self.on, self.since = on, now if heard_it else None
        if on or not first:
            if not self.changes or now - self.changes[-1] >= HANDS_S:
                self.hands_since = now
            self.changes.append(now)
        if on:
            self.bare = False
        if not heard_it:  # it was so when she began to listen, and nobody makes a remark about that
            self.told = on

    def lost(self):
        self.listening = False

    def was_on(self):
        """It was on when Play ended, and nothing has been heard of it since."""
        self.on = self.told = True

    def look(self):
        self.bare, self.waited_for, self.told = True, False, self.on
        self.changes.clear()

    def state(self, now):
        if self.on is None or not self.listening or now - self.heard > SILENT_S:
            return "unknown"
        return "on" if self.on else "off"

    def worn(self, now):
        return not self.bare and (bool(self.on) or self.flickers(now))

    def flickers(self, now):
        return len(self.changes) == FLICKERS and now - self.changes[0] < FLICKER_S

    def hands(self, now):
        """Whether somebody is putting it on or taking it off."""
        return bool(self.changes) and now - self.changes[-1] < HANDS_S and now - self.hands_since < HANDS_MOST_S

    def still(self, now):
        return self.waited_for or self.hands(now)

    def keeps_her_up(self, now):
        return self.worn(now) or self.hands(now)

    def news(self, now):
        if self.on is None or self.on == self.told or now - self.changes[-1] < SETTLED_S or self.flickers(now):
            return None
        self.told = self.on
        return "on" if self.on else "off"

    def status(self, now):
        return dict(state=self.state(now), last_word=None if self.on is None else "on" if self.on else "off",
                    for_s=None if self.since is None else round(now - self.since), heard_s_ago=None if self.heard is None else round(now - self.heard),
                    battery=self.battery, flickers=self.flickers(now), said_to_be_bare=self.bare)

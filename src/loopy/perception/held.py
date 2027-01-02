"""Whether somebody has her in their hands, from what people say, the alarms of the motion sensor and how the head sways. Nothing here decides what she does about it.

    held.hear(now, line, text)      all that somebody has said in this line so far, again with every new word
    held.meant(now, what, at)       what the quick decision has understood of a line that ended ``at``, whatever its words were: "up you go"
    held.alarm(now, free, at_hat)   ``footing.Balance`` has felt that she was moved. ``free`` unless a dance or a song runs, whose shaking passes for that, and ``at_hat``
                                    while somebody puts her hat on or takes it off, which shakes her too
    held.feel(now, reading)         every reading of the sensor
    held.step(now, still)           on every tick. ``still`` is whether nothing is sent to her body but the same pose again
    held.on                         whether she is in somebody's hands
    held.feels(now)                 whether she should rest for a moment, all of her, to feel whether she stands
    held.down(now)                  whether somebody is putting her down, and she should rest until she stands
    held.only_the_hat(now)          the switch in her hat has just said, a second late, whose hands those were

It begins with words about moving or holding her and an alarm. An alarm without a word may be her own dance.

It ends when she stands, and that has to be felt. Calm hands may hold her for minutes without another alarm.
The gyroscope can tell, but only while all of her rests: on the desk her own breath shook it by 1.3 degrees a second as a rule and by up to ten,
and calm hands sway by half a degree. So she rests for a moment now and then, and that is measured: the readings are averaged over ``BIN_S``, and of
the last four seconds counts how far such a mean lies from their middle, for eight in ten of them. What the chip tells by itself drops out, and a knock
at the desk does too. On one real robot on a desk that was .044 degrees a second and at most .049 over two seconds or more, and at most .18 over one
(three runs of ``tools/robot/ladder.py``, 37 rests, the longest of them 4.4 seconds). For hands there is only an estimate from pictures, in one plane:
about a third of a degree a second at the least over four seconds, and about one as a rule. No sensor has recorded hands so far.
"""

from __future__ import annotations

import logging
import math
import re
from collections import deque

import numpy as np

LOG = logging.getLogger("loopy.held")
IN_HANDS = "Loopy is in somebody's hands and doesn't dance until she stands again. Looks and small gestures are fine"
SAID_S = 60.  # words about it count for so long. Whoever asks first may take hold of her only half a minute later
AFTER_S = 5.  # and whoever lifts her first and says so then has said it soon enough
AGAIN_S = 30.  # so soon after she was thought to stand an alarm alone means the same hands
SETTLES_S, BIN_S = .6, .2  # so long after the last movement the head has stopped trembling
STANDS_S, STANDS_DPS = 4., .12  # so quiet for so long, and she stands. No hands should be so quiet for two, and the rest is for the fingers to be gone
SWAYS_S, SWAYS_DPS = 1., .25  # the desk never did this, so she need not go on resting for it
MOST_S = 6.  # a rest that has told neither is over after so long
FEELS_S, SOON_S = 10., .5  # between two rests, which in hands take less than two seconds each. And after an alarm, which may have been the desk
HAT_S = 3.  # an alarm so long before the switch in her hat says anything was the hands that brought it
PUTS_S = 40.  # from "I'm setting you down" it may take half of that until the hands are gone. Whoever thinks better of it does not leave her stiff for ever
LETS_GO_S = 150.  # nothing felt for so long, since the sensor is gone or she never rests, and she lets go of it. Hands may well give no alarm for two minutes

# "Take her hat off" and "turn Loopy's head" are about something else than her.
_HER = (r"(?:you|her|loopy)\b(?!'s)(?!(?: (?!(?:up|down|over|back|here|there|to|by|near|under|with|and|so|or|the|a|this|that|while|for|in|on|off|out|from)\b)\w+)?"
        r" (?:hats?|caps?|beanie|crown|helmet|ears?|antennas?|head|face|chin|eyes|gaze|screen|voice|volume)\b)")
_CARRY = re.compile(rf"\b(?:mov(?:e|ed|ing)|lift(?:ed|ing)?|carr(?:y|ied|ying)|h[eo]ld(?:ing)?|pick(?:ed|ing)?|grab(?:bed|bing)?|rais(?:e|ing)|tak(?:e|ing)|bring(?:ing)?|slid(?:e|ing)|turn(?:ing)?) (?:up )?{_HER}|\bin my (?:hands?|arms?|lap)\b")
_PUT = re.compile(rf"\b(?:put(?:ting)?|set(?:ting)?|plac(?:e|ing)|lay(?:ing)?|let(?:ting)?) {_HER} (?:(?:right|gently|slowly|carefully|just|all the way) )?(?:back|down|on|onto|there|here|over)")
_NOT = re.compile(r"\b(?<!why )(?:not|never|won't|can't|cannot|don't|didn't|wouldn't)(?: \w+){0,3} $")  # "I'm not going to move you"
_LATER = re.compile(r"\b(?:should i|shall i|want me to|when i|if i|before i|until i|after i)(?: \w+){0,2} $")  # and "do you want me to put you down?" is a question


def _plain(text):
    return re.sub(r"\s+", " ", re.sub(r"[.!?;:]+", " . ", re.sub(r"-|\[[^\]]*\]?", " ", text.lower().replace(",", " , ").replace("’", "'"))))


def carries(text):
    """How often this line speaks of moving or holding her. That it is asked first, "will you sink if I carry you", is as good."""
    text = _plain(text)
    return sum(not _NOT.search(text[:m.start()]) for m in _CARRY.finditer(text))


def puts_down(text):
    text = _plain(text)
    return sum(not (_NOT.search(text[:m.start()]) or _LATER.search(text[:m.start()])) for m in _PUT.finditer(text))


def sway(rows, now, seconds):
    """Degrees a second by which the head sways: ``rows`` are (when, its speed about three axes), and the last ``seconds`` of them count. None if some are missing."""
    bins = [[] for _ in range(round(seconds / BIN_S))]
    for at, spin in rows:
        if 0 <= (i := int((now - at) / BIN_S)) < len(bins):
            bins[i].append(spin)
    if min(map(len, bins), default=0) < 2:  # a link that stands still would pass for a robot that does
        return None
    means = np.array([np.mean(b, axis=0) for b in bins])
    return float(np.percentile(np.linalg.norm(means - np.median(means, axis=0), axis=1), 80))


class Held:
    def __init__(self, mode="on"):
        """With ``mode`` "log" it says in the log what it would have thought, and her body does not go by it."""
        self.mode = mode
        self.forget()

    def forget(self):
        self.since = None  # when it began
        self.carry_at = self.put_at = self.alarm_at = self.ended_at = self.sign_at = self.shaken_at = -math.inf  # the last words, alarm that counted, end, time that hands were felt, and alarm
        self.lines = {}  # what each line had said of it so far
        self.rows, self.last = deque(maxlen=400), None
        self.still_since, self.tries_at, self.measured_at = None, -math.inf, -math.inf
        self.said_so = False  # whether they had spoken of it, or an alarm alone meant the same hands again
        self.sways, self.ended = None, ""  # the last that was measured, and why it ended last

    @property
    def on(self):
        return self.since is not None

    def hear(self, now, line, text):
        *before, was, at = self.lines.get(line, (0, 0, -math.inf, now))
        new = carries(text), puts_down(text)
        if new[0] > before[0]:
            was, at, self.carry_at = self.carry_at, now, now
        elif new[0] < before[0]:  # "let me take her", and then "crown off"
            self.carry_at = was
            if self.on and self.since >= at and now - self.since < HAT_S:
                self.since, self.ended = None, "that was about something else"
        self.lines = dict([*self.lines.items()][-31:]) | {line: (*new, was, at)}
        if new[1] > before[1]:
            self.put_at = now
        if (new[0] > before[0] or new[1] > before[1]) and now - self.alarm_at < AFTER_S:
            self._begin(now)

    def meant(self, now, what, at):
        """``what`` is "takes" or "puts_down". It comes about a second after the words, and counts from when they were said. Without an alarm it means nothing here either."""
        if what == "takes":
            self.carry_at = max(self.carry_at, at)
        else:
            self.put_at = max(self.put_at, at)
        if at - self.alarm_at < AFTER_S and at > self.ended_at:
            self._begin(now)

    def alarm(self, now, free=True, at_hat=False):
        self.shaken_at = now
        if self.on:
            self.sign_at, self.tries_at = now, min(self.tries_at, now + SOON_S)  # that may have been the desk
        elif free:
            self.alarm_at = now
            if self._speaks_of_it(now) or not at_hat and (now - max(self.carry_at, self.put_at) < SAID_S or now - self.ended_at < AGAIN_S):
                self._begin(now)

    def _speaks_of_it(self, now):
        """Whether somebody has said so lately, and not of the time that is over."""
        return max(self.carry_at, self.put_at) > self.ended_at and now - max(self.carry_at, self.put_at) < SAID_S

    def only_the_hat(self, now):
        if self.on and not self.said_so and now - self.since < HAT_S:
            LOG.info("She is in nobody's hands. They were at her hat")
            self.since, self.ended = None, "they were at her hat"

    def _begin(self, now):
        if not self.on:
            LOG.info("She is in somebody's hands, %s", f"by an alarm {now - self.alarm_at:.0f} s ago and words {now - max(self.carry_at, self.put_at):.0f} s ago"
                     if now - max(self.carry_at, self.put_at) < SAID_S else f"again, {now - self.ended_at:.0f} s later")
            self.said_so = self._speaks_of_it(now)
            self.since = self.sign_at = now
            self.tries_at = now + SOON_S

    def _end(self, now, why):
        LOG.info("She is in nobody's hands any more after %.0f s: %s", now - self.since, why)
        self.since, self.ended_at, self.ended = None, now, why

    def down(self, now):
        return self.on and self.put_at > self.carry_at and now - self.put_at < PUTS_S

    def feels(self, now):
        return self.on and now >= self.tries_at

    def put_off(self, now, seconds=2.):
        """She has something else to do just now than to rest."""
        self.tries_at = max(self.tries_at, now + seconds)

    def step(self, now, still):
        self.still_since = None if not still else now if self.still_since is None else self.still_since
        if self.on and now - self.sign_at > LETS_GO_S:
            self._end(now, f"nothing was felt of any hands for {LETS_GO_S:.0f} s, and nothing of a desk either")

    def feel(self, now, reading):
        try:
            spin = [math.degrees(float(v)) for v in reading["gyroscope"]]
        except (KeyError, TypeError, ValueError):
            return
        if len(spin) != 3 or spin == self.last:  # the same reading once more
            return
        self.last = spin
        self.rows.append((now, spin))
        if not self.on or self.still_since is None or now - self.measured_at < BIN_S:
            return
        rested = now - max(self.still_since, self.shaken_at) - SETTLES_S  # "don't budge, up I carry you": she rests already, and the desk from before the alarm says nothing
        seconds = min(STANDS_S, int(rested / BIN_S + 1e-6) * BIN_S)
        if seconds < SWAYS_S - 1e-6 or (found := sway(self.rows, now, seconds)) is None:
            return
        self.measured_at, self.sways = now, found
        if found > SWAYS_DPS:
            self.sign_at = now
            if now >= self.tries_at:
                LOG.info("She sways by %.2f degrees a second, so she is still in somebody's hands", found)
                self.tries_at = now + FEELS_S
        elif seconds > STANDS_S - 1e-6 and found < STANDS_DPS:
            self._end(now, f"she stands, and sways by {found:.3f} degrees a second")
        elif rested > MOST_S and now >= self.tries_at:
            LOG.info("She sways by %.2f degrees a second, which may be hands or a desk", found)
            self.tries_at = now + FEELS_S

    def status(self, now):
        return dict(mode=self.mode, on=self.on, for_s=round(now - self.since) if self.on else None, sways_dps=self.sways and round(self.sways, 3), put_down=self.down(now), ended=self.ended)

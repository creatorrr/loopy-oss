"""How late Loopy hears and sees, measured between the Mac and the robot. Nothing moves, and no motor is switched on.

    delays.py --dry-run                                      the whole way against stand-ins whose delays are known
    delays.py --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52    the real thing, on the Mac, about six minutes
    delays.py ... --look                                     only say whether the robot's camera can read the Mac's screen
    delays.py ... --sound-only                               without pictures: with its motors off Loopy's head lies tucked, and its camera sees its own shell
    delays.py --again FOLDER                                 work out the sound of a kept session once more

The Mac plays clicks, bangs, claps, words and music. Its own microphone says when each was in the air, and the robot's
microphones bring them back twice, side by side: by the way that the conversation uses (``media``) and by the quick one
(``quick_media``). The Mac's screen shows a dial with a dot that goes round once in two seconds, so every picture from the
robot's camera tells when it was taken. Pictures have only one way at a time, and the rounds take turns.

Whose delay is whose. A click that the Mac plays and hears itself has gone through its speaker and its microphone. CoreAudio
says how long each of them takes and stamps every sample, so their sum can be checked before anything is measured. What
the sum is off by is split between the two, and half of it is the doubt. The screen cannot be checked like that. macOS
says when a picture will be there, and the display needs a moment for it: between 2 and 27 ms, which is the doubt.

What it writes goes to a folder of its own under ~/loopy-data/sessions. Pictures are read and never kept. Sound is kept
until it has been worked out, and longer only with --keep or if that failed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes as ct
import difflib
import heapq
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from functools import cache
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in map(str, (ROOT / "src", ROOT, ROOT / "research/body-gym")) if p not in sys.path]

from scipy.ndimage import median_filter  # noqa: E402
from scipy.signal import correlate, resample_poly  # noqa: E402

from loopy.devices.audio import AudioBridge  # noqa: E402
from loopy.perception.watching import Watching  # noqa: E402
from loopy.sound.names import fetched  # noqa: E402
from loopy.sound.room import NamerWorker, RoomEars  # noqa: E402
from loopy.sound.room_worker import LOOP_S, MIC_LATE_S, QUICK_LATE_S  # noqa: E402
from loopy.sound.words import QuickWords  # noqa: E402
from tools.robot.looked import just_now  # noqa: E402

HARDWARE = os.environ.get("LOOPY_HARDWARE_ID", "configure-your-reachy")
RATE, SPOKEN = 16000, 24000  # samples a second, for the ears and for the Mac's speaker
FRAME_S = .02
WAYS = "ordinary", "quick"
TURNS = ("ordinary", "quick", "quicker", "ordinary", "ordinary", "quicker", "quick", "ordinary")  # pictures. "quicker" also takes away the SDK's own wait
PICTURE_FPS = 15  # how often Play asks for one
GOOD_S = .015  # a median that may be off by more than this is not good enough to build on
ROUGH_S = .040  # but a word or a name comes so unevenly that this will do
GUESS = dict(ordinary=MIC_LATE_S, quick=QUICK_LATE_S)  # what the ears are told until it has been measured again
DISTANCE_S = .002  # how unequal the ways of a sound through the room may be
clock = time.monotonic


class Trouble(Exception):
    """The measurement ends here, and this says why."""


# What the Mac plays ---------------------------------------------------------------------------------

WORDS = (("yellow", "window", "seven", "garden", "morning", "carpet"), ("paper", "orange", "kitchen", "hammer", "river", "candle"),
         ("button", "table", "winter", "monkey", "purple", "blanket"), ("pencil", "market", "summer", "basket", "finger", "island"))
LINES = ("We walked along the beach.", "She put the letter in a drawer.", "The train was late again today.", "He painted the old wooden chair.")

CLAP_S = .35


class Sound(NamedTuple):
    kind: str
    at: float  # seconds after the round's sound began
    pcm: np.ndarray  # at SPOKEN
    what: str = ""

    @property
    def over(self):
        return self.at + len(self.pcm) / SPOKEN


def burst(fall_ms, low, high, seconds, seed):
    n = int(seconds * SPOKEN)
    spectrum, hz = np.fft.rfft(np.random.default_rng(seed).normal(size=n)), np.fft.rfftfreq(n, 1 / SPOKEN)
    x = np.fft.irfft(np.where((hz > low) & (hz < high), spectrum, 0), n) * np.exp(-np.arange(n) / SPOKEN * 1000 / fall_ms)
    x[:24] *= np.linspace(0, 1, 24)
    return x / np.abs(x).max()


def click(k):
    """25 ms that sweep up or down through the spectrum, so that it is found to the sample even in a room with echoes."""
    t = np.arange(int(.025 * SPOKEN)) / SPOKEN
    x = np.sin(2 * np.pi * 700 * .025 / np.log(9) * (np.exp(t / .025 * np.log(9)) - 1)) * np.hanning(len(t))
    return .6 * (x if k % 2 else x[::-1])


def bang(k):
    x = .8 * burst(60, 60, 5000, .35, k) + .5 * burst(120, 60, 300, .35, k + 50)
    return .85 * x / np.abs(x).max()


def clap(k):
    return .75 * burst(9, 700, 5000, .12, k)


def music(seconds):
    """Two chords a bar at 120 beats a minute, with a drum on every beat."""
    x = np.zeros(int(seconds * SPOKEN))

    def put(at, sound, loud):
        x[at:at + len(sound)] += loud * sound[:max(0, len(x) - at)]

    k = np.arange(SPOKEN // 2) / SPOKEN
    for i in range(int(seconds * 2)):
        at, chord = i * SPOKEN // 2, ((220, 277.2, 329.6), (196, 246.9, 293.7), (174.6, 220, 261.6), (196, 246.9, 293.7))[i // 4 % 4]
        put(at, sum(np.sin(2 * np.pi * f * h * k) / h for f in chord for h in (1, 2, 3, 4)) * np.exp(-k / .6), .06)
        put(at, np.sin(np.pi * chord[0] * k) * np.exp(-k / .3), .25)
        put(at, burst(30, 300, 6000, .2, i) if i % 2 else burst(25, 40, 200, .2, i), .5)
        for off in (0, SPOKEN // 4):
            put(at + off, burst(6, 5000, 11000, .05, i + 90), .15)
    return .5 * x / np.abs(x).max()


def trimmed(pcm):
    """Without the quiet before and after, so that a word ends where it ends."""
    n = SPOKEN // 100
    level = np.sqrt(np.square(pcm[:len(pcm) // n * n].reshape(-1, n)).mean(1))
    loud = np.flatnonzero(level > level.max() * .03)
    pcm = pcm[loud[0] * n:(loud[-1] + 1) * n]
    return np.asarray(.7 * pcm / np.abs(pcm).max(), float)


def round_of(number, say):
    """Everything that one round plays, and for how long. Rounds of one ``number`` are the same."""
    out, t, rng = [], 2., np.random.default_rng(number)

    def add(kind, pcm, then, what=""):
        nonlocal t
        out.append(Sound(kind, round(t, 4), pcm, what))
        t += then

    for k in range(6):
        add("click", click(k), rng.uniform(.4, .65))
    t += .6
    for k in range(4):
        add("bang", bang(10 * number + k), 1.35)
    for k in range(2):
        for j in range(3):  # one knock may be anything. The ears tell of a clap at the second
            add("clap", clap(100 + 10 * number + 3 * k + j), CLAP_S, str(j + 1))
        t += 1.6
    for word in WORDS[number]:
        pcm = trimmed(say(word))
        add("word", pcm, len(pcm) / SPOKEN + .45, word)
    t += 1.3  # and the line is over
    pcm = trimmed(say(LINES[number]))
    add("line", pcm, len(pcm) / SPOKEN + 1.4, LINES[number].rstrip(".").split()[-1])
    add("music", music(5.5), 5.8)
    for k in range(3):  # so that sound missing during the music shows
        add("tick", click(k), .4)
    return out, t


def own_voice():
    """What Loopy's own speaker plays at the end."""
    rng = np.random.default_rng(99)
    at = np.cumsum([1., *rng.uniform(.5, .8, 11)])
    return [Sound("click", round(float(t), 4), click(k)) for k, t in enumerate(at)], float(at[-1]) + .5


def laid(sounds, seconds):
    x = np.zeros(round(seconds * SPOKEN))
    for s in sounds:
        i = round(s.at * SPOKEN)
        x[i:i + len(s.pcm)] += s.pcm[:max(0, len(x) - i)]
    return x


# The dial on the screen -----------------------------------------------------------------------------

CANVAS = 1280, 800
TURN_S = 2.  # once round. Nothing is that late
MIDDLE, RING, DOT = (850, 400), 250, 40
CORNERS = ((25, 25), (1105, 25), (1105, 625), (25, 625))  # of the four marks, clockwise
MARK = 150
SPOKES = np.arange(360)


@cache
def marks():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def portrait():
    """A photograph of a face for the eyes to work on: the public domain one that comes with matplotlib, where the eyes' Python has it."""
    python = Path(os.environ.get("REACHY_FACE_PYTHON", Path.home() / ".local/share/loopy/simulator-face-venv/bin/python"))
    for path in python.parent.parent.glob("lib/python3*/site-packages/matplotlib/mpl-data/sample_data/grace_hopper.jpg"):
        return cv2.imread(str(path))[20:440, 45:465]
    return None


def dial(face=None):
    """The screen without the dot."""
    picture = np.full((CANVAS[1], CANVAS[0], 3), 190, np.uint8)
    for k, (x, y) in enumerate(CORNERS):
        picture[y - 20:y + MARK + 20, x - 20:x + MARK + 20] = 255
        picture[y:y + MARK, x:x + MARK] = cv2.aruco.generateImageMarker(marks(), k, MARK)[..., None]
    cv2.circle(picture, MIDDLE, RING, (0, 0, 0), 2 * DOT + 50, cv2.LINE_AA)
    if face is not None:
        picture[200:600, 110:510] = cv2.resize(face, (400, 400), interpolation=cv2.INTER_AREA)
    return picture


def dot(at):
    """Where on the canvas the dot is at a time. It starts at the top and goes round clockwise."""
    turn = 2 * math.pi * (at % TURN_S) / TURN_S
    return MIDDLE[0] + RING * math.sin(turn), MIDDLE[1] - RING * math.cos(turn)


class Dial:
    """Reads the dial in the robot's pictures. The head is still, so the marks are looked for only now and then."""

    AGAIN = 15  # pictures

    def __init__(self):
        self.finder = cv2.aruco.ArucoDetector(marks(), cv2.aruco.DetectorParameters())
        self.spots, self.whole, self.seen, self.count, self.wide = None, None, [], 0, 0.
        turn, self.around = np.radians(SPOKES), np.exp(1j * np.radians(SPOKES))
        self.places = np.array([[(MIDDLE[0] + r * np.sin(a), MIDDLE[1] - r * np.cos(a)) for a in turn] for r in RING + np.arange(-24, 25, 12)], np.float32)

    def look(self, gray):
        """Find the marks, and with them where every place of the dial is in the picture."""
        corners, ids, _ = self.finder.detectMarkers(gray)
        found = {int(k): c.reshape(4, 2) for k, c in zip(ids.ravel(), corners, strict=True) if k < 4} if ids is not None else {}
        self.seen = sorted(found)
        if not found:
            return
        there = np.array([(x + dx, y + dy) for k in found for x, y in [CORNERS[k]] for dx, dy in ((0, 0), (MARK, 0), (MARK, MARK), (0, MARK))], np.float32)
        plane, _ = cv2.findHomography(there, np.concatenate([*found.values()]))
        if plane is None:
            return
        spots = cv2.perspectiveTransform(self.places.reshape(-1, 1, 2), plane).reshape(*self.places.shape)
        x, y = spots[..., 0], spots[..., 1]
        inside = ((x > 4) & (x < gray.shape[1] - 5) & (y > 4) & (y < gray.shape[0] - 5)).all(0)
        self.whole = np.array([inside[np.arange(k - 14, k + 15) % 360].all() for k in SPOKES])  # all of a dot there would be in the picture
        self.spots = spots  # last, since ``advice`` is asked from another thread and takes it that the rest is there
        edge = cv2.perspectiveTransform(np.array([[(0, 400)], [(1280, 400)]], np.float32), plane).reshape(2, 2)
        self.wide = float(np.linalg.norm(edge[1] - edge[0]))

    def read(self, gray):
        """The time that the dot shows, from 0 to TURN_S, or nan."""
        self.count += 1
        if self.spots is None or self.count % self.AGAIN == 0:
            self.look(gray)
        if self.spots is None:
            return math.nan
        ring = cv2.remap(gray, self.spots[..., 0], self.spots[..., 1], cv2.INTER_LINEAR, borderValue=0).astype(float).mean(0)
        low, high = np.median(ring), ring.max()
        light = np.clip(ring - (low + high) / 2, 0, None)
        middle = (light * self.around).sum() / max(light.sum(), 1e-9)
        turn = float(np.angle(middle) / (2 * math.pi) % 1)
        if high - low < 30 or abs(middle) < .9 or not self.whole[int(360 * turn) % 360]:  # no dot, light in more than one place, or at the edge
            self.count = -1  # and look for the marks again with the next picture
            return math.nan
        return turn * TURN_S

    def advice(self):
        """What the owner could do about it."""
        if not self.seen:
            return "the camera does not see the Mac's screen"
        if self.spots is not None and not self.whole.all():
            x, y = self.spots.mean((0, 1))
            side = ("left" if x < 640 else "right") if abs(x - 640) / 640 > abs(y - 360) / 360 else "top" if y < 360 else "bottom"
            return f"the dial leaves the picture at the {side}"
        return f"the screen is {self.wide:.0f} of 1280 pixels wide" + (", which is small: move it nearer" if self.wide < 260 else "")


def screen(parent, show=True):
    """Show the dial on the built-in display. Runs alone in a process, because AppKit wants the main thread. Without ``show`` nothing appears."""
    import select

    import AppKit as ui
    import Quartz as q

    app = ui.NSApplication.sharedApplication()
    app.setActivationPolicy_(ui.NSApplicationActivationPolicyAccessory)
    place, = [s for s in ui.NSScreen.screens() if q.CGDisplayIsBuiltin(int(s.deviceDescription()["NSScreenNumber"]))]
    area = place.visibleFrame()
    scale = min(area.size.width / CANVAS[0], area.size.height / CANVAS[1])
    size = CANVAS[0] * scale, CANVAS[1] * scale
    corner = area.origin.x + (area.size.width - size[0]) / 2, area.origin.y + (area.size.height - size[1]) / 2
    panel = ui.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        (corner, size), ui.NSWindowStyleMaskNonactivatingPanel, ui.NSBackingStoreBuffered, False)
    panel.setLevel_(ui.NSFloatingWindowLevel)
    panel.setHidesOnDeactivate_(False)
    panel.setIgnoresMouseEvents_(True)
    panel.contentView().setWantsLayer_(True)
    layer = panel.contentView().layer()
    picture = cv2.cvtColor(dial(portrait()), cv2.COLOR_BGR2BGRA)
    source = q.CGDataProviderCreateWithCFData(picture.tobytes())
    layer.setContents_(q.CGImageCreate(*CANVAS, 8, 32, 4 * CANVAS[0], q.CGColorSpaceCreateWithName(q.kCGColorSpaceSRGB),
                                       q.kCGImageAlphaNoneSkipFirst | q.kCGBitmapByteOrder32Little, source, None, False, q.kCGRenderingIntentDefault))
    spot = q.CALayer.layer()
    spot.setBounds_(((0, 0), (2 * DOT * scale, 2 * DOT * scale)))
    spot.setCornerRadius_(DOT * scale)
    spot.setBackgroundColor_(ui.NSColor.whiteColor().CGColor())
    layer.addSublayer_(spot)
    drawn = []  # (when macOS says this refresh will be there, and when the dot had been moved for it)

    class Turn(ui.NSObject):
        def step_(self, link):
            at = link.targetTimestamp()  # by the clock of time.monotonic
            x, y = dot(at)
            q.CATransaction.begin()
            q.CATransaction.setDisableActions_(True)
            spot.setPosition_((x * scale, (CANVAS[1] - y) * scale))  # AppKit counts from the bottom
            q.CATransaction.commit()
            q.CATransaction.flush()
            drawn.append((at, clock()))
            if len(drawn) == 60:
                print(json.dumps(dict(refresh_s=float(np.median(np.diff([t for t, _ in drawn[10:]]))))), flush=True)

    turn = Turn.alloc().init()
    link = place.displayLinkWithTarget_selector_(turn, "step:")
    link.addToRunLoop_forMode_(ui.NSRunLoop.mainRunLoop(), ui.NSRunLoopCommonModes)
    if show:
        panel.orderFrontRegardless()
    until = clock() + 1200
    try:
        while clock() < until and not select.select([sys.stdin], [], [], 0)[0]:  # whoever opened it closes the pipe
            os.kill(parent, 0)
            event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                ui.NSEventMaskAny, ui.NSDate.dateWithTimeIntervalSinceNow_(.05), ui.NSDefaultRunLoopMode, True)
            if event:
                app.sendEvent_(event)
    finally:
        link.invalidate()
        panel.orderOut_(None)
        at, done = np.array(drawn or [(0, 0)]).T
        step = float(np.median(np.diff(at))) if len(at) > 1 else 0.
        print(json.dumps(dict(drawn=len(at), too_late=int((done > at).sum()), skipped=int((np.diff(at) > 1.5 * step).sum()))), flush=True)


# What comes back ------------------------------------------------------------------------------------


class Tape:
    """Sound in the pieces it came in: when each was handed over, and when it says that its first sample was."""

    def __init__(self, rate=RATE):
        self.rate, self.rows = rate, []

    def add(self, pcm, stamp, given=None):
        self.rows.append((clock() if given is None else given, stamp, np.asarray(pcm, np.int16)))

    def arrays(self):
        rows = list(self.rows)
        return dict(rate=self.rate, given=np.array([r[0] for r in rows]), stamp=np.array([r[1] for r in rows]),
                    size=np.array([len(r[2]) for r in rows], int), pcm=np.concatenate([np.zeros(0, np.int16), *(r[2] for r in rows)]))


class Track:
    """A tape that has been put together, at 16 kHz."""

    def __init__(self, rate, given, stamp, size, pcm):
        self.given, self.stamp, scale = given, stamp, RATE / int(rate)
        self.first, self.size, self.pcm = (np.cumsum(size) - size) * scale, size * scale, pcm.astype(np.float32) / 32768
        if scale != 1:
            part = math.gcd(RATE, int(rate))
            self.pcm = resample_poly(self.pcm, RATE // part, int(rate) // part).astype(np.float32)
        # The stamps without what a stall of the network does to a few of them. Good enough to know where to look.
        self.steady = median_filter(stamp - self.first / RATE, 51, mode="nearest") + self.first / RATE if len(stamp) else stamp

    def piece(self, i):
        return np.clip(np.searchsorted(self.first, i, "right") - 1, 0, len(self.first) - 1)

    def at(self, i):
        """When sample ``i`` is said to have been."""
        p = self.piece(i)
        return self.stamp[p] + (i - self.first[p]) / RATE

    def near(self, t):
        """The sample that is about from ``t``."""
        p = np.clip(np.searchsorted(np.maximum.accumulate(self.steady), t, "right") - 1, 0, len(self.first) - 1)
        return round(self.first[p] + np.clip((t - self.steady[p]) * RATE, 0, self.size[p]))

    def since(self, t):
        """The first sample of the piece that is said to be from ``t`` or later."""
        p = np.searchsorted(self.stamp, t)
        return int(self.first[p]) if p < len(self.first) else len(self.pcm)


@cache
def _kept(n):
    hz = np.fft.rfftfreq(n, 1 / RATE)
    return (hz > 400) & (hz < 7000)


def clear(x):
    """Without the rumble of a room."""
    return np.fft.irfft(np.fft.rfft(x) * _kept(len(x)), len(x))


def find(track, sounds, begin, wait=1.7):
    """The sample at which each sound begins in ``track``, nan where it cannot be told. All of them come within ``wait`` seconds after ``begin``."""
    clicks, start, none = [s for s in sounds if s.kind == "click"], track.since(begin), np.full(len(sounds), np.nan)
    at = np.array([c.at for c in clicks])
    there = track.pcm[start:start + round((clicks[-1].over + .05 + wait) * RATE)]
    want = resample_poly(laid([c._replace(at=c.at - at[0]) for c in clicks], clicks[-1].over + .05 - at[0]), 2, 3)
    if len(there) <= len(want):
        return none
    match = np.abs(correlate(clear(there), clear(want), "valid", "fft"))
    first = int(match.argmax())
    if match[first] < 7 * np.median(match):
        return none
    # Where some sound is missing between the clicks, only those on one side of it are where the first one says.
    i = start + first + (at - at[0]) * RATE
    zeros = track.steady[track.piece(i)] + (i - track.first[track.piece(i)]) / RATE - at
    found = max((_each(track, sounds, zero) for zero in {np.median(zeros), zeros.min(), zeros.max()}), key=lambda x: np.isfinite(x).sum())
    return found if np.isfinite(found).sum() >= len(sounds) / 2 else none  # if most of them are not there, none of them was


def _each(track, sounds, zero):
    """The same, once it is known by the stamps when all of it began."""
    slack, found = round(.08 * RATE), np.full(len(sounds), np.nan)
    for n, s in enumerate(sounds):  # by the stamps, because sound may be missing in between
        i, want = track.near(zero + s.at) - slack, resample_poly(s.pcm[:int(.4 * SPOKEN)], 2, 3)
        there = track.pcm[max(i, 0):max(i, 0) + len(want) + 2 * slack]
        if i >= 0 and len(there) == len(want) + 2 * slack:
            found[n] = i + int(np.abs(correlate(clear(there), clear(want), "valid", "fft")).argmax())
    moved = found - np.array([s.at for s in sounds]) * RATE
    alone = [not (np.abs(np.delete(moved, n)[max(0, n - 3):n + 3] - moved[n]) < .003 * RATE).any() for n in range(len(moved))]
    found[alone] = np.nan  # what no other sound near it agrees with was something else
    return found


class Ears(RoomEars):
    """The ears of Play, and when they told what."""

    def __init__(self, way, **settings):
        super().__init__(late_s=GUESS[way], **settings)
        self.way, self.when_told, self.beats = way, [], []

    def _take(self, line):
        super()._take(line)
        now = clock()
        self.when_told += [(self.way, kind, at, now) for kind, at in line["seen"]]
        if self.pulse is not None:
            self.beats.append((self.way, self.pulse.at, now))


class Namer(NamerWorker):
    def __init__(self, way, encoder):
        super().__init__(encoder)
        self.way, self.named = way, []

    def _take(self, line):
        about = self.about.get(line["n"])
        super()._take(line)
        if about is not None:
            self.named.append((self.way, line["what"][0][0], about, clock()))


class Words(QuickWords):
    """The body's ears for words, and when they told which."""

    def __init__(self, python, speaking):
        super().__init__(python, speaking=speaking)
        self.told = []

    def _take(self, told):
        super()._take(told)
        self.told += [(line[2], clock()) for line in told["lines"]]


class Eyes(Watching):
    """The eyes of Play, and when they had answered."""

    def __init__(self):
        super().__init__()
        self.told = []

    def _look(self):
        before = self.frames
        super()._look()
        if self.frames > before:
            _, taken, _, people = self.picture  # which also remembers whoever was there a moment ago
            self.told.append((self.done[1], self.clock(), sum(p.seen_at >= taken for p in people)))


class Pictures:
    """Takes every picture that Play's camera reader hands on, lets the eyes have it, and reads the dial in a thread of its own."""

    def __init__(self, eyes):
        self.eyes, self.dial, self.how, self.rows, self.missed, self.last = eyes, Dial(), "ordinary", [], 0, clock()
        self.waiting = queue.Queue(maxsize=8)
        threading.Thread(target=self._run, name="dial", daemon=True).start()

    def offer_frame(self, frame, *, received_at, sequence=None):
        self.last = received_at
        if self.eyes is not None:
            self.eyes.offer_frame(frame, received_at=received_at, sequence=sequence)
        try:
            self.waiting.put_nowait((frame, received_at, self.how))
        except queue.Full:
            self.missed += 1

    def _run(self):
        while (one := self.waiting.get()) is not None:
            frame, at, how = one
            self.rows.append((at, how, self.dial.read(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))))

    def close(self):
        self.waiting.put(None)


# The Mac and the robot ------------------------------------------------------------------------------


class Stamp(ct.Structure):
    _fields_ = [("sample", ct.c_double), ("host", ct.c_uint64), ("scale", ct.c_double), ("word", ct.c_uint64), ("smpte", ct.c_byte * 24),
                ("flags", ct.c_uint32), ("reserved", ct.c_uint32)]


class Buffer(ct.Structure):
    _fields_ = [("channels", ct.c_uint32), ("size", ct.c_uint32), ("data", ct.c_void_p)]


class Buffers(ct.Structure):
    _fields_ = [("count", ct.c_uint32), ("first", Buffer)]


TURN = ct.CFUNCTYPE(ct.c_int32, ct.c_uint32, *[ct.POINTER(Stamp), ct.POINTER(Buffers)] * 2, ct.POINTER(Stamp), ct.c_void_p)


class CoreSound:
    """The Mac's own microphone and speaker by CoreAudio, which stamps every sample. GStreamer keeps these stamps to itself."""

    def __init__(self):
        from loopy.operator.mac_audio import builtin_devices

        self.audio, libc = ct.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio"), ct.CDLL(None)
        base = (ct.c_uint32 * 2)()
        libc.mach_timebase_info(base)
        self.tick = base[0] / base[1] / 1e9  # and mach time is the clock of time.monotonic
        for name in ("Start", "Stop", "DestroyIOProcID"):
            getattr(self.audio, "AudioDevice" + name).argtypes = [ct.c_uint32, ct.c_void_p]
        self.audio.AudioDeviceCreateIOProcID.argtypes = [ct.c_uint32, TURN, ct.c_void_p, ct.POINTER(ct.c_void_p)]
        self.mic, self.speaker = builtin_devices()
        self.running = []

    def value(self, thing, key, scope="glob", kind=ct.c_uint32):
        where, size = (ct.c_uint32 * 3)(*(int.from_bytes(k.encode(), "big") for k in (key, scope)), 0), ct.c_uint32()
        self.audio.AudioObjectGetPropertyDataSize(thing, where, 0, None, ct.byref(size))
        data = (kind * (size.value // ct.sizeof(kind)))()
        if not size.value or self.audio.AudioObjectGetPropertyData(thing, where, 0, None, ct.byref(size), data):
            raise Trouble(f"CoreAudio does not tell {key} of a built-in device")
        return data[0]

    def late(self, device, scope):
        """Seconds between the stamp of a sample and the air, as Apple gives them."""
        stream = self.value(device, "stm#", scope)
        return (self.value(device, "ltnc", scope) + self.value(stream, "ltnc")) / self.value(device, "nsrt", kind=ct.c_double)

    def run(self, device, each):
        def turn(_device, _now, given, given_at, wanted, wanted_at, _client):
            each(given, given_at, wanted, wanted_at)
            return 0

        proc, ident = TURN(turn), ct.c_void_p()
        if self.audio.AudioDeviceCreateIOProcID(device, proc, None, ct.byref(ident)) or self.audio.AudioDeviceStart(device, ident):
            raise Trouble("The Mac's own microphone or speaker cannot be opened")
        self.running.append((device, ident, proc))

    def stop(self, device):
        for one in [r for r in self.running if r[0] == device]:
            self.audio.AudioDeviceStop(*one[:2])
            self.audio.AudioDeviceDestroyIOProcID(*one[:2])
            self.running.remove(one)

    def listen(self):
        """A tape that goes on until ``close``. Its stamps are the converter's."""
        tape = Tape(int(self.value(self.mic, "nsrt", kind=ct.c_double)))

        def each(given, given_at, _wanted, _wanted_at):
            first = given.contents.first
            pcm = np.frombuffer(ct.string_at(first.data, first.size), "<f4")[::first.channels]  # one of the microphones is enough
            tape.add(np.clip(pcm, -1, 1) * 32767, given_at.contents.host * self.tick)

        self.run(self.mic, each)
        return tape

    async def check(self, tape):
        """(seconds that the microphone is late, how sure that is, what the two delays differ from Apple's numbers together)."""
        sounds, long = own_voice()
        pcm = resample_poly(laid(sounds, long), int(self.value(self.speaker, "nsrt", kind=ct.c_double)), SPOKEN).astype("<f4")
        began, place = [], [0]

        def each(_given, _given_at, wanted, wanted_at):
            first = wanted.contents.first
            some = np.repeat(pcm[place[0]:place[0] + first.size // 4 // first.channels], first.channels).tobytes()
            ct.memset(first.data, 0, first.size)
            ct.memmove(first.data, some, len(some))
            began.append(wanted_at.contents.host * self.tick)
            place[0] += first.size // 4 // first.channels

        self.run(self.speaker, each)
        try:
            await asyncio.sleep(long + .4)
        finally:
            self.stop(self.speaker)
        if not began:
            raise Trouble("The Mac's own speaker does not play")
        there = find(Track(**tape.arrays()), sounds, began[0], wait=.4)
        if np.isfinite(there).sum() < 6:
            raise Trouble("The Mac did not hear its own clicks. Turn its volume up, and check that this program may use the microphone")
        into, out = self.late(self.mic, "inpt"), self.late(self.speaker, "outp")
        both = float(np.nanmedian(Track(**tape.arrays()).at(there) - [s.at for s in sounds])) - began[0]
        off = both - into - out
        return into + off / 2, abs(off) / 2 + .002, off

    def close(self):
        for device in {r[0] for r in self.running}:
            self.stop(device)


def project_locks():
    """This tree's lock, and the main checkout's where it can only be found by hand: a worktree's .git means nothing on the Mac."""
    from loopy.devices.devices import owner_lock_path

    locks = [owner_lock_path(ROOT, HARDWARE)]
    if (ROOT / ".git").is_file():
        main = Path((ROOT / ".git").read_text().split(":", 1)[1].strip()).parents[2]
        for folder in (main, ROOT.parent / main.name):
            if (folder / ".git").is_dir():
                locks.append(folder / ".reachy-app.lock")
    found = list(dict.fromkeys(path.resolve() for path in locks))
    if not any((path.parent / ".git").exists() for path in found):
        raise Trouble("The project's lock cannot be found from here. Run this from the project's worktree")
    return found


def others(host):
    """Whoever on this Mac, the Linux machine included, is connected to the robot. The daemon does not tell who listens."""
    found = subprocess.run(["/usr/sbin/lsof", "-nP", "-i", f"@{host}"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    if found.returncode not in (0, 1) or found.stderr.strip():
        raise Trouble(f"Cannot tell who is connected to the robot: {found.stderr.strip()[:200]}")
    return sorted({" ".join(line.split()[:2]) for line in found.stdout.splitlines()[1:]})


def elements(bin_, kind):
    """All elements of one kind in a pipeline."""
    from gi.repository import Gst

    found, every = [], bin_.iterate_recurse()
    while True:
        status, element = every.next()
        if status == Gst.IteratorResult.RESYNC:
            found = []
            every.resync()
        elif status != Gst.IteratorResult.OK:
            return found
        elif element.get_factory() is not None and element.get_factory().get_name() == kind:
            found.append(element)


def counts(element, names):
    """What an element says of its packets since it began."""
    stats = element.get_property("stats")
    return {name.removeprefix("num-"): int(stats.get_value(name)) for name in names if stats is not None and stats.has_field(name)}


class Stream:
    """The SDK's media, its two ways for sound and its three for pictures."""

    PACKETS, DECODER = ("num-pushed", "num-lost", "num-late", "num-duplicates"), ("num-gap", "plc-num-samples")

    def __init__(self, media):
        from gi.repository import Gst

        from loopy.devices.quick_media import jitter_buffers

        self.media, self.pipeline, self.sink = media, media.audio._pipeline_record, media.camera._appsink_video
        self.arrived, self.sound = [], None
        self.buffers = {media: jitter_buffers(self.pipeline, media) for media in ("audio", "video")}
        if not all(self.buffers.values()):
            raise Trouble("What holds back sound and pictures cannot be found in the SDK's pipeline")
        self.waits = [b.get_property("latency") for b in self.buffers["video"]]
        self.rate = next(iter(elements(self.pipeline, "videorate")), None)
        pad = (self.rate or self.sink).get_static_pad("sink")
        self.probe = pad, pad.add_probe(Gst.PadProbeType.BUFFER, lambda *_: (self.arrived.append(clock()), Gst.PadProbeReturn.OK)[1])

    def tap(self, hear):
        from loopy.devices.quick_media import QuickSound

        self.sound = QuickSound(self.pipeline, hear)
        return self.sound

    def pictures(self, how):
        from loopy.devices.quick_media import quicken_pictures

        if how == "ordinary":
            for buffer, wait in zip(self.buffers["video"], self.waits, strict=True):
                buffer.set_property("latency", wait)
            self.sink.set_property("sync", True)
        else:
            quicken_pictures(self.pipeline, self.sink)
        if self.rate is not None:  # the SDK's videorate gives a picture away only when the next one has come, unless it may not repeat any
            self.rate.set_property("drop-only", how == "quicker")

    def counters(self):
        def all_of(buffers, decoders=()):
            total = Counter()
            for element, names in [*((b, self.PACKETS) for b in buffers), *((d, self.DECODER) for d in decoders)]:
                total.update(counts(element, names))
            return dict(total)

        own = self.sound and self.sound.own
        return dict(ordinary=all_of(self.buffers["audio"], elements(self.pipeline, "opusdec")),
                    quick=dict(pushed=self.sound.sent, lost=self.sound.lost) | all_of((), elements(own, "opusdec")) if own else {},
                    pictures=all_of(self.buffers["video"]))

    def close(self):
        self.probe[0].remove_probe(self.probe[1])
        if self.sound is not None:
            self.sound.close()


class Real:
    """The Mac and the robot. ``open`` refuses unless the robot is ours, free and without power in its motors."""

    def __init__(self, host):
        self.host, self.owned, self.failed = host, contextlib.AsyncExitStack(), 0
        self.ours, self.motors, self.drawn = False, "nobody has read them", {}

    async def open(self, tell):
        from loopy.devices.devices import robot_owner, shared_lock_path
        from loopy.devices.health import RobotHealth
        from loopy.runtime.session import Paths, runtime_status

        self.owned.enter_context(robot_owner(*project_locks(), shared_lock_path(HARDWARE)))
        paths = Paths()
        if paths.config.exists() and await runtime_status(json.loads(paths.config.read_text())):
            raise Trouble("Play is running. End it first")
        if there := await asyncio.to_thread(others, self.host):
            raise Trouble(f"Somebody is connected to the robot already: {', '.join(there)}")
        self.health = self.owned.enter_context(RobotHealth(self.host))
        if why := await self.at_rest():
            raise Trouble(why)
        self.ours = True
        tell("the robot is ours, free, and its motors are off")
        self.awake = subprocess.Popen(["/usr/bin/caffeinate", "-dims", "-w", str(os.getpid())])
        self.owned.callback(self.awake.terminate)
        self.sound = CoreSound()
        self.owned.callback(self.sound.close)
        self.mic = self.sound.listen()
        await asyncio.sleep(1.)
        self.mac_in, self.mac_sure, off = await self.sound.check(self.mic)
        tell(f"the Mac's microphone is {1000 * self.mac_in:.0f} ms late, give or take {1000 * self.mac_sure:.0f}. "
             f"Speaker and microphone together are {1000 * off:+.0f} ms from Apple's numbers")
        await self._show(tell)
        await self._connect(tell)

    async def at_rest(self):
        """Why the robot may not be used, or None. Reads the nine torque registers as the production End does."""
        from loopy.runtime.app import health_snapshot
        from loopy.runtime.hardware import HardwareController

        state = await asyncio.to_thread(health_snapshot, self.health, HARDWARE)
        holder = await asyncio.to_thread(self.health.get, "/api/daemon/robot-app-lock-status")
        if holder.get("state") != "free":
            return f"The daemon says that the robot belongs to {holder.get('state')} {holder.get('holder_name') or ''}"
        if await asyncio.to_thread(self.health.get, "/api/move/running"):
            return "The daemon is playing a movement for somebody"
        if state["control_mode"] != "disabled":
            return "The motors are on, so somebody may be using them. This measurement wants them off and does not touch them"
        on = [m["name"] for m in await HardwareController(None, None, self.host, HARDWARE).read_motors() if m["torque"]]
        return f"These motors have power: {', '.join(on)}" if on else None

    async def _show(self, tell):
        process = await asyncio.create_subprocess_exec(sys.executable, "-P", str(Path(__file__).resolve()), "--screen", str(os.getpid()),
                                                       stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        self.window = process
        self.owned.push_async_callback(self._hide)
        try:
            self.refresh = json.loads(await asyncio.wait_for(process.stdout.readline(), 12) or "{}")["refresh_s"]
        except (TimeoutError, KeyError):
            raise Trouble("The dial does not turn. The Mac's screen has to be on and unlocked") from None
        tell(f"the dial is on the Mac's screen, at {1 / self.refresh:.0f} pictures a second"
             + (". That is too few to time Loopy's pictures by. Low Power Mode may be on" if self.refresh / 2 + .008 > GOOD_S else ""))

    async def _hide(self):
        self.window.stdin.close()
        try:
            self.drawn = json.loads(await asyncio.wait_for(self.window.stdout.readline(), 3) or "{}")
            await asyncio.wait_for(self.window.wait(), 2)
        except (TimeoutError, ValueError):
            self.window.kill()
            await self.window.wait()

    async def _connect(self, tell):
        from reachy_mini import ReachyMini

        from loopy.devices.devices import prepare_media

        class Quiet(ReachyMini):
            def set_automatic_body_yaw(self, enabled):
                return None  # opening the SDK sets this policy, and it is not ours to change

        mini = self.owned.enter_context(Quiet(host=self.host, connection_mode="network", spawn_daemon=False, media_backend="webrtc", log_level="WARNING"))
        try:
            await prepare_media(mini.media)
        except TimeoutError:
            raise Trouble("The robot's sound did not start within 20 seconds") from None
        # Play's microphone reader learns from the earliest frame how old all others are, and that has to be one that was held
        # back like them. Play itself starts to read seconds later than this.
        await asyncio.sleep(2.)
        await asyncio.to_thread(self.health.reset_connection)
        self.media, until = mini.media, clock() + 20
        while await asyncio.to_thread(self.media.get_frame) is None:
            if clock() > until:
                raise Trouble("The robot sends sound but no pictures")
        self.stream = Stream(self.media)
        self.owned.callback(self.stream.close)
        tell("sound and pictures are arriving")

    def say(self, words):
        from loopy.operator.mac_audio import synthesize

        return synthesize(words).astype(float)

    async def speak(self, pcm):
        """Through the Mac's own speaker, whatever the default is. Its volume stays as it is."""
        from gi.repository import Gst

        pipe = Gst.parse_launch(f'appsrc name=pcm format=time caps="audio/x-raw,format=F32LE,channels=1,rate={SPOKEN},layout=interleaved" '
                                f"! audioconvert ! audioresample ! osxaudiosink device={self.sound.speaker}")
        try:
            pipe.set_state(Gst.State.PLAYING)
            buffer = Gst.Buffer.new_wrapped(pcm.astype("<f4").tobytes())
            buffer.pts, buffer.duration, until = 0, len(pcm) * Gst.SECOND // SPOKEN, clock() + len(pcm) / SPOKEN + 4
            pipe.get_by_name("pcm").emit("push-buffer", buffer)
            pipe.get_by_name("pcm").emit("end-of-stream")
            while (said := pipe.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)) is None and clock() < until:
                await asyncio.sleep(.02)
            if said is None or said.type != Gst.MessageType.EOS:
                raise Trouble("The Mac's speaker stopped playing")
        finally:
            pipe.set_state(Gst.State.NULL)

    def tap(self, hear):
        return self.stream.tap(hear)

    def pictures(self, how):
        self.stream.pictures(how)

    def counters(self):
        return self.stream.counters()

    @property
    def arrived(self):
        return self.stream.arrived

    async def state(self):
        """(before, after, the robot's clock). Ends everything if the robot is lost or no longer at rest."""
        def ask():
            before = clock()
            return before, self.health.get("/api/state/full"), clock()

        try:
            before, state, after = await asyncio.to_thread(ask)
            mode, there = state["control_mode"], datetime.fromisoformat(state["timestamp"]).timestamp()
            self.failed = 0
        except Exception as exc:
            self.failed += 1
            if self.failed > 2:
                raise Trouble(f"The robot no longer answers ({type(exc).__name__})") from exc
            return None
        if mode != "disabled":
            raise Trouble("Somebody has switched the motors on. This measurement ends and does not touch them")
        return before, after, there

    async def close(self, tell):
        """Make sure that the motors are as they were, off, and let go of everything, whatever fails meanwhile."""
        try:
            if self.ours:
                try:
                    self.motors = await asyncio.wait_for(self.at_rest(), 20) or "off, by the mode and by all nine registers"
                except Exception as exc:
                    self.motors = f"Whether the motors are off could not be read ({type(exc).__name__}). Nothing here switched them on"
                tell(f"motors: {self.motors}")
        finally:
            await self.owned.aclose()


# The stand-ins --------------------------------------------------------------------------------------


VANISHED = "quick sound that vanished, in all"


class StandIn:
    """A Mac, a room, a network and a robot whose delays are known. No device is opened and nothing is heard or shown."""

    AIR, MOUTH = .045, .280  # from the Mac's order to the air, and from the time that the SDK gives to Loopy's own speaker
    SENT, SHAKE = .130, .010  # a frame's way to the Mac, and how much longer it may take
    HELD, QUICK = .200, .040  # what either way waits for late packets
    LOST = .01
    STALL, OFTEN, DROPPED = 5, 370, 3  # now and then so many frames come all at once, and the quick way lets go of the oldest without a word
    FAST = 60e-6  # the robot's microphone clock
    CLOCK = .350  # the robot's clock is ahead of the Mac's
    MIC, APPLE = .034, .0305  # how late the Mac's microphone is, and what Apple says
    SEEN, SCREEN = .170, .016  # a picture's way to the Mac, and from the dot's time to its light
    WORD = .240  # the recogniser's own work

    def __init__(self):
        self.lock, self.sources, self.heap, self.stop = threading.Lock(), [], [], threading.Event()
        self.mic, self.arrived, self.refresh = Tape(48000), [], 1 / 120
        self.mac_in, self.mac_sure = self.APPLE + (self.MIC - self.APPLE) / 2, (self.MIC - self.APPLE) / 2 + .002
        self.ready, self.quick, self.cursor, self.started = queue.Queue(), None, 0., []
        self.total, self.truth, self.vanished, self.how = Counter(), [], [], "ordinary"
        self.taken, self.shown, self.drawn, self.words, self.rng = -1, [], {}, [], np.random.default_rng(5)
        self.media = self
        self.audio = SimpleNamespace(push_when_ready=self._mouth)

    async def open(self, tell):
        self.began = clock()
        face, small = dial(portrait()), (640, 400)
        self.face = cv2.resize(face, small, interpolation=cv2.INTER_AREA)
        corners = np.array([(0, 0), (640, 0), (640, 400), (0, 400)], np.float32)
        self.plane = cv2.getPerspectiveTransform(corners, np.array([(190, 85), (1085, 60), (1095, 645), (180, 625)], np.float32))
        self.grain = self.rng.normal(0, 5, (720, 1280, 3)).astype(np.int8)
        threading.Thread(target=self._sound, name="stand-in", daemon=True).start()
        tell("stand-ins for the Mac, the room and the robot are ready")

    # Sound.

    def say(self, words):
        """The Mac's own voice as a file, elsewhere something as long and as uneven as a word."""
        if sys.platform == "darwin":
            return Real.say(self, words)
        t = np.arange(int((.25 + .035 * len(words)) * SPOKEN)) / SPOKEN
        voice = sum(np.sin(2 * np.pi * (130 + 15 * np.sin(5 * t)) * h * t) / h for h in range(1, 20))
        return voice * (.55 + .45 * np.sin(2 * np.pi * 4.5 * t - 1.5)) * np.sin(np.pi * np.clip(t / t[-1], 0, 1)) ** .3

    async def speak(self, pcm):
        """Nothing sounds, except in here."""
        start = clock() + self.AIR
        self.started.append(start)
        with self.lock:
            self.sources.append((start, pcm, SPOKEN, 1.))
        await asyncio.sleep(len(pcm) / SPOKEN + self.AIR)

    async def _mouth(self, sample, valid):
        if self.cursor - clock() > 1.5:
            await asyncio.sleep(.02)
        now = clock()
        self.cursor = max(self.cursor, now + .4)
        lead, self.cursor = self.cursor - now, self.cursor + len(sample) / RATE
        with self.lock:
            self.sources.append((now + lead + self.MOUTH, np.asarray(sample, float), RATE, .6))
        return lead

    def _room(self, t, gain, echoes=()):
        out = self.rng.normal(0, .0007, len(t))
        with self.lock:
            sources = self.sources = [s for s in self.sources if s[0] + len(s[1]) / s[2] > t[0] - 2]
        for start, pcm, rate, loud in sources:
            for late, share in ((0, 1.), *echoes):
                at = (t - start - late) * rate
                if at[-1] > 0 and at[0] < len(pcm):
                    low = max(0, int(at[0]) - 1)
                    part = pcm[low:int(at[-1]) + 3]
                    out += gain * loud * share * np.interp(at - low, np.arange(len(part)), part, 0, 0)
        return (np.clip(out, -1, 1) * 32767).astype(np.int16)

    def _sound(self):
        """Everybody's microphone, 20 ms at a time, and the network."""
        k, before, last = 0, np.zeros(320, np.int16), dict.fromkeys(WAYS, 0.)
        while not self.stop.is_set():
            made = self.began + (k + 1) * FRAME_S * (1 + self.FAST)  # the frame is complete
            due = min(made, self.heap[0][0]) if self.heap else made
            if due > clock():
                time.sleep(max(0., min(due - clock(), .02)))
                continue
            if self.heap and self.heap[0][0] <= made:
                due, _, way, pcm = heapq.heappop(self.heap)
                (self.ready.put(pcm) if way == "ordinary" else self.quick(pcm.tobytes(), clock())) if way == "ordinary" or self.quick else None
                continue
            pcm = self._room(made - FRAME_S * (1 + self.FAST) * (1 - np.arange(320) / 320), .35, ((.009, .35), (.021, .2)))
            here = made - FRAME_S + np.arange(960) / 48000
            self.mic.add(self._room(here - self.MIC, 1.), here[0])
            lost, shake, stalled = self.rng.random() < self.LOST, self.rng.exponential(self.SHAKE), k % self.OFTEN
            for way, wait in ((WAYS[0], self.HELD), (WAYS[1], self.QUICK)):
                if way == "quick" and stalled < self.STALL:
                    if stalled < self.DROPPED:
                        self.vanished.append(made)
                        continue
                    shake, lost = (self.STALL - 1 - stalled) * FRAME_S, False
                late = shake > wait
                due = made + self.SENT + (wait + self.rng.uniform(0, .002) if way == "ordinary" or lost or late else shake)
                last[way] = due = max(due, last[way])
                gone = lost or late
                self.total.update({(way, "lost"): lost, (way, "late"): late and not lost, (way, "pushed"): not gone})
                heapq.heappush(self.heap, (due, 2 * k + (way == "quick"), way, (before * .5).astype(np.int16) if gone else pcm))
                self.truth.append((way, due, made - FRAME_S / 2, gone))
            before, k = pcm, k + 1

    def get_input_audio_samplerate(self):
        return RATE

    get_output_audio_samplerate = get_input_audio_samplerate

    def get_audio_sample(self):
        with contextlib.suppress(queue.Empty):
            return np.repeat(self.ready.get(timeout=.02)[:, None], 2, 1).astype(np.float32) / 32768

    def tap(self, hear):
        self.quick = hear
        return SimpleNamespace(fault=None)

    def counters(self):
        return {way: {what: self.total[way, what] for what in ("pushed", "lost", "late")} for way in WAYS} | {
            "pictures": {what: self.total["pictures", what] for what in ("pushed", "lost")}}

    # Pictures.

    def pictures(self, how):
        self.how = how

    def _due(self, j):
        """When picture ``j`` was taken, and when it is there, or infinity if it got lost."""
        dice = np.random.default_rng((7, j))
        taken, shake = self.began + j / 30, dice.exponential(.008)
        wait = {"ordinary": self.HELD + 1 / 30, "quick": shake + 1 / 30, "quicker": shake}[self.how]
        return taken, taken + self.SEEN + wait if dice.random() > .02 else math.inf

    def get_frame(self):
        until = clock() + .02
        while clock() < until:
            now, newest = clock(), None
            for j in range(self.taken + 1, int((now - self.began) * 30) + 1):
                taken, there = self._due(j)
                if there <= now:
                    newest = j, taken
                    self.arrived.append(there)
                    self.total["pictures", "pushed"] += 1
                elif there < math.inf:
                    break
                else:
                    self.total["pictures", "lost"] += 1
            if newest:
                self.taken = newest[0]
                frame = self._photograph(newest[1])
                self.shown.append((clock(), newest[1], self.how))
                return frame
            time.sleep(.002)
        return None

    def _photograph(self, at):
        """The screen as the robot's camera sees it, 20 ms long."""
        light = np.zeros(self.face.shape[:2], np.float32)
        for t in np.linspace(at - .01, at + .01, 5):
            x, y = dot(t - self.SCREEN)
            cv2.circle(light, (round(x * 8), round(y * 8)), DOT * 8, .2, -1, cv2.LINE_AA, 4)  # half the size, in sixteenths of a pixel
            light = light if t == at - .01 else np.minimum(light, 1)
        canvas = np.maximum(self.face, (light * 255).astype(np.uint8)[..., None])
        frame = cv2.warpPerspective(canvas, self.plane, (1280, 720), borderValue=(60, 55, 50))
        return cv2.add(frame, np.roll(self.grain, int(at * 997) % 720, 0), dtype=cv2.CV_8U)

    # The rest.

    async def state(self):
        before = clock()
        await asyncio.sleep(.004 + float(self.rng.exponential(.006)))
        robot = time.time() + self.CLOCK
        await asyncio.sleep(.004 + float(self.rng.exponential(.006)))
        return before, clock(), robot

    async def close(self, tell):
        self.stop.set()
        self.motors = "there are none"
        self.drawn = dict(drawn=0)

    # What has to be found again.

    def known(self, data):
        """The same numbers by what the stand-ins did."""
        rounds, truth = data["rounds"], np.array([(t[1], t[2], t[0] == "quick", t[3]) for t in self.truth], float)
        inside = np.zeros(len(truth), bool)
        for r in rounds:
            inside |= (truth[:, 1] > r["spoke"] + 2.5) & (truth[:, 1] < r["over"] - 3)
        out = {}
        for way in WAYS:
            rows = truth[inside & (truth[:, 2] == (way == "quick"))]
            late = 1000 * (rows[:, 0] - rows[:, 1])
            out[f"{way} sound to its frame"] = np.median(late)
            out[f"{way} sound to its frame, p95"] = np.percentile(late, 95)
            if words := [late for one, kind, late in self.words if one == way and kind == "word"]:
                out[f"{way} to a word, from its end"] = 1000 * np.median(words)
        for how in sorted({r["how"] for r in rounds}):
            late = 1000 * np.array([given - taken for given, taken, one in self.shown if one == how and
                                    any(r["how"] == how and r["began"] + SETTLED_S < given < r["over"] for r in rounds)])
            out[f"{how} picture to its frame"] = np.median(late)
            out[f"{how} picture to its frame, p95"] = np.percentile(late, 95)
        spans = []
        for start, r in zip(self.started, rounds, strict=True):
            sounds = data["program"][r["number"]][0]
            spans.append((start + sounds[0].at, start + sounds[-1].at))
        out[VANISHED] = 1000 * FRAME_S * sum(any(a < made < b for a, b in spans) for made in self.vanished)
        out["robot's clock ahead"] = 1000 * self.CLOCK
        out["Loopy's mouth"] = 1000 * self.MOUTH
        return {k: float(v) for k, v in out.items()}


class StandInWords:
    """Tells a word as soon as the frame with its end has come and a recogniser would have written it down."""

    fault = None

    def __init__(self, place, program):
        self.place, self.program, self.told, self.done, self.since = place, program, [], set(), 0.

    async def start(self):
        pass

    close = start

    def forget(self, now):
        self.done, self.since = set(), now

    def hear(self, _pcm, at, *, way):
        if not self.place.started or self.place.started[-1] < self.since:
            return
        begun, now = self.place.started[-1], clock()
        made = at + (FRAME_S if way == "ordinary" else 0) - self.place.SENT - (self.place.HELD if way == "ordinary" else self.place.QUICK)
        for s in self.program():
            if s.kind in ("word", "line") and s.at not in self.done and made > begun + s.over:
                self.done.add(s.at)
                due = now + self.place.WORD
                self.place.words.append((way, s.kind, due - begun - s.over))
                asyncio.get_running_loop().call_later(self.place.WORD, self.told.append, (s.what, due))


# The session ----------------------------------------------------------------------------------------

SETTLED_S = 2.5  # after the way of the pictures has changed
LOOKING_S = 600


async def framed(pictures, tell, within, enough=20):
    """Wait until the robot's camera can read the dial. Says every few seconds what is wrong."""
    until, said = clock() + within, 0.
    while clock() < until:
        rows = [shown for at, _, shown in pictures.rows if at > clock() - 2]
        good = sum(map(math.isfinite, rows))
        if good >= enough and good > .8 * len(rows):
            return tell(f"the camera reads the dial in {good} of {len(rows)} pictures, {pictures.dial.advice()}")
        if clock() - said > 3:
            said = clock()
            tell(f"waiting for the camera: {pictures.dial.advice()} ({good} of {len(rows)} pictures can be read)")
        await asyncio.sleep(.25)
    raise Trouble("The robot's camera cannot read the Mac's screen")


async def session(place, program, turns, tell, *, words=None, look=False, sound_only=False):
    """Everything while the media are open. Returns what ``work_out`` needs, the tapes included."""
    from loopy.devices.devices import camera_capture

    loop, encoder = asyncio.get_running_loop(), await asyncio.to_thread(fetched)
    tapes = {way: Tape() for way in WAYS} | dict(own=Tape())
    now_playing = []
    ears = {way: Ears(way, namer=encoder and Namer(way, encoder)) for way in WAYS}
    way = "ordinary"  # by which the one recogniser of words hears, and the eyes see

    def somebody(now):
        return ears[way].fault is not None or ears[way].speaking(now) is not None

    if words:
        quick_words = Words(words, somebody)
    elif isinstance(place, StandIn):
        quick_words = StandInWords(place, lambda: now_playing)
    else:
        quick_words = None
    eyes = Eyes()
    pictures = Pictures(eyes)
    hub = SimpleNamespace(withdraw_camera=lambda why: None, latest_video=None)
    bridge = AudioBridge(place.media, SimpleNamespace(energy=0., energy_at=0.), playback_lead_ms=800)
    data = dict(rounds=[], clock=[], wall=time.time() - clock(), turns=list(turns), guess=dict(GUESS))

    def heard(one, pcm, at):
        ears[one].hear(pcm, at)
        if quick_words is not None and one == way:
            quick_words.hear(pcm, at, **dict(way=way) if isinstance(quick_words, StandInWords) else {})

    def ordinary(pcm, at, _sequence):
        tapes["ordinary"].add(np.frombuffer(pcm, "<i2"), at)
        heard("ordinary", pcm, at)

    def quick(pcm, at, _place=None):  # in a thread of GStreamer's
        tapes["quick"].add(np.frombuffer(pcm, "<i2"), at)
        with contextlib.suppress(RuntimeError):  # the loop has gone
            loop.call_soon_threadsafe(heard, "quick", pcm, at)

    async def watch():
        while True:
            if (row := await place.state()) is not None:
                data["clock"].append(row)
            if tap.fault:
                raise Trouble(f"The quick way for sound broke off ({tap.fault})")
            if clock() - pictures.last > 8:
                raise Trouble("No picture for eight seconds")
            await asyncio.sleep(1.)

    async def rounds():
        nonlocal way
        if not sound_only:
            await framed(pictures, tell, 90)
        few = False
        for n, how in enumerate(turns):
            sounds, long = program[n // 2]
            now_playing[:] = sounds
            place.pictures(how)
            pictures.how, way = how, "ordinary" if how == "ordinary" else "quick"
            began, counted = clock(), place.counters()
            for one in (*ears.values(), quick_words):
                if one is not None:
                    one.forget(began)
            await asyncio.sleep(1.)
            row = dict(how=how, way=way, number=n // 2, began=began, spoke=clock(), before=counted)
            await place.speak(laid(sounds, long))
            await asyncio.sleep(1.5)  # the last of it is still on its way
            data["rounds"].append(row | dict(over=clock(), after=place.counters()))
            found = {name: int(np.isfinite(find(Track(**t.arrays()), sounds, row["spoke"])).sum()) for name, t in
                     (("the Mac", place.mic), ("Loopy", tapes["ordinary"]), ("the quick way", tapes["quick"]))}
            read = np.isfinite([shown for at, _, shown in pictures.rows if at > began])
            tell(f"round {n + 1} of {len(turns)}, pictures {how}: " + ", ".join(f"{k} heard {v}" for k, v in found.items())
                 + f" of {len(sounds)} sounds, {read.sum()} of {len(read)} pictures read")
            before, few = few, min(found["the Mac"], max(found["Loopy"], found["the quick way"])) < len(sounds) // 3
            if few and (before or n == 0):  # the network may spoil one round, or one of the ways
                raise Trouble("Too few sounds were heard to go on. Turn the Mac's volume up or bring it nearer")
        sounds, long = own_voice()
        bridge.room_listener = lambda samples, at, _rate: tapes["own"].add(np.clip(samples, -1, 1) * 32767, at)
        await bridge.output((np.clip(.5 * laid(sounds, long), -1, 1) * 32767).astype("<i2").tobytes())
        await asyncio.sleep(1.)  # what is left in the queue goes to the SDK, which plays it up to 2.5 s later
        while clock() < tapes["own"].rows[-1][1] + 2.:
            await asyncio.sleep(.1)
        tell("Loopy's own speaker has played its clicks")

    async with contextlib.AsyncExitStack() as owned:
        owned.callback(bridge.close)
        owned.callback(pictures.close)
        owned.push_async_callback(asyncio.to_thread, eyes.close)
        for one in (*ears.values(), quick_words):
            if one is not None:
                owned.push_async_callback(one.close)
                await one.start()
        eyes.start()
        bridge.capture_listener = ordinary
        tap = place.tap(quick)
        services = [bridge.capture(), bridge.playback(), watch(),
                    camera_capture(place.media, hub, None, fps=PICTURE_FPS, video_enabled=False, consumers=(pictures,))]
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(s) for s in services]
            if look:
                await framed(pictures, tell, LOOKING_S)
            else:
                until, senses = clock() + 60, {"the ears": ears["ordinary"], "the quick ears": ears["quick"], "the words": quick_words}
                while (missing := [name for name, one in senses.items() if one is not None and one.fault]) and clock() < until:
                    await asyncio.sleep(.2)
                for name in missing:
                    tell(f"without {name}: they did not start")
                await rounds()
                namers = [e.namer for e in ears.values() if e.namer]
                data["faults"] = {"ears": [e.fault for e in ears.values() if e.fault], "eyes": eyes.fault,
                                  "names": [n.fault for n in namers if n.fault] if encoder else "their encoder is not on this computer",
                                  "words": quick_words.fault if quick_words else "no Python with mlx-audio was given"}
            for task in tasks:
                task.cancel()
    data.update(program=program, tapes={k: t.arrays() for k, t in (tapes | dict(mic=place.mic)).items()}, arrived=list(place.arrived),
                pictures=[(at, stamp, math.nan) for at, stamp, _ in pictures.rows] if sound_only else pictures.rows, unread=pictures.missed, eyes=eyes.told, engine=eyes.engine,
                told=sum((e.when_told for e in ears.values()), []), beats=sum((e.beats for e in ears.values()), []),
                named=sum((e.namer.named for e in ears.values() if e.namer), []), words=quick_words.told if quick_words else [],
                mac=dict(late=place.mac_in, sure=place.mac_sure), refresh=place.refresh)
    return data


# What it means --------------------------------------------------------------------------------------


def number(seconds, *, rounds=None, sure=0., need=20, of=None, good=GOOD_S):
    """A median and its p95 in milliseconds, how sure the median is, and whether it is good enough to build on.

    A network is slow or fast for a while, so thousands of frames are not thousands of tries. ``rounds`` says which round
    each value comes from, and the median is no surer than the rounds agree with each other.
    """
    x = np.array(list(seconds), float)
    there = np.isfinite(x)
    each = [np.median(x[there & (np.asarray(rounds) == r)]) for r in np.unique(np.asarray(rounds)[there])] if rounds is not None and len(x) else []
    x = x[there]
    out = dict(n=len(x)) | ({} if of is None else dict(of=of))
    if not len(x):
        return out | dict(usable=False, why=f"none of {of} was found" if of else "nothing was measured")
    middle = float(np.median(x))
    off = 2.46 * 1.4826 * float(np.median(np.abs(x - middle))) / math.sqrt(len(x))  # 95% of the medians of so many
    if len(each) > 1:
        off = max(off, 1.96 * float(np.std(each, ddof=1)) / math.sqrt(len(each)))
    off = math.hypot(sure, off)
    why = (f"only {len(x)} were measured" if len(x) < need else f"only {len(x)} of {of} were found" if of and len(x) < .7 * of
           else f"it may be off by {1000 * off:.0f} ms" if off > good else None)
    return dict(median_ms=round(1000 * middle, 1), p95_ms=round(1000 * float(np.percentile(x, 95)), 1), sure_ms=round(1000 * off, 1), **out,
                usable=why is None) | ({"why": why} if why else {})


class Way:
    """One round of one way for sound: which sample of the track was made when. Between two sounds that some is missing from nobody can say."""

    def __init__(self, track, sounds, air, begin):
        self.track, self.every = track, find(track, sounds, begin)
        good = np.isfinite(self.every) & np.isfinite(air)
        if good.sum() < 5:
            raise Trouble("too few sounds were found")
        self.i, self.air = self.every[good], air[good]
        jump = np.diff(self.air - self.i / RATE)
        self.whole = np.abs(jump) < .003
        self.missing, self.repeated = float(jump[jump > .003].sum()), -float(jump[jump < -.003].sum())
        self.pieces = np.flatnonzero((track.first >= self.i[0]) & (track.first <= self.i[-1]))
        self.fast = float(np.polyfit(self.air, self.i / RATE, 1)[0] - 1) if self.whole.all() else math.nan

    def made(self, i):
        k = np.clip(np.searchsorted(self.i, i, "right") - 1, 0, len(self.whole) - 1)
        share = (i - self.i[k]) / (self.i[k + 1] - self.i[k])
        return np.where(self.whole[k], self.air[k] + share * (self.air[k + 1] - self.air[k]), np.nan)

    def late(self):
        """For each piece, from the middle of its sound until it was handed over, and how late its stamp is."""
        p, t = self.pieces, self.track
        into, stamp = t.given[p] - self.made(t.first[p] + t.size[p] / 2), t.stamp[p] - self.made(t.first[p])
        good = np.isfinite(into) & np.isfinite(stamp)
        return into[good], stamp[good]


def damage(ordinary, quick):
    """(how many of the frames with some sound in them came out differently on the quick way, how many there were). Missing ones do not count."""
    n, a, b, move = 320, ordinary.track.pcm, quick.track.pcm, quick.every - ordinary.every
    both, here, there = np.flatnonzero(np.isfinite(move)), [], []
    for one, other in pairwise(both):
        if abs(move[one] - move[other]) <= 3:
            some = np.arange(int(ordinary.every[one]), int(ordinary.every[other]) - n, n)
            here, there = [*here, *some], [*there, *(some + round(move[one]))]
    if not here:
        return 0, 0
    x = np.array([a[i:i + n] for i in here])
    loud = np.sqrt((x ** 2).mean(1))
    loud = loud > max(.003, 3 * np.percentile(loud, 10))
    x, best = x[loud], np.zeros(int(loud.sum()))
    for step in range(-3, 4):  # a sample or two is not a difference
        y = np.array([b[i + step:i + step + n] for i in np.array(there)[loud]]).reshape(-1, n)
        best = np.maximum(best, (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-9))
    return int((best < .7).sum()), len(best)


def told_after(sounds, air, rows, kinds, slack=.3):
    """For every sound that ``kinds`` wants, how long after it a row of (what, about when, told) first spoke of it, nan if none did."""
    out = []
    for s, t in zip(sounds, air, strict=True):
        if s.kind in kinds and (s.kind != "clap" or s.what == "1"):
            each = t + CLAP_S * np.arange(3 if s.kind == "clap" else 1)  # three claps are one thing, and the row says which of them it means
            near = [(told, told - each[np.abs(each - about).argmin()]) for what, about, told in rows
                    if what in kinds[s.kind] and np.abs(each - about).min() < (CLAP_S / 2 if s.kind == "clap" else slack)]
            out.append(min(near)[1] if near else math.nan)
    return out


def same(word, text):
    return any(difflib.SequenceMatcher(None, word, w.strip(".,!?").lower()).ratio() > .8 for w in text.split())


NAMED = dict(clap=("clap", "tapping"), word=("speech",), line=("speech",), music=("music",))  # the bang made here is not one to the namer


def work_out(data, air=None):
    """The report. ``air`` gives for every round when its sound began, if somebody knows better than the Mac's microphone."""
    tracks = {name: Track(**tape) for name, tape in data["tapes"].items()}
    screen_late, screen_sure = data["refresh"] / 2 + .010, data["refresh"] / 2 + .008
    mac_late, sure = data["mac"]["late"], data["mac"]["sure"] + DISTANCE_S
    rows = {way: Counter() for way in WAYS}
    late = {way: dict(frame=[], stamp=[], bang=[], clap=[], music=[], name=[], word=[], line=[], beat=[]) for way in WAYS}
    fast, differs, stray, notes = [], [0, 0], [], []

    def add(way, what, values):
        late[way][what] += [(n, v) for v in values]

    for n, r in enumerate(data["rounds"]):
        sounds, _ = data["program"][r["number"]]
        at = np.array([s.at for s in sounds])
        mine = tracks["mic"].at(find(tracks["mic"], sounds, r["spoke"])) - mac_late
        good = np.isfinite(mine)
        if good.sum() < 5:
            notes.append(f"round {n + 1} does not count: the Mac did not hear itself")
            continue
        line = np.polyfit(at[good], mine[good], 1)
        stray.append(float(np.median(np.abs(np.polyval(line, at[good]) - mine[good]))))
        when = np.polyval(line, at) if air is None else air[n] + at
        ways = {}
        for way in WAYS:
            try:
                ways[way] = one = Way(tracks[way], sounds, when, r["spoke"])
            except Trouble as why:
                notes.append(f"round {n + 1}, {way} sound: {why}")
                continue
            into, stamp = one.late()
            add(way, "frame", into)
            add(way, "stamp", stamp)
            # The ears count back from the stamp by a guess. By now it is known what they should have counted back by.
            moved = data["guess"][way] - float(np.median(stamp)) if len(stamp) else 0.
            fast += [one.fast] * math.isfinite(one.fast)
            gaps = np.diff(tracks[way].given[one.pieces])
            rows[way].update(sounds=len(sounds), found=len(one.i), frames=len(one.pieces), missing_ms=round(1000 * one.missing),
                             repeated_ms=round(1000 * one.repeated), pauses_over_60_ms=int((gaps > .06).sum()))
            rows[way]["longest_pause_ms"] = max(rows[way]["longest_pause_ms"], round(1000 * float(gaps.max(initial=0))))
            told = [(kind, about + moved, t) for w, kind, about, t in data["told"] if w == way and r["began"] < t < r["over"]]
            for kind, words in (("bang", ("bang",)), ("clap", ("clap",)), ("music", ("music_start",))):
                add(way, kind, told_after(sounds, when, told, {kind: words}, slack=.3 if kind != "music" else 4.))
            named = [(what, about + moved, t) for w, what, about, t in data["named"] if w == way and r["began"] < t < r["over"]]
            add(way, "name", told_after(sounds, when, named, NAMED))
            loud = [(t - .35, t + len(s.pcm) / SPOKEN + .35) for s, t in zip(sounds, when, strict=True) if s.kind in ("bang", "music")]
            rows[way]["bangs_that_were_none"] += sum(kind == "bang" and not any(a < about < b for a, b in loud) for kind, about, _ in told)
            beat = next(t for s, t in zip(sounds, when, strict=True) if s.kind == "music")
            add(way, "beat", [(about + moved - beat + .125) % .25 - .125 for w, about, t in data["beats"] if w == way and beat + 3.5 < t < beat + 5.5])
        if len(ways) == 2:
            differs = [a + b for a, b in zip(differs, damage(ways["ordinary"], ways["quick"]), strict=True)]
        for s, t in zip(sounds, when, strict=True):
            if s.kind in ("word", "line") and data["words"]:
                over = t + len(s.pcm) / SPOKEN
                told = [told for text, told in data["words"] if t < told < over + 3 and same(s.what.lower(), text)]
                add(r["way"], s.kind, [min(told, default=math.nan) - over])
    sound = {}
    for way in WAYS:
        def counted(what, need, good=GOOD_S, every=False, x=late[way]):
            return number([v for _, v in x[what]], rounds=[n for n, _ in x[what]], sure=sure, need=need, of=len(x[what]) if every else None, good=good)

        sound[way] = {
            "to its frame": counted("frame", 500), "stamp": counted("stamp", 500),
            "to a bang being told": counted("bang", 8, every=True), "to a clap": counted("clap", 4, every=True),
            "to its name": counted("name", 8, ROUGH_S, every=True), "to a word, from its end": counted("word", 8, ROUGH_S, every=True),
            "to the last word of a line": counted("line", 3, ROUGH_S, every=True), "to music being told": counted("music", 3, ROUGH_S, every=True),
            "beats are told too late by": counted("beat", 20)}  # with a MIC_LATE_S that is right
        sound[way]["frames"] = dict(rows[way]) | dict(packets=_grown(data["rounds"], way))
    clicks, _ = own_voice()
    loop, mouth = {way: [] for way in WAYS}, []
    if len(tracks["own"].given):
        i = find(tracks["own"], clicks, -math.inf, wait=3.)
        audible = tracks["own"].at(np.nan_to_num(i)) + np.where(np.isfinite(i), 0, np.nan)
        for way in WAYS:
            there = find(tracks[way], clicks, np.nanmin(audible) - 1., wait=3.) if np.isfinite(audible).any() else audible
            loop[way] = tracks[way].at(np.nan_to_num(there)) + np.where(np.isfinite(there), 0, np.nan) - audible
        there = find(tracks["mic"], clicks, np.nanmin(audible) - 1., wait=3.) if np.isfinite(audible).any() else audible
        mouth = tracks["mic"].at(np.nan_to_num(there)) + np.where(np.isfinite(there), 0, np.nan) - audible - mac_late
    for way in WAYS:
        one = sound[way]
        # It is measured in a few seconds at the end, and the network is as moody then as from round to round.
        one["Loopy's own voice, back again"] = number(loop[way], sure=one["stamp"].get("sure_ms", 0.) / 1000, need=5, of=len(clicks)) | (
            dict(least_ms=round(1000 * float(np.nanmin(loop[way])), 1)) if np.isfinite(loop[way]).any() else {})
        early = one["to its frame"].get("median_ms", 0) - one["stamp"].get("median_ms", 0)
        if early > 60:  # 10 is right for one way, and -10 for the other
            why = f"the stamps are {early:.0f} ms older than the frames, misled by the first ones, which had not been held back yet. Measure again"
            for what in ("stamp", "Loopy's own voice, back again"):
                one[what].update(usable=False, why=why)
    return dict(sound=sound, pictures=_pictures(data, screen_late, screen_sure), clocks=_clocks(data, fast),
                loss=dict(frames_with_sound=differs[1], different_on_the_quick_way=differs[0], percent=round(100 * differs[0] / max(1, differs[1]), 2)),
                mouth=number(mouth, sure=sure, need=5, of=len(clicks)),
                mac=dict(microphone_late_ms=round(1000 * mac_late, 1), sure_ms=round(1000 * data["mac"]["sure"], 1),
                         refresh_ms=round(1000 * data["refresh"], 1), screen_late_ms=round(1000 * screen_late, 1),
                         screen_sure_ms=round(1000 * screen_sure, 1),
                         single_sounds_stray_ms=round(1000 * float(np.median(stray)), 2) if stray else None),
                faults=data["faults"], notes=notes)


def _grown(rounds, what):
    """What the packet counters counted during the rounds."""
    total = Counter()
    for r in rounds:
        total.update({k: v - r["before"][what].get(k, 0) for k, v in r["after"][what].items()})
    return dict(total)


def _pictures(data, screen_late, screen_sure):
    out, answered, drawn = {}, {received: (told, people) for received, told, people in data["eyes"]}, data.get("drawn") or {}
    behind = (drawn.get("too_late", 0) + drawn.get("skipped", 0)) / max(1, drawn.get("drawn", 0))
    for how in dict.fromkeys(r["how"] for r in data["rounds"]):
        spans = [(r["began"] + SETTLED_S, r["over"]) for r in data["rounds"] if r["how"] == how]
        rows = [(at, shown, n) for at, one, shown in data["pictures"] if one == how for n, (a, b) in enumerate(spans) if a < at < b]
        late = {at: ((at - shown) % TURN_S - screen_late, n) for at, shown, n in rows if math.isfinite(shown)}
        # An empty picture is answered sooner, and nobody waits for that.
        seen = [(told - at + late[at][0] if people else math.nan, late[at][1]) for at, (told, people) in answered.items() if at in late]
        pauses, long = np.concatenate([np.diff([t for t in data["arrived"] if a < t < b]) for a, b in spans]), sum(b - a for a, b in spans)
        out[how] = {
            "to its frame": number([v for v, _ in late.values()], rounds=[n for _, n in late.values()], sure=screen_sure, need=100, of=len(rows)),
            "to the eyes' answer": number([v for v, _ in seen], rounds=[n for _, n in seen], sure=screen_sure, need=100, of=len(seen))
            | dict(engine=data["engine"]),
            "arrived": dict(a_second=round(len(pauses) / long, 1), longest_pause_ms=round(1000 * float(pauses.max(initial=0))),
                            pauses_over_100_ms=int((pauses > .1).sum()), packets=_grown([r for r in data["rounds"] if r["how"] == how], "pictures"))}
        if behind > .1:  # then the dot was not where it should have been, and Loopy's pictures seem older than they are
            for what in ("to its frame", "to the eyes' answer"):
                out[how][what].update(usable=False, why=f"the Mac drew {100 * behind:.0f}% of the dial's pictures too late")
    return out


def _clocks(data, fast):
    """How far the robot's clocks are from the Mac's."""
    out = {}
    if fast:
        middle = float(np.median(fast))
        out.update(microphone_fast_ppm=round(1e6 * middle, 1),
                   microphone_sure_ppm=round(3.6e6 * float(np.median(np.abs(np.array(fast) - middle))) / math.sqrt(len(fast)), 1))
    if data["clock"]:
        before, after, robot = np.array(data["clock"]).T
        trip, ahead = after - before, robot - (before + after) / 2 - data["wall"]
        best = int(trip.argmin())  # the robot answered somewhere within this
        out.update(robot_ahead_ms=round(1000 * float(ahead[best]), 1), sure_ms=round(500 * float(trip[best]), 1),
                   asked=len(trip), trip_ms=round(1000 * float(np.median(trip)), 1))
        astray = float(np.mean(np.abs(ahead - ahead[best]) > (trip + trip[best]) / 2 + .02))  # no answer can be further off than its way was long
        if astray > .1:
            out.update(robot_ahead_ms=None, sure_ms=None, why=f"{100 * astray:.0f}% of the robot's times contradict the others. It may give old ones")
    return out


def follows(report):
    """The constants that these numbers ask for, one set for either way. None where the number is not good enough."""
    def seconds(one):
        return round(one["median_ms"] / 1000, 2) if one.get("usable") else None

    out = {}
    sets = {"ordinary": ("ordinary", "ordinary"), "quick": ("quick", "quick"), "quick, pictures without the SDK's wait": ("quick", "quicker")}
    for name, (way, how) in sets.items():
        if how not in report["pictures"]:
            continue
        sound, seen = report["sound"][way], report["pictures"][how]
        bang, loop = seconds(sound["to a bang being told"]), sound["Loopy's own voice, back again"]
        late = seconds(sound["stamp"])
        if loop["usable"]:
            back, how_known = math.floor(loop["least_ms"] / 10 - 5) / 100, "measured"  # December's margin: 0.67 s at the least gave 0.62
        else:
            back, how_known = (round(LOOP_S + late - MIC_LATE_S, 2), "the old one, moved with MIC_LATE_S") if late is not None else (None, "")
        known = None if bang is None else round(bang + .01, 2)  # the writer asks 50 times a second, so it learns of it so much later
        out[name] = {"contract.DELAYS": dict(sight=seconds(seen["to the eyes' answer"]), sound=known,
                                             words=seconds(sound["to a word, from its end"]), name=seconds(sound["to its name"])),
                     "contract.CAMERA_LAG_S and --body-camera-lag": seconds(seen["to its frame"]), "contract.MIC_LAG_S": late,
                     "room_worker.MIC_LATE_S": late, "room_worker.LOOP_S": back, "LOOP_S is": how_known, "mind.SOUND_LATE_S": known}
    return out


def shown_as_text(report):
    def cell(one):
        if "median_ms" not in one:
            return f"NOTHING: {one['why']}"
        many = f"{one['n']} of {one['of']}" if one.get("of") else one["n"]
        return (f"{one['median_ms']:.0f}, p95 {one['p95_ms']:.0f}, +-{one['sure_ms']:.0f} ({many})"
                + ("" if one["usable"] else f" NOT GOOD ENOUGH: {one['why']}"))

    lines = ["", "SOUND, milliseconds"]
    for what in report["sound"]["ordinary"]:
        if what != "frames":
            lines.append(f"  {what:32}" + "".join(f"  {way}: {cell(report['sound'][way][what])}" for way in WAYS))
    for way in WAYS:
        lines.append(f"  {way} frames: {report['sound'][way]['frames']}")
    loss = report["loss"]
    lines += [f"  {loss['different_on_the_quick_way']} of {loss['frames_with_sound']} frames with sound differ on the quick way: {loss['percent']}%",
              "PICTURES, milliseconds"]
    for how, one in report["pictures"].items():
        lines += [f"  {how}: " + ", ".join(f"{what} {cell(one[what])}" for what in ("to its frame", "to the eyes' answer")), f"    {one['arrived']}"]
    lines += ["CLOCKS AND THE MAC", f"  {report['clocks']}", f"  {report['mac']}", f"  Loopy's mouth after the SDK's time: {cell(report['mouth'])}"]
    lines += [f"  the dial: {report['dial']}"] if report.get("dial") else []
    lines += [f"  without {what}: {why}" for what, why in report["faults"].items() if why] + [f"  {n}" for n in report["notes"]]
    lines.append("WHAT FOLLOWS, seconds. None means: keep the old one, this was not measured well enough")
    for name, values in report["follows"].items():
        lines += [f"  {name}"] + [f"    {k} = {v}" for k, v in values.items()]
    return "\n".join(lines)


# One run --------------------------------------------------------------------------------------------


def save(folder, data):
    """The sound and everything else, for ``--again``."""
    flat = {f"{name}.{k}": v for name, tape in data["tapes"].items() for k, v in tape.items()}
    for n, (sounds, _) in enumerate(data["program"]):
        flat |= {f"program.{n}.{m}": s.pcm for m, s in enumerate(sounds)}
    rest = {k: v for k, v in data.items() if k not in ("tapes", "program")}
    rest["program"] = [[[(s.kind, s.at, s.what) for s in sounds], long] for sounds, long in data["program"]]
    np.savez(folder / "raw.npz", rest=json.dumps(rest), **flat)


def load(folder):
    with np.load(folder / "raw.npz") as f:
        data = json.loads(str(f["rest"]))
        data["tapes"] = {name: {k: f[f"{name}.{k}"] for k in ("rate", "given", "stamp", "size", "pcm")} for name in (*WAYS, "own", "mic")}
        data["program"] = [([Sound(kind, at, f[f"program.{n}.{m}"], what) for m, (kind, at, what) in enumerate(sounds)], long)
                           for n, (sounds, long) in enumerate(data["program"])]
    return data


def finish(folder, data, keep, tell, **about):
    """Work it out, write the report, and let go of the sound."""
    report = about | work_out(data)
    report["follows"] = follows(report)
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    if keep:
        tell(f"the sound stays in {folder / 'raw.npz'}")
    else:
        (folder / "raw.npz").unlink(missing_ok=True)
    tell(shown_as_text(report))
    return report


def compared(report, place, data):
    """[(what, known, found)] in milliseconds, for a dry run."""
    exact = place.known(data)
    found = {"robot's clock ahead": report["clocks"]["robot_ahead_ms"], "Loopy's mouth": report["mouth"].get("median_ms"),
             VANISHED: report["sound"]["quick"]["frames"]["missing_ms"]}
    for way in WAYS:
        one = report["sound"][way]["to its frame"]
        found |= {f"{way} sound to its frame": one.get("median_ms"), f"{way} sound to its frame, p95": one.get("p95_ms")}
    for how, one in report["pictures"].items():
        one = one["to its frame"]
        found |= {f"{how} picture to its frame": one.get("median_ms"), f"{how} picture to its frame, p95": one.get("p95_ms")}
    best = work_out(data, air=place.started)  # as if somebody had seen the sound leave the speaker
    for way in WAYS:
        found[f"{way} to a word, from its end"] = report["sound"][way]["to a word, from its end"].get("median_ms")
        for what in ("to a bang being told", "to a clap", "to its name"):
            if best["sound"][way][what]["n"]:
                exact[f"{way} {what}"], found[f"{way} {what}"] = (x["sound"][way][what].get("median_ms") for x in (best, report))
    return [(what, value, found.get(what)) for what, value in exact.items()]


async def surely(work):
    """Finish ``work`` even if Ctrl-C comes meanwhile, once or often, and stop only then."""
    task, stopped = asyncio.ensure_future(work), False
    while not task.done():
        try:
            await asyncio.wait([task])
        except asyncio.CancelledError:
            stopped = True
    task.result()
    if stopped:
        raise asyncio.CancelledError


async def run(place, args, folder, tell):
    turns = list(TURNS[:args.rounds])
    if not args.dry_run:
        tell("Keep the lid of the Mac facing Loopy and leave both alone. The microphones and Loopy's camera go on now, so tell whoever is in the room. "
             + ("" if args.look else f"It takes about {2 + round(.6 * len(turns))} minutes, and talk disturbs it"))
    try:  # the Mac needs half a minute to say all the words into files
        program = [] if args.look else [await asyncio.to_thread(round_of, n, place.say) for n in range((len(turns) + 1) // 2)]
        await place.open(tell)
        try:
            async with asyncio.timeout(LOOKING_S + 60 if args.look else 150 + 45 * len(turns)) as limit:
                data = await session(place, program, turns, tell, words=args.words, look=args.look, sound_only=args.sound_only)
        except TimeoutError:
            if limit.expired():
                raise Trouble("It took far longer than it should") from None
            raise
    finally:
        await surely(place.close(tell))
    if args.look:
        return None, None
    data["drawn"] = place.drawn
    save(folder, data)
    about = dict(made_at=datetime.now(UTC).isoformat(timespec="seconds"), mode="dry run" if args.dry_run else "robot", robot=args.robot,
                 hardware_id=None if args.dry_run else HARDWARE, rounds=turns, motors=place.motors, dial=place.drawn)
    return finish(folder, data, args.keep, tell, **about), data


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--robot", metavar="IP")
    p.add_argument("--yes-the-robot-is-clear", type=just_now, metavar="HH:MM")
    p.add_argument("--look", action="store_true")
    p.add_argument("--sound-only", action="store_true")
    p.add_argument("--again", type=Path, metavar="FOLDER")
    p.add_argument("--keep", action="store_true", help="keep the sound after it has been worked out")
    p.add_argument("--rounds", type=int, choices=range(1, len(TURNS) + 1), metavar="N", help="of about 35 seconds, 8 on the robot and 4 in a dry run")
    p.add_argument("--words", type=Path, default=Path.home() / "loopy-v70-live/words/env/bin/python",
                   help="a Python with mlx-audio, for the body's ears for words")
    p.add_argument("--sessions", type=Path, default=Path.home() / "loopy-data/sessions", help=argparse.SUPPRESS)
    p.add_argument("--screen", type=int, help=argparse.SUPPRESS)
    p.add_argument("--unseen", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.screen is None and args.again is None:
        if args.dry_run == bool(args.robot):
            p.error("give either --dry-run or --robot IP")
        if args.robot and not args.yes_the_robot_is_clear:
            p.error("--robot also needs --yes-the-robot-is-clear HH:MM")
        if args.robot and (not HARDWARE or HARDWARE == "configure-your-reachy"):
            p.error("Set LOOPY_HARDWARE_ID for this robot")
        if args.robot and sys.platform != "darwin":
            p.error("the Mac's speaker, microphone and screen take part, so the real thing runs on the Mac")
    args.rounds = args.rounds or (4 if args.dry_run else len(TURNS))
    args.words = args.words if args.words.exists() and not args.dry_run else None
    return args


def prepare():
    """What scripts/loopy sets up for the Mac's Python, and where the eyes' Python is on Linux."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if sys.platform == "darwin":
        gst = Path(sys.prefix) / "lib/python3.12/site-packages/gstreamer_python/lib"
        os.environ.setdefault("GI_TYPELIB_PATH", str(gst / "girepository-1.0"))
        sys.path.append(str(gst / "python3.12/site-packages"))
        return
    with contextlib.suppress(Trouble):
        os.environ.setdefault("REACHY_FACE_PYTHON", str(project_locks()[-1].parent / ".venv-face/bin/python"))
    if "NIX_LD_LIBRARY_PATH" in os.environ:  # which has the libraries that the eyes' Python looks for
        os.environ["LD_LIBRARY_PATH"] = ":".join(filter(None, (os.environ.get("LD_LIBRARY_PATH"), os.environ["NIX_LD_LIBRARY_PATH"])))


def main(argv=None):
    args = arguments(argv)
    if args.screen is not None:
        return screen(args.screen, not args.unseen)
    os.umask(0o077)
    prepare()

    def tell(text):
        with contextlib.suppress(OSError, ValueError):  # the terminal may have been closed
            print(text, flush=True)

    if args.again:
        if not (args.again / "raw.npz").exists():
            tell(f"there is no sound in {args.again}. Only a session with --keep, or one whose analysis failed, has it")
            return 1
        old, kept = args.again / "report.json", ("made_at", "mode", "robot", "hardware_id", "rounds", "motors", "dial")
        about = {k: v for k, v in (json.loads(old.read_text()) if old.exists() else {}).items() if k in kept}
        finish(args.again, load(args.again), args.keep, tell, **about)
        return 0
    def named():
        return args.sessions / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-delays{'-dry' if args.dry_run else '-look' if args.look else ''}"

    while (folder := named()).exists():  # another one began in this very second
        time.sleep(.2)
    folder.mkdir(parents=True, mode=0o700)
    place = StandIn() if args.dry_run else Real(args.robot)

    async def whole():
        for one in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # also where a shell has it ignore Ctrl-C, in the background
            asyncio.get_running_loop().add_signal_handler(one, asyncio.current_task().cancel)
        return await run(place, args, folder, tell)

    def gave_up(why):
        """No numbers, but why, and what is known of the motors."""
        about = dict(made_at=datetime.now(UTC).isoformat(timespec="seconds"), mode="dry run" if args.dry_run else "robot", robot=args.robot)
        (folder / "report.json").write_text(json.dumps(about | dict(ended_early=why, motors=getattr(place, "motors", None)), indent=1))
        tell(f"{why}. No numbers, see {folder / 'report.json'}")
        if (folder / "raw.npz").exists():
            tell(f"the sound is still there, for --again {folder}")

    try:
        report, data = asyncio.run(whole())
    except (KeyboardInterrupt, asyncio.CancelledError):
        gave_up("stopped by hand")
        return 130
    except BaseException as exc:
        first = exc
        while isinstance(first, BaseExceptionGroup):
            first = first.exceptions[0]
        gave_up(f"ended early: {first if isinstance(first, Trouble) else f'{type(first).__name__}: {first}'}")
        return 1
    if args.look:
        folder.rmdir()  # a look writes nothing
        return 0
    tell(f"in {folder}")
    if not args.dry_run:
        return 0
    rows, worst = compared(report, place, data), 0.
    tell("KNOWN AND FOUND, milliseconds")
    for what, known, found in rows:
        off = math.inf if found is None else abs(found - known) / (8 if what == VANISHED else 1)  # close to either end it cannot be seen
        worst = max(worst, off)
        tell(f"  {what:44} {known:8.1f} {'nothing' if found is None else f'{found:8.1f}'}  {'' if off <= 1000 * GOOD_S else 'OFF'}")
    tell(f"the worst is off by {worst:.1f} ms")
    return 0 if worst <= 1000 * GOOD_S else 1


if __name__ == "__main__":
    raise SystemExit(main())

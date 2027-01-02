"""The cards for the screen on Loopy's chest, upright, 480 by 800, in the four greys of the paper. As drawings, so that nobody needs a network for them.

    message("Soup at eight", datetime.now())   what somebody has dictated, in print, and when. None if it doesn't fit or the font hasn't got its letters
    word("GARDEN GNOME")                       for the guessing game
    not_in(wakes=True)                         while she sleeps, in her own hand, with how to wake her if somebody listens for that
    rest()                                     when there is nothing else
    packed(picture)                            as the screen fetches it: lying on its side, as the panel is built in

Two hands write here. What is printed (Bitter) somebody else has put there. What is written by hand is hers, in the letters of ``handwriting``, and her voice is told of it.
Whoever sits two metres away sees one minute of arc as 5.4 dots. So whatever anybody has to be able to read there has small letters of seven of those at the least.
The drawings are flat shapes with a grain, like those of ``drawings``. The grain is what makes four greys out of all the others.
"""

from __future__ import annotations

import functools
import io
import math
import random
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from loopy.operator.handwriting import SPACE, _strokes, learned
from loopy.paths import CHECKOUT_ROOT

W, H, S = 480, 800, 3  # the glass as people see it, and so many times as large it is drawn
BLACK, DARK, LIGHT, WHITE = 0, 85, 170, 255
MINUTE = 5.38  # dots for one minute of arc from two metres, at 235 dots an inch
READS = 7 * MINUTE  # an "x" of this height can be read from there
EDGE = 26
FONT = CHECKOUT_ROOT / "assets/font/Bitter.ttf"
HEAD = "I've been asked", "to say:"
HERS = "Loopy says:"  # over words of her own
SAYS_NOTHING = "Don’t say it."
TOP, FOOT, PITCH = 176, 684, 1.08  # where a message has its place, and how far apart its lines are
SIZES = range(150, 49, -4)  # of the letters of a message. The smallest has an "x" of five minutes, for whoever has written a lot


@functools.lru_cache(256)
def font(size, weight=800):
    face = ImageFont.truetype(str(FONT), size * S)
    face.set_variation_by_axes([weight])
    return face


@functools.lru_cache(1)
def grain():
    """A threshold for each dot, without lumps: neighbours differ, so that a flat grey becomes an even grain and no clouds."""
    rng = np.random.default_rng(7)
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]
    noise = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((H, W))) * np.minimum(1., np.hypot(fy, fx) / .33) ** 2, (H, W))
    rank = np.empty(H * W, np.float32)
    rank[np.argsort(noise, axis=None)] = np.arange(H * W, dtype=np.float32) / (H * W)
    return rank.reshape(H, W)


class Paper:
    """Something to draw on, in shades from 0 to 1. ``art`` gets the grain, and ``ink`` stays as clean as the four greys can be."""

    def __init__(self, shade=1.):
        self.art, self.ink = Image.new("L", (W * S, H * S), round(255 * shade)), Image.new("LA", (W * S, H * S), (0, 0))
        self.heights = []  # (words, how high an "x" of them is)

    def pen(self, clean=False):
        return ImageDraw.Draw(self.ink if clean else self.art)

    # Flat shapes. ``at`` turns and moves a whole figure: (x, y, size, degrees).

    def shape(self, points, shade, at=(0, 0, 1, 0)):
        x, y, size, turn = at
        c, s = size * math.cos(math.radians(turn)), size * math.sin(math.radians(turn))
        self.pen().polygon([(S * (x + c * a - s * b), S * (y + s * a + c * b)) for a, b in points], round(255 * shade))

    def oval(self, x, y, rx, ry, shade, at=(0, 0, 1, 0)):
        self.shape([(x + rx * math.cos(a), y + ry * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 73)[:-1]], shade, at)

    def box(self, x, y, w, h, r, shade, at=(0, 0, 1, 0)):
        corners = (x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)
        self.shape([(cx + r * math.cos(math.radians(a + d)), cy + r * math.sin(math.radians(a + d))) for cx, cy, a in corners for d in range(0, 91, 10)], shade, at)

    def line(self, points, shade, wide, at=(0, 0, 1, 0)):
        for (ax, ay), (bx, by) in zip(points, points[1:], strict=False):
            long = math.hypot(bx - ax, by - ay) or 1.
            nx, ny = -(by - ay) / long * wide / 2, (bx - ax) / long * wide / 2
            self.shape([(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)], shade, at)
        for x, y in points:
            self.oval(x, y, wide / 2, wide / 2, shade, at)

    # Words, always clean.

    def printed(self, text, x, y, size, *, shade=BLACK, weight=800, at="m"):
        """With its baseline at y."""
        face = font(size, weight)
        self.pen(True).text((x * S, y * S), text, font=face, fill=(shade, 255), anchor=at + "s")
        self.heights.append((text, -face.getbbox("x", anchor="ls")[1] / S))

    def hand(self, text, x, y, high, *, pen=None, shade=BLACK, at="m", lean=0.):
        """In her own letters, an "x" so many dots high."""
        plain, u = learned(text), high / 10
        chance, along, strokes = random.Random(plain), 0., []
        for letter in plain:
            if letter == " ":
                along += SPACE
                continue
            step, parts = _strokes(letter)
            size, tilt, up = chance.uniform(.97, 1.04), chance.uniform(-.03, .06), chance.uniform(-.4, .4)
            for part in parts:
                moved = {p: (along + size * (p[0] + tilt * p[1]) + chance.uniform(-.2, .2), -up - size * p[1] + chance.uniform(-.2, .2)) for p in part}
                strokes.append([moved[p] for p in part])
            along += step * size + .9  # a thick pen needs a little more room
        left, draw, wide = x - dict(l=0, m=along * u / 2, r=along * u)[at], self.pen(True), (pen or .19 * high) * S
        c, s = math.cos(math.radians(lean)), math.sin(math.radians(lean))
        for stroke in strokes:
            for a, b in _through(stroke, 1.5 / u):
                a, b = S * (left + u * (c * a - s * b)), S * (y + u * (s * a + c * b))
                draw.ellipse((a - wide / 2, b - wide / 2, a + wide / 2, b + wide / 2), (shade, 255))
        self.heights.append((text, high))
        return along * u

    def done(self, grey=True):
        """The picture as the glass shows it: every dot one of four greys, or black or white, which goes up in half the time and without a flash."""
        art = np.asarray(self.art, np.float32).reshape(H, S, W, S).mean((1, 3)) / 255
        out = np.floor(np.clip(art, 0, 1) * 3 + grain() * .999)
        ink = np.asarray(self.ink, np.float32).reshape(H, S, W, S, 2)
        there = ink[..., 1].mean((1, 3)) / 255
        shade = (ink[..., 0] * ink[..., 1]).mean((1, 3)) / 65025 / np.maximum(there, 1e-6)
        out = np.where(there > 0, np.round((there * shade + (1 - there) * out / 3) * 3), out)
        out = out if grey else np.where(out > 1.5, 3., 0.)
        return Image.fromarray((out * 85).astype(np.uint8))


def _through(points, step):
    """Dots on a round line through all of them. One that stands there twice is a corner."""
    out = [points[0]]
    for i in range(len(points) - 1):
        a, b, c, d = points[max(0, i - 1)], points[i], points[i + 1], points[min(len(points) - 1, i + 2)]
        if b == c:
            continue
        a, d = (b if a == b else a), (c if c == d else d)
        one, two = [b[k] + (c[k] - a[k]) / 6 for k in (0, 1)], [c[k] - (d[k] - b[k]) / 6 for k in (0, 1)]
        for t in np.linspace(0, 1, max(3, int(math.dist(b, c) / step) + 1))[1:]:
            out.append(tuple((1 - t) ** 3 * b[k] + 3 * (1 - t) ** 2 * t * one[k] + 3 * (1 - t) * t * t * two[k] + t ** 3 * c[k] for k in (0, 1)))
    return out


# She herself, as in ``drawings``. 167 wide at size 1.


def loopy(paper, x, y, size, *, ink=.08, tilt=0, gaze=(0, 0), asleep=False, blindfold=False):
    at = x, y, size, tilt
    for dx in (-49, 45):
        tip = dx * (1.7 if asleep else 1.3), -58 if asleep else -86
        paper.line([(dx, -33), tip], ink, 6, at)
        paper.oval(*tip, 7, 7, ink, at)
    paper.box(-82, -53, 167, 107, 45, 1., at)
    for dx in (-30, 40):
        if asleep:
            paper.line([(dx - 20 + 40 * t, 14 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 9)], ink, 6, at)
        elif not blindfold:
            paper.oval(dx + gaze[0], gaze[1], 25, 26, ink, at)
            paper.oval(dx + 2 * gaze[0] - 6, 2 * gaze[1] - 8, 6, 6, 1., at)
    if blindfold:
        paper.shape([(-83, -24), (86, -27), (86, 20), (-83, 24)], .33, at)
        paper.shape([(80, -10), (124, -40), (132, -18), (92, 4)], .33, at)  # the knot, and its two ends
        paper.shape([(80, 0), (128, 14), (118, 38), (84, 14)], .33, at)
        paper.line([(-83, -10), (86, -13)], .5, 3, at)
        paper.line([(-83, 9), (86, 6)], .5, 3, at)


# The cards.


@functools.lru_cache(1)
def rest():
    """Her lighthouse, which she tells of herself (``prompts/character.py``): very small, for very small ships, with one regular gull and a ship that comes in backwards. She is its lamp."""
    paper = Paper(.60)
    paper.oval(240, 214, 250, 250, .68)
    paper.shape([(240, 200), (480, 96), (480, 330)], .90)
    paper.shape([(240, 200), (0, 128), (0, 306)], .90)
    paper.shape([(0, 618), (480, 602), (480, 800), (0, 800)], .27)  # the sea
    paper.oval(240, 668, 196, 42, .10)
    paper.shape([(178, 318), (302, 318), (336, 660), (144, 660)], .98)  # the tower, two rings, a window and a door
    for top, foot in ((380, 440), (500, 560)):
        left, right = (lambda y: 178 - 34 * (y - 318) / 342), (lambda y: 302 + 34 * (y - 318) / 342)
        paper.shape([(left(top), top), (right(top), top), (right(foot), foot), (left(foot), foot)], .30)
    paper.box(222, 452, 34, 38, 15, .10)
    paper.box(212, 594, 56, 68, 26, .10)
    paper.oval(256, 634, 4, 4, .9)
    paper.box(146, 300, 188, 20, 6, .10)  # the gallery
    paper.box(196, 262, 88, 42, 6, .80)
    loopy(paper, 238, 214, 1.12, tilt=-3, gaze=(4, 4))
    gull = 246, 156, 1.15, -4  # on her head, since that is the best place
    for x in (-6, 7):
        paper.line([(x, -10), (x + 1, 2)], .10, 3.5, gull)
    paper.shape([(-34, -26), (-20, -44), (10, -40), (30, -26), (14, -8), (-16, -8)], 1., gull)
    paper.shape([(-10, -34), (18, -34), (56, -20), (22, -14), (-2, -18)], .27, gull)
    paper.oval(-28, -48, 15, 14, 1., gull)
    paper.shape([(-39, -51), (-64, -44), (-39, -40)], .12, gull)
    paper.oval(-32, -52, 3.6, 3.6, .02, gull)
    paper.line([(-39, -58), (-27, -56)], .02, 3, gull)  # and it disapproves
    for y, xs in ((716, (30, 96)), (752, (150, 236)), (778, (330, 420)), (698, (196, 262))):  # the waves
        paper.line([(xs[0] + (xs[1] - xs[0]) * t, y - 5 * math.sin(3 * math.pi * t)) for t in np.linspace(0, 1, 19)], .85, 4)
    boat = 388, 716, 1.05, -7
    paper.shape([(-62, -8), (62, -8), (36, 26), (-36, 26)], 1., boat)
    paper.shape([(-30, -8), (4, -66), (30, -8)], .82, boat)
    paper.shape([(4, -66), (30, -8), (4, -8)], .62, boat)
    paper.line([(-62, -8), (62, -8)], .45, 3, boat)
    return paper.done()


@functools.lru_cache(2)
def not_in(wakes=True):
    """Not in, in her own hand, over herself in bed. "Hey Loopy" counts as knocking only while somebody listens for it."""
    paper = Paper(1.)
    top = 470 if wakes else 330
    paper.shape([(0, top + 14), (480, top - 10), (480, 800), (0, 800)], .30)
    paper.oval(386, top + 84, 44, 44, .95)
    paper.oval(404, top + 66, 40, 40, .30)
    for x, y, r in ((44, 66, 9), (118, 44, 6), (214, 74, 8), (290, 40, 6), (444, 166, 7), (28, 168, 6)):
        y += top
        paper.shape([(x, y - r), (x + 2, y - 2), (x + r, y), (x + 2, y + 2), (x, y + r), (x - 2, y + 2), (x - r, y), (x - 2, y - 2)], 1.)
    loopy(paper, 212, 664, 1.5, ink=.10, tilt=-6, asleep=True)
    paper.shape([(0, 716), (86, 692), (270, 730), (392, 700), (480, 726), (480, 800), (0, 800)], .62)  # the blanket
    paper.line([(0, 726), (86, 703), (270, 742), (392, 712), (480, 738)], 1., 7)
    for x, y in ((40, 768), (120, 752), (204, 776), (296, 768), (372, 754), (444, 778)):
        paper.oval(x, y, 7, 7, .97)
    paper.hand("Not in.", 240, 154 if wakes else 214, 76, pen=16)
    if wakes:
        for y, words in ((262, "“Hey Loopy”"), (342, "counts as"), (422, "knocking.")):
            paper.hand(words, 240, y, 38, pen=8.4)
    return paper.done()


@functools.lru_cache(4)
def laid(text):
    """(size, lines) for a message, in the largest letters that it fits in, or None. Quick, because somebody waits for the answer."""
    face, words, wide, high = font(100), text.split(), W - 2 * EDGE, FOOT - TOP - 18
    long, gap = [face.getlength(w) / 100 / S for w in words], face.getlength(" ") / 100 / S
    for size in SIZES:
        lines, room = [], 0.
        for word, one in zip(words, long, strict=True):
            if one * size > wide:
                break
            if lines and (one + gap) * size <= room:
                lines[-1], room = f"{lines[-1]} {word}", room - (one + gap) * size
            else:
                lines, room = [*lines, word], wide - one * size
        else:
            if lines and PITCH * size * len(lines) <= high:
                return size, lines
    return None


@functools.lru_cache(512)
def _drawn(letter):
    return bytes(font(20).getmask(letter))


def has_letters(text):
    """Whether the print has all of these."""
    return all(c.isspace() or c.isprintable() and _drawn(c) != _drawn("\U0010fffe") for c in text)


def stamp(at: datetime, now: datetime | None = None):
    """When it was dictated, as people say it. A day of the week is only good for six days."""
    clock = f"{at.hour % 12 or 12}:{at:%M} {'AM' if at.hour < 12 else 'PM'}"
    return f"{at:%b} {at.day}" if now is not None and (now - at).days > 5 else f"{at:%a} {clock}"


def message(text, at: datetime, now: datetime | None = None, *, hers=False):
    if (fits := laid(text) if has_letters(text) else None) is None:
        return None
    (size, lines), paper = fits, Paper(1.)
    for y, words, size_ in ((110, HERS, 41),) if hers else ((68, HEAD[0], 32), (134, HEAD[1], 32)):
        paper.hand(words, EDGE, y, size_, pen=7, at="l")
    paper.pen(True).rectangle((EDGE * S, 158 * S, (W - EDGE) * S, 163 * S), (BLACK, 255))
    y = (TOP + FOOT) / 2 - PITCH * size * len(lines) / 2 + .80 * size
    for line in lines:
        paper.printed(line, EDGE, round(y), size, at="l")
        y += PITCH * size
    paper.pen(True).rectangle((0, FOOT * S, W * S, H * S), (BLACK, 255))
    paper.printed(stamp(at, now), W / 2, 766, 68, shade=WHITE, weight=700)
    return paper.done(grey=False)


@functools.lru_cache(1)
def _blindfolded():
    paper = Paper(1.)
    paper.shape([(0, 548), (480, 526), (480, 800), (0, 800)], .72)
    paper.oval(240, 846, 250, 92, .16)
    paper.box(152, 742, 176, 90, 40, .86)
    loopy(paper, 236, 680, 1.55, tilt=5, blindfold=True)
    return paper


def word(what):
    """What stands on her chest in the guessing game. Two words stand one above the other."""
    paper, drawn = Paper(1.), _blindfolded()
    paper.art = drawn.art.copy()
    paper.pen(True).rectangle((0, 0, W * S, 118 * S), (BLACK, 255))
    paper.printed(SAYS_NOTHING, W / 2, 82, 66, shade=WHITE, weight=700)
    lines, middle = what.upper().split(), 330
    size = min(150 if len(lines) == 1 else 132, *(int(max(30, 100 * (W - 2 * EDGE) * S / font(100, 900).getlength(line))) for line in lines))
    pitch = 1.0 * size
    y = middle + .355 * size - pitch * (len(lines) - 1) / 2
    for line in lines:
        paper.printed(line, W / 2, round(y), size, weight=900)
        y += pitch
    return paper.done()


def greys(picture):
    return bool(np.isin(np.asarray(picture), (DARK, LIGHT)).any())


def packed(picture):
    """As a file for the screen: a quarter turned against the clock, because the panel lies on its side in the case. With one bit for each dot if that will do."""
    flat, file = Image.fromarray(np.rot90(np.asarray(picture)).copy()), io.BytesIO()
    (flat if greys(picture) else flat.convert("1", dither=Image.Dither.NONE)).save(file, "PNG", optimize=True)
    return file.getvalue()


def from_two_metres(picture):
    """How somebody with ordinary eyes sees it from there: blurred by a minute of arc. For whoever draws new ones."""
    from PIL import ImageFilter
    return picture.convert("L").filter(ImageFilter.GaussianBlur(MINUTE / 2.2))

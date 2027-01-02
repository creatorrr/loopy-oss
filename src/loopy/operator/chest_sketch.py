"""A small picture that Loopy draws herself, for the screen on her chest: flat shapes with a grain, as on the other cards, and its title below in her own hand.

    picture = drawn("paper .9\\nblob .3 120,200 240,120 360,200\\nloopy 240 560 1 0", "You, roughly.")     as the glass shows it, or None if there is nothing to see

A language model writes the shapes, one a line, and nothing of what it writes is carried out: every line is one of a few shapes with numbers, and whatever is none is left out.
"""

from __future__ import annotations

import math
import re

import numpy as np

from loopy.operator import chest_cards as cards
from loopy.operator.handwriting import SPACE, _strokes, learned

HIGH = 690  # the drawing has the glass down to here if there is a title, and 110 below are for that
MOST, POINTS, FEWEST = 140, 60, 4  # so many shapes, points of one, and at least so many for a picture
TITLE_HIGH, TITLE_EDGE = range(40, 25, -2), 20  # of an "x" in it. From 38 on it can be read two metres away
PLAIN = .06  # whose greys differ by less than this shows nothing


def title_high(title):
    """How high the letters of a title can be, or 0 if it has some that she hasn't learned, or is too long."""
    plain = learned(title or "")
    if not plain:
        return 0
    wide = sum(SPACE if c == " " else _strokes(c)[0] + .9 for c in plain) * 1.02
    return next((high for high in TITLE_HIGH if wide * high / 10 <= cards.W - 2 * TITLE_EDGE), 0)


def _smooth(points, closed):
    """A round line through all of them, as a list of points."""
    n, out = len(points), []
    at = (lambda i: points[i % n]) if closed else (lambda i: points[min(n - 1, max(0, i))])
    for i in range(n if closed else n - 1):
        a, b, c, d = (np.array(at(i + k), float) for k in (-1, 0, 1, 2))
        for t in np.linspace(0, 1, 9)[:-1]:
            out.append(tuple(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)))
    return out if closed else [*out, points[-1]]


def _row(line):
    """(kind, numbers, points), or None."""
    kind, *rest = line.strip().casefold().split() or [""]
    points = [tuple(float(v) for v in p.split(",")) for p in rest if "," in p]
    numbers = [float(p) for p in rest if "," not in p]
    if any(len(p) != 2 for p in points) or not all(math.isfinite(v) and abs(v) < 3000 for v in [*numbers, *(v for p in points for v in p)]):
        return None
    return kind, numbers, points[:POINTS]


def _put(paper, kind, n, points):
    """One shape. Whether it was one."""
    shade = lambda v: min(1., max(0., v))  # noqa: E731
    if kind == "oval" and len(n) in (5, 6):
        paper.oval(0, 0, abs(n[2]), abs(n[3]), shade(n[4]), (n[0], n[1], 1, *(n[5:] or (0,))))
    elif kind == "box" and len(n) in (6, 7):
        wide, high = abs(n[2]), abs(n[3])
        paper.box(-wide / 2, -high / 2, wide, high, min(abs(n[4]), wide / 2, high / 2), shade(n[5]), (n[0] + wide / 2, n[1] + high / 2, 1, *(n[6:] or (0,))))
    elif kind in ("shape", "blob") and len(n) == 1 and len(points) > 2:
        paper.shape(points if kind == "shape" else _smooth(points, True), shade(n[0]))
    elif kind == "line" and len(n) == 2 and len(points) > 1:
        paper.line(_smooth(points, False) if len(points) > 2 else points, shade(n[1]), min(80., max(3., n[0])))
    elif kind == "loopy" and len(n) in (3, 4):
        cards.loopy(paper, n[0], n[1], min(2.6, max(.25, n[2])), tilt=max(-40., min(40., *(n[3:] or (0.,)))))
    else:
        return False
    return True


def drawn(shapes, title=""):
    paper, put, bare = None, 0, 1.
    for line in re.split(r"[\n;]+", shapes)[:2 * MOST]:
        try:
            row = _row(line)
        except ValueError:
            continue
        if row is None:
            continue
        kind, numbers, points = row
        if paper is None:
            bare = min(1., max(0., numbers[0])) if kind == "paper" and len(numbers) == 1 else 1.
            paper = cards.Paper(bare)
            if kind == "paper":
                continue
        if put < MOST:
            put += _put(paper, kind, numbers, points)
    if put < FEWEST or np.asarray(paper.art, np.float32)[::cards.S, ::cards.S].std() < 255 * PLAIN:
        return None
    return finished(paper, title)


def finished(paper, title):
    """With the title below it, if she can write that. Else the ground goes on to the foot of the glass."""
    wide, foot, high = cards.W * cards.S, HIGH * cards.S, cards.H * cards.S
    paper.art.paste(paper.art.crop((0, foot - 1, wide, foot)).resize((wide, high - foot)), (0, foot))
    if size := title_high(title):
        paper.pen().rectangle((0, foot, wide, high), 255)
        paper.hand(title, cards.W / 2, HIGH + 55 + .55 * size, size, pen=.2 * size)  # the middle between a tall letter and a "g"
    return paper.done()

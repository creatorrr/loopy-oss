"""Which picture of a short burst is the good one: everybody's eyes open, faces sharp and whole, and her own head at rest.

    finder = Finder()                 in a thread: it starts the worker that finds faces (``watching_worker.py``), and closes it
    shot, seen = choose(shots, finder.look)
    seen.trouble                      what is wrong even with the best one, in a few plain words, or ""

People differ in how far their eyes open, so everybody is compared with themselves in the other pictures of the burst, and faces with the same
face for how sharp they are. Where nobody's face is found the sharpest picture is taken. It says where faces are and never whose they are.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import NamedTuple

import cv2
import numpy as np

from loopy.perception.watching import Watching
from loopy.perception.watching_worker import HEADER, LEFT_EYE, RIGHT_EYE, opened

LOG = logging.getLogger("loopy.album")
SHUT, HALF = .13, .62  # lids less far apart than this share of the eye's width, or than this share of what is usual for them, are shut
STILL_DPS, TURNS_DPS = 4., 25.  # she stands still, and from there on a picture is a smear
EDGE = .004  # a face so near to the rim of the picture is cut off
SMALL = 96  # pixels across, for how sharp a face is
MOST_S = 4.  # for all of it


class Shot(NamedTuple):
    frame: np.ndarray
    at: float  # the exposure
    pace: float | None = None  # degrees a second that her head turned then, if anybody knows


class Seen(NamedTuple):
    faces: tuple = ()  # boxes as shares of the picture, from the left
    trouble: str = ""


class Finder:
    """The worker that also watches people while she is awake, in a process of its own for a few seconds."""

    def __init__(self, command=None):
        self.watching = Watching(command=command)
        self.ready = False

    def open(self):
        """Loading takes a second, so whoever has the time does this first."""
        if not self.ready:
            self.watching._open()
            self.ready = True

    def look(self, frame):
        self.open()
        height, width = frame.shape[:2]
        return self.watching._ask((HEADER.pack(width, height, 0), np.ascontiguousarray(frame)), Watching.ANSWER_S)

    def close(self):
        self.watching._kill()


def crisp(gray):
    """How much fine detail there is, whatever the light."""
    return float(cv2.Laplacian(gray, cv2.CV_32F).var() / (gray.var() + 25.))


class _Face:
    def __init__(self, row, frame, gray):
        (self.x0, self.y0, self.x1, self.y1), marks, size = row[:4], row[5], np.array(frame.shape[1::-1])
        self.whole = min(self.x0, self.y0) > EDGE and max(self.x1, self.y1) < 1 - EDGE
        self.eyes = None if marks is None else min(opened(np.array(marks)[eye] * size) for eye in (RIGHT_EYE, LEFT_EYE))
        left, top, right, bottom = (max(0, round(v)) for v in (self.x0 * size[0], self.y0 * size[1], self.x1 * size[0], self.y1 * size[1]))
        part = gray[top:bottom, left:right]
        self.crisp = crisp(cv2.resize(part, (SMALL, SMALL), interpolation=cv2.INTER_AREA).astype(np.float32)) if min(part.shape) > 8 else 0.

    @property
    def box(self):
        return self.x0, self.y0, self.x1, self.y1


def choose(shots, look, *, clicked=None, clock=time.monotonic):
    """The best of these ``Shot`` and what there is to say about it. ``look`` finds faces in a picture as the worker tells them, and may fail. ``clicked`` is when people
    heard that it was taken. Of two that are about as good it is the one nearer to that, since they hold their smile until then."""
    began, rows = clock(), []
    for shot in sorted(shots, key=lambda s: s.pace if s.pace is not None else STILL_DPS):  # the calm ones first, in case time runs out
        faces, gray = [], cv2.cvtColor(shot.frame, cv2.COLOR_BGR2GRAY)
        if look is not None and clock() - began < MOST_S:
            try:
                faces = sorted((_Face(row, shot.frame, gray) for row in look(shot.frame)["faces"]), key=lambda f: f.x0)
            except Exception as wrong:  # then the sharpest has to do
                LOG.warning("Nobody finds faces in the pictures (%s)", type(wrong).__name__)
                look = None
        whole = crisp(cv2.resize(gray, (640, round(640 * gray.shape[0] / gray.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32))
        rows.append((shot, faces, whole))
    counts = Counter(len(faces) for _, faces, _ in rows)
    many = max((n for n, times in counts.items() if n and times >= max(1, .25 * len(rows))), default=0)  # a face that is in one picture alone is none
    if not many:
        sharpest = max(whole for *_, whole in rows) or 1.
        shot, *_ = max(rows, key=lambda r: (r[2] / sharpest) ** .7 * _calm(r[0]) * _near(r[0], clicked))
        return shot, Seen(trouble="everything is blurred, because you were turning" if (shot.pace or 0.) > TURNS_DPS else "")
    rows = [row for row in rows if len(row[1]) == many]
    usual = [np.percentile([f[k].eyes for _, f, _ in rows if f[k].eyes is not None] or [SHUT], 80) for k in range(many)]
    sharpest = [max(f[k].crisp for _, f, _ in rows) or 1. for k in range(many)]

    def awake(faces):
        return [1. if f.eyes is None else min(1., f.eyes / max(SHUT, usual[k])) for k, f in enumerate(faces)]

    def worth(row):
        shot, faces, _ = row
        return min(awake(faces)) ** 1.5 * min(f.crisp / sharpest[k] for k, f in enumerate(faces)) ** .7 * (1. if all(f.whole for f in faces) else .4) * _calm(shot) * _near(shot, clicked)
    shot, faces, _ = max(rows, key=worth)
    shut = sum(f.eyes is not None and (f.eyes < SHUT or open_ < HALF) for f, open_ in zip(faces, awake(faces), strict=True))
    trouble = ("everything is blurred, because you were turning" if (shot.pace or 0.) > TURNS_DPS else
               ("somebody's eyes are" if many > 1 else "their eyes are") + " shut in every one of them" if shut else
               ("one face is" if many > 1 else "their face is") + " partly out of the picture" if not all(f.whole for f in faces) else "")
    return shot, Seen(tuple(f.box for f in faces), trouble)


def _near(shot, clicked):
    return 1. if clicked is None else 1 - .15 * min(1., abs(shot.at - clicked) / .6)


def _calm(shot):
    return .8 if shot.pace is None else 1 / (1 + (shot.pace / (2 * STILL_DPS)) ** 2) ** .5

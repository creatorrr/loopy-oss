"""Where Loopy lives: the places she has stood at, and how it looked there each time, over days, so that she can be asked where something is or was.

    home = Home(folder)
    home.see(spots, yaw, at)            the points of a look (``footing.points``): which of her places this is, and how she stands there
    home.look(frame, pose, people, calibration, at)    a picture from a head at rest. The best few of a visit are kept
    home.doubt()                        somebody may have turned her or put her elsewhere, and ``see`` finds out
    home.where(at, yaw)                 (the place, which way that was in degrees of the place) for a moment of her life
    home.views()                        [(visit, its pictures)] for whoever answers a question: now, and the time before
    home.save(), home.forget()          on this computer only, for this user alone, and gone

It was tried what helps to answer sixty questions about two rooms (28 December 2026): a handful of plain photographs, picked by hand and with whoever was in them, got nearly
all of them, one long picture of the whole room with a ruler lost small things, and a list of things with their places knew only what somebody had thought of
writing down. So plain pictures are kept, and nobody looks at them before there is a question.

People are no part of a room. ``Silhouettes`` finds them in the picture itself, and they are painted over, with a rim, before a picture is kept. Where somebody
was a moment ago they still are, since the network misses a shoulder now and then. It also takes a chair with a
coat on it for somebody, and that is painted over as well: whatever tells the two apart can be wrong, and then somebody would show. Without the network nothing is kept. Of the pictures of a visit those stay that
together show the most of the room beside its people, and what is painted over in one is filled in from any other look of that visit in which nobody was there.
A picture that the radio link has torn does not agree with the look before it and is none of them.

A place is known by the points that stand out in it, seen from more or less the same spot. She has a name for each, desk-1 and so on, and what is ahead of her
there when she first comes is its direction 0. What was seen from a place stays with it when she is carried somewhere else and comes back.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from loopy.contracts.wall import wall
from loopy.perception.footing import (
    CELL_DEG,
    ENOUGH,
    FEW,
    REACH_DEG,
    SHARE,
    STAYS_DEG,
    apart,
    drift,
)

LOG = logging.getLogger("loopy.home")
NETWORK = ("opencv/human_segmentation_pphumanseg", "e876e63603f6c65c1a22576bfd5fc7c07ecf9eb9", "human_segmentation_pphumanseg_2023mar.onnx",
           "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24")  # Apache-2.0. See NOTICE.md
SPOT, UP = 2, 48  # degrees: the room around her head in fields of so much, from so far above the level to as far below
ROWS, COLUMNS, BEHIND = 2 * UP // SPOT, 360 // SPOT, 180.
FAR_M = 3.  # so far away the room is taken to be, since the camera swings a hand's breadth with the head
SOMEBODY, RIM, GONE_S = .25, 1, 15.  # a field is somebody's from this share on, with so many around it, and for so long after they were last seen there
HEAD_M, WHOLE_M, LEAST_DEG = .17, .5, 6.  # what the eyes tell of people is painted over as well: so far from their middle, or all of them where the network sees nobody, and never less than this
AGREE, CALM, WITHIN_S = 13., .75, 20.  # two looks at a field that differ by less in Lab show the same, and so much of a picture has to, against a look no older
KEPT = 6  # pictures of a visit
WORTH = 40  # fields that a picture has to show, and to add
PLAIN, RICH = .12, 14.  # what a field of bare wall counts, and from how much light and dark within it one counts in full
FRESH, SHARP = 25., 25.  # and what it counts for, in full fields, that a picture is the newest or the sharpest
SIZE, QUALITY = (1280, 720), 86
GREY = (112, 112, 112)
PX, LEAST = 12, 10  # pixels to a degree of what holes are filled from, and an island of fewer fields than this between people is left out
AGAIN_DEG = 3.  # two looks that tell of the same turn
STRANGE, ACROSS = 12, 50.  # looks in a row that show none of her places, and so many degrees between the outermost, and it is a new one. Whoever holds something before her eyes does that in one direction
ODD = 2  # looks in a row that show the place turned, and she doubts by herself
APART_S, NAP_S = 2 * 3600., 600.  # an earlier time is so long ago, or of another day, and after so long a sleep it is another visit


def private_place():
    """Beside the pictures of the room, for this user alone."""
    return Path.home() / ".local/share/loopy/home"


def fetch():
    """The network in the Hugging Face cache, downloaded once. A file that is not exactly the pinned one is refused."""
    from huggingface_hub import hf_hub_download

    model, revision, file, _ = NETWORK
    return _checked(Path(hf_hub_download(model, file, revision=revision)))


def fetched():
    """The same file if it is here already, or None. Never downloads."""
    from huggingface_hub import try_to_load_from_cache

    model, revision, file, _ = NETWORK
    path = try_to_load_from_cache(model, file, revision=revision)
    return _checked(Path(path)) if isinstance(path, str) else None


def _checked(path):
    import hashlib

    if hashlib.sha256(path.read_bytes()).hexdigest() != NETWORK[3]:
        raise ValueError(f"{path.name} is not the file that was tried")
    return path


class Silhouettes:
    """Where people are in a picture, whole or in part. PP-HumanSeg (Chu et al., 2021), some 15 ms on one core."""

    def __init__(self, path):
        import cv2

        self.net = cv2.dnn.readNet(str(path))

    def __call__(self, frame):
        """How much of each of 192 by 192 fields of the picture is somebody, from 0 to 1."""
        import cv2

        small = cv2.resize(frame, (192, 192), interpolation=cv2.INTER_AREA)
        self.net.setInput(cv2.dnn.blobFromImage(small, 1 / 127.5, mean=(127.5, 127.5, 127.5), swapRB=True))
        return self.net.forward("save_infer_model/scale_0.tmp_1")[0][1].astype(np.float32)


# The room around her head. Row and column of a field are degrees down from ``UP`` and to the right of what is right behind her.


def _grid():
    """Four points of every field, three metres away: (rows, columns, 4, 3)."""
    half = SPOT / 4
    pitch = np.radians((np.arange(ROWS)[:, None] + .5) * SPOT - UP + np.array([-half, -half, half, half]))[:, None]
    yaw = np.radians(BEHIND - (np.arange(COLUMNS)[:, None] + .5) * SPOT + np.array([-half, half, -half, half]))[None]
    return FAR_M * np.stack(np.broadcast_arrays(np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)), -1)


GRID = _grid()
COLUMN_YAW = BEHIND - (np.arange(COLUMNS) + .5) * SPOT


def _seen(pose, calibration):
    """(which fields are in the picture, where their four points are in it as shares of its width and height)"""
    turn, there = calibration._camera(pose)
    here = calibration._camera((0.,) * 9)[1]
    right, down, away = np.moveaxis((GRID + here - there) @ turn, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (right / away * calibration.K[0, 0] + calibration.K[0, 2]) / calibration.width
        y = (down / away * calibration.K[1, 1] + calibration.K[1, 2]) / calibration.height
    inside = ((away > .1) & (x >= 0) & (x < 1) & (y >= 0) & (y < 1)).all(-1)
    return inside, x, y


def _around(fields, by):
    """Those fields and all within so many of them. To the sides the room goes round."""
    import cv2

    wide = np.concatenate((fields[:, -by:], fields, fields[:, :by]), 1).astype(np.uint8)
    return cv2.dilate(wide, np.ones((2 * by + 1, 2 * by + 1), np.uint8))[:, by:-by] > 0


def _painted(frame, pose, calibration, blocked, bodies):
    """The picture with everybody painted over, cut to what is left of it, and the directions of its two sides. ``blocked`` are fields of the room, and ``bodies`` a mask of the picture
    itself, since a field at its edge that is only half in it has not been looked at."""
    import cv2

    wide, high = SIZE
    u, v = np.meshgrid((np.arange(wide // 8) + .5) * 8 / wide * calibration.width, (np.arange(high // 8) + .5) * 8 / high * calibration.height)
    rays = np.stack(((u - calibration.K[0, 2]) / calibration.K[0, 0], (v - calibration.K[1, 2]) / calibration.K[1, 1], np.ones_like(u)), -1) @ calibration.turn(pose).T
    yaw, down = np.degrees(np.arctan2(rays[..., 1], rays[..., 0])), -np.degrees(np.arctan2(rays[..., 2], np.hypot(rays[..., 0], rays[..., 1])))
    rows, columns = np.floor((down + UP) / SPOT).astype(int), np.floor((BEHIND - yaw) / SPOT).astype(int) % COLUMNS
    inside = (rows >= 0) & (rows < ROWS)
    theirs = np.where(inside, blocked[np.clip(rows, 0, ROWS - 1), columns], True)  # nobody has looked for people farther up or down than that
    theirs |= cv2.resize(bodies.astype(np.float32), theirs.shape[::-1], interpolation=cv2.INTER_AREA) > 0
    out = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA) if frame.shape[1::-1] != SIZE else frame.copy()
    out[cv2.resize(theirs.astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST) > 0] = GREY
    across, along = np.flatnonzero((~theirs).mean(0) > .04), np.flatnonzero((~theirs).mean(1) > .04)
    x0, x1, y0, y1 = (int(across[0]), int(across[-1]) + 1, int(along[0]), int(along[-1]) + 1) if len(across) and len(along) else (0, wide // 8, 0, high // 8)
    part, middle = (slice(y0, y1), slice(x0, x1)), high // 16
    return out[8 * y0:8 * y1, 8 * x0:8 * x1], float(yaw[middle, x0]), float(yaw[middle, x1 - 1]), (theirs[part], yaw[part].astype(np.float32), down[part].astype(np.float32))


def _unrolled(frame, pose, calibration, fields, bodies):
    """[(row, column, pixels)] of these fields of the room as they look in a picture, ``PX`` pixels to a degree. None that anybody is in, by the mask of the picture itself."""
    import cv2

    n, (rows, columns) = SPOT * PX, np.nonzero(fields)
    if not len(rows):
        return []
    step = (np.arange(n) + .5) / PX
    pitch = np.radians(rows[:, None, None] * SPOT - UP + step[None, :, None])
    yaw = np.radians(BEHIND - (columns[:, None, None] * SPOT + step[None, None, :]))
    turn, there = calibration._camera(pose)
    points = FAR_M * np.stack(np.broadcast_arrays(np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)), -1) + calibration._camera((0.,) * 9)[1] - there
    right, down, away = np.moveaxis(points.astype(np.float32) @ turn.astype(np.float32), -1, 0)
    x = (right / away * calibration.K[0, 0] + calibration.K[0, 2]) / calibration.width * frame.shape[1]
    y = (down / away * calibration.K[1, 1] + calibration.K[1, 2]) / calibration.height * frame.shape[0]
    tiles = cv2.remap(frame, x.reshape(-1, n).astype(np.float32), y.reshape(-1, n).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, n, n, 3)
    across, along = (np.clip(a / size * n_, 0, n_ - 1).astype(int) for a, size, n_ in ((x, frame.shape[1], bodies.shape[1]), (y, frame.shape[0], bodies.shape[0])))
    free = ~bodies[along, across].any((1, 2))
    return zip(rows[free], columns[free], tiles[free], strict=True)


@dataclass(eq=False)
class Glimpse:
    """One picture that is kept, and which of the fields it is kept for."""

    at: float  # seconds since 1970
    yaw: float  # of the head, in degrees of the place
    pitch: float
    sharp: float
    fields: np.ndarray = field(repr=False)  # what each of them counts, from 0 to 1. It is 0 for all that the picture doesn't show
    jpeg: bytes = field(repr=False)
    left: float = 0.  # the directions of its two sides
    right: float = 0.
    holes: tuple | None = field(default=None, repr=False)  # while the visit goes on: where somebody is painted over, and the directions there, for every eighth pixel


class Visit:
    """What she has seen of a place in one go. The pictures of an old one are read when somebody wants them: there will be thousands."""

    def __init__(self, place, began, ended, glimpses=(), name="", path=None, many=0):
        self.place, self.began, self.ended, self.name, self.path, self.many = place, began, ended, name, path, many  # the name of its file, and how many pictures are in it
        self._glimpses = None if path is not None else list(glimpses)
        self.free, self.changes, self.saved = {}, 0, 0  # {(row, column): how it looked when nobody was there last}, for the holes, and what has changed, and how much of that is on the disk

    @property
    def glimpses(self):
        if self._glimpses is None:
            try:
                with np.load(self.path, allow_pickle=False) as file:
                    rows = json.loads(str(file["about"]))["glimpses"]
                    self._glimpses = [Glimpse(fields=file[f"fields{i}"].astype(np.float32) / 255, jpeg=file[f"picture{i}"].tobytes(), **row) for i, row in enumerate(rows)]
            except Exception as wrong:  # noqa: BLE001 - it may be gone or broken
                LOG.warning("The pictures of one visit cannot be read (%s)", type(wrong).__name__)
                self._glimpses, self.many = [], 0
        return self._glimpses

    @glimpses.setter
    def glimpses(self, those):
        self._glimpses = those

    @property
    def pictured(self):
        return self.many > 0 if self._glimpses is None else bool(self._glimpses)

    def offer(self, new):
        """Keep it if the pictures with it show more of the room than those without. Of two that show the same, the newer and sharper one."""
        self.ended = max(self.ended, new.at)
        have = [*self.glimpses, new]
        if len(self.glimpses) < KEPT:
            if np.count_nonzero((new.fields > 0) & (self._shown(self.glimpses) == 0)) >= WORTH:
                self.glimpses = have
                return True
        sharpest, began = max(g.sharp for g in have), min(g.at for g in have)
        ways = [have[:i] + have[i + 1:] for i in range(len(have))]

        def worth(these):
            return self._shown(these).sum() + sum(FRESH * (g.at - began) / max(1., new.at - began) + SHARP * g.sharp / sharpest for g in these)
        best = max(ways, key=worth)
        if new not in best:
            return False
        self.glimpses = best
        return True

    @staticmethod
    def _shown(glimpses):
        return np.maximum.reduce([g.fields for g in glimpses]) if glimpses else np.zeros((ROWS, COLUMNS), np.float32)

    @property
    def when(self):
        return datetime.fromtimestamp(self.began), datetime.fromtimestamp(self.ended)


class _Sight:
    """What the looks before this one have seen in each field, for as long as she stands as she does."""

    def __init__(self):
        self.colours, self.seen_at = np.zeros((ROWS, COLUMNS, 3), np.float32), np.full((ROWS, COLUMNS), -math.inf)
        self.theirs_at = np.full((ROWS, COLUMNS), -math.inf)  # when somebody was there last


def _somebody(theirs, people, rows, columns, x, y):
    """(the fields that somebody covers, the same in the picture itself). ``theirs`` is from the network, and ``people`` are (direction, metres)."""
    import cv2

    high, wide = theirs.shape
    bodies = cv2.dilate((theirs > SOMEBODY).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    body = np.zeros((ROWS, COLUMNS), bool)
    body[rows, columns] = bodies[(y * high).astype(int), (x * wide).astype(int)].any(-1)
    for direction, metres in people:
        beside = abs(apart(COLUMN_YAW, direction))
        found = body[:, beside < LEAST_DEG].any()
        body |= (beside < max(LEAST_DEG, math.degrees(math.atan2(HEAD_M if found else WHOLE_M, metres))))[None]
    return body, bodies


class Home:
    """One for the whole of Play. Without a folder nothing outlasts Play.

    ``see``, ``look``, ``save``, ``views`` and ``pictures`` take their time and belong into another thread. ``doubt``, ``wake``, ``where`` and ``times`` are for the motors' loop:
    they wait for nobody. A look that was under way when somebody raised a doubt settles nothing.
    """

    def __init__(self, folder=None, *, keeps=True, people=None, shows_a_face=lambda picture: False):
        self.folder, self.keeps, self.people = folder, keeps, people  # whether this visit is written down, and what finds people
        self.shows_a_face = shows_a_face  # ``faces.finder`` where its network is there: the one of the silhouettes misses a face on a telephone that somebody holds up
        self.lock, self.looking = threading.RLock(), threading.RLock()  # for a moment, when something is added or thrown away, and for as long as a picture takes
        self.doubts, self.known = 0, -1  # how often somebody may have moved her, and how often they had when her place was found
        self.places = {}  # {name: {cell: (yaw, points)}}
        self.running = ""  # the name of the visit that goes on
        self.visits = []  # the oldest first, and the one that goes on last
        self.era, self.unwanted = 0, False  # grows when it is to be forgotten, and then nothing is kept until she wakes again
        self.since = -math.inf  # and when that was: a picture taken before it may still be on its way from the camera
        self.trail = []  # (since when, place, offset, until when that is known) of every visit
        self.behind = False  # whether the file of her places is older than that of a visit
        self._lost()
        self._load()

    def _lost(self):
        self.here, self.offset, self.known = None, 0., -1  # her place, and what is to be added to a direction of her body for one of the place
        self.guesses, self.strange, self.odd = [], [], 0  # looks that tell of a place, and those that show none, each with the number of doubts until then
        self.fresh = []  # looks in a direction that is new to her. She learns them once one that she knows is where it was: only then has nobody turned her before them
        self.fitted = deque(maxlen=12)  # when looks were taken that showed the place as she knows it
        self.sight = _Sight()

    # Which place it is.

    @property
    def sure(self):
        """Whether she stands where she was seen to stand last."""
        return self.here is not None and self.known == self.doubts

    def see(self, spots, yaw, at, era=None):
        """Finds her place by the points of a look. Returns its name once that is known. ``era`` is that of the moment at which it was taken."""
        doubts, era = self.doubts, self.era if era is None else era
        if self.unwanted or at <= self.since or len(spots[0]) < FEW:
            return self.here
        sure, here, offset = self.sure, self.here, self.offset
        if sure:
            stands, turned, new = self._still(here, offset, spots, yaw)
        else:
            found = max((self._fit(name, spots) for name in tuple(self.places)), key=lambda row: row[2], default=None)
        with self.lock:
            if self.unwanted or era != self.era or doubts != self.doubts or (sure, here, offset) != (self.sure, self.here, self.offset):
                return self.here
            if sure:
                if stands:
                    self.fitted.append(at)
                    self.odd = 0
                    for there, way in (*self.fresh, (spots, yaw)):
                        self._learn(there, way)
                    self.fresh = []
                elif new:
                    self.fresh = [*self.fresh[-7:], (spots, yaw)]
                elif turned:  # nothing of that is learnt, or she would take it for how she has always stood
                    self.fresh = []
                    self.odd += 1
                    self.doubts += self.odd >= ODD
                return self.here
            self.odd = 0
            self.guesses, self.strange = ([row for row in rows if row[2] == doubts] for rows in (self.guesses, self.strange))
            if found is not None and found[2] >= ENOUGH and found[3] >= SHARE:
                name, offset = found[:2]
                self.strange = []
                self.guesses = [row for row in self.guesses if row[0] == name and abs(apart(row[1], offset)) < AGAIN_DEG] + [(name, offset, doubts)]
                if len(self.guesses) > 1:
                    self._stand(name, float(apart(self.guesses[0][1] + np.median([apart(row[1], self.guesses[0][1]) for row in self.guesses]), 0.)), at, doubts)
                    self._learn(spots, yaw)
                return self.here
            many = 1 + (self.strange[-1][3] if self.strange else 0)  # in a row. Only the newest in each direction is kept: a look is a third of a megabyte, and this can go on all evening
            self.strange = [row for row in self.strange if round(row[1] / CELL_DEG) != round(yaw / CELL_DEG)] + [(spots, yaw, doubts, many)]
            turns = [row[1] for row in self.strange]
            if many >= STRANGE and max(turns) - min(turns) >= ACROSS or not self.places and many > 1:
                name = f"desk-{1 + max((int(n.rsplit('-', 1)[1]) for n in (*self.places, *(row[1] for row in self.trail))), default=0)}"  # never one that an old visit has, though its place is lost
                self.places[name], seen = {}, self.strange
                self._stand(name, 0., at, doubts)
                for old, there, *_ in seen:
                    self._learn(old, there)
            return self.here

    def _still(self, name, offset, spots, yaw):
        """(whether a look shows the place as she knows it, whether it shows it turned, whether she has never looked there)"""
        there = np.column_stack((apart(spots[0][:, 0] + offset, 0.), spots[0][:, 1])), spots[1]
        cells = dict(self.places.get(name, {}))  # as they are now: meanwhile all of it may be forgotten
        near = sorted((abs(apart(at, yaw + offset)), cell) for cell, (at, _) in cells.items())
        rows = [drift(there, cells[cell][1]) for gap, cell in near[:4] if gap < REACH_DEG]
        known = [by for by, many, share in rows if many >= ENOUGH and share >= SHARE]
        stands = any(abs(by) <= STAYS_DEG for by in known)
        return stands, bool(known) and not stands, not rows

    def _fit(self, name, spots):
        """(place, by how much her directions are to be corrected there, points that agree on that, their share)"""
        rows = [drift(spots, old) for _, old in tuple(self.places.get(name, {}).values())]
        by, many, share = max(rows, key=lambda row: row[1], default=(0., 0, 0.))
        return name, -by, many, share

    def _stand(self, name, offset, at, doubts):
        moved = name != self.here or abs(apart(offset, self.offset)) > AGAIN_DEG
        if moved or not self.trail or self.trail[-1][3] < math.inf:
            LOG.info("She stands at %s, turned by %.0f degrees", name, offset)
            self._until(min(at, self.fitted[-1]) if self.fitted else at)
            self.trail.append((at, name, offset, math.inf))
        if moved or not self.running:
            self.sight = _Sight()
        if name != self.here or not self.running:
            self.running = f"{datetime.fromtimestamp(at):%Y%m%dT%H%M%S}"
            while any(v.name == self.running for v in self.visits):
                self.running += "b"
            self.visits.append(Visit(name, at, at, name=self.running))
        self.here, self.offset, self.known, self.guesses, self.strange, self.fresh = name, offset, doubts, [], [], []
        self.fitted.append(at)

    def _end(self, row):
        """Until when that row of the trail holds. While somebody may have moved her that is the last look that showed it."""
        return row[3] if row[3] < math.inf or self.sure else max(row[0], self.fitted[-1]) if self.fitted else row[0]

    def _until(self, at):
        """Nobody has seen her stand as in the last row of the trail after that."""
        if self.trail and self.trail[-1][3] == math.inf:
            self.trail[-1] = (*self.trail[-1][:3], at)

    def _learn(self, spots, yaw):
        there = float(apart(yaw + self.offset, 0.))
        self.places[self.here][round(there / CELL_DEG)] = there, (np.column_stack((apart(spots[0][:, 0] + self.offset, 0.), spots[0][:, 1])), spots[1])

    def doubt(self):
        """Somebody may have moved her. Nothing is learnt or kept until a look has found her place again."""
        self.doubts += 1

    def where(self, at, yaw=None):
        """(place, direction) for a moment of her life, as ``book.moment.Moment`` has them, or ("", None). ``yaw`` is where that was from her body then. The visits before this one count as
        well, so that whoever writes the moments down at night can ask."""
        row = next((row for row in reversed(self.trail) if row[0] <= at <= self._end(row)), None)
        return ("", None) if row is None else (row[1], None if yaw is None else float(apart(yaw + row[2], 0.)))

    # The pictures.

    def look(self, frame, pose, people, calibration, at, era=None):
        """A picture from a head at rest that ``see`` has had as well. ``people`` are (bearing, metres), as the eyes have them, and ``era`` is that of the moment at which it was taken.
        Returns whether it is kept."""
        era = self.era if era is None else era
        import cv2

        with self.looking:
            with self.lock:
                doubts, offset, sight = self.doubts, self.offset, self.sight
                visit = self.visits[-1] if self.visits and self.visits[-1].name == self.running else None
                # what has not shown the place as she knows it may be from after somebody has turned her
                if self.people is None or era != self.era or at <= self.since or not self.sure or self.unwanted or visit is None or not any(abs(at - t) < .5 for t in self.fitted):
                    return False
            theirs = self.people(frame)
            pose = (*pose[:2], float(apart(pose[2] + offset, 0.)), *pose[3:])
            inside, x, y = _seen(pose, calibration)
            rows, columns = np.nonzero(inside)
            x, y = x[rows, columns], y[rows, columns]
            lab = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
            new = np.zeros((ROWS, COLUMNS, 3), np.float32)
            new[rows, columns] = lab[(y * 180).astype(int), (x * 320).astype(int)].mean(1)
            same = np.linalg.norm(new - sight.colours, axis=-1) < AGREE
            fields, bodies = _somebody(theirs, [(bearing + offset, metres) for bearing, metres in people], rows, columns, x, y)
            sight.theirs_at[fields] = at
            blocked = _around(at - sight.theirs_at < GONE_S, RIM)
            free = inside & ~blocked
            count, parts, sizes, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
            free &= sizes[parts, cv2.CC_STAT_AREA] >= LEAST
            blocked |= inside & ~free
            both = free & (at - sight.seen_at < WITHIN_S)
            calm = np.count_nonzero(both) >= WORTH and np.count_nonzero(both & same) >= CALM * np.count_nonzero(both)
            settled = both & same & (at - sight.seen_at > .7)
            sight.colours[inside], sight.seen_at[inside] = new[inside], at
            if not calm:
                return False
            picture, left, right, holes = _painted(frame, pose, calibration, blocked, bodies)
            if self.shows_a_face(picture):
                return False
            tiles, glimpse = {(int(r), int(c)): tile for r, c, tile in _unrolled(frame, pose, calibration, settled, bodies)}, None
            if np.count_nonzero(free) >= WORTH:
                grey = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
                spread = np.sqrt(np.maximum(cv2.blur(grey * grey, (17, 17)) - cv2.blur(grey, (17, 17))**2, 0.))
                fields = np.zeros((ROWS, COLUMNS), np.float32)
                fields[rows, columns] = np.clip(spread[(y * 360).astype(int), (x * 640).astype(int)].max(-1) / RICH, PLAIN, 1.)
                fields[~free] = 0.
                glimpse = Glimpse(at, pose[2], pose[1], float(cv2.Laplacian(grey, cv2.CV_32F)[8:-8, 8:-8].var()), fields,
                                  cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes(), left, right, holes)
            with self.lock:  # all of it or nothing: somebody may have moved her meanwhile, or wants it forgotten
                if (doubts, era) != (self.doubts, self.era) or self.unwanted or self.visits[-1] is not visit:
                    return False
                visit.free, visit.changes = visit.free | tiles, visit.changes + 1
                return glimpse is not None and visit.offer(glimpse)

    def _filled(self, glimpse, free):
        """Its picture with what is behind people, as far as she has seen that in this visit without them."""
        import cv2

        if glimpse.holes is None:
            return glimpse.jpeg
        theirs, yaw, down = glimpse.holes
        rows, columns = np.floor((down + UP) / SPOT).astype(int), np.floor((BEHIND - yaw) / SPOT).astype(int) % COLUMNS
        wanted = {(int(r), int(c)) for r, c in zip(rows[theirs], columns[theirs], strict=True)} & free.keys()
        if not wanted:
            return glimpse.jpeg
        n = SPOT * PX
        wall = np.zeros((ROWS * n, COLUMNS * n, 3), np.uint8)
        for r, c in wanted:
            wall[r * n:(r + 1) * n, c * n:(c + 1) * n] = free[r, c]
        known = np.zeros((ROWS, COLUMNS), bool)
        known[tuple(np.array(sorted(wanted)).T)] = True
        picture = cv2.imdecode(np.frombuffer(glimpse.jpeg, np.uint8), cv2.IMREAD_COLOR)
        size = picture.shape[1::-1]
        x, y = ((BEHIND - yaw) % 360 * PX).astype(np.float32), ((down + UP) * PX).astype(np.float32)
        if np.ptp(x) > 180 * PX:  # it lies across the seam of the wall, which is behind her
            x = np.where(x > 180 * PX, x - 360 * PX, x)
        x, y = cv2.resize(x, size), cv2.resize(y, size)
        behind = cv2.remap(wall, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        there = known[np.clip(y // n, 0, ROWS - 1).astype(int), (x // n).astype(int) % COLUMNS]
        seen = there & (cv2.resize(theirs.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)
        picture[seen] = behind[seen]
        return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()

    def pictures(self, visit):
        """[(glimpse, its picture)] of a visit from the left to the right."""
        with self.looking:
            return [(g, self._filled(g, visit.free)) for g in sorted(visit.glimpses, key=lambda g: -g.yaw)]

    def views(self, before=None, there=None):
        """[(visit, its ``pictures``)] of her place, or of the last one where nobody knows it yet: the newest visit that shows anything, and the one before it, of an earlier
        time of the day at least. ``before`` names another visit to look back to, and ``there`` are the ``times`` to choose from."""
        if not (there := self.times() if there is None else there):
            return []
        now = there[-1]
        old = [v for v in there[:-1] if now.began - v.ended > APART_S or v.when[1].date() != now.when[0].date()]
        old = [v for v in there[:-1] if v.name == before] if before else old[-1:]
        return [(v, self.pictures(v)) for v in (now, *old)]

    def times(self):
        """Every visit to her place that has pictures, the oldest first."""
        visits = tuple(self.visits)
        name = self.here or (visits[-1].place if visits else None)
        return [v for v in visits if v.place == name and v.pictured]

    # On the disk.

    def save(self):
        """Every visit that is not there yet as it is now, and what her places look like, if they are to be kept."""
        with self.looking:
            with self.lock:
                if self.folder is None or not self.keeps or self.unwanted:
                    return False
                era, now, due = self.era, wall().timestamp(), [(v, list(v.glimpses), v.free, v.changes) for v in self.visits if v.changes > v.saved and v.glimpses]
                places = {name: dict(cells) for name, cells in self.places.items()}
                about = [dict(place=v.place, began=v.began, ended=v.ended, glimpses=[dict(at=g.at, yaw=g.yaw, pitch=g.pitch, sharp=g.sharp, left=g.left, right=g.right) for g in glimpses],
                              trail=[[*row[:3], min(self._end(row), now)] for row in self.trail if row[1] == v.place and row[3] > v.began and row[0] <= v.ended]) for v, glimpses, *_ in due]
                if not due and not self.behind:
                    return False
                self.behind = True
            for (visit, glimpses, free, changes), row in zip(due, about, strict=True):
                parts = {f"picture{i}": np.frombuffer(self._filled(g, free), np.uint8) for i, g in enumerate(glimpses)} | {f"fields{i}": np.round(255 * g.fields).astype(np.uint8) for i, g in enumerate(glimpses)}
                path = self._write("visits", f"visit-{visit.name}.npz", dict(about=np.array(json.dumps(row)), **parts), era)
                if path is None:
                    return False
                with self.lock:
                    visit.saved = changes
                    if visit.name != self.running and visit.changes == changes and era == self.era:  # it is over, so it need not lie in memory
                        visit.path, visit.many, visit.free, visit.glimpses = path, len(glimpses), {}, None
            looks = {f"{name}/{cell}/{part}": value for name, cells in places.items() for cell, (yaw, (spots, points)) in cells.items()
                     for part, value in (("yaw", np.array(yaw)), ("spots", spots.astype(np.float32)), ("points", points.astype(np.uint8)))}
            if self._write("places", "places.npz", looks, era) is None:
                return False
            self.behind = False
            return True

    def _write(self, part, name, parts, era):
        """One file, replaced as a whole, that nobody else may read. Returns where it is, or None if everything was to be forgotten meanwhile."""
        data = io.BytesIO()
        np.savez_compressed(data, **parts)
        new = self.folder / f"new-{name}"
        with self.lock:  # some hundredths of a second at the most, and nothing reaches the disk that was to be forgotten
            if era != self.era:
                return None
            for folder in (self.folder, self.folder / part):
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                folder.chmod(0o700)
            try:
                new.unlink(missing_ok=True)
                with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                    file.write(data.getbuffer())
                os.replace(new, self.folder / part / name)
            finally:
                new.unlink(missing_ok=True)
            return self.folder / part / name

    def _load(self):
        if self.folder is None or not self.folder.is_dir():
            return
        if self.keeps:
            sweep(self.folder)
        try:
            with np.load(self.folder / "places/places.npz", allow_pickle=False) as file:
                for key in file.files:
                    name, cell, part = key.split("/")
                    self.places.setdefault(name, {}).setdefault(int(cell), {})[part] = file[key]
            self.places = {name: {cell: (float(p["yaw"]), (p["spots"].astype(float), p["points"].astype(np.float32))) for cell, p in cells.items()} for name, cells in self.places.items()}
        except FileNotFoundError:
            pass
        except Exception as wrong:  # noqa: BLE001 - whatever is wrong with it, she begins anew
            self.places = {}
            LOG.warning("Her places cannot be read (%s), so she will know none of them", type(wrong).__name__)
        for path in sorted((self.folder / "visits").glob("visit-*.npz")):
            try:
                with np.load(path, allow_pickle=False) as file:
                    about = json.loads(str(file["about"]))
                self.visits.append(Visit(about["place"], about["began"], about["ended"], name=path.stem.removeprefix("visit-"), path=path, many=len(about["glimpses"])))
                self.trail += [tuple(row) for row in about["trail"]]
            except Exception as wrong:  # noqa: BLE001 - one that is broken is no reason to lose the others
                LOG.warning("The pictures of one visit cannot be read (%s)", type(wrong).__name__)
        self.visits = [v for v in self.visits if v.place in self.places]

    def wake(self, at):
        """She wakes up: from now on it is kept again, and nobody knows yet where she stands. After a longer sleep it is another visit."""
        if self.visits and at - self.visits[-1].ended > NAP_S:
            self.running = ""
            self._until(self.visits[-1].ended)
        self.unwanted = False
        self.doubt()

    def without_pictures(self):
        """Somebody wants to be forgotten who may be in one of them, though everybody is painted over. She still knows her places. Returns whether they are gone from the disk as well."""
        with self.lock:
            self.era, self.since = self.era + 1, wall().timestamp()
            self.visits, self.running = [], ""
            if self.here is not None:  # and she goes on where she is
                self._stand(self.here, self.offset, wall().timestamp(), self.known)
            self.fitted.clear()
            return self.folder is None or clear(self.folder, "visits")

    def forget(self):
        """Nothing is left of any place, and nothing new is kept until she wakes again. Returns whether it is gone from the disk as well."""
        with self.lock:
            self.era, self.since = self.era + 1, wall().timestamp()
            self.visits, self.running, self.places, self.trail, self.unwanted, self.behind = [], "", {}, [], True, False
            self._lost()
            return self.folder is None or clear(self.folder, "visits", "places")


OURS = re.compile(r"(visit-\d{8}T\d{6}b*|places)\.npz")  # and nothing else in these folders is touched
MANY = 60  # files that are deleted while whoever asks waits, on the motors' loop


def clear(folder, *parts):
    """Delete these parts of her home. More than a year or so of it is out of the way at once and is deleted beside. Returns whether nothing is left, as far as that is known."""
    try:
        if not folder.is_dir():
            return True
        left = [old for old in folder.glob("forgotten-*") if re.fullmatch(r"forgotten-\d+", old.name)]  # what could not be deleted before
        for part in (folder / part for part in parts):
            if part.is_dir() and sum(1 for _ in os.scandir(part)) > MANY:
                left.append(folder / f"forgotten-{time.time_ns()}")
                os.replace(part, left[-1])
            elif part.is_dir():
                _empty(part)
        for file in folder.glob("new-*.npz"):
            if OURS.fullmatch(file.name.removeprefix("new-")):
                file.unlink(missing_ok=True)
        if sum(1 for old in left for _ in os.scandir(old)) > MANY:
            threading.Thread(target=sweep, args=(folder,), name="forgets-home").start()
        else:
            for old in left:
                _empty(old)
        return True
    except OSError as wrong:
        LOG.error("The pictures of her home could not be deleted (%s): %s", type(wrong).__name__, folder)
        return False


def _empty(folder):
    for file in folder.iterdir():
        if OURS.fullmatch(file.name):
            file.unlink(missing_ok=True)
    with contextlib.suppress(OSError):  # something else is in it
        folder.rmdir()


def sweep(folder):
    """Delete what is out of the way, also what was left when Play ended in the middle of that."""
    for old in folder.glob("forgotten-*"):
        if re.fullmatch(r"forgotten-\d+", old.name) and old.is_dir():
            try:
                _empty(old)
            except OSError as wrong:
                LOG.error("The pictures of her home could not be deleted (%s): %s", type(wrong).__name__, old)


class Shut:
    """Her home while she is not to know of it: only there to forget what is on the disk from before."""

    def __init__(self, folder):
        self.folder = folder

    def without_pictures(self):
        return clear(self.folder, "visits")

    def forget(self):
        return clear(self.folder, "visits", "places")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["fetch"]:
        raise SystemExit("python -m loopy.perception.home fetch")
    print(fetch())

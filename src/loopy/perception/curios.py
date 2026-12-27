"""What there is to look at in the room, from the camera pictures Loopy has anyway.

    curios = Curios(calibration)
    curios.see(taken_at, frame, pose, people)    a picture, where the head was then, and who is in it
    curios.spots                                 what stands out by its colour or light, and what is new or was moved, each at its place in the room
    curios.light                                 how bright the room is, 0 to 1
    curios.window                                (bearing, elevation) of the brightest patch in it, or None
    curios.forget()

Every picture taken with the head still is laid onto a small map of the room, one cell a degree, by where the head was at that moment.
So a thing stays where it is however Loopy turns, and a place that looks different from the last time shows it. People are cut out before
anything is kept, with room for their arms, for as long as they may still be there: a spot is a thing and nobody. It names nothing. A spot is "something orange", and whoever sees
the picture may know what that is. All of it is in memory only and gone with ``forget``.

It takes some 8 ms about once a second. ``things`` in ``see`` is for whoever finds things in a better way, such as Apple Vision's saliency
(``watching_worker``): boxes in shares of the picture and how sure each is. Without them the colours of the map have to do.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from loopy.perception.keepsake import colour

LOG = logging.getLogger("loopy.curios")
WIDE, HIGH = 92, 44  # degrees that the map goes to either side, and up and down
EVERY_S, STILL_DPS = .8, 6.  # between two pictures that are looked at, and how fast the head may turn in them
EDGE = .05  # share of the picture along its border that is left out
SMALL = 320, 180
SLIP = 2  # cells by which a picture may lie beside the map, since nobody knows to a degree where the head was
DIFFERS, MOST_NEW = 13., .35  # in Lab: a cell that has changed. When more of the view than this has, the light or the room has
LASTS = 3  # looks for which it has to stay changed, or somebody's arm would do
KNOWN = 4  # and a place has been looked at so often before anything there can be new
SECTOR = 12.  # degrees of the head's turn: what is near looks displaced from elsewhere, so a picture is compared with those from about there
STRAYS = 3  # cells, and even then by as much, since the head also rises, leans and tilts
SCALES = ((1.2, 5.), (2.5, 9.))  # degrees: how large a patch is, and what is around it
LIGHT_SHARE = .45  # how much a patch of light counts beside one of colour
LEAST, FULL = 9., 34.  # in Lab: what hardly stands out from what is around it, and what could not do so more
APART_DEG, SAME_DEG, SAME_LAB = 9., 6., 26.  # between two spots, and what is the same one again
MOST, SEEN = 10, 3  # spots, and in how many looks one has to be found before it counts
FORGET = 6  # and in how many it has to be missing where it should be before it is gone
HEAD_M, ARMS_M, THERE_S = .17, .5, 25.  # from the middle of somebody to the side, at their head and below it, and how long they are taken to be there still
NEAR_M = 1.6  # whoever is no farther away may have a hand anywhere in the picture
GLARE, HIGHEST = .95, 22.  # a lamp or a window this light says nothing new, and what is higher up than this Loopy cannot look at
BRIGHT, WINDOW = .9, 40  # and so light, and that many cells large, is what one may watch the light in


@dataclass(frozen=True, slots=True)
class Spot:
    """Something in the room that catches the eye. Bearings are as everywhere: positive to Loopy's left, elevation positive up."""

    id: str
    bearing: float
    elevation: float
    pull: float  # 0 to 1: how much it stands out
    colour: str  # in a word, as somebody would say it
    since: float  # when it was first seen there
    news: float = -math.inf  # when it was found to be new or moved, if it was
    name: str = ""  # what it is, if anybody knows
    seen: float = 0.  # when it was in view last


def grid():
    """(rows, columns, 3) directions into the room of the middle of each cell: forward, left and up. The first row is the highest, the first
    column the farthest to the left."""
    up, left = np.radians(HIGH - .5 - np.arange(2 * HIGH)), np.radians(WIDE - .5 - np.arange(2 * WIDE))
    return np.stack([np.cos(up)[:, None] * np.cos(left), np.cos(up)[:, None] * np.sin(left), np.broadcast_to(np.sin(up)[:, None], (2 * HIGH, 2 * WIDE))], -1)


def place(row, column):
    """(bearing, elevation) of a place on the map."""
    return float(WIDE - .5 - column), float(HIGH - .5 - row)


def cell(bearing, elevation):
    return HIGH - .5 - elevation, WIDE - .5 - bearing


def within(mask, sigma, *layers):
    """Each layer blurred as if there were nothing outside of ``mask``."""
    full = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    return [cv2.GaussianBlur(x * (mask[..., None] if x.ndim == 3 else mask), (0, 0), sigma) / np.maximum(full, 1e-3)[..., None if x.ndim == 3 else ...] for x in layers]


def lab(picture):
    return cv2.cvtColor(picture, cv2.COLOR_BGR2LAB)


def astray(new, old):
    """How much each cell of two pictures differs from whatever the other one has near there, so that what only looks displaced does not."""
    gaps = [np.full(new.shape[:2], np.inf, np.float32) for _ in range(2)]
    for down in range(-STRAYS, STRAYS + 1):
        for aside in range(-STRAYS, STRAYS + 1):
            for gap, here, other in ((gaps[0], new, old), (gaps[1], old, new)):
                np.minimum(gap, ((here - np.roll(other, (down, aside), (0, 1)))**2).sum(-1), out=gap)
    return np.sqrt(np.maximum(*gaps))


class Curios:
    def __init__(self, calibration, view=None):
        """``view`` is ``watching.View``, which knows where in the room a picture was taken."""
        if view is None:
            from loopy.perception.watching import View as view
        self.calibration, self.view, self.dirs = calibration, view, grid()
        self.up, self.left = np.mgrid[HIGH - .5:-HIGH:-1, WIDE - .5:-WIDE:-1]
        self.serial, self.fault = 0, None
        self.forget()

    def forget(self):
        """Loopy wakes. The head may stand anywhere now, and nobody asked for the room to be kept."""
        shape = 2 * HIGH, 2 * WIDE
        self.map, self.looks = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.int32)  # as last seen, from anywhere: blue, green and red, 0 to 1
        self.before = {}  # the same from each way the head was turned, and for how many looks each cell has been different
        self.found = {}  # id: [Spot, its colour in Lab, looks that found it, looks that missed it]
        self.spots, self.light, self.window = (), None, None
        self.last, self.next, self.people = None, -math.inf, {}
        self.things = -math.inf, ()  # when somebody who knows better last said what stands out, and where

    # What arrives.

    def see(self, at, frame, pose, people=(), things=None):
        """Take in one picture, BGR, if the head was still and the last one is a while ago. Never raises: it is only for fun."""
        before, self.last = self.last, (at, pose)
        if things is not None:
            view = self.view(self.calibration, pose)
            self.things = at, [(*self._of_box(view, box), sure) for *box, sure in things]
        if self.fault or before is None or at < self.next or not 0 < at - before[0] < .5:
            return False
        if max(abs(a - b) for a, b in zip(pose[:3], before[1][:3], strict=True)) > STILL_DPS * (at - before[0]):
            return False
        self.next = at + EVERY_S
        try:
            self._look(at, frame, pose, people)
        except Exception as exc:
            self.fault, self.spots = type(exc).__name__, ()
            LOG.error("Loopy has nothing to be curious about any more (%s)", self.fault)
        return True

    def _look(self, at, frame, pose, people):
        view = self.view(self.calibration, pose)
        x, y, deep = np.moveaxis(self.dirs @ view.turn, -1, 0)
        deep = np.where(deep > .2, deep, np.nan)
        u, v = x / deep * view.focal[0] + view.middle[0], y / deep * view.focal[1] + view.middle[1]
        there = (abs(u - .5) < .5 - EDGE) & (abs(v - .5) < .5 - EDGE)
        self.people |= {p.id: p for p in people}
        self.people = {ident: p for ident, p in self.people.items() if at - p.seen_at < THERE_S}
        for p in self.people.values():
            aside, up = abs(self.left - p.bearing), self.up - p.elevation
            head, arms = (math.degrees(math.atan2(m, p.distance)) for m in (HEAD_M, ARMS_M))
            there &= ~((aside < head) & (up < 1.2 * head) | (aside < arms) & (up < -.3 * head))
        small = cv2.GaussianBlur(cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA), (0, 0), 1.6).astype(np.float32) / 255
        new = cv2.remap(small, np.nan_to_num(u * SMALL[0] - .5, nan=-9).astype(np.float32), np.nan_to_num(v * SMALL[1] - .5, nan=-9).astype(np.float32), cv2.INTER_LINEAR)
        if any(p.distance < NEAR_M for p in self.people.values()):  # nor any other skin
            light, red, yellow = np.moveaxis(lab(new), -1, 0)
            there &= ~cv2.dilate(((light > 30) & (red > 7) & (red < 35) & (yellow > 6) & (yellow < 40)).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if there.sum() < 300:
            return
        self.light = float(np.percentile(lab(new)[there][:, 0], 60)) / 100
        glare = cv2.dilate((new.max(-1) > GLARE).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        new, there = self._laid_on(new, there)
        self._compare(at, round(pose[2] / SECTOR), new.astype(np.float32), there, glare)
        self.map[there] += np.where(self.looks[there] > 0, .5, 1.)[:, None] * (new[there] - self.map[there])
        self.looks += there
        self.window = self._brightest()
        self._recognise(at, self.things[1] if at - self.things[0] < 2 else self._salient(there), there)

    def _brightest(self):
        """The middle of the largest patch of light, no higher than Loopy can look."""
        count, _, stats, middles = cv2.connectedComponentsWithStats(((self.map.max(-1) > BRIGHT) & (self.looks > 1)).astype(np.uint8))
        if count < 2 or stats[1:, cv2.CC_STAT_AREA].max() < WINDOW:
            return None
        column, row = middles[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        bearing, elevation = place(row, column)
        return round(bearing, 1), round(max(-HIGHEST, min(HIGHEST, elevation)), 1)

    def _laid_on(self, new, there):
        """The picture moved to where it fits the map best, and lit as the map is."""
        both = there & (self.looks > 1)
        if both.sum() < 600:
            return new, there
        best, light, was = None, np.log(new[..., 1] + .02), np.log(self.map[..., 1] + .02)
        for down in range(-SLIP, SLIP + 1):
            for aside in range(-SLIP, SLIP + 1):
                gap = np.roll(light, (down, aside), (0, 1))[both][::3] - was[both][::3]
                off = float(np.median(abs(gap - np.median(gap)))) + .001 * (abs(down) + abs(aside))
                if best is None or off < best[0]:
                    best = off, down, aside
        new, there = np.roll(new, best[1:], (0, 1)), np.roll(there, best[1:], (0, 1))
        both = there & (self.looks > 1) & (new.max(-1) < GLARE)
        return new / np.median((new[both] + .02) / (self.map[both] + .02), 0) if both.any() else new, there

    def _compare(self, at, sector, new, there, glare):
        """Whether anything is not as it was the last time from here. That has to stay so for a few looks, and then it is news."""
        old, looks, odd = self.before.setdefault(sector, [new.copy(), np.zeros(there.shape, np.int32), np.zeros(there.shape, np.int32)])
        known = there & (looks >= KNOWN) & ~glare & (old.max(-1) < GLARE)
        rows, columns = (slice(max(0, x.min() - STRAYS), x.max() + STRAYS + 1) for x in np.nonzero(there))
        gap = np.zeros(there.shape, np.float32)
        gap[rows, columns] = astray(lab(new[rows, columns]), lab(old[rows, columns]))
        # An edge that lies a cell beside itself differs along a line. What is new differs over a patch.
        core = cv2.erode(np.where(known, gap, 0).astype(np.float32), np.ones((3, 3), np.uint8)) > DIFFERS
        changed = known & (cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if changed.sum() > MOST_NEW * max(known.sum(), 1):  # somebody has switched on the light, or it is another room
            del self.before[sector]
            return
        odd[there] = np.where(changed, odd + 1, 0)[there]
        over = odd >= LASTS
        count, _, stats, middles = cv2.connectedComponentsWithStats(over.astype(np.uint8))
        for area, (column, row) in zip(stats[1:count, cv2.CC_STAT_AREA], middles[1:count], strict=True):
            if area >= 12 and place(row, column)[1] < HIGHEST:
                self._news(at, *place(row, column), lab(new)[round(row), round(column)])
        if count > 1:  # told once. From elsewhere it is only learned anew
            wide = cv2.dilate(over.astype(np.uint8), np.ones((4 * STRAYS + 1,) * 2, np.uint8)) > 0
            for other, (_, seen, strange) in self.before.items():
                if other != sector:
                    seen[wide] = strange[wide] = 0
        odd[over] = 0
        fresh = there & ((looks == 0) | over)
        usual = there & ~changed & ~fresh
        old[fresh] = new[fresh]
        old[usual] += .3 * (new[usual] - old[usual])
        looks += fresh | usual

    def _news(self, at, bearing, elevation, look):
        """Something has come, gone or moved there."""
        old = self._near(bearing, elevation, None)
        if old is None:
            self.serial += 1
            old = f"spot{self.serial}"
            self.found[old] = [Spot(old, round(bearing, 1), round(elevation, 1), .5, colour(look), at), look, SEEN, 0]
        row = self.found[old]
        row[0], row[1], row[2] = replace(row[0], news=at, colour=colour(look)), look, max(row[2], SEEN)

    def _salient(self, there):
        """[(bearing, elevation, how much it stands out)] on the map, the strongest first."""
        mask, seen = self.looks > 0, lab(self.map)
        out = np.zeros(mask.shape, np.float32)
        for size, around in SCALES:
            (patch,), (ground,) = within(mask, size, seen), within(mask, around, seen)
            gap = (patch - ground) * (LIGHT_SHARE, 1., 1.)
            out = np.maximum(out, np.linalg.norm(gap, axis=-1) + .15 * np.linalg.norm(patch[..., 1:], axis=-1) * (np.linalg.norm(gap[..., 1:], axis=-1) > 5))
        out *= cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) * (self.up < HIGHEST)
        rows, left = [], out * there
        while len(rows) < MOST:
            row, column = np.unravel_index(np.argmax(left), left.shape)
            if left[row, column] < LEAST:
                break
            rows.append((*place(row, column), min(1., float(left[row, column] - LEAST) / (FULL - LEAST))))
            cv2.circle(left, (int(column), int(row)), round(APART_DEG), 0., -1)
        return rows

    @staticmethod
    def _of_box(view, box):
        x, y, z = view.rays([((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)])[0]
        return math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y)))

    def _near(self, bearing, elevation, look, but=()):
        """The spot that this is again, or None. Light changes the colour of a thing, so in the same place it is the same one."""
        near = [(gap, ident) for ident, (s, was, *_) in self.found.items() if ident not in but
                if (gap := math.hypot(s.bearing - bearing, s.elevation - elevation)) < SAME_DEG and (look is None or gap < SAME_DEG / 2 or np.linalg.norm(was - look) < SAME_LAB)]
        return min(near)[1] if near else None

    def _recognise(self, at, rows, there):
        """Which of these were known, which are new, and which of those that should be in view are not."""
        again, (seen,) = set(), within(self.looks > 0, SCALES[0][0], lab(self.map))
        for bearing, elevation, pull in rows:
            r, c = (round(v) for v in cell(bearing, elevation))
            if not (0 <= r < 2 * HIGH and 0 <= c < 2 * WIDE):
                continue
            look = seen[r, c].copy()
            ident = self._near(bearing, elevation, look, again)
            if ident is None:
                self.serial += 1
                ident = f"spot{self.serial}"
                self.found[ident] = [Spot(ident, bearing, elevation, pull, colour(look), at), look, 0, 0]
            row, again = self.found[ident], again | {ident}
            s, share = row[0], 1 / (1 + min(row[2], 5))
            row[0] = replace(s, bearing=round(s.bearing + share * (bearing - s.bearing), 1), elevation=round(s.elevation + share * (elevation - s.elevation), 1),
                             pull=round(s.pull + share * (pull - s.pull), 2), colour=colour(look), seen=at)
            row[1], row[2], row[3] = look, row[2] + 1, 0
        for ident, row in list(self.found.items()):
            r, c = (round(v) for v in cell(row[0].bearing, row[0].elevation))
            if ident not in again and there[min(max(r, 0), 2 * HIGH - 1), min(max(c, 0), 2 * WIDE - 1)]:
                row[3] += 1
                if row[3] >= (FORGET if row[2] >= SEEN else 1):
                    del self.found[ident]
        while len(self.found) > 3 * MOST:
            del self.found[min(self.found, key=lambda k: (self.found[k][2] >= SEEN, self.found[k][0].seen))]
        self.spots = tuple(row[0] for row in self.found.values() if row[2] >= SEEN)

    def status(self):
        return dict(fault=self.fault, spots=len(self.spots), known=round(float((self.looks > 0).mean()), 2))

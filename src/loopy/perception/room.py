"""The room as it looks from where Loopy stands: a sharp still for each direction, when they were taken, and whether she still stands there.

Whoever only sees what is before the camera now can't say what is behind them, or whether somebody has turned them round. So the app keeps a
few pictures of the room, an idea of the owner's, and gives them to the voice at the beginning of a talk (``providers/gpt_keepsake.py``).

    room.confirm(at)          a look has recognised the room, so she stands where she stood
    room.doubt()              somebody may have moved her, or she wakes
    room.turned(by)           she was turned by so many degrees to her left, or by None: she was put somewhere else
    room.take(still)          a picture from a rest of the head that has happened anyway
    room.line(), .card()      what the voice is told, and shown
    room.record(looks), .write(..), .load()   the only thing here on the disk, with the points by which ``footing`` knows the room again
    room.forget()             and nothing is left of it, there either

Nothing here moves her. While she is awake a look recognises the room every second or so, wherever the head happens to be: in 76 recorded
minutes it never took longer than 23 seconds. And her pastimes take her to all three directions within a minute or two. A set of pictures stays
as it is until she has been moved, the room looks different, as it does by lamplight, or a day has passed. Then another is begun, and takes its
place once it is complete enough. That somebody had moved her before, she still knows for a day. People are not part of the room. A picture is
cut down to what is beside them, and where that is too little the direction stays empty.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from loopy.contracts.wall import exact, short, wall
from loopy.paths import CHECKOUT_ROOT
from loopy.perception.footing import CELL_DEG, STAYS_DEG, apart
from loopy.perception.keepsake import side, write
from loopy.perception.views import HFOV

LOG = logging.getLogger("loopy.room")
WAYS = 46., 0., -46.  # directions, the left one first. A picture shows 73 degrees, so three show nearly all that she can see. Her usual rests reach them all,
# and with her own portrait they fill one card
SHARE_DEG = 23.  # what is nearer to one of them than this is a picture of it
LEVEL, UPRIGHT_DEG = (-13., 11.), 6.  # and it neither shows the ceiling nor the desk, nor lies askew
SIZE = 960, 540
BROAD_M, BROAD_DEG = .55, 10.  # from the middle of somebody to where their arms end, and never less than this
LEAST_DEG = 30.  # a picture of less than this shows nothing
PATIENT = timedelta(minutes=3)  # all directions make a set, or two of them after so long
BETTER_DEG = 8.
FIELD_DEG, UNLIKE, LOOKS = 4., 20., 40  # a picture looks different when its fields are this far apart in Lab, in so many more looks than not. Day and
# evening are 34 apart in the median, and two looks of one session 7
DAY, KEPT = timedelta(days=1), timedelta(days=7)  # another set is taken after the first, and nothing older than the second is loaded
NONE = "[APP NOTES] There are no pictures of your room from earlier. How it looked before now, you don't know."
SAVED = timedelta(minutes=5)  # how old the time of the last look may be on the disk


def private_place():
    """Beside the notebook, for this user alone."""
    return Path.home() / ".local/share/loopy/room/room.npz"


@dataclass(eq=False)
class Still:
    way: float  # which of the directions it was taken for
    aside: float  # how far beside that the head was turned
    pitch: float
    yaw: float  # the middle of what it shows, as she stands now
    wide: float  # and how much that is, in degrees
    at: datetime
    picture: np.ndarray
    sharp: float = 0.

    def __post_init__(self):
        """Its colours in a few fields. Worked out here, in another thread, since the motors wait for whoever compares two pictures."""
        self.lab = cv2.resize(cv2.cvtColor(self.picture, cv2.COLOR_BGR2LAB), (max(2, round(self.wide / FIELD_DEG)), 9), interpolation=cv2.INTER_AREA).astype(np.float32)

    @classmethod
    def of(cls, frame, pose, people, at):
        """What a picture shows beside everybody in it, or None. ``people`` are (bearing, metres)."""
        roll, pitch, yaw = pose[:3]
        way = min(WAYS, key=lambda w: abs(w - yaw))
        if abs(way - yaw) > SHARE_DEG or not LEVEL[0] <= pitch <= LEVEL[1] or abs(roll) > UPRIGHT_DEG:
            return None
        free = [(-HFOV / 2, HFOV / 2)]  # degrees to the left of the middle
        for bearing, metres in people:
            half = max(BROAD_DEG, math.degrees(math.atan2(BROAD_M, metres)))
            low, high = apart(bearing, yaw) - half, apart(bearing, yaw) + half
            free = [part for a, b in free for part in ((a, min(b, low)), (max(a, high), b)) if part[1] > part[0]]
        low, high = max(free, key=lambda part: part[1] - part[0], default=(0., 0.))
        if high - low < LEAST_DEG:
            return None
        left, right = (round(SIZE[0] * (.5 - .5 * math.tan(math.radians(a)) / math.tan(math.radians(HFOV / 2)))) for a in (high, low))
        picture = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)[:, left:right].copy()
        sharp = float(cv2.Laplacian(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
        return cls(way, abs(way - yaw), pitch, float(yaw + (low + high) / 2), high - low, at, picture, sharp)

    def better(self, other, by=BETTER_DEG):
        """Whether it shows more, or this direction more exactly."""
        return self.wide - self.aside > other.wide - other.aside + by

    def fields(self):
        """Its colours, and the direction of each column."""
        n = self.lab.shape[1]
        return self.lab, self.yaw + self.wide / 2 - (np.arange(n) + .5) * self.wide / n

    def differs(self, other):
        """How different the room looks where both show it, or None where they don't."""
        if abs(self.pitch - other.pitch) > FIELD_DEG:
            return None
        (a, here), (b, there) = self.fields(), other.fields()
        gap = abs(apart(here[:, None], there[None]))
        near, both = gap.argmin(1), gap.min(1) < FIELD_DEG
        return float(np.median(np.linalg.norm(a[:, both] - b[:, near[both]], axis=2))) if both.sum() > 4 else None


class Room:
    """One for the whole of Play. Used on the host's loop only, but for ``write``."""

    def __init__(self, path=None, keeps=True):
        self.path, self.lock = path, threading.Lock()  # without a path it is in memory only
        self.keeps = keeps  # or it is only there to forget what is on the disk from before
        self.revision, self.era = 0, 0  # grow when a card made before is not to be shown any more, and when the room was to be forgotten
        self.unwanted = not keeps  # or it was to be forgotten, so nothing of it is kept until she wakes again
        self._empty()

    def _empty(self):
        self.stills, self.coming = {}, {}  # by direction: what is shown, and what will take its place
        self.collecting, self.begun, self.unlike = True, None, 0  # whether such a set is wanted, since when it is there, and looks that differ from what is shown
        self.by, self.checked, self.sure = 0., None, False  # how far she was turned since, or None. When she stood there for certain, and whether that is so now
        self.noticed, self.before = None, None  # when it was found that she was moved since. What somebody did with her before these pictures, and when that was found
        self.changed, self.saved = False, None

    @property
    def taken(self):
        """When the newest of the pictures was."""
        return max((s.at for s in self.stills.values()), default=None)

    # Where she stands.

    def wake(self):
        """Returns whether it was to be forgotten until now."""
        forgotten, self.unwanted, self.sure = self.keeps and self.unwanted, not self.keeps, False
        return forgotten

    def doubt(self):
        self.sure = False

    def confirm(self, at):
        self.checked, self.sure = None if self.unwanted else at, True
        self._complete(at)

    def turned(self, by):
        """What was before her is farther to her right by as much as she was turned to her left. The pictures stay until there are others."""
        self.by = None if by is None or self.by is None else float(apart(self.by + by, 0.))
        for still in self.stills.values() if by else ():
            still.yaw = float(apart(still.yaw - by, 0.))
        self.noticed, self.changed, self.revision = wall(), True, self.revision + 1
        self._begin()

    @property
    def moved(self):
        """What somebody has done with her since the pictures, or nothing."""
        if self.by is None:
            return "put you somewhere else"
        if abs(self.by) > STAYS_DEG:
            return f"turned you about {5 * round(abs(self.by) / 5)} degrees to your {'left' if self.by > 0 else 'right'}"
        return "turned you away and back again" if self.noticed else ""

    # The pictures.

    def _begin(self):
        self.coming, self.collecting, self.unlike = {}, True, 0

    def take(self, still):
        """A picture in which the room has just been recognised."""
        if self.unwanted:
            return
        old = (self.coming if self.collecting else self.stills).get(still.way)
        if not self.collecting:
            if old is not None and (gap := old.differs(still)) is not None:
                self.unlike = max(0, self.unlike + (1 if gap > UNLIKE else -1))
            if self.unlike < LOOKS and still.at - self.taken < DAY:
                if old is None or still.better(old, 2 * BETTER_DEG):  # whoever sat there has gone
                    self.stills[still.way], self.changed = still, True
                    self.revision += old is None
                return
            self._begin()
            old = None
        if not self.coming:
            self.begun = still.at
        if old is None or still.better(old) or not old.better(still) and still.sharp > 1.3 * old.sharp:
            self.coming[still.way] = still
        self._complete(still.at)

    def _complete(self, at):
        if len(self.coming) == len(WAYS) or len(self.coming) > 1 and at - self.begun > PATIENT:
            if self.moved:
                self.before, self.noticed = (self.moved, self.noticed), None
            self.stills, self.coming, self.collecting, self.by = self.coming, {}, False, 0.
            self.changed, self.revision = True, self.revision + 1
            LOG.info("There are pictures of the room in %d directions", len(self.stills))

    def without_pictures(self):
        """Somebody wants to be forgotten who may be in one of them."""
        self.stills, self.changed, self.revision = {}, True, self.revision + 1
        self._begin()

    # What the voice gets.

    def line(self, things=()):
        """What there is to say about the pictures and where she stands. ``things`` have names and places."""
        if not self.stills:  # or she would take what she sees now for what was there this morning
            return NONE
        checked = f"last checked at {short(self.checked)}" if self.checked else "never checked"
        if not self.sure:
            stands = f"Whether you still stand as you did hasn't been checked yet, {checked}."
        elif self.moved:  # the card that she has seen may be from before it was noticed, so its directions are put right here
            what = "they show another place" if self.by is None else f"what was ahead of you then is {bearing(-self.by).lower()} now"
            stands = f"Since then somebody has {self.moved}, as you noticed at {short(self.noticed)}, so {what} ({checked})."
        else:
            stands = f"Nobody has moved you since, {checked}."
        if self.before and not self.moved and wall() - self.before[1] < DAY:
            stands += f" But before that somebody had {self.before[0]}, as you noticed at {short(self.before[1])}."
        named = "; ".join(f"{t.name}, {side(t.yaw)}" for t in things if t.placed)
        return f"[APP NOTES] The pictures of your room were taken at {exact(self.taken)}. {stands}" + f" In it: {named}." * bool(named)

    def card(self, _now=0.):
        """The pictures from the left to the right and she herself, as one for the camera's place, in JPEG. Without any, she alone."""
        you = cv2.imread(str(CHECKOUT_ROOT / "assets/portrait.jpg"))
        sheet = np.full((720, 1280, 3), (225, 240, 245), np.uint8)
        cv2.rectangle(sheet, (8, 8), (1271, 711), (60, 60, 60), 6)
        rows = [(s.picture[round(.06 * SIZE[1]):round(.93 * SIZE[1])], bearing(s.yaw)) for s in sorted(self.stills.values(), key=lambda s: -s.yaw)]
        title, wide, high = "THIS IS YOU, FROM THE FRONT", 1200, 610
        if rows:
            title, wide, high = f"YOUR ROOM AT {self.taken:%-I:%M %p, %A, %-d %B}".upper(), 600, 292
        write(sheet, "APP NOTES, NOT THE CAMERA. " + title, 40, 44, .95, 2, 1200)
        for i, (picture, words) in enumerate([*rows, (you, "YOU, FROM THE FRONT" * bool(rows))]):
            x, y = 30 + 620 * (i % 2), 58 + 326 * (i // 2)
            share = min(wide / picture.shape[1], high / picture.shape[0])
            small = cv2.resize(picture, None, fx=share, fy=share, interpolation=cv2.INTER_AREA)
            left = x + (wide - small.shape[1]) // 2
            sheet[y:y + small.shape[0], left:left + small.shape[1]] = small
            write(sheet, words, left + 4, y + 317, .7, 2)
        ok, data = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return data.tobytes() if ok else None

    # On the disk.

    def record(self, looks):
        """What there is to write by now, with the looks of ``footing.Landmarks``, or None. Whatever is changed later is not changed in it."""
        if self.path is None or self.unwanted or self.checked is None:
            return None
        self.changed, self.saved = False, self.checked
        about = dict(by=self.by, checked=self.checked.isoformat(), noticed=self.noticed and self.noticed.isoformat(), before=self.before and (self.before[0], self.before[1].isoformat()),
                     stills=[dict(way=s.way, aside=s.aside, pitch=s.pitch, yaw=s.yaw, wide=s.wide, at=s.at.isoformat(), sharp=s.sharp) for s in self.stills.values()])
        return self.era, about, [s.picture for s in self.stills.values()], [(yaw, *seen) for yaw, seen, group in looks.values() if group == 0]

    def due(self):
        """Whether the disk is behind."""
        return self.path is not None and not self.unwanted and self.checked is not None and (self.changed or self.saved is None or self.checked - self.saved > SAVED)

    def write(self, record):
        """One file, replaced and never collected, that nobody else may read."""
        era, about, pictures, looks = record
        parts = dict(about=np.array(json.dumps(about)), yaws=np.array([yaw for yaw, _, _ in looks]), many=np.array([len(spots) for _, spots, _ in looks], int))
        if looks:
            parts |= dict(spots=np.concatenate([spots for _, spots, _ in looks]).astype(np.float32), points=np.concatenate([seen for *_, seen in looks]).astype(np.uint8))
        parts |= {f"picture{i}": cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 90])[1] for i, p in enumerate(pictures)}
        new = self.path.with_suffix(".new")
        with self.lock:
            if era != self.era:
                return
            new.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            new.parent.chmod(0o700)
            new.unlink(missing_ok=True)
            with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                np.savez(file, **parts)
            os.replace(new, self.path)

    def load(self):
        """What was there when Play ended last. Returns the looks for ``footing.Landmarks``, by which she finds out whether she still stands there."""
        if self.path is None:
            return {}
        try:
            with np.load(self.path, allow_pickle=False) as file:
                about, ends = json.loads(str(file["about"])), np.cumsum([0, *file["many"]])
                stills = [Still(picture=cv2.imdecode(file[f"picture{i}"], cv2.IMREAD_COLOR), **dict(row, at=datetime.fromisoformat(row["at"]))) for i, row in enumerate(about["stills"])]
                looks = [(float(yaw), (file["spots"][a:b].astype(float), file["points"][a:b].astype(np.float32)), 0) for yaw, a, b in zip(file["yaws"], ends[:-1], ends[1:], strict=True)]
                checked = datetime.fromisoformat(about["checked"])
        except FileNotFoundError:
            return {}
        except Exception as wrong:  # noqa: BLE001 - whatever is wrong with it, she begins anew
            LOG.warning("The pictures of the room cannot be read (%s), so there will be others", type(wrong).__name__)
            return {}
        if not -timedelta(hours=1) < wall() - checked < KEPT:
            self.forget()
            self.unwanted = False
            return {}
        self.stills, self.by, self.checked, self.saved = {s.way: s for s in stills}, about["by"], checked, checked
        self.noticed, self.before = about["noticed"] and datetime.fromisoformat(about["noticed"]), about["before"] and (about["before"][0], datetime.fromisoformat(about["before"][1]))
        self.collecting = not stills or self.by != 0
        return {round(look[0] / CELL_DEG): look for look in looks}

    def forget(self):
        """Nothing is left of it, and nothing new is kept until she wakes again. Returns whether it is gone from the disk as well."""
        self._empty()
        self.era, self.revision, self.unwanted = self.era + 1, self.revision + 1, True
        if self.path is None:
            return True
        try:
            with self.lock:
                for file in (self.path, self.path.with_suffix(".new")):
                    file.unlink(missing_ok=True)
        except OSError as wrong:
            LOG.error("The pictures of the room could not be deleted (%s): %s", type(wrong).__name__, self.path)
            return False
        return True


def bearing(yaw):
    """A direction for whoever reads a picture."""
    turn = 5 * round(abs(yaw) / 5)
    return "AHEAD OF YOU" if turn < 10 else f"{turn} DEGREES TO YOUR {'LEFT' if yaw > 0 else 'RIGHT'}" + ", BEHIND YOU" * (turn > 110)

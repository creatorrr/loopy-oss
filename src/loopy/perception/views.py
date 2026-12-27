"""Sharp pictures, and where each was taken. Both are kept in memory only, for as long as Loopy is awake.

``Stills`` takes a picture once the head really stands still, dates it by its exposure and publishes it for everybody. ``Views``
remembers what the voice model and Robotics ER have been shown: one picture for each direction, with the words that were used
meanwhile, so that a thing can be looked for where it was. ``Sight`` is how one thing looked, to tell later whether it is still there.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from loopy.contracts.observations import PoseObservation
from loopy.perception.fusion import MEASURED_FOCAL_720P

HFOV, VFOV = (2 * math.degrees(math.atan(half / f)) for half, f in zip((640, 360), MEASURED_FOCAL_720P, strict=True))
STILL_PX = 1.5   # of 1280: a picture has moved less than this since the one before it
STILL_DPS = 4.   # and the head was turning no faster
IN_A_ROW = 2     # this many times
PATIENCE_S = 1.6  # after that the sharpest picture so far will do, if the head stood still for it
GAP_S = .3       # pictures that come farther apart than this: the link stood still, and what it brings first is often an old one
LOST_S = 4.      # and nobody waits for a picture longer than this
SHOWN_S = 5.     # the voice model never waits longer than this for the camera to come back
SMALL = 160      # pixels across, to compare pictures

KEPT = 40        # pictures
CELL_DEG = 12.   # one direction
NAMED_S = 12.    # words belong to what was shown this long before them
FILLER = frozenset("""a an the and or but of on in at to by from with near under behind beside over into it its is are was be this that these those there here
i you we they he she my your our his her me us them what which who where when how why can could would will should do does did have has had not no yes
look looking see find point again now please just like one thing something anything um uh okay ok hey loopy left right up down back over about
same object previous""".split())
OTHER = frozenset("other another second different".split())  # "no, the other mug" is not the one that it has just looked at
HUES = dict(black="black", grey="grey", gray="grey", silver="grey white", white="white", beige="white brown yellow", brown="brown", red="red", pink="red purple",
            purple="purple", orange="orange", yellow="yellow", gold="yellow", green="green", olive="green brown", teal="green blue", turquoise="green blue",
            blue="blue", navy="blue")  # which basic colours somebody may mean by a word


def words_of(text):
    """The words that may name a thing, each as a singular."""
    found = re.findall(r"[^\W_]+", str(text).casefold())
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in found if len(w) > 1} - FILLER


def thing(label):
    """(the noun, all its words) of a noun phrase such as "little green drum tucked under the stage"."""
    phrase = re.split(r"\b(?:on|by|near|in|under|behind|beside|at|next|with|from|inside|over|above|below|that|which|tucked|sitting|standing|lying|hanging|leaning)\b",
                      str(label).casefold(), maxsplit=1)[0]
    nouns = [w for w in re.findall(r"[^\W_]+", phrase) if words_of(w)]
    return (next(iter(words_of(nouns[-1]))) if nouns else ""), words_of(phrase)


def unlike(some, others):
    """Whether these are the words for things of two colours. The red mug is not the blue one, however near they stand."""
    a, b = ({hue for w in words for hue in HUES.get(w, "").split()} for words in (some, others))
    return bool(a and b and not a & b)


def whereabouts(yaw, pitch=0.):
    """A direction in the words that System 2 hears and reads: "40 degrees left, looking down"."""
    side = 5 * round(abs(yaw) / 5)
    words = "straight ahead" if side < 5 else f"{side} degrees {'left' if yaw > 0 else 'right'}"
    return words + (", looking up" if pitch <= -11 else ", looking down" if pitch >= 6 else "")


def covered(views):
    """[(left, right)] of what these pictures show from side to side, in degrees with the left positive."""
    spans = []
    for left, right in sorted(((v.yaw + HFOV / 2, v.yaw - HFOV / 2) for v in views), reverse=True):
        if spans and left >= spans[-1][1]:
            spans[-1][1] = min(spans[-1][1], right)
        else:
            spans.append([left, right])
    return [tuple(s) for s in spans]


def caption(jpeg, words):
    """The same picture, a little smaller, above a strip that says where it was taken. It covers nothing."""
    import cv2

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    band = round(height * .085)
    small = cv2.resize(image, (round(width * (height - band) / height), height - band), interpolation=cv2.INTER_AREA)
    image = np.zeros_like(image)
    image[:-band, (width - small.shape[1]) // 2:][:, :small.shape[1]] = small
    cv2.putText(image, "CAMERA TURNED " + words.upper() if words[0].isdigit() else "CAMERA " + words.upper(), (round(.02 * width), height - round(.28 * band)),
                cv2.FONT_HERSHEY_SIMPLEX, .024 * band, (255, 255, 255), max(1, round(.05 * band)), cv2.LINE_AA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def cut(jpeg, part, width=960):
    """The part (left, top, width, height, from 0 to 1) of a picture as one that is this wide."""
    import cv2

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jpeg
    rows, columns = image.shape[:2]
    left, top, wide, high = part
    image = image[round(top * rows):round((top + high) * rows), round(left * columns):round((left + wide) * columns)]
    size = width, round(width * image.shape[0] / image.shape[1])
    if wide < 1 and size[1] > width:
        size = round(width * image.shape[1] / image.shape[0]), width
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if size[0] < image.shape[1] else cv2.INTER_CUBIC)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


@dataclass(eq=False, slots=True)
class View:
    """One picture and where the head was when it was taken."""

    sequence: int
    taken_at: float  # the exposure
    received_at: float  # which is how the other consumers of the camera know it
    pose: tuple  # nine values, degrees and metres
    jpeg: bytes = field(repr=False)
    size: tuple = (1280, 720)
    shown_at: float = -math.inf  # when the voice model or Robotics ER had it last
    names: set = field(default_factory=set)
    without: set = field(default_factory=set)  # what Robotics ER did not find in it

    @property
    def yaw(self):
        return self.pose[2]

    @property
    def pitch(self):
        return self.pose[1]

    @property
    def words(self):
        return whereabouts(self.yaw, self.pitch)

    def shows(self, yaw, pitch, margin=4.):
        return abs(yaw - self.yaw) <= HFOV / 2 - margin and abs(pitch - self.pitch) <= VFOV / 2 - margin / 2


class Views:
    """What Loopy has been shown since it woke. ``clock`` is the writer's."""

    def __init__(self, clock):
        self.clock = clock
        self.forget()

    def forget(self):
        self.kept, self.said = {}, {}

    def show(self, view):
        """The voice model or Robotics ER has this picture. It takes the place of an older one of the same direction."""
        cell = round(view.yaw / CELL_DEG), round(view.pitch / CELL_DEG)
        before = self.kept.pop(cell, None)
        if before is not None:
            view.names |= before.names
        view.shown_at = self.clock()
        self.kept[cell] = view
        while len(self.kept) > KEPT:
            del self.kept[next(iter(self.kept))]

    def hear(self, who, text):
        """Somebody's line so far. Its new words belong to every picture shown shortly before them."""
        before, self.said[who] = self.said.get(who, ""), text
        new = words_of(text[len(before):] if text.startswith(before) else text)
        for view in self.kept.values() if new else ():
            if self.clock() - view.shown_at <= NAMED_S:
                view.names |= new

    def spoken_of(self, label):
        """The pictures during which this name was used, latest first."""
        noun, _ = thing(label)
        return sorted((v for v in self.kept.values() if noun and noun in v.names), key=lambda v: -v.shown_at)


SIGHT = 640, 360  # pixels, for the picture that a thing is compared in
AROUND, RIM, LEAST = 26, 2, 12  # of them: what is around a thing and belongs to how it looks, a little of that to have its outline, and how small it may be
ALIKE, UNLIKE, SAME_PLACE = .64, .58, .75  # correlations: the thing itself, something else, and what is around it. In 331 drawn rooms, seen again from up to
# 30 degrees aside, .93 were told to be there and .01 to be gone. Of those that had been taken away .67 were gone and .09 still there, and with
# somebody standing before them none was gone.


def small(frame):
    import cv2

    return cv2.resize(frame, SIGHT, interpolation=cv2.INTER_AREA)


class Sight:
    """How a thing and the little that is around it looked, small, to tell without asking anybody whether it is still there.

    ``box`` is its left, top, right and bottom as shares of the picture. What lies around it says that this is the place even when the
    thing is not there any more. When that looks different too, somebody stands before it or the light has changed, and nobody can tell.
    """

    def __init__(self, picture, box, pose=None):
        (wide, high), (x0, y0, x1, y1) = SIGHT, box
        self.pose, self.box = pose, box
        inner = [max(0, round(x0 * wide) - RIM), max(0, round(y0 * high) - RIM), min(wide, round(x1 * wide) + RIM), min(high, round(y1 * high) + RIM)]
        outer = [max(0, inner[0] - AROUND), max(0, inner[1] - AROUND), min(wide, inner[2] + AROUND), min(high, inner[3] + AROUND)]
        self.whole = picture[outer[1]:outer[3], outer[0]:outer[2]].copy()
        self.inner = tuple(a - b for a, b in zip(inner, (*outer[:2], *outer[:2]), strict=True))
        self.middle = (x0 + x1) / 2 * wide - outer[0], (y0 + y1) / 2 * high - outer[1]  # of the thing, in ``whole``
        self.fit = min(self.inner[2] - self.inner[0], self.inner[3] - self.inner[1]) >= LEAST and self._part(self.whole).std() > 6

    def _part(self, image):
        x0, y0, x1, y1 = self.inner
        return image[y0:y1, x0:x1]

    def at(self, picture, x, y, pose):
        """The same thing as it looks here in another picture."""
        half = (self.box[2] - self.box[0]) / 2, (self.box[3] - self.box[1]) / 2
        return Sight(picture, (max(0., x - half[0]), max(0., y - half[1]), min(1., x + half[0]), min(1., y + half[1])), pose)

    def find(self, picture, x, y, slack=.05):
        """(is it there, x, y, how alike) in another picture, near this place in it. True, False, or None when that cannot be told."""
        import cv2

        rows, columns = self.whole.shape[:2]
        left, top = x * SIGHT[0] - self.middle[0], y * SIGHT[1] - self.middle[1]
        by = round(slack * SIGHT[0])
        x0, y0 = max(0, round(left) - by), max(0, round(top) - by)
        window = picture[y0:max(0, min(SIGHT[1], round(top) + rows + by)), x0:max(0, min(SIGHT[0], round(left) + columns + by))]
        if not self.fit or window.shape[0] < rows or window.shape[1] < columns:
            return None, x, y, 0.
        around = np.full(self.whole.shape[:2], 255, np.uint8)
        self._part(around)[:] = 0
        fits = np.nan_to_num(cv2.matchTemplate(window, self.whole, cv2.TM_CCOEFF_NORMED, mask=around), nan=-1., posinf=-1., neginf=-1.)
        # A close thing shifts against what is behind it, so it is looked for by itself.
        _, same, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(window, self._part(self.whole), cv2.TM_CCOEFF_NORMED))
        if same >= ALIKE:
            return True, (x0 + dx - self.inner[0] + self.middle[0]) / SIGHT[0], (y0 + dy - self.inner[1] + self.middle[1]) / SIGHT[1], same
        return (False if fits.max() >= SAME_PLACE and same < UNLIKE else None), x, y, same


class Stills:
    """A camera consumer that takes one sharp picture whenever somebody wants one.

    ``exposure(received_at)`` says when a picture was taken and where the head was then, or None in place of the pose. The picture is
    published on ``hub`` like any other, and the voice model sees it, with its caption, until the next or ``release``.

    A picture arrives half a second after it was taken. Whoever is in a hurry says with ``leave`` until when the head stood still, and
    turns on: the picture of that moment is still to come, and several may be on their way.

    Now and then the radio link stands still for a second or two. Then it brings the last picture once more, up to five times, or one
    from the way. Nothing in them moves, so they look like a view that the head rests at, but they show another. No two pictures of
    a real camera are the same.
    """

    def __init__(self, hub, exposure, clock, *, encode=None):
        self.hub, self.exposure, self.clock, self.encode = hub, exposure, clock, encode or _encode
        self.last, self.jobs = None, []
        self.came = self.stood = -math.inf  # when the latest picture came, and the latest after a gap
        self.took = deque(maxlen=64)  # seconds from the wish to the picture

    def want(self, since, done, *, too=False):
        """Call ``done`` with the first sharp View taken after ``since``, or with None when there is none. The last wish counts, unless
        this one is wanted ``too``. Then it is in a hurry, and one still picture will do."""
        job = dict(since=since, until=math.inf, waits=since, done=done, still=0, rows=1 if too else IN_A_ROW, best=None, over=False)
        if not (too and self.jobs):
            self.jobs, self.last = [], None
        self.jobs.append(job)
        asyncio.get_running_loop().call_later(LOST_S, self._give_up, job)
        return job

    def leave(self, job, at):
        """The head stood still until then. What was taken later shows something else."""
        job["until"] = at

    def release(self, after=0.):
        """Nobody wants a picture any more. So many seconds from now the voice model sees the camera again."""
        self.jobs, self.hub.shown_until = [], self.clock() + after

    def _give_up(self, job):
        if any(j is job for j in self.jobs) and not job["over"]:
            self._finish(job)

    def _finish(self, job):
        job["over"] = True
        if job["best"] is None:
            self._drop(job)
            job["done"](None)
        else:
            asyncio.get_running_loop().create_task(self._publish(job, *job["best"][1:]))

    def _drop(self, job):
        self.jobs = [j for j in self.jobs if j is not job]

    def offer_frame(self, frame, *, received_at, sequence):
        jobs, gap, self.came = [j for j in self.jobs if not j["over"]], received_at - self.came > GAP_S, received_at
        if gap:
            self.stood = received_at
        if not jobs:
            return
        import cv2

        at, pose = self.exposure(received_at)
        small = cv2.resize(frame, (SMALL, round(SMALL * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA)
        small = (small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)).astype(np.float32)
        before, self.last = self.last, (at, pose, small)
        again = at < received_at and before is not None and np.array_equal(before[2], small)  # a simulator, which has no link, may well show the same
        pace = moved = math.inf
        if pose is not None and before is not None and before[1] is not None and at > before[0]:
            pace = max(abs(a - b) for a, b in zip(pose[:3], before[1][:3], strict=True)) / (at - before[0])
            (dx, dy), _ = cv2.phaseCorrelate(before[2], small)
            moved = math.hypot(dx, dy) * 1280 / SMALL
        for job in jobs:
            if at > job["until"] and not gap and not again:
                self._finish(job)
                continue
            if pose is None or at < job["since"] or gap or again:
                job["still"], job["waits"] = 0, max(at, job["since"])
            elif pace < math.inf:
                job["still"] = job["still"] + 1 if pace <= STILL_DPS and moved <= STILL_PX else 0
                if pace <= STILL_DPS:
                    sharp = float(cv2.Laplacian(small, cv2.CV_32F).var()) + 1e6 * (job["still"] >= job["rows"])
                    if job["best"] is None or sharp >= job["best"][0]:
                        job["best"] = sharp, frame, received_at, at, pose, sequence
            if job["still"] >= job["rows"] or at - job["waits"] >= PATIENCE_S:
                self._finish(job)

    async def _publish(self, job, frame, received_at, at, pose, sequence):
        size = frame.shape[1], frame.shape[0]
        words = whereabouts(pose[2], pose[1])
        jpeg, captioned = await asyncio.to_thread(self.encode, frame, words)
        if not any(j is job for j in self.jobs):
            return
        self._drop(job)
        video = self.hub.publish_video(jpeg, captured_at=received_at, pose=PoseObservation(pose, at), source_sequence=sequence, source_size=size)
        self.hub.shown, self.hub.shown_until = replace(video, jpeg=captioned, context=words), self.clock() + SHOWN_S
        self.took.append(self.clock() - job["since"])
        job["done"](View(video.sequence, at, received_at, tuple(pose), jpeg, size))


def _encode(frame, words):
    import cv2

    jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    return jpeg, caption(jpeg, words)

"""What the voice model should not have to remember by itself: who is here, and the things the talk was about.

The voice model makes room in its own memory from time to time, and no picture survives that
(research/gpt-live-1.2-rfc.md). So while Loopy is awake the app keeps who everybody is that it meets, in words, and one
good picture of each thing that mattered, with what was said of them, and ``providers/gpt_keepsake.py`` gives them back.
It has no picture of anybody: none with a name to it may go to OpenAI, which does the voice.

    keepsake.look(now, frame, faces)       one picture and the faces in it, about twice a second
    keepsake.name(now, "Ada", x)           somebody said who that is
    keepsake.keep(now, "pen cup", x, y)    a thing was chosen, shown or asked about
    keepsake.found(now, "pen cup", yaw, pitch)   and there it is, for certain
    keepsake.forget(now, "Ada")            and nothing is left of it
    keepsake.at(now, yaw, pitch)           who is there, with their name, for whoever chooses a person
    keepsake.named(now)                    or everybody here who has a name, and where their faces are
    keepsake.place("cup")                  the thing that is meant, if anybody knows where it is
    keepsake.marks(now, pose, calibration) names of people and things, and where they are in or beside a picture taken from this pose

It recognises nobody. A name is here because somebody said it, or because the enrolled gallery knows the face (``perception/faces.py``),
which counts more than whatever somebody else says about that face: people joke, and Loopy has eyes. What the others say is kept as a
claim that the voice hears of. Whoever it is can take the name away, since a stranger may have been taken for them, but not while face and
voice both say that it is them, or the face alone does beyond doubt (``stands``): then that is a joke, too. Said in earnest it is still
theirs, and Loopy does not say it any more. A name stays with whoever was in view without a break, or came back within ``AWAY_S`` to the same place
in the same clothes. Whoever comes back later is somebody new, dressed like somebody known, unless the gallery knows better. All of it is in memory only, and gone two minutes after
Loopy fell asleep or as soon as Play ends.

A thing has a direction in the room, a small picture and how sure all that is. This is the only list of them. What moves or is
held has a name and no direction. What is not where it was keeps its name as well, and where it was. What somebody has only ``told``
of has a name, no direction and no picture, until Loopy sees it herself. When Loopy itself may have been
moved, the directions known until then are in ``doubt``, and count again once somebody knows by how much it was turned.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field

import cv2
import numpy as np

from loopy.perception.fusion import ABOUT_M
from loopy.perception.hud_tracks import overlap
from loopy.perception.views import Sight, thing, unlike, words_of

LOG = logging.getLogger("loopy.keepsake")
LOOK_S = .5
HERE_S = 3.  # seen this lately is here. Detectors miss a face for a second or two
BREAK_S = 1.5  # out of view for longer than this is a break
AWAY_S = 40.  # as long as judgment.with_whom.Names waits for somebody
BACK_S = 8.  # and whoever was gone this long is told of when they return
ASLEEP_S = 120.  # after this long asleep all of it is gone. A lost connection is back sooner
MET, AGAIN = 4, 2  # sightings make a person, and somebody known again. One may be a mistake
PASSING_S = 6.  # so long somebody seen less often may come back into view
THERE_DEG = 8.  # and a thing is taken for another one this near to it
SAME_DEG = 12.  # one of the same name this near is the same one, a little beside where it was thought to be
STILL_DEG, STILL_S = 4., 2.  # what has not gone farther than this for so long stands somewhere
MISSED = 3  # looks at its place without it, and it is gone from there
ROUGH, CERTAIN = .4, .95  # how sure a place is that the voice has given, and one that Robotics ER has pointed at
THING_S, PERSON_S = 900., 8.  # after this long unseen a place is half as sure
FAR_M = 100.  # people have the direction in which they were seen last, whatever the head did since
SURELY, ANOTHER_DEG = .8, 6.  # as alike as that, and with the head turned otherwise by so much, its picture is taken anew. What is behind it has shifted
SIGHT_DEG = 32.  # a thing is only compared when the head is turned within so much of where it was when its picture was taken
NEAR_DEG, PLACE_DEG = 14., 20.  # nobody gets farther between two looks, and the same chair is within this
ALIKE, UNLIKE = 20., 40.  # two views of the same clothes differ less than the first, in Lab, and never more than the second
MOST, THINGS = 6, 12  # people, and things. The newest six of these are told of
DENIED_S = 60.  # "that's not me" is about a name that somebody had so lately
BLURRED_S = 10.  # a face that the gallery has not known for less than this is most often only a head that moves
EARNEST, EARNEST_S = 3, 180.  # so often within that time is no joke any more
SNAP = 400, 300  # width and height of a kept picture
CLOSER = 1., .75, .55, .4  # and by how much less it shows where somebody's head would be in it. Nearer to a head than that a thing has no picture
HEAD_DEG = 15., 13.  # so far beside and above or below a thing somebody's head is in a picture that a search has cut out
PEOPLE = frozenset("person people man men woman women boy girl guy lady kid child baby face head somebody someone friend".split())
TOWN = re.compile(r"(?:(?:the|this|my|your|our) )?(?:town|city)|where (?:we|you) (?:are|live)")
ROOM = re.compile(r"(?:(?:the|this|my|your|our) )?(?:room|(?:room )?pictures?(?: of (?:the|this|my|your|our) room)?)")
COLOURS = {  # what a camera makes of them indoors, as red, green and blue
    "black": (28, 28, 30), "dark grey": (75, 75, 78), "grey": (128, 128, 128), "light grey": (180, 180, 180), "white": (232, 232, 230),
    "red": (180, 40, 45), "dark red": (100, 30, 38), "orange": (225, 125, 45), "brown": (105, 75, 50), "beige": (205, 180, 145),
    "yellow": (220, 200, 65), "green": (65, 145, 75), "dark green": (38, 70, 58), "olive": (105, 105, 60), "blue-green": (45, 125, 125),
    "dark blue-green": (42, 80, 88),
    "light blue": (150, 185, 220), "blue": (50, 90, 175), "dark blue": (32, 42, 80), "purple": (105, 65, 140), "pink": (225, 150, 165)}


def lab(rgb):
    """Colours whose distances are about as large as they look."""
    return cv2.cvtColor(np.float32(rgb).reshape(1, -1, 3) / 255, cv2.COLOR_RGB2LAB)[0]


SHADES = dict(zip(COLOURS, lab(list(COLOURS.values())), strict=True))


def plain(text, most):
    """A name as somebody would write it, without anything that could look like more than a name."""
    return " ".join(re.sub(r"[^\w\s'.,&-]|_", " ", str(text)).split())[:most].strip()


def within(frame, x0, y0, x1, y1, size):
    """Left, top, width and height of this part at the shape of ``size``, moved inside the picture where it sticks out."""
    height, width = frame.shape[:2]
    w = min(x1 - x0, width, height * size[0] / size[1])
    h = w * size[1] / size[0]
    return min(max((x0 + x1 - w) / 2, 0), width - w), min(max((y0 + y1 - h) / 2, 0), height - h), w, h


def cut(frame, x0, y0, x1, y1, size):
    x, y, w, h = within(frame, x0, y0, x1, y1, size)
    part = frame[int(y):max(int(y) + 1, int(y + h)), int(x):max(int(x) + 1, int(x + w))]
    return cv2.resize(part, size, interpolation=cv2.INTER_AREA if part.shape[1] > size[0] else cv2.INTER_LINEAR)


def box_of(frame, face):
    height, width = frame.shape[:2]
    return face.x * width, face.y * height, face.width * width, face.height * height


def clothes(frame, face):
    """The colour below the chin in Lab, or None when the picture ends there."""
    x, y, w, h = box_of(frame, face)
    top, bottom = y + 1.6 * h, y + 2.6 * h
    part = frame[max(0, int(top)):max(0, int(bottom)):4, max(0, int(x)):max(0, int(x + w)):4]
    if top + .5 * h > frame.shape[0] or part.shape[1] < 4 or part.shape[0] < 4:
        return None
    return lab(np.median(part.reshape(-1, 3), 0)[::-1])[0]


def differ(a, b):
    return math.inf if a is None or b is None else float(np.linalg.norm(a - b))


@dataclass(eq=False)
class Person:
    born: float
    seen: float
    yaw: float
    pitch: float
    box: tuple = (0., 0., 1., 1.)  # of the face in the newest picture that shows it: left, top, right and bottom as shares
    number: int = 0  # theirs for as long as they are kept, from their fourth sighting on
    sightings: int = 1
    name: str = ""
    by: str = ""  # who the name is from: said, or the gallery
    own: bool = False  # it was said, and by themselves
    faced: bool = False  # it was said, and the gallery has agreed
    known_at: float = 0.  # when that was, or when they last came back
    given_at: float = 0.  # when it was given, however often they came back since
    lately: list = field(default_factory=list)  # the last colours below the chin
    start: tuple = ()  # where they were first seen
    face: str = ""  # whom the gallery takes them for, if they have said that they are somebody else
    unkept: bool = False  # asked to be forgotten: only where they are and the colour that tells them from the next one

    @property
    def wears(self):
        return np.median(self.lately, 0) if self.lately else None

    @property
    def x(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def y(self):
        return (self.box[1] + self.box[3]) / 2

    @property
    def met(self):
        return self.sightings >= MET and not self.unkept


@dataclass(eq=False)
class Thing:
    name: str
    at: float  # when it mattered last
    picture: np.ndarray | None = None
    yaw: float | None = None  # its direction once the head looks at it (``Calibration.settle``), or None: nobody knows, or it moves
    pitch: float | None = None
    seen: float = -math.inf  # when it was last seen there
    sure: float = 0.  # that it was there then
    was: tuple | None = None  # its direction before it was gone from there
    names: frozenset = frozenset()  # other words for it
    sight: Sight | None = None  # how it looks there
    missed: int = 0  # looks at its place without it
    doubt: bool = False  # Loopy may have been moved since
    trail: list = field(default_factory=list)  # (when, yaw, pitch) while something follows it
    told: object = None  # whoever says that it is there, a Person or True, as long as Loopy has not seen it

    @property
    def placed(self):
        return self.yaw is not None and not self.doubt

    @property
    def words(self):
        return words_of(self.name) | self.names

    def called(self, words):
        """How many of these words it goes by."""
        return len(words & self.words)

    def put(self, now, yaw, pitch, sure):
        self.yaw, self.pitch, self.seen, self.sure, self.was, self.missed, self.doubt, self.told = float(yaw), float(pitch), now, sure, None, 0, False, None

    def lose(self, was=True):
        """It is not there any more. Its name stays."""
        if self.yaw is not None:
            self.was = (self.yaw, self.pitch) if was else None
        self.yaw = self.pitch = self.sight = None
        self.sure, self.missed, self.doubt = 0., 0, False


@dataclass(frozen=True, slots=True)
class Mark:
    """A name for the picture, and where it belongs. Angles are from the direction of view, in degrees, ``aside`` positive to Loopy's left."""

    name: str
    kind: str  # person or thing
    aside: float
    up: float
    x: float | None  # its place in the picture, as shares of the width and the height, or None when it is out of view
    y: float | None
    age: float  # seconds since it was last seen there
    sure: float  # 0 to 1, less the longer ago that is
    moves: bool = False  # a person, or a thing that only the voice has placed so far. What is known to move about has no mark
    box: tuple | None = None  # left, top, right and bottom of a face or a thing that is in view

    @property
    def inside(self):
        return self.x is not None


class Keepsake:
    """One store for the whole of Play. Used on the host's loop only."""

    def __init__(self, gaze=None, forgotten=lambda: None):
        """``gaze`` turns a place in the newest picture into (yaw, pitch) in the room, where the camera's place is known.
        ``forgotten`` is called when somebody or something is to be forgotten, for others who keep pictures."""
        self.gaze, self.forgotten, self.frame = gaze, forgotten, None  # and the newest picture itself
        self.looked_at = -math.inf
        self.serial = 0
        self.people, self.things = [], []
        self.unwanted = set()  # names of things that were to be forgotten. A search may still be following them
        self.unsaid = set()  # and of people. The gallery still knows them, and gives them back only after somebody has said them again
        self.revision = 0  # grows when something is forgotten, so that a picture card made before is not shown
        self.back = []  # (person, seconds gone) of whoever returned and was not told of yet
        self.wrong = {}  # {name: when the gallery took it back}, for the same
        self.gave = {}  # {name: when somebody in view last had it from the gallery}
        self.claims = {}  # {(name by the gallery, what somebody else called them or ""): when they said so last}
        self.denied = {}  # {name by the gallery: when they themselves said that this is not who they are}
        self.bluffs = {}  # {name: when they said so for the last time, though it is them}
        self.denials = {}  # {name: when that was, each time}
        self.unspoken = {}  # {name: since when they do not want to be called that, though it is them}
        self.instead = {}  # {name: what they want to be called then}
        self.restored = {}  # {name: when somebody said that it is them after all}
        self.twice = set()  # names that were denied again after that. Then only they themselves can take one back
        self.agreed = set()  # names that a face and a voice have both had
        self.certain = lambda name: False  # ``faces.Faces.certain`` where faces are matched on this computer
        self.voices = ()  # whose voices are known as well (``perception.voice``). One without a name is hardly theirs
        self.stays = -math.inf  # when somebody was last to be forgotten whose face is still in the gallery, which is not forgotten here
        self.mind = None  # a ``judgment.mind.LiveMind``, which knows what Loopy has been up to by itself
        self.room = None  # a ``perception.room.Room``, the pictures of where she stands. They outlast a sleep and the end of Play
        self.home = None  # a ``perception.home.Home``, the pictures of where she stands and stood, over days
        self.shut = None  # or a ``perception.home.Shut``, where she is not to know of it: what there is from before can be forgotten all the same
        self.outside = None  # a ``providers.outside.Outside``, which knows the town if somebody has said it, for as long
        self.shows_a_face = lambda picture: False  # ``faces.finder`` where its network is there. The last look at a picture before it goes on a card
        self.nameless = lambda: None  # told when somebody is not to go by a name any more, for others who go on using it

    def called(self, yaw, pitch):
        """The name of a thing that somebody kept from about there, or nothing."""
        near = [(gap, t.name) for t in self.things if t.placed and (gap := math.hypot(t.yaw - yaw, t.pitch - pitch)) < THERE_DEG]
        return min(near)[1] if near else ""

    def clear(self):
        if self.people or self.things:
            self.revision += 1
        self.people, self.things, self.back, self.wrong, self.gave, self.claims, self.denied, self.frame = [], [], [], {}, {}, {}, {}, None
        self.bluffs, self.denials, self.unspoken, self.instead, self.restored, self.twice, self.agreed = {}, {}, {}, {}, {}, set(), set()
        self.unwanted.clear()
        self.unsaid.clear()

    # What is seen.

    def look(self, now, frame, faces, names=()):
        """Take in the faces of one picture. ``names`` are those the gallery gives them, in the same order: "" for whoever it is not
        sure of, and None for somebody who is surely not in it."""
        self.looked_at = now
        self.frame, free, taken = frame, [p for p in self.people if now - p.seen < BREAK_S], set()
        colours = [clothes(frame, face) for face in faces]
        pairs = sorted((math.hypot(p.yaw - f.yaw, p.pitch - f.pitch), i, k) for i, p in enumerate(free) for k, f in enumerate(faces))
        who = {}
        for off, i, k in pairs:
            colour = differ(free[i].wears, colours[k])
            if off < NEAR_DEG and i not in taken and k not in who and not UNLIKE < colour < math.inf:
                taken.add(i)
                who[k] = free[i]
        for k, face in enumerate(faces):
            p = who.get(k)
            if p is None:
                p = Person(now, now, face.yaw, face.pitch, start=(face.yaw, face.pitch))
                self.people.append(p)
            else:
                p.sightings += 1
            p.seen, p.yaw, p.pitch, p.box = now, face.yaw, face.pitch, (face.x, face.y, face.x + face.width, face.y + face.height)
            if colours[k] is not None:
                p.lately = [*p.lately[-8:], colours[k]]
            who[k] = p
        rows = [(who[k], name) for k, name in enumerate(names[:len(faces)])]
        for p, name in rows:  # first whoever is somebody else, so that two who have changed places get their names back
            if p.by == "gallery" and (name is None or name and plain(name, 40) != p.name):
                self.take_back(now, p.name)
            elif p.faced and name and plain(name, 40).casefold() != p.name.casefold():  # the face has fitted what was said, so that was somebody else
                p.name, p.by, p.faced = "", "", False
        for p, name in rows:
            if name:
                self._recognise(now, p, plain(name, 40))
        self.gave |= {p.name: now for p in who.values() if p.by == "gallery"}
        self._reunite(now)
        self.people = [p for p in self.people if now - p.seen < PASSING_S or p.sightings >= MET]
        while len(self.people) > MOST:
            self.people.remove(min(self.people, key=lambda p: (p.unkept or now - p.seen < HERE_S, bool(p.name), p.seen)))
        for p in self.people:
            if p.met and not p.number:
                p.number = self.serial = self.serial + 1

    def _recognise(self, now, p, name):
        """The gallery is sure of somebody who is in the newest picture. That counts more than what others have called them until now."""
        if p.unkept or p.by == "said" and p.own and name.casefold() != p.name.casefold():  # so that is who they are, and nobody else either is to be told
            self.unsaid |= {name.casefold()} - {""}
            p.face = name
        p.faced = p.by == "said" and name.casefold() == p.name.casefold()
        if not name or name.casefold() in self.unsaid or name == p.name:
            return
        old = self.find(name)
        if isinstance(old, Thing) or old is not None and old.by == "said" and old.seen == now:
            return
        if old is not None:  # nobody is in two places, so whoever is not here now was them, however they sat and were dressed
            self._was(p, old, now)
        if p.by == "said":
            self.claims[name, p.name] = now
        p.name, p.by, p.own, p.known_at, p.given_at = name, "gallery", False, now, now

    def _was(self, p, old, now):
        """It is one person, met before and now taken for somebody new."""
        old.name = old.by = ""
        if now - old.seen > HERE_S:
            self.people.remove(old)
            p.born, p.number = min(p.born, old.born), old.number or p.number

    def _shows_unkept(self, now, frame, part, size):
        """Whether the face of somebody who asked to be forgotten would be in this part of the newest picture."""
        height, width = frame.shape[:2]
        x0, y0, w, h = within(frame, *part, size)
        return any(p.unkept and now - p.seen < HERE_S and overlap(p.box, (x0 / width, y0 / height, (x0 + w) / width, (y0 + h) / height)) > 0
                   for p in self.people)

    def _beside(self, now, frame, part):
        """This part of the newest picture without anybody's head, smaller around its middle where that has to be, or None."""
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = part
        heads = [(a - .3 * (c - a), b - .4 * (d - b), c + .3 * (c - a), d + .3 * (d - b)) for a, b, c, d in (p.box for p in self.people if now - p.seen < HERE_S)]
        for share in CLOSER:
            w, h = share * (x1 - x0) / 2, share * (y1 - y0) / 2
            closer = (x0 + x1) / 2 - w, (y0 + y1) / 2 - h, (x0 + x1) / 2 + w, (y0 + y1) / 2 + h
            x, y, wide, high = within(frame, *closer, SNAP)
            if not any(overlap(head, (x / width, y / height, (x + wide) / width, (y + high) / height)) > 0 for head in heads):
                return closer
        return None

    def _head_at(self, now, yaw, pitch):
        """Whether somebody's head would be in a picture that a search has cut out around this direction."""
        return any(now - p.seen < HERE_S and abs(p.yaw - yaw) < HEAD_DEG[0] and abs(p.pitch - pitch) < HEAD_DEG[1] for p in self.people)

    def _is_somebody(self, name):
        """Whether that is a person, or whose thing it is. Nothing with such a name has a picture, or somebody and their name would be on one card."""
        known = {p.name.casefold() for p in self.people if p.name} | self.unsaid
        return thing(name)[0] in PEOPLE or bool(re.search(r"\w[' ]s\b", name)) or any(re.search(rf"\b{re.escape(k)}\b", name.casefold()) for k in known)

    def _reunite(self, now):
        """Whoever came into view and proves to be somebody who left it lately is that person again."""
        for new in [p for p in self.people if p.seen == now and not p.name and p.sightings >= AGAIN]:
            fits = [old for old in self.people if old is not new and self._same(old, new)]
            known = [old for old in fits if old.sightings >= MET]
            if not fits or len(known) > 1:  # it may be either of them
                continue
            old = known[0] if known else fits[0]
            gone = new.born - old.seen
            for p in [new, *(p for p in fits if p is not old)]:  # the others are glimpses in between
                self.people.remove(p)
                old.sightings += p.sightings
            old.seen, old.yaw, old.pitch, old.box, old.lately, old.known_at = new.seen, new.yaw, new.pitch, new.box, new.lately, now
            if gone >= BACK_S and old.met:
                self.back = [*self.back, (old, gone)][-MOST:]

    def _same(self, old, new):
        near, colour = math.hypot(old.yaw - new.start[0], old.pitch - new.start[1]) < PLACE_DEG, differ(old.wears, new.wears)
        if not old.seen < new.born:
            return False
        if old.unkept:  # rather one too many is not kept
            return colour < ALIKE or near and colour == math.inf
        return near and colour < ALIKE and new.born - old.seen < AWAY_S

    # Who and what somebody means.

    def here(self, now):
        return sorted((p for p in self.people if now - p.seen < HERE_S and (p.sightings >= MET or p.unkept)), key=lambda p: p.x)

    def at(self, now, yaw, pitch=0., reach=NEAR_DEG):
        """The person there now, or None."""
        near = [(abs(p.yaw - yaw) + .5 * abs(p.pitch - pitch), i, p) for i, p in enumerate(self.here(now)) if abs(p.yaw - yaw) < reach]
        return min(near)[2] if near else None

    def named(self, now):
        """[(name, where in the newest picture, since when that is known)] of whoever is here and has a name."""
        return [(p.name, p.box, p.known_at) for p in self.here(now) if p.name and now - p.seen < BREAK_S]

    def numbered(self, now):
        """[(number, where in the newest picture)] of whoever is here. It tells them apart by place and clothes, named or not."""
        return [(p.number, p.box) for p in self.here(now) if p.number and now - p.seen < BREAK_S]

    def hides(self, now, box, name=""):
        """Whether whoever has their face there, or is called that, has asked to be forgotten. Then nobody is to say who that is, whatever
        the gallery knows. The place alone is half a second old, so it does not hold for somebody who moves."""
        return plain(name, 40).casefold() in self.unsaid or any(
            p.unkept and now - p.seen < HERE_S and (overlap(p.box, box) > .5 or box[0] < p.x < box[2] and box[1] < p.y < box[3]) for p in self.people)

    def find(self, name):
        """The person or thing of that name, or None."""
        wanted = plain(name, 60).casefold()
        return next((k for k in [*self.people, *reversed(self.things)] if wanted and k.name.casefold() == wanted), None)

    def meant(self, now, x=None):
        """The one person who can be meant, by where they are in the picture if several are there. Or why nobody can."""
        here = self.here(now) or [p for p in self.people if p.met and now - p.seen < AWAY_S]
        if not here:
            return None, "nobody_in_view"
        if len(here) > 1:
            if x is None:
                return None, "which_person"
            here.sort(key=lambda p: abs(p.x - x))
            if abs(here[0].x - x) > .2 or abs(here[1].x - x) - abs(here[0].x - x) < .1:
                return None, "which_person"
        return here[0], ""

    # What is said.

    def name(self, now, name, x=None, heard=True, own=None):
        """Somebody said who that is. Returns what became of it. ``heard`` is False where only the voice says so. It may have that from the tag
        in its picture, and what the gallery thinks does not become what somebody said by coming back. ``own`` is who has said it of
        themselves, as ``TalkNotes.their_own`` tells it. Whatever anybody else says, a face that the gallery knows keeps its name. Somebody who says
        "I'm Sam" from beside is no reason to call whoever is in view so."""
        name = plain(name, 40)
        if not name:
            return "invalid_name"
        p, why = self.meant(now, x)
        known = next((k for k in self.people if k is not p and k.name.casefold() == name.casefold()), None)
        if known is not None and known.by == "gallery" and known in self.here(now):  # the voice points roughly, and the face says who is meant
            return "kept"
        if p is None:
            here = self.here(now) if why == "which_person" else ()
            return "known_face" if here and all(q.by == "gallery" for q in here) else why
        joke = own is not None and p.by == "gallery" and self.stands(p.name, own)
        own = own is not None and (own.casefold() == p.name.casefold() or p.name not in self.voices and (not own or own.startswith("voice ")))
        if heard and own and joke and p.name in self.unspoken and p.name.casefold() != name.casefold():
            self.instead[p.name] = name
            return "kept"
        own = own and not joke
        if p.by == "gallery" and p.name.casefold() == name.casefold() and not (heard and own):
            return "kept"
        if p.by == "gallery" and not own:
            self.claims[p.name, name] = now
            return "known_face"
        if known is not None:  # who was just named has the name, and whoever is not here now was them before
            self._was(p, known, now)
        self.takes(now, p, name, own)
        p.unkept = False
        self.unsaid.discard(name.casefold())
        self.denied = {n: at for n, at in self.denied.items() if n.casefold() != name.casefold()}
        return "kept"

    def takes(self, now, p, name, own):
        """They have the name that somebody said. If they said it themselves, it holds against whoever the gallery takes them for."""
        if p.by == "gallery" and p.name.casefold() != name.casefold():
            self.unsaid.add(p.name.casefold())
            self.denied[p.name], p.face = now, p.name
            self.agreed.discard(p.name)
        p.name, p.by, p.own, p.faced, p.known_at, p.given_at = name, "said", own, False, now, now

    def take_back(self, now, name):
        """The gallery was wrong about whoever it has given that name, and does not wait for the next look to say so."""
        for p in self.people:
            if p.by == "gallery" and p.name == plain(name, 40):
                self.wrong[p.name] = now
                p.name = p.by = ""

    def stands(self, name, who=""):
        """Whether it is them whatever they say: the face has just been theirs, and the voice (``who``) is as well, or the face leaves no doubt."""
        face = any(p.by == "gallery" and p.name == name and self.looked_at - p.seen < AWAY_S for p in self.people)
        blurred = self.looked_at - self.wrong.get(name, -math.inf) < BLURRED_S
        theirs, known = who.casefold() == name.casefold(), name in self.agreed
        if theirs and known:  # she need not be looking at them
            return True
        return (face or blurred) and (theirs or known and not who) or face and self.certain(name)  # two spoke at once, and nobody could tell which of them it was

    def beyond_doubt(self, name):
        """Whether they could not talk her out of it any more, as the voice is told once."""
        return name in self.agreed or self.certain(name)

    def denies(self, now, name, who="", *, wish=False):
        """Somebody says that this is not them. ``who`` said it, as ``TalkNotes`` tells it, and ``wish`` is for "don't call me that" and for
        whoever says that they mean it. Where there is any doubt they are believed. Otherwise it is a joke the first few times."""
        if not self.stands(name, who):
            return self.mistaken(name)
        self.denials[name] = [at for at in self.denials.get(name, ()) if 0 < now - at < EARNEST_S] + [now]  # however often in one breath
        if wish or len(self.denials[name]) >= EARNEST:
            self.unspoken.setdefault(name, now)
        elif who.casefold() == name.casefold() or name not in self.voices:
            self.bluffs[name] = now
        else:  # it may be somebody out of view, and then it is even true
            self.claims.setdefault((name, ""), now)
        return False

    def believes(self, now, name, themselves=False):
        """Somebody says that it is them after all. The gallery has thought so all along, so they have the name again at once. Whoever did not
        want to be called by it has to say so ``themselves``."""
        if themselves:
            self.unspoken.pop(name, None)
            self.instead.pop(name, None)
            self.denials.pop(name, None)
        if name in self.twice and not themselves or self.denied.pop(name, None) is None:
            return
        self.unsaid.discard(name.casefold())
        self.restored[name] = now
        for p in self.people:
            if p.face == name and not p.unkept:
                p.name, p.by, p.own, p.known_at, p.given_at = name, "gallery", False, now, now

    def mistaken(self, name=""):
        """Somebody says that this is not them. The gallery is not believed about that name any more until somebody says it, or about any name
        it has given lately if they don't say which: a wrong name is worse than none."""
        wrong = {n for n, at in self.gave.items() if (name.casefold() == n.casefold() if name else self.looked_at - at < DENIED_S) and n.casefold() not in self.unsaid}
        for p in self.people:
            if p.by == "gallery" and p.name in wrong:
                p.face, p.name, p.by = p.name, "", ""
        if wrong:
            self.denied |= dict.fromkeys(wrong, self.looked_at)
            self.twice |= wrong & set(self.restored)
            self.agreed -= wrong
            self.restored = {n: at for n, at in self.restored.items() if n not in wrong}
            self.claims = {k: at for k, at in self.claims.items() if k[0] not in wrong}
            self.unsaid |= {n.casefold() for n in wrong}
            self.revision += 1
            self.nameless()
        return bool(wrong)

    def keep(self, now, name, x=.5, y=.5, *, found=None, place=None, share=.36, told=False):
        """A thing mattered. ``x`` and ``y`` say where it is in the newest picture, or in that of ``found``, which was taken
        looking at ``place``. ``share`` is how much of its width to keep. The voice points roughly, so a place that is known better stays.
        ``told`` is for what somebody only says is there, unless Loopy has seen it before."""
        name, frame = plain(name, 60), self.frame if found is None else found
        if not name or frame is None:
            return "invalid_name" if not name else "camera_unavailable"
        if found is None:
            self.unwanted.discard(name.casefold())
        elif name.casefold() in self.unwanted:
            return "forgotten"
        height, width = frame.shape[:2]
        half, there = share * width / 2, place or (self.gaze(x, y) if self.gaze and found is None else None)
        part = x * width - half, y * height - half, x * width + half, y * height + half
        # Nobody has looked for faces in a picture of a search, so it is not kept once somebody has asked to be forgotten.
        shy = self._shows_unkept(now, frame, part, SNAP) if found is None else any(p.unkept for p in self.people) or place and self._head_at(now, *place)
        part = None if shy or self._is_somebody(name) else self._beside(now, frame, part) if found is None else part
        t = self.find(name)
        if not isinstance(t, Thing):
            t = Thing(name, now, told=told)
        t.told = told and t.told and (self.meant(now)[0] or True)
        self.things = ([k for k in self.things if k.name.casefold() != name.casefold()] + [t])[-THINGS:]
        t.at, t.picture = now, None if part is None or t.told else cut(frame, *part, SNAP)
        if there is not None and not t.told and not (t.placed and t.sure > ROUGH):
            t.put(now, *there, ROUGH)
        return "kept"

    def found(self, now, name, yaw, pitch, *, names=(), sure=CERTAIN, sight=None, picture=None, reach=SAME_DEG):
        """There it is, as Robotics ER has pointed at it. ``names`` are other words for it, and within ``reach`` it is the one that is known already.
        Returns the Thing, or None for what is to be forgotten."""
        name = plain(name, 60)
        if not name or name.casefold() in self.unwanted:
            return None
        noun, words = thing(name)
        kind = [t for t in self.things if noun and t.called({noun})]
        near = [(gap, i) for i, t in enumerate(kind) if t.placed and (gap := max(abs(t.yaw - yaw), abs(t.pitch - pitch))) <= reach
                and (gap <= STILL_DEG or not unlike(words | set(names), t.words))]  # at the very same place it is the same, whatever its colour is called
        lost = [t for t in kind if (not t.placed or t.sure <= ROUGH) and (words <= t.words or words_of(t.name) <= words or t.told and not unlike(words, t.words))]
        t = kind[min(near)[1]] if near else lost[-1] if lost else Thing(name, now)
        self.things = ([k for k in self.things if k is not t] + [t])[-THINGS:]
        t.at, t.names = now, frozenset([*t.names, *words, *names][:12])
        t.put(now, yaw, pitch, sure)
        if any(p.unkept for p in self.people):  # nobody has looked for faces in these pictures
            t.sight = None
        else:
            t.sight, t.picture = sight, None if self._head_at(now, yaw, pitch) or self._is_somebody(name) else t.picture if picture is None else picture
        return t

    def forget(self, now, name="", x=None):
        """Drop a person or thing by name, whoever is speaking for ``me``, the pictures of the room, the town, or all of it for ``everything``."""
        wanted, gone, erased, before = plain(name, 60).casefold(), [], True, set(self.unsaid)
        if wanted in ("everything", "everyone", "everybody", "all"):
            for p in self.people:
                self._drop(p)
            gone, self.things = self.things, []
            self.unsaid |= {n.casefold() for n in self.gave}
            if self.mind is not None:
                self.mind.pastime.forget()
            erased = all([store.forget() for store in (self.room, self.home or self.shut, self.outside) if store is not None])
        elif (self.room or self.home or self.shut) is not None and ROOM.fullmatch(wanted):
            erased = all([store.forget() for store in (self.room, self.home or self.shut) if store is not None])
        elif self.outside is not None and TOWN.fullmatch(wanted):
            erased = self.outside.forget()
        elif found := self.find(wanted):
            if isinstance(found, Thing):
                self.things.remove(found)
                gone = [found]
            else:
                self._drop(found)
                erased = self._not_at_home()
        elif wanted in {n.casefold() for n in self.gave}:  # who that is was in doubt just now, or they have gone
            self.unsaid.add(wanted)
            erased = self._not_at_home()
        elif wanted in ("me", "my face", "us", "this person", ""):
            p, why = self.meant(now, x)
            erased = self._not_at_home()  # whoever they are
            if p is None:
                if self.mistaken():  # nobody can tell which of them that was, so none of them is called by the face any more
                    self.stays = now
                return why if erased else "still_on_disk"
            self._drop(p)
        elif wanted in ("that", "it", "this", "that thing") and self.things:
            gone = [self.things.pop()]
        else:
            return "not_found"
        if (self.unsaid - before) & {n.casefold() for n in self.gave}:
            self.stays = now
        self.claims = {k: at for k, at in self.claims.items() if k[0].casefold() not in self.unsaid}
        for names in (self.denied, self.bluffs, self.denials, self.unspoken, self.instead, self.restored):  # nobody can give back what is to be forgotten
            for n in [n for n in names if n.casefold() in self.unsaid]:
                del names[n]
        self.agreed = {n for n in self.agreed if n.casefold() not in self.unsaid}
        self.unwanted |= {t.name.casefold() for t in gone}
        self.revision += 1
        self.forgotten()
        return "forgotten" if erased else "still_on_disk"

    def _not_at_home(self):
        """Somebody is to be forgotten who may be in a picture of her home, though everybody is painted over. Returns whether those are gone from the disk as well."""
        home = self.home or self.shut
        return home is None or home.without_pictures()

    def _drop(self, p):
        """They may still be sitting there, and the next look must not keep them again. Whoever was dressed like them at
        another time may have been them as well."""
        for q in [k for k in self.people if k is p or abs(k.seen - p.seen) > HERE_S and differ(k.wears, p.wears) < ALIKE]:
            self.unsaid |= {q.name.casefold()} - {""}
            q.name, q.by, q.face, q.unkept = "", "", "", True
        for t in self.things:  # they may be in the pictures of things as well
            t.picture = t.sight = None
        if self.room is not None:
            self.room.without_pictures()
        self.back = [row for row in self.back if not row[0].unkept]

    # Where things are.

    def place(self, label, side=0, degrees=None, but=None):
        """The thing by that name whose place is known, or None. Of two of a kind, the one on the side that was named, 1 for the left and -1
        for the right, about so many degrees away. Then the one that is described better, and the one that was seen last. One of another colour
        is another one, and ``but`` is the direction of one that is not meant."""
        noun, words = thing(label)
        known = [t for t in self.things if noun and t.placed and t.called({noun}) and not unlike(words, t.words)
                 and (but is None or max(abs(t.yaw - but[0]), abs(t.pitch - but[1])) > STILL_DEG)
                 and (not side or (side * t.yaw > -5 if degrees is None else abs(t.yaw - side * degrees) < 25))]
        return max(known, key=lambda t: (t.called(words), t.seen), default=None)

    def follow(self, now, t, yaw, pitch):
        """Something keeps an eye on this thing, and has it there now. What moves, because somebody carries it, has no place until it stands somewhere."""
        t.trail = [row for row in t.trail if now - row[0] <= STILL_S] + [(now, yaw, pitch)]
        if max(max(row[k] for row in t.trail) - min(row[k] for row in t.trail) for k in (1, 2)) > STILL_DEG:
            t.lose(was=False)
        elif t.placed or now - t.trail[0][0] > .8 * STILL_S:
            t.put(now, yaw, pitch, CERTAIN)

    def compare(self, pose, picture, calibration):
        """Look at every thing that should be in this picture, ``views.small`` of one taken with the head at rest. Changes nothing, so it may run
        in another thread. Returns what ``compared`` wants."""
        seen = []
        for t in tuple(self.things):
            sight, yaw, pitch = t.sight, t.yaw, t.pitch
            if sight is None or yaw is None or t.doubt or sight.pose is None or abs(sight.pose[2] - pose[2]) > SIGHT_DEG:
                continue
            spot = calibration.spot(pose, yaw, pitch)
            if spot is None or not (.06 < spot[0] < .94 and .08 < spot[1] < .92):
                continue
            there, x, y, alike = sight.find(picture, *spot)
            if there is not None:
                place = calibration.settle(pose, *calibration.gaze(pose, 1000 * y, 1000 * x)) if there else None
                turned = there and alike > SURELY and abs(sight.pose[2] - pose[2]) > ANOTHER_DEG
                seen.append((t, sight, place, sight.at(picture, x, y, pose) if turned else sight))
        return seen

    def compared(self, now, seen):
        for t, sight, place, newest in seen:
            if t.sight is not sight or t.doubt:  # meanwhile somebody has found out more
                continue
            if place is not None:
                t.put(now, *place, max(t.sure, CERTAIN))
                t.sight = newest
            else:
                t.missed += 1
                if t.missed >= MISSED:
                    t.lose()

    def uncertain(self, since=math.inf):
        """Loopy may have been moved. What was seen after ``since`` is where it is."""
        for t in self.things:
            if t.seen < since:
                t.doubt, t.trail = t.yaw is not None, []

    def turned(self, by):
        """It was turned by so many degrees to its left, or not at all, so what was in doubt is by as much farther to its right. Whoever turns
        it may have put it down elsewhere as well, and then close things are not quite there. So that is a rough guess until they are seen."""
        for t in self.things:
            if t.doubt:
                t.yaw, t.doubt = (t.yaw - by + 180) % 360 - 180, False
                t.sure = min(t.sure, ROUGH) if by else t.sure
                if t.sight is not None:
                    t.sight.pose = (*t.sight.pose[:2], t.sight.pose[2] - by, *t.sight.pose[3:])

    def let_go(self):
        """It stands somewhere else. Things keep their names."""
        for t in self.things:
            if t.doubt:
                t.lose(was=False)

    def marks(self, now, pose, calibration):
        """A ``Mark`` for everybody whose name is known and everything whose place is, for a picture taken at ``now`` from this pose of the head."""
        rows = [(p.name, "person", p.yaw, p.pitch, FAR_M, p.seen, .5 ** ((now - p.seen) / PERSON_S), True, p.box) for p in self.people if p.name and p.met]
        rows += [(t.name, "thing", t.yaw, t.pitch, ABOUT_M, t.seen, t.sure * .5 ** ((now - t.seen) / THING_S), t.sure <= ROUGH, t.sight and t.sight.box)
                 for t in self.things if t.placed]
        out = []
        for name, kind, yaw, pitch, metres, seen, sure, moves, box in rows:
            spot = calibration.spot(pose, yaw, pitch, metres)
            inside = spot is not None and 0 <= spot[0] <= 1 and 0 <= spot[1] <= 1
            x, y = spot if inside else (None, None)
            half = ((box[2] - box[0]) / 2, (box[3] - box[1]) / 2) if inside and box else None
            out.append(Mark(name, kind, *calibration.beside(pose, yaw, pitch, metres), x, y, max(0., now - seen), max(0., min(1., sure)), moves,
                            half and (x - half[0], y - half[1], x + half[0], y + half[1])))
        return out

    # What is given back.

    def notes(self, now):
        """A line for each of them, whoever is here first."""
        people = sorted((p for p in self.people if p.met), key=lambda p: (now - p.seen >= HERE_S, p.number))
        return [self.line(p, now) for p in people] + [
            f"Thing: {t.name}{self._whereabouts(t)}. Kept {ago(now - t.at)}." if not t.told else
            f"{getattr(t.told, 'name', '') or 'Somebody'} spoke of this, and you have not seen it: {t.name}. {ago(now - t.at).capitalize()}." for t in self.things[-MOST:]] + [
            f"You, by yourself: {what}, {ago(gone)}." for gone, what in (self.mind.lately(now) if self.mind is not None else ())]

    def line(self, p, now):
        name = f"{p.name}, {'as somebody here said' if p.by == 'said' else 'whose face you know from before'}" if p.name else self._like(p)
        name += (" and who does not want to be called that" + (f", but {self.instead[p.name]}" if p.name in self.instead else "")) * (p.name in self.unspoken)
        there = f"here now, {side(p.yaw)}" if now - p.seen < HERE_S else f"last seen {ago(now - p.seen)}, {side(p.yaw)}"
        wears = f"{colour(p.wears).capitalize()} top, " if p.wears is not None else ""
        return f"Person {p.number}: {name}. {wears}{there}. Met {ago(now - p.born)}."

    def _whereabouts(self, t):
        if t.was:
            return f", was {side(t.was[0])} and is not there any more"
        return f", {side(t.yaw)}" if t.placed else ""

    def _like(self, p):
        """Clothes are no name, but they are worth a question."""
        like = [k.name for k in self.people if k.name and k is not p and differ(k.wears, p.wears) < ALIKE and k.seen < p.born]
        return f"No name given, dressed like {like[0]} was, so ask" if len(like) == 1 else "No name given"

    @property
    def pictured(self):
        """Whether there is anything to put on a card."""
        return any(t.picture is not None for t in self.things)

    def card(self, now, size=(1280, 720)):
        """The things, as a picture for the camera's place that cannot be taken for a view of the room, in JPEG, or None with nothing to show.
        People are in the notes. Nobody's picture is kept, and no name of anybody is on it. ``keep`` leaves out the heads that it knows of, and
        whoever it does not know of is looked for here."""
        row = [(t.picture, t.name) for t in tuple(self.things) if t.picture is not None and not self._is_somebody(t.name) and not self.shows_a_face(t.picture)][-MOST:]
        if not row:
            return None
        sheet = np.full((720, 1280, 3), (225, 240, 245), np.uint8)
        cv2.rectangle(sheet, (8, 8), (1271, 711), (60, 60, 60), 6)
        write(sheet, "APP NOTES, NOT THE CAMERA. SEEN EARLIER.", 40, 62, 1.35, 3)
        columns = min(len(row), 3)
        wide = min(400, 1200 // columns - 16)
        high = round(wide * SNAP[1] / SNAP[0]) if len(row) <= 3 else 240
        wide = round(high * SNAP[0] / SNAP[1])
        for i, (picture, name) in enumerate(row):
            x, y = 40 + i % 3 * (wide + 24), 88 + i // 3 * (high + 56)
            sheet[y:y + high, x:x + wide] = cv2.resize(picture, (wide, high), interpolation=cv2.INTER_AREA)
            write(sheet, name, x, y + high + 30, .8, 2, wide)
        if (sheet.shape[1], sheet.shape[0]) != tuple(size):
            sheet = cv2.resize(sheet, tuple(size), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return data.tobytes() if ok else None

    def status(self):
        """Counts for the operator. No name, colour or picture: this is written down."""
        met = [p for p in self.people if p.met]
        return dict(people=len(met), named=sum(bool(p.name) for p in met), things=len(self.things),
                    unkept=sum(p.unkept for p in self.people), forgotten=self.revision,
                    denied=len(self.denied), joked=sum(map(len, self.denials.values())), unspoken=len(self.unspoken), beyond_doubt=sum(self.beyond_doubt(p.name) for p in met if p.by == "gallery"))


def write(sheet, text, x, y, scale, thick, wide=None):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()  # the letters there are to draw with
    while wide and len(text) > 3 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > wide:
        text = text[:-1]
    cv2.putText(sheet, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), thick, cv2.LINE_AA)


def colour(value):
    return min(SHADES, key=lambda name: differ(SHADES[name], value))


def side(yaw):
    """Where that is for Loopy, whose left is positive."""
    if abs(yaw) < 12:
        return "in front of you"
    return f"{'a little' if abs(yaw) < 35 else 'far'} to your {'left' if yaw > 0 else 'right'}"


def ago(seconds):
    if seconds < 45:
        return "just now"
    return f"{round(seconds / 60)} min ago" if seconds < 3300 else f"{seconds / 3600:.0f} h ago"


def gaze_through(calibration, hub):
    """Where in the room a place in the newest picture is, or None without a camera whose place is known."""
    def gaze(x, y):
        if getattr(hub, "voice_view", None):
            return hub.voice_view.point(x, y)
        view = hub.video_snapshot(max_age=1.)
        return None if view is None or view.pose is None or len(view.pose.values) != 9 else calibration.gaze(view.pose.values, y * 1000, x * 1000)
    return gaze if calibration is not None else None


def gallery_names(perception, faces):
    """What the owner's enrolled gallery calls each of these faces, empty for whoever is not in it."""
    known = [t for t in (perception.latest or ((), ()))[1] if t.identity] if perception is not None else ()
    return [next((t.identity for t in known if overlap(t.detection.box, (f.x, f.y, f.x + f.width, f.y + f.height)) > .5), "") for f in faces]


async def attend(keepsake, tracker, motion, awake, *, names=lambda seen: (), found=lambda: None, clock=time.monotonic):
    """Look at the newest faces while Loopy is awake. ``tracker`` is the face tracker, the only one who detects them.

    ``found`` returns what a search found last, as an ``er.RememberedObject``. A connection that breaks off and is
    opened again finds everything as it was. Whatever fails here ends the keeping and nothing else.
    """
    last, thing, awake_at = None, None, clock()
    try:
        while True:
            await asyncio.sleep(LOOK_S)
            now = clock()
            if not awake():
                if now - awake_at > ASLEEP_S:
                    keepsake.clear()
                    thing = found()
                continue
            awake_at, snapshot, seen = now, tracker.get_snapshot(detected=True), motion.observation
            if snapshot is not None and seen is not None and snapshot.sequence == seen.sequence != last:
                last = seen.sequence
                keepsake.look(now, snapshot.frame, seen.candidates, names(seen))
            if (target := found()) is not None and target is not thing:
                thing = target
                frame = await asyncio.to_thread(cv2.imdecode, np.frombuffer(target.image, np.uint8), cv2.IMREAD_COLOR)
                keepsake.keep(now, target.label, target.x / 1000, target.y / 1000, found=frame, place=(target.yaw, target.pitch))
    except Exception as exc:
        LOG.error("The voice has to do without the app's notes on people (%s)", type(exc).__name__)
        keepsake.clear()
        await asyncio.Future()

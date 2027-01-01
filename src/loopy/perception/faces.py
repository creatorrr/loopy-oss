"""Whose face that is. Worked out on this computer, only for people who have said yes, and no picture leaves it for that.

    python -m loopy.perception.faces fetch     two small networks, 39 MB, once on every computer, pinned and checked
    faces = Faces(Gallery.load(), matcher(), eyes)   ``eyes`` is a ``watching.Watching``, whose tracks get the names
    faces.offer_frame(frame, received_at=r)    from the camera loop, only the reference is kept
    await faces.run()                          looks at one head at a time in a thread of its own
    faces.called("p3")                         a name once that is sure, else ""

``tools/dev/faces.py`` puts people into the gallery and takes them out for good. The gallery has numbers and no pictures.

One view is no evidence. A name appears once ``AGREE`` clear views say the same, and then belongs to the track: a turned
head or a hand before the face is no reason to doubt it. It goes at once when the face there is that of somebody else in
the gallery, or when ``DOUBTS`` clear views in a row are not like it, or three times as many only half. Only one track has a name at a time.

SFace (Zhong et al., 2021) turns a face into 128 numbers, and YuNet (Wu et al., 2023) finds its eyes, nose and mouth, by which it is
held straight. Both come from OpenCV's model zoo. Likeness is the cosine between two faces. With the limits below most clear views of
somebody pass, also when they were enrolled on another day. Strangers were tried as well, invented faces and those of FairFace. Now and
then a single view of one comes a little above ``LIKE``, so one view never makes a name. That is likeliest for somebody of the same
background and sex as a person in the gallery.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

LOG = logging.getLogger("loopy.faces")
NETWORKS = {  # model, revision, file, sha256. YuNet is MIT, SFace Apache-2.0. See NOTICE.md
    "finder": ("opencv/face_detection_yunet", "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310", "face_detection_yunet_2023mar.onnx",
               "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "knower": ("opencv/face_recognition_sface", "3d7082438a6e4551e840c9b2bb60b71e8da4b524", "face_recognition_sface_2021dec.onnx",
               "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79")}
CLEAR, LEAST = .9, 60  # YuNet has to be so sure, and the face so many pixels wide, or the view says nothing for or against anybody
AROUND, SIZE = 1.5, 224  # the square that is searched, in heads, and how many pixels of it are enough
LIKE, LEAD = .45, .15  # a view speaks for whoever it is so much like, and so much more than like anybody else
AGREE, WITHIN_S = 3, 12.  # so many of them in a row make a name
SURE = .55  # if they are so much alike on average. No stranger in the trial was, and it costs a few tenths of a second
UNLIKE, DOUBTS = .3, 2  # and so many in a row that are less like it than that take it away
VAGUE = .34  # what one counts for that is neither like nor unlike. One of 40 invented strangers looked that way time and again
SOON_S, THEN_S = .25, .5  # from one look at a head to the next, while it is undecided and once it is not
PICTURES, CERTAIN = 12, .6  # and after so many views it is beyond doubt, if they are so much alike on average. The same person was usually above that against another day
STRANGER, SELDOM_S = 6, 2.  # after so many clear views of nobody in the gallery that is who it is, and is asked less often
GONE_S = 6.  # a track that was not seen for so long is over. ``watching`` lets go of it after five
NEARER = 1.5  # times as high a head is that of whoever is really there, and the other one a picture of them
SAME_S = .15  # pictures of different readers closer than this in time are of the same moment


def place():
    """Beside the pictures of the room, for this user alone."""
    return Path.home() / ".local/share/loopy/faces"


def chosen(body_motion, provider):
    """Whether the gallery on this computer says who somebody is: for the new body it does if there is one, unless another provider was picked."""
    return body_motion == "stream" and provider == "local" and (place() / "faces.json").is_file()


def fetch():
    """Both files in the Hugging Face cache, downloaded once. A file that is not exactly the pinned one is refused."""
    from huggingface_hub import hf_hub_download

    return _checked({name: Path(hf_hub_download(model, file, revision=revision)) for name, (model, revision, file, _) in NETWORKS.items()})


def fetched():
    """The same files if they are here already, or None. Never downloads."""
    from huggingface_hub import try_to_load_from_cache

    found = {name: try_to_load_from_cache(model, file, revision=revision) for name, (model, revision, file, _) in NETWORKS.items()}
    return _checked({name: Path(path) for name, path in found.items()}) if all(isinstance(path, str) for path in found.values()) else None


def face_finder():
    """What tells whether there is a face in a picture, for the ones of things that go to the voice. Without the network it says no."""
    try:
        files = fetched()
        if files is None:
            LOG.info("Nobody looks for faces in the pictures of things. python -m loopy.perception.faces fetch gets the network for that")
    except Exception as wrong:
        files = None
        LOG.warning("Nobody looks for faces in the pictures of things (%s)", type(wrong).__name__)

    def shows(picture):
        finder = cv2.FaceDetectorYN.create(str(files["finder"]), "", picture.shape[1::-1], .5, .3, 50)  # anew, since any thread may ask
        return finder.detect(picture)[1] is not None
    return shows if files else lambda picture: False


def _checked(files):
    for name, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != NETWORKS[name][3]:
            raise ValueError(f"{path} is not the pinned {NETWORKS[name][0]}")
    return files


@dataclass(frozen=True)
class Enrolled:
    name: str
    views: tuple  # of 128 numbers each
    consent: str  # who said yes to that, how and on which day
    source: str  # what the views were taken from
    added: str  # on which day


class Gallery:
    """Who may be known by their face. One file without pictures, for this user alone, never inside a Git checkout."""

    MOST, VIEWS = 24, 40

    def __init__(self, people=(), folder=None):
        self.people, self.folder = tuple(people), folder
        if len(self.people) > self.MOST or len({p.name.casefold() for p in self.people}) != len(self.people):
            raise ValueError("Too many people in the gallery of faces, or two of one name")
        for p in self.people:
            views = np.asarray(p.views, float)
            if not p.name.strip() or not p.consent.strip() or views.ndim != 2 or views.shape[1] != 128 or not 1 <= len(views) <= self.VIEWS or not np.isfinite(views).all():
                raise ValueError("Somebody in the gallery of faces has no name, no consent or no proper views")
        middles = [np.asarray(p.views, float).mean(0) for p in self.people]
        self.middles = np.array([m / np.linalg.norm(m) for m in middles]).reshape(-1, 128)

    @classmethod
    def load(cls, folder=None):
        """The gallery in that folder, which is empty if there is none."""
        folder = Path(folder or place()).expanduser().resolve()
        if any((up / ".git").exists() for up in (folder, *folder.parents)):
            raise ValueError("The gallery of faces must be outside every Git checkout")
        try:
            rows = json.loads((folder / "faces.json").read_text())["people"]
        except FileNotFoundError:
            rows = []
        return cls([Enrolled(**row) for row in rows], folder)

    def save(self):
        """Replaces the file in one go. What was in it before is not kept anywhere."""
        self.folder.mkdir(parents=True, exist_ok=True)
        os.chmod(self.folder, 0o700)
        new = self.folder / "faces.json.new"
        with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(dict(network=NETWORKS["knower"][2], people=[dict(vars(p), views=np.round(p.views, 5).tolist()) for p in self.people]), f)
            f.flush()
            os.fsync(f.fileno())
        new.replace(self.folder / "faces.json")

    def scores(self, view):
        """{name: how alike}, for a view as ``Matcher`` gives it."""
        return dict(zip((p.name for p in self.people), (self.middles @ view).tolist(), strict=True))


class Matcher:
    """The two networks. For one thread."""

    def __init__(self, files):
        self.finder = cv2.FaceDetectorYN.create(str(files["finder"]), "", (SIZE, SIZE), .6, .3, 50)
        self.knower = cv2.FaceRecognizerSF.create(str(files["knower"]), "")

    def heads(self, frame):
        """The head around every face in a whole picture, as shares of it: left, top, right, bottom. To enrol somebody: awake, the eyes find them."""
        height, width = frame.shape[:2]
        k = min(1., 640 / max(height, width))
        small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        self.finder.setInputSize(small.shape[1::-1])
        rows = self.finder.detect(small)[1]
        size = np.array(small.shape[1::-1] * 2, float)
        return [] if rows is None else [tuple((np.array([x - w / 4, y - h / 4, x + 5 * w / 4, y + 5 * h / 4]) / size).tolist()) for x, y, w, h in rows[:, :4]]

    def __call__(self, frame, head):
        """128 numbers of the face in this head, given as left, top, right and bottom in shares of the picture, or None without a clear view."""
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = (v * s for v, s in zip(head, (width, height) * 2, strict=True))
        half = AROUND * max(x1 - x0, y1 - y0) / 2
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        part = frame[max(0, int(y - half)):max(0, int(y + half)), max(0, int(x - half)):max(0, int(x + half))]
        if min(part.shape[:2]) < LEAST:
            return None
        k = min(1., SIZE / max(part.shape[:2]))
        small = cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else part
        self.finder.setInputSize(small.shape[1::-1])
        rows = self.finder.detect(small)[1]
        if rows is None:
            return None
        middle = x - max(0, int(x - half)), y - max(0, int(y - half))
        row = min(rows, key=lambda r: math.hypot((r[0] + r[2] / 2) / k - middle[0], (r[1] + r[3] / 2) / k - middle[1])).copy()
        row[:14] /= k
        if row[14] < CLEAR or row[2] < LEAST:
            return None
        view = self.knower.feature(self.knower.alignCrop(part, row)).ravel()
        return view / np.linalg.norm(view)


@dataclass(eq=False)
class _Track:
    seen: float
    name: str = ""
    votes: deque = field(default_factory=lambda: deque(maxlen=AGREE))  # (when, whom it speaks for, how alike) of the last clear views
    told: float = -math.inf  # when a view last agreed with the name
    against: float = 0.  # clear views in a row that did not
    alike: deque = field(default_factory=lambda: deque(maxlen=40))  # how alike the clear views were since then
    sure: bool = False  # whether that has once been beyond doubt. A head turned aside later on is still theirs
    nobody: int = 0  # and that spoke for nobody
    size: float = 0.  # how high their head is, as a share of the picture
    due: float = -math.inf


class Faces:
    """Which track of the eyes has which name. Everything but ``Matcher`` runs on the host's loop."""

    def __init__(self, gallery, matcher, eyes, *, awake=lambda: True, hides=lambda name: False, mistaken=lambda name: None, clock=time.monotonic):
        """``hides`` says of a name that somebody does not want it used, and ``mistaken`` is told of one that was taken away because the face is another."""
        self.gallery, self.matcher, self.eyes, self.awake, self.hides, self.mistaken, self.clock = gallery, matcher, eyes, awake, hides, mistaken, clock
        self.frames, self.shown = deque(maxlen=8), deque(maxlen=8)  # (received, picture) of the camera, and (received, [(track, head)]) of the eyes
        self.tracks, self.number = {}, 0
        self.took, self.views, self.named, self.dropped = deque(maxlen=100), 0, 0, 0
        self.fault = None

    # What a view says.

    def see(self, now, ident, scores):
        """Take in one clear view of whoever is on this track. ``scores`` is as ``Gallery.scores`` gives it."""
        t = self.tracks.setdefault(ident, _Track(now))
        name, score, lead = self._speaks(scores)
        self.views += 1
        if t.name:
            own = scores.get(t.name, 0.)
            t.alike.append(own)
            t.sure = t.sure or len(t.alike) >= PICTURES and sum(t.alike) >= CERTAIN * len(t.alike)
            if own >= LIKE and name in ("", t.name):
                t.told, t.against = now, 0.
            else:
                t.against += 1 if own < UNLIKE else VAGUE
                if own < UNLIKE and name or t.against >= DOUBTS:
                    self._drop(t)
        t.votes.append((now, name, score))
        t.nobody = 0 if name else t.nobody + 1
        agreed = len(t.votes) == AGREE and all(n == name and now - at < WITHIN_S for at, n, _ in t.votes) and sum(s for *_, s in t.votes) >= SURE * AGREE
        if not t.name and name and agreed and self._free(name, t):
            t.name, t.told, t.against = name, now, 0.
            t.alike.clear()
            t.alike.extend(s for *_, s in t.votes)
            t.sure = False
            self.named += 1

    @staticmethod
    def _speaks(scores):
        ranked = sorted(scores.items(), key=lambda row: -row[1])
        name, score = ranked[0] if ranked else ("", 0.)
        lead = score - ranked[1][1] if len(ranked) > 1 else 1.
        return (name if score >= LIKE and lead >= LEAD else ""), score, lead

    def _free(self, name, mine):
        """Whether nobody else has that name. Of two in view it stays where a view has agreed with it since the new ones began, and else moves on.
        A photo of somebody, or they themselves in a video call, had it while they looked aside: it goes back to whoever is much nearer."""
        for other in self.tracks.values():
            if other is not mine and other.name == name:
                if other.seen >= mine.seen and other.told > mine.votes[0][0] and mine.size < NEARER * max(other.size, .01):
                    return False
                other.name, other.against = "", 0.  # they have come back under a new track, or changed places
                other.votes.clear()
        return True

    def _drop(self, t):
        name, t.name, t.against = t.name, "", 0.
        self.dropped += 1
        t.votes.clear()
        self.mistaken(name)

    # What others ask.

    def called(self, ident):
        """Their name, once that is sure, or ""."""
        t = self.tracks.get(ident)
        return t.name if t is not None and t.name and not self.hides(t.name) else ""

    def certain(self, name):
        """Whether this face is theirs beyond doubt, by many views, so that not even they could talk her out of it. Whoever shakes their head as they
        say so may look a little less like themselves."""
        t = next((t for t in self.tracks.values() if t.name == name), None)
        return t is not None and t.against < 1 and t.sure

    def met(self):
        """[(name, head in the newest picture, when a view last agreed)] of everybody known, for ``StreamBody``."""
        at, people = self.shown[-1] if self.shown and self.clock() - self.shown[-1][0] < 1. else (0., ())
        return [(self.called(ident), head, self.tracks[ident].told) for ident, head in people if self.called(ident)]

    def of(self, seen):
        """For each face of an ``attention.Observation`` a name, "" while that is not sure, or None for somebody who is not in the gallery."""
        at, people = min(self.shown, key=lambda row: abs(row[0] - seen.received_at), default=(-math.inf, ()))
        out = []
        for c in seen.candidates:
            x, y = c.x + c.width / 2, c.y + c.height / 2
            there = [ident for ident, (x0, y0, x1, y1) in people if x0 < x < x1 and y0 < y < y1] if abs(at - seen.received_at) < SAME_S else []
            t = self.tracks.get(there[0]) if len(there) == 1 else None
            out.append("" if t is None else self.called(there[0]) or (None if t.nobody >= AGREE else ""))
        return out

    def status(self):
        """Counts for the operator. No name: this is written down."""
        took = np.array(self.took) * 1000 if self.took else np.zeros(1)
        return dict(enrolled=len(self.gallery.people), views=self.views, named=self.named, dropped=self.dropped, now=len(self.met()), fault=self.fault,
                    ms=dict(p50=round(float(np.median(took)), 1), p95=round(float(np.percentile(took, 95)), 1)))

    # Looking.

    def offer_frame(self, frame, *, received_at, sequence=None):
        self.frames.append((received_at, frame))

    def _look(self, now):
        """The eyes' newest picture. Returns the head to ask about now, as (track, picture, box), or None."""
        number, at, _, people = self.eyes.picture
        if not number or number == self.number:
            return None
        self.number, received = number, at + self.eyes.late
        here = [p for p in people if p.seen_at == at]
        self.shown.append((received, [(p.id, p.head) for p in here]))
        for p in here:
            t = self.tracks.setdefault(p.id, _Track(now))
            t.seen, t.size = now, p.head[3] - p.head[1]
        self.tracks = {ident: t for ident, t in self.tracks.items() if now - t.seen < GONE_S}
        frame = next((frame for got, frame in self.frames if abs(got - received) < .02), None)
        due = [p for p in here if now >= self.tracks[p.id].due and not any(q is not p and _covers(q, p) for q in here)]
        if frame is None or not due:
            return None
        p = min(due, key=lambda p: self.tracks[p.id].due)
        t = self.tracks[p.id]
        t.due = now + (SOON_S if t.against else THEN_S if t.name else SELDOM_S if t.nobody >= STRANGER else SOON_S)
        return p.id, frame, p.head

    async def run(self):
        loop, pool = asyncio.get_running_loop(), ThreadPoolExecutor(max_workers=1, thread_name_prefix="faces")
        try:
            while True:
                await asyncio.sleep(.04)
                if not self.awake():
                    self.tracks, self.number = {}, 0
                    self.frames.clear()
                    self.shown.clear()
                    continue
                if (ask := self._look(self.clock())) is None:
                    continue
                ident, frame, head = ask
                began = time.perf_counter()
                view = await loop.run_in_executor(pool, self.matcher, frame, head)
                self.took.append(time.perf_counter() - began)
                if view is not None and ident in self.tracks and self.awake():
                    self.see(self.clock(), ident, self.gallery.scores(view))
        except Exception as wrong:  # and she goes on without names
            self.fault, self.tracks = type(wrong).__name__, {}
            LOG.error("Loopy recognises nobody by the face any more (%s)", self.fault)
            await asyncio.Future()
        finally:
            await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)


def _covers(a, b):
    """Whether a head is so much over another that nobody can tell whose face is found there."""
    w, h = min(a.head[2], b.head[2]) - max(a.head[0], b.head[0]), min(a.head[3], b.head[3]) - max(a.head[1], b.head[1])
    return w > 0 and h > 0 and w * h > .25 * (b.head[2] - b.head[0]) * (b.head[3] - b.head[1])


if __name__ == "__main__":
    if sys.argv[1:] != ["fetch"]:
        sys.exit(__doc__)
    print(*fetch().values(), sep="\n")

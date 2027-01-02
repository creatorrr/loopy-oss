"""How Loopy looks for a thing: where it is likely to be first, and on to the next place while Robotics ER still looks at the last picture.

``Likely`` holds how likely the thing is to be in each direction, from what is remembered, what was said and where things usually are.
What has been looked at becomes unlikely, and the next view is the one that promises most for the way there. That alone makes the head go to a
remembered place first, then a little around it, and then through the rest of the room by what is likely and near, never from end to end.

``Seek`` is one search. It turns, stands still for a moment and turns on. Each picture is a question of its own (``er_glance``), and several
are open at once. One that shows the thing calls the head back. A stop ends the search with every question that is still open.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from loopy.motion.stream_body import NOD_S
from loopy.perception.keepsake import ROUGH, SAME_DEG
from loopy.perception.keepsake import STILL_DEG as APART_DEG
from loopy.perception.track import color_point
from loopy.perception.views import (
    HFOV,
    VFOV,
    cut,
    small,
    thing,
    whereabouts,
    words_of,
)
from loopy.prompts.play_functions import STILL
from loopy.providers.er_glance import Spot, Unanswered
from loopy.runtime.lookout import WHOLE, Hit
from loopy.runtime.runtime import Channel, Effect, Source

LOG = logging.getLogger("loopy.seek")
SEEK_S = 30.  # it gives up after this long
LONG_S = 7.  # and says a word of it when it takes so long
FIRST_S = .6  # with nothing to go by, it stays so long. The first answer comes a little later, but the head needs a moment to get going as well
LATE_S = .55  # so long after a command the head still stands where the one before has taken it, so it may be sent on as soon as it arrives
LINGER_S = .6  # and it stays so much longer where the thing may well be
PROBABLY, ANSWER_S = .4, 2.  # with a chance like this it stays for the answer, but no longer than that
STILL_DEG, STILL_S = .6, .16  # it stands still when it has moved less than this for so long
TURN_S = 4.  # a head that has not arrived by then takes its picture where it is
PITCHES = -10., -2., 7.  # of the head, for its views. The higher and the lower it looks, the less far it gets aside
SEEN_AT = 0.  # the height it looks at when somebody has only said how far aside
OLD = 5  # pictures from before that are asked about at once
FORGOTTEN_S = 60.  # and what one of them does not show counts for less the older it is
SOON_S = 4.  # what is found this much later counts for a third
ENOUGH = .05  # when the best view left shows no more than this of the room, it has looked everywhere
LOST = 3  # questions without an answer, and it says so
WHERE = re.compile(r"\b(on|by|near|in|under|behind|beside|at|with|inside|over|above|below)\b(.*)$")
DOWN = re.compile(r"\b(?:floor|ground|carpet|rug|under|below|desk|table)\b")
COVER = .04, .07  # half of what is painted over at least, as shares of the picture, for a thing whose size nobody knows
UP = re.compile(r"\b(?:ceiling|wall|shelf|shelves|above|top|hanging|high)\b")


def covered(jpeg, x, y, half):
    """The picture with one thing in it painted over with the colour around it, so that nobody can point at it."""
    import cv2

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    high, wide = image.shape[:2]
    (x0, x1), (y0, y1) = ([round(min(1., max(0., at + way)) * n) for way in (-by, by)] for at, by, n in zip((x, y), half, (wide, high), strict=True))
    left, top = max(0, x0 - 8), max(0, y0 - 8)
    part, rim = image[top:y1 + 8, left:x1 + 8], np.ones((min(high, y1 + 8) - top, min(wide, x1 + 8) - left), bool)
    rim[y0 - top:y1 - top, x0 - left:x1 - left] = False
    if rim.any():
        part[~rim] = np.median(part[rim], 0)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


class Likely:
    YAW, PITCH = np.arange(-110., 111., 5.), np.arange(-40., 46., 5.)
    SEES = .92  # of the things that are well in a picture
    TURN_DPS, NOD_DPS, STOP_S = 38., 30., .6  # how quickly the head gets anywhere, and what every stop costs

    def __init__(self):
        usual = np.interp(self.PITCH, (-35, -14, -5, 22, 40), (.1, .5, 1., 1., .2))[:, None] * np.interp(abs(self.YAW), (85, 110), (1., .5))
        self.first, self.looked, self.been = usual / usual.sum(), [], []

    def near(self, yaw, pitch, spread, weight):
        """It may be about there, so much likelier than in all the rest of the room together."""
        blob = np.exp(-.5 * (((self.YAW - yaw) / spread) ** 2 + ((self.PITCH[:, None] - pitch) / spread) ** 2))
        self.first = self.first + weight * blob / max(blob.sum(), 1e-9)

    def lean(self, share):
        """Some directions are likelier than others, given as a factor for each."""
        self.first = self.first * share

    def sees(self, yaw, pitch):
        """The chance that a picture taken there shows what is in each direction. At the edge a thing is cut off."""
        aside, up = abs(self.YAW - np.atleast_1d(yaw)[:, None]) / (HFOV / 2), abs(self.PITCH - np.atleast_1d(pitch)[:, None]) / (VFOV / 2)
        across, down = (np.interp(gap, (.78, 1.04), (1., 0.)) for gap in (aside, up))
        return self.SEES * down[:, :, None] * across[:, None, :]

    def look(self, view, share=1.):
        self.looked.append((view, share))

    def forget(self, view):
        """Nobody has said what that picture shows."""
        self.looked = [row for row in self.looked if row[0] is not view]

    @property
    def seen(self):
        """How sure it is of each direction that the thing is not there. To look twice from the same place shows nothing new."""
        return np.max([share * self.sees(view.yaw, view.pitch)[0] for view, share in self.looked] or [np.zeros(self.first.shape)], axis=0)

    def worth(self, yaws, pitches):
        """How much of what is likely each of these views would show for the first time. All the room is 1, before anybody knows anything."""
        return (self.first * np.maximum(0., self.sees(yaws, pitches) - self.seen)).sum((1, 2))

    def next(self, yaw, pitch, reach, rng=random):
        """(yaw, pitch, the chance that it is there) of the view to go to from here, or None when hardly anything is left. What comes sooner
        counts for more, and the two views after it count as well, so that it does not turn back and forth."""
        ways = np.array([(y, p) for p in PITCHES for y in np.linspace(-reach(p), reach(p), 13)])
        shows = self.sees(*ways.T)
        been = np.zeros(len(ways), bool)
        for y, p in self.been:  # the neck may have stopped short, and would again
            been |= (abs(ways[:, 0] - y) < 9) & (abs(ways[:, 1] - p) < 6)
        taste, plans = np.array([rng.uniform(.93, 1.07) for _ in ways]), [(0., 0., (yaw, pitch), self.seen, None)]
        for ahead in range(3):
            longer = []
            for value, at, (y, p), seen, first in plans:
                worth = np.where(been, 0., (self.first * np.maximum(0., shows - seen)).sum((1, 2)))
                if ahead == 0 and worth.max() < ENOUGH:
                    return None
                when = at + self.STOP_S + np.maximum(abs(ways[:, 0] - y) / self.TURN_DPS, abs(ways[:, 1] - p) / self.NOD_DPS)
                gains = value + taste * worth * np.exp(-when / SOON_S)
                longer += [(gains[k], when[k], ways[k], np.maximum(seen, shows[k]), first or (k, worth[k])) for k in np.argsort(-gains)[:4]]
            plans = sorted(longer, key=lambda plan: -plan[0])[:4]
        k, worth = plans[0][4]
        return *ways[k].tolist(), float(worth / self.first.sum())


@dataclass(eq=False)
class Seek:
    er: object  # the ``Embodied`` that it moves the head and follows the thing with
    subject: str
    scope: object
    live_utterance: str
    started: float
    side: int = 0  # 1 to look on the left, -1 on the right
    degrees: float | None = None
    but: tuple | None = None  # "no, the other one": yaw, pitch and half the size in a picture, or None, of the one that is not meant
    owner_request = "seek"
    phase: str = "first"
    since: float = 0.
    open: dict = field(default_factory=dict)  # the questions under way, each with its View
    answers: list = field(default_factory=list)
    views: list = field(default_factory=list)  # every picture it was looked for in
    trail: list = field(default_factory=list)  # where the head really was lately: (when, yaw, pitch)
    hit: Hit | None = None
    similar: Hit | None = None  # the same kind of thing, but not what was described
    lost: int = 0
    asks: int = 0
    went: list = field(default_factory=list)  # (when, yaw, pitch) where it went for nothing. What older pictures show there calls it back no more
    told: str | None = None  # what System 2 has heard of it
    looks: int = 0
    long: bool = False  # whether it has said that it takes a while

    def __post_init__(self):
        lookout, words = self.er.lookout, " ".join(self.subject.casefold().split())
        self.lookout, self.keepsake, self.rng, self.since = lookout, lookout.keepsake, random.Random(self.subject), self.started
        self.likely, self.goal, self.worth, self.now, self.refused, self.ends = Likely(), None, 0., None, None, self.started + SEEK_S
        self.was_seen, self.here, self.job = None, None, None  # where somebody saw it, the picture taken at this stop, and whoever takes it
        self.place = self.keepsake.place(self.subject, self.side, self.degrees, self.but)
        self.was, self.gone, self.hidden = self.place and (self.place.yaw, self.place.pitch), False, False
        likely, (noun, named) = self.likely, thing(self.subject)
        self.known = self.place is not None and named <= self.place.words  # surely that one. A mug that was found need not be the black one
        self.pointed = self.place is not None and self.place.sight is None  # only by the voice, which may call it what it likes
        if self.place is not None:
            likely.near(*self.was, 7., 6. * self.place.sure)
            likely.near(*self.was, 20., 1.2)  # and what was moved did not go far, as a rule
        elif self.side and self.degrees is not None:  # which way the head was turned when somebody saw it, somewhere in that picture
            self.was_seen = self.side * self.degrees, SEEN_AT
            likely.near(*self.was_seen, 17., 5.)
        elif self.side:
            likely.lean(np.where(likely.YAW * self.side > -10, 1., .15))
        for view in self.lookout.views.spoken_of(noun)[:2]:
            likely.near(view.yaw, view.pitch + 4, 16., 1.5)
        if where := WHERE.search(words):  # "on the chair"
            if at := self.keepsake.place(where[2]):
                likely.near(at.yaw, at.pitch, 12., 3.)
            for view in self.lookout.views.spoken_of(where[2])[:1]:
                likely.near(view.yaw, view.pitch, 16., 1.)
            if DOWN.search(where[0]):
                likely.lean(np.where(likely.PITCH > 2, 1., .3)[:, None])
            elif UP.search(where[0]):
                likely.lean(np.where(likely.PITCH < 4, 1., .3)[:, None])

    # What it does on every tick.

    def begin(self, now):
        """What is before the head now is asked about at once. A thing that Loopy knows by its looks and its place needs no question: it turns
        there and compares."""
        sight = self.place.sight if self.known else None
        if sight is not None:
            x0, y0, x1, y1 = sight.box
            self._go_to(now, Hit(None, Spot((x0, y0, x1, y1), self.place.name), sight, self.place.picture, *self.was))
            return
        view = self.now = self.lookout.latest()
        if view is not None:
            self.lookout.views.show(view)
            self.ask(view)
        if self.place is None:
            self._ask_the_old(now)
        there = self.was or self.was_seen
        if there is not None and self.place is None and (view is None or not view.shows(*there, 12.)) and self._turn_to(now, *there, "look"):
            self.worth, self.phase = 1., "turn"
        elif view is None or there is not None and not view.shows(*there, 12.):
            self.phase = "look"

    def _ask_the_old(self, now):
        """The pictures that there still are from before, all together. One that did not show it a moment ago does not show it now either."""
        kept = [v for v in self.lookout.views.kept.values() if v not in self.views and self.subject not in v.without]
        for _ in range(min(OLD, len(kept))):
            worth = self.likely.worth([v.yaw for v in kept], [v.pitch for v in kept])
            best = int(np.argmax(worth))
            if worth[best] < ENOUGH:
                break
            old = kept.pop(best)
            self.ask(old, math.exp(-(now - old.taken_at) / FORGOTTEN_S))

    def tick(self, now):
        er = self.er
        if (er.config.mode != "on" or not er.runtime.is_current(self.scope) or not er.motion.enabled  # once the body is lost, it is not taken up again
                or getattr(er.outputs, "last_primary_motion_at", -math.inf) >= self.started):
            return self.over("stopped")
        if now > self.ends:
            return self.over("not_found")
        if not self.long and now - self.started > LONG_S and self.told is None and self.lookout.quiet:
            self.long = True
            self.lookout.tell(dict(kind="find_object", thing=self.subject[:60], **STILL), self.scope, response=True)
        self.trail = [(t, pose[2], pose[1]) for t, pose in list(self.lookout.policy.measured_poses)[-24:]]
        while self.answers and self.phase not in ("back", "check", "nod", "follow"):
            self._hear(now, *self.answers.pop(0))
        if self.lost >= LOST:
            return self.over("gave_up")
        getattr(self, "_" + self.phase)(now)

    def _still(self, now, least=STILL_S):
        """Whether the head, as measured, has stood still for so long."""
        lately = [row for row in self.trail if now - row[0] <= least + .07]
        return (len(lately) > 1
                and max(max(r[k] for r in lately) - min(r[k] for r in lately) for k in (1, 2)) < STILL_DEG)

    def _first(self, now):
        if self.now not in self.open.values() or now - self.started > FIRST_S:
            self.phase = "look"

    def _look(self, now):
        at = self.trail[-1]
        stop = self.likely.next(at[1], at[2], self.lookout.reach, self.rng)
        if stop is None:
            self.phase = "wait"
        elif self._turn_to(now, stop[0], stop[1], "look"):
            self.worth, self.phase = stop[2], "turn"

    def _turn(self, now):
        if self.lookout.there(*self.goal) or now - self.since > TURN_S:
            coming = SimpleNamespace(yaw=self.goal[0], pitch=self.goal[1])  # until the picture is there, this stands for it
            self.likely.look(coming)
            self.likely.been.append(self.goal)
            self.here = None
            self.phase, self.leave_at = "stay", now + LINGER_S * min(1., 1.5 * self.worth) * self.rng.uniform(.6, 1.2)
            self.job = self.lookout.take(now, lambda view: self._looked(coming, view), too=True)

    def _stay(self, now):
        if self.worth > PROBABLY and (self.here is None or self.here in self.open.values()) and now - self.leave_at < ANSWER_S:
            return  # it is most likely here, and to turn away and back takes longer than the answer
        if now >= self.leave_at and (self._still(now, .07) or now - self.leave_at > .5):
            if self.job is not None:
                self.lookout.stills.leave(self.job, now + LATE_S)
            self.job, self.told, self.phase = None, None, "look"  # what has been told of is not there after all

    def _wait(self, now):
        """It has looked everywhere, and the last answers are still to come."""
        if self.open or self.lookout.stills.jobs:
            return
        if self.similar is not None:
            similar, self.similar = self.similar, None
            self._go_to(now, similar)
        else:
            self.over("not_found" if self.asks > self.lost else "gave_up")

    def _back(self, now):
        if self.lookout.there(*self.goal) and self._still(now, .07) or now - self.since > TURN_S:
            self.phase, self.since = "check", now
            self.lookout.take(now - .07, self._there, too=True)

    def _check(self, now):
        if now - self.since > 6.:  # the camera has stopped
            self.over("gave_up")

    def _follow(self, now):
        """The tracker takes it up (``Embodied._admit_track``), or cannot. Then the head just looks at it."""
        if self.er._deferred is None or now - self.since > 2.:
            if getattr(self.lookout.policy.stream, "keeps_looking", False):
                self.er._release_held()
                self.lookout.policy.stream.watch_there(now, self.subject, self.hit.yaw, self.hit.pitch)
                self.found(now)
            elif self._turn_to(now, self.hit.yaw, self.hit.pitch, "found"):
                self.found(now)

    # The head.

    def _turn_to(self, now, yaw, pitch, why):
        er, (yaw, pitch) = self.er, map(float, self.lookout.aim(yaw, pitch))
        if (yaw, pitch) == self.goal and er._held is not None and er.runtime.permits(er._held):
            return True  # it is on its way there
        self.lookout.policy.stream.pleased = why == "found" and self.told is not None
        er._release_held()
        effect = Effect(f"seek:{self.started}:{self.looks}", self.scope, Source.EMBODIED, Channel.MOTION, "look_at", now + 7, start_before=now + 1)
        if not er.outputs.look_at(effect, yaw, pitch, ttl=6.).startswith("Queued"):
            self.refused = self.refused or now
            if now - self.refused > 3.:
                self.over("stopped")
            return False
        self.refused = None
        er._held, self.goal, self.since, self.looks = effect, (yaw, pitch), now, self.looks + 1
        er.trace.emit("search_look", yaw=round(yaw, 2), pitch=round(pitch, 2), why=why)
        return True

    # The questions.

    def ask(self, view, share=1.):
        """One more picture to ask about. Until the answer is there it counts as looked at."""
        self.asks += 1
        self.views.append(view)
        self.likely.look(view, share)
        task = asyncio.get_running_loop().create_task(self._question(view))
        self.open[task] = view
        task.add_done_callback(lambda task: self.open.pop(task, None))

    def _looked(self, coming, view):
        if self.er._search is not self:
            return
        self.likely.forget(coming)
        if view is None:
            return
        self.er._ingest_frame(self.er.clock())
        self.here = view
        self.ask(view)

    async def _question(self, view):
        hit = "lost"
        try:
            picture = await asyncio.to_thread(cut, view.jpeg, WHOLE)
            if self.but is not None and (spot := self.lookout.calibration.spot(view.pose, *self.but[:2])) is not None:
                off = self._off(view)
                half = tuple(size + off / view_deg for size, view_deg in zip(self.but[2] or COVER, (HFOV, VFOV), strict=True))
                picture = await asyncio.to_thread(covered, picture, *spot, half)
            for _ in range(2):
                if self.er.budget.exhausted:
                    break
                try:
                    spot = await self.er.glances.where(self.subject, picture)
                    hit = spot and await asyncio.to_thread(self._remember, view, spot)
                    break
                except Unanswered as wrong:
                    self.er.trace.emit("search_unanswered", reason=str(wrong))
        except Exception as wrong:  # noqa: BLE001 - a search must not end the host
            LOG.error("A question of the search failed (%s)", type(wrong).__name__)
        self.answers.append((view, hit))

    def _remember(self, view, spot):
        """What this picture has of it, or None when its colour is another one than was asked for."""
        if spot.exact and color_point(view.jpeg, self.subject, 1000 * spot.x, 1000 * spot.y, dim=True) is None:
            return None
        return Hit.of(view, spot, self.lookout.calibration)

    def _hear(self, now, view, hit):
        self.er.trace.emit("search_answer", yaw=round(view.yaw, 1), pitch=round(view.pitch, 1), age=round(now - view.taken_at, 1),
                           answer=hit if hit in (None, "lost") else "exact" if hit.spot.exact else "similar")
        if hit == "lost":
            self.lost += 1
            self.likely.forget(view)
            self.views.remove(view)
            self.phase = "look" if self.phase == "wait" else self.phase
        elif hit is None:
            if self.but is None:
                view.without.add(self.subject)
            if self.place is not None and not self.gone and view.taken_at > self.started - 1.5 and self._shows(view, *self.was):
                self.gone = True
                if self.hidden:  # it may stand behind somebody
                    self.place.sure = min(self.place.sure, ROUGH)
                else:
                    self.place.lose()
                self._ask_the_old(now)
            if self.was_seen is not None and self._shows(view, *self.was_seen):
                self.was_seen = None
                if self.similar is not None and self.similar.spot.exact:
                    self._go_to(now, self.similar)
        elif self._passed(view, hit):
            self.er.trace.emit("search_passed", yaw=round(hit.yaw, 1), pitch=round(hit.pitch, 1))
        else:
            self.er.trace.emit("search_hit", yaw=round(hit.yaw, 1), pitch=round(hit.pitch, 1))
            if hit.spot.exact and self.was_seen is not None and abs(hit.yaw - self.was_seen[0]) > HFOV / 2 + SAME_DEG:
                self.similar = hit  # somebody has seen it in quite another direction, so that is looked at first
            elif hit.spot.exact or self.pointed and max(abs(hit.yaw - self.was[0]), abs(hit.pitch - self.was[1])) < SAME_DEG:
                self._go_to(now, hit)
            elif self.similar is None and thing(self.subject)[0] in words_of(hit.spot.label):
                self.similar = hit  # another mug than the red one. If nothing better turns up, that is worth telling

    def _passed(self, view, hit):
        """Whether that is of no use: it is the one that is not meant, or the picture is from before Loopy went there and did not find it, or from
        before somebody may have moved Loopy, which nobody knows yet."""
        if self.lookout.landmarks.doubtful and view.taken_at < self.lookout.doubted:
            self.likely.forget(view)
            return True

        def near(yaw, pitch, aside=SAME_DEG, up=SAME_DEG):
            return abs(hit.yaw - yaw) < aside and abs(hit.pitch - pitch) < up
        if self.but is not None:  # two of a kind hardly stand nearer than one is wide, and what sticks out above or below is the rest of it
            wide, high = (1.4 * size * view_deg for size, view_deg in zip(self.but[2] or (0., 0.), (HFOV, VFOV), strict=True))
            if near(*self.but[:2], self._off(view) + max(APART_DEG, wide), self._off(view) + max(SAME_DEG, high)):
                return True
        return any(view.taken_at < at and near(*there) for at, *there in self.went)

    def _off(self, view):
        """By how many degrees the one that is not meant may seem to be elsewhere in this picture, since nobody knows how far away it is."""
        return .05 * abs(view.yaw - self.but[0])

    def _go_to(self, now, hit):
        self.hit = hit
        if hit.view is not None and hit.view.taken_at > self.started - 1.5 and self.told is None:
            self._tell("found")  # there it is, and before the voice can say so the head is on its way
        if self._turn_to(now, hit.yaw, hit.pitch, "found"):
            self.phase = "back"

    def _shows(self, view, yaw, pitch):
        spot = self.lookout.calibration.spot(view.pose, yaw, pitch)
        return spot is not None and .1 < spot[0] < .9 and .1 < spot[1] < .9

    # Back where one of the pictures showed it.

    def _there(self, view):
        if self.er._search is not self or self.phase != "check":
            return
        if view is None:
            return self.over("gave_up")
        self.er._ingest_frame(self.er.clock())
        task = asyncio.get_running_loop().create_task(self._compare(view))
        self.open[task] = view
        task.add_done_callback(lambda task: self.open.pop(task, None))

    async def _compare(self, view):
        """Is it still there? Its own picture says so at once, and otherwise Robotics ER is asked again."""
        import cv2

        hit, there = self.hit, self.lookout.calibration

        def look():
            spot = there.spot(view.pose, hit.yaw, hit.pitch)
            if spot is None:
                return None, 0., 0., 0.
            return hit.sight.find(small(cv2.imdecode(np.frombuffer(view.jpeg, np.uint8), cv2.IMREAD_COLOR)), *spot)
        same, x, y, _ = await asyncio.to_thread(look)
        if self.er._search is not self:
            return
        if same:
            box = hit.spot.box
            half = (box[2] - box[0]) / 2, (box[3] - box[1]) / 2
            spot = type(hit.spot)((max(0., x - half[0]), max(0., y - half[1]), min(1., x + half[0]), min(1., y + half[1])), hit.spot.label, hit.spot.held, hit.spot.exact)
            self.hit = await asyncio.to_thread(Hit.of, view, spot, there)
            if self.er._search is self:
                self.phase, self.since = "nod", self.er.clock()
                self.lookout.policy.stream.nod_at_it(self.since)
                if self.told is None:
                    self._tell("found")
            return
        # It does not look like that. Robotics ER sees better and is asked. The head only waits for that when it may well be there.
        doubtful = same is None or hit.view is not None
        if same is not None or self.hidden:  # if somebody stood before it, an older picture may call it back once
            self.went.append((view.taken_at, hit.yaw, hit.pitch))
        self.hidden = same is None
        self.hit, self.phase = None, "stay" if doubtful else "look"
        self.here, self.worth, self.leave_at = view, 1., self.er.clock()
        self.ask(view)
        if not doubtful:
            self.told = None
            self._ask_the_old(self.er.clock())

    def anew(self, now, by):
        """Somebody has turned Loopy by so many degrees to its left meanwhile, or has put it somewhere else (None). What it was shown until then is
        in another direction now, so the search begins again, and no answer to an older picture counts."""
        if self.phase in ("nod", "follow"):
            return
        for task in list(self.open):
            task.cancel()
        self.lookout.stills.release()
        said, but = self.side and self.degrees is not None and by is not None, self.but and by is not None
        at = self.side * self.degrees - by if said else 0.
        again = Seek(self.er, self.subject, self.scope, self.live_utterance, now, (1 if at > 0 else -1) if said else 0, abs(at) if said else None,
                     (self.but[0] - by, *self.but[1:]) if but else None)
        again.told, again.ends, self.er._search = self.told, self.ends, again
        again.begin(now)

    def _nod(self, now):
        if now - self.since >= NOD_S:
            self.phase, self.since = "follow", now
            self.er.point_at(self.subject, self.hit.view, self.hit.spot.x, self.hit.spot.y)

    # The end.

    def found(self, now):
        """There it is. Returns the ``keepsake.Thing``."""
        hit = self.hit
        name = self.subject if hit.spot.exact or self.pointed else hit.spot.label  # the blue mug is no red one because nobody found that
        kept = self.keepsake.found(now, name, hit.yaw, hit.pitch, names=thing(hit.spot.label)[1], sight=hit.sight, picture=hit.picture,
                                   reach=SAME_DEG if self.but is None else APART_DEG)
        if kept is not None and hit.spot.held:
            kept.lose(was=False)
        self.over("found")
        return kept

    def over(self, status):
        er, self.er._search = self.er, None
        for task in list(self.open):
            task.cancel()
        er.trace.emit("search_end", reason=status, label=self.subject, asks=self.asks, seconds=round(er.clock() - self.started, 1))
        self.lookout.stills.release(1.2)
        if status != "found":
            er._release_held()
        if self.told is None or status in ("not_found", "gave_up"):
            self._tell(status)

    def _tell(self, status):
        """The receipt for System 2. A thing that was found and is gone when the head comes back needs a second one."""
        out = dict(kind="find_object", thing=self.subject[:60], status=status)
        if status == "found":
            yaw, pitch = self.hit.yaw, self.hit.pitch
            out["where"] = whereabouts(yaw, pitch)
            if not self.hit.spot.exact:
                out["not_quite"] = f"Nothing fits exactly. This is a {self.hit.spot.label}"
            if self.known and max(abs(self.was[0] - yaw), abs(self.was[1] - pitch)) > 15:
                out["it_was"] = whereabouts(*self.was)
        else:
            if self.gone and self.known:
                out["not_to_be_seen" if self.hidden else "not_any_more"] = whereabouts(*self.was)
            if self.but is not None:
                out["only_one"] = whereabouts(*self.but[:2])
            if status == "gave_up":
                out["reason"] = "the search stopped working, so nobody knows where it is"
            if status == "not_found":
                out["looked"] = list(dict.fromkeys(v.words for v in sorted(self.views, key=lambda v: -v.yaw)))[:8]
                out["cannot_see"] = "behind you, or what something hides"
        self.told = status
        self.lookout.tell(out, self.scope, response=status != "stopped")

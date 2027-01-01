"""Looking around, for Play: what System 2 asks for, the sharp pictures, the memory of where they were taken, and what System 2 is told.

Whenever the head rests somewhere, the lookout also sees whether the things are where they were (``keepsake``) and whether Loopy itself is
(``footing``), and may keep the picture as one of the room (``perception.room``). No service is asked for that.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from loopy.contracts.wall import short, wall
from loopy.motion.look_around import BLIND, Sweep, arrived, reach, stops, within
from loopy.perception.footing import STAYS_DEG, Balance, Landmarks, points
from loopy.perception.keepsake import SNAP, Keepsake
from loopy.perception.keepsake import cut as snap
from loopy.perception.room import Still
from loopy.perception.views import (
    HFOV,
    VFOV,
    Sight,
    Stills,
    View,
    Views,
    covered,
    cut,
    small,
    thing,
    whereabouts,
)
from loopy.providers.er_glance import Unanswered
from loopy.providers.gpt_context import encode

LOG = logging.getLogger("loopy.lookout")
WHOLE = 0., 0., 1., 1.
LOOK_S = .7  # between two looks at whether everything is where it was
HOME_S = 60.  # and between two times that the pictures of her home are written down

STILL_S, STILL_DEG = .12, 1.2  # a picture is worth keeping when the head turned less than this around its exposure
LAST_S = 1.2  # the voice model keeps the last picture this long, since it only samples what it is sent
SENT_S = .4   # and has it by then
OLD_S = .5    # so long after the link has stood still a picture may be older than it seems
SHORT_DEG = 15.  # far aside her head comes up to 9 degrees less far than it is sent. More than this and something is in its way
KNOWS_S = 12.  # once she stands again the pictures have so long to say how, before the voice is told what is known
AROUND_S, FACE_M = 5., .9  # who was seen so long before or after a picture is taken to be in it, since whoever bends down is not gone, and a face alone to be so far away


def side(yaw):
    return "straight ahead" if abs(yaw) < 3 else f"{abs(yaw):.0f} degrees {'left' if yaw > 0 else 'right'}"


def report(views, missed=(), reason="finished", unsent=()):
    """What System 2 may say about a look around, and what it may not: only what it was given counts as seen. It has to fit into one message."""
    out = dict(kind="looked_around", status="finished" if reason == "finished" else "stopped early: " + reason[:60],
               pictures="; ".join(v.words.replace(" degrees", "") for v in views) if len(views) < 9 else len(views))
    if missed:
        out["no_picture"] = "; ".join(whereabouts(s.yaw, s.pitch) for s in missed[:3])
    if unsent:
        out["never_reached_you"] = "; ".join(v.words for v in unsent[:3])
    if views:
        spans = covered(views)
        out["covers"] = " and ".join(f"from {side(left)} to {side(right)}" for left, right in spans)
        out["height"] = f"{max(v.pitch * -1 for v in views) + VFOV / 2:.0f} degrees up to {max(v.pitch for v in views) + VFOV / 2:.0f} down"
        share = sum(left - right for left, right in spans) / 360
        out["not_seen"] = f"the other {100 - 100 * share:.0f}% of the way round" + ", behind you" * (reason == "finished")
    return out


@dataclass(eq=False)
class Hit:
    """A picture that shows a thing, how it looks there, and its direction in the room."""

    view: View
    spot: object  # an ``er_glance.Spot``
    sight: Sight
    picture: np.ndarray
    yaw: float
    pitch: float

    @classmethod
    def of(cls, view, spot, calibration):
        import cv2

        frame = cv2.imdecode(np.frombuffer(view.jpeg, np.uint8), cv2.IMREAD_COLOR)
        high, wide = frame.shape[:2]
        half = max(.12, .75 * (spot.box[2] - spot.box[0])) * wide
        part = spot.x * wide - half, spot.y * high - half, spot.x * wide + half, spot.y * high + half
        return cls(view, spot, Sight(small(frame), spot.box, view.pose), snap(frame, *part, SNAP),
                   *calibration.settle(view.pose, *calibration.gaze(view.pose, 1000 * spot.y, 1000 * spot.x)))


class Lookout:
    """One for each body that streams. Call everything from the writer's loop."""

    def __init__(self, host, policy, keepsake=None):
        self.host, self.policy, self.clock = host, policy, host.clock
        self.keepsake = keepsake or Keepsake()  # which knows where things are. Without one that the voice is told of, it has its own
        self.calibration = getattr(policy, "camera_geometry", None)  # with the focal lengths that were measured
        self.views = Views(host.clock)
        self.stills = Stills(host.hub, policy.exposure, host.clock)
        self.landmarks, self.balance = Landmarks(), Balance()
        self.study, self.next, self.checks = None, -math.inf, set()  # the look that goes on, when the next is due, and questions about what the voice has chosen
        self.doubted = -math.inf  # when Loopy may have been moved last
        self.handled = None  # when she last felt that, or was told of it
        self.still, self.era = None, 0  # a picture that may be one of the room once the eyes have looked at it, and how often the room was forgotten
        self.serial = itertools.count(1)
        self.home_era = 0  # and how often her home was, when that picture was taken
        self.home_kept = -math.inf  # when the pictures of her home were written down last
        self.given = set()  # the numbers of the sharp pictures that the voice model has been sent
        self.carried, self.landed = None, None  # every turn that the pictures have told of since somebody took her in their hands, and when she stood again

    def anew(self, wakes=False):
        """Loopy falls asleep or wakes up: nothing that it was shown before counts, and none of it is kept. Things keep their names, and their
        places only if the room proves to be as it was."""
        self.forget()
        if wakes and self.home is not None:
            self.home.wake(wall().timestamp())
        if wakes and self.room is not None and self.room.wake():
            self.landmarks = Landmarks()  # nor are the points kept that she has seen since the room was to be forgotten
        self.doubt()
        self.keep(now=True)

    @property
    def room(self):
        """The pictures of the room, or None where nobody wants any."""
        return self.keepsake.room

    @property
    def home(self):
        """What she remembers of the places she stands at, over days, or None."""
        return self.keepsake.home

    def remember(self):
        """What is on the disk of the room that she stood in when Play ended. Whether she still does is for the first looks to say."""
        if looks := self.room.load():
            self.landmarks.looks = looks
            self.doubt()

    def keep(self, now=False, wait=False):
        """Write down the room if that is due. ``wait`` is for the end of Play."""
        if self.home is not None and (now or self.clock() - self.home_kept > HOME_S):
            self.home_kept = self.clock()
            self._write_home() if wait else asyncio.get_running_loop().run_in_executor(None, self._write_home)
        if self.room is None or not (self.room.due() or now and self.room.checked != self.room.saved) or (record := self.room.record(self.landmarks.looks)) is None:
            return
        def write():
            try:
                self.room.write(record)
            except OSError as wrong:
                LOG.error("The pictures of the room cannot be kept (%s)", type(wrong).__name__)
        if wait:
            write()
        else:
            asyncio.get_running_loop().run_in_executor(None, write)

    def _write_home(self):
        try:
            self.home.save()
        except OSError as wrong:
            LOG.error("The pictures of her home cannot be kept (%s)", type(wrong).__name__)

    def forget(self):
        """Let go of every picture but those of the room."""
        self.still = None
        self.stills.release()
        self.given.clear()
        self.views.forget()
        for check in self.checks:
            check.cancel()

    def reach(self, pitch):
        return reach(self.policy.stream.stream, pitch)

    def sweep(self, args):
        """The look around that System 2 asked for, or the look to where everybody is in a picture (``runtime.album``)."""
        if "at" in args:
            return self.host.album.pose
        scope, pace = self.host.runtime.snapshot.scope, args.get("pace", "normal")
        where = self.policy.stream.near(stops(self.reach, part=args.get("part", "all"), also=args.get("also"), pace=pace, start=self.host.motion.pose.yaw))

        def say(sweep):
            sent, unsent = ([v for v in sweep.views if (v.sequence in self.given) is had] for had in (True, False))
            self.tell(report(sent, sweep.missed, sweep.outcome, unsent), scope, response=sweep.outcome in ("finished", BLIND))

        def ended(sweep):
            self.stills.release(LAST_S)
            if sweep.views and sweep.views[-1].sequence not in self.given:  # it is on its way
                asyncio.get_running_loop().call_later(SENT_S, say, sweep)
            else:
                say(sweep)

        return Sweep(where, self.take, self.there, pace=pace, ended=ended)

    def within(self, yaw, pitch):
        return within(self.policy.stream.stream, yaw, pitch)

    def aim(self, yaw, pitch):
        """Where to turn the head for something out there. Far aside it gets only at some heights, so it may have to look over it or below it."""
        ways = [within(self.policy.stream.stream, yaw, p) for p in (pitch, -10., -6., -2., 2., 6.)]
        return min(ways, key=lambda way: max(abs(way[0] - yaw) / HFOV, abs(way[1] - pitch) / VFOV))

    def there(self, yaw, pitch):
        return arrived(self.host.motion, yaw, pitch)

    def take(self, since, done, *, too=False):
        """One sharp picture of what is before the head from ``since`` on, for the voice model and everybody else. See ``Stills.want``."""
        def got(view):
            if view is not None:
                self.views.show(view)
            done(view)
        return self.stills.want(since, got, too=too)

    def latest(self):
        """What the head sees now, as a View, unless it has moved in the last picture."""
        frame = self.host.hub.video_snapshot(max_age=1.2)
        return frame and self._view(frame, *self._pose_of(frame))

    @staticmethod
    def _pose_of(frame):
        """Where the head was for a ``VideoObservation``, if that was measured, and the size of the picture."""
        return frame.pose.values if frame.pose is not None and frame.pose.provenance != "commanded_target" else None, frame.source_size or (1280, 720)

    def turned(self, turn, request, ends=False):
        """A turn by so many degrees, or as far as it goes, is over. System 2 hears how far it went, and sees what is there now. ``ends`` is
        whether that was the end of her range. She says what she is told, so it must not be said where there is room for more."""
        scope, way = self.host.runtime.snapshot.scope, request["movement"].removeprefix("look_")
        short = abs(turn.degrees) - abs(turn.moved)

        def done(view):
            self.stills.release(LAST_S)
            asked = request.get("degrees")
            content = dict(kind="turned", way=way, asked_deg=asked or "as far as you can", measured_deg=round(abs(turn.moved), 1))
            if short > SHORT_DEG:
                content["reason"] = "your head was sent farther and has not got there"
            elif ends or asked and abs(turn.moved) < asked - 2:  # the neck has little room while the torso is still on its way
                content["reason"] = "that is as far as you can turn" if ends or turn.field == "pitch" else "there was no room for more at once, so ask again for the rest"
            if view is not None:
                content["camera_now"] = view.words
            self.tell(content, scope, response=False)

        self.take(self.clock(), done)

    def shown(self, frame):
        """The voice model has been sent this picture. One with a strip is remembered already."""
        if frame.context:
            self.given.add(frame.sequence)
        else:
            self._remember(frame, *self._pose_of(frame))

    def asked(self, frame):
        """Robotics ER has been asked about this ``fusion.Frame``."""
        self._remember(frame, frame.pose if frame.pose_provenance != "commanded_target" else None, (frame.width, frame.height))

    def _remember(self, frame, there, size):
        if (view := self._view(frame, there, size)) is not None:
            self.views.show(view)

    def _view(self, frame, there, size):
        at, pose = self.policy.exposure(frame.captured_at)
        there = there or pose
        if there is None or not self._rests(frame.captured_at):
            return None  # it is blurred, or nobody knows of what it is
        return View(frame.sequence, at, frame.captured_at, tuple(there), frame.jpeg, size)

    # What nobody asks for.

    def offer_frame(self, frame, *, received_at, sequence):
        """A camera consumer. Whoever wants a sharp picture has it first."""
        self.stills.offer_frame(frame, received_at=received_at, sequence=sequence)
        now = self.clock()
        self._develop(now)
        if now < self.next or self.calibration is None or self.study is not None and not self.study.done() or not self.policy.active():
            return
        at, pose = self.policy.exposure(received_at)
        if pose is None or at < self.doubted or not self._rests(received_at):
            return
        self.next = now + LOOK_S
        if self.room is not None and self.room.era != self.era:  # by what she would know it again is a part of it
            self.landmarks, self.era = Landmarks(), self.room.era
        self.study = asyncio.get_running_loop().create_task(self._look(now, at, frame, tuple(pose)))

    def _rests(self, received_at):
        """Whether the head hardly turned around that exposure."""
        around = [self.policy.exposure(received_at + s)[1] for s in (-STILL_S, STILL_S)]
        return (None not in around and not 0 <= received_at - self.stills.stood < OLD_S
                and max(abs(a - b) for a, b in zip(*(p[1:3] for p in around), strict=True)) <= STILL_DEG)

    async def _look(self, now, at, frame, pose):
        marks, before, home, then = self.landmarks.copy(), (self.doubted, self.era), self.home, (wall() - timedelta(seconds=self.clock() - at)).timestamp()
        era = home.era if home is not None else 0

        def study():
            seen, spots = self.keepsake.compare(pose, small(frame), self.calibration), points(frame, pose, self.calibration)
            if home is not None:
                home.see(spots, pose[2], then, era)
            return seen, marks.see(now, spots, pose[2])
        try:
            seen, news = await asyncio.to_thread(study)
        except Exception as wrong:  # noqa: BLE001 - it is a convenience, and nothing waits for it
            LOG.error("Loopy cannot tell any more whether things are where they were (%s)", type(wrong).__name__)
            self.next = math.inf
            return
        if before != (self.doubted, self.room.era if self.room is not None else 0):  # meanwhile somebody has moved her, or the room is to be forgotten
            if home is not None:
                home.doubt()
            return
        self.landmarks = marks
        if news is not None:
            self._stands(*news)
        elif not marks.doubtful:
            self.keepsake.compared(now, seen)
        if marks.sure and self.room is not None:
            self.room.confirm(wall() - timedelta(seconds=self.clock() - at))
            self.still, self.home_era = (at, frame, pose, self._people()), era
            self.keep()

    def _people(self):
        """(when, bearing, metres) of everybody whom the eyes or the face tracker have seen lately."""
        eyes = self.policy.stream and self.policy.stream.eyes
        seen = [(p.seen_at, p.bearing, p.distance) for p in eyes.picture[3]] if eyes is not None else []
        return seen + [(p.seen, p.yaw, FACE_M) for p in self.keepsake.people]

    def _develop(self, now):
        """The picture of the last look is one of the room as soon as the eyes have looked at one that was taken after it, and without whoever was
        there about that time. Where no eyes tell of people there are no pictures of the room."""
        eyes = self.policy.stream and self.policy.stream.eyes
        if self.still is None or self.room is None or eyes is None or eyes.fault is not None or eyes.picture[1] < self.still[0]:
            return
        (at, frame, pose, people), self.still = self.still, None
        there = [(bearing, metres) for when, bearing, metres in (*people, *self._people()) if abs(when - at) < AROUND_S]
        screens = [(bearing, FACE_M) for bearing, _ in eyes.on_screen(now)] if self.home is not None and hasattr(eyes, "on_screen") else []  # who is nobody in the room, but somebody all the same
        taken, before, era = wall() - timedelta(seconds=now - at), (self.doubted, self.room.era), self.home_era

        async def cut_out():
            still = await asyncio.to_thread(Still.of, frame, pose, there, taken)
            if still is not None and before == (self.doubted, self.room.era):
                self.room.take(still)
            if self.home is not None and before == (self.doubted, self.room.era):
                await asyncio.to_thread(self.home.look, frame, pose, [*there, *screens], self.calibration, taken.timestamp(), era)
        task = asyncio.get_running_loop().create_task(cut_out())
        self.checks.add(task)
        task.add_done_callback(self.checks.discard)

    def feel(self, now, reading):
        """The motion sensor's reading, or None from a robot that has none."""
        if reading is None:
            return
        pose, body = self.policy.read_pose(), getattr(self.policy, "stream", None)
        hands = getattr(body, "hands", None)
        if hands is not None:
            hands.feel(now, reading)
        if self.balance.feel(now, reading, float(pose.yaw), float(pose.z), float(pose.body)):
            LOG.info("Somebody may have moved Loopy")
            self.handled = wall()
            self.views.forget()
            self.doubt()
            if hands is not None:
                body.moved(now)
        elif hands is not None:
            body.handle(now)
        if self.landed is not None and (not self.landmarks.doubtful or now - self.landed > KNOWS_S):
            self._tell_where(now)

    def held(self, now, held):
        """Somebody has taken her in their hands, or she stands again. The voice is told of each once, and not of every turn meanwhile."""
        if held:
            if self.carried is None:
                self.carried = []
                self.tell(dict(kind="held", what="You are in somebody's hands.", note="Your body keeps still for them, and only your head looks about a little. You stand again when you are told so."),
                          self.host.runtime.snapshot.scope, response=False)
            self.landed = None
        elif self.carried is not None:
            self.landed = now  # where that is the next pictures tell

    def _tell_where(self, now):
        turns, self.carried, self.landed = self.carried, None, None
        net = None if None in turns else float((sum(turns) + 180.) % 360. - 180.)
        where = ("somewhere else than before" if net is None else "facing the way you did before" if abs(net) < STAYS_DEG else
                 f"turned about {5 * max(1, round(abs(net) / 5))} degrees to your {'left' if net > 0 else 'right'}")
        also = {} if net is not None and abs(net) < STAYS_DEG else dict(note="Whatever you saw is in another direction now than you remember.")
        self.tell(dict(kind="moved", what=f"You are out of their hands and stand again, {where}.", **also), self.host.runtime.snapshot.scope, response=False)

    def doubt(self):
        """Nobody knows whether Loopy stands where it stood. Until the room says so, no place counts."""
        self.doubted, self.still = self.clock(), None
        if self.room is not None:
            self.room.doubt()
        if self.home is not None:
            self.home.doubt()
        self.keepsake.uncertain()
        self.landmarks.doubt()
        if not self.landmarks.doubtful:  # there is nothing to tell it by
            self.keepsake.let_go()

    def _stands(self, by, since):
        """The room has said whether Loopy was turned, and by how much."""
        if by == 0.:
            return self.keepsake.turned(0.)
        if self.home is not None:  # which finds out by itself where she is now
            self.home.doubt()
        self.keepsake.uncertain(since)
        if self.room is not None:
            self.room.turned(by)
        self.views.forget()
        if (eyes := self.policy.stream and self.policy.stream.eyes) is not None and hasattr(eyes, "moved"):
            eyes.moved()
        if getattr(self.policy.stream, "watched", None) is not None:
            self.policy.stream.turned(by)
        if by is None:
            self.keepsake.let_go()
        else:
            self.keepsake.turned(by)
        for check in self.checks:  # they are about pictures from before
            check.cancel()
        embodied = getattr(self.host, "embodied", None)
        if getattr(embodied, "seeking", False):
            embodied._search.anew(self.clock(), by)
        how = "moved you" if by is None else f"turned you about {5 * round(abs(by) / 5)} degrees to your {'left' if by > 0 else 'right'}"
        LOG.info("Somebody has %s", how.replace("your", "its").replace("you", "Loopy"))
        if self.carried is not None:
            self.carried.append(by)
            return
        self.tell(dict(kind="moved", what=f"Somebody has {how}{self._while_she_slept()}.", note="Whatever you saw is in another direction now than you remember."),
                  self.host.runtime.snapshot.scope, response=False)
        self.handled = wall()

    def _while_she_slept(self):
        """Since when, if that was in her sleep: no picture since then has found the room as it was, so whoever is there now need not have done it. Once the sensor has
        felt a move, or the pictures have told of one, the next is no longer put down to the night. The pictures always tell later than the sensor."""
        woke, stood = getattr(self.host.runtime, "woke_at", None), self.room and self.room.checked
        return f" since {short(stood)}, most likely while you were asleep" if woke and stood and stood < woke and not (self.handled and self.handled > woke) else ""

    def chosen(self, name, frames):
        """The voice has picked a thing and pointed at it roughly. Robotics ER says where it is in the picture that it was picked in, or in the
        next of these, and nobody waits for that."""
        glances = getattr(getattr(self.host, "embodied", None), "glances", None)
        views = [view for f in frames if (view := self._view(f, *self._pose_of(f))) is not None]
        if glances is None or self.calibration is None or not views or self.host.embodied.budget.exhausted:
            return
        task = asyncio.get_running_loop().create_task(self._place(name, views, glances))
        self.checks.add(task)
        task.add_done_callback(self.checks.discard)

    async def _place(self, name, views, glances):
        try:
            for view in views:
                spot = await glances.where(name, await asyncio.to_thread(cut, view.jpeg, WHOLE))
                if spot is None or not spot.exact:  # the like of it is not what was picked
                    continue
                hit = await asyncio.to_thread(Hit.of, view, spot, self.calibration)
                kept = self.keepsake.found(self.clock(), name, hit.yaw, hit.pitch, names=thing(spot.label)[1], sight=hit.sight, picture=hit.picture)
                if kept is not None and spot.held:
                    kept.lose(was=False)
                return
        except Unanswered:
            pass  # the voice's own guess has to do

    def heard(self, kind, text):
        if kind in ("user_text", "assistant_text") and isinstance(text, str):
            self.views.hear(kind, text)

    @property
    def quiet(self):
        """Whether neither the voice nor anybody else is speaking."""
        return getattr(self.host.provider, "silent", False)

    def tell(self, content, scope, *, response):
        """One receipt for System 2, which may answer it aloud."""
        provider = self.host.provider
        if provider is None or not hasattr(provider, "enqueue_context"):
            return
        text = encode(dict(kind="response_opportunity", content=content) if response else content)
        provider.enqueue_context(text, provenance=f"look:{next(self.serial)}", response=response, expires_at=self.clock() + 20,
                                 applicable=lambda: self.host.runtime.is_current(scope))

    def status(self):
        took = sorted(self.stills.took)
        return dict(views=len(self.views.kept), places=[t.name for t in self.keepsake.things if t.placed],
                    picture_s=round(took[len(took) // 2], 2) if took else None, sees_deg=round(2 * self.reach(-2.) + HFOV))

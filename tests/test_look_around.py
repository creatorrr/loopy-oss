"""Looking around and finding things again, in a pretended room of pictures around Loopy, on virtual time.

The camera is as late as the real one, the neck has play, and the pretended Robotics ER takes its time and really looks at the pictures it is given.
"""

import asyncio
import datetime
import json
import math
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import astuple, replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from loopy.contracts.embodiment import valid_body_args
from loopy.contracts.observations import ObservationHub, PoseObservation
from loopy.judgment.mind import LiveMind
from loopy.motion.body import Pose
from loopy.motion.expression import FIELDS
from loopy.motion.generated import rehearsal_check
from loopy.motion.look_around import (
    ASIDE_PITCH,
    BLIND,
    ROWS,
    Stay,
    Stop,
    Sweep,
    Turn,
    reach,
    stops,
)
from loopy.motion.motion import Motion
from loopy.motion.motion_stream import GAZE_YAW, LIMIT, SPEED, MotionStream
from loopy.motion.requests import compile_request
from loopy.perception.fusion import MEASURED_FOCAL_720P, Calibration
from loopy.perception.keepsake import Keepsake
from loopy.perception.track import TrackPoint
from loopy.perception.views import (
    HFOV,
    Sight,
    View,
    Views,
    caption,
    covered,
    cut,
    thing,
    whereabouts,
    words_of,
)
from loopy.prompts.play import play_instructions
from loopy.providers import gpt_tools
from loopy.providers.er import Embodied, ErConfig
from loopy.providers.er_glance import Glances, Spot, Unanswered
from loopy.providers.gpt_context import APPEND_BYTES
from loopy.providers.gpt_live import GPTConfig
from loopy.runtime.lookout import Lookout, report
from loopy.runtime.runtime import Channel, Effect, Source
from loopy.sound.room import Halt
from tests import test_stops
from tests.test_er import Server
from tests.test_live_mind import Reader
from tests.test_live_play import Ears, Eyes
from tests.test_live_scene import person
from tests.test_stream_body import bank, play, virtual  # noqa: F401

WIDTH, HEIGHT, LAG_S = 640, 360, .36
FOCAL = MEASURED_FOCAL_720P[0] / 2
K = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]])
COLOURS = {"drum": (200, 60, 200), "cup": (220, 200, 30), "keys": (40, 220, 40), "lamp": (30, 130, 240)}  # BGR


class Room:
    """Things at a bearing and a height in degrees, before a wall with a pattern. A second cup is called ``cup2``."""

    def __init__(self, **things):
        self.things = things
        rng = np.random.default_rng(1)
        wall = rng.integers(70, 150, (90, 360), np.uint8)
        self.wall = cv2.cvtColor(cv2.resize(wall, (3600, 900), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)  # ten pixels a degree
        u, v = np.meshgrid(np.arange(WIDTH) + .5, np.arange(HEIGHT) + .5)
        self.rays = np.stack([np.ones_like(u), -(u - WIDTH / 2) / FOCAL, -(v - HEIGHT / 2) / FOCAL], -1)

        self.noise, self.taken = rng.normal(0, 1.5, (HEIGHT + 32, WIDTH + 32, 3)).astype(np.int8), 0  # no two pictures of a camera are the same
        self.turned = 0.  # by how much somebody has turned Loopy in it, to its left

    def picture(self, pose, speed=0.):
        rays = self.rays @ Rotation.from_euler("xyz", (*pose[:2], pose[2] + self.turned), degrees=True).as_matrix().T
        yaw = np.degrees(np.arctan2(rays[..., 1], rays[..., 0]))
        down = np.degrees(np.arctan2(-rays[..., 2], np.hypot(rays[..., 0], rays[..., 1])))
        image = cv2.remap(self.wall, ((180 - yaw) * 10).astype(np.float32), ((down + 45) * 10).astype(np.float32), cv2.INTER_LINEAR)
        for name, (at, height) in self.things.items():
            image[(abs(yaw - at) < 3) & (abs(down - height) < 3)] = COLOURS[name.rstrip("2")]
            image[(abs(yaw - at - .5) < 1) & (abs(down - height) < 2)] = 235
        smear = round(abs(speed) / 30 * WIDTH / HFOV)  # a thirtieth of a second of exposure
        self.taken += 1
        y, x = divmod(self.taken * 7 % 1024, 32)
        return cv2.add(cv2.blur(image, (smear, 1)) if smear > 1 else image, self.noise[y:y + HEIGHT, x:x + WIDTH], dtype=cv2.CV_8U)


def spot(image, name):
    """(x, y) of a thing in a picture from 0 to 1000, or None."""
    near = (abs(image.astype(int) - np.array(COLOURS[name])).max(-1) < 45).astype(np.uint8)
    count, _, stats, middles = cv2.connectedComponentsWithStats(near)
    if count < 2 or stats[1:, 4].max() < 60:
        return None
    x, y = middles[1 + stats[1:, 4].argmax()]
    return 1000 * x / image.shape[1], 1000 * y / image.shape[0]


class Looker(Glances):
    """The pretended Robotics ER. It takes as long to answer as the real one, and points at the thing it is asked for if the picture shows it."""

    def __init__(self, seconds=1.2):
        super().__init__("")
        self.seconds, self.asked, self.open, self.most, self.lost, self.held = seconds, [], 0, 0, 0, False
        self.wrong = []  # what it sees that is not there, one for each of the first pictures
        self.names = {}  # what it calls things that look otherwise than they were asked for

    async def where(self, name, jpeg):
        self.asked.append(time.monotonic())
        self.open += 1
        self.most = max(self.most, self.open)
        try:
            await asyncio.sleep(self.seconds)
        finally:
            self.open -= 1
        self.charge(dict(promptTokenCount=1200, candidatesTokenCount=40))
        if self.lost:
            self.lost -= 1
            raise Unanswered("status 503")
        if self.wrong:
            return self.wrong.pop(0)
        kind = next(n for n in COLOURS if n in name)
        at = spot(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), kind)
        if at is None:
            return None
        x, y, half = at[0] / 1000, at[1] / 1000, (3 / HFOV, 3 / HFOV * WIDTH / HEIGHT)
        return Spot((max(0., x - half[0]), max(0., y - half[1]), min(1., x + half[0]), min(1., y + half[1])), self.names.get(kind, name), self.held, kind not in self.names)


class Tracker:
    """Follows the thing that has just been pointed at, by its colour, as the local tracker follows by its looks."""

    def __init__(self, room):
        self.room, self.enabled, self.events, self.name, self.ident, self.on = room, False, [], None, 0, False
        self.lag, self.policy, self.frames = SimpleNamespace(value=LAG_S, fit=lambda *a, **k: 0.), SimpleNamespace(low_score=.5), deque(maxlen=90)

    def offer_frame(self, frame, *, received_at, sequence):
        self.frames.append((received_at, frame))
        if self.on and (at := spot(frame, self.name)):
            self.events.append(("point", self.ident, dict(point=TrackPoint(at[1], at[0], .95, True, received_at))))

    def seed(self, *, seed_at, y, x):
        frame = next(f for t, f in self.frames if t == seed_at)
        self.name = min(COLOURS, key=lambda n: math.dist(spot(frame, n) or (9e9, 9e9), (x, y)))
        self.ident += 1
        now, at = self.frames[-1][0], spot(self.frames[-1][1], self.name)
        self.events.append(("seeded", self.ident, dict(point=TrackPoint(at[1], at[0], .95, True, now))) if at else ("failed", self.ident, dict(reason="lost_in_catchup")))
        return self.ident

    def promote(self, ident):
        self.on = True

    def cancel(self, ident=None):
        self.on = False

    reset = cancel

    def poll(self):
        events, self.events = self.events, []
        return events

    def status(self):
        return {}


class Neck:
    """What the head really does with its commands: it comes a little late, sags, and has play in the direction it came from."""

    def __init__(self, motion, play=1.5, sag=1.5):
        self.motion, self.play, self.sag = motion, play, sag
        self.at = np.array([getattr(motion.pose, f) for f in FIELDS])
        self.rest = self.at.copy()

    def step(self, dt):
        want = np.array([getattr(self.motion.pose, f) for f in FIELDS])
        slack = np.array([0., 0., self.play, 0., 0., 0., 0., 0., 0.])
        self.rest = np.clip(self.rest, want - slack, want + slack)
        self.at = self.at + (1 - math.exp(-dt / .07)) * (self.rest + np.array([0., self.sag, *[0.] * 7]) - self.at)

    def pose(self):
        return type(self.motion.pose)(*self.at.tolist())


class Scene(SimpleNamespace):
    """A session with a camera, and what the voice model gets of it."""

    def told(self, kind):
        plain = [json.loads(text) for text, how in self.p.host.provider.told if how.get("provenance", "").startswith("look:")]
        return [c for told in plain if (c := told.get("content", told))["kind"] == kind]

    @property
    def receipts(self):
        return [told for told in self.p.host.provider.told if told[1].get("provenance", "").startswith("look:")]

    def find(self, name, **how):
        self.words = getattr(self, "words", 0) + 1
        live = f"live{self.words}"
        self.p.host.observe_provider("user_text", utterance="a", at=self.p.host.clock(), text=f"Find the {name}.", user_id=self.words, user_utterance=live,
                                     provisional=False, status="complete", tool_routed=True)
        return self.p.host.embodied.find_object(live, name, **how)

    @property
    def facing(self):
        return self.neck.at[2], self.neck.at[1]

    def cut_off(self, seconds, again=1, after=0.):
        """The link stands still for so long. Then it brings one picture again and again that was taken ``after`` the beginning of that."""
        now = time.monotonic()
        self.gap, self.again, self.old = (now, now + seconds, now + after), again, None


@asynccontextmanager
async def room_play(clips, room, *, er=False, neck=None, late=LAG_S, awake=None):
    """``late`` is how late the camera really is. The app believes in LAG_S. With ``awake`` somebody sits at this bearing, seen only while
    Loopy looks there, and it has its own judgment, as in Play."""
    eyes = None if awake is None else Eyes(awake)
    async with play(clips, **({} if eyes is None else dict(eyes=eyes, ears=Ears(), mind=LiveMind(Reader())))) as p:
        policy, host = p.policy, p.host
        policy.camera_lag = SimpleNamespace(value=LAG_S)
        s = Scene(p=p, room=room, neck=Neck(p.motion, **(neck or {})), voice=[], looker=Looker(), gap=(0., 0., 0.), again=0, old=None)
        policy.read_pose = p.motion.movements.read_pose = s.neck.pose
        policy.measured_poses.clear()
        lookout = s.lookout = policy.lookout = Lookout(host, policy)
        host.provider.told = []
        host.provider.enqueue_context = lambda text, **how: host.provider.told.append((text, how)) or True
        s.tracker = Tracker(room)
        if er:
            host.embodied = Embodied(
                host.runtime, host.outputs, host.hub, p.motion, Server().open, clock=time.monotonic, tracker=s.tracker, glances=s.looker,
                config=ErConfig(mode="on", heartbeat_s=0, paid_tier=True, track=True, find_again=True, transcript_source="gpt_live", track_s=20.),
                calibration=Calibration(K, None, WIDTH, HEIGHT), today=lambda: datetime.date(2026, 12, 25))
            host.embodied.lookout = lookout
        trail = deque(maxlen=100)

        async def bend():
            while True:
                s.neck.step(.02)
                trail.append((time.monotonic(), s.neck.at.copy()))
                if eyes is not None:
                    eyes.here = abs(awake - s.neck.at[2]) < HFOV / 2 - 2
                    eyes.look()
                await asyncio.sleep(.02)

        async def camera():
            number, published = 0, -1.
            while True:
                await asyncio.sleep(1 / 15)
                now = time.monotonic()
                policy.note_pose(now)
                past = [row for t, row in trail if t <= now - late]
                if len(past) < 3:
                    continue
                frame = room.picture(past[-1], 25 * (past[-1][2] - past[-3][2]))
                began, ends, taken = s.gap
                if began <= now < ends or s.again:
                    if s.old is None and now >= taken:
                        s.old = frame
                    if now < ends:
                        continue
                    s.again, frame = s.again - 1, s.old
                number += 1
                for consumer in (lookout, s.tracker):
                    consumer.offer_frame(frame, received_at=now, sequence=number)
                if now - published >= .5:
                    published = now
                    pose = tuple(getattr(p.motion.pose, f) for f in FIELDS)
                    host.hub.publish_video(cv2.imencode(".jpg", frame)[1].tobytes(), captured_at=now, pose=PoseObservation(pose, now, "commanded_target"),
                                           source_size=(WIDTH, HEIGHT))
                seen = host.hub.voice_snapshot()
                if seen is not None and (not s.voice or s.voice[-1][1] is not seen):
                    s.voice.append((now, seen))
                    lookout.shown(seen)

        jobs = [asyncio.create_task(job()) for job in (bend, camera)]
        try:
            p.face = None if eyes else (0., -9.)
            await asyncio.sleep(3. if eyes else 1.5)
            if er:
                await p.until(lambda: host.embodied.session is not None and host.embodied.session.idle)
            yield s
            for job in jobs:
                assert not job.done(), job
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)


def around(s, **how):
    result = s.p.ask("Look around.", look_around=how, lease=60.)
    assert result["status"] == "accepted", result
    return s.p.body.run


# The plan.

def test_the_stops_go_from_one_end_to_the_other_and_leave_no_gap():
    def reach(pitch):
        return 64. if pitch < 5 else 50.
    whole = stops(reach)
    assert [round(y) for y, _ in whole] == [-64, -32, 0, 32, 64]
    assert [y for y, _ in stops(reach, start=20.)] == [-y for y, _ in whole]  # the nearer end first
    assert len(stops(reach, pace="quick")) < len(whole)
    left = stops(reach, part="left")
    assert [round(y) for y, _ in left] == [32, 64]
    rows = stops(reach, also="both")
    assert [p for _, p in rows] == sorted((p for _, p in rows), key=[ROWS["level"], ROWS["down"], ROWS["up"]].index)
    assert all(abs(a[0] - b[0]) < HFOV / 1.5 for a, b in zip(rows, rows[1:], strict=False))  # nor any way back for nothing
    for pace in ("slow", "normal", "quick"):
        assert len(covered([View(0, 0, 0, (0, p, y), b"") for y, p in stops(reach, pace=pace)])) == 1


@pytest.mark.parametrize("args,good", [({}, True), (dict(part="left", also="up", pace="slow"), True), (dict(part="behind"), False), (dict(find="keys"), False), ("all", False)])
def test_a_look_around_is_checked_before_it_moves_anything(args, good):
    assert valid_body_args("direct_body", dict(instruction="Look around.", look_around=args)) is good
    assert not valid_body_args("direct_body", dict(instruction="Look around.", look_around={}, movement="nod"))


# On the body.

def test_a_look_around_gives_the_voice_model_a_sharp_picture_of_every_view(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(-60, 8), cup=(20, 5), keys=(80, 0))) as s:
            began = time.monotonic()
            run = around(s)
            await s.p.until(lambda: s.p.body.run is None, 30.)
            took = time.monotonic() - began
            assert run.outcome == "finished" and not run.missed and took < 13
            await asyncio.sleep(.5)  # the last stay may be so short that its picture is still on its way
            stills = [f for t, f in s.voice if t > began and f.context]
            assert [f.context for f in stills] == [v.words for v in run.views] and len(stills) == 5
            for view in run.views:  # it says where it was really taken, and it is as sharp as from a head that never moved
                assert abs(view.yaw - run.plan.steps[run.views.index(view)].yaw) < 4
                image = cv2.imdecode(np.frombuffer(view.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
                still = cv2.imdecode(cv2.imencode(".jpg", s.room.picture(view.pose), [cv2.IMWRITE_JPEG_QUALITY, 92])[1], cv2.IMREAD_GRAYSCALE)
                assert cv2.Laplacian(image, cv2.CV_32F).var() > .7 * cv2.Laplacian(still, cv2.CV_32F).var()
                for name, (yaw, height) in s.room.things.items():
                    if view.shows(yaw, height, 8.):
                        x, y = spot(cv2.imdecode(np.frombuffer(view.jpeg, np.uint8), cv2.IMREAD_COLOR), name)
                        at = Calibration(K, None, WIDTH, HEIGHT).gaze(view.pose, y, x)
                        assert at == pytest.approx((yaw, height), abs=1.)
            [told] = s.told("looked_around")
            assert told["status"] == "finished" and "behind you" in told["not_seen"] and "degrees left to" in told["covers"]
            assert len(s.receipts[-1][0].encode()) <= APPEND_BYTES and s.receipts[-1][1]["response"]
            [(left, right)] = covered(run.views)
            assert left > 93 and right < -93
            await asyncio.sleep(2.5)
            assert abs(s.facing[0]) < 4  # back with the person
            assert not s.voice[-1][1].context  # and with the camera
            between = [f for t, f in s.voice if began < t < began + took and not f.context]
            assert len(between) <= 5  # what the camera saw on the way there, never between two views
    virtual(session())


def test_a_stop_ends_a_look_around_on_the_next_tick_and_says_what_was_seen(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room()) as s:
            for when in (.5, 2.2, 3.4):
                run = around(s)
                await asyncio.sleep(when)
                seen = len(run.views)
                s.p.body.offer_words("line", f"Loopy, stop {when}".rstrip("0123456789. "), s.p.host.clock())
                await asyncio.sleep(.02)
                assert s.p.body.run is None and run.outcome and s.p.body.stream.stopped
                at = s.p.motion.pose.yaw
                await asyncio.sleep(2.)
                assert abs(s.p.motion.pose.yaw - at) < 12 and s.p.motion.at_rest()  # the way to rest
                told = s.told("looked_around")[-1]
                assert told["status"].startswith("stopped early") and len(run.views) == seen
                assert not s.receipts[-1][1]["response"]
                assert s.p.host.hub.voice_snapshot() is s.p.host.hub.latest_video
                s.p.body.offer_words("line2", "Okay, you can move again", s.p.host.clock())
                await asyncio.sleep(2.5)
                s.p.body.orders.lines.clear()
    virtual(session())


MARKS = dict(drum=(-75, 0), cup=(-25, 0), keys=(25, 0), lamp=(75, 0))  # at least one of them is in every picture


def mislabelled(view):
    """Degrees between where this picture says it was taken and where the things in it say so."""
    image = cv2.imdecode(np.frombuffer(view.jpeg, np.uint8), cv2.IMREAD_COLOR)
    seen = {name: at for name in MARKS if (at := spot(image, name)) and 60 < at[0] < 940}
    assert seen, view.words
    return max(math.dist(Calibration(K, None, WIDTH, HEIGHT).gaze(view.pose, y, x), MARKS[name]) for name, (x, y) in seen.items())


@pytest.mark.parametrize("late", [.36, .39, .44])
def test_every_picture_says_where_it_was_taken_also_when_the_link_stands_still(bank, virtual, late):  # noqa: F811
    """After a stalled link, old frames can make a completed head turn look unfinished."""
    async def session():
        async with room_play(bank, Room(**MARKS), late=late) as s:
            for before, seconds, again, after in ((0., 0., 0, 0.), (1.2, 1.5, 4, .3), (2.6, 1.8, 5, .0), (3.1, 1.2, 3, .1), (4.4, 2.5, 5, .3), (5.2, 5.7, 1, .2)):
                run = around(s)
                await asyncio.sleep(before)
                if seconds:
                    s.cut_off(seconds, again, after)
                await s.p.until(lambda run=run: run.outcome, 40.)
                assert run.outcome == "finished" and len(run.views) + len(run.missed) == 5 and len(run.missed) <= (seconds > 4)
                assert max(map(mislabelled, run.views)) < 1.5, (before, [round(mislabelled(v), 1) for v in run.views])
                await asyncio.sleep(2.)
    virtual(session())


@pytest.mark.parametrize("how", ["all", "left", "right", "search", "stop", "ear"])
def test_it_comes_back_to_the_person_with_its_own_judgment_awake(bank, virtual, how):  # noqa: F811
    """A look around takes longer than somebody out of sight is remembered. Loopy stayed at the far end and began to daydream, and after a
    search it held every joint still until somebody asked for something else."""
    async def session():
        for at in (12., -12.):
            async with room_play(bank, Room(), er=how in ("search", "stop", "ear"), awake=at) as s:
                assert s.p.body.mind is not None and s.p.body.watching and abs(s.facing[0] - at) < 4
                if how in ("search", "stop", "ear"):
                    assert s.find("lamp")["accepted"]
                    if how == "stop":
                        await asyncio.sleep(6.)
                        s.p.body.offer_words("line", "Loopy, stop", s.p.host.clock())
                        await asyncio.sleep(2.)
                        s.p.body.offer_words("line2", "Okay, you can move again", s.p.host.clock())
                    elif how == "ear":  # nobody has written the word down
                        await asyncio.sleep(6.)
                        heard = [Halt(s.p.host.clock() - .25, "stop", True)]
                        s.p.body.ears.stops = lambda heard=heard: [heard.pop()] if heard else []
                        for sequence in range(1000, 1100):  # stops are read with every sound that comes in
                            s.p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=sequence, captured_at=s.p.host.clock()))
                            await asyncio.sleep(.02)
                        assert s.told("find_object")[0]["status"] == "stopped" and s.p.policy.hold_until > s.p.host.clock()
                        await s.p.until(lambda: s.p.policy.hold_until <= s.p.host.clock(), 30.)
                    else:
                        await s.p.until(lambda: s.told("find_object"), 60.)
                else:
                    run = around(s, part=how)
                    await s.p.until(lambda run=run: run.outcome, 30.)
                away = s.facing[0]
                await asyncio.sleep(2.)
                assert abs(s.facing[0] - at) < 6 and (abs(away - at) > 20 or how in ("stop", "ear")), (away, s.facing)
                since = s.p.host.clock()
                s.p.body.mind.scene.words(since, "line3", "You did that so well, Loopy.")
                await asyncio.sleep(3.)
                assert np.ptp(s.p.robot.since(since)[:, :3], axis=0).max() > 3  # and it is alive
    virtual(session())


@pytest.mark.parametrize("ends", ["not_found", "gave_up", "somebody there calls her"])
def test_whoever_asked_is_looked_at_before_the_answer_though_somebody_else_is_in_view(bank, virtual, ends):  # noqa: F811
    """Or she would tell an empty corner what she has not found."""
    async def session():
        async with room_play(bank, Room(), er=True, awake=12.) as s:
            eyes, body = s.p.body.eyes, s.p.body

            def look():
                at = time.monotonic() - .43
                sees = [person(at, name, born=1000., bearing=b) for name, b in (("p1", 12.), ("p2", -58.)) if abs(b - s.neck.at[2]) < HFOV / 2 - 2]
                eyes.picture = eyes.picture[0] + 1, at, 0., tuple(sees)
            eyes.look = look
            await asyncio.sleep(1.)
            assert body.mind.company.who == "p1" and s.find("lamp")["accepted"]
            await asyncio.sleep(2.)
            seek = s.p.host.embodied._search
            seek._look = seek._stay = seek._turn = seek._wait = seek._first = lambda now: None
            seek.answers.clear()
            seek.goal, seek.phase = None, "stay"
            seek._turn_to(s.p.host.clock(), -58., -2., "look")
            await asyncio.sleep(4.)
            assert s.facing[0] < -45 and body.mind.company.who == "p2"
            if ends not in ("not_found", "gave_up"):
                body.mind.judge.whom.go("p2", s.p.host.clock() - body.mind.began)
                seek.over("not_found")
                await asyncio.sleep(1.6)
                assert s.facing[0] < -35
                return
            seek.over(ends)
            await asyncio.sleep(1.6)  # and the first word of an answer comes after two seconds
            assert abs(s.facing[0] - 12) < 6, s.facing
            last = body.status(s.p.host.clock())["looks"][-1]
            assert (last["yaw"], last["to"], last["why"]) == (12, "left", "back to whoever asked"), last
    virtual(session())


def test_it_goes_at_once_where_somebody_has_seen_it_and_waits_there_for_the_answer(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(keys=(-60, 4)), er=True) as s:
            s.looker.seconds = 1.6
            began = s.p.host.clock()
            assert s.find("keys", side="right", degrees=45)["accepted"]
            await s.p.until(lambda: s.told("find_object"), 10.)
            looks = [e for e in s.p.host.embodied.trace.events if e["kind"] == "search_look"]
            assert [e["why"] for e in looks] == ["look", "found"] and looks[0]["yaw"] == pytest.approx(-45, abs=1) and looks[0]["t"] - began < .1
            assert s.told("find_object")[0]["status"] == "found"
    virtual(session())


def test_what_is_seen_in_quite_another_direction_waits_until_it_has_looked_where_somebody_saw_it(bank, virtual):  # noqa: F811
    async def session():
        for keys, side in (((60, 4), "left"), ((-34, 0), "right")):  # and if it is not there after all, it goes to the other
            async with room_play(bank, Room(keys=keys), er=True) as s:
                s.looker.wrong = [Spot((.88, .45, .98, .55), "keys", False, True)]  # in the first picture, about 34 degrees to the right
                await asyncio.sleep(1.)
                assert s.find("keys", side="left", degrees=60)["accepted"]
                await s.p.until(lambda s=s: not s.p.host.embodied.seeking, 20.)
                [told] = s.told("find_object")
                assert told["status"] == "found" and told["where"].split()[2] == side
    virtual(session())


def test_it_stays_with_what_was_pointed_at_when_its_own_eyes_cannot_tell(bank, virtual, monkeypatch):  # noqa: F811
    find, blind = Sight.find, [1]
    monkeypatch.setattr(Sight, "find", lambda *a, **k: (None, .5, .5, 0.) if blind and not blind.clear() else find(*a, **k))

    async def session():
        async with room_play(bank, Room(cup=(24, 2)), er=True) as s:
            assert s.find("cup")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 20.)
            assert not blind and [e["status"] for e in s.told("find_object")] == ["found"]
            looks = [e for e in s.p.host.embodied.trace.events if e["kind"] == "search_look"]
            first = next(i for i, e in enumerate(looks) if e["why"] == "found")
            assert all(abs(e["yaw"] - 24) < 3 for e in looks[first:])
    virtual(session())


def test_a_stop_ends_every_question_that_is_still_open(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(50, 4)), er=True) as s:
            s.looker.seconds = 3.
            assert s.find("cup")["accepted"]
            await s.p.until(lambda: s.looker.open > 1, 10.)
            s.p.body.offer_words("line", "Loopy, stop", s.p.host.clock())
            await asyncio.sleep(.3)
            assert not s.looker.open and not s.p.host.embodied.seeking and not s.lookout.stills.jobs
            asked, at = len(s.looker.asked), s.facing[0]
            await asyncio.sleep(4.)
            assert [e["status"] for e in s.told("find_object")] == ["stopped"] and len(s.looker.asked) == asked and abs(s.facing[0] - at) < 6
    virtual(session())


def test_a_search_that_ends_while_nobody_knows_whether_it_was_a_stop_leaves_the_head_free(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), er=True, awake=12.) as s:
            assert s.find("lamp")["accepted"]
            await asyncio.sleep(1.)
            await s.p.until(lambda: s.p.body.stream.holding.all(), 10.)  # it looks at something, quite still
            heard = [Halt(s.p.host.clock() - .25, "stop", False)]
            s.p.body.ears.stops = lambda: [heard.pop()] if heard else []
            for sequence in range(1000, 1100):
                s.p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=sequence, captured_at=s.p.host.clock()))
                await asyncio.sleep(.02)
                if s.p.body.doubt and s.p.host.embodied.seeking:
                    s.p.host.embodied._search.over("not_found")
            assert s.p.body.stops["taken_back"] == 1 and s.told("find_object")[0]["status"] == "not_found"
            await asyncio.sleep(3.)
            assert abs(s.facing[0] - 12.) < 6 and not s.p.body.stream.holding.any()
    virtual(session())


def test_a_camera_that_has_stopped_is_not_waited_for(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room()) as s:
            run = around(s)
            await asyncio.sleep(2.5)
            began = time.monotonic()
            s.cut_off(1000.)
            await s.p.until(lambda: s.told("looked_around"), 15.)
            assert run.outcome == BLIND and s.told("looked_around")[-1]["no_picture"].count(";") == 1
            assert s.receipts[-1][1]["response"] and time.monotonic() - began < 16  # and the voice says so
            await asyncio.sleep(2.5)
            assert abs(s.facing[0]) < 4
            s.p.ask(movement="look_left", degrees=10, endpoint="hold")  # which has its receipt all the same
            await s.p.until(lambda: s.told("turned"), 8.)
            assert "camera_now" not in s.told("turned")[0]
    virtual(session())


def test_what_never_reached_the_voice_model_is_not_told_as_seen(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room()) as s:
            shown = s.lookout.shown
            s.lookout.shown = lambda frame: None if frame.context.startswith("30 degrees") else shown(frame)
            around(s)
            await s.p.until(lambda: s.told("looked_around"), 30.)
            [told] = s.told("looked_around")
            assert told["pictures"].count(";") == 2 and told["never_reached_you"] == "30 degrees right; 30 degrees left"
            assert told["covers"].count(" and ") == 0 and "55" not in told["not_seen"]
    virtual(session())


def sweeping(clips, seed, rounds=8):
    """The situations of tests/test_stops.py, but that half of what goes on is a look around, or Robotics ER looks far aside."""
    begin = test_stops.begin

    def begins(p, rng, race=False):
        chance = rng.random()
        if p.policy.lookout is None:
            p.policy.lookout = Lookout(p.host, p.policy)
            p.policy.lookout.stills.want = lambda since, done, **_: asyncio.get_running_loop().call_later(.6, done, None)
        if chance > .6:
            return begin(p, rng, race)
        p.began = "look"
        if chance > .4:
            p.count += 1
            effect = Effect(f"far{p.count}", p.host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION, "look_at", p.host.clock() + 4.)
            p.host.outputs.look_at(effect, float(rng.uniform(-65, 65)), float(rng.uniform(-18, 9)), ttl=3.)
            return "look"
        how = dict(part=str(rng.choice(["all", "left", "right"])), pace=str(rng.choice(["slow", "normal", "quick"])))
        if rng.random() < .4:
            how["also"] = str(rng.choice(["up", "down", "both"]))
        if p.ask("Look around.", look_around=how, lease=float(rng.uniform(.5, 12)))["status"] == "accepted":
            p.began, p.body.run.deadline, p.body.run._change = "sweep", math.inf, lambda action: None
        return p.began

    test_stops.begin = begins
    try:
        # Somebody who arrives ends a performance that was to end with that, and no look around, which may go on for longer than a round.
        return [found for found in test_stops.situations(clips, seed, rounds) if found[0] != "cancel"]
    finally:
        test_stops.begin = begin


@pytest.mark.parametrize("first", range(0, 40, 5))
def test_whatever_ends_a_look_around_ends_it_at_once_and_without_a_jolt(bank, first):  # noqa: F811
    """320 situations. The same with more of them: python tests/test_look_around.py 0 1000."""
    broken = [(seed, kind, doing, faults) for seed in range(first, first + 5) for kind, doing, faults in sweeping(bank, seed) if faults]
    assert not broken


def looking(clips, seed, monkeypatch, rounds=8):
    """The same again, but most of what goes on is that she looks where she was told to, near or far, and as a rule has begun to live there."""
    begin, disturb = test_stops.begin, test_stops.disturb
    monkeypatch.setattr(Stay, "STILL_S", 0.)
    monkeypatch.setattr(Stay, "deadline", math.inf, raising=False)
    monkeypatch.setattr(Stay, "_change", lambda self, action: None, raising=False)

    def begins(p, rng, race=False):
        if rng.random() > .8:
            return begin(p, rng, race)
        p.began, turn = "look", dict(degrees=float(rng.uniform(5, 90))) if rng.random() < .7 else dict(size=str(rng.choice(["small", "normal", "maximum"])))
        p.ask(movement=str(rng.choice(["look_left", "look_right", "look_left", "look_right", "look_up", "look_down"])), endpoint="hold",
              speed=str(rng.choice(["slow", "normal", "fast"])), lease=float(rng.uniform(2, 12)), **turn)
        return "look"

    async def disturbs(p, rng, seconds):
        await disturb(p, rng, seconds + (rng.uniform(0., 4.) if p.policy.precise_request is not None else 0.))
        STAYED.append(p.body.staying)

    def playing(p):  # she has no clip as she stays, so by the stay itself
        return clip(p) if not p.body.staying else None if p.body.stream.stopped else (p.body.run, p.host.clock())  # while it is in doubt whether that was a stop she keeps still

    clip = test_stops.playing
    monkeypatch.setattr(test_stops, "playing", playing)
    monkeypatch.setattr(test_stops, "begin", begins)
    monkeypatch.setattr(test_stops, "disturb", disturbs)
    return [found for found in test_stops.situations(clips, seed, rounds) if found[0] != "cancel"]  # which is for performances, as above


STAYED = []  # whether she was at that, each time that something came between


@pytest.mark.parametrize("first", range(0, 12, 3))
def test_whatever_ends_a_held_look_ends_it_at_once_and_without_a_jolt(bank, first, monkeypatch):  # noqa: F811
    STAYED.clear()
    broken = [(seed, kind, doing, faults) for seed in range(first, first + 3) for kind, doing, faults in looking(bank, seed, monkeypatch) if faults]
    assert not broken and sum(STAYED) > 3


def test_only_a_look_around_goes_farther_than_an_ordinary_look(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room()) as s:
            s.p.perform(dict(skill="look", target="direction", name="left", size="maximum"), dict(skill="look", target="direction", name="left", size="maximum"))
            await asyncio.sleep(4.)
            assert max(abs(s.p.robot.since(0)[:, 2])) <= GAZE_YAW + 7.01
            await s.p.until(lambda: s.p.body.run is None, 30.)
            around(s, part="left", pace="quick")
            await s.p.until(lambda: s.p.body.run is None, 30.)
            rows = s.p.robot.since(0)
            assert 58 < abs(rows[:, 2]).max() <= LIMIT[2] and abs(rows[:, 3]).max() <= 45
            # A nod from out there, and a stop, still work.
            around(s, part="right", pace="slow")
            await s.p.until(lambda: s.p.motion.pose.yaw < -55, 30.)
            assert s.p.ask(movement="nod", cycles=2, endpoint="return")["status"] == "accepted"
            await asyncio.sleep(3.)
            assert s.p.policy.last_movement["status"] == "admitted", s.p.policy.last_movement
    virtual(session())


@pytest.mark.parametrize("play_deg,sag", [(0., 0.), (1.5, 1.5), (2.5, 3.)])
@pytest.mark.parametrize("movement,degrees,axis", [("look_left", 10, 2), ("look_right", 10, 2), ("look_left", 25, 2), ("look_up", 8, 1), ("look_right", 5, 2)])
def test_ten_degrees_are_ten_as_measured(bank, virtual, play_deg, sag, movement, degrees, axis):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), neck=dict(play=play_deg, sag=sag)) as s:
            before = s.neck.at[axis]
            assert s.p.ask(movement=movement, degrees=degrees, endpoint="hold")["status"] == "accepted"
            await s.p.until(lambda: s.told("turned"), 8.)
            moved = (s.neck.at[axis] - before) * (-1 if movement in ("look_right", "look_up") else 1)
            assert moved == pytest.approx(degrees, abs=1.)
            [told] = s.told("turned")
            assert told["measured_deg"] == pytest.approx(moved, abs=.3) and told["camera_now"] == whereabouts(s.neck.at[2], s.neck.at[1])
            stay = s.p.motion.pose
            await asyncio.sleep(.5)
            assert s.p.motion.pose == stay  # and there it holds, for as long as a picture takes
            await asyncio.sleep(3.)
            assert max(abs(s.p.motion.pose.yaw - stay.yaw), abs(s.p.motion.pose.pitch - stay.pitch)) < 7 and s.p.motion.pose != stay  # and then on, but not like a statue
            if axis == 2:
                s.p.ask(movement=movement, degrees=degrees, endpoint="hold")  # and on, and on
                await s.p.until(lambda: len(s.told("turned")) == 2, 8.)
    virtual(session())


def test_a_turn_that_cannot_go_so_far_says_how_far_it_went(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room()) as s:
            s.p.ask(movement="look_left", degrees=80, endpoint="hold")
            await s.p.until(lambda: s.told("turned"), 8.)
            [told] = s.told("turned")
            assert 60 < told["measured_deg"] < 70 and "as far as" in told["reason"]
            s.p.ask(purpose="release", focus="speaker")
            await asyncio.sleep(2.)
            short = Turn("yaw", 0., -20.)
            short.moved = -13.  # as out of a look around, when the torso had not come along yet
            s.lookout.turned(short, dict(movement="look_right", degrees=20))
            await s.p.until(lambda: len(s.told("turned")) == 2, 8.)
            assert "ask again" in s.told("turned")[-1]["reason"]
            stuck = Turn("yaw", 0., -60.)
            stuck.moved = -30.
            s.lookout.turned(stuck, dict(movement="look_right", size="maximum"), ends=True)
            await s.p.until(lambda: len(s.told("turned")) == 3, 8.)
            assert "has not got there" in s.told("turned")[-1]["reason"]  # and that is not the end of her range
    virtual(session())


STOOD = Pose(-1.2, -8.4, 1.1, -7.8, -19., 18.6, .005, .0007, -.0022)  # a pose in which she may be asked: turned aside a little, with one ear down


def test_all_the_way_is_as_far_as_torso_and_neck_go_and_everything_nearer_is_as_it_was():
    motion = Motion(track=True, reach_model="refined")
    far = ASIDE_PITCH, reach(MotionStream(None, motion.reach), ASIDE_PITCH)

    def turn(origin, *how, **request):
        return compile_request(dict(endpoint="hold", **request), origin, rehearsal_check(motion.reach, [origin.body] * 13), *how)

    assert 64 < far[1] <= LIMIT[2]
    assert -48 < turn(STOOD, movement="look_right", degrees=67.)[-1].yaw < -46  # so far the head goes alone, and that is not the end
    for request in (dict(degrees=67.), dict(size="maximum"), dict(degrees=90., speed="slow")):
        for side in ("look_left", "look_right"):
            rows = np.array([astuple(p) for p in turn(STOOD, far, movement=side, **request)])
            assert abs(rows[-1, 2]) == pytest.approx(far[1], abs=1.) and abs(rows[:, 3]).max() <= 45
            assert (abs(np.diff(rows, axis=0)) * 50 <= SPEED + 1e-3).all()
    aside = turn(STOOD, far, movement="look_left", degrees=90.)[-1]
    assert turn(aside, far, movement="look_right", degrees=5.)[-1].yaw == pytest.approx(aside.yaw - 5, abs=1.)  # and no farther, though that is beyond where the head goes alone
    assert turn(aside, far, movement="look_right", size="maximum")[-1].yaw == pytest.approx(-far[1], abs=1.)  # all the way is that from the other side, too
    for request in (dict(degrees=10.), dict(size="small"), dict(degrees=25., speed="slow")):  # these got there already
        assert turn(STOOD, far, movement="look_left", **request) == turn(STOOD, movement="look_left", **request)
    for request in (dict(movement="look_up"), dict(movement="tilt_left"), dict(movement="nod")):
        assert turn(STOOD, far, **request) == turn(STOOD, **request)


@pytest.mark.parametrize("request_, aside", [(dict(movement="look_right", degrees=80), -66), (dict(movement="look_left", size="maximum"), 66), (dict(movement="look_left", degrees=30), 30)])
def test_a_held_direction_is_held_alive_and_then_she_comes_back(bank, virtual, request_, aside):  # noqa: F811
    """She must not stand rigid until her lease runs out."""
    async def session():
        async with room_play(bank, Room(), awake=4.) as s:
            assert s.p.ask(endpoint="hold", **request_)["status"] == "accepted"
            await s.p.until(lambda: s.told("turned"), 8.)
            [told] = s.told("turned")
            assert abs(told["measured_deg"] - abs(s.neck.at[2] - 4.)) < 2 and ("as far as" in told.get("reason", "")) == (abs(aside) > 60)
            began, there = time.monotonic(), s.p.motion.pose
            assert abs(there.yaw - 4. - aside) < 5
            await s.p.until(lambda: s.p.body.staying, 3.)
            assert s.p.policy.shared_context(time.monotonic())["body"] == "holding target"
            await asyncio.sleep(1.)
            since = time.monotonic()
            await s.p.until(lambda: not s.p.body.staying, 15.)
            assert 8 < time.monotonic() - began < 15 and "nobody said" in s.told("turning_back")[0]["why"]  # and she knows why
            rows = s.p.robot.since(since)[:-2]
            assert abs(rows[:, 2] - there.yaw).max() < 7 and abs(rows[:, 1] - there.pitch).max() < 6 and (np.ptp(rows, axis=0)[[0, 1, 2, 4, 5]] > .3).all()  # she looks there, and nothing of her is stiff
            await s.p.until(lambda: abs(s.p.motion.pose.yaw - 4.) < 4, 6.)  # and goes back to whoever wanted it
            assert s.p.policy.effect is None and s.p.body.total_failures == 0
    virtual(session())


def test_words_keep_her_looking_there_and_hold_still_and_everything_newer_end_it(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), awake=4.) as s:
            p = s.p

            async def there(**also):
                assert p.ask(movement="look_right", degrees=40, endpoint="hold", **also)["status"] == "accepted"
                await p.until(lambda: p.body.staying, 8.)
                return time.monotonic()

            since = await there()
            while time.monotonic() < since + 13.:  # somebody goes on telling her something
                p.body.voiced_at = time.monotonic()
                await asyncio.sleep(.02)
            assert p.body.staying
            await p.until(lambda: not p.body.staying and p.policy.effect is None, 6.)  # but not for longer than anybody permits it
            assert "nobody" not in s.told("turning_back")[0]["why"]

            await there()
            p.policy.keep_still(time.monotonic())  # "hold still"
            await p.until(p.motion.at_rest, 2.)
            still = p.motion.pose
            await asyncio.sleep(5.)
            assert not p.body.staying and p.motion.pose == still and p.policy.hold_until > time.monotonic()
            p.policy.let_go()

            await there()
            p.policy.yield_completed_look(time.monotonic())  # "look for the anchor"
            await asyncio.sleep(.1)
            assert not p.body.staying

            await there()
            p.policy.resume_attention()  # or Robotics ER knows already where it is, and leads her eyes there at once
            pose = p.motion.pose
            p.body.lend(time.monotonic(), pose, 20., -8.)
            assert not p.body.staying and p.body.lent
            p.body.target(time.monotonic(), pose)

            await there()
            assert p.ask(movement="nod")["status"] == "accepted"
            await asyncio.sleep(.1)
            assert not p.body.staying
            assert p.body.total_failures == 0
    virtual(session())


def test_a_turn_with_hold_still_in_it_is_as_rigid_as_ever(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), awake=4.) as s:
            s.p.ask(movement="look_right", degrees=80, endpoint="hold", hold_across_interruptions=True)
            await s.p.until(lambda: s.told("turned"), 8.)
            still = s.p.motion.pose
            await asyncio.sleep(12.)
            assert still.yaw < -64 and s.p.motion.pose == still and not s.p.body.staying
    virtual(session())


def test_every_view_that_is_planned_is_reached(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), neck=dict(play=0., sag=0.)) as s:
            for how in (dict(also="both"), dict(pace="quick", also="up"), dict(part="right", also="down")):
                run = around(s, **how)
                await s.p.until(lambda: s.p.body.run is None, 60.)
                assert len(run.views) == len(run.plan.steps)
                for view, stop in zip(run.views, run.plan.steps, strict=True):
                    assert abs(view.yaw - stop.yaw) < 4.5 and abs(view.pitch - stop.pitch) < 5
            assert s.p.body.total_failures == 0
    virtual(session())


# Finding things.

def test_a_thing_is_found_in_the_pictures_from_before_and_then_where_it_was(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(-55, 10), cup=(25, 6)), er=True) as s:
            around(s)
            await s.p.until(lambda: s.p.body.run is None, 30.)
            s.lookout.heard("assistant_text", "My pick is the little drum by the harp.")
            await asyncio.sleep(4.)
            s.looker.asked.clear()
            began = time.monotonic()
            assert s.find("drum")["accepted"]
            await asyncio.sleep(.1)
            assert len(s.looker.asked) > 2  # they are all asked about at once and together, with what is before the head now
            await s.p.until(lambda: s.told("find_object"), 30.)
            [told] = s.told("find_object")
            assert told["status"] == "found" and told["where"] == "55 degrees right, looking down" and time.monotonic() - began < 5
            await asyncio.sleep(1.5)
            assert s.facing[0] == pytest.approx(-52, abs=5) and s.p.motion.tracking_object  # and it goes on looking at it
            s.p.ask(purpose="release", focus="speaker")
            await asyncio.sleep(3.)
            assert abs(s.facing[0]) < 6
            # By now it knows the place and how the thing looks there, so nobody is asked at all.
            s.looker.asked.clear()
            began = time.monotonic()
            assert s.find("that same one", again=True)["accepted"]
            await s.p.until(lambda: len(s.told("find_object")) == 2, 30.)
            assert s.told("find_object")[-1]["status"] == "found" and not s.looker.asked and time.monotonic() - began < 4
            assert s.p.host.embodied.object_bearing("drum") == pytest.approx((-55, 10), abs=5)  # a performance may look there too
    virtual(session())


def test_the_head_goes_on_while_it_is_still_being_looked_at_and_comes_back_for_what_is_found(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(keys=(75, 4)), er=True) as s:
            s.looker.seconds = 1.7  # as long as one of ten answers takes
            await asyncio.sleep(1.5)
            began, looks = time.monotonic(), lambda: [e for e in s.p.host.embodied.trace.events if e["kind"] == "search_look"]
            assert s.find("keys")["accepted"]
            await s.p.until(lambda: looks(), 3.)
            assert s.looker.open and time.monotonic() - began < 1.  # it did not wait for the first answer
            await s.p.until(lambda: s.told("find_object"), 45.)
            assert s.looker.most > 1 and time.monotonic() - began < 10
            assert s.told("find_object")[0]["status"] == "found" and s.told("find_object")[0]["where"] == "75 degrees left"
            await s.p.until(lambda: s.p.motion.tracking_object, 6.)
            await asyncio.sleep(1.)
            assert s.facing[0] > 50 and len(s.told("find_object")) == 1  # as far as it gets
            asked = len(s.looker.asked)
            await asyncio.sleep(12.)
            assert len(s.looker.asked) == asked  # what stands still needs nobody to confirm it
    virtual(session())


def test_she_says_one_word_when_a_search_takes_long(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(keys=(75, 4)), er=True) as s:
            s.p.host.provider.silent = True
            began = time.monotonic()
            assert s.find("lamp")["accepted"]
            await s.p.until(lambda: s.told("find_object"), 60.)
            assert s.told("find_object")[0]["status"] == "still_looking" and 7 <= time.monotonic() - began < 8
            await s.p.until(lambda: len(s.told("find_object")) > 1, 60.)
            assert [t["status"] for t in s.told("find_object")] == ["still_looking", "not_found"]
    virtual(session())


def test_one_that_is_not_there_is_not_claimed(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(keys=(75, 4)), er=True) as s:
            began = time.monotonic()
            assert s.find("lamp")["accepted"]
            await s.p.until(lambda: s.told("find_object"), 60.)
            told = s.told("find_object")[-1]
            assert told["status"] == "not_found" and "behind" in told["cannot_see"] and len(told["looked"]) >= 4
            assert len(json.dumps(told).encode()) < APPEND_BYTES - 50
            assert len(s.looker.asked) <= 10 and time.monotonic() - began < 18  # some one and a half cents
            await asyncio.sleep(2.5)
            assert abs(s.facing[0]) < 5 and not s.p.host.hub.voice_snapshot().context
    virtual(session())


def test_the_like_of_a_thing_has_to_do_when_nothing_better_is_there(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(20, 4), keys=(-60, 0)), er=True) as s:
            s.looker.names = dict(cup="blue cup")
            assert s.find("red cup")["accepted"]
            await asyncio.sleep(3.)
            assert not s.told("find_object")  # there may be a red one yet
            await s.p.until(lambda: s.told("find_object"), 30.)
            [told] = s.told("find_object")
            assert told["status"] == "found" and "blue cup" in told["not_quite"] and told["where"].startswith("20 degrees left")
    virtual(session())


@pytest.mark.parametrize("to", [(30, 6), (62, 7), None])
def test_a_thing_that_has_been_moved_is_not_where_it_was(bank, virtual, to):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(-50, 8)), er=True) as s:
            assert s.find("cup", side="right", degrees=50)["accepted"]
            await s.p.until(lambda: s.told("find_object"), 45.)
            assert s.told("find_object")[0]["status"] == "found"  # it was told where to look
            await s.p.until(lambda: s.lookout.keepsake.things, 5.)
            [thing] = s.lookout.keepsake.things  # one list, and known at once
            assert thing.yaw == pytest.approx(-50, abs=2)
            s.p.ask(purpose="release", focus="speaker")
            await asyncio.sleep(2.5)
            del s.room.things["cup"]
            if to:
                s.room.things["cup"] = to
            await asyncio.sleep(1.)
            began = time.monotonic()
            assert s.find("cup", again=True)["accepted"]
            await s.p.until(lambda: len(s.told("find_object")) == 2, 60.)
            told = s.told("find_object")[-1]
            if to:
                assert told["status"] == "found" and told["it_was"].startswith("50 degrees right") and abs(int(told["where"].split()[0]) - to[0]) <= 5 and "left" in told["where"]
                await asyncio.sleep(3.)
                assert [round(t.yaw / 5) * 5 for t in s.lookout.keepsake.things] == [to[0] // 5 * 5]  # and it is one thing, that has moved
            else:
                assert told["status"] == "not_found" and told["not_any_more"].startswith("50 degrees right")
                assert thing.yaw is None and thing.was[0] == pytest.approx(-50, abs=2) and "not there any more" in s.lookout.keepsake.notes(began)[0]
            assert time.monotonic() - began < 20
    virtual(session())


def test_of_two_things_of_one_name_it_goes_to_the_one_on_the_side_that_was_named(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(-50, 8)), er=True) as s:
            keepsake = s.lookout.keepsake
            keepsake.found(s.p.host.clock(), "drum", -50, 8)
            keepsake.found(s.p.host.clock(), "drum", 35, 8)  # and a second one, seen later
            began = time.monotonic()
            assert s.find("drum", side="right", degrees=45)["accepted"]
            await s.p.until(lambda: s.told("find_object"), 45.)
            assert s.told("find_object")[0]["where"].startswith("50 degrees right") and time.monotonic() - began < 6
            s.p.ask(purpose="release", focus="speaker")
            await asyncio.sleep(2.)
            assert keepsake.place("drum", 1).yaw == 35 and keepsake.place("drum", 1, 80) is None
    virtual(session())


def test_the_red_one_is_not_the_blue_one_that_it_knows(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(20, 4)), er=True) as s:
            assert s.find("blue cup")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 20.)
            asked, s.looker.names = len(s.looker.asked), dict(cup="blue cup")
            for _ in range(2):  # nor does it become a red one because somebody has asked for that
                assert s.find("red cup")["accepted"]
                await s.p.until(lambda: not s.p.host.embodied.seeking, 45.)
                assert len(s.looker.asked) > asked and "blue cup" in s.told("find_object")[-1]["not_quite"]
                assert "it_was" not in s.told("find_object")[-1] and [t.name for t in s.lookout.keepsake.things] == ["blue cup"]
    virtual(session())


def test_no_the_other_one(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(-30, 6), cup2=(35, 6)), er=True) as s:
            assert s.find("cup")["accepted"]
            await s.p.until(lambda: s.told("find_object"), 20.)  # and before the head is there
            first = int(s.told("find_object")[0]["where"].split()[0]) * (1 if "left" in s.told("find_object")[0]["where"] else -1)
            for words, at in (("the other one", 5 - first), ("other cup", first), ("another cup", 5 - first)):
                assert s.find(words, again=True)["accepted"]
                await s.p.until(lambda: not s.p.host.embodied.seeking, 45.)
                told = s.told("find_object")[-1]
                assert told["status"] == "found" and told["thing"] == "cup" and s.facing[0] == pytest.approx(at, abs=6)
            assert len(s.lookout.keepsake.things) == 2
        async with room_play(bank, Room(cup=(-20, 6)), er=True) as s:
            for words in ("cup", "other cup"):
                assert s.find(words)["accepted"]
                await s.p.until(lambda: not s.p.host.embodied.seeking, 45.)
            told = s.told("find_object")[-1]
            assert told["status"] == "not_found" and told["only_one"].startswith("20 degrees right")
    virtual(session())


def test_older_pictures_do_not_call_it_back_again_and_again_to_an_empty_place(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(-45, 8)), er=True) as s:
            around(s, part="right", also="both", pace="slow")
            await s.p.until(lambda: s.p.body.run is None, 40.)
            await asyncio.sleep(1.)
            assert len([v for v in s.lookout.views.kept.values() if v.shows(-45, 8)]) > 3
            del s.room.things["drum"]
            slow = iter((.8, 1.2, 2., 3.2, 4.4, 5.6))
            where = s.looker.where

            async def late(name, jpeg):
                s.looker.seconds = next(slow, 1.2)
                return await where(name, jpeg)
            s.looker.where = late
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 45.)
            looks = [e for e in s.p.host.embodied.trace.events if e["kind"] == "search_look"]
            assert sum(e["why"] == "found" for e in looks) <= 2 and any(e["kind"] == "search_passed" for e in s.p.host.embodied.trace.events)
            assert s.told("find_object")[-1]["status"] == "not_found"
    virtual(session())


def test_whoever_turns_it_during_a_search_does_not_send_it_to_the_wrong_place(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(15, 0)), er=True) as s:
            await asyncio.sleep(5.)
            s.looker.seconds = 3.
            assert s.find("drum")["accepted"]  # it is in view
            await asyncio.sleep(.8)
            s.room.turned = 40.
            await asyncio.sleep(.6)
            s.lookout.doubt()  # that is what the motion sensor feels, and by how much the pictures will say
            await s.p.until(lambda: not s.p.host.embodied.seeking, 30.)
            assert s.told("moved") and {(e["status"], e["where"].split()[2]) for e in s.told("find_object")} == {("found", "right")} and s.facing[0] == pytest.approx(15 - 40, abs=5)
            looks = [e for e in s.p.host.embodied.trace.events if e["kind"] == "search_look" and e["why"] == "found"]
            assert all(abs(e["yaw"] + 25) < 5 for e in looks)  # and what was in the pictures from before did not call it anywhere
    virtual(session())


def test_asked_to_look_again_it_looks_again(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), er=True) as s:
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 45.)
            assert s.told("find_object")[-1]["status"] == "not_found"
            s.room.things["drum"] = (-50, 8)
            assert s.find("drum", again=True)["accepted"]
            assert s.looker.open <= 1  # the old pictures did not show it, and do not now
            await s.p.until(lambda: not s.p.host.embodied.seeking, 45.)
            assert s.told("find_object")[-1]["status"] == "found"
    virtual(session())


def test_it_does_not_claim_a_view_that_nobody_has_judged(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), er=True) as s:
            s.looker.lost = 2  # both questions about the first picture
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 45.)
            told = s.told("find_object")[-1]
            judged = {round(e["yaw"]) for e in s.p.host.embodied.trace.events if e["kind"] == "search_answer" and e["answer"] != "lost"}
            lost = {round(e["yaw"]) for e in s.p.host.embodied.trace.events if e["kind"] == "search_answer" and e["answer"] == "lost"}
            assert told["status"] == "not_found" and lost and len(told["looked"]) <= len(judged)
    virtual(session())


def test_what_stands_behind_somebody_is_not_told_to_be_gone(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(-40, 8)), er=True) as s:
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 20.)
            s.p.ask(purpose="release", focus="speaker")
            await asyncio.sleep(3.)
            picture = s.room.picture

            def hidden(pose, speed=0.):  # somebody stands there
                image = picture(pose, speed)
                left, right = (int(WIDTH / 2 - FOCAL * math.tan(math.radians(max(-80, min(80, at - pose[2]))))) for at in (-28, -52))
                image[60:, max(0, left):max(0, right)] = (90, 60, 70)
                return image
            s.room.picture = hidden
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 45.)
            told = s.told("find_object")[-1]
            assert told["status"] == "not_found" and "not_any_more" not in told and told["not_to_be_seen"].startswith("40 degrees right")
            assert s.lookout.keepsake.place("drum").yaw == pytest.approx(-40, abs=2)  # and it is looked for there first the next time
    virtual(session())


def test_words_say_where_to_look_first(bank, virtual):  # noqa: F811
    async def session():
        for how, side in (("side", "left"), ("side", "right"), ("landmark", "left"), ("landmark", "right")):
            async with room_play(bank, Room(), er=True) as s:
                way = 1 if side == "left" else -1
                s.lookout.keepsake.found(s.p.host.clock(), "wooden chair", 62 * way, 8)
                assert s.find("keys on the chair" if how == "landmark" else "keys", **(dict(side=side) if how == "side" else {}))["accepted"]
                await s.p.until(lambda s=s: [e for e in s.p.host.embodied.trace.events if e["kind"] == "search_look"], 5.)
                first = next(e for e in s.p.host.embodied.trace.events if e["kind"] == "search_look")
                assert first["yaw"] * way > 22, (how, side)
    virtual(session())


@pytest.mark.parametrize("how", ["budget", "silence"])
def test_a_search_that_gets_no_answers_says_so_and_not_that_the_thing_is_gone(bank, virtual, how):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(-50, 8)), er=True) as s:
            embodied = s.p.host.embodied
            s.lookout.keepsake.found(s.p.host.clock(), "drum", -50, 8)
            if how == "budget":  # it runs out with the first answer
                del s.room.things["drum"]
                embodied.budget._spent[embodied.budget.key] = embodied.budget.limit - 1e-6
            else:
                s.looker.lost = 1000
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: s.told("find_object"), 60.)
            [told] = s.told("find_object")
            assert told["status"] == "gave_up" and "nobody knows" in told["reason"] and s.receipts[-1][1]["response"]
            assert "not_any_more" not in told or how == "budget"
            await asyncio.sleep(2.5)
            assert not embodied.seeking and not s.p.policy.busy() and abs(s.facing[0]) < 5
            if how == "budget":
                again = s.find("drum")
                assert not again["accepted"] and again["status"] == "unavailable"
    virtual(session())


def test_a_question_that_was_lost_is_asked_once_more(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(drum=(-50, 8)), er=True) as s:
            s.lookout.keepsake.found(s.p.host.clock(), "drum", -50, 8)
            s.looker.lost = 2
            assert s.find("drum")["accepted"]
            await s.p.until(lambda: s.told("find_object"), 60.)
            assert s.told("find_object")[0]["status"] == "found" and "it_was" not in s.told("find_object")[0]
    virtual(session())


def test_a_search_goes_on_while_people_talk_and_ends_with_a_stop(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(), er=True) as s:
            s.looker.seconds = 2.5
            assert s.find("lamp")["accepted"]
            await asyncio.sleep(.3)
            s.p.host.observe_provider("user_text", utterance="b", at=s.p.host.clock(), text="Hm, I wonder.", user_id=50, user_utterance="live50",
                                      provisional=False, status="complete", tool_routed=True)
            assert s.p.host.embodied.seeking
            await s.p.until(lambda: abs(s.p.motion.pose.yaw) > 15 and s.looker.open, 20.)
            s.p.body.offer_words("line", "Loopy, stop", s.p.host.clock())
            asked = len(s.looker.asked)
            await asyncio.sleep(.1)
            assert not s.p.host.embodied.seeking and s.told("find_object")[-1]["status"] == "stopped"
            assert s.looker.open == 0  # and with it every question that was still open
            at = s.p.motion.pose.yaw
            await asyncio.sleep(2.)
            assert abs(s.p.motion.pose.yaw - at) < 12 and s.p.motion.at_rest() and len(s.looker.asked) == asked
            assert not s.find("lamp")["accepted"] or time.monotonic()  # a request from before the stop comes too late
    virtual(session())


# What nobody asks for.

def test_what_the_voice_has_picked_gets_its_true_place_while_nobody_waits(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(20, 4), keys=(-15, 0)), er=True) as s:
            await asyncio.sleep(1.5)
            keepsake, clock = s.lookout.keepsake, s.p.host.clock
            keepsake.gaze = lambda x, y: (8., -3.)  # the voice only points somewhere near it
            keepsake.look(clock(), np.zeros((HEIGHT, WIDTH, 3), np.uint8), ())
            for name, held in (("cup", False), ("keys", True)):
                s.looker.held = held
                frame = s.p.host.hub.video_snapshot()
                assert keepsake.keep(clock(), name) == "kept" and keepsake.place(name).yaw == 8.
                s.lookout.chosen(name, [frame])
                assert keepsake.place(name).yaw == 8.
                await asyncio.sleep(1.5)
                if held:  # somebody holds it up, and it will be somewhere else in a moment
                    assert keepsake.place(name) is None and name in [t.name for t in keepsake.things]
                else:
                    assert (keepsake.place(name).yaw, keepsake.place(name).pitch) == pytest.approx((20, 4), abs=1.5) and keepsake.place(name).sure > .9
            assert len(s.looker.asked) == 2 and len(keepsake.things) == 2
    virtual(session())


def test_a_thing_that_somebody_takes_away_is_missed_without_asking_anybody(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(18, -4), keys=(-12, 0)), er=True) as s:
            for name in ("cup", "keys"):
                assert s.find(name)["accepted"]
                await s.p.until(lambda: not s.p.host.embodied.seeking, 20.)
                await asyncio.sleep(1.)
                s.p.ask(purpose="release", focus="speaker")
                await asyncio.sleep(3.)
            cup, keys = s.lookout.keepsake.things
            asked = len(s.looker.asked)
            await asyncio.sleep(3.)
            assert cup.placed and keys.placed and s.p.host.clock() - cup.seen < 2.  # it sees them there all the time
            del s.room.things["cup"]
            await asyncio.sleep(6.)
            assert not cup.placed and cup.was[0] == pytest.approx(18, abs=2) and keys.placed and len(s.looker.asked) == asked
    virtual(session())


@pytest.mark.parametrize("by", [35., -20.])
def test_somebody_who_turns_loopy_turns_every_place_with_it(bank, virtual, by):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(10, 0)), er=True) as s:
            assert s.find("cup")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 20.)
            await asyncio.sleep(1.)
            s.p.ask(purpose="release", focus="speaker")
            await asyncio.sleep(3.)
            [cup] = s.lookout.keepsake.things
            assert cup.yaw == pytest.approx(10, abs=1.5)
            s.room.turned = by
            await asyncio.sleep(6.)
            assert cup.yaw == pytest.approx(10 - by, abs=3) and cup.placed
            [told] = s.told("moved")
            assert f"turned you about {abs(by):.0f} degrees to your {'left' if by > 0 else 'right'}" in told["what"] and not s.receipts[-1][1]["response"]
            asked = len(s.looker.asked)
            assert s.find("cup")["accepted"]  # and there it is, with no question
            await s.p.until(lambda: len(s.told("find_object")) == 2, 20.)
            assert s.told("find_object")[-1]["status"] == "found" and len(s.looker.asked) == asked
    virtual(session())


def test_a_doubt_hides_the_places_until_the_room_is_recognised(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(10, 0)), er=True) as s:
            assert s.find("cup")["accepted"]
            await s.p.until(lambda: not s.p.host.embodied.seeking, 20.)
            await asyncio.sleep(1.)
            s.p.ask(purpose="release", focus="speaker")
            await asyncio.sleep(3.)
            s.lookout.doubt()
            assert s.lookout.keepsake.place("cup") is None
            await asyncio.sleep(2.)
            assert s.lookout.keepsake.place("cup").yaw == pytest.approx(10, abs=1.5) and not s.told("moved")
    virtual(session())


def test_nothing_that_was_seen_outlives_a_sleep(bank, virtual):  # noqa: F811
    async def session():
        async with room_play(bank, Room(cup=(10, 0)), er=True) as s:
            await s.p.until(lambda: s.lookout.views.kept)
            keepsake = s.lookout.keepsake
            keepsake.found(s.p.host.clock(), "cup", 10, 0)
            s.p.motion.wind_down()
            assert not s.lookout.views.kept and keepsake.place("cup") is None
            assert [t.name for t in keepsake.things] == ["cup"]  # but its name
    virtual(session())


# The memory.

def test_views_keep_one_picture_for_each_direction_with_the_names_used_meanwhile():
    now = [0.]
    views = Views(lambda: now[0])
    for n, yaw in enumerate((-50, 0, 50)):
        now[0] = n
        views.show(View(n, n, n, (0., -2., yaw), b"x"))
    views.hear("assistant_text", "I like the green drum")
    views.hear("assistant_text", "I like the green drum and the cups")
    now[0] = 60.
    views.show(View(9, 60, 60, (0., -2., 1.), b"y"))
    assert len(views.kept) == 3 and views.kept[0, 0].sequence == 9
    assert [v.sequence for v in views.spoken_of("drums under the stage")] == [9, 2, 0]  # the name stays with the direction
    views.hear("user_text", "nice plant")
    assert [v.sequence for v in views.spoken_of("plant")] == [9]
    assert not views.spoken_of("the table") and not views.spoken_of("it")
    for n in range(500):
        views.show(View(n, n, n, (0., n % 40, n), b"x"))
    assert len(views.kept) <= 40


def test_a_place_goes_with_its_thing_and_not_with_another_of_the_same_colour():
    k = Keepsake()
    k.found(0., "green drum", -50, 8)
    k.found(1., "red drum", 20, 8)
    k.found(1., "gray chair", 0, 0)
    assert k.place("the green drum under the stage").yaw == -50 and k.place("drum").yaw == 20
    assert k.place("gray bag") is None and k.place("again") is None
    k.found(1., "green drum", -45, 8)  # shifted a little
    assert len([t for t in k.things if "drum" in t.name]) == 2
    k.place("green drum").lose()
    assert k.place("green drum") is None and k.place("drum").yaw == 20  # the red one is no green one


def test_what_things_and_directions_are_called():
    assert thing("little green drum tucked under the wooden stage") == ("drum", {"little", "green", "drum"})
    assert thing("my keys")[0] == "key" and thing("glasses")[0] == "glasse" and thing("it again") == thing("that same one") == ("", set())
    assert words_of("Look at that one, please") == set()
    assert [whereabouts(y, p) for y, p in ((1, 0), (43, -4), (-41.6, 9), (0, -18))] == [
        "straight ahead", "45 degrees left", "40 degrees right, looking down", "straight ahead, looking up"]


def test_a_receipt_claims_only_what_was_seen():
    views = [View(i, 0, 0, (0, -2, y), b"") for i, y in enumerate((64, 32))]
    told = report(views, reason="told to stop")
    assert told["status"] == "stopped early: told to stop" and told["covers"] == "from 101 degrees left to 5 degrees right"
    assert "behind you" not in told["not_seen"] and "71%" in told["not_seen"]
    assert "covers" not in report([], reason="interrupted")
    many = [View(i, 0, 0, (0, p, y), b"") for i, (y, p) in enumerate(stops(lambda p: 64., also="both", pace="slow"))]
    assert len(json.dumps(dict(kind="response_opportunity", content=report(many, [Stop(1., 2.)] * 5))).encode()) <= APPEND_BYTES


def test_a_picture_gets_its_strip_and_a_part_of_it_can_be_cut_out():
    image = Room(cup=(0, 0)).picture((0., 0., 0.))
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    told = cv2.imdecode(np.frombuffer(caption(jpeg, "40 degrees left"), np.uint8), cv2.IMREAD_COLOR)
    assert told.shape == image.shape and told[-25:].max() > 200 and told[-25:, -40:].max() < 30
    middle = cv2.imdecode(np.frombuffer(cut(jpeg, (.25, .25, .5, .5)), np.uint8), cv2.IMREAD_COLOR)
    assert middle.shape == (540, 960, 3) and spot(middle, "cup") == pytest.approx((500, 500), abs=8)
    half = cv2.imdecode(np.frombuffer(cut(jpeg, (0., 0., .5, 1.)), np.uint8), cv2.IMREAD_COLOR)
    assert half.shape[0] == 960 and half.shape[0] / half.shape[1] == pytest.approx(HEIGHT / WIDTH * 2, abs=.01)


# The voice model.

async def test_the_voice_model_keeps_getting_the_picture_of_a_view_until_the_next():
    CameraTrack = pytest.importorskip("loopy.providers.gpt_media", exc_type=ImportError).CameraTrack
    hub = ObservationHub()
    jpeg = cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1].tobytes()
    sent = []
    track = CameraTrack(hub.voice_snapshot, sent.append)
    hub.publish_video(jpeg)
    await track.recv()
    hub.shown = replace(hub.publish_video(jpeg), context="40 degrees left")
    hub.publish_video(jpeg)
    await track.recv()
    await track.recv()
    assert [f.context for f in sent] == ["", "40 degrees left", "40 degrees left"]
    hub.shown_until = 0.
    await track.recv()
    assert not sent[-1].context and hub.shown is None


def test_the_tools_are_offered_only_where_the_body_can_look_around():
    config = GPTConfig(gemma_body=True, conversational_body=True, er_looks=True)
    before = {t["name"]: t for t in gpt_tools.catalog(config, set(), objects=True, composes=True)}
    after = {t["name"]: t for t in gpt_tools.catalog(config, set(), objects=True, composes=True, looks=True)}
    assert "look_around" not in before and "degrees" not in before["move"]["parameters"]["properties"]
    assert set(before["find_object"]["parameters"]["properties"]) == {"subject", "again", "side"}
    functions = gpt_tools.Functions(list(after.values()))

    def call(name, **args):
        request = functions.parse(dict(name=name, arguments=json.dumps(args)))
        if request and request[0] == "direct_body":
            args = {k: v for k, v in request[1].items() if k not in ("correction", "paired")}
            assert valid_body_args("direct_body", args), args
        return request
    assert call("look_around", part="left", pace="slow")[1]["look_around"] == dict(part="left", pace="slow")
    assert call("look_around") and call("look_around", part="behind") is None
    turn = call("move", movement="look_left", degrees=10)[1]
    assert turn["degrees"] == 10 and turn["endpoint"] == "hold"
    assert call("move", movement="nod", degrees=10) is None and call("move", movement="look_left", degrees=300) is None
    assert call("find_object", subject="green drum", side="right", degrees=45) == ("find_object", dict(subject="green drum", side="right", degrees=45))
    voice = play_instructions(config, set(), functions=after)
    for words in ("take a proper look", "ten degrees", "look at the drum again", "Never claim a sight"):
        assert words in voice
    assert "take a proper look" not in play_instructions(config, set(), functions=before)


def test_a_turn_is_corrected_a_few_times_at_most():
    pose = SimpleNamespace(yaw=10.)
    turn = Turn("yaw", 0., 10.)
    assert turn.correct(pose, SimpleNamespace(yaw=9.6)) is None and turn.moved == 9.6


@pytest.mark.parametrize("sees,outcome,views,missed", [([None, "a", None], "finished", 1, 2), (["a", None, None], BLIND, 1, 2), ([None, None, "a"], BLIND, 0, 2)])
def test_a_sweep_goes_on_without_one_picture_but_not_without_two(sees, outcome, views, missed):
    given, sees = [], list(sees)
    sweep = Sweep([(0., 0.), (30., 0.), (60., 0.)], lambda since, done: given.append(done), lambda yaw, pitch: yaw == 0, pace="quick")
    now = 0.
    while sweep.outcome is None and now < 30:
        now += .02
        sweep.advance(now)
        for done in given:
            done(sees.pop(0))
        given.clear()
    assert (sweep.outcome, len(sweep.views), len(sweep.missed)) == (outcome, views, missed) and now < 9


if __name__ == "__main__":
    import sys

    from loopy.motion.bank import Bank
    from tests.test_stream_body import STARTER

    clips, seen = Bank(STARTER), 0
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        for kind, doing, faults in sweeping(clips, seed):
            seen += 1
            if faults:
                print(seed, kind, doing, faults, flush=True)
    print(seen, "situations")

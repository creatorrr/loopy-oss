"""What people do on an evening that ``dream`` makes up: who comes and goes, what they say, play, break and forget."""

from __future__ import annotations

import asyncio
import math

import numpy as np

from loopy.perception.curios import Spot
from loopy.perception.watching import Event

from .dream import SPOTS, Someone

# What is going on for a while, and how often in each kind of evening.
PHASES = dict(
    family=dict(touch=.8, shown=.4, impatient=.25, talk=5, among=4, work=4, tease=2, orders=1, song=1.5, freeze=.6, child=1, pet=1, television=1, behind=1, silence=2, bed=.7, cry=.4, scold=.6, machine=1),
    party=dict(touch=.8, shown=.4, impatient=.25, talk=4, among=6, tease=3, song=4, freeze=1.5, orders=1.5, child=1, behind=1.5, machine=.3, work=.5, bed=.3, scold=.5),
    dinner=dict(among=7, work=4, talk=2, machine=3, television=2, pet=1, silence=1, tease=1, behind=.5, bed=.4),
    music=dict(touch=.8, shown=.4, impatient=.25, song=9, freeze=2, talk=2, tease=1, orders=1, among=1, silence=.7, bed=.4),
    tense=dict(touch=.8, shown=.4, impatient=.25, quarrel=4, cry=3, scold=3, talk=2, work=3, among=2, silence=2, tease=2, bed=.4),
    quiet=dict(work=1),
    alone=dict(silence=6, machine=1, pet=1, behind=.5, television=1, bed=.7),
    orders=dict(impatient=1, touch=.5, orders=7, talk=2, song=2, freeze=2, bed=1.2, tease=1),
    child=dict(touch=.8, shown=.4, impatient=.25, child=8, song=1.5, freeze=1.5, talk=1, pet=1, tease=1, orders=1, cry=.5, bed=.5))
PHASES["storm"] = {name: 1 for phases in PHASES.values() for name in phases} | dict(orders=3, impatient=2, bed=2, freeze=2)
CAST = dict(storm=(1, 5), family=(1, 4), party=(3, 5), dinner=(2, 4), music=(1, 4), tense=(2, 3), quiet=(0, 1), alone=(0, 0), orders=(1, 2), child=(2, 3))
KIND = ("ask", "chat", "praise", "joke", "excited", "good_news", "call", "command", "whisper", "correction", "hello", "sorry", "play")


class Evening:
    def __init__(self, world, house):
        self.w, self.p, self.rng = world, house, world.rng
        few, many = CAST[world.kind]
        self.cast = [Someone(self.rng, ("Ada", "Bruno", "Chen", "Dalia", "Emil")[i], young) for i in range(int(self.rng.integers(few, many + 1))) for young in [world.kind == "child" and i == 0 or self.rng.random() < .15]]
        world.people = self.cast
        self.set = Someone(self.rng, "the television")  # it stands somewhere and talks
        self.set.way, self.set.calls = [(0., float(self.rng.choice([-70., 55., 95.])), 3., 5.)], True
        self.hides = Someone(self.rng, "somebody behind her")
        self.hides.calls = True
        self.engaged = None
        self.quiet = world.kind in ("quiet", "alone")

    def some(self, *but):
        here = [s for s in self.w.here() if s not in but]
        return here[int(self.rng.integers(len(here)))] if here else None

    async def rest(self, mean, least=.3, most=60.):
        await asyncio.sleep(float(np.clip(self.rng.exponential(mean), least, most)))

    async def for_a_while(self, seconds):
        end = self.w.now + seconds
        while self.w.now < end:
            yield end - self.w.now

    # Who is there.

    def comes(self, s):
        side = 1 if self.rng.random() < .5 else -1
        s.way = [(0., side * 100., 3.5, 14.)]
        s.here, s.track = True, None
        place = float(np.clip(self.rng.normal(0, 26), -75, 75))
        s.go(self.w.now, place, float(self.rng.uniform(.5, 1.8)), float(self.rng.uniform(-6, 2) if s.child else self.rng.choice([self.rng.uniform(4, 12), 20.], p=[.85, .15])), float(self.rng.uniform(1.5, 5)))
        s.look(self.w.now, "loopy")
        self.w.note(f"{s.name} comes in")

    async def goes(self, s):
        self.w.note(f"{s.name} leaves")
        s.look(self.w.now, "away")
        s.go(self.w.now, math.copysign(105., s.place(self.w.now)[0]), 3.5, 14., 3.)
        await asyncio.sleep(3.2)
        s.here = False

    async def company(self):
        """People come and go, and one or two are there from the beginning."""
        for i, s in enumerate(self.cast):
            if i == 0 or self.rng.random() < .5:
                self.comes(s)
                await self.rest(2, most=8)
        while self.cast:
            await self.rest(150 if self.w.kind == "party" else 700 if self.quiet else 330, 20, 3000)
            s = self.cast[int(self.rng.integers(len(self.cast)))]
            if not s.here:
                self.comes(s)
            elif len(self.w.here()) > 1 or self.rng.random() < .35:
                await self.goes(s)
            else:  # they sit down somewhere else
                s.go(self.w.now, float(np.clip(self.rng.normal(0, 30), -75, 75)), float(self.rng.uniform(.5, 1.8)), s.place(self.w.now)[2], float(self.rng.uniform(1, 5)))

    async def life(self, s):
        """How somebody sits there: what they look at, a nod, a tilt, a wave, a stretch."""
        while True:
            await self.rest(.9 if s.child else 2.2, .3, 30)
            now, u = self.w.now, self.rng.random()
            if not s.here:
                continue
            if s.busy:
                s.look(now, "down" if s.eyes == "loopy" or self.rng.random() < .97 else "loopy")
                if s.eyes == "loopy":
                    await self.rest(1.2, .4, 5)
            else:
                s.look(now, str(self.rng.choice(["loopy", "other", "away", "down"], p=[.62, .16, .14, .08])))
            u += .23 * (s.busy and u > .02)  # who works does little else
            if u < .25:
                self.w.gestured = now
                kind = str(self.rng.choice(["nod", "shake", "tilt"]))
                count, size = int(self.rng.integers(1, 4)), float(self.rng.uniform(5, 14))
                s.moves = [m for m in s.moves if now - m[1] < 5] + [(kind, now, count, size)]
                if kind != "tilt" and self.p.eyes.picture[0] and abs(s.place(now)[0] - self.w.posed(now)[2]) < 30 and s.track:
                    self.gesture(s, kind, now, count, size)
            elif u < .27 and s.eyes == "loopy" or s.child and u < .33:
                self.w.gestured = now
                self.gesture(s, "wave", now, 3, 1.)
            elif s.child and u < .5 or .985 < u < 1.:
                self.w.gestured = now
                s.go(now, float(np.clip(s.place(now)[0] + self.rng.normal(0, 28), -80, 80)), float(self.rng.uniform(.35, 1.5)), s.place(now)[2], float(self.rng.uniform(.8, 4)))

    def gesture(self, s, kind, now, count, size):
        """The eyes tell of it again while it goes on."""
        track, eyes, took = s.track, self.p.eyes, .5 * count

        def told(k):
            row = Event(now, now + .5 * k, self.w.now, track, kind, k, size * 2, .85)
            eyes.told = [e for e in eyes.told if (e.who, e.at) != (track, now)][-6:] + [row]
        for k in range(1, count + 1):
            self.w.later(.5 * k + eyes.lag, lambda k=k: told(k))
        return took

    # What goes on.

    async def phases(self):
        table = PHASES[self.w.kind]
        await asyncio.sleep(3.)
        while True:
            name = str(self.rng.choice(list(table), p=np.array([*table.values()]) / sum(table.values())))
            storm = self.w.kind == "storm"
            long = float(np.clip(self.rng.lognormal(math.log(20 if storm else 75), .8), 5 if storm else 15, 60 if storm else 500))
            if name not in ("silence", "machine", "television", "pet", "behind", "bed", "song", "work", "orders", "impatient") and not self.w.here():
                name = "silence"
            self.w.note(f"== {name}")
            try:
                async with asyncio.timeout(long + (30 if storm else 240)):
                    await getattr(self, name)(long)
            except TimeoutError:
                if self.p.abed:  # she is not left lying there because the phase is over
                    self.p.abed = False
                    await self.p.wake()
            for s in self.cast:
                s.busy = self.w.kind in ("quiet", "dinner") and self.rng.random() < .8

    async def line(self, who, acts, ours, **about):
        who and who.look(self.w.now, "loopy" if ours else "other")
        return await self.w.say(who, acts, ours, **about) if who else None

    async def talk(self, long):
        async for _ in self.for_a_while(long):
            who = self.engaged = self.engaged if self.engaged in self.w.here() and self.rng.random() < .8 else self.some()
            await self.line(who, KIND, True, kind="orders" if self.rng.random() < .04 else None)
            await self.rest(5, 1, 25)

    async def tease(self, long):
        async for _ in self.for_a_while(long):
            who = self.some()
            await self.line(who, ("tease", "tease", "joke", "correction", "argue"), True)
            if self.rng.random() < .3:
                self.w.noise("laugh", who.place(self.w.now)[0] if who else None, -22., 1.2)
            await self.rest(4, .5, 20)

    async def scold(self, long):
        async for _ in self.for_a_while(min(long, 60)):
            await self.line(self.some(), ("scold", "scold", "stop", "argue"), True)
            await self.rest(3, .3, 20)
        await self.rest(20)
        if self.rng.random() < .5:
            await self.line(self.some(), ("sorry",), True)

    async def among(self, long):
        """People talk with each other, and now and then about her."""
        a = self.some()
        b = self.some(a) or a
        async for _ in self.for_a_while(long):
            a, b = b, a
            await self.line(a, ("chat", "ask", "argue", "phone", "joke", "quoted_command", "good_news", "whisper", "count_in"), False, wait=self.rng.random() < .9)
            await self.rest(1.2, .05, 12)
            if self.rng.random() < .04:
                self.w.noise("laugh", a and a.place(self.w.now)[0], -22., 1.5)

    async def quarrel(self, long):
        a = self.some()
        b = self.some(a) or a
        async for _ in self.for_a_while(long):
            a, b = b, a
            await self.line(a, ("argue", "argue", "scold", "correction"), self.rng.random() < .1, wait=self.rng.random() < .75)
            await self.rest(.5, .02, 6)
            if self.rng.random() < .05:
                self.w.noise("bang", level=-12.)

    async def cry(self, long):
        who = self.some()
        async for _ in self.for_a_while(long):
            who = who if who in self.w.here() else self.some()
            who and who.look(self.w.now, "down")
            await self.line(who, ("bad_news", "bad_news", "whisper", "chat"), self.rng.random() < .7)
            self.w.noise(str(self.rng.choice(["odd", "laugh"], p=[.8, .2])), who and who.place(self.w.now)[0], -30., 2.)  # sobs pass for laughter
            await self.rest(8, 1, 40)

    async def work(self, long):
        """They are there and do something else. For two hours nobody says a word."""
        for s in self.cast:
            s.busy = True
        long = long * (6 if self.w.kind == "quiet" else 2)
        async for left in self.for_a_while(long):
            await asyncio.sleep(min(left, float(self.rng.uniform(5, 60))))
            if self.w.kind != "quiet" and self.rng.random() < .05:
                self.w.noise("background", level=-38.)

    async def silence(self, long):
        await asyncio.sleep(long * 2)

    async def machine(self, long):
        """It hums, and clatters every few minutes."""
        now = self.w.now
        side = float(self.rng.uniform(-100, 100))
        self.w.hums = [*self.w.hums[-3:], (now, now + 4 * long, float(self.rng.uniform(-44, -30)), side)]
        if self.p.sounds is not None:
            self.p.sounds.hum(4 * long, side)
        async for left in self.for_a_while(4 * long):
            await asyncio.sleep(min(left, float(self.rng.exponential(70))))
            self.w.noise(str(self.rng.choice(["bang", "background", "odd"])), side, float(self.rng.uniform(-36, -16)))
            if self.w.here() and self.rng.random() < .3 and self.w.kind != "alone":
                await self.line(self.some(), KIND, True)

    async def television(self, long):
        async for _ in self.for_a_while(2 * long):
            if self.rng.random() < .06 and self.w.song is None:
                await self.w.play_song(float(self.rng.uniform(4, 14)))
                self.w.song = None
            elif self.rng.random() < .03:
                self.w.noise(str(self.rng.choice(["laugh", "clap", "bang", "alarm"])), self.set.place(0.)[0], -24., 1.5)
            await self.w.say(self.set, ("chat", "ask", "good_news", "bad_news", "excited", "argue", "stop"), False, tv=True)
            await self.rest(1., .05, 8)

    async def pet(self, long):
        """A goat goes by, and bleats. The eyes see no pets, but a new thing in the room."""
        async for _ in self.for_a_while(min(long, 60)):
            side = float(self.rng.uniform(-70, 70))
            self.w.noise("animal", side, -28., .8)
            await self.rest(12, 1)

    async def child(self, long):
        kid = next((s for s in self.w.here() if s.child), None) or self.some()
        async for _ in self.for_a_while(long):
            u = self.rng.random()
            if u < .55:
                await self.line(kid, ("excited", "play", "ask", "call", "command", "tease", "hello", "stop", "count_in"), True, kind="orders" if self.rng.random() < .25 else None)
            elif u < .8:
                for _ in range(int(self.rng.integers(1, 7))):
                    self.w.noise("clap", kid.place(self.w.now)[0] if kid else None, -20., .1)
                    await self.rest(.4, .15, 2)
            else:
                self.w.noise(str(self.rng.choice(["bang", "laugh", "odd"])), kid.place(self.w.now)[0] if kid else None, -16.)
            await self.rest(2, .1, 12)

    async def behind(self, long):
        """Somebody calls whom she does not see."""
        self.hides.way = [(0., float(self.rng.choice([-1, 1]) * self.rng.uniform(75, 175)), 2., 10.)]
        for _ in range(int(self.rng.integers(1, 4))):
            await self.w.say(self.hides, ("call",), True, kind="orders" if self.rng.random() < .6 else None)
            await self.rest(6, 1, 20)
        if self.rng.random() < .4 and (s := next((s for s in self.cast if not s.here), None)):
            self.comes(s)

    async def orders(self, long):
        async for _ in self.for_a_while(long):
            await self.line(self.some(), ("command", "command", "play", "stop"), True, kind="orders" if self.rng.random() < .3 else None, wait=False)
            if self.rng.random() < .8 and self.w.host.runtime.snapshot.state == "engaged":
                self.p.voice.order()
            await self.rest(3.5, .1, 15)

    async def song(self, long):
        """Songs of every speed, one after the other, talked over or not."""
        for _ in range(int(self.rng.integers(1, 5))):
            playing = asyncio.ensure_future(self.w.play_song(float(np.clip(self.rng.lognormal(math.log(90), .7), 12, 420))))
            try:
                while not playing.done():
                    await self.rest(25, 2)
                    if self.w.here() and self.rng.random() < .35 and not playing.done():
                        await self.line(self.some(), KIND if self.rng.random() < .8 else ("stop",), self.rng.random() < .5, kind="orders" if self.rng.random() < .15 else None)
                await playing
            finally:
                if not playing.done():
                    playing.cancel()
                    self.w.song, self.w.song_over = None, self.w.now
                    if self.p.sounds is not None:
                        self.p.sounds.cut()
            await self.rest(8, .4, 60)
        self.w.song = None
        if self.rng.random() < .4 and self.w.here():
            for _ in range(int(self.rng.integers(3, 12))):
                self.w.noise("clap", level=-20., seconds=.1)
                await asyncio.sleep(float(self.rng.uniform(.12, .3)))

    async def freeze(self, long):
        """The freeze dance, which somebody ends with a word or simply forgets."""
        self.p.voice.ask(perform=dict(rules=[dict(when="music_start", skill="groove", until="music_stop")] + [dict(when="music_stop", skill="freeze", until="music_start")] * int(self.rng.random() < .5)), lease=60.)
        self.p.checks.ordered("game", dict(status="set"))
        begin, gaps, t = self.w.now, [], float(self.rng.uniform(8, 20))
        for _ in range(int(self.rng.integers(2, 7))):
            gaps.append((begin + t, begin + t + float(self.rng.uniform(2, 12))))
            t = gaps[-1][1] - begin + float(self.rng.uniform(5, 20))
        await self.w.play_song(t, gaps=gaps)
        self.w.song = None
        if self.rng.random() < .5:
            await self.line(self.some(), ("stop",), True, kind="orders")

    async def shown(self, long):
        """Somebody holds up a telephone, and she is shown to the people in it."""
        who = self.some()
        for text in ("Look, this is Loopy.", "The magician says hi, Loopy.", "She can drum with her ears.", "Petra, she's a robot with a drum."):
            self.w.book.rows["orders", "room", "quote"] = [dict(who="room", act="chat", text=text, order=False)]
            self.p.eyes.small = ((float(self.rng.uniform(-25, 25)), float(self.rng.uniform(-5, 5))),) * int(self.rng.integers(0, 3))
            await self.line(who, ("quote",), self.rng.random() < .5, kind="orders")
            await self.rest(5, .5, 20)
        self.p.eyes.small = ()

    async def touch(self, long):
        """Somebody strokes her head, shows her a spoon, points at the lamp."""
        for _ in range(int(self.rng.integers(1, 6))):
            self.w.happens = str(self.rng.choice(["pet", "pet", "show_object", "point", "reach"])), self.w.now + float(self.rng.uniform(1, 9))
            await self.rest(12, 2, 60)

    async def impatient(self, long):
        """Sleep, no, wake up, no, sleep: whoever cannot make up their mind."""
        for _ in range(int(self.rng.integers(2, 9))):
            self.p.command(str(self.rng.choice(["sleep", "wake"])))
            await self.rest(1.5, .02, 8)
        await asyncio.sleep(12.)
        if self.w.host.runtime.snapshot.state != "engaged" or self.p.motion.body.state != "awake":
            await self.p.wake()

    async def bed(self, long):
        """She is sent to sleep and woken up again, sooner or later."""
        if self.w.song is None or self.rng.random() < .5:
            await self.p.bed(float(np.clip(self.rng.lognormal(math.log(20), 1.2), .5, 900)))

    # What goes wrong.

    async def trouble(self):
        """A machine that is busy with something else, a link that is lost, a voice model that has to be connected anew, and a hat."""
        t, rng, lost, slow = self.w.traits, self.rng, [], []
        while True:
            await self.rest(45 if self.w.kind == "storm" else 500 if any(t[k] for k in ("slow", "link", "hat", "cut")) else 2400, 15, 2400)
            what = [k for k in ("slow", "link", "hat", "cut") if t[k]]
            if not what:
                continue
            kind = str(rng.choice(what))
            if kind == "slow":
                if self.w.kind == "storm" and sum(self.w.now - x < 660 for x in slow) > 0:
                    continue  # nor would there be anything to see if her body were given up most of the time
                slow.append(self.w.now)
                long = float(rng.uniform(5, 60))
                self.w.note(f"the machine is slow for {long:.0f} s")
                self.p.slow_until, self.p.eyes.lag = self.w.now + long, float(rng.uniform(.5, 1.3))
                for _ in range(int(long / 6)):
                    await self.rest(6, .2, 20)
                    asyncio.get_running_loop().now += float(rng.uniform(.005, .5))  # everything stands still
                    self.p.checks.stalled()
                if rng.random() < .3:
                    self.p.eyes.fault = "TimeoutError"
                    await self.rest(8, 1, 40)
                    self.p.eyes.fault = None
                self.p.eyes.lag = .43
            elif kind == "cut":
                self.w.note("the voice model is connected anew")
                if (provider := self.p.host.provider) is not None:
                    provider.rollover_requested = True
                    provider.over.set()
            elif kind == "link":
                if self.w.kind == "storm" and sum(self.w.now - x < 660 for x in lost) > 1:
                    continue  # after the fourth in ten minutes the app gives the link up, and nothing else would be seen of the evening
                lost.append(self.w.now)
                long = float(rng.lognormal(math.log(3), .9))
                self.w.note(f"the link is lost for {long:.1f} s")
                self.p.checks.stalled(long + 15)
                self.p.link.down = True
                await asyncio.sleep(long)
                self.p.link.down = False
                await asyncio.sleep(20)
            else:
                hat = self.p.host.hats.hat
                if self.p.abed:
                    continue
                self.w.note("a hat is put on" if not hat.on else "the hat is taken off")
                hat.report(self.w.now, not hat.on, next(self.p.packets), 90)

    async def things(self):
        """What there is to look at in the room, some of which is moved."""
        rng = self.rng
        spots = [[float(rng.uniform(-60, 60)), float(rng.uniform(-25, 14)), str(rng.choice(SPOTS)), float(rng.uniform(.3, .9)), -math.inf] for _ in range(int(rng.integers(2, 9)))]
        while True:
            now, seen = self.w.now, []
            yaw = self.w.posed(now)[2]
            for i, (bearing, elevation, colour, pull, news) in enumerate(spots):
                seen.append(Spot(f"spot{i}", bearing, elevation, pull, colour, 1000., news if news > 0 and abs(bearing - yaw) < 40 else -math.inf))
            self.p.eyes.curios.spots = tuple(seen)
            await asyncio.sleep(1.)
            if rng.random() < 1 / 400:
                thing = spots[int(rng.integers(len(spots)))]
                thing[0], thing[4] = float(rng.uniform(-60, 60)), now

    async def sensor(self):
        """The hat says every two seconds whether it is on."""
        hat = self.p.host.hats.hat
        hat.report(self.w.now, False, next(self.p.packets), 90)
        while True:
            await asyncio.sleep(2.)
            hat.report(self.w.now, hat.on, next(self.p.packets), 90)

    def jobs(self):
        yield from (self.phases(), self.company(), self.trouble(), self.things(), *(self.life(s) for s in self.cast), *([self.sensor()] if self.w.traits["hat"] else []))


def script(world, house):
    return [*Evening(world, house).jobs()]

"""Whatever goes on and whatever goes wrong: a stop stops, the limits hold, and nothing outlives whoever began it.

Random situations in the real Play: performances, a model's reactions, dances, company, reflexes, named movements, borrowed
gazes, a loop that stands still for up to 0.4 s, refreshes that never come, sleep and wake. Then an order, and a look at
every pose the writer sent from there on.
"""

import asyncio
import itertools
import math
import sys
import time
import traceback
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.performance import KEEP, Seen
from loopy.judgment.mind import LiveMind
from loopy.judgment.orders import (
    Orders,
    begun,
    explained,
    found,
    lasts,
    mentions,
    stills,
)
from loopy.motion.bank import Bank
from loopy.motion.body import BodyState
from loopy.motion.expression import FIELDS
from loopy.motion.generated import rehearsal_check
from loopy.motion.motion_stream import ACCEL, DT, LIMIT, REFLEXES, SPEED, Beat, Shell
from loopy.motion.moves import bundled_dances
from loopy.motion.reach import CLEARANCE_MM
from loopy.motion.stream_body import Reaction
from loopy.perception.watching import Event
from loopy.runtime.runtime import Channel, Effect, Source
from loopy.sound.room import Halt
from loopy.sound.words import Line
from tests.test_live_scene import person
from tests.test_live_visits import Crowd, tilting, visit
from tests.test_motion_stream import Robot, reaction
from tests.test_stream_body import (
    STARTER,
    VirtualLoop,
    bank,  # noqa: F401
    command,
    play,
    virtual,  # noqa: F401
)

BODY = FIELDS.index("body")
REST = np.array([1.] * 6 + [.001] * 3)  # degrees or metres a second that nobody sees
STALL_S = 2 * DT - 1e-6  # the writer, too, starts an ear from rest after a gap like this
STILL = ("stop", "hold", "freeze")  # after these it stands until it is released
ENDS = ("revoke", "expire", "timeout", "cancel")  # these take a performance's owner away, and it stands until something new begins
MOVES = ("nod", "shake", "wiggle", "look_left", "look_right", "look_up", "look_down", "tilt_left", "tilt_right")
SHORT = ("nod", "shake", "tilt", "startle", "giggle", "bounce", "look", "glance", "double_take", "side_eye", "lean_in", "droop", "sneeze", "ear_perk")
LONG = ("groove", "sway", "headbang", "antenna_dance", "listen", "think", "daydream", "sulk")
MOODS = ("calm", "curious", "delighted", "playful", "sad", "tender", "suspicious")
HOLDS = ("Hold still.", "Loopy, freeze!", "Okay, don't move", "please stay completely still for a second", "Stop.", "Please halt for a while", "Would you not budge an inch?")
WAITS = ("Stop.", "stop", "No, wait", "That's enough, thank you.", "Loopy, stop dancing", "Hold on a second", "Stop! You're making me dizzy.")


class Eyes:
    """Somebody opposite who shifts, tilts their head, nods and waves."""

    fault = None

    def __init__(self, rng):
        self.rng, self.born, self.told = rng, 0., []
        self.side, self.pace, self.tilt = rng.uniform(-35, 35), rng.uniform(.1, .5), rng.uniform(0, 18)

    def forget(self, now):
        self.born, self.told = now, []

    @property
    def picture(self):
        number = int(time.monotonic() * 15)
        at = number / 15 - .41
        if at < self.born + .1:
            return 0, 0., 0., ()
        side, t = float(np.clip(self.side + 12 * np.sin(self.pace * at), -45, 45)), self.pace * at
        return number, at, 0., (person(at, born=self.born, bearing=side, roll=self.tilt * np.sin(3 * t), pitch=6 * np.sin(9 * t), contact=max(0., (at - self.born) % 9. - 4.)),)  # and now and then looks into her eyes

    def events(self, since):
        now = time.monotonic()
        if self.rng.random() < .004:
            self.told = [*self.told[-4:], Event(now - 1., now - .5, now, "p1", str(self.rng.choice(["nod", "shake", "wave"])), 2, 12., .9)]
        return tuple(e for e in self.told if e.noticed > since)


class Ears:
    """A song that comes and goes, now and then a bang, and with ``said`` a word that sounds like stop as often as that."""

    reports, fault, taps = ("bang", "laugh", "music_stop"), None, ()

    def __init__(self, rng, said=None):
        self.rng, self.period, self.said, self.halts = rng, rng.uniform(.4, .75), said, []

    def stops(self):
        out, self.halts = self.halts, []
        if self.said is not None and self.said.random() < .004:
            out.append(Halt(time.monotonic() - .25, "stop", self.said.random() < .5))
        return out

    def forget(self, now):
        pass

    def beat(self, now):
        return Beat(np.ceil(now / self.period) * self.period, self.period) if now % 11 < 8 else None

    def heard(self, now):
        return [Seen("bang", now - .4)] if self.rng.random() < .003 else []

    def harks(self):
        return []

    def names(self, now):
        return [(now - .5, "music", .9, "")] if self.rng.random() < .003 else []

    def speaking(self, now):
        return None


class Words:
    """The quick recogniser, and one line that somebody says."""

    fault = None

    def __init__(self):
        self.said = []

    def lines(self):
        return self.said[-8:]

    def say(self, now, words):
        self.said.append(Line(len(self.said) + 1, now - .8, words, False, now - .25))

    def forget(self, now):
        self.said = []

    def hear(self, *_):
        pass

    def status(self):
        return None


class Song(Ears):
    """The same song all the time, and a word that sounds like stop when a test says so."""

    def __init__(self):
        super().__init__(np.random.default_rng(1))
        self.period, self.began = .5, False

    def beat(self, now):
        return Beat(np.ceil(now / self.period) * self.period, self.period)

    def heard(self, now):
        began, self.began = self.began, True
        return [] if began else [Seen("music_start", now - .3)]

    def names(self, now):
        return []

    def say(self, now, sure=True):
        self.halts.append(Halt(now - .25, "stop", sure))


def tell(p, words, quick=True):
    """Somebody says this. Either the quick recogniser has it now, which is asked with every sound from the microphone, or the conversation."""
    p.count += 1
    if quick:
        if p.body.words is None:
            p.body.senses = (*p.body.senses[:2], Words(), p.body.senses[3])
            p.body.words = p.body.senses[2]
        p.body.words.say(p.host.clock(), words)
        p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=p.count, captured_at=p.host.clock()))
    else:
        p.policy.offer_words(f"u{p.count}", words, p.host.clock())


def stand_still(seconds):
    """The whole loop blocks, as a slow call into the SDK does."""
    asyncio.get_running_loop().now += seconds


def begin(p, rng, race=False):
    """Set something off, as whoever may do so in Play. Returns what it was. In a race it is allowed to come to its own end."""
    share = [.7, .05, .05, .15, .05, 0.] if race else [.3, .2, .15, .2, .1, .05]
    p.began = what = str(rng.choice(["perform", "dance", "react", "named", "look", "nothing"], p=share))
    if what in ("perform", "dance"):
        step = dict(skill=str(rng.choice(SHORT if what == "perform" else LONG)), size=str(rng.choice(["small", "normal", "large", "maximum"])),
                    speed=str(rng.choice(["slow", "normal", "fast"])))
        if what == "dance":
            step["for_s"] = 20
        elif rng.random() < .6:
            step |= dict(target="direction", name=str(rng.choice(["left", "right", "up", "down", "ahead"])))
        steps = [step] + [dict(skill=str(rng.choice(SHORT)))] * int(rng.integers(0, 2))
        plan = dict(style=str(rng.choice(MOODS)), cancel_on=["arrive"], timeout_s=float(rng.uniform(1, 3)) + 9 * race)
        if race and rng.random() < .4:
            step |= {str(rng.choice(["for_s", "hold_s"])): float(rng.uniform(.3, 1.5))}
        if rng.random() < (.6 if race else .3):
            plan["keep"] = [str(k) for k in rng.choice(list(KEEP), int(rng.integers(1, 4)), replace=False)]
        p.perform(*steps, lease=float(rng.uniform(.5, 3)) + 9 * race, **plan)
    elif what == "react":
        p.body.react(p.host.clock(), Reaction("start", str(rng.choice(SHORT + LONG)), "", float(rng.uniform(-60, 60)), str(rng.choice(MOODS)),
                                              float(rng.random()), float(rng.random())))
    elif what == "named":
        p.ask(movement=str(rng.choice(MOVES)), speed=str(rng.choice(["normal", "fast"])), size=str(rng.choice(["normal", "maximum"])),
              cycles=int(rng.integers(1, 4)))
    elif what == "look":
        p.count += 1
        effect = Effect(f"er{p.count}", p.host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION, "look_at", p.host.clock() + 2.)
        p.host.outputs.look_at(effect, float(rng.uniform(-40, 40)), -8., ttl=1.)
    return what


async def disturb(p, rng, seconds):
    """Let time pass with everything that may go wrong in it."""
    end = p.host.clock() + seconds
    while p.host.clock() < end:
        await asyncio.sleep(min(.02 * int(rng.integers(1, 12)), max(.001, end - p.host.clock())))
        chance = rng.random()
        if chance < .06:
            stand_still(float(rng.uniform(.005, .4)))
        elif chance < .12:
            p.body.due = int(rng.integers(4, 60))  # nobody plans for a while
        elif chance < .2:
            p.body.stream.reflex(p.host.clock(), str(rng.choice(list(REFLEXES))), bearing=float(rng.uniform(-60, 60)))
        elif chance < .3:
            p.face = float(rng.uniform(-40, 40)), -9.


def next_end(p):
    """When what has the body now will be over, or its present step, as far as can be told beforehand."""
    now, run = p.host.clock(), p.body.run
    at = p.body.stream.status(now)
    ends = [run._due()[0]] if run is not None else []
    if at["stage"] == "play" and at["rate"] > 0:
        ends.append(now + (at["seconds"] - at["second"]) / at["rate"])
    if p.policy.samples:
        ends.append(p.policy.started + (len(p.policy.samples) - 1) / 50)
    return min((end for end in ends if end >= now), default=now)


async def race(p, rng):
    """Wait until the movement is all but over, and have its lease or its time run out, or the order come, just before that or just after."""
    for _ in range(150):
        if next_end(p) - p.host.clock() < .1:
            break
        await asyncio.sleep(.02)
    late = float(rng.uniform(-.04, .08))  # a movement really ends about 20 ms after that
    end, run, effect = max(p.host.clock() + .002, next_end(p) + late), p.body.run, p.policy.effect
    if run is None or effect is None or rng.random() < .4:
        await asyncio.sleep(end - p.host.clock())
        return None
    kind = str(rng.choice(["expire", "timeout"]))
    run.deadline = end + (kind == "expire")
    object.__setattr__(effect, "expires_at", end + (kind == "timeout"))
    return kind, end


def own_end(run):
    """Becomes [when a performance came to its own end]. That may lie between two ticks, just before an order that the next one obeys."""
    ends, change = [], run._change

    def noted(action):
        change(action)
        if run.outcome is not None:
            ends.append(run.now)

    run._change = noted
    return ends


def spoken(p):
    """The same said by somebody in the room. What was asked for before that and only arrives now is refused."""
    tell(p, str(p.voice.choice(WAITS if p.policy.busy() and p.voice.random() < .6 else HOLDS)), p.voice.random() < .6)
    if p.voice.random() < .4 and p.body.stopped_at > 0:
        assert p.perform(dict(skill="groove", for_s=5))["status"] == "rejected"


def order(p, rng):
    """(what was ordered, when it counts from). None when it does not apply to what is going on."""
    now, run = p.host.clock(), p.body.run
    kind = str(rng.choice([*STILL, "interrupt", *ENDS, "release", "another"]))
    if kind in ENDS and (run is None or p.policy.effect is None):
        kind = "stop"
    if kind in ("expire", "timeout"):
        kind = "expire" if p.policy.effect.expires_at < run.deadline else "timeout"
    if kind in STILL and p.voice.random() < p.said:
        spoken(p)
    elif kind == "stop":
        p.stop()
    elif kind in ("hold", "freeze"):
        p.perform(dict(skill=kind, for_s=5))
    elif kind == "interrupt":
        p.host.runtime.interrupt()
    elif kind == "revoke":
        p.host.runtime.revoke_effect(p.policy.effect.id)
    elif kind == "expire":
        now = p.policy.effect.expires_at
    elif kind == "timeout":
        now = run.deadline
    elif kind == "cancel":
        p.body.seen.append(Seen("arrive", now))
    elif kind == "release":
        p.ask("Resume.", purpose="release")
    else:
        begin(p, rng)
    return kind, now


def playing(p):
    """The clip that is moving the body and its second, or None."""
    stream, now = p.body.stream, p.host.clock()
    if stream.plan is None or now - p.body.stepped > .2 or (at := stream.status(now))["stage"] != "play":
        return None
    return stream.plan.acts[stream._index(now)].clip, at["second"]


def goes_on(before, after):
    """Whether that is the same clip further on, and not the same one begun anew by somebody else."""
    return before is not None and after is not None and before[0] is after[0] and after[1] >= before[1]


def cornered(x, pace, lagged, shell, now):
    """Whether even the quickest stop within ACCEL would have come too close to the shell. Then it has to be quicker."""
    left = np.maximum(abs(pace) - ACCEL * DT * np.arange(1, 1 + len(lagged))[:, None], 0.)
    way = x[2] + np.sign(pace) * np.cumsum(left * DT, axis=0)
    return (abs(way) > LIMIT).any() or shell.rehearse(way, lagged, now).min() < CLEARANCE_MM + .02


def broken(kind, first, times, rows, shell):
    """Names of the rules that the poses written from ``first`` on break. The three before it say how fast the body was going."""
    if not 3 <= first < len(times) - 3:
        return []
    t, x = times[first - 3:first + 25], rows[first - 3:first + 25]
    gaps = np.diff(t)
    stalled = gaps >= STALL_S
    pace = np.diff(x, axis=0) / np.where(stalled, DT, gaps)[:, None]
    pace[:2] = np.clip(pace[:2], -SPEED, SPEED)  # after a gap the writer lets others make up for two ticks in one, which is no speed
    change, eps, found = np.diff(pace, axis=0)[1:], .02 * ACCEL * DT, []
    lagged = np.interp(t[3:] - .26, times, rows[:, BODY])
    if kind != "another":
        longest = np.maximum(gaps[2:], gaps[1:-1])
        waited = stalled[2:]  # nothing was sent for so long that the body had come to rest
        if (abs(change)[~waited] > ACCEL * longest[~waited, None] + eps).any() and not cornered(x, pace[1], lagged, shell, t[3]):
            found.append("jolt")
    if kind in (*STILL, *ENDS, "interrupt"):
        before = np.where(stalled[2:, None], 0., pace[1:-1])
        rests = (abs(pace[1:]) <= REST).all(axis=1)
        rest = max(0, int(rests.argmax()) - 1) if rests.any() else len(rests)
        if rest > 15:
            found.append("goes on")
        if kind in STILL:
            rest = len(rests)
        if (pace[2:] * np.sign(before) < -eps)[:rest].any() or (abs(pace[2:]) > abs(before) + eps)[:rest].any():
            found.append("speeds up")
    still = shell.rehearse(np.repeat(x[2:3], 5, axis=0), np.interp(t[2] + DT * np.arange(5) - .26, times, rows[:, BODY]), t[2]).min()
    if shell.rehearse(x[3:], lagged, t[3]).min() < min(still, CLEARANCE_MM) - .05:
        found.append("too close")
    return found


class Watch:
    """The clearance on every tick on which the stream moves the head, with the torso as late as it really is."""

    def __init__(self, p):
        self.found, self.last, self.step = [], math.inf, p.motion.step
        self.p, p.motion.step = p, self.watched

    def watched(self, now, dt):
        stream, before = self.p.body.stream, len(self.p.motion.written)
        out = self.step(now, dt)
        if before and stream.sampled_at == now and not self.p.motion.embodied_gaze():
            sent = self.p.motion.written
            late = np.interp(now - .26, [t for t, _ in sent], [row[BODY] for _, row in sent])
            row = np.array([sent[-1][1]])
            row[:, FIELDS.index("y")] *= .999  # the head may go sideways to where the table ends, and a hair beyond it says 0 for unknown
            gap = float(stream.shell.rehearse(row, np.array([late]), now)[0])
            if gap < min(self.last, CLEARANCE_MM) - .05:
                self.found.append((round(now, 3), round(gap, 2)))
            self.last = gap
        else:
            self.last = math.inf if stream.sampled_at == now else -math.inf  # where somebody else has left it is not the stream's doing
        return out


async def session(clips, seed, rounds, races=False, said=0.):
    """[(order, what was going on, rules broken)] of one waking day. With ``races`` every order comes as a movement ends by itself.
    ``said`` is the share of orders to be still that somebody in the room gives instead of System 2."""
    rng, results = np.random.default_rng(seed), []
    tick = itertools.count()
    slow = rng.choice([0., 0., .0015])
    senses = dict(eyes=Eyes(rng), mind=LiveMind()) if rng.random() < .5 else {}
    unsure = np.random.default_rng((seed, 2)) if said else None
    async with play(clips, clock=lambda: next(tick) * slow, ears=Ears(rng, unsure) if rng.random() < .7 else None, **senses) as p:
        p.face, watch = (float(rng.uniform(-40, 40)), -9.), Watch(p)
        p.voice, p.said = np.random.default_rng((seed, 1)), said
        for _ in range(rounds):
            await disturb(p, rng, float(rng.uniform(.1, 1.2)))
            doing = [begin(p, rng, races)]
            await disturb(p, rng, float(rng.choice([.03, .1, .16, .3, .6, 1.2])))
            if rng.random() < .25:
                doing.append(begin(p, rng, races))
                await disturb(p, rng, float(rng.choice([.03, .1, .16, .3, .6])))
            if rng.random() < .25:
                stand_still(float(rng.uniform(.005, .4)))
            ordered = await race(p, rng) if races else None
            kept = p.body.run.plan.kept - set(KEEP["gaze"]) if p.body.run is not None else ()
            asked, lent = p.body.run.start if kept else 0., p.body.effect.expires_at if p.body.effect is not None else math.inf
            clip, run = playing(p), p.body.run
            over = own_end(run) if run is not None else []
            kind, since = ordered or order(p, rng)
            if rng.random() < .2:
                stand_still(float(rng.uniform(.005, .4)))
            p.motion.effective = None
            if timed := since > p.host.clock():
                await asyncio.sleep(since - p.host.clock() - .001)
            shell, first = Shell(rehearsal_check(p.motion.reach)), len(p.robot.rows)
            others = p.motion.embodied_gaze() or bool(p.policy.samples) or bool({"named", "look"} & {*doing, p.began})
            taken = kind in ENDS and (run.outcome is not None or p.motion.embodied_gaze() or p.policy.samples) or kind == "release" and others
            await asyncio.sleep(.05)
            if taken or kind in ENDS and over and over[0] < since:
                kind = "another"  # somebody else has the body, or it was over before that
            faults = ["outlives its owner"] if kind in (*ENDS, "stop", "interrupt") and goes_on(clip, playing(p)) else []
            await asyncio.sleep(.65)
            times, rows = np.array(p.robot.times), np.array(p.robot.rows)
            if kind != "another" or not others:
                faults += broken(kind, int(np.searchsorted(times, since)) if timed else first, times, rows, shell)
            if kept and (part := rows[(times > asked + .5) & (times < min(since, run.now, lent))][:, [FIELDS.index(k) for k in kept]]).size and np.ptp(part, axis=0).max() > 1e-6:
                faults.append("moves what was to be left alone")
            if watch.found:
                faults.append("moves too close")
                watch.found.clear()
            results.append((kind, "+".join(doing), tuple(faults)))
            assert p.body.total_failures == 0, p.body.broken
            assert (p.body.mind is None) == (not senses) and (p.body.ears is None) == (p.body.senses[0] is None)  # none of them failed
            if p.policy.spoken_hold:
                tell(p, "You can move again.", p.voice.random() < .6)
                assert not p.policy.spoken_hold
            elif kind in STILL:
                p.ask("Resume.", purpose="release")
            if rng.random() < .04:
                assert command(p.host, "sleep", f"sleep{p.count}")["accepted"]
                await p.until(lambda: p.motion.body.state == BodyState.ASLEEP and p.host.runtime.snapshot.resources_closed)
                p.count += 1
                await p.wake()
    return results


def situations(clips, seed, rounds=8, races=False, said=.5):
    """One session in virtual time."""
    async def inline(call, *args, **kwargs):
        return call(*args, **kwargs)

    loop, real = VirtualLoop(), (time.monotonic, asyncio.to_thread)
    time.monotonic, asyncio.to_thread = loop.time, inline
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(session(clips, seed, rounds, races, said))
    finally:
        time.monotonic, asyncio.to_thread = real
        asyncio.set_event_loop(None)
        loop.close()


@pytest.mark.parametrize("first", range(0, 40, 5))
def test_whatever_goes_on_a_stop_stops_and_nothing_outlives_its_owner(bank, first):  # noqa: F811
    """320 situations. The same with 20,000 of them: python tests/test_stops.py 0 2500."""
    broken = [(seed, kind, doing, faults) for seed in range(first, first + 5) for kind, doing, faults in situations(bank, seed) if faults]
    assert not broken


@pytest.mark.parametrize("seed,races", [(74007, False), (80059, False), (83, True), (401972, True)])
def test_what_once_broke_a_rule_stays_mended(bank, seed, races):  # noqa: F811
    """A torso read as late or not late at all, a reflex sent unchecked, and a head at the very limit. Each was one in tens of thousands."""
    assert not [found for *found, faults in situations(bank, seed, races=races, said=0.) if faults]


@pytest.mark.parametrize("words,orders", [
    ("Turn 30 degrees to the left. And stay there.", []), ("Loopy. And stay there.", ["stop"]), ("Look at me. Stay there.", ["stop"]), ("Look at me. And stop.", ["stop"]),
    ("Hold still.", ["hold"]), ("Freeze right there.", ["hold"]), ("don't move", ["hold"]), ("Could you please stay still for ten seconds?", ["hold"]),
    ("stop", ["stop"]), ("Stop! You're making me dizzy.", ["stop"]), ("no no no stop", ["stop"]), ("That is enough, thank you.", ["stop"]), ("wait", ["stop"]),
    ("oh my god stop", ["stop"]), ("three two one freeze", ["hold"]), ("I told you to stop!", ["stop"]), ("halt halt", ["stop"]), ("ruby hold still", ["hold"]),
    ("Nod twice Stop", ["stop"]), ("look around the whole room— all of it Okay, enough looking— shake your head", ["stop"]), ("My favorite Dance for me", ["dance"]),
    ("Dance for me. No, wait, stop.", ["dance", "stop", "stop"]), ("Hold.", ["stop"]), ("You're shaking the table, stop it!", ["stop"]), ("You can move again.", ["release"]), ("Stop! Go!", ["stop", "go"]), ("Go!", ["go"]), ("Go away.", []), ("Let it go.", []), ("Go to sleep.", []),
    ("Can you dance?", ["dance"]), ("don't talk can you dance", ["dance"]), ("Loopy, dance until I say stop!", ["dance"]), ("okay, start dancing", ["dance"]), ("Stop dancing.", ["stop"]), ("No more dancing!", ["stop"]), ("Please don't dance.", ["stop"]),
    ("Go on!", ["go"]), ("Okay, again!", ["go"]), ("Chalo, phir se", ["go", "go"]), ("शुरू करो", ["go"]), ("Stop. Go!", ["stop", "go"]), ("carry on", ["release"]),
    ("Go away.", []), ("I want more.", []), ("He said go on", []), ("ready, set, go", []), ("और बताओ", []), ("When I say so, go.", []), ("रुको stop", ["stop"]),
    ("Go on, tell me a story.", []), ("Chalo, ab kuch aur karte hain", []), ("चलो, ठीक है", []), ("और?", []), ("Okay go, I'm done", []), ("Chalo, that's enough.", ["go", "stop"]), ("रुको, wait", ["stop", "stop"]), ("Go! I love this song.", ["go"]),
    ("Do you like to dance?", []), ("When I clap, dance.", []), ("The dance was great.", []), ("he asked can you dance", []), ("No dancing.", []), ("I love to dance.", []),
    # Nobody tells it to stop here.
    ("Stop by the shop later.", []), ("Don't stop!", []), ("Should I stop?", []), ("Hold this for me.", []), ("Don't move the cup.", []), ("I can't wait.", []), ("Wait for it...", []), ("I told you to stop smoking.", []),
    ("She said, \"Stop!\"", []), ("When the music stops, freeze.", []), ("Freeze when I clap.", []), ("Dance for ten seconds, then freeze.", ["dance"]),
    ("Nod twice and stop.", []), ("Look left and hold still.", []), ("The red one, wait, no, the blue one.", []), ("You have to hold still to be a statue.", []),
    # Nobody paused long enough for a full stop, or the quick recogniser wrote none.
    ("I am setting you on the ledgeWould you not budge an inch", ["hold"]), ("I am setting you on the ledgeWould you not budge an inchPlease halt for a while", ["hold", "stop"]),
    ("The goose is on the roofCan you please not budgeJust freeze", ["hold", "hold"]), ("the goose is on the roof could you please not move", ["hold"]), ("the kettle sings can you please not budge", ["hold"]),
    ("i am setting you on the ledge would you not budge an inch", ["hold"]), ("Could you please not move?", ["hold"]), ("Try not to budge.", ["hold"]), ("I told you not to move.", ["hold"]),
    ("Hold still for 10 seconds", ["hold"]), ("don't move for 2 minutes", ["hold"]),
    ("Why can you not move?", []), ("She asked can you not move", []), ("Can you not move the anchor?", []), ("He will not move.", [])])
def test_only_what_is_plainly_an_order_to_be_still_is_one(words, orders):
    assert found(words)[0] == orders


@pytest.mark.parametrize("lines,orders", [
    ("Ruko!|रुको!|ruk jao|रुक जाओ, लूपी|Arre, ruko yaar|ruko na|Bas!|बस करो|bas, ho gaya|band karo|डांस बंद करो|thehro|ठहर जाओ|stop karo|acha bas|theek hai bas|ruk jaa|ek do teen ruko|Maine kaha ruko|रुको ज़रा", {"stop"}),
    ("mat hilo|हिलना मत|freeze ho jao", {"hold"}),
    # It is told not to stop, or of somebody's stop, or of one to come, or of something else.
    ("ruko mat|मत रुको|band mat karo|usne bola ruko|उसने बोला \"रुको\"|कहानी में बच्चे ने stop चिल्लाया|\"Ruko!\" usne kaha|\"Stop!\" she said.|jab main bolun ruko|जब मैं बोलूँ, रुको|"
     "gaana khatam hone ke baad ruko|jab tak main stop na bolun nachte raho|फिर रुको|वो रुक गया|bas stand kahan hai|बस मैं यही बोल रहा था|टीवी बंद करो|stop in ten seconds|the kid yelled stop", set())])
def test_a_stop_is_understood_in_both_languages_of_the_house_and_so_is_what_is_none(lines, orders):
    for line in lines.split("|"):
        assert {"stop", "hold"} & set(found(line)[0]) == orders, line


@pytest.mark.parametrize("lines,plain", [
    ("stop|Stop!|okay, stop|Loopy. Stop.|no, wait, stop|stop stop stop|Please halt for a while.|can you stop for half a moment|stop there|I said stop|Stop, I need to tie the boat|Stop! You're making the geese dizzy.|stop what you're knitting|"
     "stop moving|freeze|hold still|don't move|stay still|just halt there, please|halt for half a second|can you please just not move|don't budge for half a second|would you not budge for a minute|That's the harbour Please halt for a while|Stop, that's enough", True),
    # Said to sad news, in fun, of something else or to somebody else. Nor does "carry on" stop anything.
    ("Alright, carry on|wait, wait, wait, wait|wait|hold on|that's enough|Stop it, you silly turnip.|stop it|stop you're one hilarious walrus|Stop, that joke is killing the goose|Stop! What an adorable trumpet.|Stop! The funny goose is back.|don't stop|the bus stop|I can't stop laughing|stop laughing|"
     "Stop! No way!|Stop, no way|Bruno, stop!|Stop, Bruno!|stop bruno|you can please just halt now|let's stop here|stop and think|we should stop|she yelled stop|when I say stop|why would the tuba stop", False)])
def test_a_plain_wish_for_stillness_is_told_from_every_other_stop(lines, plain):
    for line in lines.split("|"):
        assert stills(line) == plain, line


@pytest.mark.parametrize("line,seconds", [("Hold still for two minutes", 120), ("don't move for 45 seconds", 45), ("Stop for half a minute.", 30), ("Would you not budge for a minute", 0), ("please halt for a minute", 0), ("Wait here for two minutes. Now freeze!", 0), ("", 0),
                                          ("don't twitch for sixty seconds", 60), ("freeze for fifty-five seconds", 55), ("hold still for four minutes", 240)])
def test_only_a_time_that_somebody_counts_is_one(line, seconds):
    assert lasts(line) == seconds


def test_a_withdrawn_dance_never_starts_from_a_late_caption():
    orders = Orders()
    assert orders("a", "Dance for me. No, never mind.") == ("stop", True)
    assert orders("b", "Dance for me no never mind") == ("stop", True)
    assert orders("c", "Dance for me") == ("dance", True)
    assert orders("c", "Dance for me, actually cancel that.") == ("stop", True)
    assert orders("d", "Never mind. Dance for me.") == ("dance", True)
    assert found("Dance until I say never mind.")[0] == ["dance"]
    assert not found("Never mind the rain.")[0]


def test_an_order_is_told_once_and_taken_back_when_the_line_goes_on_to_mean_something_else():
    orders, line = Orders(), "okay stop dancing please and hold still for a second".split()
    told = [orders("a", " ".join(line[:i + 1]))[0] for i in range(len(line))]
    assert [t for t in told if t not in ("", "other")] == ["stop", "hold"]  # and it never wavers between two words
    assert orders("a", " ".join(line)) == ("", True)
    assert [orders("b", words)[0] for words in ("Freeze", "Freeze when", "Freeze when I say so")] == ["hold", "taken back", ""]
    assert orders("c", "Stop.") == ("stop", True) and orders("c", "Stop. Now nod.") == ("other", False)


@pytest.mark.parametrize("lines,why", [
    # The words say themselves that it is no order. So do these when they come without a pause or a full stop.
    ("Don't stop|I can't wait|keep dancing till I say stop|she said okay Loopy stop|why did you stop|make it stop|did Loopy stop|we should really stop|I want him to freeze|the third stop|that's the bus stop|"
     "stop by the|wait for it|when I clap we stop|is it still|he is stopping|it means still you know|okay I'll wait|I wish he'd stop", True),
    # And here they do not. The recogniser had a name wrong, or did not know that somebody paused.
    ("a cake Lukey stop|there is a kite above me stop|the gulls love you halt|too fast please stop|the tuba start it wait|one more step and you drop hold still|stay still Lucky|halt still|"
     "one two and freeze|or it still|does it bite me Loopy stop|and then you stop", False)])
def test_words_that_are_no_order_say_so_or_may_have_been_written_down_wrongly(lines, why):
    for line in lines.split("|"):
        assert mentions(line) and not {"stop", "hold"} & set(found(line)[0]) and explained(line) == why, line


def test_a_laugh_and_what_is_said_after_a_stop_do_not_hide_it():
    """GPT-Live writes a laugh in brackets, and the quick recogniser no pauses."""
    for line in ("[laugh] Stop!", "That goose is so silly [laugh ] Stop", "Oh Loopy, [laugh ] stop, not again", "hey stop who gave you that trumpet", "oh Loopy stop not again"):
        assert found(line)[0] == ["stop"], line
    assert found("I said [laugh] don't stop") == ([], False) == found("She said [chuckle ] stop")


def test_a_name_begins_an_order_in_the_middle_of_a_line_and_a_piece_of_a_word_is_none():
    assert found("the goose is on the wrong boat okay Loopy stop") == (["stop"], True)
    assert found("there goes the goose okay Lupe stop") == (["stop"], True) == found("okay Lukey stop")
    for line in ("he said okay Loopy stop", "why did Loopy stop", "you tell her okay Loopy stop", "and he goes hey Loopy stop"):
        assert found(line)[0] == [], line
    assert begun("stop st") and begun("okay wai") and not begun("stop") and not begun("you're free")


def rests(p, since, still=3.):
    """How many ticks after an order the last movement was. Head, torso and ears."""
    rows, times = np.array(p.robot.rows), np.array(p.robot.times)
    first = int(np.searchsorted(times, since))
    moved = np.flatnonzero((abs(np.diff(rows[first:], axis=0)) > REST / 50).any(axis=1))
    assert times[-1] - since > still
    return int(moved[-1]) + 1 if len(moved) else 0


@pytest.mark.parametrize("who", ["somebody", "system 2"])
def test_a_routine_that_is_asked_for_after_a_stop_ends_the_stop(bank, virtual, who):  # noqa: F811
    """One of System 2's own ends with it as well. Else she would dance the routine and then stand still for what is left of the 20 seconds."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind()) as p:
            p.motion.libraries["pollen_dance"] = bundled_dances()
            await asyncio.sleep(2.)
            p.stop() if who == "system 2" else tell(p, "Hold still.")
            await asyncio.sleep(5.)
            assert p.policy.hold_until > p.host.clock()
            assert p.ask(performance="torso_twist")["status"] == "accepted" and not p.policy.hold_until
            await p.until(lambda: p.motion.take is not None, 2.)
            await p.until(lambda: p.motion.take is None)
            over = p.host.clock()
            await asyncio.sleep(4.)
            assert np.ptp(p.robot.since(over + 1.), axis=0).max() > .3  # and she lives

    virtual(session())


@pytest.mark.parametrize("quick", [True, False])
@pytest.mark.parametrize("busy", ["groove", "listen", "just asked", "standing rule", "named", "look and hold", "robotics", "routine", "routine asked",
                                  "own", "nothing"])
def test_whoever_says_hold_still_stops_whatever_goes_on_from_the_next_tick(bank, virtual, busy, quick):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind()) as p:
            await asyncio.sleep(2.)
            if busy in ("groove", "listen", "just asked"):
                assert p.perform(dict(skill="groove" if busy == "just asked" else busy, for_s=20))["status"] == "accepted"
            elif busy == "standing rule":
                p.perform(rules=[dict(when="arrive", skill="groove", for_s=20)])
                p.body.seen.append(Seen("arrive", p.host.clock()))
            elif busy == "named":
                p.ask(movement="shake", cycles=8, speed="slow")
            elif busy == "look and hold":
                p.ask(movement="look_left", speed="slow", endpoint="hold")
            elif busy == "robotics":
                effect = Effect("er", p.host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION, "look_at", p.host.clock() + 6.)
                assert p.host.outputs.look_at(effect, -40., -8., ttl=5.).startswith("Queued")
            elif busy in ("routine", "routine asked"):
                p.motion.libraries["pollen_dance"] = bundled_dances()
                p.body.react(p.host.clock(), Reaction("start", "sway", "", 0., "playful", .8, .5))
                await asyncio.sleep(1.)
                assert p.ask(performance="torso_twist")["status"] == "accepted"
                assert p.motion._pending_head is not None  # it waits for the body to come to rest
            elif busy == "own":
                p.body.react(p.host.clock(), Reaction("start", "sway", "", 0., "playful", .8, .5))
            await asyncio.sleep(.06 if "asked" in busy else .5 if busy in ("robotics", "look and hold") else 1.2)
            assert p.policy.busy() == (busy not in ("own", "nothing"))
            before = np.diff(p.robot.rows[-4:], axis=0)
            if busy not in ("nothing", "just asked", "listen"):  # whoever listens hardly moves
                assert abs(before[-1]).max() > .02  # it moves
            at = p.host.clock()
            tell(p, "Hold still.", quick)
            await asyncio.sleep(.02)
            tell(p, "Hold still.", not quick)  # the other one has it as well, a moment later
            await asyncio.sleep(4.)
            assert rests(p, at) <= 15 and p.policy.spoken_hold and p.body.run is None and not p.body.rules.rules
            assert p.policy.shared_context(p.host.clock())["body"] == "still requested"
            p.host.runtime.interrupt()  # nor does talking to it end that, or another System 2 that takes over
            assert (await p.host.runtime.replace_provider()).accepted
            await asyncio.sleep(1.)
            assert rests(p, at) <= 15
            tell(p, "Okay, you can move again.", quick)
            assert not p.policy.spoken_hold and not p.policy.hold_until
            await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(at + 5.5), axis=0).max() > .5  # and it lives
            tell(p, "Hold still.", quick)
            assert command(p.host, "sleep")["accepted"] and not p.policy.spoken_hold

    virtual(session())


@pytest.mark.parametrize("wait", [.02, .06, .3, 1.])
def test_a_routine_that_waits_for_the_body_to_rest_is_stopped_too(bank, virtual, wait):  # noqa: F811
    """System 2 asked for it and took it back while the body still braked, and it began all the same."""
    async def session():
        async with play(bank) as p:
            p.motion.libraries["pollen_dance"] = bundled_dances()
            await asyncio.sleep(1.)
            p.body.react(p.host.clock(), Reaction("start", "sway", "", 0., "playful", .8, .5))
            await asyncio.sleep(1.)
            assert p.ask(performance="torso_twist")["status"] == "accepted"
            await asyncio.sleep(wait)
            at = p.host.clock()
            p.stop()
            await asyncio.sleep(4.)
            assert rests(p, at) <= 15

    virtual(session())


@pytest.mark.parametrize("words", ["Hold still.", "Stop.", "No, never mind."])
def test_a_routine_that_was_asked_for_before_a_stop_does_not_begin_after_it(bank, virtual, words):  # noqa: F811
    """It went past the check that every other request has to pass, and turned a Loopy that was holding still by 44 degrees."""
    async def session():
        async with play(bank) as p:
            p.motion.libraries["pollen_dance"] = bundled_dances()
            await asyncio.sleep(1.)
            p.perform(dict(skill="groove", for_s=20))
            await asyncio.sleep(1.)
            at = p.host.clock()
            tell(p, words)
            await asyncio.sleep(.5)
            assert p.ask(performance="torso_twist")["status"] == "rejected"
            await asyncio.sleep(3.2)
            assert rests(p, at) <= 15 and p.policy.spoken_hold
            tell(p, "Okay, now do the torso twist")
            assert p.ask(performance="torso_twist")["status"] == "accepted" and not p.policy.spoken_hold
            at = p.host.clock()
            await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(at), axis=0)[BODY] > 10

    virtual(session())


def test_stop_is_for_what_was_asked_and_its_own_judgment_answers_what_may_be_meant_for_anybody_otherwise(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            tell(p, "That's enough.")
            assert not p.policy.spoken_hold
            assert p.perform(dict(skill="nod"))["status"] == "rejected"  # it had been asked for before that
            await asyncio.sleep(4.1)
            for words, stops in (("Stop", True), ("That's enough.", True), ("Wait a second", True), ("What a lovely dance", False), ("She said stop", False)):
                assert p.perform(dict(skill="groove", for_s=20))["status"] == "accepted"
                await asyncio.sleep(1.5)
                run = p.body.run
                tell(p, words)
                assert (run.outcome == "told to stop") == stops == p.policy.spoken_hold
                tell(p, "You can move again.")
                assert not p.policy.spoken_hold

    virtual(session())


async def by_herself(p):
    """She only moves of her own accord, and nobody has asked her for anything for a while."""
    await asyncio.sleep(4.)
    await p.until(lambda: p.host.clock() - p.body.shown_at > 5.1, limit=60)
    p.body.react(p.host.clock(), Reaction("start", "listen", "", 0., "curious", .8, .5))
    await asyncio.sleep(.6)


@pytest.mark.parametrize("quick", [True, False])
@pytest.mark.parametrize("words", ["Stop.", "Please halt for a while", "Would you not budge an inch?", "Freeze!", "Don't move", "stay still", "I am setting you on the ledgeWould you not budge an inchPlease halt for a while"])
def test_a_plain_wish_for_stillness_holds_her_also_when_she_only_moves_by_herself(bank, virtual, words, quick):  # noqa: F811
    """Whoever asks for it has her in their hands, maybe. Then it isn't enough that she understands. Ears and head have to be still as well."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind()) as p:
            await by_herself(p)
            at = p.host.clock()
            tell(p, words, quick)
            await asyncio.sleep(.7)
            assert p.policy.spoken_hold and p.body.doubt is None and p.policy.hold_until - at == pytest.approx(20., abs=.7)
            await asyncio.sleep(15.)
            assert rests(p, at) <= 12
            await asyncio.sleep(6.)
            assert not p.policy.hold_until and not p.policy.spoken_hold  # and it ends by itself
            tell(p, words, quick)
            await asyncio.sleep(1.)
            assert p.policy.spoken_hold
            tell(p, "Alright, carry on")
            assert not p.policy.spoken_hold

    virtual(session())


@pytest.mark.parametrize("words", ["Alright, carry on", "wait, wait, wait, wait", "Stop it, you silly turnip", "stop you're too silly for words", "Don't stop", "the bus stop", "I can't stop laughing", "Stop by the harbour", "Bruno, stop!"])
@pytest.mark.parametrize("every", [.1, .9])  # so long after each other its words are written down. She rests for a moment at the first, or even stands
def test_what_is_no_wish_for_stillness_does_not_freeze_her(bank, virtual, words, every):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind()) as p:
            await by_herself(p)
            for i in range(len(words.split())):
                p.policy.offer_words("u", " ".join(words.split()[:i + 1]), p.host.clock())
                await asyncio.sleep(every)
            await asyncio.sleep(.7)
            assert not p.policy.spoken_hold and not p.policy.hold_until and p.body.doubt is None
            before = p.host.clock()
            await asyncio.sleep(6.)
            assert np.ptp(p.robot.since(before), axis=0).max() > 1.  # and moves

    virtual(session())


@pytest.mark.parametrize("line,holds", [(("stop", "stop st", "stop", "stop stop"), True), (("halt", "halt still"), True), (("stop", "stop l", "stop loopy"), True), (("can you stop", "can you stop the", "can you stop the music"), False), (("stop", "stop it", "stop it you", "stop it you silly turnip"), False)])
@pytest.mark.parametrize("every", [.1, .8])
def test_a_plain_stop_that_is_still_being_written_down_is_held_or_let_go_when_it_is_known(bank, virtual, line, holds, every):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind()) as p:
            p.body.senses = (*p.body.senses[:2], Words(), p.body.senses[3])
            p.body.words = p.body.senses[2]
            await by_herself(p)
            await written(p, line, every)
            await asyncio.sleep(1.)
            assert p.policy.spoken_hold == holds and p.body.doubt is None

    virtual(session())


@pytest.mark.parametrize("ours", [True, False])
def test_a_stop_that_is_plainly_for_somebody_else_does_not_hold_her_when_she_only_moves_by_herself(bank, virtual, ours):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind()) as p:
            await by_herself(p)
            p.body.mind.ours = lambda begin, end: ours
            tell(p, "Stop!")
            await asyncio.sleep(.2)
            assert p.body.doubt is not None  # she rests first, and understands afterwards
            await asyncio.sleep(.6)
            assert p.body.doubt is None and p.policy.spoken_hold == ours

    virtual(session())


@pytest.mark.parametrize("said,later,seconds", [("Don't move", "Don't move for two minutes", 120), ("Stop", "Stop for thirty seconds", 30), ("Halt", "Halt for a second", 20), ("Hold still for 40 seconds. I have to feed the geese.", "", 40)])
def test_a_hold_lasts_longer_if_somebody_names_a_time(bank, virtual, said, later, seconds):  # noqa: F811
    async def session():
        for wait in (.2, 1.) if later else (.2,):
            async with play(bank) as p:
                await asyncio.sleep(6.)
                at = p.host.clock()
                for words in filter(None, (said, later)):
                    p.policy.offer_words("u", words, p.host.clock())
                    await asyncio.sleep(wait)
                await asyncio.sleep(1.)
                assert p.policy.spoken_hold and p.policy.hold_until - at == pytest.approx(seconds, abs=.8)

    virtual(session())


@pytest.mark.parametrize("words,lasts_s", [("Don't twitch for one minute", 60.), ("Please halt for a while", 21.)])
def test_a_hold_that_system_2_asks_for_as_well_is_still_theirs(bank, virtual, words, lasts_s):  # noqa: F811
    """It understands the same a second later, and says so with its own hold of 20 s. That must not make 21 s of the minute, and "carry on" has to end it all the same."""
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(6.)
            at = p.host.clock()
            tell(p, words, quick=False)
            await asyncio.sleep(1.)
            assert p.stop()["status"] == "accepted"
            await asyncio.sleep(lasts_s - 1.5)
            assert rests(p, at) <= 12 and p.policy.spoken_hold
            tell(p, "And don't move", quick=False)  # which wants no less than before
            assert p.policy.hold_until >= at + lasts_s - .1
            await asyncio.sleep(21.)
            assert not p.policy.hold_until and not p.policy.spoken_hold
            tell(p, words, quick=False)
            await asyncio.sleep(1.)
            p.stop()
            await asyncio.sleep(1.)
            tell(p, "Alright, carry on", quick=False)
            assert not p.policy.hold_until and not p.policy.spoken_hold
            at = p.host.clock()
            await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(at), axis=0).max() > .2

    virtual(session())


def test_ten_seconds_of_freezing_are_counted_from_the_word_at_which_it_froze(bank, virtual):  # noqa: F811
    """Count the initial freeze toward the duration of a subsequent hold."""
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            for asked, before, left in ((10., 4., 6.), (3., 5., .2), (5., 20., 5.)):  # and long after a stop it is a wish of its own
                tell(p, "Freeze!")
                await asyncio.sleep(before)
                began = p.host.clock()
                assert p.perform(dict(skill="freeze", for_s=asked))["status"] == "accepted"
                await p.until(lambda: p.body.run is None, 12.)
                assert p.host.clock() - began == pytest.approx(left, abs=.4)
                tell(p, "You can move again.")
                await asyncio.sleep(1.)
    virtual(session())


def test_a_request_from_before_a_stop_comes_too_late_and_one_from_after_it_does_not(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            for wait in (.02, .5, 2.):
                at = p.host.clock()
                tell(p, "Hold still.")  # while System 2 still works out what was asked before
                await asyncio.sleep(wait)
                late = [p.perform(dict(skill="groove", for_s=9)), p.ask(movement="nod"), p.ask("Resume.", purpose="release"),
                        p.perform(rules=[dict(when="arrive", skill="wiggle")])]
                assert {r["status"] for r in late} == {"rejected"} and "told Loopy to stop" in late[0]["result"]
                await asyncio.sleep(3.2)
                assert rests(p, at) <= 15 and p.policy.spoken_hold
                tell(p, "Hold still. Okay, now wiggle for me")  # the same line goes on
                tell(p, "Okay, now wiggle for me")
                assert p.policy.spoken_hold and p.perform(dict(skill="groove", for_s=9))["status"] == "accepted" and not p.policy.spoken_hold
                await asyncio.sleep(1.)
                assert p.doing == "groove"
            tell(p, "Freeze!")
            assert p.perform(dict(skill="freeze", for_s=3))["status"] == "accepted" and not p.policy.spoken_hold  # System 2 has understood the same
            tell(p, "Hold still.")
            assert p.stop()["status"] == "accepted" and p.policy.hold_until > p.host.clock() + 15
            tell(p, "You can move again.")
            assert not p.policy.hold_until and not p.policy.spoken_hold  # System 2 had only said the same once more, and the hold was still theirs
            await asyncio.sleep(4.1)
            assert p.stop()["status"] == "accepted"
            tell(p, "You can move again.")
            assert p.policy.hold_until and not p.policy.spoken_hold  # this hold is System 2's, and so is the end of it
            tell(p, "Dance for me!")
            await asyncio.sleep(1.)
            assert p.body.run is None and p.doing not in ("groove", "headbang")
            assert p.ask("Resume.", purpose="release")["status"] == "released" and not p.policy.hold_until
            tell(p, "Hold still.")
            await asyncio.sleep(1.)
            tell(p, "Okay, dance for me!")  # that ends their own hold, and System 2 is not needed for it
            await asyncio.sleep(1.)
            assert not p.policy.spoken_hold and p.doing in ("groove", "headbang")
            at = p.host.clock()
            tell(p, "Stop!")
            await asyncio.sleep(3.2)
            assert rests(p, at) <= 15 and p.body.run is None

    virtual(session())


def test_a_word_that_was_the_beginning_of_something_else_does_not_leave_it_standing_there(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            p.perform(dict(skill="groove", for_s=20))
            await asyncio.sleep(1.)
            p.policy.offer_words("u", "Stop", p.host.clock())
            assert p.policy.spoken_hold
            p.policy.offer_words("u", "Stop by", p.host.clock())
            assert not p.policy.spoken_hold and p.body.run is None
            p.stop()
            p.policy.offer_words("v", "Freeze", p.host.clock())
            p.stop()
            p.policy.offer_words("v", "Freeze the leftovers", p.host.clock())
            assert p.policy.hold_until  # System 2 has asked for it in the meantime
            tell(p, "Hold still.")
            for words in ("Stop", "Stop by", "Freeze", "Freeze the leftovers"):
                p.policy.offer_words(words[0], words, p.host.clock())
                assert p.policy.spoken_hold  # which had been said before that
            tell(p, "You can move again.")
            for words, holds in (("Freeze", True), ("Freeze the leftovers", False)):  # and what held her then does not now
                p.policy.offer_words("w", words, p.host.clock())
                assert p.policy.spoken_hold == holds

    virtual(session())


@pytest.mark.parametrize("doing", ["nothing", "groove", "listen", "nod", "hold"])
@pytest.mark.parametrize("asked", ["before", "after"])
def test_the_model_that_reads_whole_sentences_is_asked_whatever_goes_on(bank, virtual, doing, asked):  # noqa: F811
    """"Freeze right there" was dropped while a request ran, and also when one arrived before the model had read it."""
    async def session():
        async def classify(text):
            await asyncio.sleep(.4)
            return dict(still="hold", go="release").get(text.split()[0], "none")

        def request():
            if doing in ("groove", "listen"):
                p.perform(dict(skill=doing, for_s=20))
            elif doing == "nod":
                p.ask(movement="nod", cycles=8)
            elif doing == "hold":
                p.stop()

        def hear(text):
            p.count += 1
            s = p.host.runtime.snapshot.scope
            p.policy.offer_user_text(f"{s.epoch}:{s.revision}:u:{p.count}", text, p.host.clock())

        async with play(bank, worker=SimpleNamespace(uses_conversation=True, uses_words=True, uses_spoken_control=True, classify_user=classify)) as p:
            await asyncio.sleep(1.)
            if asked == "before":
                request()
                await asyncio.sleep(1.5)
            hear("other words")
            await asyncio.sleep(1.)
            assert not p.policy.spoken_hold
            hear("still please")
            if asked == "after":
                await asyncio.sleep(.1)
                request()
            await p.until(lambda: p.policy.spoken_hold, limit=1.)
            at = p.host.clock()
            await asyncio.sleep(3.5)
            assert rests(p, at) <= 15 and p.body.run is None
            hear("go on then")
            await p.until(lambda: not p.policy.hold_until, limit=1.)

    virtual(session())


def test_a_model_that_thinks_or_dies_keeps_nobody_from_stopping_loopy(bank, virtual):  # noqa: F811
    async def session():
        calls = []

        async def predict(_):
            calls.append(p.host.clock())
            await asyncio.sleep(1.5 if len(calls) == 1 else 14)
            if len(calls) > 1:
                raise EOFError
            return dict(reaction=dict(phase="start", skill="groove"))

        async def closed():
            raise EOFError

        worker = SimpleNamespace(uses_conversation=True, uses_words=True, uses_reactions=True, predict=predict, start=closed, close=closed)
        async with play(bank, worker=worker) as p:
            async def film():
                while True:
                    p.policy.offer_frame(np.zeros((180, 320, 3), np.uint8), p.host.clock(), None)
                    await asyncio.sleep(.25)

            filming = asyncio.create_task(film())
            try:
                await asyncio.sleep(1.)
                at = p.host.clock()
                tell(p, "Hold still.")
                await asyncio.sleep(3.5)
                assert rests(p, at) <= 15 and not p.policy.admitted  # what it had been thinking of meanwhile is not begun
                tell(p, "You can move again.")
                await asyncio.sleep(.6)
                assert len(calls) == 2
                p.perform(dict(skill="sway", for_s=20))
                await asyncio.sleep(1.)
                at = p.host.clock()
                tell(p, "Stop")
                await asyncio.sleep(15.)
                assert p.policy.worker_state != "running" and rests(p, at) <= 15
            finally:
                filming.cancel()

    virtual(session())


def test_a_stop_in_other_words_is_understood_by_the_line_reader(bank, virtual):  # noqa: F811
    async def session():
        class Reader:
            """Takes one line for a stop once it has all of it, and another for perhaps one."""

            era, fault, sure = 0, None, .9

            def __init__(self):
                self.found = []

            def ask(self, key, *, own, words, over):
                self.found.append((key, dict(stop=self.sure if "chill" in words else .1, chat=1 - (self.sure if "chill" in words else .1))))
                return True

            def answers(self):
                found, self.found = self.found, []
                return found

            def forget(self):
                pass

            def status(self):
                return None

        reader = Reader()
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(reader)) as p:
            await asyncio.sleep(2.)
            for sure, busy in ((.9, True), (.7, True), (.9, False)):
                reader.sure = sure
                if busy:
                    p.perform(dict(skill="groove", for_s=20))
                await asyncio.sleep(1.2)
                at = p.host.clock()
                tell(p, "Loopy, chill out")
                await asyncio.sleep(.2)
                assert p.policy.spoken_hold == (sure > .8 and busy)
                await asyncio.sleep(3.4)
                if p.policy.spoken_hold:
                    assert rests(p, at) <= 15 + 8  # it is asked every fourth tick, and heard at the next
                tell(p, "You can move again.")
                p.ask("Resume.", purpose="release")
                await asyncio.sleep(5.)

    virtual(session())


@pytest.mark.parametrize("end", ["arrive", "duration", "timeout", "freeze", "hold", "hold_s"])
def test_a_dance_that_is_over_does_not_go_on_although_loopy_is_free_to_judge(bank, virtual, end):  # noqa: F811
    """With a mind of its own nothing took over, and the end of a freeze used to wake the dance it had stopped."""
    async def session():
        rng = np.random.default_rng(0)
        async with play(bank, eyes=Eyes(rng), mind=LiveMind()) as p:
            p.body.ears = SimpleNamespace(reports=(), fault=None, taps=(), beat=lambda now: Beat(np.ceil(now * 2) / 2, .5), heard=lambda now: [],
                                          harks=lambda: [], names=lambda now: [], speaking=lambda now: None, forget=lambda now: None)
            await asyncio.sleep(2.)
            dance = dict(skill="groove", for_s=2 if end not in ("arrive", "timeout") else 20, **({"hold_s": 1} if end == "hold_s" else {}))
            after = [dict(skill=end, for_s=1)] if end in ("freeze", "hold") else []
            assert p.perform(dance, *after, **dict(arrive=dict(cancel_on=["arrive"]), timeout=dict(timeout_s=2)).get(end, {}))["status"] == "accepted"
            await asyncio.sleep(1.9)
            assert p.doing == "groove"
            if end == "arrive":
                p.body.seen.append(Seen("arrive", p.host.clock()))
            await p.until(lambda: p.body.run is None)
            over, told = p.host.clock(), len(p.body.mind.log.issued)
            await asyncio.sleep(.06)
            for _ in range(150):
                await asyncio.sleep(.02)
                dancing = p.doing == "groove" and playing(p) is not None
                assert not dancing or [a for a in p.body.mind.log.issued[told:] if a["skill"] == "groove"]  # unless it feels like it
            if end in ("freeze", "hold", "hold_s"):  # it may stay in the pose it ended in
                assert np.ptp(p.robot.since(over)[:20, :4], axis=0).max() < 1e-6

    virtual(session())


def test_a_performance_that_was_taken_back_is_over_although_somebody_else_has_the_body_now(bank, virtual):  # noqa: F811
    """Robotics ER looks, and while the body still brakes for that a dance is asked for and taken back. It lived on until the look was over."""
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            p.body.react(p.host.clock(), Reaction("start", "groove", "", 30., "playful", .8, .5))
            await asyncio.sleep(.8)
            effect = Effect("er", p.host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION, "look_at", p.host.clock() + 2.)
            assert p.host.outputs.look_at(effect, -30., -8., ttl=1.).startswith("Queued")
            await asyncio.sleep(.03)
            assert p.perform(dict(skill="sway", for_s=20), keep=["torso"])["status"] == "accepted"
            await asyncio.sleep(.02)
            assert p.body.run is not None and p.ask("Resume.", purpose="release")["status"] == "released"
            await asyncio.sleep(.05)
            assert p.body.run is None and p.body.outcome == "a new request"

    virtual(session())


def test_taking_back_a_standing_rule_ends_it_and_what_it_began(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)

            def arrive():
                p.body.seen.append(Seen("arrive", p.host.clock()))

            assert p.perform(rules=[dict(when="arrive", skill="groove", for_s=10)])["status"] == "set"
            rule = f"ask{p.count}"
            p.host.runtime.interrupt()  # it outlives the turn it was made in
            await asyncio.sleep(1.)
            arrive()
            await asyncio.sleep(1.)
            assert p.doing == "groove" and p.body.run is not None
            assert p.host.runtime.revoke_effect("something else").accepted and p.body.run is not None
            assert p.host.runtime.revoke_effect(rule).accepted
            assert p.body.run is None and not p.body.rules.rules
            at = p.host.clock()
            await asyncio.sleep(1.)
            step = abs(np.diff(p.robot.since(at - .05), axis=0))[1:, :4]
            rest = int((step.max(axis=1) < .02).argmax())
            assert (np.diff(step[:rest + 1], axis=0) < 1e-6).all() and rest < 12 and p.doing != "groove"
            await asyncio.sleep(5.)
            arrive()
            await asyncio.sleep(1.)
            assert p.doing != "groove"
            # An emptied list ends what an old rule began as well.
            p.perform(rules=[dict(when="arrive", skill="groove", for_s=10)])
            arrive()
            await asyncio.sleep(1.)
            assert p.body.run is not None
            p.perform(rules=[])
            assert p.body.run is None

    virtual(session())


@pytest.mark.parametrize("asked", [False, True])
@pytest.mark.parametrize("fault", [EOFError, TimeoutError])
def test_a_lost_model_takes_its_movement_with_it_and_nobody_elses(bank, virtual, asked, fault):  # noqa: F811
    async def session():
        said = [dict(reaction=dict(phase="start", skill="groove"))]

        async def predict(_):
            if said:
                return said.pop()
            await asyncio.sleep(.5)
            raise fault

        async def closed():
            raise EOFError

        worker = SimpleNamespace(uses_conversation=True, uses_words=True, uses_reactions=True, predict=predict, start=closed, close=closed)
        async with play(bank, worker=worker) as p:
            await asyncio.sleep(.5)

            def film():
                p.policy.offer_frame(np.zeros((180, 320, 3), np.uint8), p.host.clock(), None)

            film()
            await p.until(lambda: p.doing == "groove", limit=2.)
            if asked:
                p.perform(dict(skill="sway", for_s=10))
            film()
            await p.until(lambda: p.policy.worker_state != "running" or p.policy.worker_timeouts or p.host.clock() > 1010, limit=20.)
            await asyncio.sleep(.5)
            assert p.doing == ("sway" if asked else "look")

    virtual(session())


@pytest.mark.parametrize("steps", [[dict(skill="freeze", for_s=6)], [dict(skill="groove", for_s=6)], [dict(skill="tilt", hold_s=6)],
                                   [dict(skill="nod"), dict(skill="listen", for_s=6)]])
@pytest.mark.parametrize("fault", ["lost", "late", "ours", None])
def test_a_performance_goes_on_whatever_becomes_of_the_model(bank, virtual, steps, fault):  # noqa: F811
    """The pose of a freeze was let go when the model's worker died, and a fault in one decision of our own ended the performance."""
    async def session(fault):
        async def classify(text):
            raise dict(lost=EOFError, late=TimeoutError)[fault]

        async def closed():
            raise EOFError

        def broken(now):
            del p.policy.advance_cue
            raise ZeroDivisionError

        async with play(bank, worker=SimpleNamespace(uses_conversation=True, uses_words=True, uses_spoken_control=True, classify_user=classify, start=closed, close=closed)) as p:
            await asyncio.sleep(1.)
            p.perform(*steps)
            run, at = p.body.run, p.host.clock()
            await asyncio.sleep(1.8)
            if fault == "ours":
                p.policy.advance_cue = broken
            elif fault:
                scope = p.host.runtime.snapshot.scope
                p.policy.offer_user_text(f"{scope.epoch}:{scope.revision}:u:9", "How are you?", p.host.clock())
            await asyncio.sleep(.5)
            assert (p.policy.worker_state != "running", p.policy.worker_timeouts, p.policy.decision_faults) == dict(
                lost=(True, 0, 0), late=(False, 1, 0), ours=(False, 0, 1)).get(fault, (False, 0, 0))
            assert p.body.run is run and run.outcome is None and p.policy.effect is not None
            await p.until(lambda: p.body.run is None)
            assert p.body.outcome == "finished" and not p.events("error") and p.policy.effect is None
            return p.robot.since(at)[:350]

    rows = virtual(session(fault))
    if steps[0]["skill"] == "freeze":
        assert np.ptp(rows[30:290], axis=0).max() < 1e-6


@pytest.mark.parametrize("gap", [.1, .2, .5, .8, 1.3])
def test_a_dance_that_is_asked_for_while_the_beat_is_gone_begins_as_soon_as_it_may(bank, virtual, gap):  # noqa: F811
    """It was refused and yet called finished, and the dance before it went on under its name."""
    async def session():
        ears = Ears(np.random.default_rng(0))
        song = [True]
        ears.beat, ears.heard, ears.names = lambda now: Beat(np.ceil(now / .52) * .52, .52) if song[0] else None, lambda now: [], lambda now: []
        async with play(bank, ears=ears) as p:
            for back in (.15, 30.):  # the song goes on, or it was over
                song[0] = True
                await asyncio.sleep(1.5)
                p.perform(dict(skill="sway", for_s=12))
                await asyncio.sleep(2.)
                song[0] = False
                await asyncio.sleep(gap)
                at, told = p.host.clock(), len(p.events())
                assert p.perform(dict(skill="groove", for_s=4))["status"] == "accepted"
                await asyncio.sleep(back if back < 1 else max(0., 1.1 - gap))
                song[0] = back < 1
                await asyncio.sleep(.2)
                assert p.doing == "groove" and playing(p)
                assert [e["doing"] for e in p.events()[told:] if e["phase"] == "start"][-1:] == ["groove"]
                while p.body.run is not None:
                    assert p.doing == "groove"
                    await asyncio.sleep(.02)
                assert p.body.outcome == "finished" and p.host.clock() - at < 4.1

    virtual(session())


def test_a_dance_that_never_came_about_is_reported(bank, virtual):  # noqa: F811
    async def session():
        ears = Ears(np.random.default_rng(0))
        song = [True]
        ears.beat, ears.heard, ears.names = lambda now: Beat(np.ceil(now / .52) * .52, .52) if song[0] else None, lambda now: [], lambda now: []
        async with play(bank, ears=ears) as p:
            await asyncio.sleep(1.5)
            for steps, outcome in (([dict(skill="groove", for_s=.5)], "finished without groove"), ([dict(skill="groove", for_s=.5), dict(skill="nod")], "finished without groove"),
                                   ([dict(skill="nod")], "finished")):
                song[0] = True
                await asyncio.sleep(1.5)
                song[0] = False
                await asyncio.sleep(.1)
                before = len(p.events())
                p.perform(*steps)
                await p.until(lambda: p.body.run is None)
                told = [(e["phase"], e["movement"]) for e in p.events()[before:]]
                assert p.body.outcome == outcome and (("error", "groove") in told) == ("groove" in outcome) and ("start", "groove") not in told

    virtual(session())


@pytest.mark.parametrize("gap", [.4, .72, 1.2])
@pytest.mark.parametrize("word", ["no", "now"])
def test_a_word_that_has_only_begun_is_no_cue_when_the_text_says_how_it_goes_on(bank, virtual, word, gap):  # noqa: F811
    async def session():
        async with play(bank) as p:
            for cut in (False, True):
                await asyncio.sleep(1.)
                p.perform(dict(skill="tilt", when="word", word=word), timeout_s=5)
                run, marked, start = p.body.run, p.policy.marked_playback, p.host.clock() + .1
                for i, text in enumerate(("no", "now.")):
                    marked.words(f"t{cut}", text)
                    marked.receive(f"t{cut}", round(gap * 48000))
                    marked.schedule(f"t{cut}", start + i * gap, round(gap * 24000))
                if cut:
                    await asyncio.sleep(.1 + gap / 2)
                    p.policy.interrupt_playback()
                await p.until(lambda run=run: run.outcome)
                assert run.outcome == ("finished" if word == "now" and not cut else "timeout")

    virtual(session())


def test_what_cannot_be_seen_is_not_called_done(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            for skill, keep in (("tilt", "tilt"), ("nod", "gaze"), ("shake", "gaze")):
                assert f"without moving her {keep}" in p.perform(dict(skill=skill), keep=[keep])["result"]
            assert p.perform(dict(skill="look"), keep=["gaze"], rules=[dict(when="arrive", skill="nod")])["status"] == "accepted"  # the rule keeps nothing
            await p.until(lambda: p.body.run is None)
            for skill in ("still", "settle"):  # and these are done although nothing moves
                p.perform(dict(skill=skill, for_s=3))
                await p.until(lambda: p.body.run is None)
                assert p.body.outcome == "finished" and not p.events("error")
            assert p.perform(dict(skill="tilt"), keep=["torso"])["status"] == "accepted"
            await p.until(lambda: p.body.run is None)
            assert p.body.outcome == "finished"
            for blind in ("never shown", "no room at all"):
                stream, react = p.body.stream, p.body.stream.react
                if blind == "never shown":
                    stream.seen = lambda skill: False
                else:  # what is asked for gets no further than being taken
                    stream.react = lambda now, r, react=react, **k: r.skill == "bounce" or react(now, r, **k)
                p.perform(dict(skill="bounce"))
                await p.until(lambda: p.body.run is None)
                assert p.body.outcome == "finished without bounce" and p.events("error")[-1]["movement"] == "bounce"
                stream.__dict__.pop("seen", None)
                stream.__dict__.pop("react", None)
        mark = [math.inf]
        async with visit(bank, Crowd(p1=lambda t: dict(bearing=2., pitch=16 * float(np.clip(min(t - mark[0], mark[0] + 1. - t) * 3, 0, 1))))) as (p, _):
            await asyncio.sleep(2.)
            p.perform(dict(skill="copy_head", count=1))
            run = p.body.run
            await asyncio.sleep(3.)
            assert run.outcome is None  # they have not done anything yet
            mark[0] = p.host.clock()
            await p.until(lambda: run.outcome, limit=6.)
            assert p.body.outcome == "finished"
            mark[0] = math.inf
            await asyncio.sleep(3.)
            p.perform(dict(skill="copy_head", count=1))
            await p.until(lambda: p.body.run is None)
            assert p.body.outcome == "finished without copy head" and p.events("error")[-1]["reason"] == "there was nothing to copy"
            p.perform(dict(skill="copy_head", for_s=14))
            await asyncio.sleep(10.)  # a game goes on although they take their time
            mark[0] = at = p.host.clock()
            await p.until(lambda: p.body.run is None)
            assert np.ptp(p.robot.since(at)[:, 1]) > 6 and p.body.outcome == "finished"

    virtual(session())


@pytest.mark.parametrize("stalls", [False, True])
@pytest.mark.parametrize("count,over", [(1, (5.5, 8.5)), (2, (9.5, 12.5))])
def test_going_along_with_a_movement_is_a_copy_of_it_and_only_of_those_made_since_it_was_asked(bank, virtual, count, over, stalls):  # noqa: F811
    """Only the larger answer used to count, and it is seldom due: Loopy went along with everything and then said that there was nothing to copy."""
    async def session():
        begin = time.monotonic() + 5.
        async with visit(bank, Crowd(p1=tilting(5., 15., begin, begin + 5., begin + 9.))) as (p, _):
            await asyncio.sleep(begin + 2.2 - time.monotonic())  # they have just tilted their head
            p.perform(dict(skill="copy_head", count=count))
            if stalls:  # nor has a copy failed because the loop stood still while Loopy waited for one
                await asyncio.sleep(1.5)
                stand_still(.4)
            await p.until(lambda: p.body.run is None)
            assert p.body.outcome == "finished" and not p.events("error") and over[0] < time.monotonic() - begin < over[1]

    virtual(session())


@pytest.mark.parametrize("name", ["beat", "heard", "harks", "names", "speaking"])
def test_a_fault_of_the_ears_leaves_loopy_its_mind_and_a_new_day_brings_both_back(bank, virtual, name):  # noqa: F811
    async def session():
        ears, mind = Ears(np.random.default_rng(1)), LiveMind()
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), ears=ears, mind=mind) as p:
            await asyncio.sleep(1.)

            def broken(*_):
                raise RuntimeError

            setattr(ears, name, broken)
            await asyncio.sleep(1.)
            assert p.body.beat is None and p.body.ears is None and p.body.mind is mind and p.body.thought is not None and not p.body.total_failures
            delattr(ears, name)
            mind.step = broken
            await asyncio.sleep(.2)
            assert p.body.mind is None and not p.body.total_failures
            del mind.step
            command(p.host, "sleep")
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP and p.host.runtime.snapshot.resources_closed)
            p.count += 1
            await p.wake()
            await asyncio.sleep(1.)
            assert p.body.ears is ears and p.body.mind is mind and p.body.thought is not None

    virtual(session())


@pytest.mark.parametrize("axis", ["yaw", "pitch", "roll"])
def test_a_copy_leaves_the_gaze_alone_when_it_has_to(bank, virtual, axis):  # noqa: F811
    """Somebody stays where they are and only turns their head. Loopy goes on looking at them, and copies the tilt alone."""
    async def session():
        mark = [math.inf]
        async with visit(bank, Crowd(p1=lambda t: {"bearing": 2., axis: 16 * float(np.clip(min(t - mark[0], mark[0] + 1.6 - t) * 3, 0, 1))})) as (p, _):
            await asyncio.sleep(3.)
            at = p.host.clock()
            mark[0] = at + .5
            assert p.perform(dict(skill="copy_head", for_s=8), keep=["gaze"])["status"] == "accepted"
            await asyncio.sleep(7.8)
            travel = np.ptp(p.robot.since(at + 2.5)[:, :3], axis=0)
            assert travel[2] < 2 and travel[1] < 8 and (travel[0] > 8) == (axis == "roll"), travel  # the chin gives a tilt some room

    virtual(session())


@pytest.mark.parametrize("keep,seeds", [("gaze", (340, 535, 462, 160, 0)), ("tilt", (498, 595, 181)), ("torso", (598, 250, 256))])
def test_what_is_kept_alone_brakes_no_harder_than_a_full_stop(bank, keep, seeds):  # noqa: F811
    """All ways to rest were judged by a gesture that went on as planned, so the hardest was taken: up to 3,340 degrees/s2 in one of twenty holds.
    Each of these seeds was above 1,000."""
    held = [FIELDS.index(f) for f in KEEP[keep]]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        yaw, pitch = rng.uniform(-45, 45), rng.uniform(-8, 6)
        skills = [str(rng.choice(["nod", "shake", "agree_big", "bounce", "wiggle", "greet", "laugh", "headbang", "inspect", "perk_up", "sulk", "droop", "groove", "tilt"]))
                  for _ in range(2)][::-1]
        ticks = int(rng.integers(15, 70)), int(rng.integers(8, 60))
        robot = Robot(bank, seed=int(rng.integers(1, 9999)))
        seen = dict(tracks=lambda t, yaw=yaw, pitch=pitch: dict(a=(t, yaw, pitch)), beat=lambda t: Beat(np.ceil(t * 2) / 2, .5))
        for skill, n in zip(skills, ticks, strict=True):
            robot.stream.react(robot.now, reaction(skill, about="a", bearing=yaw, intensity=1., tempo=.9))
            robot.run(n * DT, **seen)
        begin, now, shell = len(robot.rows), robot.now, Shell(rehearsal_check(robot.motion.reach))
        robot.stream.hold(now, KEEP[keep])
        rows = robot.run(1.5, **seen)
        assert abs(np.diff(rows[begin - 2:, held], 2, axis=0)).max() / DT**2 < ACCEL[held].max() + 50
        assert np.ptp(rows[begin + 20:, held], axis=0).max() < 1e-6  # it stays
        assert shell.rehearse(rows[begin:], rows[begin - 13:-13, BODY], now).min() > CLEARANCE_MM - .05


def test_an_answer_about_an_old_picture_moves_nothing(bank, virtual):  # noqa: F811
    async def session():
        for wait, newer, moves in ((.4, False, True), (.9, True, True), (2., True, False), (2., False, False)):
            async def predict(_, wait=wait):
                await asyncio.sleep(wait)
                return dict(reaction=dict(phase="start", skill="groove"))

            async with play(bank, worker=SimpleNamespace(uses_conversation=True, uses_words=True, uses_reactions=True, predict=predict)) as p:
                await asyncio.sleep(.5)
                p.policy.offer_frame(np.zeros((180, 320, 3), np.uint8), p.host.clock(), None)
                await asyncio.sleep(wait / 2)
                if newer:
                    p.policy.offer_frame(np.zeros((180, 320, 3), np.uint8), p.host.clock(), None)
                await asyncio.sleep(wait / 2 + .25)
                assert p.policy.admitted == moves, wait
                await asyncio.sleep(.1)
                assert (p.doing == "groove") == moves
                assert moves or p.policy.discard_reasons == {"too_late": 1}

    virtual(session())


def test_what_is_to_be_left_alone_is_moved_by_nothing_and_the_neck_does_what_it_can(bank, virtual):  # noqa: F811
    async def session():
        rng = np.random.default_rng(0)
        async with play(bank, eyes=Eyes(rng), mind=LiveMind()) as p:
            await asyncio.sleep(2.)
            for keep, fields in ((["torso", "antennas"], ("body", "right", "left")), (["tilt", "lean"], ("roll", "x", "y", "z"))):
                p.perform(dict(skill="look", target="direction", name="left", size="maximum", for_s=3), dict(skill="nod", when="word", word="now"),
                          keep=keep, style="sad", timeout_s=6)
                at, run = p.host.clock(), p.body.run
                await p.until(lambda run=run: run.outcome)
                rows = p.robot.since(at + .3)
                assert np.ptp(rows[:, [FIELDS.index(f) for f in fields]], axis=0).max() < 1e-9
                assert rows[:, 2].max() > (15 if "torso" in keep else 35)  # it looked there all the same
                await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(at), axis=0)[4:6].min() > 1  # and afterwards everything is free again

    virtual(session())


def test_a_nod_that_nobody_could_see_is_done_again_and_then_reported(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            stream = p.body.stream
            for blind, tries, missed in ((0, 2, 0), (1, 3, 0), (9, 4, 2)):
                done, react = [], stream.react
                stream.react = lambda now, r, done=done, react=react, **k: (r.skill == "nod" and r.phase == "start" and done.append(now)) or react(now, r, **k)
                stream.seen = lambda skill, done=done, blind=blind: len(done) > blind and type(stream).seen(stream, skill)
                p.perform(dict(skill="nod", count=2))
                await p.until(lambda: p.body.run is None)
                told = [e for e in p.events() if e.get("reason") == "there was no room for it to be seen"]
                assert (len(done), len(told)) == (tries, missed)
                del stream.react, stream.seen
                await asyncio.sleep(1.)

    virtual(session())


@pytest.mark.parametrize("words", ["Hold that pose.", ""])
def test_being_asked_to_be_still_keeps_the_pose(bank, virtual, words):  # noqa: F811
    """A delegated request for stillness should preserve an already held pose."""
    async def session():
        async with play(bank, mind=LiveMind()) as p:
            await asyncio.sleep(1.)
            p.perform(dict(skill="tilt", size="large", hold_s=20))
            await asyncio.sleep(2.5)
            if words:
                tell(p, words)
                await asyncio.sleep(5.)
            held = np.array(p.robot.rows[-1])
            assert abs(held[0]) > 5
            assert p.perform(dict(skill="still", for_s=10))["status"] == "accepted"
            for _ in range(45 if words else 95):  # the ten seconds began with the words, if there were any
                await asyncio.sleep(.1)
                assert np.abs(np.array(p.robot.rows[-1]) - held)[:4].max() < 3.5
            await asyncio.sleep(4.)
            assert p.body.run is None

    virtual(session())


GOING_ON = ("groove", "copy", "named", "robotics", "routine", "own")


async def set_off(p, busy):
    """Loopy dances, plays or performs, whoever wanted it."""
    await asyncio.sleep(3.)
    if busy in ("groove", "copy"):
        assert p.perform(dict(skill="copy_head" if busy == "copy" else busy, for_s=20))["status"] == "accepted"
    elif busy == "named":
        p.ask(movement="shake", cycles=8, speed="slow")
    elif busy == "robotics":
        effect = Effect("er", p.host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION, "look_at", p.host.clock() + 9.)
        assert p.host.outputs.look_at(effect, -40., -8., ttl=6.).startswith("Queued")
    elif busy == "routine":
        p.motion.libraries["pollen_dance"] = bundled_dances()
        assert p.ask(performance="torso_twist")["status"] == "accepted"
    await asyncio.sleep(dict(robotics=.35, own=5.).get(busy, 1.7))
    assert p.policy.busy() == (busy != "own")


async def microphone(p):
    """Play asks for whatever was heard with every sound that comes in."""
    for sequence in itertools.count(1000):
        p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=sequence, captured_at=p.host.clock()))
        await asyncio.sleep(.02)


@pytest.mark.parametrize("words", ["Stop!", ""])
@pytest.mark.parametrize("busy", GOING_ON)
def test_a_stop_is_obeyed_before_anybody_has_written_it_down_and_no_way_leads_back(bank, virtual, busy, words):  # noqa: F811
    """A visitor's shout in a dance reached the body 1.7 s later, with the conversation, and the quick recogniser never had it."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, busy)
            moving = abs(np.diff(p.robot.rows[-4:], axis=0)).max() / .02
            at, first, before = p.host.clock(), len(p.robot.rows), len(p.motion.movements.recent)
            p.body.ears.say(at)
            await asyncio.sleep(.6)
            assert moving > 8 and rests(p, at, .5) <= 12 and not p.policy.spoken_hold and len(p.motion.movements.recent) == before  # and nobody has been told
            if words:
                tell(p, words)
            await asyncio.sleep(3.)
            assert p.policy.spoken_hold and p.body.run is None and p.body.doubt is None and rests(p, at) <= 12
            shell = Shell(rehearsal_check(p.motion.reach))
            # Once the body knows, which may take a tick, every axis only slows down. A recorded routine goes closer to the shell than the stream does.
            faults = broken("stop", first + 1, np.array(p.robot.times), np.array(p.robot.rows), shell)
            assert not [f for f in faults if busy != "routine" or f != "too close"]
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("asked", [True, False])
def test_go_brings_back_a_dance_that_only_the_ear_has_stopped(bank, virtual, asked):  # noqa: F811
    """The ear for stops, and "Stop!" and "Go!" in the freeze dance, were built apart. Nobody has written the stop down here."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, "groove" if asked else "own")
            p.body.ears.say(p.host.clock())
            await asyncio.sleep(4.)
            at = p.host.clock()
            assert p.policy.spoken_hold and p.body.run is None and rests(p, at - 1., .5) <= 12
            tell(p, "Go!")
            await asyncio.sleep(2.)
            assert p.doing in ("groove", "headbang") and not p.policy.spoken_hold and p.body.doubt is None
            hearing.cancel()

    virtual(session())


def test_go_lets_go_of_a_pose_also_when_there_was_no_dance(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind()) as p:
            await asyncio.sleep(1.)
            tell(p, "Hold still!")
            await asyncio.sleep(3.)
            assert p.policy.spoken_hold
            tell(p, "Go!")
            await asyncio.sleep(1.)
            assert not p.policy.spoken_hold and p.doing not in ("groove", "headbang")

    virtual(session())


@pytest.mark.parametrize("words,sure", [("Stop by the shop", True), ("Don't stop!", True), ("keep going till I say stop", True), ("", False)])
@pytest.mark.parametrize("busy", GOING_ON)
def test_what_was_going_on_goes_on_when_it_was_no_stop_and_nobody_is_told(bank, virtual, busy, words, sure):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, busy)
            at, before, run, take, asked = p.host.clock(), len(p.motion.movements.recent), p.body.run, p.motion.take, p.policy.precise_request
            p.body.ears.say(at, sure)
            await asyncio.sleep(.5)
            assert rests(p, at, .4) <= 12
            for i in range(len(words.split())):  # word by word, as they are written down
                p.policy.offer_words("u", " ".join(words.split()[:i + 1]), p.host.clock())
                await asyncio.sleep(.1)
            await asyncio.sleep(1.9 - (p.host.clock() - at))
            assert p.body.doubt is None and not p.policy.spoken_hold and not p.policy.hold_until and p.body.stopped_at == -math.inf
            assert (p.body.run, p.motion.take, p.policy.precise_request) == (run, take, asked)
            await asyncio.sleep(.5)
            assert not [e for e in [*p.motion.movements.recent][before:] if e["source"] != "autonomous"]
            rows = p.robot.since(at + .4)
            again = int(np.flatnonzero((abs(np.diff(rows, axis=0)) > REST / 50).any(axis=1))[0])  # when it moves again
            assert again < 80 and abs(np.diff(rows[again:], axis=0)).max() / DT > 8
            assert (abs(np.diff(rows[max(0, again - 2):again + 20, :BODY + 1], n=2, axis=0)) < 1.2 * ACCEL[:BODY + 1] * DT**2).all()  # without a jolt
            assert p.body.total_failures == 0
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("line,later,way", [
    ("Keep dancing till I say stop.", "", "told"), ("Keep dancing till I say stop.", "", "quick"), ("Don't stop!", "", "told"),  # which come late, but had been said before
    ("Keep dancing till I say stop", " stop", "told"), ("don't stop", " okay now stop", "told"), ("don't stop don't stop", " stop", "quick")])
def test_words_from_before_a_stop_do_not_take_it_back(bank, virtual, line, later, way):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            if way == "quick":
                p.body.senses = (*p.body.senses[:2], Words(), p.body.senses[3])
                p.body.words = p.body.senses[2]

            def write(text, ended):
                if way == "told":
                    p.policy.offer_words("u", text, p.host.clock())
                else:
                    p.body.words.said = [Line(1, ended - 2., text, False, ended)]

            await set_off(p, "groove")
            if later:
                write(line, p.host.clock())
                await asyncio.sleep(.6)
            at = p.host.clock()
            p.body.ears.say(at + .25)  # the word ended just now
            await asyncio.sleep(.25)
            write(line + later, at if later else at - .8)
            await asyncio.sleep(3.)
            assert p.policy.spoken_hold and p.body.stops == dict(heard=1, obeyed=1, taken_back=0) and rests(p, at, 2.) <= 12
            hearing.cancel()

    virtual(session())


def test_a_stop_that_only_the_ear_had_can_be_taken_back_by_late_words_and_shortens_no_later_freeze(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            for late in (True, False):
                await set_off(p, "groove")
                p.body.ears.say(p.host.clock())
                await asyncio.sleep(1.9)
                assert p.policy.spoken_hold and p.body.stops["obeyed"]
                if late:
                    for words in ("Stop", "Stop by", "Stop by the shop"):  # the conversation has them only now
                        p.policy.offer_words("u", words, p.host.clock())
                        await asyncio.sleep(.1)
                    assert not p.policy.spoken_hold
            await asyncio.sleep(3.1)
            assert p.perform(dict(skill="freeze", for_s=5))["status"] == "accepted"  # the stop was 5 s ago
            at = p.host.clock()
            await asyncio.sleep(3.)
            assert rests(p, at, 2.) <= 12 and p.body.run is not None
            hearing.cancel()

    virtual(session())


LOOPY_STOP = ("does it bite", "does it bite you", "does it bite you Lukey st", "does it bite you Lukey", "does it bite you Lukey stop")  # "Does it bite you? Loopy, stop!" as a quick recogniser may write it


async def written(p, texts, every=.1):
    """The quick recogniser writes one line, piece by piece, whose last word ended just before."""
    for text in texts:
        p.body.words.said = [Line(1, p.host.clock() - 1.2, text, False, p.host.clock() - .25)]
        await asyncio.sleep(every)


@pytest.mark.parametrize("told,obeyed", [("Does it bite you? Loopy, stop!", True), ("", True), ("We never stop.", False)])
@pytest.mark.parametrize("sure", [True, False])
def test_a_line_that_was_written_down_wrongly_does_not_undo_a_stop_and_the_conversation_has_the_last_word(bank, virtual, told, obeyed, sure):  # noqa: F811
    """The ear has the stop, and the quick recogniser has it too but not her name. She must not dance on until the conversation has it as well."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            p.body.senses = (*p.body.senses[:2], Words(), p.body.senses[3])
            p.body.words = p.body.senses[2]
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, "groove")
            at, run = p.host.clock(), p.body.run
            p.body.ears.say(at, sure)
            await written(p, LOOPY_STOP)
            await asyncio.sleep(.7)
            assert rests(p, at, 1.) <= 12 and p.body.doubt is not None
            for i in range(len(told.split())):
                p.policy.offer_words("u", " ".join(told.split()[:i + 1]), p.host.clock())
                await asyncio.sleep(.1)
            await asyncio.sleep(4.)
            assert p.body.stops == dict(heard=1, obeyed=int(obeyed), taken_back=int(not obeyed))
            assert p.policy.spoken_hold == obeyed and (rests(p, at) <= 12) == obeyed and (p.body.run is run) != obeyed
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("told,obeyed", [("", True), ("Okay", False), ("Okay . hmm", False), ("the walrus has my trumpet and nobody will give it back", True)])
def test_a_sure_ear_alone_is_believed_unless_the_conversation_has_one_other_word_there(bank, virtual, told, obeyed):  # noqa: F811
    """The ear may take an "okay" for a sure stop, and in a dance she would stand until somebody lets her go. But when two people
    speak at once the conversation writes down one of them, and the stop may be the other's."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, "groove")
            at, run = p.host.clock(), p.body.run
            p.body.ears.say(at)
            await asyncio.sleep(1. if len(told) < 14 else .2)
            for i, word in enumerate(told.split()):
                await asyncio.sleep(.35 if word == "hmm" else 0.)  # said .6 s after the okay
                p.policy.offer_words("u", " ".join(told.split()[:i + 1]), p.host.clock())
                await asyncio.sleep(.2)
            await asyncio.sleep(at + 2.2 - p.host.clock() if at + 2.2 > p.host.clock() else 0.)
            assert p.body.doubt is None and p.policy.spoken_hold == obeyed and (p.body.run is run) != obeyed
            hearing.cancel()

    virtual(session())


def test_an_okay_that_sounded_like_a_stop_does_not_hide_the_stop_after_it(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, "groove")
            at = p.host.clock()
            p.body.ears.say(at)
            await asyncio.sleep(1.)
            p.policy.offer_words("u", "Okay", p.host.clock())
            await asyncio.sleep(.2)
            p.body.ears.say(p.host.clock())  # and this one nobody writes down
            await asyncio.sleep(2.5)
            assert p.policy.spoken_hold and rests(p, at, 2.) <= 12
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("quick,told", [("and then you stop", "And then you stop."), ("that's a heavy wait", "That's a heavy weight."), ("did the tuba stop", "Did the tuba stop?")])
def test_words_that_the_conversation_does_not_have_as_an_order_are_none(bank, virtual, quick, told):  # noqa: F811
    """It writes pauses and full stops down. In 192 lines with such a word, none of them for her, it had 92 that say nothing of why, and in 96 real stops not one."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            p.body.senses = (*p.body.senses[:2], Words(), p.body.senses[3])
            p.body.words = p.body.senses[2]
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, "groove")
            at, run = p.host.clock(), p.body.run
            p.body.ears.say(at, False)
            await written(p, (quick.rpartition(" ")[0], quick))
            assert p.body.doubt is not None  # it may have been "And then you... stop!"
            await asyncio.sleep(at + .7 - p.host.clock())
            for i in range(len(told.split())):
                p.policy.offer_words("u", " ".join(told.split()[:i + 1]), p.host.clock())
                await asyncio.sleep(.15)
            assert (p.body.doubt is None) == ("weight" not in told)  # at the word, or once there is no more to come
            await asyncio.sleep(1.)
            assert p.body.doubt is None and not p.policy.spoken_hold and p.body.run is run
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("slowly", [.2, .8])  # she is still in doubt, or stands already
def test_the_quick_recogniser_does_not_take_back_what_the_conversation_has_as_a_stop(bank, virtual, slowly):  # noqa: F811
    """ "Loopy, wait. Is somebody in the boathouse?" It writes no full stop, and "wait is somebody" is no order."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            p.body.senses = (*p.body.senses[:2], Words(), p.body.senses[3])
            p.body.words = p.body.senses[2]
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, "groove")
            at = p.host.clock()
            p.body.ears.say(at)
            await written(p, ("Loopy wait",), slowly)
            p.policy.offer_words("u", "Loopy, wait", p.host.clock())
            await written(p, ("Loopy wait is", "Loopy wait is somebody"))
            p.policy.offer_words("u", "Loopy, wait. Is somebody", p.host.clock())
            await asyncio.sleep(2.5)
            assert p.policy.spoken_hold and rests(p, at, 2.) <= 12
            p.policy.offer_words("u", "Loopy, wait until", p.host.clock())  # unless that takes it back, too
            assert not p.policy.spoken_hold
            hearing.cancel()

    virtual(session())


def test_a_stop_that_only_the_ear_had_ends_when_the_conversation_says_that_it_was_none(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, "groove")
            p.body.ears.say(p.host.clock())
            await asyncio.sleep(2.3)
            assert p.policy.spoken_hold
            p.policy.offer_words("u", "We should never stop", p.host.clock())  # two in a hundred transcripts come so late
            await asyncio.sleep(2.)
            assert not p.policy.spoken_hold and p.doing in ("groove", "headbang")
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("word", ["stop", "freeze"])
def test_at_rest_she_waits_for_the_conversation_only_after_a_word_that_counts_there_and_the_conversation_counts(bank, virtual, word):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Ears(np.random.default_rng(3))) as p:
            await asyncio.sleep(4.)
            p.body.ears.beat = lambda now: None
            await p.until(lambda: p.host.clock() - p.body.shown_at > 5.1, limit=60)
            p.body.react(p.host.clock(), Reaction("start", "listen", "", 0., "curious", .8, .5))
            await asyncio.sleep(.6)
            at = p.host.clock()
            p.body.ears.halts.append(Halt(at - .25, word, True))
            await asyncio.sleep(1.2)
            assert (p.body.doubt is not None) == (word == "freeze")
            tell(p, word.capitalize() + "!", quick=False)
            await asyncio.sleep(3.)
            assert p.policy.spoken_hold and (rests(p, at) <= 12) == (word == "freeze")

    virtual(session())


def test_a_line_that_comes_again_when_it_is_over_takes_no_later_stop_back(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, "groove")
            p.policy.offer_words("u", "Please don't stop", p.host.clock())
            await asyncio.sleep(.8)
            at = p.host.clock()
            p.body.ears.say(at)
            await asyncio.sleep(.4)
            p.policy.offer_words("u", "Please don't stop", p.host.clock())  # the whole line once more, 1.2 s after its last word
            await asyncio.sleep(3.)
            assert p.policy.spoken_hold and rests(p, at) <= 12
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("line", [("stop", "stop st", "stop", "stop stop"), ("halt", "halt still"), ("stay still", "stay still Look", "stay still Lookie")])
def test_a_line_that_is_still_being_written_does_not_let_her_go_in_between(bank, virtual, line):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            p.body.senses = (*p.body.senses[:2], Words(), p.body.senses[3])
            p.body.words = p.body.senses[2]
            hearing = asyncio.create_task(microphone(p))
            for ear in (False, True):
                await set_off(p, "groove")
                at = p.host.clock()
                if ear:
                    p.body.ears.say(at)
                await written(p, line)
                await asyncio.sleep(3.)
                assert p.policy.spoken_hold and rests(p, at) <= 12
                tell(p, "You can move again.")
                p.body.words.said = []
            hearing.cancel()

    virtual(session())


def test_at_rest_a_sure_stop_holds_loopy_for_a_moment_and_an_unsure_one_not_at_all(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Ears(np.random.default_rng(3))) as p:
            await asyncio.sleep(4.)
            p.body.ears.beat = lambda now: None
            for sure in (False, True):
                await p.until(lambda: p.host.clock() - p.body.shown_at > 5.1, limit=60)
                p.body.react(p.host.clock(), Reaction("start", "listen", "", 0., "curious", .8, .5))
                await asyncio.sleep(.6)
                at = p.host.clock()
                p.body.ears.halts.append(Halt(at - .25, "stop", sure))
                await asyncio.sleep(.5)
                assert (p.body.doubt is not None) == sure and (rests(p, at, .4) <= 12) == sure
                await asyncio.sleep(.2)  # there is nothing to stop, so nobody has to wait for the conversation
                assert p.body.doubt is None and not p.policy.spoken_hold and not p.policy.hold_until

    virtual(session())


@pytest.mark.parametrize("wait", [.3, 1.2, 3.])
@pytest.mark.parametrize("by", ["words", "ear"])
def test_a_stop_just_after_the_last_beat_holds_ears_and_all_and_nothing_from_before_begins(bank, virtual, by, wait):  # noqa: F811
    """A stop just after the dance should also stop residual movement."""
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Ears(np.random.default_rng(3))) as p:
            p.motion.libraries["pollen_dance"], p.body.ears.beat = bundled_dances(), lambda now: None
            hearing = asyncio.create_task(microphone(p))
            await asyncio.sleep(2.)
            assert p.perform(dict(skill="groove", for_s=2))["status"] == "accepted"
            await p.until(lambda: p.body.run is None)
            await asyncio.sleep(wait)
            p.body.react(p.host.clock(), Reaction("start", "ear_perk", "", 0., "curious", 1., .5))  # of its own accord
            await asyncio.sleep(.15)
            at = p.host.clock()
            if by == "words":
                tell(p, "Stop!")
            else:
                p.body.ears.halts.append(Halt(at - .25, "stop", True))
            await asyncio.sleep(2.)
            assert p.policy.spoken_hold
            assert p.perform(dict(skill="wiggle"))["status"] == "rejected" == p.ask(performance="torso_twist")["status"]
            await asyncio.sleep(2.)
            assert rests(p, at) <= 12
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("wait", [.4, 1.7])
@pytest.mark.parametrize("busy", ["named", "routine", "groove"])
def test_a_sleep_goes_its_own_way_also_when_nobody_knows_yet_or_a_movement_has_just_set_off_again(bank, virtual, busy, wait):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(np.random.default_rng(2)), mind=LiveMind(), ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await set_off(p, busy)
            p.body.ears.say(p.host.clock(), False)
            await asyncio.sleep(wait)
            assert command(p.host, "sleep", "sleep")["accepted"]
            await asyncio.sleep(.04)
            assert p.motion._waited is None
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP and p.host.runtime.snapshot.resources_closed)
            await p.wake()
            assert p.body.doubt is None and p.body.total_failures == 0
            hearing.cancel()

    virtual(session())


def test_a_request_that_comes_while_nobody_knows_yet_waits_for_the_answer(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank, mind=None, ears=Song()) as p:
            hearing = asyncio.create_task(microphone(p))
            await asyncio.sleep(1.)
            for words, goes_on in (("Stop!", False), ("I never stop", True)):
                p.perform(dict(skill="groove", for_s=20))
                await asyncio.sleep(1.5)
                at = p.host.clock()
                p.body.ears.say(at)
                await asyncio.sleep(.3)
                assert p.perform(dict(skill="wiggle"))["status"] == "accepted"  # nobody can say yet that it is too late for that
                await asyncio.sleep(.3)
                assert rests(p, at, .5) <= 12
                tell(p, words)
                await asyncio.sleep(1.)
                assert p.policy.spoken_hold != goes_on and (p.body.run is not None or len(p.robot.since(at + 1.)) and np.ptp(p.robot.since(at + 1.), axis=0).max() > 3) == goes_on
                tell(p, "You can move again.")
                await asyncio.sleep(1.)
            hearing.cancel()

    virtual(session())


def main(first, last, races=0, rounds=8, said=50):
    """Print every broken rule of these seeds, and a line of counts. With a 1 behind them every order comes as a movement ends.
    ``said`` is how many in a hundred orders to be still somebody in the room gives."""
    clips, counts, total = Bank(STARTER), Counter(), Counter()
    for seed in range(first, last):
        try:
            for n, (kind, doing, faults) in enumerate(situations(clips, seed, rounds, bool(races), said / 100)):
                total[kind] += 1
                counts.update((kind, fault) for fault in faults)
                if faults:
                    print("BROKEN", seed, n, kind, doing, *faults, sep="\t")
        except Exception as exc:
            where = traceback.extract_tb(exc.__traceback__)[-1]
            counts["crash", type(exc).__name__] += 1
            print("CRASH", seed, type(exc).__name__, exc, f"{where.filename}:{where.lineno}", sep="\t")
    print("COUNT", dict(total), {"/".join(k): v for k, v in counts.items()}, sep="\t")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))

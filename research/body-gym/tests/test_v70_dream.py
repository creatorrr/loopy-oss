"""Does the watch over the made-up evenings find what it should? Each fault is planted in a short one, and nothing else is found there."""

import asyncio
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70 import dream, dream_book, dream_checks, dream_wild
from body_gym.v70.dream_checks import Checks, flat, sizes

from loopy.judgment import pastime
from loopy.motion import reach
from loopy.motion.bank import Bank
from loopy.motion.body import BodyState
from loopy.motion.expression import FIELDS
from loopy.motion.motion_stream import Beat
from loopy.motion.stream_body import Doubt, Reaction
from tests.test_stream_body import STARTER

LINES = dict(ask="Are you made of wood, Loopy?", chat="Bring the trombone.", praise="That was lovely, Loopy.", play="Dance with me, Loopy.", stop="Stop.", argue="No, it is not.", tease="You are very small.")


@pytest.fixture(scope="module")
def clips():
    return Bank(STARTER)


@pytest.fixture(scope="module")
def book():
    out = object.__new__(dream.Book)
    out.read = {}
    out.rows = dream.collections.defaultdict(list, {("written", "room", act): [dict(who="room", act=act, text=text)] for act, text in LINES.items()})
    return out


class Calm:
    """One person who sits there, and what else the test wants."""

    def __init__(self, during=None, bearing=10.):
        self.during, self.bearing = during, bearing

    def __call__(self, world, house):
        one = dream.Someone(world.rng, "one")
        one.talks_until, one.calls, one.here, one.way = -math.inf, False, True, [(0., self.bearing, .9, 8.)]
        world.people = [one]
        one.look(world.now, "loopy")
        return [self.during(world, house)] if self.during else []


def evening(monkeypatch, clips, book, plant=None, *, seconds=30., during=None, bearing=10., **traits):
    monkeypatch.setattr("body_gym.v70.dream_script.script", Calm(during, bearing))

    class Planted(Checks):
        def begin(self):
            before = getattr(plant, "before", False)
            if plant and before:
                plant(self.p)
            super().begin()
            if plant and not before:
                plant(self.p)
    traits = dict.fromkeys(("slow", "link", "hat", "real_ears", "noises", "halfway", "please", "stalls", "view", "cut", "voices", "names", "looks"), False) | dict(quick=True) | traits
    return dream.dream(3, book, clips, Planted, seconds=seconds, kind="family", **traits)


def shifted(**by):
    """The stream sends something else than it has planned, after ten seconds."""
    def plant(p):
        stream, began, sample = p.body.stream, p.world.now, p.body.stream.sample

        def wrong(now):
            row = np.array(sample(now), float)
            for name, how in by.items():
                row[FIELDS.index(name)] = how(row[FIELDS.index(name)], now - began)
            return row
        stream.sample = wrong
    return plant


def sent(**by):
    """The writer itself sends something else than it may, after some seconds. It holds back whatever the stream does wrong."""
    def plant(p):
        motion, step, began = p.motion, p.motion.step, p.world.now

        def wrong(now, dt):
            out = step(now, dt)
            return replace(out, **{name: how(getattr(out, name), now - began) for name, how in by.items()})
        motion.step = wrong
    plant.before = True
    return plant


def raises(*_, **__):
    raise RuntimeError("planted")


def fixed_beat(p):
    p.ears.beat = lambda now: Beat(.5 * math.ceil(now / .5), .5, (.5,) * 8)
    p.ears.found.append(dream.Seen("music_start", p.world.now))


def nods_on(p):
    p.jobs["nods"] = asyncio.create_task(nodding(p))


async def nodding(p):
    while True:
        await asyncio.sleep(2.)
        p.mind.took(p.world.now, Reaction("start", "nod", "p1"))


def leaks(p):
    step, p.mind.kept = p.mind.step, []
    p.mind.step = lambda *a, **k: p.mind.kept.append(0) or step(*a, **k)


def never_ends(p):
    p.voice.ask(perform=dict(steps=[dict(skill="nod")], timeout_s=2.))
    p.body.run.advance = lambda now, seen: p.body.run.cue
    p.body.run.deadline = p.world.now + 2


def asks(p):
    p.voice.ask(movement="look_left", endpoint="hold", hold_across_interruptions=True, lease=3.)  # without that she turns back by herself
    p.policy.active = lambda: True


def dreary(p):
    p.mind.took, p.mind.mood = lambda now, reaction: None, "sad"


def doubts(p):
    p.body._make_up_its_mind = lambda now: None
    p.body.doubt = Doubt(p.world.now, p.world.now, True, "", False)


def holds(p):
    p.policy.scope, p.policy.hold_until = p.host.runtime.snapshot.scope, math.inf


def drifts_while_held(p):
    shifted(yaw=lambda x, t: x + 2 * math.sin(3 * t))(p)
    p.policy.scope, p.policy.hold_until, p.policy.spoken_hold = p.host.runtime.snapshot.scope, p.world.now + 25, True


def off(p):
    p.body.fault, p.body.tries_at = "planted", math.inf


def broken_job(p):
    p.jobs["planted"] = asyncio.create_task(asyncio.sleep(0, None), name="planted")
    p.jobs["planted"] = asyncio.ensure_future(failing())


async def failing():
    raises()


def deaf_to_orders(p):
    async def dance():
        await asyncio.sleep(2.)
        p.voice.ask(perform=dict(steps=[dict(skill="groove", for_s=20)]))
        await asyncio.sleep(3.)
        p.world.book.rows["orders", "room", "stop"] = [dict(who="room", act="stop", text="Stop.", order=True)]
        await p.world.say(p.world.people[0], ("stop",), True, kind="orders")
    p.body._obey, p.ears.stops, p.mind.meanings.land = lambda *_: None, lambda: [], lambda *_: None
    p.voice.hears = lambda said: None
    p.jobs["dance"] = asyncio.create_task(dance())


def comes_to_nothing(p):
    async def ask():
        await asyncio.sleep(8.)
        p.body.target = lambda now, pose: pose
        p.policy.effect, p.checks.moved_at = None, 0.
        p.checks.ordered("named", dict(status="accepted"))
    p.jobs["ask"] = asyncio.create_task(ask())


PLANTS = {
    "danced on after a stop": deaf_to_orders,
    "nothing came of a request": comes_to_nothing,
    "error": lambda p: setattr(p.mind, "step", raises),
    "a sense is gone": lambda p: setattr(p.eyes, "events", raises),
    "a task has ended": broken_job,
    "stuck": lambda p: setattr(p.body, "target", lambda now, pose: pose),
    "a hold without end": holds,
    "still long after a stop": lambda p: setattr(p.body, "_held", lambda now: True),
    "a doubt without end": doubts,
    "a performance without end": never_ends,
    "a request without end": asks,
    "a feeling without end": lambda p: setattr(p.mind.judge.read.watcher.feel, "hurt_until", 1e9),
    "a sulk without end": dreary,
    "beyond a limit": sent(roll=lambda x, t: x + 4 * max(0., t - 5)),
    "too fast": sent(yaw=lambda x, t: x + 20 * (t > 10)),
    "jerk": shifted(pitch=lambda x, t: x - 1.5 * (t > 10)),
    "near the shell": sent(z=lambda x, t: x - .004 * min(4., max(0., t - 5)), roll=lambda x, t: x + 4 * min(4., max(0., t - 5))),
    "looks at nobody": shifted(yaw=lambda x, t: 40 * min(1., t / 4)),
    "restless": shifted(pitch=lambda x, t: x + 12 * max(0., math.sin(1.5 * t)) ** 6),
    "to and fro": shifted(yaw=lambda x, t: 16 * math.sin(4 * t)),
    "dances without music": fixed_beat,
    "again and again": nods_on,
    "grows": leaks,
    "moves though she is held": drifts_while_held,
    "no judgment": lambda p: setattr(p.body, "_think", lambda now: setattr(p.body, "thought", None)),
    "the stream stays off": off,
}


@pytest.fixture
def soon(monkeypatch):
    """What takes minutes on an evening takes seconds here."""
    for name, seconds in dict(STUCK_S=14., HELD_S=6., SULK_S=10., NOBODY_S=8., OFF_S=6., QUIET_S=1., RESTLESS=6).items():
        monkeypatch.setattr(dream_checks, name, seconds)


@pytest.mark.parametrize("kind", PLANTS)
def test_a_planted_fault_is_found(monkeypatch, clips, book, soon, kind):
    if kind == "grows":
        monkeypatch.setattr(dream_checks, "BIN_S", 10.)
    found = evening(monkeypatch, clips, book, PLANTS[kind], seconds=90. if kind == "grows" else 30., bearing=-30. if kind == "looks at nobody" else 10.).finds
    assert kind in {f["kind"] for f in found}, found


def test_an_ordinary_half_minute_has_none(monkeypatch, clips, book):
    assert not evening(monkeypatch, clips, book).finds


@pytest.mark.parametrize("deaf", [False, True])
def test_a_song_that_she_does_not_dance_to_is_found_and_one_that_she_does_is_not(monkeypatch, clips, book, deaf):
    async def song(world, house):
        await house.world.play_song(130., gaps=[], period=.5)

    def plant(p):
        p.ears.beat = lambda now, hears=p.ears.beat: None if deaf else hears(now)
    checks = evening(monkeypatch, clips, book, plant, during=song, seconds=120.)
    assert ("does not dance" in {f["kind"] for f in checks.finds}) == deaf, checks.finds


@pytest.mark.parametrize("fault", ["", "moves in her sleep", "does not go to bed", "does not wake"])
def test_a_night_is_a_night(monkeypatch, clips, book, fault):
    async def night(world, house):
        await asyncio.sleep(8.)
        await house.bed(12.)

    def plant(p):
        if fault == "does not go to bed":
            sleep = p.host.runtime.sleep
            p.host.runtime.sleep = lambda: p.host.runtime._receipt(True, "planted") if p.world.now < p.world.zero + 60 else sleep()
        elif fault == "does not wake":
            p.command = lambda name, command=p.command: command(name) if name == "sleep" else None
        elif fault:
            step = p.motion.step

            def stirs(now, dt):
                out = step(now, dt)
                if p.motion.body.state == BodyState.ASLEEP:
                    p.motion.pose = out = replace(out, yaw=2 * math.sin(now))
                return out
            p.motion.step = stirs
    checks = evening(monkeypatch, clips, book, plant, during=night, seconds=110. if "not" in fault else 45.)
    assert ({f["kind"] for f in checks.finds} & {"moves in her sleep", "does not go to bed", "does not wake"}) == ({fault} if fault else set()), checks.finds


def test_what_sleep_leaves_behind_is_seen(monkeypatch, clips, book):
    async def night(world, house):
        await asyncio.sleep(5.)
        house.mind.kept_from_yesterday = True
        await house.bed(3.)
    checks = evening(monkeypatch, clips, book, lambda p: setattr(p.mind, "kept_from_yesterday", False), during=night, seconds=30.)
    checks.wakes[0]["mind.kept_from_yesterday"] = False
    checks._left_over()
    assert any(k.startswith("mind.kept_from_yesterday: False -> True") for k in checks.left)


def test_an_evening_depends_on_its_number_alone(monkeypatch, clips, book):
    def once():
        return evening(monkeypatch, clips, book, seconds=20.).p.mind.log.issued
    assert once() == once()


def test_without_recorded_sounds_her_ears_are_told_what_there_is_to_hear(monkeypatch, clips, book):
    """Neither those nor the cheers in her own voice are in the repository."""
    monkeypatch.setattr("body_gym.v70.dream_sound.missing", lambda: ["catalog.json"])
    checks = evening(monkeypatch, clips, book, real_ears=True, noises=True, seconds=20.)
    assert not checks.finds and checks.p.sounds is None and "real_ears" not in checks.report()["traits"]


def test_a_book_without_a_line_reader_and_voices_is_one_of_plain_talk(monkeypatch, tmp_path, capsys):
    (tmp_path / "lines.json").write_text(json.dumps([dict(who="room", act=act, text=text) for act, text in LINES.items()]))
    monkeypatch.setattr("sys.argv", ["dream_book", *(str(tmp_path / name) for name in ("lines.json", "voices.json", "reader", "out.json"))])
    dream_book.main()
    told = capsys.readouterr().out
    assert "voices.json: every line is a written one" in told and "reader: she takes every line for plain talk" in told
    made = dream.Book(tmp_path / "out.json")
    assert made.rows["written", "room", "ask"] and made.rows["orders", "room", "stop"] and not made.read


def test_sizes_and_plain_values_are_read_without_going_round_in_circles():
    root = SimpleNamespace(host=None, motion=None, policy=None, body=None, mind=[[1, 2, 3]])
    assert sizes(root) == {"mind": 1, "mind[]": 3}
    assert flat([1, None, "x"], 2000., "a") == {"a#": 3, "a[0]": 1., "a[1]": None, "a[2]": "x"}


def test_her_judgment_alone_lives_through_wild_scenes_and_says_where_it_breaks(monkeypatch):
    before, rows = reach.active_model(), [dict(who=who, act=act, text=text) for act, text in LINES.items() for who in ("room", "loopy")]
    try:
        lived = [dream_wild.live(seed, rows, 200.) for seed in range(8)]
        assert all(seconds == 200. and broke is None for seconds, _, broke in lived) and sum(began for _, began, _ in lived) > 50
        monkeypatch.setattr(pastime.Pastime, "_think", lambda self, p, x: [][0])
        broke = [what for *_, what in (dream_wild.live(seed, rows, 200.) for seed in range(8)) if what]
        assert broke and all("list index out of range at <lambda>" in what for what in broke)
    finally:
        reach.use_model(before)

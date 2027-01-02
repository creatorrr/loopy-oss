"""The v70 stream in Play: production host, supervisor, policy and writer around a fake robot, on virtual time."""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import astuple, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.embodiment import COMPOSES
from loopy.contracts.performance import EVENTS, Seen, read_performance
from loopy.motion.bank import Bank
from loopy.motion.body import BodyState, Pose
from loopy.motion.body_policy import BodyPolicy
from loopy.motion.expression import FIELDS
from loopy.motion.motion import FaceTracker, Motion
from loopy.motion.motion_stream import ACCEL, Beat
from loopy.motion.reach import CLEARANCE_MM
from loopy.motion.stream_body import People, StreamBody, read_reaction, toward
from loopy.perception.attention import Candidate, Observation
from loopy.runtime.host import LoopyHost
from loopy.runtime.runtime import Channel, Effect, Source, State
from tests.test_loopy_host import Audio, Provider, command

STARTER = Path(__file__).parents[1] / "research/body-gym/body_gym/v70/starter_bank.npz"
ROLL, PITCH, YAW, BODY = range(4)
HEAD = [ROLL, PITCH, YAW, BODY]


@pytest.fixture(scope="module")
def bank():
    return Bank(STARTER)


class VirtualLoop(asyncio.SelectorEventLoop):
    """Time passes only while every task sleeps, so a minute of Play takes a few seconds."""

    now = 1000.

    def time(self):
        return self.now

    def _run_once(self):
        if not self._ready:
            self.now = max(self.now, min((h._when for h in self._scheduled if not h._cancelled), default=0.))
        super()._run_once()


class Robot:
    """The only thing a writer can reach. It remembers what it was sent, when and by which task."""

    def __init__(self, motion):
        self.motion, self.times, self.rows, self.writers, self.steps = motion, [], [], set(), []

    def set_target(self, **target):
        assert set(target) == {"head", "body_yaw", "antennas"} and np.isfinite(target["head"]).all()
        row = np.array([getattr(self.motion.sent, f) for f in FIELDS])
        assert np.degrees([target["body_yaw"], *target["antennas"]]) == pytest.approx(row[3:6])
        steps = [np.array(step) for _, step in self.motion.written]
        if abs(row - steps[-1]).max() > 0:  # what is not the latest step itself is halfway to it. Nothing older may go out
            assert self.motion.halfway and row == pytest.approx((steps[-1] + steps[-2]) / 2, abs=1e-12)
        else:
            self.steps.append(row)
        self.times.append(time.monotonic())
        self.rows.append(row.tolist())
        self.writers.add(asyncio.current_task().get_name())

    def since(self, at):
        return np.array([row for t, row in zip(self.times, self.rows, strict=True) if t >= at])


class Play:
    def __init__(self, host, motion, policy, robot):
        self.host, self.motion, self.policy, self.robot = host, motion, policy, robot
        self.body, self.face, self.count = policy.stream, None, 0
        self.said, self.stalls = "", lambda: False  # whether the camera stands still

    def ask(self, instruction="Go.", *, lease=20., **args):
        self.count += 1
        effect = Effect(f"ask{self.count}", self.host.runtime.snapshot.scope, Source.PRIMARY, Channel.MOTION,
                        "direct_body", self.host.clock() + lease)
        return self.host.outputs.body_tool(effect, dict(instruction=instruction, **args))

    def perform(self, *steps, lease=60., **plan):
        plan = dict(plan, steps=list(steps)) if steps else plan
        read_performance(plan)
        return self.ask(perform=plan, lease=lease)

    def stop(self):
        return self.ask("Hold your head still.", hold_across_interruptions=True)

    def say(self, *words, at=.1, gap=.4):
        """Loopy speaks: one word every ``gap`` seconds, as the provider and the audio bridge report it."""
        self.count += 1
        turn, marked, start = f"turn{self.count}", self.policy.marked_playback, self.host.clock() + at
        for i in range(len(words)):
            marked.words(turn, " ".join(words[:i + 1]))
            marked.receive(turn, int(gap * 48000))
            marked.schedule(turn, start + i * gap, int(gap * 24000))
        self.motion.expression.env.note_voiced(start, gap * len(words))

    async def camera(self):
        sequence = 0
        while True:
            if self.stalls():
                await asyncio.sleep(1 / 15)
                continue
            sequence += 1
            faces = () if self.face is None else (Candidate(.4, .3, .15, .2, .95, *self.face),)
            self.motion.observation = Observation(sequence, self.host.clock(), faces)
            await asyncio.sleep(1 / 15)

    async def until(self, ready, limit=20.):
        async with asyncio.timeout(limit):
            while not ready():
                await asyncio.sleep(.02)

    async def wake(self):
        assert command(self.host, "wake", f"wake{self.count}")["accepted"]
        await self.until(lambda: self.motion.body.state == BodyState.AWAKE and self.policy.active())

    @property
    def doing(self):
        return self.body.stream.status(self.host.clock())["skill"]

    def events(self, phase=None):
        return [e for e in self.motion.movements.recent if phase in (None, e["phase"])]


@asynccontextmanager
async def play(bank, *, clock=lambda: 0., worker=None, ears=None, eyes=None, mind=None, halfway=False, late=0., link=None, **others):
    motion = Motion(track=True, reach_model="refined", halfway=halfway)
    motion.now = time.monotonic()
    host = LoopyHost(Audio(), motion, lambda owner: Provider(owner), clock=time.monotonic,
                     attention=SimpleNamespace(available=True, fault=None, frames=0, detections=0))
    motion.movements.read_pose = lambda: motion.pose
    worker = worker or SimpleNamespace(uses_conversation=True, uses_words=True)
    policy = host.body_policy = motion.body_policy = BodyPolicy(host, worker, lambda: motion.pose)
    policy.stream = StreamBody(policy, motion, bank, ears=ears, eyes=eyes, mind=mind, seed=3, clock=clock, **others)
    robot = Robot(motion) if link is None else link.robot(motion)
    session = Play(host, motion, policy, robot)
    await host.start()

    async def write():
        await asyncio.sleep(late)
        await (motion.run(robot) if link is None else link.write(host, robot))

    tasks = [asyncio.create_task(job, name=name) for name, job in dict(
        watch=host.outputs.watch(), writer=write(), policy=policy.run(), camera=session.camera(), **(link.jobs(host) if link else {})).items()]
    try:
        await session.wake()
        yield session
        for task in tasks:
            assert not task.done(), task
    finally:
        await host.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.fixture
def virtual(monkeypatch):
    loop = VirtualLoop()

    async def inline(call, *args, **kwargs):
        done = call(*args, **kwargs)
        return await done if asyncio.iscoroutine(done) else done  # what would block a thread is a coroutine here

    monkeypatch.setattr(time, "monotonic", loop.time)
    monkeypatch.setattr(asyncio, "to_thread", inline)
    asyncio.set_event_loop(loop)
    yield loop.run_until_complete
    asyncio.set_event_loop(None)
    loop.close()


@pytest.mark.parametrize("name,yaw,least,most", [("left", 0., 29, 31), ("left", -30., 24, 26), ("left", 20., 49, 51), ("right", 30., -26, -24), ("right", -10., -41, -39)])
def test_a_look_to_one_side_ends_on_that_side(name, yaw, least, most):
    assert least < toward(name, yaw, -9., 1.)[0] < most and toward(name, yaw, -9., 1.)[1] == -9
    assert toward("up", yaw, -9., 1.) == (yaw, -23.)


@pytest.mark.parametrize("halfway", [False, True])
def test_a_scripted_session_has_one_writer_and_every_stop_wins(bank, virtual, caplog, halfway):
    async def session():
        async with play(bank, halfway=halfway) as p:
            assert p.host.capabilities.body_reactions == (COMPOSES,)
            clock, motion = p.host.clock, p.motion
            p.face = 12., -9.
            await asyncio.sleep(2.5)
            assert abs(motion.pose.yaw - 12) < 2  # the stream watches whoever is there

            # A named look plays on its usual path and is held.
            assert p.ask(movement="look_left", endpoint="hold")["status"] == "accepted"
            await p.until(lambda: p.policy.samples and clock() > p.policy.started + len(p.policy.samples) / 50)
            looked = motion.pose.yaw
            await asyncio.sleep(1.)
            assert looked > 25 and motion.pose.yaw == pytest.approx(looked, abs=.01)
            assert p.events("end")[-1]["observation"] == "still settling"  # Loopy said "I barely moved", because its motors were not there yet
            assert p.ask("Resume.", purpose="release")["status"] == "released"
            await asyncio.sleep(2.)
            assert abs(motion.pose.yaw - 12) < 2.5

            # Three steps, the second on a word.
            assert p.perform(dict(skill="nod"), dict(skill="startle", when="word", word="boo", size="large"),
                             dict(skill="tilt", hold_s=1))["status"] == "accepted"
            run = p.body.run
            await p.until(lambda: run.phase == "wait" and run.index == 1)
            await asyncio.sleep(1.)
            assert run.index == 1 and p.policy.shared_context(clock())["body"] == "performing"
            p.say("and", "then", "boo", "hello")
            heard = clock() + .1 + 2 * .4
            await p.until(lambda: p.body.run is None)
            starts = [t for t, step, what in run.history if what == "move"]
            assert run.outcome == "finished" and len(starts) == 3 and abs(starts[1] - heard) < .05
            assert run.history[-1][2] == "hold" and p.policy.effect is None
            told = [e for e in p.events("start") if e["source"] == "performance"]
            assert [e["doing"] for e in told] == ["nod", "startle", "tilt"]

            # A hold keeps the head where it comes to rest, through an interruption too.
            await asyncio.sleep(.5)
            p.stop()
            await asyncio.sleep(.6)
            p.host.runtime.interrupt()
            began = clock()
            await asyncio.sleep(2.)
            assert np.ptp(p.robot.since(began + .1), axis=0).max() < 1e-6
            p.ask("Resume.", purpose="release")
            await asyncio.sleep(1.5)

            # A stop in the middle of a dance, with everything still arriving that could restart it.
            assert p.perform(dict(skill="groove", for_s=30), dict(skill="startle", when="word", word="boo"),
                             rules=[dict(when="arrive", skill="bounce")])["status"] == "accepted"
            await asyncio.sleep(3.)
            assert p.doing == "groove" and np.ptp(p.robot.since(clock() - 1.5), axis=0).max() > 4
            old, run = p.body.stream.epoch, p.body.run
            before, stopped = p.robot.rows[-1], clock()
            p.stop()
            p.say("boo", "boo", "boo")
            p.body.seen.append(Seen("arrive", clock()))
            await asyncio.sleep(.7)
            assert run.outcome and p.body.run is None and not p.body.rules.rules
            assert not p.body.react(clock(), read_reaction(dict(phase="start", skill="laugh")), epoch=old)
            assert not p.body.react(clock(), read_reaction(dict(phase="start", skill="laugh")))
            assert not p.body.stream.react(clock(), read_reaction(dict(phase="start", skill="laugh")), epoch=old)
            still = p.robot.since(stopped + .6)
            await asyncio.sleep(5.)
            assert np.ptp(np.r_[still, p.robot.since(stopped + .6)], axis=0).max() < 1e-6
            assert abs(still[0] - before)[HEAD].max() < 6  # and it stopped where it was

            # Sleep and wake.
            p.face = None
            assert command(p.host, "sleep")["accepted"]
            await p.until(lambda: motion.body.state == BodyState.ASLEEP)
            rested = clock()
            await asyncio.sleep(1.)
            assert np.ptp(p.robot.since(rested + .1), axis=0).max() < 1e-6
            await p.until(lambda: p.host.runtime.snapshot.resources_closed)
            await p.wake()
            p.face = -14., -9.
            await asyncio.sleep(3.)
            assert abs(motion.pose.yaw + 14) < 2.5 and p.host.runtime.snapshot.state == State.ENGAGED

            assert p.robot.writers == {"writer"} and p.body.total_failures == 0
            assert max(np.diff(p.robot.times)) < .045
            status = json.loads(json.dumps(p.host.status()["body_controller"]))
            assert p.policy.decision_faults == 0 and status["stream"]["fault"] is None

    with caplog.at_level(logging.WARNING, logger="loopy"):
        virtual(session())
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


class Turning(Motion):
    """Turns a little on every step, and is its own robot, whose calls take as long as ``takes`` says. It keeps what went out:
    when, how far it is turned and whether that is a step or the way to one."""

    def __init__(self, **options):
        super().__init__(track=False, **options)
        self.out, self.steps, self.told, self.takes, self.pace, self.pause_motion = [], [], [], lambda n: 0., 5., False
        self.movements.written = lambda move, now: self.told.append(now)

    def step(self, now, dt):
        self.now = now
        self.steps.append(now)
        self.pose = replace(self.pose, yaw=self.pose.yaw + self.pace * min(dt, .04))
        return self.pose

    def set_target(self, *, body_yaw, **_):
        assert not self.pause_motion and self.enabled
        loop = asyncio.get_running_loop()
        self.out.append((loop.time(), self.sent.yaw, self.sent is self.pose))
        loop.now += self.takes(len(self.out))

    async def turn(self, *moments):
        """Run the writer, and do each of these (seconds, what) in turn while it does."""
        writer = asyncio.create_task(self.run(self))
        for seconds, what in moments:
            await asyncio.sleep(seconds)
            what()
        writer.cancel()
        await asyncio.gather(writer, return_exceptions=True)
        return np.array(self.out)


def nothing():
    pass


def test_something_new_goes_out_every_ten_milliseconds_by_a_clock_that_does_not_drift(virtual):
    motion = Turning(halfway=True)
    motion.takes = lambda n: .001 + .002 * (n % 3 == 0)
    at, yaw, step = virtual(motion.turn((20., nothing))).T
    assert np.array(motion.steps) == pytest.approx(motion.steps[0] + .02 * np.arange(len(motion.steps)), abs=1e-6)
    assert np.diff(at) == pytest.approx(np.full(len(at) - 1, .01), abs=1e-6) and np.diff(yaw)[2:] == pytest.approx(np.full(len(yaw) - 3, .05), abs=1e-6)
    assert step[1:].tolist() == [i % 2 for i in range(len(step) - 1)]  # the way there, and there
    assert motion.told == motion.steps[:len(motion.told)] and len(motion.told) == step.sum()  # each step is told of once


@pytest.mark.parametrize("call", [200, 201])
def test_after_a_slow_call_the_writer_goes_on_and_does_not_catch_up(virtual, call):
    motion = Turning(halfway=True)
    motion.takes = lambda n: .3 if n == call else .001
    at, yaw, _ = virtual(motion.turn((4., nothing))).T
    slow = call - 1
    assert at[slow + 1] - at[slow] < .32 and np.delete(np.diff(at), slow).max() < .012
    assert np.diff(at)[slow + 1:].min() > .0049 and np.diff(motion.steps).min() > .0099
    assert np.diff(yaw).max() < .11  # two steps' worth at the very most


@pytest.mark.parametrize("after", [.0005 + .002 * k for k in range(10)])
def test_a_stop_counts_from_the_next_step_and_nothing_older_comes_after_it(virtual, after):
    motion = Turning(halfway=True)
    at, yaw, _ = virtual(motion.turn((1. + after, lambda: setattr(motion, "pace", 0.)), (.2, nothing))).T
    stopped = next(t for t in motion.steps if t >= motion.steps[0] + 1. + after - 1e-9)
    assert (np.diff(yaw) >= 0).all() and np.ptp(yaw[at >= stopped]) == 0 and yaw[-1] == motion.pose.yaw


@pytest.mark.parametrize("after", [.0005 + .002 * k for k in range(10)])
def test_a_body_taken_up_anew_is_sent_nothing_from_before(virtual, after):
    """As after a lost link and when the motors come on, both of which begin where the body was measured."""
    motion, new = Turning(halfway=True), []

    def anew():
        motion.enabled = False
        motion.reseed(Pose(yaw=-9.))
        motion.enabled = True
        new.append(len(motion.out))

    out = virtual(motion.turn((1. + after, anew), (.2, nothing)))
    assert out[new[0] - 1, 1] > 4 and out[new[0]:, 1].max() < -7 and out[new[0], 2] == 1  # and the first is a whole step


@pytest.mark.parametrize("after", [.0005 + .002 * k for k in range(10)])
def test_a_hold_of_the_motors_lets_nothing_out_and_ends_with_a_whole_step(virtual, after):
    motion, held = Turning(halfway=True), []

    def hold(on):
        motion.pause_motion = on
        held.append(len(motion.out))

    def off():
        motion.enabled = False
        held.append(len(motion.out))

    out = virtual(motion.turn((1. + after, lambda: hold(True)), (.5, lambda: hold(False)), (.2, off), (.2, nothing)))
    assert held[0] == held[1] < held[2] == len(out) and out[held[1], 2] == 1


def test_a_writer_that_lost_its_link_starts_with_a_whole_step(virtual):
    async def session():
        motion = Turning(halfway=True)
        send, motion.set_target = motion.set_target, lambda **_: 1 / 0
        with pytest.raises(ZeroDivisionError):
            await motion.run(motion)
        motion.set_target = send
        return await motion.turn((.1, nothing))

    out = virtual(session())
    assert out[0, 2] == 1 and out[1, 2] == 0


def test_no_step_goes_through_the_shell_to_get_there():
    motion = Motion(halfway=True, reach_model="refined")
    a, b = Pose(yaw=1., right=10.), Pose(yaw=3., right=20., x=.002)
    assert motion._between(a, b) == Pose(yaw=2., right=15., x=.001) and motion._between(a, replace(a)) is None
    for least, goes in ((CLEARANCE_MM, True), (CLEARANCE_MM - .5, False)):
        motion.reach.escape_gap = lambda pose, least=least: least if pose["yaw"] == 2 else 9.
        assert (motion._between(a, b) is not None) == goes
    motion.reach.escape_gap = lambda pose: 0. if pose["yaw"] < 3 else 1.  # on the way up from where it lies
    assert motion._between(a, b) is not None


@pytest.mark.parametrize("changed", [True, False])
def test_the_jump_belongs_to_the_exchange_that_asked_for_the_count(bank, virtual, changed):
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            assert p.perform(dict(skill="wait_turn"), dict(skill="startle", when="word", word="three"))["status"] == "accepted"
            run = p.body.run
            p.say("one")
            await asyncio.sleep(1.)
            now = p.host.clock()
            p.body.offer_words("request", "Count to three and jump on three.", now, mic_interval=(run.start - 3., run.start - .5))
            assert not run.outcome
            if changed:
                p.body.offer_words("new", "How many eyes do you have?", now, mic_interval=(now - .4, now))
                await asyncio.sleep(.2)
                assert p.body.run is None and "spoken cue" in run.outcome
                p.say("three")
            else:
                p.say("two", "three")
            await asyncio.sleep(5.)
            assert sum(e.get("doing") == "startle" for e in p.events("start")) == (0 if changed else 1)
            assert p.policy.effect is None

    virtual(session())


def test_the_steps_and_what_is_told_of_them_are_the_same_with_what_goes_out_between(bank, virtual):
    async def session(halfway):
        asyncio.get_running_loop().now = 2000.  # small idle movements go by the time of day
        async with play(bank, halfway=halfway, late=.003) as p:  # so that nothing else ever happens at the very moment of a step
            p.face, began = (12., -9.), p.host.clock()
            await asyncio.sleep(1.005)
            p.ask(movement="nod", cycles=2)
            await asyncio.sleep(5.)
            p.perform(dict(skill="laugh"), dict(skill="tilt", hold_s=1))
            await asyncio.sleep(9.)
            told = [(e["id"], e["movement"], e["phase"], pytest.approx(e["at"] - began, abs=1e-6)) for e in p.events()]
            return told, np.array(p.robot.steps), len(p.robot.times)

    (told, steps, sent), (told_too, steps_too, sent_too) = (virtual(session(halfway)) for halfway in (False, True))
    assert [phase for _, _, phase, _ in told] == ["start", "end"] * 3
    assert [(*e[:3], e[3].expected) for e in told] == told_too
    assert abs(len(steps) - len(steps_too)) < 2 and steps[:-1] == pytest.approx(steps_too[:len(steps) - 1], abs=1e-6)
    assert sent == len(steps) and sent_too > 1.6 * sent


@pytest.mark.parametrize("busy_s, silent", [(0, True), (30, True), (0, False)])
def test_a_body_that_has_given_up_comes_back_by_itself_twice(bank, virtual, monkeypatch, busy_s, silent):
    """In four made-up talks it gave up because the computer was busy, and stood there until somebody put her to sleep."""
    from loopy.motion.motion_stream import MotionStream

    async def session():
        real, told, slow = [0.], [], [0.]
        refresh = MotionStream.refresh

        def refreshed(self, *args):
            real[0] += slow[0]
            return refresh(self, *args)
        monkeypatch.setattr(MotionStream, "refresh", refreshed)
        async with play(bank, clock=lambda: real[0]) as p:
            p.host.provider = SimpleNamespace(silent=silent, enqueue_context=lambda text, **how: told.append((text, how["response"])))
            hearing = asyncio.create_task(sounds(p))
            for time_of_it in range(3):
                await asyncio.sleep(2.)
                slow[0] = .03
                await p.until(lambda: p.body.fault, limit=20.)
                at = p.host.clock()
                await asyncio.sleep(busy_s)
                slow[0] = 0.
                if time_of_it == 2:
                    await asyncio.sleep(60.)
                    assert not p.policy.streaming  # that is enough, and somebody should look at it
                    break
                await p.until(lambda: p.policy.streaming, limit=45.)
                assert 20 <= p.host.clock() - at < 45 and p.host.clock() - at > busy_s and len(told) == time_of_it + 1
                back = p.host.clock()
                await asyncio.sleep(3.)
                rows = p.robot.since(back - .2)
                assert abs(np.diff(np.diff(rows, axis=0)[:, HEAD] * 50, axis=0)).max() <= ACCEL[HEAD].max() / 50 + 1e-6 and p.body.fault is None
            assert [response for _, response in told] == [silent] * 2 and all(("Say so" in text) == silent for text, _ in told)
            hearing.cancel()

    virtual(session())


@pytest.mark.parametrize("well_s", [600., 40.])
def test_it_comes_back_twice_in_ten_minutes_and_not_twice_in_an_evening(bank, virtual, monkeypatch, well_s):
    """A computer may be busy three times in a long evening. She must not stand about like furniture for all that is left of it."""
    monkeypatch.setattr("loopy.motion.stream_body.WELL_S", well_s)

    async def session():
        async with play(bank) as p:
            hearing = asyncio.create_task(sounds(p))
            for time_of_it in range(3):
                await asyncio.sleep(2.)
                p.body.failures, p.body.broken = [p.host.clock()] * 3, "Overrun"
                await p.until(lambda: p.body.fault, limit=1.)
                await asyncio.sleep(25.)
                assert p.policy.streaming == (time_of_it < 2)
            await asyncio.sleep(20.)
            assert p.policy.streaming == (well_s == 40.)
            hearing.cancel()

    virtual(session())


async def sounds(p):
    while True:
        p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=0, captured_at=p.host.clock()))
        await asyncio.sleep(.02)


@pytest.mark.parametrize("what", ["a hold", "a movement", "a night"])
def test_what_a_body_that_has_given_up_waits_for(bank, virtual, what):
    async def session():
        async with play(bank) as p:
            hearing = asyncio.create_task(sounds(p))
            await asyncio.sleep(2.)
            p.body.fault, p.body.tries_at, p.body.returns, p.body.back_at = "RuntimeError", p.host.clock() + .3, 2 * (what == "a night"), p.host.clock()
            if what == "a hold":
                p.policy.keep_still(p.host.clock())
                until = p.policy.hold_until
                await p.until(lambda: p.policy.streaming, limit=30.)
                assert p.host.clock() >= until
            elif what == "a movement":
                p.ask("Look left.", movement="look_left")
                await p.until(lambda: p.policy.effect is not None, limit=2.)
                during = p.policy.effect
                await p.until(lambda: p.policy.streaming, limit=30.)
                assert p.policy.effect is not during
            else:
                await asyncio.sleep(5.)
                assert not p.policy.streaming
                assert command(p.host, "sleep", "n")["accepted"]
                await p.until(lambda: p.motion.body.state == BodyState.ASLEEP, limit=15.)
                assert p.policy.streaming and p.body.returns == 0  # and it may give up twice more tomorrow
            hearing.cancel()

    virtual(session())


def test_a_body_that_has_given_up_without_a_model_holds_still_and_does_what_it_is_told_by_name(bank, virtual):
    """Play does not load Gemma for the stream, which never asks it anything."""
    async def session():
        worker = SimpleNamespace(uses_conversation=True, uses_words=True, uses_phrases=True, uses_spoken_control=True, started=False)
        async with play(bank, worker=worker) as p:
            hearing = asyncio.create_task(sounds(p))
            p.face = 14., -9.
            await asyncio.sleep(3.)
            assert p.policy.status()["worker"]["state"] == "left out" and p.policy.streaming and p.policy.status()["fault"] is None
            with pytest.raises(ValueError, match="perform for anything freer"):
                p.policy.direct(SimpleNamespace(id="x", scope=p.host.runtime.snapshot.scope, expires_at=1e9), dict(instruction="Look a bit wistful."))
            p.body.fault, p.body.tries_at = "RuntimeError", np.inf
            await asyncio.sleep(1.)
            at = p.host.clock()
            for yaw in (-20., 20., -10., 25.):  # somebody walks about before her
                p.face = yaw, -9.
                await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(at), axis=0).max() < 1e-9
            p.policy.frames.append((p.host.clock(), None, astuple(p.motion.pose)))  # with a camera the writer would have followed the face by itself
            assert p.policy.active() and p.policy.effect is None and not p.policy.can_follow_face(p.host.clock())
            p.ask("Nod.", movement="nod")
            await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(at)[:, 1]) > 5
            p.body.tries_at = p.host.clock()
            await p.until(lambda: p.policy.streaming, limit=5.)  # it does come back by itself, as with a model
            assert command(p.host, "sleep", "n")["accepted"]
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP, limit=15.)
            hearing.cancel()

    virtual(session())


def test_a_failing_or_slow_planner_settles_and_hands_over_without_a_jump(bank, virtual):
    async def session():
        real = [0.]
        async with play(bank, clock=lambda: real[0]) as p:
            p.face = 0., -9.
            await asyncio.sleep(1.)
            clock = p.host.clock

            async def break_it(fault, *, again):
                p.perform(dict(skill="groove", for_s=20))
                await asyncio.sleep(2.2)
                run, stream = p.body.run, p.body.stream
                refresh, at, failures = stream.refresh, clock(), p.body.total_failures
                stream.refresh = lambda *a: fault(refresh, *a)
                await p.until(lambda: p.body.total_failures > failures, limit=1.)
                p.ask("Resume.", purpose="release")
                assert run.outcome == "the motion planner failed" and p.policy.effect is None
                await asyncio.sleep(1.5)
                rows = p.robot.since(at - .1)
                speed = np.diff(rows, axis=0)[:, HEAD] * 50
                assert abs(np.diff(speed, axis=0)).max() <= ACCEL[HEAD].max() / 50 + 1e-6  # no snap, no dead stop
                pause = [row for t, row in zip(p.robot.times, p.robot.rows, strict=True) if at + .6 < t < at + 1.]
                assert np.ptp(pause, axis=0)[HEAD].max() < 1e-6  # it settled well before it tried again
                assert p.body.stream is not stream and (p.body.fault is None) == again

            def crash(refresh, *args):
                raise ZeroDivisionError

            def crawl(refresh, *args):
                real[0] += .03  # a tick and a half, every time
                return refresh(*args)

            await break_it(crash, again=True)
            await asyncio.sleep(2.)
            assert p.doing == "look"  # it recovers by itself
            await break_it(crawl, again=True)
            await asyncio.sleep(1.)
            await break_it(crash, again=False)

            # Three failures in a minute end the stream. Named movements and face following go on as in v62.
            assert not p.policy.streaming and COMPOSES not in p.host.capabilities.body_reactions
            assert p.perform(dict(skill="nod"))["status"] == "rejected"
            yaw = p.motion.pose.yaw
            side = "look_left" if p.motion.pose.roll < 0 else "look_right"  # it has stopped in the middle of a dance, and there is room only on one
            assert p.ask(movement=side)["status"] == "accepted"
            await asyncio.sleep(2.)
            assert abs(p.motion.pose.yaw - yaw) > 15
            assert max(np.diff(p.robot.times)) < .045

            # The next wake tries it again.
            command(p.host, "sleep")
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP and p.host.runtime.snapshot.resources_closed)
            await p.wake()
            await asyncio.sleep(1.)
            assert p.policy.streaming and p.doing == "look"

    virtual(session())


def test_the_voice_hears_on_which_side_a_sound_was(bank, virtual):
    """Two branches each had a BEHIND, one in degrees and one in pictures, and together nearly every sound was behind it."""
    async def session():
        async with play(bank) as p:
            assert [p.body._words("sound", b) for b in (0, 40, -40, 90, 150, -170)] == [
                "sound, ahead", "sound, left", "sound, right", "sound, left", "sound, behind me", "sound, behind me"]

    virtual(session())


def test_a_lost_lease_ends_the_performance_on_the_next_tick(bank, virtual):
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            for end in ("expiry", "revoked", "user speaks", "another request", "dance"):
                assert p.perform(dict(skill="groove", for_s=30), lease=2. if end == "expiry" else 60.)["status"] == "accepted"
                run, epoch = p.body.run, p.body.stream.epoch
                await asyncio.sleep(1.9)
                assert p.doing == "groove"
                at, before = p.host.clock(), np.array(p.robot.rows[-1])
                if end == "expiry":
                    await asyncio.sleep(.15)
                elif end == "revoked":
                    p.host.runtime.revoke_effect(p.policy.effect.id)
                elif end == "user speaks":
                    p.host.runtime.interrupt()
                elif end == "another request":
                    p.ask(movement="nod")
                await asyncio.sleep(.06)
                if end == "dance":
                    p.stop()
                    await asyncio.sleep(.06)
                assert run.outcome and p.body.run is None and p.body.stream.epoch > epoch, end
                if end in ("user speaks", "dance"):  # it stops within a few degrees, and not dead
                    await asyncio.sleep(.2)
                    rows = p.robot.since(at - .06)[:14, HEAD]
                    assert abs(rows[-1] - before[HEAD]).max() < 9
                    assert abs(np.diff(rows, 2, axis=0)).max() <= ACCEL[HEAD].max() / 2500 + 1e-6
                await asyncio.sleep(3.)
            p.perform(dict(skill="groove", for_s=30))
            await asyncio.sleep(1.9)
            p.motion.hold_body()  # what a health fault does
            at = p.host.clock()
            await asyncio.sleep(1.)
            assert p.motion.body.state == BodyState.HELD and p.body.run is None
            assert np.ptp(p.robot.since(at + .03), axis=0).max() < 1e-6

    virtual(session())


def test_a_standing_rule_answers_others_and_never_loopy_itself(bank, virtual):
    class Hearing:
        reports = ("laugh", "music_stop")
        events = []

        def beat(self, now):
            return Beat(now + .3, .5)

        def heard(self, now):
            found, self.events = self.events, []
            return found

        def forget(self, now):
            self.events = []

    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock = p.host.clock
            await asyncio.sleep(1.)
            before = p.host.runtime.snapshot
            assert p.ask(perform=dict(rules=[dict(when="laugh", skill="giggle")]))["status"] == "set"
            assert p.policy.effect is None and p.host.outputs.last_primary_motion_at < before.scope.epoch

            def laughed():
                return [e for e in p.events("start") if e["movement"] == "giggle"]

            p.say("ha", "ha", "ha")
            for _ in range(8):  # Loopy's own laughter, and its echo just afterwards
                await asyncio.sleep(.2)
                ears.events.append(Seen("laugh", clock()))
            await asyncio.sleep(1.5)
            assert not laughed()
            ears.events.append(Seen("clap", clock()))  # not something these ears claim to tell apart
            ears.events.append(Seen("laugh", clock()))
            await asyncio.sleep(.5)
            assert len(laughed()) == 1 and p.doing == "giggle"
            await asyncio.sleep(5.)
            p.host.runtime.interrupt()  # a rule outlives the turn it was asked in
            await asyncio.sleep(1.)
            ears.events.append(Seen("laugh", clock()))
            await asyncio.sleep(.5)
            assert len(laughed()) == 2
            p.stop()
            await asyncio.sleep(5.)
            p.ask("Resume.", purpose="release")
            await asyncio.sleep(.5)
            ears.events.append(Seen("laugh", clock()))
            await asyncio.sleep(.5)
            assert len(laughed()) == 2
            # Sleep ends the rules, and broken hearing never stops the body.
            p.ask(perform=dict(rules=[dict(when="laugh", skill="giggle")]))
            assert p.body.rules.rules
            ears.beat = None
            await asyncio.sleep(.5)
            assert p.body.ears is None and p.body.total_failures == 0 and p.doing == "look"
            command(p.host, "sleep")
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)
            assert not p.body.rules.rules

    virtual(session())


def test_a_dance_starts_on_the_beat_and_ends_with_the_music(bank, virtual, monkeypatch):
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_ODDS", 0.)

    class Song:
        reports = ("music_stop",)

        def __init__(self, now):
            self.start, self.end, self.told = now + 1.1, now + 9., False

        def beat(self, now):
            if self.start <= now < self.end:
                return Beat(self.start + .6 * np.ceil((now - self.start) / .6), .6)

        def heard(self, now):
            if now < self.end or self.told:
                return []
            self.told = True
            return [Seen("music_stop", now)]

    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            song = p.body.ears = Song(p.host.clock())
            await asyncio.sleep(1.5)
            assert p.perform(dict(skill="groove", when="beat", until="music_stop"), dict(skill="freeze", for_s=2),
                             dict(skill="side_eye", target="direction", name="left"))["status"] == "accepted"
            run = p.body.run
            await p.until(lambda: run.outcome, limit=30.)
            begun, frozen, looked = [t for t, _, what in run.history if what == "move"]
            assert run.outcome == "finished" and (begun - song.start) / .6 % 1 == pytest.approx(0, abs=.04)
            assert abs(frozen - song.end) < .05 and looked - frozen == pytest.approx(2, abs=.05)
            rows = np.array([r for t, r in zip(p.robot.times, p.robot.rows, strict=True) if frozen + .6 < t < looked])
            assert len(rows) > 50 and np.ptp(rows, axis=0).max() < 1e-6
            assert np.ptp(p.robot.since(begun)[:300, PITCH]) > 6

    virtual(session())


def test_robotics_er_borrows_the_gaze_and_gives_it_back(bank, virtual):
    async def session():
        async with play(bank) as p:
            p.face = -10., -9.
            await asyncio.sleep(2.)
            for busy in (False, True):
                if busy:
                    p.perform(dict(skill="groove", for_s=3))
                effect = Effect(f"er{busy}", p.host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION, "look_at",
                                p.host.clock() + 5)
                assert ("Busy" in p.host.outputs.look_at(effect, 25., -8., ttl=2.)) == busy
                await asyncio.sleep(1.6)
                assert (p.motion.pose.yaw > 20) != busy
                if not busy:
                    # The search camera needs an actual measured pose while
                    # it owns the gaze, before it hands the head back.
                    at = p.host.clock()
                    _, seen = p.policy.exposure(at)
                    assert seen is not None and seen[2] > 20
                    assert at - p.policy.measured_poses[-1][0] < .15
                await asyncio.sleep(4.)
                assert abs(p.motion.pose.yaw + 10) < 2.5 and p.body.total_failures == 0

    virtual(session())


def test_only_what_something_reports_can_be_waited_for(bank, virtual):
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(.5)
            assert p.host.capabilities.performance_cues == ("word", "arrive", "leave")
            for _ in range(3):
                p.policy.offer_direction(10., False)
            assert set(p.host.capabilities.performance_cues) == {"word", "arrive", "leave", "speech", "silence"}
            for plan, problem in ((dict(steps=[dict(skill="groove", until="music_stop")]), "music stop"),
                                  (dict(rules=[dict(when="laugh", skill="giggle")]), "laugh"),
                                  (dict(steps=[dict(skill="nod", when="speech", who="Ana")]), "who"),
                                  (dict(steps=[dict(skill="look", target="object", name="red mug")]), "red mug")):
                result = p.ask(perform=plan)
                assert result["status"] == "rejected" and problem in result["result"] and p.body.run is None
            assert p.ask("Do something lovely with your head.")["status"] == "rejected"

    virtual(session())


def test_a_model_reaction_is_labelled_in_words_and_ends_when_the_model_goes_quiet(bank, virtual):
    replies = []

    async def predict(observation):
        assert set(observation["tracks"]) <= {"f1"}
        return dict(reaction=replies.pop(0) if replies else None)

    async def session():
        worker = SimpleNamespace(uses_conversation=True, uses_words=True, uses_reactions=True, predict=predict)
        async with play(bank, worker=worker) as p:
            p.face = 20., -9.
            frame = np.zeros((180, 320, 3), np.uint8)

            async def film():
                while True:
                    p.policy.offer_frame(frame, p.host.clock(), None)
                    await asyncio.sleep(.1)

            film = asyncio.create_task(film())
            await asyncio.sleep(2.)
            replies.append(dict(phase="start", skill="startle", about="f1", mood="suspicious", note="you moved"))
            await asyncio.sleep(5.)
            (start,), = [[e for e in p.events("start") if "doing" in e]]
            assert (start["doing"], start["about"], start["mood"], start["note"]) == (
                "startle", "person, left", "suspicious", "you moved")
            assert "f1" not in str(p.events()) and p.events("end")
            replies.append(dict(phase="start", skill="groove"))
            await asyncio.sleep(4.)
            assert p.doing == "groove"
            await asyncio.sleep(6.)
            assert p.doing == "look"
            replies.extend([dict(phase="start", skill="hold"), dict(phase="start", skill="nod", intensity=float("nan"))])
            await asyncio.sleep(1.)
            assert p.doing == "look" and p.policy.decision_faults == 0
            film.cancel()

    virtual(session())


def face(yaw, size=.2):
    return Candidate(.4, .3, size, size, .9, yaw, -8.)


def test_people_keep_their_names_and_a_turning_head_is_not_an_arrival():
    people, at, number = People(), [0.], [0]

    def watch(seconds, *faces, head=0.):
        events = []
        for _ in range(round(seconds * 15)):
            at[0], number[0] = at[0] + 1 / 15, number[0] + 1
            events += people.see(number[0], at[0], [face(y) for y in faces], head)
        return events

    assert watch(1., 5.) == []  # there from the start
    assert watch(1., 5., -30.) == [] and set(people.tracks) == {"f1", "f2"}
    watch(1., -28., 6.)
    assert people.tracks["f1"][1] == 6 and people.tracks["f2"][1] == -28
    assert people.main(at[0], voice=-27.) == "f2" and people.main(at[0], current="f2") == "f2"
    assert watch(6., head=0.) == []  # two people lost at once are not one leaving
    assert watch(1., 8.) == ["arrive"]
    assert watch(4., head=0.) == ["leave"]
    assert watch(3., head=-45.) == [] and watch(1., 10., head=0.) == []  # it was looking elsewhere


class Eyes:
    """What ``Watching`` publishes, without a camera."""

    def __init__(self):
        self.fault, self.picture, self.told = None, (0, 0., 0., ()), []

    def show(self, at, *people, yaw=0.):
        self.picture = self.picture[0] + 1, at, yaw, tuple(
            SimpleNamespace(id=name, seen_at=at, bearing=bearing, elevation=9., head=(.4, .3, .6, .6)) for name, bearing in people)

    def events(self, since):
        return tuple(e for e in self.told if e.noticed > since)

    def forget(self, now):
        self.picture, self.told = (0, 0., 0., ()), []


def test_live_eyes_say_who_is_there_and_the_face_tracker_takes_over_when_they_stop(bank, virtual):
    async def session():
        eyes = Eyes()
        async with play(bank, eyes=eyes) as p:
            clock = p.host.clock
            p.face = -20., -9.
            await asyncio.sleep(2.)
            assert set(p.body.people.tracks) == {"f1"} and "wave" not in p.body.cues

            async def film(seconds):
                for _ in range(round(seconds * 15)):
                    eyes.show(clock() - .4, ("p1", 15.))
                    await asyncio.sleep(1 / 15)

            await film(2.5)
            assert set(p.body.people.tracks) == {"p1"} and "wave" in p.body.cues
            assert abs(p.motion.pose.yaw - 15) < 2.5  # it watches where the eyes say, not where the tracker does
            assert not [e for e in p.events() if e["phase"] == "start"]  # and nobody arrived or left

            assert p.ask(perform=dict(rules=[dict(when="wave", skill="giggle")]))["status"] == "set"

            def wave():
                return SimpleNamespace(kind="wave", who="p1", noticed=clock(), at=clock() - 1.4, until=clock() - .5)

            eyes.told = [wave()]
            await film(1.)
            assert p.doing == "look" and len(p.body.gestures) == 1  # it was over before the rule was made
            eyes.told = [wave()]
            await film(1.)
            assert p.doing == "giggle" and len(p.body.gestures) == 2  # one wave is told once
            await film(6.)
            assert len([e for e in p.events("start") if e["movement"] == "giggle"]) == 1

            eyes.fault = "TimeoutError: the worker stalled"
            await asyncio.sleep(2.5)
            assert set(p.body.people.tracks) == {"f2"} or set(p.body.people.tracks) == {"f1"}
            assert abs(p.motion.pose.yaw + 20) < 2.5 and p.body.total_failures == 0 and "wave" not in p.body.cues

    virtual(session())


def test_a_bang_is_noticed_while_loopy_talks_and_silence_is_told_once(bank, virtual):
    class Hearing:
        reports, fault = ("bang", "laugh", "silence"), None

        def __init__(self):
            self.found, self.frames, self.played_back, self.hushed = [], [], [], []

        def beat(self, now):
            return None

        def heard(self, now):
            found, self.found = self.found, []
            return found

        def forget(self, now):
            self.found = []

        def hear(self, pcm, at):
            self.frames.append(at)

        def played(self, samples, at, rate):
            self.played_back.append((len(samples), at, rate))

        def hush(self, now):
            self.hushed.append(now)

    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock, told = p.host.clock, []
            advance = p.body.rules.advance
            p.body.rules.advance = lambda now, seen: told.extend(e.kind for e in seen) or advance(now, seen)
            await asyncio.sleep(1.)
            p.say("one", "two", "three", "four", "five")
            await asyncio.sleep(.6)
            ears.found = [Seen("bang", clock() - .4), Seen("laugh", clock() - .4)]
            await asyncio.sleep(.2)
            assert "bang" in told and "laugh" not in told
            p.policy.offer_direction(5., False)
            ears.found = [Seen("silence", clock())]
            await asyncio.sleep(.2)
            assert "silence" not in told  # the microphone array is there to tell it
            await asyncio.sleep(6.)
            ears.found = [Seen("silence", clock())]
            await asyncio.sleep(.2)
            assert told.count("silence") == 1
            ears.fault = "EOFError"
            assert not {"beat", "bang", "laugh"} & set(p.body.cues)

            p.policy.offer_audio(SimpleNamespace(pcm=b"\0" * 640, captured_at=clock(), sequence=1))
            p.policy.offer_room(np.zeros(480), clock() + .4, 24000)
            p.policy.interrupt_playback()
            assert len(ears.frames) == len(ears.hushed) == 1 and ears.played_back[0][0] == 480

    virtual(session())


class Hearing:
    """Ears that hear what a test tells them."""

    reports, fault = ("bang", "clap", "music_start", "music_stop", "silence"), None

    def __init__(self):
        self.found, self.pulse = [], None

    def beat(self, now):
        return self.pulse

    def heard(self, now):
        found, self.found = self.found, []
        return found

    def forget(self, now):
        self.found, self.pulse = [], None


def overhear(p):
    """Everything the body notices from here on."""
    told, notice = [], p.body._notice

    def noticed(now):
        seen = notice(now)
        told.extend(seen)
        return seen

    p.body._notice = noticed
    return told


@pytest.mark.parametrize("music", [True, False])
def test_asked_to_dance_it_dances_at_once_and_until_somebody_says_stop(bank, virtual, music):
    """The words are enough. System 2 thinks about them for seconds, or for half a minute while a song plays."""
    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock = p.host.clock
            start = clock() + .3
            if music:
                ears.found = [Seen("music_start", clock() - .1)]
                ears.beat = lambda now: Beat(start + .5 * np.ceil((now - start) / .5), .5)
            await asyncio.sleep(1.)
            p.policy.offer_words("u1", "Can you dance", clock())
            asked = clock()
            await asyncio.sleep(12.)
            assert p.doing in ("groove", "headbang") and p.body.run.outcome is None
            rows = p.robot.since(asked + 1.5)
            assert min(np.ptp(rows[i:i + 75, PITCH]) for i in range(0, len(rows) - 75, 25)) > 8  # large, and without a pause
            if music:  # the end of the song is the end of the dance
                ears.beat, ears.found = lambda now: None, [Seen("music_stop", clock() - .1)]
                await p.until(lambda: p.doing == "take_bow", limit=2.)
            else:
                p.policy.offer_words("u2", "Stop", clock())
                await asyncio.sleep(1.5)
                assert p.body.run is None and np.ptp(p.robot.since(clock() - .5)[:, PITCH]) < .5
            assert p.body.total_failures == 0

    virtual(session())


@pytest.mark.parametrize("words,starts", [("Loopy. Dance. Now.", False), ("Dance, robot!", False), ("I said dance!", False), ("Loopy, dance!", False),
                                          ("Somebody has to. Loopy , dance", False), ("Could you pass me that? Dance!", False),
                                          ("Can you dance", True), ("Dance for us", True), ("Come on, dance", True)])
def test_a_dance_that_is_barked_for_waits_for_her_word(bank, virtual, words, starts):
    """Her voice held out for a please while her body was already dancing. In a game, and to a song, nobody has to ask, and a stop never waits."""
    async def session():
        async with play(bank, ears=Hearing(), wants_a_please=True) as p:  # she has just woken, and still wants it
            clock = p.host.clock
            await asyncio.sleep(1.)
            p.policy.offer_words("u1", words, clock())
            await asyncio.sleep(1.5)
            assert (p.doing in ("groove", "headbang")) == starts
            p.policy.offer_words("u2", "Would you dance, please?", clock())
            await p.until(lambda: p.doing in ("groove", "headbang"), limit=1.5)
            p.policy.offer_words("u3", "Stop", clock())
            await asyncio.sleep(1.5)
            assert p.body.run is None and np.ptp(p.robot.since(clock() - .5)[:, PITCH]) < .5
            p.policy.offer_words("u4", "Dance!", clock())  # the freeze dance goes on
            await p.until(lambda: p.doing in ("groove", "headbang"), limit=1.5)
            assert p.body.total_failures == 0

    virtual(session())


@pytest.mark.parametrize("words", ["Dance!", "Loopy. Dance. Now.", "Loopy, dance!"])
def test_the_classic_one_dances_at_any_word_for_it(bank, virtual, words):
    async def session():
        async with play(bank, ears=Hearing()) as p:
            await asyncio.sleep(1.)
            p.policy.offer_words("u1", words, p.host.clock())
            await p.until(lambda: p.doing in ("groove", "headbang"), limit=1.5)

    virtual(session())


def song(ears, clock, on):
    """The music begins or stops."""
    ears.found = [Seen("music_start" if on else "music_stop", clock() - .1)]
    ears.beat = lambda now: Beat(.5 * np.ceil(now / .5), .5) if on else None


@pytest.mark.parametrize("also", [None, dict(when="music_stop", skill="freeze", until="music_start"), dict(when="music_stop", skill="freeze", for_s=1.)])
def test_freeze_dance_goes_on_for_as_many_rounds_as_there_are(bank, virtual, also, monkeypatch):
    """It dances whenever there is music. When that stops it keeps the pose it is in until there is some again, however the rules were put."""
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_ODDS", 0.)
    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock = p.host.clock
            await asyncio.sleep(1.)
            rules = [dict(when="music_start", skill="groove", until="music_stop"), *[also] * (also is not None)]
            assert p.ask(perform=dict(rules=rules))["status"] == "set"
            await asyncio.sleep(.5)
            for dances, quiet in ((4., 5.), (3., 1.6), (2.5, 7.)):
                song(ears, clock, True)
                await asyncio.sleep(.8)
                since = clock()
                await asyncio.sleep(dances - .8)
                assert p.doing == "groove" and np.ptp(p.robot.since(since)[:, PITCH]) > 8
                song(ears, clock, False)
                await asyncio.sleep(.6)
                since, there = clock(), p.robot.rows[-1]
                await asyncio.sleep(quiet - .6)
                assert np.ptp(p.robot.since(since), axis=0).max() < 1e-6 and p.robot.rows[-1] == there
            p.policy.offer_words("u1", "Stop, that was fun", clock())
            await asyncio.sleep(1.)
            song(ears, clock, True)
            await asyncio.sleep(2.)
            assert p.body.run is None and p.doing != "groove"  # the game is over
            assert p.body.total_failures == 0

    virtual(session())


def test_to_dance_while_there_is_music_begins_at_once_when_there_is_some(bank, virtual):
    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            song(ears, p.host.clock, True)
            await asyncio.sleep(2.)
            p.ask(perform=dict(rules=[dict(when="music_start", skill="groove", until="music_stop")]))
            await asyncio.sleep(.5)
            assert p.doing == "groove"

    virtual(session())


def test_a_dance_that_was_asked_for_waits_for_a_song_in_a_break_and_does_not_begin_anew(bank, virtual):
    """The ears need a second or two until they say that the song is over. Until then it must not dance on in the silence."""
    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            song(ears, p.host.clock, True)
            await asyncio.sleep(1.)
            p.perform(dict(skill="groove", until="music_stop"))
            await asyncio.sleep(4.)
            ears.beat = lambda now: None
            await asyncio.sleep(.5)
            since = p.host.clock()
            await asyncio.sleep(1.4)
            assert np.ptp(p.robot.since(since), axis=0).max() < .2
            song(ears, p.host.clock, True)
            await asyncio.sleep(.6)
            since = p.host.clock()
            await asyncio.sleep(1.5)
            assert np.ptp(p.robot.since(since)[:, PITCH]) > 8 and not p.body.stream.dancer.soft

    virtual(session())


@pytest.mark.parametrize("music", [True, False])
@pytest.mark.parametrize("words", ["Go!", "Go on.", "Keep dancing!", "Again!", "Chalo, phir se!", "चलो", "नाचते रहो"])
def test_after_a_stop_go_brings_the_dance_back(bank, virtual, words, music):
    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock = p.host.clock
            if music:
                song(ears, clock, True)
            await asyncio.sleep(1.)
            p.policy.offer_words("u1", "Can you dance?", clock())
            await asyncio.sleep(4.)
            p.policy.offer_words("u2", "Stop!", clock())
            await asyncio.sleep(3.)
            assert p.policy.spoken_hold and p.body.run is None
            p.policy.offer_words("u3", words, clock())
            await asyncio.sleep(.8)
            assert p.doing in ("groove", "headbang") and not p.policy.spoken_hold

    virtual(session())


@pytest.mark.parametrize("game", [dict(rules=[dict(when="music_start", skill="groove", until="music_stop")]),
                                  dict(steps=[dict(skill="groove", until="music_stop"), dict(skill="freeze", for_s=9.)])])
def test_in_the_freeze_dance_its_ears_shiver_until_somebody_says_stop(bank, virtual, game, monkeypatch):
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_ODDS", 1.)
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_S", (.7, .8))
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_NEXT_S", (1.5, 1.6))
    right, left = FIELDS.index("right"), FIELDS.index("left")

    def strokes(ears):
        way = np.sign(np.diff(ears)[abs(np.diff(ears)) > .3])
        return int(np.sum(way[1:] != way[:-1]))

    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock = p.host.clock
            await asyncio.sleep(1.)
            p.ask(perform=game)
            await asyncio.sleep(.5)
            song(ears, clock, True)
            await asyncio.sleep(6.)
            song(ears, clock, False)
            await asyncio.sleep(.6)
            since = clock()
            await asyncio.sleep(1.2)
            rows = p.robot.since(since)
            assert np.ptp(np.delete(rows, (right, left), axis=1), axis=0).max() < 1e-6
            assert strokes(rows[:, left]) >= 5 and strokes(rows[:, right]) >= 5 and 5 < np.ptp(rows[:, left]) < 9
            await asyncio.sleep(1.55)  # and they do so again, but not once somebody means it
            p.policy.offer_words("u1", "Stop!", clock())
            await asyncio.sleep(.2)
            since = clock()
            await asyncio.sleep(6.)
            assert np.ptp(p.robot.since(since), axis=0).max() < .01
            assert p.body.total_failures == 0

    virtual(session())


@pytest.mark.parametrize("how", ["hold", "steps", "rule"])
def test_whoever_is_told_to_keep_still_does_not_shiver(bank, virtual, how, monkeypatch):
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_ODDS", 1.)

    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock = p.host.clock
            await asyncio.sleep(1.)
            if how == "hold":
                p.policy.offer_words("u1", "Hold that pose!", clock())
            elif how == "steps":
                p.ask(perform=dict(steps=[dict(skill="freeze", for_s=12.)]))
            else:
                p.ask(perform=dict(rules=[dict(when="clap", skill="freeze", for_s=12.)]))
                await asyncio.sleep(.2)
                ears.found = [Seen("clap", clock() - .1)]
            await asyncio.sleep(.8)
            since = clock()
            await asyncio.sleep(10.)
            assert np.ptp(p.robot.since(since), axis=0).max() < .01

    virtual(session())


def test_after_a_stop_in_the_freeze_dance_go_brings_the_whole_game_back(bank, virtual, monkeypatch):
    """A stop ends every standing rule. Without its rule the next silence was a bow and not a freeze."""
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_ODDS", 0.)
    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock = p.host.clock
            await asyncio.sleep(1.)
            p.ask(perform=dict(rules=[dict(when="music_start", skill="groove", until="music_stop")]))
            await asyncio.sleep(.5)
            song(ears, clock, True)
            await asyncio.sleep(3.)
            p.policy.offer_words("u1", "Stop!", clock())
            await asyncio.sleep(1.5)
            assert p.policy.spoken_hold and p.body.run is None and not p.body.rules.rules
            p.policy.offer_words("u2", "Go!", clock())
            await asyncio.sleep(1.)
            assert p.doing == "groove" and not p.policy.spoken_hold
            for _ in range(2):
                song(ears, clock, False)
                await asyncio.sleep(.6)
                there = p.robot.rows[-1]
                await asyncio.sleep(5.)
                assert p.robot.rows[-1] == there and p.doing != "take_bow"
                song(ears, clock, True)
                await asyncio.sleep(1.5)
                assert p.doing == "groove"

    virtual(session())


def test_go_brings_back_a_dance_that_was_asked_for_beside_a_rule_about_something_else(bank, virtual):
    async def session():
        async with play(bank, ears=Hearing()) as p:
            clock = p.host.clock
            await asyncio.sleep(1.)
            p.ask(perform=dict(rules=[dict(when="clap", skill="giggle")]))
            p.policy.offer_words("u1", "Can you dance?", clock())
            await asyncio.sleep(4.)
            p.policy.offer_words("u2", "Stop!", clock())
            await asyncio.sleep(1.)
            assert p.body.run is None and not p.body.rules.rules
            p.policy.offer_words("u3", "Go!", clock())
            await asyncio.sleep(1.)
            assert p.doing in ("groove", "headbang") and len(p.body.rules.rules) == 1

    virtual(session())


def test_go_is_about_a_dance_only_after_one_and_when_nothing_else_follows(bank, virtual):
    async def session():
        async with play(bank, ears=Hearing()) as p:
            clock = p.host.clock
            await asyncio.sleep(1.)
            p.policy.offer_words("u1", "Go!", clock())
            await asyncio.sleep(1.)
            assert p.body.run is None
            p.policy.offer_words("u2", "Can you dance?", clock())
            await asyncio.sleep(3.)
            p.policy.offer_words("u3", "Stop!", clock())
            await asyncio.sleep(1.)
            p.policy.offer_words("u4", "Go", clock())
            await asyncio.sleep(.3)
            assert p.body.run is not None
            p.policy.offer_words("u4", "Go to", clock())
            await asyncio.sleep(1.)
            assert p.body.run is None and p.policy.spoken_hold

    virtual(session())


@pytest.mark.parametrize("then", [" to", ""])
def test_long_after_the_stop_half_a_go_to_bed_makes_her_hop_no_more(bank, virtual, then):
    """The first word of "go to bed" is all that a recogniser has of it for a moment, and a "go" makes a dance go on."""
    async def session():
        async with play(bank, ears=Hearing()) as p:
            clock = p.host.clock
            await asyncio.sleep(1.)
            p.policy.offer_words("u2", "Can you dance?", clock())
            await asyncio.sleep(3.)
            p.policy.offer_words("u3", "Stop!", clock())
            await asyncio.sleep(15.)
            p.policy.offer_words("u4", "Sleep tight. Go", clock())
            for sequence in range(1000, 1015):  # it is looked at with every sound that comes in
                p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=sequence, captured_at=clock()))
                await asyncio.sleep(.02)
            assert p.body.run is None
            if then:
                p.policy.offer_words("u4", "Sleep tight. Go to", clock())
            for sequence in range(1015, 1070):
                p.policy.offer_audio(SimpleNamespace(pcm=b"", sequence=sequence, captured_at=clock()))
                await asyncio.sleep(.02)
            assert (p.body.run is None) is bool(then)  # and with nothing after it, it is one

    virtual(session())


def test_what_happened_before_a_performance_neither_ends_it_nor_moves_it_on(bank, virtual):
    async def session():
        ears, eyes = Hearing(), Eyes()
        async with play(bank, ears=ears, eyes=eyes) as p:
            clock = p.host.clock
            eyes.show(clock() - .4)
            await asyncio.sleep(.1)
            banged = clock()
            await asyncio.sleep(.2)
            p.perform(dict(skill="groove", until="wave"), dict(skill="freeze", for_s=3), cancel_on=["bang"])
            run = p.body.run
            await asyncio.sleep(.2)
            ears.found = [Seen("bang", banged)]  # the microphone and the ears take 0.4 s together
            eyes.show(clock() - .4)
            eyes.told = [SimpleNamespace(kind="wave", who="p1", noticed=clock(), at=banged - 1., until=banged)]
            await asyncio.sleep(1.)
            assert run.outcome is None and run.index == 0 and not run.heard
            waved = clock()
            await asyncio.sleep(.5)
            eyes.show(clock() - .4)
            eyes.told = [SimpleNamespace(kind="wave", who="p1", noticed=clock(), at=waved - 1., until=waved)]
            await asyncio.sleep(.1)
            assert run.index == 1
            ears.found = [Seen("bang", clock() - .4)]  # as late as the first, and after the beginning
            await asyncio.sleep(.1)
            assert run.outcome == "cancelled by bang"

    virtual(session())


@pytest.mark.parametrize("began", ["before", "during"])
def test_music_that_stops_while_loopy_talks_ends_its_dance(bank, virtual, began):
    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock, told = p.host.clock, overhear(p)
            if began == "during":
                p.say("oh", "nice")
                await asyncio.sleep(.5)
            ears.found, ears.pulse = [Seen("music_start", clock() - .1)], Beat(clock() + .2, .5)
            await asyncio.sleep(2.)
            p.perform(dict(skill="groove", until="music_stop"), dict(skill="freeze", for_s=1))
            run = p.body.run
            p.say("I", "love", "this", "song")
            await asyncio.sleep(1.)
            ears.found, ears.pulse = [Seen("music_stop", clock() - .4)], None
            await asyncio.sleep(.1)
            assert run.index == 1 and [e.kind for e in told].count("music_stop") == 1
            await p.until(lambda: run.outcome)
            p.say("la", "la", "la", "la")  # what sounds like music now is Loopy itself
            await asyncio.sleep(.6)
            ears.found = [Seen("music_start", clock() - .1)]
            await asyncio.sleep(.8)
            ears.found = [Seen("music_stop", clock() - .1)]
            await asyncio.sleep(.1)
            assert [e.kind for e in told if e.kind.startswith("music")] == ["music_start"] * (began == "before") + ["music_stop"]

    virtual(session())


def test_silence_is_told_by_whoever_heard_the_noise_and_only_once(bank, virtual):
    async def session():
        ears = Hearing()
        async with play(bank, ears=ears) as p:
            clock, told = p.host.clock, overhear(p)

            async def listen(seconds, speech=False, quiet_at=None):
                for i in range(round(seconds * 10)):
                    p.policy.offer_direction(5. if speech else None, speech)
                    if i == quiet_at:
                        ears.found = [Seen("silence", clock() - .4)]
                    await asyncio.sleep(.1)
                return [e.kind for e in told].count("silence")

            assert await listen(4., quiet_at=20) == 1  # something else than a voice, which the array never heard
            assert await listen(1., speech=True) == 1
            assert await listen(5., quiet_at=20) == 2  # the ears are sooner than the array
            assert await listen(1., speech=True) == 2
            assert await listen(5., quiet_at=30) == 3  # and here they are later

    virtual(session())


def test_a_sleep_ends_everything_that_was_seen_and_heard(bank, virtual):
    rooms = pytest.importorskip("tests.test_room_ears")
    if rooms.NETS is None:
        pytest.skip("ear.npz and room.npz are not installed")
    song = rooms.tune(8)[0]
    before = np.concatenate([song, rooms.buzz(([0, 2], [0, 4]), 2), rooms.hiss(.5)])
    for at in (9.6, 9.9):
        rooms.add(before, .3 * rooms.bang(), at)

    async def session():
        ears, eyes = rooms.RoomEars(rooms.NETS), Eyes()
        ears.process = rooms.Inline(ears)
        async with play(bank, ears=ears, eyes=eyes) as p:
            clock, told, count = p.host.clock, overhear(p), 0

            async def hear(x):
                nonlocal count
                for i in range(len(x) // 320):
                    count += 1
                    p.policy.offer_audio(SimpleNamespace(pcm=x[i * 320:(i + 1) * 320].clip(-32767, 32767).astype("<i2").tobytes(),
                                                         captured_at=clock(), sequence=count))
                    p.policy.offer_direction(5., i % 100 < 50)
                    await asyncio.sleep(.02)

            await hear(before[:-320])
            eyes.show(clock() - .4, ("p1", 10.))
            eyes.told = [SimpleNamespace(kind="wave", who="p1", noticed=clock() + .01, at=clock() - 1., until=clock())]
            assert "music_start" in {e.kind for e in told}
            p.motion.observation = Observation(10**6, clock(), (Candidate(.4, .3, .15, .2, .95, -20., -9.),))  # and then the camera stands still
            assert command(p.host, "sleep")["accepted"]
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)
            await asyncio.sleep(60.)
            await p.until(lambda: p.host.runtime.snapshot.resources_closed)
            told.clear()
            p.count += 1
            await p.wake()
            woke = clock()
            assert not p.body.watching and "wave" not in p.body.cues and not p.body.people.tracks and not p.body.gestures
            assert p.perform(dict(skill="groove", for_s=10), cancel_on=["music_stop", "silence", "bang", "clap"])["status"] == "accepted"
            for quiet in np.split(rooms.hiss(4, -60), 4):
                await hear(quiet)
                assert ears.beat(clock()) is None and ears.speaking(clock()) is None and not ears.taps
            assert not [e for e in told if e.kind != "speech"] and p.body.run is not None
            assert min(h.at for h in ears.harks()) > woke - rooms.MIC_LATE_S

    virtual(session())


def test_an_old_picture_gives_way_to_a_fresh_one_of_the_face_tracker(bank, virtual):
    async def session():
        eyes = Eyes()
        async with play(bank, eyes=eyes) as p:
            eyes.show(p.host.clock() - .4, ("p1", 0.))
            await asyncio.sleep(.1)
            assert p.body.watching and set(p.body.people.tracks) == {"p1"}
            p.face = -20., -9.
            await asyncio.sleep(3.)  # the eyes are well and get no pictures
            assert not p.body.watching and "wave" not in p.body.cues
            assert [yaw for _, yaw, _ in p.body.people.tracks.values()] == [-20.]

    virtual(session())


def test_somebody_who_stays_arrives_only_once_however_often_the_eyes_fail(bank, virtual):
    async def session():
        eyes = Eyes()
        async with play(bank, eyes=eyes) as p:
            told = overhear(p)

            async def film(seconds, *people):
                for _ in range(round(seconds * 15)):
                    eyes.show(p.host.clock() - .4, *people)
                    await asyncio.sleep(1 / 15)

            await film(1.)
            p.face = 10., -9.
            await film(1., ("p1", 10.))
            for _ in range(2):
                eyes.fault = "EOFError"
                await asyncio.sleep(.8)
                eyes.fault = None
                await film(.8, ("p1", 10.))
            assert [e.kind for e in told if e.kind in ("arrive", "leave")] == ["arrive"]

    virtual(session())


def test_the_live_eyes_lead_the_gaze_when_the_face_tracker_cannot_start(bank, virtual):
    async def session():
        eyes = Eyes()
        async with play(bank, eyes=eyes) as p:
            tracker = FaceTracker()
            tracker.detector.python = "/no/such/python"
            failing = asyncio.create_task(tracker.run_offered(None, p.motion))

            async def film(seconds):
                for _ in range(round(seconds * 15)):
                    eyes.show(p.host.clock() - .4, ("p1", -14.))
                    await asyncio.sleep(1 / 15)

            try:
                await p.until(lambda: tracker.fault)
                await film(4.)
                assert p.motion.pose.yaw == pytest.approx(-14, abs=2.5)
                assert p.ask("Look at me.", purpose="release", focus="speaker")["status"] == "released"
                await film(1.)
                assert p.motion.pose.yaw == pytest.approx(-14, abs=2.5)  # it need not search for somebody it sees
                p.motion.tracking = False  # as a command to look elsewhere leaves it
                await film(1.)
                assert p.body.attending[0][0] == ""
            finally:
                failing.cancel()
                await asyncio.gather(failing, return_exceptions=True)

    virtual(session())


def test_a_sense_that_fails_is_gone_until_the_next_wake(bank, virtual):
    async def session():
        ears, eyes = Hearing(), Eyes()
        async with play(bank, ears=ears, eyes=eyes) as p:
            ears.heard = eyes.events = None
            eyes.show(p.host.clock() - .4)
            await asyncio.sleep(.1)
            assert p.body.ears is None and p.body.eyes is None and p.body.total_failures == 0
            assert command(p.host, "sleep")["accepted"]
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP and p.host.runtime.snapshot.resources_closed)
            del ears.heard, eyes.events
            ears.forget = None  # one that cannot forget does not keep it from waking
            p.count += 1
            await p.wake()
            assert p.body.ears is None and p.body.eyes is eyes and p.doing

    virtual(session())


def test_the_runtime_bank_reads_and_picks_like_the_gyms(bank):
    gym = pytest.importorskip("body_gym.v70.bank").Bank(STARTER)
    assert [c.id for c in gym.all] == [c.id for c in bank.all]
    a, b = (np.random.default_rng(1) for _ in range(2))
    for skill in ("nod", "groove", "giggle", "look"):
        for tempo in (.2, .8, 110):
            one, two = (which.pick(skill, "playful", .7, tempo, rng) for which, rng in ((gym, a), (bank, b)))
            assert one.id == two.id and np.array_equal(one.samples, two.samples)


def test_a_newer_bank_still_opens(bank, tmp_path):
    about = json.loads(STARTER.with_suffix(".json").read_text())
    for clip in about["clips"]:
        clip["added_later"] = 1
    (tmp_path / "new.json").write_text(json.dumps(about))
    (tmp_path / "new.npz").write_bytes(STARTER.read_bytes())
    assert len(Bank(tmp_path / "new.npz").all) == len(bank.all)


def test_every_event_name_a_body_may_report_is_known():
    assert {"word", "beat"}.isdisjoint(EVENTS)
    plan = read_performance(dict(steps=[dict(skill="nod", when="word", word="go"), dict(skill="groove", until="silence")],
                                 cancel_on=["bang"], rules=[dict(when="laugh", skill="giggle", who="Ana")]))
    assert plan.cues == {"word", "silence", "bang", "laugh", "who"}


def test_the_stream_is_opt_in_and_needs_the_learned_body():
    from loopy.runtime.arguments import parser, validate_args
    from loopy.runtime.config import app_arguments, defaults, play_defaults, validate

    assert defaults()["body_motion"] == play_defaults()["body_motion"] == "plans"
    chosen = validate(play_defaults() | dict(body_motion="stream", motion_bank="/tmp/clips.npz"))
    args = parser().parse_args(app_arguments(chosen, *map(Path, ("a", "b", "c"))))
    assert args.body_motion == "stream" and args.motion_bank == Path("/tmp/clips.npz")
    with pytest.raises(ValueError, match="requires --body-controller gemma"):
        validate_args(parser().parse_args(["--body-motion", "stream"]))
    reader = dict(line_reader="/tmp/reader", line_reader_python="/tmp/python")
    args = parser().parse_args(app_arguments(validate(chosen | reader), *map(Path, ("a", "b", "c"))))
    assert args.line_reader == Path("/tmp/reader") and args.line_reader_python == Path("/tmp/python")
    for wrong in (dict(reader, body_motion="plans"), dict(reader, line_reader_python="")):
        with pytest.raises(ValueError, match="--line-reader needs"):
            validate(chosen | wrong)
    policy = BodyPolicy(SimpleNamespace(clock=lambda: 0., outputs=SimpleNamespace(motion_ready=True)),
                        SimpleNamespace(uses_conversation=True, uses_phrases=True), None)
    assert not policy.streaming and policy.performance_cues == () and COMPOSES not in policy.reactions


@pytest.mark.parametrize("told, there, sag", [(lambda t: 0., lambda t: -3., -3.), (lambda t: 0., lambda t: -30., -6.), (lambda t: 20 * t, lambda t: 20 * t - 3., 0.), (lambda t: 0., lambda t: 9 * t, 0.)])
def test_where_the_head_really_stands_is_taken_only_from_a_head_that_stands_still(told, there, sag):
    body = SimpleNamespace(stream=SimpleNamespace(sag=0.))
    for k in range(200):
        now = k * .08
        body.motion = SimpleNamespace(written=[(now - i / 50, (0., told(now - i / 50))) for i in range(32)])
        body.policy = SimpleNamespace(measured_poses=[(now - i / 30, (0., there(now - i / 30))) for i in range(60)][::-1])
        StreamBody._weigh(body, now)
    assert body.stream.sag == pytest.approx(sag, abs=.1)

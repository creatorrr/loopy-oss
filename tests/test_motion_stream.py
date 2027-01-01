"""The continuous motion engine against the production writer, on a small made-up bank."""

import itertools
import math
from dataclasses import astuple, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.bank import Bank as StarterBank
from loopy.motion.body import AWAKE, Pose
from loopy.motion.dance import DANCES, QUICK_S, SWING_EARLY_S, Z
from loopy.motion.expression import CLAMP, FIELDS
from loopy.motion.generated import rehearsal_check, validate_path
from loopy.motion.mirror import Look, _Person
from loopy.motion.motion import Motion
from loopy.motion.motion_stream import (
    ACCEL,
    BESIDE,
    BREAK_S,
    CREEPS,
    DT,
    EAR_LEAST,
    EARS,
    EASE,
    END,
    EVERY,
    GAZE_YAW,
    HORIZON,
    LINGER_S,
    MOODS,
    PAST,
    READS,
    REFLEXES,
    SAD_LINGER_S,
    SHELL,
    SPEED,
    TWITCH,
    UPRIGHT,
    Beat,
    MotionStream,
    Shell,
    _carried,
    _in_strokes,
)
from loopy.motion.reach import WriterCheck

ROLL, PITCH, YAW, BODY, RIGHT, LEFT, X = range(7)
KEYS = ("roll", "pitch", "yaw", "body", "x", "y", "z")
STARTER = Path(__file__).parents[1] / "research/body-gym/body_gym/v70/starter_bank.npz"


@dataclass
class Clip:
    id: str
    seconds: float
    path: object  # clip second -> {field: offset}
    accents: tuple = ()
    beats: int = 0
    tempo: float = 0.
    first_beat: float = 0.
    rate: tuple = (.75, 1.35)
    clear: float = .5
    lead: str = "yaw"
    stays: bool = False
    moods: tuple = ("calm", "curious", "sad", "tender")

    def sample(self, second):
        second = min(max(second, 0.), self.seconds)
        row = np.zeros(9)
        for name, value in self.path(second).items():
            row[FIELDS.index(name)] = value
        return row


def swing(size, seconds, cycles=1):
    return lambda t: size * math.sin(2 * math.pi * cycles * t / seconds) * math.sin(math.pi * t / seconds)


@dataclass
class Bank:
    table: dict = field(default_factory=lambda: {
        "nod": [Clip("nod", 1.6, lambda t: dict(pitch=swing(9, 1.6, 2)(t), right=swing(-30, 1.6)(t)), ((.4, 1.),))],
        "tilt": [Clip("tilt", 1.4, lambda t: dict(roll=13 * math.sin(math.pi * t / 1.4) ** 2, z=.004 * t / 1.4))],
        # Cut out of something longer: it starts and ends off centre and moving.
        "laugh": [Clip("laugh", 1.1, lambda t: dict(pitch=-4 + 3 * math.sin(14 * t), roll=5 * math.sin(7 * t + 1),
                                                   left=40 * math.sin(9 * t + 1)))],
        "groove": [Clip("groove", 4., lambda t: dict(pitch=5 * math.cos(4 * math.pi * t), yaw=6 * math.sin(2 * math.pi * t)),
                        tuple((i / 2, 1.) for i in range(8)), 8, 120., 0., (.8, 1.25))],
        "antenna_dance": [Clip("ears", 2., lambda t: dict(roll=8 * math.sin(math.pi * t), right=20 * math.sin(4 * math.pi * t)),
                               (), 4, 120., 0., (.8, 1.25))],
        # Made for sadness: it sinks, and staying down is the point of it.
        "droop": [Clip("droop", 1.2, lambda t: dict(pitch=12 * min(t, 1.), left=80 * min(t, 1.), right=-80 * max(0., t - .2)), stays=True)],
        "cock": [Clip("cock", .8, lambda t: dict(roll=10 * min(t / .5, 1.), left=40 * min(t / .3, 1.)), stays=True)],
        "startle": [Clip("startle", 1.4, lambda t: dict(right=-70 * min(t / .4, 1.) * min(1., (1.4 - t) / .5), left=70 * min(t / .4, 1.) * min(1., (1.4 - t) / .5),
                                                        z=.006 * min(t / .3, 1.)))],
        "listen": [Clip("a", 1., lambda t: dict(roll=swing(5, 1.)(t))), Clip("b", 1., lambda t: dict(roll=swing(-6, 1.)(t)))],
    })

    def clips(self, skill):
        return self.table.get(skill, [])

    def pick(self, skill, mood, intensity, tempo, rng, avoid=()):
        found = [c for c in self.clips(skill) if c.id not in avoid] or self.clips(skill)
        return found[int(rng.random() * len(found))] if found else None


def reaction(skill, phase="start", **changes):
    return SimpleNamespace(**{**dict(phase=phase, skill=skill, about="", bearing=None, mood="calm", intensity=.6,
                                     tempo=.5, hold_s=0.), **changes})


class Robot:
    """The production writer playing the stream, as the app would run them together."""

    def __init__(self, bank=None, *, start=AWAKE, model="refined", **options):
        self.motion = Motion(start, track=False, reach_model=model)
        self.motion.reach.reset({k: getattr(start, k) for k in KEYS}, 0.)
        self.stream = MotionStream(bank or Bank(), self.motion.reach, written=self.motion.written, **{"budget_s": math.inf, **options})
        self.motion.body_policy = SimpleNamespace(can_follow_face=lambda now: False, effect=None, sample=self.sample)
        self.tick, self.asked, self.rows, self.horizons = 0, [], [], []

    @property
    def now(self):
        return self.tick * DT

    def sample(self, now, hold):
        self.asked.append(self.stream.sample(now))
        return Pose(*self.asked[-1].tolist())

    def run(self, seconds, act=None, tracks=lambda now: {}, beat=lambda now: None, refresh=True):
        for _ in range(round(seconds / DT)):
            if act:
                act(self.now)
            if refresh and self.tick % EVERY == 0:
                self.horizons.append((self.now, self.stream.refresh(self.now, self.motion.pose, tracks(self.now),
                                                                    beat(self.now))))
            pose = self.motion.step(self.now, DT)
            self.rows.append([getattr(pose, f) for f in FIELDS])
            self.tick += 1
        return np.array(self.rows)


def wander(seed, sudden=True):
    """Changes of skill, target, mood and size, and sudden sounds, at awkward moments."""
    rng, jumps = np.random.default_rng(seed), np.random.default_rng(seed)
    due, skills = [.3], ["nod", "tilt", "laugh", "look", "glance", "double_take", "listen", "settle", "still", "droop", "cock", "startle"]

    def act(now, stream):
        if sudden and jumps.random() < .02:
            stream.reflex(now, str(jumps.choice(list(REFLEXES))), bearing=float(jumps.uniform(-60, 60)), size=float(jumps.uniform(.4, 1.2)))
        if now >= due[0]:
            due[0] = now + rng.uniform(.1, 1.1)
            stream.react(now, reaction(
                rng.choice(skills + ["freeze"] * sudden),
                rng.choice(["start", "start", "continue", "revise", "finish"]),
                bearing=float(rng.uniform(-50, 50)) if rng.random() < .5 else None, mood=rng.choice(list(MOODS)),
                intensity=float(rng.random()), tempo=float(rng.random()), hold_s=float(rng.choice([0, 0, .5]))))
    return act


@pytest.mark.parametrize("model", ["worst", "refined"])
def test_the_batched_shell_check_reads_exactly_what_the_writer_reads(model):
    rng = np.random.default_rng(3)
    for _ in range(12):
        path = np.cumsum(np.cumsum(rng.normal(size=(70, 9)), axis=0), axis=0)
        path *= np.array([18, 15, 32, 22, 60, 60, .011, .011, .011]) * rng.uniform(.2, 1) / abs(path).max(axis=0)
        check = WriterCheck(model)
        check.reset(dict(zip(FIELDS, path[0], strict=True)), 0.)
        now = 0.
        for i in range(1, 20):
            now = i * DT + rng.uniform(-.004, .004)  # the live loop is never quite regular
            check.commit(dict(zip(FIELDS, path[i], strict=True)), now)
        rows, lagged = path[20:], path[7:57, BODY]
        got = Shell(check).rehearse(rows, lagged, now + DT)
        copy = rehearsal_check(check)
        for i, row in enumerate(rows):
            copy.now = now + DT * (i + 1)
            pose = {k: float(row[FIELDS.index(k)]) for k in KEYS}
            gaps = copy.gap(pose), copy.goal_gap(pose), copy.goal_gap(dict(pose, body=float(lagged[i])))
            assert got[i] == pytest.approx(min(gaps), abs=1e-9)
            copy.commit(pose, copy.now)


@pytest.mark.parametrize("model,seed", [("refined", 1), ("refined", 2), ("worst", 3)])
def test_every_change_keeps_position_and_velocity_continuous_and_the_writer_never_intervenes(model, seed):
    robot, act = Robot(model=model), wander(seed)
    rows = robot.run(40, lambda now: act(now, robot.stream))
    asked = np.array(robot.asked)
    np.testing.assert_allclose(rows[:, SHELL], asked[:, SHELL], atol=1e-9)
    assert (abs(np.diff(rows, axis=0)) <= SPEED * DT + 1e-6).all()
    assert (abs(np.diff(rows, 2, axis=0)) <= ACCEL * DT**2 + 1e-6).all()
    assert np.ptp(rows[:, YAW]) > 40 and np.ptp(rows[:, ROLL]) > 10  # it did move
    assert robot.stream.stats["settled"] == robot.stream.stats["slipped"] == 0


def test_an_irregular_loop_and_a_late_refresh_do_not_disturb_the_path():
    robot, act, rng = Robot(), wander(4), np.random.default_rng(4)
    now, refreshed, rows = 0., -1., []
    for tick in range(1500):
        dt = .036 if tick % 97 == 0 else DT + rng.uniform(-.004, .004)
        now += dt
        act(now, robot.stream)
        if now - refreshed >= (.7 if 600 < tick < 700 else .078):
            robot.stream.refresh(now, robot.motion.pose)
            refreshed = now
        pose = robot.motion.step(now, dt)
        rows.append([now, *(getattr(pose, f) for f in FIELDS)])
    rows, asked = np.array(rows), np.array(robot.asked)
    np.testing.assert_allclose(rows[:, 1:][:, SHELL], asked[:, SHELL], atol=1e-9)
    speed = np.diff(rows[:, 1:], axis=0) / np.diff(rows[:, 0])[:, None]
    assert abs(np.diff(speed, axis=0))[:, SHELL].max(axis=0).max() < 2.2 * ACCEL[ROLL] * DT
    assert robot.stream.stats["slipped"] == 0


def test_the_recorded_bank_plays_through_the_writer_untouched():
    bank = pytest.importorskip("body_gym.v70.bank")
    if not bank.STARTER.exists():
        pytest.skip("the starter bank is not built")
    from body_gym.v70.contract import MUSICAL, SKILLS, Reaction

    robot, rng, due = Robot(bank.Bank(), budget_s=.006), np.random.default_rng(6), [.2]
    skills = [s for s in SKILLS if s != "hold"]

    def act(now):
        if now >= due[0]:
            due[0] = now + rng.uniform(.4, 1.8)
            robot.stream.react(now, Reaction("start", str(rng.choice(skills)), bearing=float(rng.uniform(-60, 60)),
                                             intensity=float(rng.random()), tempo=float(rng.random())))

    rows = robot.run(45, act, beat=lambda now: Beat(math.floor(now / .52) * .52, .52))
    asked = np.array(robot.asked)
    np.testing.assert_allclose(rows[:, SHELL], asked[:, SHELL], atol=1e-9)
    assert (abs(np.diff(asked, 2, axis=0)) <= ACCEL * DT**2 + 1e-6).all()
    assert MUSICAL <= set(skills) and robot.stream.stats["slipped"] == 0


def test_what_is_measured_in_metres_is_held_to_its_speed_as_strictly_as_what_turns():
    """The writer took a thousandth of a millimetre off, which the engine had let pass."""
    y = np.arange(END)[:, None] * SPEED * DT
    assert MotionStream._hasty(1.001 * y, PAST).all() and not MotionStream._hasty(y, PAST).any()


def test_a_refresh_never_alters_ticks_already_promised():
    robot, act = Robot(admission_s=.06), wander(5, sudden=False)  # a stop, a freeze and a reflex may
    robot.run(12, lambda now: act(now, robot.stream))
    for (_, old), (_, new) in zip(robot.horizons, robot.horizons[1:], strict=False):
        np.testing.assert_allclose(new[:3], old[EVERY:EVERY + 3], atol=1e-12)


def test_every_horizon_passes_the_production_path_check():
    robot, act, checked = Robot(), wander(8), []

    def step(now):
        act(now, robot.stream)
        if robot.tick % EVERY == 1 and robot.tick % 20 == 1:
            # Just after a refresh and one write: what remains of that horizon, from the live history.
            rows = [Pose(*r.tolist()) for r in robot.horizons[-1][1][1:]]
            # The writer smooths quick ears by itself and trails them by a tick or two.
            origin = replace(robot.motion.pose, right=robot.asked[-1][RIGHT], left=robot.asked[-1][LEFT])
            check = rehearsal_check(robot.motion.reach)
            check.now = now
            torso = [r[BODY] for r in robot.rows[-13:]]
            validate_path(rows, origin, check, {}, torso) if len(torso) == 13 else None
            checked.append(now)

    robot.run(16, step)
    assert len(checked) > 30


def test_repeating_an_intent_continues_the_clip():
    robot, seconds = Robot(), []

    def act(now):
        if robot.tick % 15 == 0 and now < 1.4:
            robot.stream.react(now, reaction("nod", intensity=.4 + .4 * now, mood="playful"))
        seconds.append(robot.stream.status(robot.now)["second"])

    robot.run(1.5, act)
    assert (np.diff(seconds) >= 0).all() and seconds[-1] > 1
    robot.run(1.)
    robot.stream.react(robot.now, reaction("nod", "continue"))
    robot.run(.3)
    assert robot.stream.status(robot.now)["stage"] == "rest"  # a finished nod is not repeated by "continue"
    robot.stream.react(robot.now, reaction("nod"))
    robot.run(.3)
    assert robot.stream.status(robot.now)["stage"] == "play"


def late_track(truth, noise=0., latency=.36, seed=0):
    rng = np.random.default_rng(seed)
    seen = {}

    def tracks(now):
        frame = math.floor((now - latency) * 15) / 15
        if frame >= 0 and frame not in seen:
            seen[frame] = (frame, truth(frame) + rng.normal(0, noise), -8 + rng.normal(0, noise))
        return {"p": seen[max(seen)]} if seen else {}
    return tracks


def test_the_gaze_keeps_up_with_a_moving_person_seen_late():
    def truth(t):
        return -30 + 20 * max(0., t - 1)

    robot = Robot()
    robot.stream.react(0., reaction("follow", about="p"))
    rows = robot.run(3.8, tracks=late_track(truth, noise=.4))
    t = np.arange(len(rows)) * DT
    error = rows[:, YAW] - [truth(x) for x in t]
    steady = t > 2.6
    assert abs(error[steady].mean()) < .5 and abs(error[steady]).max() < 1.5


def test_the_gaze_rests_on_someone_who_only_shifts():
    robot = Robot()
    robot.stream.react(0., reaction("look", about="p"))
    robot.run(6, tracks=late_track(lambda t: 12 + 1.2 * math.sin(t), noise=.5))
    late = np.array(robot.rows)[100:]
    assert abs(np.diff(late[:, [YAW, BODY]], axis=0) / DT).max() < 3


def moves_of_gaze(rows, least=3.):
    """How often the gaze sets off."""
    goes = np.max(abs(np.diff(rows[:, [YAW, PITCH, BODY]], axis=0)), axis=1) / DT > least
    return int((np.diff(np.r_[0, np.convolve(goes, np.ones(15), "same") > 0]) == 1).sum())


def test_the_gaze_rests_on_somebody_who_leans_to_and_fro_and_goes_after_them_once_in_one_move():
    """One who sits a metre away gets five degrees to a side when they reach for a cup."""
    robot = Robot()
    robot.stream.react(0., reaction("look", about="p"))

    def there(t):
        return 5 + 4.5 * math.sin(.9 * t) if t < 20 else 24.
    rows = robot.run(26, tracks=late_track(there, noise=.4))
    assert moves_of_gaze(rows[round(4 / DT):round(20 / DT)]) <= 1
    assert moves_of_gaze(rows[round(20 / DT):]) == 1 and rows[round(21.6 / DT), YAW] == pytest.approx(24, abs=3)


@pytest.mark.parametrize("rests, copied", [(False, False), (True, False), (True, True)])
def test_the_gaze_goes_along_with_a_face_that_dips_in_a_nod_unless_company_is_at_rest(rests, copied):
    """By six degrees when somebody half a metre away nods clearly, and that is a part of every nod given back. A request to copy them may
    come so late that company had begun to rest."""
    robot = Robot()
    mirror = robot.stream.mirror
    mirror.who, mirror.people["p1"] = "p1", _Person()
    mirror.rest.meant_at, mirror.rest.at = 0., 100. if rests else 0.
    robot.stream.react(0., reaction("copy_head" if copied else "look", about="p1"), asked="" if copied else None)
    seen = late_track(lambda t: 5., noise=0.)

    def tracks(now):
        track = seen(now).get("p")
        return {"p1": (*track[:2], track[2] + 3. * math.sin(2 * math.pi * .9 * track[0]) * (track[0] > 4))} if track else {}
    dips = np.ptp(robot.run(9, tracks=tracks)[round(5 / DT):, PITCH])
    assert dips < 1.5 if rests and not copied else dips > 4, dips


def test_one_mistaken_picture_or_a_camera_that_stands_still_moves_no_gaze():
    robot = Robot()
    robot.stream.react(0., reaction("look", about="p"))
    seen = late_track(lambda t: 8., noise=.3)

    def tracks(now):
        at, yaw, pitch = seen(now).get("p", (0., 8., -8.))
        at = min(at, 6.) if now < 8. else at  # nothing new for two seconds
        return {"p": (at, yaw + 25. * (round(at * 15) % 45 == 0), pitch)}
    rows = robot.run(16, tracks=tracks)
    assert np.ptp(rows[round(3 / DT):, YAW]) < 2.5


def test_the_torso_makes_room_for_company_at_rest_once_and_then_stands():
    """Beside somebody tall who tilted their head to either side it swung round every second."""
    robot = Robot()
    robot.stream.mirror.who = "p1"
    robot.stream.react(0., reaction("look", about="p1"))

    def rows_of(times, tender=False, plain=robot.stream.mirror.rows):
        out = plain(times, tender)
        robot.stream.mirror.rest.meant_at, robot.stream.mirror.rest.at = 0., 100.
        out[:, ROLL], out[:, PITCH] = 16 * np.sin(2.6 * times), 9 * np.sin(1.7 * times)
        return out
    robot.stream.mirror.rows = rows_of
    rows = robot.run(30, tracks=lambda now: {"p1": (now, 0., -13.)})
    torso = rows[round(3 / DT):, BODY]
    turns = np.flatnonzero(np.diff(np.sign(np.diff(torso))[abs(np.diff(torso)) > .02]) != 0)
    assert len(turns) <= 9 and np.ptp(rows[:, ROLL]) > 12, len(turns)


def test_head_and_torso_share_a_large_turn_and_the_torso_comes_home():
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=60.))
    rows = robot.run(3)
    assert rows[-1, YAW] == pytest.approx(GAZE_YAW, abs=.5)  # as far as leaves room to move once there
    assert 15 < rows[-1, BODY] < 43
    early = rows[:20]
    assert early[-1, YAW] - early[0, YAW] > 2 * (early[-1, BODY] - early[0, BODY])  # the head leads
    robot.stream.react(robot.now, reaction("look", bearing=0.))
    assert robot.run(5)[-1, BODY] == pytest.approx(0, abs=.5)


@pytest.mark.parametrize("bearing", [49., 90.])
def test_loopy_can_still_express_itself_while_looking_as_far_as_it_can(bearing):
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=bearing))
    robot.run(3)
    robot.stream.react(robot.now, reaction("nod", intensity=1.))
    assert np.ptp(robot.run(1.6)[-80:, PITCH]) > 8


def test_a_gesture_is_never_played_too_small_to_see():
    robot = Robot()
    robot.stream.react(0., reaction("tilt", intensity=0.))
    assert np.ptp(robot.run(1.6)[:, ROLL]) > .9 * READS[ROLL]


@pytest.mark.parametrize("side,sign", [("left", -1), ("right", 1)])
def test_a_tilt_somebody_asked_for_goes_to_the_side_they_named(side, sign):
    for seed in range(4):
        robot = Robot(seed=seed)
        robot.stream.react(0., reaction("tilt"), asked=side)
        rows = robot.run(1.6)
        assert sign * rows[abs(rows[:, ROLL]).argmax(), ROLL] > 6


def test_a_requested_look_begins_afresh_while_another_is_under_way():
    robot = Robot(Bank({"look": [Clip("look", 1.2, lambda t: {})]}))
    robot.stream.react(0., reaction("look", bearing=0.))
    robot.run(1.)
    robot.stream.react(robot.now, reaction("look", bearing=30.), asked="left")
    robot.run(.6)
    assert robot.stream.status(robot.now)["stage"] == "play"  # the old clip would be over by now


@pytest.mark.parametrize("call", ["stop", "hold"])
@pytest.mark.parametrize("silent", [.9, 1.2, 3.])
def test_a_stop_may_come_long_after_the_last_refresh(call, silent):
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=40.))
    robot.run(.4)
    robot.run(silent, refresh=False)
    getattr(robot.stream, call)(robot.now)
    rows = robot.run(1.)
    assert np.ptp(rows[-40:, YAW]) < .5 and not robot.stream.stats["settled"]


def test_the_torso_comes_round_for_a_clip_the_neck_offset_would_shrink():
    bank = Bank({"wiggle": [Clip("wiggle", 2., lambda t: dict(roll=swing(14, 2., 2)(t)))]})

    def wiggle(torso_may_turn):
        robot = Robot(bank, start=replace(AWAKE, yaw=20., pitch=-4.))
        if not torso_may_turn:
            robot.stream.hold(0., ("body",))
        robot.run(.4)
        robot.stream.react(robot.now, reaction("wiggle", intensity=1.))
        rows = robot.run(3)
        return np.ptp(rows[:, ROLL]), rows[:, BODY].max()

    free, turned = wiggle(True)
    fixed, _ = wiggle(False)
    assert turned > 8 and free > 1.4 * fixed > 8


def test_a_clip_with_no_room_shrinks_instead_of_being_refused():
    bank = Bank({"bow": [Clip("bow", 2., lambda t: dict(pitch=28 * math.sin(math.pi * t / 2) ** 2))]})
    robot = Robot(bank)
    robot.run(.2)
    robot.stream.react(robot.now, reaction("bow", intensity=1.))
    rows = robot.run(2.5)
    assert 8 < rows[:, PITCH].max() < 17
    assert robot.stream.stats["shrunk"] and not robot.stream.stats["settled"]


@pytest.mark.parametrize("call", ["stop", "hold"])
def test_stop_and_hold_take_the_next_tick_and_nothing_older_plays_after(call):
    robot, stream = Robot(), None
    stream = robot.stream
    stream.react(0., reaction("look", bearing=45.))
    robot.run(.4)
    epoch, moving = stream.epoch, (robot.rows[-1][YAW] - robot.rows[-2][YAW]) / DT
    assert moving > 30
    stream.react(robot.now, reaction("laugh"))  # admitted, not yet planned
    getattr(stream, call)(robot.now)
    before = len(robot.rows)
    rows = robot.run(1.5)[before - 2:]
    speed = np.diff(rows[:, YAW]) / DT
    assert speed[1] < speed[0] + 1e-6 and (np.diff(speed) < 1e-6).all()  # slows from the very next tick
    assert (abs(np.diff(rows[:, SHELL], 2, axis=0)) <= ACCEL[SHELL] * DT**2 + 1e-6).all()
    assert abs(np.diff(rows[20:, SHELL], axis=0)).max() < 1e-9
    assert not stream.react(robot.now, reaction("nod"), epoch=epoch)  # decided before the stop
    assert np.ptp(robot.run(1.)[-40:, SHELL], axis=0).max() < 1e-9


@pytest.mark.parametrize("call", ["stop", "hold"])
@pytest.mark.parametrize("ticks", [3, 4, 14])
@pytest.mark.parametrize("blocked", ["before", "after"])
def test_a_stop_does_not_move_a_head_that_has_been_given_nothing_for_a_while(call, ticks, blocked):
    """The plan went on by the clock while the loop stood still, and a stop then chased what had never been sent."""
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=40.))
    robot.run(ticks * DT)
    if blocked == "after":
        getattr(robot.stream, call)(robot.now)
    robot.tick += 9
    if blocked == "before":
        getattr(robot.stream, call)(robot.now)
    last = robot.rows[-1]
    assert abs(robot.run(1.)[ticks:] - last)[:, SHELL].max() < 1e-9


def test_a_plan_waits_for_a_loop_that_stood_still():
    smooth, robot = Robot(), Robot()
    for r in (smooth, robot):
        r.stream.react(0., reaction("look", bearing=40.))
    robot.run(.24)
    robot.tick += 8  # 0.18 s, on a tick on which nobody refreshes
    rows, plain = robot.run(1.), smooth.run(1.24)
    assert (abs(np.diff(rows, 2, axis=0))[:, SHELL] <= ACCEL[SHELL] * DT**2 + 1e-6).all()
    np.testing.assert_allclose(rows[:14, YAW], plain[:14, YAW], atol=1e-6)


@pytest.mark.parametrize("call", ["stop", "hold"])
def test_a_stop_brakes_from_where_somebody_else_has_brought_the_head(call):
    robot = Robot()
    robot.run(1.)
    robot.motion.body_policy.sample = lambda now, hold: replace(hold, yaw=hold.yaw + min(1.4, .2 * (robot.tick - 49)))
    robot.run(.16, refresh=False)
    robot.motion.body_policy.sample = robot.sample
    getattr(robot.stream, call)(robot.now)
    step = np.diff(robot.run(.6)[56:, YAW])
    assert step[0] == pytest.approx(1.4) and (np.diff(step) <= 1e-9).all() and (step >= -1e-9).all()
    assert abs(np.diff(step)).max() <= ACCEL[YAW] * DT**2 + 1e-9 and step[-1] == 0


def test_a_stop_is_no_harder_because_the_loop_stood_still_a_moment_before():
    """The torso had that time to arrive. Read as still a quarter of a second behind, the head seemed too close to stop gently."""
    robot = Robot(start=Pose(pitch=4.))
    robot.run(.4)
    robot.motion.body_policy.sample = lambda now, hold: replace(hold, yaw=hold.yaw - 1.2, body=hold.body - .8)
    robot.run(.2, refresh=False)
    robot.tick += 9
    robot.run(.08, refresh=False)
    robot.motion.body_policy.sample = robot.sample
    robot.stream.stop(robot.now)
    step = np.diff(robot.run(.4)[32:], axis=0)
    assert (abs(np.diff(step, axis=0)) <= ACCEL * DT**2 + 1e-6).all() and abs(step[0, YAW]) > 1 and not step[-1].any()


def test_when_no_more_refreshes_come_only_what_was_checked_is_sent():
    """The way to rest after the horizon was laid out unchecked, and these came within 2 to 2.9 mm of the shell."""
    bank = StarterBank(STARTER)
    for skill, bearing, seed, tempo, at in (("bounce", 30., 3, .95, .3), ("bounce", 44., 4, .5, .6), ("startle", -44., 4, .5, .02), ("lean_in", 30., 5, .5, .02)):
        robot = Robot(bank, seed=seed)
        robot.stream.react(0., reaction(skill, bearing=bearing, intensity=1., tempo=tempo))
        robot.run(at)
        shell, begin = Shell(rehearsal_check(robot.motion.reach)), len(robot.rows)
        rows = robot.run(1.5, refresh=False)
        torso = np.r_[np.full(PAST, rows[0, BODY]), rows[:, BODY]]
        assert shell.rehearse(rows[begin:], torso[begin:-PAST], begin * DT).min() > 3 - 1e-3
        assert np.ptp(rows[-40:], axis=0).max() < 1e-9


def test_a_gesture_without_room_waits_instead_of_playing_unseen():
    """Seven milliseconds a try and six to try again: the clip used to run out while the body stood still."""
    ticks = itertools.count()
    robot = Robot(StarterBank(STARTER), seed=3, start=Pose(pitch=-10, yaw=-28), budget_s=.006, clock=lambda: .007 * next(ticks))
    stream = robot.stream
    stream.react(0., reaction("tilt", bearing=43., intensity=1., tempo=1.), asked="")
    waited, played = 0, 0.
    for _ in range(125):
        rows, now = robot.run(DT), stream.status(robot.now)
        waited += stream.queued is not None
        played = max(played, now["second"] if now["stage"] == "play" else 0.)
        assert played < .45 or np.ptp(rows[:, ROLL]) > 2
    assert waited and played > .8 and np.ptp(rows[:, ROLL]) > 5 and stream.seen("tilt")


@pytest.mark.parametrize("aside, up", [(-44.4, -19.), (-44.4, -26.), (-63., -26.)])
def test_she_comes_back_from_far_aside_to_somebody_who_sits_high_however_little_time_there_is(aside, up):
    """The way there leads close to the shell. The first tries fail and use up the time. A next refresh that began with the same ones
    would leave her frozen where she is."""
    ticks = itertools.count()
    robot = Robot(StarterBank(STARTER), seed=1, start=Pose(pitch=-2.6, yaw=aside, body=-41.1, right=-31., left=3., x=.0029, z=.0043), budget_s=.006, clock=lambda: .0035 * next(ticks))
    robot.stream.react(0., reaction("look", about="p1", intensity=.4))
    rows = robot.run(3., tracks=lambda now: {"p1": (now, -4., up)})
    assert abs(rows[-1, YAW] + 4) < 4 and rows[-1, PITCH] < up + 8, rows[::25, [YAW, PITCH]].round(1)


def test_a_stop_forgets_the_target_but_a_new_reaction_moves_again():
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=40.))
    robot.run(.3)
    robot.stream.stop(robot.now)
    robot.run(.6)
    rested = robot.rows[-1][YAW]
    robot.stream.react(robot.now, reaction("nod"))
    rows = robot.run(1.5)[-75:]
    assert np.ptp(rows[:, PITCH]) > 5 and abs(rows[:, YAW] - rested).max() < 2


def test_a_held_head_leaves_the_ears_free_and_release_goes_back_to_the_target():
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=30.))
    robot.run(.5)
    robot.stream.hold(robot.now)
    robot.run(.4)
    robot.stream.react(robot.now, reaction("laugh"))
    held = robot.run(1.)[-50:]
    assert np.ptp(held[:, SHELL], axis=0).max() < 1e-9 and np.ptp(held[:, EARS], axis=0).max() > 20
    robot.stream.release()
    rows = robot.run(2.)
    assert rows[-1, YAW] == pytest.approx(30, abs=.5)
    assert (abs(np.diff(np.array(robot.asked), 2, axis=0)) <= ACCEL * DT**2 + 1e-6).all()


@pytest.mark.parametrize("seed,axes,looks,first,after,then", [
    (572, ("roll", "x", "y", "z"), 9.46, ("droop", 35.2, .98), .22, ("bounce", -22.09, .1)),
    (854, ("roll",), 29.92, ("tilt", -34.24, .73), .62, ("think", -26.7, .7))])
def test_what_plays_on_beside_a_held_axis_keeps_clear_of_the_shell(seed, axes, looks, first, after, then):
    """With no time to plan again, the old way went on without the axis that had made room for it, to within 1.6 and 1.9 mm."""
    robot = Robot(StarterBank(STARTER), seed=seed, budget_s=0.)
    robot.stream.react(0., reaction("look", bearing=looks))
    robot.run(1.)
    for (skill, bearing, tempo), seconds in ((first, after), (then, 0.)):
        robot.stream.react(robot.now, reaction(skill, bearing=bearing, intensity=1., tempo=tempo))
        if seconds:
            robot.run(seconds)
            robot.stream.hold(robot.now, axes)
    shell, begin, now = Shell(rehearsal_check(robot.motion.reach)), len(robot.rows), robot.now
    rows = robot.run(1.2)
    assert shell.rehearse(rows[begin:], rows[begin - PAST:-PAST, BODY], now).min() > 3 - 1e-3


def test_a_timed_hold_on_every_axis_ends_by_itself():
    robot = Robot()
    robot.stream.react(0., reaction("nod"))
    robot.run(.3)
    robot.stream.hold(robot.now, FIELDS, seconds=1.)
    held = robot.run(.9)[-25:]
    assert np.ptp(held, axis=0).max() < 1e-9
    robot.run(.5)
    assert robot.stream.status(robot.now)["held"] == []


@pytest.mark.parametrize("period", [.42, .5, .58, .9])
def test_clip_beats_land_on_heard_beats_within_the_clips_tempo_range(period):
    beats = .17 + period * np.arange(60)
    robot, played = Robot(servo_lag_s=.2), []
    lag = .2 - SWING_EARLY_S  # a swing lands sooner than the move the lag was measured on

    def act(now):
        if robot.tick == 10:
            robot.stream.react(now, reaction("groove"))
        playing = robot.stream.status(now)
        if playing["stage"] == "play":
            played.append((now, playing["second"], playing["rate"]))

    robot.run(9., act, beat=lambda now: Beat(float(beats[beats > now - .5][0]), period))
    t, second, rate = np.array(played).T
    assert rate.min() > .8 * .95 and rate.max() < 1.25 * 1.05 and abs(np.diff(rate)).max() < .06
    step = np.diff(second)
    second = second[0] + np.r_[0., np.cumsum(np.where(step < -1, step + 4, step))]  # the clip goes round every 4 s
    marks = [np.interp(m, second, t) for m in np.arange(3., second[-1], .5)]  # it eases in over the first few
    # The pose leads the sound by the servo's lag. A slow song gets two of the clip's beats for each.
    grid = np.r_[beats, beats + period / 2] if period > .8 else beats
    assert len(marks) > 8 and max(abs(grid - (m + lag)).min() for m in marks) < .01


def steady(period, start=.1, until=math.inf):
    """A song's next beat, as a tracker would keep reporting it."""
    return lambda now: Beat(start + period * math.ceil((now - start) / period), period) if now < until else None


def dips(pitch, first):
    """(tick, depth) of every dip of the chin."""
    low = np.array([i for i in range(8, len(pitch) - 8) if pitch[i] == pitch[i - 8:i + 9].max() > pitch[i - 8]])
    low = low[np.r_[True, np.diff(low) > 8]]  # a flat bottom counts once
    return low + first, np.array([pitch[i] - pitch[max(0, i - 25):i].min() for i in low])


@pytest.mark.parametrize("bpm", [80, 100, 120, 165])
def test_a_groove_begins_with_a_dip_on_every_beat_and_on_every_second_one_of_a_song_too_fast_for_that(bpm):
    robot, period = Robot(), 60 / bpm
    robot.stream.react(0., reaction("groove"))
    height = robot.run(3. + 5 * DANCES["groove"].quickest, beat=steady(period))[100:, Z] * 1000
    at, depth = dips(-height, 100)
    off = (at * DT + .2 - SWING_EARLY_S - .1) / period
    assert abs(off - np.round(off)).max() * period < .035
    step = 1 if period > QUICK_S["dip"] else 2  # in the first phrase
    assert np.median(np.diff(at)) * DT == pytest.approx(step * period, abs=.021)
    assert np.median(depth) > 5  # millimetres


def test_a_groove_goes_from_side_to_side_and_the_ears_take_turns():
    robot = Robot()
    robot.stream.react(0., reaction("groove"))
    rows = robot.run(12., beat=steady(.5))[200:]
    assert np.ptp(rows[:, ROLL]) > 18 and np.ptp(rows[:, BODY]) > 15 and np.ptp(rows[:, YAW]) > 25
    step = rows[30:170]  # in the second phrase every beat of the song has an ear of its own
    assert np.corrcoef(step[:, LEFT], -step[:, RIGHT])[0, 1] < -.6


def test_a_tempo_at_the_limit_of_half_time_does_not_keep_changing_its_mind():
    robot, rng, steps = Robot(), np.random.default_rng(2), []
    robot.stream.react(0., reaction("groove"))
    at = steady(.55)
    robot.run(6., lambda now: steps.append(robot.stream.dancer.pulse and robot.stream.dancer.pulse.period),
              beat=lambda now: Beat(at(now).at, rng.uniform(.53, .57)))
    steps = np.array([s for s in steps if s])
    assert np.ptp(np.round(steps / .55)) == 0


def test_an_antenna_dance_leaves_the_head_alone():
    robot = Robot()
    robot.stream.react(0., reaction("antenna_dance"))
    rows = robot.run(6., beat=steady(.5))[100:]
    assert np.ptp(rows[:, [YAW, BODY]], axis=0).max() < 1e-6 and np.ptp(rows[:, [ROLL, PITCH]], axis=0).max() < 2.5
    assert np.ptp(rows[:, RIGHT]) > 25 and np.ptp(rows[:, LEFT]) > 25


def test_a_dance_asked_for_goes_on_by_itself_after_a_break_in_the_music():
    robot, song = Robot(), steady(.5, until=5.)
    robot.stream.react(0., reaction("groove"), asked="")
    robot.run(5., beat=song)
    held = robot.run(BREAK_S, beat=song)[-round(BREAK_S / DT):]
    assert np.ptp(held[50:75, SHELL], axis=0).max() < .1  # a pose, as long as it may be only a break
    assert np.ptp(robot.run(4., beat=song)[-100:][:, PITCH]) > 8


def test_the_head_keeps_still_under_its_own_voice_and_the_ears_dance_on():
    robot, song = Robot(), steady(.5)
    robot.stream.react(0., reaction("groove"))
    robot.run(4., beat=song)
    robot.stream.voiced = True
    robot.run(1.5, beat=song)
    rows = robot.run(2., beat=song)[-100:]
    assert np.ptp(rows[:, SHELL[:4]], axis=0).max() < 3 and np.ptp(rows[:, LEFT]) > 40
    robot.stream.voiced = False
    robot.run(1.5, beat=song)
    assert np.ptp(robot.run(2., beat=song)[-100:][:, PITCH]) > 10


@pytest.mark.parametrize("gap, meanwhile", [(1.5, ""), (12., ""), (3., "look")])
def test_a_dance_stops_with_its_beat_and_picks_up_when_that_returns_unless_something_else_has_begun(gap, meanwhile):
    robot, song = Robot(), steady(.5)
    robot.stream.react(0., reaction("groove"))
    beat = lambda now: None if 5. <= now < 5. + gap else song(now)  # noqa: E731
    robot.run(5., beat=beat)
    silent = robot.run(gap, beat=beat)[-round(gap / DT):]
    assert np.ptp(silent[20:150, SHELL], axis=0).max() < 2 and np.ptp(silent[58:75, SHELL], axis=0).max() < .1  # it stops where it is and lets go only much later
    assert robot.stream.status(robot.now)["stage"] == "rest"
    assert (abs(np.diff(silent, 2, axis=0))[:, SHELL] <= ACCEL[SHELL] * DT**2 + 1e-9).all()
    if meanwhile:
        robot.stream.react(robot.now, reaction(meanwhile))
    after = robot.run(2., beat=beat)[-50:]
    assert (np.ptp(after[:, PITCH]) > 5) == (not meanwhile)


def test_freeze_stops_where_the_body_is_although_the_song_goes_on_and_lets_one_ear_settle():
    robot = Robot()
    robot.stream.react(0., reaction("groove", bearing=20.))
    before = robot.run(5., beat=steady(.5))[-1]
    robot.stream.react(robot.now, reaction("freeze", bearing=-40., hold_s=1.5))
    rows = robot.run(3., beat=steady(.5))[-150:]
    assert np.ptp(rows[30:, SHELL], axis=0).max() < 2.5 and np.ptp(rows[45:, SHELL], axis=0).max() < .15
    assert (abs(rows[-1] - before)[:4] < 6).all()  # not toward what caused it
    late = np.ptp(rows[20:, EARS], axis=0)
    assert late.min() < 1 < 8 < late.max()
    assert np.ptp(rows[-50:], axis=0).max() < 1e-6


@pytest.mark.parametrize("ticks", [6, 14, 30, 45])
def test_a_reflex_begins_only_while_somebody_plans(ticks):
    """It lasts a second and was checked to the end of the plan, which may be a few ticks away. The rest went to within 1.3 mm."""
    robot = Robot(start=Pose(6.4, -4.8, -24.9, -22.4))
    robot.run(.4)
    robot.run(ticks * DT, refresh=False)
    rested = len(robot.rows)
    assert robot.stream.reflex(robot.now, "start", bearing=-48.) == (ticks < 12)
    rows = robot.run(1.5, refresh=False)[rested - 1:]
    assert (np.ptp(rows[:, EARS], axis=0).min() > 1) == (ticks < 12)
    assert (abs(np.diff(rows, 2, axis=0))[:, SHELL] <= ACCEL[SHELL] * DT**2 + 1e-6).all()


@pytest.mark.parametrize("skill", ["headbang", "nod", "tilt", "look"])
def test_a_reflex_near_the_shell_leaves_nothing_for_the_writer_to_cut(skill):
    """A reflex asks for some room to spare. A head with less was taken for one too close already, and let through to under 3 mm."""
    robot, asked = Robot(StarterBank(STARTER), start=Pose(-2.469, -5.388, 43.68, 14.065, -6.3, 29., .0013072, 0., .002113)), []
    robot.motion.body_policy.sample = lambda now, hold: asked.append(robot.sample(now, hold)) or asked[-1]
    robot.stream.stop(0.)
    robot.run(.4)
    robot.stream.release()
    robot.stream.reflex(robot.now, "catch", size=.24)
    robot.stream.react(robot.now, reaction(skill, intensity=.8))
    rows = robot.run(1.2)
    want = np.array([astuple(pose) for pose in asked])
    assert abs(want - rows[-len(want):])[:, SHELL].max() < 1e-6
    assert (abs(np.diff(rows, 2, axis=0))[:, SHELL] <= ACCEL[SHELL] * DT**2 + 1e-6).all()


@pytest.mark.parametrize("kind", ["start", "catch", "wince"])
def test_a_reflex_while_her_chin_hangs_leaves_nothing_for_the_writer_to_cut(kind):
    """A bang may come in the middle of a droop. The reflex has to know how far down her chin may go, and not the shell alone."""
    robot, asked = Robot(StarterBank(STARTER), start=Pose(8.5, 16.2, -13., 0., -40., 40., -.009, 0., .0057)), []
    robot.motion.body_policy.sample = lambda now, hold: asked.append(robot.sample(now, hold)) or asked[-1]
    robot.stream.stop(0.)
    robot.run(.4)
    robot.stream.release()
    robot.stream.react(robot.now, reaction("droop", intensity=.8))
    assert robot.stream.reflex(robot.now, kind)
    rows = robot.run(1.2)
    want = np.array([astuple(pose) for pose in asked])
    assert abs(want - rows[-len(want):])[:, SHELL].max() < 1e-6
    assert (abs(np.diff(rows, 2, axis=0))[:, SHELL] <= ACCEL[SHELL] * DT**2 + 1e-6).all()


def test_a_head_that_is_too_close_does_not_turn_on_ahead_of_its_late_torso():
    """The neck stays as it is, so at rest that is no closer. But the torso follows a quarter of a second late."""
    pose = Pose(pitch=-10., yaw=-40., right=-10., left=10.)
    robot, k = Robot(start=pose), 14
    robot.run(2 * DT)
    stream, y = robot.stream, np.tile(astuple(pose), (len(robot.stream.plan.y), 1))
    assert 2. < stream.shell.still(y[k:k + 1], y[k:k + 1, BODY])[0] < 2.5
    assert not stream._faults(y, k).any()  # to stand still is always allowed
    pace = np.minimum(.1 * np.arange(1, len(y) - k), .7)  # 35 degrees a second
    turned = np.cumsum(np.minimum(pace, pace[::-1]))
    for way, closer in (-1, True), (1, False):
        path = y.copy()
        path[k + 1:, [YAW, BODY]] += way * turned[:, None]
        assert stream._faults(path, k).any() == closer


@pytest.mark.parametrize("pose", [
    (-6., -27.3, -40.3, .0094, -.0011, .0035), (8.1, -23.4, 29.9, .0079, .0007, .0009), (6.7, -25., 29.4, -.0021, .0032, .0061)])
def test_a_head_that_is_too_close_gets_away_and_never_closer_on_the_way(pose):
    """With its chin up and its neck turned the only ways it knew led further up or a little back, and it stood there for good."""
    roll, pitch, yaw, x, y, z = pose
    robot = Robot(StarterBank(STARTER), start=Pose(roll, pitch, yaw, 0., -10., 10., x, y, z))
    gap = lambda rows: robot.stream.shell.still(rows, rows[:, BODY])  # noqa: E731
    robot.stream.react(0., reaction("look", bearing=0.))
    first = gap(np.array([[roll, pitch, yaw, 0., 0., 0., x, y, z]]))[0]
    gaps = gap(robot.run(6.))
    away = int((gaps >= 2.95).argmax())
    assert first < 2.5 and gaps[-1] > 2.95 and gaps[:away].min(initial=9.) > first - .06


def test_a_held_tilt_does_not_keep_the_head_from_turning_at_all():
    """Nothing fits as asked with the head held so far to the side. It turned nowhere and stood; now it goes as far as it can."""
    robot = Robot(start=Pose(roll=-14., z=.0008))
    robot.stream.hold(0., ("roll",))
    robot.stream.react(0., reaction("look", bearing=0.))
    robot.run(1.2)
    robot.stream.react(robot.now, reaction("look", bearing=-50.))
    rows = robot.run(3.)
    assert rows[-1, YAW] < -20 and np.ptp(rows[:, ROLL]) < 1e-6


@pytest.mark.parametrize("pitch,end", [(-12., "freeze"), (-20., "freeze"), (-12., "finish")])
def test_a_head_that_came_forward_to_look_up_is_stopped_there_too(pitch, end):
    robot, seen = Robot(), lambda now: {"p": (now, 5., pitch)}
    robot.stream.react(0., reaction("look", about="p"))
    before = robot.run(3., tracks=seen)[-1, X]
    robot.stream.react(robot.now, reaction("freeze") if end == "freeze" else reaction("look", "finish"))
    after = robot.run(3., tracks=seen)[-150:, X]
    assert before > .005 and abs(after - before).max() < .0005  # and does not come forward as far again


def test_a_dance_begins_as_soon_for_somebody_tall_and_the_head_goes_back_smoothly():
    """The way back was asked for in one tick, so that every try failed for more than half a second."""
    def begin(pitch):
        robot, seen = Robot(), lambda now: {"p": (now, 5., pitch)}
        robot.stream.react(0., reaction("look", about="p"))
        forward = robot.run(3., beat=steady(.5), tracks=seen)[-1, X]
        robot.stream.react(robot.now, reaction("groove", about="p"))
        late = 0
        while robot.stream.status(robot.now)["skill"] != "groove":
            robot.run(DT, beat=steady(.5), tracks=seen)
            late += 1
        rows = robot.run(1., beat=steady(.5), tracks=seen)
        assert robot.stream.stats["kept"] == robot.stream.stats["settled"] == 0
        assert (abs(np.diff(rows, 2, axis=0))[:, SHELL] <= ACCEL[SHELL] * DT**2 + 1e-6).all()
        return late, forward, rows[-1, X]

    (level, _, _), (tall, forward, back) = begin(-5.), begin(-12.)
    assert tall == level and forward > .005 and back < .002


@pytest.mark.parametrize("skill,mood,seconds", [("cock", "curious", LINGER_S), ("droop", "sad", SAD_LINGER_S)])
def test_a_gesture_stays_in_the_pose_it_reached_and_lets_go_much_later(skill, mood, seconds):
    robot = Robot()
    robot.stream.react(0., reaction(skill, mood=mood, intensity=1.))
    rows = robot.run(2. + seconds + 3.)
    assert np.ptp(rows[75:round((1 + seconds) * 50), :4], axis=0).max() < 2.5  # idle life goes on
    axis = PITCH if skill == "droop" else ROLL
    assert abs(rows[100, axis]) > 9 and abs(rows[-1, axis]) < .6 * abs(rows[100, axis])


def test_staying_sad_does_not_lift_the_head_in_between():
    robot = Robot()
    robot.stream.react(0., reaction("droop", mood="sad", intensity=.6))
    down = robot.run(2.)[-1, PITCH]
    robot.stream.react(robot.now, reaction("droop", mood="tender", intensity=.6))
    assert robot.run(1.5)[-75:, PITCH].min() > down - 2.5


def test_a_pose_lent_to_another_mood_takes_some_of_it_on():
    def ears(mood):
        robot = Robot()
        robot.stream.react(0., reaction("cock", mood=mood))
        return robot.run(1.5)[-1, EARS]
    assert ears("sulky")[1] - ears("curious")[1] > 25


def test_at_rest_the_body_slowly_shows_the_mood_it_is_given_and_a_stop_forbids_it():
    robot = Robot()
    robot.stream.carriage = "sad", .8
    rows = robot.run(6.)
    assert abs(np.diff(rows[25:, PITCH])).max() * 50 < 6 and rows[-1, LEFT] > 60 and rows[-1, PITCH] > rows[25, PITCH] + 5
    speed = abs(np.diff(rows[25:, EARS], axis=0)) * 50
    assert speed.max() < 100 and ((speed > .1) & (speed < CREEPS)).mean() < .06  # an ear goes there in one stroke
    assert np.ptp(np.argmax(rows[:, EARS] * [-1, 1] > 40, axis=0)) > 20  # and the other a little later
    robot.stream.stop(robot.now)
    robot.stream.carriage = "delighted", .8
    held = robot.run(4.)[-150:]
    assert np.ptp(held, axis=0).max() < 1e-6
    plain = Robot()
    assert abs(plain.run(6.)[-1] - EASE)[EARS].max() < TWITCH[1]  # nobody said how it feels


def strokes(rows, ear):
    """(first tick, last tick) of every movement of an ear."""
    goes = np.r_[0, (abs(np.diff(rows[:, ear])) > 1e-3).astype(int), 0]
    return list(zip(np.flatnonzero(np.diff(goes) == 1), np.flatnonzero(np.diff(goes) == -1), strict=True))


def test_an_ear_at_rest_leans_and_stands_still_but_for_a_few_clear_strokes():
    """Asked to creep, the robot's ears stood for seconds, fell and shivered."""
    for seed in range(3):
        rows = Robot(seed=seed).run(180.)[100:]
        out = rows[:, EARS] * [-1, 1]
        assert out.min() > UPRIGHT - .1 and out.max() < 50
        found = [strokes(rows, ear) for ear in EARS]
        assert 4 <= sum(map(len, found)) <= 20  # there and back count twice, and most of the time nothing moves
        for ear, mine in zip(EARS, found, strict=True):
            for a, b in mine:
                way = abs(np.diff(rows[a:b + 1, ear]))
                assert way.sum() > TWITCH[0] * .9 and way.max() * 50 > 2 * CREEPS and b - a < 60
        busy = [np.isin(np.arange(len(rows)), np.concatenate([np.arange(a, b) for a, b in mine])) for mine in found]
        assert np.mean(busy) < .05 and (busy[0] & busy[1]).sum() < .5 * min(map(sum, busy))  # seldom both
        gaps = np.diff(sorted(a for mine in found for a, _ in mine)) / 50
        assert gaps.max() > 12 and np.std(gaps[gaps > 1]) > 1.2  # and never like a clock


def test_a_low_mood_leaves_the_ears_alone_for_longer():
    def often(mood):
        many = 0
        for seed in range(4):
            robot = Robot(seed=seed)
            robot.stream.carriage = mood, .8
            rows = robot.run(240.)[500:]
            many += sum(len(strokes(rows, ear)) for ear in EARS)
        return many
    assert 0 < often("sad") < .6 * often("curious")


def test_the_carriages_of_different_moods_keep_their_ears_apart():
    lean = {mood: _carried(mood, .8)[EARS] * [-1, 1] for mood in MOODS}
    assert min(ears.min() for ears in lean.values()) >= UPRIGHT - 1e-9
    assert lean["delighted"].max() < lean["calm"].min() < lean["shy"].min() < lean["sad"].min()
    for mood in ("curious", "suspicious", "playful"):  # one ear cocked
        assert lean[mood][0] - lean[mood][1] == pytest.approx(.8 * -np.sum(MOODS[mood][EARS]) + .2 * -np.sum(EASE[EARS]))


def test_a_gesture_that_is_over_leaves_no_ear_upright_unless_that_is_the_pose():
    robot = Robot()
    robot.stream.react(0., reaction("tilt"))
    robot.run(1.4)
    assert (robot.run(.7)[-1, EARS] * [-1, 1] > UPRIGHT - .1).all()
    robot = Robot()
    robot.stream.react(0., reaction("cock"))
    ears = sorted(robot.run(1.6)[-1, EARS] * [-1, 1])
    assert ears[0] < UPRIGHT < 30 < ears[1]


@pytest.mark.parametrize("ears", [dict(right=11, left=-9), dict(right=16, left=-12)])
def test_no_gesture_leaves_an_ear_standing_upright_where_it_shivers(ears):
    """The robot's ears trembled by a degree within some five degrees of upright, however still the command stood."""
    robot = Robot(Bank({"perk_up": [Clip("perk", 1.2, lambda t: {k: v * min(t / .25, 1.) for k, v in ears.items()}, stays=True)]}))
    robot.run(1.)
    robot.stream.react(robot.now, reaction("perk_up", intensity=1.))
    out = robot.run(6.)[50:, EARS] * [-1, 1]
    slow = np.lib.stride_tricks.sliding_window_view(abs(np.diff(out, axis=0)), 15, axis=0).max(axis=-1) < .01
    assert slow.mean() > .5 and abs(out[:len(slow)][slow]).min() > BESIDE - 1.
    robot.stream.stop(robot.now)
    assert np.ptp(robot.run(2.)[-90:], axis=0).max() < 1e-6


@pytest.mark.parametrize("skill, mood", [("tilt", "curious"), ("tilt", "calm"), ("inspect", "curious"), ("lean_in", "curious"), ("peek", "curious"), ("daydream", "calm"), ("doubt", "suspicious")])
def test_a_pose_that_is_held_for_long_holds_no_ear_upright(skill, mood):
    """Left to itself it stays in a pose for up to twenty seconds, and an ear shivered for as long."""
    for seed in range(6):
        robot = Robot(StarterBank(STARTER), seed=seed)
        robot.stream.react(1., reaction(skill, mood=mood, intensity=.6, tempo=.3, hold_s=12.))
        out = robot.run(16.)[round(5 / DT):, EARS] * [-1, 1]
        near = np.lib.stride_tricks.sliding_window_view(abs(out) < BESIDE - 2, 75, axis=0).all(axis=-1)
        assert not near.any(), (seed, near.sum(axis=0) * DT)


@pytest.mark.parametrize("early", [.05, .15, .25, .35, .45])
def test_an_ear_caught_in_the_middle_of_a_twitch_goes_no_further_than_where_it_was_going(early):
    """One came down from a sulk with the speed of a twitch, and so swung 84 degrees across the head."""
    robot = Robot()
    robot.stream.react(0., reaction("droop"))
    robot.run(2.)
    released = robot.stream.plan.acts[-1].until
    robot.stream.twitches.extend([(released - early, 0, 22., .02), (released - early, 1, 22., .02)])
    robot.stream.twitch_at = 60.
    out = robot.run(released + 3.)[100:, EARS] * [-1, 1]
    assert out[0].min() > 60 and out[-1].max() < 40 and out.min() > UPRIGHT - 3


def test_what_only_creeps_in_a_clip_is_left_out_and_what_is_quick_stays():
    slow = Clip("slow", 4., lambda t: dict(left=4 * t, right=20 * (math.cos(math.pi * min(1., max(0., t - 1.) / .5)) - 1)))
    robot = Robot(Bank({"think": [slow]}))
    robot.stream.react(0., reaction("think", intensity=1.))
    ears = robot.run(3.5)[25:, EARS] * [-1, 1]
    moved = sorted(np.ptp(ears, axis=0))
    assert moved[0] < .1 and moved[1] == pytest.approx(40, abs=2)


def test_ears_that_carry_a_voice_go_in_strokes():
    phrases = np.arange(600) % 200 < 120
    goal = phrases * (18 + 8 * np.sin(np.arange(600) / 2) + np.sin(np.arange(600) * 1.7))  # syllables, four a second
    path = _in_strokes(goal, 0.)
    steps = abs(np.diff(path, prepend=0.))
    assert steps[steps > 0].min() >= EAR_LEAST and 6 <= (steps > 0).sum() <= 9  # out with a phrase and back after it
    assert not _in_strokes(goal / 4, 0.).any()  # what is hardly there is nothing
    assert np.array_equal(np.r_[_in_strokes(goal[:226], 0.)[:200], _in_strokes(goal[200:], path[199])], path)  # wherever a plan begins


def test_an_ear_goes_out_with_what_somebody_says_and_does_not_tremble_with_its_syllables():
    robot, turns = Robot(), 0
    robot.stream.twitch_at = 60.

    def talk(now):
        loud = 1.5 < now < 5. and math.sin(2 * math.pi * 3.7 * now) > -.2
        robot.stream.mirror.hear(now, -24. if loud else -36. if 1.5 < now < 5. else -65., float(1.5 < now < 5.), 0.)
    out = robot.run(8., talk)[:, EARS] * [-1, 1]
    for ear in out[50:].T:
        way = np.sign(np.diff(ear)) * (abs(np.diff(ear)) > .1)
        turns += (np.diff(way[way != 0]) != 0).sum()
    assert np.ptp(out[50:], axis=0).min() > 12 and turns <= 4 and out[50:].min() > UPRIGHT


def test_ears_do_not_twitch_after_a_stop_or_in_a_freeze():
    robot = Robot()
    robot.run(5.)
    robot.stream.stop(robot.now)
    assert np.ptp(robot.run(30.)[-1450:], axis=0).max() < 1e-6
    robot = Robot()
    robot.run(5.)
    robot.stream.react(robot.now, reaction("freeze", hold_s=20.))
    assert np.ptp(robot.run(20.)[-900:], axis=0).max() < 1e-6


def test_when_nothing_fits_the_chin_comes_up_so_that_the_next_plan_has_room():
    robot = Robot()
    robot.run(1.)
    stream = robot.stream
    for held, lift in ((), -5.), (("pitch",), 0.):
        stream.hold(robot.now, held)
        draft = stream.plan.fork()
        stream._settle(draft, PAST)
        assert draft.y[END - 1, PITCH] - draft.y[PAST, PITCH] == pytest.approx(lift, abs=.4)
        assert not stream._faults(draft.y, PAST).any()


def test_a_new_turn_on_top_of_an_old_one_starts_at_once():
    """What is left of a twisted torso and a torso on its way round used to add up to too much speed, and nothing began for half a second."""
    bank = Bank({"think": [Clip("think", 1., lambda t: dict(body=-12 * min(t, 1.), roll=3 * min(t, 1.)), stays=True)], "nod": Bank().table["nod"]})
    for seed, (here, there) in enumerate(((30., -30.), (30., -40.), (40., -30.), (40., -40.))):
        robot = Robot(bank, seed=seed, start=replace(AWAKE, yaw=here, body=.7 * here, pitch=-6.))
        robot.stream.react(0., reaction("look", bearing=here))
        robot.run(1.)
        robot.stream.react(robot.now, reaction("think", bearing=here))
        robot.run(1.6)
        robot.stream.react(robot.now, reaction("nod", bearing=there, intensity=.8))
        rows = robot.run(2.5)[-126:]
        assert robot.stream.stats["settled"] == robot.stream.stats["kept"] == 0
        assert (abs(np.diff(rows, axis=0)) <= SPEED * DT + 1e-6).all() and rows[-1, YAW] == pytest.approx(there, abs=2.5)


def test_a_chin_that_is_down_comes_up_together_with_a_head_that_is_drawn_back():
    bank = Bank({"bow": [Clip("bow", 1., lambda t: dict(pitch=14 * min(t, 1.), x=-.008 * min(t, 1.)), stays=True)], "still": []})
    robot = Robot(bank)
    robot.run(.2)
    robot.stream.react(robot.now, reaction("bow", intensity=.8))
    robot.run(1.4)
    low = robot.rows[-1]
    robot.stream.react(robot.now, reaction("still"))
    rows = robot.run(1.6)[80:]
    up, out = ((rows[:, axis] - low[axis]) / (rows[-1, axis] - low[axis]) for axis in (PITCH, X))
    assert low[PITCH] > 8 and low[X] < -.004 and abs(up - out).max() < .12


def test_what_nothing_fits_for_is_tried_again_from_a_pose_with_more_room():
    robot = Robot()
    robot.run(1.)
    stream, faults = robot.stream, robot.stream._faults
    before = stream.plan.y[PAST].copy()
    stream.react(robot.now, reaction("tilt"))
    refused = stream.queued
    way_out = []
    stream._faults = lambda y, k: faults(y, k) | (not way_out)  # nothing passes, except going somewhere roomier
    ease_out = stream._ease_out

    def opened(plan, k):
        way_out.append(k)
        done = ease_out(plan, k)
        stream._faults = lambda y, k: faults(y, k) | True
        return done

    stream._ease_out = opened
    robot.run(.4)
    assert stream.queued is not None and stream.queued.skill == refused.skill  # it is still wanted
    assert len(way_out) == 1  # and the way out is gone once, not begun anew on every refresh
    assert robot.rows[-1][PITCH] < before[PITCH] - 1
    stream._faults = faults
    robot.run(.4)
    assert stream.status(robot.now)["skill"] == "tilt"


def test_how_much_it_is_meant_shows_in_the_size():
    bank = Bank({"tilt": [Clip("tilt", 1.4, lambda t: dict(roll=16 * math.sin(math.pi * t / 1.4) ** 2))]})

    def height(intensity):
        robot = Robot(bank)
        robot.stream.react(0., reaction("tilt", intensity=intensity))
        return np.ptp(robot.run(1.6)[:, ROLL])

    assert height(.8) > 1.3 * height(.4)


def test_a_tilt_that_is_counted_comes_back_before_it_is_done_again():
    robot = Robot(Bank({"tilt": Bank().clips("cock")}))
    robot.stream.react(0., reaction("tilt"), asked="right")
    assert robot.run(1.5)[-1, ROLL] > 7
    robot.stream.react(robot.now, reaction("tilt"), asked="right")
    rows = robot.run(2.)[-100:]
    assert rows[:, ROLL].min() < 2 and rows[-1, ROLL] > 7


# ----- reflexes ----------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", list(REFLEXES))
@pytest.mark.parametrize("phase", range(EVERY))
def test_a_reflex_shows_at_once_and_the_gesture_under_way_goes_on(kind, phase):
    def play(jump):
        robot, seconds = Robot(seed=2), []
        robot.stream.react(0., reaction("nod"))
        robot.run(.4 + phase * DT)
        assert not jump or robot.stream.reflex(robot.now, kind, bearing=30.)
        rows = robot.run(2., lambda now: seconds.append(robot.stream.status(now)["second"]))[20 + phase:]
        return rows, seconds

    (plain, at), (jumped, then) = play(False), play(True)
    extra = jumped - plain
    assert abs(extra[4:8, LEFT]).max() > 3  # within a tenth of a second, and the ear on the side of the sound
    assert abs(extra[:, LEFT]).max() > 30 and abs(extra[:, LEFT]).max() > abs(extra[:, RIGHT]).max()
    np.testing.assert_allclose(at, then, atol=1e-9)
    assert abs(extra[round(1.1 * 50):, SHELL]).max() < .5 and abs(extra[-1]).max() < 1


@pytest.mark.parametrize("ends", ["", "stop", "nod"])
def test_somebody_who_asks_for_a_shiver_sees_its_ears_stand_and_tremble(ends):
    bank = pytest.importorskip("body_gym.v70.bank")
    robot = Robot(bank.Bank(), seed=2)
    robot.run(.5)
    robot.stream.react(robot.now, reaction("shiver", mood="startled"))
    robot.run(1.4)
    if ends == "stop":
        robot.stream.stop(robot.now)
        robot.run(.14)
        assert np.ptp(robot.run(1.5)[-70:], axis=0).max() < .01
        return
    if ends:
        robot.stream.react(robot.now, reaction("nod"))
    robot.run(1.6)
    assert (abs(np.diff(np.array(robot.asked), 2, axis=0)) <= ACCEL * DT**2 + 1e-6).all()
    left = np.array(robot.rows)[45:, LEFT]
    way = np.sign(np.diff(left)[abs(np.diff(left)) > .3])
    assert ends or np.sum(way[1:] != way[:-1]) >= 10 and left[30:75].mean() < 6  # and they stand, because hanging it was sad


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("ends", ["", "stop", "hold"])
def test_ears_shiver_fast_in_a_pose_that_stays_and_a_stop_ends_it(held, ends):
    robot = Robot(seed=2)
    robot.stream.react(0., reaction("freeze", hold_s=9.))
    robot.run(1.)
    if held:
        robot.stream.hold(robot.now)
        robot.run(.4)
    assert robot.stream.shiver(robot.now) and not robot.stream.shiver(robot.now)
    before = robot.rows[-1]
    robot.run(.3)
    if ends:
        getattr(robot.stream, ends)(robot.now, *([FIELDS] if ends == "hold" else []))
        robot.run(.14)
        rest = robot.run(2.)[-100:]
        assert np.ptp(rest, axis=0).max() < .01 and not (ends == "stop" and robot.stream.shiver(robot.now))
        return
    rows = robot.run(1.5)[-90:]
    assert np.ptp(rows[:, SHELL], axis=0).max() < 1e-6 and abs(rows[-1] - before).max() < .1
    for ear in (RIGHT, LEFT):
        steps = np.diff(rows[:60, ear])
        way = np.sign(steps[abs(steps) > .3])
        assert np.sum(way[1:] != way[:-1]) >= 6 and 6 < np.ptp(rows[:, ear]) < 9  # seven strokes or more in 1.2 s


def test_a_start_ducks_away_and_the_ears_fly_out_and_snap_up_again():
    robot, seen = Robot(), lambda now: {"p": (now, 0., -4.)}
    robot.stream.react(0., reaction("look", about="p"))
    still = robot.run(1.5, tracks=seen)[-1]
    robot.stream.reflex(robot.now, "start", bearing=30.)
    jump = robot.run(1., tracks=seen)[-50:] - still
    top = jump[:20]
    assert top[:, PITCH].max() > 2.5 and top[:, 7].min() < -.006 and top[:, 8].max() < .001
    assert top[:, LEFT].max() > 50 and top[:, RIGHT].min() < -40
    assert max(jump[36:40, LEFT].max(), -jump[36:40, RIGHT].min()) < 12


def test_a_fright_freezes_before_it_looks_at_what_caused_it():
    robot, seen = Robot(), lambda now: {"p": (now, 0., -4.), "bang": (now, 40., -4.)}
    robot.stream.react(0., reaction("look", about="p"))
    robot.run(1.5, tracks=seen)
    robot.stream.reflex(robot.now, "start", bearing=40.)
    robot.stream.react(robot.now, reaction("startle", about="bang"))
    after = robot.run(3., tracks=seen)[-150:]
    assert abs(after[:60, [YAW, BODY]]).max() < 3 and after[-1, YAW] > 34



def test_a_reflex_is_ignored_during_a_hold_and_after_a_stop():
    for quiet in (lambda s, now: s.stop(now), lambda s, now: s.hold(now), lambda s, now: s.hold(now, ("yaw",))):
        robot = Robot()
        robot.stream.react(0., reaction("look", bearing=0.))
        robot.run(1.5)
        quiet(robot.stream, robot.now)
        assert not robot.stream.reflex(robot.now, "start")
        assert np.ptp(robot.run(1.)[-40:, [ROLL, YAW]], axis=0).max() < 2


def test_a_stop_ends_a_reflex_too():
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=0.))
    robot.run(1.)
    robot.stream.reflex(robot.now, "start")
    robot.run(.1)
    robot.stream.stop(robot.now)
    assert np.ptp(robot.run(1.)[-40:], axis=0).max() < 1e-9


def test_a_startle_goes_on_from_its_reflex_instead_of_starting_again():
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=0.))
    robot.run(1.)
    robot.stream.reflex(robot.now, "start", bearing=20.)
    robot.run(.3)
    robot.stream.react(robot.now, reaction("startle", tempo=.9, intensity=1.))
    out = robot.run(1.5)[-75:, LEFT]
    top = int(out.argmax())
    assert out[:top + 1].min() > 40  # the ears never come home in between


def test_a_reflex_beside_the_edge_of_the_shell_gives_way_and_the_writer_never_intervenes():
    for yaw, pitch in ((45., -13.), (-45., 2.), (0., 12.)):
        robot = Robot()
        robot.stream.react(0., reaction("look", about="p"))
        robot.run(3., tracks=lambda now, at=(yaw, pitch): {"p": (now, *at)})
        for kind in REFLEXES:
            robot.stream.reflex(robot.now, kind, bearing=yaw + 10)
            robot.run(1., tracks=lambda now, at=(yaw, pitch): {"p": (now, *at)})
        np.testing.assert_allclose(np.array(robot.rows)[:, SHELL], np.array(robot.asked)[:, SHELL], atol=1e-9)
        assert robot.stream.stats["settled"] == robot.stream.stats["slipped"] == 0


def test_music_goes_on_past_the_end_of_a_clip_and_finish_ends_it():
    robot = Robot()
    robot.stream.react(0., reaction("groove"))
    beat = lambda now: Beat(math.floor(now / .5) * .5, .5)  # noqa: E731
    robot.run(9., beat=beat)
    assert robot.stream.status(robot.now)["stage"] == "play"
    robot.stream.react(robot.now, reaction("groove", "finish"))
    rows = robot.run(2., beat=beat)[-40:]
    assert robot.stream.status(robot.now)["stage"] == "rest" and np.ptp(rows[:, YAW]) < .5


def test_glances_come_back_and_a_lasting_look_stays():
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=-15.))
    robot.run(1.5)
    robot.stream.react(robot.now, reaction("glance", bearing=15.))
    rows = robot.run(3.)[75:]
    assert rows[:, YAW].max() > 12 and rows[-1, YAW] == pytest.approx(-15, abs=.5)


def test_a_spent_budget_keeps_the_checked_plan_and_a_silent_planner_comes_to_rest():
    clock = SimpleNamespace(now=0.)

    def slow():
        clock.now += 1.
        return clock.now

    bank = Bank({"lean_in": [Clip("deep", 1.6, lambda t: dict(pitch=30 * math.sin(math.pi * t / 1.6), roll=-15 * t))]})
    robot = Robot(bank, budget_s=.004, clock=slow)
    robot.run(.4)
    for _ in range(6):
        robot.stream.react(robot.now, reaction("lean_in", intensity=1.))
        robot.run(.5)
    np.testing.assert_allclose(np.array(robot.rows)[:, SHELL], np.array(robot.asked)[:, SHELL], atol=1e-9)
    robot.stream.react(robot.now, reaction("look", bearing=30.))
    robot.run(.3)
    rows = robot.run(3., refresh=False)
    assert abs(np.diff(rows[-20:], axis=0)).max() < 1e-9
    assert (abs(np.diff(np.array(robot.asked)[:, SHELL], 2, axis=0)) <= ACCEL[SHELL] * DT**2 + 1e-6).all()


def test_when_the_writer_was_moved_the_stream_starts_from_there():
    robot = Robot()
    robot.stream.react(0., reaction("look", bearing=20.))
    robot.run(1.)
    robot.motion.pose = replace(robot.motion.pose, yaw=5., pitch=0.)
    robot.motion.reach.reset({k: getattr(robot.motion.pose, k) for k in KEYS}, robot.now)
    robot.tick += -robot.tick % EVERY
    at = len(robot.rows)
    rows = robot.run(2.)
    assert abs(rows[at, YAW] - 5) < 1 and rows[-1, YAW] == pytest.approx(20, abs=.5)
    assert robot.stream.stats["slipped"] == 1


def test_a_learned_touch_is_bounded_and_smooth_whatever_it_returns():
    rng = np.random.default_rng(0)

    def wild(skill, second, rows):
        assert rows.shape == (HORIZON, 9)
        points = rng.normal(size=(8, 9)) * 1e3
        points[0, 0] = np.nan
        return 50., points

    plain, touched = Robot(), Robot(learned=wild)
    for robot in (plain, touched):
        robot.stream.react(0., reaction("look", bearing=10.))
        robot.run(4.)
    asked = np.array(touched.asked)
    assert (abs(np.diff(asked, 2, axis=0)) <= ACCEL * DT**2 + 1e-6).all()
    assert 0 < abs(asked - np.array(plain.asked))[:, [ROLL, PITCH, YAW]].max() < 5


def test_kept_axes_are_not_touched_by_the_clip():
    robot = Robot()
    robot.stream.react(0., reaction("nod"), keep=("pitch",))
    rows = robot.run(1.6)
    assert np.ptp(rows[:, PITCH]) < 1.5 and np.ptp(rows[:, EARS], axis=0).max() > 15  # either ear, for a clip may be played the other way round


def test_an_unclear_start_only_ever_widens_the_gap():
    start = replace(AWAKE, pitch=16., yaw=14.)
    robot = Robot(start=start)
    check = robot.motion.reach
    gaps = []

    def act(now):
        p = robot.motion.pose
        gaps.append(check.escape_gap({k: getattr(p, k) for k in KEYS}))

    robot.stream.react(0., reaction("look", bearing=0.))
    rows = robot.run(2., act)
    clear = int(np.argmax(np.array(gaps) > 3))
    assert gaps[0] < 0 < clear < 40 and min(np.diff(gaps[:clear])) > 0
    assert rows[-1, YAW] == pytest.approx(0, abs=.5)


def test_a_stop_outlasts_a_timed_hold_and_only_a_new_start_ends_it():
    robot = Robot()
    robot.stream.react(0., reaction("tilt", intensity=1.))
    robot.run(.6)
    robot.stream.hold(robot.now, seconds=.5)
    robot.stream.stop(robot.now)
    robot.run(.4)
    for phase in ("continue", "revise", "finish"):
        assert not robot.stream.react(robot.now, reaction("tilt", phase))
    assert np.ptp(robot.run(1.)[-50:], axis=0).max() < 1e-9
    assert robot.stream.react(robot.now, reaction("tilt"))
    assert np.ptp(robot.run(1.)[-50:, ROLL]) > 5


def path_metrics():
    return pytest.importorskip("body_gym.v70.smoothness")


def test_smoothness_tells_one_movement_from_a_broken_one():
    metrics = path_metrics()
    u = np.linspace(0, 1, 41)
    ease = u**3 * (10 - 15 * u + 6 * u * u)
    whole = np.zeros((141, 9))
    whole[:, YAW] = np.r_[np.zeros(50), 20 * ease, np.full(50, 20.)]
    broken = whole.copy()
    broken[:, YAW] = np.r_[np.zeros(30), 10 * ease, np.full(5, 10.), 10 + 10 * ease[1:], np.full(25, 20.)]
    a, b = (metrics.smoothness(r)["yaw"] for r in (whole, broken))
    assert (a["bursts"], a["restart"], a["excursion"]) == (1, 0, pytest.approx(20)) and 8 < a["jerk"] < 12
    assert .6 < a["burst_s"] < .85 and a["peak_accel"] == pytest.approx(5.77 * 20 / .8**2, rel=.05)
    assert (b["bursts"], b["restart"]) == (2, .5)


def test_the_stream_restarts_less_and_accelerates_less_than_replaced_waypoints():
    metrics = path_metrics()
    bank = metrics.Phrases()
    intents, seconds = metrics.script(bank, n=12)
    old, _ = metrics.as_waypoints(bank, intents, seconds)
    new, stream = metrics.as_stream(bank, intents, seconds, budget_s=math.inf)
    old, new = metrics.smoothness(old), metrics.smoothness(new)
    for axis in ("pitch", "yaw", "body"):
        assert new[axis]["restart"] < old[axis]["restart"] and new[axis]["peak_accel"] < old[axis]["peak_accel"]
    assert not stream.stats["settled"]


def test_vocabulary_matches_the_gym():
    contract = pytest.importorskip("body_gym.v70.contract")
    from loopy.motion import motion_stream as m

    assert m.MUSICAL == contract.MUSICAL
    assert set(m.MOODS) == set(contract.MOODS)
    assert m.LOOPING | m.MOTIONLESS | set(m.SCRIPTS) <= set(contract.SKILLS)
    assert (m.HZ, m.HORIZON, m.EVERY) == (contract.HZ, contract.HORIZON, contract.MOTION_EVERY)
    assert all((abs(p) <= [CLAMP[f] for f in FIELDS]).all() for p in m.MOODS.values())


def test_no_clip_lends_a_dance_its_colour_twice_in_a_dozen():
    robot = Robot(StarterBank(STARTER), seed=2)
    robot.stream.react(0., reaction("groove"))
    seen = []
    for _ in range(200):
        robot.run(.4, beat=steady(.5))
        if (clip := robot.stream.status(robot.now)["clip"]) and (not seen or seen[-1] != clip):
            seen.append(clip)
    assert len(seen) > 14 and all(clip not in seen[max(0, i - 11):i] for i, clip in enumerate(seen))


def test_a_new_look_goes_to_the_face_itself():
    """The gaze rests a little beside whoever only shifts. Who is looked at anew is looked at properly."""
    robot, face = Robot(), [12.]

    def look(seconds, new=True):
        if new:
            robot.stream.react(robot.now, reaction("look", about="p"))
        return robot.run(seconds, tracks=lambda now: dict(p=(now, face[0], -9.)))[-1][YAW]

    assert look(3.) == pytest.approx(12., abs=.7)
    face[0] = 14.5
    assert look(2.5, new=False) == pytest.approx(12., abs=.7)
    assert look(1.5) == pytest.approx(14.5, abs=.7)


@pytest.mark.parametrize("about, pitch", [("p", -6.), ("cup", -9.)])
def test_only_for_somebody_does_the_head_make_up_for_where_it_really_stands(about, pitch):
    robot = Robot()
    robot.stream.mirror.see("p", Look(-.4, 0., 0., 0., .2, 1.), 0.)
    robot.stream.sag = -3.  # it stands three degrees higher than it is told to
    robot.stream.react(0., reaction("look", about=about))
    assert robot.run(4., tracks=lambda now: {about: (now, 5., -9.)})[-1][PITCH] == pytest.approx(pitch, abs=.7)


def test_no_mood_raises_the_chin_before_somebody():
    def rests(about):
        robot = Robot()
        robot.stream.mirror.see("p", Look(-.4, 0., 0., 0., .2, 1.), 0.)
        robot.stream.react(0., reaction("look", about=about))
        robot.stream.carriage = "proud", 1.
        return robot.run(12., tracks=lambda now: {about: (now, 5., -9.)})[-1][PITCH]

    assert rests("p") == pytest.approx(-9., abs=.7) and rests("cup") < -11.


def test_a_raised_chin_comes_down_soon_after_a_gesture_and_a_freeze_keeps_the_pose():
    def ends(skill, freezes):
        robot = Robot(StarterBank(STARTER))
        robot.stream.mirror.see("p", Look(-.4, 0., 0., 0., .2, 1.), 0.)
        robot.stream.react(0., reaction(skill, about="p", mood="delighted"))
        robot.run(1.6, tracks=lambda now: dict(p=(now, 5., -9.)))
        if freezes:
            robot.stream.react(robot.now, reaction("freeze", hold_s=1.))
        return robot.run(4., tracks=lambda now: dict(p=(now, 5., -9.)))[80:, PITCH]

    gone, high, low = ends("proud", False), ends("proud", True), ends("laugh", True)
    assert gone[:10].max() < -13. and gone[80:].min() > -10. and ends("listen", False).min() > -10.
    assert high[20:].max() < -14. and np.ptp(low[25:]) < .5

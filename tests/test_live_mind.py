"""Play's senses, the rules and the motion engine together, without a robot: does Loopy answer what happens around it?"""

import math
import re
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.performance import Seen
from loopy.judgment.facts import Perceived, Sight, Voice
from loopy.judgment.held_gaze import HeldGaze
from loopy.judgment.log import Log
from loopy.judgment.meant import LOOPY
from loopy.judgment.mind import LiveMind
from loopy.judgment.rules import Context, Doing, mirroring
from loopy.judgment.watch import Reader as Judgment
from loopy.judgment.watch import Watcher
from loopy.judgment.with_whom import Company, Names
from loopy.motion.bank import Bank
from loopy.perception.curios import Spot
from loopy.perception.watching import Event
from loopy.sound.room import Hark
from tests.test_live_scene import person
from tests.test_motion_stream import DT, Robot
from tests.test_stream_body import STARTER

START = 5000.  # a clock that has been running for a while
CAMERA_S, EAR_S = .43, .39


class Reader:
    """Knows what a few lines mean, and says so at the next look."""

    KNOWN = {"My grandmother died this morning.": "bad_news", "Loopy": "call", "You did that so well, Loopy.": "praise", "Stop pulling that silly face!": "scold"}

    def __init__(self):
        self.found, self.era = [], 0

    def ask(self, key, *, own, words, over):
        act = self.KNOWN.get(words, "chat" if not own else "plain")
        self.found.append((key, {act: .9, "other": .1}))
        return True

    def answers(self):
        found, self.found = self.found, []
        return found

    def forget(self):
        self.found, self.era = [], self.era + 1

    def status(self):
        return {}


class Room:
    """Somebody opposite, a clock, and Loopy's body moving as its own judgment says."""

    def __init__(self, bearing=8., **setting):
        self.robot, self.reader = Robot(Bank(STARTER)), Reader()
        self.mind = LiveMind(self.reader, **setting)
        self.mind.wake(START)
        self.now, self.bearing, self.here, self.done, self.reflexes = START, bearing, True, [], []
        self.pictured, self.lines, self.path = START, [], lambda t: {}
        self.sounds, self.gestures, self.held, self.rows = [], [], False, []
        self.robot.stream.refresh(START, self.robot.motion.pose)

    def say(self, words, after=0., seconds=1.5):
        self.lines.append([self.now + after, self.now + after + seconds, words, f"u{len(self.lines)}"])

    def run(self, seconds):
        robot, stream, mind = self.robot, self.robot.stream, self.mind
        for _ in range(round(seconds / DT)):
            self.now += DT
            now, scene = self.now, mind.scene
            if now - self.pictured >= 1 / 15 and self.here:
                self.pictured = now
                at = now - CAMERA_S
                scene.see(at, [person(at, born=START, bearing=self.bearing + .1 * np.sin(40 * at), **self.path(at - START))])  # nothing is ever quite still
            speaking = [x for x in self.lines if x[0] <= now - EAR_S < x[1]]
            scene.room([Hark(now - EAR_S, -22. if speaking else -55., .9 * bool(speaking), 0.)], bool(speaking))
            if speaking and round(now / DT) % 5 == 0:
                scene.toward(now, self.bearing + 2)
            for line in self.lines:
                begin, end, words, key = line
                if begin + .8 < now < end + 1.5 and round(now / DT) % 10 == 0:
                    share = min(1., (now - .8 - begin) / (end - begin))
                    said = words.split()
                    scene.words(now, key, " ".join(said[:max(1, round(share * len(said)))]))
            for seen in [s for s in self.sounds if s.at + EAR_S + .1 <= now]:
                self.sounds.remove(seen)
                scene.hear(seen)
            for event in [e for e in self.gestures if e.noticed <= now]:
                self.gestures.remove(event)
                scene.gesture(event)
            if round(now / DT) % 4 == 0:
                pose = robot.motion.pose
                said = mind.step(now, stream, facing=(pose.yaw, pose.pitch), modes=(.4, .4, .5), held=self.held)
                self.said = said
                if said.reflex:
                    self.reflexes.append((now, *said.reflex))
                if said.reaction is not None and stream.react(now, said.reaction):
                    mind.took(now, said.reaction)
                    self.done.append((round(now - START, 2), said.reaction.phase, said.reaction.skill, said.reaction.about))
                stream.refresh(now, pose, said.tracks, None)
            pose = robot.motion.step(now, DT)
            self.rows.append((now, pose.roll, pose.pitch, pose.yaw))
        return self

    def began(self, since=0.):
        return [skill for t, phase, skill, _ in self.done if phase == "start" and t >= since]


@pytest.fixture
def room():
    return Room()


def test_bad_news_is_answered_with_sympathy_and_not_with_a_bounce(room):
    room.run(4.)
    at = room.now - START
    room.say("My grandmother died this morning.")
    room.run(7.)
    begun = room.began(at)
    assert {"droop", "lean_in", "tilt", "nod", "bow"} & set(begun) and not {"bounce", "wiggle", "giggle", "perk_up", "laugh", "groove"} & set(begun), room.done
    assert room.said.partner == "p1"


def test_praise_pleases_it():
    shown = 0  # its name is in that line too, and now and then a look for that is all
    for seed in range(6):
        room = Room(seed=seed)
        room.run(4.)
        at = room.now - START
        room.say("You did that so well, Loopy.")
        room.run(5.)
        shown += bool({"proud", "shy", "wiggle", "bounce", "perk_up", "side_eye", "agree_big", "nod"} & set(room.began(at)))
    assert shown >= 4


def test_a_bang_is_a_reflex_first_and_then_something_to_look_into(room):
    room.run(4.)
    at = room.now
    room.sounds.append(Seen("bang", at))
    room.run(3.)
    (when, kind, *_), = room.reflexes
    assert kind == "start" and when - at < EAR_S + .25
    assert room.began(at - START)[0] in ("startle", "flinch"), room.done  # half a second old, and still a fright
    assert len(room.began(at - START)) > 1, room.done


def test_a_wave_is_noticed_once(room):
    room.run(4.)
    now = room.now
    room.gestures.append(Event(now, now + 1.2, now + 1., "p1", "wave", 3, 1., .9))
    room.run(5.)
    assert {"greet", "perk_up", "ear_perk", "caught"} & set(room.began(now - START)), room.done


def test_it_keeps_company_with_whoever_is_there_and_with_nobody_when_held(room):
    room.run(3.)
    assert room.said.partner == "p1" and room.said.strength > .3 and room.said.tracks["p1"][0] > room.now - 1
    room.held = True
    room.run(.2)
    assert room.said.strength == 0
    room.held, room.here = False, False
    room.run(3.)
    assert room.said.partner == ""


def test_a_long_day_leaves_the_log_short_and_the_same_mind_goes_on(room):
    room.run(100.)
    assert len(room.mind.log.doing) < 1300 and room.mind.judge.read.watcher.body.shown <= len(room.mind.log.doing)
    at = room.now - START
    room.say("You did that so well, Loopy.")
    room.run(5.)
    assert room.began(at)


def test_waking_forgets_the_mood_and_the_people(room):
    room.run(4.)
    room.say("Stop pulling that silly face!")
    room.run(5.)
    before = room.reader.era
    room.mind.wake(room.now)
    assert room.reader.era == before + 1 and not room.mind.scene.people and room.mind.log.issued == []
    assert room.mind.status()["mood"] == [.4, .4, .5]


def test_it_nods_with_its_own_yes_and_not_after_it():
    begun = []
    for seed in range(8):
        room = Room(seed=seed)
        room.reader.KNOWN = {"Yes, exactly that.": "agree"}
        room.run(2.)
        at = room.now
        words = "Yes, exactly that.".split()
        for i in range(20):  # a word every 0.4 s
            room.mind.scene.say(room.now, "t", " ".join(words[:1 + min(2, i // 4)]), "Yes, exactly that.")
            room.run(.1)
        begun += [t - (at - START) for t, phase, skill, _ in room.done if phase == "start" and skill in ("nod", "agree_big") and t >= at - START]
    assert len(begun) > 3 and np.median(begun) < .35, begun


def test_its_own_sentences_are_read_whole_and_only_the_last_can_be_the_point_of_a_story(room):
    first, last = "A sock slipped behind the dryer.", "Laundry day brought its match home."
    room.reader.KNOWN = {first: "punchline", last: "punchline", "A sock": "sulky"}
    asked, ask = [], room.reader.ask
    room.reader.ask = lambda key, *, own, words, over: asked.append((words, over)) or ask(key, own=own, words=words, over=over)
    room.run(3.)
    since, spoken = room.now, f"{first} {last}".split()
    for n in range(1, len(spoken) + 1):
        room.mind.scene.say(room.now, "t", " ".join(spoken[:n]), " ".join(spoken[:n + 3]))  # its words are known three ahead
        room.run(.35)
    end = room.now
    room.run(2.)
    assert {words for words, _ in asked} == {first, last} and all(over for _, over in asked)
    did = [(t, skill) for t, phase, skill, _ in room.done if phase == "start" and t > since - START and skill in ("ear_perk", "check_in", "proud", "sulk", "grumble")]
    assert len(did) == 1 and did[0][0] > end - START - .4, did


@pytest.mark.parametrize("joke", ["I don't pick my hats. It goes dark, and then everybody says ‘aww’.", "I'd win freeze dance if I could keep my ears from celebrating."])
@pytest.mark.parametrize("taken_for", ["sulky", "lost", "quote"])
def test_her_own_joke_gets_a_straight_face_and_then_one_ear_whatever_the_reader_takes_it_for(joke, taken_for):
    """A line reader knows few of them as jokes, and is sure that some are a sulk."""
    for seed in range(3):
        room = Room(seed=seed)
        room.reader.KNOWN = {s.strip(): taken_for for s in re.findall(r"[^.]+\.", joke)}
        room.run(3.)
        since, words, poses, step = room.now, joke.split(), [], room.robot.motion.step
        room.robot.motion.step = lambda now, dt, poses=poses, step=step: poses.append((now, step(now, dt))) or poses[-1][1]
        for n in range(1, len(words) + 1):
            room.mind.scene.say(room.now, "t", " ".join(words[:n]), " ".join(words[:n + 3]))
            room.run(.35)
        end = room.now
        room.run(1.8)
        did = [(round(t - end + START, 1), skill) for t, phase, skill, _ in room.done if phase == "start" and t > since - START]
        assert [skill for _, skill in did if skill not in ("listen", "nod", "glance", "look", "tilt")] == ["ear_perk"] and did[-1][0] > -.4, did
        ears = np.array([[pose.right, pose.left, pose.roll] for t, pose in poses if t > end])
        one, other, head = np.ptp(ears, axis=0)
        assert max(one, other) > 40 > 25 > min(one, other) and head < 10, (one, other, head)  # one ear, and a head that keeps out of it


def seen(ident, bearing, known, ago=.1, **more):
    return Sight(ident, "person", "person", bearing, 5., more.get("distance", 1.), "middle", known, ago, .9, "medium")


def test_a_new_track_is_somebody_known_only_if_they_were_lost_before_it_began():
    names = Names()
    assert names.look(4., [seen("p1", -6., 2.), seen("p2", 6., 2.)], 0.) == dict(p1="p1", p2="p2")  # both at once, and near each other
    names.look(6., [seen("p1", -6., 4.), seen("p2", 6., 4., 1.), seen("p3", 5., .8)], 0.)
    assert names["p3"] == "p2"  # lost a second ago, and found again
    names.look(6.1, [seen("p1", -6., 4.1), seen("p3", 5., .9), seen("p4", 1., .5)], 0.)
    assert names["p4"] == "p4"  # everybody who could be meant is there
    names.look(8., [seen("p1", -6., 6., 1.5), seen("p3", 5., 2.8, 1.5), seen("p5", -2., .5), seen("p6", 1., .5), seen("p7", -5., .5, distance=6.)], 0.)
    assert [names[k] for k in ("p5", "p6", "p7")] == ["p1", "p4", "p7"]  # one to one, the closest first, and nobody goes six metres away in a moment


@pytest.mark.parametrize("yaw,gone_s,new", [(0., 4., False), (0., 8., True), (60., 25., False), (60., 50., True)])
def test_somebody_is_gone_after_a_while_of_looking_where_they_were(yaw, gone_s, new):
    names, t = Names(), 4.
    names.look(t, [seen("p1", 5., 2.)], 0.)
    while t < 4. + gone_s:  # with its back to them it cannot know
        t += .08
        names.look(t, [], yaw)
    assert (names.look(t + .5, [seen("p2", 8., .4)], 0.)["p2"] == "p2") == new


def test_a_line_belongs_to_whoever_said_it_wherever_they_go():
    watcher = Watcher(SimpleNamespace(persona="at_home", modes=(.4, .4, .5)), lambda begun, now, own: ("bad_news", now - 6., .9) if now > 6 else ("", 0., 0.))
    log = SimpleNamespace(issued=(), admissions=(), doing=())
    for t in np.arange(3., 6.5, .08):
        cross = 40 * float(np.clip((t - 5) / 1.2, 0, 1))
        over = t > 5
        voice = Voice("voice 1", "My grandmother died this morning.", t - 3., (t - 5) * over, 21., "", "", False, 20. if t > 4.2 else None)
        here = [seen("p1", 20. - cross, t), seen("p2", -20. + cross, t)]
        cues = watcher.see(Perceived(t, "at_home", (.4, .4, .5), (0., 0.), here, [], [voice], [], [], None, False, 0.), log).cues
    assert [c.about for c in cues if c.detail == "bad_news"] == ["p1"] and watcher.tender[1] == "p1"


def test_the_judge_is_quick(room):
    room.run(5.)
    took = []
    for _ in range(100):
        room.now += .08
        began = time.perf_counter()
        room.mind.step(room.now, room.robot.stream, facing=(0., 0.), modes=(.4, .4, .5))
        took.append(time.perf_counter() - began)
    assert np.median(took) < .004


def test_a_joke_is_not_over_while_somebody_is_still_telling_it(room):
    """The newest sound is 0.39 s old, which must not pass for a pause."""
    room.run(2.)
    asked, ask = [], room.reader.ask
    room.reader.ask = lambda key, *, own, words, over: asked.append((room.now, words, over)) or ask(key, own=own, words=words, over=over)
    room.say("Why did the robot take a nap? It was completely out of battery after a long day with you.", seconds=5.)
    end = room.lines[-1][1]
    room.run(8.)
    assert sum(". " in words or "? " in words for t, words, over in asked if t < end) > 3  # its second part was heard as it went on
    assert not any(over for t, _, over in asked if t < end) and any(over for t, _, over in asked if end < t < end + 2.)


def test_what_there_is_to_look_at_reaches_the_pastime_with_the_name_it_was_given():
    spot = Spot("spot1", 21., -6., .8, "orange", START - 9., START + 30.)
    room = Room(room=SimpleNamespace(curios=SimpleNamespace(spots=(spot,), window=None, light=.6, status=dict)))
    room.mind.thing_at = lambda yaw, pitch: "juggling ball" if (yaw, pitch) == (21., 6.) else ""
    room.here = False
    room.run(45.)
    seen = room.said.scene.spots
    assert [(s.name, s.news) for s in seen] == [("juggling ball", 30.)] and room.said.scene.light == .6
    visits = [row for row in room.done if row[3].startswith("thing~")]
    assert visits and visits[0][0] > 20. and visits[0][2] == "inspect"  # nobody has said a word for that long
    assert "juggling ball, a little to your left" in room.mind.doings(room.now) and room.mind.lately(room.now)
    assert room.mind.status()["pastime"] and room.mind.remark(room.now) == ""


def test_no_two_days_are_alike():
    def day(now):
        mind = LiveMind()
        mind.wake(now)
        return [mind.pastime.rng.random() for _ in range(3)]
    assert day(START) == day(START) != day(START + 60.)


def looked_at(since, until=math.inf, **setting):
    """Somebody who does not look at first, and from then on right into her eyes."""
    room = Room(**setting)
    room.path = lambda t: dict(contact=t - since if since < t < until else 0.)
    return room


def test_whoever_looks_into_her_eyes_is_looked_back_at_within_half_a_second():
    for seed in range(4):
        room = looked_at(12., seed=seed).run(15.)
        (at, _, skill, about), *more = [d for d in room.done if d[0] > 11.]
        assert skill == "look" and about == "p1" and 12. < at < 12. + CAMERA_S + .2 and all(phase == "finish" for _, phase, *_ in more)
        rows = np.array(room.rows)
        still, up = (rows[(rows[:, 0] > START + a) & (rows[:, 0] < START + b)] for a, b in ((11., 12.4), (12.4, 13.)))
        assert np.ptp(still[:, 2]) < 1 and still[0, 2] - up[-1, 2] > 5  # her chin comes up at once
        assert room.said.carriage == ("delighted", .7)
        assert not [d for d in Room(seed=seed).run(14.).done if 11. < d[0] < 13.5]  # and none of that for a head that only points here


def test_she_holds_a_gaze_quietly_and_alive_and_lets_go_without_a_fuss():
    did = []
    for seed in range(4):
        room = looked_at(5., 65., seed=seed).run(64.)
        begun = [(t, skill, about.split("~")[0]) for t, phase, skill, about in room.done if phase == "start" and t > 7.]
        assert 5 <= len(begun) <= 18 and {skill for _, skill, _ in begun} <= {"ear_flick", "tilt", "look"}, begun
        own = [t for t, skill, about in begun if (skill, about) != ("look", "p1")]  # that is how she comes back from a look aside
        assert min(np.diff(own)) > 3.9
        did += [(skill, about) for _, skill, about in begun]
        room.run(6.)
        assert not {"droop", "sulk", "grumble", "daydream"} & set(room.began(65.))
    assert {("ear_flick", ""), ("tilt", "p1"), ("look", "aside")} <= set(did)  # a slow blink of the ears, a cocked head, a shy look away
    assert 2 <= did.count(("look", "aside")) <= 14


def test_pictures_that_stall_do_not_begin_a_gaze_anew():
    """On the robot's Wi-Fi they do so several times a minute, and she still finds the time for a shy look aside."""
    begun = []
    for stall in (0., .8):
        room = looked_at(5., seed=1)
        for _ in range(340):
            room.here = not (room.now - START > 9. and (room.now - START) % 8. < stall)
            room.run(.1)
        begun.append([(round(t), skill) for t, phase, skill, _ in room.done if phase == "start" and t > 7.])
    assert begun[0] == begun[1] and "look" in dict(map(reversed, begun[0]))


def test_nothing_of_its_own_breaks_into_going_along_with_them():
    room = looked_at(5., seed=1)
    look = room.path
    room.path = lambda t: look(t) | dict(roll=14 * math.sin(1.2 * (t - 7.)) if t > 7. else 0.)
    room.run(36.)
    assert not {"tilt", "look", "glance"} & set(room.began(8.)), room.done


def test_she_only_looks_back_and_so_a_laugh_gets_its_answer():
    for seed in range(3):
        room = looked_at(8., seed=seed).run(8.2)
        room.sounds.append(Seen("laugh", room.now))
        room.run(3.)
        assert {"giggle", "perk_up", "check_in"} & set(room.began(8.2)), room.done


def test_of_two_she_stays_with_whoever_looks_into_her_eyes_but_not_while_the_other_talks_to_her():
    for talks, seed in ((False, 1), (True, 1), (True, 2)):
        room = Room(seed=seed)
        see = room.mind.scene.see
        room.mind.scene.see = lambda at, them, see=see: see(at, [*them, person(at, "p2", born=START, bearing=-24., contact=max(0., at - START - 8.))])
        room.path = lambda t: dict(contact=0.)
        if talks:
            room.say("Loopy, we went down to the harbour and it was full of boats and there was this tiny one", after=6., seconds=9.)
        room.run(15.)
        yaw = np.array(room.rows)[-200:, 3]
        assert np.ptp(yaw) < 8 and np.median(yaw) == pytest.approx(8. if talks else -24., abs=4.), yaw[::20]
        assert not talks or "p2" not in {about for _, _, _, about in room.done}  # not even for a moment


@pytest.mark.parametrize("why", [dict(), dict(dance="groove"), dict(held=True), dict(sorrow=9.), dict(hurt=9.), dict(speaking=True), dict(together=True)])
def test_a_held_gaze_has_its_small_things_only_while_nothing_else_has_her(why):
    gaze = HeldGaze(LiveMind(Reader()).judge.read.watcher.pastime)
    ideas = [gaze(SimpleNamespace(t=100. + k / 10, sights=()), Context((), company=("p1", 5.), met=k / 10 + .1, **why), []) for k in range(400)]
    assert any(ideas) == (not why)


def test_of_two_who_look_at_her_she_looks_at_the_one_she_is_with():
    room = looked_at(8., seed=1)
    see = room.mind.scene.see
    room.mind.scene.see = lambda at, them: see(at, [*them, person(at, "p2", born=START, bearing=-24., contact=max(0., at - START - 8.))])
    room.run(11.)
    assert {about for t, _, skill, about in room.done if t > 8. and skill == "look"} == {"p1"}, room.done


def test_a_screen_right_above_her_head_does_not_hold_her_for_good():
    """It cannot be told from her eyes. But nobody looks into them for minutes without a word."""
    room = Room(seed=1)
    room.path = lambda t: dict(contact=t % 9. + .01 if t % 9. < 7.5 else 0.)
    room.run(100.)
    begun = [(t, skill, about.split("~")[0]) for t, phase, skill, about in room.done if phase == "start"]
    assert not {"dream", "round"} & {about for t, _, about in begun if t < 60.} and {"dream", "round"} & {about for t, _, about in begun if t > 60.}, begun


def test_while_they_talk_their_eyes_are_no_news(room):
    room.path = lambda t: dict(contact=t % 6. if t % 6. > 1.5 else 0.)
    room.run(8.)
    at = room.now - START
    room.say("So then I went down to the harbour and looked at all the boats and there was this tiny one", seconds=9.)
    room.run(9.5)
    assert not {"ear_flick", "tilt", "perk_up", "ear_perk"} & set(room.began(at + 1.5)), room.done


def test_eyes_that_stray_for_a_moment_have_never_left_her():
    looks = {}
    for gap in (2., 8.):
        room = Room()
        room.path = lambda t, gap=gap: dict(contact=t - 6. if 6. < t < 10. else t - 10. - gap if t > 10. + gap else 0.)
        room.run(12.5 + gap)
        looks[gap] = [t for t, phase, skill, _ in room.done if skill == "look" and phase in ("start", "revise") and t > 10. + gap]
    assert not looks[2.] and 18. < looks[8.][0] < 18. + CAMERA_S + .2


@pytest.mark.parametrize("contact, facing, looks", [(None, True, 1.), (2., True, 1.), (0., True, .5), (0., False, 0.), (None, False, 0.)])
def test_whom_a_line_is_for_goes_by_the_eyes_where_they_are_known(contact, facing, looks):
    room = Room()
    room.path = lambda t: dict(contact=contact, facing=facing)
    room.run(3.)
    room.say("So then we went down to the harbour.")
    room.run(3.)
    (line,) = room.mind.judge.read.watcher.listener.lines.values()
    assert line.looks == pytest.approx(looks, abs=.05)


@pytest.mark.parametrize("contact, aside, facing, rolls, copies", [(0., 30., 1., "", False), (0., 30., 1., "p1", False), (2., 30., 1., "", True), (0., 5., 1., "", True),
                                                                   (None, 30., 1., "", True), (None, 30., .2, "", False), (None, 30., .2, "p1", True)])
def test_nobody_is_copied_while_their_eyes_are_elsewhere(contact, aside, facing, rolls, copies):
    """Whoever looks up to think of a word is not to have her chin going up and down with theirs."""
    reader, log = Judgment(SimpleNamespace(persona="at_home", modes=(.4, .4, .5), speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)), Log()
    log.play("still", rolls=rolls)  # whoever goes round on a chair shows her their back and wants her along, and that is often a mistake
    moves, shares = dict(facing=facing, aside=aside) | ({} if contact is None else dict(contact=contact)), []
    for t in np.arange(0., 2.4, .08):
        turned = t > 1.
        them = Sight("p1", "person", "person", 4., 18., .7, "middle", 9., .45, .9, "medium", moves=moves if turned else dict(facing=1., aside=0., contact=3.))
        shares.append(reader(Perceived(round(float(t), 2), "at_home", (.4, .4, .5), (4., -18.), [them], [], [], [], [], None, False, 0.), log)[1].mirror)
    assert min(shares[:20]) > .2  # not at once, or every shake of a head would end it
    assert (shares[-1] > .2) == copies
    dances = Context((), company=("p1", 4.), doing=Doing("groove", 1., 5., "p1"), elsewhere=True)
    assert mirroring(dances) > .2 > mirroring(replace(dances, doing=Doing()))  # whoever dances with her need not look at her


def test_people_on_a_screen_get_a_glance_as_they_turn_up_and_again_when_one_of_them_speaks():
    mind, lines = LiveMind(Reader()), [None]
    mind.wake(100.)
    mind.judge.read.watcher.from_a_screen = lambda: lines[-1]
    glances = []
    for at, faces, line in ((101., 0, None), (102., 2, None), (103., 2, None), (104., 2, 3.5), (111., 2, 3.5), (112., 2, 3.5), (125., 2, 24.), (127., 1, 26.5)):
        lines.append(line)
        glances.append(mind.sees_on_screen(at, faces))
    assert glances == [False, True, False, False, True, False, True, False]


def test_a_line_comes_from_a_screen_when_a_loudspeaker_says_it_or_nobody_in_view_moves_their_lips():
    watcher = Judgment(SimpleNamespace(persona="at_home", modes=(.4, .4, .5), speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)).watcher
    def told(lips, loud=False, kind="for Loopy"):
        watcher.whose.lips = {(5., f"p{k}"): [1., moved] for k, moved in enumerate(lips)}
        watcher.listener.lately = lambda *a: [SimpleNamespace(began=5., loud=loud, meant=SimpleNamespace(kind=LOOPY if kind == "for Loopy" else kind))]
        return watcher.from_a_screen()
    assert told([.2]) == told([.2, .3]) == told([1.4], loud=True) == 5.
    assert told([1.4]) is told([.2, 1.4]) is told([]) is told([.2], kind="") is None


def test_a_fright_lasts_as_long_as_ever_though_she_has_something_to_say():
    watcher = Judgment(SimpleNamespace(persona="at_home", modes=(.4, .4, .5), speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)).watcher
    watcher.t, watcher.facing = 10., (-40., -18.)
    near = Sight("p1", "person", "person", 5., 18., .7, "middle", 9., .45, .9, "medium", moves=dict(facing=1.))
    watcher.names.update(p1="p1")
    watcher.near = "p1"
    for skill, back in (("look", True), ("startle", False)):
        watcher.body.acts = [SimpleNamespace(about="sound", skill=skill, t=9., over=False)]
        assert watcher._astray(near, False, answers=True) == back and not watcher._astray(near, False)


@pytest.mark.parametrize("known, turns", [(.5, False), (1.4, True)])
def test_somebody_nearer_is_nobody_to_turn_to_before_a_second_has_gone_by(known, turns):
    """Though they look into her eyes. Whoever is known already is somebody at once, by whatever track."""
    watcher = Judgment(SimpleNamespace(persona="at_home", modes=(.4, .4, .5), speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)).watcher
    people = [Sight("p1", "person", "person", 4., 18., 1.2, "middle", 9., .45, .9, "medium", moves=dict(facing=1.)),
              Sight("p2", "person", "person", -30., 18., .5, "left", known, .45, .9, "medium", moves=dict(facing=1., contact=1.))]
    watcher.see(Perceived(11., "at_home", (.4, .4, .5), (4., -18.), people, [], [], [], [], None, False, 0.), Log())
    assert (watcher.near == "p2") == turns
    names = Names()
    names.update(p3="p1", p4="p4")
    assert names.somebody(SimpleNamespace(id="p3", known=.2)) and not names.somebody(SimpleNamespace(id="p4", known=.2))


@pytest.mark.parametrize("known, turns", [(.5, False), (1.4, True)])
def test_a_second_person_is_nobody_to_turn_to_before_a_second_has_gone_by(known, turns):
    """What the eyes take for a face for a moment may be a round clock."""
    def sight(name, bearing, known, ago):
        return Sight(name, "person", "person", bearing, 18., .7, "middle", known, ago, .9, "medium", moves=dict(facing=1.))
    company, names, watcher = Company(), Names(), Judgment(SimpleNamespace(persona="at_home", modes=(.4, .4, .5), speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)).watcher
    first, both = [sight("p1", 4., 9., .45)], [sight("p1", 4., 11., 2.4), sight("p2", -40., known, .45)]
    for t, sights in ((9., first), (11., both)):
        scene = Perceived(t, "at_home", (.4, .4, .5), (4., -18.), sights, [], [], [], [], None, False, 0.)
        names.look(t, sights, 4.)
        partner, context = company.partner(scene, names), watcher.see(scene, Log())
    assert (partner == "p2") == turns and context.company[0] == "p1"

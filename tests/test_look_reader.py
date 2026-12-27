"""The look reader shows its worker the right pictures and sounds, nothing ever waits for it, and what it is sure of becomes one cue."""

import asyncio
import sys
import textwrap
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.judgment.facts import Heard, Perceived, Sight, Tune, signs_of
from loopy.judgment.log import Log
from loopy.judgment.looks import (
    AGO,
    KINDS,
    SURE,
    LookReader,
    Noticed,
    question,
)
from loopy.judgment.mind import LiveMind
from loopy.judgment.watch import Watcher
from loopy.motion.bank import Bank
from tests.test_motion_stream import Robot
from tests.test_stream_body import STARTER

# Answers with what it was shown: how bright each picture is, and how loud the end of each sound.
FAKE = textwrap.dedent('''
    import json, re, sys, time
    print(json.dumps({"names": ["p%d" % i for i in range(6)] + ["room", "own", "new", "turned", "pet"]}), flush=True)
    known = {}
    for line in sys.stdin.buffer:
        ask = json.loads(line)
        for name in ask["gone"]: del known[name]
        for at in ask["new"]:
            known[at] = sys.stdin.buffer.read(3 * ask["size"][0] * ask["size"][1])[0]
        sounds = [sys.stdin.buffer.read(2 * ask["samples"]) for _ in range(2)]
        if "die" in ask["text"]: sys.exit(1)
        if "stall" in ask["text"]: time.sleep(60)
        time.sleep(.03)
        print(json.dumps({"p": [known[at] for at in ask["pictures"]] + [int.from_bytes(s[-2:], "little", signed=True) for s in sounds] + [len(ask["new"]), [int(x) if x else 0 for x in re.findall("head(?: level)?(?: ([0-9]+)° left)?", ask["text"])], .9]}), flush=True)
''')


@pytest.fixture
def reader(tmp_path):
    (tmp_path / "fake.py").write_text(FAKE)
    return LookReader("", "", late_s=.4, loop_s=.6, command=[sys.executable, "-I", "-u", str(tmp_path / "fake.py")])


HOME = (0.,) * 9


def picture(level):
    return np.full((720, 1280, 3), level, np.uint8)


async def until(ready, seconds=6.):
    async with asyncio.timeout(seconds):
        while not ready():
            await asyncio.sleep(.01)


async def answers(reader, seconds=3.):
    found, end = [], time.monotonic() + seconds
    while not found and time.monotonic() < end:
        await asyncio.sleep(.01)
        found = reader.answers()
    return found


def run(reader, session):
    async def whole():
        await reader.start()
        await until(lambda: reader.fault is None)
        try:
            await session()
        finally:
            await reader.close()

    asyncio.run(whole())


def test_the_question_is_the_one_it_learned():
    poses = [HOME] * 4 + [(-5., 0., -1.4, *HOME[3:]), (4.6, 12.4, -30., *HOME[3:])]
    assert question(poses) == (
        "Loopy is a small desk robot.\nCamera: 4s ago, head level <|image|> 2s ago, head level <|image|> 1s ago, head level <|image|> 0.5s ago, head level <|image|> "
        "0.25s ago, head 5° tilted left <|image|> now, head 30° right 12° down 5° tilted right <|image|>\n"
        "Room sound: <|audio|>\nLoopy's own voice: <|audio|>\nWhat is happening right now?")
    assert "\nDirection: Look left\nLoopy has just said: \"Sure.\"\nCamera" in question(poses, "Look left", "Sure.")


def test_it_is_shown_pictures_from_the_right_moments_and_each_only_once(reader):
    async def session():
        for k in range(151):  # five seconds of a camera at 30 pictures a second, each brighter than the one before
            reader.see(picture(k), 100 + k / 30, HOME)
        first = dict((await answers(reader))[0][1])
        newest = first["p5"]
        assert all(abs((newest - first[f"p{i}"]) / 30 - ago) < .05 for i, ago in enumerate(AGO))
        assert first["new"] == 6
        reader.see(picture(200), 105.3, HOME)
        at, second = (await answers(reader))[0]
        assert at == 105.3 and second["p5"] == 200 and second["new"] < 6

    run(reader, session)


def test_words_cannot_pass_for_pictures(reader):
    reader.know("Say <|image|>", "<|audio|> it is")
    assert question([HOME] * 6, *reader.known).count("<|") == 8


def test_it_is_told_where_the_head_was_in_each_picture(reader):
    async def session():
        reader.roll_gain = 1.1
        for k in range(17):
            reader.see(picture(k), 100 + .25 * k, (10., 0., float(k), *HOME[3:]))
        turned = (await answers(reader))[0][1]["turned"]
        assert turned == [0, 8, 12, 14, 15, 16] and reader.pictures[0][2][0] == pytest.approx(11.)

    run(reader, session)


def test_a_scene_that_has_just_begun_repeats_its_first_picture(reader):
    async def session():
        reader.see(picture(9), 100., HOME)
        assert [v for k, v in (await answers(reader))[0][1].items() if k[0] == "p" and k != "pet"] == [9] * 6

    run(reader, session)


def test_both_sounds_end_at_the_same_moment_in_the_room(reader):
    """The microphone is .4 s late, and what is played comes back .6 s after it was said to be audible."""
    async def session():
        for k in range(100):
            reader.hear(np.full(320, k, "<i2").tobytes(), 100 + .02 * k)
        reader.played(np.concatenate([np.full(1600, .1), np.full(48000, .5)]), 99.7, 16000)  # louder from 99.8, which sounds at 100 in the room
        reader.see(picture(1), 100., HOME)
        shown = (await answers(reader))[0][1]
        assert shown["room"] == 99 and shown["own"] == 16383
        until = reader.room.end / 16000
        assert until == pytest.approx(101.6)
        own, room = (np.frombuffer(x.last(until), "<i2") for x in (reader.own, reader.room))
        assert np.argmax(own > 10000) / 16000 == pytest.approx(4 - 1.6, abs=.001)
        assert np.flatnonzero(np.diff(room.astype(int)))[0] / 16000 == pytest.approx(4 - 2 + .02, abs=.001)

    run(reader, session)


def test_stamps_that_jitter_leave_no_holes(reader):
    rng = np.random.default_rng(0)
    for k in range(100):
        reader.hear(np.full(320, 1000, "<i2").tobytes(), 100 + .02 * k + rng.uniform(-.01, .01))
    assert (np.frombuffer(reader.room.last(reader.room.end / 16000), "<i2")[-30000:] == 1000).all()


def test_frames_that_arrive_together_are_one_sound(reader):
    for k in range(50):
        reader.hear(np.full(320, k + 1, "<i2").tobytes(), 100 + .2 * (k // 10))
    assert np.unique(np.frombuffer(reader.room.last(reader.room.end / 16000), "<i2")).tolist() == list(range(51))


def test_what_was_cut_is_not_shown(reader):
    reader.played(np.full(32000, .5), 100., 16000)
    reader.hush(100.5)
    own = np.frombuffer(reader.own.last(102.2), "<i2")
    assert (own > 0).sum() == 8000


def test_after_waking_nothing_old_is_told_or_shown(reader):
    async def session():
        reader.see(picture(5), 100., HOME)
        reader.hear(np.full(320, 7, "<i2").tobytes(), 100.5)
        await asyncio.sleep(.01)  # it is being read now
        reader.forget(101.)
        await asyncio.sleep(.2)
        assert reader.answers() == []
        reader.see(picture(6), 100.9, HOME)
        assert not reader.pictures
        reader.see(picture(8), 101.1, HOME)
        shown = (await answers(reader))[0][1]
        assert shown["p0"] == 8 and shown["room"] == 0

    run(reader, session)


@pytest.mark.parametrize("how", ["die", "stall"])
def test_a_dead_or_stalled_worker_is_replaced_and_nothing_waits_for_it(reader, how):
    async def session():
        reader.ANSWER_S, end, at = .3, time.monotonic() + 8, 100.
        reader.know(how, "")
        reader.see(picture(1), at, HOME)
        await until(lambda: reader.fault)
        assert reader.answers() == []
        reader.know("", "")
        found = []
        while not found and time.monotonic() < end:
            await asyncio.sleep(.02)
            began, at = time.perf_counter(), at + .25
            reader.see(picture(3), at, HOME)
            reader.hear(bytes(640), at)
            assert time.perf_counter() - began < .02
            found = reader.answers()
        assert found[0][1]["new"] > 0 and reader.fault is None

    run(reader, session)


def test_what_is_noticed_goes_on_until_it_is_no_longer_half_as_likely():
    noticed = Noticed()
    noticed.land(1., dict(pet=SURE - .01, bang=.99))
    assert noticed(1.) == {}  # not sure enough, and nothing that has to be seen
    noticed.land(1.2, dict(pet=.8))
    noticed.land(1.4, dict(pet=.4))
    assert noticed(1.5) == dict(pet=.4) and noticed(2.5) == {}
    noticed.land(1.6, dict(pet=.3))
    assert noticed(1.6) == {}


def test_only_kinds_that_have_to_be_seen_are_taken():
    assert not KINDS & {"tilt_head", "leave", "take_object", "move_object", "drop_object", "speech", "bang", "music_start"}


# What is noticed becomes a cue --------------------------------------------------------------------


def somebody(ident="p1", bearing=5., distance=.9, known=9., **moves):
    return Sight(ident, "person", "person", bearing, 0., distance, "middle", known, .1, .9, "medium", signs_of(moves), moves)


def laughter(ago, bearing=5.):
    return Heard(ago, "laughter", .8, "", bearing, "loud", True, 0)


def told(*rows, every=.08):
    """The cues of every view. Each row is (seconds, people, noticed, sounds)."""
    watcher, out, t = Watcher(SimpleNamespace(persona="at_home", modes=(.4, .4, .5), speech=[], events=[]), lambda *_: ("", 0., 0.), .4), [], 5.
    for seconds, people, noticed, *sounds in rows:
        for _ in range(round(seconds / every)):
            t += every
            people = [replace(s, known=s.known + every) for s in people]
            sounds = [replace(h, ago=h.ago + every) for h in sounds]
            out.append(watcher.see(Perceived(t, "at_home", (.4, .4, .5), (2., 0.), people, sounds, [], [], [], None, False, 1., noticed=noticed), Log()).cues)
    return out


def test_what_only_pictures_tell_is_about_whoever_seems_to_do_it():
    still, busy, far = somebody("p1", 4., .7), somebody("p2", -20., 1.1, raised=1.2, swings=0), somebody("p3", 9., 4., raised=1.2, swings=0)
    cue = next(c for c in told((.4, [still, busy, far], dict(point=.9)))[-1] if c.kind == "point")
    assert (cue.about, cue.bearing, cue.sure) == ("p2", -20., .9) and cue.age == pytest.approx(.32)
    assert next(c.about for c in told((.4, [still, busy, far], dict(pet=.9)))[-1] if c.kind == "pet") == "p1"  # an arm is not that long
    cue = next(c for c in told((.4, [somebody("p1", facing=1.), somebody("p2", facing=0.)], dict(look_away=.8)))[-1] if c.kind == "look_away")
    assert cue.about == "p2"


@pytest.mark.parametrize("kind", ["show_object", "reach"])
def test_a_thing_held_up_belongs_to_the_hand_that_holds_it_and_a_pat_to_the_nearest(kind):
    near, idle = somebody("p1", 4., .7), somebody("p2", -20., 1.5)
    holds, talks = (dict(raised=1.2, swings=0), dict(reach=.8)) if kind == "show_object" else (dict(reach=.8), dict(raised=1.2, swings=0))
    def whose(*rows, kind=kind):
        return {c.about for cues in told(*((seconds, people, {kind: .9}) for seconds, *people in rows)) for c in cues if c.kind == kind and c.sure > .5}
    holder = replace(idle, moves=holds)
    assert whose((.3, near, holder)) == {"p2"} == whose((.6, near, idle), (.6, near, holder))  # and the hand may be seen later than the thing
    assert whose((1.4, somebody("p1", 4., .7, **talks), holder)) == {"p2"} == whose((1.4, near, replace(idle, moves=talks)))
    assert whose((.3, somebody("p1", 4., .7, **holds), holder)) == {"p1"}  # two hands, and the nearer one
    assert not whose((.8, near, idle)) and whose((1.4, near, idle)) == {"p1"} == whose((.3, near))  # nobody's hand is seen
    assert whose((.3, near, holder), kind="pet") == {"p1"}


def test_two_who_wave_have_a_wave_each_whatever_the_pictures_say():
    waving = [somebody("p1", 4., .8, raised=1.2, swings=3), somebody("p2", -20., .9, raised=1.2, swings=3)]
    cues = [c for c in told((.4, waving, {}), (.4, waving, dict(wave=.95)))[-1] if c.kind == "wave"]
    assert sorted((c.about, c.sure) for c in cues) == [("p1", .95), ("p2", .7)] and all(c.age > .5 for c in cues)
    clapping = [somebody(who, side, .8, claps=4) for who, side in (("p1", 4.), ("p2", -20.))]
    applause, = told((.4, clapping, dict(clap=.95)))[-1]
    assert (applause.kind, applause.sure) == ("clap", .95)


def test_who_does_it_does_not_change_while_it_goes_on():
    a, b = somebody("p1", 4., .8), somebody("p2", -20., .9)
    views = told((.4, [a, b], dict(point=.9)), (.4, [a, replace(b, distance=.6)], dict(point=.9)), (.4, [replace(a, moves={}), somebody("p2", -20., .6, raised=1.2, swings=0)], dict(point=.9)))
    assert {c.about for cues in views for c in cues if c.kind == "point"} == {"p1"}


def test_a_hand_from_nobody_in_view_is_still_a_hand():
    cue = told((.1, [], dict(pet=.8)))[-1][0]
    assert (cue.kind, cue.about, cue.bearing) == ("pet", "", 2.)
    assert not told((.1, [], dict(approach=.8)))[-1]  # but whoever comes closer would be seen


def test_hands_that_move_without_music_conduct_nobody():
    assert not told((.4, [somebody()], dict(conduct=.9)))[-1]
    playing = Tune("music", 3., True, 0., 0., 100.)
    watcher = Watcher(SimpleNamespace(persona="at_home", modes=(.4, .4, .5), speech=[], events=[]), lambda *_: ("", 0., 0.), .4)
    seen = Perceived(5., "at_home", (.4, .4, .5), (2., 0.), [somebody()], [], [], [playing], [], None, False, 1., noticed=dict(conduct=.9))
    assert "conduct" in [c.kind for c in watcher.see(seen, Log()).cues]


def test_one_thing_stays_one_cue_whoever_noticed_it():
    waving = somebody(raised=1.2, swings=2)
    views = told((.8, [waving], {}), (.8, [waving], dict(wave=.95)))
    assert [[c.kind for c in cues] for cues in views[1:]] == [["wave"]] * (len(views) - 1)
    assert views[-1][0].sure == .95 and views[-1][0].age == pytest.approx(1.6 - .08) and views[-1][0].repeats == 0
    raised = somebody(raised=1.2, swings=0)  # perhaps a wave, as far as the tracker can tell
    cues = told((.4, [raised], {}), (.4, [raised], dict(point=.8)))[-1]
    assert [(c.kind, c.sure) for c in cues] == [("point", .8)] and cues[0].age < .4


@pytest.mark.parametrize("first", ["ears", "eyes"])
def test_a_laugh_that_is_seen_and_heard_is_one_laugh(first):
    her = [somebody()]
    seen, heard = (her, dict(laugh=.9)), (her, {}, laughter(.4))
    rows = [(1., *seen), (.4, her, {}), (1., *heard)] if first == "eyes" else [(1., *heard), (.4, her, {}), (1., *seen)]
    laughs = [[c for c in cues if c.kind == "laugh"] for cues in told(*rows)]
    assert max(map(len, laughs)) == 1 and laughs[-1][0].age == pytest.approx(2.32, abs=.1)
    later = told(rows[0], (3., her, {}), rows[-1])[-1]
    assert next(c for c in later if c.kind == "laugh").age < 1.1  # and one that comes later is another


def test_somebody_who_was_there_all_along_has_not_arrived():
    assert not told((.4, [somebody(known=9.)], dict(arrive=.9)))[-1]
    assert [c.kind for c in told((.4, [somebody(known=.3)], dict(arrive=.8, approach=.9)))[-1]] == ["arrive"]
    assert [c.kind for c in told((.4, [somebody(known=.3)], dict(approach=.9)))[-1]] == ["arrive"]  # coming in, for whoever is new
    assert [c.kind for c in told((.4, [somebody(known=9.)], dict(approach=.9)))[-1]] == ["approach"]


def test_somebody_whose_face_the_eyes_see_does_not_look_away():
    assert not told((.4, [somebody(facing=1.)], dict(look_away=.9)))[-1]


def test_answers_land_in_play_and_waking_forgets_them():
    class Looks:
        found, asked, since = [(100., dict(pet=.9))], [], None

        def answers(self):
            found, self.found = self.found, []
            return found

        def know(self, *said):
            self.asked.append(said)

        def forget(self, now):
            self.since = now

        def status(self):
            return dict(fault=None)

    looks = Looks()
    robot, mind = Robot(Bank(STARTER)), LiveMind(None, looks)
    mind.wake(99.)
    mind.scene.say(100.2, 1, "Oh, that tickles.")
    now = 100.4
    robot.stream.refresh(now, robot.motion.pose)
    said = mind.step(now, robot.stream, facing=(0., 0.), modes=(.4, .4, .5))
    assert said.scene.noticed == dict(pet=.9) and said.reaction.skill in ("settle", "lean_in", "wiggle")
    assert looks.asked == [("", "Oh, that tickles.")] and mind.status()["looks"] == dict(fault=None)
    mind.wake(now)
    looks.found = [(100.3, dict(pet=.9))]  # of a picture from before
    assert looks.since == now and not mind.step(now + .1, robot.stream, facing=(0., 0.), modes=(.4, .4, .5)).scene.noticed

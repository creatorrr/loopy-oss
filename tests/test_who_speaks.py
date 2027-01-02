"""Who is speaking when the gallery of voices knows them: the voice, the lips and the microphones vote, and whoever is out of view is looked for.

A line from out of view must never go to whoever is in view, whatever one of the three says.
"""

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts import sound_direction
from loopy.judgment.facts import Perceived, Sight, Tune, Voice
from loopy.judgment.live import LiveScene
from loopy.judgment.log import Log
from loopy.judgment.meant import LOOPY, OTHERS
from loopy.judgment.watch import Reader
from loopy.judgment.whom import plainly
from loopy.motion.look_around import arrived, within
from loopy.sound.room import Hark
from tests.test_live_scene import AHEAD, MODES
from tests.test_live_visits import Crowd, Diarizer, Knows, company, visit
from tests.test_stream_body import YAW, bank, virtual  # noqa: F401

ADA, BEA = "D1-S1", "D1-S2"
SEES_DEG = 33.


class Voices:
    """The gallery of voices, which knows whose a turn is a little more than a second after it began."""

    def __init__(self, diarizer, **names):
        self.diarizer, self.names, self.gallery = diarizer, names, SimpleNamespace(profiles=dict.fromkeys(names.values()))

    def says(self, now):
        return [(voice, a, min(b, now - .5), self.names[voice.replace("-", "")] if now > min(b + .9, a + 1.3) else "") for voice, a, b in self.diarizer.spans if a < now - .5]


class Around(Crowd):
    """Eyes that see only who is before the head. ``mouths`` is how much somebody's lips move."""

    def __init__(self, head, mouths=(), **people):
        super().__init__(**people)
        self.head, self.mouths = head, dict(mouths)

    def look(self):
        super().look()
        number, at, yaw, people = self.picture
        self.picture = number, at, yaw, tuple(p for p in people if abs(p.bearing - self.head()) < SEES_DEG)


def lookout(p, told):
    """What turns the head to somebody who is looked for, without its camera."""
    return SimpleNamespace(within=lambda yaw, pitch: within(p.body.stream, yaw, pitch), there=lambda yaw, pitch: arrived(p.motion, yaw, pitch),
                           take=lambda since, done, **_: asyncio.get_running_loop().call_later(.3, done, object()), tell=lambda content, *_, **__: told.append(content))


async def says(p, v, words, voice, where, *, seconds=.8, array=None):
    """``array`` is the angle to the head that the microphones answer whatever the truth, as they do time and again."""
    now, line, said = time.monotonic(), f"u{time.monotonic()}", words.split()
    p.host.hub.diarization.spans.append((voice, now, now + seconds))
    v.ears.talking = True
    for i in range(round(seconds / .1)):
        await asyncio.sleep(.1)
        off = where - p.body._turned(time.monotonic() - sound_direction.LATE_S)[-1] if array is None else array
        p.policy.offer_direction(off + .4 * (i % 2), True)
        asyncio.get_running_loop().call_later(.4, lambda n: p.policy.offer_words(line, " ".join(said[:n]), p.host.clock()), max(1, round((i + 1) * .1 / seconds * len(said))))
    v.ears.talking = False


def the_two(bank, run, *, mouth=None, **places):  # noqa: F811
    """Bea sits before Loopy, a little to her left, and Ada stands where she can only be seen by turning there. Both are known by face and voice."""
    async def session():
        box = {}
        eyes = Around(lambda: box["p"].motion.pose.yaw if box else 0., **({} if mouth is None else dict(mouths={"p1": mouth})), p1=13., p2=places.get("ada", -62.))
        async with visit(bank, eyes, reader=Knows()) as (p, v):
            box["p"], told = p, []
            diarizer = p.host.hub.diarization = Diarizer()
            diarizer.voice = Voices(diarizer, D1S1="Ada", D1S2="Bea")
            p.policy.lookout = lookout(p, told)
            names = v.mind.judge.read.watcher.names
            await asyncio.sleep(1.5)
            v.mind.know("p1", "Bea")
            step = v.mind.scene.see

            def see(at, people):  # the pictures say how much their lips move
                step(at, [q if q.id not in eyes.mouths else replace(q, mouth=eyes.mouths[q.id]) for q in people])
                for q in people:
                    if q.id == "p2" and names.get("p2") and not names.called(names["p2"]):
                        v.mind.know("p2", "Ada")
            v.mind.scene.see = see
            await run(p, v, told)
    return session()


@pytest.mark.parametrize("words", ["Hey Loopy!", "Over here, by the harp!"])
@pytest.mark.parametrize("mouth", [None, .2, 1.4])
@pytest.mark.parametrize("array", [-25., 0.])  # what it says time and again, whatever the truth
def test_a_call_from_out_of_view_is_looked_for_though_somebody_else_is_there(bank, virtual, words, mouth, array):  # noqa: F811
    async def run(p, v, told):
        assert p.motion.pose.yaw > 5 and len(v.mind.here()) == 1
        await says(p, v, "Now the trumpet is asleep", BEA, 13., seconds=2.)
        await asyncio.sleep(2.)
        since = time.monotonic()
        await says(p, v, words, ADA, -62., array=array)
        await asyncio.sleep(6.)
        yaw = p.robot.since(since)[:, YAW]
        assert yaw.min() < -35, yaw[::25].round()
        assert v.mind.judge.read.watcher.names.called(v.mind.judge.whom.who) == "Ada" and "Ada" in str(told) and company(p)["following"] == "Ada"
        ballot = v.mind.status()["votes"][-1]
        assert ballot["voice"] == "Ada" and ballot["by"] == "out of view"
        assert v.mind.speaker(p.host.clock()) == "That is Ada speaking now, by the voice, out of your view, to your right."
        await says(p, v, "The walrus has slept since the regatta", BEA, 13., seconds=2.)
        await asyncio.sleep(1.5)
        assert v.mind.speaker(p.host.clock()) == "That is Bea speaking now, by the voice."
        assert v.mind.in_company(p.host.clock()) and not v.mind.in_company(p.host.clock() + 130.)  # as far as anybody knows
        lines = v.mind.judge.read.watcher.listener.lines
        lines[max(lines)].meant = replace(lines[max(lines)].meant, kind=OTHERS)
        assert not v.mind.speaker(p.host.clock())  # she need not know who says what they say to each other
        lines[max(lines)].meant = replace(lines[max(lines)].meant, kind=LOOPY)
        assert v.mind.speaker(p.host.clock()) and not v.mind.speaker(p.host.clock() + 130.)  # nor who has spoken two minutes ago

    virtual(the_two(bank, run, mouth=mouth))


def test_a_call_in_a_voice_that_nobody_knows_is_looked_for_as_well(bank, virtual):  # noqa: F811
    """She waits for the gallery of voices to tell, and does not wait for ever: a stranger has no name in it, and its worker may be gone."""
    async def run(p, v, told):
        p.host.hub.diarization.voice.names.update(D1S1="", D1S2="")
        await says(p, v, "Now the trumpet is asleep", BEA, 13., seconds=2.)
        await asyncio.sleep(2.)
        since = time.monotonic()
        await says(p, v, "Hey Loopy, over here!", ADA, -62.)
        await asyncio.sleep(3.)
        yaw = p.robot.since(since)[:, YAW]
        assert 1. < np.argmax(yaw < 0) * .02 < 3. and yaw.min() < -35, yaw[::25].round()

    virtual(the_two(bank, run))


def test_she_stays_with_whoever_she_has_turned_to_far_aside(bank, virtual):  # noqa: F811
    async def run(p, v, told):
        await says(p, v, "Hey Loopy, over here!", ADA, -75.)
        await asyncio.sleep(6.)
        assert company(p)["following"] == "Ada" and p.motion.pose.yaw < -40
        await asyncio.sleep(6.)
        assert company(p)["following"] == "Ada" and p.motion.pose.yaw < -40  # and not only for the first look

    virtual(the_two(bank, run, ada=-75.))


def test_not_everything_that_is_said_to_her_from_out_of_view_is_a_call(bank, virtual):  # noqa: F811
    async def run(p, v, told):
        await says(p, v, "Can you see the geese on my roof?", ADA, -62., seconds=1.6)
        for _ in range(30):
            await asyncio.sleep(.1)
            if call := v.mind.unseen(p.host.clock()):
                break
        assert call[2:] == ("Ada", False)
        await asyncio.sleep(2.)
        assert not told  # she may glance there, and searches for nobody

    virtual(the_two(bank, run))


def test_whoever_is_in_view_is_not_looked_for_elsewhere_wherever_the_microphones_put_them(bank, virtual):  # noqa: F811
    """The microphones may put whoever speaks somewhere else. Nobody is there, so she stays."""
    async def run(p, v, told):
        since = time.monotonic()
        for array in (-25., -58., -80., 0.):
            await says(p, v, "Loopy, tell me more about the walrus", BEA, 13., seconds=1.6, array=array)
            await asyncio.sleep(2.5)
        assert not told and abs(p.robot.since(since)[:, YAW] - 13).max() < 16 and company(p)["following"] == "Bea"
        assert not v.mind.speaker(p.host.clock())  # nobody else is about, so there is nothing to tell

    virtual(the_two(bank, run, mouth=.2))  # though her lips could not be read


@pytest.mark.parametrize("asker, who, words", [(ADA, "speaker", "Can you look for me behind the harp"), (BEA, "other", "Look at her kite please"), (BEA, "named", "Look at Ada again please")])
def test_follow_goes_to_whoever_is_meant_also_out_of_view(bank, virtual, asker, who, words):  # noqa: F811
    async def run(p, v, told):
        p.policy.lookout, eyes = None, p.policy.lookout
        await says(p, v, "Well I think my trumpet begins to rust", ADA, -62., seconds=2., array=-25.)  # she has been heard before
        await asyncio.sleep(3.)
        await says(p, v, words, asker, 13. if asker == BEA else -62., seconds=1.6)
        await asyncio.sleep(1.5)
        p.policy.lookout = eyes
        said = p.policy.follow(who, "Ada" if who == "named" else "")
        assert said["status"] == "set" and ("to her right" in said["result"] or "with Ada" in said["result"]), said  # or she has found her meanwhile
        await asyncio.sleep(5.)
        assert company(p)["following"] == "Ada" and p.motion.pose.yaw < -30, p.robot.since(time.monotonic() - 6.)[::25, YAW].round()

    virtual(the_two(bank, run))


@pytest.mark.parametrize("who, name", [("named", "Ada"), ("other", "")])
def test_somebody_who_was_not_found_is_looked_for_again_whenever_she_is_asked(bank, virtual, who, name):  # noqa: F811
    """Each time, and not only the first. She says that she turns there, so she has to."""
    async def run(p, v, told):
        await says(p, v, "Well I think my trumpet begins to rust", ADA, -62., seconds=2.)
        await asyncio.sleep(4.)
        for _ in range(2):
            since = time.monotonic()
            said = p.policy.follow(who, name)
            assert said["status"] == "set" and "turns to where" in said["result"], said
            assert "turns to where" in p.policy.follow(who, name)["result"]  # she is on her way
            await asyncio.sleep(9.)
            assert p.robot.since(since)[:, YAW].min() < -40, said

    virtual(the_two(bank, run, ada=170.))  # she has gone


def test_the_other_one_of_two_who_are_here_is_nobody_from_outside(bank, virtual):  # noqa: F811
    async def run(p, v, told):
        await says(p, v, "Watch the other kite please", BEA, 13., seconds=1.6)
        watcher = v.mind.judge.read.watcher
        watcher.unseen["Cid"] = watcher.t, -80.
        assert len(v.mind.here()) == 2 and v.mind.out_of_view(p.host.clock(), "named", "Cid")[1] == -80.
        assert "out of view" not in p.policy.follow("other")["result"] and not told

    virtual(the_two(bank, run, ada=-14.))


def test_from_where_she_was_told_to_look_she_comes_back_when_she_is_called_and_not_for_every_word(bank, virtual):  # noqa: F811
    """Her name alone brings her back, and the line after the request does not."""
    async def run(p, v, told):
        async def there():
            assert p.ask(movement="look_right", degrees=75, endpoint="hold")["status"] == "accepted"
            await p.until(lambda: p.body.staying, 8.)
            await asyncio.sleep(.5)

        p.policy.lookout.turned = lambda *_, **__: None
        await says(p, v, "Now the trumpet is asleep", BEA, 13., seconds=2.)
        await there()
        await says(p, v, "And which colour would you give a goose then", BEA, 13., seconds=2.)
        await asyncio.sleep(3.)
        assert p.body.staying and p.motion.pose.yaw < -40
        await says(p, v, "Hey Loopy", BEA, 13., seconds=.8)
        await asyncio.sleep(3.)
        assert not p.body.staying and abs(p.motion.pose.yaw - 13.) < 12, p.motion.pose

        await there()
        assert p.policy.follow("speaker")["status"] == "set"  # "look at me", from somebody whom she does not see now
        await asyncio.sleep(3.)
        assert not p.body.staying and abs(p.motion.pose.yaw - 13.) < 12, p.motion.pose

    virtual(the_two(bank, run, ada=170.))


def test_whoever_takes_a_name_back_is_not_looked_for_under_it(bank, virtual):  # noqa: F811
    """The face has another name from then on, and the voice still sounds like the old one. Nobody by that name is to be looked for elsewhere."""
    async def run(p, v, told):
        await says(p, v, "I am not Bea by the way", BEA, 13., seconds=1.6)
        await asyncio.sleep(1.5)
        assert v.mind.judge.read.watcher.ballots
        p.host.hub.diarization.voice.names["D1S2"] = ""  # what the gallery of voices says from now on
        p.body.forget_names()
        v.mind.introduce("p1", "Tom")
        assert not v.mind.judge.read.watcher.ballots and not v.mind.speaker(p.host.clock())
        since = time.monotonic()
        await says(p, v, "I am Tom and he is my tailor", BEA, 13., seconds=2., array=-25.)
        await asyncio.sleep(3.)
        assert not told and abs(p.robot.since(since)[:, YAW] - 13).max() < 16 and company(p)["following"] == "Tom"

    virtual(the_two(bank, run))


def test_whoever_spoke_before_is_not_told_of_as_speaking_now(bank, virtual):  # noqa: F811
    """The note on who speaks may come late. By then somebody else has begun, and it must not give them that name."""
    async def run(p, v, told):
        p.host.hub.diarization.voice.names["D1S3"] = ""  # a guest beside her
        await says(p, v, "Look how the harbour master waves his hat", BEA, 13., seconds=1.8)
        await asyncio.sleep(1.5)
        v.mind.judge.read.watcher.unseen["Ada"] = v.mind.judge.read.watcher.t, -62.
        assert v.mind.speaker(p.host.clock()) == "That is Bea speaking now, by the voice."
        guest = asyncio.create_task(says(p, v, "Is the goose on the roof mine Loopy", "D1-S3", 13., seconds=1.8))
        await asyncio.sleep(1.2)
        assert not v.mind.speaker(p.host.clock())
        await guest
        await asyncio.sleep(1.5)
        assert not v.mind.speaker(p.host.clock())

    virtual(the_two(bank, run))


@pytest.mark.parametrize("ada", [-62., -14.])
def test_whoever_has_their_name_back_is_found_by_it_before_the_judgment_knows(bank, virtual, ada):  # noqa: F811
    """The keepsake may have a name back while her judgment doesn't know it yet, and a look for them by that name must work at once."""
    async def run(p, v, told):
        p.host.keepsake = SimpleNamespace(people=[SimpleNamespace(name="Cid", seen=p.host.clock(), yaw=13.), SimpleNamespace(name="Ada", seen=p.host.clock() - 9., yaw=ada)],
                                          named=lambda now: (), numbered=lambda now: (), hides=lambda now, box, name="": name != "Bea")  # nobody has told her judgment yet
        v.mind.know = lambda *_: None
        p.body.forget_names()
        since = time.monotonic()
        assert not v.mind.judge.read.watcher.names.goes_by("Ada")
        said = p.policy.follow("named", "ada")
        assert said["status"] == "set" and ("to her right" in said["result"] if ada < -40 else "She is with" in said["result"]), said
        assert p.policy.follow("named", "Hugo")["status"] == "rejected"
        await asyncio.sleep(5.)
        assert p.robot.since(since)[:, YAW].min() < max(ada + 8, -40.), said
        p.host.keepsake = None

    virtual(the_two(bank, run, ada=ada))


@pytest.mark.parametrize("skill", ["look", "copy_head", "copy_rhythm"])
def test_whoever_her_judgment_knows_by_name_can_be_asked_for_in_a_movement(bank, virtual, skill):  # noqa: F811
    """Not only ``follow_person`` has to find somebody by name, but every movement that is about a person."""
    async def run(p, v, told):
        step = dict(skill=skill, target="person", for_s=2)
        await asyncio.sleep(1.)
        assert p.perform(dict(step, name="ada"))["status"] != "rejected" == p.perform(dict(step, name="Hugo"))["status"] and p.body.whom == {"ada": "p2"}
        await asyncio.sleep(1.5)
        assert skill != "look" or p.motion.pose.yaw == pytest.approx(-14, abs=5)
        p.body.forget_names()
        v.mind.know = lambda *_: None
        assert p.perform(dict(step, name="Ada"))["status"] == "rejected"  # she has said that she isn't
        p.host.keepsake = SimpleNamespace(people=[SimpleNamespace(name="Ada", seen=p.host.clock(), yaw=-14.)], named=lambda now: (), numbered=lambda now: (), hides=lambda *_: True)
        mind, p.body.mind = p.body.mind, None  # and with her judgment broken there is still the keepsake
        assert p.body._person("Ada") == "p2"
        p.body.mind, p.host.keepsake = mind, None

    virtual(the_two(bank, run, ada=-14.))


def test_a_movement_about_somebody_out_of_view_is_refused_with_the_way_to_them(bank, virtual):  # noqa: F811
    async def run(p, v, told):
        who = "Ada"
        step = dict(skill="copy_head", target="person", name=who, for_s=2)
        assert p.perform(step)["result"] == f"Loopy cannot find {who}. Nothing queued."  # she has not met her yet
        await says(p, v, "Well I think the anchor has a rash", ADA, -45., seconds=1.6)
        await asyncio.sleep(6.)
        p.policy.follow("named", "Bea")
        await asyncio.sleep(6.)
        assert p.perform(step)["result"] == f"Loopy cannot find {who}, who is out of view. Call follow_person for that name first, and this once she looks at them. Nothing queued."
        assert p.policy.follow("named", who)["status"] == "set"
        await asyncio.sleep(6.)
        assert p.perform(step)["status"] != "rejected"

    virtual(the_two(bank, run, ada=-45.))


def test_a_promise_to_look_at_somebody_holds_also_if_she_does_not_see_them_any_more(bank, virtual):  # noqa: F811
    async def run(p, v, told):
        p.policy.follow("named", "Ada")
        await says(p, v, "Well I think the anchor has a rash", ADA, -45., seconds=1.6)
        await asyncio.sleep(5.)
        p.policy.lookout = None  # nobody turns there only because somebody has spoken
        await says(p, v, "How was your day today", BEA, 13., seconds=1.6)
        p.policy.follow("named", "Bea")
        await asyncio.sleep(9.)
        await says(p, v, "I wave and wave and you never turn to me", ADA, -45., seconds=1.6)
        p.policy.follow("by_itself")
        await asyncio.sleep(1.5)
        assert p.motion.pose.yaw > 0 and "Ada" not in [called for _, called, *_ in v.mind.here()]
        p.say("I’m", "facing", "you", "right", "now.")
        await asyncio.sleep(3.5)
        assert p.motion.pose.yaw < -30 and v.mind.promised(p.host.clock()) == "You're looking at Ada now, as you said."

    virtual(the_two(bank, run, ada=-45.))


@pytest.mark.parametrize("heard", [("Buzz off, Loopy",), ("Buzz off", "off, Loopy", "off, Loopy", "Buzz off, Loopy")])
def test_told_to_get_lost_she_turns_to_the_other_one_though_she_does_not_see_them_just_now(bank, virtual, heard):  # noqa: F811
    """She sees only whoever is before her. And the transcript may lose the word for a moment, which makes no long sulk of it."""
    async def run(p, v, told):
        await says(p, v, "How was your day today", BEA, 13., seconds=1.6)
        await asyncio.sleep(3.)
        p.policy.follow("named", "Ada")
        await asyncio.sleep(6.)
        p.policy.follow("by_itself")
        await says(p, v, "Well I think the anchor has a rash", ADA, -45., seconds=1.6)
        await asyncio.sleep(4.)
        assert p.motion.pose.yaw < -30
        since, line = time.monotonic(), "rude"
        v.mind.reader.KNOWN = v.mind.reader.KNOWN | {"off, Loopy": "scold"}
        p.host.hub.diarization.spans.append((ADA, since, since + 1.))
        v.ears.talking = True
        for words in heard:
            for _ in range(3):
                await asyncio.sleep(.1)
                p.policy.offer_direction(-45. - p.motion.pose.yaw, True)
            p.policy.offer_words(line, words, p.host.clock())
        v.ears.talking = False
        await asyncio.sleep(13.)
        t, yaw = np.array(p.robot.times) - since, np.array(p.robot.rows)[:, YAW]
        away = t[(t > 1.) & (yaw > -20)]
        assert 6. < np.ptp(away) < 9. and np.median(yaw[(t > away[0] + 1.5) & (t < away[-1] - 1)]) == pytest.approx(13, abs=4), (away[[0, -1]], yaw[t > 0][::25].round())
        assert np.median(yaw[-50:]) < -30  # and back to her

    virtual(the_two(bank, run, ada=-45.))


# The vote itself


def ballot(name, mouth, where, *, here=(("p1", -9., "Ada"),), music=()):
    """Who has said a line of three seconds, by the gallery, their lips (of the first who is ``here``) and the microphones."""
    reader, log = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)), Log()
    watcher, watcher_cues = reader.watcher, []
    watcher.enrolled = ("Ada", "Bea")
    for t in np.arange(1., 6., .08):
        sights = [Sight(i, "person", "person", b, 20., .7, "middle", t, .45, .9, "medium", moves=dict(facing=1., **(dict(mouth=mouth) if mouth is not None and k == 0 else {})))
                  for k, (i, b, _) in enumerate(here)]
        said = [Voice("voice 1", "and so on", round(t - 2., 2), 0., where, "", "", False, where, voice="D1-S1", name=name if t > 3.3 else "", ears=where, ahead=where is not None and abs(where) < 9)] if t > 2. else []
        context, _ = reader(Perceived(round(float(t), 2), "at_home", MODES, AHEAD, sights, [], said, list(music), [], None, False, 0.), log)
        for i, _, called in here:
            if called and i in watcher.names:
                watcher.names.recognise(i, called)
        watcher_cues += [(c.kind, c.about) for c in context.cues if t > 5.]
    why = [*watcher.listener.lines.values()][-1].meant.why
    return [*watcher.ballots.values()][-1]["by"] if watcher.ballots else None, watcher_cues, why


@pytest.mark.parametrize("name, mouth, where, by", [
    ("Ada", 1.4, -9., "Ada"), ("Bea", .2, -70., "out of view"),  # all agree
    ("Ada", .2, -9., "Ada"), ("Ada", 1.4, -70., "Ada"), ("Bea", .2, -9., "out of view"), ("Bea", 1.4, -70., "out of view"),  # one says otherwise
    ("Bea", 1.4, -9., "Ada"), ("Ada", .2, -70., "Ada"),  # and so does the voice alone, against the two others. But her face is there as well
    ("Bea", 1.4, -4., "out of view"),  # and "straight ahead" is what the array says of much that is not
    ("Ada", None, None, "Ada"), ("Bea", None, None, "out of view"),  # nobody but the gallery knows
    (None, 1.4, -9., "Ada"), (None, .2, -9., "out of view"), (None, .2, -70., "out of view")])  # a stranger
def test_none_of_the_three_clues_outvotes_the_two_others(name, mouth, where, by):
    assert ballot(name, mouth, where)[0] == by


def test_who_is_known_to_be_about_though_out_of_view_is_company_and_no_television():
    assert "alone" in ballot("Ada", None, -9.)[2] and "alone" not in ballot("Bea", None, -70.)[2]  # then what Ada says may be for Bea
    assert "nobody" in ballot(None, None, 20.)[2] and "nobody" not in ballot("Bea", None, 20.)[2]


@pytest.mark.parametrize("words, wants", [("Look for me behind the harp", True), ("Can you find me?", True), ("I'm right here, up the mast!", True), ("Don't look for me", False), ("He is over there", False)])
def test_look_for_me_wants_her_eyes(words, wants):
    assert (plainly(words, "") == "call") == wants


def test_a_name_that_was_sure_of_a_line_is_not_taken_back_by_a_doubt():
    scene = LiveScene()
    scene.wake(100.)
    for t in np.arange(101., 104.5, .02):
        scene.room([Hark(t, -25., .9, 0.)], True)
        if round(t * 50) % 4 == 0 and t > 101.6:
            scene.speaks([("D1-S1", 101., t - .5)], [("D1-S1", 101., t - .5, "Ada" if 102.4 < t < 103. else "")])
        names = [v.name for v in scene.at(t, AHEAD, MODES).voices]
    assert names == ["Ada"]


def test_a_voice_goes_to_the_right_one_of_two_and_to_somebody_whose_face_nobody_knows_yet():
    both = (("p1", 14., "Ada"), ("p2", -14., "Bea"))
    for name in ("Ada", "Bea"):
        for where in (14., -14., 0.):  # which is off by as much as they sit apart
            assert ballot(name, None, where, here=both)[0] == name
    assert ballot("Ada", None, -9., here=(("p1", -9., ""),))[0] == "somebody"
    assert ballot("Ada", None, -9., here=(("p1", -9., "Bea"),))[0] == "out of view"


@pytest.mark.parametrize("bearing, theirs", [(-4., True), (30., False)])
def test_a_face_that_was_lost_for_a_moment_is_still_theirs_where_they_were(bearing, theirs):
    """The eyes give it a new number, and its name comes two seconds later. A stranger somewhere else is not them."""
    watcher = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)).watcher
    for t in np.arange(1., 4., .08):
        ident, at = ("p1", -9.) if t < 2.9 else ("p2", bearing)
        said = [Voice("voice 1", "and so on", round(t - 2., 2), 0., None, "", "", False, voice="D1-S1", name="Ada" if t > 3.3 else "")] if t > 2. else []
        them = Sight(ident, "person", "person", at, 20., .7, "middle", t - 1. if t < 2.9 else t - 2.9, .1, .9, "medium", moves=dict(facing=1.))
        watcher.see(Perceived(round(float(t), 2), "at_home", MODES, AHEAD, [them], [], said, [], [], None, False, 0.), Log())
        if t < 2.9:
            watcher.names.recognise("p1", "Ada")
        elif bearing > 0:
            watcher.names["p2"] = "p2"
    assert ([*watcher.ballots.values()][-1]["by"] != "out of view") == theirs


def test_she_looks_where_somebody_was_last_and_not_only_past_the_edge_on_that_side():
    watcher = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)).watcher
    cues, voices = [], watcher._voices
    watcher._voices = lambda *args: cues.append(voices(*args)) or cues[-1]
    for t in np.arange(1., 14., .08):
        near = Sight("p1", "person", "person", -9., 20., .7, "middle", t, .1, .9, "medium", moves=dict(facing=1.))
        gone = Sight("p2", "person", "person", -52., 20., .7, "right", t, .1 if t < 3. else t - 3., .9, "medium", moves=dict(facing=1.))
        said = [Voice("voice 1", "and so on", round(t - 12., 2), 0., -35., "", "", False, -35., voice="D1-S1", name="Ada", ears=-35.)] if t > 12. else []
        watcher.see(Perceived(round(float(t), 2), "at_home", MODES, AHEAD, [near, gone], [], said, [], [], None, False, 0.), Log())
        for i, called in ("p1", "Bea"), ("p2", "Ada"):
            watcher.names.recognise(i, called)
    assert [c.bearing for c in cues[-1]] == [pytest.approx(-52., abs=2.)]


def test_nobody_votes_without_the_gallery_of_voices_or_on_a_singer():
    assert ballot("", 1.4, -70.)[0] is None
    song = Tune("music", 9., True, 0., -30., 110)
    assert ballot(None, None, -70., music=[song])[0] is None and ballot("Bea", None, -70., music=[song])[0] == "out of view"

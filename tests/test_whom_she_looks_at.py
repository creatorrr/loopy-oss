"""Whom she looks at, and what she believes about whoever is there: two people at the desk, a showing that is over, a mood that gives way."""

from types import SimpleNamespace

import numpy as np
import pytest

from loopy.judgment.facts import Perceived, Sight
from loopy.judgment.feel import LEAST_LOST_S, Feelings
from loopy.judgment.meaning import Meanings, Reading
from loopy.judgment.meant import LOOPY, OTHERS, UNCLEAR, WITH_ONE_S, Listener, Meant
from loopy.judgment.rules import Context, Cue, Doing, Then, react
from loopy.judgment.watch import GAMES, LOST
from loopy.judgment.whom import Whom, plainly
from loopy.judgment.with_whom import Names
from tests.test_live_mind import EAR_S, START, Room
from tests.test_live_scene import person as seen_person

ADA, BRUNO = "p1", "p2"


def showing(others_until, until=400., every=6.):
    """Ada shows her to Bruno and then goes on talking with her. Bruno is about until ``others_until``. Returns when it was still a showing."""
    ears, there = Listener(), []
    ears.hear(0, 0., 1.5, "Loopy, meet Bruno.", voice="a", who=ADA, looks=1., others=True, seen=True)
    for n in range(1, round(until / every)):
        t = n * every
        ears.says(t - 3., t - 1.5, "The fog hums here, you know.")
        ears.hear(n, t, t + 1.5, "What does the fog hum, Loopy?", voice="a", who=ADA, looks=1., others=t < others_until, seen=True)
        there.append((t + 2., ears.shown(t + 2.)))
    return [t for t, shown in there if shown]


def test_a_showing_is_over_a_minute_after_the_others_have_gone():
    assert WITH_ONE_S - 8. < showing(0.)[-1] <= WITH_ONE_S + 8.
    assert 100. + WITH_ONE_S - 14. < showing(100.)[-1] < 100. + WITH_ONE_S + 8.
    assert showing(400.)[-1] > 390.  # and with company it goes on as long as somebody speaks to her


@pytest.mark.parametrize("words", ["Row a lap for the crew, Loopy.", "Sing to them about the barrel, Loopy."])  # the second shows her off again, for three minutes
def test_faces_on_a_screen_are_company(words):
    ears = Listener()
    ears.hear(0, 0., 1.5, "Loopy, say hi to my friends.", voice="a", who=ADA, looks=1., others=True, seen=True)
    for t in range(5, 170, 5):
        assert ears.shown(float(t), faces=True)
        ears.hear(t, float(t), t + 1., words, voice="a", who=ADA, looks=1., seen=True)
    assert ears.shown(170.) and not ears.shown(171. + WITH_ONE_S)


def with_ada(**more):
    """She has just been asked something by Ada, and has begun to answer."""
    whom = Whom()
    assert whom.hears(1.2, 0., ADA, quiet=0., words="would you eat a tuba", meant=LOOPY) and whom.who == ADA
    whom.spoke_at = more.get("spoke_at", -np.inf)
    return whom


@pytest.mark.parametrize("meant, hers, spoke_at, goes", [
    (UNCLEAR, False, -np.inf, False),  # for Ada, by the quick decision, though the rules can't tell
    (OTHERS, False, -np.inf, False),
    (UNCLEAR, True, 6., False),  # nobody can place it, and she is just answering Ada
    (LOOPY, True, 6., True),  # but whoever speaks to her has her, also in the middle of that
    (UNCLEAR, True, 1.3, True)])  # but once its words are there it may be for her
def test_what_one_says_to_the_other_does_not_take_her_from_whom_she_talks_with(meant, hers, spoke_at, goes):
    whom = with_ada(spoke_at=spoke_at)
    for t in np.arange(6.5, 8.5, .1):
        whom.hears(t, 6., BRUNO, quiet=0., words="that needs more varnish", meant=meant, hers=hers)
    assert (whom.who == BRUNO) is goes


@pytest.mark.parametrize("meant, hers, felt", [(UNCLEAR, True, True), (LOOPY, True, True), (UNCLEAR, False, False), (OTHERS, True, False)])
def test_a_sharp_word_of_the_other_one_is_felt_unless_it_is_for_somebody_else(meant, hers, felt):
    """She winces at it, and stays with whom she talks with all the same."""
    whom = with_ada(spoke_at=6.)
    for t in np.arange(6.5, 8.5, .1):
        heeded = whom.hears(t, 6., BRUNO, quiet=0., act="scold", words="stop sulking at my trombone", meant=meant, hers=hers)
        assert not heeded or felt and (t > 7.4 or meant == LOOPY)
    assert heeded is felt and whom.who == (BRUNO if meant == LOOPY else ADA)


def test_a_talk_goes_on_from_her_answer():
    for spoke_at, stays in ((-np.inf, False), (9., True), (17., False)):  # what she said much later was no answer to Ada
        whom = with_ada(spoke_at=spoke_at)
        for t in np.arange(18., 21., .1):
            whom.hears(t, 18., BRUNO, quiet=0., words="that needs more varnish", meant=UNCLEAR, hers=False)
        assert (whom.who == ADA) is stays, spoke_at


def test_she_comes_back_when_it_turns_out_that_it_was_not_for_her():
    whom = with_ada()
    for t in np.arange(6.5, 9.5, .1):  # the quick decision is known a second after the last word
        whom.hears(t, 6., BRUNO, quiet=max(0., t - 8.5), words="well, that needs more varnish", meant=UNCLEAR)
    assert whom.who == BRUNO
    for t in np.arange(9.5, 10.5, .1):
        whom.hears(t, 6., BRUNO, quiet=t - 8.5, words="well, that needs more varnish", meant=UNCLEAR, hers=False)
    assert whom.who == ADA


def test_with_all_of_its_words_a_line_may_be_for_her_after_all_and_wavering_does_not_send_her_to_and_fro():
    """Once she has gone back to Ada, a later reading of Bruno's question can still bring her to him, but only once."""
    whom, went = with_ada(), []
    for t, meant, hers in [*((t, UNCLEAR, True) for t in np.arange(6.5, 9., .1)), *((t, UNCLEAR, False) for t in np.arange(9., 9.6, .1)), *((t, LOOPY, True) for t in np.arange(9.6, 10.2, .1)),
                           *((t, UNCLEAR if int(t * 10) % 2 else LOOPY, int(t * 10) % 2 == 0) for t in np.arange(10.2, 12., .1))]:
        whom.hears(t, 6., BRUNO, quiet=max(0., t - 11.), words="well, that needs more varnish, does it", meant=meant, hers=hers)
        went += [whom.who] if went[-1:] != [whom.who] else []
    assert went == [ADA, BRUNO, ADA, BRUNO]


def test_a_talk_that_is_over_holds_her_no_longer():
    whom = with_ada()
    for t in np.arange(20.5, 22.5, .1):
        whom.hears(t, 20., BRUNO, quiet=0., words="well now", meant=UNCLEAR, hers=False)
    assert whom.who == BRUNO


def test_whoever_has_just_spoken_to_her_is_not_given_up_while_she_turns_aside():
    whom = with_ada()
    whom.look(5., {ADA: 4.}, lambda who: 4.)
    assert whom.who == ADA
    whom.look(10., {ADA: 9.}, lambda who: 9.)
    assert whom.who == ""  # but she does not look for them for ever


@pytest.mark.parametrize("words, call", [("Why aren't you talking with me, captain?", True), ("Why don't you listen to me?", True), ("why won’t you pay attention to me", True),
                                         ("Why are you talking to me?", False), ("Why aren't you asleep? Stop talking at me", False), ("Don't look at me", False), ("Why don't you stop talking to me?", False), ("Why can't you quit listening to me", False)])
def test_whoever_misses_her_eyes_calls_her(words, call):
    assert (plainly(words, "ask") == "call") is call


def person(ident, bearing, ago=.1, known=30.):
    return Sight(ident, "person", "person", bearing, 5., 1., "middle" if ago < 1 else "out of view", known, ago, .9, "medium", moves=dict(facing=1.) if ago < 1 else {})


def test_she_goes_back_to_whom_she_talks_with_and_not_to_whoever_happens_to_be_in_view():
    """Ada has asked her something from far to the side. Her head has gone to Bruno since, and Ada is out of view."""
    room = Room()
    room.run(.1)
    watcher, log = room.mind.judge.read.watcher, room.mind.log
    def look(t, facing, *sights, **more):
        return watcher.see(Perceived(t, "at_home", (.4, .4, .5), facing, tuple(sights), (), more.get("voices", ()), (), (), None, False, 0., None, {}), log)
    for t in np.arange(1., 4., .08):
        look(float(t), (-45., 0.), person(ADA, -48.), person(BRUNO, -5.))
    watcher.whom.hears(4., 3., ADA, quiet=0., words="what is under the stage", meant=LOOPY)
    for t in np.arange(4., 11.5, .08):
        x = look(float(t), (-2., 0.), person(ADA, -48., ago=float(t) - 3.9), person(BRUNO, -5.))
    assert watcher.near == ADA and x.company == (ADA, -48.) and x.beside[0] == BRUNO
    for t in np.arange(11.5, 20., .08):
        x = look(float(t), (-2., 0.), person(BRUNO, -5.))
    assert watcher.near == BRUNO  # nobody has spoken to her from there for so long


def test_a_place_at_the_edge_of_the_picture_has_not_been_looked_at_in_vain():
    names = Names()
    for yaw, seconds, vain in ((-50., 3., 0.), (-22., 5., 0.), (-44., 3., 2.)):  # she sees Ada, turns aside so that Ada is at the edge, and then really looks and finds nobody
        for _ in range(round(seconds / .08)):
            t = names.t + .08
            names.look(t, [person(ADA, -50., known=t)] if yaw == -50. else [], yaw)
        assert abs(names.vain(ADA) - vain) < 1.1, yaw


class Two(Room):
    """Ada in front of her and Bruno far to the right, whose words begin with "B: "."""

    def __init__(self, **setting):
        super().__init__(bearing=5., **setting)
        see, toward = self.mind.scene.see, self.mind.scene.toward
        self.mind.scene.see = lambda at, people: see(at, [*people, seen_person(at, BRUNO, born=START, bearing=-40. + .1 * np.sin(37 * at))])
        self.mind.scene.toward = lambda now, heading, *a, **k: toward(now, -40. if any(x[3].startswith("b") and x[0] <= now - EAR_S < x[1] for x in self.lines) else heading, *a, **k)

    def bruno(self, words, seconds=2.):
        self.lines.append([self.now, self.now + seconds, words, f"b{len(self.lines)}"])


@pytest.mark.parametrize("hers, turns", [(True, True), (False, False)])
def test_a_complaint_to_her_counts_although_it_sounds_like_two_who_argue(hers, turns):
    room, words = Two(), "My trombone gets more looks than I do"
    room.reader.KNOWN = SimpleNamespace(get=lambda words, other: "call" if words == "Loopy" else "argue")
    def second(line, meant):  # it knows better once most of the words are there
        return meant if not line.words or "Loopy" in line.words else Meant(LOOPY, 1.5, ("decided",)) if hers and line.ended - line.began > 2.2 else Meant(OTHERS, -2., ("among",))
    room.mind.judge.read.watcher.listener.second = second
    room.run(4.)
    room.say("Loopy", seconds=.6)
    room.run(4.)
    assert room.mind.judge.whom.who == ADA
    room.bruno(words, 3.)
    room.run(6.)
    assert (room.mind.judge.whom.who == BRUNO) is turns
    assert (np.median([yaw for *_, yaw in room.rows[-25:]]) < -25.) == turns


def test_only_a_game_can_be_lost():
    def sulks(*talk, own="Oh, bother."):
        did = []
        for seed in range(3):
            room = Room(seed=seed)
            room.reader.KNOWN = {**room.reader.KNOWN, own: "lost"}
            room.run(3.)
            for words in talk:
                room.say(words)
                room.run(4.)
            room.mind.scene.say(room.now, "t", own, own)
            room.run(4.)
            did += room.began()
        return "sulk" in did
    assert not sulks("Who has put a crab into my kazoo?")
    assert sulks("The last guess was wrong, so the game is mine.") and sulks(own="You win.")
    assert LOST.search("I lost. Again.")
    room = Room()
    room.reader.KNOWN = {**room.reader.KNOWN, "Yes, that is the harp.": "lost"}  # nor is it lost by what somebody says of something else
    room.run(3.)
    room.say("Yes, that is the harp.")
    room.run(5.)
    assert "sulk" not in room.began()
    assert not any(GAMES.search(w) for w in ("Would you knit us a scarf?", "The buoy snores.", "I guess so", "Guess what", "After the geese it is my turn", "Let's play some music for the geese", "Wanna play the song about the crab?"))
    for words in ("Guess what I'm knitting.", "I am thinking of somebody with a harp.", "I'm thinking of an instrument that squeaks.", "Heads or tails?", "It's tails.", "Time for the humming contest.", "You blinked!",
                  "I bet you a barrel that it floods.", "Let's play hide and seek.", "Simon says hoist the sail.", "You've got no guesses left.", "Your turn."):
        assert GAMES.search(words), words  # people rarely call a game one, and she can lose each of these
    assert sulks("I'm thinking of an instrument that squeaks.", "Wrong, the bassoon it was.")


def said(act, t=0., **more):
    return Cue("speech", 0., ADA, 10., .7, .9, detail=act, **more)


def hurt_after(first, then, at=3.):
    feel, step = Feelings("at_home", (.4, .4, .5)), .1
    for t in np.arange(0., at + .5, step):
        cues = [first] if abs(t - 1.) < step / 2 else [then] if abs(t - at) < step / 2 else []
        feel.update(float(t), (.4, .4, .5), cues, [ADA])
    return feel.facts()["hurt"]


@pytest.mark.parametrize("act, melts", [("ask", True), ("command", True), ("praise", True), ("hello", True), ("sorry", True), ("chat", False), ("excited", False), ("tease", False)])
def test_a_sulk_over_a_game_gives_way_to_whoever_turns_to_her(act, melts):
    lost = Cue("own_speech", 0., ADA, 10., .7, .95, detail="lost")
    assert (hurt_after(lost, said(act)) == 0) is melts
    assert melts or hurt_after(lost, said(act)) > LEAST_LOST_S - 5.
    assert hurt_after(lost, Cue("laugh", 0., ADA, 10., .7, .9)) > 10.  # whoever laughs at her has not been nice


def test_what_was_said_before_she_lost_does_not_end_the_sulk():
    lost = Cue("own_speech", 0., ADA, 10., .7, .95, detail="lost")
    assert hurt_after(lost, said("ask", began=.5)) > LEAST_LOST_S - 5. and hurt_after(lost, said("ask", began=2.)) == 0


def test_a_sharp_word_is_felt_for_a_moment_all_the_same():
    assert 0 < hurt_after(said("scold"), said("sorry")) < 2 and hurt_after(said("scold"), said("sorry"), 4.5) == 0
    assert hurt_after(said("scold"), said("command"), 6.) > 10.  # an order after it is no kindness


def test_she_turns_to_whoever_has_melted_her():
    x = Context((), Doing("sulk", 3., 4., "self"), hurt=0., hurt_by=(ADA, 40.), company=(ADA, 40.), spoken_to=(BRUNO, -20.), then=Then("forgive", 3., 1.))
    assert {(r.skill, r.about) for r in react(x).reactions} == {("forgive", BRUNO), ("peek", BRUNO)}


def read(*steps):
    """When a line is known for bad news. Each step is (words, whether it is over, the likeliest kind)."""
    meanings, known = Meanings(), []
    for n, (words, over, act) in enumerate([("", False, "chat"), *steps]):
        meanings.land([Reading(1., False, {act: .7})], float(n))
        meanings.hear(1., False, over, float(n), words)
        known.append(meanings(1., float(n), False)[0] == "bad_news")
    return known[1:]


def test_sadness_waits_for_the_end_of_the_sentence_unless_a_word_leaves_no_doubt():
    kind = ("No walrus", False, "bad_news"), ("No walrus in this harbour", False, "decline"), ("No walrus in this harbour hums half as well as you do", True, "praise")
    assert read(*kind) == [False] * 3
    assert read(("The old gander", False, "bad_news"), ("The old gander died", False, "bad_news")) == [False, True]
    assert read(("The raft has gone without us", False, "bad_news"), ("The raft has gone without us.", False, "bad_news")) == [False, True]
    assert read(("The raft has gone without us", False, "bad_news"), ("The raft has gone without us", True, "bad_news"), ("The raft has gone without us and", False, "bad_news")) == [False, True, True]


def test_a_noise_does_not_take_her_eyes_from_whoever_is_just_speaking_to_her():
    bang, odd = Cue("bang", 1.2, "sound", -80., .8, .9), Cue("odd_sound", .3, "sound", -80., .8, .9)
    def goes(cue, **more):
        x = Context((cue,), company=(ADA, 5.), **({"then": Then("curious", 1.2, 1.)} if cue is bang else {}), **more)
        return {(r.skill, r.about) for r in react(x).reactions if r.phase != "wait"}
    assert goes(bang, spoken_to=(ADA, 5.)) == {("look", ADA)}
    assert goes(bang, left_alone=2.) == {("glance", "sound")}  # there and back
    assert {("inspect", "sound"), ("peek", "sound"), ("look", "sound")} == goes(bang, left_alone=20.)  # she goes to see what it was
    assert {skill for skill, _ in goes(odd, spoken_to=(ADA, 5.))} == {"ear_perk", "ear_flick", "glance"} and "inspect" in {skill for skill, _ in goes(odd, left_alone=20.)}


def test_while_she_tells_one_of_them_something_long_the_other_gets_a_glance():
    own = Cue("own_speech", .1, ADA, 5., .7, .9, detail="plain")
    def glances(**more):
        return sum(r.weight for r in react(Context((own,), company=(ADA, 5.), speaking=True, **more)).reactions if r.skill == "glance" and r.about == BRUNO)
    assert .1 < glances(beside=(BRUNO, -30.), goes_on=True) < .4 and not glances(beside=(BRUNO, -30.)) and not glances(goes_on=True)
    between = Cue("overheard", .2, BRUNO, -30., .5, .8)
    did = {r.skill for r in react(Context((between,), company=(ADA, 5.), beside=(BRUNO, -30.), left_alone=3.)).reactions if r.phase != "wait"}
    assert did == {"glance", "ear_flick"}  # there and back, and she stays with Ada

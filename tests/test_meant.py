"""Whom a sentence is meant for: by its words in both languages, by the talk around it, and what the body makes of it. All of it is made up.
What the voice makes of it is in ``test_meant_for_the_voice``."""

import asyncio
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.judgment.live import LiveScene
from loopy.judgment.meant import (
    ABOUT,
    LOOPY,
    MAYBE,
    NEARLY,
    NOT_OURS,
    OTHERS,
    PLAINLY,
    SHOWN_S,
    UNCLEAR,
    Around,
    Line,
    Listener,
    answered,
    only_calls,
    praised,
    weigh,
)
from loopy.judgment.mind import LiveMind
from loopy.judgment.rules import Context, Cue, react
from loopy.judgment.watch import Watcher
from loopy.runtime.lookout import Lookout
from loopy.runtime.runtime import Channel, Effect, Source
from loopy.sound.room import Hark
from tests.test_live_visits import Crowd, Knows, company, says, visit
from tests.test_stream_body import YAW, bank, virtual  # noqa: F401

# The words by themselves


@pytest.mark.parametrize("words,kind", [
    ("Loopy, turn a bit to the left.", LOOPY), ("Is that true, Loopy?", LOOPY), ("Okay Loopy can you hear me?", LOOPY), ("लूपी, ज़रा दाएँ देखो।", LOOPY),
    ("बस बस, रुको लूपी।", LOOPY), ("चलो Loopy, नाचो!", LOOPY), ("never saw that kite Loopy did you see it", LOOPY), ("Alexa, later. We want Loopy to hum a sea song.", LOOPY),
    ("Loopy knocked the honey over.", ABOUT), ("Loopy ने शहद गिरा दिया।", ABOUT), ("I charged Loopy before the regatta.", ABOUT), ("It can dance like a bee, look.", ABOUT),
    ("ये रोबोट घड़ी की टिक-टिक भी सुनता है, इसके कान हिलते हैं।", ABOUT), ("घंटा बजेगा तो क्या ये नाचेगा?", ABOUT),
    ("Bruno, hold the ladder.", OTHERS), ("ब्रूनो, सीढ़ी पकड़ो ना।", OTHERS), ("Mom, where is the anchor?", OTHERS), ("Can you pass me the glue?", OTHERS),
    ("Hi, yes, this is Petra.", OTHERS), ("ढोल थोड़ा कम करो, घोड़ा डर रहा है।", OTHERS),
    ("The bridge will stay closed until Friday.", UNCLEAR), ("Tuesday, she liked the sound of the bells, you said.", UNCLEAR), ("Did you like it?", UNCLEAR), ("", UNCLEAR)])
def test_some_words_say_by_themselves_whom_they_are_for(words, kind):
    assert weigh(words).kind == kind, weigh(words)


@pytest.mark.parametrize("around,kind", [
    (Around(alone=True), LOOPY), (Around(own=1., asked=True), LOOPY), (Around(before=LOOPY, gap=1., same=True), LOOPY),
    (Around(looks=0., before=OTHERS, gap=1., same=True), OTHERS), (Around(before=OTHERS, gap=1., same=False), OTHERS), (Around(turns=True), UNCLEAR),
    (Around(looks=1.), UNCLEAR), *((Around(act=act), UNCLEAR) for act in ("argue", "quoted_command", "count_in", "phone")), (Around(own=1., own_to=False), UNCLEAR)])
def test_the_same_words_are_for_different_people_at_different_moments(around, kind):
    assert weigh("The tide was late again.", around).kind == kind, weigh("The tide was late again.", around)


@pytest.mark.parametrize("words, moves", [
    ("Can you look up when the museum opens?", False), ("Look it up.", False), ("Could you look that up for me?", False), ("Look up a good boat builder.", False),
    ("Can you look up?", True), ("Look up at the ceiling.", True), ("Look up a bit.", True), ("Look up and to the left.", True)])
def test_looking_something_up_is_no_movement(words, moves):
    """People ask it of each other, and the voice must not answer when somebody has turned to a friend."""
    assert weigh(words).kind == (LOOPY if moves else UNCLEAR) and weigh(words, Around(alone=True)).kind == LOOPY
    assert moves or weigh(words, Around(looks=0., whom=True)).points <= MAYBE < weigh(words, Around(looks=1., whom=True)).points


@pytest.mark.parametrize("words", ["You're just a robot.", "Your'e only a robot, then", "Now you're, you're only a robot, right?", "But you are only a little robot."])
def test_whoever_looks_at_loopy_and_calls_her_a_robot_says_it_to_her(words):
    """It is no talk about her, and gets an answer even with two people there."""
    def gets_an_answer(**around):
        return answered(Line(0., 1., words, meant=weigh(words, Around(**around))))
    assert weigh(words, Around(alone=True)).kind == LOOPY and weigh(words, Around(looks=1., whom=True)).kind == LOOPY
    assert gets_an_answer(looks=1.)
    for among in (dict(), dict(looks=.1), dict(looks=.1, whom=True), dict(looks=.5, before=OTHERS, gap=1., same=False), dict(looks=1., phone=True), dict(looks=1., before=OTHERS, gap=1., same=False)):
        assert not gets_an_answer(**among), among


@pytest.mark.parametrize("words", ["You're building a robot.", "Are you afraid of the robot?", "You're the one who broke the robot.", "It's just a robot.", "She's only a robot.", "You're with the robot all day."])
def test_what_somebody_does_with_a_robot_is_still_said_to_others(words):
    assert "told" not in weigh(words, Around(looks=1.)).why and "about" in weigh(words, Around(looks=1.)).why


def test_a_name_is_heard_through_any_talk_and_what_follows_it_goes_with_it():
    among = Around(looks=0., before=OTHERS, gap=.3, same=False)
    assert weigh("No, the lower drawer. Loopy, nod twice.", among).kind == LOOPY
    said = weigh("Loopy, look at me. And then dance a little. Bruno, give me the lamp.", among)
    assert [kind for _, kind in said.parts] == [LOOPY, LOOPY, OTHERS]


def test_it_knows_when_it_is_praised_and_when_it_is_blamed():
    assert praised("अरे, कितना प्यारा है ये") == "praise" and praised("परसों इसने मेरी कमानी गिरा दी थी") == praised("It knocked the honey over") == "blame"
    assert praised("It listens.") == ""
    assert weigh("Everyone, this is Loopy.").points > MAYBE > weigh("Everyone, it can dance.").points  # whoever is introduced may say hello
    assert {praised(w) for w in ("Yes, this is it. It turns its ears.", "It can dance like a bee, look.", "She can dance like a bee, look.", "Watch what she does.", "देखो, ये है हमारा ऊन वाला robot.")} == {"shown"} and praised("Can it dance?") == ""


# A talk


LATE = 1.4  # seconds until the transcript of the conversation has a word


def talk(*lines, **about):
    """What the listener makes of each (voice, words) after the other, half a second apart. "loopy" is Loopy itself."""
    ears, t, out = Listener(), 0., []
    for k, (voice, words) in enumerate(lines):
        end = t + .4 * len(words.split())
        if voice == "loopy":
            ears.says(t, end, words)
        else:
            out.append(ears.hear(k, t, end, words, voice=voice, others=about.get("others", True), who=about.get("who", "")).kind)
        t = end + .5
    return out, ears, t


def test_a_wish_in_the_middle_of_a_talk_is_heard_and_the_talk_is_left_alone():
    said, ears, t = talk(("a", "Bruno, did you paint the dragon?"), ("b", "Only the tail, the green ran out."), ("a", "Loopy, look to the left."), ("b", "The wings take ages."))
    assert said[0] in NOT_OURS and said[1:] == [OTHERS, LOOPY, UNCLEAR] or said[1] == OTHERS and said[2] == LOOPY
    assert ears.floor(t + 2) is True  # somebody waits for an answer
    assert ears.floor(t + 2, done=t) is False  # and has had it, by the body
    assert ears.floor(t, done=t) is None and ears.floor(t, done=t, waited=True) is False  # they talk on, and what is known has to do


def may_answer(*lines, kept=0):
    """Whether she may speak after the last of these (voice, words, looks), said one after the other. Of whom nobody sees ``looks`` is None."""
    ears, t = Listener(), 0.
    for k, (voice, words, looks) in enumerate(lines):
        end = t + .4 * len(words.split())
        if voice == "loopy":
            ears.says(t, end, words)
        else:
            ears.hear(k, t, end, words, voice=voice, looks=looks, others=True, seen=True, hidden=looks is None)
        t = end + .6
    return ears.floor(end + 2., kept=kept)


def test_when_nobody_can_tell_whom_it_was_for_she_speaks():
    """An answer that is kept back from somebody who waits for it is worse than one too many."""
    before = ("a", "Loopy, do you see the lighthouse?", 1.), ("loopy", "I do. A trombone sits on top.", None)
    for words in ("Is that also the walrus", "Okay. Which goose sang louder, this goose or the first", "Yeah. Ada rows for the other team, and she's always seasick",
                  "That was not Ada. Meet Hugo, my tailor", "Up, up, the walrus waves back", "Oh, you are a silent buoy today, bro", "Nod, nod, nod for the walrus"):
        for looks in (None, .5, 0.):
            assert may_answer(*before, ("a", words, looks)) is True, (words, looks)
        assert may_answer(("b", words, None)) is True, words
    assert may_answer(*before, ("b", "I painted the whale all alone, by the way", 0.), ("a", "If I hoist a flag up here, can you still read it?", .5)) is True


@pytest.mark.parametrize("words", ["Are you the quiet lamp today", "You're not answering, and the drummer needs a number", "Why are you silent whenever the tuba plays?", "You've gone silent over one goose, dude", "Did you hear me over the drums?"])
def test_whoever_wonders_why_somebody_is_quiet_means_her(words):
    assert may_answer(("a", words, 0.)) is True and weigh(words, Around(looks=1.)).kind == LOOPY


def test_a_question_with_her_name_and_a_you_in_it_is_no_talk_about_her():
    for words in ("Why did they name you Loopy after all", "So you really are this Loopy", "Did you know that Loopy sank my boat?"):
        assert may_answer(("a", words, None)) is True and may_answer(("a", words, 1.)) is True, words
    assert may_answer(("a", "Loopy knocked the honey over.", None)) is False


def test_who_has_just_been_talking_with_her_still_is():
    """Somebody else says a word to them in between, or she has said nothing yet."""
    begin = ("a", "Loopy, look at this.", 1.), ("loopy", "I see it.", None), ("b", "The sail is inside out, Ada.", 0.)
    assert may_answer(*begin, ("a", "Two more knots in these, please.", None)) is True and may_answer(*begin, ("a", "And now the rusty oar", .5)) is True
    for looks in (None, 0.):  # until they turn to somebody else
        assert may_answer(*begin, ("a", "Bruno, tune the harp yourself.", 0.), ("a", "The striped end sinks first", looks)) is False
    assert may_answer(*begin, ("b", "The striped end sinks first", 0.)) is False


def test_nobody_is_with_her_for_good():
    def then(after, words="It's under the boat behind the harp", looks=None, first="Loopy, look at this."):
        ears = Listener()
        ears.hear(0, 0., 1.5, first, voice="a", looks=1., others=True, seen=True)
        ears.says(2., 3., "I see it.")
        ears.hear(1, after, after + 1.5, "Can you pass me the glue?", voice="b", looks=None, others=True, seen=True, hidden=True)
        ears.hear(2, after + 2., after + 4., words, voice="a", looks=looks, others=True, seen=True, hidden=looks is None)
        return ears.floor(after + 6.)
    assert then(15.) is True and then(40.) is False
    assert then(15., looks=.7) is True and then(15., looks=.7, first="Loopy, be quiet!") is False  # that was no talk with her


def test_two_who_take_turns_talk_with_each_other():
    first = "a", "Where does the striped oar belong?", None
    assert may_answer(first) is True and may_answer(first, ("b", "Under the boat, behind the harp.", None)) is False
    assert may_answer(first, ("a", "The oar with feathers on it.", None)) is True  # the same voice goes on, and nobody has answered
    assert may_answer(first, ("b", "Under the boat, behind the harp.", .5), ("b", "Do you see it", .65)) is True  # whoever looks at her may mean her
    assert weigh("Under the boat", Around(turns=True)).points < NEARLY  # and what they say next is said among them
    assert may_answer(first, ("b", "Under the boat, behind the harp.", None), ("a", "Not there.", None)) is False
    assert may_answer(first, ("loopy", "Which one?", None), ("b", "The oar with feathers on it.", None)) is True  # she has asked
    assert may_answer(("a", "Loopy, look at this.", 1.), ("b", "Under the boat, behind the harp.", None)) is True  # what was for her is no turn of theirs
    ears = Listener()
    for k, (voice, words, at) in enumerate((("a", first[1], 0.), ("b", "Under the boat, behind the harp.", 8.))):  # nor is an answer so late
        ears.hear(k, at, at + 2., words, voice=voice, others=True, seen=True, hidden=True)
    assert ears.floor(12.) is True
    assert "rather" not in weigh("I mean, the varnish is probably wet.").why  # which is no correction of anything asked of her


def test_after_a_reply_that_nobody_has_heard_the_next_line_has_to_be_plainly_for_others():
    small = "It is so small and so white"
    assert [may_answer(("a", small, 0.), kept=kept) for kept in (0, 1, 2)] == [False, False, True]  # said to somebody else, it seems, but that is all
    assert [may_answer(("a", "Do you think so?", 0.), kept=kept) for kept in (0, 1)] == [False, True]  # after one a "you" is enough
    assert not any(may_answer(("a", words, None), kept=5) for words in ("Bruno, hold the ladder.", "Can you pass me the glue?", "Loopy knocked the honey over.", "Hi, yes, this is Petra."))


def test_one_person_alone_is_answered_at_once_whatever_they_say():
    _, ears, t = talk(("a", "Loopy, good morning."), ("loopy", "Morning."), ("a", "The kiln is cold again."), others=False)
    assert ears.lines[2].meant.kind == LOOPY and ears.floor(t) is True
    ears.hear(9, t, t + 1, "", voice="a", others=False)
    assert ears.floor(t + 1.1) is True  # and nothing waits for their words


def test_what_is_to_be_done_for_somebody_is_not_asked_of_them():
    assert weigh("दादी को सिर हिलाकर हाँ बोलो।", Around(looks=1.)).kind != OTHERS and weigh("दादी, इधर आओ।", Around(looks=1.)).kind == OTHERS


def test_a_line_that_has_lost_its_first_word_is_still_a_request():
    """The transcript cuts "Loopy, turn a bit to the left" after the name when somebody pauses there."""
    assert weigh(", turn a bit to the left.").kind == LOOPY
    assert {weigh(words).kind for words in ("Turn the light off.", "Turn that thing down, please.", "Turn it off.")} <= {OTHERS, ABOUT}


def test_whoever_says_hello_and_their_name_has_answered_the_telephone():
    for words in ("Hi. Yes, this is Petra", "Hi—yes, this is Petra. No, the ship is late.", "Hello. This is Petra speaking."):
        assert weigh(words, Around(alone=True)).kind == OTHERS, words
    assert weigh("Hi. This is Petra.", Around(alone=True)).kind == weigh("Loopy, hi. This is Petra, my captain.", Around(alone=True)).kind == LOOPY


def test_somebody_on_the_telephone_does_not_talk_to_it_until_they_say_so():
    said, ears, t = talk(("a", "Hi, yes, this is Petra."), ("a", "Could you spell the name of the ship?"), ("a", "One moment, I need the logbook."), ("a", "Loopy, sailors never spell anything."),
                         ("a", "What do you think?"), others=False, who="p1")
    assert all(kind in NOT_OURS for kind in said[:3]) and said[3:] == [LOOPY, LOOPY]


def test_a_call_is_over_with_the_goodbye():
    said, ears, t = talk(("a", "Loopy, give me a riddle."), ("loopy", "What has keys and opens nothing?"), ("a", "Hello? Yes, this is Petra speaking."), ("a", "Right, at high tide then. Thank you, bye."),
                         ("a", "Sailors, honestly. So what's the answer?"), others=False, who="p1")
    assert said[-1] == LOOPY and all(kind in NOT_OURS for kind in said[-3:-1]) and ears.floor(t) is True


def test_somebody_out_of_sight_is_answered_while_there_is_nobody_else():
    """Whoever sits beside the camera has no face for it, and somebody before it may look down. The transcript seldom has a question mark."""
    def first(words, **more):
        ears = Listener()
        return ears.hear(0, 5., 7., words, voice="a", hidden=True, **more).kind, ears.floor(8.5, waited=True)
    for words in ("How long do I boil an egg", "Tell me something funny", "कल सुबह कितने बजे उठूँ"):
        assert first(words, bearing=110.) == first(words, bearing=5., nobody=True) == (LOOPY, True), words
    assert first("The windmill is turning again this morning", bearing=110.) == (UNCLEAR, True)
    assert first("Bruno, how long do I boil an egg", bearing=110.)[1] is False
    assert first("The windmill is turning again this morning", bearing=30., nobody=True, seen=True) == (OTHERS, False)  # somebody is there, and it is not they who say it
    ears = Listener()
    ears.hear(0, 0., 1., "How long do I boil an egg", voice="a", bearing=110., hidden=True)
    assert "alone" in ears.hear(1, 9., 10., "The water is hot now", voice="a", bearing=110., hidden=True).why


def test_and_you_after_a_long_talk_is_for_whoever_is_looked_at():
    long = Around(looks=1., before=OTHERS, gap=1., same=True)
    assert weigh("And you", long).points > MAYBE > weigh("With all that snow?", Around(looks=0., before=OTHERS, gap=1., same=True)).points
    assert weigh("और तुम", long).points > MAYBE
    assert weigh("तुम, तुम कब सोते हो", Around(looks=1., whom=True)).points > MAYBE  # who begins twice does not call anybody
    assert weigh("Petra, when do you sleep", Around(looks=1., whom=True)).points < MAYBE


def test_who_is_spoken_to_is_not_known_before_the_words_are():
    ears = Listener()
    ears.hear(0, 0., 1., "Bruno, the glue is ready.", voice="a", others=True)
    ears.hear(1, 1.5, 2.5, "", voice="b", others=True)
    assert ears.floor(2.6) is None and ears.floor(5.) is False


def test_a_question_that_is_plainly_for_it_is_known_until_somebody_goes_on():
    def asked(words, looks=1.):
        ears = Listener()
        ears.hear(0, 0., 1., "Loopy, good morning.", voice="a", who="p1", others=True)
        ears.says(1.2, 1.6, "Morning.")
        ears.hear(1, 2., 3., words, voice="a", who="p1", looks=looks, others=True)
        first = ears.question(5.)
        ears.hear(2, 5., 6., "", voice="b", who="p2", others=True)
        assert ears.question(6.) is None  # somebody has gone on already, whatever that may be
        ears.hear(2, 5., 6., "Bruno, the glue.", voice="b", who="p2", others=True)
        return first, ears.question(7.)
    assert asked("And what was so purple?") == asked("And how did you sleep") == asked("What? It was so purple about it") == (3., None)  # as it is written down at times
    assert asked("The glue is cold.") == asked("Bruno, did you sleep", looks=0.) == (None, None)


@pytest.mark.parametrize("words,seconds,theirs", [("What was so purple about it", 1.7, False), ("Don't you", .6, True)])
def test_a_short_word_does_not_show_whom_somebody_has_turned_to(words, seconds, theirs):
    """In four talks with the app "I think she likes puzzles. Don't you?" went to somebody else, and the voice was asked for an answer."""
    ears = Listener()
    ears.hear(0, 0., 2., "Yes, it floats.", voice="b", who="p2", looks=0., others=True)
    ears.hear(1, 3., 4.5, "She was staring at the weathervane", voice="a", who="p1", looks=0., others=True)
    line = ears.hear(2, 5.3, 5.3 + seconds, words, voice="a", who="p1", looks=1., others=True, whom=True)
    line = line if line.kind == LOOPY else ears.hear(2, 5.3, 5.3 + seconds, words, voice="a", who="p1", looks=1., others=True, whom=True, act="call")
    assert line.kind == LOOPY and "turned" in line.why and line.points < PLAINLY and (ears.question(8.) is None) is theirs


def test_nobody_is_asked_to_answer_a_television():
    """With one person there everything passes for theirs. The voice said nothing to an advertisement, rightly, and was asked for an answer."""
    ears = Listener()
    ears.hear(0, 0., 1., "Loopy, look to the right.", voice="D3-S1", who="p1", looks=1., seen=True)
    line = ears.hear(1, 4., 8., "Do you want whiter teeth? Try it today!", seen=True)  # nobody could tell whose voice that was
    assert line.kind == LOOPY and line.points > PLAINLY and ears.floor(10.) is True and ears.question(10.) is None


def test_an_interruption_is_somebody_who_means_it():
    def over(words, others=False, who="p1"):
        ears = Listener()
        ears.hear(0, 0., 1., "Loopy, tell me a story.", voice="a", others=others, who=who)
        ears.says(2., 6., "Once there was a lighthouse on a rock")
        ears.hear(1, 5., 5.9, words, others=others, who=who)
        return ears.breaks_in(6.)
    assert over("Loopy, stop, that's enough.", others=True) == 5. and over("Wait, no, the other one.") == 5.
    assert over("बस, चुप हो जाओ।", others=True) == over("Oh, shut up!", others=True) == 5.  # whoever talks is meant
    assert over("Stop.") == over("बस।") == over("Okay, stop it, please!", others=True) == 5.  # one word is enough if it is this one
    assert over("Yeah, okay.") is None and over("Which chisel goes with the oak?", others=True) is None
    assert over("there was a lighthouse on a rock") is None  # its own voice, come back


def test_talk_in_another_language_than_it_is_spoken_to_in_is_rather_for_others():
    english = ("a", "Loopy, look at me."), ("a", "Loopy, nod twice, please.")
    hindi = "इस पतंग की पूँछ बहुत छोटी है", "The tail of this kite is very short"
    points = [talk(*english, ("b", w))[1].lines[2].meant.points for w in hindi]
    assert points[0] < points[1] - 1


def test_whoever_turns_to_it_after_a_remark_to_somebody_else_means_it():
    """By the same voice, a second later, with a face that was elsewhere before. Without that it is one more word among others."""
    def then(words, before=0., looks=1., voice="a", who="p1"):
        ears = Listener()
        ears.hear(0, 0., 1., "Yes, it floats.", voice="b", who="p2", looks=0., others=True)
        ears.hear(1, 1.5, 4., "Bruno, the harbour closes at six.", voice="a", who="p1", looks=before, others=True)
        ears.hear(2, 5., 6., words, voice=voice, who=who, looks=looks, others=True)
        return ears.floor(8.)
    assert then("So where were we") is then("Did you though") is True
    assert then("So where were we", looks=0.) is then("Did you though", looks=0.) is False
    assert then("Where is the anchor", looks=0., voice="b", who="p2") is False  # who has been talking to the other one all along, and gives an answer


def test_whoever_goes_on_after_an_unclear_word_to_somebody_else_does_not_answer_them_again():
    """An unclear reply should not settle the addressee of a follow-up."""
    ears = Listener()
    ears.hear(0, 0., 1.5, "Where is the marble?", voice="b", who="p2", looks=0., others=True)
    assert ears.hear(1, 2., 3.5, "It is on the shelf, by the vase", voice="a", who="p1", looks=.65, others=True).kind == UNCLEAR
    line = ears.hear(2, 4.3, 5.2, "So where were we", voice="a", who="p1", looks=1., others=True)
    assert "still_among" in line.why and "among" not in line.why and ears.floor(7.) is True


def test_what_somebody_says_of_it_is_passed_on_to_it():
    """Such a line may be said with the eyes on a screen, and is for her all the same."""
    for words in ("Sam said it's odd that you have no elbows", "My brother wants to know if you can dance", "Mom asked whether your ears rust", "ये पूछ रहे हैं कि तुम्हें गाना पसंद है"):
        assert "passes" in weigh(words).why and weigh(words).points > MAYBE, words
    assert not any("passes" in weigh(words).why for words in ("I said you should hurry", "Did he say that you can come?", "Sam said it's odd that it has no elbows", "Sam says you can take the canoe, bring it back at six"))
    assert weigh("What did you think of that Loopy").kind == LOOPY and weigh("What do you think about Loopy?").kind != LOOPY


def test_it_is_also_called_a_robot():
    assert weigh("What do you think, little robot, should I paint it?").kind == weigh("Hey robot, look here!").kind == weigh("Hey, robot.").kind == weigh("Hello, little one!").kind == LOOPY
    assert weigh("Come here, little one.").kind != LOOPY and weigh("Look, a robot.").kind != LOOPY and weigh("That robot, does it dance?").kind == ABOUT


def test_right_after_its_own_words_a_line_is_rather_for_it():
    def then(*between):
        said, ears, t = talk(("a", "Loopy, are you awake?"), ("loopy", "I am now."), *between, ("b", "It is foggier than yesterday"))
        return ears.floor(t + 1.5)
    assert then() is True and then(("a", "Bruno, hold the ladder."), ("a", "And close the hatch.")) is False
    assert weigh("It is warmer than yesterday", Around(lately=True, looks=0.)) == weigh("It is warmer than yesterday", Around(looks=0.))  # said to somebody else


# Being shown to people


def shown(*lines, first="Loopy, say hi to my friends.", nobody=True):
    """Somebody shows it to people on a call, and it says hello. Then each (voice, words, how much they look at it) comes a second after the other."""
    ears, t = Listener(), 0.
    ears.hear(0, 0., 1.5, first, voice="a", who="p1", looks=1., others=True, seen=True)
    ears.says(2., 4., "Hello there.")
    t, out = 5., []
    for n, (voice, words, looks) in enumerate(lines, 1):
        end = t + .35 * len(words.split())
        if voice == "loopy":
            ears.says(t, end, words)
        else:
            who = dict(a="p1").get(voice, "")
            ears.hear(n, t, end, words, voice=voice, who=who, looks=looks, others=True, seen=True, nobody=nobody and not who)
            out.append(ears.floor(end + 2.))
        t = end + 1.
    return out, ears, t


def test_people_on_a_screen_are_company_once_it_has_been_shown_to_them():
    hello = ("b", "Hi, this is Sam!", None), ("c", "Look, it has two feathers! Can you hear us?", None), ("b", "You could guard my sandcastle.", None)
    assert shown(*hello)[0] == [True] * 3 and shown(("b", "So you're a real robot?", None))[0] == [True]
    assert shown(*hello, first="Loopy, look to the left.")[0] == [False] * 3  # a call beside it, or a television, whatever it says
    assert shown(("b", "And now, the weather for the weekend.", None), first="Loopy, look to the left.")[0] == [False]
    said, ears, _ = shown(("b", "Hello Loopy, I can see you!", None), ("b", "You are so tiny.", None), first="Loopy, look to the left.")
    assert said == [True, True] and ears.shown(10.) and not ears.shown(90.)  # whoever greets it by name is company as well


def test_a_voice_out_of_a_laptop_passes_for_whoever_sits_in_front_of_it():
    def greeted(voice):
        ears = Listener()
        ears.hear(0, 0., 2., "The other rudder was broken.", voice="D1-S1", who="p1", looks=0., others=True, seen=True)
        ears.hear(1, 3., 5., "Hi Loopy, how nice!", voice=voice, who="p1", looks=1., others=True, seen=True)
        return ears.shown(10.)
    assert greeted("D1-S2") and not greeted("D1-S1")  # and a hello by somebody in the room is only a hello


def test_whoever_shows_it_looks_at_the_screen():
    assert weigh("You are quite a small one", Around(looks=0.)).points < NEARLY < weigh("You are quite a small one", Around(looks=0., shown=True)).points
    explained = "The way a lock works is this: the water comes in from the upper gate and the boat rises with it until both sides are level, which is why nothing moves when the lower gate is open"
    assert shown(("a", explained, 0.), ("a", "And that is the whole secret of a canal", 0.))[0] == [False, False]


@pytest.mark.parametrize("first", ["Loopy, say hi.", "Loopy, this is my friend Sam.", "Loopy, show them what you can do!", "Loopy, dance for them.", "Loopy this is Sam, he carves spoons", "Everyone, meet Loopy!", "लूपी, इन्हें hello बोलो।", "Loopy, look, this is my little cousin Mia.", "Loopy, meet Sam.", "Loopy, these are Sam and Ida.", "Loopy, do you want to meet my old teacher?", "Loopy, this is my very tall brother."])
def test_there_are_many_ways_to_show_it(first):
    assert shown(first=first)[1].shown(5.) and not shown(first=first)[1].shown(400.)


def test_it_is_shown_by_a_sentence_with_a_breath_in_it():
    ears = Listener()
    for n, (began, ended, words) in enumerate(((0., .8, "Loopy,"), (1.4, 2.3, "look, this"), (2.9, 4.2, "is my little cousin, Mia."))):
        assert not ears.shown(began)
        ears.hear(n, began, ended, words, voice="a", who="p1", looks=1., seen=True)
    assert ears.shown(5.) and not ears.shown(4.2 + SHOWN_S)
    ears.hear(9, 5., 6., "And she plays the tuba.", voice="a", who="p1", looks=1., seen=True)
    assert not ears.shown(4.2 + SHOWN_S)  # which shows her to nobody else
    for n, began in enumerate((61., 62.5, 64., 70.), 10):  # its parts are forgotten one after the other
        ears.hear(n, began, began + .5, "Hm.", voice="b", looks=1., seen=True)
    assert len(ears.lines) == 4 and ears.shown(100.)


def test_an_exclamation_with_a_breath_in_it_hushes_nobody():
    for then, goes_on in (("It is brass!", True), ("I can't count.", False)):
        _, ears, t = shown(("b", "Shut up.", None))
        ears.hear(9, t - .2, t + .8, then, voice="b", others=True, seen=True, nobody=True)
        assert ears.shown(t + 2.) is goes_on, then


@pytest.mark.parametrize("first", ["Loopy, this is my canoe.", "Say hi to your mom for me.", "Loopy, look at me.", "Bruno, show me the map."])
def test_and_other_things_that_are_none(first):
    assert not shown(first=first)[1].shown(5.)


@pytest.mark.parametrize("words,hushed", [("Shh, not now", True), ("[shush] Quiet, please.", True), ("Loopy, not you", True), ("Quiet!", True), ("Shut up!", True), ("Shut up, that's enough.", True), ("Shut up, that is so shiny!", False), ("Shut up— that is so", False), ("Oh, shut up! No way!", False), ("It's so quiet here", False), ("If not you, who else?", False), ("Why not you?", False), ("That was not you, was it?", False)])
def test_what_hushes_it(words, hushed):
    ears = shown(("a", words, 1.))[1]
    assert ears.shown(10.) is not hushed


def test_a_shy_friend_and_those_who_only_marvel_are_company():
    """An "um" or an "oh wow" out of a loudspeaker was taken for others, and all that was said after it as well."""
    shy = ("b", "Um. Hi.", None), ("b", "I like your feathers.", None), ("b", "I'm learning the harp.", None), ("a", "She asks what you had for breakfast.", 0.)
    assert shown(*shy)[0] == [True] * 4
    said, ears, t = shown(("b", "Oh wow!", None), ("c", "Goodness.", None), ("b", "That is remarkable.", None), ("c", "Aww, hi!", None), ("b", "Nice, can you do it backwards?", None))
    assert said == [True] * 5 and ears.shown(t)
    screen = Around(shown=True, nobody=True)
    assert weigh("Aww, hi!", screen).kind == weigh("Oh my god, hello!", screen).kind == LOOPY
    assert weigh("Shut up, that is so shiny!", screen).kind == UNCLEAR and weigh("Shut up!", screen).kind == OTHERS
    assert shown(("b", "The bridge is closed until Sunday.", None), first="Loopy, look to the left.")[0] == [False]


@pytest.mark.parametrize("words", ["Tell them a joke.", "Go on, tell them about yourself.", "Say bye to them.", "Don't be shy."])
def test_whoever_shows_it_tells_it_what_to_do_with_the_eyes_on_the_screen(words):
    assert weigh(words, Around(looks=0., shown=True)).kind == LOOPY and weigh(words, Around(looks=0.)).points < MAYBE


def test_whoever_leaves_is_told_goodbye():
    assert shown(("b", "Bye bye!", None))[0] == [True] and weigh("Okay, bye!", Around(nobody=True)).kind == OTHERS


def test_after_a_shh_the_talk_goes_on_without_it():
    """Said with its name, it was a line for her, and what the same voice went on to say to the others was, too."""
    for words in ("Shh, quiet please, Loopy.", "Loopy, shh."):
        said, ears, t = shown(("a", words, 1.), ("loopy", "Okay.", None), ("a", "So, who has news about the regatta?", 0.), ("b", "The sails are mended.", None))
        assert said[1:] == [False, False] and not ears.shown(t), words
        assert shown(("a", words, 1.), ("b", "It is foggier than yesterday", None), nobody=False)[0][-1] is False, words


def test_it_has_been_shown_until_people_talk_among_themselves_or_say_so():
    talk = ("b", "Bruno, are you rowing in March?", None), ("a", "Bruno has to mend the oar first, bring it to me at noon.", 0.)
    said, ears, t = shown(*talk)
    assert said == [False, False] and not ears.shown(t)
    said, ears, t = shown(*talk, ("a", "Loopy, are you still there?", 1.))
    assert said[-1] is True and ears.shown(t)  # and whoever speaks to it brings it back
    for words in ("Shh!", "Quiet, please.", "Not you.", "I'm not talking to you."):
        said, ears, t = shown(("a", words, 1.), ("b", "The glue is ready soon", None))
        assert said == [False, False] and not ears.shown(t) and ears.floor(t + 1., kept=2) is False, words
        assert shown(("a", words, 1.), ("a", "Loopy, come back.", 1.))[0] == [False, True]


def test_it_remembers_that_it_has_been_shown_and_that_it_was_hushed():
    def later(words, first, kept=0, after=70.):
        """Somebody says something in between, and a long time later something that could be for anybody."""
        _, ears, t = shown(("a", words, 1.), first=first)
        ears.hear(50, after, after + 2., "It is foggier than yesterday", voice="c", others=True, seen=True)
        return ears.floor(after + 4., kept=kept)
    assert later("Loopy, look at me.", "Loopy, say hi.") is True  # the lines from then are forgotten, and that it was shown is not
    assert later("Loopy, look at me.", "Loopy, look left.") is True and later("Shh!", "Loopy, say hi.", after=40.) is False
    assert later("Loopy, look at me.", "Loopy, look left.", kept=2, after=30.) is True and later("Shh!", "Loopy, look left.", kept=2, after=30.) is False  # it was told to be quiet
    assert later("Shh!", "Loopy, look left.", after=55.) is True  # but not for good


def test_a_question_that_may_be_for_it_is_put_to_it_while_it_is_shown():
    """What has never spoken to it may be a television, which asks about teeth."""
    def asked(*before, words="Would you even like that?", **more):
        _, ears, t = shown(*before, ("b", words, None), **more)
        return ears.question(t + 1.) is not None
    hello = "b", "Hi, this is Sam!", None
    assert asked(hello) and not asked() and not asked(hello, first="Loopy, look to the left.")
    assert asked(hello, words="My brother says you should be a teapot") and not asked(hello, words="You should be a teapot")


def test_it_answers_as_quickly_as_ever_after_a_long_silence():
    said, ears, t = shown(*[("ab"[n % 2], "Bruno, bring the sails down before the storm is here.", 0.) for n in range(14)])
    assert not any(said) and t > 60.
    ears.hear(99, t, t + 1., "Loopy, are you awake?", voice="a", who="p1", looks=1., others=True)
    assert ears.floor(t + 1.1) is True


def test_a_television_stays_one_while_the_direction_of_its_voice_is_not_known():
    ears = Listener()
    ears.hear(0, 0., 3., "Officials said that the bridge will stay closed.", voice="D1-S2", others=True, seen=True, nobody=True)
    assert ears.hear(1, 8., 10., "And now, the weather.", voice="D1-S2", others=True, seen=True).kind == OTHERS
    assert ears.hear(2, 8., 10., "And now, the weather.", voice="D1-S3", others=True, seen=True).kind == UNCLEAR


# What the body hears


def test_every_line_gets_its_own_words_from_the_transcript_that_comes_late():
    """Two people half a second apart. The transcript has both in one turn, 1.4 s late, and the first one's last words come while the second speaks."""
    scene = LiveScene()
    talk = [("v1", 1., 3., "Did you paint the dragon?"), ("v2", 3.4, 4.1, "Only half."), ("v1", 4.6, 6., "Loopy, look left.")]
    words = [(a + (b - a) * (i + 1) / len(w.split()), x) for _, a, b, w in talk for i, x in enumerate(w.split())]
    text = ""
    for k in range(500):
        t, heard = k * .02, k * .02 - .4
        speaking = any(a <= heard <= b for _, a, b, _ in talk)
        scene.room([Hark(at=heard, level=-20. if speaking else -60., speech=speaking, rise=0.)], speaking)
        if k % 32 == 0:  # the diarizer tells of two seconds, in pieces
            scene.speaks([(v, max(a, heard - 1.9) + p, min(b, heard, max(a, heard - 1.9) + p + .28)) for v, a, b, _ in talk for p in (0., .3, .6, .9, 1.2, 1.5)
                          if min(b, heard, max(a, heard - 1.9) + p + .28) - max(a, heard - 1.9) - p > .02])
        while words and words[0][0] + 1.4 < t:
            text += words.pop(0)[1] + " "
            scene.words(t, "turn", text, spare=True)
    told = [v.told for v in scene.at(10., (0., 0.), (.4, .4, .5)).voices]
    assert told == [w for *_, w in talk]


def heard(*lines, until, late=1.6):
    """A scene that has heard these (voice, from, to, words), without any marks, in one turn of a transcript that is ``late``."""
    scene, text = LiveScene(), ""
    words = [(a + (b - a) * (i + 1) / len(w.split()), x) for _, a, b, w in lines for i, x in enumerate(w.split())]
    for k in range(round(until * 50)):
        t, at = k * .02, k * .02 - .37
        speaking = any(a <= at <= b for _, a, b, _ in lines)
        scene.room([Hark(at=t, level=-20. if speaking else -60., speech=speaking, rise=0.)], speaking)
        if k % 32 == 0:
            scene.speaks([(v, max(a, at - 1.9) + .37, min(b, at) + .37) for v, a, b, _ in lines if min(b, at) > max(a, at - 1.9)])
        while words and words[0][0] + late < t:
            text += words.pop(0)[1] + " "
            scene.words(t, "turn", text)
    return scene.at(until, (0., 0.), (.4, .4, .5)).voices


def test_a_line_is_heard_piece_by_piece_if_somebody_pauses_in_it():
    """A single caption can cover an aside and a question separated by a pause."""
    remark, question = ("a", 1., 4., "she liked the sound of the bells you said"), ("a", 5.1, 5.9, "did you though")
    for late in (1.4, 1.6, 1.9):
        (line,) = heard(remark, question, until=9., late=late)
        assert [p.told for p in line.parts] == [remark[3], question[3]] and line.told == f"{remark[3]} {question[3]}", late
        assert line.ago - line.parts[1].ago == pytest.approx(4.2, abs=.2) and line.parts[0].silent == pytest.approx(9. - 4.37, abs=.1)
    (line,) = heard(remark, question, until=6.4)
    assert [p.told for p in line.parts] == [remark[3], ""]  # somebody goes on, and it is not known with what
    assert not heard(remark, ("a", 4.4, 5.2, "did you though"), until=9.)[0].parts
    assert not heard(remark, ("a", 5., 5.15, ""), until=9.)[0].parts  # they draw breath
    first, second = heard(remark, ("b", *question[1:]), until=9.)  # somebody else answers after the pause
    assert not first.parts and not second.parts and [first.told, second.told] == [remark[3], question[3]]


def test_a_new_turn_of_the_transcript_takes_the_piece_that_it_belongs_to():
    """Use the timing of the second phrase to look up gaze, even when a new caption starts."""
    scene = LiveScene()
    for k in range(400):
        t = k * .02
        speaking = 1. <= t <= 2.4 or 3.2 <= t <= 3.9
        scene.room([Hark(at=t, level=-20. if speaking else -60., speech=speaking, rise=0.)], speaking)
        if k % 32 == 0:
            scene.speaks([("a", max(a, t - 1.9), min(b, t)) for a, b in ((1., 2.4), (3.2, 3.9)) if min(b, t) > max(a, t - 1.9)])
        for at, turn, text in ((2.8, "u1", "I think she"), (3.9, "u1", "I think she likes puzzles."), (4.9, "u2", "Don't"), (5.3, "u2", "Don't you?")):
            if abs(t - at) < .01:
                scene.words(t, turn, text)
    first, second = scene.at(6., (0., 0.), (.4, .4, .5)).voices
    assert not first.parts and not second.parts and [first.told, second.told] == ["I think she likes puzzles.", "Don't you?"]
    assert second.silent == pytest.approx(6. - 3.9, abs=.05) and second.ago == pytest.approx(6. - 3.2, abs=.05) and second.voice == "a"
    assert first.silent == pytest.approx(6. - 2.4, abs=.05)  # and the first one ended where its own sound did


def test_a_line_is_for_it_if_any_piece_of_it_is_and_the_newest_counts_otherwise():
    def line(*kinds):
        pieces = tuple(SimpleNamespace(kind=k, n=n) for n, k in enumerate(kinds))
        meant = Watcher._meant(SimpleNamespace(_weighed=lambda v, *_: v), SimpleNamespace(parts=pieces), None, None, "", ())
        return meant.kind, meant.n
    assert line(LOOPY, OTHERS) == (LOOPY, 0) and line(OTHERS, LOOPY) == (LOOPY, 1)
    assert line(ABOUT, UNCLEAR) == (UNCLEAR, 1) and line(UNCLEAR, OTHERS) == (OTHERS, 1)


def test_whoever_comes_back_to_the_talk_with_it_is_answered():
    def back(words, spoke=True):
        ears = Listener()
        ears.hear(0, 0., 1., "Loopy, what do you like about rain?", voice="a", who="p1", others=True)
        if spoke:
            ears.says(2., 5., "The sound of it on the window.")
        ears.hear(1, 9., 10., "Did you bring the puzzle piece?", voice="b", who="p2", others=True)
        ears.hear(2, 10.5, 12., "It's in the box.", voice="a", who="p1", others=True)
        return ears.hear(3, 14., 15., words, voice="a", who="p1", others=True).points
    assert back("So where were we?") == pytest.approx(back("So where is it?") + 1.) and back("So where were we?", spoke=False) == back("So where is it?", spoke=False)


def test_quick_ears_hear_the_pieces_as_well():
    """They write English down within .4 s, and the transcript only a second later."""
    scene, words = LiveScene(), "the kite was green so you said did you though".split()
    ends = [1. + .4 * (i + 1) for i in range(7)] + [4.8 + .3 * (i + 1) for i in range(3)]
    for k in range(290):
        t = k * .02
        speaking = 1. <= t <= 3.8 or 4.8 <= t <= 5.7
        scene.room([Hark(at=t, level=-20. if speaking else -60., speech=speaking, rise=0.)], speaking)
        if said := " ".join(w for w, end in zip(words, ends, strict=True) if end + .35 < t):
            scene.write("q", 1., said, t - .35)
    (line,) = scene.at(5.78, (0., 0.), (.4, .4, .5)).voices
    assert [p.words for p in line.parts] == ["the kite was green so you said", "did you"] and line.words.endswith("did you")


def test_a_call_stays_with_its_line_and_a_word_stays_whole():
    """Words are placed by when they came, to about a third of a second, and may come in halves: "लूपी" as "ल" and "ूपी"."""
    ears = Listener()
    ears.hear(0, 0., 1., "ये हिंदी समझता है क्या", voice="a", others=True)
    assert ears.hear(1, 1.4, 2., "लूपी", voice="b", others=True).kind == LOOPY
    assert ears.hear(1, 1.4, 3., ", बताओ, तुम हिंदी समझते हो", voice="b", others=True).kind == LOOPY
    ears.hear(2, 4., 5., "Loopy", voice="b", others=True)
    assert ears.hear(2, 4., 5., "Loopy can dance, you know", voice="b", others=True).kind != LOOPY  # told of, and not called

    scene = LiveScene()
    for k in range(250):
        t = k * .02
        speaking = .2 <= t < 1.9 or 3.15 <= t < 4.6
        scene.room([Hark(at=t, level=-20. if speaking else -60., speech=speaking, rise=0.)], speaking)
        for at, text in ((3., "है क्या"), (4., "है क्या ल"), (4.7, "है क्या लूपी"), (4.9, "है क्या लूपी, बताओ")):
            if abs(t - at) < .01:
                scene.words(t, "turn", text)
    assert [v.words for v in scene.at(5., (0., 0.), (.4, .4, .5)).voices] == ["है क्या", "लूपी, बताओ"]


def test_a_mark_that_comes_late_does_not_take_the_next_line():
    """The transcript closes a sentence with a space or a full stop after somebody has begun the next one, which is another turn."""
    scene = LiveScene()

    def hears(begin, end, speaking):
        for k in range(round((end - begin) / .02)):
            scene.room([Hark(at=begin + k * .02, level=-20. if speaking else -60., speech=speaking, rise=0.)], speaking)
    hears(1., 2.4, True)
    scene.words(3., "a", "Okay, thanks, bye")
    hears(2.4, 5., False)
    hears(5., 5.3, True)
    scene.words(5.3, "a", "Okay, thanks, bye. ")
    hears(5.3, 6.8, True)
    scene.words(6.8, "b", "Loopy,")
    scene.words(7.6, "b", "Loopy, good morning")
    voices = scene.at(7.6, (0., 0.), (.4, .4, .5)).voices
    assert [v.words for v in voices] == ["Okay, thanks, bye", "Loopy, good morning"] and voices[1].told == "Loopy, good morning"


def test_talk_among_others_gets_a_look_and_talk_about_it_goes_home():
    def odds(cue, **about):
        return {r.skill: r.weight for r in react(Context((cue,), **about)).reactions}
    among = odds(Cue("overheard", .3, "p2", 30., sure=.8))
    assert set(among) <= {"still", "look", "ear_perk", "glance", "ear_flick"} and odds(Cue("overheard", .3, "p2", 30., sure=.8, repeats=2))["still"] > among["still"]
    assert odds(Cue("about_me", .3, "p2", 30., sure=.8, detail="blame"))["caught"] > .3
    assert {"proud", "shy"} <= set(odds(Cue("about_me", .3, "p2", 30., sure=.8, detail="praise")))
    shown = [r for r in react(Context((Cue("about_me", .3, "p2", 30., sure=.8, detail="shown"),))).reactions if r.phase != "wait"]
    assert sum(r.weight for r in shown if r.skill in ("ear_perk", "perk_up") and r.hold_s >= 1.9) > .7  # it keeps its face still for whoever holds a telephone up to it
    assert odds(Cue("about_me", .3, "p2", 30., sure=.8, detail="praise"), speaking=True).get("still", 0) == 1  # it does not break off a sentence for that


def looks_out(p):
    """Its lookout, whose camera takes a picture in .6 s."""
    p.policy.lookout = Lookout(p.host, p.policy)
    p.policy.lookout.stills.want = lambda since, done, **_: asyncio.get_running_loop().call_later(.6, done, None)
    p.policy.lookout.tell = lambda content, scope, response: p.told.append(content)
    p.told = []


@pytest.mark.parametrize("comes", [False, True])
def test_somebody_it_cannot_see_calls_and_it_turns_to_the_voice(bank, virtual, comes):  # noqa: F811
    """The array hears them at 50 degrees to the right, and there may be a face or not. Asked to look at them, it says where it looks."""
    async def run():
        async with visit(bank, Crowd(p1=10.), reader=Knows()) as (p, v):
            looks_out(p)
            begin = time.monotonic()
            await says(p, v, "Loopy, I'm back here!", -50., "D1-S2", late=LATE)
            if comes:
                v.eyes.people = dict(p1=10., p2=-55.)
            await asyncio.sleep(LATE + .2)
            said = p.policy.follow("speaker")
            assert said["status"] == "set" and "to her right" in said["result"] and len(said["result"]) <= 160
            await asyncio.sleep(4.)
            yaw = np.array(p.robot.since(begin))[:, YAW]
            assert yaw.min() < (-40 if comes else -60) and [t["doing"] for t in p.told] == ["turning towards the voice, to her right"]
            if comes:
                assert p.body.run is None and v.mind.judge.whom.who == "p2" and company(p)["following"] == "the one on the right"

    virtual(run())


def test_a_stop_ends_the_turn_to_a_voice_as_it_ends_everything(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=10.), reader=Knows()) as (p, v):
            looks_out(p)
            await says(p, v, "Loopy, I'm back here!", -50., "D1-S2", late=LATE)
            while p.body.seeking is None or p.body.run is not p.body.seeking:
                await asyncio.sleep(.02)
            await asyncio.sleep(.25)
            p.policy.offer_words("stop", "Stop!", p.host.clock())
            await asyncio.sleep(1.)
            told = time.monotonic()
            await asyncio.sleep(2.)
            assert p.body.run is None and np.ptp(np.array(p.robot.since(told))[:, YAW]) < .5

    virtual(run())


@pytest.mark.parametrize("first,voice,theirs", [("Loopy, how are you?", "D1-S2", False), ("Loopy, how are you?", "D1-S1", True), ("Loopy, say hi to my friends.", "D1-S2", False)])
def test_another_voice_from_another_side_is_not_whoever_is_in_view(bank, virtual, first, voice, theirs):  # noqa: F811
    """Speech from a different direction cannot borrow the gaze of the only visible face. She may answer it, since it may be somebody whom she does not see."""
    async def run():
        async with visit(bank, Crowd(p1=14.), reader=Knows()) as (p, v):
            await says(p, v, first, 14., "D1-S1", late=LATE)
            await asyncio.sleep(2.)
            v.mind.scene.say(p.host.clock(), "a", "Quite well.")
            await asyncio.sleep(3.)
            await says(p, v, "You seem so purple.", -22., voice, late=LATE)
            await asyncio.sleep(LATE + 1.8)
            line = [*v.mind.judge.read.watcher.listener.lines.values()][-1]
            assert (line.who != "") is theirs and v.mind.floor(p.host.clock()) is True

    virtual(run())


def test_a_voice_is_known_by_its_side():
    """A film out of view became the second voice of the only one in view, whose eyes were then counted for it."""
    mind = LiveMind(None, None)
    mind.wake(0.)
    watcher = mind.judge.read.watcher
    one, name = SimpleNamespace(id="p1", bearing=14.), watcher.names.setdefault("p1", "p1")

    def voice(voice, bearing, again=None):
        return SimpleNamespace(voice=voice, bearing=bearing, again=again)
    watcher.whose.begin("D1-S1")
    for line, (heard, theirs) in enumerate(((voice("D1-S4", 75.), False), (voice("D1-S1", 10.), True), (voice("D1-S2", None), False), (voice("D1-S3", -22., -24.), False))):
        watcher._learn(line, heard, one, [one])
        assert (watcher.whose.owner(heard.voice) == name) is theirs, heard


def test_two_who_talk_to_each_other_are_looked_at_and_not_answered(bank, virtual):  # noqa: F811
    """What is said between them is no news for Loopy, nor whom it is with, and what is said to it is."""
    async def run():
        away = [math.inf, -math.inf]
        async with visit(bank, Crowd(p1=lambda at: dict(bearing=20., facing=not away[0] < at < away[1]), p2=-20.), reader=Knows()) as (p, v):
            await says(p, v, "Loopy, look at me!", 20., "D1-S1", late=LATE)
            await asyncio.sleep(2.)
            v.mind.scene.say(p.host.clock(), "a", "Here I am.")
            await asyncio.sleep(2.)
            away[:] = time.monotonic(), math.inf
            for words, where, voice in (("Bruno, did you lock the boathouse?", 20., "D1-S1"), ("Yes, and I fed the goat.", -20., "D1-S2"), ("Can you pass me the glue?", 20., "D1-S1")):
                await says(p, v, words, where, voice, late=LATE)
                await asyncio.sleep(.5)
                assert v.mind.floor(p.host.clock()) in (None, False)
            await asyncio.sleep(1.6)
            assert v.mind.floor(p.host.clock()) is False and v.mind.judge.whom.who == "p1"
            await says(p, v, "Loopy, nod twice.", -20., "D1-S2", late=LATE)
            await asyncio.sleep(LATE)
            assert v.mind.floor(p.host.clock()) is True and v.mind.ours(p.host.clock() - LATE - 1.5, p.host.clock())

    virtual(run())


@pytest.mark.parametrize("turns", [True, False])
def test_a_question_straight_on_a_remark_to_somebody_else_is_heard_as_one(bank, virtual, turns):  # noqa: F811
    """One line to the ears, since the pause is short. It is for Loopy if they turn to it, and for the other one if they do not."""
    async def run():
        away = [math.inf, -math.inf]
        crowd = Crowd(p1=lambda at: dict(bearing=20., facing=not away[0] < at < away[1]), p2=-20.)
        async with visit(bank, crowd, reader=Knows()) as (p, v):
            away[:] = time.monotonic(), math.inf
            remark = "and on Monday she liked the sound of the bells you said"
            await says(p, v, remark, 20., "D1-S1", seconds=3., late=LATE, turn="u")
            await asyncio.sleep(.3)
            away[1] = time.monotonic() if turns else math.inf
            await asyncio.sleep(.35)
            await says(p, v, "did you though", 20., "D1-S1", seconds=1.2, late=LATE, turn="u", before=remark)
            await asyncio.sleep(LATE + .4)
            assert len(v.mind.scene.lines) == 1
            assert v.mind.floor(p.host.clock()) is turns and (v.mind.question(p.host.clock()) is not None) is turns
            await says(p, v, "Loopy, how did you sleep?", 20., "D1-S1", late=LATE)
            await asyncio.sleep(LATE + .4)
            assert v.mind.question(p.host.clock()) == pytest.approx(p.host.clock() - LATE - .8, abs=.5)

    virtual(run())


def test_where_somebody_looks_after_they_have_spoken_says_nothing(bank, virtual):  # noqa: F811
    """The words are written down for a second longer. Whoever turned to Loopy in that second seemed to have looked at her all along."""
    async def run():
        done = [math.inf]
        async with visit(bank, Crowd(p1=lambda at: dict(bearing=20., facing=at > done[0]), p2=-20.), reader=Knows()) as (p, v):
            await says(p, v, "the harbour closes at six", 20., "D1-S1", seconds=1.4, late=LATE)
            done[0] = time.monotonic() + .3
            await asyncio.sleep(LATE + .4)
            assert [*v.mind.judge.read.watcher.listener.lines.values()][-1].looks < .2

    virtual(run())


def test_it_goes_on_listening_while_robotics_er_looks_for_something(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=20., p2=-20.), reader=Knows()) as (p, v):
            await says(p, v, "Loopy, look at me!", 20., "D1-S1", late=LATE)
            await asyncio.sleep(9.)
            effect = Effect("far", p.host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION, "look_at", p.host.clock() + 7.)
            p.host.outputs.look_at(effect, 0., 20., ttl=6.)
            await asyncio.sleep(1.2)
            assert p.body.lent is not None
            began = time.monotonic()
            await says(p, v, "Bruno, did you lock the boathouse?", 20., "D1-S1", seconds=1., late=LATE)
            await says(p, v, "Yes, and I fed the goat.", -20., "D1-S2", seconds=1., late=LATE)
            await asyncio.sleep(2.)
            assert p.body.lent is not None
            assert p.body.judging is v.mind and v.mind.floor(p.host.clock()) in (None, False)
            assert "fed the goat" in " ".join(line.words for line in v.mind.judge.read.watcher.listener.lines.values())
            assert np.ptp(np.array(p.robot.since(began + 1.))[:, :3], axis=0).max() < .5  # and nothing it hears moves the head meanwhile

    virtual(run())


def test_a_voice_that_is_counted_anew_is_no_second_person():
    """The diarizer begins again whenever it has missed some sound. Whoever is alone with Loopy stays alone."""
    ears = Listener()
    ears.hear(0, 0., 1., "Loopy, good morning.", voice="D1-S1", who="p1")
    ears.says(2., 3., "Morning.")
    assert "alone" in ears.hear(1, 4., 5., "The kiln is cold again.", voice="D2-S3", who="p1").why
    assert "alone" not in ears.hear(2, 6., 7., "Mine is not.", voice="D2-S4").why


def test_it_is_known_when_nobody_else_can_have_been_meant():
    """"Go to bed" without her name counts only then."""
    ears = Listener()
    ears.hear(0, 0., 1., "Good night, Loopy.", voice="D1-S1", who="p1")
    ears.hear(1, 4., 5., "Now go to bed.", voice="D1-S1", who="p1")
    assert ears.alone(3.7, 5.3) and ears.alone(0., 5.3) and not ears.alone(8., 9.)
    ears.hear(2, 7., 8., "After this song.", voice="D1-S2", who="p2")
    ears.hear(3, 9., 10., "No, go to bed.", voice="D1-S1", who="p1")
    assert ears.alone(3.7, 5.3) and not ears.alone(8.7, 10.3)


def test_her_name_and_nothing_else_is_a_call():
    assert all(only_calls(words) for words in ("Hey Loopy", "Loopy?", "Loopy, Loopy!", "Oh, hey, Loopy.", "Hey Loopy, over here!", "अरे लूपी"))
    assert not any(only_calls(words) for words in ("Loopy, sail on", "Loopy stop", "Loopy, what do you see?", "Hey", "This is Loopy", ""))


def test_how_much_speaks_for_it_that_anything_in_a_span_was_for_her():
    _, ears, t = talk(("a", "Bruno, did you paint the dragon?"), ("b", "Only the tail, the green ran out."), ("a", "Loopy, look to the left."), ("b", "The wings take ages."))
    last = max(x.began for x in ears.lines.values())
    assert ears.most(0, t) > 2 > max(ears.most(0, 4), ears.most(last, t)) and ears.most(t + 5, t + 9) is None

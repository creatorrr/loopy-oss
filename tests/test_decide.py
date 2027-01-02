"""The quick decision about every line: what it is told, what is made of its answers, and that it changes nothing in its shadow. All of it is made up, and nothing here asks anybody."""

import asyncio
import json
import logging
import math
import time
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest

from loopy.judgment.decide import (
    ABOUT,
    HER_QUESTIONS,
    QUESTIONS,
    Quick,
    far,
    moment,
    read,
    said_degrees,
    where,
)
from loopy.judgment.happened import Happened
from loopy.judgment.live import TOLD_LATE_S
from loopy.judgment.meant import ABOUT as ABOUT_HER
from loopy.judgment.meant import (
    LOOPY,
    OTHERS,
    UNCLEAR,
    Around,
    Line,
    Listener,
    Meant,
    answered,
)
from loopy.providers.decide import DecideClient, Decider, normalize
from loopy.providers.gpt_live import gpt_calls, quick_look
from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args
from tests.test_gemini_runtime import until
from tests.test_gpt_live import patient_rig
from tests.test_live_visits import Crowd, visit
from tests.test_stream_body import bank, virtual  # noqa: F401


def whole(questions=QUESTIONS, **chosen):
    """An answer to every question: each option that is named gets nearly all, or as much as is said with it."""
    out = {}
    for name, q in questions.items():
        picked, p = chosen.get(name, 0.02 if q["type"] == "noul" else next(iter(q["criteria"])) if q["type"] == "choice" else 2), .94
        if isinstance(picked, tuple):
            picked, p = picked
        if q["type"] == "noul":
            out[name] = dict(type="noul", noul=picked, confidence=.9)
            continue
        options = list(q["criteria"]) if q["type"] == "choice" else [str(i) for i in range(len(q["criteria"]))]
        rest = (1 - p) / (len(options) - 1)
        out[name] = dict(type=q["type"], probabilities={o: p if o == str(picked) else rest for o in options})
    return out


class Answers:
    """A decider that answers at once with what a table has for the words, or not at all."""
    up = True

    def __init__(self, table=()):
        self.table, self.asked, self.found = dict(table), [], []

    def ask(self, key, words, state, questions):
        self.asked.append((key, words, state))
        if words in self.table:
            self.found.append((key, words, normalize(dict(answers=whole(questions, **self.table[words])), questions), 150.))
        return True

    def answers(self):
        found, self.found = self.found, []
        return found

    def status(self):
        return dict(asked=len(self.asked))


LEFT = dict(verb="look", way="left", far=1, plain=.9)
RIGHT = LEFT | dict(way="right")


def room(words, *, second=None, ears=None, began=1., ended=2., **more):
    ears = ears or Listener()
    ears.second = second
    ears.hear(began, began, ended, words, **dict(who="p1", voice="D1-S1", others=True, looks=.5) | more)
    return ears


def goes(quick, ears, *times, own=(), facing=0.):
    out = []
    for t in times:
        quick.step(t, ears, own, facing=facing)
        out += quick.deeds(t)
    return out


# What is asked, and what is made of the answer


def test_a_line_is_told_with_what_is_known_then_and_nothing_else():
    state = moment([("A", "Hello")] * 12, "turn a bit", who="A", over=False, looks=0., bearing=-40., hidden=False, people=2, doing="dancing", ago=3.2, facing=-30., turned=0., lately=[("body", "begins to look right")])
    assert len(state["talk"]) == 8 and state["last_line"] == dict(who="A", words="turn a bit", finished=False)
    assert state["now"] == dict(people_in_view=2, voice_comes_from="40 degrees to her right", speaker_looks="elsewhere", loopy_is="dancing", loopy_last_spoke="3 seconds ago",
                                loopy_looks="30 degrees to her right", loopy_has_just="turned right", just_happened=["body begins to look right"])
    assert moment([], "Hi", facing=30., turned=0., asked=True)["now"]["loopy_has_just"] == "turned left, because she was asked to"
    assert moment([], "Hi")["now"] == {}


def test_an_answer_that_is_not_whole_is_none():
    good = whole()
    assert read(normalize(dict(answers=good), QUESTIONS)).verb == "none"
    for spoil in (lambda a: a.pop("verb"), lambda a: a["verb"].update(type="noul"), lambda a: a["verb"]["probabilities"].update(fly=.5), lambda a: a["takes_back"].update(noul=2),
                  lambda a: a["way"].update(probabilities={"left": .3}), lambda a: a["tone"].update(probabilities=None)):
        bad = json.loads(json.dumps(good))
        spoil(bad)
        assert normalize(dict(answers=bad), QUESTIONS) is None and read(None) is None


@pytest.mark.parametrize("words,degrees", [("turn ten degrees left", 10), ("another twenty five degrees", 25), ("90° to the right", 90), ("12.5 degrees", 12.5), ("a hundred degrees", 100), ("a few degrees", None),
                                          ("turn left", None), ("two minutes", None)])
def test_a_number_that_somebody_says_is_read_and_not_guessed(words, degrees):
    assert said_degrees(words) == degrees


@pytest.mark.parametrize("words,value", [("Five more.", 5), ("And back by fifteen.", 15), ("Back by 5.5 degrees", 5.5),
                                         ("Twenty-four more please.", 24), ("Back by noon.", None), ("Do five more.", None),
                                         ("One hundred more.", None), ("Look back.", None), ("No more.", None)])
def test_a_bare_relative_angle_is_only_for_a_turn(words, value):
    from loopy.judgment.decide import turn_offset

    assert turn_offset(words) == value


@pytest.mark.parametrize("words,side,heading", [("Five more.", RIGHT, -39.), ("And back by fifteen.", LEFT, -19.)])
def test_the_distance_they_ask_for_wins_over_an_estimate_and_the_previous_rest(words, side, heading):
    quick = Quick(Answers({words: side | dict(mended="too_far")}), "on")
    quick.rest, quick.turned, quick.turned_at, quick.for_them = -34., -44., 2., True
    deed, = goes(quick, room(words), 2.6, 2.7, 3.2, 3.3, facing=-34.)
    assert deed.to == heading
    _, call = gpt_calls(deed, -34.)
    assert call["movement"] == "look_" + side["way"]
    assert call["degrees"] == abs(heading + 34.)


def test_how_far_is_a_mean_of_neighbours_and_never_of_both_ends():
    assert far({"1": 1.}) == 14 and 14 < far({"1": .5, "2": .5}) < 30 and far({"0": .45, "4": .55}) == pytest.approx(120)


@pytest.mark.parametrize("way,degrees,mended,now,before,ends", [
    ("left", 14, "no", 0, 0, 14), ("left", 30, "no", 30, 0, 60), ("right", 30, "wrong_side", 30, 0, -30), ("right", 30, "no", 30, 0, 0), ("left", 120, "no", 0, 0, 66),
    ("right", 30, "too_far", 30, 0, 15), ("right", 6, "too_far", 30, 0, 24), ("right", 14, "too_far", 10, 0, 5), ("back", 30, "no", -30, 5, 5), ("ahead", 30, "no", 40, 0, 0)])
def test_where_a_turn_ends_is_counted_here(way, degrees, mended, now, before, ends):
    assert where(way, degrees, mended, now, before) == ends


# Beside the rules


def test_in_its_shadow_it_judges_nothing_and_moves_nothing(caplog):
    plain, line = room("Turn a bit to the left"), "Turn a bit to the left"
    quick = Quick(Answers({line: LEFT | dict(for_whom="others")}), "shadow")
    ears = room(line, second=quick.meant)
    with caplog.at_level(logging.INFO, "loopy.decide"):
        assert goes(quick, ears, 2.1, 2.6, 2.7) == [] and quick.meant(ears.lines[1.], ears.lines[1.].meant) == plain.lines[1.].meant
    assert quick.status()["lines"] == 1 and not quick.pending(ears.lines[1.])
    [row] = caplog.records
    assert "look 0.94 left" in row.getMessage() and "Turn" not in row.getMessage()  # what it was, and never the words


def judged(kind, points, p, words="The harbour smells of paint again.", **more):
    """What a line counts as that the rules give so many points and the decision finds so likely for her."""
    quick, line = Quick(Answers(), "on"), Line(1., 2., words)
    quick.known[("room", 1.)] = read(normalize(dict(answers=whole(for_whom=("loopy", p), **more)), QUESTIONS)), words, 150., 2., True
    return quick.meant(line, Meant(kind, points, ("sign",)))


def test_the_rules_alone_hold_no_line_back_that_is_rather_for_her():
    """Otherwise her voice would be muted for a question that is hers, and the look that was asked for in it dropped as said to others."""
    assert judged(OTHERS, -4.6, .92).kind == LOOPY and judged(OTHERS, -8.8, .92).kind == LOOPY
    for points in (-1.6, -4.6, -30.):
        maybe = judged(OTHERS, points, .51)
        assert maybe.kind == UNCLEAR and answered(Line(1., 2., "x", meant=maybe)) and maybe.why == ("sign", "decided")
    assert judged(OTHERS, -4.6, .2) == Meant(OTHERS, -4.6, ("sign",)) and judged(ABOUT_HER, -4., .3).kind == ABOUT_HER  # but where neither has it for her, it is not


def test_its_own_doubt_holds_no_line_back_that_the_rules_know_for_hers():
    assert judged(LOOPY, 8., .03) == Meant(LOOPY, 8., ("sign",)) and judged(LOOPY, 8., .55).points == 8.  # "Loopy, ...". A call by name outweighs nearly everything
    assert judged(LOOPY, 2., .3) == Meant(LOOPY, 2., ("sign",)) and judged(UNCLEAR, 0., .25) == Meant(UNCLEAR, 0., ("sign",)) and judged(OTHERS, -1.6, .45) == Meant(OTHERS, -1.6, ("sign",))  # between the two they go on


def test_the_log_has_the_answer_the_rules_and_what_came_of_both(caplog):
    words, rows = "The harbour smells of paint again.", []
    for mode in ("on", "shadow"):
        quick = Quick(Answers({words: dict(for_whom=("loopy", .05))}), mode)
        ears = room(words, second=quick.meant if mode == "on" else None)
        ears_too = lambda: room(words, second=ears.second, ears=ears)  # noqa: B023, E731
        with caplog.at_level(logging.INFO, "loopy.decide"):
            for t in (2.6, 2.7):
                quick.step(t, ears, ())
                ears_too()
            quick.told.clear()
            quick.step(2.8, ears, ())
        rows.append(caplog.records[-1].getMessage())
    rules = room(words).lines[1.].meant
    assert f"for her 0.05 (rules {rules.kind} {rules.points:.1f}, both unclear -1.5), none" in rows[0] and f"(rules {rules.kind} {rules.points:.1f}), none" in rows[1]


class Anything(Answers):
    """One that can be asked whatever one likes."""
    ANYTHING = True


UP = "Alright, up you go."


@pytest.mark.parametrize("feel", ["off", "shadow"])
def test_a_line_tells_the_body_of_hands_and_eyes_whatever_its_words(feel):
    quick = Quick(Anything({UP: dict(hands="takes"), "Isn't that something?": dict(eyes="stay", for_whom=("others", .9)), "Hm.": dict(eyes=("release", .5)), "Enough riddles, the kettle sings.": dict(game="over")}), "on", feel)
    ears = room(UP)
    goes(quick, ears, 2.1)
    assert not quick.signs  # it may go on: "let me get you a ladder"
    goes(quick, ears, 3., 3.1, 3.2)
    [sign] = quick.signs
    assert (sign.of, sign.what, sign.ended) == ("hands", "takes", 2.) and sign.loopy > .9
    goes(quick, room("Isn't that something?", ears=ears, began=4., ended=5.), 6., 6.1)
    goes(quick, room("Hm.", ears=ears, began=7., ended=8.), 9., 9.1)
    goes(quick, room("Enough riddles, the kettle sings.", ears=ears, began=10., ended=11.), 12., 12.1)
    assert [(s.of, s.what, s.loopy > .5) for s in quick.signs] == [("hands", "takes", True), ("eyes", "stay", False), ("game", "over", True)]
    assert quick.known["room", 1.][0].kind == LOOPY  # and all the rest is known as ever


def test_who_has_only_learned_the_old_questions_is_asked_no_others():
    quick = Quick(Answers({UP: {}}), "on")
    goes(quick, room(UP), 3., 3.1)
    assert quick.questions == QUESTIONS and not quick.signs and quick.known


def test_a_doubt_keeps_her_voice_back_and_drops_nothing_that_was_asked():
    """A wish for a look may get next to nothing of the decision while the rules have it open. Then the look must not be dropped as said to others."""
    for kind, points in ((UNCLEAR, 0.), (UNCLEAR, 1.2), (LOOPY, 2.9)):
        doubted, ears = judged(kind, points, .04), Listener()
        ears.second = lambda line, meant, doubted=doubted: doubted
        ears.hear(1., 1., 2., "Under the sail, look at me", who="p1", others=True)
        assert not ears.floor(2.5, waited=True) and not ears.floor(2.5, waited=True, kept=5) and ears.ours(0., 3.)


def test_a_line_that_neither_knows_for_hers_does_not_end_a_hush():
    ears = Listener()
    ears.hear(1., 1., 2., "Be quiet, Loopy", who="p1", others=True)
    ears.second = lambda line, meant: judged(UNCLEAR, 0., .55)
    ears.hear(4., 4., 5., "It could be the anchor", who="p1", others=True)
    assert ears.lines[4.].meant.kind == UNCLEAR and not ears.floor(5.5, waited=True)
    ears.second = lambda line, meant: judged(UNCLEAR, 0., .9)
    ears.hear(7., 7., 8., "What do you think it is", who="p1", others=True)
    assert ears.floor(8.5, waited=True)


def test_without_an_answer_everything_is_as_the_rules_have_it():
    words = "The harbour smells of paint again."
    ears = room(words, second=(silent := Quick(Answers(), "on")).meant)
    goes(silent, ears, 2.6, 3.4)
    assert room(words, second=silent.meant, ears=ears).lines[1.].meant == room(words).lines[1.].meant
    quick = Quick(Answers({words: dict(for_whom=("loopy", .97))}), "on")
    ears = room(words, second=quick.meant, looks=0.)
    goes(quick, ears, 2.6, 2.7)
    assert room(words, second=quick.meant, ears=ears, looks=0.).lines[1.].meant.kind == LOOPY
    assert room("Loopy, here is a better riddle about the walrus", second=quick.meant).lines[1.].meant.why == room("Loopy, here is a better riddle about the walrus").lines[1.].meant.why  # another line by now


def test_her_voice_waits_for_an_answer_that_is_on_its_way_and_not_for_long():
    quick, ears = Quick(Answers(), "on"), Listener()
    ears.second, ears.pending = quick.meant, quick.pending
    ears.hear(1., 1., 2., "It smells of paint again", who="p1", others=True, looks=.5)
    quick.step(3.8, ears, ())  # the words are there and have just been asked about
    assert ears.floor(3.8) is None and ears.floor(3.8, waited=True) is not None
    quick.step(4.3, ears, ())
    assert ears.floor(4.3) is not None
    quick.decider.up = False  # and for nobody who does not answer
    ears.hear(5., 5., 6., "And the boat before it", who="p1", others=True, looks=.5)
    quick.step(7.8, ears, ())
    assert ears.floor(7.8) is not None
    ears = room("It smells of paint again", second=(shadow := Quick(Answers(), "shadow")).meant)
    ears.pending = shadow.pending
    shadow.step(3.8, ears, ())
    assert ears.floor(3.8) is not None


def test_a_voice_stays_the_same_person_when_she_looks_elsewhere():
    """Whoever sends her eyes elsewhere says the next thing from out of view, and must not become somebody new by that."""
    quick, ears = Quick(Answers(), "shadow"), room("Look over there", voice="D1-S1", who="p1")
    goes(quick, ears, 2.6)
    ears.hear(4., 4., 5., "No, further", voice="D1-S1", who="", hidden=True, others=True)
    ears.hear(6., 6., 7., "What is it", voice="D1-S2", who="", hidden=True, others=True)
    goes(quick, ears, 7.6)
    asked = {state["last_line"]["words"]: state for *_, state in quick.decider.asked}
    assert asked["No, further"]["last_line"]["who"] == "person 1" == asked["No, further"]["talk"][0].partition(":")[0] and asked["What is it"]["last_line"]["who"] == "person 2"


def test_it_is_told_that_she_looks_away_because_somebody_wanted_it():
    def told(asked):
        quick, ears = Quick(Answers(), "shadow"), Listener()
        for n in range(40):
            quick.step(n / 10, ears, (), facing=min(40., 4. * n), asked=asked and n < 20)
        room("And now?", ears=ears, began=3.2, ended=3.9)
        quick.step(4., ears, (), facing=40.)
        return quick.decider.asked[-1][2]["now"]["loopy_has_just"]
    assert told(True) == "turned left, because she was asked to" and told(False) == "turned left"


def test_a_line_is_done_once_however_often_it_grows():
    quick = Quick(Answers({w: LEFT for w in ("Turn a bit left", "Turn a bit left please")}), "on")
    ears = room("Turn a bit left", ended=2.)
    first = goes(quick, ears, 2.1, 2.6, 2.7)
    room("Turn a bit left please", ears=ears, ended=2.4)
    assert [(d.verb, d.what, round(d.to)) for d in first] == [("look", "left", 14)] and goes(quick, ears, 2.9, 3.) == []


def test_no_turn_begins_before_the_word_that_says_which_way():
    """In made-up talks with the app "look to your" went to the wrong side, a third of a second before the last word was written down."""
    right = RIGHT
    quick = Quick(Answers({"Look to your": LEFT | dict(way=("left", .8)), "Look to your right": right}), "on")
    ears = room("Look to your")
    assert goes(quick, ears, 2.6, 2.7, 2.9) == []
    room("Look to your right", ears=ears)
    assert [d.what for d in goes(quick, ears, 3., 3.1)] == ["right"]
    voice = LEFT | dict(way="voice")
    quick, ears = Quick(Answers({"Could you face": voice, "Could you face my tailor Hugo": voice | dict(way="other")}), "on"), room("Could you face")
    first = goes(quick, ears, 2.6, 2.7, 2.9)
    room("Could you face my tailor Hugo", ears=ears)
    assert first + goes(quick, ears, 3.2, 3.3, 4.2) == []  # and it is not the speaker who is meant
    for words, done in (("Past the lighthouse and the", False), ("Over there", True)):  # nothing more comes, so that was it, and where it breaks off nobody guesses
        quick, ears = Quick(Answers({words: right}), "on"), room(words)
        assert [bool(goes(quick, ears, t, t + .1)) for t in (2.6, 2.9, 3.4)] == [False, False, done]
    assert goes(Quick(Answers({"Look left": LEFT}), "on"), room("Look left", ended=2.), 6., 6.1) == []  # nobody waits for it any more
    assert not goes(Quick(Answers({"Look left": LEFT | dict(way=("left", .4))}), "on"), room("Look left"), 2.6, 2.7)


@pytest.mark.parametrize("words", ["Look 10 degrees down.", "Look up.", "Look up again.", "Look back down.",
                                   "Turn further up", "Tilt ten degrees up", "नीचे देखो"])
def test_vertical_turn_does_not_also_go_back_to_the_previous_horizontal_target(words):
    quick = Quick(Answers({words: LEFT | dict(way="back")}), "on")
    assert not goes(quick, room(words), 2.6, 2.7, 3.2, 3.3, facing=32.)


def test_sides_after_a_tilt_are_for_the_roll_controller_only():
    first, second, third = "Tilt your head to the left.", "To the right.", "And left again."
    quick, ears = Quick(Answers({first: LEFT, second: RIGHT, third: LEFT}), "on"), room(first)
    assert not goes(quick, ears, 2.6, 2.7, 3.2, 3.3)
    room(second, ears=ears, began=4., ended=4.8)
    assert not goes(quick, ears, 5.4, 5.5, 6., 6.1)
    room(third, ears=ears, began=7., ended=8.)
    assert not goes(quick, ears, 8.6, 8.7, 9.2, 9.3)


@pytest.mark.parametrize("follow,began,who,voice", [
    ("Look to the right.", 4., "p1", "D1-S1"),
    ("To the right.", 4., "p2", "D1-S2"),
    ("To the right.", 10., "p1", "D1-S1"),
])
def test_tilting_leaves_an_independent_look_available(follow, began, who, voice):
    first = "Tilt your head to the left."
    quick, ears = Quick(Answers({first: LEFT, follow: RIGHT}), "on"), room(first)
    assert not goes(quick, ears, 2.6, 2.7, 3.2, 3.3)
    room(follow, ears=ears, began=began, ended=began + 1, who=who, voice=voice)
    [deed] = goes(quick, ears, began + 1.6, began + 1.7, began + 2.2, began + 2.3)
    assert deed.what == "right"


@pytest.mark.parametrize("side,first,next_angle", [(LEFT, 21., 36.), (RIGHT, -9., -24.)])
def test_make_it_thirty_changes_the_total_even_when_the_local_words_split(side, first, next_angle):
    initial, correction = f"Turn fifteen degrees {side['way']}.", "Actually, make it thirty."
    quick = Quick(Answers({initial: side, correction: side | dict(far=3)}), "on")
    ears = room(initial)
    [deed] = goes(quick, ears, 2.6, 2.7, facing=6.)
    assert deed.to == first
    room(correction, ears=ears, began=2.8, ended=4.)
    [deed] = goes(quick, ears, 4.6, 4.7, 5.2, 5.3, facing=first)
    assert deed.to == next_angle and gpt_calls(deed, first)[1]["degrees"] == 15.


@pytest.mark.parametrize("side", [LEFT, RIGHT])
def test_angular_revision_before_the_first_turn_begins(side):
    from loopy.judgment.decide import said_degrees

    initial, correction = f"Turn fifteen degrees {side['way']}.", "Actually, make it thirty."
    assert said_degrees(initial + " " + correction) == 30.
    assert said_degrees(initial + " Hold it for two seconds. " + correction) == 15.
    assert said_degrees(initial + " Make it thirty seconds.") == 15.
    quick, ears = Quick(Answers({initial: side | dict(way=(side['way'], .56)), correction: side | dict(far=3)}), "on"), room(initial)
    assert not goes(quick, ears, 2.6, 2.7, facing=6.)
    room(correction, ears=ears, began=2.8, ended=4.)
    [deed] = goes(quick, ears, 4.6, 4.7, 5.2, 5.3, facing=6.)
    assert deed.to == (36. if side == LEFT else -24.)
    assert gpt_calls(deed, 6.)[1]["degrees"] == 30.


@pytest.mark.parametrize("same,delay,facing", [(False, .7, 0.), (True, 3., 0.), (True, .7, 62.)])
def test_a_new_speaker_a_pause_or_a_clipped_target_cannot_revise_the_previous_turn(same, delay, facing):
    words = "Turn fifteen degrees left."
    quick, ears = Quick(Answers({words: LEFT}), "on"), room(words)
    assert goes(quick, ears, 2.6, 2.7, facing=facing)
    at = 2 + delay
    room("Actually make it twenty.", ears=ears, began=at, ended=at + 1,
         who="p1" if same else "p2", voice="D1-S1" if same else "D1-S2")
    assert quick._revised_target(ears.lines[at], "left") is None


@pytest.mark.parametrize("question", ["What is on your left?", "Can you see the wall to the right?", "Is there a violin on your left?"])
def test_a_question_about_the_camera_does_not_trigger_a_local_turn(question):
    assert not goes(Quick(Answers({question: LEFT}), "on"), room(question), 2.6, 2.7, 3.2, 3.3)
    request = "Turn left and tell me what is there."
    assert goes(Quick(Answers({request: LEFT}), "on"), room(request), 2.6, 2.7, 3.2, 3.3)


def test_a_second_axis_must_be_named_but_can_be_named_in_either_language():
    from loopy.judgment.decide import vertical_only

    for words in ("Look down and to the left", "Turn right then look up", "Look up and बाएँ देखो", "Turn back"):
        assert not vertical_only(words)


def test_who_goes_on_in_the_same_breath_may_turn_it_round():
    quick = Quick(Answers({"Turn left": LEFT | dict(far=2), "Turn left I mean the right side": RIGHT | dict(far=2, mended="wrong_side")}), "on")
    ears = room("Turn left")
    assert [d.to for d in goes(quick, ears, 2.6, 2.7)] == [pytest.approx(30, abs=4)]
    room("Turn left I mean the right side", ears=ears, ended=3.)
    assert [d.to for d in goes(quick, ears, 3.6, 3.7, facing=25.)] == [pytest.approx(-30, abs=4)]  # from where she was, and not from where she has got to


def test_her_own_words_are_written_down_and_move_nothing(caplog):
    said = lambda t: [dict(words="I'm", whole="I'm looking right now.", ago=round(t - 4.5, 2), ended=0., speaking=True)]  # noqa: E731
    quick = Quick(Answers({"I'm looking right now.": RIGHT}), "on")
    with caplog.at_level(logging.INFO, "loopy.decide"):
        assert [goes(quick, Listener(), t, own=said(t)) for t in (5., 5.1, 5.2)] == [[], [], []]
    assert "Would look right" in caplog.text


@pytest.mark.parametrize("asked,ends", [(False, -4.), (True, -39.)])
def test_only_a_turn_that_was_asked_for_is_put_right(asked, ends):
    """She has just looked from one of two people to the other by herself, and "the harp stands on the right" is no correction of that."""
    quick, ears = Quick(Answers({"The harp stands on the right": RIGHT | dict(mended="wrong_side")}), "on"), Listener()
    for t, facing in ((0., -25.), (.5, -25.), (1., 0.), (1.1, 10.), (1.5, 10.)):
        quick.step(t, ears, (), facing=facing, asked=asked)
    room("The harp stands on the right", ears=ears, began=2., ended=3.)
    [deed] = goes(quick, ears, 3.6, 3.7, facing=10.)
    assert deed.to == pytest.approx(ends, abs=1.5)


@pytest.mark.parametrize("first,final,side", [
    ("Turn to the left", "Turn to the left.", LEFT),
    ("No to the right", "No, to the right.", RIGHT),
    ("लूपी थोड़ा दाएँ देखो", "Loopy, thoda दाएं देखो।", RIGHT),
])
def test_another_caption_of_the_same_request_cannot_adjust_the_angle(first, final, side):
    quick = Quick(Answers({first: side | dict(far=2), final: side | dict(far=0)}), "on")
    ears = room(first)
    out = goes(quick, ears, 2.6, 2.7)
    room(final, ears=ears, ended=2.25)
    out += goes(quick, ears, 3.1, 3.2, facing=12.)
    assert [(d.what, d.again) for d in out] == [(side["way"], False)]


@pytest.mark.parametrize("first,final,side", [
    ("right", "Look to the right.", RIGHT),
    ("Look right", "Loopy, could you turn to your right, please?", RIGHT),
    ("And now to the other side", "And now to the other side.", LEFT),
])
def test_rehearing_a_direction_while_turning_cannot_double_or_reverse_it(first, final, side):
    quick = Quick(Answers({first: RIGHT | dict(far=2), final: side | dict(far=0)}), "on")
    ears = room(first)
    [original] = goes(quick, ears, 2.6, 2.7)
    room(final, ears=ears, ended=2.5)
    assert original.what == "right" and not goes(quick, ears, 3.1, 3.2, facing=-20.)


def test_words_that_come_after_the_side_still_say_how_far():
    """A word comes every quarter of a second, so the look begins at "turn left". Without the rest of the line it would go 27 degrees for "turn left ten degrees" and stay there."""
    first, then = LEFT | dict(far=2), LEFT | dict(far=0)
    quick = Quick(Answers({"Turn left": first, "Turn left just a hair": then, "Turn left just a hair okay": first}), "on")
    ears = room("Turn left")
    out = goes(quick, ears, 2.6, 2.7)
    room("Turn left just a hair", ears=ears, ended=3.)
    out += goes(quick, ears, 3.6, 3.7, facing=12.)
    room("Turn left just a hair okay", ears=ears, ended=5.)
    out += goes(quick, ears, 5.6, 5.7, facing=8.)  # and by then she has long been where she was to go
    assert [(d.what, round(d.to), d.again) for d in out] == [("left", 30, False), ("left", 6, True)]


def test_a_line_that_goes_on_is_not_taken_for_one_that_is_over():
    """While somebody speaks the end of the line is always some .42 s ago, since the listener knows of it so late."""
    quick = Quick(Answers({"Look left": LEFT}), "on")
    ears = Listener()
    for t in (2., 2.1, 2.2):
        room("Look left", ears=ears, ended=t - .45)
        assert goes(quick, ears, t) == []
    assert [d.what for d in goes(quick, ears, 2.4, 2.5)] == ["left"] and [state["last_line"]["finished"] for *_, state in quick.decider.asked] == [False, True]


def test_a_sentence_of_hers_is_asked_about_once_however_its_beginning_is_rounded():
    quick = Quick(Answers(), "on")
    for t in (5., 5.083, 5.166, 5.249, 5.332):
        quick.step(t, Listener(), [dict(words="Well", whole="Well, well.", ago=round(t - 4.551, 2), ended=0., speaking=True)])
    assert len(quick.decider.asked) == 1


def test_two_sentences_of_hers_that_begin_together_are_asked_about_once_each():
    """Under one key the two would take turns, and each would be news after the other on every tick."""
    quick = Quick(Answers({"It has sails.": {}, "Oh, that's a serious turnip.": {}}), "on")
    for n in range(40):
        t = 5. + n / 12
        quick.step(t, Listener(), [dict(words=words, whole=words, ago=round(t - 4.551, 2), ended=round(n / 12, 2), speaking=False) for words in ("It has sails.", "Oh, that's a serious turnip.")])
    assert sorted(words for _, words, _ in quick.decider.asked) == ["It has sails.", "Oh, that's a serious turnip."]


def test_a_look_that_nobody_was_there_to_begin_is_dropped():
    quick, ears = Quick(Answers({"Look left": LEFT}), "on"), room("Look left")
    for t in (2.6, 2.7):
        quick.step(t, ears, ())
    assert len(quick.waiting) == 1 and quick.deeds(12.) == []


def test_an_answer_to_the_first_word_does_not_judge_the_whole_line():
    line = "Can you row a boat with a walrus in it, or does it row away with you"
    quick = Quick(Answers({"Can": dict(for_whom=("loopy", .96))}), "on")
    ears = room("Can", second=quick.meant, looks=0.)
    goes(quick, ears, 2.6, 2.7)
    assert ears.lines[1.].meant.kind != LOOPY and room("Can", second=quick.meant, ears=ears, looks=0.).lines[1.].meant.kind == LOOPY
    assert room(line, second=quick.meant, ears=ears, looks=0.).lines[1.].meant == room(line, looks=0.).lines[1.].meant


def test_an_answer_stays_when_the_first_word_of_the_line_goes():
    """The ears and the transcript may not agree where a line begins, and it is still the same line."""
    quick = Quick(Answers({"Would you call that": dict(for_whom=("loopy", .96))}), "on")
    ears = room("Would you call that", second=quick.meant, looks=0.)
    goes(quick, ears, 2.6, 2.7)
    assert "decided" in room("call that a kazoo", second=quick.meant, ears=ears, looks=0.).lines[1.].meant.why
    assert "decided" not in room("a kazoo or a", second=quick.meant, ears=ears, looks=0.).lines[1.].meant.why


def test_an_answer_that_is_lost_is_asked_for_once_more():
    table = Answers()
    quick, ears = Quick(table, "on"), room("Look left")
    assert goes(quick, ears, 2.6, 2.7, 3.) == [] and len(table.asked) == 1
    table.table["Look left"] = LEFT
    assert [d.what for d in goes(quick, ears, 3.6, 3.7)] == ["left"]
    assert goes(quick, ears, 4.6, 5.6, 6.6) == [] and len(table.asked) == 2


def test_only_a_plain_look_is_done_at_once():
    look = lambda **more: LEFT | dict(way="voice") | more  # noqa: E731
    lines = {"look at me": look(), "look at me and then at the lamp": look(plain=.1), "look at Tom": look(way="other"), "what is behind you": look(way="around"), "nod": dict(verb="move", movement="nod", plain=.95),
             "go to bed": dict(verb="myself"), "is it raining": dict(verb="think"), "they said turn left": LEFT | dict(for_whom="others")}
    done = {w: [d.what for d in goes(Quick(Answers({w: a}), "on"), room(w), 2.6, 2.7)] for w, a in lines.items()}
    assert done == {w: ["voice"] * (w == "look at me") for w in lines}


def test_whoever_is_first_looks_and_the_other_one_leaves_it():
    def on(t=2.6, words="Look left"):
        quick, ears = Quick(Answers({words: LEFT, "And up": dict(verb="move", movement="look_up")}), "on"), room(words)
        quick.step(t, ears, ())
        quick.step(t + .1, ears, ())
        return quick, ears
    quick, ears = on()
    assert quick.deeds(2.7) and not quick.helper_looks("left", 2.2) and not quick.helper_looks("right", 2.2) and not quick.helper_looks("voice", 1.8)  # passed on while it was still being said
    assert quick.helper_looks(None, 2.2)  # a person by name is a better aim
    room("And up", ears=ears, began=4., ended=4.5)
    goes(quick, ears, 5.2)
    assert not quick.helper_looks("left", 4.6) and quick.helper_looks("right", 4.6)  # the same once more is still the first line. Another look is for what was said since
    for what in ("left", None):
        quick, ears = on()
        assert quick.helper_looks(what, 1.9) and quick.deeds(2.7) == []
    quick, ears = on()
    assert quick.helper_looks(None, .9) and quick.deeds(2.7)  # which was for something said before this line
    quick, ears = on()
    [deed] = quick.deeds(2.7)
    quick.came_to_nothing(deed)
    assert quick.helper_looks("left", 2.2)


def test_what_comes_after_a_look_in_the_same_breath_is_open_to_the_helper():
    """Two wishes with a breath between them are one line. The decision begins with the first, and if it finds the rest not plain that is still to be done."""
    both = "Look left Or rather, right"
    quick, ears = Quick(Answers({"Look left": LEFT, both: RIGHT | dict(plain=.5)}), "on"), room("Look left")
    assert [d.what for d in goes(quick, ears, 2.6, 2.7)] == ["left"] and not quick.helper_looks("right", 2.2)
    room(both, ears=ears, ended=4.)
    assert goes(quick, ears, 4.6, 4.7, 5.6) == [] and not quick.helper_looks("left", 4.2)
    assert quick.helper_looks("right", 4.2) and quick.helper_looks("left", 4.2)  # and once more to the left after that


def test_a_way_is_free_again_once_she_has_looked_another():
    log = Happened()
    assert log.claim(("look", "left"), "room", 1.) and not log.claim(("look", "left"), "helper", 2.)
    assert log.claim(("look", "right"), "room", 3.) and log.claim(("look", "left"), "helper", 5.)


def test_two_who_call_her_eyes_to_themselves_one_after_the_other_are_two_wishes():
    quick, ears = Quick(Answers({"Look at me": dict(verb="look", way="voice", plain=.9)}), "on"), room("Look at me")
    assert goes(quick, ears, 2.6, 2.7) and not quick.helper_looks("voice", 2.2)
    room("No, me", ears=ears, began=3.2, ended=3.8, who="p2", voice="D1-S2")
    assert goes(quick, ears, 4.5) == [] and quick.helper_looks("voice", 4.)


def test_a_song_does_not_turn_her():
    """A turn ends the dance, and "turn to the right" may be sung. The helper hears the difference. Her eyes may go to whoever calls them, since the dance goes on then."""
    for words, way, moves in (("Turn to the right", "right", False), ("Look straight ahead", "ahead", False), ("Look at me", "voice", True)):
        for song in (True, False):
            quick, ears = Quick(Answers({words: dict(verb="look", way=way, plain=.9)}), "on"), room(words)
            for t in (2.6, 2.7):
                quick.step(t, ears, (), doing="dancing", song=song)
            assert bool(quick.deeds(2.7)) == (moves or not song)
            assert song and not moves or not quick.helper_looks(way, 2.2)  # and then it is still the helper's


def test_the_names_of_people_she_can_call_become_letters():
    ears = room("Petra has sold Tom a tuba")
    ears.names = ("Petra", "Tom")
    ears.says(.2, .6, "Hello, Petra.")
    quick = Quick(Answers(), "shadow")
    goes(quick, ears, 2.5)
    [(_, _, state)] = quick.decider.asked
    assert "Petra" not in json.dumps(state) and "Tom" not in json.dumps(state) and state["last_line"]["words"] == "A has sold B a tuba" and state["talk"] == ["Loopy: Hello, A."]
    quick = Quick(Answers(), "shadow")
    for who, what in (("book", "person Petra: kept"), ("helper", "has the answer to whereabouts: the third boathouse"), ("body", "begins to follow Petra")):
        quick.happened.note(who, what, 2.)
    goes(quick, ears, 2.6)
    assert quick.decider.asked[0][2]["now"]["just_happened"] == ["body begins to follow A"]  # and not whom her book knows, nor what was looked up


def test_nobody_she_remembers_is_named_when_they_are_not_there():
    ears = room("Did Tom tell you about Aunt Quill")
    ears.names = ("Petra",)
    ears.says(.2, .6, "Tom says hello.")
    quick = Quick(Answers(), "shadow")
    quick.private = lambda: ("Tom", "Aunt Quill", "", None)
    goes(quick, ears, 2.5)
    [(_, _, state)] = quick.decider.asked
    assert "Tom" not in json.dumps(state) and "Quill" not in json.dumps(state) and state["last_line"]["words"] == "Did C tell you about A"
    from loopy.runtime.app import known_by_name

    host = SimpleNamespace(memory=SimpleNamespace(names=lambda: ["Tom"]), faces=SimpleNamespace(gallery=SimpleNamespace(people=[SimpleNamespace(name="Petra")])),
                           diarization=SimpleNamespace(voice=SimpleNamespace(gallery=SimpleNamespace(profiles={"Quill": 1}))))
    assert known_by_name(host) == ("Tom", "Petra", "Quill") and known_by_name(SimpleNamespace()) == ()


# Asking


def client(answer):
    return DecideClient("no key", transport=httpx.MockTransport(answer))


async def test_asking_never_waits_and_only_the_newest_words_of_a_line_do():
    gate, seen = asyncio.Event(), []

    async def slow(request):
        seen.append(json.loads(request.content)["input"])
        await gate.wait()
        return httpx.Response(200, json=dict(answers=whole(HER_QUESTIONS), usage=dict(total_input_tokens=1000)))
    d = Decider(client(slow), context=ABOUT)
    for k in range(3):
        d.ask(k, "x", f"line {k}", HER_QUESTIONS)
    for n in range(5):
        assert d.ask("one", f"{n}", f"words {n}", HER_QUESTIONS)
    assert d.answers() == [] and not d.up
    await asyncio.sleep(.05)
    assert len(seen) == 3
    gate.set()
    await until(lambda: len(d.found) == 4)
    assert [w for *_, w in (s.rpartition("\n") for s in seen)] == ["line 0", "line 1", "line 2", "words 4"] and d.up and d.usd == pytest.approx(4e-4)
    await d.close()


async def test_who_does_not_answer_is_left_alone_for_a_while(caplog):
    now, calls = [100.], []

    def broken(request):
        calls.append(1)
        return httpx.Response(200, json={}) if len(calls) == 2 else httpx.Response(503) if len(calls) < 4 else httpx.Response(200, json=dict(answers=whole(HER_QUESTIONS), usage={}))
    d = Decider(client(broken), clock=lambda: now[0])
    for k in range(3):
        d.ask(k, "x", "s", HER_QUESTIONS)
        await until(lambda k=k: d.faults == k + 1)
    assert not d.ask(9, "x", "s", HER_QUESTIONS) and not d.up and len(calls) == 3
    now[0] += 21
    assert d.ask(9, "x", "s", HER_QUESTIONS)
    await until(lambda: d.up)
    d.usd = d.budget
    with caplog.at_level(logging.WARNING, "loopy.decide"):
        assert not d.up and not d.ask(10, "x", "s", HER_QUESTIONS) and not d.ask(11, "x", "s", HER_QUESTIONS)
    assert [r.getMessage() for r in caplog.records if "used up" in r.getMessage()] == ["The quick decision has used up its 2.00 dollars. The rules go on without it until the app starts again"]
    await d.close()


async def test_it_asks_from_a_thread_of_its_own():
    async def answer(_):
        time.sleep(.2)  # as if the line had to be opened
        return httpx.Response(200, json=dict(answers=whole(HER_QUESTIONS), usage={}))
    d, began = Decider(client(answer), apart=True), time.monotonic()
    assert d.ask("one", "x", "s", HER_QUESTIONS)
    await asyncio.sleep(.01)
    assert time.monotonic() - began < .15 and d.answers() == []
    await until(lambda: d.found)
    assert d.answers()[0][:2] == ("one", "x")
    await d.close()


# One list


def test_everybody_reads_what_is_new_to_them_and_the_time_is_only_for_the_backend():
    log = Happened(wall=lambda: datetime(2026, 5, 4, 12, 30, 6))
    log.note("body", "begins to look right", 1.)
    assert log.note("body", "begins to look right", 1.1) is None  # which is the same
    log.note("eyes", "two people are in view", 2., picture=412)
    assert log.stamped("helper") == ["12:30:06 body begins to look right", "12:30:06 eyes two people are in view (picture 412)"] and log.stamped("helper") == [] and len(log.stamped("other")) == 2
    assert log.lately(3.) == [("body", "begins to look right"), ("eyes", "two people are in view")]
    for at in (3., 4., 4.9, 5.1, 6.):
        log.now("eyes", "one person is in view" if at == 4.9 else "nobody is in view", at)
    assert not log.stamped("helper")  # which came and went
    log.now("eyes", "nobody is in view", 7.2)
    assert log.stamped("helper") == ["12:30:06 eyes nobody is in view"]
    log.note("ears", "music plays", 70.)
    assert [n.who for n in log.notes] == ["ears"]
    assert log.claim("look", "room", 1.) and log.claim("look", "room", 2.) and not log.claim("look", "helper", 3.) and log.claim("look", "helper", 30.)


# In the app


PAID = ["--er", "on", "--er-paid-tier"]


@pytest.mark.parametrize("more, comes_to", [
    (["--body-motion", "stream", *PAID], ("off", "on", "on")),  # a paid key alone sends nobody's words to Google
    (["--body-motion", "stream", *PAID, "--decide", "on"], ("on", "on", "on")), (["--body-motion", "plans", *PAID], ("off", "off", "off")), ([], ("off", "off", "off")),
    (["--body-motion", "stream"], ("off", "on", "on")), (["--body-motion", "stream", *PAID, "--decide", "auto"], ("off", "on", "on")),
    (["--body-motion", "stream", *PAID, "--decide", "off", "--held", "off", "--keeps-looking", "off"], ("off", "off", "off")),
    (["--body-motion", "stream", *PAID, "--decide", "shadow", "--held", "log"], ("shadow", "log", "on"))])
def test_with_the_new_body_hands_and_eyes_are_on_by_themselves_and_the_quick_decision_waits_to_be_chosen(more, comes_to):
    args = parser().parse_args(["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--behavior", "off", "--body-controller", "gemma", "--body-checkpoint", "/nowhere", *more])
    validate_args(args)
    assert (args.decide, args.held, args.keeps_looking) == comes_to


@pytest.mark.parametrize("feel", ["off", "on"])
def test_a_profile_that_says_auto_still_loads_and_says_that_nobody_has_chosen_it(monkeypatch, tmp_path, feel):
    """Older profiles have all three on auto, and what hangs on the quick decision may be on."""
    from loopy.runtime import config
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "a pretended one")
    old = config.play_defaults() | dict(body_motion="stream", decide="auto", held="auto", keeps_looking="auto", feel=feel, inner="write" if feel == "on" else "off")
    profile = config.validate(old, saved=True)
    assert all(profile[key] == old[key] for key in ("decide", "held", "keeps_looking", "feel", "inner"))
    missing = config.readiness(profile)
    assert missing["decide"]["reason"] == "not_chosen" and "decide=on" in missing["decide"]["remedy"]
    starts = config.validate(config.effective(profile, missing))
    assert (starts["decide"], starts["feel"], starts["inner"], starts["held"], starts["keeps_looking"]) == ("off", "off", "off", "auto", "auto")
    chosen = config.validate(profile | dict(decide="on"))  # and with one word everything is as it was
    assert "decide" not in config.readiness(chosen) and chosen["feel"] == feel
    if feel == "on":
        with pytest.raises(ValueError, match="need --decide shadow or on.* auto, .* means off"):  # whoever changes something else now is told why
            config.validate(profile | dict(mouth="clean"))
        config.validate(profile | dict(decide="off", feel="off", inner="off"))


@pytest.mark.parametrize("had, comes_to", [({}, ("on", "on", "off")), (dict(held="off", keeps_looking="off"), ("off", "off", "off"))])
def test_a_profile_from_before_these_switches_has_what_is_on_by_itself_and_an_off_in_it_stays(had, comes_to):
    from loopy.runtime import config
    older = {key: value for key, value in config.play_defaults().items() if key not in ("held", "keeps_looking", "decide", "feel", "inner")} | dict(body_motion="stream") | had
    validate_args(args := config.namespace(config.validate(older, saved=True)))
    assert (args.held, args.keeps_looking, args.decide) == comes_to


def test_it_is_refused_where_it_cannot_be():
    base = ["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--behavior", "off", "--er", "on", "--body-controller", "gemma", "--body-motion", "stream"]
    assert parser().parse_args(base).decide == "off"
    with pytest.raises(ValueError, match="^--decide needs --er-paid-tier. .*LOOPY_ER_PAID_TIER=1"):  # all that is missing, and how to set it
        validate_args(parser().parse_args([*base, "--decide", "shadow"]))
    with pytest.raises(ValueError, match="^--decide needs --body-motion stream and --er-paid-tier. "):
        validate_args(parser().parse_args(["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--decide", "on"]))
    with pytest.raises(ValueError, match="^--decide needs --live-model gpt-live-1.2 or gemini-live-1 and a camera.$"):
        validate_args(parser().parse_args([*base[2:], "--er", "off", "--er-paid-tier", "--no-camera", "--decide", "on"]))


@pytest.mark.parametrize("paid", ["", "1"])
def test_play_leaves_it_off_and_goes_on_without_a_key(monkeypatch, tmp_path, paid):
    from loopy.runtime import config
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", paid)
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    settings = config.play_defaults()
    assert settings["decide"] == "off" and "decide" not in config.readiness(settings)  # a paid account alone sends nothing
    chosen = settings | dict(body_motion="stream", decide="shadow")
    if not paid:
        with pytest.raises(ValueError, match="er_paid_tier=true"):
            config.validate(chosen)
        return
    chosen = config.validate(chosen)
    missing = config.readiness(chosen)
    assert "GEMINI_API_KEY" in missing["decide"]["remedy"] and config.effective(chosen, missing)["decide"] == "off"
    monkeypatch.setenv("GEMINI_API_KEY", "a pretended one")
    assert "decide" not in config.readiness(chosen) and config.effective(chosen, {})["decide"] == "shadow"


@pytest.mark.parametrize("er", ["off", "on"])
def test_an_app_that_is_started_by_hand_says_that_the_key_is_missing(caplog, er):
    """``main`` prints only the kind and the place of an error, so the sentence has to be in the log before."""
    from loopy.runtime.app import provider_credentials
    args = parser().parse_args(["--live-model", GPT_LIVE_MODEL, "--er", er, "--er-paid-tier", "--decide", "on"])
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="--decide"):
        provider_credentials(args, dict(OPENAI_API_KEY="a pretended one").get)
    assert [r.getMessage() for r in caplog.records] == ["--decide needs GEMINI_API_KEY or GOOGLE_API_KEY. Set it in .env, or leave --decide off"]
    caplog.clear()
    assert provider_credentials(args, dict(OPENAI_API_KEY="voice", GOOGLE_API_KEY="eyes").get) == ("voice", "eyes") and not caplog.records


def test_a_decision_that_breaks_leaves_the_judgment_as_it_was():
    from loopy.judgment.mind import LiveMind

    class Broken(Answers):
        def answers(self):
            raise RuntimeError
    mind = LiveMind(quick=Quick(Broken(), "on"))
    listener, scene = mind.judge.read.watcher.listener, SimpleNamespace(music=[], own=[], facing=(0., 0.))
    assert listener.second == mind.quick.meant and listener.pending == mind.quick.pending
    mind._ask_quickly(1., scene)
    assert mind.quick is None and listener.second is None and listener.pending(None) is False and "quick" not in mind.status()
    mind = LiveMind(quick=Quick(Answers(), "on"))
    mind._ask_quickly(1., scene, asked=True)
    assert mind.quick.asked_for
    mind._ask_quickly(2., SimpleNamespace(**vars(scene) | dict(music=[SimpleNamespace(kind="music", going=True)])))
    assert mind.quick.song
    assert LiveMind().judge.read.watcher.listener.second is None and LiveMind(quick=Quick(Answers(), "shadow")).judge.read.watcher.listener.second is None


def test_the_same_look_is_known_under_every_name():
    step = lambda **s: ("direct_body", dict(perform=dict(steps=[s, dict(skill="hold", until="stop")])))  # noqa: E731
    assert quick_look(("direct_body", dict(movement="look_left"))) == quick_look(step(skill="look", target="direction", name="left")) == "left" and quick_look(("follow_person", dict(who="speaker"))) == "voice"
    for other in (step(skill="nod"), step(skill="look", target="person", name="Tom"), ("find_object", {}), ("follow_person", dict(who="named", name="Tom")), ("direct_body", dict(look_around={})), ("direct_body", dict(movement="look_up"))):
        assert quick_look(other) is None


@pytest.mark.parametrize("side,first,now,goal", [
    (RIGHT, 22., -24., -34.), (LEFT, -22., 24., 34.), (RIGHT, 0., -65., -66.), (LEFT, 0., 68., 68.),
])
def test_a_relative_turn_waiting_for_a_caption_keeps_its_direction_even_if_another_voice_moves_her(side, first, now, goal):
    words = f"Loopy, turn ten degrees to the {side['way']}."
    quick, ears = Quick(Answers({words: side}), "on"), room(words)
    quick.step(2.6, ears, [], facing=first)
    quick.step(2.7, ears, [], facing=first)
    assert len(quick.waiting) == 1
    quick.step(3.4, ears, [], facing=now)
    deed, = quick.deeds(3.4)
    assert deed.to == goal
    if abs(goal - now) > 2:
        assert gpt_calls(deed, now)[1] == {"movement": f"look_{side['way']}", "degrees": 10., "endpoint": "hold"}
    else:
        assert gpt_calls(deed, now) == ("", None)


def test_a_deed_is_a_call_like_any_other():
    deed = lambda **d: SimpleNamespace(**dict(verb="look", what="left", to=30., again=False) | d)  # noqa: E731
    assert gpt_calls(deed(), 10.) == ("move", dict(movement="look_left", degrees=20., endpoint="hold")) and gpt_calls(deed(to=-66.), 10.)[1]["movement"] == "look_right"
    assert gpt_calls(deed(to=-66.), 60.) == ("move", dict(movement="look_right", size="maximum", endpoint="hold")) and gpt_calls(deed(to=-40.), 60.)[1]["degrees"] == 90
    assert gpt_calls(deed(), 29.) == ("", None) and gpt_calls(deed(again=True), 29.)[1]["degrees"] == 1 and gpt_calls(deed(what="voice", to=None), 0.) == ("follow_person", dict(who="speaker"))


class Judging:
    """What the provider asks of the judgment, with a quick decision that is on."""
    began = 0.

    def __init__(self, quick):
        self.quick = quick

    def __getattr__(self, name):
        return dict(floor=lambda *_, **__: True, ours=lambda *_: True)[name] if name in ("floor", "ours") else lambda *_, **__: None


async def test_a_look_is_begun_once_whether_the_decision_or_the_backend_is_first():
    moved, results = [], lambda peer: [json.loads(e["item"]["output"]) for e in peer.sent if e["type"] == "response.item.create" and "output" in e["item"]]

    def move(effect, args, **_):
        moved.append((args.get("movement"), args.get("degrees")))
        return dict(status="queued", result="Queued.")
    for first in ("decision", "backend"):
        quick, mind = Quick(Answers({"Look left": LEFT}), "on"), None
        async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):  # noqa: B023
            mind, outputs.body_tool = Judging(quick), move
            peer.user("Look left", 100, 700)
            await until(lambda: "user" in provider.captions)  # noqa: B023
            deeds = goes_(quick, provider.clock())
            passed_on = round(1000 * (provider.clock() - .6 + TOLD_LATE_S - provider._started_at))  # just after the last word, on the clock of the connection
            if first == "decision":
                quick.waiting.extend(deeds)
                await until(lambda: moved)
                assert moved == [("look_left", 14.)]
            peer.function("move", max(650, passed_on), movement="look_left", endpoint="hold")
            await until(lambda: results(peer))  # noqa: B023
            quick.waiting.extend(deeds if first == "backend" else ())
            await asyncio.sleep(.1)
            [result] = results(peer)
            assert len(moved) == 1 and (result["status"] == "already_handled" and "looked there" in result["reason"] if first == "decision" else moved == [("look_left", None)])
            assert first == "decision" or quick.helped == pytest.approx(provider._started_at + max(650, passed_on) / 1000 - TOLD_LATE_S, abs=.01)
            told = [e for e in peer.sent if "[BODY]" in json.dumps(e)]  # the backend alone, or the voice might say it
            assert [e["type"] for e in told] == ["response.item.create"] * (first == "decision") and not any(e["type"] == "session.update" for e in peer.sent)  # and it keeps its tools
            assert first == "backend" or "look left, 14 degrees to her left" in told[0]["item"]["content"][0]["text"]
        moved.clear()


async def test_what_the_body_could_not_do_is_free_for_the_backend():
    quick, mind, answer = Quick(Answers({"Look left": LEFT}), "on"), None, dict(status="rejected", result="The motors are off.")
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind, outputs.body_tool = Judging(quick), lambda effect, args, **_: answer
        peer.user("Look left", 100, 700)
        await until(lambda: "user" in provider.captions)
        deeds = goes_(quick, provider.clock())
        quick.waiting.extend(deeds)
        await until(lambda: any(n.what.startswith("could not look left") for n in quick.happened.notes))
        assert not quick.done and quick.helper_looks("left", provider.clock()) and not any("[BODY]" in json.dumps(e) for e in peer.sent)


async def test_a_look_that_was_asked_for_is_not_dropped_as_said_to_others():
    """A search for somebody that the rules take for a line to others, without the decision and with it beside them."""
    from loopy.judgment.mind import LiveMind
    for likely, done in ((None, False), (.92, True)):
        mind, moved = LiveMind(quick=Quick(Answers(), "on")), []
        async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):  # noqa: B023
            mind.began, outputs.body_tool = provider._started_at - 5., lambda effect, args, **_: moved.append(args) or dict(status="queued", result="Queued.")  # noqa: B023
            peer.user("Can you spot the walrus? Is it behind the harp", 1000, 1700)
            await until(lambda: "user" in provider.captions)  # noqa: B023
            ears, words = mind.judge.read.watcher.listener, "Can you spot the walrus? Is it behind the harp"
            ears._around = lambda *a, **k: Around(looks=0., before=OTHERS, gap=.5, same=True)
            if likely:
                mind.quick.known[("room", 5.2)] = read(normalize(dict(answers=whole(for_whom=("loopy", likely))), QUESTIONS)), words, 150., 6., True
            ears.hear(5.2, 5.2, 5.9, words, who="p1", others=True)
            assert (ears.lines[5.2].meant.kind == OTHERS) != done
            peer.function("move", 1800, movement="look_right", endpoint="hold")
            await until(lambda: peer.results)  # noqa: B023
            assert bool(moved) == done and ("said that to each other" in peer.results[0].get("reason", "")) != done


async def test_in_its_shadow_it_reads_what_has_happened_and_the_voice_gets_what_it_always_got():
    sent = {}
    for mode in ("shadow", None):
        quick, mind = mode and Quick(Answers(), mode), None
        async with patient_rig(judging=lambda: mind) as (provider, peer, _):  # noqa: B023
            mind = Judging(quick)
            await asyncio.sleep(.1)
            provider.offer_movement(dict(id=1, movement="nod x1", phase="end", source="request", observation="pitch span 13.7 deg"), provider.clock() + 5)
            provider.offer_movement(dict(id=2, movement="left antenna gesture", phase="start", source="autonomous"), provider.clock() + 5)
            await until(lambda: sum("movement" in e.get("content", "") for e in peer.sent) == 2)  # noqa: B023
            sent[mode] = [{k: v for k, v in e.items() if k != "event_id"} for e in peer.sent if "clock" not in e.get("content", "")]
            assert not quick or [n.what for n in quick.happened.notes] == ["has done nod x1 pitch span 13.7 deg"]
    assert sent["shadow"] == sent[None]


def goes_(quick, t):
    """The deed for a line that somebody has just said, by the clock of the provider."""
    ears = room("Look left", began=t - 1.5, ended=t - .7)
    quick.step(t, ears, [])
    quick.step(t + .01, ears, [])
    out, quick.waiting = list(quick.waiting), type(quick.waiting)(maxlen=8)
    assert out and not math.isnan(out[0].to)
    return out


# With the body


@pytest.mark.parametrize("mode", ["on", "shadow", None])
def test_her_judgment_goes_on_while_an_exact_turn_is_held(bank, virtual, mode):  # noqa: F811
    """A pose may be held for twenty seconds, and "no, the other way" must not have to wait until it is let go. Without the quick decision it waits, and
    in its shadow as well, which changes nothing."""
    async def go():
        quick = mode and Quick(Answers(), mode)
        async with visit(bank, Crowd(p1=0.)) as (p, v):
            v.mind.quick = quick
            await asyncio.sleep(3)
            p.ask(movement="look_right", degrees=20, endpoint="hold", hold_across_interruptions=True)  # to stay just so. A direction alone is held alive, see ``look_around.Stay``
            await asyncio.sleep(2.5)
            assert p.motion.pose.yaw < -12
            stream, looks = p.body, []
            for _ in range(60):
                await asyncio.sleep(.1)
                looks.append((time.monotonic() - stream.thought_at < .3, round(p.motion.pose.yaw, 1)))
            assert stream.fault is None and len({yaw for _, yaw in looks}) == 1  # and nothing of it moves her
            assert (sum(fresh for fresh, _ in looks) > 55) == (mode == "on")
    virtual(go())


@pytest.mark.parametrize("revised, next_words, direction", [
    ("Loopy. Look", "left. Loopy.", None),
    ("Loopy. Look", "left", None),
    ("Loopy. Look", "right", "right"),
    ("Loopy. Look left.", "left", "left"),
    ("Loopy. Look left.", "Left again.", "left"),
    ("Loopy. Look", "Left another ten degrees.", "left"),
])
def test_a_caption_moving_left_across_a_line_break_cannot_displace_a_nod(revised, next_words, direction):
    first = "Loopy look left"
    answer = RIGHT if direction == "right" else LEFT
    quick = Quick(Answers({first: LEFT, next_words: answer, f"Loopy, {next_words}": answer}), "on")
    ears = room(first)
    room("Loopy nod for me", ears=ears, began=2.1, ended=3.)
    [deed] = goes(quick, ears, 2.7, 2.9, 3.8)
    assert deed.what == "left"
    room(revised, ears=ears)
    room(next_words, ears=ears, began=2.1, ended=3.)
    later = goes(quick, ears, 4., 4.3, 4.5, facing=48.)
    assert quick.known["room", 2.1][0].way == answer["way"]
    assert [d.what for d in later] == ([] if direction is None else [direction])


def test_a_change_of_line_must_have_moved_the_direction_of_an_executed_look():
    quick = Quick(Answers(), "on")
    ears = room("Loopy look left")
    room("and hold", ears=ears, began=2.1, ended=3.)
    quick.lines = ears.lines
    quick.done["room", 1.] = ("look", "left", 3., 45., "Loopy look left and hold")
    deed = SimpleNamespace(line=("room", 2.1), verb="look", what="left", words="and hold")
    assert not quick._recut_look(deed)
    room("Loopy look", ears=ears)
    quick.lines = ears.lines
    deed.words = "left and hold"
    assert quick._recut_look(deed)
    quick.done.clear()
    assert not quick._recut_look(deed)


def test_late_combined_caption_keeps_the_original_look():
    quick, ears = Quick(Answers({"Look left": LEFT}), "on"), room("Look left")
    [deed] = goes(quick, ears, 2.6, 2.7)
    room("We can mix some from the blue.", ears=ears, began=6., ended=8.)
    assert goes(quick, ears, 9.4) == []
    assert quick.looked_during("left", .8, 8.)
    assert not quick.looked_during("left", 6., 8.)  # an entirely new request
    assert not quick.looked_during("right", .8, 8.)  # a correction
    assert not quick.looked_during("voice", .8, 8.)  # a different speaker
    quick.came_to_nothing(deed)
    assert not quick.looked_during("left", .8, 8.)


@pytest.mark.parametrize("tail", ["no", "No, wait.", "Actually...", "I mean", "नहीं", "रुको"])
def test_wait_for_a_spoken_direction_after_a_correction(tail):
    start, finish = f"Loopy, look left. {tail}", "Actually to the right."
    quick = Quick(Answers({start: RIGHT, finish: RIGHT}), "on")
    ears = room(start)
    assert goes(quick, ears, 2.6, 2.8, 4.0) == []
    room(finish, ears=ears, began=4.1, ended=5.2)
    [deed] = goes(quick, ears, 5.9, 6.1, 6.5)
    assert deed.what == "right" and deed.words == finish

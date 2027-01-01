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
from loopy.judgment.meant import LOOPY, NOT_OURS, OTHERS, Listener
from loopy.providers import gpt_tools
from loopy.providers.decide import DecideClient, Decider, normalize
from loopy.providers.gpt_live import gpt_calls, quick_deed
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


LEFT = dict(verb="look", way="left", far=1)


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
    assert quick.status()["lines"] == 1 and not quick.up
    [row] = caplog.records
    assert "look 0.94 left" in row.getMessage() and "Turn" not in row.getMessage()  # what it was, and never the words


def test_it_has_the_word_where_it_is_sure_and_the_rules_everywhere_else():
    words = "The harbour smells of paint again."
    for sure, kind in ((.97, LOOPY), (.5, None), (.05, OTHERS)):
        quick = Quick(Answers({words: dict(for_whom=("loopy", sure))}), "on")
        ears = room(words, second=quick.meant)
        rules = ears.lines[1.].meant
        goes(quick, ears, 2.6, 2.7)
        after = room(words, second=quick.meant, ears=ears).lines[1.].meant
        assert after == rules if kind is None else after.kind == kind or kind == OTHERS and after.kind in NOT_OURS
        assert room("Loopy, here is a better riddle about the walrus", second=quick.meant).lines[1.].meant.kind == LOOPY  # which is another line by now
    ears = room(words, second=(silent := Quick(Answers(), "on")).meant)
    goes(silent, ears, 2.6, 3.4)
    assert room(words, second=silent.meant, ears=ears).lines[1.].meant == room(words).lines[1.].meant  # no answer


def test_a_line_is_done_once_however_often_it_grows():
    quick = Quick(Answers({w: LEFT for w in ("Turn a bit left", "Turn a bit left please")}), "on")
    ears = room("Turn a bit left", ended=2.)
    first = goes(quick, ears, 2.1, 2.6, 2.7)
    room("Turn a bit left please", ears=ears, ended=2.4)
    assert [(d.verb, d.what, round(d.to)) for d in first] == [("look", "left", 14)] and goes(quick, ears, 2.9, 3.) == []


def test_no_turn_begins_before_the_word_that_says_which_way():
    """In made-up talks with the app "look to your" went to the wrong side, a third of a second before the last word was written down."""
    right = dict(verb="look", way="right")
    quick = Quick(Answers({"Look to your": dict(verb="look", way=("left", .8)), "Look to your right": right}), "on")
    ears = room("Look to your")
    assert goes(quick, ears, 2.6, 2.7, 2.9) == []
    room("Look to your right", ears=ears)
    assert [d.what for d in goes(quick, ears, 3., 3.1)] == ["right"]
    for words in ("Past the lighthouse and the", "Over there"):  # nothing more comes, so that was it
        quick, ears = Quick(Answers({words: right}), "on"), room(words)
        assert [bool(goes(quick, ears, t, t + .1)) for t in (2.6, 2.9, 3.4)] == [False, False, True]
    assert goes(Quick(Answers({"Look left": LEFT}), "on"), room("Look left", ended=2.), 6., 6.1) == []  # nobody waits for it any more
    assert not goes(Quick(Answers({"Look left": dict(verb="look", way=("left", .4))}), "on"), room("Look left"), 2.6, 2.7)


def test_who_goes_on_in_the_same_breath_may_turn_it_round():
    quick = Quick(Answers({"Turn left": LEFT | dict(far=2), "Turn left I mean the right side": dict(verb="look", way="right", far=2, mended="wrong_side")}), "on")
    ears = room("Turn left")
    assert [d.to for d in goes(quick, ears, 2.6, 2.7)] == [pytest.approx(30, abs=4)]
    room("Turn left I mean the right side", ears=ears, ended=3.)
    assert [d.to for d in goes(quick, ears, 3.6, 3.7, facing=25.)] == [pytest.approx(-30, abs=4)]  # from where she was, and not from where she has got to


def test_her_own_words_do_what_nobody_has_done_yet():
    look = {"Let me look over there.": dict(verb="look", way="right"), "Loopy, look right": dict(verb="look", way="right")}
    said = lambda t, ago=.5: [dict(words="Let me", whole="Let me look over there.", ago=ago, ended=0., speaking=True)]  # noqa: E731
    quick, ears = Quick(Answers(look), "on"), Listener()
    out = goes(quick, ears, 5., own=said(5.)) + goes(quick, ears, 5.1, own=said(5.1, .6))
    assert [(d.line[0], d.what) for d in out] == [("hers", "right")]
    quick, ears = Quick(Answers(look), "on"), room("Loopy, look right")
    out = goes(quick, ears, 2.6, 2.7) + goes(quick, ears, 4., own=said(4.)) + goes(quick, ears, 4.1, own=said(4.1, .6))
    assert [d.line[0] for d in out] == ["room"]
    for half in (dict(verb=("look", .7), way="right"), dict(verb="look", way="ahead"), dict(verb="move", movement="nod")):  # a manner of speaking, or nothing to turn to
        assert not goes(Quick(Answers({"Let me look over there.": half}), "on"), Listener(), 5., 5.1, own=said(5.))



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


def test_nothing_that_she_says_turns_her_while_she_is_held():
    """"I'm looking left now" is a report, and as a wish it would turn her another thirty degrees with every sentence. And a "freeze" stays one."""
    said = lambda t: [dict(words="I'm", whole="I'm looking left now.", ago=round(t - 4.5, 2), ended=0., speaking=True)]  # noqa: E731
    for held in (True, False):
        quick, out = Quick(Answers({"I'm looking left now.": LEFT}), "on"), []
        for t in (5., 5.1, 5.2):
            quick.step(t, Listener(), said(t), held=held)
            out += quick.deeds(t)
        assert [d.what for d in out] == ([] if held else ["left"])


def test_a_sentence_of_hers_is_asked_about_once_however_its_beginning_is_rounded():
    quick = Quick(Answers(), "on")
    for t in (5., 5.083, 5.166, 5.249, 5.332):
        quick.step(t, Listener(), [dict(words="Well", whole="Well, well.", ago=round(t - 4.551, 2), ended=0., speaking=True)])
    assert len(quick.decider.asked) == 1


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


def test_an_answer_that_is_lost_is_asked_for_once_more():
    """While it is on nobody else has the tools for a look, so a single answer that comes too late would be a look that nobody does."""
    table = Answers()
    quick, ears = Quick(table, "on"), room("Look left")
    assert goes(quick, ears, 2.6, 2.7, 3.) == [] and len(table.asked) == 1
    table.table["Look left"] = LEFT
    assert [d.what for d in goes(quick, ears, 3.6, 3.7)] == ["left"]
    assert goes(quick, ears, 4.6, 5.6, 6.6) == [] and len(table.asked) == 2


def test_only_what_is_plain_is_done_at_once():
    lines = {"nod": dict(verb="move", movement="nod", plain=.95), "nod when I clap": dict(verb="move", movement="nod", plain=.1), "look at Tom": dict(verb="look", way="other"), "go to bed": dict(verb="myself"),
             "is it raining": dict(verb="think"), "they said turn left": LEFT | dict(for_whom="others")}
    done = {w: [d.what for d in goes(Quick(Answers({w: a}), "on"), room(w), 2.6, 2.7)] for w, a in lines.items()}
    assert done == {"nod": ["nod"], "nod when I clap": [], "look at Tom": [], "go to bed": [], "is it raining": [], "they said turn left": []}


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


def test_it_is_off_unless_somebody_asks_for_it():
    base = ["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--behavior", "off", "--er", "on", "--body-controller", "gemma", "--body-motion", "stream"]
    assert parser().parse_args(base).decide == "off"
    with pytest.raises(ValueError, match="^--decide needs --er-paid-tier. .*LOOPY_ER_PAID_TIER=1"):  # all that is missing, and how to set it
        validate_args(parser().parse_args([*base, "--decide", "shadow"]))
    with pytest.raises(ValueError, match="^--decide needs --body-motion stream and --er-paid-tier. "):
        validate_args(parser().parse_args(["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--decide", "on"]))
    with pytest.raises(ValueError, match="^--decide needs --live-model gpt-live-1.2 and a camera.$"):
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
    listener = mind.judge.read.watcher.listener
    assert listener.second is not None
    mind._ask_quickly(1., SimpleNamespace(music=[], own=[], facing=(0., 0.)))
    assert mind.quick is None and listener.second is None and "quick" not in mind.status()
    assert LiveMind().judge.read.watcher.listener.second is None and LiveMind(quick=Quick(Answers(), "shadow")).judge.read.watcher.listener.second is None


def test_the_backend_loses_only_what_is_done_at_once():
    move = dict(name="move", parameters=dict(properties=dict(movement=dict(enum=["nod", "shake", "wiggle", "look_left", "look_right", "look_up"]), degrees={}, size={})))
    tools = [dict(name="look_around", parameters={}), move, dict(name="perform", parameters={})]
    less = gpt_tools.without_quick(tools)
    assert [t["name"] for t in less] == ["move", "perform"] and less[0]["parameters"]["properties"] == dict(movement=dict(enum=["wiggle", "look_up"]), size={})
    assert "degrees" in move["parameters"]["properties"]


def test_the_same_thing_is_known_under_every_name():
    step = lambda **s: ("direct_body", dict(perform=dict(steps=[s, dict(skill="hold", until="stop")])))  # noqa: E731
    assert quick_deed(("direct_body", dict(movement="look_left"))) == quick_deed(step(skill="look", target="direction", name="left")) == ("look", "left")
    assert quick_deed(step(skill="nod")) == ("move", "nod") and quick_deed(("direct_body", dict(look_around={}))) == ("look", "around")
    assert quick_deed(step(skill="look", target="person", name="Tom")) is None and quick_deed(("find_object", {})) is None and quick_deed(("direct_body", dict(perform=dict(steps=[dict(skill="nod"), dict(skill="bow")])))) is None


def test_a_deed_is_a_call_like_any_other():
    deed = lambda **d: SimpleNamespace(**dict(verb="look", what="left", to=30., again=False) | d)  # noqa: E731
    assert gpt_calls(deed(), 10.) == ("move", dict(movement="look_left", degrees=20., endpoint="hold")) and gpt_calls(deed(to=-66.), 10.)[1]["movement"] == "look_right"
    assert gpt_calls(deed(), 29.) == ("", None) and gpt_calls(deed(again=True), 29.)[1]["degrees"] == 1 and gpt_calls(deed(what="voice", to=None), 0.) == ("follow_person", dict(who="speaker"))
    assert gpt_calls(deed(what="around", to=None), 0.) == ("look_around", dict(part="all")) and gpt_calls(deed(verb="move", what="nod", to=None), 0.) == ("move", dict(movement="nod"))


class Judging:
    """What the provider asks of the judgment, with a quick decision that is on."""
    began = 0.

    def __init__(self, quick):
        self.quick = quick

    def __getattr__(self, name):
        return dict(floor=lambda *_, **__: True, ours=lambda *_: True)[name] if name in ("floor", "ours") else lambda *_, **__: None


async def test_what_was_done_goes_to_the_backend_alone_and_nobody_does_it_twice():
    moved = []

    def move(effect, args, **_):
        moved.append((args.get("movement"), args.get("degrees")))
        return dict(status="queued", result="Queued.")
    quick, mind = Quick(Answers({"Look left": LEFT}), "on"), None
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind, outputs.body_tool = Judging(quick), move
        peer.user("Look left", 100, 700)
        await until(lambda: "user" in provider.captions)
        deeds = goes_(quick, provider.clock())
        quick.waiting.extend(deeds)
        await until(lambda: moved)
        assert moved == [("look_left", 14.)]
        await until(lambda: any("[LOG]" in json.dumps(e) and e["type"] != "session.update" for e in peer.sent))
        [log] = [e for e in peer.sent if "[LOG]" in json.dumps(e) and e["type"] != "session.update"]
        assert log["type"] == "response.item.create" and "begins to look left, 14 degrees to her left, as they asked" in log["item"]["content"][0]["text"]
        assert not any("LOG" in json.dumps(e) for e in peer.sent if e["type"].startswith("session.") and e["type"].endswith("append"))  # she would read out the time
        [update] = [e for e in peer.sent if e["type"] == "session.update"]
        assert "look_left" not in json.dumps(update) and "are not yours" in update["session"]["delegation"]["responses"]["instructions"]
        assert not any("are not yours" in json.dumps(e) for e in peer.sent[:peer.sent.index(update)])
        peer.function("move", 650, movement="look_left", endpoint="hold")
        await until(lambda: any("already" in str(e.get("item", {}).get("output")) for e in peer.sent))
        assert len(moved) == 1
        quick.decider.up = False
        await until(lambda: len([e for e in peer.sent if e["type"] == "session.update"]) == 2)
        again = [e for e in peer.sent if e["type"] == "session.update"][1]
        assert "look_left" in json.dumps(again) and "are not yours" not in json.dumps(again) and again["session"]["delegation"]["responses"]["instructions"]  # without the decision the backend has everything again, and knows it
        quick.decider.up = True
        await until(lambda: len([e for e in peer.sent if e["type"] == "session.update"]) == 3)
        provider._judged_at, mind = -1e9, None  # or without any judgment
        await until(lambda: len([e for e in peer.sent if e["type"] == "session.update"]) == 4)
        assert "look_left" in json.dumps(peer.sent[-1])


async def test_what_the_body_could_not_do_is_free_for_the_backend():
    quick, mind = Quick(Answers({"Look left": LEFT}), "on"), None
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind, outputs.body_tool = Judging(quick), lambda effect, args, **_: dict(status="rejected", result="The motors are off.")
        peer.user("Look left", 100, 700)
        await until(lambda: "user" in provider.captions)
        deeds = goes_(quick, provider.clock())
        quick.waiting.extend(deeds)
        await until(lambda: any("could not look left" in json.dumps(e) for e in peer.sent))
        assert quick.happened.claim(("look", "left"), "helper", provider.clock())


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
            p.ask(movement="look_right", degrees=20, endpoint="hold")
            await asyncio.sleep(2.5)
            assert p.motion.pose.yaw < -12
            stream, looks = p.body, []
            for _ in range(60):
                await asyncio.sleep(.1)
                looks.append((time.monotonic() - stream.thought_at < .3, round(p.motion.pose.yaw, 1)))
            assert stream.fault is None and len({yaw for _, yaw in looks}) == 1  # and nothing of it moves her
            assert (sum(fresh for fresh, _ in looks) > 55) == (mode == "on")
    virtual(go())

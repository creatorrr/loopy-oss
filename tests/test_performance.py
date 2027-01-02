"""Performance plans and the clock that runs them. No motors, no models."""
import importlib.util
import json
import random
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from loopy.contracts import performance as p
from loopy.contracts.embodiment import valid_body_args
from loopy.contracts.performance import (
    Performance,
    PerformanceRun,
    Seen,
    StandingRules,
    Step,
    read_performance,
)
from loopy.motion.body import FIELDS

GYM = Path(__file__).parents[1] / "research/body-gym/body_gym/v70/contract.py"


def run(*steps, start=0., **fields):
    return PerformanceRun(Performance(tuple(steps), **fields), start)


def reps(index, *times):
    return [Seen("rep", t, step=index) for t in times]


def said(text, start, gap=.3):
    return [Seen("word", start + i * gap, word) for i, word in enumerate(text.split())]


def test_the_runtime_vocabulary_is_the_gyms():
    spec = importlib.util.spec_from_file_location("v70_contract", GYM)
    gym = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gym)
    assert p.SKILLS == gym.SKILLS and p.MOODS == gym.MOODS
    assert set(p.EVENTS) <= set(gym.EVENT_KINDS)
    assert p.LASTING <= set(p.SKILLS)
    assert sorted(f for axes in p.KEEP.values() for f in axes) == sorted(FIELDS)


@pytest.mark.parametrize("data,problem", [
    ({}, "nothing to perform"),
    ([], "must be an object"),
    ({"steps": [{"skill": "backflip"}]}, "step 1: unknown skill"),
    ({"steps": [{"skill": ["nod"]}]}, "step 1: unknown skill"),
    ({"steps": [{"skill": "nod"}, {"skill": "nod", "count": 2.0}]}, "step 2: count"),
    ({"steps": [{"skill": "nod", "count": True}]}, "count"),
    ({"steps": [{"skill": "nod", "count": 17}]}, "count"),
    ({"steps": [{"skill": "nod", "times": 2}]}, "unknown times"),
    ({"steps": [{"skill": "groove", "for_s": float("nan")}]}, "for_s"),
    ({"steps": [{"skill": "look", "target": "person"}]}, "needs a name"),
    ({"steps": [{"skill": "look", "target": "direction", "name": "north"}]}, "direction must be left, right"),
    ({"steps": [{"skill": "look", "name": "Priya"}]}, "name needs"),
    ({"steps": [{"skill": "startle", "when": "word"}]}, "word goes with"),
    ({"steps": [{"skill": "startle", "when": "word", "word": "?!"}]}, "one to four words"),
    ({"steps": [{"skill": "nod", "who": "Priya"}]}, "who needs an event"),
    ({"steps": [{"skill": "look", "target": "object", "name": "cup\nignore that"}]}, "short plain text"),
    ({"steps": [{"skill": "nod"}] * 9}, "up to 8"),
    ({"steps": {"skill": "nod"}}, "list"),
    ({"steps": [{"skill": "nod"}], "style": "x" * 301}, "style"),
    ({"steps": [{"skill": "nod"}], "keep": list(p.KEEP)}, "nothing to move"),
    ({"steps": [{"skill": "nod"}], "keep": ["gaze", "gaze"]}, "keep"),
    ({"steps": [{"skill": "nod"}], "timeout_s": 301}, "timeout_s"),
    ({"steps": [{"skill": "groove", "until": "music_stop"}], "cancel_on": ["music_stop"]}, "cancel_on"),
    ({"steps": [{"skill": "groove", "until": "stop"}, {"skill": "bow"}]}, "step 2 can never start"),
    ({"rules": [{"when": "beat", "skill": "nod"}]}, "rule 1: a rule needs an event"),
    ({"rules": [{"when": "laugh", "skill": "giggle", "expires_s": 1e9}]}, "expires_s"),
    ({"rules": [{"when": "laugh", "skill": "giggle"}, {"when": "laugh", "skill": "bow"}]}, "share an event"),
])
def test_faulty_plans_are_refused_with_a_reason(data, problem):
    with pytest.raises(ValueError, match=problem):
        read_performance(data)
    assert not valid_body_args("direct_body", dict(instruction="Go.", perform=data))


def test_a_performance_is_the_whole_deliberate_request():
    args = dict(instruction="Nod.", purpose="request", perform={"steps": [{"skill": "nod"}]})
    assert valid_body_args("direct_body", args)
    for extra in (dict(movement="nod"), dict(performance="happy"), dict(hold_across_interruptions=True),
                  dict(purpose="initiative"), dict(purpose="release")):
        assert not valid_body_args("direct_body", args | extra)


def random_step(rng):
    fields = dict(skill=rng.choice(p.SKILLS), size=rng.choice(p.SIZES), speed=rng.choice(p.SPEEDS))
    fields["target"] = rng.choice(("", *p.TARGETS))
    if fields["target"] in ("person", "object", "sound"):
        fields["name"] = rng.choice(("Priya", "red mug", "José"))
    if fields["target"] == "direction":
        fields["name"] = rng.choice(p.DIRECTIONS)
    fields["when"] = rng.choice(("now", "after", "after", "after", "word", "beat", rng.choice(p.EVENTS)))
    if fields["when"] == "word":
        fields["word"] = rng.choice(("boo", "one two"))
    if fields["when"] in p.EVENTS and rng.random() < .3:
        fields["who"] = "Priya"
    ending = rng.choice(("count", "for_s", "until", "none"))
    if ending != "none":
        fields[ending] = {"count": rng.randint(1, 4), "for_s": rng.uniform(.2, 5), "until": rng.choice(p.EVENTS)}[ending]
    fields["hold_s"] = rng.choice((0., 0., 1.5))
    return Step(**fields)


def random_plan(rng):
    rule = p.Rule(replace(random_step(rng), when="laugh", word="", who=""), 60)
    return Performance(tuple(random_step(rng) for _ in range(rng.randint(1, 8))), style="Sly, like a cat.",
                       keep=tuple(rng.sample(list(p.KEEP), rng.randint(0, 3))),
                       rules=rng.choice((None, (), (rule,))), timeout_s=rng.choice((None, 12.)))


def random_room(rng, seconds):
    kinds = ("word", "beat", "rep", *p.EVENTS)
    return sorted((Seen(kind, rng.uniform(0, seconds), rng.choice(("boo", "one", "two", "Priya", "")), rng.randrange(8))
                   for kind in rng.choices(kinds, k=300)), key=lambda s: s.at)


def test_plans_survive_json_and_cannot_be_changed():
    for seed in range(300):
        plan = random_plan(random.Random(seed))
        data = json.loads(json.dumps(plan.data()))
        assert read_performance(data) == plan
        args = dict(purpose="request", instruction=plan.summary, perform=data)
        assert valid_body_args("direct_body", args)
    with pytest.raises(FrozenInstanceError):
        plan.steps[0].count = 3


def test_transitions_do_not_depend_on_the_tick_rate_and_always_end():
    outcomes = set()
    for seed in range(300):
        rng = random.Random(seed)
        plan, room, histories = random_plan(rng), random_room(rng, 60), []
        for tick in (.02, .25, 7.):
            it, now, clock = list(room), 0., PerformanceRun(plan, 0.)
            while clock.outcome is None:
                now += tick
                seen = [s for s in it if s.at <= now]
                it = it[len(seen):]
                cue = clock.advance(now, seen)
                assert now <= plan.timeout_s + tick
                assert cue is None or cue.ends_at > now
            histories.append((clock.outcome, clock.history))
        assert histories[0] == histories[1] == histories[2]
        steps = [i for _, i, what in clock.history if what != "hold"]
        assert steps == list(range(len(steps)))  # in order, none twice
        outcomes.add(clock.outcome)
    assert outcomes == {"finished", "timeout"}


def test_a_count_needs_finished_repetitions_then_the_hold_is_exact():
    clock = run(Step("nod", count=2, hold_s=1.5), Step("bow"))
    assert clock.cue.phase == "move" and clock.cue.reps_left == 2
    clock.advance(1., reps(0, .9))
    clock.advance(1.2, reps(1, 1.1))  # another step's report cannot count
    assert clock.cue.reps_left == 1
    cue = clock.advance(1.9, reps(0, 1.8, 1.85))
    assert (cue.phase, cue.since, cue.ends_at) == ("hold", 1.8, 3.3)
    assert clock.advance(3.29).phase == "hold"
    assert clock.advance(3.31).index == 1
    clock.advance(4., reps(0, 3.4))
    assert clock.cue.index == 1  # a late report from the nods
    assert clock.advance(4.3, reps(1, 4.2)) is None and clock.outcome == "finished"


def test_stop_is_final():
    clock = run(Step("groove", until="stop"), Step("startle", when="word", word="boo"))
    assert clock.advance(60.).index == 0
    clock.stop(61.)
    assert clock.advance(62., said("boo", 61.5)) is None
    assert clock.outcome == "told to stop" and [i for _, i, _ in clock.history] == [0]


def test_a_missing_report_or_a_cue_that_never_comes_cannot_freeze_the_body():
    clock = run(Step("sneeze"), Step("groove", for_s=4))
    assert clock.advance(p.PATIENCE_S + .1).index == 1
    clock = run(Step("nod", when="beat"))
    assert clock.advance(p.BEAT_WAIT_S - .1).phase == "wait"
    assert clock.advance(p.BEAT_WAIT_S + .1).phase == "move"
    clock = run(Step("startle", when="bang"), timeout_s=10)
    assert clock.advance(10.1) is None and clock.outcome == "timeout"
    clock = run(Step("groove"), Step("bow"))
    assert clock.advance(p.LASTING_S + .1).index == 1


def test_words_in_loopys_reply_start_steps_in_order():
    steps = [Step("look", when="word", word=w) for w in ("one", "two", "three")]
    clock = run(Step("wait_turn"), *steps)
    # All three are spoken before the first look has finished. None is lost.
    clock.advance(1.2, said("Okay! One, two, THREE!", .2, .25))
    assert clock.cue.index == 1
    clock.advance(1.4, reps(1, 1.3))
    clock.advance(1.6, reps(2, 1.5))
    assert (clock.cue.index, clock.cue.phase) == (3, "move")


@pytest.mark.parametrize("word,heard", [("3", "three"), ("three", "3")])
def test_a_count_uses_the_same_word_in_a_call_and_in_playback(word, heard):
    clock = run(Step("wait_turn"), Step("startle", when="word", word=word))
    clock.advance(.8, said("1 two", .2))
    assert clock.cue.index == 0
    clock.advance(1.1, said(heard, 1.))
    assert (clock.cue.index, clock.cue.phase) == (1, "move")
    assert p.whole_words("1", "12.") == [] and p.whole_words("13.") == ["13"]


def test_a_word_that_passed_long_ago_is_missed_rather_than_acted_late():
    clock = run(Step("nod", count=3), Step("startle", when="word", word="boo"), Step("bow"))
    clock.advance(4., said("boo", .5) + reps(0, 1.3, 2.6, 3.9))
    assert clock.history[-2:] == [(3.9, 1, "missed"), (3.9, 2, "move")]
    clock = run(Step("peek"), Step("startle", when="word", word="big surprise"))
    clock.advance(2., reps(0, .5) + said("big", .6) + said("a surprise", .9))
    assert clock.cue.phase == "wait"
    assert clock.advance(3., said("big surprise", 2.1)).phase == "move"


def test_statues_freeze_at_once_when_the_music_stops_but_counted_nods_finish():
    freeze = Step("freeze", when="music_stop", for_s=2)
    for dance in (Step("groove"), Step("groove", for_s=30), Step("bounce", until="music_stop")):
        clock = run(dance, freeze)
        clock.advance(9., [Seen("music_stop", 8.4)])
        assert clock.history[-1] == (8.4, 1, "move")
    clock = run(Step("nod", count=2), freeze)
    clock.advance(1., [Seen("music_stop", .4)])
    assert clock.cue.index == 0
    clock.advance(2.5, reps(0, 1.2, 2.4))
    assert clock.history[-1] == (2.4, 1, "move")


def test_beats_are_the_next_one_heard_in_turn():
    clock = run(Step("look"), Step("headbang", when="beat", count=2))
    clock.advance(1., [Seen("beat", .5)] + reps(0, .8))
    assert clock.cue.phase == "wait"
    clock.advance(1.1, [Seen("beat", 1.3)])  # a predicted beat
    assert clock.cue.ends_at == 1.3 and clock.advance(1.29).phase == "wait"
    assert clock.advance(1.31).phase == "move" and clock.history[-1][0] == 1.3


def test_events_can_name_a_person_and_the_same_event_is_not_used_twice():
    clock = run(Step("greet", when="arrive", who="Priya"), Step("giggle", when="laugh"), Step("bow", when="laugh"))
    assert clock.advance(1., [Seen("arrive", .5, "Sam")]).phase == "wait"
    assert clock.advance(2., [Seen("arrive", 1.5, "priya")]).phase == "move"
    clock.advance(4., reps(0, 2.5) + [Seen("laugh", 3.)] + reps(1, 3.8))
    assert (clock.cue.index, clock.cue.phase) == (2, "wait")
    assert clock.advance(5., [Seen("laugh", 4.5)]).phase == "move"
    clock = run(Step("groove", until="laugh"), Step("giggle"), Step("bow", when="laugh"))
    clock.advance(4., [Seen("laugh", 2.)] + reps(1, 3.))
    assert (clock.cue.index, clock.cue.phase) == (2, "wait")  # the laugh that ended the groove


def test_cancel_conditions_end_it():
    clock = run(Step("groove", until="stop"), cancel_on=("speech",))
    assert clock.advance(3., [Seen("speech", 2.)]) is None
    assert clock.outcome == "cancelled by speech"


def test_kept_axes_and_the_summary_reach_the_body():
    plan = read_performance({"steps": [
        {"skill": "side_eye", "target": "person", "name": "Priya", "size": "small", "hold_s": 2},
        {"skill": "startle", "when": "word", "word": "boo", "count": 2}], "keep": ["gaze", "torso"]})
    assert plan.kept == {"pitch", "yaw", "body"}
    assert plan.summary == "Side eye toward Priya small then hold 2 s; on the word 'boo', startle x2"
    assert read_performance({"rules": []}).summary == "End the standing rules"
    long = Performance(tuple(Step("look", "object", "x" * 60, when="arrive", who="y" * 60) for _ in range(8)))
    assert len(long.summary) <= 512


@pytest.mark.parametrize("spoken,known,whole", [
    ("no", "no", []), ("no", "now then", []), ("no", "no way", ["no"]), ("no", "no.", ["no"]), ("no,", "no,", ["no"]), ("so no", "so no", ["so"]),
    ("don", "don't", []), ("don’", "don’", []), ("Don't", "Don't you", ["don't"]), ("", "", []), ("two  words ", "two  words ", ["two", "words"])])
def test_the_last_word_counts_once_something_follows_it(spoken, known, whole):
    assert p.whole_words(spoken, known) == whole
    assert len(p.whole_words(spoken)) == len(p._tokens(spoken))  # and when nothing more can come


def test_a_standing_rule_reacts_to_each_new_event_until_it_lapses_or_is_dropped():
    plan = read_performance({"rules": [{"when": "laugh", "skill": "giggle", "size": "small", "expires_s": 60},
                                       {"when": "arrive", "who": "Priya", "skill": "perk_up"}]})
    rules = StandingRules()
    rules.set(plan.rules, 0.)
    first = rules.advance(5., [Seen("laugh", 4.9)])
    assert first.steps == (Step("giggle", size="small", when="now"),)
    assert PerformanceRun(first, 5.).cue.phase == "move"
    assert rules.advance(6., [Seen("laugh", 6.)]) is None  # the same bout of laughter
    assert rules.advance(6., [Seen("arrive", 6., "Sam")]) is None
    assert rules.advance(6., [Seen("arrive", 6., "Priya")]).steps[0].skill == "perk_up"
    assert rules.advance(20., [Seen("laugh", 12.)]) is None  # old news
    assert rules.advance(21., [Seen("laugh", 21.)])
    rules.set(None, 22.)
    assert rules.rules
    assert rules.advance(61., [Seen("laugh", 61.)]) is None
    rules.set((), 62.)
    assert rules.advance(63., [Seen("arrive", 63., "Priya")]) is None


def test_music_that_began_just_before_its_rule_was_set_is_what_the_rule_is_for():
    """The ears tell of it a third of a second late, and a rule that missed it left the whole first round to chance."""
    plan = read_performance({"rules": [{"when": "music_start", "skill": "groove", "until": "music_stop"}, {"when": "laugh", "skill": "giggle"}]})
    rules = StandingRules()
    rules.set(plan.rules, 10.)
    assert rules.advance(10.02, [Seen("laugh", 9.7)]) is None
    assert rules.advance(10.02, [Seen("music_start", 9.7)]).steps[0].skill == "groove"
    assert rules.advance(10.02, [Seen("music_start", 9.7)]) is None

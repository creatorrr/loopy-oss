"""How she feels, because of what, and what stays of it. All of it is made up, and nothing here asks anybody."""

import asyncio
import json
import math
from types import SimpleNamespace

import pytest

from loopy.book.memory import Memory
from loopy.book.moment import Moment, Moments
from loopy.book.shelf import Shelf
from loopy.judgment import mood as M
from loopy.judgment.decide import QUESTIONS, Quick
from loopy.judgment.feel import HURT_S, Feelings
from loopy.judgment.meant import Listener
from loopy.judgment.mind import LiveMind
from loopy.judgment.rules import Cue
from loopy.providers.decide import normalize
from loopy.runtime.app import keep_moments
from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args
from tests.test_decide import Answers, goes, room, whole
from tests.test_gemini_runtime import until
from tests.test_live_mind import Room

MEAN, FUN, SAD, KIND, PLAIN = (dict(because=(c, p), strong=n) for c, p, n in (("mean_to_her", .9, 2), ("in_fun", .85, 2), ("their_sorrow", .9, 2), ("kind_to_her", .9, 2), ("nothing", .95, 0)))


def chances(of):
    return normalize(dict(answers=whole(M.QUESTIONS, **of)), M.QUESTIONS)


def touch(mood, t, of, key=None, who="Ada"):
    answers = chances(of)
    mood.touch(t, key, answers["because"]["probabilities"], M.strength(answers), who)
    return mood.at(t)


# The feeling


def test_what_is_meant_hurts_and_what_is_in_fun_does_not():
    mood = M.Mood()
    assert str(touch(mood, 1., FUN)) == "feels glad, because Ada was having fun with her"
    felt = touch(mood, 5., MEAN)
    assert (felt.word, felt.because, felt.whom) == ("hurt", "mean_to_her", "Ada") and felt.pleased < -.7 and felt.stirred > .6
    assert touch(mood, 8., PLAIN).word == "hurt"  # "Whatever. Who rows today"
    assert touch(mood, 12., KIND, who="Bruno").word != "hurt" and touch(mood, 13., KIND).word != "hurt"
    assert mood.at(13.).pleased < .6  # she is not all smiles at once
    assert str(mood.at(200.)) == "feels fine" and mood.at(200.).because == ""


def test_with_somebody_sad_she_is_tender_and_not_sorry_for_herself():
    mood = M.Mood()
    felt = touch(mood, 1., SAD)
    assert felt.word == "tender" and -.35 < felt.pleased < 0 and felt.stirred < M.REST and felt.why(me=True) == "something sad has happened to Ada"
    assert mood.at(60.).word == "tender" and mood.at(240.).word == "fine"


def test_a_thank_you_does_not_make_her_glad_about_a_death():
    mood, rows, work = M.Mood(), [], []
    second = M.Second(mood)
    kept = M.Kept(lambda **parts: rows.append(parts) or "m-1", lambda *a, **k: None, lambda f: work.append(f()), lambda: ((), False, "anyone"), lambda: 1e9)
    touch(mood, 1., SAD)
    for t in range(1, 30):
        if t in (9, 16):  # "Thank you, Loopy", and then a laugh about the old days
            assert touch(mood, float(t), KIND if t == 9 else dict(because=("in_fun", .6), strong=1)).word in ("tender", "fine")[:1 if t == 9 else 2] and second.carriage(t, ("calm", 1.)) == ("calm", 1.)
        kept.step(float(t), mood.at(t))
    assert len(rows) == 1 and rows[0]["because"] == "something sad has happened to Ada"
    joy = touch(mood, 31., dict(because=("their_joy", .9), strong=2))
    assert joy.word == "glad" and joy.because == "their_joy"  # good news ends it


def test_a_bang_startles_her_and_makes_her_forget_nothing():
    mood = M.Mood()
    touch(mood, 1., SAD)
    mood.touch(3., None, dict(fright=1.))
    assert mood.at(3.).word == "startled" and mood.at(12.).word == "tender" and mood.at(12.).because == "their_sorrow"


def test_a_line_that_grows_counts_once_and_as_it_is_in_the_end():
    mood, once = M.Mood(), M.Mood()
    touch(mood, 1., MEAN, key="line")
    touch(mood, 1.5, FUN, key="line")
    touch(once, 1.5, FUN, key="line")
    assert mood.at(2.).pleased == pytest.approx(once.at(2.).pleased, abs=.02) and mood.at(2.).because == "in_fun"


# With the lines


def quick_with(table, feel="shadow", mode="shadow"):
    return Quick(Answers(table), mode, feel)


def test_off_asks_what_it_always_asked():
    quick, ears = Quick(Answers({"Hello": {}}), "shadow"), room("Hello")
    goes(quick, ears, 2.1, 2.7)
    assert quick.questions is QUESTIONS and quick.mood.at(3.).word == "fine" and not quick.happened.notes and quick.second is None and "feel" not in quick.status()


def test_the_log_knows_her_mood_and_whose_it_is_and_no_name_leaves_the_house():
    quick = quick_with({"Go and rust in the rain": MEAN})
    quick.called = lambda who: dict(p1="Petra").get(who, "")
    goes(quick, room("Go and rust in the rain"), 2.1, 2.7, 2.8)
    assert [str(n)[9:] for n in quick.happened.notes] == ["she feels hurt, because Petra was mean to her and meant it"] and quick.happened.lately(3.) == []
    asked = [state for _, _, state in quick.decider.asked]
    assert asked and "Petra" not in json.dumps(asked) and quick.status()["feel"]["word"] == "hurt" and "Petra" not in json.dumps(quick.status())


def test_what_they_say_to_each_other_is_not_done_to_her():
    for said, of in (("You are the best", KIND), ("What a crew of rotten pirates", MEAN)):
        for whom, word in (("loopy", None), ("others", "fine")):
            quick = quick_with({said: of | dict(for_whom=(whom, .95))})
            goes(quick, room(said), 2.1, 2.7, 2.8)
            assert (quick.mood.at(3.).word == "fine") == (word == "fine"), (said, whom)
    quick = quick_with({"My oldest goose died": SAD | dict(for_whom=("others", .95))})
    goes(quick, room("My oldest goose died"), 2.1, 2.7, 2.8)
    assert quick.mood.at(3.).word == "tender"  # and that moves her, whoever is told


def test_what_no_line_tells_is_asked_by_itself():
    quick = quick_with({"the song ends": dict(because=("music", .9), strong=2)})
    ears = room("That was a fine tuba")
    goes(quick, ears, 2.7)
    quick.event(3., "the song ends")
    key, words, state = quick.decider.asked[-1]
    assert key == ("event", 3.) and state["happened"] == "the song ends" and state["talk"] == ["person 1: That was a fine tuba"]
    goes(quick, ears, 3.1)
    assert quick.mood.at(3.1).because == "music" and not quick.known


@pytest.mark.parametrize("feel", ["shadow", "on"])
def test_a_television_does_not_hurt_her(feel):
    ears = Listener()
    quick = quick_with({"Silence, you bucket of bolts": MEAN}, feel)
    room("Silence, you bucket of bolts", ears=ears).lines[1.].loud = True
    goes(quick, ears, 2.1, 2.7)
    assert quick.mood.at(3.).word == "fine" and (feel == "shadow" or not any(line[2] for line in quick.second.lines.values()))


# With the rules of today


def rules(second, *cues, until=3., since=0., feel=None):
    feel = feel or Feelings("at_home", (.4, .4, .5))
    feel.second = second
    for k in range(round(since / .08), round(until / .08)):
        t = k * .08
        feel.update(t, (.4, .4, .5), [Cue("speech", t - at, "p1", 5., .7, .9, detail=what) for at, what in cues if 0 <= t - at < 2.5], ["p1"])
    return feel


def line(words="x", began=0., ended=1., **more):
    return SimpleNamespace(**dict(began=began, ended=ended, words=words, who="p1", bearing=5., nobody=False, loud=False) | more)


def judged(second, of, asked, whole_=True, of_line=None):
    second.judged(of_line or line(), normalize(dict(answers=whole(QUESTIONS | M.QUESTIONS, **of)), QUESTIONS | M.QUESTIONS), asked, whole_)


def test_a_hurt_that_was_none_ends_at_once_and_leaves_nothing_behind():
    alone, second = rules(None, (1., "scold"), until=1.8), M.Second(M.Mood())
    assert alone.hurt_until > alone.t and alone.mood[0] < 0
    judged(second, FUN | dict(tone="teasing"), 1.)
    feel = rules(second, (1., "scold"), until=1.8)
    assert feel.hurt_until <= feel.t and feel.mood[0] > .3 and second.counts == dict(ended=1, begun=0)
    second = M.Second(M.Mood())
    judged(second, dict(because="nothing", tone="scolding", strong=2), 1.)  # nobody despises her, and they are cross with her all the same
    assert rules(second, (1., "scold"), until=1.8).hurt_until > 1.8


def test_half_a_line_ends_no_sorrow_that_the_rest_of_it_brings():
    second = M.Second(M.Mood())
    judged(second, PLAIN, .5, False)  # "My oldest goose", before the rules knew any better
    feel = rules(second, (1., "bad_news"), until=1.8)
    assert feel.grief_until > feel.t
    judged(second, PLAIN, 1.7, False)
    assert rules(second, since=1.8, until=2., feel=feel).grief_until <= feel.t
    judged(second, SAD, 1.9)
    assert rules(second, since=2., until=2.3, feel=feel).grief_until > feel.t and second.counts == dict(ended=1, begun=1)


def test_a_hurt_that_the_rules_have_missed_begins_once_and_heals_as_always():
    second, then = M.Second(M.Mood()), line(began=10., ended=11.)
    judged(second, MEAN, 11., of_line=then)
    feel = rules(second, since=11., until=12.)
    assert 0 < feel.hurt_until - feel.t <= HURT_S and feel.hurt_by == ("p1", 5.) and feel.scolded
    feel.talked_to()
    assert rules(second, since=12., until=19., feel=feel).hurt_until <= feel.t and second.counts["begun"] == 1
    for no in (dict(whole_=False), dict(of_line=line(began=10., ended=11., loud=True))):
        second = M.Second(M.Mood())
        judged(second, MEAN, 11., **dict(of_line=then) | no)
        assert rules(second, since=11., until=12.).hurt_until <= 12.


@pytest.mark.parametrize("what", ["lost", "huff"])
def test_a_lost_game_and_a_huff_stay_with_the_rules(what):
    second = M.Second(M.Mood())
    judged(second, FUN, 1.)
    assert rules(second, (1., what), until=1.8).hurt_until > 1.8 and second.counts["ended"] == 0


def test_how_she_holds_herself_is_one_of_the_moods_that_there_are():
    mood = M.Mood()
    second = M.Second(mood)
    assert second.carriage(1., ("calm", 1.)) == ("calm", 1.) and second.carriage(1., ("delighted", .7)) == ("delighted", .7) and second.carriage(1., ("shy", .85)) == ("shy", .85)
    touch(mood, 1., FUN)
    assert second.carriage(1., ("calm", 1.)) == ("delighted", .7) and second.carriage(1., ("sulky", .75)) == ("sulky", .75) and second.carriage(1., ("playful", .7)) == ("playful", .7)
    touch(mood, 2., MEAN)
    assert second.carriage(2., ("delighted", .7)) == ("calm", 1.) == second.carriage(2., ("calm", 1.))


def test_in_its_shadow_her_body_does_what_it_always_did():
    """With answers that are always sure and always wrong, to the last bit."""
    def lived(feel):
        room = Room(seed=3, quick=quick_with({w: MEAN for w in ("Hello", "Hello Loopy", "Hello Loopy, how are you?")}, feel) if feel else None)
        room.run(3.)
        room.say("Hello Loopy, how are you?")
        room.run(9.)
        assert not feel or room.mind.quick.mood.at(room.mind.quick.t).word == "hurt"
        return room.rows, room.done
    assert lived("shadow") == lived(None) != lived("on")


# What stays of it


def test_a_moment_begins_when_she_leaves_her_rest_and_ends_when_she_is_back(tmp_path):
    moments, work, mood = Moments(Shelf(tmp_path)), [], M.Mood()
    kept = M.Kept(lambda **parts: moments.add(Moment(**parts)).id, moments.learn, work.append, lambda: (("Ada",), False, ("Ada",)), lambda: 1.8e9)
    says = {3.: PLAIN, 10.: FUN, 14.: FUN, 90.: MEAN}
    for k in range(2000):
        t = k * .08
        for at in [at for at in says if at <= t]:
            touch(mood, t, says.pop(at))
        kept.step(t, mood.at(t))
        while work:
            work.pop(0)()
    one, two = Moments(Shelf(tmp_path)).all
    assert one.began == pytest.approx(1.8e9 + 10, abs=.2) and 30 < one.ended - one.began < 80 and one.pleased > .5 and one.because == "Ada was having fun with me" and one.who == one.hear == ("Ada",) and one.what == ""
    assert two.pleased < -.7 and two.because == "Ada was mean to me and meant it" and two.stirred > .5 and two.weight > .6


def test_a_feeling_that_is_still_going_on_when_the_power_goes_is_there_as_strong_as_it_was(tmp_path):
    moments, mood = Moments(Shelf(tmp_path)), M.Mood()
    kept = M.Kept(lambda **parts: moments.add(Moment(**parts)).id, moments.learn, lambda f: f(), lambda: ((), False, "anyone"), lambda: 1.8e9)
    for t in range(1, 45):
        if t in (2, 12, 30):
            touch(mood, float(t), dict(because=("mean_to_her", .5 if t == 2 else .95), strong=2))
        kept.step(float(t), mood.at(t))
    [one] = Moments(Shelf(tmp_path)).all
    assert one.pleased < -.85 and one.ended - one.began > 20


def test_a_moment_that_somebody_else_has_written_learns_how_it_felt(tmp_path):
    moments, work, mood = Moments(Shelf(tmp_path)), [], M.Mood()
    kept = M.Kept(lambda **parts: moments.add(Moment(**parts)).id, moments.learn, work.append, lambda: ((), False, "anyone"), lambda: 1.8e9,
                  lambda since: [(m.id, m.began) for m in moments.all if m.began >= since and m.pleased is None])
    touch(mood, 20., SAD)
    moments.add(Moment(began=1.8e9 + 25, what="A picture of the fog.", picture="1.jpg"))
    moments.add(Moment(began=1.8e9 - 4000, what="Yesterday"))
    for k in range(1, 260):
        kept.step(k * .5, mood.at(k * .5) if k > 40 else M.Mood().at(k * .5))
        while work:
            work.pop(0)()
    fog, old = (next(m for m in moments.all if m.what.startswith(w)) for w in ("A pic", "Yest"))
    assert fog.pleased == pytest.approx(-.26, abs=.03) and fog.because == "something sad has happened to Ada" and fog.picture == "1.jpg" and old.pleased is None


def test_an_ordinary_evening_leaves_nothing_and_a_wild_one_not_everything():
    def lived(of, seconds, every):
        rows, mood = [], M.Mood()
        kept = M.Kept(lambda **parts: rows.append(parts) or f"m-{len(rows)}", lambda *a, **k: None, lambda f: f(), lambda: ((), False, "anyone"), lambda: 1e9)
        for k in range(round(seconds / .5)):
            if k % round(every / .5) == 10:
                touch(mood, k * .5, of)
            kept.step(k * .5, mood.at(k * .5))
        kept.wake()
        return rows
    assert lived(PLAIN, 1200, 10) == [] and len(lived(FUN, 3600, 120)) <= M.MOST
    assert all(math.isfinite(r["began"]) and r["ended"] >= r["began"] for r in lived(FUN, 600, 120))


def test_what_goes_wrong_with_her_book_ends_the_moments_and_not_the_decision():
    quick = quick_with({"Go and rust in the rain": MEAN})
    quick.kept = SimpleNamespace(step=lambda *_: 1 / 0, wake=lambda: None)
    goes(quick, room("Go and rust in the rain"), 2.1, 2.7, 2.8)
    assert quick.kept is None and quick.mood.at(3.).word == "hurt"


async def test_a_file_that_nobody_can_read_ends_the_moments_and_not_play(tmp_path):
    memory, mind = Memory(Shelf(tmp_path), keeps=True), LiveMind(quick=quick_with({}))
    keep_moments(memory, mind)
    (tmp_path / "moments.json").write_text('[{"id": "m-1", "beg')
    touch(mind.quick.mood, 1., MEAN)
    for k in range(80):
        mind.quick.kept.step(1 + k * .08, mind.quick.mood.at(1 + k * .08))
    assert memory.todo
    service = asyncio.create_task(memory.attend())
    await until(lambda: service.done() or not memory.todo and mind.quick.kept is None, timeout=3)
    assert not service.done()  # when a service ends, the app does
    service.cancel()


def test_her_judgment_tells_of_songs_and_of_people(monkeypatch):
    mind = LiveMind(quick=quick_with({}))
    told, here = [], [()]
    monkeypatch.setattr(mind.quick, "event", lambda t, what: told.append((t, what)))
    monkeypatch.setattr(mind, "here", lambda: here[0])
    scene = SimpleNamespace(music=[], own=[], voices=[], facing=(0., 0.), spots=())
    song = Cue("music", 2., sure=.8, ongoing=True)
    for t in range(120):
        here[0], mind.judge.cues = ("p1",) if t < 10 or t > 60 else (), (song,) if 3 < t < 8 else (Cue("music_stop", 0., sure=.9),) if t == 9 else ()
        mind._ask_quickly(float(t), scene)
    assert told == [(4., "a song begins"), (9., "the song ends"), (30., "everybody has gone"), (61., "somebody comes in"), (61., "nobody has said anything for a minute")] or [w for _, w in told] == [
        "a song begins", "the song ends", "everybody has gone", "nobody has said anything for a minute", "somebody comes in"]


def test_it_needs_the_quick_decision():
    base = ["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--behavior", "off", "--er", "on", "--body-controller", "gemma", "--body-motion", "stream"]
    args = parser().parse_args(base)
    assert args.feel == args.inner == "off"
    for more in (["--feel", "shadow"], ["--inner", "write"]):
        with pytest.raises(ValueError, match="need --decide"):
            validate_args(parser().parse_args([*base, *more]))

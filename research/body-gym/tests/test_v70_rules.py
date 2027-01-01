"""Loopy's character as behaviour: what it must do, and what it must never do."""

from dataclasses import replace

import pytest
from body_gym.v70.contract import DETERMINISTIC, EVENT_KINDS, SKILLS
from body_gym.v70.persona import SETTINGS

from loopy.judgment.feel import Feelings
from loopy.judgment.pastime import Idea
from loopy.judgment.rules import (
    AWAY,
    BY_ITSELF,
    CHEER,
    JOLLY,
    MINE,
    RESTING,
    RULES,
    SAID,
    SECOND,
    Context,
    Cue,
    Doing,
    Option,
    Show,
    Then,
    carriage,
    leads_to,
    react,
    vetoes,
)


def best(x):
    return max(react(x).reactions, key=lambda r: r.weight)


def skills(x):
    return {r.skill for r in react(x).reactions}


def odds(x):
    return {r.skill: r.weight for r in react(x).reactions}


def way(x, skill):
    return next(r for r in react(x).reactions if r.skill == skill)


def test_every_event_kind_has_a_rule_and_valid_answers():
    for kind in set(EVENT_KINDS) - {"directive"}:
        for repeats in range(4):
            for ease in (0.1, 0.9):
                for sure in (0.2, 1.0):
                    a = react(Context((Cue(kind, 0.1, "x", 30.0, repeats=repeats, sure=sure),), ease=ease))
                    assert abs(sum(r.weight for r in a.reactions) - 1) < 0.01
                    assert not {r.skill for r in a.reactions} & set(a.forbidden)
    assert set(RULES) - set(EVENT_KINDS) == {"music", "ride", "overheard", "about_me", "eye_contact"}


def test_a_fright_fades_with_repetition_and_turns_into_curiosity():
    first, second, fourth = (Context((Cue("bang", 0.1, "sound", 40.0, 0.9, repeats=n),)) for n in (0, 1, 3))
    assert best(first).skill == "startle" and best(second).skill == "side_eye" and best(fourth).phase == "wait"
    after = Context((Cue("bang", 1.6, "sound", 40.0, 0.9),), recent=(("startle", "sound", 0.2),), then=Then("curious", 1.4))
    assert best(after).skill == "inspect" and best(after).bearing == 40.0


def test_sad_news_is_mirrored_and_never_bounced():
    a = react(Context((Cue("speech", 0.2, "p1", detail="bad_news"),), arousal=1.0, valence=1.0))
    assert {r.skill for r in a.reactions} == {"droop", "bow"} and "bounce" in a.forbidden


def test_reported_commands_and_unfinished_sentences_are_not_acted_on():
    assert best(Context((Cue("speech", 0.2, "p1", detail="quoted_command"),))).phase == "wait"
    assert skills(Context((Cue("speech", 0.2, "p1", detail="good_news", sure=0.3),))) <= {"listen", "still"}


def test_shy_with_strangers_and_a_showman_with_friends():
    song = Cue("music", 5, "music", detail="", ongoing=True)
    assert skills(Context((song,), ease=0.2)) == {"groove", "sway", "antenna_dance"} and best(Context((song,), ease=0.2)).intensity < best(Context((song,), ease=0.9)).intensity
    assert best(Context((song,), ease=0.9)).skill == "groove"
    assert "bounce" in react(Context((Cue("arrive", 0.1, "p1"),), ease=0.2)).forbidden


def test_music_gets_attention_before_dancing_and_no_beat_means_no_dance():
    begins = Cue("music_start", 0.5, "music", sure=0.3, ongoing=True)
    assert not skills(Context((begins,))) & {"groove", "headbang"}
    assert skills(Context((replace(begins, sure=0.8),), ease=0.9)) == {"groove", "headbang"}  # and once there is a beat it waits no longer
    assert "groove" in react(Context((Cue("music", 5, "music", sure=0.3, ongoing=True),))).forbidden


def test_a_weak_cue_does_not_chop_a_gesture_but_a_strong_one_may():
    busy = Doing("inspect", 0.5, 1.0, "p1")
    assert best(Context((Cue("look_away", 0.1, "p2"),), busy)).phase == "continue"
    assert best(Context((Cue("bang", 0.05, "sound", 50.0, 1.0),), busy)).skill == "startle"


def test_a_repeated_bang_is_not_lost_to_a_look_that_has_just_begun():
    again = Cue("bang", 0.2, "sound", 50.0, 1.0, repeats=1)
    assert all(r.phase == "start" for r in react(Context((again,), Doing("look", 0.1, 1.5, "p1"))).reactions)
    answer = best(Context((again,)))
    assert best(Context((again,), Doing(answer.skill, 0.1, 1.0, answer.about))).phase == "continue"  # that was the answer to it


def test_listening_gives_way_to_the_answer_it_was_waiting_for():
    news = Cue("speech", 0.1, "p1", detail="good_news")
    answer = react(Context((news,), Doing("listen", 1.0, 1.0, "p1")))
    assert sum(r.weight for r in answer.reactions if r.skill in ("wiggle", "bounce", "perk_up", "applaud")) == pytest.approx(1)
    chat = react(Context((replace(news, detail="chat"),), Doing("listen", 1.0, 1.0, "p1")))
    assert best(Context((replace(news, detail="chat"),), Doing("listen", 1.0, 1.0, "p1"))).phase == "continue"
    assert "wait" not in {r.phase for r in chat.reactions}


def test_the_first_sway_grows_into_a_dance_and_a_slow_song_keeps_it():
    song, swaying = Cue("music", 4, "sound", ongoing=True), Doing("sway", 2.0, 3.0, "sound")
    for since in (0.2, 2.0):  # it need not finish anything first
        assert best(Context((song,), replace(swaying, since=since), ease=0.9)).skill == "groove"
    assert best(Context((replace(song, detail="slow"),), swaying, ease=0.9)).phase == "continue"


def test_what_has_had_its_time_is_put_down_or_replaced():
    over = Doing("listen", 3.0, 0.0, "p1")
    assert [(r.phase, r.skill, r.weight) for r in react(Context((), over)).reactions] == [("finish", "listen", 1.0)]
    assert [r.phase for r in react(Context((Cue("bang", 0.1, "sound"),), Doing("groove", 3, 3), held=True)).reactions] == ["finish"]
    assert "finish" not in {r.phase for r in react(Context((Cue("bang", 0.1, "sound"),), over)).reactions}


def test_an_unclear_sight_is_watched_and_not_answered():
    hand = Cue("wave", 0.1, "p1", 30.0, sure=0.4, off=30.0)
    answer = react(Context((hand,), ease=0.9))
    assert {r.skill for r in answer.reactions} == {"still", "glance"} and "greet" in answer.forbidden
    for known in (replace(hand, off=4.0), replace(hand, repeats=1)):  # it is looking at them already, or has had a look
        assert best(Context((known,), ease=0.9)).phase == "wait" and skills(Context((known,), ease=0.9)) == {"still", "ear_flick"}


def test_who_leans_over_the_desk_again_and_again_is_met_once():
    closer = Cue("approach", 0.1, "p1", 5.0, strength=0.7, sure=0.7)
    assert {"look", "lean_in", "perk_up"} == skills(Context((closer,), ease=0.9))
    again = Context((replace(closer, repeats=1),), ease=0.9)
    assert best(again).phase == "wait" and skills(again) <= {"still", "ear_flick"}


def test_it_does_nothing_of_its_own_twice_running():
    room = Context((), quiet_for=20.0, rested=20.0, left_alone=6.0, company=("p1", 24.0))  # once it is left alone ``pastime`` sees to that
    for skill in ("ear_flick", "glance"):
        assert skill in skills(room) and skill not in skills(replace(room, recent=((skill, "", 21.0),)))


@pytest.mark.parametrize("kind", ["reach", "approach", "arrive", "tilt_head"])
def test_a_faint_sign_deserves_an_ear_at_most(kind):
    x = Context((Cue(kind, 0.1, "p1", 40.0, sure=0.35, off=40.0),), ease=0.9)
    answer = react(x)
    assert best(x).phase == "wait"
    assert {r.skill for r in answer.reactions} == {"still", "ear_flick"} and all(r.bearing is None for r in answer.reactions if r.phase == "start")


def test_repeating_the_same_intent_continues_it():
    answer = react(Context((Cue("music", 6, "music", ongoing=True),), Doing("groove", 3, 4, "music")))
    assert [r.phase for r in answer.reactions] == ["continue"]


def test_applause_after_a_performance_earns_a_bow():
    clap = Cue("clap", 0.3, "p1")
    assert best(Context((clap,), recent=(("groove", "music", 1.0),))).skill == "take_bow"
    assert "take_bow" not in skills(Context((clap,)))


def test_quiet_moments_are_still_but_for_what_it_is_up_to_by_itself():
    alone, beside = Context((), quiet_for=20, arousal=0.1), Context((), quiet_for=20, left_alone=6.0, company=("p1", 5.0))
    assert skills(alone) == {"still"} and best(replace(beside, rested=5)).weight == 1
    assert next(r for r in react(beside).reactions if r.skill == "still").weight > 0.35
    idea = Idea(4, Option("inspect", 1.0, "curious", 0.7, 0.4, 3.0, (0.0, 3.0), at=("thing~1", -20.0)))
    answer = react(replace(alone, idea=idea, arousal=0.9))
    assert [(r.skill, r.about, r.bearing, r.intensity, r.hold_s, r.note) for r in answer.reactions] == [("inspect", "thing~1", -20.0, 0.7, 3.0, BY_ITSELF)]  # as it was thought of
    assert answer.matter == ("pastime", 4) and "inspect" not in skills(replace(beside, idea=idea))
    assert skills(replace(beside, idea=idea._replace(brief=True))) == {"inspect"}  # but a look aside is all right in company
    assert skills(replace(alone, idea=idea, cues=(Cue("bang", 0.1, "sound", 40.0),))) <= {"startle", "flinch"}


def test_after_a_look_elsewhere_it_goes_back_to_the_person():
    back = react(Context((), astray=True, company=("p1", 30.0))).reactions
    assert [(r.skill, r.about, r.weight) for r in back] == [("look", "p1", 1.0)]


# --- what may interrupt what ----------------------------------------------------------------

SONG = Cue("music", 6, "p1", 5.0, 0.7, 0.8, ongoing=True)


def dancing(*cues, **more):
    return react(Context((*cues, SONG), Doing("groove", 3.0, 4.0, "p1"), ease=0.9, **more)).reactions


@pytest.mark.parametrize("kind", ["tilt_head", "reach", "approach", "laugh", "move_object", "odd_sound", "voice_offscreen", "own_speech"])
def test_music_stays_in_charge_while_small_things_happen(kind):
    for sure in (0.35, 0.9):
        assert {r.skill for r in dancing(Cue(kind, 0.1, "p2", 40.0, 0.7, sure, off=35.0))} == {"groove"}
    tilted = dancing(Cue("tilt_head", 0.1, "p2", 40.0, 0.7, 0.8, off=35.0))[0]
    assert tilted.phase == "revise" and 10 < tilted.bearing < 20  # toward them, and the dance goes on


@pytest.mark.parametrize("kind", ["arrive", "wave", "dance", "approach", "laugh", "clap"])
def test_who_waves_comes_in_or_claps_along_gets_its_eyes_and_the_dance_goes_on(kind):
    """Start the dance with a clear beat and keep its energy."""
    cue = Cue(kind, 0.1, "p2", 40.0, 0.7, 0.9, off=35.0)
    for weaker in (cue, replace(cue, sure=0.35), replace(cue, repeats=1)):
        for settled in ("", "groove"):
            assert {(r.phase, r.skill) for r in dancing(weaker, dance=settled)} <= {("continue", "groove"), ("revise", "groove")}
    vague = react(Context((cue, replace(SONG, sure=0.3)), Doing("groove", 0.4, 6.0, "p1"), ease=0.9))  # no song to be sure of
    assert kind not in ("arrive", "wave") or "greet" in {r.skill for r in vague.reactions}
    if kind in ("arrive", "wave", "dance"):
        (eyes,) = dancing(cue, dance="groove")
        assert (eyes.phase, eyes.skill) == ("revise", "groove") and 10 < eyes.bearing < 20
    if kind in ("arrive", "wave"):  # when it is not dancing just now there is time for a greeting
        assert "greet" in skills(Context((cue, SONG), ease=0.9, dance="groove"))


@pytest.mark.parametrize("cue", [Cue("bang", 0.05, "sound", 50.0, 1.0), *(Cue("speech", 0.1, "p2", 20.0, 0.7, 0.85, detail=d) for d in ("call", "stop", "ask", "bad_news"))])
def test_something_strong_interrupts_a_dance(cue):
    beatless = replace(SONG, sure=0.3)  # a dance goes on through that, and none begins
    assert skills(Context((beatless,), Doing("groove", 3.0, 4.0, "p1"), ease=0.9, dance="groove")) == {"groove"} and "groove" not in skills(Context((beatless,), ease=0.9, dance="groove"))
    assert not {r.skill for r in dancing(cue) if r.phase != "finish"} & {"groove", "sway"}
    goes_on = cue.detail == "ask"  # once it dances to the beat, a question is for its voice
    assert ({r.skill for r in dancing(cue, dance="groove")} == {"groove"}) == goes_on


def test_a_dance_goes_round_with_whoever_spins_but_not_every_time():
    spun = [{r.skill for r in dancing(Cue("ride", 0.1, "p1", 0.0, 0.8, 0.9, repeats, detail=what), dance="groove")}
            for what, repeats in (("round", 0), ("spin", 0), ("round", 1), ("spin", 1), ("glide", 0), ("fro", 0))]
    assert spun == [{"wiggle"}, {"recover"}, {"groove"}, {"groove"}, {"groove"}, {"groove"}]


def test_when_the_music_stops_it_freezes_and_only_then_looks_round():
    stop = Cue("music_stop", 0.0, "sound", 70.0, 0.8, 0.9)
    freeze = react(Context((stop,), Doing("groove", 3.0, 4.0, "p1"), company=("p1", 20.0))).reactions
    assert [(r.skill, r.bearing) for r in freeze] == [("freeze", None)]
    after = Context((replace(stop, age=1.4),), recent=(("freeze", "", 0.1), ("groove", "p1", 1.4)), company=("p1", 20.0), then=Then("lost_tune", 1.4))
    assert [(r.skill, r.bearing) for r in react(after).reactions] == [("look", 70.0)]  # where has the rest of the song gone?
    after = replace(after, cues=(replace(stop, age=3.4),), then=Then("look_round", 1.8))
    assert leads_to("look", replace(after, doing=Doing("look", 0.0, 2.0, "sound"))) == "look_round" and leads_to("look", replace(after, doing=Doing("look", 0.0, 2.0, "p1"))) == ""
    assert {(r.skill, r.about) for r in react(after).reactions} == {("tilt", "p1"), ("look", "p1")}  # and nothing swings in time


def test_nothing_turns_it_away_from_someone_who_is_sad():
    x = Context((), tender=("p1", -20.0), company=("p1", -20.0))
    for other in (Cue("odd_sound", 0.1, "sound", 60.0), Cue("arrive", 0.1, "p2", 50.0), Cue("voice_offscreen", 0.1, "speaker", 80.0), Cue("wave", 0.1, "p2", 40.0)):
        assert best(replace(x, cues=(other,))).phase == "wait"
    wince = react(replace(x, cues=(Cue("bang", 0.05, "sound", 90.0, 1.0),))).reactions
    assert {r.skill for r in wince} == {"flinch", "ear_flick"} and all(r.bearing in (None, -20.0) for r in wince)


def test_it_finds_a_speaker_and_then_keeps_a_straight_face():
    talking = Cue("speech", 0.5, "p1", 30.0, 0.7, 0.3, ongoing=True, off=30.0)
    assert skills(Context((talking,))) == {"look", "listen"}
    assert skills(Context((talking, Cue("arrive", 0.1, "p2", -30.0, 0.7, 0.75)))) == {"look", "listen"}
    assert best(Context((replace(talking, off=3.0),))).phase == "wait"
    unseen = replace(talking, about="speaker")
    assert best(Context((unseen,), company=("p1", 0.0))).phase == "wait"


def test_an_answer_goes_to_the_company_unless_it_is_for_someone_unseen():
    asked = Cue("speech", 0.1, "speaker", 80.0, 0.7, 0.85, detail="ask", off=60.0)
    at_whom = {d: {r.about for r in react(Context((replace(asked, detail=d),), company=("p1", 5.0))).reactions} for d in ("ask", "call", "bad_news")}
    assert at_whom == dict(ask={"p1"}, call={"speaker"}, bad_news={"speaker"})


def test_what_it_does_for_itself_gives_way_to_a_thing_that_moves():
    moved = Cue("move_object", 0.0, "o1", -10.0, 0.7, 0.6)
    assert skills(Context((moved,), Doing("glance", 0.3, 1.1, "p1"))) == {"follow", "inspect"}
    assert best(Context((moved,), Doing("look", 0.3, 1.1, "p1"))).phase == "continue"


def test_a_peek_that_has_just_begun_is_finished_before_its_name_is_answered():
    name = Cue("speech", 0.1, "p1", 30.0, 0.7, 0.85, detail="call", off=40.0)
    assert best(Context((name,), Doing("follow", 0.3, 1.3, "o1"))).phase == "continue"
    assert skills(Context((name,), Doing("follow", 1.1, 0.5, "o1"))) == {"look", "perk_up"}


# --- feelings and what went before -----------------------------------------------------------
# The numbers in the first five are the reviewer's worked examples.


def test_example_1_a_wave_while_warming_up():
    hello = Context((Cue("wave", 0.1, "p1", 10.0),), arousal=0.4, valence=0.2)
    shy = replace(hello, ease=0.15)
    assert odds(shy) == dict(greet=1.0) and way(shy, "greet").mood == "shy"  # shy, and still an answer
    assert way(shy, "greet").intensity == pytest.approx(0.53) and way(shy, "greet").onset[0] == pytest.approx(0.28)
    hides = Context((), ease=0.15, then=Then("bashful", 2.0))
    assert skills(hides) == {"shy", "peek"} and leads_to("greet", hides) == "bashful" and leads_to("greet", replace(hides, ease=0.8)) == ""
    friend = replace(hello, ease=0.85, valence=0.4)
    assert odds(friend) == pytest.approx(dict(greet=0.75, perk_up=0.25)) and way(friend, "greet").intensity == pytest.approx(0.62)
    low = replace(friend, valence=-0.2)
    assert odds(low)["perk_up"] == pytest.approx(0.143, abs=1e-3)
    assert way(low, "perk_up").intensity < way(friend, "perk_up").intensity and way(low, "perk_up").tempo < way(friend, "perk_up").tempo
    again = replace(friend, cues=(replace(hello.cues[0], repeats=1),), recent=(("greet", "p1", 2.0),))
    assert odds(again)["greet"] < odds(replace(again, recent=(("greet", "p2", 2.0),)))["greet"] == 0.45  # for that person only


def test_example_1_a_wave_while_it_still_hurts_gets_a_guarded_peek_and_ends_the_sulk():
    wave, sulking = Cue("wave", 0.1, "p1", 10.0), Doing("sulk", 6.0, 14.0, "self")
    smarting = Context((wave,), ease=0.8, hurt=12.0, hurt_by=("p1", 10.0))
    assert best(smarting).skill == "peek" and not skills(smarting) & JOLLY
    waiting = replace(smarting, doing=sulking, then=Then("forgive", 6.0))
    assert [(r.phase, r.skill) for r in react(waiting).reactions] == [("continue", "sulk")]  # no new sulk either
    mended = best(replace(waiting, hurt=0.0))
    assert (mended.phase, mended.skill, mended.about, mended.bearing) == ("start", "forgive", "p1", 10.0)


BAD = Cue("speech", 0.1, "p1", 10.0, 0.7, 0.85, detail="bad_news")


def test_example_2_bad_news_interrupts_a_good_mood():
    unclear = replace(BAD, detail="", sure=0.3, ongoing=True)
    assert skills(Context((unclear,), valence=0.8, arousal=0.8)) <= {"still", "listen"}
    song = Cue("music", 6, "sound", 5.0, ongoing=True)
    for showing in ("bounce", "laugh", "groove"):
        heard = Context((BAD, song) if showing == "groove" else (BAD,), Doing(showing, 1.5, 2.0, "p1"), valence=0.8, arousal=0.8, sorrow=18.0, tender=("p1", 10.0))
        assert {(r.phase, r.skill) for r in react(heard).reactions} == {("start", "droop"), ("start", "bow")}
        assert best(heard).tempo <= 0.2
    close = Context((), company=("p1", 10.0), tender=("p1", 10.0), sorrow=15.0, valence=-0.5, arousal=0.3, then=Then("comfort", 2.5))
    stays = react(replace(close, then=Then("comfort", 3.5))).reactions
    assert {(r.skill, r.mood, r.about) for r in stays} == {("look", "sad", "p1"), ("listen", "sad", "p1")} and all(r.intensity >= 0.7 for r in stays)  # its ears stay down
    assert carriage(close)[0] == "sad" and carriage(replace(close, sorrow=5.0))[0] == "tender"
    assert not react(close).reactions[0].phase == "start"  # the sinking is seen first
    still_sad = react(replace(close, then=None, cues=(replace(BAD, repeats=1),)))
    assert {r.skill for r in still_sad.reactions} == {"look", "listen"}  # no second collapse, and no perking up either
    after = react(replace(close, then=None, quiet_for=9.0, rested=20.0))
    assert [r.phase for r in after.reactions] == ["wait"] and JOLLY <= set(after.forbidden)  # and no cheering up on a timer


def test_example_3_a_sudden_sound():
    bang = Cue("bang", 0.1, "sound", 40.0, 0.9)
    calm, jumpy = Context((bang,), ease=0.85, arousal=0.4), Context((bang,), ease=0.5, arousal=0.8, valence=-0.1)
    for x in (calm, jumpy):
        assert skills(x) == {"startle", "flinch"} and way(x, "startle").tempo == 0.95
    assert way(jumpy, "startle").intensity > way(calm, "startle").intensity
    assert skills(replace(calm, doing=Doing("doze", 9.0, 5.0))) == {"wake_start"}
    after = Context((replace(bang, age=1.5),), Doing("startle", 1.25, 0.05, "sound"), then=Then("curious", 1.25), ease=0.85, exploration=0.9, arousal=0.4)
    assert odds(after)["inspect"] == pytest.approx(1.30 / 1.80, abs=1e-3) and way(after, "inspect").hold_s == pytest.approx(1.75)
    assert best(replace(after, ease=0.2, exploration=0.5)).skill == "peek"
    assert best(replace(calm, cues=(replace(bang, repeats=1),))).mood == "suspicious"
    third = replace(calm, cues=(replace(bang, repeats=2),), company=("p1", 5.0))  # enough of it: a cocked head at them, or a shoulder and round again by itself
    assert best(third).skill == "tilt" and best(third).about == "p1"
    assert way(third, "grumble").about == "self" and way(third, "grumble").bearing < -20
    again = replace(calm, cues=(replace(bang, repeats=2, age=3.0),), company=("p1", 5.0), then=Then("had_enough", 2.5))
    assert leads_to("grumble", again) == "had_enough" and best(again).about == "p1"


def test_example_4_the_object_disappears():
    gone = Cue("take_object", 0.1, "o1", 30.0, 0.7, 0.9)
    plain = Context((gone,), ease=0.75, exploration=0.5, arousal=0.4)
    assert odds(plain) == pytest.approx(dict(inspect=0.75, double_take=0.25))
    case = replace(plain, exploration=0.9)
    assert odds(case)["inspect"] == pytest.approx(6 / 7, abs=1e-3)
    look = way(case, "inspect")
    assert (look.mood, look.intensity, look.hold_s) == ("suspicious", 0.65, pytest.approx(1.15))  # it bends right down to the empty place
    searched = replace(case, recent=(("inspect", "o1", 2.0),))
    assert odds(searched) == pytest.approx(dict(inspect=0.75, double_take=0.25))  # the novelty has worn off
    asked = replace(case, cues=(replace(gone, age=2.4),), company=("p1", -20.0), then=Then("who_has_it", 2.0))
    assert leads_to("inspect", asked) == "who_has_it" and {(r.skill, r.about) for r in react(asked).reactions} == {("tilt", "p1"), ("side_eye", "p1")}
    following = Doing("follow", 0.3, 1.3, "o1")  # it was following the thing, and there is nothing left to follow
    assert skills(replace(case, doing=following)) == {"inspect", "double_take"} == skills(case)
    assert way(replace(case, ease=0.2), "inspect").mood != "suspicious"  # no costume for strangers


def test_example_5_the_daydream_is_interrupted():
    away = Doing("daydream", 3.0, 3.0, "self")
    called = Context((Cue("speech", 0.1, "p1", 20.0, 0.7, 0.9, detail="call", off=30.0),), away, ease=0.85, arousal=0.4, company=("p1", 20.0))
    assert odds(called) == pytest.approx(dict(caught=0.7, look=0.3)) and way(called, "caught").tempo == pytest.approx(0.85)
    voice = replace(called, cues=(replace(called.cues[0], detail="", sure=0.3, ongoing=True),), left_alone=0.0)
    assert skills(voice) == {"caught", "look"}  # it comes back for a voice before it knows what they want
    assert skills(replace(voice, cues=())) == {"caught", "look"} and best(replace(voice, cues=(), left_alone=2.0)).phase == "finish"
    turn = best(replace(called, cues=(), doing=Doing(), then=Then("face_them", 1.5)))
    assert (turn.skill, turn.about) == ("look", "p1")
    guarded = replace(called, ease=0.2)
    assert odds(guarded) == pytest.approx(dict(look=0.9 / 1.6, caught=0.7 / 1.6), abs=1e-3) and way(guarded, "look").tempo < way(called, "look").tempo
    order = replace(called, cues=(replace(called.cues[0], detail="command"),))
    assert skills(order) == {"look", "listen"} and all(0.6 <= r.onset[0] <= 1.0 for r in react(order).reactions)
    barked = replace(order, doing=Doing(), cues=(replace(order.cues[0], repeats=1),))
    assert skills(barked) == {"side_eye", "lean_back"}  # the boundary, once
    assert best(replace(barked, cues=(replace(order.cues[0], repeats=2),))).phase == "wait"
    assert best(replace(barked, cues=(replace(order.cues[0], detail="ask"),))).skill == "tilt"  # asked nicely
    assert [r.phase for r in react(replace(order, held=True)).reactions] == ["finish"]


def test_a_scolding_makes_it_wince_and_then_turns_it_away_and_low():
    told = Context((Cue("speech", 0.1, "p1", -15.0, detail="scold"),), ease=0.8, hurt=26.0, hurt_by=("p1", -15.0))
    assert skills(told) == {"flinch", "freeze"} and way(told, "flinch").hold_s >= 1  # held until the sulk takes over
    told = replace(told, cues=(replace(told.cues[0], age=1.2),), hurt=25.0, then=Then("sulk", 1.0))
    then = best(told)
    assert (then.skill, then.mood, then.about) == ("sulk", "sulky", "self") and 20 <= abs(then.bearing + 15) <= 30
    assert best(replace(told, hurt_by=("p1", 60.0))).bearing < 60  # toward the room, not the wall


def test_a_bang_is_no_reason_to_sulk_even_while_something_still_hurts():
    bang = Cue("bang", 1.0, "sound", 40.0)
    assert leads_to("flinch", Context((bang,), hurt=8.0)) == leads_to("flinch", Context((bang,), hurt=8.0, hurt_by=("p1", 0.0))) == "curious"
    assert leads_to("flinch", Context((), hurt=8.0, hurt_by=("p1", 0.0))) == "sulk" and leads_to("flinch", Context(())) == ""


def test_its_joke_is_followed_by_relief_or_a_small_droop():
    told = Context((), company=("p1", 5.0), then=Then("landed", 1.5), show=Show("joke", 1.8))
    assert best(told).phase == "wait"
    assert best(replace(told, show=Show("joke", 2.5, True))).skill == "relief"
    flat = best(replace(told, then=Then("landed", 3.4), show=Show("joke", 3.6, False)))
    assert flat.skill == "droop" and flat.intensity <= 0.4


def test_praise_pleases_it_in_secret_unless_somebody_wants_something():
    nice, want = Cue("speech", 2.2, "p1", detail="praise"), Cue("speech", 0.2, "p1", detail="ask")
    assert best(Context((replace(nice, age=0.2),))).hold_s >= 2.5  # the sidelong look waits for what they want
    x = Context((nice,), then=Then("pleased", 4.0), arousal=0.5)
    assert skills(x) >= {"proud", "wiggle"}
    assert "proud" not in skills(replace(x, cues=(nice, want)))


def test_a_second_beat_gives_way_only_to_something_new_and_strong():
    waiting = Context((), then=Then("comfort", 3.5), sorrow=15.0, tender=("p1", 0.0), company=("p1", 0.0))
    chat, name = Cue("speech", 0.1, "p2", detail="chat"), Cue("speech", 0.1, "p2", 30.0, 0.7, 0.9, detail="call")
    assert skills(replace(waiting, cues=(chat,))) == {"look", "listen"}
    assert {r.about for r in react(replace(waiting, cues=(name,))).reactions} == {"p2"}
    assert {r.about for r in react(replace(waiting, cues=(replace(name, age=4.0),))).reactions} == {"p1"}  # that is older than the first beat


@pytest.mark.parametrize("why", SECOND)
def test_a_second_beat_never_comes_at_once_nor_when_nothing_calls_for_it(why):
    assert best(Context((), then=Then(why, 0.1), company=("p1", 0.0))).phase == "wait"


CUES = [*((k, "") for k in sorted(set(EVENT_KINDS) - {"directive", "nothing", "silence", "speech", "own_speech"})), *(("speech", a) for a in SAID),
        *(("own_speech", a) for a in (*MINE, "punchline")), ("music", "slow"), ("music", "wild")]
STATES = [{}, dict(ease=0.2), dict(hurt=20.0, hurt_by=("p1", 0.0), valence=-0.6), dict(sorrow=15.0, valence=-0.5), dict(tender=("p1", 0.0), sorrow=18.0)]


@pytest.mark.parametrize("state", STATES, ids=("plain", "shy", "hurt", "sorrow", "tender"))
def test_no_gesture_goes_on_once_it_is_out_of_the_question(state):
    for running in sorted(set(SKILLS) - RESTING - DETERMINISTIC):
        for kind, detail in CUES:
            for repeats in (0, 1, 3):
                for since in (0.3, 2.0):  # even what has only just begun
                    cue = Cue(kind, 0.1, "p1", 20.0, 0.7, 0.9, repeats, detail, kind == "music")
                    x = Context((cue,), Doing(running, since, 1.5, "p1"), **state)
                    answer = react(x)
                    assert vetoes(x) <= set(answer.forbidden)
                    assert not [r for r in answer.reactions if r.phase != "finish" and r.skill in answer.forbidden], (running, kind, detail)
                    assert answer.reactions and abs(sum(r.weight for r in answer.reactions) - 1) < 0.01


def test_an_uncertain_reading_stops_nothing():
    x = Context((Cue("wave", 0.1, "p1", 10.0, sure=0.4),), Doing("greet", 0.5, 1.5, "p1"))
    assert best(x).phase == "continue"


def test_mood_shows_in_how_a_thing_is_done():
    def nod(**mood):
        return way(Context((Cue("own_speech", 0.1, "p1", detail="agree"),), **mood), "nod")
    sleepy, eager = nod(arousal=0.1, valence=0.1), nod(arousal=0.9, valence=0.7)
    assert eager.intensity - sleepy.intensity > 0.4 and eager.tempo - sleepy.tempo > 0.3 and sleepy.mood == "sleepy"
    answer = react(Context((Cue("own_speech", 0.1, "p1", detail="agree"),), arousal=0.1))
    assert answer.because["nod"] == ("energy", "half asleep")  # and it can say why


def test_a_dance_grows_with_the_mood_and_keeps_the_pace_of_the_song():
    calm, wild = (way(Context((SONG,), arousal=a, valence=v, ease=0.9), "groove") for a, v in ((0.3, 0.2), (1.0, 1.0)))
    assert wild.intensity >= calm.intensity >= 0.6 and wild.tempo == calm.tempo  # large even when calm, as requested


def test_one_song_is_one_dance_and_the_next_gets_another():
    for detail in ("", "slow", "wild"):  # the tempo may be heard differently for a moment
        assert odds(Context((replace(SONG, detail=detail),), ease=0.9, dance="headbang")) == dict(headbang=1.0)
    again = Context((SONG,), ease=0.9, recent=(("startle", "sound", 1.0), ("inspect", "sound", 0.2)), dance="sway")
    assert odds(again) == dict(sway=1.0) and best(again).onset[1] < 1  # a fright does not make it begin again with another
    fresh, last = Context((SONG,), ease=0.9), Context((SONG,), ease=0.9, recent=(("groove", "p1", 30.0),))
    assert odds(last)["groove"] < 0.7 * odds(fresh)["groove"]
    drop = Context((replace(SONG, kind="drop"),), Doing("headbang", 6.0, 4.0, "p1"), ease=0.9, dance="headbang")
    assert [(r.phase, r.skill) for r in react(drop).reactions] == [("revise", "headbang")]


def test_the_song_that_is_back_goes_before_a_bow_a_look_and_the_jolt_it_begins_with():
    """It startled at the first beat after a pause, or bowed to the end, and danced only a second and a half later."""
    back = replace(SONG, kind="music_start", age=0.3)
    jolt = Cue("bang", 0.4, "sound", 5.0, 0.8, 0.8)
    for doing, cues in ((Doing("take_bow", 0.4, 2.5, "p1"), (back,)), (Doing("tilt", 0.3, 1.0, "p1"), (back,)), (Doing("startle", 0.3, 0.9, "sound"), (jolt, back)), (Doing(), (jolt, back))):
        x = Context(cues, doing, company=("p1", 0.0), ease=0.9, dance="groove", then=Then("curious", 0.3))
        assert [(r.phase, r.skill) for r in react(x).reactions] == [("start", "groove")]
        assert jolt not in cues or "groove" not in skills(replace(x, dance=""))  # by a song that it does not know it is startled as before
    scolded = Context((Cue("speech", 0.2, "p1", 0.0, 0.8, 0.9, detail="scold"), back), company=("p1", 0.0), ease=0.9, dance="groove")
    assert "groove" not in skills(scolded)


def test_a_look_that_she_has_promised_turns_the_dance_and_does_not_end_it():
    says = Cue("own_speech", 0.2, "p2", -31.0, 0.7, 0.95, detail="looks", off=39.0)
    dances = Context((SONG, says), Doing("groove", 9.0, 30.0, "p1"), company=("p1", 8.0), ease=0.9, dance="groove")
    (turned,) = react(dances).reactions
    assert (turned.phase, turned.skill, turned.bearing) == ("revise", "groove", -31.0)
    there = replace(dances, cues=(SONG, replace(says, off=6.0)))
    assert [r.phase for r in react(there).reactions] == ["continue"]
    still = Context((says,), company=("p1", 8.0), ease=0.9)
    assert [(r.skill, r.about, r.bearing) for r in react(still).reactions] == [("look", "p2", -31.0)]
    assert best(replace(still, cues=(replace(says, off=6.0),))).phase == "wait"


def test_in_a_huff_she_turns_to_somebody_else_who_is_there_or_shows_a_shoulder():
    hurt = Context((Cue("own_speech", 0.1, "p1", -50.0, 0.7, 0.95, detail="huff"),), company=("p1", -50.0), ease=0.8, hurt=8.0, hurt_by=("p1", -50.0), speaking=True)
    assert best(hurt).skill == "sulk" and best(hurt).bearing == -25.0
    assert best(replace(hurt, other=-3.0)).bearing == -3.0 and best(replace(hurt, other=-40.0)).bearing == -25.0
    scolded = Context((), Doing("flinch", 1.2, 0.0, "p1"), company=("p1", 10.0), ease=0.8, hurt=20.0, hurt_by=("p1", 10.0), other=-30.0, then=Then("sulk", 1.2))
    assert (best(scolded).skill, best(scolded).bearing) == ("sulk", -30.0)


def test_vague_music_is_noticed_and_then_it_keeps_still():
    begins = Context((replace(SONG, kind="music_start", age=0.5, sure=0.3),), ease=0.9)
    assert skills(begins) == {"ear_perk", "look", "freeze"}
    vague = Context((replace(SONG, sure=0.3),), ease=0.9)
    assert [r.phase for r in react(vague).reactions] == ["wait"]
    shown = replace(vague, cues=(*vague.cues, Cue("show_object", 0.2, "p1", 10.0)))
    assert "inspect" in skills(shown)  # and whoever is there comes before it
    dances = replace(vague, doing=Doing("groove", 5.0, 3.0, "p1"), dance="groove")
    assert best(dances).skill == "groove"  # lost for a moment
    talks = replace(dances, cues=(*vague.cues, Cue("speech", 0.5, "p1", 0.0, 0.7, 0.9, detail="ask")), spoken_to=("p1", 0.0))
    assert skills(talks) == {"groove"}  # and a question is for its voice then as well


def test_every_answer_stays_within_bounds():
    for kind, detail in CUES:
        for mood in ((-1.0, 0.0, 0.0), (1.0, 1.0, 1.0)):
            for more in (dict(show=Show("joke", 2.0, True)), dict(show=Show("joke", 4.0, False)), dict(company_mood=(1.0, 1.0)), dict(company_mood=(-1.0, 0.0))):
                x = Context((Cue(kind, 0.1, "p1", 20.0, detail=detail),), valence=mood[0], arousal=mood[1], exploration=mood[2], ease=0.1, **more)
                assert react(x).reactions  # Reaction refuses anything out of range


def test_the_energy_of_the_person_carries_over():
    laugh = Context((Cue("laugh", 0.1, "p1"),), arousal=0.4)
    assert way(replace(laugh, company_mood=(0.8, 0.9)), "giggle").intensity > way(replace(laugh, company_mood=(0.2, 0.2)), "giggle").intensity + 0.2


def test_when_to_move_with_somebody():
    near = Context((), company=("p1", 0.0), ease=0.8)
    assert react(near).mirror > react(replace(near, ease=0.2)).mirror > 0
    assert react(replace(near, sorrow=10.0)).mirror > react(near).mirror  # it feels with them first
    for never in (dict(held=True), dict(company=None), dict(hurt=9.0), dict(doing=Doing("daydream", 1.0, 3.0)), dict(recent=(("startle", "sound", 0.4),))):
        assert react(replace(near, **never)).mirror == 0
    assert 0 < react(replace(near, doing=Doing("groove", 3.0, 3.0))).mirror < react(near).mirror


def test_company_goes_on_underneath_but_smaller_while_it_speaks_and_ends_what_it_says():
    near = Context((), company=("p1", 0.0), ease=0.8)
    for sorrow in (0.0, 9.0):
        quiet, speaks, ends = (react(replace(near, sorrow=sorrow, **now)).mirror for now in ({}, dict(speaking=True), dict(hush=True)))
        assert 0 < speaks == ends < 0.2 * quiet


def test_its_own_words_get_one_clear_gesture_and_none_on_top_of_another():
    def says(act, sure=0.95, **more):
        return skills(Context((Cue("own_speech", 0.1, "p1", detail=act, sure=sure),), speaking=True, company=("p1", 0.0), **more))
    assert says("agree") == {"nod", "agree_big"} == says("agree", recent=(("greet", "p1", 5.0),))
    assert says("agree", recent=(("greet", "p1", 0.5),)) == {"still"} and says("agree", doing=Doing("greet", 1.5, 1.0, "p1")) == {"greet"}
    assert "nod" in says("agree", recent=(("listen", "p1", 0.5), ("ear_flick", "", 0.2)))  # that was no gesture
    assert "wiggle" in says("delight", recent=(("greet", "p1", 0.5),))  # joy may follow on anything
    assert "sulk" in says("sulky", hurt=9.0) and says("sulky", sure=0.65) == {"still"} != says("agree", sure=0.65)
    after = Context((Cue("own_speech", 0.1, "p1", detail="agree"),), hush=True)
    assert skills(after) == {"still"}


def test_she_tells_a_joke_with_a_straight_face_and_one_ear():
    """Both ears up and her chin out would ask for a laugh. She only looks at them, and waits."""
    told = react(Context((Cue("own_speech", 0.1, "p1", 20.0, detail="punchline", sure=0.95),), hush=True, company=("p1", 20.0), ease=0.8))
    (ear,), never = told.reactions, told.forbidden
    assert (ear.skill, ear.about, ear.bearing, ear.mood) == ("ear_perk", "p1", 20.0, "playful") and ear.hold_s >= 1 and {"laugh", "giggle"} <= set(never)
    assert leads_to("ear_perk", Context((), company=("p1", 0.0), show=Show("joke", 0.5))) == "landed"
    assert leads_to("ear_perk", Context((), company=("p1", 0.0))) == ""  # that ear goes up for other reasons, too


def test_a_dry_line_of_hers_is_no_sulk_unless_something_has_hurt_her():
    """The line reader takes her dry lines for sulks, as surely as real ones. Her ears must not hang under a line that she enjoys."""
    def says(**more):
        return react(Context((Cue("own_speech", 0.1, "p1", 0.0, detail="sulky", sure=0.95),), **dict(dict(speaking=True, company=("p1", 0.0), ease=0.8), **more))).reactions
    assert {r.mood for r in says()} == {"playful"} and not {r.skill for r in says()} & {"sulk", "grumble", "droop"}
    assert {r.skill for r in says(hurt=9.0)} == {"sulk", "grumble"}
    assert not {r.mood for r in says(sorrow=9.0)} & {"playful", "sulky"}  # and nobody sad is winked at


def test_its_question_is_an_open_look_held_for_the_answer_and_never_a_suspicion():
    asks = Context((Cue("own_speech", 0.1, "p1", 5.0, detail="question"),), speaking=True, company=("p1", 5.0), exploration=0.9, valence=0.0, ease=0.8)
    assert {(r.skill, r.about) for r in react(asks).reactions} == {("look", "p1"), ("tilt", "p1")}
    assert all(r.hold_s >= 2 and r.mood in ("delighted", "curious", "calm") for r in react(asks).reactions)
    assert skills(replace(asks, recent=(("greet", "p1", 0.5),))) == {"look"}  # not another gesture, but a look all the same


def test_nobody_breaks_off_a_sentence_for_something_small():
    for kind in ("tilt_head", "clap", "odd_sound", "approach"):
        x = Context((Cue(kind, 0.1, "p1", 20.0),), speaking=True)
        assert skills(x) == {"still"} == skills(replace(x, speaking=False, hush=True)) and skills(replace(x, speaking=False)) != {"still"}
    bow = Context((Cue("clap", 0.1, "p1"),), speaking=True, show=Show("joke", 2.0))
    assert "take_bow" in skills(bow) and "startle" in skills(Context((Cue("bang", 0.1, "sound", 20.0),), speaking=True))


def test_it_answers_a_copied_movement_only_once_it_has_finished_its_sentence():
    x = Context((), company=("p1", 5.0), ease=0.8, taken=2.0)
    assert skills(x) == {"tilt", "nod"} and skills(replace(x, speaking=True)) == {"still"} == skills(replace(x, hush=True))


def test_it_does_not_sway_to_its_own_voice():
    maybe = Context((replace(SONG, sure=0.3),), ease=0.9)
    assert skills(replace(maybe, speaking=True)) == {"still"} == skills(maybe)
    assert skills(Context((SONG,), ease=0.9, speaking=True)) == {"antenna_dance"}


def test_in_company_the_body_answers_a_tilt_by_itself():
    tilt = Context((Cue("tilt_head", 0.1, "p1", 10.0),), ease=0.8)
    assert odds(tilt)["copy_head"] > 0.5 and skills(replace(tilt, company=("p1", 10.0))) == {"still", "ear_flick"}
    assert "copy_head" in skills(replace(tilt, company=("p1", 10.0), hurt=9.0))  # there the body keeps to itself


def test_its_mood_shows_while_it_does_nothing():
    at = {name: carriage(Context((), **Feelings(name, s.modes).facts())) for name, s in SETTINGS.items()}
    assert at["smarting"][0] == "sulky" and at["tender"][0] == "sad" and at["late_night"][0] == "sleepy" and at["first_minute"][0] == "shy"
    assert at["showtime"][0] == "playful" and at["on_a_case"][0] == "suspicious" and at["new_place"][0] == "curious" and at["at_home"] == ("calm", 1.0)


def test_greetings_goodbyes_apologies_and_invitations_are_understood():
    said = {act: skills(Context((Cue("speech", 0.1, "p1", 10.0, detail=act),))) for act in ("hello", "goodbye", "sorry", "play")}
    assert "greet" in said["hello"] and "farewell" in said["goodbye"] and "lean_in" in said["sorry"] and "bounce" in said["play"]


def test_it_does_not_begin_what_it_is_tired_of_and_may_finish_it():
    laugh = Context((Cue("laugh", 0.2, "p1", 10.0),), ease=0.9)
    assert "giggle" in skills(laugh) and "giggle" not in skills(replace(laugh, tired=frozenset({"giggle"})))
    assert [r.phase for r in react(replace(laugh, tired=frozenset(skills(laugh)))).reactions] == ["wait"]
    assert best(replace(laugh, doing=Doing("giggle", 0.3, 2.0, "p1"), tired=frozenset({"giggle"}))).phase == "continue"


def test_a_guess_that_it_is_singing_does_not_make_it_sway():
    mine = Context((Cue("own_speech", 0.1, "p1", detail="sing", sure=0.7),), speaking=True)
    assert "sway" not in skills(mine) and "sway" in skills(replace(mine, cues=(replace(mine.cues[0], sure=0.95),)))


def test_nothing_jolly_is_shown_to_somebody_sad():
    for kind, detail in CUES:
        assert not skills(Context((Cue(kind, 0.1, "p1", detail=detail),), sorrow=10.0, valence=0.9, arousal=0.9)) & CHEER


@pytest.mark.parametrize("table", (SAID, MINE))
def test_tables_use_known_skills_and_notes_state_evidence(table):
    assert all(o[0] in SKILLS for options in table.values() for o in options)
    a = react(Context((Cue("odd_sound", 0.2, "sound", 35.0),)))
    assert {r.note for r in a.reactions} == {"odd noise, left"}
    assert all(r.note for detail in MINE for r in react(Context((Cue("own_speech", 0.1, "p1", detail=detail, sure=0.95),))).reactions if r.phase == "start")


# --- the second round: what the blind comparison and the films asked for ----------------------


@pytest.mark.parametrize("act, answers", [("bad_news", {"droop", "bow"}), ("scold", {"flinch", "freeze"})])
def test_it_does_not_finish_looking_elsewhere_while_it_is_told_a_sad_or_a_sharp_thing(act, answers):
    told = Context((Cue("speech", 0.1, "p1", 20.0, 0.7, 0.85, detail=act),), Doing("look", 0.1, 1.5, "p2"), ease=0.8)
    assert skills(told) == answers  # a second later it would be too late to sink with them
    assert best(replace(told, cues=(replace(told.cues[0], detail="chat"),))).phase == "continue"


def test_the_ears_dance_alone_while_it_speaks_and_the_rest_joins_in_right_after():
    speaking = Context((SONG,), Doing("groove", 6.0, 4.0, "p1"), ease=0.9, dance="groove", speaking=True)
    assert "antenna_dance" in skills(speaking) <= {"antenna_dance", "groove"}  # under its voice the body keeps the head of a groove still
    after = replace(speaking, doing=Doing("antenna_dance", 2.0, 4.0, "p1"), speaking=False)
    assert [(r.phase, r.skill) for r in react(after).reactions] == [("start", "groove")]
    assert skills(replace(after, dance="")) == {"groove", "headbang"}


def test_a_dance_goes_on_while_somebody_talks_and_never_through_bad_news():
    voice = Cue("speech", 0.2, "p2", 20.0, 0.7, 0.3, ongoing=True, off=14.0)
    talk = Context((voice, SONG), Doing("groove", 3.0, 4.0, "p1"), ease=0.9, company=("p1", 5.0), spoken_to=("p2", 20.0), dance="groove")
    assert [(r.phase, r.skill, r.bearing) for r in react(talk).reactions] == [("revise", "groove", 20.0)]  # with its eyes on them
    for act in ("chat", "praise", "hello", "ask"):
        assert skills(replace(talk, cues=(replace(voice, sure=0.85, detail=act, ongoing=False), SONG))) == {"groove"}
    assert skills(replace(talk, doing=Doing(), dance="")) <= {"groove", "headbang"}  # nor does it wait for them to finish before it begins
    assert skills(replace(talk, doing=Doing(), dance="", cues=(voice, replace(SONG, sure=0.3)))) == {"listen", "still"}  # but without a beat they come first
    grieving = Context((SONG,), ease=0.9, company=("p1", 20.0), sorrow=12.0)
    assert best(grieving).phase == "wait" and best(replace(grieving, tender=("p1", 20.0))).phase == "wait"


@pytest.mark.parametrize("act", ["good_news", "praise", "hello", "excited"])
def test_words_that_want_an_answer_get_it_before_a_dance_begins(act):
    said = Cue("speech", 0.1, "p2", 20.0, 0.7, 0.85, detail=act)
    assert not skills(Context((said, SONG), ease=0.9)) & {"groove", "sway", "headbang"}
    assert all({r.skill for r in dancing(replace(said, detail=other))} == {"groove"} for other in ("phone", "assent"))  # nobody waits for one to "okay, yeah"


def test_a_hello_from_a_stranger_is_answered_as_one():
    stranger = Context((Cue("speech", 0.1, "p1", 10.0, 0.7, 0.85, detail="hello"),), ease=0.15)
    assert odds(stranger) == dict(greet=1.0) and best(stranger).mood == "shy"


def test_good_news_goes_through_the_whole_body():
    news = Cue("speech", 0.1, "p1", 10.0, 0.7, 0.85, detail="good_news")
    assert best(Context((news,))).skill == "wiggle"
    later = Context((replace(news, age=2.0),), Doing("perk_up", 1.8, 0.6, "p1"), then=Then("overjoyed", 1.8))
    assert leads_to("perk_up", later) == "overjoyed" and skills(later) == {"wiggle", "agree_big", "applaud"}
    assert "wiggle" not in skills(replace(later, doing=Doing("wiggle", 1.8, 0.6, "p1")))  # not the same again
    assert leads_to("perk_up", replace(later, cues=(replace(news, detail="call"),))) == "" == leads_to("perk_up", replace(later, sorrow=9.0))


def test_a_guess_gets_a_small_answer_that_grows_once_it_is_certain():
    news = Cue("speech", 0.1, "p1", 10.0, 0.7, 0.9, detail="good_news")
    certain, guess = (way(Context((replace(news, sure=sure),)), "wiggle") for sure in (0.9, 0.6))
    assert certain.intensity - guess.intensity == pytest.approx(0.25)
    small = Context((replace(news, age=0.4),), Doing("wiggle", 0.3, 2.0, "p1", guess.intensity))
    assert [(r.phase, r.skill, r.intensity) for r in react(small).reactions] == [("revise", "wiggle", certain.intensity)]
    assert best(replace(small, cues=(replace(news, age=0.4, sure=0.6),))).phase == "continue"  # still a guess
    assert best(replace(small, doing=replace(small.doing, size=certain.intensity))).phase == "continue"  # large enough


def test_it_listens_with_small_signs_and_leaves_that_to_its_body_in_company():
    talking = Context((Cue("speech", 2.0, "p1", 5.0, 0.7, 0.3, ongoing=True, off=3.0),), company=("p1", 5.0), spoken_to=("p1", 5.0), ease=0.8)
    breath = replace(talking, cues=(replace(talking.cues[0], detail="pause"),))
    assert skills(talking) == {"still", "listen"} and skills(breath) == {"still", "nod", "ear_perk"} and way(breath, "nod").intensity < 0.4
    assert odds(replace(breath, together=True))["still"] > 0.8 and "nod" not in skills(replace(breath, together=True))
    drowsy = replace(talking, arousal=0.1, cues=(replace(talking.cues[0], off=30.0),))
    assert {r.mood for r in react(drowsy).reactions} == {"calm"}  # a voice gets an ear however sleepy it is


def test_what_passes_for_laughter_gets_no_big_answer():
    laugh = Cue("laugh", 0.1, "sound", 10.0, 0.7, 0.45)
    near = Context((laugh,), ease=0.9, company=("p1", 8.0))
    assert skills(near) == {"still", "glance"}
    assert best(replace(near, cues=(replace(laugh, sure=0.6),))).skill == "check_in" and best(replace(near, cues=(replace(laugh, sure=0.8),))).skill == "giggle"
    assert best(replace(near, cues=(replace(laugh, sure=0.8),))).about == "p1"  # it laughs with them and not with the noise
    assert skills(replace(near, cues=(replace(laugh, sure=0.7),), sorrow=9.0)) == {"still", "listen"}  # somebody sad hardly laughed
    looking = replace(near, cues=(replace(laugh, sure=0.8),), doing=Doing("look", 0.3, 1.3, "sound"))
    assert "giggle" in skills(looking) and "continue" not in {r.phase for r in react(looking).reactions}  # so that is what the noise was


def test_whoever_is_there_matters_more_than_its_own_thoughts():
    dream = Idea(1, Option("daydream", 1.0, "calm", 0.7, 0.1, 6.0, (0.0, 3.0), at=("dream~1", 30.0)))
    quiet = Context((), quiet_for=20.0, arousal=0.05, company=("p1", 5.0), rested=20.0, idea=dream)
    assert best(quiet).skill == "daydream" and not skills(replace(quiet, left_alone=6.0)) & (AWAY | {"scan", "sneeze"})
    assert "daydream" not in skills(Context((Cue("look_away", 0.1, "p1"),), left_alone=6.0))


def test_what_it_does_all_the_time_it_does_less():
    tease = Context((Cue("speech", 0.1, "p1", detail="tease"),), ease=0.7)
    often = replace(tease, recent=tuple(("grumble", "p2", 20.0 * k) for k in range(1, 5)))
    assert odds(often)["grumble"] < 0.6 * odds(tease)["grumble"]


def test_in_the_middle_of_a_sulk_it_steals_a_glance():
    sulking = Context((), Doing("sulk", 9.0, 15.0, "self"), hurt=16.0, hurt_by=("p1", 10.0), company=("p2", -20.0), then=Then("forgive", 9.0))
    assert [(r.skill, r.about) for r in react(sulking).reactions] == [("glance", "p1")]
    seen = replace(sulking, doing=Doing("glance", 1.4, 0.0, "p1"), hurt=14.0, then=Then("still_hurt", 1.4))
    assert leads_to("glance", replace(seen, then=None)) == "still_hurt" and best(seen).skill == "sulk"
    assert best(replace(seen, hurt=0.0)).skill == "forgive"  # unless they have said something kind meanwhile
    assert leads_to("glance", replace(seen, then=None, hurt=0.0)) == ""  # later on a glance is only a glance


def test_eyes_that_meet_hers_get_what_her_mood_and_the_moment_allow():
    eyes = Cue("eye_contact", 0.1, "p1", 5.0, 0.7, 0.85, off=3.0)
    free = Context((eyes,), company=("p1", 5.0), ease=0.8, met=0.3)

    def given(x):
        return {(r.phase, r.skill, r.mood) for r in react(x).reactions}

    assert given(free) == {("start", "look", "delighted")} and carriage(free) == ("delighted", 0.7)
    assert not {mood for _, _, mood in given(replace(free, sorrow=9.0))} & {"delighted", "playful"} and carriage(replace(free, sorrow=9.0))[0] == "sad"
    assert {mood for phase, _, mood in given(replace(free, ease=0.1)) if phase == "start"} == {"shy"}
    talks = Doing("nod", 1.5, 1.0, "p1")
    for busy in (replace(free, spoken_to=("p1", 5.0)), replace(free, doing=talks, speaking=True), replace(free, doing=talks, hush=True)):  # that has her attention already
        assert not {skill for phase, skill, _ in given(busy) if phase == "start"}, busy
    assert ("start", "caught", "shy") in given(replace(free, doing=Doing("daydream", 5.0, 9.0, "dream~1")))

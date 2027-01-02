"""What happens must move how Loopy feels, and time and kindness must bring it back."""

from types import SimpleNamespace

import pytest
from body_gym.v70.persona import SETTINGS

from loopy.judgment.feel import GRIEF_S, HURT_S, Feelings
from loopy.judgment.rules import Cue

STEP = 0.08


def live(feel, until, *events, here=("p1",), acts=(), said="", modes=None):
    """Run on to ``until``. ``events`` are (when, cue) and stay in view for two seconds, growing older as they do."""
    n = round(feel.t / STEP) + 1
    while n * STEP <= until + 1e-9:
        t = n * STEP
        around = here(t) if callable(here) else here
        cues = [Cue(**{**c.__dict__, "age": t - at}) for at, c in events if at <= t < at + 2]
        feel.update(t, modes or feel.home, cues, around, acts=acts, said=said)
        n += 1
    return feel


def fresh(setting="at_home"):
    return Feelings(setting, SETTINGS[setting].modes)


def said(act, who="p1", **more):
    return Cue("speech", 0.0, who, 10.0, detail=act, **more)


def test_the_mood_moves_with_events_and_drifts_back_to_the_setting():
    feel = live(fresh(), 1.0, (0.5, said("good_news")))
    assert feel.mood[0] > 0.6 and feel.mood[1] > 0.6
    live(feel, 90.0)
    assert feel.mood == pytest.approx(SETTINGS["at_home"].modes, abs=0.03)


def test_an_event_counts_once_however_long_it_stays_in_view():
    glad = live(fresh(), 0.6, (0.5, Cue("wave", 0.0, "p1"))).mood[0]
    assert live(fresh(), 2.4, (0.5, Cue("wave", 0.0, "p1"))).mood[0] <= glad


def test_what_is_not_certain_moves_nothing():
    assert live(fresh(), 1.0, (0.5, Cue("wave", 0.0, "p1", sure=0.4))).mood == list(SETTINGS["at_home"].modes)


def test_a_guess_moves_it_less_than_what_is_certain():
    guess, certain = (live(fresh(), 0.6, (0.5, said("good_news", sure=sure))).mood[0] for sure in (0.55, 0.85))
    assert SETTINGS["at_home"].modes[0] + 0.1 < guess < certain - 0.08


def test_another_persons_grief_pulls_it_down_at_once():
    feel = live(fresh("showtime"), 0.6, (0.5, said("bad_news")))
    assert feel.mood[0] < -0.4 and feel.mood[1] < 0.35 and feel.facts()["sorrow"] > GRIEF_S - 1
    sobbing = live(fresh("showtime"), 6.0, (0.5, said("bad_news")), (5.0, Cue("laugh", 0.0, "p1", sure=0.7)))
    assert sobbing.facts()["sorrow"] > 5  # sobs pass for laughter
    assert live(feel, 6.0, (5.0, Cue("laugh", 0.0, "p1"))).facts()["sorrow"] == 0  # and their laugh lifts it


def test_a_scolding_hurts_and_heals_by_itself_within_half_a_minute():
    feel = live(fresh(), 1.0, (0.5, said("scold")))
    before = feel.ease
    assert feel.mood[0] < -0.5 and feel.facts()["hurt"] > HURT_S - 1 and before < 0.8
    assert live(feel, 20.0).facts()["hurt"] > 0
    assert live(feel, 30.0).facts()["hurt"] == 0


@pytest.mark.parametrize("kindness", [said("praise"), said("ask"), Cue("wave", 0.0, "p1")])
def test_a_kind_word_mends_it_sooner_but_not_at_once(kindness):
    soon = live(fresh(), 2.0, (0.5, said("scold")), (1.5, kindness))
    assert 1 < soon.facts()["hurt"] < 5
    assert live(fresh(), 9.0, (0.5, said("scold")), (8.0, kindness)).facts()["hurt"] == 0


def test_a_scene_can_open_with_something_still_hurting():
    assert 0 < fresh("smarting").facts()["hurt"] <= 10 and fresh("tender").facts()["sorrow"] and not fresh().facts()["hurt"]


def test_music_lifts_and_repetition_bores():
    song = Cue("music", 0.0, "sound", ongoing=True)
    low, dancing = fresh("good_company"), fresh("good_company")
    for n in range(1, 200):
        low.update(n * STEP, low.home, [], ["p1"])
        dancing.update(n * STEP, dancing.home, [song], ["p1"])
    assert dancing.mood[0] > low.mood[0] + 0.1 and dancing.mood[1] > low.mood[1] + 0.1
    once = live(fresh(), 3.0, (2.5, Cue("odd_sound", 0.0, "sound")))
    again = live(fresh(), 3.0, (2.5, Cue("odd_sound", 0.0, "sound", repeats=3)))
    assert again.mood[2] < SETTINGS["at_home"].modes[2] < once.mood[2]


def test_ease_warms_over_about_a_minute_of_kindness():
    waves = [(5.0 * k, Cue(kind, 0.0, "p1")) for k, kind in enumerate(["wave", "laugh", "tilt_head", "clap"] * 3, 1)]
    feel = live(fresh("first_minute"), 15.0, *waves)
    assert feel.ease < 0.45
    assert live(feel, 60.0, *waves).ease > 0.7
    assert live(fresh("first_minute"), 60.0).ease < 0.4  # merely being there is not enough


def test_somebody_new_brings_back_the_reserve_until_they_have_gone():
    came = (5.0, Cue("arrive", 0.0, "p2", sure=0.75))
    feel = live(fresh(), 7.0, came, here=lambda t: ("p1", "p2") if t > 4.5 else ("p1",))
    assert feel.ease < 0.5
    assert live(feel, 9.0).ease > 0.8  # with an old friend alone it is itself again
    assert live(fresh(), 6.0, (5.0, Cue("voice_offscreen", 0.0, "speaker", 80.0, sure=0.8))).ease < 0.5
    assert live(fresh(), 6.0, here=lambda t: ("p1", "p2") if t > 4.5 else ("p1",)).ease > 0.8  # who only comes into view was there all along


def test_a_child_gets_the_full_show_only_when_something_says_so():
    assert live(fresh("first_minute"), 1.0, said="this is my friend").ease < 0.2
    assert live(fresh("first_minute"), 1.0, said="say hello, she's six").ease > 0.9


def test_its_joke_lands_or_falls_flat():
    joke = (0.5, Cue("own_speech", 0.0, "self", detail="punchline"))
    assert live(fresh(), 1.0, joke).facts()["show"].landed is None
    liked = live(fresh(), 2.5, joke, (2.0, Cue("laugh", 0.0, "p1")))
    flat = live(fresh(), 4.5, joke)
    assert liked.facts()["show"].landed is True and flat.facts()["show"].landed is False and liked.mood[0] > flat.mood[0]


def test_a_dance_is_a_show_too():
    danced = SimpleNamespace(t=1.0, skill="groove", about="", end=6.0, over=True, asked=False)
    assert live(fresh(), 6.2, acts=[danced]).facts()["show"].what == "dance"


def test_the_same_line_twice_is_a_repeat_and_two_people_are_not():
    feel = live(fresh(), 1.0)
    assert [feel.again("command", who, at) for who, at in (("p1", 1.0), ("p1", 1.02), ("p1", 5.0), ("p2", 6.0), ("p1", 40.0))] == [0, 0, 1, 0, 0]


def test_system_2_can_say_how_it_feels():
    feel = live(fresh(), 1.0, modes=(-0.5, 0.2, 0.2))
    assert feel.mood[0] < 0


def test_the_mood_of_the_person_is_catching():
    feel = fresh("good_company")
    for n in range(1, 126):
        feel.update(n * STEP, feel.home, [], ["p1"], company_mood=(0.9, 0.9))
    assert feel.mood[0] > 0.5 and feel.mood[1] > 0.5

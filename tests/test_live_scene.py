"""The moment as Play's senses give it: the same words for the same things as in the gym, and nothing left from before a sleep."""

import math
from dataclasses import replace

import numpy as np
import pytest

from loopy.contracts.performance import Seen
from loopy.judgment.facts import named
from loopy.judgment.live import LiveScene, written
from loopy.judgment.with_whom import Company
from loopy.motion.motion_stream import Beat
from loopy.perception.watching import Event, Known, Person
from loopy.sound.room import Hark

MODES, AHEAD, LATE = (.4, .4, .5), (0., -9.), .43


def person(at, name="p1", *, born=100., bearing=5., roll=0., pitch=0., yaw=0., palms=(None, None), head=(.4, .3, .55, .6), whole=True, facing=True, contact=None):
    turned = {} if roll is None else dict(roll=roll, pitch=pitch, yaw=yaw, usual=(1., -2., 0.), known=dict(angles=Known(.9, at)))
    return Person(name, at, born, .9, bearing, 8., 1.1, .1, head, whole, facing, palms=palms, known=turned.pop("known", {}), contact=contact, **turned)


def watch(scene, begin, seconds, make):
    """Pictures at 15 a second. Returns the moment at which the last one has just been read."""
    for at in np.arange(begin, begin + seconds, 1 / 15):
        scene.see(at, [make(at)])
    return at + LATE


@pytest.fixture
def scene():
    scene = LiveScene()
    scene.wake(100.)
    return scene


def test_a_person_has_a_place_an_age_and_looks_in_scene_time(scene):
    now = watch(scene, 100.5, 2., lambda at: person(at, roll=15.))
    seen = scene.at(now, AHEAD, MODES).sights[0]
    assert (seen.id, seen.kind, seen.where, seen.size) == ("p1", "person", "middle", "medium")
    assert seen.ago == pytest.approx(LATE, abs=.01) and seen.known == pytest.approx(now - 100, abs=.01)
    assert "head tilted to the right of the picture" in seen.signs
    look = seen.looks[-1]
    assert look.at == pytest.approx(now - LATE - 100) and look.roll == 16 and look.pitch == -2  # in the room, not from the usual
    assert scene.at(now, (40., 0.), MODES).sights[0].where == "right"
    assert scene.at(now + 5, AHEAD, MODES).sights[0].moves == {} and not scene.at(now + 13, AHEAD, MODES).sights


def test_missing_angles_and_a_cut_head_are_left_out_and_never_zero(scene):
    now = watch(scene, 100.5, 2., lambda at: person(at, roll=None, head=(.4, -.1, .55, .3), whole=False))
    seen = scene.at(now, AHEAD, MODES).sights[0]
    assert seen.cut and seen.looks == [] and not {"roll", "energy", "growth", "sway"} & set(seen.moves)


def company(scene, begin, seconds, make):
    """[(when a picture was taken, who Loopy is with once it has been read)]"""
    with_whom, out = Company(), []
    for at in np.arange(begin, begin + seconds, 1 / 15):
        scene.see(at, [make(at)])
        out.append((at, with_whom.partner(scene.at(at + LATE, AHEAD, MODES), {})))
    return out[2:]


@pytest.mark.parametrize("pictures", [1, 5, 15])
def test_a_face_hidden_for_a_moment_is_still_company(scene, pictures):
    def mug(at):  # as ``watching`` says it: no angles, and so not facing
        return person(at, roll=None, facing=False) if 0 <= at - 102.5 < pictures / 15 - .01 else person(at)
    assert {who for _, who in company(scene, 101., 4., mug)} == {"p1"}


def test_somebody_missed_for_a_moment_is_still_company_and_one_who_has_gone_is_not(scene):
    with_whom, now = Company(), watch(scene, 101., 2., person)
    assert [with_whom.partner(scene.at(now + missed, AHEAD, MODES), {}) for missed in (0., .5, 1.)] == ["p1", "p1", ""]


def test_somebody_who_nods_is_still_company_and_one_who_looks_down_is_not(scene):
    def nodding(at):  # a dip of 16 degrees every second, as ``watching`` sees it
        dip = 8 * (1 - math.cos(2 * math.pi * (at - 102.)))
        return person(at, pitch=dip, facing=dip < 6)
    assert {who for _, who in company(scene, 102., 5., nodding)} == {"p1"}
    scene.wake(110.)
    down = company(scene, 111., 4., lambda at: person(at, pitch=0. if at < 112.5 else 16., facing=at < 112.5))
    assert .6 < next(at for at, who in down if not who) - 112.5 < 1.


@pytest.mark.parametrize("speed", [60, 120, 240])
def test_somebody_who_turns_away_is_let_go_as_soon_as_ever(scene, speed):
    def turning(at):
        yaw = min(180., max(0., speed * (at - 102.5)))
        if yaw > 100:  # the back of a head has no face
            return person(at, roll=None, facing=False)
        return replace(person(at, yaw=yaw, facing=yaw < 40), known=dict(angles=Known(min(.9, max(.1, (50 - yaw) / 15)), at)))
    gone = next(at for at, who in company(scene, 101., 5., turning) if not who)
    assert gone - 102.5 - 40 / speed < .3  # three of the last five pictures


def test_nods_come_from_what_the_eyes_counted_and_laughing_is_no_nodding(scene):
    now = watch(scene, 100.5, 2., person)
    scene.gesture(Event(now - 1.2, now - .7, now - .1, "p1", "nod", 2, 12., .9))
    assert "nodding" in scene.at(now, AHEAD, MODES).sights[0].signs
    scene.name(now - .5, "laughter", .9)
    assert "nodding" not in scene.at(now, AHEAD, MODES).sights[0].signs
    scene.gesture(Event(now - 1.2, now - .7, now - .1, "p1", "shake", 1, 20., .9))
    assert "shaking their head" in scene.at(now, AHEAD, MODES).sights[0].signs


def test_a_wave_is_a_hand_moving_from_side_to_side_and_a_resting_hand_that_comes_and_goes_is_not_reaching(scene):
    now = watch(scene, 100.5, 2., lambda at: person(at, palms=((1.3, -.2), None)))
    assert "a raised hand" in scene.at(now, AHEAD, MODES).sights[0].signs
    scene.gesture(Event(now - 1.3, now - .5, now - .1, "p1", "wave", 2, 1., .9))
    assert "a raised hand moving side to side, 4 turns" in scene.at(now, AHEAD, MODES).sights[0].signs
    scene.wake(100.)
    # The right hand rests low at one side and the left at the other. Each is seen in half of the pictures.
    now = watch(scene, 100.5, 2., lambda at: person(at, palms=((-1.1, 1.7), None) if round(at * 15) % 2 else (None, (1.2, 1.7))))
    assert "a hand moving in front" not in scene.at(now, AHEAD, MODES).sights[0].signs


def talk(scene, begin, seconds, heading=None, level=-20.):
    for at in np.arange(begin, begin + seconds, .02):
        scene.room([Hark(at, level, .9, 0.)], True)
        if heading is not None and round(at * 50) % 5 == 0:
            scene.toward(at, heading)
    return at


def test_a_voice_is_heard_before_its_words_and_belongs_to_whoever_is_there(scene):
    seen = watch(scene, 100.5, 3., lambda at: person(at, bearing=20.))
    now = talk(scene, seen - .5, .5, 22.)
    (voice,) = scene.at(now, AHEAD, MODES).voices
    assert voice.words == "" and voice.quiet == 0 and voice.near == "p1" and voice.bearing == pytest.approx(22, abs=5) and voice.again is None
    talk(scene, now, 1.2, 24.)
    scene.words(now + .6, "u1", "Loopy, guess")
    scene.words(now + 1.2, "u1", "Loopy, guess what!")
    (voice,) = scene.at(now + 1.25, AHEAD, MODES).voices
    assert voice.words == "Loopy, guess what!" and voice.quiet == 0 and voice.again == pytest.approx(24, abs=5) and named(voice.words) == 1
    assert voice.ago == pytest.approx(1.25 + .5 + .2, abs=.05)
    assert scene.at(now + 4, AHEAD, MODES).voices[0].quiet == pytest.approx(2.8, abs=.05)
    assert not scene.at(now + 30, AHEAD, MODES).voices


def test_words_after_a_long_pause_are_a_line_of_their_own_even_in_one_transcript(scene):
    end = talk(scene, 101., 1.)
    scene.words(end + .3, "u1", "I had a terrible day.")
    end = talk(scene, end + 3., 1.)
    scene.words(end + .3, "u1", "I had a terrible day. My dog is ill.")
    first, second = scene.at(end + .4, AHEAD, MODES).voices
    assert first.words == "I had a terrible day." and second.words == "My dog is ill." and first.quiet > 2 and second.quiet == 0
    scene.words(end + .5, "u2", "Hello?")  # from a transcript without any sound before it
    assert [v.words for v in scene.at(end + .5, AHEAD, MODES).voices][-1] == "Hello?"


def test_a_line_stays_with_whoever_said_it_though_somebody_else_stands_there_now(scene):
    now = 104.
    for at in np.arange(100.5, 106., 1 / 15):
        turn = np.clip(at - 102.5, 0, 1) * 40
        scene.see(at, [person(at, bearing=20. - turn), person(at, "p2", bearing=-20. + turn)])
        if at < 102:
            talk(scene, at, .06, 21.)
            who = [v.near for v in scene.at(at + .06, AHEAD, MODES).voices]
    assert who == ["p1"] and [v.near for v in scene.at(now, AHEAD, MODES).voices] == ["p1"]


def test_two_directions_are_two_voices(scene):
    end = talk(scene, 101., 1., 30.)
    end = talk(scene, end + 2, 1., -25.)
    end = talk(scene, end + 2, 1., 27.)
    assert [v.id for v in scene.at(end, AHEAD, MODES).voices] == ["voice 1", "voice 2", "voice 1"]


def test_a_sound_is_as_loud_as_it_stands_out_and_gets_its_name_later(scene):
    for at in np.arange(101., 104., .02):
        scene.room([Hark(at, -10. if 103. <= at < 103.1 else -52., 0., 0.)], False)
    scene.toward(103.1, -40.)
    scene.toward(103.2, -44.)
    scene.hear(Seen("bang", 103.))
    (bang,) = scene.at(103.5, AHEAD, MODES).sounds
    assert (bang.what, bang.loud, bang.bearing, bang.like_before, bang.ago) == ("a sudden loud noise", "very loud", pytest.approx(-44, abs=6), 0, .5)
    scene.name(103.1, "door", .4)
    assert scene.at(103.6, AHEAD, MODES).sounds[0].what == "a sudden loud noise"  # a guess does not make it harmless
    scene.name(103.1, "alarm", .8)
    assert scene.at(103.6, AHEAD, MODES).sounds[0].what == "alarm"
    scene.hear(Seen("bang", 106.))
    scene.hear(Seen("bang", 109.))
    assert [h.like_before for h in scene.at(109.2, AHEAD, MODES).sounds if h.what.startswith("a sudden")] == [0, 1]
    assert scene.at(109.2, AHEAD, MODES).sounds[-1].loud == "loud"  # without a level to go by


def test_she_gets_used_to_the_bangs_of_a_machine_but_not_to_a_louder_one(scene):
    """It may bang every few minutes, and she need not jump each time."""
    def bang(at, level):
        for t in np.arange(at - 1., at + .6, .02):
            scene.room([Hark(t, level if at <= t < at + .1 else -45., 0., 0.)], False)
        scene.hear(Seen("bang", at))
        return scene.at(at + .5, AHEAD, MODES).sounds[-1].like_before

    assert [bang(at, -18.) for at in (200., 260., 420., 600.)] == [0, 0, 0, 3]
    assert bang(700., -30.) == 4 and bang(800., -8.) == 0
    assert bang(820., -20.) == 5
    scene.name(820., "alarm", .9)  # which was none, then
    assert scene.at(820.6, AHEAD, MODES).sounds[-1].what == "alarm" and bang(900., -20.) == 5
    assert bang(2000., -20.) == 0  # and an hour later it is news again


def test_a_row_of_bangs_counts_once(scene):
    """A machine bangs every few minutes. Bangs close together are one event, so the next single ones are still news."""
    def bang(at, level):
        for t in np.arange(at - 1., at + .6, .02):
            scene.room([Hark(t, level if at <= t < at + .1 else -45., 0., 0.)], False)
        scene.hear(Seen("bang", at))
        return scene.at(at + .5, AHEAD, MODES).sounds[-1].like_before

    assert [bang(at, -5.) for at in (150., 153., 156., 159.)] == [0, 1, 2, 3]
    assert [bang(at, -6.) for at in (300., 330., 390.)] == [0, 0, 3]  # and the third one is not


def sounds(scene, begin, until, level, speech=0., voice=math.inf, mine=-math.inf):
    """Something stands out from the quiet at ``begin``. When that was first told, or None. ``voice`` is when the ears are sure that somebody speaks."""
    first = None
    for at in np.arange(begin - 1., until, .02):
        on = at >= begin
        scene.room([Hark(at, level if on else -55., speech * on, 0., mine)], at >= voice)
        if on and at - .02 < begin:
            scene.begin(begin)
        if first is None and scene.at(at + LATE, AHEAD, MODES).sounds:
            first = round(at - begin, 2)
    return first


def test_the_first_syllable_of_a_line_is_no_odd_noise_and_a_real_one_is_told_almost_as_soon(scene):
    """A voice is known for one .2 to .5 s after it began, and until then sounded like something odd."""
    assert sounds(scene, 103., 105., -15., speech=.9, voice=103.45) is None
    scene.name(103., "odd", .9)
    assert not scene.at(105., AHEAD, MODES).sounds
    scene.wake(110.)
    assert sounds(scene, 113., 115., -15.) == pytest.approx(.22, abs=.03)
    scene.wake(120.)
    assert sounds(scene, 123., 125., -15., speech=.9) == pytest.approx(.52, abs=.03)  # a rustle can pass for speech and never gets a voice


def test_her_own_motors_are_no_odd_noise_and_hide_no_laugh(scene):
    assert sounds(scene, 103., 105., -25., mine=-20.) is None
    scene.name(103., "odd", .9)
    assert not scene.at(105., AHEAD, MODES).sounds
    scene.name(103., "laugh", .9)
    assert [h.what for h in scene.at(105., AHEAD, MODES).sounds] == ["laughter"]
    scene.wake(110.)
    assert sounds(scene, 113., 115., -25., mine=-20.) is None
    scene.name(113., "odd", .9)
    assert sounds(scene, 118., 120., -15., mine=-20.) is not None
    scene.name(118., "odd", .9)
    (real,) = scene.at(120., AHEAD, MODES).sounds
    assert real.what == "an odd noise" and real.like_before == 0  # and what she made herself takes nothing away from it
    scene.wake(125.)
    assert sounds(scene, 127., 128., -15., mine=-10.) is None
    scene.hear(Seen("bang", 127.))  # the ears have weighed that already
    assert [h.what for h in scene.at(128.2, AHEAD, MODES).sounds] == ["a sudden loud noise"]
    scene.wake(130.)
    for at in (132., 133.):  # with a second of sound missing nobody can say whose it was
        scene.room([Hark(at, -55., 0., 0., -20.)], False)
    scene.name(132.5, "odd", .9)
    assert [h.what for h in scene.at(133.2, AHEAD, MODES).sounds] == ["an odd noise"]


def told(scene, now):
    seen = scene.at(now, AHEAD, MODES)
    return [h.what for h in seen.sounds], [m.kind for m in seen.music]


def test_a_likely_name_counts_an_unlikely_one_says_nothing_and_a_voice_is_no_noise(scene):
    scene.hear(Seen("bang", 103.))
    scene.name(103., "background", .55)
    assert told(scene, 104.)[0] == ["a sudden loud noise"]
    scene.name(103., "speech", .9)  # somebody's first word was taken for a bang
    assert told(scene, 104.)[0] == []
    scene.name(105., "background", .9)  # nobody thought it sudden, and it is worth nothing
    scene.name(105., "animal", .7, "odd")
    (dog,) = scene.at(106., AHEAD, MODES).sounds
    assert (dog.what, dog.sure, dog.maybe) == ("an animal", .7, "an odd noise")


@pytest.mark.parametrize("name, over, key, heard", [("bang", -7., True, []), ("bang", -7., False, []), ("bang", 6., False, ["a sudden loud noise"]),
                                                   ("clap", -7., True, []), ("clap", -7., False, ["applause"])])
def test_whoever_names_sounds_takes_keys_for_bangs_and_is_not_believed(scene, name, over, key, heard):
    """Most false bangs come from there. Even a turn of her own head can be one, 20 dB softer than the softest knock."""
    for at in np.arange(101., 104.5, .02):
        near = 103. <= at < 103.15
        scene.room([Hark(at, -20. if near else -52., 0., 0., -math.inf, 0., over if near else 20. if at < 102. else -30., key and near)], False)
    scene.name(103., name, .8)
    assert told(scene, 104.5)[0] == heard


def test_a_key_after_a_knock_does_not_hush_it_up(scene):
    for at in np.arange(101., 104.5, .02):
        knock, key = 103. <= at < 103.15, 103.2 <= at < 103.35
        scene.room([Hark(at, -20. if knock else -14. if key else -52., 0., 0., -math.inf, 0., 6. if knock else -5. if key else -30., key)], False)
    scene.name(103., "bang", .8)
    assert told(scene, 104.5)[0] == ["a sudden loud noise"]


def test_one_applause_is_one_sound_whoever_tells_of_it(scene):
    """The ears tell of a bang, then of two claps, then of applause, and the namer of every start it was asked about."""
    scene.hear(Seen("bang", 103.))
    scene.hear(Seen("clap", 103.3))
    assert told(scene, 103.4) == (["a sudden loud noise"], [])
    scene.name(103., "clap", .7)
    scene.hear(Seen("clap", 104.))
    scene.hear(Seen("bang", 105.1))
    scene.name(105.1, "clap", .9)
    scene.pulse(105.4, None, (103., 103.2, 103.7, 104.))
    assert told(scene, 105.4) == (["applause"], [])
    scene.name(109., "clap", .9)
    assert [h.like_before for h in scene.at(109.5, AHEAD, MODES).sounds] == [0, 1]


def test_a_tapped_rhythm_is_no_applause_with_a_name_or_without(scene):
    taps = 103., 103.5, 104., 104.5
    scene.hear(Seen("clap", 103.5))
    assert told(scene, 103.6) == (["applause"], [])
    scene.pulse(104.6, None, taps)
    assert told(scene, 104.6) == ([], ["tapping"])
    scene.name(103., "tapping", .9)
    scene.pulse(104.7, None, taps)
    assert told(scene, 104.7) == ([], ["tapping"])


def test_claps_in_a_song_are_the_songs(scene):
    scene.hear(Seen("music_start", 103.))
    scene.name(105., "clap", .9)
    assert told(scene, 105.5) == ([], ["music"])
    scene.hear(Seen("music_stop", 107.))
    scene.name(107.2, "clap", .9)
    assert told(scene, 108.) == (["applause"], ["music"])


def test_a_laugh_without_a_direction_comes_from_the_only_person_there(scene):
    now = watch(scene, 100.5, 3., lambda at: person(at, bearing=20.))
    scene.name(now - .9, "laugh", .8)
    scene.name(now - .1, "laugh", .8)  # it goes on
    (laugh,) = scene.at(now, AHEAD, MODES).sounds
    assert (laugh.what, laugh.bearing) == ("laughter", pytest.approx(20., abs=.1))
    scene.wake(100.)
    now = watch(scene, 100.5, 3., lambda at: person(at, bearing=20.))
    for at in np.arange(now - 1, now, 1 / 15):
        scene.see(at, [person(at, "p2", bearing=-20.), person(at, bearing=20.)])
    scene.name(now - .9, "laugh", .8)
    assert scene.at(now, AHEAD, MODES).sounds[0].bearing is None  # it could be either


def test_what_was_written_already_is_a_beginning_and_no_coincidence():
    known = "Loopy, I had a terrible day."
    assert written("Lucy, I had a terrible day. My dog is ill.", known) == len("Lucy, I had a terrible day.")
    assert written("a terrible day. I miss her and my old dog", known) == len("a terrible day.")
    assert written("I had a terrible time today. My dog is ill.", known) == len("I had a terrible time today.")
    assert written("day", known) == 3 and written("day after day it rains", known) == 0 and written("", known) == 0
    assert written("My dog is ill.", known) == 0 == written("Is it raining?", "")


def test_a_laugh_is_as_old_as_what_is_known_of_it_until_it_is_over(scene):
    def quiet_after(end, now):
        for at in np.arange(101., now, .02):
            scene.room([Hark(at, -25. if 103. < at < end else -55., 0., 0.)], False)

    def known(now):
        return [h.known for h in scene.at(now, AHEAD, MODES).sounds]

    quiet_after(105., 104.5)
    scene.name(103., "laugh", .7)
    assert known(104.) == [0.] and known(104.2) == [.2]
    scene.name(103., "laugh", .9)  # the same name again, only surer
    assert known(104.5) == [.5] and scene.at(104.5, AHEAD, MODES).sounds[0].ago == 1.5
    scene.name(103., "clap", .9)  # another name for the same sound is no new sound
    assert known(104.6) == [None]
    scene.wake(100.)
    quiet_after(103.6, 105.)
    scene.name(103., "laugh", .7)
    assert known(105.) == [None]  # somebody laughed a while ago
    scene.hear(Seen("bang", 104.9))
    assert known(105.) == [None, None]
    scene.wake(100.)
    quiet_after(105., 104.)
    scene.hear(Seen("clap", 103.))  # the ears knew, and it may have had its answer
    assert known(103.5) == [None]
    scene.name(103., "clap", .9)
    assert known(104.) == [None]


def lines(scene, now):
    return [v.words for v in scene.at(now, AHEAD, MODES).voices]


def test_nothing_is_kept_of_every_line_of_a_long_evening(scene):
    for i in range(500):
        scene.words(101. + i, f"u{i}", "So I went there and then", spare=True)
    assert len(scene.used) <= 32 and scene.used["u499"] == 24


def test_while_quick_ears_listen_the_transcript_tells_nothing(scene):
    end = talk(scene, 101., 1.)
    scene.write(("quick", 7), 101., "Loopy, guess", 101.6)
    scene.write(("quick", 7), 101., "Loopy, guess what!", 102.)
    (voice,) = scene.at(end + .9, AHEAD, MODES).voices
    assert voice.words == "Loopy, guess what!" and voice.quiet == pytest.approx(end + .9 - 102, abs=.05)
    scene.words(102.5, "u1", "Lucy, guess", spare=True)
    talk(scene, 103.4, .5)  # the next sentence has begun when the first one's transcript is complete
    scene.words(103.9, "u1", "Lucy, guess what?", spare=True)
    assert lines(scene, 103.9) == ["Loopy, guess what!", ""]
    scene.write(("quick", 8), 103.4, "I got the job.", 104.2)
    scene.words(105.7, "u1", "Lucy, guess what? I got the job!", spare=True)
    scene.words(107., "u2", "Nobody else heard this.", spare=True)
    assert lines(scene, 107.) == ["Loopy, guess what!", "I got the job."]


@pytest.mark.parametrize("cut", ["Hello there. ", "Hello there. Ho", "Hello there"])
def test_when_quick_ears_have_gone_the_transcript_goes_on_from_there(scene, cut):
    talk(scene, 101., 1.)
    scene.write(("quick", 1), 101., "Hello there.", 102.)
    scene.words(102.9, "u1", cut, spare=True)  # and then they fail
    scene.words(103., "u1", "Hello there.")
    assert lines(scene, 103.) == ["Hello there."]
    scene.words(104., "u1", "Hello there. How are you?")
    assert lines(scene, 104.) == ["Hello there.", "are you?" if cut.endswith("Ho") else "How are you?"]


def test_a_sentence_that_quick_ears_wrote_before_they_failed_is_not_told_again(scene):
    talk(scene, 101., 1.)
    scene.write(("quick", 1), 101., "Loopy, I had a terrible day.", 102.)
    scene.words(103.2, "u1", "Lucy, I had a")
    scene.words(103.6, "u1", "Lucy, I had a terrible day. My dog is ill.")
    assert lines(scene, 103.6) == ["Loopy, I had a terrible day.", "My dog is ill."]
    talk(scene, 107., 1.)
    scene.write(("quick", 1002), 107., "She will be fine.", 108.)  # they are back
    scene.words(109., "u1", "Lucy, I had a terrible day. My dog is ill. She will be fine.", spare=True)
    assert lines(scene, 109.) == ["Loopy, I had a terrible day.", "My dog is ill.", "She will be fine."]


def test_quick_words_replace_those_of_a_transcript_that_came_first(scene):
    talk(scene, 101., 1.)
    scene.words(102.3, "u1", "Lobby, come")
    scene.write(("quick", 1), 101., "Loopy, come here!", 102.1)
    assert lines(scene, 102.4) == ["Loopy, come here!"]
    scene.wake(110.)
    scene.write(("quick", 1), 101., "Loopy, come here!", 102.1)  # it was said before the sleep
    assert not lines(scene, 110.5)


def test_music_begins_with_a_beat_even_unannounced_and_ends_when_the_beat_stays_away(scene):
    for i in range(30):
        scene.pulse(102 + .08 * i, Beat(102 + .5 * math.ceil(.16 * i), .5))
    tune, = scene.at(104.4, AHEAD, MODES).music
    assert tune.kind == "music" and tune.going and tune.bpm == 120 and tune.bearing == 0
    scene.pulse(105., None)
    assert scene.at(105., AHEAD, MODES).music[0].going  # a break
    scene.pulse(109., None)
    over, = scene.at(109., AHEAD, MODES).music
    assert not over.going and over.quiet == pytest.approx(109 - 102 - .08 * 29, abs=.01)
    scene.hear(Seen("music_start", 110.))
    scene.hear(Seen("drop", 111.))
    assert scene.at(111.6, AHEAD, MODES).music[0].dropped == .6
    scene.hear(Seen("music_stop", 112.))
    assert scene.at(112.5, AHEAD, MODES).music[0].quiet == .5


def test_a_song_that_is_back_comes_at_once_from_where_it_came_from(scene):
    """Whoever does not know from where cannot turn to it yet, and danced a second later."""
    scene.hear(Seen("music_start", 102.))
    assert scene.at(102.2, AHEAD, MODES).music[0].bearing is None and scene.at(103.2, AHEAD, MODES).music[0].bearing == 0
    scene.hear(Seen("music_stop", 110.))
    scene.hear(Seen("music_start", 114.))
    assert scene.at(114.2, AHEAD, MODES).music[0].bearing == 0


def test_what_only_seemed_to_have_a_beat_is_no_music_for_long_and_a_song_goes_on_without_one(scene):
    def doubtful(since):
        for i in range(25):
            scene.pulse(since + .08 * i, Beat(since + .5 * math.ceil(.16 * i), .5, sure=.36))
    doubtful(102.)
    scene.pulse(109., None)
    assert not scene.at(109., AHEAD, MODES).music
    doubtful(130.)
    scene.hear(Seen("music_start", 132.))  # it was music after all
    scene.pulse(150., None)
    assert scene.at(150., AHEAD, MODES).music[0].going


def test_a_machine_that_passes_for_music_has_no_beat_to_dance_to(scene):
    """To the ear a steady noise can be music for a long time, with a beat of which it is never sure."""
    def goes(begin, until, sure):
        for now in np.arange(begin, until, .02):
            scene.pulse(now, Beat(now, .43, sure=sure))
        (tune,) = scene.at(until, AHEAD, MODES).music
        return tune.going, tune.bpm

    scene.hear(Seen("music_start", 101.))
    assert goes(101., 119., .46) == (True, None)
    assert goes(119., 119.23, .85) == goes(119.23, 128., .46) == (True, None)  # a single look may be as sure as that of a machine, too
    assert goes(128., 128.2, .5) == (True, None) and goes(128.2, 128.3, .5) == (True, 140)  # a song that is sure of itself late gets its dance at once
    assert goes(128.3, 130., .1) == (True, 140)  # and keeps it
    scene.hear(Seen("music_stop", 130.))
    scene.hear(Seen("music_start", 138.))
    assert goes(138., 138.3, .1) == (True, 140)
    scene.hear(Seen("music_stop", 139.))
    scene.hear(Seen("music_start", 200.))  # a minute later it may be anything
    assert goes(200., 203., .4) == (True, None)


def test_a_machine_that_pauses_and_goes_on_is_still_no_song(scene):
    """It may stop and turn the other way every half minute. Nothing of that proves a beat."""
    def goes(begin, until):
        for now in np.arange(begin, until, .02):
            scene.pulse(now, Beat(now, .43, sure=.46))
        return [t.bpm for t in scene.at(until, AHEAD, MODES).music]

    for begin in (101., 125., 149.):
        scene.hear(Seen("music_start", begin))
        assert goes(begin, begin + 12) == [None]
        scene.hear(Seen("music_stop", begin + 12))
        assert goes(begin + 12, begin + 18) == [None]  # the beat is still there, and is no thin music either


def test_a_song_whose_beat_nobody_can_count_is_danced_to_all_the_same(scene):
    """A voice or one instrument alone, or a big band: the ears are certain of the music, and hardly ever of the beat."""
    def goes(begin, until, music):
        for now in np.arange(begin, until, .02):
            scene.room([Hark(now, -25., 0., 0., -90., music)], False)
            scene.pulse(now, Beat(now, .43, sure=.2))
        return scene.at(until, AHEAD, MODES).music[0].bpm

    scene.hear(Seen("music_start", 101.))
    assert goes(101., 110., .95) is None  # a machine may come so far
    assert goes(110., 110.9, 1.) is None and goes(110.9, 111.1, 1.) == 140
    assert goes(111.1, 120., .5) == 140  # and she does not think better of it


def test_a_beat_that_nobody_is_sure_of_is_no_music(scene):
    def beats(begin, seconds, sure):
        for i in range(round(seconds * 50)):
            scene.pulse(begin + .02 * i, Beat(begin + .5 * math.ceil(.04 * i), .5, sure=sure))
        return scene.at(begin + seconds, AHEAD, MODES).music

    assert not beats(102., 2., .36)
    for begin in (105., 111., 117.):  # sure for a moment now and then, which does not add up
        assert not beats(begin, .2, .6)
        scene.pulse(begin + 5., None)
    beats(123., 1., .36)
    tune, = beats(124., .3, .6)
    assert tune.going and tune.bpm == 120 and tune.ago == pytest.approx(2.3)  # it has been there for longer
    scene.pulse(129., None)
    assert not scene.at(129., AHEAD, MODES).music[0].going and beats(130., .3, .36)[0].going  # the same song after a break
    scene.pulse(135., None)
    assert not beats(143., 1., .36)
    scene.hear(Seen("music_start", 144.))  # and to what is surely music any beat will do
    assert scene.at(144.1, AHEAD, MODES).music[0].bpm is None and beats(144.1, .3, .36)[0].bpm == 120


def test_taps_are_a_rhythm_until_one_stays_away(scene):
    taps = (103., 103.5, 104., 104.5)
    scene.pulse(104.6, None, taps)
    tune, = scene.at(104.6, AHEAD, MODES).music
    assert (tune.kind, tune.going, tune.taps) == ("tapping", True, 4)
    assert scene.at(105.6, AHEAD, MODES).music[0].quiet == pytest.approx(.3)


def test_its_own_words_are_known_as_they_sound(scene):
    scene.say(103., "a", "I")
    scene.say(103.5, "a", "I knew it")
    own, = scene.at(103.6, AHEAD, MODES).own
    assert own == dict(words="I knew it", whole="", closing=False, ago=.6, speaking=True, ended=0., cut=False)
    assert scene.at(105., AHEAD, MODES).own[0] == dict(words="I knew it", whole="", closing=False, ago=2., speaking=False, ended=1.5, cut=True)
    talk(scene, 103.6, .5)
    assert scene.at(104.2, AHEAD, MODES).voices[0].over_me


def test_each_of_its_sentences_is_a_line_and_known_whole_as_it_begins(scene):
    ahead = "Oh no. I am so sorry, that sounds"
    scene.say(103., "a", "Oh", ahead)
    assert [(o["words"], o["whole"]) for o in scene.at(103.1, AHEAD, MODES).own] == [("Oh", "Oh no.")]
    scene.say(103.6, "a", "Oh no. I am", ahead)
    first, second = scene.at(103.7, AHEAD, MODES).own
    assert not first["speaking"] or first["ended"] == 0
    assert (second["words"], second["whole"], second["ago"], second["speaking"]) == ("I am", "", .1, True)
    scene.say(104., "a", "Oh no. I am so sorry", ahead + " awful. ")
    assert scene.at(104., AHEAD, MODES).own[-1]["whole"] == "I am so sorry, that sounds awful."
    assert len(scene.at(104., AHEAD, MODES).own) == 2


def test_its_last_words_are_known_for_the_last_as_they_sound(scene):
    def closing(at, words, ahead):
        scene.say(at, "a", words, ahead)
        return scene.at(at, AHEAD, MODES).own[-1]["closing"]
    assert not closing(103., "It has its", "It has its own parking spot. I like")
    assert not closing(103.8, "It has its own parking spot.", "It has its own parking spot. I like that")  # there is more to come
    assert not closing(104.2, "It has its own parking spot. I like", "It has its own parking spot. I like that very much.")
    assert closing(104.6, "It has its own parking spot. I like that", "It has its own parking spot. I like that very much.")


def test_sleep_leaves_nothing_behind(scene):
    now = watch(scene, 100.5, 2., person)
    talk(scene, now, 1.)
    scene.hear(Seen("bang", now))
    scene.say(now, "a", "Hm.")
    scene.order(now, "perform", "Nod.", [dict(skill="nod")])
    busy = scene.at(now + 1, AHEAD, MODES)
    assert busy.sights and busy.voices and busy.sounds and busy.own and busy.orders.kind == "perform" and busy.json()["t"]
    scene.wake(now + 2)
    scene.hear(Seen("bang", now + 1.9))  # it happened before
    scene.see(now + 1.9, [person(now + 1.9)])
    calm = scene.at(now + 3, AHEAD, MODES)
    assert not (calm.sights or calm.voices or calm.sounds or calm.own or calm.music or calm.orders) and calm.quiet == calm.t == 1


def test_a_second_voice_in_one_breath_is_a_line_of_its_own_with_the_words_that_follow(scene):
    """The diarizer tells voices apart half a second late, and the recogniser writes both into one line."""
    for t in np.arange(101., 104., .02):
        scene.room([Hark(t, -25., .9, 0.)], True)
        if round(t * 50) % 4 == 0:
            scene.speaks([("D1-S1", 101., min(t - .5, 102.4)), *([("D1-S2", 102.5, t - .5)] if t > 103.1 else [])] if t > 101.6 else [])
        if t > 102.6:
            scene.write(("quick", 3), 101., "Did you get the bread?" + (" Hi Loopy!" if t > 103.4 else ""), t - .3)
        now = scene.at(t, AHEAD, MODES)
    first, second = now.voices
    assert (first.voice, first.words, second.voice, second.words) == ("D1-S1", "Did you get the bread?", "D1-S2", "Hi Loopy!")
    assert now.t - first.ago == pytest.approx(1., abs=.25) and now.t - second.ago == pytest.approx(2.5, abs=.1) and first.quiet > 1 > second.quiet


def test_delayed_caption_does_not_move_a_request_to_the_last_voice(scene):
    scene.write(1, 101., "Loopy look left", 102.5)
    scene.write(2, 102.6, "Loopy nod for me", 104.)
    text = "Loopy. Look left. Loopy? Not for me."
    scene.words(105.3, "u1", text, spare=True, mic_interval=(101., 104.))
    scene.words(105.9, "u1", text, spare=True, mic_interval=(101., 104.))
    first, second = scene.lines
    assert scene._transcript(first) == "Loopy. Look left."
    assert scene._transcript(second) == "Loopy? Not for me."
    assert "".join(word for _, word in scene.pieces) == text


@pytest.mark.parametrize("late", [True, False])
def test_a_cough_after_a_request_does_not_inherit_the_last_words_of_its_caption(scene, late):
    scene.write(1, 101., "Turn fifteen degrees to the left", 103.)
    if not late:
        talk(scene, 104.4, 1.)
    text = "Turn 15 degrees to the left."
    scene.words(106., "u1", text, spare=True, mic_interval=(101., 105.4))
    if late:
        talk(scene, 104.4, 1.)
    first, cough = scene.lines
    assert scene._transcript(first) == text
    assert not scene._transcript(cough)


def test_a_correction_made_after_a_pause_keeps_its_own_words(scene):
    scene.write(1, 101., "Turn left", 102.)
    talk(scene, 103.4, 1.)
    scene.words(106., "u1", "Turn left. No, right.", spare=True, mic_interval=(101., 104.4))
    _, correction = scene.lines
    assert "right" in scene._transcript(correction)


@pytest.mark.parametrize("heard", ["Loopy, look left.", "Loopy, nod for me."])
def test_a_caption_of_only_one_of_two_overlapping_requests_stays_with_its_speaker(scene, heard):
    scene.write(1, 101., "Loopy look left", 102.6)
    scene.write(2, 102.3, "Loopy nod for me", 104.)
    scene.words(105., "u1", heard, spare=True, mic_interval=(101., 104.))
    first, second = scene.lines
    assert scene._transcript(first) == (heard if "look" in heard else "")
    assert scene._transcript(second) == (heard if "nod" in heard else "")


def test_a_local_transcript_must_belong_to_exactly_one_matching_line(scene):
    scene.write(1, 101., "Not twice", 102.5)
    assert scene.local_words(100.9, 102.6) == "Not twice"
    assert not scene.local_words(100.9, 104.)
    assert not scene.local_words(103., 104.)
    scene.write(2, 102.6, "Loopy nod for me", 104.)
    assert not scene.local_words(101., 104.)
    assert scene.local_words(101., 104., dialogue=True) == "Not twice Loopy nod for me"
    assert not scene.local_words(101., 106., dialogue=True)
    assert scene.local_words(102.6, 104.2) == "Loopy nod for me"


@pytest.mark.parametrize("split", range(1, len("Loopy, turn 10 degrees to the right.")))
def test_a_split_caption_keeps_the_whole_turn_with_its_speaker(scene, split):
    scene.write(1, 101., "Loopy turn ten degrees to the right", 104.1)
    scene.write(2, 103.2, "Is that telescope upside down again", 105.8)
    text = "Loopy, turn 10 degrees to the right."
    scene.words(107., "u1", text[:split], spare=True, mic_interval=(101., 105.9))
    scene.words(107.02, "u1", text, spare=True, mic_interval=(105.9, 105.901))
    first, second = scene.lines
    assert scene._transcript(first) == text
    assert not scene._transcript(second)
    assert "".join(words for _, words in scene.pieces) == text


def test_a_slow_tv_and_a_quick_request_keep_their_own_words_at_every_caption_split():
    parts = ("It's time for the weather.", "Loopy, look to the right.", "It's raining.")
    text = " ".join(parts)
    for split in range(len(text)):
        scene = LiveScene()
        scene.wake(100.)
        scene.write(1, 101., "It's time for the weather", 103.)
        scene.write(2, 103.1, "Loopy look to the right", 104.5)
        scene.write(3, 104.6, "It's raining", 107.)
        if split:
            scene.words(108., "u1", text[:split], spare=True, mic_interval=(101., 107.))
        scene.words(108.1, "u1", text, spare=True, mic_interval=(107. if split else 101., 107.01))
        assert tuple(scene._transcript(line) for line in scene.lines) == parts
        assert "".join(words for _, words in scene.pieces) == text
        assert [t for t, _ in scene.pieces] == sorted(t for t, _ in scene.pieces)


@pytest.mark.parametrize("changed", ["overlap", "negation", "number", "vowel", "extra", "missing", "unheard"])
def test_no_reallocation_across_visitors_on_partial_evidence(scene, changed):
    scene.write(1, 101., "दाएँ देखो", 103.2 if changed == "overlap" else 102.9)
    scene.write(2, 103., "Nod 2 times", 104.6)
    text = "दाएँ देखो। Nod 2 times."
    assert bool(scene._whole_exchange(101., 104.6, text)) == (changed != "overlap")
    if changed == "unheard":
        scene.lines[0].quick = False
    remote = {"number": text.replace("2", "3"), "vowel": text.replace("देखो", "देखी"), "negation": text.replace("Nod", "Don't nod"),
              "missing": text.replace("Nod ", ""), "extra": text + " Please."}.get(changed, text)
    assert scene._whole_exchange(101., 104.6, remote) is None


def test_a_second_statement_cannot_retime_a_whole_caption_to_the_first_bystander(scene):
    scene.write(1, 101., "Turn ten degrees to the right", 102.9)
    scene.write(2, 103., "I said twenty degrees", 104.5)
    scene.words(105., "u1", "Turn 10 degrees to the right.", spare=True, mic_interval=(101., 102.9))
    scene.words(106., "u1", "Turn 10 degrees to the right. I said twenty degrees.", spare=True, mic_interval=(103., 104.6))
    first, second = scene.lines
    assert scene._transcript(first) == "Turn 10 degrees to the right."
    assert scene._transcript(second) == "I said twenty degrees."


def test_a_different_number_is_not_evidence_of_the_same_speaker(scene):
    scene.write(1, 101., "Turn ten degrees left", 103.)
    scene.write(2, 103.3, "Turn thirty degrees left", 105.)
    scene.words(106., "u1", "Turn 30 degrees left.", spare=True, mic_interval=(101., 105.))
    first, second = scene.lines
    assert not scene._transcript(first)
    assert scene._transcript(second) == "Turn 30 degrees left."


def test_a_late_fragment_never_displaces_an_intervening_caption(scene):
    scene.write(1, 101., "Hello", 103.)
    scene.write(2, 103.3, "What the hel", 105.)
    scene.words(106., "u1", "Hel", spare=True, mic_interval=(101., 103.))
    scene.words(107., "u2", "What the Hel", spare=True, mic_interval=(103.3, 105.))
    scene.words(108., "u1", "Hello", spare=True, mic_interval=(103., 103.01))
    assert scene._transcript(scene.lines[1]) == "What the Hel"
    assert "".join(word for _, word in scene.pieces) == "HelWhat the Hello"


def test_retiming_never_restores_expired_words(scene):
    count = scene.pieces.maxlen
    text = "Old " + "next " * count
    scene.write(1, 101., text + "end", 105.)
    scene.words(106., "u1", text, spare=True, mic_interval=(101., 105.))
    scene.words(106.1, "u1", text + "end", spare=True, mic_interval=(105., 105.01))
    assert len(scene.pieces) == count
    assert all("Old" not in word for _, word in scene.pieces)
    assert scene.pieces[-1][0] == pytest.approx(105.01)

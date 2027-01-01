"""Who and what the app remembers for a voice model that forgets. No network, camera or real faces."""
import asyncio
import random
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub, PoseObservation
from loopy.perception.attention import Candidate, Observation
from loopy.perception.fusion import Calibration
from loopy.perception.hud import Detection, Track
from loopy.perception.keepsake import (
    AWAY_S,
    Keepsake,
    attend,
    colour,
    cut,
    gallery_names,
    gaze_through,
    lab,
)
from loopy.perception.marks import things as drawn_things
from loopy.perception.views import Sight, small
from loopy.providers.gpt_context import APPEND_BYTES
from loopy.providers.gpt_keepsake import (
    AFTER_ALL,
    CARD_S,
    UNTOLD_S,
    Reminder,
    parcels,
)
from loopy.providers.gpt_media import CameraTrack
from tests.test_gemini_runtime import until
from tests.test_gpt_live import rig

GREEN, SAND, NAVY = (40, 85, 60), (205, 180, 145), (30, 40, 80)  # red, green, blue


def scene(*people, blur=0):
    """A picture with a textured face over a shirt for each (x, shirt), and what the face tracker says of it. No head turns here."""
    frame = np.full((720, 1280, 3), 200, np.uint8)
    marks = np.random.default_rng(3).integers(0, 255, (18, 9), np.uint8)
    face = cv2.resize(np.hstack([marks, marks[:, ::-1]]), (150, 150), interpolation=cv2.INTER_CUBIC)
    faces = []
    for x, shirt in people:
        left = int(x * 1280) - 75
        frame[380:720, max(0, left - 60):left + 210] = shirt[::-1]
        frame[200:350, left:left + 150] = face[..., None]
        faces.append(Candidate(left / 1280, 200 / 720, 150 / 1280, 150 / 720, .9, (.5 - x) * 73, 0.))
    return (cv2.GaussianBlur(frame, (blur, blur), 0) if blur else frame), tuple(faces)


def watch(keepsake, now, *people, seconds=3., names=(), **how):
    """Loopy looks at them for that long, twice a second. Returns the time after it."""
    for i in range(round(seconds * 2)):
        keepsake.look(now + i / 2, *scene(*people, **how), names)
    return now + seconds


def test_a_name_stays_with_whoever_was_there_and_never_goes_to_the_next_one():
    k = Keepsake()
    now = watch(k, 0., (.5, GREEN))
    assert k.name(now, "Ada") == "kept"
    now = watch(k, now, (.5, GREEN), (.8, SAND))
    assert [p.name for p in k.here(now)] == ["Ada", ""] and [number for number, _ in k.numbered(now)] == [1, 2]
    now = watch(k, now + 12, (.55, GREEN))  # the head was down for a while
    assert [number for number, _ in k.numbered(now)] == [1]
    assert [p.name for p in k.here(now)] == ["Ada"] and len(k.people) == 2
    assert [(p.name, round(gone)) for p, gone in k.back] == [("Ada", 12)]
    now = watch(k, now + 12, (.55, NAVY))  # somebody else takes the chair
    assert [p.name for p in k.here(now)] == [""]
    now = watch(k, now + AWAY_S, (.55, GREEN))  # and clothes alone are no name
    assert [p.name for p in k.here(now)] == [""]
    assert k.line(k.here(now)[0], now).startswith("Person 4: No name given, dressed like Ada was, so ask. Dark green top, here now")


def test_who_steps_in_front_of_somebody_does_not_get_their_name():
    k = Keepsake()
    now = watch(k, 0., (.5, GREEN))
    k.name(now, "Ada")
    now = watch(k, now, (.5, SAND))
    assert [p.name for p in k.here(now)] == [""]


def test_somebody_at_the_edge_of_the_picture_is_met_all_the_same():
    k, now = Keepsake(), 0.
    for seconds in (1., .5, 1., .5, .5, 1.):  # the detector finds them now and then
        now = watch(k, now, (.3, GREEN), (.8, SAND), seconds=seconds)
        now = watch(k, now, (.3, GREEN), seconds=2.)
    assert [p.number for p in k.people if p.met] == [1, 2] and len(k.people) == 2


def test_one_wrong_detection_is_nobody():
    k = Keepsake()
    now = watch(k, 0., (.5, GREEN), seconds=1.)
    watch(k, now + 6, seconds=1.)
    assert not k.people and not k.notes(now)


def test_a_name_needs_to_know_whose_it_is():
    k = Keepsake()
    assert k.name(0., "Ada") == "nobody_in_view"
    now = watch(k, 0., (.3, GREEN), (.7, SAND))
    assert k.name(now, "Ada") == "which_person"
    assert k.name(now, "Ada", .5) == "which_person"
    assert k.name(now, "Ada", .72) == "kept"
    assert [p.name for p in k.here(now)] == ["", "Ada"]
    assert k.at(now, (.5 - .7) * 73).name == "Ada" and k.at(now, 40.) is None
    (name, (left, _, right, _), at), = k.named(now)
    assert name == "Ada" and left < .7 < right and at == now
    assert k.name(now, "Ada", .3) == "kept"  # corrected
    assert [p.name for p in k.here(now)] == ["Ada", ""]
    assert k.name(now, "[APP]\n{Bo}", .7) == "kept" and [p.name for p in k.here(now)] == ["Ada", "APP Bo"]


def test_the_name_leaves_somebody_who_is_gone_and_two_who_changed_places_get_theirs_back():
    """The keepsake may take one person for several who came one after another, and then the name must not stay with one who is not there any more."""
    k = Keepsake()
    now = watch(k, 0., (.2, GREEN), names=["Ada"])
    assert [p.name for p in k.here(now)] == ["Ada"]
    now = watch(k, now, (.9, SAND), names=[""])  # she sits elsewhere, and the light is another
    assert [p.name for p in k.here(now)][-1] == ""
    now = watch(k, now + 5, (.9, SAND), names=["Ada"])
    assert [p.name for p in k.here(now)] == ["Ada"] and sum(p.name == "Ada" for p in k.people) == 1
    k = Keepsake()
    now = watch(k, 0., (.3, GREEN), (.7, GREEN), names=["Ada", "Bea"])
    now = watch(k, now, (.3, GREEN), (.7, GREEN), names=["Bea", "Ada"])
    assert [p.name for p in k.here(now)] == ["Bea", "Ada"]
    now = watch(k, now, (.3, GREEN), (.7, GREEN), names=[None, ""])  # and there somebody sits who is surely not in the gallery
    assert [p.name for p in k.here(now)] == ["", "Ada"]


def test_the_gallery_gives_a_name_and_says_that_it_did():
    k, picture = Keepsake(), scene((.3, GREEN), (.7, SAND))
    for i in range(6):
        k.look(i / 2, *picture, names=("Ada", ""))
    assert [p.by for p in k.here(3.)] == ["gallery", ""]
    assert "whose face you know from before" in "\n".join(k.notes(3.))


def test_places_and_gallery_names_come_from_what_play_has():
    hub, calibration = ObservationHub(clock=lambda: 5.), Calibration([[862, 0, 640], [0, 868, 360], [0, 0, 1]], None, 1280, 720)
    gaze = gaze_through(calibration, hub)
    assert gaze(.5, .5) is None and gaze_through(None, hub) is None
    hub.publish_video(b"x", pose=PoseObservation((0., 0., 20., 0., 0., 0., 0., 0., 0.), 5.))
    assert gaze(.5, .5)[0] == pytest.approx(20., abs=.5) and gaze(.2, .5)[0] > 30
    _, faces = scene((.3, GREEN), (.7, SAND))
    box = (faces[1].x, faces[1].y, faces[1].x + faces[1].width, faces[1].y + faces[1].height)
    track = Track("P1", Detection("person", "person", box), 5., source="face", identity="Ada", identity_at=5., identity_confidence=.9)
    assert gallery_names(SimpleNamespace(latest=((None, 5., 1), (track,))), faces) == ["", "Ada"]
    assert gallery_names(None, faces) == gallery_names(SimpleNamespace(latest=None), faces) == ["", ""]


@pytest.mark.parametrize("wish", ["me", "Ada", "everything"])
def test_who_asks_to_be_forgotten_is_not_kept_again(wish):
    told = []
    k = Keepsake(forgotten=lambda: told.append(1))
    now = watch(k, 0., (.5, GREEN))
    k.name(now, "Ada")
    k.keep(now, "red mug", .5, .5)
    assert k.forget(now, wish) == "forgotten"
    assert (not k.things) == (wish == "everything") and told
    for gap in (0, 15, 2 * AWAY_S):  # they stay, and they come back
        now = watch(k, now + gap, (.5, GREEN))
        assert all(not p.name for p in k.people) and all(t.picture is None for t in k.things)
        assert not any("top" in line for line in k.notes(now)) and not k.back
        assert k.hides(now, k.people[0].box) and not k.hides(now, (0., 0., .1, .1))  # nor does anybody else say who that is
    assert k.name(now, "Ada") == "kept"  # until they say who they are
    assert not k.hides(now, k.people[0].box)


def test_forgetting_somebody_takes_in_who_they_may_have_been_before():
    k = Keepsake()
    now = watch(k, 0., (.3, GREEN), (.7, SAND))
    k.name(now, "Ada", .3)
    k.name(now, "Bo", .7)
    now = watch(k, now + 2 * AWAY_S, (.6, GREEN))
    assert [p.name for p in k.here(now)] == [""]
    assert k.forget(now, "me") == "forgotten"
    assert [p.name for p in k.people if not p.unkept] == ["Bo"]


@pytest.mark.parametrize("known", [True, False])
def test_the_gallery_does_not_bring_back_whoever_is_to_be_forgotten_until_they_say_who_they_are(known):
    """It knows faces, and the box it gives is newer than what the keepsake last saw. Whoever moved a little was named again."""
    k = Keepsake()
    now = watch(k, 0., (.4, GREEN), names=["Ada"] if known else [""])
    assert [n for n, *_ in k.named(now)] == ["Ada"] * known and k.forget(now, "me") == "forgotten"
    now = watch(k, now, (.4, GREEN), names=["Ada"], seconds=.5)
    moved, there = (.6, .3, .7, .5), (.8, .3, .9, .5)
    assert k.hides(now, moved, "Ada") and not k.hides(now, there, "Bea") and not k.named(now)
    now = watch(k, now + 90, (.8, SAND), names=["Ada"])  # out for a while, and back in another shirt
    assert k.hides(now, there, "Ada") and not k.named(now)
    assert k.name(now, "Ada") == "kept" and not k.hides(now, there, "Ada") and [n for n, *_ in k.named(now)] == ["Ada"]


def test_who_was_forgotten_is_in_nobody_elses_picture():
    k = Keepsake()
    now = watch(k, 0., (.4, GREEN), (.54, SAND))
    k.keep(now, "mug", .47, .95)
    k.keep(now, "mirror", found=k.frame)
    assert k.card(now) is not None and [t.picture is not None for t in k.things] == [True, True]
    k.forget(now, "me", .4)
    assert k.card(now) is None  # from now on, whatever was drawn before
    now = watch(k, now, (.4, GREEN), (.54, SAND))
    k.keep(now, "mug", .47, .5)
    k.keep(now, "mirror", found=k.frame)
    assert k.card(now) is None and len(k.notes(now)) == 3  # they still sit side by side
    now = watch(k, now, (.2, GREEN), (.8, SAND))
    k.keep(now, "lamp", .95, .95)
    assert [t.name for t in k.things if t.picture is not None] == ["lamp"]


def test_things_are_kept_with_a_picture_and_their_place():
    k = Keepsake(gaze=lambda x, y: ((.5 - x) * 73, 0.))
    now = watch(k, 0., (.5, GREEN))
    assert k.keep(now, "red mug", .1, .6) == "kept" and k.keep(now, "red mug", .9, .6) == "kept"
    assert k.notes(now + 180)[-1] == "Thing: red mug, a little to your right. Kept 3 min ago."
    assert k.forget(now, "that") == "forgotten" and not k.things
    k.keep(now, "Red mug", found=k.frame)  # the search still follows it
    assert not k.things
    assert k.keep(now, "red mug") == "kept" and k.forget(now, "red mug") == "forgotten"
    assert k.forget(now, "blue mug") == "not_found"
    for i in range(20):
        k.keep(now, f"thing {i}")
    assert [t.name for t in k.things] == [f"thing {i}" for i in range(8, 20)]  # as many as anybody can look for again
    assert [line.split(",")[0] for line in k.notes(now)[1:]] == [f"Thing: thing {i}" for i in range(14, 20)]  # and the voice is told of the newest


def test_what_somebody_only_speaks_of_is_kept_as_their_word():
    """"Nice piano, there under the window", and there was none. It stood among the things she had seen, with a picture of something else."""
    k = Keepsake(gaze=lambda x, y: ((.5 - x) * 73, 0.))
    now = watch(k, 0., (.5, GREEN))
    assert k.keep(now, "piano under the window", told=True) == "kept"
    (t,) = k.things
    assert t.picture is None and not t.placed and k.place("piano") is None
    assert k.notes(now + 180)[-1] == "Somebody spoke of this, and you have not seen it: piano under the window. 3 min ago."
    k.name(now, "Ada")
    assert k.notes(now)[-1].startswith("Ada spoke of this")
    k.forget(now, "Ada")
    assert k.notes(now)[-1].startswith("Somebody spoke of this")
    k.found(now, "black piano", 20., 5.)  # and there it is after all
    assert k.notes(now)[-1] == "Thing: piano under the window, a little to your left. Kept just now."
    k.keep(now, "piano under the window", told=True)
    assert k.place("piano") is t and "spoke" not in k.notes(now)[-1]  # what she has seen stays seen


CAMERA = Calibration([[862., 0, 640], [0, 868., 360], [0, 0, 1]], None, 1280, 720)


def desk(yaw, **things):
    """A wall with a pattern and things on it, each (azimuth, elevation, size, colour), as the camera sees it with the head turned so far."""
    pose = (0., 0., yaw, 0, 0, 0, 0, 0, 0)
    rng = np.random.default_rng(5)
    wall = cv2.resize(rng.integers(60, 200, (40, 300, 3), np.uint8), (3000, 400), interpolation=cv2.INTER_CUBIC)  # ten pixels a degree
    u, v = np.meshgrid(np.arange(1280) + .5, np.arange(720) + .5)
    rays = np.stack(((u - 640) / 862, (v - 360) / 868, np.ones_like(u)), -1) @ CAMERA.turn(pose).T
    left, up = np.degrees(np.arctan2(rays[..., 1], rays[..., 0])), np.degrees(np.arctan2(rays[..., 2], np.hypot(rays[..., 0], rays[..., 1])))
    frame = cv2.remap(wall, ((150 - left) * 10).astype(np.float32), ((20 - up) * 10).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    for azimuth, elevation, size, colour_ in things.values():
        gap = np.hypot(left - azimuth, up - elevation)
        frame[gap < size / 2] = colour_
        frame[gap < size / 5] = (250, 250, 250)
    return frame, pose


def sees(k, now, yaw, **things):
    """One look with the head at rest. No service has any part in it."""
    frame, pose = desk(yaw, **things)
    k.compared(now, k.compare(pose, small(frame), CAMERA))


def know(k, now, name, yaw, **things):
    """Somebody has pointed at it while the head was turned like this."""
    azimuth, elevation, size, _ = things[name]
    frame, pose = desk(yaw, **things)
    x, y = CAMERA.spot(pose, azimuth, -elevation, 1e3)
    half = size / 2 / 73, size / 2 / 45
    box = x - half[0], y - half[1], x + half[0], y + half[1]
    return k.found(now, name, *CAMERA.gaze(pose, 1000 * y, 1000 * x), sight=Sight(small(frame), box, pose))


def test_a_thing_stays_where_it_was_seen_until_it_is_plainly_gone():
    k, cup = Keepsake(), (20., -4., 5., (40, 40, 200))
    t = know(k, 0., "cup", 10., cup=cup)
    assert t.placed and k.place("the red cup") is t
    for i, yaw in enumerate((0., 12., 25., 30.)):
        sees(k, 1. + i, yaw, cup=cup)
    assert t.seen == 4. and (t.yaw, t.pitch) == pytest.approx((20., 4.), abs=1.5) and not t.missed
    sees(k, 10., -40.)  # it is out of view, which says nothing
    sees(k, 11., 10.)
    sees(k, 12., 10.)
    sees(k, 13., 10., somebody=(20., -4., 30., (90, 120, 60)))  # nor does somebody who stands before it
    assert t.placed and t.missed == 2
    sees(k, 14., 10.)
    assert not t.placed and k.place("cup") is None and t.was == pytest.approx((20., 4.), abs=1.5)
    assert k.notes(200.) == ["Thing: cup, was a little to your left and is not there any more. Kept 3 min ago."]
    assert k.found(15., "cup", -30., 0.) is t and t.was is None  # and there it is again
    assert k.notes(15.) == ["Thing: cup, a little to your right. Kept just now."]


def test_what_is_carried_about_has_no_place_until_it_stands_somewhere():
    k = Keepsake()
    t = k.found(0., "ball", 0., 0.)
    for i in range(30):
        k.follow(i / 15, t, i, 0.)
    assert not t.placed and t.was is None and [m.name for m in k.marks(2., (0.,) * 9, CAMERA)] == []
    for i in range(45):
        k.follow(2 + i / 15, t, 30., 5.)
    assert t.placed and (t.yaw, t.pitch) == (30., 5.)


def test_the_voices_guess_does_not_replace_a_place_that_is_known_better():
    k = Keepsake(gaze=lambda x, y: (12., 3.))
    k.look(0., *scene())
    k.keep(0., "pen cup")
    assert k.place("pen cup").yaw == 12. and k.place("pen cup").sure < .5
    k.found(1., "pen cup", 25., 9.)  # farther off than a thing is ever taken for the same one, but the voice only guesses
    assert len(k.things) == 1 and k.place("pen cup").yaw == 25.
    k.keep(2., "pen cup")
    assert len(k.things) == 1 and k.place("pen cup").yaw == 25.


def test_nobody_finds_what_was_to_be_forgotten_and_no_picture_shows_who_was():
    k = Keepsake()
    k.found(0., "letter", 5., 5.)
    assert k.forget(1., "letter") == "forgotten" and k.found(2., "letter", 5., 5.) is None and not k.things
    now = watch(k, 3., (.5, GREEN))
    t = know(k, now, "cup", 10., cup=(20., -4., 5., (40, 40, 200)))
    k.forget(now, "me")
    assert t.sight is None and t.picture is None and t.placed
    assert know(k, now, "cup", 10., cup=(20., -4., 5., (40, 40, 200))).sight is None


def test_a_turned_foot_turns_every_place_and_a_doubt_hides_them_all():
    k = Keepsake()
    t = know(k, 0., "cup", 10., cup=(20., -4., 5., (40, 40, 200)))
    k.uncertain()
    assert k.place("cup") is None and k.called(20., 4.) == "" and not k.marks(0., (0.,) * 9, CAMERA)
    new = k.found(1., "lamp", 40., 0.)  # seen since then
    k.turned(0.)  # it stands as it did
    assert t.placed and t.sure > .9
    k.uncertain(.5)
    k.turned(44.)
    assert t.yaw == pytest.approx(-24., abs=1.) and new.yaw == 40. and k.place("cup") is t
    assert t.sure <= .4 < new.sure  # it may have been put down elsewhere as well
    k.uncertain()
    k.let_go()
    assert [x.name for x in k.things] == ["cup", "lamp"] and not any(x.placed or x.was for x in k.things)


def test_close_things_shift_when_the_head_turns_and_that_is_allowed_for():
    ahead, turned = (0.,) * 9, (0., 0., 50., 40., 0., 0., 0., 0., 0.)
    for metres, least, most in ((.4, 3.5, 5.5), (.7, 2., 3.2), (1.5, .8, 1.6)):
        thing_ = CAMERA._camera(turned)[1] + metres * np.array([np.cos(np.radians(50)), np.sin(np.radians(50)), 0.])  # what the turned head looks at
        ray = thing_ - CAMERA._camera(ahead)[1]
        raw = float(np.degrees(np.arctan2(ray[1], ray[0])))
        assert least < raw - 50 < most
        assert abs(CAMERA.settle(ahead, raw, 0.)[0] - 50) < 2.  # so it is remembered within two degrees, however far away
    for pose in (ahead, turned, (3., 8., -20., -10., 0, 0, .004, .002, .003)):
        there = CAMERA.settle(pose, *CAMERA.gaze(pose, 300., 700.))
        assert CAMERA.spot(pose, *there) == pytest.approx((.7, .3), abs=2e-3)


def test_the_marks_for_the_picture():
    k = Keepsake(lambda x, y: CAMERA.gaze((0.,) * 9, 1000 * y, 1000 * x))
    now = watch(k, 0., (.3, GREEN), (.8, SAND)) - .5
    k.name(now, "Ada", .3)
    know(k, now, "cup", 10., cup=(20., -4., 6., (40, 40, 200)))
    k.found(now, "drum", -80., 10.)
    marks = {m.name: m for m in k.marks(now + 1., (0.,) * 9, CAMERA)}
    assert set(marks) == {"Ada", "cup", "drum"}  # and nobody who was not introduced
    ada, cup, drum = marks["Ada"], marks["cup"], marks["drum"]
    assert (ada.kind, ada.inside, ada.age) == ("person", True, 1.) and ada.x == pytest.approx(.3, abs=.03) and ada.box[0] < .3 < ada.box[2]
    assert (cup.kind, cup.inside) == ("thing", True) and cup.x < .35 and cup.aside == pytest.approx(20, abs=2.5) and cup.sure > .9
    assert not drum.inside and drum.x is None and drum.aside == pytest.approx(-80, abs=5) and drum.up < 0
    turned = (0., 6., -30., -20., 0, 0, 0, 0, 0)
    drawn = {m.name: m for m in drawn_things(k, now + 1., turned, CAMERA)}  # and that is how they get into the picture for the voice
    assert set(drawn) == {"cup", "drum"} and drawn["drum"].turn == pytest.approx(-50, abs=4) and drawn["cup"].turn == pytest.approx(50, abs=4)
    behind = {m.name: m for m in k.marks(now + 1., (0., 0., 95., 45., 0, 0, 0, 0, 0), CAMERA)}["drum"]
    assert not behind.inside and abs(behind.aside) > 165
    later = {m.name: m.sure for m in k.marks(now + 60., (0.,) * 9, CAMERA)}
    assert later["Ada"] < .05 and later["cup"] > .85  # people go away sooner than things
    k.gaze = lambda x, y: (5., 0.)
    k.keep(now, "pen", .5, .5)  # only the voice has said so far where that is
    assert {m.name for m in k.marks(now + 1., (0.,) * 9, CAMERA) if m.moves} == {"Ada", "pen"}


def test_nobody_is_on_the_card_and_no_name_whoever_agrees(monkeypatch):
    """OpenAI's terms do not allow pictures to be used to say who somebody is, so what was seen of people is given back in words."""
    written = []
    monkeypatch.setattr("loopy.perception.keepsake.write", lambda sheet, text, *_: written.append(text))
    k = Keepsake()
    now = watch(k, 0., (.3, GREEN), (.7, SAND))
    k.name(now, "Ada", .3)
    assert k.card(now) is None and not any(isinstance(v, np.ndarray) and v.ndim == 3 for p in k.people for v in vars(p).values())
    r = Reminder(k, lambda: now)
    assert "Ada" in r.news(now)["keepsake0"] and not r.wanted and "card" not in r.news(now)["keepsake0"]
    k.keep(now, "red mug", .5, .9)
    assert k.card(now) is not None and written[1:] == ["red mug"]
    r = Reminder(k, lambda: now)
    assert "on a card" in r.news(now)["keepsake0"] and r.wanted == [k]


def test_nobodys_head_is_in_the_picture_of_a_thing():
    """A thing that is held before the chest or stands on the desk has the face of whoever sits behind it in its picture."""
    k = Keepsake()
    now = watch(k, 0., (.5, GREEN))
    def textured(picture):  # as only the heads of these scenes are
        return len(np.unique(picture.reshape(-1, 3), axis=0)) > 200
    pictures = {}
    for name, x, y in (("mug", .5, .95), ("pen", .5, .75), ("hat", .5, .3), ("lamp", .05, .4)):
        k.keep(now, name, x, y)
        pictures[name] = k.find(name).picture
    assert pictures["hat"] is None and not any(textured(pictures[name]) for name in ("mug", "pen", "lamp")) and textured(cut(k.frame, 520, 160, 760, 340, (400, 300)))
    sight = pictures["lamp"]
    assert k.found(now, "red ball", 0., 8., picture=sight).picture is None and k.found(now, "blue ball", 40., 8., picture=sight).picture is sight
    k.keep(now, "blue cup", found=k.frame, place=(3., 5.))
    k.keep(now, "tall plant", found=k.frame, place=(-60., 5.))
    assert k.find("blue cup").picture is None and k.find("tall plant").picture is not None


def test_no_thing_with_the_name_of_somebody_has_a_picture():
    k = Keepsake()
    now = watch(k, 0., (.3, GREEN), names=["Ada"])
    for name in ("Ada", "Ada's mug", "Eve’s hat", "the woman in green", "face", "mug", "adapter"):
        k.keep(now, name, .9, .9)
    assert [t.name for t in k.things if t.picture is not None] == ["mug", "adapter"]
    k.keep(now, "Bruno", .9, .9)  # nobody knows yet that this is somebody
    now = watch(k, now, (.3, GREEN), (.8, SAND))
    k.name(now, "Bruno", .8)
    assert "Bruno" not in str(on_the_card(k, now)) and "mug" in on_the_card(k, now)
    k.shows_a_face = lambda picture: True  # whom nobody knew of when it was kept
    assert k.card(now) is None


def on_the_card(k, now):
    from unittest import mock
    with mock.patch("loopy.perception.keepsake.write") as write:
        k.card(now)
    return [call.args[1] for call in write.call_args_list]


def test_the_card_says_what_it_is_and_has_room_for_every_thing():
    k = Keepsake()
    assert k.card(0.) is None
    now = watch(k, 0., (.5, GREEN))
    for things in (1, 3, 6):
        for i in range(things):
            k.keep(now, f"a rather long name for thing {i}", .9, .9)
        card = cv2.imdecode(np.frombuffer(k.card(now), np.uint8), cv2.IMREAD_COLOR)
        assert card.shape == (720, 1280, 3) and card[:80, 40:900].min() < 90
        assert card[-4:].std() < 40  # nothing ran over the frame


def test_clothes_are_called_what_people_call_them():
    assert [colour(lab(c)[0]) for c in (GREEN, SAND, NAVY, (59, 86, 98), (240, 240, 240))] == [
        "dark green", "beige", "dark blue", "dark blue-green", "white"]


def test_parcels_fit_what_one_append_may_hold():
    texts = parcels(["head", *("ü" * 90 for _ in range(12)), "x" * 900])
    assert all(len(t.encode()) <= APPEND_BYTES for t in texts) and sum(t.count("ü") for t in texts) == 1080
    assert all(t.startswith("[APP NOTES]") for t in texts[1:])


def usage(share):
    return dict(type="session.usage.updated", usage=dict(seconds=1), context_window=dict(usage_ratio=share))


def test_a_share_that_falls_far_is_a_compaction_and_time_has_to_do_without_one():
    k, at = Keepsake(), [0.]
    r = Reminder(k, lambda: at[0])
    at[0] = watch(k, 0., (.5, GREEN))
    assert not r.news(at[0])  # nothing was lost at a first wake
    for share in (.2, .5, .8, .93, .9):
        assert not r.usage(usage(share)) and not r.news(at[0])
    assert r.usage(usage(.12)) and r.compactions == 1
    assert "dark green top" in "".join(r.news(at[0]).values()).lower()
    assert not r.usage(usage(.15)) and not r.usage(dict(usage=dict(seconds=4)))
    told = dict(r.news(at[0]))
    assert r.news(at[0] + 2 * UNTOLD_S) == told  # the share is known, so the clock is not asked
    blind = Reminder(k, lambda: at[0])
    first = dict(blind.news(at[0]))
    assert first  # a new connection knows nobody
    at[0] = watch(k, at[0] + UNTOLD_S, (.5, GREEN))
    assert blind.news(at[0]) != first


async def test_the_collector_forgets_after_sleep_and_never_stops_play(monkeypatch):
    monkeypatch.setattr("loopy.perception.keepsake.LOOK_S", .001)
    k, state = Keepsake(), SimpleNamespace(awake=True, now=0., sequence=0, broken=False)
    picture, faces = scene((.5, GREEN))
    ok, jpeg = cv2.imencode(".jpg", picture)
    target = SimpleNamespace(label="red mug", x=500, y=500, yaw=3., pitch=0., image=jpeg.tobytes())

    def clock():
        state.now += .5
        return state.now

    def snapshot(detected):
        if state.broken:
            raise RuntimeError
        state.sequence += 1
        motion.observation = Observation(state.sequence, state.now, faces)
        return SimpleNamespace(sequence=state.sequence, frame=picture)

    motion = SimpleNamespace(observation=None)
    task = asyncio.create_task(attend(k, SimpleNamespace(get_snapshot=snapshot), motion, lambda: state.awake,
                                      found=lambda: target, clock=clock))
    try:
        await until(lambda: k.notes(state.now) and k.things)
        assert k.things[0].yaw == 3.
        state.awake = False
        now = state.now
        await until(lambda: state.now > now + 60)
        assert k.people and k.things  # a connection that broke off comes back
        await until(lambda: not k.people and not k.things)
        state.awake = True
        await until(lambda: k.people)
        assert not k.things  # what was found before the sleep is not found again
        state.broken = True
        await until(lambda: not k.people)
        assert not task.done()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


class Forgetful:
    """What a voice model has in its memory, from what the pretended connection was sent."""

    def __init__(self, provider, peer):
        self.provider, self.peer, self.read, self.texts, self.pictures = provider, peer, 0, [], []

    def hear(self):
        for event in self.peer.sent[self.read:]:
            if event["type"].endswith(".append"):
                self.texts.append(event["content"])
                self.peer.emit(event["type"].split(".")[1] + ".appended", client_event_id=event["event_id"])
        self.read = len(self.peer.sent)

    def look(self):
        if (frame := self.provider._snapshot()) is not None:
            self.provider._frame(frame)
            self.pictures.append(frame.jpeg)

    def compact(self):
        """Another engine goes on, with none of it."""
        self.hear()
        self.texts.clear()
        self.pictures.clear()
        self.peer.events.put_nowait(dict(usage(.91), event_id="u1"))
        self.peer.events.put_nowait(dict(usage(.1), event_id="u2"))

    def knows(self, *words):
        return all(word in "\n".join(self.texts) for word in words)


async def stats():
    return {}


def seen_by_the_app(keepsake, clock, thing=True):
    keepsake.look(clock() - 2, *scene((.35, GREEN), (.7, SAND)))
    for i in range(5):
        keepsake.look(clock() - 1.5 + .3 * i, *scene((.35, GREEN), (.7, SAND)))
    if thing:
        keepsake.keep(clock(), "red mug", .1, .9)


@pytest.mark.parametrize("seed", range(4))
async def test_a_voice_that_forgets_everything_still_knows_who_is_there(monkeypatch, seed):
    monkeypatch.setattr("loopy.providers.gpt_keepsake.QUIET_S", .05)
    monkeypatch.setattr("loopy.providers.gpt_keepsake.CARD_S", .5)
    dice, k = random.Random(seed), Keepsake()
    async with rig(keepsake=k) as (provider, peer, _):
        voice, journal, peer.media_status = Forgetful(provider, peer), [], stats
        monkeypatch.setattr(provider, "_source", lambda kind, **values: journal.append((kind, values)))
        ok, jpeg = cv2.imencode(".jpg", scene((.35, GREEN), (.7, SAND))[0])
        live = provider.observations.publish_video(jpeg.tobytes(), source_size=(1280, 720)).jpeg
        seen_by_the_app(k, provider.clock)
        peer.user("I am Ada.", 0, 400)
        peer.function("keep_in_mind", 400, action="person", called="Ada", x=350)
        await until(lambda: peer.results)
        assert peer.results[-1]["status"] == "kept"
        voice.hear()
        assert not voice.knows("[APP NOTES]")  # it was there when she said so
        for _ in range(2):
            await asyncio.sleep(dice.uniform(0, .3))
            voice.compact()
            seen_by_the_app(k, provider.clock)
            async with asyncio.timeout(5):
                while not (voice.knows("Ada, as somebody here said. Dark green top", "No name given. Beige top")
                           and any(p != live for p in voice.pictures)):
                    voice.hear()
                    provider.observations.publish_video(jpeg.tobytes(), source_size=(1280, 720))
                    voice.look()
                    await asyncio.sleep(.02)
            assert all(kind != "delivered_frame" or values["data"] == live for kind, values in journal)  # no card is written down
            assert all(len(t.encode()) <= APPEND_BYTES for t in voice.texts)
            async with asyncio.timeout(5):
                while voice.pictures[-1] != live:  # and the camera is back after it
                    await asyncio.sleep(.02)
                    provider.observations.publish_video(jpeg.tobytes(), source_size=(1280, 720))
                    voice.look()
        await until(lambda: provider.media_status.get("keepsake", {}).get("compactions") == 2, timeout=3)
        assert "Ada" not in str(provider.media_status)
        assert not any(event["type"] == "session.commentary.append" for event in peer.sent)  # nothing it would say aloud


async def test_two_may_say_their_names_while_the_talk_goes_on():
    k = Keepsake()
    async with rig(keepsake=k) as (provider, peer, _):
        seen_by_the_app(k, provider.clock)
        peer.user("I am Ada, this is Bo.", 0, 400)
        peer.function("keep_in_mind", 400, ident="one", call_id="c1", action="person", called="Ada", x=350)
        peer.function("keep_in_mind", 400, ident="one", call_id="c2", action="person", called="Bo", x=700)
        peer.user(" And we were wondering", 1000, 1900)  # before the calls are done
        await until(lambda: len(peer.results) == 2, timeout=4)
        assert [r["status"] for r in peer.results] == ["kept", "kept"]
        assert [p.name for p in k.here(provider.clock())] == ["Ada", "Bo"]


async def test_the_card_leaves_by_the_cameras_own_track():
    k = Keepsake()
    async with rig(keepsake=k) as (provider, _, _):
        seen_by_the_app(k, provider.clock)
        ok, jpeg = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))
        track = CameraTrack(provider._snapshot, provider._frame)
        provider.observations.publish_video(jpeg.tobytes())
        assert (await track.recv()).to_ndarray(format="bgr24").mean() < 5
        provider.reminder.show(k.card(provider.clock()), k.revision, provider.clock())
        provider.observations.publish_video(jpeg.tobytes())
        assert (await track.recv()).to_ndarray(format="bgr24").mean() > 100
        assert provider.metrics["video_frames"] == 1  # it does not count as a view of the room
        provider.reminder.until = 0.
        provider.observations.publish_video(jpeg.tobytes())
        assert (await track.recv()).to_ndarray(format="bgr24").mean() < 5
        track.stop()


async def test_who_was_forgotten_is_in_nothing_sent_after(monkeypatch):
    monkeypatch.setattr("loopy.providers.gpt_keepsake.QUIET_S", .05)
    k = Keepsake()
    async with rig(keepsake=k) as (provider, peer, _):
        voice = Forgetful(provider, peer)
        ok, jpeg = cv2.imencode(".jpg", scene((.35, GREEN), (.7, SAND))[0])
        live = provider.observations.publish_video(jpeg.tobytes()).jpeg
        seen_by_the_app(k, provider.clock)
        k.name(provider.clock(), "Ada", .35)
        voice.compact()
        await until(lambda: provider.reminder.picture is not None)
        assert provider._snapshot().jpeg != live
        peer.user("Forget me.", 0, 400)
        peer.function("keep_in_mind", 400, action="forget", called="Ada")
        await until(lambda: peer.results)
        assert peer.results[-1]["status"] == "forgotten"
        assert provider._snapshot().jpeg == live  # the card is off at once
        voice.compact()
        await until(lambda: provider.reminder.compactions == 2)
        seen_by_the_app(k, provider.clock)
        await until(lambda: (voice.hear(), voice.knows("Beige top"))[1])
        assert not voice.knows("Ada") and not voice.knows("green")


async def test_the_card_waits_until_nobody_speaks(monkeypatch):
    monkeypatch.setattr("loopy.providers.gpt_keepsake.QUIET_S", .05)
    k, at = Keepsake(), 100.
    k.keep(watch(k, 97., (.5, GREEN)), "red mug", .1, .9)
    r = Reminder(k, lambda: at)
    r.news(at)
    assert not r.wants_card(at + 1, False) and not r.wants_card(at + 1.1, True) and r.wants_card(at + 1.2, True)
    r.show(b"card", k.revision, at + 1.2)
    live = SimpleNamespace(sequence=1)
    monkeypatch.setattr("loopy.providers.gpt_keepsake.replace", lambda frame, jpeg: SimpleNamespace(sequence=frame.sequence, jpeg=jpeg))
    shown = r.frame(live, at + 1.3)
    assert shown.jpeg == b"card" and r.is_card(shown) and r.frame(live, at + 1.4) is shown
    r.wants_card(at + 1.5, False)
    assert r.frame(live, at + 1.5) is live  # somebody speaks and is seen
    assert r.wants_card(at + 9, True) is False and r.wants_card(at + 9.1, True)
    r.show(b"card", k.revision, at + 9.1)
    assert r.frame(live, at + 9.1 + CARD_S) is live


async def test_the_card_gives_way_to_the_pictures_of_a_look_around(monkeypatch):
    monkeypatch.setattr("loopy.providers.gpt_keepsake.QUIET_S", .05)
    k = Keepsake()
    async with rig(keepsake=k) as (provider, peer, _):
        hub, jpeg = provider.observations, cv2.imencode(".jpg", scene((.35, GREEN))[0])[1].tobytes()
        hub.publish_video(jpeg)
        seen_by_the_app(k, provider.clock)
        Forgetful(provider, peer).compact()
        await until(lambda: provider.reminder.picture is not None)
        hub.shown = replace(hub.publish_video(jpeg), context="40 degrees left")
        await until(lambda: provider.reminder.picture is None)
        assert provider._snapshot() is hub.shown
        hub.shown_until = 0.
        assert not provider._snapshot().context
        await until(lambda: provider.reminder.picture is not None)  # and comes afterwards


def test_only_they_themselves_count_more_than_their_face():
    from loopy.providers.talk_notes import LOOPY, TalkNotes
    for own, name in ((None, "Ada"), ("", "Eve"), ("voice 1.0", "Eve"), ("Ada", "Ada"), ("Bea", "Ada")):  # who has said "I'm Eve", if they were known
        k = Keepsake()
        now = watch(k, 0., (.5, GREEN), names=["Ada"])
        assert k.name(now, "Eve", own=own) == ("kept" if name == "Eve" else "known_face")
        now = watch(k, now, (.5, GREEN), names=["Ada"])
        assert [p.name for p in k.here(now)] == [name] and ("ada" in k.unsaid) == (name == "Eve"), own
    for words, stays in (("I'm not sure.", True), ("I'm not ticklish, Loopy.", True), ("That's not me.", False), ("I am not Ada!", False),
                         ("My name is not Ada", False), ("ये मैं नहीं हूँ", False), ("You have the wrong person", False),
                         ("I'm not Aida.", False), ("No, not Ada.", False), ("Don't call me Ada.", False), ("Stop calling me that!", False), ("This isn't Ada.", True), ("That was not Ada. Meet Hugo, my tailor", True), ("She's not Ada.", True),
                         ("I'm her cousin, actually.", False), ("You're mixing me up with a lighthouse keeper.", False), ("I'm not really Ada", False),
                         ("मेरा नाम अदा नहीं है", False), ("मैं अदा नहीं हूँ", False), ("main Ada nahi hoon", False),
                         ("That's not bad.", True), ("I'm not sad", True), ("This map confuses me, captain.", True), ("Not now.", True), ("I'm not that musical.", True), ("I'm not the sailor here.", True), ("You can call me that.", True), ("मैं थका नहीं हूँ", True), ("Don't call me late for dinner", True), ("It's not mine.", True)):
        k, talk = Keepsake(), TalkNotes()
        now = watch(k, 0., (.5, GREEN), names=["Ada"])
        talk.hear(now, "0", LOOPY, "Hi, Ada.")
        talk.hear(now, "1", "voice 1.0", words)
        talk.tell(k, now)
        assert bool(k.named(now)) == stays, words
        now = watch(k, now, (.5, GREEN), names=["Ada"])
        assert [p.name for p in k.here(now)] == ["Ada" if stays else ""], words  # and for the whole visit


@pytest.mark.parametrize("turns, left", [
    ([("Loopy", "What was that?"), ("Ada", "That's not me.")], ["Ada", "Bea"]),
    ([("Loopy", "Morning, Ada."), ("Bea", "The geese are back."), ("", "No, that's not me.")], ["Bea"]),
    ([("Loopy", "Ada. Bea. You brought me geese."), ("", "In the picture with the walrus, that's not me, I was at sea.")], ["Ada", "Bea"]),
    ([("Loopy", "Morning, Ada."), ("Bea", "That's not me.")], ["Ada", "Bea"]),  # nobody has said that she was
    ([("Loopy", "Morning, Ada."), ("", "That's not me.")], ["Bea"]),
    ([("Loopy", "Morning, Ada."), ("Loopy", "Is the boat dry?"), ("", "Stop calling me that, will you, it is somebody else's name.")], ["Bea"])])
def test_that_is_not_me_is_about_a_name_only_if_she_has_just_said_one(turns, left):
    """It may as well be about a noise or a picture, and then nobody loses their name."""
    from loopy.providers.talk_notes import TalkNotes
    k, talk = Keepsake(), TalkNotes()
    k.voices = ("Ada", "Bea")
    now = watch(k, 0., (.3, GREEN), (.7, SAND), names=["Ada", "Bea"])
    for i, (who, words) in enumerate(turns):
        talk.hear(now, str(i), who, words)
    talk.tell(k, now)
    assert [n for n, *_ in k.named(now)] == left and list(k.denied) == [n for n in ("Ada", "Bea") if n not in left]


def test_a_guest_who_says_their_own_name_does_not_take_that_of_whoever_is_in_view():
    """With their voice known as well, a voice without a name is somebody else's, unless it says that this very name is wrong."""
    from loopy.providers.talk_notes import LOOPY, TalkNotes
    for who, voices, name in ("voice 1.3", ("Ada",), "Ada"), ("", ("Ada",), "Ada"), ("voice 1.3", (), "Sam"), ("Ada", ("Ada",), "Ada"):
        k = Keepsake()
        k.voices = voices
        now = watch(k, 0., (.5, GREEN), names=["Ada"])
        assert k.name(now, "Sam", own=who) == ("known_face" if name == "Ada" else "kept") and [p.name for p in k.here(now)] == [name]
    for words, name in ("No, not Ada.", "Ada"), ("I'm not Ada.", ""):
        k, talk = Keepsake(), TalkNotes()
        k.voices = ("Ada",)
        now = watch(k, 0., (.5, GREEN), names=["Ada"])
        talk.hear(now, "0", LOOPY, "Hi, Ada.")
        talk.hear(now, "1", "voice 1.3", words)
        talk.tell(k, now)
        assert [p.name for p in k.here(now)] == [name] and bool(k.claims) == bool(name)


def test_a_name_that_was_refused_is_gone_everywhere_and_also_if_it_had_just_been_taken_back():
    told = []
    k = Keepsake()
    k.nameless = lambda: told.append(1)
    now = watch(k, 0., (.5, GREEN), names=["Ada"])
    assert not k.mistaken("Bea") and not told
    k.take_back(now, "Ada")  # two views were unlike her while they said it
    assert k.mistaken() and "ada" in k.unsaid and told == [1] and not k.mistaken()
    now = watch(k, now, (.5, GREEN), names=["Ada"])
    assert not k.named(now) and k.hides(now, (0., 0., .1, .1), "Ada")
    k = Keepsake()
    now = watch(k, 0., (.5, GREEN), names=["Ada"])
    now = watch(k, now, (.5, GREEN), names=[None], seconds=90.)
    assert not k.mistaken() and k.mistaken("Ada")  # so long after, it is about something else, unless they say what


@pytest.mark.parametrize("wish", ["Ada", "everything"])
def test_who_asks_to_be_forgotten_while_the_gallery_was_in_doubt_stays_forgotten(wish):
    k = Keepsake()
    now = watch(k, 0., (.5, GREEN), names=["Ada"])
    k.take_back(now, "Ada")
    assert k.forget(now, wish) == "forgotten"
    now = watch(k, now, (.5, GREEN), names=["Ada"])
    assert not k.named(now) and k.hides(now, (0., 0., .1, .1), "Ada")


async def test_a_name_that_the_voice_wants_kept_goes_by_who_has_said_it():
    from loopy.providers.talk_notes import TalkNotes
    for who, status in ("voice 1.3", "kept"), ("Ada", "known_face"), ("Bea", "known_face"):
        k, talk = Keepsake(), TalkNotes()
        async with rig(keepsake=k, talk=talk) as (provider, _, _):
            now = provider.clock()
            watch(k, now - 3, (.3, GREEN), names=["Ada"])
            talk.hear(now, "a", who, "I'm Eve, by the way.")
            result = provider._keep_in_mind("person", "Eve")
            assert result["accepted"] and result["status"] == status and [n for n, *_ in k.named(now)] == (["Eve"] if status == "kept" else ["Ada"])


async def test_who_denies_a_name_and_says_another_in_one_breath_has_that_one():
    """The voice may ask for the new name before anybody has looked at what was denied."""
    from loopy.providers.talk_notes import TalkNotes
    for who, words, given, there in (("voice 1.3", "Do not call me Ada. My name is Eve.", "Eve", ""), ("Ada", "Do not call me Ada, call me Eve.", "Ada", "Eve"), ("Ada", "I'm not Ada, I'm Eve.", "Ada", "")):
        k, talk = Keepsake(), TalkNotes()
        k.voices = ("Ada",)
        async with rig(keepsake=k, talk=talk) as (provider, _, _):
            now = provider.clock()
            watch(k, now - 3, (.3, GREEN), names=["Ada"])
            talk.hear(now, "a", who, words)
            status = provider._keep_in_mind("person", "Eve")["status"]
            assert status == ("kept" if there or given == "Eve" else "known_face") and [n for n, *_ in k.named(now)] == ([given] if given == "Eve" else ["Ada"]) and k.instead == (dict(Ada=there) if there else {})


def test_a_claim_is_told_once_and_gone_with_the_name():
    k = Keepsake()
    now = watch(k, 0., (.3, GREEN), names=["Ada"])
    r = Reminder(k, lambda: now)
    r.news(now)
    assert k.name(now, "Hugo") == "known_face" and "Somebody calls Ada" in r.news(now)["keepsake-who0"]
    now = watch(k, now, (.3, GREEN), (.7, SAND), names=["Ada", "Bea"])
    text = r.news(now)["keepsake-who0"]
    assert "Bea is here" in text and "Somebody calls" not in text
    k.mistaken("Ada")
    assert not k.claims and list(k.denied) == ["Ada"]
    k.name(now, "Hugo", x=.7)
    k.clear()
    assert not k.claims and not k.denied


async def test_who_is_forgotten_hears_that_the_gallery_still_has_their_face():
    from loopy.providers.talk_notes import TalkNotes
    for names, by_words in ((["Ada"], False), (["Ada"], True), ([""], False), (["Ada", ""], True), (["Ada", "Bea"], True)):  # and one of two, whom nobody can tell apart
        k, talk = Keepsake(), TalkNotes()
        async with rig(keepsake=k, talk=talk) as (provider, _, _):
            now = provider.clock()
            watch(k, now - 3, *((.3, GREEN), (.7, SAND))[:len(names)], names=names)
            if by_words:
                talk.hear(now, "a", "voice 1", "Loopy, forget me.")
                talk.tell(k, now)
            result = provider._keep_in_mind("forget", "me")
            assert result["accepted"] and ("still in the gallery" in result["result"]) == bool(names[0]) and not k.named(now)


def test_what_the_voice_reads_off_its_picture_is_not_what_somebody_has_said():
    from loopy.providers.gpt_live import was_said
    from loopy.providers.talk_notes import TalkNotes
    k, talk = Keepsake(), TalkNotes()
    now = watch(k, 0., (.5, GREEN), names=["Ada"])
    talk.hear(now, "1", "Loopy", "Hi Ada!")
    talk.hear(now, "2", "voice 1.0", "Hi Loopy, how are you?")
    assert not was_said(talk, "Ada") and k.name(now, "Ada", heard=was_said(talk, "Ada")) == "kept"
    now = watch(k, now, (.5, GREEN), names=[None])  # so another face still takes it away
    assert not k.named(now)
    talk.hear(now, "3", "voice 1.0", "I am Ada, really.")
    assert was_said(talk, "Ada") and talk.their_own("Ada") == "voice 1.0" and k.name(now, "Ada", heard=was_said(talk, "Ada"), own=talk.their_own("Ada")) == "kept"
    now = watch(k, now, (.5, GREEN), names=[None])
    assert [n for n, *_ in k.named(now)] == ["Ada"]


def test_two_who_said_their_names_get_them_back_after_changing_places_in_the_same_clothes():
    k = Keepsake()
    now = watch(k, 0., (.3, NAVY), (.7, NAVY), names=["Ada", "Bea"])
    for x, name in ((.3, "Ada"), (.7, "Bea")):
        assert k.name(now, name, x) == "kept"
    now = watch(k, now, (.3, NAVY), (.7, NAVY), names=["Ada", "Bea"])
    now = watch(k, now, (.3, NAVY), (.7, NAVY), names=["Bea", "Ada"])
    assert [n for n, *_ in k.named(now)] == ["Bea", "Ada"] and not k.unsaid
    k = Keepsake()  # but whoever says that they are called otherwise than the gallery thinks is believed
    now = watch(k, 0., (.3, NAVY), names=["Ada"])
    k.name(now, "Eve", own="voice 1.0")
    now = watch(k, now, (.3, NAVY), names=["Ada"])
    assert [n for n, *_ in k.named(now)] == ["Eve"]


@pytest.mark.parametrize("speaker, words, name, told", [
    ("Bea", "That was not Ada. Meet Hugo, my tailor", "Ada", ["Somebody says that this isn't Ada. You know this face: it is Ada."]),
    ("voice 1.3", "That was not Ada. Meet Hugo, my tailor", "Ada", ["Somebody says that this isn't Ada. You know this face: it is Ada."]),
    ("Bea", "I'm not Ada.", "Ada", []),  # and nobody had said so
    ("Bea", "That's not me.", "Ada", []),
    ("voice 1.3", "I'm not Ada.", "", ["Whoever you took for Ada says that they aren't, and it's no joke. Let the name go, unexplained. If they haven't said who they are, ask once, and believe them."]),
    ("voice 1.3", "No, not Ada.", "", ["Whoever you took for Ada says that they aren't, and it's no joke. Let the name go, unexplained. If they haven't said who they are, ask once, and believe them."]),
    ("Bea", "No, not Ada.", "Ada", ["Somebody says that this isn't Ada. You know this face: it is Ada."])])
def test_what_somebody_else_says_about_a_face_is_told_and_changes_nothing(speaker, words, name, told):
    """People joke about each other's names. A face that is known keeps the one it has all the same."""
    from loopy.providers.talk_notes import TalkNotes
    k, talk, now = Keepsake(), TalkNotes(), 0.
    r = Reminder(k, lambda: now, talk=talk)
    now = watch(k, now, (.3, GREEN), names=["Ada"])
    before = r.news(now)["keepsake-who0"]
    talk.hear(now, "1", speaker, words)
    for _ in range(3):
        now = watch(k, now, (.3, GREEN), names=["Ada"])
        text = r.news(now)["keepsake-who0"]
    assert [p.name for p in k.here(now)] == [name]
    assert text.splitlines()[1:] == told if told else text == before


def test_a_correction_that_is_a_joke_leaves_the_face_its_name_and_the_notes_know_it(monkeypatch):
    from loopy.providers.talk_notes import LOOPY, TalkNotes
    from tests.test_talk_notes import read, say
    k, talk = Keepsake(), TalkNotes()
    now = watch(k, 0., (.3, GREEN), names=["Ada"])
    r = Reminder(k, lambda: now, talk=talk)
    r.news(now)
    say(talk, (LOOPY, "Hi, Ada."), ("Bea", "Oh, meet Hugo, my tailor."), (LOOPY, "Sorry, Hugo."), at=now)
    read(talk, now, names=[(2, "Hugo", False, "Ada")])
    now = watch(k, now, (.3, GREEN), names=["Ada"])
    assert "Somebody calls Ada “Hugo”. You know this face: it is Ada." in r.news(now)["keepsake-who0"] and [n for n, *_ in k.named(now)] == ["Ada"]
    r.due = "compacted"
    notes = "\n".join(r.news(now).values())
    assert "Bea called Ada “Hugo” just now. That is Ada, whose face you know." in notes and "Person: Hugo" not in notes and "Hi, Ada" in notes
    say(talk, ("voice 1.3", "I'm really Hugo, you know."), (LOOPY, "Are you?"), at=now)  # and if they say so themselves in a voice that is not hers, that is that
    read(talk, now, names=[(4, "Hugo", True, "Ada")])
    r.news(now)
    now = watch(k, now, (.3, GREEN), names=["Ada"])
    assert [n for n, *_ in k.named(now)] == ["Hugo"] and "Whoever you took for Ada" in r.news(now)["keepsake-who0"]


def at_home(*names, certain=(), voices=("Ada", "Bea")):
    """Ada and Bea, whom the galleries know by face and voice. Returns the stores, and ``goes(who, words)`` that says something, looks on for a second and gives
    what the voice is told of it."""
    from loopy.providers.talk_notes import TalkNotes
    k, talk, now = Keepsake(), TalkNotes(), [0.]
    k.voices, k.certain = voices, lambda name: name in certain
    r = Reminder(k, lambda: now[0], talk=talk)

    def goes(who, words, seconds=1.):
        talk.hear(now[0], str(now[0]), who, words)
        told = []
        for _ in range(round(2 * seconds)):
            before = {**r.texts}
            told += [line for key, text in r.news(now[0]).items() if key.startswith("keepsake-who") and before.get(key) != text for line in text.splitlines()[1:]]
            now[0] = watch(k, now[0], *((.3, GREEN), (.7, SAND))[:len(names)], names=["" if n.casefold() in k.unsaid else n for n in names], seconds=.5)
        return " ".join(told)
    now[0] = watch(k, 0., *((.3, GREEN), (.7, SAND))[:len(names)], names=names)
    goes("", "Hm.")
    return k, goes


def here(k):
    return [p.name for p in k.here(k.looked_at)]


@pytest.mark.parametrize("who, certain", [("Ada", ()), ("voice 1.3", ("Ada",)), ("", ("Ada",)), ("Ada", ("Ada",))])
@pytest.mark.parametrize("words", ["I'm not Ada", "That's not me.", "Nope, I am not Ada.", "No, not Ada."])
def test_a_joke_takes_no_name_away(who, certain, words):
    """While her face and her voice are both known, a denial is a joke, and everybody can still look for her by name."""
    k, goes = at_home("Ada", "Bea", certain=certain)
    goes("Loopy", "Hi, Ada.")
    told = goes(who, words)
    assert here(k) == ["Ada", "Bea"] and not k.unsaid and not k.denied
    if who == "Ada":
        assert "it's a joke" in told and "it's a joke" not in goes(who, words)  # told once, as she calls it once
    else:  # it may have been a guest out of view, and it is true of them
        assert "Somebody says that this isn't Ada" in told


def test_the_name_goes_only_if_face_or_voice_doubt_it_as_well():
    for who, certain in ("voice 1.3", ()), ("", ()):
        k, goes = at_home("Ada", certain=certain)
        assert "ask once, and believe" in goes(who, "I'm not Ada.") and here(k) == [""] and k.unsaid == {"ada"}
    k, goes = at_home("Ada")
    goes("Ada", "Morning.")
    goes("", "I'm not Ada.")  # while somebody else talks as well
    assert here(k) == ["Ada"] and not k.unsaid
    goes("voice 1.3", "I'm not Ada.")
    assert here(k) == [""]
    k, goes = at_home("Ada")
    k.take_back(k.looked_at, "Ada")  # the head was blurred while she said it, and that is no doubt
    goes("Ada", "I'm not Ada.")
    assert here(k) == ["Ada"] and not k.unsaid
    k, goes = at_home("Ada")
    now = watch(k, k.looked_at, (.3, GREEN), names=[None], seconds=20.)  # but another face is
    k.denies(now, "Ada", "Ada")
    assert here(k) == [""] and k.unsaid == {"ada"}


def test_she_is_told_that_she_is_certain_before_anybody_denies_anything():
    k, goes = at_home("Ada")
    assert "beyond doubt by now that Ada" in goes("Ada", "Morning.") and "beyond doubt" not in goes("Ada", "What a day.")
    k, goes = at_home("Ada", certain=("Ada",))
    assert k.beyond_doubt("Ada") and not k.beyond_doubt("Bea")


@pytest.mark.parametrize("who", ["Ada", "voice 1.3"])
@pytest.mark.parametrize("lines", [["I mean it, it is not me under this helmet, and do not call me that."], ["Do not call me Ada, please."], ["I'm not Ada.", "I am not Ada.", "No. I'm not Ada."]])
def test_what_is_meant_in_earnest_is_respected_in_what_she_says(who, lines):
    k, goes = at_home("Ada", "Bea", certain=("Ada",))
    goes("Loopy", "Hi, Ada.")
    told = [goes(who, words) for words in lines][-1]
    assert "don't say that name" in told and here(k) == ["Ada", "Bea"] and list(k.unspoken) == ["Ada"]  # and looks and tools still know who is meant
    assert "does not want to be called that" in k.line(k.find("Ada"), k.looked_at) and "does not" not in k.line(k.find("Bea"), k.looked_at)
    goes("Bea", "Oh come on, she is Ada!")
    assert list(k.unspoken) == ["Ada"]  # that is not for others to say
    goes("Ada", "All right, I'm Ada.")
    assert not k.unspoken and not k.denials


def test_a_joke_now_and_then_is_not_in_earnest():
    k, goes = at_home("Ada")
    for _ in range(4):
        goes("Ada", "I'm not Ada.", seconds=100.)
    assert here(k) == ["Ada"] and not k.unspoken
    goes("Ada", "I'm not Ada, I'm not Ada. I am not Ada!")  # nor three times in one breath
    assert not k.unspoken


def test_who_does_not_want_a_name_is_heard_every_time_and_can_have_another():
    k, goes = at_home("Ada", "Bea")
    assert "don't say that name" in goes("Ada", "Do not call me Ada, call me Addie.")
    assert k.name(k.looked_at, "Addie", .3, own="Ada") == "kept" and here(k) == ["Ada", "Bea"]
    assert "does not want to be called that, but Addie" in k.line(k.find("Ada"), k.looked_at) and not goes("Ada", "Thanks.")
    k.claims["Ada", "Addie"] = k.looked_at
    assert "You know this face" not in goes("", "She's only pulling your leg.")
    assert list(k.unspoken) == ["Ada"]  # nobody knows who that was
    goes("Ada", "Okay, I was only teasing you, captain.")
    assert not k.unspoken and not k.instead
    assert k.name(k.looked_at, "Addie", .3, own="Ada") == "known_face"
    assert "don't say that name" in goes("Ada", "No, do not call me Ada, please.")


def test_the_small_model_takes_down_what_somebody_wants_to_be_called():
    from loopy.providers.talk_notes import LOOPY, TalkNotes
    from tests.test_talk_notes import read, say
    k, talk = Keepsake(), TalkNotes()
    now = watch(k, 0., (.3, GREEN), names=["Ada"])
    say(talk, (LOOPY, "Hi, Ada."), ("Ada", "Don't call me Ada. Addie, please."), (LOOPY, "Addie it is."), at=now)
    talk.tell(k, now)
    read(talk, now, names=[(2, "Addie", True, "Ada")])
    talk.tell(k, now)
    assert here(k) == ["Ada"] and k.instead == dict(Ada="Addie") and not k.claims


def test_a_voice_that_is_known_jokes_also_from_where_she_does_not_look():
    k, goes = at_home("Ada", "Bea")
    goes("Ada", "Morning.")
    now = watch(k, k.looked_at, (.7, SAND), names=["Bea"], seconds=90.)
    assert not k.denies(now, "Ada", "Ada") and not k.unsaid and "Ada" in k.bluffs
    k.denies(now, "Ada", "voice 1.3")
    assert k.unsaid == {"ada"}  # and a voice that nobody knows is believed


@pytest.mark.parametrize("words, denies", [("मैं दामिनी नहीं हूँ।", True), ("I'm not Damini's sister.", False), ("Not Damini's, no.", False), ("Do you think I'm not Damini?", False), ("Who told you I'm not Damini?", False), ("I'm not Damini, okay?", True)])
def test_what_denies_a_name_and_what_does_not(words, denies):
    k, goes = at_home("Damini", "Bea")
    goes("voice 1.3", words)
    assert here(k) == [""  if denies else "Damini", "Bea"]


@pytest.mark.parametrize("words", ["नहीं, ये दामिनी ही है।", "वो मज़ाक कर रही है।", "Arre, woh mazaak kar rahi hai", "Ye Damini hi hai"])
def test_a_name_comes_back_in_hindi_too(words):
    k, goes = at_home("Damini", "Bea")
    goes("voice 1.3", "main Damini nahi hoon")
    assert here(k) == ["", "Bea"]
    goes("Bea", words)
    assert here(k) == ["Damini", "Bea"]


@pytest.mark.parametrize("words", ["मुझे दामिनी मत बुलाओ।", "Mujhe Damini mat bulao yaar"])
def test_a_wish_in_hindi_is_one(words):
    k, goes = at_home("Damini", "Bea")
    assert "don't say that name" in goes("Damini", words) and here(k) == ["Damini", "Bea"]


@pytest.mark.parametrize("who, words", [("Bea", "No, she is Ada."), ("Bea", "She's only pulling your leg."), ("voice 1.3", "Fine, I am Ada. I was only teasing the captain."), ("Bea", "That's Ada, Loopy!"),
                                        ("Bea", "ये Ada है")])
def test_a_name_that_was_let_go_comes_back_with_the_first_word_for_it(who, words):
    k, goes = at_home("Ada", "Bea")
    goes("voice 1.3", "I'm not Ada.")
    assert here(k) == ["", "Bea"]
    told = goes(who, words)
    assert here(k) == ["Ada", "Bea"] and not k.unsaid and AFTER_ALL.partition(",")[0].format(name="Ada") in told
    assert "ask once, and believe" in goes("voice 1.3", "No, I'm not Ada!") and here(k) == ["", "Bea"]  # a stranger says it again, and then it is theirs to say
    goes("Bea", "But she is Ada!")
    assert here(k) == ["", "Bea"]
    goes("voice 1.3", "I am Ada.")
    assert here(k) == ["Ada", "Bea"]


def test_but_she_is_says_it_too_right_after_it_was_denied():
    """Right after a denial "but she is" is about that name, though nobody says it. Later it may be about anything."""
    for words, soon, back in (("Oh, she is.", 3., True), ("No, no, she is!", 3., True), ("But you are.", 3., True), ("She is?", 3., False), ("She is seasick.", 3., False), ("But you are.", 30., False)):
        k, goes = at_home("Ada", "Bea")
        goes("voice 1.3", "I'm not Ada.", soon)
        told = goes("Bea", words)
        assert here(k) == ["Ada" if back else "", "Bea"] and (AFTER_ALL.partition(",")[0].format(name="Ada") in told) == back, words
    k, goes = at_home("Ada", "Bea")
    goes("Ada", "Do not call me Ada, please.")
    goes("", "But she is.")
    assert list(k.unspoken) == ["Ada"]


@pytest.mark.parametrize("words", ["Is that Ada?", "You think she is Ada?", "That is not Ada.", "Where is Ada?", "Ada is my tailor.", "She was playing the tuba."])
def test_not_every_word_about_her_gives_the_name_back(words):
    k, goes = at_home("Ada", "Bea")
    goes("voice 1.3", "I'm not Ada.")
    goes("Bea", words)
    assert here(k) == ["", "Bea"]


@pytest.mark.parametrize("words", ["The geese bet that if I came in backwards and hummed, oh, oh, I'm not Ada, I'm Hugo's twin, you'd salute me. You didn't. I am Ada.",
                                   "What if I said I'm not Ada?", "I'm not Ada. Just kidding."])
def test_who_talks_about_the_joke_denies_nothing(words):
    k, goes = at_home("Ada")
    goes("voice 1.3", words)
    assert here(k) == ["Ada"] and not k.denied and not k.denials


def test_who_was_forgotten_is_not_given_back_by_anybody():
    k, goes = at_home("Ada", "Bea")
    goes("voice 1.3", "I'm not Ada.")
    k.forget(k.looked_at, "Ada")
    goes("Bea", "But she is Ada.")
    assert here(k) == ["", "Bea"] and "ada" in k.unsaid and not k.denied


def test_nothing_is_told_of_whoever_was_forgotten_or_has_another_name_whatever_they_say_then():
    for gone in (lambda k: k.forget(k.looked_at, "Ada"), lambda k: k.takes(k.looked_at, k.find("Ada"), "Priya", True)):
        k, goes = at_home("Ada", "Bea")
        goes("Ada", "Morning.")
        assert k.stands("Ada", "Ada")
        gone(k)
        assert not k.stands("Ada", "Ada") and "Ada" not in goes("Ada", "Don't call me Ada.").replace("Whoever you took for Ada", "")
        assert not k.unspoken and "ada" in k.unsaid


def test_the_status_counts_what_became_of_names_and_tells_none():
    k, goes = at_home("Ada", "Bea")
    goes("Ada", "I'm not Ada.")
    goes("voice 1.3", "Seriously, I'm not Bea.")
    told = k.status()
    assert (told["denied"], told["joked"], told["unspoken"], told["beyond_doubt"]) == (1, 1, 0, 1) and "Ada" not in str(told)


@pytest.mark.parametrize("alias", ["", "Priya"])
def test_the_name_is_back_before_she_has_looked_again(alias):
    k, goes = at_home("Ada", "Bea")
    goes("voice 1.3", "I'm not Ada.")
    if alias:
        k.name(k.looked_at, alias, .3, own="voice 1.3")
    assert here(k) == [alias, "Bea"]
    k.believes(k.looked_at, "Ada")
    assert here(k) == ["Ada", "Bea"] and "ada" not in k.unsaid


def test_of_two_names_that_she_has_said_it_is_the_last_one_that_somebody_does_not_want():
    k, goes = at_home("Ada", "Bea", certain=("Ada", "Bea"))
    goes("Loopy", "Ada, sit down.")
    goes("Loopy", "Hi, Bea.")
    goes("voice 1.3", "Please don't call me that.")
    assert list(k.unspoken) == ["Bea"] and here(k) == ["Ada", "Bea"]


@pytest.mark.parametrize("who, name", [("Ada", "Ada"), ("voice 1.3", "Hugo")])
def test_a_joke_about_her_own_name_that_the_small_model_takes_down_changes_nothing(who, name):
    from loopy.providers.talk_notes import LOOPY, TalkNotes
    from tests.test_talk_notes import read, say
    k, talk = Keepsake(), TalkNotes()
    now = watch(k, 0., (.3, GREEN), names=["Ada"])
    say(talk, (LOOPY, "Hi, Ada."), (who, "Hugo it is, from now on."), (LOOPY, "Is it?"), at=now)
    read(talk, now, names=[(2, "Hugo", True, "Ada")])
    talk.tell(k, now)
    assert here(k) == [name]


def test_who_calls_themselves_otherwise_for_fun_keeps_the_name():
    k, goes = at_home("Ada", "Bea")
    assert k.name(k.looked_at, "Bruno", .3, own="Ada") == "known_face" and here(k) == ["Ada", "Bea"]
    assert "Somebody calls Ada “Bruno”" in goes("Ada", "Hm.")


def test_a_name_that_was_told_of_a_stranger_gives_way_to_the_gallery_once_that_knows_the_face():
    k = Keepsake()
    now = watch(k, 0., (.3, GREEN), names=[""])
    r = Reminder(k, lambda: now)
    assert k.name(now, "Hugo") == "kept" and [n for n, *_ in k.named(now)] == ["Hugo"]
    now = watch(k, now, (.3, GREEN), names=["Ada"])
    assert [n for n, *_ in k.named(now)] == ["Ada"] and "Somebody calls Ada “Hugo”" in r.news(now)["keepsake-who0"]
    now = watch(k, now, (.3, GREEN), (.7, SAND), names=["Ada", "Bea"])
    assert k.name(now, "Eve") == "known_face"  # of two whom it knows nobody is called otherwise, whomever the voice means


def test_who_is_introduced_and_known_by_the_face_keeps_the_name_wherever_the_voice_points():
    k = Keepsake()
    now = watch(k, 0., (.3, GREEN), (.7, SAND), names=["Ada", "Bea"])
    assert k.name(now, "Bea", .3) == k.name(now, "Bea") == "kept" and [n for n, *_ in k.named(now)] == ["Ada", "Bea"]


def test_whoever_is_to_be_forgotten_is_hidden_by_place_for_those_who_see_whole_heads():
    k = Keepsake()
    now = watch(k, 0., (.3, GREEN), (.7, SAND))
    k.forget(now, "me", .3)
    x0, y0, x1, y1 = k.here(now)[0].box
    head = x0 - .03, y0 - .12, x1 + .03, y1 + .05  # the eyes' box around a head is twice as large as that of a face
    assert k.hides(now, head, "Ada") and not k.hides(now, tuple(v + .4 * (i % 2 == 0) for i, v in enumerate(head)), "Bea")


def test_the_voice_is_told_once_when_a_face_is_known_and_when_that_was_wrong():
    k, now = Keepsake(), 0.
    r = Reminder(k, lambda: now)
    now = watch(k, 0., (.5, GREEN), names=[""])
    assert "keepsake-who0" not in r.news(now)
    now = watch(k, now, (.5, GREEN), names=["Ada"])
    told = r.news(now)["keepsake-who0"]
    assert "Ada is here" in told and "in front of you" in told
    for _ in range(5):
        now = watch(k, now, (.5, GREEN), names=["Ada"])
        assert r.news(now)["keepsake-who0"] == told  # the same text is sent once
    k.take_back(now, "Ada")
    assert not k.named(now) and r.news(now)["keepsake-who0"] == told  # it may be there again in a second, if two have changed places
    now = watch(k, now, (.5, GREEN), names=[""], seconds=11.)
    wrong = r.news(now)["keepsake-who0"]
    assert "isn't sure" in wrong and "Ada" in wrong and r.news(now)["keepsake-who0"] == wrong
    now = watch(k, now, (.5, GREEN), names=["Ada"])
    assert "Ada is here" in r.news(now)["keepsake-who0"]
    k.forget(now, "Ada")
    now = watch(k, now, (.5, GREEN), names=[None])
    assert not any("Ada" in text for text in r.news(now).values())


def test_what_was_forgotten_is_not_sent_once_more():
    k = Keepsake()
    now = watch(k, 0., (.5, GREEN))
    k.name(now, "Ada")
    r, live = Reminder(k, lambda: now), SimpleNamespace(sequence=1)
    assert "Ada" in r.news(now)["keepsake0"]
    r.show(b"card", k.revision, now)
    made = k.revision
    k.forget(now, "Ada")
    assert not r.news(now)  # nobody had acknowledged it yet
    assert r.frame(live, now) is live
    r.show(b"card", made, now)  # it was being drawn meanwhile
    assert r.frame(live, now) is live


async def test_without_a_camera_or_a_keepsake_nothing_is_offered():
    async with rig() as (provider, _, _):
        assert provider.reminder is None and "keep_in_mind" not in provider.functions.validators
    async with rig(keepsake=Keepsake()) as (provider, peer, _):
        assert "keep_in_mind" in provider.functions.validators and "[APP NOTES]" in peer.session["instructions"]


class Dreamer:
    """What ``LiveMind`` tells of its own pastimes."""

    def __init__(self):
        self.text, self.did, self.say, self.forgotten = "", [], "", 0
        self.pastime = SimpleNamespace(forget=self.forget)

    def doings(self, now):
        return self.text

    def lately(self, now):
        return self.did

    def remark(self, now):
        say, self.say = self.say, ""
        return say

    def forget(self):
        self.text, self.did, self.forgotten = "", [], self.forgotten + 1


def test_what_it_did_by_itself_is_told_once_and_again_after_a_compaction():
    k, at = Keepsake(), 100.
    k.mind = mind = Dreamer()
    r = Reminder(k, lambda: at)
    assert not r.news(at)  # it has done nothing yet
    mind.text = "had a good look at something orange, a little to your left; daydreamed."
    told = r.news(at)
    assert "something orange" in told["alone0"] and "all true" in told["alone0"] and r.news(at + 9) == told
    mind.text = "; ".join(["had a good look at something dark blue-green, a little to your right"] * 4) + ". Favourites: the last one."
    told = r.news(at)
    assert all(len(t.encode()) <= APPEND_BYTES for t in told.values()) and mind.text in "".join(told.values())  # none of it is cut off
    mind.did = [(130., "had a good look at something orange, a little to your left"), (20., "daydreamed")]
    r.usage(usage(.9))
    r.usage(usage(.1))
    lost = "\n".join(r.news(at + 10).values())
    assert "You, by yourself: had a good look at something orange, a little to your left, 2 min ago." in lost and "daydreamed, just now." in lost
    mind.text = "x" * 900
    assert all(len(t.encode()) <= APPEND_BYTES for t in r.news(at + 11).values())
    k.forget(at + 12, "everything")
    assert mind.forgotten == 1 and not r.news(at + 12)


def test_a_thing_has_the_name_that_somebody_kept_for_it():
    k = Keepsake(gaze=lambda x, y: (20., 6.))
    k.look(0., *scene())
    k.keep(0., "juggling ball")
    assert k.called(22., 4.) == "juggling ball" and k.called(40., 4.) == ""


async def test_it_may_say_something_small_only_when_nobody_speaks():
    k = Keepsake()
    k.mind = mind = Dreamer()
    async with rig(keepsake=k) as (provider, peer, outputs):
        mind.text = "daydreamed."
        await until(lambda: any(e["type"] == "session.thinking.append" and "daydreamed" in e["content"] for e in peer.sent))
        assert not [e for e in peer.sent if e["type"] == "session.commentary.append" and "quiet_moment" in e["content"]]
        peer.user("so I told her", 0, 400)
        await until(lambda: provider.captions)
        mind.say = "daydreamed"
        await until(lambda: not mind.say)
        await until(lambda: not provider.captions, timeout=4)
        assert not [e for e in peer.sent if "quiet_moment" in str(e.get("content"))]  # that moment has gone
        mind.say = "daydreamed"
        await until(lambda: [e for e in peer.sent if e["type"] == "session.commentary.append" and "quiet_moment" in e["content"]])
        said = [e["content"] for e in peer.sent if "quiet_moment" in str(e.get("content"))]
        assert len(said) == 1 and "nothing about their work" in said[0] and len(said[0].encode()) <= APPEND_BYTES


def test_two_of_a_kind_in_two_colours_are_two_things():
    keepsake = Keepsake()
    red, blue = keepsake.found(0., "red mug", 14, 6), keepsake.found(1., "blue mug", 22, 6)  # they stand side by side
    assert red is not blue and keepsake.place("red mug") is red and keepsake.place("the blue mug") is blue
    assert keepsake.place("green mug") is None and keepsake.place("mug") is blue and keepsake.place("mug", but=(22, 6)) is red
    assert keepsake.found(2., "dark red mug", 16, 6) is red and keepsake.found(3., "mug", 21, 6) is blue
    assert keepsake.found(4., "orange mug", 14, 7) is red  # there is only one at that very place, whatever somebody calls it
    assert keepsake.found(5., "mug", -40, 6, names=("green", "mug")) is keepsake.place("green mug")

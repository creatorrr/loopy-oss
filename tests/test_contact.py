"""When somebody looks into Loopy's eyes, as made-up chances and drawn faces say it."""

from types import SimpleNamespace

import numpy as np
import pytest

from loopy.perception.contact import BEGINS, ENDS, LOST_S, MEETS_S, PARTS_S, Contact
from loopy.perception.watching import Crowd
from loopy.perception.watching_worker import LEFT_EYE, RIGHT_EYE, Gaze, looked, opened
from tests.test_watching import CAMERA, person, watch

HZ = 13


def told(*parts):
    """[(when, seconds of contact)] for rows of (seconds, chance)."""
    contact, out, at = Contact(), [], 100.
    for seconds, chance in parts:
        for _ in range(round(seconds * HZ)):
            at += 1 / HZ
            out.append((round(at - 100, 2), contact(at, chance)))
    return out


def test_contact_is_known_within_half_a_second_and_counts_from_about_when_it_began():
    rows = told((2., .05), (3., .95))
    first = next(row for row in rows if row[1])
    assert 2. + MEETS_S <= first[0] < 2.5 and MEETS_S <= first[1] < first[0] - 2.
    assert rows[-1][1] == pytest.approx(3., abs=.35) and all(seconds == 0. for at, seconds in rows if at < 2)


def test_a_glance_is_no_contact_and_a_blink_does_not_end_it():
    assert not any(seconds for _, seconds in told((1., .05), (.2, .95), (1., .05)))
    rows = told((2., .95), (.3, .02), (2., .95))
    assert min(seconds for at, seconds in rows if at > .6) > 0 and rows[-1][1] > 4
    ended = told((2., .95), (3., .02))
    assert ended[-1][1] == 0. and next(at for at, seconds in ended if at > 2 and not seconds) < 2. + PARTS_S + .4


def test_it_does_not_flicker_when_the_chance_is_about_a_half():
    rng = np.random.default_rng(0)
    chances = np.clip(.5 + .25 * rng.standard_normal(600), 0, 1)
    contact = Contact()
    on = [bool(contact(k / HZ, float(p))) for k, p in enumerate(chances)]
    assert np.abs(np.diff(on)).sum() < 6


def test_without_a_chance_nobody_knows_but_not_at_once():
    rows = told((1., None), (2., .95), (LOST_S - .1, None), (1., None))
    assert rows[0][1] is None and rows[-1][1] is None
    assert next(seconds for at, seconds in rows if at > 3.2) > 1.5  # a hand before the face for a moment


def test_every_person_has_a_contact_of_their_own_and_none_without_the_network():
    def two(t):
        here, there = person(bearing=-12), person(bearing=14)
        here["faces"][0].append(.97)
        there["faces"][0].append(.02)
        return dict(faces=here["faces"] + there["faces"], bodies=[], hands=[])

    _, rows = watch(two, 2., Crowd(CAMERA))
    met = {round(p.bearing) > 0: p.contact for p in rows[-1]}
    assert met[False] == pytest.approx(2., abs=.4) and met[True] == 0.
    _, rows = watch(lambda t: person(), 1.)
    assert rows[-1][0].contact is None


@pytest.mark.parametrize("yaw, down, met", [(-15, 0, False), (-8, 0, True), (0, 0, True), (8, 0, True), (15, 0, False), (0, 30, False)])
def test_eyes_under_a_head_that_points_past_her_look_past_her_too(yaw, down, met):
    """The network took eyes on a screen beside her for eyes on her, ten seconds at a time, and then their turning to her was no news."""
    def look(t):
        seen = person(angles=(0, down, yaw), distance=.75)
        seen["faces"][0].append(.93)
        return seen

    _, rows = watch(look, 3., Crowd(CAMERA))
    assert (rows[-1][0].contact > 2.) == met


def test_a_face_is_cut_out_level_with_its_eyes_in_one_place_however_it_is_tilted():
    gaze = Gaze.__new__(Gaze)
    for angles, bearing in (((0, 0, 0), 0), ((25, 0, 0), 10), ((-30, 5, 10), -15)):
        row = person(bearing=bearing, distance=.7, angles=angles)["faces"][0]
        frame = np.zeros((720, 1280, 3), np.uint8)
        marks = np.array(row[5])
        for eye, colour in ((RIGHT_EYE, 1), (LEFT_EYE, 2)):
            x, y = marks[eye].mean(0) * (1280, 720)
            frame[round(y) - 4:round(y) + 5, round(x) - 4:round(x) + 5, colour] = 255
        eyes = [marks[eye].mean(0) * (1280, 720) for eye in (RIGHT_EYE, LEFT_EYE)]
        face = gaze.cut(frame, *eyes)
        right, left = (np.argwhere(face[..., colour] > 128).mean(0)[::-1] for colour in (1, 2))
        assert abs(right[1] - left[1]) < 3 and (right[0] + left[0]) / 2 == pytest.approx(112, abs=2)
        assert left[0] - right[0] == pytest.approx(224 / Gaze.WIDE, rel=.06)
    far = np.array(person(distance=4.)["faces"][0][5])
    assert gaze.cut(frame, *(far[eye].mean(0) * (1280, 720) for eye in (RIGHT_EYE, LEFT_EYE))) is None  # too far away to see where they look


def test_only_the_nearest_faces_are_asked_about_and_the_rest_are_not_known():
    gaze = Gaze.__new__(Gaze)
    gaze.chance = lambda face, lids: .9
    faces = [person(bearing=b, distance=d)["faces"][0] for b, d in ((-20, 1.1), (0, .6), (20, .8))] + [person(marks=False)["faces"][0]]
    gaze.look(np.zeros((720, 1280, 3), np.uint8), faces)
    assert [row[7] for row in faces] == [None, .9, .9, None]


def test_lowered_lids_make_it_less_likely():
    gaze = Gaze.__new__(Gaze)
    gaze.net = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="x")], run=lambda *_: [np.array([[2.5, -2.5]])])
    wide, low = (gaze.chance(np.zeros((224, 224, 3), np.uint8), lids) for lids in (.25, .1))
    assert wide > BEGINS and low < ENDS
    eye = np.array([(0, 0), (30, 0), (10, 4), (20, 4), (10, -3), (20, -3)])
    assert opened(eye) == pytest.approx(7 / 30)


def test_a_network_that_fails_costs_nothing_but_the_gaze():
    gaze, faces = Gaze.__new__(Gaze), person(distance=.6)["faces"]
    gaze.chance = lambda *_: 1 / 0
    assert looked(gaze, np.zeros((720, 1280, 3), np.uint8), faces) is None and len(faces[0]) == 7
    _, rows = watch(lambda t: dict(faces=faces, bodies=[], hands=[]), .5)
    assert rows[-1][0].contact is None

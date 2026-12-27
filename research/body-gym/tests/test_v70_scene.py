"""Scenes must never leak the future, must agree across siblings up to where they part, and must show what they say."""

import copy
import json
import math
import shutil
from dataclasses import replace

import cv2
import numpy as np
import pytest
from body_gym.v70 import arena, people, perceived, situation, stage
from body_gym.v70.contract import (
    DELAYS,
    HZ,
    MAX_TRACKS,
    Actor,
    Directive,
    Music,
    Situation,
    Sound,
    Speech,
    split_of,
)
from body_gym.v70.contract import situation as read_situation
from body_gym.v70.plant import Plant

from loopy.contracts.performance import read_performance

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="clips are stored as video")
PEOPLE = [f"p{i:03d}" for i in range(40) if split_of(f"person:p{i:03d}") == "train"][:7]
FPS, W, H = 24, 120, 100
ACTIONS = {"listen": (0, 0, 2), **{a: (0.5, 1.2, 1.9) for a in ("wave", "reach", "scratch", "tilt", "laugh", "pet", "talk", "clap", "show")}}


def filmed(action, shade):
    """A round head on a block, with one hand that rises for a wave. Head 24 px tall."""
    rgb, alpha = np.zeros((48, H, W, 3), np.uint8), np.zeros((48, H, W), np.uint8)
    head, hands = [], []
    for i in range(48):
        up = np.interp(i / FPS, [0.5, 0.9, 1.7, 1.95], [0, 1, 1, 0]) if action == "wave" else 0
        hand = np.array([95 + 5 * math.sin(i / 2) * up, 92 - 60 * up])
        for picture, value in ((rgb, shade), (alpha, 255)):
            colour = value if picture is rgb else 255
            cv2.rectangle(picture[i], (36, 36), (84, 99), colour, -1)
            cv2.circle(picture[i], (60, 24), 12, colour, -1)
            cv2.circle(picture[i], tuple(hand.astype(int).tolist()), 7, colour, -1)
        head.append([50, 12, 70, 36])
        hands.append([None, [*(hand - 7), *(hand + 7)]])
    return rgb, alpha, head, hands


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """A room, seven people, two things and a catalog, all drawn here."""
    root = tmp_path_factory.mktemp("v70")
    rng = np.random.default_rng(0)
    for k, ident in enumerate(PEOPLE):
        for action, (onset, evident, end) in ACTIONS.items():
            rgb, alpha, head, hands = filmed(action, (200 - 20 * k, 40 + 25 * k, 90))
            people.save(root / "sprites" / ident, dict(id=ident, kind="person", action=action, licence="drawn", source="", fps=FPS, metre=people.HEAD_M / 24,
                        head=head, hands=hands, roll=[0.0] * 48, rest=[60, 24], onset=onset, evident=evident, end=end, usable=True), rgb, alpha)
    shapes = people.objects()
    for name in ("mug-red", "ball-red"):
        rgb, alpha = people.draw(shapes[name][1], size=48)
        y, x = np.nonzero(alpha)
        box = [int(v) for v in (x.min(), y.min(), x.max(), y.max())]
        people.save(root / "sprites" / name, dict(id=name, kind="object", action="still", licence="drawn", source="", fps=8, metre=0.1 / (box[3] - box[1]), head=[box] * 2,
                    hands=[[None, None]] * 2, roll=[0.0] * 2, rest=[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], onset=0, evident=0, end=2, usable=True),
                    np.stack([rgb] * 2), np.stack([alpha] * 2))
    room = root / "bakes/apartment-dining"
    room.mkdir(parents=True)
    wall = cv2.resize(rng.integers(60, 200, (180, 288, 3), np.uint8), (1440, 900), interpolation=cv2.INTER_CUBIC)
    meta = dict(camera=dict(width=640, height=360, K=[[333.6, 0, 317.6], [0, 278.2, 184.5], [0, 0, 1]],
                            head_from_optical_rub=[[0, 0, -1, 0.0437], [-1, 0, 0, 0], [0, 1, 0, 0.0512], [0, 0, 0, 1]]),
                wide_K=[[400, 0, 719.5], [0, 400, 449.5], [0, 0, 1]], table_y=0.23)
    for perch in ("room", "room-offset"):
        cv2.imwrite(str(room / f"{perch}.png"), wall)
        (room / f"{perch}.json").write_text(json.dumps(meta))
    acts = ("call ask praise tease good_news bad_news excited command stop quoted_command correction joke phone whisper count_in chat argue "
            "agree disagree doubt delight sad question quote correct punchline story greet farewell plain sulky sleepy sing").split()
    text = "Loopy, they said wait. No, the other quiet garden instead."
    lines = [dict(asset=f"{who}-{act}-{v}-{i}.wav", who=who, act=act, text=text, tone="warm", voice=voice, split="train",
                  words=[[w, 0.05 + 0.3 * k, 0.3 + 0.3 * k] for k, w in enumerate(text.split())])
             for who in ("loopy", "room") for act in acts for v, voice in enumerate(["marin"] if who == "loopy" else ["Kore", "Charon", "Aoede"]) for i in range(3)]
    beats = np.arange(0.2, 21, 0.5).round(3).tolist()
    data = dict(rooms={"apartment-dining": dict(split="train", table=0.23, edge=1.08)}, pets={},
                people={i: dict(times={a: [*t, 2.0] for a, t in ACTIONS.items()}, sex="", half=0) for i in PEOPLE},
                objects={n: dict(times={"still": [0, 0, 2, 2]}, sex="", half=0.05) for n in ("mug-red", "ball-red")}, lines=lines,
                sounds=[dict(asset=f"fsd/{kind}{i}", kind=kind, family=family, split="train", seconds=0.8) for i in range(2) for kind, family in
                        (("Slam", "sudden_loud"), ("Squeak", "odd"), ("Laughter", "human"), ("Applause", "human"), ("Alarm", "alarm"), ("Door", "household"),
                         ("Pour", "water"), ("Rain", "nature"), ("Printer", "mechanical"), ("Dog", "animal"), ("Thump_and_thud", "sudden_loud"))],
                songs={"tune-x": dict(split="train", style="funk", beats=beats, downbeats=beats[::4], sections=[[0.2, "verse"], [5.2, "drop"]])},
                rhythms={"rhythm-x": dict(split="train", beats=[0.1, 0.6, 0.9, 1.4], seconds=2.0)})
    library = people.Library(root / "sprites")
    return dict(library=library, bakes=root / "bakes", catalog=situation.Catalog(data))


def scene(actors=(), **more):
    return Situation("x", "train", "f", 10.0, "apartment-dining", "room", "at_home", 7, actors=list(actors), **more)


def someone(name="p1", ident=PEOPLE[0], bearing=0.0, distance=1.0, actions=(), elevation=6.0):
    return Actor(name, "person", f"person:{ident}", [(-1, bearing, elevation, distance), (12, bearing, elevation, distance)], list(actions))


def on(world, s, size=(320, 180)):
    return stage.Stage(s, world["library"], world["bakes"], size)


def still(yaw=0.0, pitch=0.0):
    return np.array([0, pitch, yaw, 0, 0, 0, 0, 0, 0], float)


def turning(seconds=10):
    trace = np.zeros((int(seconds * HZ) + 1, 9))
    trace[:, 2] = 20 * np.sin(np.arange(len(trace)) / 40)
    return trace


# Clips


def test_green_key_keeps_hair_and_removes_spill():
    truth = np.zeros((180, 320), np.float32)
    cv2.ellipse(truth, (160, 100), (50, 70), 0, 0, 360, 1, -1)
    for x in range(120, 200, 8):
        cv2.line(truth, (x, 40), (x - 6, 12), 1, 1)
    truth = cv2.GaussianBlur(truth, (0, 0), 0.8)[..., None]
    light = np.linspace(0.75, 1.1, 320)[None, :, None]  # an unevenly lit backdrop
    frame = truth * np.array([90, 60, 50]) + (1 - truth) * np.array([15, 150, 80]) * light
    frames = np.repeat(np.uint8(np.clip(frame, 0, 255))[None], 4, 0)
    rgb, alpha = people.key_green(frames)
    error = np.abs(alpha[0] / 255 - truth[..., 0])
    assert error.mean() < 0.02 and np.percentile(error, 99) < 0.35
    shown = alpha[0] > 60
    assert (rgb[0][shown][:, 1].astype(int) - rgb[0][shown].max(1)).max() <= 0 or (rgb[0][shown][:, 1] > rgb[0][shown][:, 0]).mean() < 0.02


def test_a_wave_is_only_evident_once_the_hand_comes_back():
    t = np.arange(120) / 24
    up = np.interp(t, [1, 1.5, 3.5, 4], [0, 1, 1, 0])
    hands = np.zeros((120, 2, 2))
    hands[..., 1] = 0.7
    hands[:, 0, 1] = 0.7 - 0.55 * up
    waving, raising = hands.copy(), hands
    waving[:, 0, 0] = 0.06 * np.sin(2 * np.pi * 1.5 * (t - 1.5)) * (up == 1)
    rest = np.zeros((120, 2)), np.ones(120), np.zeros(120), np.full((120, 2), 0.1), slice(0, 10)
    onset, evident, end, usable = people.timing("wave", 24, waving, *rest)
    assert usable and 1.0 <= onset < 1.3 and 1.5 < evident < 2.1 and 3.5 < end < 4.2
    assert not people.timing("wave", 24, raising, *rest)[3]
    assert people.timing("wave_stop", 24, raising, *rest)[1] > 3.5  # until then it may still become a wave


# Camera


def test_an_actor_is_centred_when_the_head_faces_it(world):
    for bearing in (-60, -20, 0, 35):
        st = on(world, scene([someone(bearing=bearing, elevation=0.0)]))
        head = next(r for r in st.truth(1.0, still(bearing)) if r.id == "p1").head
        u, v = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
        assert abs(u - st.K[0, 2] / 320) < 0.05 and abs(v - st.K[1, 2] / 180) < 0.12
        assert abs(st.bearing_of(u * 320, v * 180, still(bearing))[0] - bearing) < 3  # the camera swings 4 cm around the neck


def test_the_camera_has_the_robots_view_and_bearings_survive_the_round_trip(world):
    st = on(world, scene(), (1280, 720))
    u, v, _ = st.project(50 * np.array([math.cos(math.radians(20)), math.sin(math.radians(20)), 0.1]), still())
    assert u == pytest.approx(st.K[0, 2] - 862 * math.tan(math.radians(20))) and v == pytest.approx(st.K[1, 2] - 868 * 0.1 / math.cos(math.radians(20)))
    for bearing, elevation, pose in ((-25, 8, still()), (40, -5, still(30, 6)), (3, 15, still(-10, -9)), (18, 2, [7, 4, 25, 0, 0, 0, 0, 0, 0])):
        b, e = math.radians(bearing), math.radians(elevation)
        u, v, _ = st.project(500 * np.array([math.cos(e) * math.cos(b), math.cos(e) * math.sin(b), math.sin(e)]), pose)
        assert 0 < u < 1280 and 0 < v < 720 and st.bearing_of(u, v, pose) == pytest.approx((bearing, elevation), abs=0.02)


def test_a_detected_object_is_reported_where_it_stands(world):
    mug = Actor("o1", "object", "object:mug-red", [(-1, 20, -4, 0.8), (12, 20, -4, 0.8)])
    for pose in (still(), still(18), still(0, 8)):
        rows = stage.tracks_at(stage.Tracker(on(world, scene([mug]))), 3.0, pose)
        assert rows and abs(rows[0].bearing - 20) < 2.5 and abs(rows[0].elevation + 4) < 2.5


def test_backdrop_matches_the_calibrated_projection(world):
    st = on(world, scene())
    st.exposed[:] = np.arange(256, dtype=np.uint8)[:, None, None]
    st.noise[:] = 0
    wide = cv2.cvtColor(cv2.imread(str(world["bakes"] / "apartment-dining/room.png")), cv2.COLOR_BGR2RGB)
    turn = cv2.Rodrigues(np.array([0, -math.radians(8), 0]))[0]  # yaw 8 degrees left, in optical axes
    K = np.array([[400, 0, 719.5], [0, 400, 449.5], [0, 0, 1]])
    expected = cv2.warpPerspective(wide, st.K @ turn.T @ np.linalg.inv(K), (320, 180))
    grey = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (st.picture(0.0, still(8)), expected)]
    assert np.abs(grey[0] - grey[1]).mean() < 4
    for part in (np.s_[:, :160], np.s_[:, 160:], np.s_[:90], np.s_[90:]):  # aligned to a third of a pixel everywhere
        assert np.hypot(*cv2.phaseCorrelate(np.ascontiguousarray(grey[0][part]), np.ascontiguousarray(grey[1][part]))[0]) < 0.33


def test_boxes_lie_on_the_painted_person(world):
    actor = someone(bearing=12, distance=1.1)
    with_one, without = (on(world, scene(a)) for a in ([actor], []))
    changed = np.abs(with_one.picture(1.0, still(5)).astype(int) - without.picture(1.0, still(5))).sum(-1) > 60
    y, x = np.nonzero(changed)
    row = next(r for r in with_one.truth(1.0, still(5)) if r.id == "p1")
    assert abs(y.min() / 180 - row.head[1]) < 0.03
    top = x[y < y.min() + 10]
    assert row.head[0] - 0.03 < top.mean() / 320 < row.head[2] + 0.03


def test_the_table_hides_low_hands_and_near_people_hide_far_ones(world):
    waving = someone(actions=[(1.0, 3.0, "wave")], elevation=5)
    st = on(world, scene([waving, someone("p2", PEOPLE[1], 1.0, 2.5, elevation=2)]))
    rest, raised = ({r.id: r for r in st.truth(t, still())} for t in (0.5, 2.3))
    assert not any(rest["p1"].hands) and any(raised["p1"].hands)
    assert rest["p1"].visible > 0.9 > 0.5 > rest.get("p2", rest["p1"]).visible or "p2" not in rest


def test_someone_in_the_backdrop_never_hides_an_actor(world, monkeypatch):
    monkeypatch.setitem(stage.ROOMS, "apartment-dining", (535, dict(room=[(650, 380, 790, 520, 1)], offset=[])))  # a large, near face
    st = on(world, scene([someone(distance=1.4, elevation=2)]))
    seen = {r.id: r for r in st.truth(1.0, still())}
    assert seen["resident0"].distance < seen["p1"].distance and seen["p1"].visible > 0.9 > seen["resident0"].visible
    follow = stage.Tracker(st)
    assert any(abs(r.distance - 1.4) < 0.3 for r in stage.tracks_at(follow, 2.0, still()))


def test_fast_turns_blur_and_slow_ones_do_not(world):
    st = on(world, scene())
    def sharp(speed):
        return cv2.Laplacian(st.picture(1.0, np.outer(np.arange(100) / HZ - 1, [0, 0, speed, 0, 0, 0, 0, 0, 0])), cv2.CV_64F).var()
    assert sharp(140) < 0.8 * sharp(2)


def test_an_interrupted_wave_is_the_same_wave_until_it_breaks_off(world):
    full, broken = (on(world, scene([someone(actions=[(1.0, end, "wave")])])) for end in (3.0, 2.0))
    for t in np.arange(0.5, 2.0, 0.1):
        assert np.array_equal(full.picture(t, still()), broken.picture(t, still()))
    assert not np.array_equal(full.picture(2.3, still()), broken.picture(2.3, still()))
    assert broken.playing(broken.s.actors[0], 3.4)[0][0] == "listen"  # the hand went back down


# Tracks


def test_tracks_are_late_few_and_mostly_stable(world):
    crowd = [someone(f"p{i}", PEOPLE[i], b, 1.2, elevation=3) for i, b in enumerate((-30, -10, 10, 30))]
    crowd += [Actor(f"o{i}", "object", "object:mug-red", [(-1, b, -8, 0.7), (12, b, -8, 0.7)]) for i, b in enumerate((-20, 0, 20))]
    follow, ids = stage.Tracker(on(world, scene(crowd))), []
    for t in np.arange(1, 10, 0.1):
        rows = stage.tracks_at(follow, t, still())
        assert len(rows) <= MAX_TRACKS and all(r.seen_at <= t - DELAYS.sight + 1e-6 for r in rows)
        assert len({r.id for r in rows}) == len(rows)
        ids.append([r.id for r in rows if abs(r.bearing + 10) < 4 and r.kind == "person"])
    named = [i[0] for i in ids if i]
    assert len(named) > 75 and max(named.count(i) for i in set(named)) > 0.7 * len(named)
    yaw, pitch = stage.motion_tracks(rows)[rows[0].id][1:]
    assert yaw == rows[0].bearing and pitch == -rows[0].elevation


def test_track_bearing_stays_in_the_room_while_the_head_turns(world):
    follow, trace = stage.Tracker(on(world, scene([someone(bearing=8)]))), turning()
    errors = [r.bearing - 8 for t in np.arange(1, 10, 0.2) for r in stage.tracks_at(follow, t, trace) if r.kind == "person" and int(r.id[1:]) < 900]
    assert len(errors) > 25 and np.abs(errors).mean() < 2


def reports(world, seeds, seconds=12, path=None, **more):
    """[(true row, what the tracker made of it or None)] for one person near a Loopy that looks at them."""
    out = []
    for seed in range(seeds):
        s = scene([someone(ident=PEOPLE[seed % len(PEOPLE)], elevation=6, **more)])
        s.seed, st = seed, on(world, s)
        if path:
            s.actors[0].path = path
        follow = stage.Tracker(st)
        for k in range(seconds * 15):
            rows = [r for r in follow.step(still(-3)) if r.seen_at == round(k / 15, 4) and r.kind == "person" and int(r.id[1:]) < 900]
            true = next((r for r in st.truth(k / 15, still(-3)) if r.id == "p1"), None)
            out.append((seed, true, rows[0] if rows else None))
    return out


def test_the_eyes_hardly_shake_but_lose_a_face_for_a_while(world):
    rows = [(seed, r) for seed, _, r in reports(world, 14) if r]
    lost = np.array([r.roll is None for _, r in rows])
    assert 0.04 < lost.mean() < 0.19 and all((r.pitch is None) == (r.yaw is None) == (r.roll is None) for _, r in rows)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, lost, 0])))[::2]
    assert np.median(runs) <= 5 and runs.max() >= 12  # mostly a picture or a few, now and then a second
    both = [(a, b) for (i, a), (j, b) in zip(rows, rows[1:], strict=False) if i == j and a.roll is not None and b.roll is not None]
    for axis, most in dict(roll=0.45, pitch=0.85, yaw=0.75, bearing=0.1, elevation=0.1).items():
        steps = np.array([getattr(b, axis) - getattr(a, axis) for a, b in both])
        assert 1.48 * np.median(np.abs(steps)) / math.sqrt(2) < most, axis
    assert all(r.facing is None for _, r in rows if r.roll is None) and np.mean([r.facing for _, r in rows if r.roll is not None]) > 0.95


def test_a_nod_is_told_by_the_rule_of_the_live_eyes():
    """The chin and the height of the face have to go down together, and by more while Loopy itself turns."""
    def nods(chin, fall, spin=0.0):
        rows = [stage.Track("P1", "person", "person", (0.4, 0.3, 0.6, 0.9), (0.4, 0.3, 0.6, 0.7), (None, None), 0.0, 5.0, 1.0, 0.0, True, 0.9, k / 15, 0.0,
                            chin * down, 0.0, 0.0, 0.1 - fall * down, spin) for k in range(24) for down in [max(0.0, math.sin(2 * math.pi * (k - 6) / 15)) if 6 <= k < 14 else 0.0]]
        return perceived.moves_of(rows)["nods"]
    assert nods(9, 0.011) == 1 and nods(16, 0.02, spin=25.0) == 1
    assert not nods(9, 0.0) and not nods(0, 0.02) and not nods(9, 0.011, spin=40.0)


def test_a_name_lasts_five_seconds_out_of_sight_and_no_longer(world):
    def names(away):
        path = [(-1, 5, 6, 1), (3, 5, 6, 1), (3.1, 80, 6, 1), (3.1 + away, 80, 6, 1), (3.2 + away, 5, 6, 1), (20, 5, 6, 1)]
        return [len({r.id for i, _, r in reports(world, 4, 14, path) if r and i == seed}) for seed in range(4)]
    assert names(3.5) == [1] * 4 and names(6.5) == [2] * 4


def test_hands_at_rest_are_seen_and_do_not_pass_for_reaching(world):
    rows = [r for _, _, r in reports(world, 14) if r]
    assert 0.35 < np.mean([any(r.hands) for r in rows]) < 0.6 and np.mean([all(r.hands) for r in rows]) < 0.3
    signs = [sign for seed in range(8) for s in [scene([someone(ident=PEOPLE[seed % len(PEOPLE)], elevation=6)])] for s.seed in [seed]
             for view in [perceived.Perception(s, on(world, s))] for t in range(2, 12) for x in view.at(float(t), still(-3)).sights for sign in x.signs]
    assert signs.count("a hand moving in front") <= 4


# Knowing nothing about the future


def busy_scene():
    words = [("Loopy,", 0.1, 0.4), ("come", 0.5, 0.7), ("here", 0.8, 1.1), ("now.", 1.2, 1.5)]
    return scene([someone(actions=[(2.0, 4.0, "wave")]), someone("p2", PEOPLE[1], 25, 1.4)],
                 sounds=[Sound(1.0, "fsd/a", "Slam", 40.0, 0.0, 1.8), Sound(5.0, "fsd/b", "Squeak", -30.0, 0.0, 5.5)],
                 speech=[Speech(3.0, "p1", "Loopy, come here now.", "a.wav", words, "warm"), Speech(5.5, "loopy", "Loopy, come here now.", "b.wav", words)],
                 music=[Music(2.5, "tune-x", 9.0, 10.0, beats=np.arange(2.7, 9, 0.5).tolist(), pauses=[(5.0, 6.5)], drops=[6.5])],
                 directives=[Directive(1.5, "Look at them.", [dict(skill="look", target="person", name="p1")]), Directive(7.0, "Stop.", [], "stop")])


def spoil(s, t):
    """Overwrite everything after ``t``."""
    s = copy.deepcopy(s)
    for a in s.actors:
        here = [float(np.interp(t, [r[0] for r in a.path], [r[k] for r in a.path])) for k in (1, 2, 3)]
        a.path = [r for r in a.path if r[0] < t] + [(t, *here), (t + 0.5, 70, 0, 2.6)]
        a.actions = [(x, y if y <= t else y + 3, n) for x, y, n in a.actions if x <= t] + [(t + 3.5, t + 5, "clap")]
    for key in ("sounds", "speech", "music", "directives"):
        setattr(s, key, [r for r in getattr(s, key) if r.t <= t])
    for r in s.speech:
        r.words = [w for w in r.words if r.t + w[2] <= t] + [("never", t - r.t + 0.01, t - r.t + 0.3)]
        r.text = "never said"
    for r in s.music:
        r.beats, r.end = [b for b in r.beats if b <= t] + [t + 0.01], t + 0.2 if r.end > t else r.end
        r.pauses = [(a, z if z <= t else t + 0.3) for a, z in r.pauses if a <= t] + [(t + 0.01, t + 0.1)]
        r.drops = [x for x in r.drops if x <= t] + [t + 0.01]
    for r in s.sounds:
        r.end = r.end if r.end <= t else t + 9
    s.sounds.append(Sound(t + 0.01, "fsd/c", "Alarm", 0.0))
    s.speech.append(Speech(t + 0.01, "p2", "never", "c.wav", [("never", 0, 0.1)]))
    s.directives.append(Directive(t + 0.01, "never", []))
    s.id, s.family, s.opening, s.diverge, s.seconds = "other", "other", "other", 0.0, 30.0
    s.events = []
    return s


@pytest.mark.parametrize("t", [1.3, 2.9, 3.85, 6.2, 8.0])
def test_overwriting_the_future_changes_nothing(world, t):
    s, trace = busy_scene(), turning()
    known = [perceived.Perception(x, on(world, x)).at(t, trace[: int(t * HZ) + 1]).json() for x in (s, spoil(s, t))]
    assert known[0] == known[1]
    pictures = [on(world, x).picture(t, trace) for x in (s, spoil(s, t))]
    assert np.array_equal(*pictures)


def test_later_poses_do_not_change_what_was_seen(world):
    s, trace = busy_scene(), turning()
    whole = perceived.Perception(s, on(world, s)).at(4.0, trace)
    cut = perceived.Perception(s, on(world, s)).at(4.0, trace[: 4 * HZ + 1])
    assert whole.json()["sights"] == cut.json()["sights"]


def test_asking_in_steps_equals_asking_once(world):
    s, trace = busy_scene(), turning()
    walked = perceived.Perception(s, on(world, s))
    for t in np.arange(0.4, 6.0, 0.4):
        walked.at(t, trace[: int(t * HZ) + 1])
    assert walked.at(6.0, trace[: 6 * HZ + 1]).json() == perceived.Perception(s, on(world, s)).at(6.0, trace[: 6 * HZ + 1]).json()


def test_a_song_that_falls_silent_and_crashes_back_in_is_heard_as_that(world):
    s = replace(busy_scene(), music=[Music(1.0, "tune-x", 12.0, 10.0, beats=np.arange(1.2, 12, 0.5).tolist(), pauses=[(5.0, 7.0)], drops=[7.0])])
    view = perceived.Perception(s, on(world, s))
    playing, silent, back = (view.at(t, still()).music[0] for t in (4.9, 6.0, 7.5))
    assert playing.going and playing.dropped is None
    assert not silent.going and silent.quiet == 1.0
    assert back.going and back.kind == "music" and back.ago == back.dropped == 0.5
    assert view.at(5.0 + DELAYS.sound - 0.01, still()).music[0].going  # it cannot know yet


def test_a_laugh_says_since_when_it_is_known_until_it_is_over(world):
    s = busy_scene()
    s = replace(s, sounds=[replace(s.sounds[0], t=1.0, label="Laughter", end=3.0, gain_db=0.0)])
    view = perceived.Perception(s, on(world, s))
    heard = {t: view.at(t, still()).sounds[0] for t in (1.0 + DELAYS.name - 0.02, 1.0 + DELAYS.name + 0.02, 2.5, 3.8, 4.2)}
    assert [h.what for h in heard.values()] == ["a sound"] + ["laughter"] * 4
    assert [h.known for h in heard.values()] == [None, 0.02, pytest.approx(1.5 - DELAYS.name), pytest.approx(2.8 - DELAYS.name), None]


def test_facts_arrive_late_and_never_name_the_script(world):
    s = replace(busy_scene(), family="secret/branch", id="secret-0")
    view = perceived.Perception(s, on(world, s))
    assert not view.at(0.98 + DELAYS.sound, still()).sounds
    assert view.at(1.02 + DELAYS.sound, still()).sounds[0].what == "a sudden loud noise"
    assert view.at(3.38 + DELAYS.words, still()).voices[0].words == ""  # the first word has only just ended
    assert len(view.at(3.8 + DELAYS.words, still()).voices[0].words.split()) == 2  # two are known, some may be missed
    assert view.at(5.0, still()).own == [] and view.at(6.0, still()).own[0]["words"] == "Loopy,"  # its own at once
    seen = view.at(4.5, still())
    text = json.dumps(seen.json()) + seen.text()
    assert "secret" not in text and "wave" not in text and seen.orders.steps[0]["name"] in {x.id for x in seen.sights}
    assert any("hand" in sign for x in seen.sights for sign in x.signs)


def test_what_is_in_view_follows_the_measured_head_and_not_the_command(world, monkeypatch):
    monkeypatch.setattr(perceived, "Stage", lambda s: on(world, s))

    class Turn:
        def __init__(self, yaw, pitch):
            self.pose, self.views = np.array([0, pitch, yaw, yaw / 2, -10, 10, 0, 0, 0], float), []

        def reset(self, situation):
            pass

        def step(self, tick, obs):
            self.views += [(obs.quick.seen_at, obs.quick.scene)] if obs.quick else []
            return self.pose

    seen, sent = {}, {}
    for name, yaw, pitch in (("still", 0, 0), ("turned", 40, 0), ("lowered", 0, 11)):
        s = scene([someone(bearing=55), someone("p2", PEOPLE[1], -12)])
        control = Turn(yaw, pitch)
        trace = arena.run(s, control, plant=Plant())
        at, seen[name] = control.views[-1]
        sent[name] = trace.command[-1]
        assert seen[name].facing == pytest.approx(trace.poses[round(at * HZ)][[2, 1]], abs=0.06)
    in_view = {k: sorted(round(x.bearing / 5) * 5 for x in p.sights if x.ago < 0.6) for k, p in seen.items()}
    assert in_view == dict(still=[-10], turned=[55], lowered=[-10])
    assert sent["lowered"][1] == pytest.approx(11) and abs(seen["lowered"].facing[1] - 11) > 0.4  # friction and weight decide where it rests


def test_earlier_moments_can_be_asked_again_without_starting_over(world):
    s, trace = busy_scene(), turning()
    view = perceived.Perception(s, on(world, s))
    first = [view.at(t, trace) for t in (0.0, 1.0, 5.0)]
    steps = view.tracker.k
    assert [view.at(t, trace) for t in (0.0, 1.0, 5.0)] == first and view.tracker.k == steps
    held = view.at(5.0, trace[:20])  # another past: the head stopped early
    assert held.facing != first[2].facing


# Generator


@pytest.fixture(scope="session")
def families(world):
    return [situation.generate("train", seed, world["catalog"]) for seed in range(60)]


def test_scenes_keep_their_promises(world, families):
    quiet = []
    for s in (s for f in families for s in f):
        visit = s.family.split("/")[0] in situation.VISITS
        assert 8 <= s.seconds <= (30 if visit else 20) and sum(a.kind == "person" and bool(a.asset) for a in s.actors) <= 5
        assert set(situation.assets(s, world["catalog"]).values()) == {"train"}
        assert all(e.t <= e.evident <= s.seconds and (e.end is None or e.end >= e.evident) for e in s.events)
        assert all(np.all(np.diff([r[0] for r in a.path]) > 0) for a in s.actors)
        for a in s.actors:
            for part in (True, False):  # a head may nod while the hands do something else, but not twice at once
                rows = [x for x in a.actions if (x[2] in situation.MOVES) == part]
                assert all(x[1] <= y[0] + 1e-6 for x, y in zip(rows, rows[1:], strict=False))
        for d in s.directives:
            if d.steps:
                read_performance(dict(steps=d.steps))
        assert read_situation(json.loads(json.dumps(s.json()))).events == s.events
        grid = np.arange(0, s.seconds, 0.1)
        busy = np.zeros(len(grid), bool)
        for e in s.events:
            if e.kind not in ("nothing", "silence"):
                busy |= (grid >= e.t) & (grid < max(e.evident + 1, e.end or 0))
        quiet += [] if visit else [1 - busy.mean()]
    assert np.mean(quiet) > 1 / 3
    assert len({e.kind for f in families for s in f for e in s.events}) > 22


def test_siblings_share_one_past(families):
    for family in families:
        t = family[0].diverge - 0.01
        assert all(situation.happened(s, t).json() == situation.happened(family[0], t).json() for s in family)


def test_siblings_look_identical_until_they_part(world, families):
    trace = turning(20)
    for family in families[:14]:
        assert 2 <= len(family) <= 5 and len({s.opening for s in family}) == len({s.diverge for s in family}) == 1
        t = family[0].diverge - 0.01
        first = perceived.Perception(family[0], on(world, family[0])).at(t, trace).json()
        picture = on(world, family[0]).picture(t, trace)
        for other in family[1:]:
            assert perceived.Perception(other, on(world, other)).at(t, trace).json() == first
            assert np.array_equal(on(world, other).picture(t, trace), picture)
            early = [[e for e in s.events if e.evident < t and e.text != "empty"] for s in (family[0], other)]
            assert early[0] == early[1]


def test_loopy_is_never_cut_off_before_the_branches_part(families):
    cut = 0
    for family in families:
        lines = {}
        for s in family:
            for r in s.speech:
                if r.who == "loopy" and r.t < s.diverge:
                    lines.setdefault((r.t, r.asset), []).append(r.words)
        for (t, _), versions in lines.items():
            whole, short = max(versions, key=len), min(versions, key=len)
            if len(short) < len(whole):  # the voice stops where the first missing word would begin
                cut += 1
                assert t + whole[len(short)][1] >= family[0].diverge
    assert cut


def test_a_scene_can_open_in_the_middle_of_a_song(world):
    b = situation.Builder("train", 3, world["catalog"])
    situation.song(b, -5.0, 11.0)
    s = situation.finish(b, "x", "music", "x", 0.0)
    assert 0 <= min(s.music[0].beats) < 0.5 and s.music[0].end == 6.0
    assert "music_start" not in {e.kind for e in s.events} and "music_stop" in {e.kind for e in s.events} and all(e.t >= 0 for e in s.events)
    tune = perceived.Perception(s, on(world, s)).at(0.5, still()).music[0]
    assert tune.kind == "music" and tune.ago == 5.5


def test_the_same_seed_gives_the_same_scene(world):
    assert [s.json() for s in situation.generate("train", 5, world["catalog"])] == [s.json() for s in situation.generate("train", 5, world["catalog"])]


def test_a_long_visit_is_three_full_minutes_and_draws_on_its_own_split_alone(world):
    s = situation.long_visit("train", 3, world["catalog"])
    assert s.json() == situation.long_visit("train", 3, world["catalog"]).json() and s.seconds == 180
    assert set(situation.assets(s, world["catalog"]).values()) == {"train"}
    felt = [e.t for e in s.events if e.kind != "nothing"]
    assert len(felt) > 12 and max(np.diff([0, *felt])) < 60 and len({e.kind for e in s.events}) > 4
    assert all(e.t <= e.evident <= 180 for e in s.events)


def test_the_point_of_a_line_is_not_known_before_it_is_said():
    def words(text):
        return [(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(text.split())]
    assert situation.meaning("quoted_command", words("My sister said go to sleep"))[1] == pytest.approx(1.4)
    assert situation.meaning("correction", words("Left, no, right"))[0] == 0.5
    start, evident = situation.meaning("joke", words("Why did it stop? It was tired."))
    assert start == 2.0 and evident > 3


def test_every_instruction_is_valid_and_reaches_each_split():
    for text, steps in situation.INSTRUCTIONS:
        filled = steps.format(a="p1", b="p2", o="o1", w="garden")
        assert 1 <= len(read_performance(dict(steps=situation.steps_of(filled))).steps) <= 8, text
    assert {split_of("instruction:" + text) for text, _ in situation.INSTRUCTIONS} == {"train", "dev", "sealed"}


def test_every_split_can_test_a_stop_and_a_laugh():
    from body_gym.v70.situation import STOPS
    from body_gym.v70.soundscape import part_of

    assert min(sum(kind == k for kind, _ in STOPS) for k in ("stop", "hold")) >= 3
    assert {part_of("Laughter", str(i)) for i in range(60)} == {"train", "dev", "sealed"}
    assert len({part_of("Slam", str(i)) for i in range(60)}) == 1

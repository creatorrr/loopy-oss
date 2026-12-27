"""An episode must pair each decision with what was known at that instant, and with the right slot."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70 import demo, episodes, mind
from body_gym.v70.arena import Trace
from body_gym.v70.contract import (
    CAMERA_LAG_S,
    DELAYS,
    HZ,
    MAX_TRACKS,
    MIC_LAG_S,
    MOODS,
    PHASES,
    SKILLS,
    Reaction,
    Situation,
)
from body_gym.v70.situation import CATALOG, generate
from body_gym.v70.train_mind import FIELDS, load, stack, tensors
from body_gym.v70.watch import RulesController

from loopy.judgment.facts import Heard, Perceived, Sight
from loopy.judgment.rules import Doing

SCENE = Situation("dev-000001-0", "dev", "hands/wave", 6.0, "home", "room", "at_home", 7)


def sight(name, kind="person", bearing=10.0, distance=1.0, ago=0.4, **moves):
    return Sight(name, kind, kind, bearing, 5.0, distance, "middle", 2.0, ago, 0.9, "medium", [], moves)


def seen(situation, t, poses):
    """A stand-in for perception: a mug, someone far, someone waving nearby, and a noise at 2 s."""
    sights = [sight("O1", "object", distance=0.5), sight("P2", bearing=-20, distance=2.0), sight("P1", bearing=30, raised=1.4, swings=3), sight("P9", ago=5.0, distance=0.4)]
    sounds = [Heard(t - 2.0, "slam", 0.8, "", -60.0, "loud", False, 0)] if t > 2 else []
    pose = np.asarray(poses)[min(round(t * HZ), len(poses) - 1)]
    return Perceived(t, "at_home", (0.2, 0.5, 0.5), (float(pose[2]), float(pose[1])), sights, sounds, [], [], [], None, False, 1.0)


def label(situation, trace):
    """Greets whoever is waving from 3 s on, and leaves things be before that."""
    rows = []
    for i in range(0, len(trace.measured), 4):
        t, answer = i / HZ, [Reaction("wait", "still")]
        if t >= 3:
            answer = [Reaction("start", "tilt", "sound", weight=0.3), Reaction("start", "greet", "P1", 30.0, "delighted", 0.7, 0.4, 1.5, weight=0.7)]
        rows.append(SimpleNamespace(t=t, reactions=answer, forbidden=("startle",), kind="wave" if t >= 3 else "", use=0.8,
                                    context=SimpleNamespace(doing=Doing("nod", 0.4, 1.0) if t > 4 else Doing(), recent=(("startle", "sound", 0.5),))))
    return rows


@pytest.fixture
def parts(monkeypatch):
    monkeypatch.setattr(episodes, "perceived", seen)
    ticks = round(SCENE.seconds * HZ)
    measured = np.zeros((ticks, 9), np.float32)
    measured[:, 2] = np.arange(1, ticks + 1) / 20
    return Trace(SCENE.id, measured * 0.9, measured, reads=[(0.0, 0.3), (0.3, 0.62), (2.0, 2.3)]), np.arange(ticks, dtype=np.float32)[:, None] * np.ones(mind.HEAR, np.float32)


def test_each_row_holds_one_instant(parts):
    trace, hear = parts
    e = episodes.episode(SCENE, trace, hear, label)
    starts = np.flatnonzero(e["accept"][:, 0, 0] == PHASES.index("start"))
    k = int(starts[0])
    now = 0.08 * (k + 1)
    assert now == pytest.approx(3.04)  # the first tick of the 12.5 Hz clock past 3 s
    assert e["hear"][k].max() == round(now * HZ) - 1 - round(DELAYS.sound * HZ)  # sound that has arrived by then and no other
    assert e["me"][k, 2] == pytest.approx(trace.poses[round(now * HZ), 2] / episodes.LIMIT[2])
    assert e["reads"].tolist() == np.float32(trace.reads).tolist()
    assert e["pictures"].shape == (3, 6) and (e["pictures"][:, -1] <= np.maximum(e["reads"][:, 0] - CAMERA_LAG_S, 0) + 1e-4).all()


def test_labels_name_the_slot_that_shows_their_target(parts):
    e = episodes.episode(SCENE, *parts, label)
    order = [s.id for s in episodes.slots(seen(SCENE, 3.0, parts[0].poses))]
    assert order == ["P1", "P2", "O1", "P9"]  # in view first, and people before things
    best, second = e["accept"][-1, :2]
    assert best.tolist() == [PHASES.index("start"), SKILLS.index("greet"), 0, MOODS.index("delighted")] and second[2] == mind.SOUND
    assert e["weight"][-1, :3].tolist() == pytest.approx([0.7, 0.3, 0]) and e["shape"][-1, 0].tolist() == pytest.approx([0.7, 0.4, 1.5])
    assert e["accept"][0, 0].tolist()[2] == mind.NOTHING and (e["accept"][:, 2:] == -1).all()
    assert e["kind"][-1] == mind.KINDS.index("wave") and e["kind"][0] == -1 and e["forbid"][:, SKILLS.index("startle")].all()
    assert e["tracks"][-1, :4, 0].all() and not e["tracks"][-1, 4:].any()


def test_later_sound_and_motion_change_no_earlier_row(parts):
    trace, hear = parts
    first = episodes.episode(SCENE, trace, hear, label)
    later, noise = trace.measured.copy(), hear.copy()
    later[200:], noise[200:] = 9.0, -5.0
    second = episodes.episode(SCENE, replace(trace, measured=later), noise, label)
    cut = 200 // 4
    for key in ("hear", "tracks", "me", *FIELDS[4:]):
        assert np.array_equal(first[key][:cut], second[key][:cut]), key
    assert not np.array_equal(first["me"][cut:], second["me"][cut:])


def test_inputs_stay_bounded_whatever_happens(parts):
    wild = [sight(f"P{i}", bearing=170 - 60 * i, distance=0.01, drift=900.0, growth=9.0, roll=-80.0, claps=40) for i in range(9)]
    p = replace(seen(SCENE, 2.5, parts[0].poses), sights=wild, quiet=500.0, facing=(-170.0, 80.0))
    tracks = episodes.track_rows(p)
    me = episodes.self_row(p, np.random.default_rng(0).normal(0, 300, (3, 9)), Doing("groove", 0.0, 60.0), (("laugh", "", 0.0),))
    assert tracks.shape == (MAX_TRACKS, mind.TRACK) and me.shape == (mind.SELF,)
    assert np.abs(tracks).max() <= 2 and np.abs(me).max() <= 2 and np.isfinite(me).all()
    assert episodes.self_row(p, np.zeros((1, 9)), Doing()).shape == (mind.SELF,)  # the very first tick


def test_training_reads_the_files_and_the_network_accepts_them(parts, tmp_path):
    torch = pytest.importorskip("torch")
    (tmp_path / "dev").mkdir()
    np.savez_compressed(tmp_path / "dev/x.npz", **episodes.episode(SCENE, *parts, label))
    data = load(tmp_path, "dev")
    assert str(data[0]["family"]) == "hands/wave"
    b = tensors(stack([{k: data[0][k] for k in FIELDS}] * 2, 90), "cpu")
    with torch.no_grad():
        out, _ = mind.network()(b["hear"], b["tracks"], b["me"], b["slow"])
        total, parts_ = mind.loss(out, b)
    assert torch.isfinite(total) and parts_["kind"] > 0


@pytest.mark.skipif(not CATALOG.exists(), reason="needs the recorded voices, sounds and people")
def test_branches_are_the_same_in_every_array_until_they_part():
    scenes = generate("train", 3, episodes.assets()[0])[:3]
    rows = []
    for s in scenes:
        _, hear50, trace = episodes.play(s, RulesController())
        rows.append(episodes.episode(s, trace, hear50))
    shared = int(scenes[0].diverge / 0.08 + 1e-6) - 1
    assert len(scenes) > 1 and shared > 30
    for name in ("hear", "tracks", "me", "accept", "weight", "shape", "forbid", "kind", "use"):
        for other in rows[1:]:
            assert np.array_equal(rows[0][name][:shared], other[name][:shared]), name
    assert not np.array_equal(rows[0]["hear"], rows[1]["hear"]) or not np.array_equal(rows[0]["tracks"], rows[1]["tracks"])


@pytest.mark.skipif(not CATALOG.exists(), reason="needs the recorded voices, sounds and people")
def test_a_reader_can_be_shown_every_look_a_written_file_lists(tmp_path):
    from body_gym.v70 import train_context

    s = generate("train", 3, episodes.assets()[0])[0]
    _, hear50, trace = episodes.play(s, RulesController())
    (tmp_path / "train").mkdir()
    np.savez_compressed(tmp_path / "train/x.npz", **episodes.episode(s, trace, hear50))
    files, table = train_context.index(tmp_path, "train")
    m = train_context.moment(files[0], table["look"][-1])
    assert m.frames.shape == (6, 180, 320, 3) and m.frames.std() > 5
    seen = np.load(files[0])["reads"][table["look"][-1], 0]
    assert len(m.room) == len(m.own) == int((seen - MIC_LAG_S) * 16000)  # what is newer has not arrived yet


def test_a_film_shows_the_label_only_while_it_is_true():
    trace = Trace("x", None, None, labels=[dict(t=1.0, skill="side_eye", bearing=None, note="odd noise, left")])
    assert demo.label_at(trace, 0.9) == ("still", "") and demo.label_at(trace, 1.0) == ("side eye", "odd noise, left") and demo.label_at(trace, 9.0)[0] == "still"
    trace.doing = [dict(t=1.0, skill="side_eye"), dict(t=1.6, skill="still")]
    assert demo.label_at(trace, 1.5)[0] == "side eye" and demo.label_at(trace, 1.7)[0] == "still"

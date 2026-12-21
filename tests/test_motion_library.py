"""Motion-library prototype: episode -> recorded move conversion, writer emulation, retrieval glue.

Synthetic data only, except one test that is skipped when the dataset is not
downloaded. Nothing here talks to a robot.
"""

import inspect
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from reachy_mini.motion.recorded_move import RecordedMove
from reachy_mini.utils import create_head_pose
from scipy.spatial.transform import Rotation

import loopy.motion.moves as reachy_moves
from loopy.motion.expression import FIELDS
from loopy.motion.motion import Motion
from loopy.motion.moves import MoveSpec, MoveTake, analyze_move

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ml(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "research/motion-library"))
    import motion_library

    return motion_library


def states_from_deg(rows):
    """Rows of (x, y, z [m], roll, pitch, yaw, right, left, body [deg]) -> dataset radians."""
    out = np.array(rows, dtype=float)
    out[:, 3:] = np.radians(out[:, 3:])
    return out


def nod_states(n=60, amp=12.0, fps=25, base=(-0.007, 0.0003, 0.004, -0.6, 2.6, 3.0, -8.3, 4.5, 0.5), hz=1.5):
    t = np.arange(n) / fps
    rows = np.tile(np.array(base, dtype=float), (n, 1))
    rows[:, 4] += amp * np.sin(2 * np.pi * hz * t)           # pitch nod
    rows[:, 6] -= 20 * np.sin(np.pi * t / t[-1])             # ears fold back: right more negative ...
    rows[:, 7] += 20 * np.sin(np.pi * t / t[-1])             # ... left more positive
    return states_from_deg(rows)


# --------------------------------------------------------------------------- conversion


def test_head_matrix_is_sdk_create_head_pose(ml):
    rng = np.random.default_rng(0)
    states = np.column_stack([rng.normal(0, 0.01, (20, 3)), rng.normal(0, 0.3, (20, 3)),
                              rng.normal(0, 0.8, (20, 2)), rng.normal(0, 0.3, (20, 1))])
    move = ml.episode_to_move(states, fps=25, description="d")
    assert move["description"] == "d"
    assert move["time"] == pytest.approx([i / 25 for i in range(20)])
    for s, frame in zip(states, move["set_target_data"], strict=True):
        x, y, z, roll, pitch, yaw, right, left, body = s
        expected = create_head_pose(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, degrees=False)
        assert np.allclose(frame["head"], expected, atol=1e-12)
        assert frame["antennas"] == pytest.approx([right, left])      # SDK order, radians
        assert frame["body_yaw"] == pytest.approx(body)                # radians
        assert set(frame) == {"head", "antennas", "body_yaw"}


def test_recorded_move_evaluates_the_dataset_frames(ml):
    states = nod_states()
    move = RecordedMove(ml.episode_to_move(states))
    for i in (0, 7, 31, 58):
        head, ants, body = move.evaluate(i / 25)
        assert np.allclose(head[:3, 3], states[i, :3])
        assert Rotation.from_matrix(head[:3, :3]).as_euler("xyz") == pytest.approx(states[i, 3:6], abs=1e-9)
        assert ants == pytest.approx(states[i, 6:8])
        assert body == pytest.approx(states[i, 8])


def test_move_take_offsets_are_degrees_relative_to_first_frame_with_loopy_signs(ml):
    base = (-0.007, 0.0003, 0.004, -0.6, 2.6, 3.0, -8.3, 4.5, 0.5)  # median first frame of the library
    later = (-0.007, 0.0003, 0.004, -0.6, 2.6 + 10, 3.0 + 15, -8.3 - 30, 4.5 + 30, 0.5 + 5)
    states = states_from_deg([base] * 5 + [later] * 30)
    take = MoveTake(RecordedMove(ml.episode_to_move(states)), MoveSpec("massive", "0"), 1.0, 1.0, 0.0)
    first = take.offsets(1e-6)
    assert all(abs(getattr(first, f)) < 1e-6 for f in FIELDS)          # no jump to the dataset baseline
    held = take.offsets(1.3)                                           # past the 0.4 s fade-in
    # MoveTake takes the rotation relative to frame 0 (R0^-1 R) as Euler angles, which differs
    # from plain Euler differences by a few hundredths of a degree at this baseline.
    assert held.pitch == pytest.approx(10, abs=0.2)                    # + = down, degrees
    assert held.yaw == pytest.approx(15, abs=0.2)                      # + = left
    assert held.right == pytest.approx(-30) and held.left == pytest.approx(30)  # ears fold back, [right, left]
    assert held.body == pytest.approx(5)
    assert held.x == pytest.approx(0) and held.z == pytest.approx(0)


def test_relative_offsets_match_reachy_moves_relative(ml):
    states = nod_states()
    move = RecordedMove(ml.episode_to_move(states))
    _, R0, p0, ant0, body0 = reachy_moves._ref(move)
    rel = ml.relative_offsets(states)
    for i in (0, 10, 33, 58):  # evaluate() refuses t >= the last timestamp
        expected = reachy_moves._relative(*move.evaluate(i / 25), R0, p0, ant0, body0)
        assert rel[i] == pytest.approx([getattr(expected, f) for f in FIELDS], abs=1e-6)


def test_fit_matches_analyze_move(ml):
    states = nod_states(amp=25.0)
    rel = ml.relative_offsets(states)
    ours = ml.fit_factors(rel)["fit"]
    theirs = analyze_move(RecordedMove(ml.episode_to_move(states)))["fit"]
    assert ours == pytest.approx(theirs, rel=0.02)


def test_playback_constants_mirror_loopy(ml):
    assert ml.FADE_S == reachy_moves._FADE
    assert (ml.FIT_PEAK, ml.FIT_VEL, ml.AUTO_FIT) == (reachy_moves._FIT_PEAK, reachy_moves._FIT_VEL,
                                                       reachy_moves._AUTO_FIT)
    source = inspect.getsource(Motion)
    assert 'values["yaw"] - 65' in source and 'values["yaw"] + 65' in source
    assert "0.02 - (time.monotonic() - now)" in source


# --------------------------------------------------------------------------- writer emulation


def _real_playback(clip_states, ml, spec):
    move = RecordedMove(ml.episode_to_move(clip_states))
    motion = Motion(track=False, libraries={"massive": SimpleNamespace(get=lambda _name: move)})
    motion.expression.ease.value = 1
    motion.step(10, 0.02)
    for _ in range(150):
        motion.step(motion.now + 0.02, 0.02)
    origin = np.array([getattr(motion.pose, f) for f in FIELDS])
    assert motion._play_spec(spec, 1.0, motion.now).startswith("Queued")
    assert motion.take is not None
    wall = (len(clip_states) - 1) / 25 / spec.speed
    poses = [origin]
    for _ in range(int(wall / 0.02)):
        pose = motion.step(motion.now + 0.02, 0.02)
        poses.append(np.array([getattr(pose, f) for f in FIELDS]))
    return origin, np.array(poses)


@pytest.mark.parametrize("scale,speed", [(1.0, 1.0), (0.6, 0.7)])
def test_emulator_matches_real_motion_writer(ml, scale, speed):
    # ~250 deg/s peak pitch: well past the 70 deg/s slew, and inside the shell envelope,
    # which the emulator does not model (a deeper nod now reaches it and the writer clamps it;
    # looking up, the worst case's 14 deg rise closes it past about -14, so the nod is short and fast)
    states = nod_states(amp=8.0, hz=5.0)
    spec = MoveSpec("massive", "0", scale=scale, speed=speed, keep_gaze=True, auto=False)
    origin, real = _real_playback(states, ml, spec)
    emu = ml.emulate_take(ml.relative_offsets(states), origin=origin, k=scale, speed=speed)
    n = len(real)
    assert np.abs(real - emu["played"][:n]).max() < 0.01
    bend = ml.distortion({"played": real, "ideal": emu["ideal"][:n]})
    assert bend["head_deg"] > 5 if speed == 1.0 else True        # the writer really does bend it


def test_fit_take_slows_a_fast_clip_until_the_writer_stops_bending_it(ml):
    rel = ml.relative_offsets(nod_states(amp=14.0))
    raw = ml.distortion(ml.emulate_take(rel))
    fitted = ml.fit_take(rel)
    assert ml.material(raw)
    assert fitted["fits"] and fitted["speed"] < 1.0
    assert not ml.material(fitted["distortion"])


# --------------------------------------------------------------------------- retargets


def test_soft_limit_ears(ml):
    rows = [(0, 0, 0, 0, 0, 0, -10, 10, 0)] + [(0, 0, 0, 0, 0, 0, -10 - a, 10 + a, 0) for a in (30, 60, 100, 190)]
    out = ml.soft_limit_ears(states_from_deg(rows))
    rel = np.degrees(out[:, 6:8] - out[0, 6:8])
    assert rel[1] == pytest.approx([-30, 30])                 # below the knee: untouched
    assert rel[2] == pytest.approx([-60, 60])
    assert 60 < rel[3, 1] < rel[4, 1] < ml.EAR_LIMIT_DEG       # monotone, inside the limit
    assert np.allclose(out[:, :6], states_from_deg(rows)[:, :6]) and np.allclose(out[:, 8], 0)


def test_mirror(ml):
    states = nod_states()
    states[:, 5] += np.radians(20)   # turn left
    states[:, 3] += np.radians(8)    # tilt right
    m = ml.mirror_states(states)
    assert np.allclose(ml.mirror_states(m), states)
    rel, mrel = ml.relative_offsets(states), ml.relative_offsets(m)
    for f in ("roll", "yaw", "body", "y"):
        assert mrel[:, ml.IDX[f]] == pytest.approx(-rel[:, ml.IDX[f]], abs=1e-9)
    assert mrel[:, ml.IDX["pitch"]] == pytest.approx(rel[:, ml.IDX["pitch"]], abs=1e-9)
    assert mrel[:, ml.IDX["right"]] == pytest.approx(-rel[:, ml.IDX["left"]])


@pytest.mark.parametrize("query,axis_deg,mirrored", [
    ("look to the left", (0, 0, -25), True),        # clip turns right
    ("look to the left", (0, 0, 25), False),
    ("tilt head to the left", (12, 0, 0), True),     # roll + tilts right
    ("tilt head to the right", (12, 0, 0), False),
    ("look left and right", (0, 0, -25), False),     # both sides named: leave it
    ("nod yes", (0, 0, -25), False),
])
def test_orient_for_query(ml, query, axis_deg, mirrored):
    roll, pitch, yaw = axis_deg
    rows = [(0,) * 9] + [(0, 0, 0, roll * u, pitch * u, yaw * u, 0, 0, 0) for u in np.linspace(0, 1, 20)]
    _, did = ml.orient_for_query(states_from_deg(rows), query)
    assert did is mirrored


def test_describe_names_the_motion(ml):
    assert "nods" in ml.describe(ml.relative_offsets(nod_states(amp=10.0)))
    rows = [(0,) * 9] + [(0, 0, 0, 15 * u, 0, 0, 0, 0, 0) for u in np.linspace(0, 1, 40)]
    assert "tilts head to the right" in ml.describe(ml.relative_offsets(states_from_deg(rows)))


def test_library_name_parsing(ml):
    assert ml.parse_name("123") == (123, False)
    assert ml.parse_name("ep123m") == (123, True)
    spec = ml.take_spec(7, {"scale": 0.8123, "speed": 0.9})
    assert (spec.library, spec.name, spec.scale, spec.speed, spec.auto) == ("massive", "7", 0.812, 0.9, False)


# --------------------------------------------------------------------------- retrieval glue


def test_wordpiece(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "research/motion-library"))
    from embedder import WordPiece

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "cafe", "naive", "un", "##aff", "##able", ",", "!", "tilt",
             "##ing", "left", "'", "t", "don"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    wp = WordPiece(tmp_path / "vocab.txt")
    ids = wp.encode("Café naïve, unaffable TILTING left! don't xyz")
    words = [vocab[i] for i in ids]
    assert words == ["[CLS]", "cafe", "naive", ",", "un", "##aff", "##able", "tilt", "##ing", "left", "!",
                     "don", "'", "t", "[UNK]", "[SEP]"]
    assert len(wp.encode("left " * 50, max_len=8)) == 8


def test_search_dedupes_prompts_and_filters_usable(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "research/motion-library"))
    import index as idx

    vecs = np.eye(4, dtype=np.float32)[[0, 0, 1, 2]]
    rows = [{"id": f"r{i}", "source": "s", "prompt": p, "idea": ""} for i, p in enumerate(["a", "a", "b", "c"])]
    n = len(rows)
    prof = {k: np.zeros((n, 9)) for k in ("lo", "hi")}
    prof.update({k: np.ones(n) for k in ("duration", "fit", "scale", "speed")})
    prof.update({k: np.zeros(n, bool) for k in ("near_empty", "long", "persona", "material_raw",
                                                "ears_retargeted")})
    prof["fits"] = np.ones(n, bool)
    prof["usable"] = np.array([False, True, True, True])
    prof["motion"] = np.array(["Motion: nods."] * n)
    index = idx.Index("m", "prompt", vecs, rows, prof, {})
    q = np.array([[0.9, 0.3, 0.1, 0]], dtype=np.float32)
    embedder = SimpleNamespace(encode=lambda text, query=False: q)
    hits = idx.search(index, embedder, "x", k=3)
    assert [h["episode"] for h in hits] == [0, 2, 3]           # episode 1 repeats prompt "a"
    hits = idx.search(index, embedder, "x", k=3, usable_only=True)
    assert [h["episode"] for h in hits] == [1, 2, 3]


DATA = Path("~/loopy-data/external/reachy-mini-massive-motion-library").expanduser()


@pytest.mark.skipif(not (DATA / "meta/teacher_rows.jsonl").exists(), reason="dataset not downloaded")
def test_real_library_loads_and_converts(ml):
    lib = ml.load_library(DATA)
    assert len(lib) == 10872 and lib.states.shape == (1344777, 9)
    move = lib.get("0")
    assert len(move.timestamps) == lib.lengths[0] and math.isclose(move.timestamps[1], 0.04)
    assert lib.get("0m") is not move

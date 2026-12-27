"""What is taught is true, in view and not yet stale. Readers are compared at equal false alarms, and late readings arrive late."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70 import train_context as C
from body_gym.v70.context import NAMES, SLOW, four, heads
from body_gym.v70.contract import Actor, Event, Music, Situation, Sound, Speech
from body_gym.v70.situation import CATALOG, generate

from loopy.judgment.looks import KINDS

HI = NAMES.index


def scene(**more):
    return Situation("train-000001-0", "train", "x", 20.0, "home", "room", "at_home", 1, **more)


def always(who, times):
    return np.ones(len(times), bool)


def true_at(s, looked, in_view=always, late=0.36):
    looked = np.asarray(looked, float)
    return C.happening(looked, looked - late, *C.spans(s, in_view))


def test_a_wave_is_true_once_it_can_be_told_and_the_pictures_have_arrived():
    s = scene(events=[Event(5.0, "wave", "p1", evident=5.5, end=7.0)], actors=[Actor("p1", "person", "person:x", [(0, 0, 0, 1)], [(4.8, 7.0, "wave")])])
    got = true_at(s, [4.0, 5.6, 5.9, 7.3, 9.0, 12.0])[:, HI("wave")]
    assert got.tolist() == [0, -1, 1, 1, -1, 0]  # before, half raised, told, still going, only in the older pictures, over


def test_what_happens_outside_the_picture_is_taught_to_nobody():
    s = scene(events=[Event(5.0, "point", "p1", evident=5.5, end=6.0), Event(5.0, "bang", "sound", evident=5.05, end=5.8)], sounds=[Sound(5.0, "a", "Slam", 0.0, end=5.8)])
    got = true_at(s, [6.0], lambda who, times: np.zeros(len(times), bool))[0]
    assert got[HI("point")] == -1 and got[HI("bang")] == 1  # a sound needs no view


def test_someone_who_leaves_was_in_view_only_before():
    s = scene(events=[Event(5.0, "leave", "p1", evident=5.6, end=6.6)])
    assert true_at(s, [6.5], lambda who, times: times < 5.3)[0, HI("leave")] == 1


def test_a_thud_of_something_seen_is_no_mistake_but_a_dull_noise_is():
    thud = scene(sounds=[Sound(5.0, "a", "Thump_and_thud", 0.0, end=5.5)])
    dull = replace(thud, events=[Event(5.0, "nothing", "sound", text="Rain", evident=5.4)])
    assert true_at(thud, [5.5])[0, HI("bang")] == -1 and true_at(dull, [5.5])[0, HI("bang")] == 0
    assert not C.quiet(true_at(thud, [5.5]))[0] and C.quiet(true_at(dull, [5.5]))[0]


def test_a_song_that_plays_on_is_music_and_nothing_new():
    s = scene(music=[Music(-3.0, "song/s001", 15.0, pauses=[(9.0, 10.0)])])
    got = true_at(s, [3.0, 8.0, 9.5, 12.0, 16.0])
    assert got[:, HI("music")].tolist() == [1, 1, -1, 1, -1]
    assert got[0, HI("music_start")] == -1  # with three seconds of sound it could have just begun
    assert C.quiet(got).tolist() == [False, True, True, True, False]


def test_two_lines_at_once_and_a_voice_from_somebody_in_view():
    line = [("hello", 0.0, 1.5)]
    s = scene(speech=[Speech(5.0, "p1", "hello", words=line), Speech(6.0, "loopy", "hello", words=line)], events=[Event(5.0, "speech", "p1", end=6.5, evident=6.0)])
    seen, unseen = true_at(s, [6.2])[0], true_at(s, [6.2], lambda who, times: np.zeros(len(times), bool))[0]
    assert seen[HI("speech")] == 1 and seen[HI("overlap")] == -1 and seen[HI("voice_offscreen")] == 0 and unseen[HI("voice_offscreen")] == -1


def test_no_reader_is_marked_on_what_its_question_says_and_play_takes_only_what_it_names():
    assert not {"own_speech", "directive", "nothing", "silence"} & set(NAMES) and KINDS < set(NAMES)


def test_what_is_heard_counts_from_when_the_microphone_brings_it():
    s = scene(events=[Event(5.0, "bang", "sound", evident=5.05, end=5.2), Event(5.0, "wave", "p1", evident=5.05, end=5.2)])
    got = C.happening(np.array([5.0, 5.1]), np.array([5.1, 5.0]), *C.spans(s, always))
    assert got[:, HI("bang")].tolist() == [-1, 1] and got[:, HI("wave")].tolist() == [1, -1]


def test_the_four_parts_of_a_state_do_not_drown_each_other_and_padding_counts_for_nothing():
    torch = pytest.importorskip("torch")
    h, some = torch.randn(2, 9, 768), torch.arange(9) < 7
    some, image = some.repeat(2, 1), (torch.arange(9) < 3).repeat(2, 1)
    loud = h.clone()
    loud[:, 7:], loud[:, :3] = 1e4, 1e3 * h[:, :3]
    a, b = (four(x, some & image, some & ~image) for x in (h, loud))
    assert a.shape == (2, 2 * 768) and torch.allclose(a, b, atol=1e-3)


def test_rare_kinds_are_drawn_more_often_and_quiet_keeps_its_share():
    now = np.zeros((6000, len(NAMES)), np.int8)
    now[:900, HI("bang")], now[900:909, HI("point")] = 1, 1
    w = C.balance(now)
    assert w.sum() == pytest.approx(1) and w[909:].sum() == pytest.approx(C.QUIET_SHARE)
    assert 3 < w[905] / w[0] < 20


def test_no_reader_gains_by_naming_everything():
    rng = np.random.default_rng(0)
    now = np.zeros((4000, len(NAMES)), np.int8)
    now[np.arange(2000), rng.integers(0, 5, 2000)] = 1
    table = dict(now=now, scene=rng.integers(0, 40, 4000))
    bold, timid = np.full(now.shape, 0.9), np.where(now == 1, 0.02, 0.01) + 1e-4 * rng.random(now.shape)
    said, false = C.crossed(bold + 1e-4 * rng.random(now.shape), table)
    assert false[2000:].mean() == pytest.approx(C.ALARMS, abs=0.03) and said[now == 1].mean() < 0.15
    assert C.crossed(timid, table)[0][now == 1].mean() == 1  # small chances are fine when they are in the right order


def test_false_names_are_counted_by_the_minute_and_in_busy_moments_too():
    now, p = np.zeros((40, len(NAMES)), np.int8), np.zeros((40, len(NAMES)))
    table = dict(now=now, episode=np.repeat([0, 1], 20), at=np.tile(np.arange(20) * 60 / 38, 2), scene=np.repeat([0, 1], 20))  # half a minute each
    now[5:10, HI("wave")], now[12:14, HI("reach")] = 1, -1
    p[5:10, HI("wave")] = p[12:14, HI("reach")] = 0.9  # true, and what nobody could say
    p[6:9, HI("bang")] = p[18:22, HI("point")] = 0.9  # false during a wave, and false across two scenes
    assert C.false_a_minute(p, table, 0.5) == pytest.approx(3)
    assert C.false_a_minute(p, table, np.where(table["episode"] == 0, 0.5, 1.0)) == pytest.approx(2)


def test_chances_can_be_believed_after_settling():
    torch = pytest.importorskip("torch")
    rng, net = np.random.default_rng(0), heads(8)
    true = rng.normal(-1, 2, (20000, len(NAMES)))
    now = (rng.random(true.shape) < 1 / (1 + np.exp(-true))).astype(np.int8)
    with torch.no_grad():
        net["now"].weight.zero_()
        net["now"].bias.fill_(1.0)
    C.settle(net, 3 * true + 2, now)  # three times too sure, and tilted
    a, b = 1 / 3, -2 / 3
    assert net["now"].bias.detach().numpy() == pytest.approx(a + b, abs=0.08)
    assert C.off_by(1 / (1 + np.exp(-(3 * true + 2))), now) > 2 * C.off_by(1 / (1 + np.exp(-true)), now)


def test_a_delay_runs_from_when_it_could_be_told():
    table = dict(episode=np.array([0, 0, 0, 1]), at=np.array([4.9, 5.3, 5.8, 5.2]))
    said = np.zeros((4, len(NAMES)), bool)
    said[[0, 2, 3], HI("wave")] = True
    assert C.delays(said, table, np.array([[0, HI("wave"), 5.0], [1, HI("bang"), 5.0]])).tolist() == [pytest.approx(0.8), np.inf]


def test_a_reading_counts_from_when_it_lands_and_keeps_its_age():
    reads = np.array([[0.0, 0.25], [0.25, 0.6]])
    slow = C.attach(reads, np.stack([np.full(SLOW, 1.0), np.full(SLOW, 2.0)]), 10)
    assert slow[:3, SLOW + 1].tolist() == [0, 0, 0]  # 0.08, 0.16 and 0.24 s
    assert slow[3, 0] == 1 and slow[3, SLOW] == pytest.approx(0.32)
    assert slow[6, 0] == 1 and slow[7, 0] == 2 and slow[7, SLOW] == pytest.approx(0.64 - 0.25)


@pytest.mark.skipif(not CATALOG.exists(), reason="needs the recorded voices, sounds and people")
def test_branches_count_once_and_an_event_belongs_to_the_scene_it_happens_in(tmp_path):
    from body_gym.v70 import episodes
    from body_gym.v70.watch import RulesController

    (tmp_path / "train").mkdir()
    for s in generate("train", 3, episodes.assets()[0])[:2]:
        _, hear50, trace = episodes.play(s, RulesController())
        np.savez_compressed(tmp_path / f"train/{s.id}.npz", **episodes.episode(s, trace, hear50))
    files, table, events = C.survey(tmp_path, "train")
    parted = json.loads(str(np.load(files[1])["situation"]))["diverge"]
    second = table["episode"] == 1
    assert (table["again"][second] == (table["at"][second] < parted)).all() and not table["again"][~second].any()
    assert set(table["scene"]) == {0} and (events[events[:, 0] == 1, 2] >= parted).all() and (events[:, 0] == 0).any()


@pytest.mark.skipif(not CATALOG.exists(), reason="needs the recorded voices, sounds and people")
def test_a_scene_with_a_sealed_sound_teaches_nobody():
    of = {split: next(r for r in C._catalog().data["sounds"] if r["split"] == split) for split in ("train", "sealed")}
    mine, sealed = (replace(scene(), room=sorted(C._catalog().rooms["train"])[0], sounds=[Sound(5.0, r["asset"], r["kind"], 0.0, end=5.5)]) for r in of.values())
    assert C.of_its_split(mine) is mine
    with pytest.raises(ValueError, match=of["sealed"]["asset"]):
        C.of_its_split(sealed)


def test_readers_that_saw_other_looks_are_not_compared(tmp_path):
    table = dict(episode=np.arange(40), look=np.arange(40), scene=np.arange(40), at=np.arange(40.0), now=np.zeros((40, len(NAMES)), np.int8))
    for name, shift in (("one", 0), ("other", 1)):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "dev.npz", p=np.zeros((40, len(NAMES))), events=np.zeros((0, 3)), **{**table, "look": table["look"] + shift})
    with pytest.raises(ValueError, match="other looks"):
        C.judge(SimpleNamespace(episodes=tmp_path / "one", out=tmp_path / "other", others=[]))


def test_a_batch_holds_the_looks_asked_for_and_little_padding(tmp_path):
    pytest.importorskip("torch")
    ids = np.full((5, C.LONGEST), -1, np.int32)
    for i in range(5):
        ids[i, : 10 * (i + 1)] = i
    np.lib.format.open_memmap(tmp_path / "dev-given.npy", "w+", np.float16, (5, C.LONGEST, 4))[:] = np.arange(5)[:, None, None]
    np.savez(tmp_path / "dev.npz", ids=ids, events=np.zeros((0, 3)), now=np.zeros((5, len(NAMES)), np.int8))
    fed = C.Fed(tmp_path, "dev")
    rows, (given, got) = fed.collate([3, 1])
    assert rows.tolist() == [3, 1] and given.shape == (2, 64, 4) and given[:, 0, 0].tolist() == [3, 1] and (got >= 0).sum(1).tolist() == [40, 20]

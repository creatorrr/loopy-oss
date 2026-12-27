"""Hearing must be causal, must not startle at Loopy itself, and must keep sealed sounds out of training."""

import json
import math

import numpy as np
import pytest
from body_gym.v70 import hearing, music, soundscape
from body_gym.v70.arena import Episode
from body_gym.v70.beat import BeatTracker
from body_gym.v70.contract import (
    HZ,
    RATE,
    Actor,
    Music,
    Situation,
    Sound,
    Speech,
)
from body_gym.v70.hearing import COL, Hearing, features
from body_gym.v70.soundscape import (
    Library,
    Placed,
    classify,
    directions,
    measure,
    mix,
    render,
)
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from loopy.sound.room import WEIGHTS as EARS
from loopy.sound.room_worker import Room

trained = pytest.mark.skipif(not hearing.WEIGHTS.exists(), reason="ear weights are not installed")
packed = pytest.mark.skipif(not (soundscape.HOME / "catalog.json").exists(), reason="sound catalog is not installed")


def burst(seconds=0.15, level=0.5, lo=300, hi=3000, seed=0):
    t = np.arange(int(seconds * RATE)) / RATE
    noise = sosfilt(butter(2, (lo, hi), "bandpass", fs=RATE, output="sos"), np.random.default_rng(seed).standard_normal(len(t)))
    return level * noise / np.abs(noise).max() * np.exp(-t / 0.05)


def babble(seconds, seed=0):
    """Speech-like: gliding harmonics in irregular syllables."""
    rng = np.random.default_rng(seed)
    out, t = np.zeros(int(seconds * RATE)), 0.0
    while t < seconds - 0.4:
        n = int(rng.uniform(0.08, 0.3) * RATE)
        f = np.cumsum(np.linspace(rng.uniform(90, 240), rng.uniform(90, 240), n)) / RATE
        syllable = sum(np.sin(2 * np.pi * k * f) / k for k in range(1, 20)) * np.hanning(n)
        a = int(t * RATE)
        out[a : a + n] += 0.1 * syllable[: len(out) - a]
        t += n / RATE + rng.exponential(0.12)
    return out


def scene(seconds=8.0, seed=1):
    song = music.compose("tune-00003", 20)
    return mix([Placed(1.0, 0.1 * song.pcm, 40.0), Placed(4.0, burst(), -60.0)], seconds, seed=seed, own=[Placed(2.0, babble(3))])


def weights():
    return hearing.WEIGHTS if hearing.WEIGHTS.exists() else None


@pytest.mark.parametrize("cut", [137, 300])
def test_rewriting_the_future_changes_no_earlier_feature_or_beat(cut):
    a = scene()
    room, own = a.room.copy(), a.own.copy()
    rng = np.random.default_rng(0)
    for x in (room, own):
        x[cut * hearing.TICK :] = rng.integers(-32768, 32767, len(x) - cut * hearing.TICK)
    before, after = features(a.room, a.own, weights()), features(room, own, weights())
    assert np.array_equal(before[:cut], after[:cut])
    assert not np.array_equal(before[cut:], after[cut:])
    if weights():
        assert np.array_equal(BeatTracker().push(before)[:cut], BeatTracker().push(after)[:cut])


def test_streaming_in_uneven_pieces_gives_the_batch_numbers():
    a = scene(5.0)
    ear, rows, at, rng = Hearing(weights()), [], 0, np.random.default_rng(2)
    while at < len(a.room):
        n = int(rng.integers(1, 1500))
        rows.append(ear.push(a.room[at : at + n], a.own[at : at + n]))
        at += n
    assert np.array_equal(np.concatenate(rows), features(a.room, a.own, weights()))


def test_loopy_does_not_startle_at_itself_but_hears_a_bang_while_talking():
    own = [Placed(2.0, babble(6, seed=4) * 1.5)]
    alone = mix([], 9, seed=3, own=own)
    both = mix([Placed(5.0, burst(), 30.0)], 9, seed=3, own=own)
    quiet, bang = features(alone.room, alone.own, None), features(both.room, both.own, None)
    talking = slice(2 * HZ, 8 * HZ)
    assert quiet[talking, COL["own"]].max() > 0.5
    assert np.mean(quiet[talking, COL["jump"]] > 0.5) < 0.01
    assert bang[5 * HZ : 5 * HZ + 6, COL["jump"]].max() > 1.0


def test_the_same_noise_is_counted_and_a_different_one_is_new():
    same, other = burst(seed=5), burst(0.3, lo=3500, hi=6000, seed=6)
    a = mix([Placed(t, same, 0.0) for t in (2.0, 4.0, 6.0)] + [Placed(8.0, other, 0.0)], 10, seed=9)
    f = features(a.room, a.own, None)[:, COL["repeats"]]
    assert [f[int(t * HZ) + 6] for t in (2, 4, 6, 8)] == [0, 1, 2, 0]


def test_siblings_share_every_sample_before_they_diverge():
    song = 0.1 * music.compose("tune-00003", 20).pcm
    talk = Placed(1.0, babble(3), 20.0, speech=True)
    base = mix([talk, Placed(2.0, song, 0.0)], 9, room="den", seed=5)
    branches = (
        mix([talk, Placed(2.0, song, 0.0), Placed(5.0, burst(), -90.0)], 9, room="den", seed=5),
        mix([talk, Placed(2.0, song, 0.0, end=5.0)], 9, room="den", seed=5),
        mix([talk, Placed(2.0, song, 0.0)], 9, room="den", seed=5, own=[Placed(5.0, babble(2))]),
        mix([talk, Placed(2.0, song, 0.0)], 12, room="den", seed=5),
    )
    for b in branches[:3]:
        assert np.array_equal(base.room[: 5 * RATE], b.room[: 5 * RATE]) and not np.array_equal(base.room[5 * RATE :], b.room[5 * RATE :])
    assert np.array_equal(base.room, branches[3].room[: 9 * RATE])


def test_a_farther_source_is_quieter_and_the_microphone_clips_without_wrapping():
    near, far = (mix([Placed(1.0, burst(), 0.0, d)], 3, seed=2).room for d in (0.5, 3.0))
    assert np.abs(near[RATE:]).max() > 2 * np.abs(far[RATE:]).max()
    loud = mix([Placed(1.0, 30 * burst(), 0.0)], 3, seed=2).room
    assert loud.max() == 32767 and loud.min() == -32768


def test_direction_is_relative_to_the_head_folds_the_back_and_grows_old():
    talk = Placed(1.0, babble(4), 60.0, speech=True)
    a = mix([talk], 9, seed=1)
    ahead, turned = directions(a, 0.0, seed=1), directions(a, 60.0, seed=1)
    during = slice(2 * HZ, 4 * HZ)
    assert not ahead[: 1 * HZ, 0].any()
    assert abs(np.median(ahead[during, 1]) - 60) < 12 and abs(np.median(turned[during, 1])) < 12
    a.bearings[:] = 120.0  # behind to the left reads like ahead to the left
    assert abs(np.median(directions(a, 0.0, seed=1)[during, 1]) - 60) < 12
    assert ahead[int(5.9 * HZ), 3] > 0.5 and not ahead[-1, 0]
    assert np.all(np.diff(np.flatnonzero(np.diff(ahead[during, 3]) < 0)) % 5 == 0)  # refreshed at 10 Hz


def test_events_start_at_the_event_and_not_at_the_handling_noise_before_it():
    x = np.concatenate([1e-4 * np.random.default_rng(0).standard_normal(RATE), burst(), np.zeros(RATE)])
    x[2000:2400] += 0.01  # a rustle long before
    m = measure(x)
    assert abs(m["onset"] - 1.0) < 0.012 and m["attack"] < 0.03 and m["snr"] > 40


def test_kinds_never_straddle_splits():
    assert not soundscape.BROAD & set(soundscape.KIND)
    above = {c: set() for c in (*soundscape.KIND, *soundscape.BROAD)} | {"Siren": {"Alarm"}}
    assert classify(["Alarm", "Siren"], above) == ("Siren", "alarm")
    assert classify(["Bark", "Dog", "Animal"], above) == ("Dog", "animal")
    assert classify(["Dog", "Laughter"], above) is None
    with pytest.raises(ValueError):
        classify(["Theremin"], above)


@packed
def test_catalog_is_licensed_attributed_and_split_by_kind():
    rows = json.loads((soundscape.HOME / "catalog.json").read_text())
    assert {r["licence"] for r in rows} == {"CC0", "CC-BY"}
    assert all("by-nc" not in r["licence_url"] and "sampling" not in r["licence_url"] and r["author"] for r in rows)
    assert all(r["split"] == soundscape.part_of(r["kind"], r["id"]) for r in rows)
    apart = {part: {r["kind"] for r in rows if r["split"] == part} - soundscape.COMPANY for part in ("sealed", "train")}
    assert not apart["sealed"] & apart["train"]
    credits = (soundscape.HOME / "ATTRIBUTION.md").read_text()
    assert all(r["source"] in credits for r in rows[::50])


def test_beats_are_exact_where_the_drums_land():
    name = next(n for n in music.names("train", 200) if music.compose(n, 4).style == "house")
    song = music.compose(name, 30)
    rise = np.maximum(np.diff(np.abs(song.pcm[: len(song.pcm) // 80 * 80]).reshape(-1, 80).max(1)), 0)
    on = np.array([rise[max(0, int(b * 200) - 2) : int(b * 200) + 5].max() for b in song.beats[4:-4]])
    off = np.array([rise[int(b * 200) + 12 : int(b * 200) + 19].max() for b in song.beats[4:-4]])
    assert np.median(on) > 3 * np.median(off)
    assert set(song.downbeats) <= set(song.beats) and np.array_equal(song.pcm, music.compose(name, 30).pcm)


def test_songs_vary_and_recordings_of_one_song_share_a_split():
    songs = [music.compose(n, 12) for n in music.names("train", 24)]
    assert len({s.style for s in songs}) > 7 and len({s.meter for s in songs}) == 3
    tempo = [60 / np.median(np.diff(s.beats)) for s in songs]
    assert min(tempo) < 80 and max(tempo) > 150
    assert music.song_split(music.Path("queen-we-will-rock-you.ogg")) == music.song_split(music.Path("queen-we-will-rock-you-official.ogg"))
    assert all(music.song_split(music.Path(f"{s}.ogg")) != "train" for s in ("eminem-lose-yourself", "yesterday", "titanic"))


def test_copied_rhythms_carry_the_time_of_every_tap():
    song = music.rhythm("rhythm-7")
    for t in song.beats:
        a = int(t * RATE)
        assert np.abs(song.pcm[a : a + 320]).max() > 4 * np.abs(song.pcm[max(0, a - 160) : a]).max()


@trained
def test_tracker_locks_predicts_ahead_and_lets_go():
    song = music.compose(next(n for n in music.names("dev", 80) if music.compose(n, 4).style == "dnb"), 24)
    a = mix([Placed(2.0, 0.1 * song.pcm, 0.0)], 32, seed=4)
    tracker, ahead = BeatTracker(), []
    rows = features(a.room, a.own)
    for i, row in enumerate(rows):
        tracker.push(row[None])
        if 10 * HZ < i < 20 * HZ and i % 10 == 0:  # this song falls silent for 0.7 s, and the beat with it
            ahead += tracker.predict(3)[-1:].tolist()
    beats = song.beats + 2
    marks = np.array(tracker.marks)
    heard = beats[(beats > 6) & (beats < 24)]
    assert np.mean([np.abs(marks - b).min() < 0.07 for b in heard]) > 0.9
    assert len(ahead) > 44 and np.median([np.abs(beats - t).min() for t in ahead]) < 0.04  # up to three beats early
    assert not np.any(marks > 26 + 2.0)
    assert len(tracker.predict()) == 0


@trained
def test_talk_and_noise_do_not_make_a_beat():
    """For the whole of the ears. The tracker alone takes the even syllables of this babble for one."""
    a, room = mix([Placed(1.0, babble(18, seed=8), 10.0, speech=True)], 20, seed=6), Room(EARS)
    told = [room.hear(i / 50, a.room[320 * i : 320 * (i + 1)].astype(float)) for i in range(len(a.room) // 320)]
    assert not any(t["beat"] or any(kind.startswith("music") for kind, _ in t["seen"]) for t in told)


@packed
def test_a_situation_renders_with_sounds_at_their_events():
    library = Library()
    bang = max(library.find("train", kind="Slam"), key=lambda r: r["snr"])
    s = Situation("x", "train", "t", 8.0, "den", "desk", "p", 3, sounds=[Sound(5.0, "fsd/" + bang["id"], "Slam", 30.0)],
                  actors=[Actor("a", "person", "p1", [(0.0, 0.0, 0.0, 1.0), (8.0, 40.0, 0.0, 2.0)])],
                  music=[Music(1.0, "tune-00003", 4.0)])
    f = features(*[getattr(render(s, library), k) for k in ("room", "own")], None)
    jump = f[:, COL["jump"]]
    assert jump[5 * HZ - 10 : 5 * HZ - 1].max() < 0.5 < jump[5 * HZ : 5 * HZ + 6].max()


@pytest.mark.parametrize("seconds", [17.4, 16.1, 8.2, 17.39, 9.99])
def test_sound_and_body_have_equally_many_ticks(seconds):
    s = Situation("x", "train", "t", seconds, "den", "desk", "p", 3, actors=[Actor("a", "person", "", [(0.0, 0.0, 0.0, 1.0), (20.0, 40.0, 0.0, 2.0)])])
    audio = render(s, Library())
    assert audio.levels.shape[1] * hearing.TICK == len(audio.room) == Episode(s).ticks * hearing.TICK


@pytest.fixture
def voices(tmp_path):
    """One take: half a second of spoken stage direction, then three words of a different pitch each."""
    def tone(hz, seconds):
        return 0.3 * np.sin(2 * math.pi * hz * np.arange(int(seconds * RATE)) / RATE)
    take = np.concatenate([tone(300, 0.5), tone(500, 0.4), np.zeros(1600), tone(700, 0.4), np.zeros(1600), tone(900, 0.4)])
    wavfile.write(tmp_path / "line.wav", RATE, (take * 32767).astype(np.int16))
    words = [["One", 0.0, 0.3], ["two", 0.5, 0.8], ["three.", 1.0, 1.3]]
    (tmp_path / "voices.json").write_text(json.dumps([dict(id="line", cut=0.5, words=words)]))
    return Library(speech=tmp_path), words


def strength(x, hz):
    return np.abs(np.exp(-2j * np.pi * hz * np.arange(len(x)) / RATE) @ x.astype(float)) / max(1, len(x))


def test_a_line_starts_after_its_stage_direction_and_stops_where_it_was_cut_off(voices):
    library, words = voices
    own = {}
    for n in (3, 2):
        s = Situation("x", "train", "t", 4.0, "den", "desk", "p", 3, speech=[Speech(1.0, "loopy", "", "line.wav", words[:n])])
        own[n] = render(s, library).own
    assert strength(own[3][: 2 * RATE], 300) < 0.01 * strength(own[3][: 2 * RATE], 500)
    assert strength(own[3], 900) > 100 and not own[2][2 * RATE :].any()
    assert np.array_equal(own[3][: int(1.97 * RATE)], own[2][: int(1.97 * RATE)])  # "two" is whole, tail included


def test_a_song_can_already_be_playing_when_the_scene_opens():
    song = 0.1 * music.compose("tune-00003", 20).pcm
    whole, late = (mix([Placed(t, song, 0.0, end=t + 9)], 10 + t, seed=5) for t in (0.0, -4.0))
    assert late.levels[0, 0] > 0.003 and np.allclose(whole.levels[0, 4 * HZ : 9 * HZ], late.levels[0, : 5 * HZ], rtol=1e-4)
    assert late.levels[0, -HZ // 2 :].max() < 0.1 * late.levels[0, : 5 * HZ].max()

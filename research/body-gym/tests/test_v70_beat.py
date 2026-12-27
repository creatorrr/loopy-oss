"""The beat must have the right tempo in every metre, last as long as the song, stop with it and mark its drops."""

from itertools import islice

import numpy as np
import pytest
from body_gym.v70 import beat, music
from body_gym.v70.beat import (
    COLUMNS,
    STEP,
    BeatTracker,
    _feels,
    _let_go,
    _verdicts,
    is_beat,
    joined,
)
from body_gym.v70.contract import HZ, RATE
from body_gym.v70.hearing import HOME, WEIGHTS, features
from body_gym.v70.soundscape import VOICES, Library, Placed, loudspeaker, mix

from loopy.motion.dance import SURE
from loopy.sound.hearing import BANDS, COL, Hearing, Net

trained = pytest.mark.skipif(not (WEIGHTS.exists() and beat.DECODER.exists()), reason="the ear or its decoder is not installed")


def songs(style, seconds=24, wanted=()):
    """Steady training songs in a style whose sections include those wanted. None of them taught the decoder."""
    for name in music.names("train", 2140)[1500:]:
        if music.compose(name, 4).style == style:
            found = music.compose(name, seconds)
            kinds = {kind for at, kind in found.sections if at < seconds - 4}
            if set(wanted) <= kinds and "tempo_change" not in kinds:
                yield found


def level(x, loud):
    return loud * x / np.sqrt(np.mean(x**2))


def track(audio):
    """Rows of the tracker, and at each tick whether there was a beat to dance to."""
    tracker, out, on = BeatTracker(), [], []
    for row in features(audio.room, audio.own):
        out.append(tracker.push(row[None])[0])
        on.append(len(tracker.predict(2)) == 2)
    return tracker, np.array(out), np.array(on)


def babble(seconds, seed=0):
    """Speech-like: gliding harmonics in irregular syllables."""
    rng = np.random.default_rng(seed)
    out, t = np.zeros(int(seconds * RATE)), 0.0
    while t < seconds - 0.4:
        n = int(rng.uniform(0.08, 0.3) * RATE)
        f = np.cumsum(np.linspace(rng.uniform(90, 240), rng.uniform(90, 240), n)) / RATE
        a = int(t * RATE)
        out[a : a + n] += (sum(np.sin(2 * np.pi * k * f) / k for k in range(1, 20)) * np.hanning(n))[: len(out) - a]
        t += n / RATE + rng.exponential(0.12)
    return out


@trained
@pytest.mark.parametrize("style", ["sixeight", "jig", "swing"])
def test_beats_divided_in_three_do_not_sound_half_again_as_fast(style):
    right = []
    for s in islice(songs(style), 3):
        _, out, _ = track(mix([Placed(1.0, level(s.pcm, 0.05))], 25, seed=1))
        heard = np.median(out[12 * HZ : 24 * HZ, COLUMNS.index("bpm")])
        true = 60 / np.median(np.diff(s.beats[(s.beats > 11) & (s.beats < 23)]))
        right.append(abs(heard / true - 1) < 0.04)
    assert sum(right) >= 2


@trained
def test_looking_back_brings_it_away_from_the_off_beat():
    """Within two seconds. The filter alone takes twice as long."""
    found = []
    for s in islice(songs("rock"), 3):
        rows, last = features(mix([Placed(1.0, level(s.pcm, 0.05))], 25, seed=1).room), []
        for looks in (True, False):
            tracker = BeatTracker()
            tracker.back = tracker.back if looks else None
            tracker.push(rows[: 8 * HZ])
            phase, period, _ = tracker.best()
            tracker._believe(period * STEP, (phase + 0.5) % 1 * period * STEP)
            tracker.push(rows[8 * HZ : 10 * HZ])
            last.append(is_beat(s.beats, tracker.best()[1] * STEP, tracker.predict(1)[0] - 1))
        found.append(last)
    looked, held = np.sum(found, 0)
    assert looked >= 2 and looked > held


@trained
@pytest.mark.parametrize("style, three", [("waltz", True), ("rock", False), ("house", False)])
def test_a_waltz_is_heard_to_count_to_three(style, three):
    told, ones = [], []
    for s in islice(songs(style), 4):
        tracker, bars = BeatTracker(), []
        for i, row in enumerate(features(mix([Placed(1.0, level(s.pcm, 0.05))], 22, seed=1).room)):
            tracker.push(row[None])
            if i > 12 * HZ and (bar := tracker.next_bar()) is not None:
                bars.append(np.abs(s.downbeats + 1 - bar).min() < 0.1)
        told.append(len(bars) > 5 * HZ)
        ones += bars
    assert sum(told) >= 3 if three else not any(told)
    assert not three or np.mean(ones) > 0.6


@trained
def test_it_is_sure_of_a_plain_beat_and_not_before_it_has_looked():
    sure = []
    for s in islice(songs("rock"), 3):
        tracker = BeatTracker()
        for row in features(mix([Placed(1.0, level(s.pcm, 0.05))], 14, seed=1).room):
            before = tracker.found
            tracker.push(row[None])
            if tracker.found and not before:
                assert tracker.sure == tracker.UNTRIED < SURE
        sure.append(tracker.sure)
    assert np.median(sure) > 0.8


@trained
@pytest.mark.skipif(not (HOME / "songs.json").exists(), reason="needs the recorded songs")
def test_recorded_songs_out_of_a_small_loudspeaker_are_music():
    """A compressed speaker can lose the bass, making a song sound like noise."""
    heard = []
    for k, name in enumerate(("katy-perry-fireworks", "feel-the-magic-in-the-air", "michael-jackson-thriller", "las-ketchup")):
        x = level(Library().song(f"song/{name}").pcm[: 14 * RATE], 0.09)
        audio = mix([Placed(1.0, 2 * loudspeaker(x, np.random.default_rng(k % 2)))], 14, seed=1, array=True)
        heard.append((features(audio.room, audio.own)[4 * HZ :, COL["music"]] > 0.5).mean())
    assert np.mean(heard) > 0.9


def test_two_ears_in_one_net_say_what_each_says_alone_and_the_surer_one_is_believed(tmp_path):
    """A long drum intro can fool the small-speaker detector."""
    rng, paths = np.random.default_rng(0), []
    for n in (5, 9):
        w = dict(wi=(3 * n, 2 * BANDS), wh=(3 * n, n), bi=(3 * n,), bh=(3 * n,), wo=(4, n), bo=(4,), mean=(2 * BANDS,), scale=(2 * BANDS,))
        paths.append(tmp_path / f"{n}.npz")
        np.savez(paths[-1], **{k: 0.3 * rng.standard_normal(shape) for k, shape in w.items()})
    np.savez(tmp_path / "both.npz", **joined(*paths))
    one, other, both = Net(paths[0]), Net(paths[1]), Hearing(tmp_path / "both.npz")
    for x in rng.standard_normal((40, 2 * BANDS)).astype(np.float32):
        a, b = one(x), other(x)
        np.testing.assert_allclose(both._heard(x), [*(a if a[2] >= b[2] else b)[:3], b[3]], atol=1e-5)


@trained
def test_a_voice_louder_than_the_song_does_not_take_the_beat_away():
    s = next(songs("house", 20))
    voice = Placed(8.0, level(babble(3), 0.2), 60.0, 0.7, speech=True)
    _, _, on = track(mix([Placed(1.0, level(s.pcm, 0.02)), voice], 20, seed=2))
    assert on[7 * HZ : 19 * HZ].mean() > 0.97


@trained
def test_the_beat_ends_with_the_song_and_returns_with_it():
    s = next(songs("rock"))
    pcm = level(s.pcm, 0.05)
    pcm[int(12 * RATE) : int(14 * RATE)] = 0
    tracker, _, on = track(mix([Placed(1.0, pcm)], 29, seed=3))
    assert on[12 * HZ : 13 * HZ - 5].all()
    assert not on[int(13.4 * HZ) : 15 * HZ].any() and not on[int(25.4 * HZ) :].any()
    assert on[int(16.5 * HZ) : 24 * HZ].all()
    assert not any(13.4 < m < 15 or m > 25.4 for m in tracker.marks)


@trained
def test_a_drop_is_marked_once_on_its_beat_and_a_build_up_before_it():
    s = next(songs("house", 30, wanted=("build", "drop")))
    tracker, out, _ = track(mix([Placed(1.0, level(s.pcm, 0.05))], 31, seed=4))
    parts = [(at + 1, kind) for at, kind in s.sections if kind != "tempo_change"]
    drops = [at for at, kind in parts if kind == "drop" and 5 < at < 28]
    for at in drops:
        assert sum(abs(d - at) < 0.15 for d in tracker.drops) == 1
        assert min(abs(d - b - 1) for d in tracker.drops for b in s.beats) < 0.07
    assert out[:, COLUMNS.index("drop")].sum() == len(tracker.drops)
    (a, b) = next((a, b) for (a, kind), (b, _) in zip(parts, parts[1:], strict=False) if kind == "build")
    build = out[:, COLUMNS.index("build")]
    assert build[int((a + 0.5) * HZ) : int(b * HZ)].mean() > 0.8 > 0.2 > build[: int((a - 0.5) * HZ)].mean()


@trained
@pytest.mark.skipif(not (HOME / "songs.json").exists() or not VOICES.exists(), reason="needs the recorded voices")
@pytest.mark.parametrize("screen", [False, True])
def test_talk_is_no_music_and_brings_no_beat_and_no_drop(screen):
    """On a television too. An ear that had only heard songs out of small loudspeakers took a sixth of what people say there for music."""
    library, rng, taken = Library(), np.random.default_rng(1), []
    lines = [v for v in library.voiced.values() if v["split"] == "dev" and v["who"] != "loopy"]
    for room in range(6):
        said, t = [], 0.5
        while t < 16:
            x = library.load(lines[rng.integers(len(lines))]["id"] + ".wav")
            said.append(Placed(t, 1.5 * loudspeaker(x, rng) if screen else x, 10.0, 1.2, speech=True))
            t += len(x) / RATE + 0.2
        audio = mix(said, 18, seed=room, array=True)
        tracker, _, on = track(audio)
        assert not tracker.drops
        taken.append(((features(audio.room, audio.own)[2 * HZ :, COL["music"]] > 0.5).mean(), on.mean()))
    assert (np.mean(taken, 0) < 0.05).all()


def test_songs_join_the_feel_that_explains_them_whatever_their_style():
    rng, far = np.random.default_rng(0), 2 * beat.NEAR + 1

    def song(*strong):
        """Counts of one song: activations are high on the beat and at these 24ths of it, low elsewhere."""
        chance = np.full((len(beat.LEVELS) + 1, far + beat.FAR), 0.01)
        chance[0], chance[-1, [beat.NEAR, *(far + c for c in strong)]] = 1, 5
        return rng.poisson(100 * chance / chance.sum(0))

    halves, thirds = [song(12) for _ in range(6)], [song(8, 16) for _ in range(6)]
    feel = _feels(np.array(halves + thirds), ["rock"] * 6 + ["sixeight"] * 4 + ["rock"] * 2)
    assert set(feel[:6]) == {3} and set(feel[6:]) == {1}


def test_the_net_learns_a_songs_own_silence_build_up_and_drop():
    sections = [(0.0, "verse"), (4.0, "stop"), (6.0, "build"), (8.0, "drop"), (12.0, "break"), (14.0, "tempo_change")]
    y, w = _verdicts(22 * HZ, 1.0, 0.2, 17.0, sections)
    playing, build, drop = y.T

    def at(t):
        return int(t * HZ)

    assert not playing[: at(1.2)].any() and playing[at(1.3) : at(5)].all() and playing[at(7.1) : at(17)].all()
    assert not playing[at(5.1) : at(7)].any() and not playing[at(17.1) :].any()
    assert build[at(7.1) : at(9)].all() and build.sum() == 2 * HZ
    assert drop[at(9.1) : at(9.5)].all() and drop.sum() == round(0.6 * HZ)
    assert not w[at(17) + 1, 0] and w[at(17.2) :, 0].all()  # the sound dies away within this time
    assert not _verdicts(22 * HZ, 1.0, 0.2, 17.0, [])[1][at(2) : at(16), 1:].any()  # nobody marked this one


def test_a_beat_lost_in_the_songs_own_silence_is_no_fault():
    sure = np.ones(20 * HZ, bool)
    for a, b in ((4, 4.2), (8.1, 10), (15.3, 20)):  # lost once, silent in a pause, and let go 0.3 s after the end
        sure[int(a * HZ) : int(b * HZ)] = False
    lost, seconds, noticed = _let_go(sure, 2, 15, [(8, 10)])
    assert lost == 1 and abs(noticed - 0.3) < 0.03 and abs(seconds - (13 - 2.65)) < 0.05
    assert _let_go(sure, 2, 15, [])[0] == 2

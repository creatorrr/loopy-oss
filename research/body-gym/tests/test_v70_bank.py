import itertools
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70 import bank_build as build
from body_gym.v70.arena import Performer, run
from body_gym.v70.bank import HZ, STARTER, Bank
from body_gym.v70.contract import (
    CLAMP,
    FIELDS,
    MUSICAL,
    SKILLS,
    SLEW,
    Event,
    Music,
    Reaction,
    Situation,
)
from body_gym.v70.plant import Plant
from body_gym.v70.score import Reading, score_dance
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

from loopy.judgment.watch import LASTS, LASTS_ELSE
from loopy.motion import reach
from loopy.motion.body import AWAKE, Pose
from loopy.motion.motion import Motion
from loopy.motion.motion_stream import EVERY, Beat, MotionStream

FULL = Path.home() / "loopy-gym/bank.npz"
# The gestures the rules ask for most, in the mood they most often ask for them.
COMMON = dict(look="curious", glance="curious", listen="calm", nod="calm", tilt="curious", perk_up="delighted", inspect="curious", lean_in="tender", ear_perk="curious",
              ear_flick="calm", droop="sad", giggle="delighted", laugh="delighted", greet="delighted", bounce="delighted", side_eye="suspicious", startle="startled",
              flinch="startled", think="curious", daydream="calm", check_in="playful", shy="shy", grumble="sulky", sulk="sulky", shake="calm")


@pytest.fixture(scope="module")
def bank():
    return Bank()


def test_uneven_browser_timestamps_become_even_motion_with_its_accents():
    rng = np.random.default_rng(3)
    keys = np.arange(0, 12, .5)
    nod = PchipInterpolator(keys, np.where(np.arange(len(keys)) % 2, 12., 0.))  # down and up once a second
    refreshed = np.arange(0, 11, .02)
    stamps, rows = [], []
    for k, t in enumerate(refreshed):
        late = .12 if k % 60 in (10, 11, 12, 13, 14) else 0  # a stall that delivers its rows together
        sent = max(t + rng.uniform(0, .006) + late * (1 - (k % 60 - 10) / 5), stamps[-1] if stamps else 0)
        row = np.zeros(9)
        row[1] = nod(t) + rng.normal(0, .1)
        stamps += [sent, sent + .004]  # every pose is polled twice
        rows += [row, row]
    x, holes = build.steady(np.array(stamps), np.array(rows))
    t = np.arange(len(x)) / HZ + stamps[0]
    assert not holes
    assert np.sqrt(np.mean((x[:, 1] - nod(t)) ** 2)) < .6
    for beat in keys[1:21:2]:
        near = abs(t - beat) < .2
        assert t[near][x[near, 1].argmax()] == pytest.approx(beat, abs=.05)
        assert x[near, 1].max() > 11.4


def dancer(period, offset, seconds=60, lead=0.):
    """A head that lands a stroke on every beat of an audio clock that runs ``offset`` late."""
    hits = np.arange(0, seconds, period)
    x = np.zeros((int(seconds * HZ), 9))
    x[:, 0] = PchipInterpolator(hits + offset - lead, np.where(np.arange(len(hits)) % 2, 9., -9.), extrapolate=False)(
        np.arange(len(x)) / HZ)
    take = build.Take("someone--songs", f"song{period}", "Recorded 2026-05-01", "Apache-2.0", np.nan_to_num(x), [])
    take.heard = dict(beats=hits.tolist(), down=list(range(0, len(hits), 4)), meter=4, steady=1.)
    return take


def test_one_offset_is_found_per_recording_and_a_dancers_lead_survives_it():
    takes = [dancer(.47, .22), dancer(.52, .22), dancer(.61, .22), dancer(.66, .22, lead=.06)]
    build.align(takes)
    assert [t.offset for t in takes[:3]] == pytest.approx([.22] * 3, abs=.03)
    early = [t % 1 for d in build.bars(takes[3]) for t, w in
             [((s - d.first_beat) * d.tempo / 60, w) for s, w in d.accents] if w > .6]
    assert np.median(early) > .85  # still ahead of the beat, by part of the .06 s


def test_a_late_dancers_strokes_are_put_on_the_beat_and_a_vague_one_is_left_alone():
    nod = np.zeros((101, 9))
    nod[:, 1] = 6 * np.cos(2 * np.pi * (np.arange(101) / HZ - .12) / .5)  # four dips, 0.12 s after each beat
    clear, late, lead = build.on_beat(nod, 2., 120., 0.)
    assert clear > .9 and lead == "pitch" and late == pytest.approx(.12, abs=.03)
    nod[:, 1] = 6 * np.cos(2 * np.pi * 3.5 * (np.arange(101) / HZ) ** 1.5)
    clear, late, _ = build.on_beat(nod, 2., 120., 0.)
    assert clear < .5 and late == 0


def test_a_lost_beat_does_not_move_the_rest_of_the_bars():
    score = np.where(np.arange(64) % 4 == 0, 2., -.5)
    score = np.delete(score, 30)
    where, _ = build.bar_path(score, 4)
    assert np.flatnonzero(where == 0).tolist() == np.flatnonzero(score > 0).tolist()


def test_takes_of_one_song_share_a_split():
    def split(library, name):
        return build.Take(library, name, "", "", np.zeros((9, 9)), []).split

    assert split("a--music", "eminem-lose-yourself") == split("b--moves", "eminem-lose-yourself")
    assert split("a--music", "queen-we-will-rock-you") == split("a--music", "queen-we-will-rock-you-official")
    assert split("a--x", "happy-birthday") == split("a--y", "joyeux-anniversaire-la-chorale-des-minions")
    assert split("a--q", "pirates-of-the-caribbean") == split("a--s", "pirate-of-caribbean")


@pytest.mark.parametrize("path", [STARTER, FULL])
def test_bank_is_whole_and_sources_stay_in_one_split(path):
    if not path.exists():
        pytest.skip("the full bank lives outside the repository")
    bank = Bank(path)
    without = {"freeze"} | ({"shiver"} if path == FULL else set())  # a freeze stops where it is, and the full bank is older than the shiver
    assert not [s for s in SKILLS if s not in without and not bank.clips(s, "train")]
    assert len(bank.by_id) == len(bank.all)
    splits, meanings = defaultdict(set), defaultdict(set)
    for c in bank.all:
        splits[c.source].add(c.split)
        meanings[c.source].update(c.skills)
        assert set(c.skills) <= set(SKILLS) and c.axes or c.skills == ("hold",)
        assert len(c.samples) >= c.seconds * HZ and np.isfinite(c.samples).all()
        if c.tempo:
            assert c.beats * 60 / c.tempo == pytest.approx(c.seconds, abs=.01)
    assert max(map(len, splits.values())) == 1
    assert {k: v for k, v in meanings.items() if len(v) > 1} == {}  # not even two cuts of one recording mean two things


def test_starter_bank_ships_only_train_clips_with_a_clear_licence(bank):
    assert STARTER.stat().st_size + STARTER.with_suffix(".json").stat().st_size < 4e6
    assert {c.split for c in bank.all} == {"train"}
    assert {c.licence for c in bank.all if not c.source.startswith("authored/")} == {"Apache-2.0"}


def test_writer_accepts_every_stored_size_it_was_given(bank):
    rng = random.Random(5)
    clips = [bank.pick(s, rng=rng) for s in ("nod", "startle", "scan", "sneeze", "laugh", "droop", "side_eye", "perk_up")]
    clips += [bank.pick(s, tempo=118, rng=rng) for s in ("groove", "sway", "headbang")]
    for c in clips:
        for (yaw, pitch, body), size in list(zip(bank.gazes.values(), c.fit, strict=True))[::2]:
            assert build.passes(c.samples.astype(float), (yaw, pitch, body), size), (c.id, yaw)


def test_faster_playback_stays_inside_the_writer_at_the_size_the_bank_gives(bank):
    rng = random.Random(8)
    for skill, tempo in (("groove", 124), ("shake", .9), ("greet", .9)):
        c = bank.pick(skill, tempo=tempo, rng=rng)
        rate = c.rate[1]
        path = np.array([c.sample(t) for t in np.arange(0, c.seconds, rate / HZ)])
        assert build.passes(path.astype(float), (0, 0, 0), bank.size(c, rate=rate) * .99), c.id


def test_swaying_needs_no_beat_and_has_other_clips_when_there_is_one(bank):
    rng = random.Random(2)
    free = {bank.pick("sway", "tender", .4, .2, rng) for _ in range(40)}
    assert {c.tempo for c in free} == {0.} and {c.licence for c in free} == {"Apache-2.0"} and len(free) >= 5
    assert not any(c.stays for c in free)
    for c in free:  # round and round about the middle
        assert (abs(c.exit[0] - c.entry[0]) * build.SEEN).max() < 2 and abs(c.samples[:, 0].max() + c.samples[:, 0].min()) < 1
    assert all(bank.pick("sway", "tender", .4, 96, rng).tempo for _ in range(40))
    assert set(bank.clips("sway")) > free


def test_sad_and_tender_moments_are_often_played_by_a_human_hand(bank):
    rng = random.Random(6)
    for skill, mood in (("droop", "sad"), ("sway", "tender"), ("daydream", "tender")):
        picked = [bank.pick(skill, mood, .5, .2, rng) for _ in range(60)]
        human = [c for c in picked if c.licence != "original"]
        assert len(human) >= 20 and len({c.id for c in human}) >= 2 and all(mood in c.moods for c in picked), skill


def test_everything_fits_travel_and_speed_from_the_awake_pose(bank):
    limit, speed = (np.array([d[f] for f in FIELDS]) for d in (CLAMP, SLEW))
    for c in bank.all:
        assert (abs(c.samples + build.REST) <= limit + 1e-6).all(), c.id
        assert (abs(np.diff(c.samples, axis=0)) * HZ <= speed + 1e-3).all(), c.id


def test_pick_repeats_for_a_seed_and_avoids_recent_clips(bank):
    def run(seed):
        rng, recent = random.Random(seed), []
        for _ in range(12):
            recent.append(bank.pick("groove", "playful", .7, 120, rng, avoid=recent[-6:]).id)
        return recent

    assert run(1) == run(1) != run(2)
    assert all(a not in run(1)[max(0, i - 6):i] for i, a in enumerate(run(1)))
    only = bank.clips("hold")
    assert bank.pick("hold", avoid=[c.id for c in only]) in only
    assert bank.pick("no such skill") is None


def test_no_take_ever_serves_two_skills(bank):
    """Forty performers, each asked for every gesture in every mood: whoever saw one take could name the skill."""
    shown = defaultdict(set)
    for seed, skill in itertools.product(range(40), SKILLS):
        rng = random.Random(seed)
        for mood in ("curious", "delighted", "sad", "startled", "shy"):
            if clip := bank.pick(skill, mood, rng.random(), 110 if skill in MUSICAL else rng.random(), rng):
                shown[clip.source].add(skill)
    assert {k: v for k, v in shown.items() if len(v) > 1} == {}


def test_a_size_never_swaps_the_recording(bank):
    for skill in set(SKILLS) - MUSICAL - {"freeze"}:
        for seed in range(6):
            assert len({bank.pick(skill, "curious", size, .5, random.Random(seed)).id for size in (0., .3, .6, 1.)}) == 1, skill


def test_common_gestures_come_in_several_takes_and_never_twice_running(bank):
    for skill, mood in COMMON.items():
        rng = random.Random(3)
        ids = [bank.pick(skill, mood, .5, .5, rng).id for _ in range(60)]
        assert len(set(ids)) >= 3, skill
        assert all(a != b for a, b in itertools.pairwise(ids)), skill


def test_repeats_differ_as_a_persons_do():
    """The same person's claps varied by about 12% in size and 48 ms in time."""
    drawn = {d.id: d for d in build.authored()}
    size, late = [], []
    for name, d in drawn.items():
        first, plus, _ = name.partition("+")
        if plus:
            axis = (np.ptp(drawn[first].x, axis=0) * build.SEEN).argmax()
            size.append(np.ptp(d.x[:, axis]) / np.ptp(drawn[first].x[:, axis]))
            late.append((len(d.x) - len(drawn[first].x)) / HZ)
    assert .08 < np.std(size) < .18 and abs(np.mean(size) - 1) < .05
    assert .04 < np.std(late) < .2


def test_what_only_goes_along_gives_way_before_the_gesture():
    t = np.linspace(0, 1, 101)[:, None]
    bump = np.sin(np.pi * t) ** 2
    raw = bump * [0, 26, 0, 0, 0, 0, .006, 0, -.012]  # a deep bow that also leans and sinks, which leaves the chin no room
    job = raw, np.isin(FIELDS, ("pitch",)), False
    rows = build.made(*job, *build.fitted(job)[:2])
    assert np.ptp(rows[:, 1]) > .9 * 26
    assert rows[:, 8].min() > -.001  # it no longer sinks as well


def test_a_head_that_rises_never_has_to_yield_and_one_that_looks_up_cranes_first():
    t = np.linspace(0, 1, 101)[:, None]
    raw = np.sin(np.pi * t) ** 2 * [0, -10, 0, 0, 0, 0, 0, 0, .012]  # chin up at a face, which touches behind unless the head comes forward
    job = raw, np.isin(FIELDS, ("roll",)), False
    keep, way, _ = build.fitted(job)
    rows = build.made(*job, keep, way)
    assert np.ptp(rows[:, 1]) > .9 * 10 and np.ptp(rows[:, 8]) > .9 * .012 and rows[:, 6].max() > .008
    assert np.ptp(build.made(*job, .5, build.YIELDS[-1])[:, 8]) > .9 * .012  # the shell is below


def test_a_take_without_ears_can_take_on_the_posture_of_its_mood():
    rows = build.tinted(np.zeros((60, 9)), "shy")
    assert not rows[0].any() and abs(np.diff(rows, axis=0)).max() < 4
    np.testing.assert_allclose(rows[-1], build.TINT * (build.MOODS["shy"] - build.REST))
    assert {sign for _, _, sign, _, _ in build.WANTED.values()} >= {"^", "+"}


def test_only_the_moments_that_are_too_quick_take_longer():
    calm, snap = np.linspace(0, 6, 51), np.linspace(6, 24, 11)[1:]  # 6 degrees a second, then 90
    raw = np.zeros((111, 9))
    raw[:, 1] = np.r_[calm, snap, np.full(50, 24.)]
    rows = build.within(raw, False)
    assert np.ptp(rows[:, 1]) == pytest.approx(24, abs=.1)
    assert abs(np.diff(rows[:, 1])).max() * HZ <= SLEW["pitch"]
    np.testing.assert_allclose(rows[:40, 1], raw[:40, 1], atol=.05)
    music = build.within(raw, True)
    assert len(music) == len(raw) and np.ptp(music[:, 1]) < 18  # a dance keeps its time and gives up size


@pytest.mark.parametrize("bpm", [72, 96, 124, 150, 176])
def test_music_gets_phrases_that_can_keep_its_tempo(bank, bpm):
    rng = random.Random(bpm)
    for skill in sorted(MUSICAL - {"conducted", "copy_rhythm"}):
        c = bank.pick(skill, "delighted", .6, bpm, rng)
        rate = bpm * c.octave(bpm) / c.tempo
        assert c.tempo and c.rate[0] <= rate <= c.rate[1], (skill, c.id, rate)


def test_music_prefers_phrases_that_mark_the_beat(bank):
    rng = random.Random(1)
    picked = np.mean([bank.pick("groove", "", .6, 110, rng).clear for _ in range(80)])
    assert picked > np.mean([c.clear for c in bank.clips("groove")]) + .1


@pytest.mark.parametrize("skill,least", [("groove", .5), ("headbang", .5), ("sway", .4), ("antenna_dance", .4)])
def test_a_dance_is_visibly_on_the_beat_after_writer_and_servo(bank, skill, least, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    rows = []
    for seed, bpm in enumerate((80, 100, 120, 145, 165)):
        beats = np.arange(1., 15., 60 / bpm).tolist()
        song = Situation(f"dance{bpm}", "dev", "dance", 16., "", "", "", seed, events=[Event(1., "music_start")],
                         music=[Music(1., "song", 15., beats=beats)])
        dance = [Reaction("start", skill, mood="playful", intensity=.6)]
        judge = SimpleNamespace(privileged=True, reset=lambda s: None, beat=None)

        def decide(seen, judge=judge, beats=beats, bpm=bpm, dance=dance):
            judge.beat = next((Beat(b, 60 / bpm) for b in beats if b >= seen.now), None)
            return [(seen.now, dance[0])] if seen.tick == 60 else []

        judge.decide = decide
        trace = run(song, Performer(judge), plant=Plant(seed), perceive=lambda *_: None)
        rows += score_dance(song, trace, Reading(trace.measured), {0: dance})
    assert np.median([r["sync"] for r in rows]) > least
    assert np.median([abs(r["lag_s"]) for r in rows]) < .06


# ----- what a person across the desk sees --------------------------------------------------------

FEELINGS = dict(
    sympathy=(("droop", "sad"), ("bow", "tender"), ("listen", "tender"), ("lean_in", "tender")),
    curiosity=(("inspect", "curious"), ("tilt", "curious"), ("peek", "curious"), ("ear_perk", "curious")),
    joy=(("perk_up", "delighted"), ("bounce", "delighted"), ("greet", "delighted"), ("giggle", "playful"), ("laugh", "delighted"), ("wiggle", "delighted")),
    suspicion=(("side_eye", "suspicious"), ("doubt", "suspicious")),
)


class Body:
    """Stream, production writer and a servo as the fit has it, looking at somebody."""

    def __init__(self, bank, seed, look=(0., -8.)):
        self.motion = Motion(AWAKE, track=False, reach_model="refined")
        self.motion.reach.reset({k: getattr(AWAKE, k) for k in FIELDS if k not in ("right", "left")}, 0.)
        self.stream = MotionStream(bank, self.motion.reach, seed=seed, clock=lambda: 0.)
        self.motion.body_policy = SimpleNamespace(can_follow_face=lambda now: False, effect=None,
                                                  sample=lambda now, hold: Pose(*self.stream.sample(now).tolist()))
        self.plant, self.look, self.tick, self.seen = Plant(seed), look, 0, []
        self.plant.reset(np.array([getattr(AWAKE, f) for f in FIELDS]))
        self.stream.react(0., Reaction("start", "look", "p", look[0]))
        self.run(1.4)

    @property
    def now(self):
        return self.tick / HZ

    def run(self, seconds, beat=lambda now: None):
        for _ in range(round(seconds * HZ)):
            if self.tick % EVERY == 0:
                self.stream.refresh(self.now, self.motion.pose, {"p": (self.now, *self.look)}, beat(self.now))
            pose = self.motion.step(self.now, 1 / HZ)
            self.seen.append(self.plant.step([getattr(pose, f) for f in FIELDS]))
            self.tick += 1
        return np.array(self.seen, float) * [1, 1, 1, 1, 1, 1, 1000, 1000, 1000]


def silhouette(rows, start):
    """Numbers about shape and rhythm, with left and right folded together and the pose before the cue as zero."""
    d = rows[start:] - rows[start - 10:start].mean(0)
    end, ears = d[-30:].mean(0), np.sort([-rows[-30:, 4].mean(), rows[-30:, 5].mean()])
    chin = np.diff(d[:, 1][::4])
    bounces = (np.diff(np.sign(chin[abs(chin) > .5])) != 0).sum()
    return np.array([end[1] / 4, abs(end[0]) / 4, abs(end[2]) / 5, end[6] / 3, end[8] / 3, *ears / 25, d[:, 1].max() / 4, bounces])


def test_four_feelings_can_be_told_apart_with_the_words_covered(bank, monkeypatch):
    """A viewer who knows a feeling from some of its gestures recognizes it in one never seen before."""
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    plays = []
    for name, ways in FEELINGS.items():
        for seed in range(12):
            rng = np.random.default_rng(seed)
            skill, mood = ways[seed % len(ways)]
            body = Body(bank, seed, (float(rng.uniform(-25, 25)), float(rng.uniform(-12, -3))))
            start = body.tick
            body.stream.react(body.now, Reaction("start", skill, "p", body.look[0], mood, float(rng.uniform(.4, .75)),
                                                 .25 if name == "sympathy" else .6))
            plays.append((name, skill, silhouette(body.run(2.8), start)))
    right = [min((p for p in plays if p[1] != skill), key=lambda p, s=shape: np.abs(p[2] - s).sum())[0] == name
             for name, skill, shape in plays]
    assert np.mean(right) >= .7


@pytest.mark.parametrize("skill", ["groove", "sway", "headbang"])
def test_a_freeze_stops_the_measured_head_on_the_cut(bank, skill, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for seed in range(4):
        body, period = Body(bank, seed), .5 + .07 * seed
        body.stream.react(body.now, Reaction("start", skill, "p", 0., "delighted", .7))
        body.run(4. + .13 * seed, beat=lambda now, p=period: Beat(p * np.ceil(now / p), p))
        cut = body.tick
        body.stream.react(body.now, Reaction("start", "freeze", "sound", 40., hold_s=1.2))
        head = body.run(2.)[cut + round(.35 * HZ):, :4]
        assert np.ptp(head, axis=0).max() < 1.5  # out of the largest moves of a dance the robot settles a little later than its orders


@pytest.mark.parametrize("kind", ["start", "catch", "wince"])
def test_a_reflex_shows_in_the_measured_pose_within_a_quarter_of_a_second(bank, kind, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for wait in range(EVERY):
        still, body = (Body(bank, 3) for _ in range(2))
        for b in (still, body):
            b.run(wait / HZ)
        at = body.tick
        assert body.stream.reflex(body.now, kind, bearing=-30.)
        moved = abs(body.run(.3) - still.run(.3))[at:]
        assert np.flatnonzero((moved > [2, 2, 3, 4, 8, 8, 2, 2, 2]).any(1))[0] / HZ < .25


def stroke(bank, skill, mood, seed, size=.6, tempo=.5):
    """The measured head and ears from the cue on, and when they first come within 70% of their farthest."""
    body = Body(bank, seed)
    start = body.tick
    body.stream.react(body.now, Reaction("start", skill, "p", body.look[0], mood, size, tempo))
    rows = body.run(3.6)
    moved = (rows[start:] - rows[start - 5:start].mean(0)) * [1, 1, 1, .7, .25, .25, .6, .6, .6]
    far = np.sqrt((moved[:, np.isin(FIELDS, build.OWN[skill].split())] ** 2).sum(1))
    return moved, np.argmax(far > .7 * far.max()) / HZ


@pytest.mark.parametrize("skill", sorted(set(COMMON) - {"daydream"}))
def test_the_stroke_that_defines_a_gesture_comes_in_time_after_the_servo(bank, skill, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    when = [stroke(bank, skill, COMMON[skill], seed, tempo=.9 if skill in ("startle", "flinch") else .5)[1] for seed in range(3)]
    assert np.median(when) <= LASTS.get(skill, LASTS_ELSE)


def test_one_nod_can_be_counted_and_so_can_a_laugh(bank, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")

    def dips(skill, mood, seed, least):
        return len(find_peaks(eyes(stroke(bank, skill, mood, seed)[0] / [1, 1, 1, 1, 1, 1, .6, .6, .6]), prominence=least)[0])

    assert [dips("nod", "calm", seed, 5) for seed in range(6)] == [1] * 6
    assert min(dips("agree_big", "delighted", seed, 3) for seed in range(6)) >= 2
    assert min(dips("giggle", "delighted", seed, 2) for seed in range(6)) >= 3 and min(dips("laugh", "delighted", seed, 3) for seed in range(6)) >= 2


def eyes(rows):
    """Where the eyes are in the drawn panel, in pixels downwards: .95 for a degree of chin and 1.2 for a millimetre of neck."""
    return .95 * rows[:, 1] - 1.2 * rows[:, 8]


def test_two_counted_nods_are_two_quick_nods(bank, monkeypatch):
    """Two that take four seconds are two slow bows."""
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for seed in range(6):
        body = Body(bank, seed)
        start = body.tick
        for _ in range(2):
            body.stream.react(body.now, Reaction("start", "nod", "", None, "calm", .6, .5), asked="")
            body.run(.16)
            while body.stream.status(body.now)["stage"] == "play":
                body.run(.08)
        rows = body.run(.4)[start:]
        assert len(rows) < 2.9 * HZ and len(find_peaks(eyes(rows), prominence=8)[0]) == 2


def test_a_nod_and_a_dance_show_from_the_front(bank, monkeypatch):
    """The neck comes up first and goes down with the chin."""
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for skill, mood, size, least in (("nod", "calm", .6, 19), ("nod", "calm", .2, 11), ("agree_big", "delighted", .6, 19), ("bounce", "delighted", .6, 16)):
        travel = [np.ptp(eyes(stroke(bank, skill, mood, seed, size)[0] / [1, 1, 1, 1, 1, 1, .6, .6, .6])) for seed in range(6)]
        assert np.median(travel) > least, skill
    for c in (c for c in (*bank.clips("nod"), *bank.clips("agree_big")) if "nod.0" not in c.id):  # the counted one has no time for it
        low = c.samples[:, 1].argmax()
        assert c.samples[:low, 8].max() > .004 and c.samples[low, 8] < c.samples[:low, 8].max() - .005, c.id
    for skill in ("groove", "headbang"):
        body = Body(bank, 2)
        body.stream.react(body.now, Reaction("start", skill, "p", 0., "delighted", .62))
        rows = body.run(9., beat=lambda now: Beat(.6 * np.ceil(now / .6), .6))[-300:]
        assert np.median([np.ptp(eyes(rows[i:i + 60])) for i in range(0, 300, 60)]) > 9, skill  # on every beat
        assert skill == "headbang" or np.median([np.ptp(rows[i:i + 60, 0]) for i in range(0, 300, 60)]) > 14  # and from side to side as well


def test_the_ears_clap_together_above_the_head(bank, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for c in bank.clips("applaud"):
        right, left = -c.samples[:, 4] + 10, c.samples[:, 5] + 10  # degrees out from upright
        assert min(right.min(), left.min()) < -15 and max(right.max(), left.max()) > 30, c.id
    for seed in range(4):
        ears = stroke(bank, "applaud", "delighted", seed)[0]
        assert len(find_peaks(-(ears[:, 5] - ears[:, 4]), prominence=5)[0]) >= 2


def test_a_hiccup_comes_twice(bank, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for seed in range(4):
        neck = stroke(bank, "hiccup", "playful", seed)[0][:, 8]
        assert len(find_peaks(neck, prominence=1.5)[0]) >= 2


def test_sad_news_lets_the_ears_fall_at_once_whatever_went_before(bank, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    late = []
    for seed, before in enumerate(("greet", "look", "think", "bounce", "side_eye", "listen")):
        body = Body(bank, seed, (15., -8.))
        body.stream.react(body.now, Reaction("start", before, "p", 15., "calm", .6, .5), asked="")
        body.run(1.)
        start = body.tick
        body.stream.react(body.now, Reaction("start", "droop", "p", 15., "sad", .6, .2), keep=("yaw", "body"))
        rows = body.run(2.5)[start:]
        late.append(np.argmax(np.minimum(-rows[:, 4], rows[:, 5]) > 45) / HZ)
        assert min(-rows[-1, 4], rows[-1, 5]) > 60
    assert np.median(late) < 1.1


def test_ears_that_hang_stay_down_for_a_sulk_and_for_comforting(bank, monkeypatch):
    """After a scolding it winced, perked up for half a second and only then sulked, which took the hurt back."""
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for before, after in ((("flinch", "sad", .5), ("sulk", "sulky", .6)), (("droop", "sad", .6), ("sulk", "sulky", .6)), (("droop", "sad", .6), ("lean_in", "tender", .5))):
        for seed in range(3):
            body = Body(bank, seed)
            body.stream.react(body.now, Reaction("start", before[0], "p", 0., *before[1:], .4))
            body.run(1.1)
            start = body.tick
            body.stream.react(body.now, Reaction("start", after[0], "p", 0., *after[1:], .3), keep=("yaw", "body"))
            out = np.minimum(-(rows := body.run(2.4))[:, 4], rows[:, 5])[start + 9:]  # what was promised is played first
            assert out.min() > out[0] - 6 and out[-1] > 45, (before, after, seed)
    body = Body(bank, 0)  # to forgive is to come up again
    body.stream.react(body.now, Reaction("start", "sulk", "p", 0., "sulky", .6, .3))
    body.run(2.)
    body.stream.react(body.now, Reaction("start", "peek", "p", 0., "tender", .5, .4))
    assert min(-(end := body.run(2.4)[-1])[4], end[5]) < 45


def test_a_wince_throws_out_both_ears_although_one_was_pricked(bank, monkeypatch):
    """It ran on the way it was going, across the head to the other side, or stayed where it was."""
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for seed in range(8):
        body = Body(bank, seed)
        body.stream.react(0., Reaction("start", "ear_perk", "p", 0., "curious", .7, .6))
        body.run(1.)
        start = body.tick
        body.stream.reflex(body.now, "wince", bearing=0.)
        body.stream.react(body.now, Reaction("start", "flinch", "p", 0., "sad", .6, .8), keep=("yaw", "body"))
        out = body.run(1.4)[start:, 4:6] * (-1, 1)
        assert out.max(axis=0).min() > 35 and out.min() > -30, (seed, out.max(axis=0), out.min(axis=0))


def test_a_start_does_not_falter_between_the_reflex_and_the_gesture(bank, monkeypatch):
    """On the robot both come on the same tick. The ears went out by reflex, waited and went on, which was no start."""
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for skill, seed in itertools.product(("startle", "flinch"), range(4)):
        body = Body(bank, seed)
        start = body.tick
        assert body.stream.reflex(body.now, "start", bearing=30.)
        body.stream.react(body.now, Reaction("start", skill, "", None, "startled", .8, .95))
        rows = body.run(.9)[start:]
        out = np.minimum(-rows[:, 4], rows[:, 5])
        far = int(np.argmax(out > 40))
        assert 0 < far < .45 * HZ and np.diff(out)[8:far].min() > .8, (skill, seed)


def test_a_second_look_at_somebody_it_was_looking_at_starts_with_looking_away(bank, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for seed in range(3):
        body = Body(bank, seed, (12., -8.))
        start = body.tick
        body.stream.react(body.now, Reaction("start", "double_take", "p", 12., "startled", .6, .6))
        yaw = body.run(2.6)[start:, 2]
        assert np.ptp(yaw) > 10 and abs(yaw[-1] - yaw[0]) < 7


def test_a_sulk_and_a_doze_keep_the_chin_down_before_a_face(bank, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for skill, mood in (("sulk", "sulky"), ("doze", "sleepy")):
        body = Body(bank, 1, (12., -10.))
        start = body.tick
        body.stream.react(body.now, Reaction("start", skill, "p", 12., mood, .6, .4))
        assert body.run(2.)[start:, 1].max() > 11
        if skill == "sulk":
            assert body.run(5.)[start + 100:, 1].min() > 10


def test_a_daydream_drifts_to_both_sides(bank):
    """To one side and back, twice, was a question."""
    for c in bank.all:
        if c.skills[0] == "daydream" and "calm" in c.moods:
            assert c.samples[:, 0].min() < -5 and c.samples[:, 0].max() > 5, c.id


def test_a_daydreamer_turns_away_with_its_whole_body_and_comes_back(bank, monkeypatch):
    monkeypatch.setattr(reach, "_ACTIVE", "refined")
    for seed in range(4):
        body = Body(bank, seed)
        start = body.tick
        body.stream.react(body.now, Reaction("start", "daydream", "self", None, "calm", .5, .3))
        rows = body.run(6.)[start:]
        away = abs(rows[-100:, 2:4]).mean(0)
        assert away.min() > 14 and abs(rows[-1, 0]) > 4  # head and torso, and the head has gone over to one side
        out = np.sort(abs(rows[-1, 4:6]))
        assert out[0] > 25 and out[1] > out[0] + 15  # the ears have sunk, one farther than the other
        settled = rows[-150:, 0]
        assert np.ptp(settled) < 6  # and there it stays. It does not sway
        body.stream.react(body.now, Reaction("start", "look", "p", 0.))
        assert abs(body.run(2.5)[-1, 2]) < 6


def test_loopy_shows_that_it_listens(bank, monkeypatch):
    """A cocked posture, ears that lift at a pause, one ear turned to whoever trails off, and back again when they go on."""
    monkeypatch.setattr(reach, "_ACTIVE", "refined")

    def reached(body, skill, mood, size, seconds):
        body.stream.react(body.now, Reaction("start", skill, "p", 0., mood, size, .45, 1.))
        return body.run(seconds)[-round(seconds * HZ):]

    def ears(rows):
        return np.stack([-rows[:, 4], rows[:, 5]], 1)

    for seed in range(3):
        body = Body(bank, seed)
        listening = reached(body, "listen", "calm", .3, 2.5)
        assert np.ptp(listening[:, 0]) > 4 or np.ptp(listening[:, 1]) > 4
        lifted = ears(reached(body, "ear_perk", "calm", .35, 1.4))
        assert lifted[-10:].max() < 5
        nod = reached(body, "nod", "calm", .2, 1.6)
        assert 4 < np.ptp(nod[:, 1]) < 20
        leaning = reached(body, "lean_in", "calm", .5, 2.)[-1]
        assert abs(leaning[2]) > 9 and ears(leaning[None]).max() > 45
        assert abs(reached(body, "listen", "calm", .3, 1.6)[-1, 2]) < 6


def test_intensity_picks_bigger_movement(bank):
    rng = random.Random(0)
    small, big = (np.mean([bank.pick("groove", "", i, 120, rng).energy for _ in range(60)]) for i in (.1, .9))
    assert big > 1.25 * small


def test_short_musical_phrases_can_repeat_without_a_jump(bank):
    for c in bank.all:
        if c.beats in (1, 2) and c.licence != "original":
            jump = abs(c.exit[0] - c.entry[0]) * build.SEEN
            assert jump.max() <= .85 * (np.ptp(c.samples, axis=0) * build.SEEN).max(), c.id


def test_sampling_is_continuous_and_quick_enough_for_fifty_hertz(bank):
    c = max(bank.clips("groove"), key=lambda c: c.seconds)
    np.testing.assert_array_equal(c.sample(-1), c.samples[0])
    np.testing.assert_allclose(c.sample(99), c.exit[0])
    mid = c.sample(1.01)
    np.testing.assert_allclose(mid, (c.samples[50] + c.samples[51]) / 2, atol=1e-4)
    started = time.perf_counter()
    for i in range(2000):
        c.sample(i * .001)
    assert time.perf_counter() - started < 1  # half a millisecond each on a very busy machine


@pytest.mark.parametrize("yaw", [-40.0, 20.0])
def test_the_torso_never_turns_away_from_whoever_it_leans_back_from(bank, yaw):
    """Looking up that far nothing fits, and the neck has most room where it is wrung the most."""
    body = Body(bank, 1, (yaw, -18.0))
    body.stream.react(0.0, Reaction("start", "look", "p", yaw, "calm", 0.6, 0.3))
    body.run(1.0)
    body.stream.react(body.now, Reaction("start", "lean_back", "p", yaw, "suspicious", 0.6, 0.9))
    for _ in range(12):
        body.run(0.2)
        assert abs(body.stream.stance - yaw) < 30


def test_no_gesture_is_ever_played_so_quickly_that_it_comes_out_much_smaller(bank):
    drawn = [c for c in bank.all if c.id.split("~")[0].split("+")[0].rsplit(".", 1)[0] in build.AUTHORED and not c.tempo]
    assert len(drawn) > 60
    for c in drawn:
        quickest = build.strain(c.samples).max() * c.rate[1]
        assert quickest < 1.15 or c.rate[1] == 1, (c.id, round(float(quickest), 2), c.rate)


def test_a_pose_that_stays_is_reached_at_rest_and_brings_its_own_mood(bank):
    staying = [c for c in bank.all if c.stays]
    assert {s for c in staying for s in c.skills} >= {"droop", "sulk", "tilt", "inspect", "peek", "perk_up", "side_eye", "lean_in"}
    for c in staying:
        pose, speed = c.exit
        assert (abs(pose) * build.SEEN).max() > 2 and (abs(speed) * build.SEEN).max() < 5, c.id


def test_clips_made_for_sadness_are_used_for_nothing_else(bank):
    rng = random.Random(4)
    for mood in ("calm", "curious", "delighted", "playful", "proud"):
        assert not any({"tender", "sad"} >= set(bank.pick("lean_in", mood, rng=rng).moods) for _ in range(20))
    for skill in ("lean_in", "listen"):
        assert all("tender" in bank.pick(skill, "tender", rng=rng).moods for _ in range(20))


def test_drawn_gestures_keep_the_size_they_were_drawn_at(bank):
    def seen(x):
        return (np.ptp(x, axis=0) * build.SEEN).sum()

    for d in (d for d in build.authored() if "~" not in d.id):  # a mood takes some of the room
        assert seen(bank.by_id[d.id].samples) >= .7 * seen(d.x), d.id


def test_every_recording_that_is_asked_for_exists_once_and_is_cut_inside_itself(bank):
    assert len(build.WANTED) == sum(len(line.partition(":")[2].split(",")) for line in build.CUTS.strip().splitlines())
    assert all(a < b for *_, spans in build.WANTED.values() for a, b in (s for s in spans if len(s) == 2))
    assert {skill for skill, *_ in build.WANTED.values()} <= set(SKILLS)


def test_starter_json_keeps_provenance():
    meta = json.loads(STARTER.with_suffix(".json").read_text())
    songs = {c["source"] for c in meta["clips"] if "@" in c["id"] and "dances-library" not in c["source"]}
    assert songs == set(meta["audio_offsets"])
    assert all(-.15 <= s <= .5 for s, _ in meta["audio_offsets"].values())

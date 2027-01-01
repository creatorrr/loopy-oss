"""The learned evidence stands in for the script: it is causal, says when it is unsure, and nothing in it knows a label."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from body_gym.v70 import compare, episodes, mind, sense  # noqa: E402
from body_gym.v70.contract import (  # noqa: E402
    CAMERA_LAG_S,
    HZ,
    MIC_LAG_S,
    MOODS,
    MOTION_EVERY,
    SKILLS,
    Situation,
)
from body_gym.v70.situation import CATALOG, generate  # noqa: E402
from body_gym.v70.watch import RulesController  # noqa: E402

from loopy.judgment.facts import Heard, Perceived, Voice  # noqa: E402
from loopy.judgment.watch import Reader, Watcher  # noqa: E402

pytestmark = pytest.mark.skipif(not CATALOG.exists(), reason="needs the recorded voices, sounds and people")


@pytest.fixture(scope="module")
def ear(tmp_path_factory):
    """Untrained, but tuned to be excitable so that it reports things."""
    torch.manual_seed(0)
    net = sense.ear_network()
    with torch.no_grad():
        net.out["on"].weight.mul_(8)
    path = tmp_path_factory.mktemp("ear") / "ear.npz"
    mind.export(net, path)
    return path


@pytest.fixture(scope="module")
def talk():
    """A dev scene in which somebody says something."""
    catalog = episodes.assets()[0]
    return next(s for seed in range(50) for s in generate("dev", seed, catalog) if sum(v.who != "loopy" for v in s.speech) and s.sounds)


def test_the_ear_without_torch_is_the_same_ear(ear):
    net = sense.ear_network().eval()
    with np.load(ear) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    x, run = np.random.default_rng(0).normal(size=(30, 4 * mind.HEAR)).astype(np.float32), sense.Ear(ear)
    with torch.no_grad():
        want = net(torch.from_numpy(x[None]))[0]
    for t, row in enumerate(x):
        got = run.step(row)
        np.testing.assert_allclose(got["on"], want["on"][0, t].sigmoid().numpy(), atol=2e-3)
        np.testing.assert_allclose(got["what"], want["what"][0, t].softmax(-1).numpy(), atol=2e-3)
        np.testing.assert_allclose(got["age"], want["age"][0, t].numpy(), atol=2e-3)


HOME = Situation("", "train", "", 0.0, "home", "desk", "at_home", 1)


class Said:
    """An ear that says what a test tells it to."""

    def __init__(self, rows):
        self.rows = iter(rows)

    def reset(self):
        pass

    def step(self, hear):
        on = np.zeros(5)
        what, age = np.eye(len(sense.WHAT))[1], 0.0
        for k, v in next(self.rows, {}).items():
            if k in ("sound", "music", "voice"):
                on[dict(sound=sense.SOUND, music=sense.MUSIC, voice=sense.VOICE)[k]] = v
            elif k == "what":
                what = np.eye(len(sense.WHAT))[sense.WHAT.index(v)]
            else:
                age = v
        return dict(on=on, what=what, age=np.array([age, age]), level=np.array([1.4, 1.0]))


def listen(rows):
    hear, out = np.zeros(4 * mind.HEAR), sense.Listener(Said(rows))
    hear.reshape(MOTION_EVERY, -1)[:, sense.COL["repeats"]] = 5
    seen = []
    for k in range(len(rows)):
        out(t := 0.08 * (k + 1), hear, None, lambda when: 30.0)
        seen.append((out.sounds(t), out.music(t)))
    return out, seen


def test_one_sound_is_reported_once_from_when_it_began_and_a_repeat_as_another():
    def bang(age):
        return dict(sound=0.9, what="bang", age=age)

    quiet, first = [{}] * 5, [bang(0.08 * (k + 1)) for k in range(12)]
    _, seen = listen([*quiet, *first, *quiet, *first])
    sounds = [s for s, _ in seen]
    assert not sounds[4] and [len(s) for s in sounds[5:22]] == [1] * 17
    assert sounds[10][0].what == "a sudden loud noise" and sounds[10][0].ago == pytest.approx(0.48, abs=0.02) and sounds[10][0].bearing == 30.0
    assert [h.like_before for h in sounds[-1]] == [0, 1]


def test_an_uncertain_ear_reports_nothing_and_a_quiet_bar_does_not_end_a_song():
    _, seen = listen([dict(sound=0.4, music=0.4)] * 10)
    assert all(not s and not m for s, m in seen)
    _, seen = listen([dict(music=0.9, age=0.5)] * 10 + [dict(music=0.4)] * 10 + [{}] * 10)
    tunes = [m[0] if m else None for _, m in seen]
    assert tunes[0].ago == pytest.approx(0.5) and tunes[19].going and tunes[19].quiet == 0 and not tunes[-1].going and tunes[-1].quiet > 0.6


class Names:
    """A namer that says what a test tells it to, one answer after another."""

    def __init__(self, *answers):
        self.answers, self.asked = iter(answers), []

    def __call__(self, room, since):
        self.asked.append((len(room) / 16000, round(since, 2)))
        what, sure = next(self.answers)
        return SimpleNamespace(what=what, sure=sure)


def named(rows, *answers, own=(), taps=(), loud=lambda k: 1.0, tell=lambda h: (h.what, h.sure)):
    """What is told after each row, as (names of sounds, kinds of music), and what the namer was asked."""
    names, out = Names(*answers), []
    ears = sense.Listener(Said(rows), names)
    for k in range(len(rows)):
        hear = np.zeros((MOTION_EVERY, mind.HEAR))
        hear[:, sense.COL["own"]], hear[:, sense.COL["onset"]] = float(k in own), float(k in taps)
        hear[:, sense.COL["outside"]] = loud(k)
        t = 0.08 * (k + 1)
        ears(t, hear.ravel(), None, lambda when: 30.0, np.zeros(1280, np.int16))
        sounds, music = ears.sounds(t), ears.music(t)
        out.append(([tell(h) for h in sounds], [m.kind for m in music if m.going]))
    return out, names.asked


def begins(what, seconds=1.2, **said):
    return [dict({"sound": 0.9, "what": what, "age": 0.08 * (k + 1)} | said) for k in range(round(seconds / 0.08))]


def test_the_namer_is_asked_twice_and_its_later_answer_wins_if_it_can_be_believed():
    told, asked = named([*begins("odd"), *[{}] * 5], ("bang", 0.7), ("laugh", 0.9))
    names = [s[0][0] if s else "" for s, _ in told]
    assert names[:7] == ["an odd noise"] * 7 and names[8] == "a sudden loud noise" and told[-1][0] == [("laughter", 0.9)]
    assert [since for _, since in asked] == [pytest.approx(0.5, abs=0.08), pytest.approx(1.0, abs=0.08)]
    assert named([*begins("odd"), *[{}] * 5], ("bang", 0.7), ("laugh", 0.5))[0][-1][0] == [("a sudden loud noise", 0.7)]
    assert named([*begins("odd"), *[{}] * 5], ("bang", 0.5), ("music", 0.9))[0][-1][0][0][0] == "an odd noise"  # it is no judge of music


def test_a_laugh_that_the_ear_takes_for_a_voice_is_told_and_a_voice_that_it_takes_for_a_noise_is_not():
    voice = begins("voice", voice=0.9)
    assert not named(voice, ("bang", 0.9), ("odd", 0.9))[0][-1][0]
    assert named(voice, ("laugh", 0.9), ("laugh", 0.9))[0][-1][0] == [("laughter", 0.9)]
    told, _ = named(begins("bang"), ("speech", 0.9), ("speech", 0.9))
    assert told[5][0] and not told[-1][0]
    assert named(begins("bang"), ("speech", 0.9), ("speech", 0.9), own=[0])[0][-1][0]  # it may have heard Loopy itself


def test_only_the_namer_can_tell_a_laugh_from_a_shout():
    told, _ = named(begins("laugh"), ("unsure", 0.2), ("unsure", 0.2))
    assert told[5][0][0][0] == "laughter" and told[-1][0][0][0] != "laughter"
    told, _ = named(begins("laugh"), ("laugh", 0.4), ("laugh", 0.4))
    assert told[-1][0][0][0] == "laughter"  # neither is sure, and they agree


def test_an_applause_that_goes_on_is_one_and_two_bangs_are_two():
    twice = [*begins("odd", 0.8), *begins("odd", 1.2), *[{}] * 5]
    assert [what for what, _ in named(twice, *[("clap", 0.9)] * 4)[0][-1][0]] == ["applause"]
    assert [what for what, _ in named(twice, *[("bang", 0.9)] * 4)[0][-1][0]] == ["a sudden loud noise"] * 2


def test_tapping_that_only_the_namer_knows_is_a_rhythm_for_as_long_as_the_taps_go_on():
    tap = begins("odd", 0.4)
    told, _ = named([*tap * 8, *[{}] * 15], *[("tapping", 0.9)] * 20, taps=range(0, 40, 5))
    assert told[3][0] and not told[-1][0]
    assert all(music == ["tapping"] for _, music in told[10:38]) and not told[-1][1]


def test_a_laugh_counts_from_when_it_is_known_for_one_and_only_while_it_lasts():
    def known(*answers, **more):
        return [k[0] if k else None for k, _ in named([*begins("odd"), *[{}] * 10], *answers, tell=lambda h: h.known, **more)[0]]

    twice = known(("laugh", 0.7), ("laugh", 0.9))
    first = next(k for k, v in enumerate(twice) if v is not None)
    assert 0.5 <= 0.08 * (first + 1) <= 0.75
    np.testing.assert_allclose(twice[first:], 0.08 * np.arange(len(twice) - first), atol=0.011)  # the second answer changes nothing
    late = known(("unsure", 0.2), ("laugh", 0.9))
    assert next(k for k, v in enumerate(late) if v is not None) > first + 4
    assert known(("laugh", 0.9), ("clap", 0.9))[-1] is None and known(("bang", 0.9), ("laugh", 0.9))[-1] is None  # it had a name
    for sure in (0.3, 0.9):  # what the ear has told at once is no news
        told, _ = named(begins("laugh"), ("laugh", sure), ("laugh", sure), tell=lambda h: (h.what, h.known))
        assert told[-1][0] == [("laughter", None)]
    over = known(("unsure", 0.2), ("laugh", 0.9), loud=lambda k: 1.5 if k < 2 else 0.5)
    assert over[-1] is None  # one "ha" more than a second ago


@pytest.mark.parametrize("late_s", [0.0, 0.45])
def test_a_laugh_known_late_is_answered_and_the_way_to_the_ear_is_not_taken_off_twice(late_s):
    """Nor is anybody startled by a bang from before."""
    def cue(what, ago, known):
        heard = Heard(ago, what, 0.8, "", 10.0, "ordinary", True, 0, known)
        view = Perceived(9.0, "at_home", (0.4, 0.4, 0.5), (0.0, 0.0), [], [heard], [], [], [], None, False, 0.0)
        nothing = SimpleNamespace(issued=(), admissions=(), doing=())
        read = Reader(HOME, late_s=late_s)
        context, answer = read(view, nothing)
        return context.cues[0].age, {r.skill for r in answer.reactions if r.phase == "start"}

    age, skills = cue("laughter", 1.6, 0.2)
    assert age == 0.2 and "giggle" in skills
    assert cue("laughter", 1.6, None)[0] == pytest.approx(1.6 - late_s) and not cue("laughter", 1.6, None)[1]
    assert cue("applause", 1.6, 0.2)[0] == 0.2 and cue("a sudden loud noise", 1.6, 0.2)[0] == pytest.approx(1.6 - late_s)


def test_the_senses_hear_the_microphone_of_the_scene_and_nothing_later(ear, talk):
    """What the namer is given ends at the moment it is asked, or a little before if sound takes its time."""
    asked = []

    class Watched(sense.SenseController):
        def step(self, tick, obs):
            self.tick = tick
            return super().step(tick, obs)

    def namer(heard, since):
        asked.append((controller.tick, heard))
        return SimpleNamespace(what="unsure", sure=0.1)

    controller = Watched(ear, namer=namer)
    room = episodes.play(talk, controller)[0].room
    assert asked
    for tick, heard in asked:
        last = heard[-3200:]
        end = next(k for k in range(3200, len(room) + 1, 320) if np.array_equal(room[k - 3200: k], last)) // 320
        assert tick - 40 < end <= tick and len(heard) <= 4 * 16000


def reading(act, p, own=False, begun=1.0):
    others = {"chat": (1 - p) / 2, "plain": (1 - p) / 2}
    return sense.Reading(begun, own, {**others, act: p})


def test_a_guess_grows_with_the_words_and_never_shrinks_or_becomes_news():
    said = sense.Meanings(0.6)
    said.hear(1.0, False, False, 1.5)
    for t, p in ((2.0, 0.62), (2.5, 0.9), (3.0, 0.7)):
        said.land([reading("good_news", p)], t)
    act, age, sure = said(1.0, 3.0, False)
    assert (act, sure) == ("good_news", 0.9) and age == 1.0  # understood at 2.0, and that does not begin again


def test_a_line_means_nothing_until_the_reader_is_sure_and_then_from_that_moment():
    said = sense.Meanings(0.6)
    said.hear(1.0, False, False, 1.3)
    assert said(1.0, 1.3, False)[0] == ""
    said.land([reading("bad_news", 0.5)], 1.6)
    assert said(1.0, 1.7, False)[0] == ""
    said.land([reading("bad_news", 0.8)], 2.0)
    assert said(1.0, 2.5, False) == ("bad_news", pytest.approx(0.5), 0.8) and said(1.0, 2.5, True)[0] == ""
    said.land([reading("good_news", 0.9)], 3.0)  # it can change its mind
    assert said(1.0, 3.0, False)[0] == "good_news"


def test_the_rules_hear_what_a_line_means_and_how_sure_the_reader_is():
    voice = Voice("voice 1", "it is over", 1.0, 0.0, 10.0, "", "", False)
    view = Perceived(3.0, "at_home", (0.4, 0.4, 0.5), (0.0, 0.0), [], [], [voice], [], [], None, False, 0.0)
    nothing = SimpleNamespace(issued=(), admissions=(), doing=())
    cues = Watcher(HOME, lambda begun, now, own: ("bad_news", 0.2, 0.71)).see(view, nothing).cues
    assert [(c.detail, c.age, c.sure) for c in cues] == [("bad_news", 0.2, 0.71)]


def test_a_joke_is_not_given_away_before_its_end():
    said = sense.Meanings(0.6)
    said.hear(1.0, False, False, 1.2)
    said.land([reading("joke", 0.9)], 2.0)
    assert said(1.0, 3.0, False)[0] == ""
    said.hear(1.0, False, True, 4.0)
    assert said(1.0, 4.2, False)[:2] == ("joke", pytest.approx(0.2))


def test_a_game_is_lost_once_somebody_has_said_it_all_and_not_after_you_lost():
    said = sense.Meanings(0.6)
    said.hear(1.0, False, False, 1.2)
    said.land([reading("lost", 0.9)], 1.6)  # "You lost ..."
    assert said(1.0, 1.7, False)[0] == ""
    said.land([reading("argue", 0.4)], 2.0)  # "You lost a feather, it is in the moat"
    said.hear(1.0, False, True, 3.0)
    assert said(1.0, 3.1, False)[0] == ""
    said.land([reading("lost", 0.9)], 3.2)
    assert said(1.0, 3.3, False)[:2] == ("lost", pytest.approx(0.1))


def test_her_own_lost_game_does_not_wait():
    said = sense.Meanings(0.6)
    said.hear(1.0, True, False, 1.2)
    said.land([reading("lost", 0.9, own=True)], 1.3)  # she has the whole sentence before she says it
    assert said(1.0, 1.4, True)[0] == "lost"


def test_the_pause_after_a_setup_is_not_the_end_of_the_joke():
    assert not sense.told("What did the zero say to the eight?", 2.0, True)
    assert sense.told("What did the zero say to the eight? Nice belt.", 0.0, True)
    assert not sense.told("What did the zero say to the eight? Nice", 0.0, False)
    assert sense.told("My diet is going well, I have lost three days.", 1.2, True)


def test_renaming_everything_in_the_script_changes_nothing(ear, talk):
    """The sound, the words and the places stay. Every label, act and event goes."""
    blind = replace(talk, events=[], family="", sounds=[replace(s, label="Squeak") for s in talk.sounds], speech=[replace(v, tone="", text="") for v in talk.speech])
    controller = sense.SenseController(ear)
    assert not controller.privileged
    a, b = (episodes.play(s, sense.SenseController(ear))[2] for s in (talk, blind))
    assert a.issued and np.array_equal(a.command, b.command)


@pytest.mark.skipif(not (sense.TRAINED / "reader").exists(), reason="needs the trained ear and reader")
def test_the_trained_parts_notice_a_line_without_the_script(talk):
    line = next(v for v in talk.speech if v.who != "loopy")
    controller = sense.controller()
    trace = episodes.play(talk, controller)[2]
    assert not controller.privileged and any(line.t < r["t"] < line.t + 6 for r in trace.issued)
    assert controller.judge.sense.meanings.lines


def test_a_reader_is_asked_about_what_was_audible_and_at_the_moments_the_arena_looks(talk):
    _, _, trace = episodes.play(talk, RulesController())
    np.testing.assert_allclose(sense.looks(talk), np.array(trace.reads, np.float32), atol=1e-5)
    asked = sense.questions(talk)
    assert asked
    for q in asked:
        line = next(v for v in talk.speech if v.t == q["begun"] and (v.who == "loopy") == q["own"])
        assert len(q["words"].split()) <= sum(line.t + z <= q["looked"] for _, _, z in line.words)


def test_a_network_is_told_a_reading_only_once_it_has_landed(talk):
    reads = sense.looks(talk)
    looked = round(float(reads[3, 0]), 2)
    rows = sense.summary(talk, lambda t: [reading("ask", 0.9, begun=0.5)] if abs(t - looked) < 1e-3 else [])
    there = np.flatnonzero(rows[:, 2] > 0.5)
    assert len(rows) == round(talk.seconds * HZ) // MOTION_EVERY and (there[0] + 1) * 0.08 >= reads[3, 1] - 1e-6 > there[0] * 0.08 - 1e-6


def test_the_share_of_a_choice_that_survives_runs_from_chance_to_the_rules_themselves():
    q = np.eye(4)[np.arange(40) % 4]
    once = np.ones((1, 40))
    assert compare._kept(q, np.maximum(q, 1e-9), once)[0] == pytest.approx(1, abs=1e-6)
    assert compare._kept(q, np.full((40, 4), 0.25), once)[0] == pytest.approx(0, abs=1e-6)


def test_opinions_of_a_perfect_copy_are_perfect_and_paired():
    rng, moments = np.random.default_rng(0), []
    for i in range(60):
        skill, mood = np.eye(len(SKILLS))[rng.integers(5)], np.eye(len(MOODS))[rng.integers(4)]
        same = dict(skill=skill, mood=mood, pick=None, soon=1.0)
        lost = dict(skill=np.zeros(len(SKILLS)), mood=np.zeros(len(MOODS)), pick=None, soon=0.0)
        moments.append(dict(opening=str(i // 3), skill=skill, mood=mood, arms=dict(same=same, lost=lost)))
    found = compare.fidelity(moments, draws=200)
    assert found["same"]["kept"][0] > 0.9 and found["same"]["accepted"][0] == 1 and abs(found["lost"]["kept"][0]) < 0.1 and found["lost"]["accepted"][0] == 0
    assert found["changes"]["same - lost"]["started_in_time"] == (1, 1, 1)


def test_the_look_reader_sees_what_the_camera_has_sent_and_lands_as_late_as_in_play(ear, talk):
    asked = []

    def eyes(moment):
        asked.append(moment)
        return dict(pet=0.9)

    class Seeing(sense.SeeingController):
        def _look(self, now):
            before = len(asked)
            super()._look(now)
            if len(asked) > before:
                heard = len(asked[-1].room) / 16000
                assert self.asked <= now - CAMERA_LAG_S + 1e-6 and heard == pytest.approx(max(0, now - MIC_LAG_S), abs=1e-3)

    s = replace(talk, seconds=3.0)
    controller = Seeing(ear, eyes=eyes)
    _, _, trace = episodes.play(s, controller)
    every = np.diff([at for at, _, _ in controller.looks])
    assert len(asked) == pytest.approx(4 * (3 - CAMERA_LAG_S), abs=1.1) and every.mean() == pytest.approx(0.25, abs=0.02)
    assert all(CAMERA_LAG_S + 0.03 < landed - at < CAMERA_LAG_S + 0.17 for at, landed, _ in controller.looks)
    first = controller.looks[0][1]
    assert controller.noticed(3.0) == dict(pet=0.9) and first > CAMERA_LAG_S
    begun = [r["t"] for r in trace.issued if r["skill"] in ("settle", "lean_in", "wiggle", "freeze", "shy")]
    assert begun and first <= begun[0] < first + 0.5

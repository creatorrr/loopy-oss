"""The comparison must be blind, the count must find a taste that is there, and a preference must only nudge the rules."""

import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from body_gym.v70 import demo, jury
from body_gym.v70.contract import Directive, Situation
from body_gym.v70.situation import CATALOG

from loopy.judgment.rules import Context, Cue, load_picks, react

ROOT = Path(jury.__file__).resolve().parents[4]
filmed = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="films are made with ffmpeg")
NAMES = ["bangs", "sad_news", "joke", "mummy_joke", "ran_five_km", "wave_behind", "tapping", "quiet"]
BRIGHT = dict(after=200, before=60, shuffled=120)  # stands in for what a viewer would see


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """Films by three versions. Everything about a file that could give its version away does."""
    root = tmp_path_factory.mktemp("films")
    for k, (name, grey) in enumerate(BRIGHT.items()):
        (root / name).mkdir()
        for n in NAMES:
            level = BRIGHT["before"] if n == "quiet" else grey  # here the new version changed nothing
            path = root / name / f"{n}.mp4"
            noise = ",noise=alls=40:allf=t" if name == "after" else ""  # a livelier film makes a larger file
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"color=0x{level:02x}{level:02x}{level:02x}:s=64x64:r=25:d=1{noise if n != 'quiet' else ''}",
                            "-metadata", f"title={name}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True, stdin=subprocess.DEVNULL)
            os.utime(path, (1000 * k, 1000 * k))
            np.savez(path.with_suffix(".npz"), poses=np.full((1000, 9), level, np.float32))
            path.with_suffix(".sum").write_text(f"shared-{n} {name}")
    return root


def deal(studio, folder, seed):
    out, key = folder / f"deal-{seed}", folder / f"key-{seed}.json"
    jury.pairs(studio / "after", studio / "before", studio / "shuffled", out, key, seed)
    return out, json.loads(key.read_text())


def length(path):
    film, n = cv2.VideoCapture(str(path)), 0
    while film.read()[0]:
        n += 1
    return n


def brightness(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).mean()


@filmed
def test_the_folder_gives_nothing_away(studio, tmp_path):
    out, key = deal(studio, tmp_path, 1)
    films = sorted(out.rglob("*.mp4"))
    assert {p.name for p in out.iterdir() if not p.is_dir()} == {"brief.txt", "marks.json"}
    assert {str(p.relative_to(out)) for p in films} == {f"{n}/{x}.mp4" for n in key for x in "AB"}
    assert len({p.stat().st_size for p in films}) == 1 and len({p.stat().st_mtime for p in (out, *out.rglob("*"))}) == 1
    assert len({p.read_bytes() for p in films}) == len(films)  # not even the twins
    for path in films:
        assert length(path) == 25  # and it still plays
        assert not any(word in path.read_bytes() for word in (b"after", b"before", b"shuffled"))
    assert not any(word in (out / "brief.txt").read_text().lower() for word in ("shuffled", "twin", "control", "version"))
    marks = json.loads((out / "marks.json").read_text())
    assert set(marks) == set(key) and all(isinstance(at, float) for at in marks.values())


@filmed
def test_the_order_is_drawn_again_for_every_pair(studio, tmp_path):
    keys = [deal(studio, tmp_path, seed)[1] for seed in range(12)]
    first = [card["films"]["A"] == "after" for key in keys for card in key.values() if card["role"] == "real"]
    assert 0.3 < np.mean(first) < 0.7
    # Neither does a number say what kind of pair it is.
    assert len({key["01"]["role"] for key in keys}) > 1 and len({tuple(card["scene"] for card in key.values()) for key in keys}) == len(keys)


@filmed
def test_controls_are_dealt_and_unchanged_scenes_serve_as_twins(studio, tmp_path):
    _, key = deal(studio, tmp_path, 3)
    assert Counter(card["role"] for card in key.values()) == dict(real=7, twin=2, blind=2)
    assert all(set(card["films"].values()) == dict(real={"after", "before"}, blind={"after", "shuffled"}).get(card["role"], set(card["films"].values())) for card in key.values())
    twins = [card for card in key.values() if card["role"] == "twin"]
    assert "quiet" in {card["scene"] for card in twins} and all(card["films"]["A"] == card["films"]["B"] for card in twins)


@filmed
def test_the_key_may_not_lie_in_the_folder(studio, tmp_path):
    with pytest.raises(ValueError):
        jury.pairs(studio / "after", studio / "before", studio / "shuffled", tmp_path / "out", tmp_path / "out/key.json")


@filmed
def test_films_with_another_sound_are_refused(studio, tmp_path):
    shutil.copytree(studio, tmp_path / "films")
    (tmp_path / "films/before/joke.sum").write_text("other-voices before")
    with pytest.raises(ValueError, match="joke"):
        deal(tmp_path / "films", tmp_path, 1)


@filmed
def test_a_viewer_who_likes_the_new_version_is_understood_from_the_films_alone(studio, tmp_path):
    out, key = deal(studio, tmp_path, 5)
    answers = []
    for number in json.loads((out / "marks.json").read_text()):
        a, b = (brightness(out / number / f"{x}.mp4") for x in "AB")
        answers.append(dict(pair=number, winner="tie" if abs(a - b) < 5 else "A" if a > b else "B", confidence=0.9, feeling=dict(A="amused", B="amused")))
    result = jury.tally(key, answers)
    assert (result["preferred"]["wins"], result["preferred"]["losses"], result["preferred"]["ties"]) == (7, 0, 0)
    assert result["preferred"]["p"] < 0.02 and result["controls"]["passed"] and not result["missing"]
    assert result["kinds"]["joke"]["wins"] == 2
    assert result["feelings"]["after"]["as_meant"] == 3 and result["feelings"]["after"]["films"] == 7  # two jokes, and tapping


def many(rng, real=300, control=60):
    key = {}
    for i in range(real + 2 * control):
        role = "real" if i < real else "twin" if i < real + control else "blind"
        films = dict(real=["after", "before"], twin=["after", "after"], blind=["after", "shuffled"])[role]
        key[str(i)] = dict(role=role, scene=str(i), kind=["joke", "wave"][i % 2], feels=["amused"], films=dict(zip("AB", rng.permutation(films).tolist(), strict=True)))
    return key


def watch(key, choose):
    return [dict(pair=n, winner=choose(card), confidence=0.6, feeling={}) for n, card in key.items()]


def fond_of(rng, taste, ties=0.1):
    """Prefers ``after`` with probability ``taste`` where two versions differ, and sees that twins do not."""
    def choose(card):
        if card["role"] == "twin" or rng.random() < ties:
            return "tie"
        ours = "A" if card["films"]["A"] == "after" else "B"
        return ours if rng.random() < (0.9 if card["role"] == "blind" else taste[card["kind"]]) else "AB".replace(ours, "")
    return choose


def test_a_known_taste_is_recovered():
    rng = np.random.default_rng(4)
    key = many(rng)
    result = jury.tally(key, watch(key, fond_of(rng, dict(joke=0.85, wave=0.35))))
    joke, wave, both = result["kinds"]["joke"], result["kinds"]["wave"], result["preferred"]
    assert joke["interval"][0] < 0.85 < joke["interval"][1] and joke["p"] < 0.001
    assert wave["interval"][0] < 0.35 < wave["interval"][1] and wave["wins"] < wave["losses"]
    assert both["interval"][0] < 0.6 < both["interval"][1] and both["wins"] + both["losses"] + both["ties"] == 300
    assert result["controls"]["passed"]


def test_a_viewer_without_eyes_is_no_evidence():
    rng = np.random.default_rng(6)
    key = many(rng)
    guess = jury.tally(key, watch(key, lambda card: str(rng.choice(["A", "B", "tie"]))))
    always = jury.tally(key, watch(key, lambda card: "A"))
    assert not guess["controls"]["passed"] and guess["preferred"]["p"] > 0.05
    assert not always["controls"]["passed"] and always["first_film_preferred"] == [420, 420] and always["preferred"]["p"] > 0.05


def test_feelings_are_counted_for_each_version_and_only_where_one_was_meant():
    key = {"01": dict(role="real", scene="a", kind="joke", feels=["amused"], films=dict(A="before", B="after")),
           "02": dict(role="real", scene="b", kind="directed", feels=[], films=dict(A="after", B="before")),
           "03": dict(role="blind", scene="a", kind="joke", feels=["amused"], films=dict(A="shuffled", B="after"))}
    answers = [dict(pair="01", winner="B", feeling=dict(A="blank", B="amused")), dict(pair="02", winner="tie", feeling=dict(A="shy", B="shy")),
               dict(pair="03", winner="B", feeling=dict(A="hurt", B="curious"))]
    read = jury.tally(key, answers)["feelings"]
    assert {k: (v["as_meant"], v["films"]) for k, v in read.items()} == dict(before=(0, 1), after=(1, 1), shuffled=(0, 1))


def test_answers_that_fit_no_pair_are_refused_and_gaps_are_reported():
    key = many(np.random.default_rng(1), 3, 1)
    assert jury.tally(key, [dict(pair="0", winner="tie")])["missing"] == ["1", "2", "3", "4"]
    for bad in ([dict(pair="9", winner="A")], [dict(pair="0", winner="C")], [dict(pair="0", winner="A")] * 2):
        with pytest.raises(ValueError):
            jury.tally(key, bad)


def test_the_brief_tells_the_viewer_who_loopy_is_and_what_to_answer():
    for task in (jury.PAIR, jury.SEVERAL):
        text = jury.brief(task)
        assert jury.BRIEF in text and all(word in text for word in (*jury.FEELINGS, "marks.json", "confidence", "moment"))
        example = text[text.index("[{"):].splitlines()[0]
        assert set(json.loads(example)[0]) >= {"pair", "confidence", "moment", "why", "feeling"}
    assert all(set(m.feels.split()) <= set(jury.FEELINGS) for m in jury.SCENES.values())


# Films ---------------------------------------------------------------------------------------


def test_a_silent_film_hides_what_loopy_says_it_is_doing(monkeypatch):
    s = Situation("x", "dev", "", 1.0, "room", "room", "at_home", 1, directives=[Directive(0.0, "Nod.")])
    trace = SimpleNamespace(poses=np.zeros((51, 9)), labels=[dict(t=0.0, skill="startle", note="loud bang")], doing=[])
    monkeypatch.setattr(demo, "Stage", lambda s, size: SimpleNamespace(picture=lambda t, poses: np.zeros((size[1], size[0], 3), np.uint8)))
    monkeypatch.setattr(demo, "_body", lambda pose: np.zeros((demo.SIDE[1], demo.SIDE[0], 3), np.uint8))
    told, hidden = (next(iter(demo.frames(s, trace, workers=0, silent=silent))) for silent in (False, True))
    label = slice(demo.EDGE + demo.EYE[1], demo.EDGE + demo.EYE[1] + 160)
    assert (told[label, : demo.EYE[0]] != demo.DARK).any() and (hidden[label, : demo.EYE[0]] == demo.DARK).all()
    assert (hidden[label.stop :] == told[label.stop :]).all() and (hidden[label.stop :] != demo.DARK).any()  # the request and the clock stay


def test_a_version_runs_on_its_own_code(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/elsewhere", str(ROOT), str(ROOT / "src")]))
    path = jury.version(tmp_path)["PYTHONPATH"].split(os.pathsep)
    assert path == [str(tmp_path), str(tmp_path / "src"), str(tmp_path / "research/body-gym"), "/elsewhere"]


def test_a_scene_stays_as_it_was_first_drawn(monkeypatch, tmp_path):
    made = [Situation(f"take-{i}", "dev", "", 1.0, "room", "room", "at_home", 1) for i in range(2)]
    monkeypatch.setattr(jury, "assets", lambda: (None, None))
    monkeypatch.setattr(jury, "generate", lambda split, seed, catalog: [made.pop(0)])
    assert jury.scene("bangs", tmp_path).id == jury.scene("bangs", tmp_path).id == "take-0"


@pytest.mark.skipif(not CATALOG.exists(), reason="needs the scene catalog")
def test_a_fresh_exam_covers_the_kinds_of_scene_and_marks_where_the_story_turns(tmp_path):
    drawn = jury.draw(tmp_path / "exam", 8000, 12)
    assert jury.moments_of(tmp_path / "exam") == drawn and len({m.seed for m in drawn.values()}) == 12
    assert max(Counter(n.split("-")[0] for n in drawn).values()) <= 2  # there are eight kinds
    for name, m in drawn.items():
        s = jury.scene(name, tmp_path / "exam")
        assert s.split == "dev" and 1 <= m.at <= s.seconds - 3
    with pytest.raises(FileExistsError):
        jury.draw(tmp_path / "exam", 8000, 12)


@pytest.mark.skipif(not CATALOG.exists(), reason="needs the scene catalog")
def test_a_clear_exam_shows_one_thing_at_a_time(tmp_path):
    drawn = jury.draw_clear(tmp_path / "exam", 39000, 24)
    assert jury.moments_of(tmp_path / "exam") == drawn and len(drawn) == 24
    assert max(Counter(m.kind for m in drawn.values()).values()) <= 2 and all(set(m.feels.split()) <= set(jury.FEELINGS) for m in drawn.values())
    for name, m in drawn.items():
        s = jury.scene(name, tmp_path / "exam")
        kind, event, _ = jury.clear_moment(s)
        assert kind.replace("_", " ") == m.kind and 0 <= m.span[0] <= event.t - 0.9 and m.span[0] < m.at < m.span[1] <= s.seconds
        near = [e for e in s.events if e is not event and event.t - 3 < e.t < m.at + 4]
        assert all(e.kind in ("nothing", "silence", "directive", "music_start", "music_stop", "dance") for e in near)


@pytest.mark.skipif(not CATALOG.exists(), reason="needs the scene catalog in LOOPY_V70_CATALOG")
def test_a_scene_is_played_by_the_named_checkout_and_no_other(tmp_path):
    s = jury.scene("joke", tmp_path)
    s.seconds = 3.0
    jury.perform(ROOT, dict(joke=s), tmp_path / "out", workers=1)
    assert jury._poses(tmp_path / "out", "joke").shape == (151, 9) and jury._chosen(tmp_path / "out", "joke")[0]["skill"] == "still"
    with pytest.raises(subprocess.CalledProcessError):  # no code there, so this checkout must not quietly step in
        jury.perform(tmp_path, dict(joke=s), tmp_path / "out", workers=1)


# Rules that are not sure ---------------------------------------------------------------------


def test_every_unsure_rule_can_be_made_to_give_each_of_its_answers():
    asked = jury.doubts()
    assert asked
    for keys in asked.values():
        for key, options in keys.items():
            assert len(set(options)) == len(options) > 1
            kind, detail, repeats, ease = key.split("/")
            x = Context((Cue(kind, 3.0 if kind == "alarm" else 0.0, detail=detail, repeats=int(repeats), ongoing=True),), ease=0.2 if ease == "shy" else 0.9)
            for wanted in options:
                forced = react(x, {key: {k: 1.0 if k == wanted else jury.FAINT_ODDS for k in options}})
                assert max(forced.reactions, key=lambda r: r.weight).skill == wanted and max(r.weight for r in forced.reactions) > 0.98


def test_a_preference_moves_the_weights_a_little_and_never_to_nothing(tmp_path):
    asked = jury.doubts()
    question = next(q for q, keys in asked.items() if "pet//0/shy" in keys)
    options = asked[question]["pet//0/shy"]
    films = dict(zip("ABCDEF", options, strict=False))
    path = tmp_path / "picks.json"
    path.write_text(json.dumps(jury.picks_from({"01": dict(keys=sorted(asked[question]), films=films)}, [dict(pair="01", order=sorted(films, reverse=True), confidence=1.0)])))
    picks = load_picks(path)
    x = Context((Cue("pet", 0.0),), ease=0.2)
    old, new = ({r.skill: r.weight for r in react(x, p).reactions} for p in (None, picks))
    ratio = [new[k] / old[k] for k in options]
    assert set(picks) == set(asked[question]) and min(new.values()) > 0.01
    assert ratio == sorted(ratio) and ratio[-1] / ratio[0] == pytest.approx(4, rel=0.05)  # doubled against halved


def test_ties_doubt_and_several_answers_soften_a_preference():
    key = {"01": dict(keys=["bang//2/easy", "bang//2/shy"], films=dict(A="nod", B="still", C="tilt", D="look"))}
    def vote(order, confidence=1.0):
        return dict(pair="01", order=order, confidence=confidence)
    sure = jury.picks_from(key, [vote(["D", ["A", "B"], "C"])])
    assert sure["bang//2/easy"] == sure["bang//2/shy"] == dict(look=2.0, nod=1.0, still=1.0, tilt=0.5)
    assert all(0.85 < v < 1.16 for v in jury.picks_from(key, [vote(list("DABC"), 0.2)])["bang//2/easy"].values())
    assert set(jury.picks_from(key, [vote(list("DABC")), vote(list("CBAD"))])["bang//2/easy"].values()) == {1.0}
    with pytest.raises(ValueError):
        jury.picks_from(key, [vote(["D", "A"])])

"""Her past, searchable: what gets in from a recording, what stays out for good, who may hear it, and what her memory makes of it. Everything here is made up."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import re
import shutil
import sys
import wave
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from loopy.book.memory import FOUND, Memory
from loopy.book.shelf import Room, Shelf
from loopy.history import talks
from loopy.history.closed import Closed, write
from loopy.history.find import may_hear, tidy
from loopy.history.talks import MAYBE, SAID, Talks
from loopy.history.visits import Visit, spoken_lines
from loopy.history.when import span, told
from loopy.providers.gpt_context import APPEND_BYTES
from loopy.providers.outside import message
from loopy.providers.talk_notes import LOOPY, bare

ONE, TWO, SHUT = "20260505T180000Z", "20260507T190000Z", "20260506T180000Z"
BOTH, ADA = ["Ada", "Bruno"], ["Ada"]
HUES = dict(walrus=(40, 200, 40), desk=(90, 90, 90))


@pytest.fixture(autouse=True)
def as_open_as_before():
    """``main`` keeps what it writes from others for as long as its process lives, and here the other tests live in the same one."""
    before = os.umask(0o077)
    os.umask(before)
    yield
    os.umask(before)


def words_as_numbers(texts, _kind="passage"):
    """A stand-in for the model: the same words give the same direction."""
    out = np.zeros((len(texts), 384), np.float32)
    for n, text in enumerate(texts):
        for word in bare(text).split():
            out[n, sum(ord(c) * 31 ** i for i, c in enumerate(word[:5])) % 383] += 1
        out[n, 383] = .3
    return out / np.linalg.norm(out, axis=1, keepdims=True)


class Seen:
    """And one for pictures, that knows green."""

    def __call__(self, images):
        out = np.zeros((len(images), 768), np.float32)
        for n, image in enumerate(images):
            r, g, b = np.asarray(image, np.float32).mean((0, 1))
            out[n, 0], out[n, 1] = max(0., g - (r + b) / 2) / 200, 1.
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def like(self, text):
        return np.eye(1, 768, 0 if "walrus" in text else 2, dtype=np.float32)[0]


def visit(sessions, name, lines, *, ballots=(), seconds=120, green=(), strangers=None, clock=5000.):
    """A recording as the runner leaves it: lines are (second, who, text)."""
    folder = sessions / f"{name}-v70-day"
    record = folder / "recordings" / f"{name}-managed"
    (record / "traces/a").mkdir(parents=True)
    (record / "camera").mkdir()
    began = datetime.fromisoformat(f"{name[:4]}-{name[4:6]}-{name[6:8]}T{name[9:11]}:{name[11:13]}:{name[13:15]}+00:00").timestamp()
    events = [dict(t_ms=clock * 1000, event_type="note", payload={})]
    for at, who, text in lines:
        kind, half = "assistant_text" if who == LOOPY else "user_text", text[:max(12, len(text) // 2)]
        events += [dict(t_ms=(clock + at + late) * 1000, event_type="receipt", payload=dict(kind=kind, text=said, provisional=some)) for late, said, some in ((0, half, True), (1, text, True), (1.5, text, False))]
    (record / "traces/a/app_events.jsonl").write_text("\n".join(map(json.dumps, sorted(events, key=lambda e: e["t_ms"]))) + '\n{"broken')
    votes = [dict(at=clock + at - 1, by=by, votes=[[one, 1] for one in there]) for at, by, there in ballots]
    rows = [dict(t=clock + s, wall=began + s, value=dict(body_controller=dict(stream=dict(mind=dict(votes=votes))), **({} if strangers is None else dict(memory=dict(strangers=strangers))))) for s in range(0, seconds, 2)]
    (record / "app_status.jsonl").write_text("\n".join(map(json.dumps, rows)))
    camera = []
    for n, s in enumerate(range(0, seconds, 1), 1):
        colour = HUES["walrus"] if any(a <= s <= b for a, b in green) else HUES["desk"]
        cv2.imwrite(str(record / f"camera/{n:06d}.jpg"), np.full((90, 160, 3), colour, np.uint8))
        camera.append(dict(t=clock + s, sequence=n + 88, file=f"camera/{n:06d}.jpg"))
    (record / "camera.jsonl").write_text("\n".join(map(json.dumps, camera)))
    (record / "mic_16k.jsonl").write_text("\n".join(json.dumps(dict(t=clock + n / 50, captured_at=clock + n / 50, file="mic_16k.wav", offset=n * 320, samples=320)) for n in range(seconds * 50)))
    film = sessions / f"{name}-film-of-it"
    film.mkdir()
    (film / "began").write_text(str(began - 20))
    (film / "film.mp4").touch()
    os.utime(film / "film.mp4", (began + 600, began + 600))
    return folder


RAFT = [(10, "", "Bruno, my little raft creaks again, I have to oil it in March."), (14, LOOPY, "A raft that sings to the lake. Shameless of it."), (40, "", "The tuba needs more polish."),
        (70, "", "I'm giving Bruno a trumpet for his jubilee, and don't tell him."), (74, LOOPY, "A trumpet. He'll never hear it coming."), (100, "", "Good night then.")]


@pytest.fixture
def home(tmp_path):
    sessions, folder = tmp_path / "sessions", tmp_path / "history"
    folder.mkdir()
    ballots = [(10, "Ada", BOTH), (40, "Bruno", BOTH), (70, "Ada", ADA), (100, "Ada", ADA)]
    visit(sessions, ONE, RAFT, ballots=ballots, strangers=False)
    visit(sessions, TWO, [(10, "", "Look what sits on my head!"), (13, LOOPY, "It has more teeth than you, and it's watching me."), (90, "", "We should paint the windmill blue.")], ballots=[(10, "Ada", ADA), (90, "Ada", ADA)], green=[(5, 30)], strangers=False)
    write(folder / "closed.json", [])
    return sessions, folder


def built(home, **more):
    pytest.importorskip("duckdb")
    from loopy.history.build import build
    out = []
    build(home[1], home[0], lambda: words_as_numbers, Seen, tell=out.append, **more)
    return out


THINGS = "lamp cloud spoon ladder window carrot pillow whistle bucket garden marble curtain pepper blanket lantern puzzle mirror basket kettle button candle hammer pocket ribbon saddle tunnel violin walnut zipper anchor".split()


def among_many(home):
    """The same among ever so much small talk, since what stands out has to stand out from something."""
    visit(home[0], "20260424T180000Z", [(3 * n, LOOPY if n % 2 else "", f"The {thing} beside the {THINGS[n - 7]} is old.") for n, thing in enumerate(THINGS)], ballots=[(3 * n, "Ada", ADA) for n in range(30)], strangers=False)
    return built(home)


def finder(home):
    from loopy.history.find import Finder
    return Finder(home[1], words_as_numbers, Seen())


def rows(home, table="lines"):
    from loopy.history.base import Base
    return Base(home[1]).read(f"SELECT * EXCLUDE (vector) FROM {table} ORDER BY \"at\"")


# What gets in.


def test_even_a_complete_rebuild_skips_a_talk_with_kore(home):
    from tools.robot import preflight

    sessions, _ = home
    name = "20260424T180000Z"
    visit(sessions, name, [(10, "", "The ink is indigo.")], ballots=[(10, "Ada", ADA)], strangers=False)
    args = preflight.arguments().parse_args(["--live-model", "gemini-live-1", "--memory", "read"])
    label = preflight.visit_root(args).name.split("-", 1)[1]
    normal = sessions / f"{name}-v70-day"
    trial = normal.rename(sessions / f"{name}-{label}")
    built(home, every=True)
    assert {r["visit"] for r in rows(home)} == {ONE, TWO}
    trial.rename(normal)
    built(home, every=True)
    assert any("indigo" in r["text"] for r in rows(home))


def test_a_line_is_there_once_and_in_its_last_version_also_when_two_grow_at_once():
    said = lambda t, kind, text, some=True: dict(t_ms=t * 1000, payload=dict(kind=kind, text=text, provisional=some))  # noqa: E731
    lines = spoken_lines([said(1, "user_text", "I think"), said(2, "assistant_text", "Do"), said(3, "user_text", "I think it's"), said(4, "assistant_text", "Do you?", False), said(5, "user_text", "I think it's the drum.", False),
                          said(6, "user_text", "Okay"), said(7, "user_text", "Something else"), said(8, "user_text", "  ", False)])
    assert [(r["who"], r["text"], r["first"], r["last"], r["cut"]) for r in lines] == [("", "I think it's the drum.", 1, 5, False), (LOOPY, "Do you?", 2, 4, False), ("", "Okay", 6, 6, True), ("", "Something else", 7, 8, False)]


def test_a_visit_knows_who_spoke_who_was_there_and_where_that_is_in_the_sound_and_the_film(home):
    found = Visit(home[0] / f"{ONE}-v70-day").read(Closed(home[1]))
    assert [(r["who"], r["here"], r["secret"]) for r in found["lines"]] == [("Ada", BOTH, False), (LOOPY, BOTH, False), ("Bruno", BOTH, False), ("Ada", ADA, True), (LOOPY, ADA, True), ("Ada", ADA, True)]
    line = found["lines"][0]
    assert abs(line["sound_s"] - 8.5) < .6 and line["film"] == f"{ONE}-film-of-it/film.mp4" and line["film_s"] == 30 and line["frame"] == 11 and line["sound"].endswith("mic_16k.wav")
    times = [s["s"] for s in found["stills"]]
    assert sum("of" in s for s in found["stills"]) == 2 and len(times) >= 12 and max(b - a for a, b in zip(times, times[1:], strict=False)) <= 13


def test_where_nothing_could_tell_who_was_there_somebody_can_write_it_down_and_a_machine_is_no_guest(home, tmp_path):
    folder = visit(home[0], "20260414T180000Z", RAFT[:3])
    who = lambda there: {(r["who"], tuple(r["here"])) for r in Visit(folder, there).read(Closed(home[1]))["lines"]}  # noqa: E731
    assert who({}) == {("somebody", ()), (LOOPY, ())}
    assert who(dict(here=ADA)) == {("Ada", ("Ada",)), (LOOPY, ("Ada",))}
    assert who(dict(here=[], voice="the tester")) == {("the tester", ()), (LOOPY, ())}


def test_what_was_taken_back_in_the_talk_itself_is_not_in_the_apps_turns_and_stays_out_with_its_pictures(home):
    folder, began = home[0] / f"{ONE}-v70-day", datetime.fromisoformat("2026-05-05T18:00:00+00:00").timestamp()
    at = lambda s: datetime.fromtimestamp(began + s).astimezone().isoformat()  # noqa: E731
    turns = [dict(who=who or "Bruno", at=at(s + 2), text=text, cut=False, here=BOTH, strangers=False, secret=False) for s, who, text in RAFT if s != 40]
    found = Visit(folder, turns=dict(turns=turns, written=1)).read(Closed(home[1]))
    assert [r["s"] for r in found["lines"]] == [10, 14, 70, 74, 100] and {r["who"] for r in found["lines"]} == {"Bruno", LOOPY} and found["talk"]["left_out"] == 1
    assert not any(35 <= s["s"] <= 46.5 for s in found["stills"]) and any(20 < s["s"] < 35 for s in found["stills"])


def test_each_talk_gets_the_turns_that_the_app_wrote_in_it_also_if_it_was_started_twice(home):
    from loopy.history.build import written
    (home[1] / "turns").mkdir()
    for n, began in enumerate((1000., 1300., 2003.)):
        write(home[1] / f"turns/{n}.json", dict(began=began, written=n, turns=[dict(text=str(n))]))
    assert [r["text"] for r in written(home[1], 995, 2000)["turns"]] == ["0", "1"] and written(home[1], 2000, 9e9)["written"] == [2] and written(home[1], 100, 995) is None


# What stays out.


def test_without_the_list_of_what_is_closed_nothing_is_built(home):
    (home[1] / "closed.json").unlink()
    with pytest.raises(FileNotFoundError, match="must never be taken in"):
        built(home)
    assert not (home[1] / "history.duckdb").exists()


def test_a_closed_visit_is_never_opened_and_a_closed_part_takes_its_pictures_and_what_leads_there(home, monkeypatch):
    visit(home[0], SHUT, [(10, "", "Nobody ever reads this.")])
    write(home[1] / "closed.json", [dict(visit=SHUT), {"visit": ONE, "from": 38, "to": 45}])
    opened, real = [], Path.open
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: opened.append(str(self)) or real(self, *a, **k))
    out = built(home)
    assert f"{SHUT}  closed" in out and opened and not any(SHUT in file for file in opened)
    lines = rows(home)
    assert {r["visit"] for r in lines} == {ONE, TWO} and [r["s"] for r in lines if r["visit"] == ONE] == [10, 14, 70, 74, 100]
    assert not any(28 <= s["s"] <= 55 for s in rows(home, "stills") if s["visit"] == ONE)
    assert all(r["secret"] for r in lines if r["visit"] == ONE and r["s"] < 80)  # what leads to it is for nobody else either


def test_building_again_does_nothing_and_everything_is_for_this_user_alone(home):
    assert built(home)[-1].startswith("2 visits taken in") and built(home)[-1].startswith("0 visits taken in")
    files = [f for f in home[1].rglob("*") if f.is_file() and f.name != "lock"]
    assert len(files) > 20 and not any(f.stat().st_mode & 0o077 for f in files)
    assert not any(word in line for line in built(home, every=True) for word in ("raft", "trumpet", "Ada", "Bruno"))


def test_what_is_closed_later_goes_from_the_file_itself_and_comes_back_with_no_building(home):
    from loopy.history.__main__ import main
    built(home)
    assert b"needs more polish" in (home[1] / "history.duckdb").read_bytes() and len(list((home[1] / "stills" / ONE).iterdir())) >= 10
    main(["--folder", str(home[1]), "close", ONE, "45", "38"])
    assert b"needs more polish" not in (home[1] / "history.duckdb").read_bytes() and b"creaks again" in (home[1] / "history.duckdb").read_bytes()
    built(home, every=True)
    assert not any("polish" in r["text"] for r in rows(home))
    main(["--folder", str(home[1]), "close", ONE])
    assert {r["visit"] for r in rows(home)} == {TWO} and not list((home[1] / "stills").glob(f"{ONE}/*.jpg"))


def test_forget_takes_the_lines_the_answer_to_them_the_vectors_and_the_pictures(home):
    began = datetime.fromisoformat("2026-05-05T18:00:00+00:00").timestamp()
    (home[1] / "turns").mkdir()
    write(home[1] / "turns/a.json", dict(began=began + 4, written=1, turns=[dict(who=who or "Bruno", at=datetime.fromtimestamp(began + s + 1.8).astimezone().isoformat(), text=text, cut=False, here=BOTH, strangers=False, secret=False) for s, who, text in RAFT]))
    built(home)
    talks.want(home[1], dict(what="little raft", me="", ids=[], texts=[]))
    assert tidy(home[1]) >= 3 and tidy(home[1]) == 0
    built(home, every=True)
    assert not list((home[1] / "wanted").iterdir())
    left = rows(home)
    assert "raft" not in (home[1] / "turns/a.json").read_text() and "polish" in (home[1] / "turns/a.json").read_text()
    assert not any("raft" in r["text"] for r in left) and any("polish" in r["text"] for r in left)
    assert not any(s["s"] < 20 for s in rows(home, "stills") if s["visit"] == ONE)
    assert "raft" not in (home[1] / "closed.json").read_text()  # a time, and no word of it


def test_forget_me_takes_a_persons_words_what_she_said_to_them_and_every_picture_of_them(home):
    built(home)
    talks.want(home[1], dict(what="", me="Ada", ids=[], texts=[]))
    tidy(home[1])
    assert [r["text"] for r in rows(home)] == [RAFT[2][2]] and not rows(home, "stills") and not any("Ada" in r["text"] for r in rows(home))


def turns_of(name, lines, here=BOTH, late=1.8, **more):
    began = datetime.fromisoformat(f"{name[:4]}-{name[4:6]}-{name[6:8]}T{name[9:11]}:{name[11:13]}:{name[13:15]}+00:00").timestamp()
    return dict(began=began + 4, written=1, turns=[dict(who=who or "Ada", at=datetime.fromtimestamp(began + s + late).astimezone().isoformat(), text=text, cut=False, here=here, strangers=False, secret=False) for s, who, text in lines]) | more


FOURTH = "20260508T180000Z"


def test_a_forgotten_line_does_not_come_back_in_the_place_of_one_that_is_like_it(home):
    lines = [(10, "", "The red buoy is rusty again."), (13, LOOPY, "Poor buoy."), (18, "", "The red buoy is rusty again, captain.")]
    folder = visit(home[0], FOURTH, lines, ballots=[(10, "Ada", ADA)], strangers=False)
    for kept in (lines[:1], lines[2:]):
        found = Visit(folder, turns=turns_of(FOURTH, kept)).read(Closed(home[1]))
        assert [r["s"] for r in found["lines"]] == [10 if kept == lines[:1] else 18] and found["talk"]["left_out"] == 2


def app_wrote(home, name, *files):
    (home[1] / "turns").mkdir(exist_ok=True)
    for file, lines, more in files:
        write(home[1] / f"turns/{file}.json", turns_of(name, lines) | more)


def left_in(home):
    """{file: the seconds in which what is still in it was begun}"""
    at = {text: s for s, _, text in (*RAFT, *LATER)}
    return {file.stem: [at[row["text"]] for row in json.loads(file.read_text())["turns"]] for file in sorted((home[1] / "turns").iterdir())}


LATER = [(200, "", "Once more from the top, the anchor is up."), (220, LOOPY, "Aye."), (7000, "", "This one is for nobody's index.")]
STARTED = datetime.fromisoformat("2026-05-05T18:00:00+00:00").timestamp()


def closes(home, *seconds):
    from loopy.history.__main__ import main
    main(["--folder", str(home[1]), "--sessions", str(home[0]), "close", ONE, *map(str, seconds)])


@pytest.mark.parametrize("known, recorded", [(False, True), (True, True), (True, False)])
def test_what_is_closed_goes_out_of_what_the_app_wrote_as_well_and_nothing_else_does(home, known, recorded):
    """Before the first building, which needs no database, after it, and where the recording is gone already."""
    os.utime(home[0] / f"{ONE}-v70-day/recordings/{ONE}-managed/traces/a/app_events.jsonl", (STARTED + 400, STARTED + 400))
    if known:
        built(home)
    if not recorded:
        shutil.rmtree(home[0] / f"{ONE}-v70-day")
    app_wrote(home, ONE, ("a", RAFT, {}), ("b", LATER[:2], dict(began=STARTED + (90 if known else 190))), ("c", LATER[2:], dict(began=STARTED + 6990)))  # it was started anew in the middle, and later once more without a recording
    app_wrote(home, TWO, ("d", RAFT[:1], {}))
    closes(home, 45, 38)
    assert left_in(home) == dict(a=[10, 14, 70, 74, 100], b=[200, 220], c=[7000], d=[10])
    closes(home, 72, 72)
    assert left_in(home) == dict(a=[10, 14, 100], b=[200, 220], c=[7000], d=[10])
    closes(home)
    assert left_in(home) == dict(c=[7000], d=[10])


def test_a_line_that_only_touches_what_is_closed_goes_from_there_too_and_the_same_words_later_stay(home):
    lines = [(10, "", "The anchor sleeps under the piano."), (30, "", "Well, well."), (34.5, "", "Well, well.")]
    record = visit(home[0], FOURTH, lines, ballots=[(10, "Ada", ADA)], strangers=False) / f"recordings/{FOURTH}-managed/traces/a/app_events.jsonl"
    events = [json.loads(line) for line in record.read_text().splitlines()[:-1]]
    for event in events[1:4]:  # the first one is said slowly and ends at 25
        event["t_ms"] += 0 if event is events[1] else 13500
    record.write_text("\n".join(map(json.dumps, sorted(events, key=lambda event: event["t_ms"]))))
    from loopy.history.__main__ import main
    app_wrote(home, FOURTH, ("a", [(23.5, "", lines[0][2]), *lines[1:]], {}))
    left = lambda: [row["text"] for row in json.loads((home[1] / "turns/a.json").read_text())["turns"]]  # noqa: E731
    main(["--folder", str(home[1]), "--sessions", str(home[0]), "close", FOURTH, "13", "14"])
    assert left() == ["Well, well."] * 2
    main(["--folder", str(home[1]), "--sessions", str(home[0]), "close", FOURTH, "27", "28"])
    assert left() == ["Well, well."]


def test_a_list_that_somebody_has_written_by_hand_is_carried_out_by_the_next_building(home):
    app_wrote(home, ONE, ("a", RAFT, {}))
    app_wrote(home, TWO, ("d", RAFT[:1], {}))
    write(home[1] / "closed.json", [{"visit": ONE, "from": 38, "to": 45}, dict(visit=TWO[:8])])
    built(home)
    assert left_in(home) == dict(a=[10, 14, 70, 74, 100]) and [r["s"] for r in rows(home)] == [10, 14, 70, 74, 100]
    built(home, every=True)
    assert [r["s"] for r in rows(home)] == [10, 14, 70, 74, 100]


def test_what_was_to_be_forgotten_in_a_talk_that_the_app_wrote_nothing_of_stays_out_as_well(home):
    visit(home[0], FOURTH, [(10, "", "My locker is number 7306."), (14, LOOPY, "Noted, 7306."), (20, "", "Forget that, please."), (24, LOOPY, "Gone."), (60, "", "Shall we dance the polka?")],
          ballots=[(at, "Ada", ADA) for at in (10, 20, 60)], strangers=False)
    built(home)
    assert [r["text"] for r in rows(home) if r["visit"] == FOURTH] == ["Shall we dance the polka?"] and not any(5 < s["s"] < 30 for s in rows(home, "stills") if s["visit"] == FOURTH)


def test_a_thing_in_ever_so_many_lines_is_forgotten_too_but_at_the_computer_somebody_is_asked_first(home):
    from loopy.history.__main__ import main
    visit(home[0], "20260424T180000Z", [(3 * n, "", f"The lamp by the {thing} is old, number {n}.") for n, thing in enumerate(THINGS * 2)], ballots=[(3 * n, "Ada", ADA) for n in range(60)], strangers=False, seconds=200)
    built(home)
    with pytest.raises(SystemExit, match="nothing is gone yet"):
        main(["--folder", str(home[1]), "forget", "the lamp"])
    assert sum("lamp" in r["text"] for r in rows(home)) > 40
    talks.want(home[1], dict(what="lamp", me="", ids=[], texts=[]))
    tidy(home[1])
    assert not any("lamp" in r["text"] for r in rows(home)) and any("polish" in r["text"] for r in rows(home))


@pytest.mark.parametrize("what, gone", [("that parade of Bruno's", [0, 2]), ("that parade of Ada's", [1, 2]), ("the parade I told you about last night", [0, 1, 2]), ("the tuba", [3]), ("Bruno's kite", []), ("Bruno", [4])])
def test_the_name_that_her_helper_puts_beside_a_thing_does_not_keep_the_line(what, gone):
    """Or she says that it is forgotten, and the line stays."""
    from loopy.history.find import to_forget
    from loopy.providers.talk_notes import gist

    class Lines:
        def read(self, *_):
            return [dict(id=str(n), visit=ONE, s=100. * n, ended=100. * n, who=who, text=text, here=BOTH) for n, (who, text) in enumerate(said)]
    said = [("Bruno", "I saw a parade with a wagon full of geese."), ("Ada", "My parade was about the moon."), ("somebody", "In that parade a walrus could knit."), ("Bruno", "The tuba is wet."), (LOOPY, "Bruno, you're whistling.")]
    assert [round(row["from"] / 100) for row in to_forget(Lines(), dict(what=" ".join(gist(what))))] == gone


def test_what_was_said_in_a_visit_that_only_comes_in_later_is_forgotten_there_too_and_not_what_is_said_after_that(home):
    built(home)
    talks.want(home[1], dict(what="little raft", me="", ids=[], texts=[]))
    asked = next((home[1] / "wanted").glob("*.json"))
    asked.rename(asked.with_name(f"{int(datetime.fromisoformat('2026-05-14T11:00:00+00:00').timestamp() * 1e9)}.json"))
    tidy(home[1])
    for name in (FOURTH, "20260515T180000Z"):  # the one was not in yet when it was asked for, and in the other somebody spoke of it anew
        visit(home[0], name, [(10, "", "The little raft has a new flag."), (50, "", "Varnish needs time.")], ballots=[(10, "Ada", ADA), (50, "Ada", ADA)], strangers=False)
    built(home)
    assert [(r["visit"], r["s"]) for r in rows(home) if r["visit"] > "20260508"] == [(FOURTH, 50), ("20260515T180000Z", 10), ("20260515T180000Z", 50)] and not [*(home[1] / "wanted").iterdir()]


def test_what_stands_beside_something_that_is_closed_later_is_for_nobody_else_from_then_on(home):
    from loopy.history.__main__ import main
    built(home)
    main(["--folder", str(home[1]), "close", ONE, "38", "45"])
    assert [r["secret"] for r in rows(home) if r["visit"] == ONE] == [True] * 4 + [r["secret"] for r in rows(home) if r["visit"] == ONE][4:] and all(s["secret"] for s in rows(home, "stills") if s["visit"] == ONE and s["s"] < 85)


def test_the_turns_of_a_run_that_nobody_recorded_do_not_empty_the_visit_before_it(home):
    built(home)
    (home[1] / "turns").mkdir()
    began = datetime.fromisoformat("2026-05-05T18:00:00+00:00").timestamp()
    os.utime(home[0] / f"{ONE}-v70-day/recordings/{ONE}-managed/traces/a/app_events.jsonl", (began + 130, began + 130))
    write(home[1] / "turns/x.json", turns_of(ONE, [(9000, "", "Something else.")], began=began + 8990))
    built(home)
    assert len([r for r in rows(home) if r["visit"] == ONE]) == len(RAFT)


# Who may hear it.


@pytest.mark.parametrize("names, strangers, asker, line, may", [
    (["Ada"], False, "Ada", dict(here=BOTH), True), (BOTH, False, "Ada", dict(here=BOTH), True), (BOTH, False, "Bruno", dict(here=ADA), False), (BOTH, False, "Ada", dict(here=ADA, who="Ada"), True),
    (["Bruno"], False, "Bruno", dict(here=ADA), False), (["Bruno"], False, "Bruno", dict(here=[], who="Bruno"), True), (["Ada"], False, "", dict(here=[]), False), (["Ada"], True, "Ada", dict(here=BOTH, who="Ada"), False),
    ([], False, "Ada", dict(here=BOTH, who="Ada"), False), (["Ada"], False, "Ada", dict(here=ADA, who="Ada", secret=True), False), (["Bruno"], False, "Ada", dict(here=ADA, who="Ada"), False)])
def test_the_rule_of_her_book_holds_for_every_word(names, strangers, asker, line, may):
    assert may_hear(dict(who=LOOPY, secret=False) | line, Room(frozenset(names), strangers), asker) is may


def test_it_is_no_looser_than_her_book_and_a_voice_is_not_enough_for_what_one_person_said_alone():
    some = [(), ("Ada",), ("Bruno",), ("Ada", "Bruno")]
    for names, strangers, face, here in itertools.product(some, (False, True), (False, True), some):
        room = Room(frozenset(names), strangers, face)
        assert may_hear(dict(who=LOOPY, secret=False, here=[*here]), room, "Ada") == room.may_hear(here)
        assert not may_hear(dict(who="Ada", secret=False, here=ADA), Room(frozenset(ADA), False, False), "Ada")


def test_in_company_only_who_asks_for_their_own_words_gets_them(home):
    visit(home[0], "20260508T180000Z", [(10, "", "I carve a wooden goose for Bruno, with yellow boots.")], ballots=[(10, "Ada", ADA)], strangers=False)
    among_many(home)
    ask = lambda question, **more: finder(home).search(question, room=Room(frozenset(BOTH)), asker="Ada", **more)["found"]  # noqa: E731
    assert not ask("Who carves a wooden goose with yellow boots?") and not ask("What did Bruno say about a wooden goose?", who="Bruno")
    assert not ask("What did we say about Ada and a wooden goose?") and "goose" in ask("What did I say about a wooden goose?", who="Ada")[0]["text"]


def test_what_may_not_be_told_is_not_even_hinted_at(home):
    among_many(home)
    ask = lambda names, **more: finder(home).search("What is Bruno getting for his jubilee, a trumpet?", room=Room(frozenset(names)), **more)  # noqa: E731
    for names in (["Bruno"], ["Ada"], BOTH):
        assert not any("trumpet" in json.dumps(ask(names, asker=names[0])["found"], default=str) for _ in (1,))
    at_home = finder(home).search("trumpet jubilee")
    assert not at_home["found"] and at_home["hidden"] and "trumpet" in finder(home).search("trumpet jubilee", mine="Ada")["found"][0]["text"]
    assert not finder(home).search("trumpet jubilee", mine="Bruno")["found"]


# Finding.


def test_it_finds_the_exact_line_by_whom_and_when_and_what_was_around_it(home):
    among_many(home)
    now, room = datetime(2026, 5, 9, 12).timestamp(), Room(frozenset(ADA))
    search = lambda question, **more: finder(home).search(question, room=room, asker="Ada", now=now, **more)  # noqa: E731
    best = search("What did Ada say about her little raft that creaks?")
    assert best["sure"] and best["found"][0]["text"] == RAFT[0][2] and [r["who"] for r in best["found"][0]["around"]] == [LOOPY] and [s["visit"] for s in best["found"][0]["stills"]] == [ONE]
    assert search("little raft creaks", who="Bruno")["found"] == [] and search("little raft creaks", when="yesterday")["found"] == [] and search("little raft creaks", when="on Tuesday")["found"]
    assert search("Which ferry goes to the volcano?")["found"] == []


def test_a_hat_that_nobody_spoke_of_is_found_by_the_picture(home):
    among_many(home)
    found = finder(home).search("the walrus hat")["found"]
    assert found[0]["visit"] == TWO and found[0]["who"] == "" and 0 <= found[0]["s"] <= 31 and any("watching me" in r["text"] for r in found[0]["around"])
    assert not finder(home).search("What did she say about a walrus?", room=Room(frozenset(ADA)))["found"]  # no picture shows what somebody said


@pytest.mark.parametrize("words, first, last", [("yesterday", "12-29T04", "12-30T04"), ("last night", "12-29T18", "12-30T04"), ("on Monday", "12-28T04", "12-29T04"), ("last week", "12-21T04", "12-28T04"), ("two days ago", "12-28T04", "12-29T04"),
                                                ("Christmas Eve", "12-24T04", "12-25T04"), ("the 24th of December", "12-24T04", "12-25T04"), ("2037-12-24", "12-24T00", "12-25T04"), ("Sunday morning", "12-27T04", "12-27T12"),
                                                ("last weekend", "12-26T04", "12-28T04"), ("the striped tuba", None, None), ("2037-02-31", None, None)])
def test_a_day_goes_on_until_four(words, first, last):
    found = span(words, datetime(2037, 12, 30, 15).timestamp())
    assert found == (first and tuple(datetime.fromisoformat(f"2037-{t}:00").timestamp() for t in (first, last)))


def test_a_day_is_told_as_people_say_it():
    now, at = datetime(2037, 12, 30, 15).timestamp(), lambda *t: datetime(2037, 12, *t).timestamp()
    assert [told(t, now) for t in (at(30, 9), at(30, 1), at(29, 20), at(27, 20), at(24, 10), at(20, 13))] == ["earlier today", "late last night", "yesterday evening", "on Sunday evening", "on Thursday morning", "on Sunday afternoon, 20 December"]


# In the app.


class Clock:
    now = 1000.

    def __call__(self):
        return self.now


@pytest.fixture
def memory(tmp_path):
    book = tmp_path / "book"
    book.mkdir()
    (book / "book.json").write_text(json.dumps(dict(home=BOTH, reads=ADA, pages=[dict(subject="Ada", person=True), dict(subject="Bruno", person=True)], ids={})))
    (book / "pages.json").write_text(json.dumps({"Ada": dict(made=1, lines=[dict(text="Ada has a little raft called Pelican", hear=BOTH, of=["M-RAFT0001"])])}))
    memory = Memory(Shelf(book), clock=Clock())
    for _ in range(12):
        memory.clock.now += .5
        memory.saw(memory.clock.now, ["Ada"])
    memory.hears(memory.clock.now, "u1", "Ada", "Hey Loopy.")
    return memory


class Told:
    """A stand-in for ``Talks``."""

    def __init__(self, text="", sure=True, when=0.):
        self.found, self.asked, self.wanted, self.last = text and talks.Found(text, SAID if sure else MAYBE, sure, ("x",)), [], [], [(when, dict(id="x", text=text))] if when else []

    first = Talks.first

    async def look(self, args, room, asker=""):
        self.asked.append((args["question"], sorted(room.names), asker))
        return self.found or None

    def lately(self):
        return [line for _, line in self.last]

    def forget(self, what="", **more):
        self.wanted.append((what, more))
        return lambda: None

    def status(self):
        return {}


def back(memory, question, **more):
    return asyncio.run(memory.run("think_back", dict(question=question, **more)))


def test_somebodys_words_come_from_the_talks_and_how_things_are_from_the_book(memory):
    memory.talks = Told("On Tuesday Ada: “The raft creaks.”")
    assert back(memory, "What did Ada say about the raft?")["tell"] == SAID and memory.talks.asked[0][1:] == (["Ada"], "Ada")
    assert back(memory, "What is the little raft of Ada called?") == dict(status="found", text="Ada has a little raft called Pelican", tell=FOUND)
    assert back(memory, "What is the little raft of Ada called?", when="Tuesday")["tell"] == SAID
    assert back(memory, "Who won the race with the snails?")["tell"] == SAID  # which her book knows nothing of
    memory.talks = Told("On Tuesday Bruno: “Snails.”", sure=False)
    assert back(memory, "What did Ada say about her little raft called Pelican?")["tell"] == FOUND and back(memory, "What did Bruno say about snails?")["tell"] == MAYBE
    memory.talks = Told()
    assert back(memory, "What did Bruno say about snails?")["status"] == "nothing"


def test_forget_goes_out_of_both_and_only_somebody_of_the_house_can_ask_for_it(memory):
    memory.talks = Told()
    assert memory.forget("the little raft Pelican")[0] == "forgotten" and memory.talks.wanted[0][0] == "little raft pelican" and memory.talks.wanted[0][1]["texts"] == ["Ada has a little raft called Pelican"]
    era = memory.era
    assert memory.forget("the snails")[0] == "forgotten" and memory.era == era + 1 and memory.forget("everything") is None and len(memory.talks.wanted) == 2
    memory.talks = Told("a line", when=memory.clock.now)
    assert memory.forget("that")[0] == "forgotten" and memory.talks.wanted == [("", dict(me="", that=True, texts=[]))]
    assert memory.forget("me")[0] == "forgotten" and memory.talks.wanted[-1][1]["me"] == "Ada"
    memory.clock.now += 200
    assert memory.forget("the snails") is None and len(memory.talks.wanted) == 2


SERVES = """
import sys; sys.path[:0] = {paths!r}
from pathlib import Path
from test_past_talks import Seen, words_as_numbers
from loopy.history.__main__ import serve
from loopy.history.find import Finder
folder = Path({folder!r})
serve(folder, Finder(folder, words_as_numbers, Seen()))
"""


def test_the_app_asks_a_process_of_its_own_and_what_is_forgotten_is_gone_from_the_disk(home, memory):
    among_many(home)
    command = [sys.executable, "-c", SERVES.format(paths=[str(Path(__file__).parent), *sys.path], folder=str(home[1]))]

    async def play():
        its = memory.talks = Talks(home[1], memory, command=command, wall=lambda: datetime(2026, 5, 9, 12).timestamp())
        service = asyncio.create_task(its.attend())
        async with asyncio.timeout(30):
            while not its.ready:
                await asyncio.sleep(.05)
            found = await memory.run("think_back", dict(question="What did Ada say about her little raft that creaks?", said_by="Ada", when="Tuesday"))
            when = told(datetime.fromisoformat("2026-05-05T18:00:10+00:00").timestamp(), its.wall())  # the same moment is a morning in one time zone and an evening in another
            assert found["text"] == f"{when[0].upper()}{when[1:]}. Ada: “" + RAFT[0][2] + "” You: “" + RAFT[1][2] + "”" and found["tell"] == SAID
            assert len(message("think_back", found).encode()) <= APPEND_BYTES and "Word for word" in message("think_back", found)
            memory.saw(memory.clock.now, ["Bruno"])
            assert (await memory.run("think_back", dict(question="What did Ada say about a trumpet?")))["status"] == "nothing"
            assert memory.forget("that")[0] == "forgotten"
            memory.todo.pop()()
            while (home[1] / "history.duckdb").read_bytes().count(b"creaks again"):
                await asyncio.sleep(.05)
            assert await its.look(dict(question="the little raft that creaks"), Room(frozenset(ADA)), "Ada") is None
        service.cancel()
        await asyncio.gather(service, return_exceptions=True)
        return its
    its = asyncio.run(play())
    assert its.process.returncode == 0 and its.counts["faults"] == 0
    turns = json.loads(its.file.read_text())
    assert [r["text"] for r in turns["turns"]] == ["Hey Loopy."] and its.file.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("program", ["import sys; sys.exit(3)", "print('{\"ready\": false, \"why\": \"no file\"}')", "import time; print('{\"ready\": true}', flush=True); time.sleep(60)", "print('nonsense')"])
def test_whatever_is_wrong_with_that_process_she_only_does_without(memory, tmp_path, monkeypatch, program):
    monkeypatch.setattr(talks, "WAITS_S", .2)

    async def play():
        its = memory.talks = Talks(tmp_path / "history", memory, command=[sys.executable, "-c", program])
        service = asyncio.create_task(its.attend())
        await asyncio.sleep(.6)
        assert (await memory.run("think_back", dict(question="What did Bruno say about snails?")))["status"] == "nothing" and not service.done()
        service.cancel()
        await asyncio.gather(service, return_exceptions=True)
        assert its.process.returncode is not None
    asyncio.run(asyncio.wait_for(play(), 20))


QUIET = [sys.executable, "-c", "import sys; print('{\"ready\": true}', flush=True); sys.stdin.read()"]


@pytest.mark.parametrize("stays_on", [False, True])
def test_what_is_taken_back_in_the_talk_goes_from_the_disk_at_once_also_if_play_ends_right_then(memory, tmp_path, monkeypatch, stays_on):
    monkeypatch.setattr(talks, "WRITES_S", 0.)
    memory.hears(memory.clock.now, "u2", "Ada", "My raft creaks.")

    async def play():
        its = memory.talks = Talks(tmp_path / "history", memory, command=QUIET)
        service = asyncio.create_task(its.attend())
        async with asyncio.timeout(20):
            while not its.file.exists() or "raft" not in its.file.read_text():
                await asyncio.sleep(.05)
                memory.clock.now += .05
            monkeypatch.setattr(talks, "WRITES_S", 1e9)
            memory.withdraw(["u1", "u2"])
            while stays_on and "raft" in its.file.read_text():
                await asyncio.sleep(.05)
            service.cancel()
            await asyncio.gather(service, return_exceptions=True)
        return json.loads(its.file.read_text())["turns"]
    assert asyncio.run(play()) == []


def test_that_is_what_she_was_told_first_and_what_is_let_go_is_not_told_beside_something_else_either(memory, tmp_path):
    line = lambda n, text, **more: dict(id=str(n), at=1.8e9, s=n, who="Ada", text=text, around=[]) | more  # noqa: E731
    found = [line(1, "My little raft creaks again."), line(2, "word " * 200), line(3, "The harbour was striped.")]

    async def play():
        its = memory.talks = Talks(tmp_path, memory)
        answers = [dict(sure=True, found=found), dict(sure=True, found=[line(9, "The drum wobbles.", around=[line(8, "The little raft creaks, too.")])])]

        async def answer(**_):
            return answers.pop(0)
        its._ask = answer
        await its.look(dict(question="the raft"), Room(frozenset(ADA)), "Ada")
        assert memory.forget("that")[0] == "forgotten"
        memory.todo.pop()()
        return (await its.look(dict(question="the drum"), Room(frozenset(ADA)), "Ada")).text
    text = asyncio.run(play())
    wanted = json.loads(next((tmp_path / "wanted").glob("*.json")).read_text())
    assert "1" in wanted["ids"] and "drum" in text and "raft" not in text


def test_forget_me_right_after_an_old_line_also_takes_them_out_of_her_book_and_a_long_talk(memory):
    memory.talks = Told("a line", when=memory.clock.now)
    assert memory.forget("me")[0] == "forgotten" and not [*memory.shelf.lines("Ada")] and not memory.turns
    memory.hears(memory.clock.now, "u7", "Ada", "The tuba is mine, by the way.")
    memory.hears(memory.clock.now, "u8", "Ada", "And the kiln is hot.")
    memory.talks = Told()
    assert memory.forget("the tuba")[0] == "forgotten" and [r["text"] for r in memory.turns] == ["And the kiln is hot."]


def test_whoever_comes_in_while_she_is_thinking_does_not_hear_it(memory):
    memory.talks = Told("On Tuesday Ada: “The raft creaks.”")
    look = memory.talks.look

    async def slowly(*args):
        memory.clock.now += 1
        memory.saw(memory.clock.now, ["Ada", "Bruno"])
        return await look(*args)
    assert back(memory, "What did Ada say about the raft?")["status"] == "found"
    memory.talks.look = slowly
    assert back(memory, "What did Ada say about the raft?")["status"] == "no_answer"


def test_one_question_that_gets_no_answer_does_not_take_the_answer_of_the_next(memory, tmp_path, monkeypatch):
    program = "import sys, json; print('{\"ready\": true}', flush=True)\nfor line in sys.stdin:\n    n = json.loads(line)['n']\n    if n == 2: import time; time.sleep(.4); print(json.dumps(dict(n=n)), flush=True)"
    monkeypatch.setattr(talks, "WAITS_S", .5)

    async def play():
        its = Talks(tmp_path, memory, command=[sys.executable, "-c", program])
        service = asyncio.create_task(its.attend())
        while not its.ready:
            await asyncio.sleep(.02)
        first = asyncio.create_task(its._ask(do="a"))
        await asyncio.sleep(.3)
        second = await its._ask(do="b")
        service.cancel()
        await asyncio.gather(service, return_exceptions=True)
        return await first, second
    assert asyncio.run(asyncio.wait_for(play(), 20)) == (None, dict(n=2))


def test_the_process_gets_no_key(memory, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "made up")
    out = tmp_path / "env"

    async def play():
        its = Talks(tmp_path / "history", memory, command=[sys.executable, "-c", f"import os; open({str(out)!r}, 'w').write(' '.join(os.environ)); print('{{\"ready\": false}}')"])
        await asyncio.wait_for(its._run(), 20)
    asyncio.run(play())
    assert "PYTHONPATH" in out.read_text() and not re.search("KEY|TOKEN", out.read_text())


def test_the_answer_fits_into_what_the_voice_takes_at_once(memory, tmp_path):
    its = Talks(tmp_path, memory, wall=lambda: datetime(2037, 12, 30, 15).timestamp())
    row = lambda n, who, text: dict(id=str(n), at=datetime(2037, 12, 20, 13).timestamp() + n, s=n, who=who, text=text)  # noqa: E731
    for text in ("ऊँट " * 90, "word " * 200, "Yes."):
        lines = [row(9, "Ada", text) | dict(around=[row(5, LOOPY, text), row(12, "somebody", text)]), row(90, "Bruno", text) | dict(around=[])]
        said = its._told(lines)
        assert "Ada: “" in said and len(message("think_back", dict(status="found", text=said, tell=SAID)).encode()) <= APPEND_BYTES
    assert said.startswith("On Sunday afternoon, 20 December. You: “Yes.” Ada: “Yes.” Somebody: “Yes.”") and "Bruno: “Yes.”" in said
    assert its._told([dict(row(9, "", ""), around=[row(5, "Ada", "Look!")])]) == "On Sunday afternoon, 20 December you saw something like it. Ada: “Look!”"


@pytest.mark.parametrize("question, first", [("What did Ada say about the windmill?", True), ("When did we talk about the moon?", True), ("What exactly was my joke about the walrus?", True), ("What happened the evening with the walrus hat?", True),
                                             ("Have I ever told Bruno that?", True), ("Who won the last game?", False), ("What is Ada's favourite knot?", False), ("What do I know about Bruno?", False)])
def test_which_question_goes_where(question, first):
    assert Talks.first(None, dict(question=question)) is first and Talks.first(None, dict(question="Who won?", when="Monday"))


@pytest.mark.parametrize("question", ["What was that thing with the ferry?", "What did Ada say about the windmill?"])
def test_her_helper_says_which_question_goes_where_whatever_its_words(question):
    assert Talks.first(None, dict(question=question, exact=True)) and not Talks.first(None, dict(question=question, exact=False))
    assert Talks.first(None, dict(question=question, exact=False, said_by="Ada"))


def test_without_the_switch_her_helper_hears_nothing_of_it():
    from loopy.providers import gpt_tools
    from loopy.providers.gpt_live import GPTConfig
    config = GPTConfig(gemma_body=True, conversational_body=True)
    one = lambda **more: next(t for t in gpt_tools.catalog(config, {"runtime_sleep"}, composes=True, memory=True, **more) if t["name"] == "think_back")  # noqa: E731
    assert list(one()["parameters"]["properties"]) == ["question"] and one()["strict"] and one()["description"] == gpt_tools.THINK_BACK
    assert list(one(talks=True)["parameters"]["properties"]) == ["question", "said_by", "when", "exact"] and one(talks=True)["parameters"]["required"] == ["question"]
    assert len(json.dumps(one(talks=True))) - len(json.dumps(one())) < 140 * 4.3


async def test_with_the_switch_she_asks_herself_first_and_sends_nobody_to_the_one_who_said_it(memory):
    """With the principle alone, that what people tell her is theirs, she would send them to each other also for what all of them have heard."""
    from loopy.prompts.play_functions import CONFIDENCES, OTHER_DAYS
    from tests.test_gpt_live import rig
    for its in (None, Told()):
        memory.talks = its
        async with rig(character="new", memory=memory) as (_, peer, _):
            assert (OTHER_DAYS in peer.session["instructions"]) is (its is not None) and CONFIDENCES.strip() in peer.session["instructions"]
    assert len(OTHER_DAYS.encode()) < 70 * 4.27


def test_without_its_models_and_a_first_building_she_says_what_is_missing(tmp_path, monkeypatch):
    from loopy import history
    from loopy.history.__main__ import main
    monkeypatch.setattr(history, "find_spec", lambda name: None)
    for command in (["build"], ["search", "a raft"], ["forget", "the raft"], ["status"]):
        with pytest.raises(SystemExit, match="There is no .*loopy history setup"):
            main(["--folder", str(tmp_path), *command])
    assert str(tmp_path / "closed.json") in history.lacks(tmp_path) and "loopy history setup" in history.lacks(tmp_path)
    for name in history.NEEDED:
        assert history.lacks(tmp_path)
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    assert history.lacks(tmp_path) == ""


@pytest.mark.parametrize("words", [["--help"], ["search", "--help"], [], ["--folder", "{}", "close", ONE]])
def test_loopy_history_takes_its_own_switches(tmp_path, monkeypatch, capsys, words):
    from loopy.operator import cli
    monkeypatch.setattr(sys, "argv", ["loopy", "history", *(word.format(tmp_path) for word in words)])
    if "close" in words:
        cli.main()
        assert Closed(tmp_path).whole(ONE) and capsys.readouterr().out == "Written down\n"
        return
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert ended.value.code == 0 and capsys.readouterr().out.startswith("usage: loopy history" + " search" * ("search" in words))


def test_it_needs_her_memory():
    from loopy.runtime.app import parser, validate_args
    assert parser().parse_args([]).history == "off"
    with pytest.raises(ValueError, match="--history needs --her-memory"):
        validate_args(parser().parse_args(["--history", "on"]))


def test_her_memory_without_it_is_as_before(memory):
    assert memory.talks is None and "talks" not in memory.status()


def test_the_sound_of_a_visit_is_where_it_says(home):
    record = home[0] / f"{ONE}-v70-day/recordings/{ONE}-managed"
    with wave.open(str(record / "mic_16k.wav"), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(320))
    line = Visit(home[0] / f"{ONE}-v70-day").read(Closed(home[1]))["lines"][0]
    assert (home[0] / line["sound"]).exists() and (home[0] / line["film"]).exists()

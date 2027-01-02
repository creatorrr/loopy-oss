"""The rehearsed launch: what it refuses, what it starts with, that a stop keeps Loopy down, and that nothing but the production End
takes its motors off, whoever dies meanwhile."""

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.devices.devices import owner_lock_path
from loopy.runtime.arguments import validate_args
from loopy.runtime.config import namespace
from tools.robot import preflight as day

ENGAGED = dict(state="engaged", body=dict(state="awake"))

NOW = time.strftime("%H:%M")  # when somebody last looked at the robot


TEST_HOST = "192.0.2.42"


def args(*words):
    return day.arguments().parse_args(words)


@pytest.fixture(autouse=True)
def nobodys_day(monkeypatch, tmp_path):
    """No test touches the run that may be going on, or what a run puts into the environment."""
    monkeypatch.setattr(day, "ROBOT", TEST_HOST)
    monkeypatch.setattr(day, "HARDWARE", "fixture-id")
    monkeypatch.setattr(day, "DAY", tmp_path / "day")
    for name in ("LOOPY_CONFIG_HOME", "LOOPY_RUNTIME_DIR", "LOOPY_SESSION_ROOT", "LOOPY_PLAY_DATABASE"):
        monkeypatch.setenv(name, str(tmp_path / "x"))
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "0")
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", "")  # whatever the .env of this computer says


def test_a_run_with_kore_is_found_by_status_and_end_but_never_by_history(monkeypatch, tmp_path):
    from loopy.history.visits import folders

    monkeypatch.setenv("HOME", str(tmp_path))
    day.DAY.mkdir()
    options = "--live-model", "gemini-live-1", "--memory", "read"
    kore = day.visit_root(args(*options))
    ordinary = day.visit_root(args())
    assert kore.parent == ordinary.parent == tmp_path / "loopy-data/sessions"
    for root in (kore, ordinary):
        root.mkdir(parents=True)
        (root / "run.json").write_text("{}")
    day.claim(kore)
    assert day.current() == kore
    assert folders(kore.parent) == [ordinary]
    rehearsal = day.visit_root(args(*options, "--dry-run"))
    assert rehearsal.parent == day.DAY and rehearsal.name.endswith("-v70-rehearsal")


@pytest.mark.parametrize("words", [
    [], ["--robot", TEST_HOST], ["--yes-the-robot-is-clear", NOW], ["--robot", "192.0.2.43", "--yes-the-robot-is-clear", NOW], ["--put-away"],
    ["--recover", "--robot", TEST_HOST], ["--partner", "scripted", "--robot", TEST_HOST], ["--check", "--robot", "192.0.2.43"],
    ["--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW, "--minutes", "0"], ["--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW, "--minutes", "90"]])
def test_nothing_moves_without_the_address_and_the_word_that_it_is_clear(words):
    assert day.refused(args(*words))


@pytest.mark.parametrize("words", [["--check"], ["--dry-run"], ["--end"], ["--status"], ["--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW],
                                   ["--put-away", "--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW], ["--check", "--robot", TEST_HOST]])
def test_what_may_start(words):
    assert day.refused(args(*words)) is None


def test_the_key_of_her_store_goes_along_only_if_she_is_to_remember_and_the_mac_is_nobody_to_remember(monkeypatch, tmp_path):
    chosen = day.choose()  # what was before today comes to her mind only when asked for, and never with the old body
    assert (chosen["her_memory"], args().memory, day.remembering(chosen, "on")["her_memory"], day.remembering(day.choose("plans"), "on")["her_memory"]) == ("off", "off", "on", "off")
    names = ("OPENAI_API_KEY", "GEMINI_API_KEY", "LOOPY_MEMSTORE_TOKEN", "LOOPY_MEMSTORE_SERVICE_TOKEN", "LOOPY_WIKI_TOKEN")
    (tmp_path / ".env").write_text("".join(f"{name}=x\n" for name in names))
    monkeypatch.setattr("loopy.devices.devices.owner_lock_path", lambda *_: tmp_path / "lock")
    for name in (*names, "GOOGLE_API_KEY", "CELERIS_API_KEY"):
        monkeypatch.setenv(name, "from the shell")
    assert day.lend_keys() == ["GEMINI_API_KEY", "OPENAI_API_KEY"] and not any(k.startswith("LOOPY") and k.endswith("TOKEN") for k in os.environ)
    assert "LOOPY_MEMSTORE_TOKEN" in day.lend_keys(memory="read") and "LOOPY_WIKI_TOKEN" not in os.environ and "LOOPY_MEMSTORE_SERVICE_TOKEN" not in os.environ
    assert day.lend_keys(fake=True, memory="on") == ["OPENAI_API_KEY"] and "LOOPY_MEMSTORE_TOKEN" not in os.environ
    robot = "--robot", day.ROBOT, "--yes-the-robot-is-clear", NOW, "--partner", "scripted", "--memory"
    assert "remember" in day.refused(args(*robot, "on")) and day.refused(args(*robot, "read")) is None


def test_a_start_without_a_book_or_a_store_says_what_is_missing_and_goes_on(monkeypatch, tmp_path):
    from loopy.book import shelf
    monkeypatch.setattr(shelf, "place", lambda: tmp_path / "book")
    monkeypatch.delenv("LOOPY_MEMSTORE_TOKEN", raising=False)
    settings = day.remembering(day.choose(), "on")

    def told():
        rows = {}
        for row in day.local_rows(settings):  # what comes after it asks the Mac
            if row["name"] == "Play's own check":
                return rows
            rows |= {row["name"]: row} if row["name"] in ("her memory", "her store") else {}
    rows = told()
    assert all(r["ok"] for r in rows.values()) and "seed begins a book" in rows["her memory"]["detail"] and "LOOPY_MEMSTORE_TOKEN" in rows["her store"]["detail"]
    shelf.Shelf(tmp_path / "book").write("book", dict(home=["Ada"]))
    monkeypatch.setenv("LOOPY_MEMSTORE_TOKEN", "key")
    assert "seed" not in told()["her memory"]["detail"] and "her store" not in told()
    (tmp_path / "book/pages.json").write_text("{broken")
    assert told()["her memory"] == dict(name="her memory", ok=True, detail="her book cannot be read (JSONDecodeError)")
    settings = day.remembering(settings, "off")
    assert not told()


def test_she_keeps_an_album_only_if_she_remembers_and_nobody_is_made_up():
    chosen = day.choose()
    assert (chosen["album"], args().album, day.remembering(chosen, "read", "on")["album"], day.remembering(chosen, "off", "on")["album"], day.remembering(chosen, "on")["album"]) == ("off", "off", "on", "off", "off")
    robot = "--robot", day.ROBOT, "--yes-the-robot-is-clear", NOW, "--album", "on"
    assert "album" in day.refused(args(*robot)) and "album" in day.refused(args(*robot, "--memory", "read", "--partner", "scripted")) and day.refused(args(*robot, "--memory", "on")) is None


def test_her_night_begins_beside_whatever_comes_next(monkeypatch, tmp_path):
    from loopy.book import shelf
    monkeypatch.setattr(shelf, "place", lambda: tmp_path / "book")
    begun = []
    monkeypatch.setattr(day.subprocess, "Popen", lambda words, **more: begun.append((words, more)))
    day.her_night(tmp_path, lambda text: begun.append(text))
    (words, more), said = begun
    assert words[-3:] == ["-m", "loopy.book", "night"] and more["start_new_session"] and str(tmp_path / "night.log") in said
    shelf.Shelf(tmp_path / "book").write("halt", dict(at=1., why="Asked “Who am I?” she said “bowline”."))
    day.her_night(tmp_path, lambda text: begun.append(text))
    assert "STOPPED WRITING" in begun[-1] and "bowline" not in begun[-1]  # whoever starts her need not read it all


def test_forget_that_reaches_her_store_also_after_a_visit_of_which_nothing_is_kept(monkeypatch, tmp_path):
    from loopy.book import shelf
    monkeypatch.setattr(shelf, "place", lambda: tmp_path / "book")
    assert not day.to_be_forgotten()
    her = shelf.Shelf(tmp_path / "book")
    her.forget(["M-LAMP0001"], "Ada wants it gone")[0]()
    assert day.to_be_forgotten()
    (tmp_path / "book/gone.json").write_text("{broken")
    assert not day.to_be_forgotten()


EVENING = ("--character new --reserve-ms 400 --decide on --feel shadow --inner write --memory on --album on --voice marin --body-sounds on --glide ways --held on "
           "--keeps-looking on --chest on --deep-thought on --hats mac --history on --curious on --own-pictures on --draws on --patience on").split()  # nearly all that can be on at once


def test_what_was_said_joins_the_other_talks_beside_whatever_comes_next(monkeypatch, tmp_path):
    begun, told = [], []
    monkeypatch.setattr(day.subprocess, "Popen", lambda command, **how: begun.append((command, how["start_new_session"])))
    day.her_history(tmp_path, told.append)
    assert begun[0][0][-3:] == ["-m", "loopy.history", "build"] and "nice" in begun[0][0] and begun[0][1] and (tmp_path / "history.log").exists() and "history.log" in told[0]


def talks_of_other_days(folder):
    for name in ("closed.json", "lib/duckdb", "models/words/model.onnx", "models/pictures/text.onnx", "history.duckdb"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).touch()


@pytest.mark.parametrize("how, screen", [(["--check"], True), (["--check"], False), (["--dry-run"], True)])
async def test_every_switch_of_an_evening_gets_to_the_app(monkeypatch, tmp_path, how, screen):
    """launch.sh refuses a start with a switch that it doesn't know. A rehearsal leaves out what would ask a paid service or touch what is hers."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", "1")  # which --decide on needs
    monkeypatch.setattr(day, "DAY", tmp_path / "day")
    (tmp_path / "day").mkdir()
    monkeypatch.setattr(day, "lend_keys", lambda **_: [])
    base = tmp_path / ".local/share/loopy"
    if screen:
        (base / "chest").mkdir(parents=True)
        (base / "chest/screen.json").write_text('{"host": "192.0.2.7"}')
        (base / "chest-venv/bin").mkdir(parents=True)
        (base / "chest-venv/bin/python").touch()
        talks_of_other_days(tmp_path / "loopy-data/history")
    seen, told = [], []
    monkeypatch.setattr(day, "say", told.append)

    async def check(settings, **_):
        seen.append(settings)
        return dict(ready=False)

    monkeypatch.setattr(day, "check", check)
    chosen = args(*how, *EVENING)
    assert day.refused(chosen) is None and await day.launch(chosen) == 1
    got = {k: seen[0][k] for k in ("body_motion", "character", "playback_reserve_ms", "body_sounds", "glide", "held", "keeps_looking", "hats", "patience")}
    assert got == dict(body_motion="stream", character="new", playback_reserve_ms=400, body_sounds="on", glide="ways", held="on", keeps_looking="on", hats="mac", patience="on")
    rest = tuple(seen[0][k] for k in ("decide", "feel", "inner", "her_memory", "album", "own_pictures", "curious", "deep_thought", "chest", "draws", "history"))
    assert rest == (("off", "off", "off", "read", "off", "off", "off", "off", "off", "off", "off") if how == ["--dry-run"] else ("on", "shadow", "write", "on", "on", "on", "on", "on", *["on" if screen else "off"] * 3))
    assert any("THE WORDS OF OTHER DAYS" in line for line in told) is not screen
    assert any("SHE WEARS NO SCREEN" in line for line in told) is not screen


def test_it_says_when_nobody_can_hear_her_hat(monkeypatch, tmp_path):
    from loopy.runtime import hats
    monkeypatch.setattr(hats, "folder", lambda: tmp_path / "hats")
    assert day.hat_note().startswith("NOBODY HEARS IT")
    (tmp_path / "hats-venv/bin").mkdir(parents=True)
    (tmp_path / "hats-venv/bin/python").touch()
    assert day.hat_note().startswith("NOBODY KNOWS IT")
    hats.write("sensor.json", dict(address="made up"))
    hats.write("last.json", dict(on=True))
    assert day.hat_note() == "known, and it was on her head when last heard of"


@pytest.mark.parametrize("word", ["--yes", "--yes-the-robot", "--rob", "--en"])
def test_no_word_may_be_shortened(word):
    """launch.sh looks for the whole word before it takes the lock of the Linux machine."""
    with pytest.raises(SystemExit):
        args("--robot", TEST_HOST, word)


def test_the_run_has_everything_new_and_nothing_that_the_owner_saved(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    saved = tmp_path / ".config/loopy/config.json"
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps(dict(settings=dict(tracking_speed=7, memstore=True))))
    chosen = day.choose()
    assert chosen["body_motion"] == "stream" and chosen["host"] == TEST_HOST and chosen["hardware_id"] == day.HARDWARE
    assert all(chosen[k] for k in ("line_reader", "line_reader_python", "quick_words", "recording", "body_face_follow", "body_mirror_tilt"))
    assert chosen["quick_ears"] == "auto" and not chosen["quick_pictures"]
    assert chosen["tracking_speed"] == 42 and not any(chosen[k] for k in ("memstore", "autonomy", "cognition", "laptop_mic"))
    plans = day.choose("plans")
    assert plans["body_motion"] == "plans" and plans["line_reader"] is plans["quick_words"] is None
    bare = day.choose("none")
    assert bare["body_controller"] == "classic" and bare["motion"] and bare["host"] == TEST_HOST and not bare["camera"]
    assert chosen["character"] == "classic" and day.choose(character="new")["character"] == "new"
    assert (chosen["mouth"], day.choose(mouth="cheeky")["mouth"], args().mouth, args("--mouth", "cheeky").mouth) == ("clean", "cheeky", "clean", "cheeky")  # nobody gets swearing, a decision or a memory without asking
    assert (args().decide, args("--decide", "on").decide, args().memory, chosen["her_memory"]) == ("off", "on", "off", "off")
    assert (chosen["web"], chosen["place"], day.choose(place="Lisbon")["place"], day.choose(fake=True)["web"], day.choose("plans")["web"]) == ("auto", "auto", "Lisbon", "off", "auto")  # a rehearsal asks nobody
    assert chosen["playback_reserve_ms"] == 800 and day.choose(reserve_ms=400)["playback_reserve_ms"] == 400
    assert (chosen["hats"], day.choose(hats="mac")["hats"], day.choose("plans", hats="mac")["hats"], day.choose("none", hats="mac")["hats"]) == ("off", "mac", "off", "off")
    assert (chosen["chest"], args().chest, *(day.with_chest(day.choose(motion), "on")["chest"] for motion in ("stream", "plans", "none"))) == ("off", "off", "on", "off", "off")
    history = [day.with_history(day.remembering(day.choose(motion), memory), "on")["history"] for motion, memory in (("stream", "on"), ("stream", "off"), ("plans", "on"))]
    assert (chosen["history"], args().history, *history) == ("off", "off", "on", "off", "off")
    assert (chosen["curious"], args().curious, *(day.remembering(day.choose(motion), "on", curious="on")["curious"] for motion in ("stream", "plans", "none"))) == ("off", "off", "on", "off", "off")
    assert day.remembering(day.choose(), "off", curious="on")["curious"] == "off"
    up = "--robot", TEST_HOST, "--yes-the-robot-is-clear", time.strftime("%H:%M")
    assert all(f"{what} " in day.refused(args(*up, what, "on")) for what in ("--curious", "--history"))  # which both ask her memory
    assert (chosen["held"], args().held, *(day.choose(motion, held="on")["held"] for motion in ("stream", "plans", "none"))) == ("auto", "auto", "on", "auto", "auto")  # which is on with the new body alone
    assert (chosen["own_pictures"], chosen["draws"], args().own_pictures, args().draws) == ("off",) * 4
    assert all("need --album on" in day.refused(args(*up, what, "on")) for what in ("--draws", "--own-pictures"))
    # What is said near her goes to Google only when asked for and with paid billing, and never from a rehearsal or with the old body
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", "0")
    for how in ("shadow", "on"):
        with pytest.raises(ValueError, match="LOOPY_ER_PAID_TIER=1"):
            day.choose(decide=how)
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", "1")
    for how in ("shadow", "on"):
        assert (chosen["decide"], day.choose(decide=how)["decide"], day.choose(decide=how, fake=True)["decide"], day.choose(fake=True)["decide"]) == ("off", how, "off", "off")
        assert (day.choose("plans", decide=how)["decide"], day.choose("none", decide=how)["decide"]) == ("off", "off")
    for settings, comes_to in ((day.choose(), "on"), (day.choose("plans"), "off"), (day.choose("none"), "off")):  # here with paid billing, which alone chooses no quick decision
        validate_args(starts := namespace(settings))
        assert (starts.decide, starts.held, starts.keeps_looking) == ("off", comes_to, comes_to)
    felt = [(c["feel"], c["inner"]) for c in (chosen, day.choose(decide="on", feel="on", inner="look"), day.choose(decide="on", feel="on", inner="look", fake=True), day.choose("plans", feel="on", inner="look"))]
    assert felt == [("off", "off"), ("on", "look"), ("off", "off"), ("off", "off")] and (args().feel, args().inner) == ("off", "off")
    assert [day.rehearsed(m) for m in ("off", "read", "on")] == ["off", "read", "read"]  # and nothing that a rehearsal says is kept
    own = day.choose(decide="shadow", decider="own")
    assert (chosen["decider"], chosen["decider_model"], own["decider"], own["decider_model"]) == ("gemini", None, "own", str(day.LIVE / "decide/own"))
    assert set(day.pinned(own)) - set(day.PINNED) == {"quick decision's model"} and day.pinned(day.choose(decide="shadow")) == day.pinned(day.choose(decider="own")) == day.PINNED
    assert day.choose(decide="on", decider="own", fake=True)["decider_model"] is None  # or the practice would want a model that is not supplied
    assert (args().will, args().helper, args().decider, args().places, args().glide) == ("off", "hosted", "gemini", "off", "off") == tuple(chosen[k] for k in ("will", "helper", "decider", "places", "glide"))
    fake = day.choose(fake=True)
    assert fake["host"] == "127.0.0.1" and fake["er"] == "off" and fake["identity_gallery"] is None and fake["body_motion"] == "stream"


def test_a_quick_decision_without_paid_billing_is_refused_in_one_sentence(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOOPY_ER_PAID_TIER", "0")
    assert asyncio.run(day.launch(args("--check", "--decide", "shadow"))) == 2
    told = capsys.readouterr().out
    assert told.startswith("Nothing was started. --decide needs --er-paid-tier.") and "LOOPY_ER_PAID_TIER=1" in told and "Traceback" not in told


def test_paid_billing_is_read_beside_the_keys_before_anything_is_refused(monkeypatch, tmp_path):
    """The copy that launch.sh starts has no .env of its own."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("loopy.devices.devices.owner_lock_path", lambda *_: tmp_path / "lock")
    monkeypatch.setattr(day, "ROOT", tmp_path / "copy")
    monkeypatch.setattr(day, "lend_keys", lambda **_: [])
    day.DAY.mkdir()
    seen = []

    async def check(settings, **_):
        seen.append(settings["live_model"])
        return dict(ready=False)

    monkeypatch.setattr(day, "check", check)
    for written, ended in (("0", 2), ("1", 1)):  # refused in a sentence, or looked at and not ready
        (tmp_path / ".env").write_text(f"LOOPY_ER_PAID_TIER={written}\n")
        monkeypatch.delenv("LOOPY_ER_PAID_TIER")
        assert asyncio.run(day.launch(args("--check", "--live-model", "gemini-live-1"))) == ended
    assert seen == ["gemini-live-1"]


def test_a_practice_goes_without_what_nobody_supplied_and_says_so_in_one_line(monkeypatch, tmp_path):
    """As on a Mac that has only what the guide installs. A run with the robot needs all of it still."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(day, "PINNED", {name: (tmp_path / str(n), known) for n, (name, (_, known)) in enumerate(day.PINNED.items())})
    monkeypatch.setattr(day, "gym_there", lambda: False)
    monkeypatch.setattr(day, "free_gb", lambda: 30.)
    monkeypatch.setattr(day, "subprocess", SimpleNamespace(run=lambda *a, **k: SimpleNamespace(stdout="AC Power"), CalledProcessError=OSError))
    lock = tmp_path / "checkout/.reachy-app.lock"
    lock.parent.mkdir()
    monkeypatch.setattr("loopy.devices.devices.owner_lock_path", lambda *_: lock)

    def look(settings, **how):
        return {row["name"]: row for row in day.local_rows(settings, **how)}

    chosen = day.choose(fake=True)
    assert chosen["line_reader"] is chosen["line_reader_python"] is chosen["quick_words"] is None and chosen["body_motion"] == "stream"
    strict = look(day.choose())
    assert not any(strict[name]["ok"] for name in ("line reader's model", "quick words' model", "the project's lock")) and not lock.exists()
    assert "plans stays the default" in strict and "not supplied, and gone without" not in strict
    practice = look(chosen, fake=True, practice=True)
    without = practice["not supplied, and gone without"]
    assert without["ok"] and all(word in without["detail"] for word in ("line reader", "quick words", "drawn room"))
    assert not {"line reader's model", "quick words' model", "plans stays the default"} & set(practice)
    assert practice["the project's lock"]["ok"] and lock.stat().st_mode & 0o777 == 0o600
    assert not practice["Gemma's checkpoint"]["ok"]  # which the guide does install
    plans = look(day.choose("plans", fake=True), fake=True, practice=True)["not supplied, and gone without"]["detail"]
    assert "reader" not in plans and "drawn room" in plans
    for name in day.SUPPLIED.values():  # and with them it practises with them
        day.PINNED[name][0].mkdir()
    chosen = day.choose(fake=True)
    assert chosen["line_reader"] and chosen["line_reader_python"] and chosen["quick_words"]
    assert not look(chosen, fake=True, practice=True)["line reader's model"]["ok"]  # an unknown one is not taken for the one that was tried


def test_a_mac_without_a_linux_machine_has_no_gym_and_nothing_left_in_it(monkeypatch):
    def run(words, **_):
        raise FileNotFoundError(words[0])

    monkeypatch.setattr(day.subprocess, "run", run)
    assert day.gym_there() is False and day.inside_left() == {}


def test_the_drawn_room_is_a_scene_like_the_gyms():
    from tools.robot import drawn_room

    scene = drawn_room.DrawnScene(seconds=100.)
    assert {"seconds", "lines", "room", "own", "bearing", "distance"} == set(scene.head)
    room, own = (np.frombuffer(x, "<i2") / 32768 for x in (scene.room, scene.own))
    assert len(room) == len(own) == 100 * 16000 and scene.head["room"] == len(scene.room)

    def loud(x, begin, end):
        return np.sqrt(np.mean(x[int(begin * 16000): int(end * 16000)] ** 2))

    assert loud(room, 50, 60) > 10 * loud(room, 70, 76) and loud(own, 8.5, 10) > .02 > loud(own, 50, 60) == 0.  # a song, a quiet room, her own voice
    ahead, left, tilted = (scene.picture(0., pose + (0.,) * 6) for pose in ((0., 0., 0.), (0., 0., 10.), (15., 0., 0.)))
    assert ahead.shape == (720, 1280, 3) and ahead.dtype == np.uint8
    from loopy.perception.fusion import MEASURED_FOCAL_720P
    moved = round(MEASURED_FOCAL_720P[0] * np.tan(np.radians(10)))
    middle = slice(300, 420)
    assert np.abs(left[middle, 640 + moved - 60: 640 + moved + 60].astype(int) - ahead[middle, 580:700]).mean() < 12  # what was ahead is to the right now
    assert np.abs(tilted.astype(int) - ahead).mean() > 5
    behind = scene.picture(0., (0., 0., 179.) + (0.,) * 6)
    assert np.abs(np.diff(behind.astype(int), axis=1)).mean() < 12  # no seam at her back
    scene.close()


def test_faces_are_matched_here_once_somebody_is_enrolled_on_this_computer(monkeypatch, tmp_path):
    from loopy.perception import faces
    from loopy.runtime import config
    monkeypatch.setattr(faces, "place", lambda: tmp_path)
    gallery = dict(identity_provider="celeris", identity_gallery="/external/gallery.json")  # as somebody may have it in their own defaults
    ours = config.play_defaults()
    assert (ours["identity_provider"], ours["identity_gallery"]) == ("local", None)
    monkeypatch.setattr(config, "play_defaults", lambda: ours | gallery)
    assert {k: day.choose()[k] for k in gallery} == gallery
    (tmp_path / "faces.json").write_text("{}")
    chosen, plans = day.choose(), day.choose("plans")
    assert (chosen["identity_provider"], chosen["identity_gallery"]) == ("local", None) and {k: plans[k] for k in gallery} == gallery


def test_it_tells_when_plans_would_no_longer_be_the_default(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert day.default_body() == {"plans"}
    saved = tmp_path / ".config/loopy/config.json"
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps(dict(settings=dict(body_motion="stream"))))
    assert day.default_body() == {"plans", "stream"}


def test_a_copy_has_the_tree_as_it_stands_and_the_projects_one_lock(tmp_path):
    main, tree = tmp_path / "main", tmp_path / "tree"

    def git(folder, *words):
        subprocess.run(["git", "-C", folder, "-c", "user.name=x", "-c", "user.email=x@x", *words], check=True, capture_output=True)

    main.mkdir()
    git(main, "init", "-q")
    (main / "a.py").write_text("old")
    (main / "gone.py").write_text("")
    (main / ".gitignore").write_text(".venv\nsecret\n")
    git(main, "add", "-A")
    git(main, "commit", "-qm", "one")
    git(main, "worktree", "add", "-q", tree)
    (tree / "a.py").write_text("new")
    (tree / "gone.py").unlink()
    (tree / "b.py").write_text("not added yet")
    (tree / "secret").write_text("x")
    back = main / ".git/worktrees/tree/gitdir"
    os.utime(back, (1, 1))  # git repairs an old link from the folder where it is asked. It must not be led to a copy
    before = back.read_text()
    copies = [day.copy_tree(tree, tmp_path / "copies")]
    new = copies[0]
    assert (new / "a.py").read_text() == "new" and (new / "b.py").exists() and not (new / "secret").exists() and not (new / "gone.py").exists()
    assert owner_lock_path(new, "x") == main / ".reachy-app.lock"
    note = json.loads((new / "COPY.json").read_text())
    assert note["commit"] == day.git(new, "rev-parse", "HEAD") and any("a.py" in line for line in note["changed"])
    assert back.read_text() == before
    assert os.readlink(new / ".venv") == "../../main/.venv"  # relative, because the Mac sees the same files elsewhere
    for name, age in (("20200101-000000-a", 7), ("20200101-000001-b", 5)):
        (tmp_path / "copies" / name).mkdir()
        (tmp_path / "copies" / name / "COPY.json").write_text("{}")
        os.utime(tmp_path / "copies" / name / "COPY.json", (time.time() - 3600 * age,) * 2)
    time.sleep(1)
    newest = day.copy_tree(tree, tmp_path / "copies")
    assert {p.name for p in (tmp_path / "copies").iterdir()} == {new.name, newest.name, "20200101-000001-b"}  # what may still be running stays


@pytest.mark.parametrize("state, wrong, mends", [
    (ENGAGED, False, False), (None, True, False), (ENGAGED | dict(motion_fault="head_tracking_fault"), True, False),
    (ENGAGED | dict(motion_fault="sdk_connection_lost", health_fault="robot_health_unavailable"), True, True),
    (ENGAGED | dict(fault="gpt_peer_disconnected", provider_reconnecting=True), False, False), (ENGAGED | dict(fault="gpt_session_http_401"), True, False),
    (ENGAGED | dict(motion_fault="sdk_connection_lost", local_fault="microphone"), True, False),
    (ENGAGED | dict(motion_fault="sdk_connection_lost", motion_recovery=dict(state="waiting")), True, True),
    (ENGAGED | dict(motion_fault="sdk_connection_lost", motion_recovery=dict(state="exhausted")), True, False),
    (ENGAGED | dict(body_controller=dict(stream=dict(fault="ValueError at x.py:1"))), True, False)])
def test_a_lost_link_may_mend_and_nothing_else_may(state, wrong, mends):
    found = day.trouble(state)
    assert bool(found[0]) is wrong and found[1] is mends


class Manager:
    """The session manager as the launch uses it. ``ends`` are the outcomes of each End in turn."""

    def __init__(self, ends=("ok",), start=0., fails=None):
        self.ends, self.start, self.fails, self.calls, self.backend, self.progress = list(ends), start, fails, [], None, "idle"
        self.db = SimpleNamespace(close=lambda: None)

    def get_state(self, key):
        return {"backend": self.backend}.get(key)

    async def play(self):
        self.calls.append("play")
        await asyncio.sleep(self.start)
        self.calls.append("playing")
        if self.fails:
            raise RuntimeError(self.fails)
        return dict(state="engaged")

    async def end(self):
        self.calls.append("end")
        now = self.ends.pop(0) if len(self.ends) > 1 else self.ends[0]
        if now != "ok":
            raise RuntimeError(now)
        return dict(stopped=True, torque="disabled")


def fake_run(manager=None, states=(ENGAGED,)):
    states = list(states)

    async def status():
        return states.pop(0) if len(states) > 1 else states[0]

    return SimpleNamespace(manager=manager or Manager(), status=status)


async def test_a_run_ends_by_time_by_order_and_by_what_does_not_mend():
    quiet, lost, dead = dict(tell=lambda *_: None, each=.01), ENGAGED | dict(motion_fault="sdk_connection_lost"), ENGAGED | dict(motion_fault="motor_control_changed")
    stop = asyncio.Event()
    assert await day.watch(fake_run(), .05, stop, **quiet) == "time is up"
    assert await day.watch(fake_run(states=[ENGAGED, dead]), 5, stop, **quiet) == "motor_control_changed"
    assert await day.watch(fake_run(states=[lost, lost, ENGAGED]), .1, stop, **quiet) == "time is up"
    assert await day.watch(fake_run(states=[lost]), 5, stop, patience=.05, **quiet) == "sdk_connection_lost"
    assert await day.watch(fake_run(states=[ENGAGED, None]), 5, stop, **quiet) == "the app is gone"
    stop.set()
    assert await day.watch(fake_run(), 5, stop, **quiet) == "stopped"
    lines, hat = [], dict(state="unknown", why="Bluetooth is not allowed")
    await day.watch(fake_run(states=[ENGAGED | dict(hat=hat)]), .02, asyncio.Event(), tell=lines.append, each=.01)
    assert "hat unknown (Bluetooth is not allowed)" in lines[0]


async def test_a_loopy_in_bed_waits_for_her_name_and_not_into_the_night(monkeypatch):
    bed, dead = dict(ENGAGED, state="asleep", desired_awake=False), ENGAGED | dict(motion_fault="motor_control_changed")
    up, lines, watched = ENGAGED | dict(desired_awake=True), [], []

    async def watch(run, seconds, stop, **_):
        watched.append(seconds)
        return "time is up"

    def clock(hour, minute):
        monkeypatch.setattr(day.time, "localtime", lambda *_: time.struct_time((2026, 12, 28, hour, minute, 0, 0, 362, 0)))

    async def lies(states, real=True, stop=None, late=""):
        run = fake_run(states=states)
        run.real = real
        return await day.from_bed(run, 600, stop or asyncio.Event(), tell=lines.append, each=.001, late=late)

    monkeypatch.setattr(day, "watch", watch)
    clock(14, 0)
    assert await lies([bed, bed, up]) == "time is up" and watched == [600] and "motors off" in lines[0] and "woke her" in lines[1]
    clock(day.HOURS[1] - 1, 58)
    assert await lies([bed, up]) == "time is up" and watched[-1] == 120  # she is to be in bed again by then
    clock(day.HOURS[1], 0)
    assert await lies([bed]) == "nobody woke her, and it is late" and len(watched) == 2
    clock(day.HOURS[1], 0)
    assert await lies([bed, up], late="21:05") == "time is up" and watched.pop() == 300
    clock(1, 25)
    assert await lies([bed, up], late="01:30") == "time is up" and watched.pop() == 300
    clock(1, 30)
    assert await lies([bed], late="01:30") == "nobody woke her, and it is late"
    assert await lies([bed, up], real=False) == "time is up" and watched[-1] == 600  # a rehearsal has no hours
    assert await lies([bed, dead], real=False) == "motor_control_changed" and await lies([bed, None], real=False) == "the app is gone"
    stop = asyncio.Event()
    stop.set()
    assert await lies([bed], stop=stop) == "stopped" and len(watched) == 3


def test_late_makes_one_run_longer_and_only_to_the_limit():
    assert day.closes("01:30") == 25 * 60 + 30 and day.closes("03:00") == 27 * 60
    assert day.closes() == 21 * 60 and day.closes("22:30") == 22 * 60 + 30 and day.closes("23:00") == 23 * 60
    for wrong in ("21:00", "20:30", "23:01", "09:30", "24:00", "00:00", "03:01", "22.30", "9:45", "late", "22:75"):
        with pytest.raises(ValueError):
            day.closes(wrong)


def test_whoever_types_a_wrong_late_is_told_what_a_right_one_is(capsys):
    assert day.arguments().parse_args(["--late", "22:30"]).late == "22:30" and day.arguments().parse_args([]).late == ""
    for wrong in ("21:00", "23:30", "late"):
        with pytest.raises(SystemExit):
            day.arguments().parse_args(["--check", "--late", wrong])
        assert "--late is a time between 21:01 and 23:00, or after midnight until 03:00, typed as HH:MM" in capsys.readouterr().err


@pytest.mark.parametrize("now,late,may", [((20, 30), "", True), ((20, 40), "", False), ((21, 45), "", False), ((21, 45), "22:30", True), ((22, 10), "22:30", False), ((9, 59), "22:30", False), ((22, 50), "23:00", False),
    ((0, 10), "", False), ((0, 10), "22:30", False), ((0, 10), "01:30", True), ((1, 10), "01:30", False), ((23, 50), "01:30", True), ((21, 45), "01:30", True), ((9, 40), "01:30", False), ((4, 0), "03:00", False)])
def test_the_hour_is_the_window_or_what_late_says(now, late, may):
    begin = time.mktime((2026, 5, 4, *now, 0, 0, 0, -1))
    ok, words = day.allowed(time.localtime(begin), time.localtime(begin + 25 * 60), late)
    assert ok is may and ("tonight only" in words) is bool(late)
    assert not day.allowed(time.localtime(begin), time.localtime(begin + 86400), late)[0]  # never through a night


async def test_it_starts_asleep_without_asking_for_a_motor(monkeypatch):
    class Loads(Manager):
        async def load(self):
            self.calls.append("load")
            return dict(state="asleep", connection_mode="wireless", hardware={})

        async def play(self):
            self.calls.append("play")
            return dict(awake=True)

    async def act():
        return "time is up"

    for asleep, first in ((True, "load"), (False, "play")):
        run = fake_run(Loads(["ok"]))
        report = await day.session(run, asyncio.Event(), act, tell=lambda *_: None, asleep=asleep)
        assert run.manager.calls == [first, "end"] and report["why"] == "time is up"
    assert day.choose(asleep=True)["motors_on_wake"] and not day.choose()["motors_on_wake"]


@pytest.mark.parametrize("state, code, calls", [(dict(desired_awake=False), 0, ["play"]), (dict(desired_awake=True), 1, []), (None, 1, [])])
async def test_she_is_got_up_from_another_terminal(monkeypatch, tmp_path, state, code, calls):
    class Plays(Manager):
        async def play(self):
            self.calls.append("play")
            return dict(awake=True)

    run = fake_run(Plays(), [state])
    monkeypatch.setattr(day, "current", lambda: tmp_path)
    monkeypatch.setattr(day, "Run", lambda root: run)
    assert await day.get_up() == code and run.manager.calls == calls
    assert day.refused(args("--wake")) and not day.refused(args("--wake", "--robot", day.ROBOT, "--yes-the-robot-is-clear", NOW))  # for it moves her


async def test_the_end_is_asked_again_while_the_link_mends_and_never_forced():
    lost = ENGAGED | dict(motion_fault="sdk_connection_lost")
    manager = Manager(["Cannot tuck with motion unavailable", "Cannot tuck with motion unavailable", "ok"])
    assert (await day.finish(fake_run(manager, [lost]), tell=lambda *_: None, pause=0))["torque"] == "disabled"
    assert manager.calls == ["end"] * 3
    manager = Manager(["Backend is alive but unreachable", "ok"])  # the app has died, and what recorded it goes a moment later
    assert (await day.finish(fake_run(manager, [None]), tell=lambda *_: None, pause=0))["stopped"]
    told, manager = [], Manager(["Measured head is not tucked; torque remains enabled"])
    ended = await day.finish(fake_run(manager, [ENGAGED | dict(motion_fault="head_tracking_fault")]), tell=told.append, pause=0)
    assert not ended["stopped"] and ended["torque"] == "unconfirmed" and manager.calls == ["end"]  # nothing else was tried
    assert "--recover" in told[-1] and "HOLD" in told[-1]


@pytest.mark.parametrize("answers, hold, free, apps, torque", [
    ("away away yes", ["body"], "free", 1, "disabled"), ("slow yes", ["body"], "free", 2, "disabled"), ("dead yes", ["body"], "free", 3, "unknown"), ("yes", [], "free", 0, "disabled"), ("yes", ["body"], "remote_session", 0, "unknown"),
    ("other", ["body"], "free", 0, "unknown"), ("away", ["body"], "free", 0, "unknown")])
async def test_when_the_app_is_gone_another_one_puts_loopy_away(monkeypatch, tmp_path, answers, hold, free, apps, torque):
    """Play stops itself after 15 s without the robot, and Loopy stands there with its motors on."""
    answers, made, told = answers.split(), [], []
    dud = {"slow": 1, "dead": 9}.get(answers[0], 0)  # apps that do not start
    answers = answers[-1:] if dud else answers

    def robot_state(host):
        now = answers.pop(0) if len(answers) > 1 else answers[0]
        if now == "yes":
            return dict(held_by=free)
        raise dict(away=ConnectionError("no route"), other=RuntimeError("Another managed app owns the robot"))[now]

    async def holding(host):
        return hold

    async def gone():
        return dict(stopped=True, torque="unknown")

    def another(root, settings):
        assert settings["body_controller"] == "classic" and settings["host"] == "127.0.0.1" and root.parent == tmp_path
        made.append(fake_run())
        made[-1].manager.start_backend = made[-1].manager.play
        if len(made) <= dud:
            made[-1].manager.end = gone
        made[-1].close = told.append
        return made[-1]

    monkeypatch.setattr(day, "robot_state", robot_state)
    monkeypatch.setattr(day, "holding", holding)
    monkeypatch.setattr(day, "Run", another)
    run = fake_run()
    run.manager.end, run.facts, run.root = gone, dict(host="127.0.0.1"), tmp_path
    assert (await day.finish(run, tell=told.append))["torque"] == "unknown" and not made and not told  # it never had an app
    run.manager.backend = dict(process="of an app")
    began = time.monotonic()
    patient = day.by_another
    monkeypatch.setattr(day, "by_another", lambda *a, **k: patient(*a, **k, patience=.1, pause=.01))
    assert (await day.finish(run, tell=told.append))["torque"] == torque and time.monotonic() - began < 5
    assert len(made) == apps and all(r.manager.calls == ["play", "playing"] + ["end"] * (i >= dud) for i, r in enumerate(made))


async def test_an_end_that_waits_for_her_hat_is_asked_again_and_no_other_app_lays_her_down_in_it(monkeypatch, tmp_path):
    from loopy.runtime import hats
    from loopy.runtime.hardware import HAT_ON
    told, manager = [], Manager([HAT_ON, HAT_ON, "ok"])
    assert (await day.finish(fake_run(manager, [ENGAGED | dict(state="asleep")]), tell=told.append, pause=0))["torque"] == "disabled"
    assert manager.calls == ["end"] * 3 and len(told) == 1 and "run launch.sh --end --bare" in told[0] and "goes on by itself" in told[0]
    monkeypatch.setattr(hats, "folder", lambda: tmp_path / "hats")
    hats.write("last.json", dict(on=True))
    monkeypatch.setattr(day, "Run", lambda *_: pytest.fail("another app"))
    run = fake_run()
    run.facts, run.root = dict(host="127.0.0.1", hats="mac"), tmp_path
    assert (await day.by_another(run, dict(stopped=True, torque="unknown"), tell=told.append))["torque"] == "unknown" and "Take the hat off first" in told[-1]
    run.facts["hats"], asked = "off", []  # nobody listened in this run, and what an earlier one heard counts for nothing
    monkeypatch.setattr(day, "robot_state", lambda host: asked.append(host) or {})

    async def holding(host):
        return []
    monkeypatch.setattr(day, "holding", holding)
    assert (await day.by_another(run, dict(stopped=True, torque="unknown"), tell=told.append))["torque"] == "disabled" and asked


async def test_somebody_who_has_looked_is_believed_when_the_app_is_gone_too(monkeypatch, tmp_path):
    from loopy.runtime import hats
    monkeypatch.setattr(hats, "folder", lambda: tmp_path / "hats")
    hats.write("last.json", dict(on=True))
    manager, open_ = Manager(), [tmp_path, None]

    async def gone(payload):
        raise RuntimeError("Start Loopy before using Hardware controls")
    manager.hardware = gone
    monkeypatch.setattr(day, "Run", lambda root: SimpleNamespace(manager=manager))
    monkeypatch.setattr(day, "current", lambda: open_.pop(0) if open_ else None)
    monkeypatch.setattr(day, "one_at_a_time", lambda: contextlib.nullcontext(True))
    (tmp_path / "run.json").write_text(json.dumps(dict(runner=dict(pid=-1, started="never"))))
    monkeypatch.setattr("loopy.runtime.session.matches_process", lambda process: False)
    (tmp_path / "report.json").write_text(json.dumps(dict(why="done", end=dict(stopped=True), motors_off=True)))
    assert await day.look_or_end(day.arguments().parse_args(["--end", "--bare"])) == 0
    assert hats.read("last.json") == dict(on=False)


async def test_a_long_outage_is_waited_out_and_a_link_that_has_given_up_is_not(monkeypatch):
    lost = ENGAGED | dict(motion_fault="sdk_connection_lost")
    manager = Manager(["Cannot tuck with motion unavailable"] * 30 + ["ok"])  # more than a head that does not get tucked is given
    assert (await day.finish(fake_run(manager, [lost]), tell=lambda *_: None, pause=0))["torque"] == "disabled"
    for state, asked in (lost, None), (lost | dict(motion_recovery=dict(state="exhausted")), 2):  # it takes too long, or was lost too often
        manager = Manager(["Cannot tuck with motion unavailable"])  # then that app has to go
        monkeypatch.setattr(day, "kill_group", lambda backend, manager=manager: manager.ends.__setitem__(0, "ok"))
        assert (await day.finish(fake_run(manager, [state]), tell=lambda *_: None, pause=.01, patience=.1))["stopped"]
        assert len(manager.calls) == asked if asked else len(manager.calls) > 4
    gone = []
    monkeypatch.setattr(day, "kill_group", gone.append)
    for state in (lost | dict(motion_recovery=dict(state="blocked")), lost | dict(local_fault="microphone"), ENGAGED | dict(motion_fault="head_tracking_fault")):
        manager = Manager(["Cannot tuck with motion unavailable"])  # motors that somebody switched off, and whatever else a person has to look at
        assert not (await day.finish(fake_run(manager, [state]), tell=lambda *_: None, pause=0))["stopped"] and manager.calls == ["end"] and not gone


@pytest.mark.parametrize("how", ["act fails", "stopped while it starts", "start fails", "all well"])
async def test_whatever_happens_the_production_end_follows_once(how):
    stop, manager = asyncio.Event(), Manager(start=.05, fails="Wake timed out" if how == "start fails" else None)
    acted = []

    async def act():
        acted.append(1)
        if how == "act fails":
            raise ValueError("x")
        return "time is up"

    if how == "stopped while it starts":
        asyncio.get_running_loop().call_later(.01, stop.set)
    got = await day.session(fake_run(manager), stop, act, tell=lambda *_: None)
    assert manager.calls == (["play", "end"] if how == "stopped while it starts" else ["play", "playing", "end"])  # it is not got up first
    assert got["end"]["torque"] == "disabled"
    assert got["why"] == {"act fails": "ValueError: x", "stopped while it starts": "stopped while it started", "start fails": "RuntimeError: Wake timed out",
                          "all well": "time is up"}[how]
    assert bool(acted) is (how in ("act fails", "all well"))


@pytest.mark.parametrize("step, killed", [("starting backend", True), ("preparing motors", False), ("waking", False)])
async def test_only_an_app_that_was_never_asked_for_a_motor_is_simply_killed(monkeypatch, step, killed):
    manager, stop, gone = Manager(start=5.), asyncio.Event(), []
    manager.progress = step
    monkeypatch.setattr(day, "kill_group", gone.append)
    asyncio.get_running_loop().call_later(.01, stop.set)
    with pytest.raises(day.Stopped):
        await day.begin(manager, manager.play, stop)
    assert bool(gone) is killed and manager.calls == ["play"]


def begun_as(process):
    """Who it is. On Linux a process has no command line in the moment before it begins, and would be somebody else a moment later."""
    from loopy.runtime.session import process_identity
    while sys.platform == "linux" and not (process_identity(process.pid) or {}).get("cmdline"):
        time.sleep(.005)
    return process_identity(process.pid)


async def test_an_app_that_hangs_is_gone_before_anything_else_may_touch_the_robot():
    # As the recorder does it: a shell that goes when it is told, and under it an app that does not.
    child = subprocess.Popen(["bash", "-c", "(trap '' TERM; while :; do sleep .1; done) & wait"], start_new_session=True)
    manager = Manager(["Backend is alive but unreachable"])
    manager.backend = dict(process=begun_as(child))
    end = manager.end

    async def after():
        if child.poll() is not None:
            manager.ends = ["ok"]
        return await end()

    manager.end, told = after, []
    day.kill_group(None)  # nothing was ever started
    kill = day.kill_group
    try:
        day.kill_group = lambda backend: kill(backend, patience=.6)
        assert (await day.finish(fake_run(manager, [None]), tell=told.append, tries=2, pause=0))["stopped"]
    finally:
        day.kill_group = kill
        child.kill()
    assert child.wait() < 0 and "killed" in told[-1]
    with pytest.raises(ProcessLookupError):
        for _ in range(30):  # killed at once, but a busy machine takes a moment to clear it away
            os.killpg(child.pid, 0)  # nobody of it is left
            time.sleep(.1)


async def test_putting_it_away_later_goes_through_the_same_end():
    manager = Manager()

    async def hardware(payload):
        manager.calls.append(payload["action"])

    async def start_backend():
        manager.calls.append("asleep")

    manager.hardware, manager.start_backend = hardware, start_backend
    assert (await day.recover(fake_run(manager), tell=lambda *_: None))["torque"] == "disabled"
    assert (await day.tuck_only(fake_run(manager), tell=lambda *_: None))["torque"] == "disabled"
    assert manager.calls == ["recover_motors", "end", "asleep", "end"]  # never "play": nobody is woken for it
    manager.calls.clear()
    assert (await day.recover(fake_run(manager), tucked=True, tell=lambda *_: None))["stopped"]
    assert manager.calls == ["end"]  # what lies already needs no motor

    async def latched(payload):
        raise RuntimeError("Motor fault remains latched")

    manager.hardware, manager.ends, told = latched, ["Cannot tuck with motion unavailable"], []
    ended = await day.recover(fake_run(manager, [ENGAGED | dict(motion_fault="hardware_recovery_failed")]), tell=told.append)
    assert not ended["stopped"] and "latched" in told[0]


@pytest.mark.parametrize("how", ["over", "the app died", "its End fails", "stopped", "stopped while it starts"])
async def test_the_mac_as_a_visitor_ends_like_any_other_run(monkeypatch, tmp_path, how):
    """The visitor asks for the End once. When that does not go through, or a stop comes while Loopy is being woken, this tool goes on."""
    from loopy.operator import partner
    stop, visit, outside = asyncio.Event(), Manager(start=.05, ends=["Cannot tuck", "ok"] if how == "its End fails" else ["ok"]), Manager()
    monkeypatch.setattr(partner, "SessionManager", lambda paths: visit)

    async def check(options, paths):  # as run_check does it
        assert options.mode == "scripted" and options.seconds == 120
        start = asyncio.create_task(partner.SessionManager(paths).play())
        try:
            await asyncio.shield(start)
            await asyncio.sleep(60 if how == "stopped" else 0)
        finally:
            await start
            end = await visit.end()
        return dict(end=end, folder="/x", turns=[])

    async def gone():  # as the session manager says it when it finds no app any more
        visit.calls.append("end")
        return DONE if visit.calls.count("end") > 1 else dict(stopped=True, torque="unknown")

    if how == "the app died":
        visit.end = gone
    monkeypatch.setattr(partner, "check", check)
    monkeypatch.setattr(day, "Run", lambda root: fake_run(visit))
    if how.startswith("stopped"):
        asyncio.get_running_loop().call_later(.01 if how == "stopped while it starts" else .1, stop.set)
    run = fake_run(outside)
    run.root, run.paths = tmp_path, None
    got = await day.partner(run, args("--partner", "scripted", "--minutes", "2"), stop, tell=lambda *_: None)
    assert got["end"]["torque"] == "disabled" and not outside.calls
    assert ("playing" in visit.calls) is (how != "stopped while it starts")
    assert visit.calls.count("end") == {"over": 1, "the app died": 2, "its End fails": 2, "stopped": 2, "stopped while it starts": 1}[how]
    assert partner.SessionManager(None) is visit and "play" in visit.calls


def a_run(tmp_path, monkeypatch, ended, hold=(), numbers=None):
    """A run with a folder, for what comes after its End."""
    run = fake_run()
    run.root, run.facts, run.folder, run.closed = tmp_path / "run", dict(host="here"), None, []
    run.close = run.closed.append
    run.root.mkdir()
    (run.root / "run.json").write_text("{}")
    day.DAY.mkdir(exist_ok=True)
    day.claim(run.root)

    async def holding(host):
        if isinstance(hold, Exception):
            raise hold
        return list(hold)

    async def no_sleep(_):
        pass

    monkeypatch.setattr(day, "holding", holding)
    monkeypatch.setattr(day, "robot_state", lambda host: dict(motors="disabled"))
    monkeypatch.setattr(day, "processes", dict)
    monkeypatch.setattr(day.asyncio, "sleep", no_sleep)
    if numbers:
        monkeypatch.setattr(day, "summary", numbers)
    return run, dict(end=ended, why="time is up")


DONE = dict(stopped=True, torque="disabled")


@pytest.mark.parametrize("ended, hold, good, loud", [
    (DONE, [], True, None), (DONE, TimeoutError("away"), True, None),  # the End has read the registers itself
    (dict(stopped=True, torque="unknown"), [], True, None), (dict(stopped=True, torque="unknown"), TimeoutError("away"), False, "NOT KNOWN"),
    (DONE, ["head_3"], False, "head_3"),  # the daemon says disabled, and one motor holds
    (dict(stopped=False, torque="unconfirmed"), ["head_1"], False, "hold now: head_1"),
    (dict(stopped=False, torque="unconfirmed"), [], False, "may hang")])
async def test_the_motors_themselves_have_the_last_word(tmp_path, monkeypatch, ended, hold, good, loud):
    run, report = a_run(tmp_path, monkeypatch, ended, hold)
    told = []
    assert bool(await day.wind_up(run, report, tell=told.append)) is good
    assert (loud is None) is (len(told) == 1) and (loud is None or loud in told[0])
    assert (day.current() is None) is ended["stopped"]  # a Loopy that may stand stays known to --recover
    assert json.loads((run.root / "report.json").read_text())["motors_off"] is (good or ended["stopped"] is False and hold == [])


async def test_no_trouble_with_the_tidying_hides_that_a_motor_holds(tmp_path, monkeypatch):
    def broken(*_):
        raise OSError("disk full")

    run, report = a_run(tmp_path, monkeypatch, DONE, ["body"], broken)
    run.close, told = broken, []
    assert not await day.wind_up(run, report, tell=told.append, settled=broken)
    assert "NOT KNOWN TO BE OFF (body)" in told[0] and len(json.loads((run.root / "report.json").read_text())["untidy"]) == 3


async def test_putting_away_believes_the_registers_and_not_the_daemon(tmp_path, monkeypatch, capsys):
    hold, started = ["head_2"], []

    async def holding(host=None):
        return hold

    async def tuck(run, tell):
        started.append(1)
        return DONE

    async def wind_up(run, report, tell):
        return True

    monkeypatch.setattr(day, "holding", holding)
    monkeypatch.setattr(day, "robot_state", lambda host=None: dict(motors="disabled", tucked=False))
    monkeypatch.setattr(day, "Run", lambda root, settings=None: SimpleNamespace(root=root))
    monkeypatch.setattr(day, "tuck_only", tuck)
    monkeypatch.setattr(day, "wind_up", wind_up)
    monkeypatch.setattr(day, "lend_keys", lambda: None)
    day.DAY.mkdir()
    away = args("--put-away", "--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW)
    try:
        assert await day.put_away(away) == 0 and started  # the daemon said "disabled"
        hold.clear()
        assert await day.put_away(away) == 0 and len(started) == 1 and "off already" in capsys.readouterr().out
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            asyncio.get_running_loop().remove_signal_handler(sig)


@pytest.mark.parametrize("state, tucked, calls", [(ENGAGED, False, ["recover_motors", "end"]), (ENGAGED, True, ["end"]), (None, False, ["end"])])
async def test_recover_goes_on_with_the_run_that_did_not_end(tmp_path, monkeypatch, state, tucked, calls):
    run, _ = a_run(tmp_path, monkeypatch, DONE)
    status, run.manager = fake_run(states=[state]).status, Manager()

    async def hardware(payload):
        run.manager.calls.append(payload["action"])

    run.status, run.manager.hardware = status, hardware
    monkeypatch.setattr(day, "robot_state", lambda host=None: dict(motors="enabled", tucked=tucked))
    monkeypatch.setattr(day, "holding", lambda host=None, holds=day.holding: holds(host))
    monkeypatch.setattr(day, "Run", lambda root: run)
    try:
        assert await day.put_away(args("--recover", "--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW)) == 0
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            asyncio.get_running_loop().remove_signal_handler(sig)
    assert run.manager.calls == calls and day.current() is None and run.closed == [DONE]


@pytest.mark.parametrize("words", [["--check"], ["--dry-run"], ["--dry-run", "--plans"], ["--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW]])
@pytest.mark.parametrize("character", ["classic", "new"])
async def test_the_launch_takes_the_character_it_is_given(monkeypatch, words, character):
    given = []

    async def check(settings, **_):
        given.append(settings)
        return dict(ready=False)

    monkeypatch.setattr(day, "check", check)
    monkeypatch.setattr(day, "lend_keys", lambda **_: [])
    day.DAY.mkdir(exist_ok=True)
    try:
        assert await day.launch(args(*words, *([] if character == "classic" else ["--character", character, "--place", "Lisbon"]))) == 1
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            asyncio.get_running_loop().remove_signal_handler(sig)
    assert [(s["character"], s["body_motion"], s["place"]) for s in given] == [(character, "plans" if "--plans" in words else "stream", "auto" if character == "classic" else "Lisbon")]


def test_only_one_of_it_works_at_a_time():
    with day.one_at_a_time() as first, day.one_at_a_time() as second:
        assert first and not second
    with day.one_at_a_time() as again:
        assert again


@pytest.mark.parametrize("words", [["--dry-run"], ["--check"], ["--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW],
                                   ["--put-away", "--robot", TEST_HOST, "--yes-the-robot-is-clear", NOW]])
async def test_a_second_copy_does_nothing(monkeypatch, tmp_path, capsys, words):
    """Not even a check, whose twelve gigabytes of workers would take the breath of a Loopy that plays."""
    begun = []

    async def note(args):
        begun.append(args)
        return 0

    monkeypatch.setattr(day, "launch", note)
    monkeypatch.setattr(day, "put_away", note)
    with day.one_at_a_time():
        assert await day.main(args(*words)) == 2 and not begun and "Another launch.sh" in capsys.readouterr().out
    (tmp_path / "run").mkdir()
    (tmp_path / "run/run.json").write_text("{}")
    day.claim(tmp_path / "run")  # one that has not ended, and nobody is at work any more
    fine = words[0] in ("--check", "--put-away")
    assert await day.main(args(*words)) == (0 if fine else 2) and bool(begun) is fine


@pytest.mark.parametrize("ended", [False, True])
async def test_a_launcher_that_is_killed_leaves_somebody_who_puts_loopy_away(monkeypatch, tmp_path, ended):
    launcher, run, told = subprocess.Popen(["sleep", "60"]), fake_run(), []
    run.root = tmp_path / "run"
    run.root.mkdir()
    (run.root / "run.json").write_text(json.dumps(dict(runner=begun_as(launcher))))
    day.DAY.mkdir()
    day.claim(run.root)

    async def wind_up(run, report, tell):
        told.append(report)

    monkeypatch.setattr(day, "Run", lambda root: run)
    monkeypatch.setattr(day, "wind_up", wind_up)
    guard = asyncio.create_task(day.guard_part(run.root))
    try:
        await asyncio.sleep(.3)
        assert not run.manager.calls and not guard.done()
        if ended:  # in order, by the launcher
            (day.DAY / "current").unlink()
    finally:
        launcher.kill()
        launcher.wait()
    await asyncio.wait_for(guard, 10)
    assert run.manager.calls == ([] if ended else ["end"]) and [r["end"]["torque"] for r in told] == ([] if ended else ["disabled"])


def test_a_run_can_be_taken_up_again_from_its_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("a" * 32, "b" * 32, "some"):  # what two conversations looked at, in the folder that every Play uses
        (tmp_path / "loopy-data/continuity" / name / "media").mkdir(parents=True)
    run = day.Run(tmp_path / "s", day.choose(fake=True))
    run.manager.set_state("recording", "/somewhere")
    run.close(dict(stopped=False))
    same = day.Run(tmp_path / "s")
    assert str(same.folder) == "/somewhere" and same.manager.config["settings"]["body_motion"] == "stream" and not same.real
    assert Path(os.environ["LOOPY_PLAY_DATABASE"]).is_relative_to(tmp_path) and same.paths.config.is_relative_to(tmp_path)
    (Path(same.facts["runtime"]) / "backend.log").write_text("what it said")
    (tmp_path / "s/db").mkdir()
    (tmp_path / "s/db/state.sqlite").write_bytes(b"...something " + b"a" * 32 + b"...")
    same.close(dict(stopped=True))
    assert (tmp_path / "s/pictures" / ("a" * 32) / "media").is_dir()  # its own go with it, somebody else's stay
    assert {p.name for p in (tmp_path / "loopy-data/continuity").iterdir()} == {"b" * 32, "some"}
    assert (tmp_path / "s/backend.log").read_text() == "what it said" and not Path(same.facts["runtime"]).exists()
    # and one that the Mac opened inside of it as a visitor
    inner = tmp_path / "s/recordings/check-1/config/config.json"
    inner.parent.mkdir(parents=True, mode=0o700)
    inner.write_text(json.dumps(run.manager.config | dict(control_socket=str(tmp_path / "other/control.sock"))))
    (tmp_path / "other").mkdir()
    visit = day.Run(tmp_path / "s")
    assert visit.paths.config == inner and visit.paths.runtime == tmp_path / "other"
    visit.manager.db.close()
    # and the app that puts Loopy away in place of a dead one, for as long as it is not closed
    away = tmp_path / "s/20261225T000000Z-3-away/config/config.json"
    away.parent.mkdir(parents=True, mode=0o700)
    away.write_text(json.dumps(run.manager.config | dict(control_socket=str(tmp_path / "third/control.sock"))))
    for there, config in (True, away), (False, inner):
        (tmp_path / "third").mkdir() if there else (tmp_path / "third").rmdir()
        found = day.Run(tmp_path / "s")
        assert found.paths.config == config
        found.manager.db.close()


def test_the_numbers_of_a_session(tmp_path):
    times = np.cumsum(np.r_[0., np.full(500, .02), .15, np.full(499, .02)])
    (tmp_path / "targets.jsonl").write_text("".join(json.dumps(dict(t=float(t))) + "\n" for t in times) + '{"t": 1')
    stream = dict(refresh_ms=dict(p50=2., worst=9.), failures=0, fault=None, words=dict(ms=None), mind=dict(reader=dict(device="mps")))
    begun = stream | dict(refresh_ms=dict(p50=4., worst=64.))
    rows = [dict(t=0, error="FileNotFoundError"), dict(t=1, value=dict(state="asleep", motion_fault="before it woke")),
            dict(t=1, value=ENGAGED | dict(body_controller=dict(stream=begun))),
            dict(t=2, value=ENGAGED | dict(head_tracking_error=dict(error_deg=3.), body_controller=dict(stream=stream), body_orders=dict(late=2))),
            dict(t=3, value=dict(state="asleep", motion_fault="sdk_connection_lost"))]
    (tmp_path / "app_status.jsonl").write_text("\n".join(map(json.dumps, rows)))
    got = day.summary(tmp_path, dict(before=(0., 5.)))
    assert got["writer"]["all"] == dict(ticks=1001, p50_ms=20., p99_ms=20., worst_ms=150., over_30_ms=1, over_100_ms=1)
    assert got["writer"]["before"]["worst_ms"] == 20. and got["writer"]["awake"]["ticks"] == 50
    assert got["late_orders"] == dict(late=2)
    assert got["faults"] == ["sdk_connection_lost"]  # in a nap, and not what was before the first wake
    assert got["head_error_deg"] == dict(p95=3., worst=3., readings=1)  # where nothing was read there was no error of zero
    assert got["planner"]["refresh_ms"] == dict(p50=3., worst=64.) and got["line_reader"]["device"] == "mps"
    assert day.summary(None)["writer"]["all"] == dict(ticks=0)


def test_the_report_says_which_way_each_sense_heard_and_how_late(tmp_path):
    sound = dict(way="quick", why=None, falls=1, late_ms=dict(p50=150, p95=190), conversation_late_ms=dict(p50=402, p95=410), hearers=["ears", "words"],
                 known_after_ms=dict(ears=dict(p50=180, p95=230), words=dict(p50=230, p95=300), names=None))
    ways = ["ordinary", "quick", "quick", "quick"]
    rows = [dict(t=k, value=ENGAGED | dict(audio=dict(body_sound=sound | dict(way=way)))) for k, way in enumerate(ways)]
    (tmp_path / "app_status.jsonl").write_text("\n".join(map(json.dumps, rows)))
    found = day.summary(tmp_path)["heard"]
    assert found["way"] == "quick" and found["quick_percent"] == 75 and found["falls"] == 1
    assert found["senses"]["words"] == dict(way="quick", known_after_ms=dict(p50=230, p95=300))
    text = day.heard_as_text(found)
    assert "quick way at the end and by the quick one for 75% of the time, with 1 falls" in text and "150 ms late and the conversation's 402 ms, if" in text
    assert "ears 180 ms, words 230 ms, names nothing yet" in text
    (tmp_path / "app_status.jsonl").write_text(json.dumps(dict(t=1, value=ENGAGED)))
    assert "with the conversation" in day.heard_as_text(day.summary(tmp_path)["heard"])
    assert day.heard_as_text(day.summary(None)["heard"]) == ""


def test_whatever_a_run_started_is_known_until_it_is_gone():
    census = day.Census()
    child = subprocess.Popen(["sh", "-c", "sleep 60 & wait"])
    time.sleep(.3)
    census.look()
    assert sum("sleep 60" in command for command in census.seen.values()) == 2  # the shell and what it started
    child.kill()
    child.wait()
    left = census.left(wait=.6)
    assert list(left.values()) == ["sleep 60"]  # its parent is dead, and it is still ours
    os.kill(*left, 9)
    time.sleep(.2)
    assert not census.left(wait=1.)


def test_a_connection_to_the_robot_is_seen():
    text = "tcp4  0  0  192.0.2.10.61234  192.0.2.42.8000  ESTABLISHED\ntcp4  0  0  192.0.2.10.61235  192.0.2.11.8000  ESTABLISHED\ntcp4 0 0 *.80 *.* LISTEN"
    assert day.connections(text, TEST_HOST) == ["192.0.2.10.61234"]


def health(status=None, state=None, app=None):
    answers = {"/api/daemon/status": dict(hardware_id=day.HARDWARE, state="running", backend_status=dict(ready=True)) | (status or {}),
               "/api/apps/current-app-status": app, "/api/daemon/robot-app-lock-status": dict(state="free"),
               "/api/state/full": dict(control_mode="disabled", head_pose=dict(z=-.044, pitch=.45, roll=0., yaw=0.), body_yaw=0.,
                                       antennas_position=[-3.05, 3.05]) | (state or {})}

    class Health:
        def __init__(self, host):
            pass

        def __enter__(self):
            return SimpleNamespace(get=answers.__getitem__)

        def __exit__(self, *_):
            pass

    return Health


def test_the_robot_is_known_by_its_number_and_by_who_has_it():
    seen = day.robot_state(health=health())
    assert seen["motors"] == "disabled" and seen["tucked"] and seen["fold"] is None and seen["held_by"] == "free"
    assert "wrong side" in day.robot_state(health=health(state=dict(antennas_position=[3.05, -3.05])))["fold"]
    for wrong in (dict(status=dict(hardware_id="somebody else")), dict(app=dict(name="dance"))):
        with pytest.raises(RuntimeError):
            day.robot_state(health=health(**wrong))


@pytest.mark.parametrize("interface,status,told", [("en0", "active", "UNEVEN"), ("en0", "inactive", "even, over en0"), ("en7", "active", "even, over en7")])
def test_the_check_tells_when_the_macs_radio_will_make_loopy_tremble(interface, status, told):
    route = f"   route to: 192.0.2.42\ndestination: 192.0.2.42\n  interface: {interface}\n      flags: <UP,HOST,DONE>\n"
    assert day.link_note(route, f"awdl0: flags=8863<UP,BROADCAST> mtu 1500\n\tstatus: {status}\n").startswith(told)


@pytest.mark.parametrize("free, robot, hold, held_by, ready", [
    (30, None, (), "free", True), (30, TEST_HOST, (), "free", True), (30, TEST_HOST, ["head_4"], "free", False),
    (30, TEST_HOST, (), "remote_session", False), (30, TEST_HOST, (), None, False), (12, None, (), "free", False), (None, None, (), "free", False)])
async def test_a_check_that_could_not_look_is_not_ready(monkeypatch, free, robot, hold, held_by, ready):
    def local_rows(settings, **_):
        yield dict(name="bank", ok=True, detail="")
        if free is None:
            raise FileNotFoundError("starter_bank.npz")
        yield dict(name="memory", ok=free > 24, detail="")

    async def holding(host):
        return list(hold)

    async def answers(settings):
        return [dict(name="eyes", ok=True, detail="", seconds=1.)]

    monkeypatch.setattr(day, "local_rows", local_rows)
    monkeypatch.setattr(day, "holding", holding)
    monkeypatch.setattr(day, "answers", answers)
    monkeypatch.setattr(day, "robot_state", lambda host: dict(motors="disabled", fold=None, held_by=held_by))
    told = []
    found = await day.check({}, host=robot, tell=told.append)
    assert found["ready"] is ready and told[-1].startswith("READY" if ready else "NOT READY")
    assert ("eyes" in [r["name"] for r in found["rows"]]) is (free == 30)


@pytest.mark.parametrize("motion, last, many", [("plans", "Gemma", 6), ("stream", "a quick one", 5)])
async def test_a_stop_during_the_check_waits_until_every_worker_is_gone(monkeypatch, motion, last, many):
    """Gemma takes two seconds to be ended and 12 GB while it loads. The others are gone at once."""
    from loopy.judgment import lines
    from loopy.motion import body_policy
    from loopy.perception import watching
    from loopy.sound import room, words
    gone = []

    class Quick:
        fault, engine = "still starting", None

        def __init__(self, *_, **__):
            self.namer = self

        async def start(self):
            pass

        async def close(self):
            gone.append("a quick one")

    class Eyes(Quick):
        def start(self):
            pass

        def close(self):
            gone.append("a quick one")

    class Gemma(Quick):
        async def start(self):
            await asyncio.sleep(60)

        async def close(self):
            await asyncio.sleep(.3)
            gone.append("Gemma")

    scene = SimpleNamespace(head=dict(lines=[dict(t=1., end=2., who="x", text="one two three four")]), room=bytes(640 * 200), picture=lambda *_: None,
                            close=lambda: gone.append("the scene"))
    monkeypatch.setattr(day, "Scene", lambda seeds: scene)
    for module, name, fake in ((watching, "Watching", Eyes), (room, "RoomEars", Quick), (room, "NamerWorker", Quick), (words, "QuickWords", Quick),
                               (lines, "LineReader", Quick), (body_policy, "PolicyWorker", Gemma)):
        monkeypatch.setattr(module, name, fake)
    stop = asyncio.Event()
    asyncio.get_running_loop().call_later(.2, stop.set)
    with pytest.raises(day.Stopped):
        await day.unless(stop, day.answers(dict(quick_words="", line_reader="", line_reader_python="", body_checkpoint="", body_motion=motion)))
    assert gone[-2:] == [last, "the scene"] and len(gone) == many  # nobody loads Gemma for a stream that never asks it


@pytest.mark.parametrize("where", ["on the path", "by Nix", "by Nix for one user", "by Homebrew", "by a manager of versions", "where the shell has it", "nowhere"])
def test_launch_sh_finds_node_wherever_it_was_installed(where, tmp_path):
    """Her notebook runs in it, and a command that somebody starts from elsewhere has a shorter path than a Terminal."""
    whole, per_user = "/opt/homebrew/bin /usr/local/bin /opt/local/bin", "/etc/profiles/per-user/"
    text = (day.ROOT / "tools/robot/launch.sh").read_text()
    assert text.count(whole) == text.count(per_user) == 1

    def add(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n" + text)
        path.chmod(0o700)
        return path

    path = tmp_path / "bin"
    add(path / "uname", "echo Darwin\n")
    for name in ("bash", "sh", "dirname", "tail"):
        (path / name).symlink_to(shutil.which(name))
    add(tmp_path / ".local/share/loopy/simulator-venv/bin/python", 'command -v node || echo none\necho "$PATH"\n')
    places = {"on the path": path, "by Nix": tmp_path / ".nix-profile/bin", "by Nix for one user": tmp_path / "per-user/ada/bin", "by Homebrew": tmp_path / "brew", "by a manager of versions": tmp_path / ".volta/bin", "where the shell has it": tmp_path / "some where/else/bin"}
    node = add(places[where] / "node", "") if where in places else None
    shell = add(tmp_path / "shell", f"""echo "Welcome back"\n{f'echo "{node}"' if where == "where the shell has it" else "exit 1"}\n""")
    launch = add(tmp_path / "checkout/tools/robot/launch.sh", "")
    launch.write_text(text.replace(whole, str(tmp_path / "brew")).replace(per_user, f"{tmp_path}/per-user/"))  # this computer may have one in those places
    done = subprocess.run(["bash", launch, "--check"], env=dict(HOME=str(tmp_path), USER="ada", PATH=str(path), SHELL=str(shell)), capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr  # it goes on without, and the check says so
    found, had = done.stdout.splitlines()
    assert found == str(node or "none") and had == (str(path) if where in ("on the path", "nowhere") else f"{path}:{node.parent}")  # what was there already still comes first


def test_without_node_nothing_starts_and_without_the_models_for_faces_it_only_says_so(monkeypatch):
    from loopy.perception import faces

    def look():
        rows = {}
        for row in day.local_rows(day.choose()):
            rows[row["name"]] = row
            if "node for her notebook" in rows and "the faces she knows" in rows:
                return rows
    monkeypatch.setattr(day.shutil, "which", lambda name: None)
    monkeypatch.setattr(faces, "fetched", lambda: None)
    rows = look()
    assert not rows["node for her notebook"]["ok"] and "Node 24" in rows["node for her notebook"]["detail"]
    assert rows["the faces she knows"]["ok"] and "loopy.perception.faces fetch" in rows["the faces she knows"]["detail"]  # they are not supplied

    def broken():
        raise ValueError("another file than the one that was tried")
    monkeypatch.setattr(faces, "fetched", broken)
    monkeypatch.setattr(day.shutil, "which", lambda name: f"/somewhere/{name}")
    rows = look()
    assert rows["node for her notebook"] == dict(name="node for her notebook", ok=True, detail="/somewhere/node") and rows["the faces she knows"]["ok"]
    monkeypatch.setattr(faces, "fetched", lambda: dict(finder="a", reader="b"))
    assert look()["the faces she knows"]["detail"] == "their two models are here"


def test_it_starts_with_the_environment_of_scripts_loopy():
    def exported(path):
        text = Path(path).read_text().replace("$base/simulator-venv", "$sim").split("Darwin", 1)[1]
        names = "PY REACHY_FACE_PYTHON LOOPY_GESTURE_PYTHON GI_TYPELIB_PATH HF_HUB_OFFLINE LOOPY_PYTHON LOOPY_WAKE_GUEST gst".split()
        return {n: re.search(rf"\b{n}=(\S+?);?(?:\s|$)", text).group(1) for n in names}

    assert exported(day.ROOT / "tools/robot/launch.sh") == exported(day.ROOT / "scripts/loopy")


async def test_the_stand_in_robot_has_motors_that_are_off_until_it_is_told(tmp_path):
    from websockets.asyncio.client import connect

    from tools.diagnostics.reachy_motor_readings import read_registers
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    robot = subprocess.Popen([sys.executable, day.HERE, "_robot", str(port)], stdout=subprocess.DEVNULL, stderr=(tmp_path / "log").open("w"),
                             env=os.environ | {"LOOPY_HARDWARE_ID": day.HARDWARE, "PYTHONPATH": os.pathsep.join([str(day.ROOT / "src"), str(day.ROOT), *sys.path])})

    def ask(path, method="GET"):
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method), timeout=2) as r:
            return json.loads(r.read())

    async def torque():
        async with connect(f"ws://127.0.0.1:{port}/api/move/ws/raw/write", proxy=None) as ws:
            return [(await read_registers(ws, motor, 64, 7))[0] for motor in range(10, 19)]

    try:
        for _ in range(80):
            await asyncio.sleep(.25)
            try:
                status = await asyncio.to_thread(ask, "/api/daemon/status")
                if (status["backend_status"] or {}).get("ready") and (await asyncio.to_thread(ask, "/api/state/full"))["control_mode"]:
                    break
            except OSError:
                assert robot.poll() is None, (tmp_path / "log").read_text()[-2000:]
        assert status["hardware_id"] == day.HARDWARE and status["state"] == "running"
        assert (await asyncio.to_thread(ask, "/api/state/full"))["control_mode"] == "disabled" and await torque() == [0] * 9
        await asyncio.to_thread(ask, "/api/motors/set_mode/enabled", "POST")
        assert await torque() == [1] * 9
    finally:
        robot.kill()
        robot.wait()


def test_the_arguments_say_what_they_do(capsys):
    with pytest.raises(SystemExit):
        day.arguments().parse_args(["--help"])
    assert "--put-away" in capsys.readouterr().out and isinstance(args("--check"), argparse.Namespace)


def test_a_will_of_her_own_gets_to_the_app_only_when_it_is_asked_for():
    from tools.robot.preflight import choose
    plain, willing = choose(character="new"), choose(character="new", will="on", helper="own")
    assert (plain["will"], plain["helper"]) == ("off", "hosted") and (willing["will"], willing["helper"]) == ("on", "own")
    assert (plain["helper_model"], plain["helper_tier"]) == ("gpt-6.2-astra", "ultrafast")  # nobody gets another by an update
    small = choose(character="new", helper_model="gpt-6.2-sol", helper_tier="default")
    assert {k for k, v in small.items() if plain[k] != v} == {"helper_model", "helper_tier"}
    assert {k: v for k, v in plain.items() if k not in ("will", "helper")} == {k: v for k, v in willing.items() if k not in ("will", "helper")}

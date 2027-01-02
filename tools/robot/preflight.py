"""One Play of this tree on the robot's day, apart from the installed one: what is ready, a rehearsal without devices, the run, its end.

    launch.sh --check [--robot IP]          every part once, in under a minute. Moves nothing. The robot is only read, and only with --robot
    launch.sh --dry-run [--seconds 120]     the whole of Play on this Mac against a stand-in robot, room and conversation. Needs no robot,
                                            no key and no optional model: what is not there is named and gone without
    launch.sh --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 [--minutes 10] [--plans] [--character new] [--place Lisbon] [--hats mac] [--memory read] [--album on] [--own-pictures on] [--chest on] [--draws on] [--live-model gemini-live-1] [--partner scripted]
              with --asleep everything is loaded and she stays in bed, motors off, until somebody says "Hey Loopy" to her or --wake is given
    launch.sh --wake                        get up, from another terminal (with both robot flags, for it moves her)
    launch.sh --status | --end [--bare]     the run that is going on, from another terminal. --bare: you have looked, and she has no hat on
    launch.sh --put-away | --recover        tuck Loopy and take its motors off, after a tool that could not (with both robot flags)

``launch.sh`` copies the tree, so that nobody edits what is running, and starts this file on the Mac with the
environment of ``scripts/loopy``. A run has a settings folder, a database, sockets and recordings of its own under
~/loopy-data/sessions, and reads nothing of the installed profile. The production app is the only one that moves the
robot, and the production End is the only way out: measured tuck, motors off, nine registers read. A stop while Loopy is
still being started keeps it down. A guard beside every run asks for the same End if the launcher itself is killed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
ROBOT, HARDWARE = os.environ.get("LOOPY_HOST", "configure-your-reachy"), os.environ.get("LOOPY_HARDWARE_ID", "configure-your-reachy")
LIVE = Path(os.environ.get("LOOPY_LIVE", Path.home() / "loopy-v70-live"))  # what was installed on the Mac for the new senses
DAY = LIVE / "robot-day/launch"  # the run that is going on, and the rehearsals
CHECKPOINT = Path.home() / ".local/share/loopy/models/v62/checkpoint"
KEYS = "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "CELERIS_API_KEY"
PINNED = {  # digest() of what was tried here on 25 December 2026
    "line reader's model": (LIVE / "lines/m400-r4", "7d25b597fa43f6cc1cefd6f9888393938b1724da2303260d0f9646727fb0abb4"),
    "quick words' model": (LIVE / "words/models", "7345c2f00726eb95c1f7eaa994c96b91431e753870bfe21cf313c06d1b5789cd"),
    "Gemma's checkpoint": (CHECKPOINT, "49a69d28eaac33e3ed7ebdd3c9a5f86a8a1e1127c09051c37fb12cdefe0083a1")}
DECIDES = "quick decision's model", (LIVE / "decide/own", "9e2d77632b9101208ebd731ac2a5a4e7fa850ad1110900f3a8da8fea1e596216")  # only with --decider own, and not supplied
GUEST = "~/loopy-gym/activate.sh"  # the gym's Python, rooms and people
NEEDS_GB = dict(plans=24., stream=14.)  # that macOS must call free before a start: Play takes 17 with Gemma and 5 or 6 without, and 8 remain free
HOURS = 10, 21  # default operating window for rehearsals
LATEST = 23, 3  # and with --late no run goes on for longer than the first of these, or than the second in the small hours
MINUTES = 24 * 60  # of a day
SUPPLIED = dict(line_reader="line reader's model", quick_words="quick words' model")  # by hand and not by the downloads. A practice start does without
NOWHERE = "/nowhere"  # as GIT_DIR it gives a rehearsal a lock of its own, which keeps nobody from the robot
LATE_S, SOUND_LATE_S = .40, .37  # how late the robot's pictures and sound reach the Mac
WORKERS = {  # one of each runs beside the app, Gemma and the wave reader only with --plans
    "gemma": "live_worker.py", "eyes": "watching_worker.py", "ears": "loopy.sound.room_worker", "namer": "loopy.sound.names", "line reader": "lines_worker.py", "quick decision": "decide_worker.py",
    "quick words": "words_worker.py", "faces": "face_worker", "wave reader": "live_timed_wave.py", "speakers": "loopy_diarization_worker.py",
    "voices": "loopy_voice_worker.py", "wake word": "loopy.behavior.wake_worker", "notebook": "coordinator/dist/main.js"}


def say(text):
    """To whoever started this. They may be gone, and Loopy still has to be put away."""
    with contextlib.suppress(OSError):
        print(text, flush=True)


class Stopped(Exception):
    """Somebody said stop before it was done."""


async def unless(stop, work):
    """What ``work`` gives. If ``stop`` is set first, it is cancelled, has cleaned up after itself, and ``Stopped`` is raised."""
    doing, stopping = asyncio.ensure_future(work), asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({doing, stopping}, return_when=asyncio.FIRST_COMPLETED)
        if doing.done():
            return await doing
        doing.cancel()
        await asyncio.wait({doing})
        raise Stopped("stopped") from None if doing.cancelled() else doing.exception()
    finally:
        stopping.cancel()


# The copy -----------------------------------------------------------------------------------------


def git(folder, *words):
    return subprocess.run(["git", "-C", str(folder), *words], check=True, capture_output=True, text=True).stdout.strip()


def copy_tree(tree: Path, place: Path, keep_s=6 * 3600.) -> Path:
    """``tree`` as it stands, in a new folder of ``place``, with what git leaves out and Play needs.

    Its .git leads to the main checkout, and through it to the project's one robot lock, by a relative path that means
    the same on the Mac. A worktree's own .git does not: there Play would take a lock that nobody else looks at.
    """
    main, own = (Path(git(tree, "rev-parse", "--path-format=absolute", o)) for o in ("--git-common-dir", "--git-dir"))
    commit, changed = git(tree, "rev-parse", "HEAD"), git(tree, "status", "--porcelain").splitlines()
    new = place / f"{time.strftime('%Y%m%d-%H%M%S')}-{commit[:8]}"
    new.mkdir(parents=True)
    names = [n for n in git(tree, "ls-files", "-coz", "--exclude-standard").split("\0") if n and not Path(n).name.startswith(".env") and (tree / n).is_file()]
    for name in names:
        (new / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tree / name, new / name)
    (new / ".git").mkdir()
    (new / ".git/HEAD").write_text(commit + "\n")
    (new / ".git/commondir").write_text(os.path.relpath(main, new / ".git") + "\n")
    shutil.copy2(own / "index", new / ".git/index")
    checkout = main.parent
    for name in (".venv", "vendor/pollen-robotics/reachy_mini/src", "coordinator/node_modules"):
        (new / name).parent.mkdir(parents=True, exist_ok=True)
        (new / name).symlink_to(os.path.relpath(checkout / name, (new / name).parent))
    for name in ("hey-loopy-first-candidate-20260921/hey_loopy.onnx", "hey-loopy-accepted-20261011/hey_loopy.manifest.json"):
        if (checkout / "wake/local" / name).is_file():  # without them Loopy is woken by command alone
            (new / "wake/local" / name).parent.mkdir(parents=True)
            shutil.copy2(checkout / "wake/local" / name, new / "wake/local" / name)
    (new / "COPY.json").write_text(json.dumps(dict(tree=str(tree), commit=commit, changed=changed), indent=1))
    for old in place.iterdir():  # a run lasts an hour at most, and starts its workers from its copy again and again
        if re.match(r"\d{8}-\d{6}-", old.name) and time.time() - (old / "COPY.json").stat().st_mtime > keep_s:
            shutil.rmtree(old)
    return new


# The settings and one run -------------------------------------------------------------------------


def choose(motion="stream", *, fake=False, live_model="gpt-live-1.2", thinking_level="MINIMAL", proactive_video="off", vad_silence_ms=None, character="classic", place="auto", reserve_ms=800, hats="off", asleep=False, decide="off", decider="gemini", mouth="clean", voice="marin", will="off", helper="hosted", helper_model="gpt-6.2-astra", helper_tier="ultrafast", feel="off", inner="off", glide="off", body_sounds="off", keeps_looking="auto", held="auto", patience="off"):
    """This tree's own defaults for the Mac with everything new switched on, never what the owner has saved."""
    from loopy.perception import faces
    from loopy.runtime.config import play_defaults, validate

    chosen = play_defaults() | dict(character=character, mouth=mouth, will=will, helper=helper, helper_model=helper_model, helper_tier=helper_tier, voice=voice, place=place, body_motion=motion if motion != "none" else "plans", host=ROBOT, hardware_id=HARDWARE, body_checkpoint=str(CHECKPOINT),
                                    recording=True, laptop_mic=False, memstore=False, autonomy=False, cognition=False, er_budget_usd=5., playback_reserve_ms=reserve_ms,
                                    motors_on_wake=asleep)
    if live_model == "gemini-live-1":
        if voice not in ("marin", "Kore"):
            raise ValueError("Gemini Live 1 uses --voice Kore")
        chosen.update(live_model=live_model, voice="Kore", thinking_level=thinking_level,
                      proactive_video=proactive_video, speech_eagerness=None, memory=False)
        if vad_silence_ms is not None:
            chosen["vad_silence_ms"] = vad_silence_ms
    if motion == "stream":
        chosen.update(web="auto", hats=hats, glide=glide, body_sounds=body_sounds, keeps_looking=keeps_looking, held=held, patience=patience, decide=decide, decider=decider, decider_model=str(LIVE / "decide/own") if decider == "own" else None, feel=feel, inner=inner, line_reader=str(LIVE / "lines/m400-r4"), line_reader_python=str(LIVE / "lines/env/bin/python"),
                      quick_words=str(LIVE / "words/env/bin/python"), quick_ears="auto", quick_pictures=False)  # nobody has measured the pictures yet
    if fake:
        for key, name in SUPPLIED.items():
            if not PINNED[name][0].is_dir():
                chosen[key] = None
        chosen["line_reader_python"] = chosen["line_reader"] and chosen["line_reader_python"]
    if motion == "stream" and faces.chosen(motion, "local"):  # and no other gallery where somebody is enrolled here
        chosen.update(identity_provider="local", identity_gallery=None)
    if motion == "none":  # enough to tuck a head, ready in seconds: no Gemma, no senses, no camera
        chosen.update(body_controller="classic", body_checkpoint=None, speech_director=None, body_mirror_policy=None, body_face_follow=False, body_idle_motion=False, body_assist="off",
                      body_mirror_tilt=None, body_mirror_distance=False, body_hud=False, body_camera_fps=None, recorded_moves=False, sounds=False, hud="off",
                      face_tracking=False, camera=False, diarization="off", voice_gallery=None, identity_gallery=None, er="off", er_track="off", wake="off")
    if fake:  # nothing that asks a paid service
        chosen.update(host="127.0.0.1", web="off", decide="off", decider_model=None, feel="off", inner="off", er="off", er_track="off", identity_gallery=None)
        if live_model == "gemini-live-1":  # a stand-in is her voice, so nobody's billing matters
            chosen.update(er_paid_tier=True)
    return validate(chosen)


def remembering(settings, memory, album="off", curious="off"):
    """The same settings with what she knows from before today, which needs the new body. The installed Play has the same book."""
    from loopy.runtime.config import validate

    memory = memory if settings["body_motion"] == "stream" else "off"
    return validate(settings | dict(her_memory=memory, album=album if memory != "off" else "off", curious=curious if memory != "off" else "off"))


def with_history(settings, history):
    """The same settings with the words of other days, for which she needs her memory. A rehearsal has a stand-in's talk, and nobody wants to find that later."""
    from loopy.runtime.config import validate

    return validate(settings | dict(history=history if settings["her_memory"] != "off" else "off"))


def no_history():
    """Why her past talks can't be searched in this run, or ""."""
    from loopy.history import lacks
    return lacks()


def at_home(settings, places):
    """The same settings with what she knows of her home, which only the new body has. A rehearsal's rooms are drawn, so none of its pictures are kept."""
    from loopy.runtime.config import validate

    return validate(settings | dict(places=places if settings["body_motion"] == "stream" and settings["camera"] else "off"))


def by_herself(settings, pictures="off", draws="off"):
    """The same settings with what she does because she wants to: pictures of her own for the album, and drawings on her chest. Each only where there is something to put it on."""
    from loopy.runtime.config import validate

    return validate(settings | dict(own_pictures=pictures if settings["album"] == "on" else "off", draws=draws if settings["chest"] == "on" else "off"))


def with_chest(settings, chest):
    """The same settings with the screen on her chest, which only the new body tells anything. A rehearsal leaves the real one alone."""
    from loopy.runtime.config import validate

    return validate(settings | dict(chest=chest if settings["body_motion"] == "stream" else "off"))


def with_thoughts(settings, deep):
    """The same settings with her going quiet to think, which asks a paid service."""
    from loopy.runtime.config import validate

    return validate(settings | dict(deep_thought=deep if settings["body_motion"] == "stream" else "off"))


def no_chest():
    """Why the screen on her chest can't show anything in this run, or "". The app looks for it once, at its start. Without it she would still offer to wear what somebody
    dictates, and her voice would hear every now and then that nobody can tell what her chest shows."""
    from loopy.runtime import chest

    where = chest.private_place()
    if not (where / "screen.json").is_file():
        return "this Mac knows of no screen. loopy chest --at and its address, and then start again"
    return "" if (python := where.parent / "chest-venv/bin/python").exists() else f"there is no {python}, which speaks with it"


def tune_note():
    """Without it her patience goes by the words alone, so this only tells."""
    from loopy.sound import turns

    return "can be heard" if turns.fetched() else "NOBODY HEARS IT: python -m loopy.sound.turns fetch, and until then the words have to do"


def hat_note():
    """Whether anybody will hear the sensor in her hat. Without that she only doesn't know of a hat, so this only tells."""
    from loopy.runtime import hats

    if not Path(hats.command()[0]).exists():
        return f"NOBODY HEARS IT: there is no {hats.command()[0]}"
    known = hats.read("sensor.json").get("address")
    return ("known" if known else "NOBODY KNOWS IT: loopy hats, and bring the magnet to it") + ", and it was on her head when last heard of" * bool(hats.read("last.json").get("on"))


def rehearsed(memory):
    """What of it a rehearsal takes. It may read what lies on this Mac, without the key to her store, and a made-up talk never becomes a memory."""
    return "read" if memory != "off" else "off"


def kept():
    """What stands in the .env of the main checkout. A worktree and the copy that is running have none."""
    from dotenv import dotenv_values

    from loopy.devices.devices import owner_lock_path
    return dotenv_values(owner_lock_path(ROOT, HARDWARE).parent / ".env")


def lend_billing():
    """That the Google project has paid billing is written down beside its key. ``choose`` needs to know it, and comes before the keys.
    The environment and a .env of this tree say it first."""
    from dotenv import dotenv_values

    name = "LOOPY_ER_PAID_TIER"
    if said := dotenv_values(ROOT / ".env").get(name) or kept().get(name):
        os.environ.setdefault(name, said)


def lend_keys(fake=False, memory="off", *, gemini=False):
    """The app finds its keys in the environment, because the copy has no .env. Only their names are ever told. That of her store goes along only if she is to remember,
    and that of the wiki never: only her nights read it."""
    saved = {} if fake else kept()
    keys = (*KEYS, "LOOPY_MEMSTORE_TOKEN") if memory != "off" else KEYS
    for key in ("LOOPY_MEMSTORE_TOKEN", "LOOPY_MEMSTORE_SERVICE_TOKEN", "LOOPY_WIKI_TOKEN", "PERCEPTRON_API_KEY", "OPENROUTER_API_KEY", *KEYS):
        os.environ.pop(key, None)
        if key in keys and saved.get(key) and not fake:
            os.environ[key] = saved[key]
    if fake:
        os.environ["OPENAI_API_KEY"] = "rehearsal"
        if gemini:
            os.environ["GEMINI_API_KEY"] = "rehearsal"
    return sorted(k for k in keys if os.environ.get(k))


class Run:
    """One session's folder, sockets and manager. Another process can take it up again from the folder alone."""

    def __init__(self, root: Path, settings: dict | None = None):
        from loopy.runtime.session import (
            Paths,
            SessionManager,
            atomic_json,
            process_identity,
        )

        self.root, self.note = root, root / "run.json"
        if settings is None:
            self.facts = json.loads(self.note.read_text())
        else:
            root.mkdir(parents=True, mode=0o700)
            place = "/private/tmp" if sys.platform == "darwin" else None  # a socket's path has to be short
            self.facts = dict(runtime=tempfile.mkdtemp(prefix="loopy-day-", dir=place), host=settings["host"], hats=settings["hats"], tree=str(ROOT),
                              copy=json.loads((ROOT / "COPY.json").read_text()) if (ROOT / "COPY.json").exists() else None,
                              runner=process_identity(os.getpid()), lock=os.environ["XDG_RUNTIME_DIR"] if os.environ.get("GIT_DIR") == NOWHERE else None)
            self.note.write_text(json.dumps(self.facts, indent=1))
        runtime = Path(self.facts["runtime"])
        # The Mac as a visitor opens a session of its own in here, and so does an app that only puts Loopy away. The last that is not closed counts
        for inner in [*sorted(root.glob("*-away/config/config.json"), reverse=True), *root.glob("recordings/check-*/config/config.json")]:
            if (sockets := Path(json.loads(inner.read_text())["control_socket"]).parent).is_dir():
                root, runtime = inner.parents[1], sockets
                break
        if self.facts.get("lock"):
            os.environ.update(GIT_DIR=NOWHERE, XDG_RUNTIME_DIR=self.facts["lock"])
        if "robot" in self.facts:
            self.rehearse()
        os.environ.update(LOOPY_CONFIG_HOME=str(root / "config"), LOOPY_RUNTIME_DIR=str(runtime), LOOPY_SESSION_ROOT=str(root / "recordings"),
                          LOOPY_PLAY_DATABASE=str(root / "db/state.sqlite"), GIT_OPTIONAL_LOCKS="0")
        self.paths = Paths()
        if settings is not None:
            atomic_json(self.paths.config, dict(schema_version=1, revision=1, settings=settings, control_socket=str(runtime / "control.sock"),
                                                coordination_socket=str(runtime / "coord.sock")))
        self.manager = SessionManager(self.paths)
        self.real = self.facts["host"] == ROBOT

    def rehearse(self):
        """From now on the manager starts every app through ``app_part``: it starts the recorder with ``sys.executable``."""
        os.environ["LOOPY_REHEARSAL"] = str(self.root / "sim")
        sys.executable = str(self.root / "python")

    @property
    def folder(self):
        """Where the app records. None before it runs."""
        found = self.manager.get_state("recording")
        return Path(found) if found else None

    async def status(self):
        from loopy.runtime.session import runtime_status
        return await runtime_status(self.manager.config)

    def close(self, ended):
        self.manager.db.close()
        if ended.get("stopped"):
            for name in ("traces", "backend.log"):  # what Robotics ER saw and did, and what the starter said
                with contextlib.suppress(OSError):
                    shutil.move(self.paths.runtime / name, self.root / name)
            for folder in filter(None, (self.paths.runtime, self.facts["runtime"], self.facts.get("lock"))):
                shutil.rmtree(folder, ignore_errors=True)
            self.fetch_pictures(Path.home() / "loopy-data/continuity")

    def fetch_pictures(self, common):
        """Play keeps the pictures of every conversation in one place and cannot be told another. Those of this run belong to it."""
        notes = b"".join(p.read_bytes() for where in ("db", "recordings/check-*/db") for p in self.root.glob(where + "/state.sqlite*"))
        for folder in common.glob("*/") if notes else ():
            if re.fullmatch(r"[0-9a-f]{32}", folder.name) and folder.name.encode() in notes:  # a shorter name would be found in anything
                shutil.move(folder, self.root / "pictures" / folder.name)


FAULTS = "fault", "local_fault", "health_fault", "motion_fault"


def only_the_link(state):
    """Whether nothing is wrong but the way to the robot. Motors that somebody else has switched off are more than that."""
    from loopy.runtime.link import RECOVERABLE_MOTION_FAULTS as LINK

    found = [state[k] for k in FAULTS if state.get(k)]
    return bool(found) and all(f in LINK for f in found) and (state.get("motion_recovery") or {}).get("state") != "blocked"


def trouble(state):
    """What is wrong, and whether Play may still get over it alone, as it does over a lost link."""
    if state is None:
        return "the app is gone", False
    again = state.get("provider_reconnecting")  # the voice's cloud session is being replaced by a new one
    found = [str(state[k]) for k in FAULTS if state.get(k) and not (again and k == "fault")]
    stream = ((state.get("body_controller") or {}).get("stream") or {}).get("fault")
    if stream:
        found.append(f"motion stream: {stream}")
    given_up = (state.get("motion_recovery") or {}).get("state") == "exhausted"  # it was lost too often
    return ", ".join(found), only_the_link(state) and not stream and not given_up


async def watch(run, seconds, stop, *, tell=say, each=2., patience=30.):
    """Until the time is up, somebody stops it or something fails for good."""
    began, ill, told = time.monotonic(), None, 0.
    while (now := time.monotonic()) - began < seconds:
        if stop.is_set():
            return "stopped"
        wrong, mends = trouble(state := await run.status())
        ill = (ill or now) if wrong else None
        if wrong and (not mends or now - ill > patience):
            return wrong
        if now - told > 10:
            told = now
            stream = (state.get("body_controller") or {}).get("stream") or {}
            hat = state.get("hat") or {}
            tell(f"{now - began:5.0f} s  {state['state']}, body {(state.get('body') or {}).get('state')}, {stream.get('watching', '?')} in view, "
                 f"{stream.get('performing') or stream.get('skill') or 'plans'}{', hat ' + hat['state'] if hat else ''}"
                 f"{' (' + hat['why'] + ')' if hat.get('why') else ''}{', ' + wrong if wrong else ''}")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), each)
    return "time is up"


def closes(late=""):
    """The minute of the day at which it has to be still: at the end of ``HOURS``, or later for this one run with --late. ``late`` is typed as HH:MM.
    One after midnight counts on from the evening before, so 01:30 is 25:30."""
    if not late:
        return HOURS[1] * 60
    minute = int(late[:2]) * 60 + int(late[3:]) if re.fullmatch(r"\d\d:[0-5]\d", late) else -1
    if 0 < minute <= LATEST[1] * 60:
        return MINUTES + minute
    if not HOURS[1] * 60 < minute <= LATEST[0] * 60:
        raise ValueError(f"--late is a time between {HOURS[1]}:01 and {LATEST[0]}:00, or after midnight until {LATEST[1]:02}:00, typed as HH:MM")
    return minute


def typed_late(text):
    """--late as it was typed. argparse would keep the reason of a ValueError to itself."""
    try:
        closes(text)
    except ValueError as why:
        raise argparse.ArgumentTypeError(str(why)) from None
    return text


def evening(t, end):
    """Which day's evening ``t`` belongs to, and its minute of that day. The small hours belong to the evening before if that one goes on until then."""
    day, minute = date(t.tm_year, t.tm_mon, t.tm_mday).toordinal(), t.tm_hour * 60 + t.tm_min
    return (day - 1, minute + MINUTES) if end > MINUTES and minute < HOURS[0] * 60 else (day, minute)


def allowed(now, over, late=""):
    """Whether she may be up from ``now`` until ``over``, and that in words."""
    end = closes(late)
    (day, begins), (last, ends) = evening(now, end), evening(over, end)
    ok = day == last and HOURS[0] * 60 <= begins and max(begins, ends) < end
    return ok, (f"{time.strftime('%H:%M', now)} to {time.strftime('%H:%M', over)}, allowed from {HOURS[0]}:00 to {end // 60 % 24:02d}:{end % 60:02d}"
                + ", tonight only, with --late" * bool(late))


async def from_bed(run, seconds, stop, *, tell=say, each=.5, patience=30., late=""):
    """She lies there with everything loaded until somebody wakes her, by voice or with --wake. From then on it is a visit like any other,
    and the time counts. When the hours are over in which she may move, it ends."""
    began, ill, left = time.monotonic(), None, math.inf
    tell('She is in bed and listens for her name alone, motors off. "Hey Loopy" gets her up, or launch.sh --wake')
    while not stop.is_set():
        wrong, mends = trouble(state := await run.status())
        ill = (ill or time.monotonic()) if wrong else None
        if wrong and (not mends or time.monotonic() - ill > patience):
            return wrong
        if run.real:
            now = time.localtime()
            left = (closes(late) - evening(now, closes(late))[1]) * 60 - now.tm_sec
        if state and state.get("desired_awake"):
            tell(f"Somebody woke her after {time.monotonic() - began:.0f} s")
            return await watch(run, min(seconds, left), stop, tell=tell)
        if left <= 0:
            return "nobody woke her, and it is late"
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), each)
    return "stopped"


async def finish(run, *, tell=say, tries=8, pause=4., patience=300., another=True):
    """The production End. It is asked again, for minutes while the link is away, and never lets go of a head that is not tucked.
    If the app is gone before its End, ``another`` one asks for it."""
    async def end():
        ended = await run.manager.end()
        left = another and ended["torque"] == "unknown" and run.manager.get_state("backend")  # there was an app, and it did not see to the motors
        return await by_another(run, ended, tell=tell) if left else ended

    began, told, why = time.monotonic(), None, None
    while True:
        try:
            return await end()
        except Exception as exc:
            why = f"{type(exc).__name__}: {exc}".replace("run loopy end again", "the End goes on by itself").replace("run loopy end --bare", "run launch.sh --end --bare")
        if why != told:
            tell(f"End did not go through yet. {why}")
        told = why
        try:
            state = await run.status()
        except Exception:  # it answers, but nonsense
            state = {}
        wrong, mends = trouble(state)
        if not mends:  # an app that has died, or that was stopped while it started, needs a moment until all of it is gone or there
            tries -= 1
        if tries <= 0 or state and wrong and not mends or time.monotonic() - began > patience:
            break
        await asyncio.sleep(pause)
    if state is None or another and only_the_link(state):  # nobody can talk to it, or it does not get to Loopy any more
        await asyncio.to_thread(kill_group, run.manager.get_state("backend"))  # before another app may put Loopy away, this one has to be gone
        tell("The app no longer " + ("answered" if state is None else "got through to Loopy") + " and was killed. The motors go on holding")
        with contextlib.suppress(Exception):
            return await end()
    tell("LOOPY'S MOTORS MAY STILL HOLD IT UP. The app is left running, so that it goes on holding. Look at Loopy, clear its way, "
         f"then: launch.sh --recover --robot {ROBOT} --yes-the-robot-is-clear and the time")
    return dict(stopped=False, torque="unconfirmed", why=why)


async def by_another(run, ended, *, tell=say, patience=300., pause=2., tries=3):
    """Play stops itself after a quarter of a minute without the robot, and an app may die. The motors then hold Loopy where it was. As soon as
    the robot answers, an app that does nothing else puts it away. Not if somebody else has the robot by now."""
    from loopy.runtime import hats
    from loopy.runtime.app import outage_eligible

    host, began, told = run.facts["host"], time.monotonic(), False
    if run.facts.get("hats", "off") != "off" and hats.read("last.json").get("on"):  # and another app would not know of it
        tell("The app is gone, and Loopy had her hat on when it was last heard of. Her motors go on holding her. Take the hat off first")
        return ended
    while tries:
        try:
            state, hold = await asyncio.to_thread(robot_state, host), await holding(host)
        except Exception as exc:
            if not outage_eligible(exc) or time.monotonic() - began > patience:
                tell(f"The app is gone, and nothing more could be done. {type(exc).__name__}: {exc}")
                return ended
            if not told:
                tell("The app is gone and Loopy does not answer. Its motors go on holding it. Waiting")
            told = True
            await asyncio.sleep(pause)
            continue
        if not hold:
            return ended | dict(torque="disabled")
        if state["held_by"] != "free":
            tell(f"The app is gone, and {state['held_by']} has the robot now")
            return ended
        tell("The app is gone and Loopy's motors still hold it. A new app puts it away")
        away = Run(new_root(f"{tries}-away", run.root), choose("none", fake=host != ROBOT))
        ended = await tuck_only(away, tell=tell)
        away.close(ended)
        if not ended["stopped"] or ended["torque"] == "disabled":  # it holds Loopy, or it is done
            break
        tries -= 1  # it did not even start, as may happen when the robot has only just come back
        await asyncio.sleep(pause)
    return ended


def kill_group(backend, patience=8.):
    """End the recorder and the app of this run and nothing else. The motors keep what they were told last."""
    from loopy.runtime.session import matches_process

    if not backend or not matches_process(backend["process"]):
        return
    group = backend["process"]["pid"]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        until = time.monotonic() + patience
        with contextlib.suppress(ProcessLookupError, PermissionError):  # macOS says the second of a group that is only waiting to be buried
            while time.monotonic() < until:  # the recorder goes at once. An app that hangs may not
                os.killpg(group, sig)
                time.sleep(.5)


async def recover(run, *, tucked=False, tell=say):
    """After somebody has looked: switch the motors on where they stand and End once more. Refused while a motor reports a fault.
    A head that lies already needs no motor for it."""
    if not tucked:
        try:
            await run.manager.hardware(dict(id=f"recover-{time.time():.0f}", action="recover_motors"))
        except Exception as exc:
            tell(f"The motors could not be switched on. {type(exc).__name__}: {exc}")
    return await finish(run, tell=tell)


async def tuck_only(run, *, tell=say):
    """The app of this run, asleep and without a conversation, only to tuck a head that somebody left up and to let go of it."""
    try:
        await run.manager.start_backend()
    except Exception as exc:
        tell(f"The app did not start. {type(exc).__name__}: {exc}")
    return await finish(run, tell=tell, another=False)


async def begin(manager, play, stop):
    """Production's Play, which goes no further once somebody says stop: motors that are off stay off, and a head that has begun to rise
    goes to bed as it always does. The End, which has to follow, waits for motors that are just being switched on."""
    try:
        return await unless(stop, play())
    except Stopped:
        if manager.progress == "starting backend":  # an app that is loading has not been asked for a motor, and does not listen yet
            await asyncio.to_thread(kill_group, manager.get_state("backend"))
        raise


async def session(run, stop, act, *, tell=say, asleep=False):
    """Start, or load everything and leave her asleep, then ``act``, and End whatever became of either."""
    async def steps():
        told = "idle"
        while True:
            if run.manager.progress != told:
                told = run.manager.progress
                tell(f"Starting: {told}")
            await asyncio.sleep(.1)

    result, telling = {}, asyncio.create_task(steps())
    try:
        began = time.monotonic()
        started = await begin(run.manager, run.manager.load if asleep else run.manager.play, stop)
        result["play"] = {k: started[k] for k in ("state", "connection_mode")} if asleep else started
        result["start_s"] = round(time.monotonic() - began, 1)
        telling.cancel()
        result["why"] = await act()
    except Stopped:
        result["why"] = "stopped while it started"
    except Exception as exc:
        result["why"] = f"{type(exc).__name__}: {exc}"
    finally:
        telling.cancel()
        tell(f"Ending: {result.get('why')}")
        result["end"] = await finish(run, tell=tell)
    return result


# What it costs the Mac ----------------------------------------------------------------------------


def processes():
    """{pid: (parent, when it began, command)} of everything that runs here."""
    text = subprocess.run(["ps", "-axo", "pid=,ppid=,stat=,lstart=,command="], capture_output=True, text=True, env=os.environ | {"LC_ALL": "C"}).stdout
    rows = (line.split(None, 8) for line in text.splitlines())
    return {int(r[0]): (int(r[1]), " ".join(r[3:8]), r[8]) for r in rows if len(r) == 9 and "Z" not in r[2]}


def family(rows, first):
    """``first`` and everything it started, which is still under it."""
    found, new = {first}, {first}
    while new := {pid for pid, (parent, *_) in rows.items() if parent in new} - found:
        found |= new
    return {pid: rows[pid] for pid in found if pid in rows}


def memory(pids):
    """GB by process as Activity Monitor counts them, with their Metal pages."""
    text = subprocess.run(["top", "-l", "1", "-stats", "pid,mem"], capture_output=True, text=True).stdout
    found = re.findall(r"^(\d+)\*?\s+([\d.]+)([BKMG])", text, re.M)
    return {int(pid): float(n) * {"B": 1e-9, "K": 1e-6, "M": 1e-3, "G": 1.}[unit] for pid, n, unit in found if int(pid) in pids}


def free_gb():
    """What macOS counts as neither wired nor compressed."""
    level = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, check=True).stdout)
    return level / 100 * os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9


class Census(threading.Thread):
    """Everything this run ever started, so that its end can be shown to be one."""

    def __init__(self):
        super().__init__(daemon=True)
        self.seen, self.over = {}, threading.Event()

    def run(self):
        while not self.over.wait(1.):
            self.look()

    def look(self):
        rows = processes()
        self.seen.update({(pid, began): command for pid, (_, began, command) in family(rows, os.getpid()).items()
                          if pid != os.getpid() and not re.match(r"\S*(ps|top|sysctl|git) ", command + " ")})
        return rows

    def left(self, wait=15.):
        """Who is still here some seconds after the end."""
        self.over.set()
        until = time.monotonic() + wait
        while True:
            rows = processes()
            alive = {pid: command for (pid, began), command in self.seen.items() if pid in rows and rows[pid][1] == began}
            if not alive or time.monotonic() > until:
                return alive
            time.sleep(.5)


def brief(command):
    """What a process is, without its arguments."""
    return " ".join(w.rsplit("/", 1)[-1] for w in command.split()[:6])[:90]


def inside_left():
    """What this run may have started in the Linux machine: the wake word's worker and the rehearsal's room."""
    try:
        found = subprocess.run(["orb", "-m", "dev", "pgrep", "-fa", "loopy[.]behavior[.]wake_worker|preflight[.]py _scene"], capture_output=True, text=True).stdout
    except FileNotFoundError:  # this Mac has no Linux machine
        return {}
    return {f"in Linux {line.split(None, 1)[0]}": brief(line.split(None, 1)[1]) for line in found.splitlines()}


def ticks(times, begin=-np.inf, end=np.inf):
    """How evenly the writer wrote. It aims at one target every 20 ms."""
    t = np.asarray(times, float)
    gaps = np.diff(t[(t >= begin) & (t < end)]) * 1000
    if not len(gaps):
        return dict(ticks=0)
    p50, p99 = np.percentile(gaps, (50, 99))
    return dict(ticks=len(gaps) + 1, p50_ms=round(p50, 1), p99_ms=round(p99, 1), worst_ms=round(gaps.max(), 1),
                over_30_ms=int((gaps > 30).sum()), over_100_ms=int((gaps > 100).sum()))


def rows_of(path):
    if not path or not path.exists():
        return
    with path.open() as f:
        for line in f:
            with contextlib.suppress(ValueError):  # the last one may be half written
                yield json.loads(line)


def heard(sound, ways):
    """By which way the body's senses heard, for how much of the time, and how long after a sound each of them knew of it, at the end.

    That the quick way's sound is 150 ms late, as measured on 25 December, is taken for granted. Only how much later the
    conversation's comes is measured here, then 252 ms. After the network has stood still it is up to 0.1 s more for half a
    minute. What delays both ways does not show.
    """
    if sound is None:
        return dict(way="ordinary", why="the quick ears were not asked for") if ways else None
    return dict(way=sound["way"], why=sound["why"], quick_percent=round(100 * ways.count("quick") / len(ways)), falls=sound["falls"], late_ms=sound["late_ms"],
                conversation_late_ms=sound["conversation_late_ms"], senses={name: dict(way=sound["way"], known_after_ms=ms) for name, ms in sound["known_after_ms"].items()})


def heard_as_text(found):
    if not found or "senses" not in found:
        return "The body heard with the conversation, about 400 ms late" if found else ""
    def ms(one):
        return f"{one['p50']} ms" if one else "nothing yet"
    return (f"The body heard by the {found['way']} way at the end and by the quick one for {found['quick_percent']}% of the time, with {found['falls']} falls"
            + (f" ({found['why']})" if found["why"] else "") + f". Its sound was {ms(found['late_ms'])} late and the conversation's {ms(found['conversation_late_ms'])}, if the quick way takes 150 ms as on 25 December. "
            "Known after: " + ", ".join(f"{name} {ms(one['known_after_ms'])}" for name, one in found["senses"].items()))


def summary(folder, spans=None):
    """The numbers of a recorded session: the writer, the planner, the workers, the head and the sound. The app is asked every two seconds."""
    last, stream, errors, took, wrong, awake, ways = {}, {}, [], [], set(), [], []
    for row in rows_of(folder and folder / "app_status.jsonl"):
        value = row.get("value") or {}
        if awake and value.get("state"):  # what goes wrong in a nap or on the way to bed counts too
            wrong.update(filter(None, [trouble(value)[0]]))
        if value.get("state") != "engaged":
            continue
        last = value
        awake.append(row["t"])
        now = (value.get("body_controller") or {}).get("stream") or {}
        stream |= {k: v for k, v in now.items() if v is not None}  # a new plan begins without some
        took += [now["refresh_ms"]] if now.get("refresh_ms") else []  # each is of the last minute and a half, and begins anew when Loopy wakes
        errors += [e for e in [(value.get("head_tracking_error") or {}).get("error_deg")] if e is not None]
        ways.append(((value.get("audio") or {}).get("body_sound") or {}).get("way", "ordinary"))
        wrong.update(filter(None, [trouble(value)[0]]))
    body, times = last.get("body_controller") or {}, [r["t"] for r in rows_of(folder and folder / "targets.jsonl")]  # when each target went to the robot
    spans = {"all": (-np.inf, np.inf)} | ({"awake": (awake[0], awake[-1])} if awake else {}) | (spans or {})
    return dict(folder=str(folder), writer={name: ticks(times, *span) for name, span in spans.items()}, late_orders=last.get("body_orders"), faults=sorted(wrong),
               head_error_deg=dict(p95=round(float(np.percentile(errors, 95)), 1), worst=max(errors), readings=len(errors)) if errors else None,
               planner=dict(refresh_ms=dict(p50=round(float(np.median([t["p50"] for t in took])), 1), worst=max(t["worst"] for t in took)) if took else None,
                            failures=stream.get("failures"), fault=stream.get("fault")),
               gemma=dict(ms=body.get("inference_ms"), worker=body.get("worker"), timeouts=body.get("worker_timeouts")),
               line_reader=(stream.get("mind") or {}).get("reader"), quick_words=stream.get("words"),
               camera_lag_s=body.get("camera_lag_s"), heard=heard((last.get("audio") or {}).get("body_sound"), ways),
               sound={k: (last.get("audio") or {}).get(k) for k in ("mic_dropped_frames", "speaker_dropped_frames", "mic_discontinuities", "speech_rebuffers")})


# Is everything there? -----------------------------------------------------------------------------


def digest(folder: Path):
    """One hash for a folder of files, whatever Finder and Python leave in it."""
    whole = hashlib.sha256()
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")):
        with path.open("rb") as f:
            whole.update(f"{path.relative_to(folder)} {hashlib.file_digest(f, 'sha256').hexdigest()}\n".encode())
    return whole.hexdigest()


def pinned(settings):
    """The models of this run, each with its folder and the digest that was tried."""
    return PINNED | dict([DECIDES] if settings.get("decide", "off") in ("shadow", "on") and settings.get("decider") == "own" else [])


def installed():
    """The owner's own Play: what must be the same after a run as before it."""
    home = Path.home()
    config, base = home / ".config/loopy/config.json", home / ".local/share/loopy/play/state.sqlite"
    link = home / ".local/bin/loopy"
    return dict(settings=hashlib.sha256(config.read_bytes()).hexdigest()[:16] if config.exists() else None,
                notebook=(base.stat().st_size, base.stat().st_mtime) if base.exists() else None, command=str(os.readlink(link)) if link.is_symlink() else None)


def default_body():
    """What the owner's Play would move with, from its saved settings and from this tree's defaults."""
    from loopy.runtime.arguments import parser
    from loopy.runtime.config import defaults, play_defaults

    config = Path.home() / ".config/loopy/config.json"
    saved = json.loads(config.read_text())["settings"].get("body_motion", "plans") if config.exists() else "plans"
    return {saved, parser().parse_args([]).body_motion, defaults()["body_motion"], play_defaults()["body_motion"]}


def connections(text, host=ROBOT):
    """Whoever on this computer, the Linux machine included, is talking to the robot now. ``text`` is netstat's."""
    return [line.split()[3] for line in text.splitlines() if line.startswith("tcp") and "ESTABLISHED" in line and line.split()[4].startswith(host + ".")]


def robot_state(host=ROBOT, health=None):
    """Who the robot is, who has it and how it stands. Four requests that only read."""
    import math

    from loopy.devices.health import RobotHealth
    from loopy.runtime.app import health_snapshot
    from loopy.runtime.hardware import is_tucked, verify_fold

    with (health or RobotHealth)(host) as robot:
        state = health_snapshot(robot, HARDWARE)  # raises for another robot, a daemon fault or a managed app
        holder = robot.get("/api/daemon/robot-app-lock-status")
    fold = None
    try:
        verify_fold(state)
    except RuntimeError as exc:
        fold = str(exc)
    return dict(motors=state["control_mode"], tucked=is_tucked(state), fold=fold, held_by=(holder or {}).get("state"),
                head_deg={k: round(math.degrees(state["head_pose"][k]), 1) for k in ("roll", "pitch", "yaw")})


async def holding(host=ROBOT):
    """Which motors hold, from the register of each. The daemon's own word is what it was told last, and it can be told of single motors."""
    from loopy.runtime.hardware import HardwareController
    return [m["name"] for m in await HardwareController(None, None, host, HARDWARE).read_motors() if m["torque"]]


def link_note(route, awdl):
    """Whether this Mac's radio will leave the robot alone, from what ``route`` and ``ifconfig`` say. Measured on 25 December 2026: while Apple's
    own link for AirDrop and Handoff is on, nothing reaches Loopy for about 0.09 s twice a second, and every movement trembles by a degree."""
    way = next((line.split()[-1] for line in route.splitlines() if line.strip().startswith("interface:")), "?")
    if way != "en0" or "status: active" not in awdl:
        return f"even, over {way}"
    return "UNEVEN: AirDrop's radio link is on, and Loopy will tremble. In a Terminal: sudo ifconfig awdl0 down (up brings AirDrop back)"


def local_rows(settings, *, fake=False, minutes=0., practice=False, late=""):
    """What can be told without starting anything. ``practice`` goes without what the public downloads do not have, and says so."""
    from loopy.devices.devices import lock_state, owner_lock_path, shared_lock_path
    from loopy.motion.bank import Bank
    from loopy.runtime.config import readiness

    def row(name, ok, detail=""):
        return dict(name=name, ok=ok, detail=detail)

    if (ROOT / "COPY.json").exists():
        copy = json.loads((ROOT / "COPY.json").read_text())
    else:  # a plain clone
        copy = {}
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            copy = dict(commit=git(ROOT, "rev-parse", "HEAD"), changed=git(ROOT, "status", "--porcelain").splitlines())
    yield row("this tree", True, f"{copy.get('commit', '?')[:8]}, {len(copy.get('changed', []))} files not committed")
    bank = ROOT / "research/body-gym/body_gym/v70/starter_bank.npz"
    clips = Bank(bank).all
    yield row("bank", len(clips) > 100, f"{len(clips)} clips, {len({s for c in clips for s in c.skills})} skills, {hashlib.sha256(bank.read_bytes()).hexdigest()[:12]}")
    without = [name for key, name in SUPPLIED.items() if practice and settings["body_motion"] == "stream" and not settings[key]]
    if practice and not gym_there():
        without.append("the gym's rooms and people (a drawn room and two songs instead)")
    if without:
        yield row("not supplied, and gone without", True, ", ".join(without))
    for name, (folder, known) in pinned(settings).items():
        if name in without or practice and settings["body_motion"] != "stream" and name in SUPPLIED.values():
            continue
        found = digest(folder) if folder.is_dir() else "missing"
        yield row(name, found == known, found[:12] if found == known else f"{found} and not {known[:12]}")
    from loopy.sound.names import SHA256, fetched
    encoder = fetched()
    from loopy.perception import faces
    yield row("node for her notebook", bool(where := shutil.which("node")), where or "not on the path. Without it she has no notebook. It takes Node 24 or later")
    try:
        found = faces.fetched()
    except (OSError, ValueError):
        found = None
    yield row("the faces she knows", True, "their two models are here" if found else "without their two models she goes by the names that people say. python -m loopy.perception.faces fetch")  # they are not supplied, so this only tells
    yield row("encoder of the namer", bool(encoder) and hashlib.sha256(encoder.read_bytes()).hexdigest() == SHA256, str(bool(encoder)))
    if settings["her_memory"] != "off":
        from loopy.book.shelf import Shelf, place
        try:
            known = (shelf := Shelf(place())).status() | dict(lines=len([*shelf.lines()]))
            without = "" if known["lines"] else "nothing is written yet, and tools/robot/book.sh seed begins a book" if not shelf.book["home"] else "nothing is written yet"
        except Exception as exc:  # whatever has happened to those files
            known, without = {}, f"her book cannot be read ({type(exc).__name__})"
        yield row("her memory", True, without or ", ".join(f"{v} {k}" for k, v in known.items()))  # she wakes up without one, so this only tells
        if not os.environ.get("LOOPY_MEMSTORE_TOKEN"):
            yield row("her store", True, "no LOOPY_MEMSTORE_TOKEN, so what she knows stays on this computer")
    if settings["places"] != "off":
        from loopy.perception import faces, home
        for name, there in (("home", home), ("faces", faces)):  # without the second nobody takes the last look for a face before a picture is kept or leaves
            try:
                network = there.fetched()
            except (OSError, ValueError):
                network = None
            yield row(f"finds people in pictures of her home, by their {'shape' if name == 'home' else 'face'}", network is not None, "" if network else f"python -m loopy.perception.{name} fetch")
    if settings.get("hats") == "mac":
        yield row("the sensor in her hat", True, hat_note())
    if settings.get("patience") == "on":
        yield row("the tune of a sentence", True, tune_note())
    blocked = readiness(settings)
    if silent := blocked.pop("body_sounds", None):
        yield row("noises of her body", True, silent["remedy"])  # she starts without them, so this only tells
    yield row("Play's own check", not blocked, "; ".join(f"{k}: {v['remedy']}" for k, v in blocked.items()))
    bodies = default_body()
    if not practice:  # whoever has chosen the streaming body for good may practise too
        yield row("plans stays the default", bodies == {"plans"}, ", ".join(sorted(bodies)))
    free, load = free_gb(), os.getloadavg()[0]
    needed = NEEDS_GB[settings["body_motion"]]
    yield row("memory", free > needed, f"{free:.0f} GB free, {needed:.0f} needed")
    yield row("load", load < os.cpu_count(), f"{load:.1f} on {os.cpu_count()} cores")
    disk = shutil.disk_usage(Path.home()).free / 1e9
    yield row("disk", disk > 20, f"{disk:.0f} GB free, a session takes about 1 GB in ten minutes")
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    yield row("mains power", "AC Power" in power, power.splitlines()[0] if power else "?")
    lock = owner_lock_path(ROOT, HARDWARE)
    if practice and lock.name == ".reachy-app.lock" and not lock.exists():  # Play makes it at its first start
        os.close(os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600))
    yield row("the project's lock", lock.name == ".reachy-app.lock" and lock_state(lock) == "free", str(lock))
    if settings["host"] == ROBOT:  # a rehearsal has another robot, and does not even look at this lock
        shared = shared_lock_path(HARDWARE)  # which the first app makes that takes it
        yield row("the robot's own lock", (found := lock_state(shared)) in ("free", "absent"), f"{found}, {shared}")
    talking = connections(subprocess.run(["netstat", "-an", "-p", "tcp"], capture_output=True, text=True).stdout)
    yield row("nobody here talks to the robot", not talking, ", ".join(talking))
    sockets = [p for p in (Path(f"/private/tmp/loopy-{os.getuid()}/control.sock"), Path(f"/private/tmp/loopy-{os.getuid()}/session.sock")) if p.exists()]
    yield row("the installed Play is closed", not sockets, ", ".join(map(str, sockets)))
    if not fake:
        now, over = time.localtime(), time.localtime(time.time() + 60 * minutes)
        route, awdl = (subprocess.run(words, capture_output=True, text=True, timeout=5).stdout for words in (["route", "-n", "get", ROBOT], ["ifconfig", "awdl0"]))
        yield row("the way to the robot", True, link_note(route, awdl))  # a trembling Loopy is no danger, so this only tells
        yield row("an hour in which it may move", *allowed(now, over, late))


async def answers(settings, tell=lambda *_: None):
    """Start every worker, give it one real thing to work on and see whether what it says makes sense."""
    from loopy.judgment.decide import QUESTIONS, moment, read
    from loopy.judgment.lines import LineReader
    from loopy.motion.body_policy import PolicyWorker
    from loopy.perception.watching import Watching
    from loopy.providers.decide_own import OwnDecider
    from loopy.sound.names import fetched
    from loopy.sound.room import NamerWorker, RoomEars
    from loopy.sound.words import QuickWords

    scene = await asyncio.to_thread(Scene, (SEEDS[0],))
    line = next(row for row in scene.head["lines"] if row["who"] != "loopy" and len(row["text"].split()) > 3)
    first = max(0, round((line["t"] - 1.) * 50))
    frames = [scene.room[i * 640: (i + 1) * 640] for i in range(first, round((line["end"] + 1.2) * 50))]

    async def timed(name, work, limit=55.):
        began = time.monotonic()
        try:
            ok, detail = await asyncio.wait_for(work, limit)
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"[:160]
        tell(name)
        return dict(name=name, ok=bool(ok), detail=detail, seconds=round(time.monotonic() - began, 1))

    async def until(ready, limit=45.):
        async with asyncio.timeout(limit):
            while not ready():
                await asyncio.sleep(.05)

    async def eyes():
        looking = Watching()
        looking.start()
        try:
            picture = await asyncio.to_thread(scene.picture, line["t"], np.zeros(9))
            await until(lambda: not looking.fault and looking.engine)
            for _ in range(8):
                now = time.monotonic()
                looking.offer_frame(picture, received_at=now, pose=(0.,) * 9, taken_at=now - LATE_S)
                await asyncio.sleep(.1)
            state = looking.status()
            return state["people"] > 0, f"{state['people']} in the picture, {state['latency_ms']} ms, {state['engine']}"
        finally:
            await asyncio.to_thread(looking.close)

    async def hearing():
        """The ears, the namer and the quick words hear one line of a gym visit at the speed at which it was said."""
        ears = RoomEars(namer=NamerWorker(fetched()))
        words = QuickWords(settings["quick_words"], speaking=None)
        await ears.start()
        await words.start()
        try:
            await until(lambda: not (ears.fault or words.fault or ears.namer.fault))
            heard, began = 0, time.monotonic()
            for i, frame in enumerate(frames):
                await asyncio.sleep(max(0., began + i * .02 - time.monotonic()))
                at = time.monotonic()
                ears.hear(frame, at)
                words.hear(frame, at)
                heard += ears.speaking(at) is not None
            await asyncio.sleep(1.)
            text, named = " ".join(w.words for w in words.lines()), [n for _, *n in ears.namer.told]
            same = len(set(plain(text)) & set(plain(line["text"]))) / len(set(plain(line["text"])))
            took = sorted(ears.namer.took)
            return (heard > 10 and same > .5 and took,
                    f"a voice for {heard / 50:.1f} s, {same:.0%} of the words in {words.status()['ms']} ms, "
                    f"named {[n[0] for n in named] or 'nothing yet'} in {took[len(took) // 2] if took else '?'} ms")
        finally:
            await words.close()
            await ears.close()

    async def reader():
        reading = LineReader(settings["line_reader"], settings["line_reader_python"])
        await reading.start()
        try:
            await until(lambda: not reading.fault)
            reading.ask("a", own=False, words="My grandmother died this morning.", over=True)
            await until(lambda: reading.found, 10)
            _, acts = reading.answers()[0]
            best = max(acts, key=acts.get)
            return best == "bad_news", f"{best} {acts[best]:.2f}, {reading.status()['ms']} ms on {reading.device}"
        finally:
            await reading.close()

    async def deciding():
        own = OwnDecider(settings["decider_model"], settings["line_reader_python"])
        await own.start()
        try:
            await until(lambda: not own.fault)
            own.ask("a", "Loopy, look to your left", moment([("person 1", "Hello")], "Loopy, look to your left", who="person 1", people=1), QUESTIONS)
            await until(lambda: own.found, 10)
            d = read(own.answers()[0][2])
            return (d.kind, d.verb, d.way) == ("loopy", "look", "left"), f"for her {d.loopy:.2f}, {d.verb} {d.way}, {own.status()['ms']} ms on {own.device}"
        finally:
            await own.close()

    async def gemma():  # with the stream nobody asks it anything
        worker = PolicyWorker(settings["body_checkpoint"])
        try:
            began = time.monotonic()
            await worker.start()
            ready = time.monotonic()
            said = await worker.classify_user("Loopy, please stop moving.")
            return said == "hold", f"loaded in {ready - began:.0f} s, answered {str(said)[:60]} in {1000 * (time.monotonic() - ready):.0f} ms"
        finally:
            await worker.close()

    try:
        return await asyncio.gather(timed("eyes", eyes()), timed("ears, namer, quick words", hearing()), timed("line reader", reader()),
                                    *([timed("quick decision", deciding())] if DECIDES[0] in pinned(settings) else []),
                                    *([timed("Gemma", gemma())] if settings["body_motion"] == "plans" else []),
                                    return_exceptions=True)  # or a stop would not wait until the slowest of them has ended its worker
    finally:
        scene.close()


def plain(text):
    return re.findall(r"[a-z']+", text.lower())


async def check(settings, *, host=None, fake=False, parts=True, minutes=0., practice=False, tell=say, late=""):
    """Rows of what was looked at. All of them have to be true."""
    began, rows = time.monotonic(), []

    def add(row):
        rows.append(row)
        tell(f"{'ok ' if row['ok'] else 'NO '} {row['name']}: {row['detail']}" + (f" ({row['seconds']} s)" if "seconds" in row else ""))

    def broken(where, exc):  # a check that cannot look has not found it ready
        return dict(name=where, ok=False, detail=f"{type(exc).__name__}: {exc}"[:200])

    def look():
        found = []
        try:
            for row in local_rows(settings, fake=fake, minutes=minutes, practice=practice, late=late):
                found.append(row)
        except Exception as exc:
            found.append(broken("what comes after this", exc))
        return found

    for row in await asyncio.to_thread(look):
        add(row)
    if host:
        try:
            state = await asyncio.to_thread(robot_state, host) | dict(holding=await holding(host))
            good = state["motors"] == "disabled" and not state["holding"] and state["fold"] is None and state["held_by"] == "free"
            add(dict(name="the robot", ok=good, detail=json.dumps(state)))
        except Exception as exc:
            add(broken("the robot", exc))
    if parts and any(r["name"] == "memory" and r["ok"] for r in rows):
        try:
            for row in await answers(settings):
                add(row)
        except Exception as exc:
            add(broken("the workers", exc))
    elif parts:
        add(dict(name="the workers", ok=False, detail="not started, there is no memory for them"))
    good = all(r["ok"] for r in rows)
    tell(f"{'READY' if good else 'NOT READY'} after {time.monotonic() - began:.0f} s")
    return dict(ready=good, seconds=round(time.monotonic() - began, 1), rows=rows)


# The stand-ins of a rehearsal ---------------------------------------------------------------------

SEEDS = 20358, 20325  # two visits of three minutes from the gym's dev families, with talk, jokes, laughter, music, bangs and Loopy's own lines
ASK = struct.Struct("<10d")  # the scene's second, then the head's pose


def scene_part(seeds):
    """In the Linux machine, where the gym's rooms and people are: a visit as seen from wherever the head is, and its sound."""
    import cv2
    from body_gym.v70 import situation, soundscape, stage

    catalog, library = situation.load_catalog(), soundscape.Library()
    visits = [situation.long_visit("dev", seed, catalog) for seed in seeds]
    stages, sounds = [stage.Stage(v, size=(640, 360)) for v in visits], [soundscape.render(v, library) for v in visits]
    room, own = (np.concatenate([getattr(s, k) for s in sounds]).astype("<i2").tobytes() for k in ("room", "own"))
    path = np.array([row[:4] for row in visits[0].actors[0].path], float)
    lines = [dict(t=n * v.seconds + s.t, end=n * v.seconds + s.t + (s.words[-1][2] if s.words else 1.5), who=s.who, text=s.text)
             for n, v in enumerate(visits) for s in v.speech]
    each = visits[0].seconds
    out = sys.stdout.buffer
    out.write(json.dumps(dict(seconds=each * len(visits), lines=lines, room=len(room), own=len(own),
                              bearing=float(np.median(path[:, 1])), distance=float(np.median(path[:, 3])))).encode() + b"\n" + room + own)
    out.flush()
    while len(ask := sys.stdin.buffer.read(ASK.size)) == ASK.size:
        t, *pose = ASK.unpack(ask)
        n = min(int(t // each), len(visits) - 1)
        picture = stages[n].picture(min(t - n * each, each - .1), np.array([pose]))
        data = cv2.imencode(".jpg", picture[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        out.write(struct.pack("<I", len(data)) + data)
        out.flush()


def gym_there():
    """Whether the Linux machine and in it the gym's rooms and people can be reached. They are not in the public downloads."""
    orb = ["orb", "-m", "dev"] if sys.platform == "darwin" else []
    try:
        return subprocess.run([*orb, "bash", "-c", f"test -r {GUEST}"], capture_output=True, stdin=subprocess.DEVNULL, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Scene:
    """The other end of ``scene_part``."""

    def __init__(self, seeds=SEEDS):
        inside = str(ROOT).removeprefix(str(Path.home() / "OrbStack/dev"))
        run = (f". {GUEST}; export PYTHONPATH=$S/overlay:{inside}:{inside}/src:{inside}/research/body-gym; "
               f"exec $PY {inside}/tools/robot/preflight.py _scene {' '.join(map(str, seeds))}")
        orb = ["orb", "-m", "dev"] if sys.platform == "darwin" else []
        self.process = subprocess.Popen([*orb, "bash", "-c", run], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.lock = threading.Lock()
        self.head = json.loads(self.process.stdout.readline())
        self.room, self.own = (self.process.stdout.read(self.head[k]) for k in ("room", "own"))

    def picture(self, t, pose):
        """1280 by 720 as the robot's camera sends it, BGR."""
        import cv2
        with self.lock:
            self.process.stdin.write(ASK.pack(t, *pose))
            self.process.stdin.flush()
            data = self.process.stdout.read(struct.unpack("<I", self.process.stdout.read(4))[0])
        return cv2.resize(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), (1280, 720))

    def close(self):
        with contextlib.suppress(OSError):
            self.process.stdin.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(5)
        self.process.kill()


class Film:
    """The wireless robot's camera, looking at the scene from where the head is, 0.4 s late."""

    def __init__(self, scene):
        from reachy_mini.media.camera_constants import (
            CameraResolution,
            ReachyMiniWirelessCamSpecs,
        )
        from reachy_mini.media.camera_utils import scale_intrinsics

        self.scene, self.mini, self.origin, self.over = scene, None, None, False
        self.camera_specs = ReachyMiniWirelessCamSpecs()
        self.resolution, self.D = (1280, 720), np.zeros(5)
        self.K = scale_intrinsics(self.camera_specs.K, (3840, 2592), self.resolution, CameraResolution.R1280x720at30fps.value[3])
        self.made = deque(maxlen=30)
        threading.Thread(target=self._shoot, daemon=True).start()

    def _shoot(self):
        from loopy.motion.motion import pose_from_measurement
        while not self.over:
            began = time.monotonic()
            if self.mini is not None:
                with contextlib.suppress(Exception):  # no pose while the robot is away, so no picture either
                    joints, antennas = self.mini.get_current_joint_positions()
                    pose = pose_from_measurement(self.mini.get_current_head_pose(), dict(body_yaw=joints[0], antennas_position=list(antennas)))
                    from dataclasses import astuple
                    self.made.append((began, self.scene.picture(began - self.origin if self.origin else 0., astuple(pose))))
            time.sleep(max(.005, 1 / 15 - (time.monotonic() - began)))

    def get_frame(self):
        until, found = time.monotonic() + .02, None
        while found is None and time.monotonic() < until:
            while self.made and self.made[0][0] + LATE_S <= time.monotonic():
                found = self.made.popleft()[1]
            time.sleep(.002)
        return found

    def close(self):
        self.over = True


def app_part(argv):
    """The recorded app as Play starts it, unchanged but for its robot's camera, microphone and speaker and the far end of its conversation."""
    import runpy
    import wave

    import reachy_mini
    import reachy_mini.media.media_manager as media

    from loopy.behavior import wake
    from loopy.devices import sim_audio
    from loopy.motion import stream_body
    from loopy.providers import gpt_media, live1
    from loopy.runtime import app, senses

    sim = Path(os.environ["LOOPY_REHEARSAL"])
    (sim / "audio/mic").mkdir(parents=True, exist_ok=True)
    if gym_there():
        scene = Scene()
    else:
        from tools.robot.drawn_room import DrawnScene
        scene = DrawnScene()
    film = Film(scene)
    (sim / "script.json").write_text(json.dumps(scene.head))
    (sim / "own.pcm").write_bytes(scene.own)
    with wave.open(str(sim / "room.part"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(2 * round(SOUND_LATE_S * 16000)) + scene.room)
    turn = np.radians(scene.head["bearing"])
    place = [scene.head["distance"] * float(np.cos(turn)), scene.head["distance"] * float(np.sin(turn)), 0.]
    (sim / "audio/mic/room.json").write_text(json.dumps(dict(frame="neutral_head", speaker_position_m=place)))
    voice = subprocess.Popen([sys.executable, str(HERE), "_voice", str(sim)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    class Media(media.MediaManager):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            self.camera = film

        def get_frame(self):
            return film.get_frame()

    class Room(sim_audio.SimAudio):
        def __init__(self, folder):
            super().__init__(sim / f"audio-{os.getpid()}" if (folder / "speaker.wav").exists() else folder)  # a second app of the same rehearsal
            self.start_recording()
            self.start_playing()

    class Kore(live1.Live1Peer):
        """The far end of a talk with Gemini Live 1, in this process: captions, function calls and sound when they come. No cloud."""
        async def start(self, settings):
            if film.origin is None:
                film.origin = time.monotonic()
                os.replace(sim / "room.part", sim / "audio/mic/room.wav")
            self.events = iter(rehearsal_events(scene.head["lines"]))

        async def send(self, data):
            for result in data.get("toolResponse", {}).get("functionResponses", []):
                with (sim / "conversation.jsonl").open("a") as out:
                    print(json.dumps(dict(t=time.monotonic() - film.origin, result=result["response"])), file=out)

        async def recv(self):
            for at, event in self.events:
                wait = film.origin + at - time.monotonic()
                if wait >= -1:
                    await asyncio.sleep(max(0., wait))
                    return event
            await asyncio.Future()

        async def audio(self):
            from scipy.signal import resample_poly
            pcm = resample_poly(np.frombuffer(scene.own, "<i2").astype(float), 3, 2).clip(-32768, 32767).astype("<i2").tobytes()
            tick = time.monotonic()
            while True:
                await asyncio.sleep(max(0., tick - time.monotonic()))
                at = max(0, 2 * round((tick - film.origin) * 24000))
                yield pcm[at:at + 960].ljust(960, b"\0")
                tick = max(tick + .02, time.monotonic())

    live1.Live1Peer = Kore

    class Peer(gpt_media.LivePeer):
        async def exchange(self, session, sdp):
            def ask():
                voice.stdin.write(json.dumps(dict(session=session, sdp=sdp, origin=film.origin or time.monotonic())) + "\n")
                voice.stdin.flush()
                return json.loads(voice.stdout.readline())["sdp"]
            if film.origin is None:  # the visit begins when Loopy is awake
                film.origin = time.monotonic()
                os.replace(sim / "room.part", sim / "audio/mic/room.wav")
            return await asyncio.to_thread(ask)

    connected, opened, built = app.run_connected, senses.open_senses, reachy_mini.ReachyMini.__init__

    async def run_connected(args):
        args.sim_audio_dir = sim / "audio"
        return await connected(args)

    @contextlib.asynccontextmanager
    async def open_senses(**options):
        async def note(found):
            eyes, ears = found["eyes"], found["ears"]
            there = {"ears": ears, "namer": ears.namer, "quick words": found["words"], "line reader": found["mind"].reader}
            with (sim / "senses.jsonl").open("w") as f:
                while True:
                    names = sorted(ears.namer.took) if ears.namer else []
                    f.write(json.dumps(dict(
                        t=time.monotonic(), scene=film.origin, eyes=eyes.status(), namer_ms=dict(p50=names[len(names) // 2], worst=names[-1]) if names else None,
                        fault={"eyes": eyes.status()["fault"]} | {name: one.fault for name, one in there.items() if one})) + "\n")
                    f.flush()
                    await asyncio.sleep(.25)

        async with opened(**options) as found:
            noting = asyncio.create_task(note(found))
            try:
                yield found
            finally:
                noting.cancel()

    def build(mini, *args, **options):
        built(mini, *args, **options)
        film.mini = mini

    feed, tick = wake.LivekitDetector.feed, stream_body.StreamBody._tick

    def fed(detector, samples):
        """Somebody says her name when the rehearsal asks for it."""
        score = feed(detector, samples)
        if not (sim / "hey-loopy").exists():
            return score
        (sim / "hey-loopy").unlink()
        return 1.

    def ticked(body, *args):
        """And the new body fails until it gives up."""
        if body.broken is None and body.fault is None and time.monotonic() >= body.rest_until and (sim / "body-gives-up").exists():
            raise RuntimeError("as the rehearsal has asked")
        return tick(body, *args)

    wake.LivekitDetector.feed, stream_body.StreamBody._tick = fed, ticked
    media.MediaManager, sim_audio.SimAudio, gpt_media.LivePeer = Media, Room, Peer
    app.run_connected, senses.open_senses, reachy_mini.ReachyMini.__init__ = run_connected, open_senses, build
    sys.argv = argv
    sys.path.insert(0, str(Path(argv[0]).resolve().parent))
    try:
        runpy.run_path(argv[0], run_name="__main__")
    finally:
        voice.stdin.close()
        film.close()
        scene.close()


REQUESTS = (  # when, what the visitor says, and the call that the cloud makes of it
    (24, "Loopy, nod twice.", "move", dict(movement="nod", cycles=2)),
    (48, "Dance until I say stop.", "perform", dict(steps=[dict(skill="groove", until="stop")])),
    (62, "Stop.", "body_action", dict(action="stop")),
    (72, "You can move again.", "body_action", dict(action="release")),
    (96, "Peek at me and then look innocent.", "perform", dict(steps=[dict(skill="peek", target="speaker"), dict(skill="side_eye", target="speaker")])),
)


def rehearsal_events(lines):
    for at, row, call in sorted(
        [(t, None, fields) for t, *fields in REQUESTS] +
        [(line["t"] if line["who"] == "loopy" else line["end"] + 1.15, line, None) for line in lines],
        key=lambda event: event[0],
    ):
        if row:
            key = "outputTranscription" if row["who"] == "loopy" else "inputTranscription"
            yield at, {"serverContent": {key: {"text": row["text"]}, "interactionStatus": "IDLE"}}
        else:
            text, name, args = call
            yield at, {"serverContent": {"inputTranscription": {"text": text}}}
            yield at, {"toolCall": {"functionCalls": [dict(name=name, args=args, id=f"trial-{at}")]}}
            yield at + .2, {"serverContent": {"interactionStatus": "IDLE", "turnComplete": True}}


def voice_part(sim):
    """The far end of the conversation, over real WebRTC on this computer: late captions, Loopy's lines and a few calls. No cloud."""
    import aiortc
    from aiortc.mediastreams import MediaStreamError

    from loopy.providers.gpt_media import MicrophoneTrack

    script, own = json.loads((sim / "script.json").read_text())["lines"], (sim / "own.pcm").read_bytes()
    said = (sim / "conversation.jsonl").open("a")

    async def answer(ask):
        pc, born, number, readers = aiortc.RTCPeerConnection(aiortc.RTCConfiguration(iceServers=[])), time.monotonic(), 0, []

        def pull(size):
            at = 2 * round((time.monotonic() - ask["origin"]) * 16000)
            return own[at: at + size] if 0 <= at < len(own) else b""

        async def drain(track):
            with contextlib.suppress(MediaStreamError):
                while True:
                    await track.recv()

        @pc.on("track")
        def track(incoming):
            readers.append(asyncio.create_task(drain(incoming)))

        @pc.on("datachannel")
        def opened(channel):
            def emit(kind, **fields):
                nonlocal number
                number += 1
                if channel.readyState == "open":
                    channel.send(json.dumps(dict(type=kind, event_id=str(number), **fields)))

            def caption(role, text, seconds):
                end = round((time.monotonic() - born) * 1000)
                emit(f"session.{role}_transcript.delta", delta=text, start_ms=max(0, end - round(1000 * seconds)), end_ms=end)
                return end

            @channel.on("message")
            def message(raw):
                value = json.loads(raw)
                if value["type"].startswith("response."):
                    if value["type"] == "response.item.create":
                        said.write(json.dumps(dict(t=time.monotonic() - ask["origin"], result=value["item"].get("output"))) + "\n")
                        said.flush()
                    return
                emit("session." + value["type"].removeprefix("session.") + "ed", client_event_id=value["event_id"])

            async def play():
                asks = [(at, None, call) for at, *call in REQUESTS]
                lines = [(row["t"] if row["who"] == "loopy" else row["end"] + 1.15, row, None) for row in script]
                for at, row, call in sorted(asks + lines, key=lambda r: r[0]):
                    wait = ask["origin"] + at - time.monotonic()
                    if wait < -1:
                        continue  # before this connection
                    await asyncio.sleep(max(0., wait))
                    if row:
                        caption("output" if row["who"] == "loopy" else "input", row["text"], .9 * (row["end"] - row["t"]))
                        continue
                    words, name, args = call
                    end, ident = caption("input", words, .6), f"r{at}"
                    emit("session.delegation.created", delegation=dict(id=ident, target="responses", response_id=ident), offset_ms=end)
                    emit("response.event", delegation_id=ident, event=dict(type="response.output_item.done", item=dict(
                        type="function_call", call_id="c" + ident, name=name, arguments=json.dumps(args))))
                    said.write(json.dumps(dict(t=at, asked=words, call=name)) + "\n")
                    said.flush()

            emit("session.started", session=ask["session"])
            readers.append(asyncio.create_task(play()))

        await pc.setRemoteDescription(aiortc.RTCSessionDescription(ask["sdp"], "offer"))
        pc.addTrack(MicrophoneTrack(pull))
        await pc.setLocalDescription(await pc.createAnswer())
        print(json.dumps(dict(sdp=pc.localDescription.sdp)), flush=True)
        return pc, readers

    async def serve():
        open_ = []
        while line := await asyncio.to_thread(sys.stdin.readline):
            open_.append(await answer(json.loads(line)))
        for pc, readers in open_:
            for reader in readers:
                reader.cancel()
            await pc.close()

    asyncio.run(serve())


def robot_part(port):
    """A stand-in for the robot: the SDK's own daemon without motors. It says that it is the wireless one, answers for nine motors, follows
    a target a tenth of a second late and starts with its motors off, tucked. It is not announced on the network."""
    import uvicorn
    from reachy_mini.daemon.app import main as daemon
    from reachy_mini.daemon.backend.mockup_sim import backend as mockup
    from reachy_mini.io.protocol import MotorControlMode, RobotBackendStatus
    from reachy_mini.utils import hardware_id

    from tools.diagnostics.reachy_motor_readings import crc

    class Body(mockup.MockupSimBackend):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            self._motor_control_mode = MotorControlMode.Disabled

        def set_motor_control_mode(self, mode):
            if mode != MotorControlMode.Disabled:  # as the real one does, so that nothing jumps
                self.target_head_joint_positions, self.target_antenna_joint_positions = self._head_joint_positions.copy(), self._antenna_joint_positions.copy()
                self.target_head_pose, self.ik_required = None, False
            self._motor_control_mode = mode

        def __setattr__(self, name, value):
            now = self.__dict__.get(name)
            if name in ("_head_joint_positions", "_antenna_joint_positions") and now is not None:
                value = now + (value - now) * .18 if self._motor_control_mode == MotorControlMode.Enabled else now
            super().__setattr__(name, value)

        def get_status(self):
            return RobotBackendStatus(ready=True, motor_control_mode=self._motor_control_mode, last_alive=time.time(), control_loop_stats={})

        def write_raw_packet(self, packet):
            motor, (address, length) = packet[4], struct.unpack("<HH", packet[8:12])
            table = bytearray(147)
            table[0:2] = struct.pack("<H", 1190 if motor in (17, 18) else 1200)
            table[64] = self._motor_control_mode == MotorControlMode.Enabled
            data = b"\xff\xff\xfd\x00" + bytes([motor]) + struct.pack("<H", length + 4) + b"\x55\x00" + bytes(table[address: address + length])
            return data + struct.pack("<H", crc(data))

    class Unannounced:
        def __init__(self, *_, **__):
            pass

        register = unregister = update_name = lambda self, *_: None

    mockup.MockupSimBackend = Body
    import reachy_mini.daemon.daemon as inner
    if hasattr(inner, "MockupSimBackend"):
        inner.MockupSimBackend = Body
    hardware_id.get_hardware_id = lambda: HARDWARE
    daemon.MdnsServiceRegistration = Unannounced
    app = daemon.create_app(daemon.Args(mockup_sim=True, no_media=True, wake_up_on_start=False, goto_sleep_on_stop=False, dataset_update_interval_hours=0))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


async def gets_up(run, *, tell=say):
    """In a rehearsal: how long it takes from bed, once by voice and once by command. In between she goes back to it as after an End."""
    async def until(ready, limit=60.):
        at = time.monotonic()
        while not ready(state := await run.status() or {}):
            if time.monotonic() - at > limit:
                raise RuntimeError(f"she did not get up, {state.get('state')}, body {(state.get('body') or {}).get('state')}, {trouble(state)[0] or state.get('notice')}")
            await asyncio.sleep(.05)

    took = {}
    for how in ("by voice", "by command"):
        at = time.monotonic()
        if how == "by voice":
            (run.root / "sim/hey-loopy").touch()
        else:
            await run.manager.hardware(dict(id=f"bed-{time.time():.0f}", action="release_all"))  # tucked, and the motors off
            state, at = await run.status(), time.monotonic()
            took["in bed again"] = dict(state=state["state"], motors_held=[m["name"] for m in state["hardware"]["motors"] if m["torque"]])
            up = asyncio.create_task(get_up())  # as from another terminal
        await until(lambda s: (s.get("body") or {}).get("state") == "waking")
        rises = time.monotonic() - at
        await until(lambda s: (s.get("body") or {}).get("state") == "awake" and s.get("state") == "engaged")
        took[how] = dict(rises_after_s=round(rises, 1), up_and_talking_after_s=round(time.monotonic() - at, 1))
    await up
    tell(f"From bed: {took}")
    return took


async def get_up():
    """``--wake``: Play's own way up for the run that lies in bed. If she cannot, that run's launcher sees to her End."""
    root = current()
    state = root and await (run := Run(root)).status()
    if not state or state.get("desired_awake"):
        say("No run of launch.sh lies in bed" if not state else "She is up already")
        return 1
    began = time.monotonic()
    result = await run.manager.play()
    say(f"{result} after {time.monotonic() - began:.1f} s")
    return 0


async def nap(run):
    """To sleep by command and awake again, which closes the conversation and opens another."""
    from loopy.runtime.session import basic_control

    took = {}
    for order, state in (("sleep", "asleep"), ("wake", "engaged")):
        at = time.monotonic()
        answer = await basic_control(run.manager.config, order, f"{order}-{at:.0f}")
        while time.monotonic() - at < 40:
            now = await run.status()
            if now and now["state"] == state and (now.get("body") or {}).get("state") == dict(asleep="asleep", engaged="awake")[state]:
                took[order + "_s"] = round(time.monotonic() - at, 1)
                break
            await asyncio.sleep(.25)
        else:
            return took | {order: answer, "state": now and now["state"], "trouble": trouble(now)[0]}
    return took


async def rehearse(run, seconds, stop, *, kills=True, tell=print):
    """What the rehearsal does while Play runs: watch, take every worker away once, and then the robot for some seconds."""
    spans, lost = {}, {}
    begin = time.monotonic() + 5
    why = await watch(run, seconds + 5, stop, tell=tell)
    spans["undisturbed"] = begin, time.monotonic()
    ours = family(processes(), os.getpid())
    gb = memory(ours)
    use = {name: round(sum(gb.get(p, 0) for p, (*_, c) in ours.items() if mark in c), 2) for name, mark in WORKERS.items()}
    app = [p for p, (*_, c) in ours.items() if "app-trace" in c and "bash" not in c and "tee" not in c]
    use |= {"app": round(sum(gb.get(p, 0) for p in app), 2), "all of it": round(sum(gb.values()), 2), "free on the Mac": round(free_gb(), 1)}
    if why != "time is up":
        return why, spans, lost, use
    if kills:
        def running(mark):
            return [p for p, (*_, c) in family(processes(), os.getpid()).items() if mark in c and "bash -c" not in c]

        for name, mark in WORKERS.items():
            if stop.is_set():
                break
            pids = running(mark)
            if not pids:
                lost[name] = "was not running"
                continue
            at, back, limit = time.monotonic(), None, 35
            for pid in pids:
                os.kill(pid, signal.SIGKILL)
            while time.monotonic() - at < limit and not stop.is_set():
                await asyncio.sleep(.25)
                if back is None and set(running(mark)) - set(pids):
                    back = round(time.monotonic() - at, 1)
                    limit = min(limit, back + 6)
            spans["without " + name] = at, time.monotonic()
            state = await run.status()
            lost[name] = dict(process_back_s=back, state=state and state["state"], trouble=trouble(state)[0])
            told = [(r["t"] - at, r["fault"][name]) for r in rows_of(run.root / "sim/senses.jsonl") if r["t"] > at and name in r["fault"]]
            ill = next((t for t, fault in told if fault), None)
            if ill is not None:
                lost[name]["answers_again_s"] = next((round(t, 1) for t, fault in told if t > ill and not fault), None)
            tell(f"killed {name}: {lost[name]}")
            if state is None:
                return "the app is gone", spans, lost, use
        lost["a nap"] = await nap(run)
        tell(f"a nap: {lost['a nap']}")
        robot = run.facts["robot"]
        at = time.monotonic()
        os.kill(robot, signal.SIGSTOP)
        await asyncio.sleep(6)
        os.kill(robot, signal.SIGCONT)
        mended = None
        while time.monotonic() - at < 60 and mended is None:
            await asyncio.sleep(.5)
            state = await run.status()
            if time.monotonic() - at > 8 and state and not trouble(state)[0] and (state.get("capabilities") or {}).get("motion"):
                mended = round(time.monotonic() - at, 1)
        spans["robot away"] = at, time.monotonic()
        lost["robot, for 6 s"] = dict(moves_again_s=mended, state=state and state["state"], trouble=trouble(state)[0])
        tell(f"robot away: {lost['robot, for 6 s']}")
    return why, spans, lost, use


# What launch.sh asks for --------------------------------------------------------------------------


def arguments():
    from tools.robot.looked import just_now

    p = argparse.ArgumentParser(prog="launch.sh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)  # launch.sh itself looks for the whole words
    do = p.add_mutually_exclusive_group()
    for name in ("check", "dry-run", "status", "wake", "end", "put-away", "recover"):
        do.add_argument("--" + name, action="store_true")
    p.add_argument("--robot", help=f"has to be {ROBOT}")
    p.add_argument("--yes-the-robot-is-clear", type=just_now, metavar="HH:MM", dest="clear", help="when somebody looked, just now: nothing stands within reach of its head and ears")
    p.add_argument("--minutes", type=float, default=10., help="then it is put away. A minute awake costs 7 cents for her voice, and about 5 for everything with gemini-live-1. Without that and with the helper as it is by default a minute with requests in it comes to about a dollar, at the prices of 30 December 2026. See --helper, --helper-model and --helper-tier")
    p.add_argument("--late", type=typed_late, default="", metavar="HH:MM", help=f"until when she may be up, for this one run. "
                   f"Without it she is still from {HOURS[1]}:00, and with it never up after {LATEST[0]}:00, or after {LATEST[1]:02}:00 in the small hours")
    p.add_argument("--memory", choices=("off", "read", "on"), default="off", help="what she knows from before today. read: it comes to her mind when she sees somebody or is asked. "
                   "on: the talk is also kept on this Mac until she sleeps. Then it goes to a large OpenAI model, which costs money and makes a few notes of it, and those go to her own "
                   "store at mem.store (LOOPY_MEMSTORE_TOKEN). tools/robot/book.sh seed begins a book. Ask everybody in the room first")
    p.add_argument("--album", choices=("off", "on"), default="off", help="she takes a picture when somebody asks for one, or says yes to her. With --memory. The pictures lie on this Mac, and loopy album shows them. "
                   "In the night they also go to her own store, if she has a key for one, but for what was told in confidence. Ask everybody in the room first")
    p.add_argument("--history", choices=("off", "on"), default="off", help="asked for what somebody said on another day, she finds the exact words, for those who were there. All recordings of this tool on this Mac are searchable then, and this talk as well. "
                   "The lines that she finds go to OpenAI's voice, which says them. loopy history setup and loopy history build once before. With --memory. Ask everybody in the room first")
    p.add_argument("--curious", choices=("off", "reads", "on"), default="off", help="she reads a little while she daydreams and wonders about things. on: she asks somebody something in a real pause, once or twice in a session. "
                   "The last lines of the talk go to OpenAI for it, without the names that she knows. With --memory. At most 12 cents a day")
    p.add_argument("--own-pictures", choices=("off", "on"), default="off", help="she also takes one when she wants it herself, four in a session at most, asks nobody and says so just before. With --album. Ask everybody in the room first")
    p.add_argument("--places", choices=("off", "read", "on"), default="off", help="what she knows of her home. read: from the pictures of other visits that are on this Mac, and this visit's in memory only. on: this visit's are kept, too, "
                   "with everybody painted over as far as two small networks find them. When somebody asks her where something is, and never for a wish of her own, those of two or three visits go to OpenAI. Ask everybody in the room first")
    p.add_argument("--asleep", action="store_true", help='load everything and leave her in bed until "Hey Loopy" or --wake. --minutes count from then')
    p.add_argument("--plans", action="store_true", help="the owner's present body in this tree, to compare")
    p.add_argument("--character", choices=("classic", "new"), default="classic", help="who Loopy is, for comparison")
    p.add_argument("--live-model", choices=("gpt-live-1.2", "gemini-live-1"), default="gpt-live-1.2", help="whose voice she has. gemini-live-1 is Google's, with Kore. Google then gets all that is said near her, a picture of her camera about once a "
                   "second, the names that she knows and what is read to her from her book. It needs LOOPY_ER_PAID_TIER=1, because Google may use all that on a free tier, and GEMINI_API_KEY. OpenAI still gets what the other switches send there. "
                   "Her book is only read: --memory off or read. Ask everybody in the room first")
    p.add_argument("--thinking-level", choices=("MINIMAL", "LOW", "MEDIUM", "HIGH"), default="MINIMAL", help="with gemini-live-1: how much she thinks before she answers. Only with MINIMAL she moves without a word about it and waits for her book")
    p.add_argument("--proactive-video", choices=("on", "off"), default="off", help="with gemini-live-1: whether she may speak up by herself about what she sees. With off Google gets the pictures all the same")
    p.add_argument("--vad-silence-ms", type=int, help="with gemini-live-1: after how long a silence somebody has finished, in ms, from 100 to 3000. 0 leaves it to Google")
    p.add_argument("--voice", default="marin", help="another of GPT-Live's voices, or one that you have designed yourself, by the name of its file in ~/.local/share/loopy/live-voices. gemini-live-1 has Kore")
    p.add_argument("--mouth", choices=("clean", "cheeky"), default="clean", help="cheeky: the new character swears now and then, in fun. Nothing takes a word out when a child or a guest is there, so ask everybody first")
    p.add_argument("--place", default="auto", help="the town Loopy is in. auto: as people have said, else as the network's address has it. off: she doesn't know")
    p.add_argument("--reserve-ms", type=int, default=800, help="how much of her voice is kept ahead against gaps (200 to 2000). Every answer is heard so much later. After a gap in a word it grows by itself, up to 800")
    p.add_argument("--hats", choices=("off", "mac"), default="off", help="listen for the sensor in her hat over this Mac's Bluetooth. loopy hats learns it before")
    p.add_argument("--body-sounds", choices=("off", "on"), default="off", help="she can be heard to sneeze, yawn, snore, hiccup, sigh, whistle and clear her throat, seldom, and when somebody asks for it. "
                   "The sounds are not supplied (assets/sound/README.md), and without them she moves in silence")
    p.add_argument("--chest", choices=("off", "on"), default="off", help="the small screen on her chest: what somebody dictates, a word to guess, and that she's not in while she sleeps. "
                   "Everybody in the room can read it, and her voice at OpenAI is told. You need the screen for it (docs/operation.md), and loopy chest --at learns where it is")
    p.add_argument("--draws", choices=("off", "on"), default="off", help="she draws on that screen, when somebody asks her to or because she likes to. OpenAI gets a sentence for it, and a picture of her camera if it is somebody or something before her. "
                   "About 7 cents each. With --chest")
    p.add_argument("--keeps-looking", choices=("auto", "off", "on"), default="auto", help="what somebody asks her to look at she goes on looking at until they release her. auto: on with her new body, off with --plans. "
                   "Robotics ER gets a picture now and then to look for what is lost. Without LOOPY_ER_PAID_TIER=1 only a view or a direction counts, and nothing is sent")
    p.add_argument("--deep-thought", choices=("off", "on"), default="off", help="what deserves more than a quick line she goes quiet over, and a stronger model at OpenAI thinks it through for her, with the last minutes of the talk. About three cents each time, and ten dollars at most in one run")
    p.add_argument("--patience", choices=("off", "some", "on"), default="off", help="the beginning of a reply waits until they have finished, and is dropped unheard if they go on. on also hears a sentence that is still open. Without the quick words' model it does nothing")
    p.add_argument("--held", choices=("auto", "off", "log", "on"), default="auto", help="she knows by their words and the motion sensor in her head that somebody has her in their hands, and keeps her body still for them until she stands. auto: on with her new body, off with --plans. "
                   "log only writes down what she would have known")
    p.add_argument("--glide", choices=("off", "ways", "all", "one", "fall"), default="off", help="no creeping: slow ways of the head are rested out and gone in one go. all: her breath too. one: a long way never in two goes. fall: and down with a slow start and a quick end")
    p.add_argument("--feel", choices=("off", "shadow", "on"), default="off", help="with --decide: how she feels and why. shadow is only written down, on corrects the sulking of the body as well. "
                   "Google then also gets that somebody came in, that everybody has gone, that a song began or ended, and that it was quiet for a minute")
    p.add_argument("--inner", choices=("off", "write", "look"), default="off", help="with --decide: what she would like and does not say. write is only noted, with look she may look there. "
                   "In pauses the last minute of the talk goes to OpenAI for it, with names, about a cent each time")
    p.add_argument("--will", choices=("off", "on"), default="off", help="on: the helper behind her voice is her own, and in a quiet moment she wants things herself. Each of those is one more paid request to OpenAI. With --character new")
    p.add_argument("--helper", choices=("hosted", "own"), default="hosted", help="own: Loopy asks the model behind her voice herself, for a small part of the money. OpenAI then gets the last lines of the talk for it, a picture and always the name of whoever is speaking, if she knows it. On trial")
    p.add_argument("--helper-model", choices=("gpt-6.2-astra", "gpt-6.2-sol"), default="gpt-6.2-astra", help="who that model is. Sol costs a quarter of Astra")
    p.add_argument("--helper-tier", choices=("ultrafast", "priority", "default"), default="ultrafast", help="how fast it is asked to be. default costs a third, and its call comes a quarter of a second later. From 1 March 2027 ultrafast costs twice as much")
    p.add_argument("--decide", choices=("off", "shadow", "on"), default="off", help="shadow: a quick decision about every line is asked for and only written down. "
                   "on: it has a word in whom a line is for, and she looks at once where somebody plainly asks her to. With gemini any words will also do for lifting her, for showing her something and for ending the chest game. Off until you choose it, also with a paid key")
    p.add_argument("--decider", choices=("gemini", "own"), default="gemini", help="who decides. With gemini the last lines of the talk go to Google, with how many people are in view, where the voice comes from and "
                   "whether whoever speaks looks at her. The names of people she knows become letters, also of those who aren't there, and every other name goes along. It needs LOOPY_ER_PAID_TIER=1 and GEMINI_API_KEY. "
                   "Ask everybody in the room first. own is a small model in decide/own beside the line reader, which is not supplied. With it nothing leaves the Mac for that")
    p.add_argument("--bare", action="store_true", help="with --end: you have looked and she has no hat on, whatever the sensor in it says")
    p.add_argument("--partner", choices=("scripted", "explore", "objects", "interactive"), help="the Mac speaks, listens and, for objects, shows things itself")
    p.add_argument("--camera", action="store_true", help="with --partner: film Loopy with the MacBook")
    p.add_argument("--seconds", type=float, default=120., help="of the rehearsal before anything is taken away")
    p.add_argument("--trouble", choices=("motors", "app", "hang", "body"),
                   help="in the rehearsal, at its end: motors that go off by themselves, an app that dies or hangs, or a new body that gives up")
    p.add_argument("--no-kills", action="store_true", help="in the rehearsal: leave every worker alone")
    p.add_argument("--skip-parts", action="store_true", help="do not start the workers in the check, when that has just been done")
    return p


def refused(args):
    """Why a run that moves the robot may not start, before anything has been asked of anybody."""
    if args.vad_silence_ms is not None:
        if args.live_model != "gemini-live-1":
            return "--vad-silence-ms needs --live-model gemini-live-1"
        if args.vad_silence_ms != 0 and not 100 <= args.vad_silence_ms <= 3000:
            return "--vad-silence-ms is from 100 to 3000, or 0 for the server default"
    if args.live_model == "gemini-live-1" and args.memory == "on":
        return "With Gemini Live 1 her book is only read. Use --memory read"
    if args.check or args.dry_run or args.status or args.end:
        return None if args.robot in (None, ROBOT) else f"--robot has to be {ROBOT}"
    if not ROBOT or not HARDWARE or "configure-your-reachy" in (ROBOT, HARDWARE):
        return "Set LOOPY_HOST and LOOPY_HARDWARE_ID and pass the same --robot explicitly."
    if args.robot != ROBOT or not args.clear:
        return f"This moves the robot. It needs --robot {ROBOT} and --yes-the-robot-is-clear HH:MM"
    if not .5 <= args.minutes <= 60:
        return "--minutes is from 0.5 to 60"
    if args.memory == "on" and args.partner:
        return "What the Mac says as a visitor is not for her to remember. Use --memory read with --partner"
    if args.curious != "off" and (args.memory == "off" or args.partner):
        return "Her memory is asked before she wonders. --curious needs --memory read or on, and people instead of --partner"
    if args.history == "on" and args.memory == "off":
        return "Her memory asks for the words of other days, and knows who may hear them. --history on needs --memory read or on"
    if args.own_pictures == "on" and args.album == "off" or args.draws == "on" and args.chest == "off":
        return "Her own pictures need --album on, where they go, and her drawings --chest on"
    if args.album == "on" and (args.memory == "off" or args.partner):
        return "A picture is something that she remembers. --album on needs --memory read or on, and people instead of --partner"
    return None


def current():
    """The folder of the run that has not ended yet, if any."""
    with contextlib.suppress(OSError):
        root = Path((DAY / "current").read_text())
        if (root / "run.json").exists():
            return root


def claim(root):
    (DAY / "current").write_text(str(root))


@contextlib.contextmanager
def one_at_a_time():
    """Whether nobody else on this Mac is at work with this tool. It ends by itself with whoever has it."""
    DAY.mkdir(parents=True, exist_ok=True)
    with (DAY / "one-at-a-time").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def new_root(label, base):
    return base / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{label}"


def visit_root(args):
    """A talk with Gemini Live 1 never gets into her history, also if that is built anew one day. So its folder has a name that the building passes over."""
    if args.dry_run:
        return new_root("v70-rehearsal", DAY)
    label = "v70-kore" if args.live_model == "gemini-live-1" else "v70-day"
    return new_root(label, Path.home() / "loopy-data/sessions")


def teller(root):
    def tell(text):
        with contextlib.suppress(OSError), (root / "runner.log").open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {text}\n")
        say(text)
    return tell


async def wind_up(run, report, *, tell=say, settled=lambda: None):
    """After the End: ask the motors themselves, then tidy up. Whatever goes wrong with the tidying hides nothing of what the motors said."""
    ended, host, hold = report["end"], run.facts["host"], None
    for _ in range(3):
        try:
            report["robot_after"], hold = await asyncio.to_thread(robot_state, host), await holding(host)
            break
        except Exception as exc:
            report["robot_after"] = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(2)
    report["still_holding"] = hold
    off = report["motors_off"] = not hold if hold is not None else ended.get("torque") == "disabled"
    if ended["stopped"] and not off:
        tell(f"LOOPY'S MOTORS ARE NOT KNOWN TO BE OFF ({report['robot_after'] if hold is None else ', '.join(hold)}). Look at it, clear its way, "
             f"then: launch.sh --put-away --robot {ROBOT} --yes-the-robot-is-clear and the time")
    elif not ended["stopped"]:
        tell("Motors that hold now: " + ("unknown" if hold is None else ", ".join(hold) or "none. Its head may hang"))
    if ended["stopped"] and "preflight.py _robot" in processes().get(run.facts.get("robot"), ("", "", ""))[2]:
        with contextlib.suppress(ProcessLookupError):
            os.kill(run.facts["robot"], signal.SIGKILL)  # the stand-in of a rehearsal
    for step in (lambda: report.update(numbers=summary(run.folder, report.pop("spans", None))), lambda: run.close(ended), lambda: report.update(settled() or {}),
                 lambda: (text := heard_as_text((report.get("numbers") or {}).get("heard"))) and tell(text)):
        try:
            step()
        except Exception as exc:
            report.setdefault("untidy", []).append(f"{type(exc).__name__}: {exc}")
    (run.root / "report.json").write_text(json.dumps(report, indent=1, default=str))
    if ended["stopped"]:
        (DAY / "current").unlink(missing_ok=True)
    tell(f"{report.get('why')}. End: {ended}. Motors off: {off}. Left running: {report.get('left_running')}. Report: {run.root / 'report.json'}")
    return ended["stopped"] and off and not report.get("left_running")


async def main(args):
    if (why := refused(args)):
        say(why)
        return 2
    if args.status or args.end:
        return await look_or_end(args)
    if args.wake:
        return await get_up()
    with one_at_a_time() as alone:
        if not alone:
            say("Another launch.sh is at work on this Mac. launch.sh --status tells of it, launch.sh --end ends it")
            return 2
        if args.recover or args.put_away:
            return await put_away(args)
        if (open_ := current()) and not args.check:
            say(f"{open_} has not ended. launch.sh --end first")
            return 2
        return await launch(args)


async def launch(args):
    """The check, and after it the rehearsal or the run."""
    if not args.dry_run:  # which asks nobody
        lend_billing()
    try:
        settings = choose("plans" if args.plans else "stream", fake=args.dry_run, live_model=args.live_model, thinking_level=args.thinking_level, proactive_video=args.proactive_video, vad_silence_ms=args.vad_silence_ms, character=args.character, place=args.place, reserve_ms=args.reserve_ms, hats=args.hats,
                          asleep=args.asleep, decide=args.decide, decider=args.decider, mouth=args.mouth, voice=args.voice, will=args.will, helper=args.helper, helper_model=args.helper_model, helper_tier=args.helper_tier, feel=args.feel, inner=args.inner, glide=args.glide, body_sounds=args.body_sounds, keeps_looking=args.keeps_looking, held=args.held, patience=args.patience)
    except ValueError as why:  # such as --decide without LOOPY_ER_PAID_TIER=1, which needs a sentence and no traceback
        say(f"Nothing was started. {why}")
        return 2
    before, real = installed(), not (args.check or args.dry_run)
    stop, loop = asyncio.Event(), asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, stop.set)
    settings = remembering(settings, rehearsed(args.memory) if args.dry_run else args.memory, "off" if args.dry_run else args.album, "off" if args.dry_run else args.curious)
    unread = no_history() if args.history == "on" and not args.dry_run else ""
    settings = with_history(settings, "off" if args.dry_run or unread else args.history)
    if unread:
        say(f"SHE DOESN'T FIND THE WORDS OF OTHER DAYS in this run: {unread}")
    settings = at_home(settings, rehearsed(args.places) if args.dry_run else args.places)
    bare = no_chest() if args.chest == "on" and not args.dry_run else ""
    settings = with_chest(settings, "off" if args.dry_run or bare else args.chest)
    settings = with_thoughts(settings, "off" if args.dry_run else args.deep_thought)
    settings = by_herself(settings, args.own_pictures, args.draws)
    if bare:
        say(f"SHE WEARS NO SCREEN in this run: {bare}")
    keys = lend_keys(fake=args.dry_run, memory=settings["her_memory"], gemini=args.live_model == "gemini-live-1")
    say("Keys in the environment: " + ", ".join(keys))
    try:
        ready = await unless(stop, check(settings, host=None if args.dry_run else args.robot, fake=args.dry_run or args.check and not args.robot,
                                         parts=not (args.skip_parts or args.dry_run), minutes=args.minutes if real else 0., practice=args.dry_run, late=args.late))
    except Stopped:
        say("Stopped before anything was started")
        return 1
    if args.check:
        (DAY / "check.json").write_text(json.dumps(ready, indent=1))
    if args.check or not ready["ready"]:
        return 0 if ready["ready"] else 1

    if args.dry_run:
        os.environ.update(GIT_DIR=NOWHERE, XDG_RUNTIME_DIR=tempfile.mkdtemp(prefix="loopy-day-lock-"))
    run = Run(visit_root(args), settings)
    claim(run.root)
    tell, census = teller(run.root), Census()
    tell(f"Everything of this run is in {run.root}")
    # A Ctrl-C reaches whatever shares this terminal, so these have none. The Mac must not doze off under a Loopy that stands.
    guard = subprocess.Popen([sys.executable, "-u", str(HERE), "_guard", str(run.root)], start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    awake = subprocess.Popen(["caffeinate", "-ims", "-w", str(guard.pid)], start_new_session=True)
    census.start()
    report = dict(tree=run.facts["copy"], settings={k: settings[k] for k in ("body_motion", "live_model", "voice", "character", "mouth", "will", "helper", "helper_model", "helper_tier", "decide", "decider", "feel", "inner", "glide", "body_sounds", "keeps_looking", "held", "patience", "hats", "chest", "deep_thought", "draws", "her_memory", "history", "album", "curious", "own_pictures", "places", "playback_reserve_ms", "er", "line_reader", "quick_words", "quick_ears", "quick_pictures", "host")}, check=ready)
    if args.live_model == "gemini-live-1":
        report["settings"].update(thinking_level=args.thinking_level, proactive_video=args.proactive_video, vad_silence_ms=settings["vad_silence_ms"])

    def settled():
        for helper in (guard, awake):
            helper.terminate()
            helper.wait()
        return dict(installed_play_untouched=installed() == before) | (dict(
            started=sorted({brief(c) for c in census.seen.values()}),
            left_running={pid: brief(c) for pid, c in census.left().items()} | inside_left()) if report["end"]["stopped"] else {})

    try:
        if args.dry_run:
            await stand_in(run)
            async def act():
                if args.asleep:
                    report["got_up"] = await gets_up(run, tell=tell)
                why, spans, lost, use = await rehearse(run, args.seconds, stop, kills=not args.no_kills, tell=tell)
                report.update(lost=lost, memory_gb=use, spans=spans)
                return await go_wrong(run, args.trouble, stop, tell) if args.trouble else why
            report |= await session(run, stop, act, tell=tell, asleep=args.asleep)
            if args.trouble == "motors":  # which takes somebody who looks, and --recover
                report["end_then"], report["end"] = report["end"], await recover(run, tell=tell)
        elif args.partner:
            report |= await partner(run, args, stop, tell=tell)
        else:
            report |= await session(run, stop, lambda: from_bed(run, 60 * args.minutes, stop, tell=tell, late=args.late) if args.asleep else watch(run, 60 * args.minutes, stop, tell=tell), tell=tell, asleep=args.asleep)
    except Exception as exc:
        report["why"] = f"{type(exc).__name__}: {exc}"
    if args.partner:  # the visit had a session of its own in here
        run.manager.db.close()
        run = Run(run.root)
    if "end" not in report:
        report["end"] = await finish(run, tell=tell)
    tidy = await wind_up(run, report, tell=tell, settled=settled)
    if real and args.live_model != "gemini-live-1" and (settings["her_memory"] == "on" or settings["her_memory"] == "read" and to_be_forgotten()) and report.get("motors_off") and report["end"]["stopped"]:
        her_night(run.root, tell)
    if real and args.live_model != "gemini-live-1" and settings["history"] == "on" and report["end"]["stopped"]:
        her_history(run.root, tell)
    if args.dry_run and not args.trouble and report["why"] != "time is up" and not str(report["why"]).startswith("stopped"):
        tell(f"The practice did not go through. What the app said about it is in {run.root / 'backend.log'}")
        return 1
    return 0 if tidy else 3


def to_be_forgotten():
    """Whether her store has still to hear of something that she was asked to forget. She has said that it is on its way out, also in a visit of which nothing is kept."""
    from loopy.book.shelf import Shelf, place
    try:
        return any(row["state"] == "asked" for row in Shelf(place()).gone.values())
    except Exception:  # whatever has happened to those files
        return False


def her_night(root, tell):
    """She is in bed with her motors off, and what was said becomes what she will know. Nobody waits for it: it goes on beside whatever comes next, and if it breaks off
    the next night goes on from there."""
    from loopy.book.shelf import place
    with (root / "night.log").open("w") as log:
        subprocess.Popen(["caffeinate", "-i", sys.executable, "-u", "-m", "loopy.book", "night"], start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    tell(f"She goes through her day now, which takes a minute or two. What comes of it: {root / 'night.log'}, and tools/robot/book.sh morning")
    if (place() / "halt.json").exists():
        tell("SHE HAS STOPPED WRITING, since something in her memory was wrong when she was last asked. tools/robot/book.sh morning says what")


def her_history(root, tell):
    """The words and pictures of this visit join those of the others, beside whatever comes next. It asks nobody outside, and if it breaks off the next one takes this visit in as well."""
    with (root / "history.log").open("w") as log:
        subprocess.Popen(["caffeinate", "-i", "nice", "-n", "10", sys.executable, "-u", "-m", "loopy.history", "build"], start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    tell(f"What was said joins the talks of other days, in about half a minute: {root / 'history.log'}")


async def guard_part(root):
    """Beside every run and apart from it: if the launcher is killed, Loopy would play on with nobody to put it away. Then this does it."""
    from loopy.runtime.session import matches_process

    runner = json.loads((root / "run.json").read_text())["runner"]
    while matches_process(runner):
        await asyncio.sleep(2)
    with one_at_a_time() as alone:
        if not alone or current() != root:  # somebody has asked for its end already
            return
        run, tell = Run(root), teller(root)
        tell("The launcher is gone. Loopy is being put away")
        await wind_up(run, dict(why="the launcher was killed", end=await finish(run, tell=tell)), tell=tell)


async def go_wrong(run, trouble_, stop, tell):
    """Something that does not mend by itself, to see the way out."""
    if trouble_ == "motors":
        import urllib.request
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/api/motors/set_mode/disabled", method="POST"), timeout=3).read()
    elif trouble_ == "body":
        (run.root / "sim/body-gives-up").touch()
        await asyncio.sleep(12)  # three failures, and then she has to hold still while somebody moves before her
    else:
        os.kill(int((run.folder / "app.pid").read_text()), signal.SIGKILL if trouble_ == "app" else signal.SIGSTOP)
    return await watch(run, 60, stop, tell=tell)


async def stand_in(run):
    """Start the robot that is none, and make the manager start the app through ``app_part``."""
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", 8000)) == 0:
            raise RuntimeError("Something already answers on port 8000 of this Mac")
    robot = subprocess.Popen([sys.executable, str(HERE), "_robot", "8000"], stdout=(run.root / "robot.log").open("w"), stderr=subprocess.STDOUT,
                             start_new_session=True)
    run.facts["robot"] = robot.pid
    run.note.write_text(json.dumps(run.facts, indent=1))
    for _ in range(120):
        await asyncio.sleep(.25)
        with contextlib.suppress(Exception):
            await asyncio.to_thread(robot_state, "127.0.0.1")
            break
    else:
        robot.kill()
        raise RuntimeError("The stand-in for the robot did not start")
    sim, start = run.root / "sim", run.root / "python"
    sim.mkdir()
    start.write_text(f'#!/bin/sh\nfor a in "$@"; do\n  if [ "$a" = app-trace ]; then exec "{sys.executable}" -u "{HERE}" _app "$@"; fi\ndone\nexec "{sys.executable}" "$@"\n')
    start.chmod(0o700)
    run.rehearse()


async def partner(run, args, stop, *, tell=say):
    """The Mac as a visitor, with the voice, ears and screen of ``loopy check``. It ends the session itself, but asks only once."""
    from loopy.operator import partner as mac

    made = mac.SessionManager

    def manager(paths):
        new = made(paths)
        play = new.play
        new.play = lambda: begin(new, play, stop)
        return new

    mac.SessionManager = manager
    options = argparse.Namespace(mode=args.partner, camera=args.camera, seconds=round(min(420, 60 * args.minutes)))
    try:
        found = await unless(stop, mac.check(options, run.paths))
        report = dict(why="the visit is over", end=found.pop("end"), visit=found)
    except Exception as exc:
        tell(f"The visit was cut short. {type(exc).__name__}: {exc}")
        report = dict(why=f"{type(exc).__name__}: {exc}", end={})
    finally:
        mac.SessionManager = made
    if report["end"].get("torque") != "disabled":  # it was not asked for, did not go through, or came when the app was already gone
        mine = Run(run.root)
        report["end"] = await finish(mine, tell=tell)
        mine.manager.db.close()
    return report


async def look_or_end(args):
    from loopy.runtime.session import matches_process

    root = current()
    if root is None:
        say("No run of launch.sh is open")
        return 1
    if args.status:
        run = Run(root)
        state = await run.status()
        body, motors = (state or {}).get("body_controller") or {}, (state or {}).get("hardware") or {}
        say(json.dumps(dict(folder=str(root), app=state and state["state"], body=((state or {}).get("body") or {}).get("state"), trouble=trouble(state)[0], hat=(state or {}).get("hat"),
                            stream={k: v for k, v in (body.get("stream") or {}).items() if k in ("skill", "performing", "fit", "failures", "refresh_ms", "watching")},
                            motors_held=[m["name"] for m in motors.get("motors", ()) if m["torque"]], read_s_ago=motors.get("age_seconds")), indent=1, default=str))
        return 0
    if args.bare:
        from loopy.runtime import hats
        with contextlib.suppress(RuntimeError, OSError):  # an app that is gone needs no telling
            await Run(root).manager.hardware(dict(id=f"bare-{time.time():.0f}", action="bare_head"))
        hats.write("last.json", dict(on=False))
    runner = json.loads((root / "run.json").read_text())["runner"]
    if matches_process(runner):
        os.kill(runner["pid"], signal.SIGTERM)  # it ends its run and writes the report
        say("Asked it to end")
    while True:
        with one_at_a_time() as alone:
            if current() != root:
                break
            if alone:  # nobody is left who would do it
                run, tell = Run(root), teller(root)
                await wind_up(run, dict(why="ended from another terminal", end=await finish(run, tell=tell)), tell=tell)
                break
        await asyncio.sleep(.5)
    with contextlib.suppress(OSError, ValueError):
        report = json.loads((root / "report.json").read_text())
        say(f"{report['why']}. End: {report['end']}. Motors off: {report['motors_off']}")
        return 0 if report["end"]["stopped"] and report["motors_off"] else 3
    return 3


async def put_away(args):
    """Tuck a Loopy that somebody left standing. ``--recover`` is for the run whose End did not go through, ``--put-away`` for any other."""
    root = current()
    if args.recover and root is None or args.put_away and root is not None:
        say("No run is open. Use --put-away" if root is None else f"{root} has not ended. Use --end, then --recover")
        return 2
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # there is nothing left to stop. It is being put away
        asyncio.get_running_loop().add_signal_handler(sig, say, "It is being put away. Wait")
    state = await asyncio.to_thread(robot_state) | dict(holding=await holding())
    say(json.dumps(state))
    if args.recover:
        run, tell = Run(root), teller(root)
        ended = await (finish(run, tell=tell) if await run.status() is None else recover(run, tucked=state["tucked"], tell=tell))
        return 0 if await wind_up(run, dict(why="recovered", end=ended), tell=tell) else 3
    if not state["holding"]:
        say("Its motors are off already")
        return 0
    from loopy.runtime import hats
    if hats.read("last.json"):  # somebody has just looked, and she is not to be put away with a hat on
        hats.write("last.json", dict(on=False))
    lend_keys()
    run = Run(new_root("v70-put-away", Path.home() / "loopy-data/sessions"), choose("none"))
    claim(run.root)
    tell = teller(run.root)
    return 0 if await wind_up(run, dict(why="put away", end=await tuck_only(run, tell=tell)), tell=tell) else 3


def quiet():
    """Libraries talk a great deal on the Mac. What they say goes to a file, and what this tool says stays readable."""
    DAY.mkdir(parents=True, exist_ok=True)
    noise = os.open(DAY / "noise.log", os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    os.dup2(noise, 2)
    os.close(noise)


def lock_part():
    """For launch.sh in the Linux machine, which takes it: the file of the robot's own lock, made if need be."""
    from loopy.devices.devices import UNNAMED, open_lock, shared_lock_path
    if HARDWARE.strip() in UNNAMED:  # nobody who can name the robot would look at that one
        print("Nothing was started. Set LOOPY_HARDWARE_ID in the Linux machine too, or the robot's own lock has no name", file=sys.stderr)
        sys.exit(2)
    os.close(open_lock(lock := shared_lock_path(HARDWARE)))
    print(lock)


if __name__ == "__main__":
    part, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if part == "_copy":
        print(copy_tree(ROOT, Path(rest[0])))
    elif part == "_lock":
        lock_part()
    elif part == "_scene":
        scene_part([int(s) for s in rest])
    elif part == "_robot":
        robot_part(int(rest[0]))
    elif part == "_voice":
        voice_part(Path(rest[0]))
    elif part == "_guard":
        asyncio.run(guard_part(Path(rest[0])))
    elif part == "_app":
        app_part([a for a in rest if a != "-u"])
    else:
        chosen = arguments().parse_args()
        if not (chosen.status or chosen.end):
            quiet()
        try:
            raise SystemExit(asyncio.run(main(chosen)))
        except Exception:
            print(traceback.format_exc())
            raise SystemExit(4) from None

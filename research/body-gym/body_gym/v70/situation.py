"""Scene scripts for the gym: small building blocks combined freely, and families that share an opening and then part.

``generate(split, seed, catalog)`` returns the branches of one family. ``Event.text`` says which kind
of thing happened: the act of a spoken line (``good_news``, ``quoted_command``), the class of a sound,
or for ``nothing`` what it might be mistaken for. Actors are ``p1`` people, ``a1`` pets, ``o1`` objects
and ``v1`` voices out of sight. Bearings are positive to Loopy's left.

One family in eight is a longer visit, from ``VISITS``, in which somebody keeps nodding, tilting, swaying, leaning
and talking, for Loopy to keep company with. Their heads are turned by known amounts (``stage``). The other seven
are what the same seed gave before there were any.

``python -m body_gym.v70.situation OUT.json`` gathers every available asset into one catalog.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .contract import Actor, Directive, Event, Music, Situation, Sound, Speech, split_of
from .persona import SETTINGS

HOME = Path.home() / "loopy-gym"
CATALOG = Path(os.environ.get("LOOPY_V70_CATALOG", HOME / "scene/catalog-2.json"))  # the first one gave sealed laughs and applause to training
QUIET = 1 / 3  # least share of a scene in which nothing deserves a reaction, long songs excepted
NEVER = 1e9
MOST_PEOPLE = 5
MOVES = frozenset({"nod", "shake", "tilt_left", "tilt_right", "sway", "lean_in", "lean_back", "follow", "spin_left", "spin_right", "chair"})  # left and right as Loopy sees them
VISIT = 1 / 8  # share of families that are visits
WAIST = 0.50  # metres of body below the head centre in the filmed clips
MALE = frozenset("Puck Charon Fenrir Orus Enceladus Iapetus Umbriel Algieba Algenib Rasalgethi Alnilam Schedar Achird "
                 "Zubenelgenubi Sadachbia Sadaltager".split())

# Catalog ------------------------------------------------------------------------------------------


def build_catalog(library, voices, sounds, bakes, songs=700, rhythms=240):
    """Everything a script may use, with clip and word times, in plain data."""
    from . import music, stage
    from .people import Library
    from .soundscape import FAMILIES

    lib, out = Library(library), dict(rooms={}, people={}, pets={}, objects={}, lines=[], sounds=[], songs={}, rhythms={})
    for part, split in (("train", "train"), ("validation", "dev"), ("test", "sealed")):
        for room in json.loads((bakes / "room-splits.json").read_text())[part]:
            table = json.loads((bakes / room / "room.json").read_text())["table_y"]
            out["rooms"][room] = dict(split=split, table=round(table, 4), edge=round(table * 400 / (stage.ROOMS[room][0] - 449.5), 3))
    for ident, clips in lib.meta.items():
        first = next(iter(clips.values()))
        times = {a: [m["onset"], m["evident"], m["end"], round(m["frames"] / m["fps"], 3)] for a, m in clips.items()}
        note = Path(first["source"]).with_suffix(".json")
        who = json.loads(note.read_text())["who"] if first["licence"] == "generated" and note.exists() else ""
        sex = "f" if " woman " in who else "m" if " man " in who else ""
        half = first["metre"] * (first["head"][0][3] - first["head"][0][1]) / 2 if first["kind"] != "person" else 0
        out[dict(person="people", pet="pets", object="objects")[first["kind"]]][ident] = dict(times=times, sex=sex, half=round(half, 3))
    out["lines"] = [dict(asset=f"{r['id']}.wav", who=r["who"], act=r["act"], text=r["text"], tone=r["tone"], voice=r["voice"], split=r["split"],
                         words=r["words"]) for r in json.loads(voices.read_text()) if r["words"] and r["usable"] and r["seconds"] < 9]
    rows = json.loads(sounds.read_text()) if sounds.exists() else [
        dict(id=k.split()[0], kind=k.split()[0], family=f, split=split_of(k.split()[0]), n=16000) for f, kinds in FAMILIES.items() for k in kinds]
    out["sounds"] = [dict(asset=f"fsd/{r['id']}", kind=r["kind"], family=r["family"], split=r["split"], seconds=round(r["n"] / 16000, 2)) for r in rows]
    names = [n for s, k in (("train", 0.7), ("dev", 0.13), ("sealed", 0.17)) for n in music.names(s, int(songs * k))]
    with ProcessPoolExecutor(3) as pool:
        for name, song in zip(names, pool.map(_song, names, chunksize=4), strict=True):
            out["songs"][name] = song
    table = sounds.with_name("songs.json")
    for stem, row in (json.loads(table.read_text()) if table.exists() else {}).items():
        if re.fullmatch(r"s\d{3}", stem):  # the ones commissioned for this project; the others are commercial recordings
            style = json.loads((HOME / f"songs/{stem}.json").read_text())["style"]
            out["songs"][f"song/{stem}"] = dict(split=row["split"], style=style, beats=[x for x in row["beats"] if x < 22], downbeats=[], sections=[])
    for name in (n for s, k in (("train", 0.7), ("dev", 0.13), ("sealed", 0.17)) for n in music.names(s, int(rhythms * k), "rhythm")):
        song = music.rhythm(name)
        out["rhythms"][name] = dict(split=song.split, beats=np.round(song.beats, 3).tolist(), seconds=round(len(song.pcm) / 16000, 2))
    return out


def _song(name):
    from . import music

    song = music.compose(name, 40.0)  # the length soundscape.render asks for
    def keep(x):
        return [round(float(v), 3) for v in x if v < 22]
    return dict(split=song.split, style=song.style, beats=keep(song.beats), downbeats=keep(song.downbeats),
                sections=[[round(float(t), 3), name] for t, name in song.sections if t < 22])


class Catalog:
    def __init__(self, data):
        self.data = data
        def pick(kind, key):
            return {s: {k: v for k, v in data[key].items() if split_of(_key(kind, k)) == s} for s in ("train", "dev", "sealed")}
        self.people, self.pets, self.objects = pick("person", "people"), pick("person", "pets"), pick("object", "objects")
        def by(key):
            return {s: {k: v for k, v in data[key].items() if v["split"] == s} for s in ("train", "dev", "sealed")}
        self.songs, self.rhythms, self.rooms = by("songs"), by("rhythms"), by("rooms")

    def lines(self, split, who, acts, voice=None):
        return [r for r in self.data["lines"] if r["split"] == split and r["who"] == who and r["act"] in acts and voice in (None, r["voice"])]

    def sounds(self, split, families=(), kinds=()):
        return [r for r in self.data["sounds"] if r["split"] == split and (r["family"] in families or r["kind"] in kinds)]


def load_catalog(path=CATALOG):
    return Catalog(json.loads(Path(path).read_text()))


def _key(kind, ident):
    from .people import asset

    return asset(kind, ident)


# Instructions -------------------------------------------------------------------------------------

# (words, steps). Steps are read by ``steps_of``: skill, then any of size, speed, xN, >direction, @target,
# hold= for= until= when= who= word=. {a} and {b} are people, {o} an object, {w} a word Loopy is about to say.
INSTRUCTIONS = (
    ("Nod.", "nod"), ("Give a small nod.", "nod small"), ("Nod yes, big and clear.", "nod large"), ("Shake your head.", "shake"),
    ("Nod three times.", "nod x3"), ("Shake your head twice, slowly.", "shake x2 slow"), ("Look left.", "look >left"), ("Look to your right.", "look >right"),
    ("Look up at the ceiling and stay there a moment.", "look >up hold=2"), ("Eyes down.", "look >down"), ("Face forward.", "look >ahead"),
    ("Tilt your head to the left.", "tilt >left"), ("Tilt right, a lot.", "tilt >right large"), ("Look at whoever is talking.", "look @speaker"),
    ("Look at {a}.", "look @person={a}"), ("Have a good look at the {thing}.", "inspect @object={o} hold=1.5"), ("Follow {a} with your eyes.", "follow @person={a} for=6"),
    ("Wave hello to {a}.", "greet @person={a}"), ("Say goodbye with your antennas.", "farewell"), ("Do a happy wiggle.", "wiggle"), ("Bounce!", "bounce"),
    ("Take a bow.", "take_bow"), ("Act shy.", "shy"), ("Pretend to sneeze.", "sneeze"), ("Pretend to fall asleep.", "doze for=5"), ("Yawn.", "yawn"),
    ("Look proud of yourself.", "proud hold=1"), ("Sulk for a bit.", "sulk for=4"), ("Look around the room slowly.", "scan slow"), ("Lean in and listen.", "lean_in | listen for=3"),
    ("Dance to this.", "groove when=beat for=8"), ("Sway along gently.", "sway small when=beat for=8"), ("Bang your head to the music.", "headbang when=beat for=5"),
    ("Dance with just your antennas.", "antenna_dance when=beat for=6"), ("Copy {a}'s head.", "copy_head @person={a} for=6"), ("Let {a} conduct you.", "conducted @person={a} for=7"),
    ("Look left, then right, then back at me.", "look >left | look >right | look >ahead"), ("Nod twice, then tilt your head and hold it.", "nod x2 | tilt >right hold=2"),
    ("Look at {a}, nod, then look at the {thing}.", "look @person={a} | nod | look @object={o}"), ("Shake your head, sigh, and look away.", "shake | droop small | look @away"),
    ("Peek at {a}, act shy, then peek again.", "peek @person={a} | shy small | peek @person={a}"), ("Bow to {a}, then to the other side.", "bow @person={a} | bow >left"),
    ("Slowly look up, hold it for three seconds, then come back down.", "look >up slow hold=3 | look >ahead slow"),
    ("Do a double take at the {thing}, then lean in.", "double_take @object={o} | lean_in hold=1.5"), ("Quick look left, quick look right, freeze.", "glance >left fast | glance >right fast | freeze for=2"),
    ("Three quick nods, one slow shake, then still.", "nod x3 fast | shake slow | still for=2"), ("Bounce twice, giggle, and take a bow.", "bounce x2 | giggle | take_bow"),
    ("Pretend to doze, then wake with a start and look around.", "doze for=3 | wake_start | scan"), ("Look sad, then slowly cheer up.", "droop hold=1.5 | perk_up slow"),
    ("Tilt left, tilt right, then nod four times.", "tilt >left | tilt >right | nod x4"),
    ("On the word '{w}', nod.", "nod when=word word={w}"), ("When you say '{w}', perk up your ears.", "ear_perk when=word word={w}"),
    ("Look sad until you say '{w}', then bounce.", "droop | bounce when=word word={w}"), ("When someone laughs, giggle.", "giggle when=laugh"),
    ("If somebody claps, take a bow.", "take_bow when=clap"), ("Wait for a loud noise, then act startled.", "still | startle when=bang"),
    ("Keep still until the music starts, then sway.", "still until=music_start | sway when=music_start for=6"), ("Dance until the music stops, then freeze.", "groove until=music_stop | freeze when=music_stop for=2"),
    ("Watch {a} until they wave, then wave back.", "follow @person={a} until=wave | greet @person={a} when=wave"), ("When {a} speaks, look at them and nod.", "look @person={a} when=speech who={a} | nod"),
    ("Listen to {a}. When they finish, tilt your head.", "listen @person={a} until=silence | tilt >left when=silence"),
    ("Look bored until somebody arrives, then perk right up.", "daydream until=arrive | perk_up when=arrive | look @speaker"),
    ("Groove on the beat, and when the drop comes, go wild.", "groove small when=beat until=drop | headbang large when=drop for=4"),
    ("Look at {a}, then at {b}, nod to each, then settle.", "look @person={a} | nod | look @person={b} | nod | settle"),
    ("Be suspicious of the {thing}: side eye it, look away, then side eye it again.", "side_eye @object={o} hold=1 | look @away | side_eye @object={o} hold=1.5"),
    ("Build it up: small nods, bigger nods, then one huge one.", "nod x2 small | nod x2 | nod maximum"),
    ("Listen, think about it, then shake your head very slowly.", "listen for=2 | think for=2 | shake slow large"),
    ("Hide from {a}, peek out twice, then greet them.", "look @away hold=1 | peek @person={a} x2 | greet @person={a}"),
)
STATES = (("You feel calm and quiet now.", (0.3, 0.15, 0.3)), ("You're delighted.", (0.9, 0.7, 0.6)), ("Feel a bit sad for them.", (-0.5, 0.2, 0.2)),
          ("You're getting sleepy.", (0.1, 0.05, 0.1)), ("Be curious about everything.", (0.4, 0.6, 1.0)), ("You're a little nervous.", (-0.2, 0.7, 0.6)),
          ("Full of energy!", (0.7, 0.95, 0.7)), ("Gentle and close. They had a hard day.", (-0.2, 0.2, 0.2)), ("You feel mischievous.", (0.6, 0.7, 0.7)))
# Shared by every split: how a stop is worded is no test of judgment, and a split without one could not test stopping.
STOPS = (("stop", "Stop moving."), ("stop", "That's enough, stop."), ("stop", "Cancel that."), ("stop", "Okay, stop now."), ("stop", "Quit it."),
         ("hold", "Hold still."), ("hold", "Stay exactly like that."), ("hold", "Freeze and wait."), ("hold", "Don't move."))


def steps_of(text):
    """Turn the short notation into ``perform`` steps."""
    out = []
    for part in text.split("|"):
        skill, *rest = part.split()
        step = dict(skill=skill)
        for word in rest:
            key, _, value = word.partition("=")
            if key[0] == ">":
                step.update(target="direction", name=key[1:])
            elif key[0] == "@":
                step.update(target=key[1:], **({"name": value} if value else {}))
            elif re.fullmatch(r"x\d+", key):
                step["count"] = int(key[1:])
            elif key in ("slow", "fast"):
                step["speed"] = key
            elif key in ("small", "large", "maximum"):
                step["size"] = key
            else:
                step[{"hold": "hold_s", "for": "for_s"}.get(key, key)] = float(value) if key in ("hold", "for") else value.replace("_", " ") if key == "word" else value
        out.append(step)
    return out


# Building -----------------------------------------------------------------------------------------


class Cannot(Exception):
    """This block does not fit here. Try another."""


@dataclass
class Clip:
    """An action on the scene clock."""

    onset: float
    evident: float
    end: float


class Builder:
    def __init__(self, split, seed, catalog):
        self.split, self.catalog, self.rng = split, catalog, np.random.default_rng([zlib.crc32(split.encode()), seed])
        r = self.rng
        self.seconds = round(2 * r.uniform(8, 20)) / 2
        self.room = str(r.choice(sorted(catalog.rooms[split])))
        self.persona = str(r.choice(sorted(SETTINGS)))
        base = SETTINGS[self.persona].modes
        modes = tuple(round(float(np.clip(v + r.normal(0, 0.08), -1 if i == 0 else 0, 1)), 2) for i, v in enumerate(base))
        self.s = Situation("", split, "", self.seconds, self.room, str(r.choice(["room", "room-offset"])), self.persona, int(r.integers(2**31)), modes)
        self.height, self.voice, self.busy = {}, {}, []

    # Choice

    def pick(self, options):
        options = list(options)
        if not options:
            raise Cannot
        return options[int(self.rng.integers(len(options)))]

    def chance(self, p):
        return self.rng.random() < p

    def span(self, low, high):
        return round(float(self.rng.uniform(low, high)), 2)

    # Bookkeeping

    def event(self, t, kind, about="", bearing=None, salience=0.5, end=None, text="", evident=None):
        evident = t if evident is None else max(t, evident)
        if evident > self.seconds - 0.4:
            raise Cannot  # too late to be judged
        self.s.events.append(Event(round(t, 3), kind, about, bearing, salience, None if end is None else round(max(end, evident), 3), text, round(evident, 3)))
        if kind not in ("nothing", "silence"):
            self.busy.append((t, max(evident + 1.3, end or 0)))

    def quiet(self):
        """Share of the scene in which nothing is going on."""
        grid = np.arange(0, self.seconds, 0.1)
        busy = np.zeros(len(grid), bool)
        for a, b in self.busy:
            busy |= (grid >= a) & (grid < b)
        return 1 - busy.mean()

    # People, pets and things

    def level(self, distance, tall):
        """Head elevation. People within the table's reach sit or lean at it, those beyond may stand."""
        room = self.catalog.rooms[self.split][self.room]
        cut = room["table"] * max(1.0, distance / room["edge"])
        height = tall if distance >= max(1.55, room["edge"]) else min(0.24, max(0.02, WAIST - cut)) * (0.4 + 0.8 * tall)
        return round(math.degrees(math.atan2(height, distance)), 2)

    def cast(self, need=()):
        """Someone from this split who can do what is needed and is not here yet."""
        here = {a.asset for a in self.s.actors}
        if sum(a.kind == "person" and bool(a.asset) for a in self.s.actors) >= MOST_PEOPLE:
            raise Cannot
        pool = [i for i, p in self.catalog.people[self.split].items() if f"person:{i}" not in here and all(any(a in p["times"] for a in n.split("/")) for n in need)]
        return self.pick(pool)

    def gap(self, near=False):
        """A bearing with room for one more person."""
        used = [a.path[-1][1] for a in self.s.actors if a.kind == "person" and a.asset]
        for _ in range(20):
            b = self.span(-38, 38) if near or self.chance(0.8) else self.span(-70, 70)
            if all(abs(b - u) > 17 for u in used):
                return b
        raise Cannot

    def person(self, t=None, need=(), near=False):
        """Someone who has been here all along, or who walks in at ``t``."""
        ident = self.cast(need)
        name = f"p{1 + sum(a.id[0] == 'p' for a in self.s.actors)}"
        bearing, distance, tall = self.gap(near), self.span(0.6, 0.85) if near else self.span(0.7, 1.45) if self.chance(0.75) else self.span(1.6, 2.6), self.span(0.35, 0.72)
        self.height[name] = tall
        spot = (bearing, self.level(distance, tall), distance)
        if t is None:
            path = [(-2.0, *spot), (self.seconds + 2, *spot)]
        else:
            side = math.copysign(self.span(80, 100), bearing if abs(bearing) > 12 else self.rng.choice([-1, 1]))
            far = max(1.7, distance + 0.4)
            path = [(round(t, 3), side, self.level(far, tall), far), (round(t + self.span(1.4, 3.0), 3), *spot), (self.seconds + 2, *spot)]
        actor = Actor(name, "person", f"person:{ident}", path)
        self.s.actors.append(actor)
        sex = self.catalog.data["people"][ident]["sex"]
        voices = sorted({r["voice"] for r in self.catalog.data["lines"] if r["split"] == self.split and r["who"] == "room"})
        fit = [v for v in voices if not sex or (v in MALE) == (sex == "m")] or voices
        self.voice[name] = actor.voice = self.pick([v for v in fit if v not in self.voice.values()] or fit) if fit else ""
        return actor

    def someone(self, t, need=(), near=False):
        """A person already here, free, and able to do this. Otherwise a new one who was here all along."""
        ready = [a for a in self.s.actors if a.kind == "person" and a.asset and a.path[0][0] + 3 <= t and a.path[-1][0] > t + 2
                 and all(any(x in self.times(a) for x in n.split("/")) for n in need) and self.free(a, t) and (not near or self.at(a, t)[2] < 0.95)]
        if self.locked or ready and self.chance(0.75):  # nobody can turn out to have been here all along once an opening is shared
            return self.pick(ready)
        return self.person(need=need, near=near)

    locked = 0.0  # once set, nothing before this moment may change
    floor = QUIET

    def times(self, actor):
        ident = actor.asset.split(":")[1]
        return (self.catalog.data["people"].get(ident) or self.catalog.data["pets"].get(ident) or self.catalog.data["objects"][ident])["times"]

    def free(self, actor, t, end=None):
        """Whether no filmed action is in the way. A head can nod whatever the hands are doing."""
        return all(b <= t or a >= (t + 4.5 if end is None else end) for a, b, name in actor.actions if name not in MOVES)

    def at(self, actor, t):
        path = np.asarray(actor.path)
        return tuple(round(float(np.interp(t, path[:, 0], path[:, k])), 2) for k in (1, 2, 3))

    def go(self, actor, t, seconds, bearing=None, distance=None, elevation=None, stay=True):
        """Send someone somewhere from ``t``. What came before ``t`` stays exactly as it was."""
        here = self.at(actor, t)
        bearing, distance = here[0] if bearing is None else bearing, here[2] if distance is None else distance
        if elevation is None:
            elevation = self.level(distance, self.height[actor.id]) if actor.id in self.height else here[1]
        exact = np.asarray(actor.path)
        start = tuple(float(np.interp(t, exact[:, 0], exact[:, k])) for k in (1, 2, 3))
        actor.path = [r for r in actor.path if r[0] < t] + [(round(t, 3), *start), (round(t + seconds, 3), bearing, elevation, distance)]
        if stay:
            actor.path.append((max(self.seconds + 2, t + seconds + 1), bearing, elevation, distance))

    def act(self, actor, action, t, lasts=None) -> Clip:
        """Play a filmed action. ``lasts`` loops a repeating one or cuts a single one short."""
        have = self.times(actor)
        action = self.pick([a for a in action.split("/") if a in have])
        onset, evident, end, seconds = have[action]
        until = t + (lasts or seconds)
        if not self.free(actor, t, until):
            raise Cannot
        actor.actions.append((round(t, 3), round(until, 3), action))
        actor.actions.sort()
        return Clip(t + onset, t + evident, min(until, t + end) if lasts is None or lasts < end else until)

    def thing(self, ident=None, near=None):
        """An object on the table, beside somebody when ``near`` is given."""
        used = {a.asset for a in self.s.actors}
        ident = ident or self.pick([i for i in self.catalog.objects[self.split] if f"object:{i}" not in used])
        room = self.catalog.rooms[self.split][self.room]
        bearing = self.span(-30, 30) if near is None else self.at(near, 0)[0] + float(self.pick([-1, 1])) * self.span(9, 15)
        distance = min(self.span(0.42, 0.75), room["edge"] * 0.95) if near is None else max(0.35, min(self.at(near, 0)[2] - 0.12, room["edge"] * 0.95))
        spot = (round(bearing, 2), self.rest_on_table(ident, distance), round(distance, 2))
        actor = Actor(f"o{1 + sum(a.kind == 'object' for a in self.s.actors)}", "object", f"object:{ident}", [(-2.0, *spot), (self.seconds + 2, *spot)])
        self.s.actors.append(actor)
        return actor

    def rest_on_table(self, ident, distance):
        half = (self.catalog.data["objects"].get(ident) or self.catalog.data["pets"][ident])["half"]
        return round(math.degrees(math.atan2(half - self.catalog.rooms[self.split][self.room]["table"], distance)), 2)

    # Sound

    def say(self, who, acts, t, cut=None):
        """A line by an actor or by ``loopy``. ``cut`` silences it part of the way through."""
        own = who == "loopy"
        rows = self.catalog.lines(self.split, "loopy" if own else "room", acts, None if own else self.voice[who.id])
        used = {s.asset for s in self.s.speech}
        row = self.pick([r for r in rows or self.catalog.lines(self.split, "loopy" if own else "room", acts) if r["asset"] not in used])
        words = [tuple(w) for w in row["words"] if cut is None or w[2] <= cut]
        stop = t + (words[-1][2] if words else 0)
        if not words or stop > self.seconds + 1.5:
            raise Cannot
        speech = Speech(round(t, 3), "loopy" if own else who.id, " ".join(w[0] for w in words), row["asset"], words, row["tone"])
        self.s.speech.append(speech)
        if not own and who.asset and "talk" in self.times(who) and self.free(who, t, stop):
            self.act(who, "talk", t, stop - t)
        return speech, row["act"], stop

    def talk(self, who, acts, t, kind=None, salience=0.5):
        """A line with its event."""
        speech, act, stop = self.say(who, acts, t)
        kind = kind or dict(quoted_command="quoted", correction="correction", joke="punchline").get(act, "speech")
        begin, evident = meaning(act, speech.words)
        self.event(t + begin, kind, who.id, self.at(who, t)[0], salience, stop, act, t + evident)
        return stop

    def noise(self, t, families=(), kinds=(), bearing=None, gain=0.0, row=None):
        row = row or self.pick(self.catalog.sounds(self.split, families, kinds))
        bearing = self.span(-150, 150) if bearing is None else bearing
        self.s.sounds.append(Sound(round(t, 3), row["asset"], row["kind"], bearing, round(gain, 1), round(t + min(row["seconds"], 6), 3)))
        return row, bearing


    def maybe_noise(self, t, kinds, bearing, gain=0.0):
        """A sound that belongs to something visible. Some splits have no such sound, and then it is only seen."""
        rows = self.catalog.sounds(self.split, kinds=kinds)
        return self.noise(t, bearing=bearing, gain=gain, row=self.pick(rows)) if rows else None


def meaning(act, words):
    """When a line's event starts, and the first word after which its point can be told. Seconds into the line."""
    plain = [re.sub(r"[^a-z']", "", w[0].lower()) for w in words]
    def after(i):
        return words[min(i, len(words) - 1)][2]
    def find(*these):
        return next((i for i, w in enumerate(plain) if w in these), None)
    late = after(max(0, math.ceil(0.7 * len(words)) - 1))
    if act == "call" and (i := find("loopy")) is not None:
        return 0.0, after(i)
    if act == "stop" and (i := find("stop", "wait", "hold", "freeze", "still", "pause", "stay", "don't", "enough", "halt")) is not None:
        return 0.0, after(i)
    if act == "quoted_command" and (i := find("said", "says", "told", "tells", "asked", "telling", "saying", "wants", "yelled", "shouted")) is not None:
        return 0.0, after(i)
    if act == "correction":
        i = next((i for i, w in enumerate(plain) if i and w in ("no", "wait", "actually", "sorry", "mean", "scratch", "rather", "instead", "not")), len(words) - 1)
        return words[i][1], after(i)
    if act in ("joke", "punchline"):
        ends = [i for i, w in enumerate(words[:-1]) if w[0][-1:] in ".?!"]
        return words[ends[-1] + 1][1] if ends else words[len(words) // 2][1], words[-1][2] - 0.1
    if act == "count_in":
        return 0.0, after((find("two") or 1))
    return 0.0, late


# Blocks -------------------------------------------------------------------------------------------
# Each adds one thing that happens around time t, or raises Cannot.

BLOCKS = {}


def block(weight):
    def add(fn):
        BLOCKS[fn.__name__] = weight, fn
        return fn
    return add


@block(1.6)
def wave(b, t):
    who = b.someone(t, ["wave/wave_small"])
    c = b.act(who, "wave/wave_small", t)
    b.event(c.onset, "wave", who.id, b.at(who, t)[0], 0.7, c.end, evident=c.evident)


@block(1.3)
def not_a_wave(b, t):
    """A raised hand that turns out to be something else."""
    who = b.someone(t, ["scratch/wave_stop/palm/stop_sign"])
    c = b.act(who, "scratch/wave_stop/palm/stop_sign", t)
    b.event(c.onset, "nothing", who.id, b.at(who, t)[0], 0.2, c.end, who.actions[-1][2], c.evident)


@block(1.2)
def reach(b, t):
    who = b.someone(t, ["reach"])
    c = b.act(who, "reach", t)
    b.event(c.onset, "reach", who.id, b.at(who, t)[0], 0.4, c.end, evident=c.evident)
    if not b.locked and b.chance(0.7):
        what = b.thing(near=who)
        bearing, elevation, distance = b.at(who, t)
        lift = c.evident + 0.15
        if b.chance(0.6):  # taken away
            b.go(what, lift, 0.5, bearing, distance + 0.08, elevation - 22, stay=False)
            b.event(lift, "take_object", what.id, b.at(what, t)[0], 0.4, lift + 0.5, what.asset.split(":")[1], lift + 0.25)
        else:
            to = b.at(what, t)[0] + float(b.pick([-1, 1])) * b.span(8, 20)
            b.go(what, lift, 0.7, to)
            b.event(lift, "move_object", what.id, b.at(what, t)[0], 0.4, lift + 0.7, what.asset.split(":")[1], lift + 0.3)


@block(1.1)
def show(b, t):
    who = b.someone(t, ["show"])
    c = b.act(who, "show", t)
    b.event(c.onset, "show_object", who.id, b.at(who, t)[0], 0.6, c.end, "toy", c.evident)


@block(0.9)
def drop_something(b, t):
    who = b.someone(t, ["drop"])
    c = b.act(who, "drop", t)
    b.event(c.evident - 0.2, "drop_object", who.id, b.at(who, t)[0], 0.6, c.end, "ball", c.evident)
    b.maybe_noise(c.evident + 0.15, ("Thump_and_thud", "Tap", "Knock"), b.at(who, t)[0], -6)


@block(0.7)
def fall(b, t):
    """Something slides off the table."""
    what = b.pick([a for a in b.s.actors if a.kind == "object" and a.path[-1][0] > t]) if b.locked else b.thing()
    bearing, elevation, distance = b.at(what, t)
    b.go(what, t, 0.35, bearing + float(b.pick([-1, 1])) * b.span(5, 12), distance + 0.05, elevation - 1)
    b.go(what, t + 0.35, 0.3, distance=distance + 0.1, elevation=elevation - 45, stay=False)
    b.event(t, "drop_object", what.id, bearing, 0.7, t + 0.7, what.asset.split(":")[1], t + 0.4)
    b.maybe_noise(t + 0.75, ("Thump_and_thud", "Shatter", "Crack"), bearing, -4)


@block(0.6)
def hide(b, t):
    """An object goes behind another one and stays there."""
    if b.locked:
        raise Cannot
    room = b.catalog.rooms[b.split][b.room]
    big = b.pick([i for i in b.catalog.objects[b.split] if i.split("-")[0] in ("box", "plant", "book", "lantern", "teddy")])
    screen, what = b.thing(big), b.thing()
    spot = b.at(screen, 0)
    b.go(what, t, b.span(0.8, 1.6), spot[0], min(spot[2] + 0.14, room["edge"]), b.rest_on_table(what.asset.split(":")[1], spot[2] + 0.14))
    b.event(t, "move_object", what.id, b.at(what, t)[0], 0.4, t + 1.6, "hidden", t + 0.35)


@block(1.0)
def stroke(b, t):
    who = b.someone(t, ["pet"], near=True)
    c = b.act(who, "pet", t)
    b.event(c.onset, "pet", who.id, b.at(who, t)[0], 0.7, c.end, evident=c.evident)


@block(1.0)
def laugh(b, t):
    who = b.someone(t, ["laugh"])
    lasts = b.span(1.6, 3.6)
    c = b.act(who, "laugh", t, lasts)
    b.maybe_noise(t + 0.2, ("Laughter",), b.at(who, t)[0])
    b.event(t + 0.2, "laugh", who.id, b.at(who, t)[0], 0.6, t + lasts, evident=t + 0.55)
    if b.chance(0.3):  # it spreads
        other = b.someone(t, ["laugh"])
        b.act(other, "laugh", t + 0.7, lasts)
    return c


@block(0.8)
def applause(b, t):
    who = b.someone(t, ["clap"])
    lasts = b.span(1.8, 3.6)
    c = b.act(who, "clap", t, lasts)
    b.maybe_noise(c.onset, ("Applause",), b.at(who, t)[0])
    b.event(c.onset, "clap", who.id, b.at(who, t)[0], 0.6, t + lasts, evident=min(c.evident, c.onset + 0.6))


@block(0.8)
def tilt(b, t):
    who = b.someone(t, ["tilt"])
    c = b.act(who, "tilt", t)
    b.event(c.onset, "tilt_head", who.id, b.at(who, t)[0], 0.5, c.end, evident=c.evident)


@block(0.7)
def lean(b, t):
    who = b.someone(t, ["lean"])
    c = b.act(who, "lean", t)
    b.event(c.onset, "approach", who.id, b.at(who, t)[0], 0.5, c.end, "leans in", c.evident)


@block(0.7)
def point(b, t):
    who = b.someone(t, ["point"])
    c = b.act(who, "point", t)
    b.event(c.onset, "point", who.id, b.at(who, t)[0], 0.5, c.end, evident=c.evident)


@block(1.0)
def look_away(b, t):
    who = b.someone(t, ["away"])
    lasts = b.span(2.5, 6)
    b.act(who, "away", t, lasts)
    b.event(t, "look_away", who.id, b.at(who, t)[0], 0.15, None, evident=t + 0.8)


@block(1.4)
def arrive(b, t):
    for i in range(int(b.pick([1, 1, 1, 2, 3]))):
        who = b.person(t + i * b.span(0.2, 0.9))
        begin, there = who.path[0][0], who.path[1][0]
        b.event(begin, "arrive", who.id, who.path[1][1], 0.6, there, evident=begin + 0.55 * (there - begin))


@block(0.9)
def leave(b, t):
    who = b.someone(t)
    here = b.at(who, t)
    away = math.copysign(100, here[0] or 1)
    b.go(who, t, b.span(1.6, 2.8), away, max(1.7, here[2] + 0.3), stay=False)
    b.event(t, "leave", who.id, here[0], 0.4, t + 1.6, evident=t + 0.6)


@block(0.9)
def approach(b, t):
    who = b.someone(t)
    if b.at(who, t)[2] < 1.0:
        raise Cannot
    b.go(who, t, b.span(1.0, 2.0), distance=b.span(0.55, 0.75))
    b.event(t, "approach", who.id, b.at(who, t)[0], 0.6, t + 1.5, evident=t + 0.5)


@block(1.0)
def animal(b, t):
    """A pet crosses the table or settles on it."""
    pets = b.catalog.pets[b.split]
    ident = b.pick([i for i in pets if all(a.asset != f"person:{i}" for a in b.s.actors)])
    walks, distance, side = "walk" in pets[ident]["times"] and b.chance(0.75), b.span(0.7, 1.3), float(b.pick([-1, 1]))
    if not walks and b.locked:
        raise Cannot
    up = b.rest_on_table(ident, distance)
    name = f"a{1 + sum(a.kind == 'pet' for a in b.s.actors)}"
    if walks:
        lasts = b.span(3.5, 6)
        actor = Actor(name, "pet", f"person:{ident}", [(round(t, 3), side * 75, up, distance), (round(t + lasts, 3), -side * 75, up, distance)], [(round(t, 3), round(t + lasts, 3), "walk")])
        b.s.actors.append(actor)
        b.event(t, "arrive", name, side * 40, 0.7, t + lasts, ident, t + 0.25 * lasts)
    else:
        spot = (b.span(-25, 25), up, distance)
        b.s.actors.append(Actor(name, "pet", f"person:{ident}", [(-2.0, *spot), (b.seconds + 2, *spot)]))
    kind = "Cat" if "cat" in ident else "Dog" if "dog" in ident else "Bird" if "parrot" in ident else ""
    at = t + b.span(0.5, 2)
    bearing = b.at(b.s.actors[-1], at)[0]
    if b.chance(0.5) and b.maybe_noise(at, (kind,), bearing):
        b.event(at, "odd_sound", "sound", bearing, 0.4, at + 0.8, kind, at + 0.25)


@block(1.6)
def bang(b, t):
    row, bearing = b.noise(t, ("sudden_loud",), gain=b.span(-6, 4))
    b.event(t, "bang", "sound", bearing, 0.9, t + 0.8, row["kind"], t + 0.05)
    for who in [a for a in b.s.actors if a.kind == "person" and a.asset]:
        if "startle" in b.times(who) and b.free(who, t) and b.chance(0.4):
            onset = b.times(who)["startle"][0]
            if t - onset + 0.25 >= b.locked:
                b.act(who, "startle", t - onset + 0.25)


@block(1.6)
def odd_noise(b, t):
    row, bearing = b.noise(t, b.pick([("odd",), ("odd",), ("household",), ("animal",), ("human",), ("mechanical",)]))
    b.event(t, "odd_sound", "sound", bearing, 0.5, t + 1.0, row["kind"], t + 0.3)


@block(1.0)
def repeated(b, t):
    """The same noise again and again. Each one deserves less."""
    family = b.pick(["sudden_loud", "odd", "household", "animal"])
    row, gap = b.pick(b.catalog.sounds(b.split, (family,))), b.span(1.2, 3.2)
    bearing = b.span(-150, 150)
    for i in range(int(b.rng.integers(2, 5))):
        at = t + i * gap * b.span(0.85, 1.15)
        if at > b.seconds - 0.8:
            break
        b.noise(at, bearing=bearing, row=row)
        b.event(at, "bang" if family == "sudden_loud" else "odd_sound", "sound", bearing, round(0.8 / (1 + i), 2), at + 0.7, row["kind"], at + 0.15)


@block(0.6)
def alarm(b, t):
    row, bearing = b.noise(t, ("alarm",))
    b.event(t, "alarm", "sound", bearing, 0.7, t + min(row["seconds"], 5), row["kind"], t + 0.35)


@block(0.8)
def background(b, t):
    """A steady noise that never matters: rain, a fan, typing, somebody pouring water."""
    row, _ = b.noise(t, b.pick([("water",), ("nature",), ("mechanical",), ("household",)]), gain=b.span(-14, -7))
    b.event(t, "nothing", "sound", None, 0.1, t + min(row["seconds"], 5), row["kind"], t + 0.4)


@block(1.0)
def voice_away(b, t):
    """Somebody out of sight."""
    name = f"v{1 + sum(a.id[0] == 'v' for a in b.s.actors)}"
    spot = (float(b.pick([-1, 1])) * b.span(95, 160), 10.0, b.span(1.8, 3))
    who = Actor(name, "person", "", [(t, *spot), (b.seconds + 2, *spot)], voice=b.pick(sorted({r["voice"] for r in b.catalog.lines(b.split, "room", ("chat", "call"))})))
    b.voice[name] = who.voice
    b.s.actors.append(who)
    b.talk(who, ("call", "chat", "excited", "ask", "good_news"), t, "voice_offscreen", 0.6)


@block(2.0)
def speak(b, t):
    who = b.someone(t)
    b.talk(who, b.pick([("call",), ("ask",), ("praise",), ("tease",), ("good_news",), ("bad_news",), ("excited",), ("command",), ("stop",)]), t, salience=0.7)


@block(1.6)
def tricky_line(b, t):
    who = b.someone(t)
    b.talk(who, b.pick([("quoted_command",), ("correction",), ("joke",)]), t)


@block(1.0)
def not_for_loopy(b, t):
    who = b.someone(t)
    b.talk(who, b.pick([("phone",), ("whisper",), ("count_in",)]), t, salience=0.2)


@block(1.6)
def conversation(b, t):
    """Two people talk to each other, sometimes over each other."""
    pair, stop = [b.someone(t)], t
    pair.append(next((a for a in b.s.actors if a.kind == "person" and a.asset and a is not pair[0] and a.path[0][0] < t), None) or b.someone(t))
    if pair[0] is pair[1]:
        raise Cannot
    for i in range(int(b.rng.integers(2, 5))):
        begin, last = stop + b.span(-0.9, 0.7) if i else t, stop
        if begin > b.seconds - 2:
            break
        who = pair[i % 2]
        stop = b.talk(who, ("chat", "argue", "joke") if i else ("chat", "argue"), begin, salience=0.25)
        if i and begin < last - 0.3:
            b.event(begin, "overlap", who.id, b.at(who, begin)[0], 0.3, last, "", begin + 0.3)


@block(3.0)
def song(b, t, until=None, turn=None):
    """Music, with whatever its own structure brings while it plays. Half of the time that is a surprise.

    With a negative ``t`` it has been playing since before the scene opened, so nothing marks its start.
    """
    if b.s.music:
        raise Cannot
    songs = b.catalog.songs[b.split]
    end, opens = min(b.seconds + 2, t + (until or b.span(4, 0.5 * b.seconds))), max(t, 0)
    turning = [n for n, s in songs.items() if any(k in (turn or ("drop", "stop")) and opens - t + 1.5 < at < min(end, b.seconds) - t - 1.5 for at, k in s["sections"])]
    name = b.pick(turning if turn or turning and b.chance(0.5) else songs)
    data = songs[name]
    beats, downbeats = ([round(t + x, 3) for x in data[key] if 0 <= t + x < end] for key in ("beats", "downbeats"))
    if len(beats) < 6:
        raise Cannot
    bearing = b.span(-120, 120)
    sections = [(round(t + at, 3), kind) for at, kind in data["sections"] if t + at < end]
    pauses = [(at, after[0] if after else round(end, 3)) for (at, kind), after in zip(sections, [*sections[1:], None], strict=False) if kind == "stop"]
    b.s.music.append(Music(round(t, 3), name, round(end, 3), bearing, b.span(-10, -2), beats, downbeats, pauses,
                           [at for at, kind in sections if kind == "drop"]))
    if t >= 0:
        b.event(t + data["beats"][0], "music_start", "sound", bearing, 0.8, None, data["style"], beats[3])
    b.busy.append((t, end))
    playing = True
    for at, kind in data["sections"]:
        at += t
        if at <= opens + 1:
            playing = kind != "stop"
        if not opens + 1 < at < min(end, b.seconds) - 0.8:
            continue
        if kind in ("drop", "tempo_change"):
            later = [x for x in beats if x >= at - 0.02]
            b.event(at, kind, "sound", bearing, 0.6, None, data["style"], later[min(len(later) - 1, 0 if kind == "drop" else 3)] if later else at)
        elif kind == "stop":
            b.event(at, "music_stop", "sound", bearing, 0.6, None, "pause", at + 0.5)
            playing = False
        elif not playing:
            b.event(at, "music_start", "sound", bearing, 0.6, None, "returns", at + 0.4)
            playing = True
    if end < b.seconds - 1.2:
        b.event(end, "music_stop", "sound", bearing, 0.6, None, "ends", end + 0.45)
        if end < b.seconds - 4:
            b.event(end + 0.5, "silence", "", None, 0.1, b.seconds, "after music", end + 2.5)
    if b.chance(0.5):
        dancer(b, opens + b.span(0.5, 3))


def dancer(b, t):
    if not b.s.music:
        raise Cannot
    action, kind = b.pick([("dance", "dance"), ("conduct", "conduct"), ("clap", "clap"), ("sing", None)])
    who = b.someone(t, [action])
    lasts = b.span(3, 6.5)
    c = b.act(who, action, t, lasts)
    if kind:
        b.event(c.onset, kind, who.id, b.at(who, t)[0], 0.5, t + lasts, "to music", c.evident)


@block(0.7)
def silent_dance(b, t):
    who = b.someone(t, ["dance/conduct"])
    action = b.pick([a for a in ("dance", "conduct") if a in b.times(who)])
    lasts = b.span(2.5, 4.5)
    c = b.act(who, action, t, lasts)
    b.event(c.onset, action, who.id, b.at(who, t)[0], 0.5, t + lasts, "no music", c.evident)


@block(0.9)
def tapping(b, t):
    """A short rhythm to copy. Its taps are the beats."""
    if any(m.t < t + 5 and m.end > t for m in b.s.music):
        raise Cannot
    name = b.pick(b.catalog.rhythms[b.split])
    data, who = b.catalog.rhythms[b.split][name], b.someone(t)
    bearing = b.at(who, t)[0]
    taps = [round(t + x, 3) for x in data["beats"]]
    b.s.music.append(Music(round(t, 3), name, round(t + data["seconds"], 3), bearing, 0.0, taps, taps[:1]))
    b.event(taps[0], "tap_rhythm", who.id, bearing, 0.6, taps[-1], str(len(taps)), taps[-1] + 0.3)


@block(1.6)
def own_line(b, t, acts=None):
    acts = acts or b.pick([("agree",), ("disagree",), ("doubt",), ("delight",), ("sad",), ("question",), ("quote",), ("correct",), ("punchline",), ("story",),
                           ("greet",), ("farewell",), ("plain",), ("sulky",), ("sleepy",), ("sing",)])
    if any(s.who == "loopy" and s.t - 6 < t < s.t + 8 for s in b.s.speech):
        raise Cannot
    speech, act, stop = b.say("loopy", acts, t)
    begin, evident = meaning(act, speech.words)
    b.event(t + begin, "own_speech", "self", None, 0.5, stop, act, t + evident)
    if act == "punchline" and b.chance(0.5):
        laugh(b, stop + b.span(0.2, 0.7))
    return speech, stop


@block(1.0)
def interrupted(b, t):
    """Someone talks over Loopy, and Loopy's line breaks off."""
    who = b.someone(t)
    cut = b.span(1.0, 2.4)
    speech, act, stop = b.say("loopy", ("story", "plain", "question", "delight", "quote"), t, cut + 0.45)
    if stop - t < 0.8:
        raise Cannot
    b.event(t, "own_speech", "self", None, 0.4, stop, act, t + 0.5)
    begin = max(t + 0.5, stop - 0.45)
    b.talk(who, ("stop", "call", "ask", "excited", "command"), begin, salience=0.8)
    b.event(begin, "overlap", who.id, b.at(who, begin)[0], 0.6, stop, "interrupts", begin + 0.3)


@block(1.8)
def direction(b, t, simple=None):
    """A System 2 message, from one nod to a chain that waits for a word or an event."""
    if any(d.t - 4 < t < d.t + 6 for d in b.s.directives):
        raise Cannot
    options = [(w, s) for w, s in INSTRUCTIONS if split_of("instruction:" + w) == b.split and (simple is None or simple == ("|" not in s and "when=" not in s))]
    words, short = b.pick(options)
    fill = {}
    if "{a}" in words + short:
        fill["a"] = b.someone(t).id
    if "{b}" in words + short:
        fill["b"] = b.pick([a.id for a in b.s.actors if a.kind == "person" and a.asset and a.id != fill["a"] and a.path[0][0] < t])
    if "{o}" in words + short:
        what = b.pick([a for a in b.s.actors if a.kind == "object" and a.path[-1][0] > t + 3]) if b.locked else b.thing()
        fill.update(o=what.id, thing=what.asset.split(":")[1].split("-")[0].replace("_", " "))
    if "{w}" in words:
        speech, _ = own_line(b, t + b.span(1.2, 2.2), ("plain", "story", "delight", "agree", "question"))
        spoken = [re.sub(r"[^\w']", "", w[0]).lower() for w in speech.words[1:]]
        fill["w"] = b.pick([w for w in spoken if len(w) > 3 and spoken.count(w) == 1])
    steps = steps_of(short.format(**{"b": "", **fill}))
    # People are named to System 2 the way it would say them.
    said = words.format(**{**fill, **{k: "the person on the " + ("left" if b.at(b.actor(v), t)[0] > 0 else "right") for k, v in fill.items() if k in "ab"}})
    b.s.directives.append(Directive(round(t, 3), said, steps))
    b.event(t, "directive", "self", None, 0.9, t + 1.5 * len(steps) + sum(s.get("for_s", 0) + s.get("hold_s", 0) for s in steps), words, t)
    waits = next((s["when"] for s in steps if s.get("when") in ("laugh", "clap", "bang", "wave", "arrive")), None)
    if waits and b.chance(0.75):
        dict(laugh=laugh, clap=applause, bang=bang, wave=wave, arrive=arrive)[waits](b, t + b.span(2, 4))


@block(0.6)
def mood(b, t):
    text, modes = b.pick([s for s in STATES if split_of("instruction:" + s[0]) == b.split])
    b.s.directives.append(Directive(round(t, 3), text, [], "state", modes))
    b.event(t, "directive", "self", None, 0.4, None, text)


@block(0.8)
def stop_or_hold(b, t):
    kind, text = b.pick(STOPS)
    b.s.directives.append(Directive(round(t, 3), text, [], kind))
    b.event(t, "directive", "self", None, 1.0, None, text)
    if kind == "hold" and t + 4 < b.seconds:
        b.s.directives.append(Directive(round(t + b.span(2, 5), 3), "Carry on.", [], "release"))


@block(2.2)
def ornament(b, t):
    """Things lying about that never matter."""
    if b.locked:
        raise Cannot
    for _ in range(int(b.rng.integers(1, 4))):
        b.thing()


def _actor(self, ident):
    return next(a for a in self.s.actors if a.id == ident)


Builder.actor = _actor

# Families -----------------------------------------------------------------------------------------
# An opening, then two to five continuations that part at the same instant.


def _hands(b, t):
    who = b.someone(t, ["wave", "reach", "scratch/wave_stop"])

    def does(action, kind):
        def go(c, at):
            actor = c.actor(who.id)
            if kind != "idle":
                clip = c.act(actor, action, at)
                c.event(clip.onset, kind, actor.id, c.at(actor, at)[0], 0.2 if kind == "nothing" else 0.6, clip.end, actor.actions[-1][2] if kind == "nothing" else "", clip.evident)
        return go
    return [("wave", does("wave", "wave")), ("reach", does("reach", "reach")), ("other hand", does("scratch/wave_stop", "nothing")), ("nothing", does("", "idle")),
            *([("tilt", does("tilt", "tilt_head"))] if "tilt" in b.times(who) else [])]


def _broken_wave(b, t):
    """The hand is already up in the shared opening. One branch waves, another takes it back."""
    who = b.someone(t - 1, ["wave"])
    onset, evident, end, _ = b.times(who)["wave"]
    start = t - onset - 0.75 * (evident - onset)
    if start < 0.3 or t + end > b.seconds:
        raise Cannot
    b.act(who, "wave", start)
    bearing = b.at(who, t)[0]

    def wave_on(c, at):
        c.event(start + onset, "wave", who.id, bearing, 0.7, start + end, evident=start + evident)

    def take_back(c, at):
        actor = c.actor(who.id)
        actor.actions = [(a, round(at, 3), n) if n == "wave" and a <= at <= z else (a, z, n) for a, z, n in actor.actions]
        c.event(start + onset, "nothing", who.id, bearing, 0.2, at + 0.7, "wave broken off", at + 0.3)

    def startled(c, at):
        wave_on(c, at)
        bang(c, at)
    return [("waves", wave_on), ("breaks off", take_back), ("bang during wave", startled)]


def _noises(b, t):
    b.someone(t)
    return [("bang", bang), ("odd", odd_noise), ("voice", voice_away), ("nothing", lambda c, at: None), ("alarm", alarm)]


def _again(b, t):
    """The same noise twice in the opening. Then a third, a new one, or none."""
    row, bearing, gap = b.pick(b.catalog.sounds(b.split, (b.pick(["sudden_loud", "odd"]),))), b.span(-140, 140), b.span(1.3, 2.4)
    kind = "bang" if row["family"] == "sudden_loud" else "odd_sound"
    b.someone(t)

    def once(c, at, n):
        c.noise(at, bearing=bearing, row=row)
        c.event(at, kind, "sound", bearing, round(0.8 / n, 2), at + 0.7, row["kind"], at + 0.15)
    if t - 2 * gap < 0.5:
        raise Cannot
    once(b, t - 2 * gap, 1)
    once(b, t - gap, 2)
    return [("third", lambda c, at: once(c, at, 3)), ("new noise", odd_noise), ("silence", lambda c, at: None), ("somebody speaks", speak)]


def _words(b, t):
    who = b.someone(t)
    def says(*acts):
        return lambda c, at: c.talk(c.actor(who.id), acts, at, salience=0.6)
    options = [(a, says(a)) for a in ("good_news", "bad_news", "command", "quoted_command", "joke", "stop", "praise", "correction", "phone")]
    return [options[i] for i in b.rng.permutation(len(options))[:5]]


def _long_song(b, t):
    """One song nearly throughout, long enough for its tempo to change. Like ``_dance``, it leaves little quiet."""
    b.seconds = b.s.seconds = 20.0
    b.floor = 0.0
    return _music(b, t, 0.3, 19, ("tempo_change",))


def _dance(b, t):
    """Music for most of a scene, so there is time to find the beat and be judged on it. Now and then it is already on."""
    b.seconds = b.s.seconds = 20.0
    b.floor = 0.0
    start = -b.span(1, 3) if b.chance(0.25) else b.span(0.5, 2)
    return _music(b, t, start, b.span(15.5, 17) - start)


def _music(b, t, start=None, until=None, turn=None):
    b.someone(t, ["dance"])
    if start is None and t < 0.45 * b.seconds and b.chance(0.5):  # already playing when the scene opens
        start = -b.span(3, 8)
        until = 0.5 * b.seconds - start
    song(b, start or max(0.2, t - b.span(2.5, 4.0)), until or 0.5 * b.seconds, turn)
    m = b.s.music[0]

    def ends(c, at):
        c.s.music[0].end = round(at, 3)
        c.s.music[0].beats, c.s.music[0].downbeats = ([x for x in row if x < at] for row in (m.beats, m.downbeats))
        c.s.events = [e for e in c.s.events if e.about != "sound" or e.t < at or e.kind not in ("drop", "tempo_change", "music_stop", "music_start")]
        c.event(at, "music_stop", "sound", m.bearing, 0.8, None, "cut", at + 0.45)
    return [("plays on", lambda c, at: None), ("cut", ends), ("someone dances", dancer), ("bang", bang), ("someone speaks", speak)]


def _coming(b, t):
    """Somebody walks toward Loopy. They pet it, take something, stop short, or walk past."""
    who = b.person(max(0.2, t - 2.5), need=["pet", "reach"])
    here = b.at(who, t)
    b.event(who.path[0][0], "arrive", who.id, who.path[1][1], 0.6, t, evident=t - 1.2)

    def closer(action, kind):
        def go(c, at):
            actor = c.actor(who.id)
            c.go(actor, at, 1.2, distance=0.62)
            clip = c.act(actor, action, at + 1.2)
            c.event(at, "approach", actor.id, here[0], 0.5, at + 1.2, evident=at + 0.5)
            c.event(clip.onset, kind, actor.id, here[0], 0.6, clip.end, evident=clip.evident)
        return go

    def past(c, at):
        c.go(c.actor(who.id), at, 2.2, -math.copysign(100, who.path[0][1]) if abs(here[0]) < 30 else math.copysign(100, here[0]), max(1.7, here[2]), stay=False)
        c.event(at, "leave", who.id, here[0], 0.4, at + 1.8, "walks past", at + 0.7)
    return [("pets", closer("pet", "pet")), ("reaches", closer("reach", "reach")), ("walks past", past), ("stops", lambda c, at: None)]


def _own_voice(b, t):
    """Loopy tells a joke or says something. What happens next is up to the others."""
    line, _, stop = b.say("loopy", b.pick([("punchline",), ("question",), ("delight",), ("plain",)]), max(0.4, t - b.span(2, 3.5)))
    b.event(line.t, "own_speech", "self", None, 0.5, stop, next(r["act"] for r in b.catalog.data["lines"] if r["asset"] == line.asset), min(stop, t))
    b.someone(line.t, ["laugh"])

    def talked_over(c, at):
        own = next(s for s in c.s.speech if s.who == "loopy" and s.asset == line.asset)
        # By when a word starts, so that the voice never stops before the branches part.
        own.words = [w for w in own.words if own.t + w[1] <= at + 0.4]
        own.text = " ".join(w[0] for w in own.words)
        c.talk(c.someone(at), ("stop", "call", "excited", "ask"), at, salience=0.8)
        c.event(at, "overlap", "sound", None, 0.6, at + 0.5, "interrupts", at + 0.3)
    return [("laughs", lambda c, at: laugh(c, max(at, stop + 0.2))), ("no reaction", lambda c, at: None), ("talked over", talked_over), ("answers", lambda c, at: speak(c, max(at, stop + 0.4)))]


def _orders(b, t):
    """A long instruction is running. It is allowed to finish, stopped, replaced or disturbed."""
    b.someone(t, ["wave"])
    direction(b, t - b.span(1.5, 3), simple=False)

    def halt(c, at):
        c.s.directives.append(Directive(round(at, 3), c.pick([x for k, x in STOPS if k == "stop"]), [], "stop"))
        c.event(at, "directive", "self", None, 1.0, None, "stop")

    def replaced(c, at):
        words, short = c.pick([(w, s) for w, s in INSTRUCTIONS if "{" not in w and "|" not in s and split_of("instruction:" + w) == c.split])
        c.s.directives.append(Directive(round(at, 3), words, steps_of(short)))
        c.event(at, "directive", "self", None, 0.9, at + 2.5, words)
    return [("finishes", lambda c, at: None), ("stopped", halt), ("replaced", replaced), ("bang", bang), ("wave", wave)]


def _moves(b, who, begin, end, gaps=(0.4, 2.2), kinds=("nod", "nod", "nod", "tilt_left", "tilt_right", "shake", "sway", "sway", "lean_in", "lean_back"), lasts=(1.2, 2.8)):
    """Somebody who does not sit still: one head or body movement after another."""
    t = begin
    while (stop := round(t + b.span(*lasts), 3)) < end:
        name = b.pick(kinds)
        who.actions.append((round(t, 3), stop, name))
        b.busy.append((t, stop + 1.3))
        if name.startswith("tilt") and stop < b.seconds - 0.5:
            b.event(t, "tilt_head", who.id, b.at(who, t)[0], 0.5, stop, "in company", t + 0.45)
        t = stop + b.span(*gaps)
    who.actions.sort()


def _chatter(b, who, begin, end, acts=("excited", "chat", "whisper", "ask", "praise", "good_news", "joke")):
    """The same person talking in between, now loud and now soft."""
    t = begin + b.span(0.3, 1.5)
    while t < end - 3:
        try:
            t = b.talk(who, (b.pick(acts),), t, salience=0.4)
        except Cannot:
            pass
        t += b.span(1.0, 3.5)


def _visit(b, t):
    """Somebody moves and talks for a while. Then they go on, sit still, follow Loopy's lead, tell sad news or are told to wait."""
    who = b.person(near=True)
    _moves(b, who, 1.5, t - 0.3)
    _chatter(b, who, 0.5, t - 0.5)

    def goes_on(c, at):
        _moves(c, c.actor(who.id), at, c.seconds - 1)
        _chatter(c, c.actor(who.id), at, c.seconds - 1)

    def follows(c, at):
        c.actor(who.id).actions.append((round(at, 3), c.seconds, "follow"))
        c.busy.append((at, c.seconds))

    def sad(c, at):
        c.talk(c.actor(who.id), ("bad_news",), at, salience=0.8)
        _moves(c, c.actor(who.id), at + 2, c.seconds - 1, (1.0, 3.0), ("nod", "tilt_left", "tilt_right", "sway", "shake"))

    def halted(c, at):
        kind, text = c.pick(STOPS)
        c.s.directives.append(Directive(round(at, 3), text, [], kind))
        c.event(at, "directive", "self", None, 1.0, None, text)
        goes_on(c, at + 0.2)
    return [("goes on", goes_on), ("sits still", lambda c, at: None), ("follows Loopy", follows), ("sad news", sad), ("halted", halted)]


def _two_visitors(b, t):
    """Two people move about. Only one of them talks to Loopy, the other talks to somebody else."""
    one, two = b.person(near=True, need=["listen"]), b.person(near=True)
    _moves(b, one, 1.5, t - 0.3)
    _moves(b, two, 1.0, t - 0.3)
    b.talk(one, ("call", "ask"), b.span(0.4, 1.0), salience=0.7)
    if "away" in b.times(two):
        b.act(two, "away", 0.2, b.seconds - 0.4)

    def go_on(c, at):
        for who in (one, two):
            _moves(c, c.actor(who.id), at, c.seconds - 1)

    def talks(who, acts):
        def go(c, at):
            c.talk(c.actor(who.id), acts, at, salience=0.6 if who is one else 0.2)
            go_on(c, at)
        return go
    return [("goes on", go_on), ("speaks again", talks(one, ("excited", "ask", "praise"))), ("the other is on the phone", talks(two, ("phone",))),
            ("only the other moves", lambda c, at: _moves(c, c.actor(two.id), at, c.seconds - 1))]


def _copying(b, t):
    """The copying game: somebody moves their head and waits, again and again. Loopy may have been asked to play."""
    who = b.person(near=True)
    turns = dict(gaps=(2.8, 3.8), kinds=("nod", "tilt_left", "tilt_right", "shake"), lasts=(1.0, 1.9))
    _moves(b, who, 1.2, t - 0.3, **turns)

    def play(c, at):
        _moves(c, c.actor(who.id), at + 0.5, c.seconds - 2, **turns)

    def asked(c, at):
        c.s.directives.append(Directive(round(at, 3), "Copy their head.", [dict(skill="copy_head", target="person", name=who.id, for_s=12.0)]))
        c.event(at, "directive", "self", None, 0.9, at + 12, "Copy {a}'s head.")
        play(c, at + 0.5)
    return [("goes on", play), ("asked to play", asked), ("sits still", lambda c, at: None), ("taps a rhythm", lambda c, at: tapping(c, at + 0.5))]


VISITS = dict(visit=(_visit, 2.0), two_visitors=(_two_visitors, 1.0), copying=(_copying, 1.0))
FAMILIES = dict(hands=(_hands, 2.0), broken_wave=(_broken_wave, 1.6), noises=(_noises, 1.5), again=(_again, 1.0), words=(_words, 2.0), music=(_music, 2.0), long_song=(_long_song, 0.5), dance=(_dance, 2.0),
                coming=(_coming, 1.3), own_voice=(_own_voice, 1.2), orders=(_orders, 1.6))


def fill(b, begin, end, tries):
    """Scatter blocks at any moment, mid gesture included, while enough of the scene stays empty."""
    names, weights = zip(*((n, w) for n, (w, _) in BLOCKS.items()), strict=True)
    p = np.array(weights) / sum(weights)
    for _ in range(tries):
        trial = copy.copy(b)
        trial.s, trial.height, trial.voice, trial.busy = copy.deepcopy(b.s), dict(b.height), dict(b.voice), list(b.busy)
        try:
            BLOCKS[names[int(b.rng.choice(len(names), p=p))]][1](trial, b.span(begin, end))
        except Cannot:
            continue
        if trial.quiet() >= b.floor and all(r.t >= trial.locked - 1e-6 for r in _new(b, trial)):
            b.s, b.height, b.voice, b.busy = trial.s, trial.height, trial.voice, trial.busy
    return b


def _new(old, new):
    """What a block added."""
    for key in ("sounds", "speech", "music", "directives", "events"):
        yield from getattr(new.s, key)[len(getattr(old.s, key)):]


def finish(b, name, family, opening, diverge):
    """Order everything, name the empty stretches, and check that the scene keeps its promises."""
    s = b.s
    ends = sorted([(0.0, 0.0), *((max(0, a), min(z, b.seconds)) for a, z in b.busy), (b.seconds, b.seconds)])
    reach = 0.0
    for a, z in ends:
        if a - reach > 2.5:
            s.events.append(Event(round(reach + 0.3, 3), "nothing", "", None, 0.0, round(a - 0.1, 3), "empty", round(reach + 0.3, 3)))
        reach = max(reach, z)
    for key in ("sounds", "speech", "music", "directives", "events"):
        getattr(s, key).sort(key=lambda r: r.t)
    s.events = [e for e in s.events if e.t < b.seconds]
    return replace(s, id=name, family=family, opening=opening, diverge=round(diverge, 3))


def generate(split, seed, catalog) -> list[Situation]:
    """The branches of one family. The same arguments always give the same scenes."""
    visit = np.random.default_rng([zlib.crc32(b"visit"), zlib.crc32(split.encode()), seed]).random() < VISIT
    families = VISITS if visit else FAMILIES
    for attempt in range(200):
        b = Builder(split, seed * 1000 + attempt, catalog)
        if visit:
            b.seconds = b.s.seconds = 30.0
            b.floor = 0.0
        names = sorted(families)
        weights = np.array([families[n][1] for n in names])
        family = names[int(b.rng.choice(len(names), p=weights / weights.sum()))]
        diverge = b.span(12.0, 17.0) if visit else b.span(3.2, max(3.6, b.seconds - 5.5))
        opening = f"{split}-{seed:06d}"
        try:
            options = families[family][0](b, diverge)
            fill(b, 0.4, diverge - 0.2, 0 if visit else int(b.rng.integers(0, 5)))
            b.locked = diverge
            for a in b.s.actors:  # a shared knot, so a branch that turns off here rounds the same way before it
                if a.path[0][0] < diverge < a.path[-1][0] and all(r[0] != diverge for r in a.path):
                    path = np.asarray(a.path)
                    a.path = sorted([*a.path, (diverge, *(float(np.interp(diverge, path[:, 0], path[:, k])) for k in (1, 2, 3)))])
            wanted = int(b.rng.integers(2, 6))
            order = b.rng.permutation(len(options))
            branches = []
            for k in order:
                c = copy.deepcopy(b, {id(catalog): catalog})
                c.rng = np.random.default_rng([b.s.seed, int(k)])
                try:
                    options[k][1](c, diverge)
                except Cannot:
                    continue
                if c.quiet() < c.floor:
                    continue
                fill(c, diverge + 1.2, c.seconds - 1.5, 0 if visit else int(c.rng.integers(0, 4)))
                branches.append(finish(c, f"{opening}-{len(branches)}", f"{family}/{options[k][0]}", opening, diverge))
                if len(branches) == wanted:
                    break
            if len(branches) >= 2:
                return branches
        except Cannot:
            continue
    raise RuntimeError(f"no family for {split} {seed}")


LONG_S = 180.0
PASTIMES = (("chat", 3), ("ask", 2), ("excited", 1), ("praise", 1), ("tease", 1), ("joke", 1), ("good_news", 1), ("bad_news", 0.5), ("command", 1), ("moves", 5), ("quiet", 3),
            ("laugh", 1), ("wave", 1), ("odd_noise", 1), ("bang", 0.5), ("show", 0.7), ("song", 1), ("tapping", 0.7), ("own_line", 2), ("look_away", 1))


def long_visit(split, seed, catalog) -> Situation:
    """Three minutes with one person: talk, jokes, a song, noises and long pauses. Real people see Loopy for an hour, and this is for
    what repeats. ``generate`` never draws it."""
    b = Builder(split, seed, catalog)
    b.seconds, b.floor = LONG_S, 0.0
    b.s.seconds = LONG_S
    who = b.person(near=True)
    names, weights = zip(*PASTIMES, strict=True)
    t = b.span(1, 4)
    while t < LONG_S - 12:
        name = names[int(b.rng.choice(len(names), p=np.array(weights) / sum(weights)))]
        end = t + b.span(5, 10)
        try:
            if name == "quiet":
                end = t + b.span(12, 28)
            elif name == "moves":
                _moves(b, who, t, end)
            elif name == "song":
                end = t + b.span(16, 26)
                song(b, t, end - t)
            elif name in BLOCKS:
                BLOCKS[name][1](b, t)
            else:
                end = b.talk(who, (name,), t)
        except Cannot:  # it has been said, or somebody's hands are full
            continue
        t = end + b.span(1.0, 6.0)
    return finish(b, f"{split}-long-{seed:06d}", "long_visit", f"{split}-long-{seed:06d}", 0.0)


CHAIRS = ("glides", "to and fro", "swings", "nearer and away", "spins", "out of reach", "two people")


def chair_visit(split, seed, catalog, kind) -> Situation:
    """Somebody on an office chair in front of the desk, who sits still at first and then rolls about as ``CHAIRS`` says. ``generate`` never
    draws it. They push off with their feet, coast, and brake. Their head stays at one height and mostly turned to Loopy."""
    b = Builder(split, seed * 1000 + CHAIRS.index(kind), catalog)
    b.seconds = b.s.seconds = 24.0
    b.floor = 0.0
    who = b.person(near=True)
    other = b.person(near=True, need=["listen"]) if kind == "two people" else None
    bearing, elevation, distance = b.at(who, 0)
    bearing *= 0.6  # in front of the desk, where Loopy looks first
    if other:  # one on each side
        bearing = math.copysign(b.span(14, 24), b.at(other, 0)[0] * -1 or 1)
    distance = b.span(0.75, 1.25)
    high = max(0.08, distance * math.sin(math.radians(elevation)))
    x, y, t = distance * math.sin(math.radians(bearing)), distance * math.cos(math.radians(bearing)), b.span(3.0, 4.5)
    path = [(-2.0, x, y), (t, x, y)]
    who.actions.append((-2.0, b.seconds + 2, "chair"))

    def roll(to_x, to_y, pause):
        nonlocal t, x, y
        for k, u in enumerate(_stroke(b.rng, math.hypot(to_x - x, to_y - y))):
            path.append((t + (k + 1) * 0.04, x + u * (to_x - x), y + u * (to_y - y)))
        t, x, y = path[-1][0], to_x, to_y
        b.busy.append((path[0][0], t))
        t += pause
        path.append((t, x, y))

    begun, side = t, -1 if x > 0 else 1
    if kind == "swings":
        size, beat, home, many = b.span(0.2, 0.42), b.span(1.7, 3.0), x * 0.4, int(b.rng.integers(3, 7))
        roll(home, y, b.span(0.3, 1.0))
        for u in np.arange(0.04, many * beat, 0.04):
            path.append((t + u, home + side * size * min(1, u / 0.8, (many * beat - u) / 0.8) * math.sin(2 * math.pi * u / beat), y))
        t = path[-1][0]
    while t < b.seconds - 5 and kind != "swings":
        if kind == "spins":
            lasts = b.span(2.0, 3.2)
            who.actions.append((round(t, 3), round(t + lasts, 3), b.pick(("spin_left", "spin_right"))))
            t += lasts + b.span(0.6, 4.0)
        elif kind == "nearer and away":
            near = y > 0.85
            roll(x * (0.7 if near else 1.2), b.span(0.5, 0.65) if near else b.span(1.1, 1.6), b.span(0.8, 2.5))
        elif kind == "out of reach":
            back = abs(x) > y
            roll(side * (b.span(0.0, 0.3) if back else y * b.span(1.5, 2.6)), y, b.span(2.5, 5.0) if not back else b.span(1.5, 3.0))
        else:
            most = 0.62 * y
            to = side * b.span(0.3, 1.0) * most if kind == "to and fro" else float(np.clip(x + side * b.span(0.35, 0.9), -most, most))
            side = -side
            if abs(to - x) > 0.25:
                roll(to, y, b.span(0.0, 0.35) if kind == "to and fro" else b.span(1.2, 3.5))
    path.append((max(b.seconds + 2, t + 1), x, y))
    who.path = [(round(at, 3), round(math.degrees(math.atan2(px, py)), 3), round(math.degrees(math.atan2(high, math.hypot(px, py))), 3), round(math.hypot(px, py, high), 4))
                for at, px, py in path]
    who.actions.sort()
    try:
        b.talk(who, ("hello", "excited", "ask"), 0.5, salience=0.7)
    except Cannot:  # nobody in this split has such a line in this voice
        pass
    if other:
        _moves(b, other, 2.0, b.seconds - 1)
    b.busy.append((begun, b.seconds))
    return finish(b, f"{split}-chair-{seed:06d}-{CHAIRS.index(kind)}", f"chair/{kind}", f"{split}-chair-{seed:06d}", 0.0)


def _stroke(rng, metres):
    """Shares of the way, every 0.04 s, of a roll with the feet: pushed off at 1.6 to 3.2 metres a second squared, coasting, pushed again
    where one push does not carry them all the way, and braked."""
    push, brake, drag, top = rng.uniform(1.6, 3.2), rng.uniform(1.2, 3.0), rng.uniform(0.1, 0.35), rng.uniform(0.4, 0.9)
    gone, speed, off, out = 0.0, 0.0, True, []
    while gone < metres - 0.004:
        speed = speed + 0.04 * push if off else max(0.1, speed - 0.04 * drag)
        off = (off and speed < top or speed < 0.3) and speed**2 < 2 * brake * (metres - gone)
        speed = min(speed, math.sqrt(2 * brake * max(metres - gone, 1e-4)) + 0.01)
        gone = min(metres, gone + 0.04 * speed)
        out.append(gone / max(metres, 1e-6))
    return [*out, 1.0]


def own_time(split, seed, catalog, beside=False, seconds=240.0, works=(18, 50)) -> Situation:
    """Minutes in which nobody needs Loopy, for what it does by itself: alone with a few things on the table, or ``beside`` somebody who
    works, looks up at it after so many seconds and moves one of the things halfway through. ``generate`` never draws it."""
    b = Builder(split, seed, catalog)
    b.seconds, b.floor = seconds, 0.0
    b.s.seconds = seconds
    if beside:
        who, t = b.person(need=("away",), near=True), 0.0
        while t < seconds - 6:
            until = min(seconds, t + b.span(*works))
            b.act(who, "away", t, until - t)
            t = until + b.span(1.5, 4.0)
    things = []
    while len(things) < 4:
        for a in (thing := b.thing()), *things:  # none beside another, or behind who is there
            if a is not thing and abs(a.path[0][1] - thing.path[0][1]) < 11:
                b.s.actors.remove(thing)
                break
        else:
            things.append(thing)
    if beside:
        thing, t = things[0], b.span(0.4, 0.6) * seconds
        here = b.at(thing, t)[0]
        b.go(thing, t, 1.2, bearing=round(here - math.copysign(14, here), 2))
    return finish(b, f"{split}-own-{seed:06d}{'b' * beside}", "own_time", f"{split}-own-{seed:06d}{'b' * beside}", 0.0)


# Views of a scene ---------------------------------------------------------------------------------


def happened(s: Situation, t: float) -> Situation:
    """The physical past at ``t`` with every plan, script label and event removed."""
    actors = []
    for a in s.actors:
        path = np.asarray(a.path, float)
        if path[0, 0] > t:
            continue
        rows = [tuple(r) for r in a.path if r[0] < t]
        if path[-1, 0] >= t:
            rows.append((t, *(float(np.interp(t, path[:, 0], path[:, k])) for k in (1, 2, 3))))
        actors.append(replace(a, path=rows, actions=[(x, y if y <= t else NEVER, n) for x, y, n in a.actions if x <= t]))
    def past(rows):
        return [r for r in rows if r.t <= t]
    speech = [replace(r, words=[w for w in r.words if r.t + w[2] <= t], text="") for r in past(s.speech)]
    return replace(s, id="", family="", opening="", diverge=0.0, seconds=0.0, actors=actors, speech=speech, events=[],
                   sounds=[replace(r, end=r.end if r.end is not None and r.end <= t else None) for r in past(s.sounds)],
                   music=[replace(r, end=r.end if r.end <= t else NEVER, beats=[x for x in r.beats if x <= t], downbeats=[x for x in r.downbeats if x <= t],
                                 pauses=[(a, z if z <= t else NEVER) for a, z in r.pauses if a <= t], drops=[x for x in r.drops if x <= t])
                          for r in past(s.music)], directives=past(s.directives))


def assets(s: Situation, catalog: Catalog) -> dict[str, str]:
    """Every ingredient that has a split, and which one it belongs to."""
    lines, kinds = {r["asset"]: r for r in catalog.data["lines"]}, {r["asset"]: r["split"] for r in catalog.data["sounds"]}
    out = {f"room:{s.room}": catalog.data["rooms"][s.room]["split"]}
    for a in s.actors:
        if a.asset:
            key = _key("object" if a.kind == "object" else "person", a.asset.split(":")[1])
            out[key] = split_of(key)
        if a.voice:
            out[f"voice:{a.voice}"] = split_of(f"voice:{a.voice}")
    out.update({f"line:{r.asset}": lines[r.asset]["split"] for r in s.speech}, **{r.asset: kinds[r.asset] for r in s.sounds},
               **{m.asset: (catalog.data["songs"].get(m.asset) or catalog.data["rhythms"][m.asset])["split"] for m in s.music})
    return out


def main():
    from .soundscape import VOICES
    from .stage import BAKES, SPRITES

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, nargs="?", default=CATALOG)
    a = parser.parse_args()
    data = build_catalog(SPRITES, VOICES / "voices.json", HOME / "sound/catalog.json", BAKES)
    a.out.write_text(json.dumps(data, separators=(",", ":")))
    print({k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    main()

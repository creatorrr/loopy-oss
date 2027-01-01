"""What a recording has for the history: its lines in their last version, who was there, which pictures to keep, and where all that is in the sound and the films.

    for folder in folders(sessions): Visit(folder, there, turns).read(closed)       dict(talk, lines, stills), the stills with the camera's file instead of a vector

Who was there is known in three ways, the best first: from the turns that the app has written itself (``talks.py``), from the ballots that the eyes, the voice and the microphones cast
on each line, as its status had them, or from what somebody has written into there.json. If none of them knows, nobody was surely there, and then she tells nobody.
What was said in confidence is found by her memory's own rule, and what somebody asked to forget by that of the talk's notes, by running the talk through both once more.
"""

from __future__ import annotations

import bisect
import json
import re
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path

from loopy.book.memory import NEAR_S, Memory
from loopy.providers.talk_notes import LOOPY, TalkNotes, bare

EVERY_S = 12.  # a picture at least so often
SHOWS = re.compile(r"\b(?:look|see|seen|watch|show|this|these|that one|wear\w*|hat|hold|holding|picture|photo|drawing|colou?r|dress\w*|shirt)\b|देख|दिख|टोपी|\bdekh|\btopi\b", re.I)  # words that go with something to be seen
APART_S = 4.  # but not if there is a picture so near already
OUTSIDE_S = 45.  # and one of herself, if somebody let a second camera run beside her (Films)
AWAY = frozenset({"out of view", "somebody", ""})
SOMEBODY = "somebody"


def folders(sessions):
    """The visits' folders, the oldest first. What is closed as a whole is sorted out by its name, before anything in it is opened."""
    return sorted(Path(sessions).expanduser().glob("*-v70-day"))


def name_of(folder):
    return Path(folder).name.split("-")[0]


def when(name):
    """Seconds since 1970 of what a folder is called."""
    return datetime.strptime(name_of(name), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).timestamp()


def rows_of(file, has=()):
    try:
        with file.open(errors="ignore") as lines:
            for line in lines:
                if not has or any(word in line for word in has):
                    try:
                        yield json.loads(line)
                    except ValueError:  # the last one, if the power went
                        continue
    except FileNotFoundError:
        return


def spoken_lines(events):
    """[dict(who, text, first, last, cut)] with the times of the clock of the recording. A line comes whole each time and longer, until one is the last. Two people's lines
    grow at once, so each side has one that is open."""
    out, open_ = [], {}
    for event in events:
        said = event.get("payload") or {}
        if said.get("kind") not in ("user_text", "assistant_text"):
            continue
        who, text, at = LOOPY if said["kind"] == "assistant_text" else "", " ".join((said.get("text") or "").split()), event["t_ms"] / 1000
        line = open_.get(who)
        if line is not None and text and not bare(text).startswith(bare(line["text"])[:12]):  # the one before has never come to its end
            out.append(open_.pop(who) | dict(cut=True))
            line = None
        if line is None:
            line = open_[who] = dict(who=who, text=text, first=at, last=at, cut=False)
        line.update(text=text or line["text"], last=at)
        if not said.get("provisional", True):
            out.append(open_.pop(who))
    out += [line | dict(cut=True) for line in open_.values()]
    return sorted((line for line in out if bare(line["text"])), key=lambda line: line["first"])


def on_the_clock(turns, ahead):
    """The app's own turns, with the time at which each was over on the clock that is ``ahead`` behind the one on the wall."""
    return [turn | dict(at=datetime.fromisoformat(turn["at"]).timestamp() - ahead) for turn in turns]


def pairs(lines, turns):
    """{line: turn}, by their numbers: which of the app's own turns is which line. The best pairs first, or a line that was forgotten would come back in the place of one that is like it."""
    fits, fit, used, words = [], {}, set(), [bare(turn["text"]) for turn in turns]
    for n, line in enumerate(lines):
        said = bare(line["text"])
        fits += [(ratio, -abs(turn["at"] - line["last"]), n, m) for m, turn in enumerate(turns) if (turn["who"] == LOOPY) == (line["who"] == LOOPY) and line["first"] - 5 < turn["at"] < line["last"] + 20
                 and words[m] and (ratio := SequenceMatcher(None, said, words[m], autojunk=False).ratio()) >= .6]
    for *_, n, m in sorted(fits, reverse=True):
        if n not in fit and m not in used:
            fit[n] = m
            used.add(m)
    return fit


class Visit:
    def __init__(self, folder, there=None, turns=None):
        self.folder, self.name, self.there, self.turns = Path(folder), name_of(folder), there or {}, turns
        self.record = next(iter(sorted((self.folder / "recordings").glob("*-managed"))), None)

    def made(self, version):
        """What it was made from. If that is the same as last time there is nothing to do."""
        files = [self._events(), self.record / "app_status.jsonl", self.record / "camera.jsonl"] if self.record else []
        return json.dumps([version, self.there, self.turns and self.turns.get("written"), *([f.stat().st_size, round(f.stat().st_mtime)] for f in files if f and f.exists())])

    def _events(self):
        return next(iter(sorted((self.record / "traces").glob("*/app_events.jsonl"))), None)

    def ended(self):
        """When its recording was last written, on the wall's clock."""
        events = self.record and self._events()
        return events.stat().st_mtime if events else float("inf")

    def heard(self):
        """Every line of it, also what is closed, and from then on ``zero`` and ``ahead`` are known. None if there is nothing to be had from it."""
        if self.record is None or (events := self._events()) is None:
            return None
        self.zero = next((row["t_ms"] / 1000 for row in rows_of(events)), None)
        lines = spoken_lines(rows_of(events, ('"user_text"', '"assistant_text"')))
        if self.zero is None or not lines:
            return None
        self._status()
        return lines

    def read(self, closed):
        """None if there is nothing to be had from it."""
        if (lines := self.heard()) is None:
            return None
        zero = self.zero
        camera = [(row["t"], int(Path(row["file"]).stem), row["file"]) for row in rows_of(self.record / "camera.jsonl") if "file" in row]
        lines = [line for line in lines if not closed.shuts(self.name, line["first"] - zero, line["last"] - zero)]
        lines, left_out = self._who(lines)
        lines = [line | dict(secret=line["secret"] or closed.beside(self.name, line["first"] - zero, line["last"] - zero)) for line in lines]
        sound, film, seen = Track(self.record), Films(self.folder.parent, zero + self.ahead, max((line["last"] for line in lines), default=zero) + self.ahead), Frames(camera)
        rows = []
        for line in lines:
            at = line["first"] + self.ahead
            file, second = sound.at(line["first"] - (0. if line["who"] == LOOPY else 1.5))  # it is written down more than a second after it was begun
            rows.append(dict(id=f"{self.name}/{line['first'] - zero:07.1f}{'L' if line['who'] == LOOPY else ''}", visit=self.name, at=at, s=round(line["first"] - zero, 2), ended=round(line["last"] - zero, 2), who=line["who"] or SOMEBODY,
                             text=line["text"], cut=line["cut"], here=line["here"], strangers=line["strangers"], secret=line["secret"], sound=file, sound_s=second, frame=seen.near(line["first"]), **film.at(at)))
        ended = max([line["last"] for line in lines] + [t for t, *_ in camera[-1:]], default=zero)
        views = [(t, frame, f"{frame:06d}", dict(files=[self.record / file for file in files])) for t, frame, files in seen.pick([line["first"] for line in lines if SHOWS.search(line["text"])])]
        for n in range(1, int((ended - zero) / OUTSIDE_S) + 1):  # no camera of hers can see what she wears on her head
            t = zero + n * OUTSIDE_S
            if (there := film.at(t + self.ahead))["film"]:
                views.append((t, None, f"film-{n * OUTSIDE_S:06.0f}", dict(files=[], of=(self.folder.parent / there["film"], there["film_s"]))))
        stills = []
        for t, frame, ident, source in sorted(views, key=lambda view: view[0]):
            s = round(t - zero, 2)
            if closed.shuts(self.name, s, picture=True) or any(row["s"] - 5 <= s <= row["ended"] + 5 for row in self.lost):
                continue
            near = [row for row in rows if abs(row["s"] - s) < NEAR_S * 2] or rows[max(0, bisect.bisect([row["s"] for row in rows], s) - 1):][:1]
            stills.append(dict(id=f"{self.name}/{ident}", visit=self.name, at=t + self.ahead, s=s, file=f"{self.name}/{ident}.jpg", frame=frame, here=sorted({n for row in near for n in row["here"]}),
                               strangers=any(row["strangers"] for row in near), secret=closed.beside(self.name, s, s) or any(row["secret"] for row in near if abs(row["s"] - s) < 45), **source, **film.at(t + self.ahead)))
        talk = dict(visit=self.name, began=zero + self.ahead, ended=ended + self.ahead, zero=zero, folder=str(self.folder), lines=len(rows), stills=len(stills), left_out=left_out,
                    there=json.dumps(sorted({n for row in rows for n in row["here"]})))
        return dict(talk=talk, lines=rows, stills=stills)

    def _status(self):
        """How far the clock of the recording is behind the one on the wall, the ballots on who said what, and since when somebody was there whom she didn't know."""
        ahead, self.ballots, self.strange = [], {}, []
        for row in rows_of(self.record / "app_status.jsonl"):
            if "wall" in row and "t" in row:
                ahead.append(row["wall"] - row["t"])
            value = row.get("value") or {}
            for ballot in (((value.get("body_controller") or {}).get("stream") or {}).get("mind") or {}).get("votes") or ():
                self.ballots[ballot["at"]] = (ballot.get("by") or "", [vote[0] for vote in ballot.get("votes") or ()])
            if isinstance(memory := value.get("memory"), dict) and "strangers" in memory:
                self.strange.append((row["t"], bool(memory["strangers"])))
        ahead.sort()
        self.ahead = ahead[len(ahead) // 2] if ahead else when(self.name) - self.zero

    def _who(self, lines):
        """The lines with who said them, who was there, whether anybody else was, and whether it was in confidence."""
        self.lost = []
        if self.turns is not None:
            return self._as_written(lines)
        rule, notes, gone, ballots, here = Memory(None), TalkNotes(), set(), sorted(self.ballots.items()), tuple(self.there.get("here", ()))
        events = [(at, 0, names) for at, (_, names) in ballots] + [(line["last"], 1, line) for line in lines]
        for at, kind, what in sorted(events, key=lambda row: row[:2]):
            if kind == 0:
                rule.saw(at, [n if n not in AWAY else None for n in what if n != "out of view"])
                continue
            said = [by for t, (by, _) in ballots if what["first"] - 3 <= t <= what["last"] - .5]
            if here:
                rule.saw(at, list(here))
            who = LOOPY if what["who"] == LOOPY else self.there.get("voice") or (max(set(said), key=said.count) if said else here[0] if len(here) == 1 else "")
            who = who if who == LOOPY or who == self.there.get("voice") or who not in AWAY and said.count(who) >= .66 * len(said) else ""
            rule.hears(at, id(what), who, what["text"], cut=what["cut"])
            gone |= {*notes.hear(at, id(what), who, what["text"], cut=what["cut"])}  # "forget that" was carried out in the talk, and the recording doesn't know
        told = {row["ident"]: row for row in rule.turns}
        out = []
        for line in lines:
            if id(line) in gone:
                self._leave(line)
                continue
            row = told[id(line)]
            near = [flag for t, flag in self.strange if abs(t - line["last"]) < 5]
            who = LOOPY if line["who"] == LOOPY else "" if row["who"] in AWAY else row["who"]
            strangers = any(near) if near else row["strangers"] and not here
            out.append(line | dict(who=who, here=sorted({n for n in row["here"] if n != self.there.get("voice")}), strangers=strangers, secret=row["secret"]))
        return out, len(self.lost)

    def _leave(self, line):
        self.lost.append(dict(s=line["first"] - self.zero, ended=line["last"] - self.zero))

    def _as_written(self, lines):
        """The app's own turns know better. A line that is in the recording and not in them was taken back or forgotten in the talk itself, so it stays out, and what was seen then with it."""
        out, turns = [], on_the_clock(self.turns["turns"], self.ahead)
        fit = pairs(lines, turns)
        for n, line in enumerate(lines):
            if n not in fit:
                self._leave(line)
                continue
            turn = turns[fit[n]]
            out.append(line | dict(who=LOOPY if line["who"] == LOOPY else "" if turn["who"] in AWAY or turn["who"].startswith("voice ") else turn["who"],
                                   here=sorted(turn["here"]), strangers=turn["strangers"], secret=turn["secret"], cut=line["cut"] or turn["cut"]))
        return out, len(self.lost)


class Track:
    """Where in the microphone's file a moment is."""

    def __init__(self, record):
        self.rows = []
        for n, row in enumerate(rows_of(record / "mic_16k.jsonl")):
            if n % 25 == 0 and "offset" in row:
                self.rows.append((row.get("captured_at", row["t"]), row["offset"] / 16000, f"{record.parent.parent.name}/recordings/{record.name}/{row.get('file') or 'mic_16k.wav'}"))

    def at(self, t):
        n = bisect.bisect(self.rows, (t,)) - 1
        if not self.rows:
            return "", None
        began, offset, file = self.rows[max(0, n)]
        return file, round(max(0., offset + min(max(0., t - began), 1.)), 2)


class Films:
    """Films of a second camera beside her, if there are any, that ran between two moments, by when they began and ended. Only their times are read, and nothing of those from another visit.
    No tool here makes them: a folder <when>-film-<name> beside the recordings, with film.mp4 and with began, the seconds since 1970 in letters."""

    def __init__(self, sessions, first, last):
        self.films = []
        for folder in sorted(Path(sessions).glob("*-film-*")):
            film, began = folder / "film.mp4", folder / "began"
            if not folder.name.endswith("-top") and first - 1800 <= when(folder.name) <= last and film.exists() and began.exists():
                self.films.append((float(began.read_text()), film.stat().st_mtime, f"{folder.name}/film.mp4"))

    def at(self, wall):
        began, _, film = max((row for row in self.films if row[0] <= wall <= row[1]), default=(None, None, None))
        return dict(film=film, film_s=None if film is None else round(wall - began, 1))


class Frames:
    def __init__(self, camera):
        self.camera, self.times = camera, [t for t, *_ in camera]

    def near(self, t):
        n = bisect.bisect(self.times, t)
        return min(self.camera[max(0, n - 1):n + 1], key=lambda row: abs(row[0] - t))[1] if self.camera else None

    def pick(self, wanted):
        """[(when, frame, files to choose the sharpest of)], every so many seconds and wherever somebody speaks of something to be seen."""
        if not self.camera:
            return []
        times, t = [], self.times[0]
        while t <= self.times[-1]:
            times.append(t)
            t += EVERY_S
        times += [t for t in wanted if all(abs(t - other) > APART_S for other in times)]
        out = {}
        for t in sorted(times):
            some = [row for row in self.camera[bisect.bisect(self.times, t - .5):bisect.bisect(self.times, t + .7)]][::3][:5]
            if some:
                middle = some[len(some) // 2]
                out.setdefault(middle[1], (middle[0], middle[1], [file for *_, file in some]))
        return [*out.values()]

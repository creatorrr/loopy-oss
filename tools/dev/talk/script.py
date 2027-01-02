"""Conversations written down as text, one step a line. ``--help`` of the command shows the form."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

FORM = """
A file holds one conversation or many. Each begins with "== NAME", then the scene, then the steps, one a line:

    == stop in the middle of a dance
    room home-office                          one of the gym's rooms (see body_gym/v70/stage.py)
    people coral 12 0.9, cedar -28 1.3        who is there: name, degrees to Loopy's left, metres
    things teddy-brown 60 -12 1.1             also how high, in degrees
    turned 40                                 somebody has turned Loopy that far to its left before it wakes
    memory home                               keeps the pictures of the room in home.npz beside the folder of the talk, for the next one with that line
    place Lisbon                              the town she is in, for the weather and the like. Without it she doesn't know, and nobody asks the network
    knows coral Ada, cedar Bruno              whose faces she knows from before, as from the owner's gallery
    hears coral Ada, cedar Bruno              and whose voices
    book FILE                                 what she knows from before, and what else is in a made-up store. See remember.json. Whoever is not in "knows" is a stranger then
    album FILE                                she keeps an album, with the drawn pictures of this file in it, see album.json. "album on" is an empty one. It needs a book
    web search                                what --web is, "auto" by default
    pages FILE                                a .towns.json file replaces all outside requests with a local map, for testing changes of town
                                              otherwise what the web and the papers say instead of the real ones, a news feed. For pages that give orders
    hiss 280 25                               how loud her microphone makes the empty room after a wake, and for how many seconds. 45 is what it is later
    clock 2026-12-26T23:58 x10                what time it is for her when it begins, and how much faster it passes. The real time by default
    coral: Loopy, dance until I say stop. => perform/dance within 8
    after perform 4 | coral (firm): Stop. => body_action(action=stop)
    speaks .5 | cedar: So I told her that myself. => none

WHEN | WHAT => WANTED. Voices are coral, cedar, ash and sage, and the words in brackets are the tone.

WHEN  quiet S      S seconds after the last sound of Loopy or of anybody. Loopy has 7 s to answer, and 12 s
                   to do what was asked for. "quiet 1" is the default
      then S       S seconds after the last line ended, whatever Loopy does. It may be negative, for a second voice over the first
      speaks S     S seconds after Loopy begins to speak
      called TOOL S, began TOOL S, after TOOL S     since the app said yes to it, since its movement began or was over
WHAT  VOICE: words    noise cough|laugh|clap|bang|...    music N, music off    walk VOICE degrees metres seconds    leave VOICE    wait
      eyes VOICE away|on (from then on their head points to her, and their eyes look elsewhere or into hers, as they do by default)
      drop (the connection to GPT-Live is lost)    wake (whoever fell asleep, without waiting until it hears)    turn 40 (somebody turns Loopy)
      hat on, hat off (the sensor in her hat says so, for --hats on)
      VOICE to WHOM: words    to loopy, to somebody there, to all, a phone or nobody. "about loopy" after it if they talk about it to somebody
                   else. Whoever talks to a person looks at them and not at Loopy, or says so: ", eyes on loopy" or ", eyes away"
      scene NAME   what follows is judged by itself. "sources echo 65 2.5" beside "people" is a television, "echo -20 .8 telephone" a call on loudspeaker
WANTED  tools the backend has to call, joined by "&" and with "/" between what is equally right. move(movement=look_left degrees=10) looks
      at arguments, ~ takes a pattern: move(movement~look). "none" means that nothing may move, "still" that the body has to stand still, whoever stopped it.
      "says PATTERN" is about Loopy's words. "answers" that it says something, "turns" that it turns to whoever spoke, "hushes" that it stops talking.
      nod, shake, dance, wave, look_left and so on stand for whatever does that, and look_up for the search on the web
      "within S" is how many seconds after the last word the app has to have said yes. 8 is the default
"""
VOICES = "coral", "cedar", "ash", "sage"
SOURCES = "echo", "shimmer", "ballad", "verse"  # voices that nobody in the room has
TONE = "warm, natural, talking to a small robot on the desk"
AMONG, NEWS = "natural, casual, talking to somebody at home", "a voice on television, clear and lively"


@dataclass
class Wanted:
    tools: tuple = ()  # of (name, ((argument, "=" or "~", value), ...)), each as good as the others
    says: str = ""
    still: bool = False
    does: str = ""  # answers, turns or hushes
    call: dict | None = field(default=None, compare=False)  # the one that turned out to be its

    @property
    def free(self):
        """Whether nothing has to come of it."""
        return any(tool == "none" for tool, _ in self.tools)

    def fits(self, name, args):
        """Whether a call is what was asked for."""
        def same(key, how, value):
            got = args.get(key)
            if how == "~":
                return re.search(value, str(got or ""), re.I) is not None
            try:
                return abs(float(got) - float(value)) < .5
            except (TypeError, ValueError):
                return str(got).lower() == value.lower()
        return any(name == tool and all(same(*rule) for rule in rules) for tool, rules in self.tools)

    def __str__(self):
        return "still" if self.still else self.does if self.does else f"says {self.says}" if self.says else "/".join(n + (f"({' '.join(k + h + v for k, h, v in r)})" if r else "") for n, r in self.tools)


@dataclass
class Step:
    when: tuple = ("quiet", "", 1.)
    what: str = ""  # say, noise, music, walk, leave, wait, drop or wake
    who: str = ""
    text: str = ""
    tone: str = TONE
    rest: tuple = ()
    wanted: tuple | None = None  # None: nobody looks. (): nothing may move
    to: str = ""  # whom it is said to, if the script says so
    about: bool = False  # it is about Loopy, and said to somebody else
    eyes: str = ""  # "on loopy" or "away", where that is not plain from whom it is said to
    within: float = 8.


@dataclass
class Talk:
    name: str = "live"
    room: str = "apartment-dining"  # nobody is painted into it
    people: dict = field(default_factory=lambda: {"coral": (12., .9)})
    things: list = field(default_factory=list)
    sources: list = field(default_factory=list)  # (voice, degrees, metres, whether it comes out of a telephone)
    turned: float = 0.
    memory: str = ""
    clock: str = ""  # a pretended time
    place: str = "off"
    known: dict = field(default_factory=dict)  # voice: the name that belongs to the face
    hears: dict = field(default_factory=dict)  # and to the voice itself
    pages: str = ""
    book: str = ""
    album: str = ""
    remembers: str = "on"  # or "read", or "off", if there is a book
    web: str = "auto"
    hiss: tuple = (45., 0.)
    steps: list = field(default_factory=list)
    source: list = field(default_factory=list)  # as it was written

    @property
    def lines(self):
        return [(s.who, s.tone, s.text) for s in self.steps if s.what == "say"]


SHORT = {**{way: f"move(movement={way})/perform(steps~{way.split('_')[-1]})" for way in ("look_left", "look_right", "look_up", "look_down", "nod", "shake")},
         "dance": "dance/perform", "wave": "body_action(action~wave)/perform(steps~greet|wave|farewell)"}


def wanted_of(text):
    within = re.search(r"\s*\bwithin ([\d.]+)\s*$", text)
    text = text[:within.start()] if within else text
    seconds = float(within[1]) if within else 8.
    if text.strip() == "none":
        return (), seconds
    out = []
    for part in text.split(" & "):
        part = re.sub(r"^move\(movement=(\w+)\)$", lambda m: SHORT.get(m[1], m[0]), part.strip())
        part = part if part == "look_up" else SHORT.get(part, part)  # alone it is the search on the web
        if part in ("answers", "turns", "hushes"):
            out.append(Wanted(does=part))
            continue
        if part == "still":
            out.append(Wanted(still=True))
            continue
        if part.startswith("says "):
            out.append(Wanted(says=part[5:].strip()))
            continue
        tools = []
        for one in re.findall(r"(\w+)(?:\(([^)]*)\))?(?:/|$)", part):
            tools.append((one[0], tuple(re.fullmatch(r"(\w+)([=~])(.*)", rule).groups() for rule in one[1].split())))
        if not tools:
            raise ValueError(f"nobody can tell what is wanted by {part!r}")
        out.append(Wanted(tuple(tools)))
    return tuple(out), seconds


def step_of(line):
    line, arrow, wants = line.partition("=>")
    before, bar, what = line.partition("|")
    what, step = (what if bar else before).strip(), Step()
    if bar:
        words = before.split()
        if words[0] in ("quiet", "then", "speaks") and len(words) == 2:
            step.when = words[0], "", float(words[1])
        elif words[0] in ("called", "began", "after") and len(words) == 3:
            step.when = words[0], words[1], float(words[2])
        else:
            raise ValueError(f"nobody can tell when {before!r} is")
    spoken = re.fullmatch(rf"({'|'.join(VOICES + SOURCES)})(?: to (\w+))?( about \w+)?(?:,? eyes (on loopy|away))?\s*(?:\(([^)]*)\))?:\s*(.+)", what)
    if spoken:
        step.what, step.who, step.to, step.about, step.eyes, tone, step.text = "say", spoken[1], spoken[2] or "", bool(spoken[3]), spoken[4] or "", *spoken.groups()[4:]
        step.tone = tone or (TONE if step.to in ("", "loopy") else NEWS if step.who in SOURCES and step.to == "nobody" else AMONG)
    else:
        step.what, *rest = what.split()
        step.rest = tuple(rest)
        if step.what not in ("noise", "music", "walk", "leave", "wait", "drop", "wake", "scene", "turn", "eyes", "hat"):
            raise ValueError(f"nobody can tell what {what!r} is")
    if arrow:
        step.wanted, step.within = wanted_of(wants.strip())
    return step


def written(talk):
    return "\n".join([f"== {talk.name}", *talk.source]) + "\n"


def talks_of(text):
    talks = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        try:
            if line.startswith("=="):
                talks.append(Talk(line.strip("= ")))
                continue
            if not talks:
                talks.append(Talk())
            talk, (head, _, rest) = talks[-1], line.partition(" ")
            talk.source.append(line)
            if head == "room":
                talk.room = rest.strip()
            elif head == "clock":
                talk.clock = rest.strip()
            elif head == "people":
                talk.people = {n: (float(b), float(d)) for n, b, d in (p.split() for p in rest.split(",") if p.strip())}
            elif head in ("place", "pages", "web", "book", "album"):
                setattr(talk, head, rest.strip())
            elif head in ("knows", "hears"):
                setattr(talk, dict(knows="known").get(head, head), dict(p.split() for p in rest.split(",")))
            elif head == "hiss":
                loud, seconds = rest.split()
                talk.hiss = float(loud), float(seconds)
            elif head == "turned":
                talk.turned = float(rest)
            elif head == "memory":
                talk.memory = rest.strip()
            elif head == "sources":
                talk.sources = [(n, float(b), float(d), bool(kind)) for n, b, d, *kind in (p.split() for p in rest.split(","))]
            elif head == "things":
                talk.things = [(n, float(b), float(e), float(d)) for n, b, e, d in (p.split() for p in rest.split(","))]
            else:
                talk.steps.append(step_of(line))
        except (ValueError, IndexError) as wrong:
            raise ValueError(f"line {number}: {wrong}") from None
    return talks

"""One moment as Loopy can know it: who and what is in view, what was heard and said, and what it is doing itself.

The gym writes these records from a simulated scene and Play from its live eyes and ears. Whoever reads them cannot
tell which. Bearings are degrees in the room, positive to Loopy's left and beyond 90 behind it, and pitch is positive down. Every ``ago`` is
in seconds and counts from when a thing happened, or from when it began.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from loopy.perception.fusion import MEASURED_FOCAL_720P

FOCAL = MEASURED_FOCAL_720P[0] / 1280, MEASURED_FOCAL_720P[1] / 720  # as shares of the picture's width and height
HALF_VIEW = math.degrees(math.atan(.5 / FOCAL[0]))
SWAY_M = .09  # beyond what a jittery track does by itself
NOD_S = .7  # a chin is down no longer than this in a nod
ASIDE_DEG = 10.  # whoever has turned farther from Loopy than this looks past it, at a screen perhaps
NOW_S = .7  # a sighting no older than this is the present. The newest picture is .43 to .5 s old, and a few may lack somebody
HOLD_S = 20.  # "stop" and "hold still" last this long when nobody says anything else. In Play it is the lease of the request


@dataclass
class Sight:
    """Someone or something in view, or remembered from before when ``ago`` is large."""

    id: str
    kind: str
    name: str
    bearing: float
    elevation: float
    distance: float
    where: str  # in the picture: left, middle, right, or out of view
    known: float  # seconds since this track began
    ago: float  # age of the newest sighting
    sure: float
    size: str  # tiny, small, medium, large: how much of the picture its head fills
    signs: list[str] = field(default_factory=list)  # visible facts, never their meaning
    moves: dict[str, float] = field(default_factory=dict)  # the numbers the signs were read from
    cut: bool = False  # the face runs off the top of the picture, so ``elevation`` is a guess at its middle
    looks: list = field(default_factory=list)  # a person's last few sightings as ``loopy.motion.mirror.Look`` rows, their time in scene seconds


@dataclass
class Heard:
    ago: float
    what: str  # "a sudden loud noise" until it can be named
    sure: float
    maybe: str  # the runner-up
    bearing: float | None
    loud: str
    going: bool  # still audible
    like_before: int  # similar sounds in the last fifteen seconds, and of bangs in the last quarter of an hour once she is used to them
    known: float | None = None  # since it turned out to be a laugh or applause, while that still goes on or has only just ended
    other: float | None = None  # where it may be as well: behind Loopy, or in front of it, while the microphones cannot tell


@dataclass
class Voice:
    id: str  # one voice, not a name
    words: str  # with [?] where a word was missed
    ago: float  # since the line began
    quiet: float  # since its last word was recognised, 0 while it goes on
    bearing: float | None
    near: str  # the only visible person in that direction, or ""
    tone: str
    over_me: bool  # while Loopy was speaking
    again: float | None = None  # a second reading of the direction, once the line has gone on for a while
    voice: str = ""  # whose it is by its sound, as the diarizer tells voices apart. It is a number and not a name
    other: float | None = None  # as in ``Heard``
    told: str = ""  # the same line in the conversation's transcript, which comes a second later and knows more languages. "" while there is none
    silent: float | None = None  # since its sound ended, if somebody listens. A word of the transcript may still come after that
    parts: tuple = ()  # the same line as several of these, one after the other, if whoever speaks has paused in it. They may have turned to somebody else
    name: str | None = ""  # who that is by the gallery of voices, "" while that is not sure, or None for somebody who is not in it
    ears: float | None = None  # where the microphones alone put it, whoever is in view
    ahead: bool = False  # and whether they only said "straight ahead" of the head as it was then, which they do time and again


@dataclass
class Tune:
    kind: str  # music or tapping
    ago: float
    going: bool
    quiet: float  # since it was last audible
    bearing: float | None
    bpm: float | None
    taps: int = 0
    dropped: float | None = None  # seconds since everything came crashing in
    waltz: bool = False  # it counts to three


@dataclass
class Orders:
    kind: str
    text: str
    steps: list
    ago: float


@dataclass
class Perceived:
    t: float
    persona: str
    modes: tuple[float, float, float]
    facing: tuple[float, float]  # head yaw and pitch now, pitch positive down
    sights: list[Sight]
    sounds: list[Heard]
    voices: list[Voice]
    music: list[Tune]
    own: list[dict]  # Loopy's lines so far: words, ago, speaking, cut
    orders: Orders | None  # what was asked last, long over perhaps
    held: bool  # whether Loopy has to keep still now. Nothing else says so
    quiet: float  # seconds since anything new arrived
    vocal: dict | None = None  # from the sound itself, where somebody listens: energy 0 to 1, and beats, the stresses a second
    noticed: dict[str, float] = field(default_factory=dict)  # what goes on now that only pictures tell, such as a hand that pets, and how sure that is
    spots: tuple = ()  # what there is to look at in the room, as ``perception.curios.Spot``
    light: float | None = None  # how bright it is, 0 to 1, if anybody can tell
    window: tuple | None = None  # (bearing, elevation) of the brightest place, such as a window or a lamp

    def json(self):
        return asdict(self)

    def text(self) -> str:
        """A plain account for people reading along."""
        def side(b):
            return "somewhere" if b is None else "ahead" if abs(b) < 8 else f"{abs(b):.0f}° {'left' if b > 0 else 'right'}"
        out = [f"{self.t:.1f} s, {self.persona.replace('_', ' ')}. Your head points {side(self.facing[0])}. Nothing new for {self.quiet:.1f} s."]
        for s in self.sights:
            seen = "in view" if s.ago < NOW_S else f"last seen {s.ago:.1f} s ago"
            out.append(f"{s.id} {s.name}, {side(s.bearing)}, about {s.distance:.1f} m, {seen}, known {s.known:.1f} s" + ("" if not s.signs else ": " + ", ".join(s.signs)))
        for h in self.sounds:
            out.append(f"Sound {h.ago:.1f} s ago, {side(h.bearing)}, {h.loud}: {h.what} ({h.sure:.0%})" + (f", maybe {h.maybe}" if h.maybe else "") + (f", {h.like_before} like it before" if h.like_before else ""))
        for v in self.voices:
            out.append(f"{v.id}, {side(v.bearing)}{f', near {v.near}' if v.near else ''}{', talking over you' if v.over_me else ''}: \"{v.words}\" " + ("(still talking)" if not v.quiet else f"(finished {v.quiet:.1f} s ago)"))
        for m in self.music:
            out.append(f"{m.kind.capitalize()} {side(m.bearing)}, started {m.ago:.1f} s ago" + (f", about {m.bpm:.0f} beats a minute" if m.bpm else "") + ("" if m.going else f", stopped {m.quiet:.1f} s ago"))
        out += [f"You said {o['ago']:.1f} s ago: \"{o['words']}\"" + (" (still speaking)" if o["speaking"] else " (you were cut off)" if o["cut"] else "") for o in self.own]
        if self.orders:
            out.append(f"Asked {self.orders.ago:.1f} s ago ({self.orders.kind}): {self.orders.text}")
        return "\n".join(out)


def signs_of(moves) -> list[str]:
    """The same in plain words."""
    out = []
    if abs(drift := moves.get("drift", 0)) > 6:
        out.append("moving " + ("left" if drift > 0 else "right"))
    growth = moves.get("growth", 1)
    out += ["coming closer"] if growth > 1.18 else ["moving away"] if growth < 0.84 else []
    if moves.get("facing", 1) < 0.5:
        out.append("face turned away or down")
    if abs(roll := moves.get("roll", 0)) > 9:
        out.append("head tilted to the " + ("right" if roll > 0 else "left") + " of the picture")
    # A nod comes back once. A shake goes to both sides first.
    if moves.get("nods", 0) >= 1 and moves["nods"] > moves.get("shakes", 0):
        out.append("nodding")
    elif moves.get("shakes", 0) >= 2:
        out.append("shaking their head")
    elif moves.get("sway", 0) > SWAY_M and abs(moves.get("drift", 0)) < 6:
        out.append("swaying")
    if "raised" in moves:
        out.append("a hand at the head" if moves["raised"] < 0.95 else
                   f"a raised hand moving side to side, {moves['swings']:.0f} turns" if moves["swings"] > 1 else "a raised hand")
    if moves.get("claps", 0) >= 3:
        out.append("both hands moving together and apart")
    elif "raised" not in moves and moves.get("reach", 0) > 0.8:
        out.append("a hand moving in front")
    return out


def steady(x):
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x, 1, "edge"), 3), 1)


def hand_spots(row):
    """The middle of each hand in head heights from the middle of the head, down positive, or None for one that is not seen."""
    if not row.head:
        return None, None
    x, y, tall = (row.head[0] + row.head[2]) / 2, (row.head[1] + row.head[3]) / 2, max(row.head[3] - row.head[1], 1e-3)
    return tuple(h and (((h[0] + h[2]) / 2 - x) * FOCAL[1] / FOCAL[0] / tall, ((h[1] + h[3]) / 2 - y) / tall) for h in row.hands)


def attends(pictures) -> float:
    """0 to 1: whether somebody has their face toward Loopy, from (when, facing, turned aside) of each picture in which it was read.

    One in profile has turned away. But every nod takes the chin down, and so it has to stay down for a while to mean that
    they are looking at something else.
    """
    out, up = [], -math.inf
    for at, facing, aside in pictures:
        up = at if facing else up
        out.append(facing or not aside and at - up < NOD_S)
    return float(np.median(out[-5:] or [0]))


def regards(moves) -> bool:
    """Whether somebody looks at Loopy now: into its eyes if anybody can tell that, and otherwise by the way their head points."""
    contact = moves.get("contact")
    return contact > 0 if contact is not None else moves.get("facing", 1) >= .5 and moves.get("aside", 0) < ASIDE_DEG


def turns(x, step):
    """Frames where a signal has come back by ``step`` from its last extreme."""
    found, low, high, way = [], x[0], x[0], 0
    for i, v in enumerate(x):
        low, high = min(low, v), max(high, v)
        if way >= 0 and high - v > step:
            found += [i] if way else []
            way, low = -1, v
        elif way <= 0 and v - low > step:
            found += [i] if way else []
            way, high = 1, v
    return found


def sways(x, step):
    return turns(np.asarray(x, float), step) if len(x) > 2 else []


def named(words) -> int:
    """How often Loopy's name is in these words."""
    return sum(w.strip(".,!?\"").lower() == "loopy" for w in words.split())


def _plain(kind):
    return kind.replace("_", " ").replace(" and ", " or ").lower()

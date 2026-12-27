"""Types, vocabulary, clocks and splits shared by the v70 gym, teacher, models and scorer.

Everything here is plain data. Poses are float32 rows in ``FIELDS`` order: roll, pitch, yaw,
body, right, left in degrees, then x, y, z in metres. One tick is 20 ms.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass, field

from loopy.judgment.reaction import (
    DETERMINISTIC,
    MOODS,
    MUSICAL,
    PHASES,
    SKILLS,
    Reaction,
)
from loopy.motion.expression import CLAMP, FIELDS, SLEW

HZ = 50
MOTION_EVERY = 4  # ticks between motion refreshes (12.5 Hz)
HORIZON = 50  # ticks predicted ahead
RATE = 16000
SERVO_LAG_S = 0.20  # from a command to the head being there
CAMERA_LAG_S = 0.40  # from an exposure to the picture being here
MIC_LAG_S = 0.37  # the same for sound
TRACK_FPS = 15
MAX_TRACKS = 6

SPLITS = ("train", "dev", "sealed")


@dataclass(frozen=True)
class Delays:
    """Seconds from when something happens until Loopy can know of it. Its own words and orders it knows at once."""

    sight: float  # what the eyes read in a picture, counted from its exposure
    sound: float  # a row of hearing and what it shows, such as a bang
    words: float  # the text of a word, counted from its end
    name: float = MIC_LAG_S + 0.6  # what kind of sound it was, a laugh for example, counted from its beginning


# Measured on the owner's robot and Mac in December 2026. ``today`` has the quick recogniser that is being built for the
# body, which needs about 0.35 s for a word. ``cloud words`` waits for the conversation's transcript instead.
#
# ``quick ears`` is for the way past the 200 ms that Play holds every packet back for (``loopy.devices.quick_media``). It
# was measured with ``tools/robot/delays.py`` between the Mac's speaker and the robot with its motors off, in eight
# rounds of 45 s over one connection. A clap was told of after 0.18 s (16 of 16, by the other way 0.42) and a bang after 0.25 (6 of 32 only, 0.49), so ``sound`` is ``today``'s less the 0.21 s that the frames came
# sooner. ``words`` is the median of 24 and ``name`` that of 71. The head lay tucked and saw nothing: ``sight`` is still
# what ``today`` says, a guess. Trained ears and frozen comparisons were made with ``today``, so that stays the default.
DELAY_SETS = {"today": Delays(0.43, 0.45, MIC_LAG_S + 0.35), "cloud words": Delays(0.43, 0.45, 1.5), "quick ears": Delays(0.43, 0.24, 0.23, 0.71)}
DELAYS = DELAY_SETS[os.environ.get("LOOPY_V70_DELAYS", "today")]  # chosen here and nowhere else

EVENT_KINDS = (
    "arrive", "leave", "approach", "wave", "reach", "point", "show_object", "drop_object",
    "take_object", "move_object", "pet", "look_away", "laugh", "clap", "dance", "conduct",
    "tilt_head", "tap_rhythm", "speech", "overlap", "quoted", "correction", "punchline",
    "bang", "odd_sound", "alarm", "voice_offscreen", "music_start", "music_stop", "drop",
    "tempo_change", "silence", "own_speech", "directive", "nothing",
)


@dataclass(frozen=True)
class Event:
    """Ground truth for the generator and the scorer. The teacher never sees this record."""

    t: float  # first instant the evidence is physically present
    kind: str
    about: str = ""
    bearing: float | None = None
    salience: float = 0.5
    end: float | None = None
    text: str = ""
    evident: float | None = None  # first instant the meaning can be told apart (>= t)

    def __post_init__(self):
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"unknown event {self.kind}")


@dataclass
class Actor:
    id: str
    kind: str  # person, pet, object
    asset: str
    # rows of (t, room bearing deg, elevation deg, distance m); linear between rows
    path: list[tuple[float, float, float, float]]
    actions: list[tuple[float, float, str]] = field(default_factory=list)
    voice: str = ""


@dataclass
class Sound:
    t: float
    asset: str
    label: str
    bearing: float
    gain_db: float = 0.0
    end: float | None = None


@dataclass
class Speech:
    t: float
    who: str  # "loopy" or an actor id
    text: str
    asset: str = ""
    words: list[tuple[str, float, float]] = field(default_factory=list)  # relative to t
    tone: str = "neutral"


@dataclass
class Music:
    t: float  # negative when it was already playing as the scene opened
    asset: str
    end: float
    bearing: float = 0.0
    gain_db: float = -6.0
    beats: list[float] = field(default_factory=list)  # episode seconds, exact
    downbeats: list[float] = field(default_factory=list)
    pauses: list[tuple[float, float]] = field(default_factory=list)  # when the song itself falls silent
    drops: list[float] = field(default_factory=list)


@dataclass
class Directive:
    """A System 2 message. ``steps`` follows the ``perform`` tool; text may stand alone."""

    t: float
    text: str = ""
    steps: list[dict] = field(default_factory=list)
    kind: str = "perform"  # perform, state, stop, hold, release
    modes: tuple[float, float, float] | None = None  # valence, arousal, exploration


@dataclass
class Situation:
    id: str
    split: str
    family: str
    seconds: float
    room: str
    perch: str
    persona: str
    seed: int
    modes: tuple[float, float, float] = (0.2, 0.5, 0.5)
    # Branches share every perceivable byte before ``diverge`` with their siblings.
    opening: str = ""
    diverge: float = 0.0
    actors: list[Actor] = field(default_factory=list)
    sounds: list[Sound] = field(default_factory=list)
    speech: list[Speech] = field(default_factory=list)
    music: list[Music] = field(default_factory=list)
    directives: list[Directive] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    def __post_init__(self):
        if self.split not in SPLITS:
            raise ValueError("unknown split")

    def json(self):
        return asdict(self)


def situation(data: dict) -> Situation:
    d = dict(data)
    for key, kind in (("actors", Actor), ("sounds", Sound), ("speech", Speech),
                      ("music", Music), ("directives", Directive), ("events", Event)):
        d[key] = [kind(**row) for row in d.get(key, ())]
    d["modes"] = tuple(d.get("modes", (0.2, 0.5, 0.5)))
    return Situation(**d)


def split_of(name: str, *, dev: float = 0.1, sealed: float = 0.15) -> str:
    """Stable assignment for assets: people, voices, sound classes, songs, objects, templates."""
    u = int.from_bytes(hashlib.sha256(("v70:" + name).encode()).digest()[:8], "big") / 2**64
    return "sealed" if u < sealed else "dev" if u < sealed + dev else "train"


__all__ = [k for k in dir() if not k.startswith("_")]
_ = (CLAMP, FIELDS, SLEW, DETERMINISTIC, MOODS, MUSICAL, PHASES, SKILLS, Reaction)

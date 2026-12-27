"""The words for what Loopy can do, and one answer to a moment. System 2, the gym and Play share them."""

from __future__ import annotations

from dataclasses import dataclass

# What Loopy decides to do. Each skill is realized by motion_stream from human clips,
# parametric beats or a gaze target. Keep names short: System 2 reads them.
SKILLS = (
    # attention
    "look", "glance", "inspect", "follow", "scan", "double_take", "side_eye", "check_in",
    # conversation
    "nod", "shake", "tilt", "lean_in", "lean_back", "listen", "think", "agree_big", "doubt",
    # surprise and recovery
    "ear_perk", "ear_flick", "startle", "flinch", "freeze", "recover", "peek",
    # feeling
    "perk_up", "bounce", "wiggle", "giggle", "laugh", "proud", "droop", "bow", "sulk",
    "forgive", "relief", "shy", "awe", "grumble",
    # little dramas
    "sneeze", "doze", "wake_start", "daydream", "caught", "yawn",
    # music and games
    "groove", "sway", "headbang", "antenna_dance", "conducted", "copy_head", "copy_rhythm",
    "wait_turn", "take_bow",
    # deliberate
    "greet", "farewell", "hold", "settle", "still",
    # added later, at the end, so that a trained network's numbers keep their meaning
    "hiccup", "applaud", "shiver",
)
MUSICAL = frozenset({"groove", "sway", "headbang", "antenna_dance", "conducted", "copy_rhythm"})
# Never chosen by a model. The writer and the deterministic request path own these.
DETERMINISTIC = frozenset({"hold"})
PHASES = ("wait", "start", "continue", "revise", "finish")
MOODS = ("calm", "curious", "delighted", "playful", "suspicious", "startled", "tender",
         "sad", "sulky", "shy", "proud", "sleepy")


@dataclass(frozen=True)
class Reaction:
    """One acceptable answer to what Loopy has perceived so far."""

    phase: str
    skill: str
    about: str = ""  # track id, "sound", "speaker", "self" or ""
    bearing: float | None = None  # degrees in the room, when about has a direction
    mood: str = "calm"
    intensity: float = 0.5  # 0..1, size of the movement
    tempo: float = 0.5  # 0..1, slow to quick. A dance takes its pace from the beat it hears, never from here
    hold_s: float = 0.0
    onset: tuple[float, float] = (0.0, 0.6)  # seconds after the evidence is audible or visible
    note: str = ""  # at most six words, for System 2
    weight: float = 1.0

    def __post_init__(self):
        if self.phase not in PHASES or self.skill not in SKILLS or self.mood not in MOODS:
            raise ValueError(f"unknown reaction {self.phase}/{self.skill}/{self.mood}")
        if not (0 <= self.intensity <= 1 and 0 <= self.tempo <= 1 and 0 <= self.hold_s <= 20):
            raise ValueError("reaction strength out of range")
        if len(self.note.split()) > 6 or not 0 <= self.onset[0] <= self.onset[1] <= 10:
            raise ValueError("reaction note or onset out of range")

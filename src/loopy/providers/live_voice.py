"""Whose voice GPT-Live speaks with: one of its own by name, or one that was designed for Loopy.

A designed voice lies on this computer as ~/.local/share/loopy/live-voices/NAME.json, because its id belongs to one OpenAI account:

    {"id": "voice_...", "prompt": "the description it was made from", "gain_db": 1.5, "tone": [[2600, 0.9, -4]]}

``gain_db`` is how much louder than Marin it probably has to be played to sound as loud, and ``sound.level`` finds out the rest. ``tone`` is optional and says what is turned up or down in its
spectrum before anybody hears it (``sound.tone``). The description goes into the instructions as well, as OpenAI advises.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from loopy.sound.tone import checked

OWN = ("marin", "gleam", "meridian", "halo", "vesper", "willow", "stone", "pearl", "quartz", "ripple", "aabha", "delta", "cinder", "beacon")  # GPT-Live's English ones
MOST_DB = 16.  # and no file makes her louder than this against Marin


@dataclass(frozen=True)
class LiveVoice:
    name: str = "marin"
    id: str = ""
    sound: str = ""
    gain_db: float = 0.
    tone: tuple = ()

    @property
    def asked(self):
        """As a session is asked for it."""
        return {"id": self.id} if self.id else self.name

    def is_it(self, answered):
        """Whether the session that has begun has this voice."""
        return isinstance(answered, dict) and answered.get("id") == self.id if self.id else answered == self.name


def folder():
    return Path.home() / ".local/share/loopy/live-voices"


def chosen(name, where=None):
    """The voice of that name. Raises ValueError, so that nobody finds out only when she should speak."""
    if not re.fullmatch(r"[a-z0-9-]{1,40}", str(name)):
        raise ValueError("A voice is named with small letters, digits and dashes")
    file = (where or folder()) / f"{name}.json"
    if not file.exists():
        if name in OWN:
            return LiveVoice(name)
        raise ValueError(f"No voice is called {name}: it is none of GPT-Live's English ones, and {file} is not there")
    try:
        d = json.loads(file.read_text())
        voice = LiveVoice(name, d["id"], " ".join(d["prompt"].split()), float(d.get("gain_db", 0.)), checked(d.get("tone", ())))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as wrong:
        raise ValueError(f"{file} is no voice ({type(wrong).__name__})") from None
    if not re.fullmatch(r"voice_\w{4,80}", voice.id) or not math.isfinite(voice.gain_db) or abs(voice.gain_db) > MOST_DB:
        raise ValueError(f"{file} is no voice (its id or its gain_db)")
    return voice

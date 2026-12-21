"""Reference policy for the sound-emoji tool: what the model may ask for, and when the app says no.

The model picks a sound and says what it is about. The app, not the model, enforces the
rationing and kindness rules from the two research notes, picks a take at random, and
plays it only in a gap. Nothing here touches audio or the robot; wire `decide()` into
whatever owns the speaker.
"""

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

MANIFEST = json.loads((Path(__file__).parent / "library2" / "manifest.json").read_text())
BY_NAME = {e["name"]: e for e in MANIFEST}
NEGATIVE = {"sadness", "disgust", "anger", "fear"}

MIN_GAP_S = 20          # never two sounds closer than this
SAME_SOUND_S = 600      # the same sound at most once in ten minutes
PER_10_MIN = 6          # budget across all sounds
IRONIC_PER_SESSION = 2  # stings wear out fastest
AFTER_DISTRESS_S = 120  # no negative or ironic sound after the person sounded low

TOOL = {
    "type": "function",
    "name": "sound_emoji",
    "description": (
        "Play one short sound instead of, or just after, a few words: Loopy's auditory emoji. "
        "Use rarely, only when the moment clearly fits the sound's 'use' line, and never while "
        "anyone is speaking. 'beat' is a deliberate silent pause. Ironic sounds (" + ", ".join(e["name"] for e in MANIFEST if e["ironic"]) + ") may be about yourself or the "
        "situation, never about the person. The app may decline; if it does, carry on without it.\n"
        + "\n".join(f"- {e['name']} ({e['primary']}, {e['shade']}): {e['use']} Never: {e['never']}" for e in MANIFEST)
    ),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "sound": {"type": "string", "enum": [e["name"] for e in MANIFEST] + ["beat"]},
            "about": {"type": "string", "enum": ["self", "situation", "person"],
                      "description": "Who or what the sound comments on."},
        },
        "required": ["sound", "about"],
        "additionalProperties": False,
    },
}


@dataclass
class Gate:
    muted: bool = False
    played: list = field(default_factory=list)   # [(time, name)]
    ironic_used: int = 0
    distress_at: float = -1e9                     # set by the app when the person sounds low

    def decide(self, sound, about, now, *, someone_speaking=False):
        """→ (file name or None, reason). Records the play when it says yes."""
        if sound == "beat":
            return None, "beat: hold still and say nothing for a second or two"
        e = BY_NAME.get(sound)
        if e is None:
            return None, "unknown sound"
        if self.muted:
            return None, "sounds are muted"
        if someone_speaking:
            return None, "someone is speaking; sounds only go in gaps"
        if e["ironic"] and about == "person":
            return None, "ironic sounds are never aimed at the person"
        if (e["ironic"] or e["primary"] in NEGATIVE) and e["name"] != "there-there" \
                and now - self.distress_at < AFTER_DISTRESS_S:
            return None, "the person sounded low a moment ago"
        if e["ironic"] and self.ironic_used >= IRONIC_PER_SESSION:
            return None, "enough stings for one conversation"
        if self.played and now - self.played[-1][0] < MIN_GAP_S:
            return None, "too soon after the last sound"
        if any(n == sound and now - t < SAME_SOUND_S for t, n in self.played):
            return None, "that one was used recently"
        if sum(now - t < 600 for t, _ in self.played) >= PER_10_MIN:
            return None, "sound budget spent for now"
        self.played.append((now, sound))
        self.ironic_used += e["ironic"]
        return random.choice(e["takes"])["ogg"], "ok"


if __name__ == "__main__":
    g = Gate()
    print(g.decide("tada", "self", 0))
    print(g.decide("clap", "person", 5))            # too soon
    print(g.decide("womp-womp", "person", 30))      # aimed at the person
    print(g.decide("womp-womp", "self", 30))
    print(g.decide("tada", "self", 60))             # same sound cooldown
    g.distress_at = 90
    print(g.decide("crickets", "self", 100))        # after distress
    print(g.decide("there-there", "person", 100))
    print(len(json.dumps(TOOL)), "chars of tool schema")

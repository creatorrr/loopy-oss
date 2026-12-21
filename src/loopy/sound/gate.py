"""App-side rationing. The model asks; this decides whether a take may play."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from loopy.sound.catalog import (
    ABOUT,
    BEAT,
    NEGATIVE,
    by_name,
    load_manifest,
)

MIN_GAP_S = 20.0
SAME_SOUND_S = 600.0
PER_10_MIN = 6
IRONIC_PER_SESSION = 2
AFTER_DISTRESS_S = 120.0


@dataclass
class Gate:
    muted: bool = False
    played: list = field(default_factory=list)
    ironic_used: int = 0
    distress_at: float = -1e9
    rng: random.Random = field(default_factory=random.Random)
    catalog: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.catalog:
            self.catalog = by_name(load_manifest())

    def note_distress(self, now: float) -> None:
        self.distress_at = now

    def check(self, sound, about, now):
        """Return (take filename or None, reason). Does not spend budget."""
        if sound == BEAT:
            return None, "beat: hold still and say nothing for a second or two"
        if about not in ABOUT:
            return None, "unknown about"
        entry = self.catalog.get(sound)
        if entry is None:
            return None, "unknown sound"
        if self.muted:
            return None, "sounds are muted"
        if entry["ironic"] and about == "person":
            return None, "ironic sounds are never aimed at the person"
        if (
            (entry["ironic"] or entry["primary"] in NEGATIVE)
            and entry["name"] != "there-there"
            and now - self.distress_at < AFTER_DISTRESS_S
        ):
            return None, "the person sounded low a moment ago"
        if entry["ironic"] and self.ironic_used >= IRONIC_PER_SESSION:
            return None, "enough stings for one conversation"
        if self.played and now - self.played[-1][0] < MIN_GAP_S:
            return None, "too soon after the last sound"
        if any(name == sound and now - when < SAME_SOUND_S for when, name in self.played):
            return None, "that one was used recently"
        if sum(now - when < 600 for when, _ in self.played) >= PER_10_MIN:
            return None, "sound budget spent for now"
        takes = entry.get("takes") or []
        if not takes:
            return None, "that sound has no takes"
        return self.rng.choice(takes)["ogg"], "ok"

    def commit(self, sound, now):
        """Record a play that has been accepted onto the mixer."""
        entry = self.catalog[sound]
        self.played.append((now, sound))
        if entry["ironic"]:
            self.ironic_used += 1

    def decide(self, sound, about, now):
        """Return (take filename or None, reason). Commits on yes, except beat."""
        take, reason = self.check(sound, about, now)
        if take is not None:
            self.commit(sound, now)
        return take, reason

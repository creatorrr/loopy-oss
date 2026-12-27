"""What Loopy decided, and what its body made of it."""

from __future__ import annotations

from dataclasses import asdict

from loopy.judgment.reaction import Reaction


class Log:
    """Whoever keeps it stamps the time, so a controller cannot claim to have acted earlier than it did."""

    def __init__(self):
        self.now = 0.0
        self.issued, self.labels, self.admissions, self.rejections, self.doing, self.reflexes = [], [], [], [], [], []

    def issue(self, reaction: Reaction, seen_at: float):
        self.issued.append(dict(t=self.now, seen_at=seen_at, **asdict(reaction)))

    def label(self, skill: str, bearing: float | None = None, note: str = ""):
        self.labels.append(dict(t=self.now, skill=skill, bearing=bearing, note=note))

    def admit(self, skill: str):
        self.admissions.append(dict(t=self.now, skill=skill))

    def reject(self, skill: str, reason: str):
        self.rejections.append(dict(t=self.now, skill=skill, reason=reason))

    def reflex(self, kind: str, bearing: float | None, size: float):
        self.reflexes.append(dict(t=self.now, kind=kind, bearing=bearing, size=size))

    def play(self, skill: str, about: str = "", since: float = 0.0, left: float = 0.0, asked: bool = False, copied: float | None = None,
             halted: bool = False, rides: tuple = (), rolls: str = ""):
        """What the body is busy with now, in the fields of ``rules.Doing``. ``asked`` while a request has it,
        ``copied`` is when somebody last did as Loopy had just done, and ``halted`` whether something was stopped just now. ``rides`` is what somebody has done
        on their chair since the last row, as ``motion.ride.Ridden``, and ``rolls`` whoever is rolling about just now."""
        self.doing.append(dict(t=self.now, skill=skill, about=about, since=since, left=left, asked=asked, copied=copied, halted=halted, rides=rides, rolls=rolls))

"""Group nearby speech-bearing readings for the local listener gesture."""

from dataclasses import dataclass, field


@dataclass
class ListeningTurn:
    number: int = 0
    started: float | None = None
    heading: float | None = None
    last_voice: float | None = None
    pending_heading: float | None = None
    pending_since: float = 0.0
    acknowledged: set[str] = field(default_factory=set)

    def observe(self, heading, now):
        """Start a new interval after silence or a sustained change in room bearing."""
        new = self.last_voice is None or now - self.last_voice > 0.85
        self.last_voice = now
        if not new and abs((heading - self.heading + 180) % 360 - 180) > 25:
            if self.pending_heading is None or abs((heading - self.pending_heading + 180) % 360 - 180) > 12:
                self.pending_heading, self.pending_since = heading, now
            if now - self.pending_since < 0.08:
                return False
            new = True
        self.heading = heading
        self.pending_heading = None
        if new:
            self.number += 1
            self.started = now
            self.acknowledged.clear()
        return new

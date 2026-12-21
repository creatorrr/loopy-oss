"""Holding-phrase detector for Gemini extended thinking.

A filler is an utterance whose turnComplete arrives while interactionStatus
is still IN_PROGRESS. The app cannot know in advance; count them per turn.
Do not treat a filler as the reply for expression cues.
"""

from __future__ import annotations

from dataclasses import dataclass


def is_holding_utterance(*, turn_complete: bool, interaction_status: str | None) -> bool:
    if not turn_complete:
        return False
    status = (interaction_status or "").strip().upper().replace("-", "_")
    return status == "IN_PROGRESS"


@dataclass
class HoldingCounter:
    utterances: int = 0
    holdings: int = 0
    turn_holdings: int = 0

    def note(self, *, turn_complete: bool, interaction_status: str | None, idle: bool = False) -> bool:
        holding = is_holding_utterance(
            turn_complete=turn_complete, interaction_status=interaction_status
        )
        if turn_complete:
            self.utterances += 1
            if holding:
                self.holdings += 1
                self.turn_holdings += 1
        if idle:
            self.turn_holdings = 0
        return holding

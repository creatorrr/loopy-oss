"""Loopy persona prompt for the Gemini Live runtime, independent of motion/attention."""

from loopy.prompts.compose import (
    GeminiPrompt,
    SessionCaps,
    character_sheet,
    compose_gemini,
)
from loopy.prompts.fillers import HoldingCounter, is_holding_utterance
from loopy.prompts.texts import (
    BACKEND_BRIEF,
    CARD,
    GREETING,
    MIND_VENDOR,
    MODEL,
    SHEET_VERSION,
    THINKING_LEVEL,
    VOICE,
)

__all__ = [
    "BACKEND_BRIEF",
    "CARD",
    "GREETING",
    "GeminiPrompt",
    "HoldingCounter",
    "MIND_VENDOR",
    "MODEL",
    "SHEET_VERSION",
    "SessionCaps",
    "THINKING_LEVEL",
    "VOICE",
    "character_sheet",
    "compose_gemini",
    "is_holding_utterance",
]

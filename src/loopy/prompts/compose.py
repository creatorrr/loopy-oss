"""Assemble a Gemini Live systemInstruction from independent prompt files.

Does not import reachy_motion or attention.
The character sheet is prompt-lab v12 verbatim, wrapped in live voice rules
and followed by body/tools and session capability lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loopy.paths import CHECKOUT_ROOT
from loopy.prompts.body import (
    CAMERA_OFF,
    MOTION_OFF,
    RECORDED_OFF,
    SEARCH_OFF,
    TRACKING_OFF,
    body_and_tools,
    gemini_tools,
)
from loopy.prompts.capabilities import MEMORY_CONTRACT
from loopy.prompts.texts import (
    LIVE_VOICE_RULES,
    MIND_VENDOR,
    MODEL,
    SHEET_VERSION,
    THINKING_LEVEL,
    VOICE,
)

ROOT = Path(__file__).resolve().parent
SHEET_PATH = ROOT / "sheet.md"
LAB_PROMPT = CHECKOUT_ROOT / (
    "research/personality/prompt-lab/prompts/v12.md"
)
ORIGIN_MIND = "The mind is a large AI model made by Google."
_BODY_MARKER = "\nMY BODY AND TOOLS\n"


def character_sheet(*, mind_vendor: str = MIND_VENDOR) -> str:
    text = SHEET_PATH.read_text(encoding="utf-8")
    if mind_vendor != "Google":
        text = text.replace(ORIGIN_MIND, f"The mind is a large AI model made by {mind_vendor}.", 1)
    return text


def lab_character_sheet() -> str | None:
    if not LAB_PROMPT.is_file():
        return None
    full = LAB_PROMPT.read_text(encoding="utf-8")
    if _BODY_MARKER not in full:
        return None
    return full.split(_BODY_MARKER, 1)[0].rstrip() + "\n"


@dataclass(frozen=True, slots=True)
class SessionCaps:
    camera: bool = True
    motion: bool = True
    tracking: bool = False
    search: bool = True
    recorded_moves: bool = False
    sounds: bool = False
    mind_vendor: str = MIND_VENDOR
    # ER plus the local object tracker own "look at <thing>" (--er on --er-track on).
    object_looks: bool = False
    er_gestures: bool = False
    gemma_body: bool = False
    conversational_body: bool = False
    body_reactions: tuple[str, ...] = ()
    performance_cues: tuple[str, ...] = ()  # what a composed performance may wait for


@dataclass(frozen=True, slots=True)
class GeminiPrompt:
    system_instruction: str
    tools: tuple[dict, ...]
    sheet_version: str = SHEET_VERSION
    model: str = MODEL
    voice: str = VOICE
    thinking_level: str = THINKING_LEVEL


def compose_gemini(caps: SessionCaps | None = None, *, model: str = MODEL) -> GeminiPrompt:
    caps = caps or SessionCaps()
    implicit_request = model == "gemini-3.8-live"
    recorded = caps.motion and caps.recorded_moves
    tracking = caps.motion and caps.tracking
    text = LIVE_VOICE_RULES + "\n\n" + character_sheet(mind_vendor=caps.mind_vendor).rstrip("\n")
    text += "\n\n" + MEMORY_CONTRACT
    text += "\n\n" + body_and_tools(
        motion=caps.motion and not (caps.er_gestures or caps.gemma_body),
        tracking=tracking,
        search=caps.search,
        recorded_moves=recorded,
        sounds=caps.sounds,
        object_looks=caps.motion and caps.object_looks,
    ).rstrip("\n")
    if not caps.camera:
        text += "\n" + CAMERA_OFF
    if not caps.motion:
        text += "\n" + MOTION_OFF
    elif caps.conversational_body and caps.gemma_body:
        person_request = (
            "call direct_body immediately using their movement words. The default purpose is request. "
            if implicit_request else "call it promptly with purpose=request. Carry their movement words into ONE instruction: "
        )
        speech_example = (
            "For 'nod twice and say yes', call direct_body(instruction='Nod twice.') once, then say yes. "
            "'Again' is another request. When someone asks for a movement, it belongs to their request "
            "even if I speak at the same time. " if implicit_request else ""
        )
        text += ("\nI speak and choose intentions. My learned body controller continuously watches and listens. "
                 "Use direct_body freely for a purposeful look or gesture. For a person's movement request, "
                 f"{person_request}'tilt your head to your right and hold it' is a sideways roll and hold; 'nod twice' is two nods. "
                 f"Keep side, count, tempo, size and hold together. {speech_example}"
                 "Ask a short question if I genuinely cannot hear the request. "
                 "For 'stay still while talking', send 'Hold your head still.' with hold_across_interruptions=true before speaking. "
                 "For permission to move again, use purpose=release to resume autonomous listening immediately. Use set_body_state for sustained demeanor. I can become curious during a hold. "
                 "Speak naturally as the body acts. Acceptance confirms a handoff. Measured body updates, a fresh HUD, "
                 "and fixed edges in the camera view help me tell roll from turning. Report only what I can verify.")
        text += (" Only for purpose=request with a matching movement, set movement, cycles, speed and size. "
                 "For two quick small nods use movement=nod, cycles=2, speed=fast, size=small. "
                 "For tilt right and stay there use movement=tilt_right, endpoint=hold. "
                 "Use the instruction alone for waves and novel gestures.")
        if caps.object_looks:
            text += (" For named objects, including finding one again or following it, let Robotics ER "
                     "handle the entire look. Skip direct_body for these. The latest object_tracking state "
                     "supersedes older views. If unconfirmed, say you lost sight of it or are still looking. "
                     "Only give a current location when tracking and the newest camera image agrees. "
                     "Never claim sight of a hidden object.")
        if caps.body_reactions:
            text += " My available local reactions include " + ", ".join(caps.body_reactions) + "."
        if "word-timed speech gestures" in caps.body_reactions:
            text += (" For a deliberate accent on my own words send only purpose=speech_accent, instruction, "
                     "the exact short phrase and gesture. System 1 can already nod on yes, shake on no and show doubt or pleasure. "
                     "One matching movement counts once. A person's 'again' is a fresh request.")
    elif caps.gemma_body:
        text += ("\nUse direct_body(instruction, affect) for deliberate looks and gestures. Acceptance confirms "
                 "the handoff. Check the camera before describing movement. A tilt changes the angle of fixed upright edges.")
    elif caps.er_gestures:
        text += ("\nGemini Robotics ER handles all looks and gestures, including explicit requests. "
                 "Speak naturally while it acts. Use [BODY RESULT] for playback outcomes. "
                 "Never claim a queued gesture has finished. The simulator webcam stays fixed.")
    elif not tracking:
        text += "\n" + TRACKING_OFF
    if caps.motion and not recorded:
        text += "\n" + RECORDED_OFF
    if not caps.search:
        text += "\n" + SEARCH_OFF
    return GeminiPrompt(
        system_instruction=text + "\n",
        model=model,
        tools=tuple(
            gemini_tools(
                motion=caps.motion and not caps.er_gestures, gemma_body=caps.gemma_body, conversational_body=caps.conversational_body,
                speech_accents="word-timed speech gestures" in caps.body_reactions, implicit_request=implicit_request, tracking=tracking,
                search=caps.search,
                recorded_moves=recorded,
                sounds=caps.sounds,
                object_looks=caps.motion and caps.object_looks,
            )
        ),
    )

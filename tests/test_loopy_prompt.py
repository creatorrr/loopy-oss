import ast
import re
from pathlib import Path

import pytest

from loopy.prompts import (
    BACKEND_BRIEF,
    CARD,
    GREETING,
    SHEET_VERSION,
    HoldingCounter,
    SessionCaps,
    character_sheet,
    compose_gemini,
    is_holding_utterance,
)
from loopy.prompts.body import CAMERA_OFF, MOTION_OFF, RECORDED_OFF, TRACKING_OFF
from loopy.prompts.compose import LAB_PROMPT, lab_character_sheet
from loopy.prompts.texts import LIVE_VOICE_RULES

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parent / "src/loopy/prompts"
FORBIDDEN = re.compile(r"world.famous|snoopy|wall-?e|woodstock|roof|doghouse|peanuts", re.I)
REACHY_IMPORTS = {"loopy.motion.motion", "loopy.perception.attention", "loopy.perception.face_worker"}


def _function_decls(prompt):
    decls = []
    for tool in prompt.tools:
        decls.extend(tool.get("functionDeclarations") or [])
    return decls


def test_sheet_is_lab_v12_without_the_placeholder():
    sheet = character_sheet()
    assert sheet.startswith("You are Loopy.")
    assert sheet.rstrip().endswith("Speak English.")
    assert "MY BODY AND TOOLS" not in sheet
    assert "The mind is a large AI model made by Google." in sheet
    lab = lab_character_sheet()
    if lab is None:
        pytest.skip(f"lab prompt missing: {LAB_PROMPT}")
    assert sheet == lab


def test_compose_matches_attached_tools_and_capability_lines():
    default = compose_gemini()
    assert default.system_instruction.startswith(LIVE_VOICE_RULES)
    assert character_sheet().rstrip() in default.system_instruction
    assert "queued is not" in default.system_instruction
    assert "done;" in default.system_instruction
    assert "backend" not in default.system_instruction.lower()
    assert "delegat" not in default.system_instruction.lower()
    assert CAMERA_OFF not in default.system_instruction
    assert MOTION_OFF not in default.system_instruction
    assert TRACKING_OFF in default.system_instruction
    assert RECORDED_OFF in default.system_instruction
    motion, queue, emotion = _function_decls(default)
    assert motion['name'] == 'move_view' and emotion['name'] == 'set_emotion'
    assert all(d['behavior'] == 'NON_BLOCKING' for d in (motion, queue, emotion))
    assert queue['name'] == 'queue_moves'
    moves = queue['parameters']['properties']['moves']
    assert moves['type'] == 'ARRAY' and int(moves['minItems']) == 1 and int(moves['maxItems']) == 8
    assert moves['items']['properties']['vertical']['maximum'] == 30
    props=motion['parameters']['properties']
    assert props['horizontal']['minimum'] == -70 and props['horizontal']['maximum'] == 70
    assert props['vertical']['minimum'] == -30 and props['vertical']['maximum'] == 30
    assert emotion['parameters']['properties']['valence']['minimum'] == -1
    assert len(emotion['parameters']['properties']['emotion']['enum']) == 8
    assert any('googleSearch' in tool for tool in default.tools)
    assert _function_decls(compose_gemini(SessionCaps(tracking=True, recorded_moves=True))) == [motion, queue, emotion]
    assert 'robot_motion' not in default.system_instruction
    assert 'robot_express' not in default.system_instruction
    assert 'move_view(vertical=15, horizontal=20)' in default.system_instruction
    assert 'not intensity' in default.system_instruction
    assert 'It visits vertical offsets +10, -10, +10, 0' in default.system_instruction
    assert 'same RIGHT/UP-positive units' in default.system_instruction

    off = compose_gemini(SessionCaps(camera=False, motion=False, search=False))
    assert CAMERA_OFF in off.system_instruction
    assert MOTION_OFF in off.system_instruction
    assert "Web search is unavailable this session" in off.system_instruction
    assert "robot_motion" not in off.system_instruction
    assert "googleSearch" not in off.system_instruction
    assert off.tools == ()
    assert off.sheet_version == "2.2.0"
    assert off.thinking_level == "MEDIUM"
    assert off.model == "gemini-3.8-live-extended-thinking"


def test_secondary_texts_are_not_recitation_bait():
    assert SHEET_VERSION == "2.2.0"
    assert "Reachy" not in GREETING and "Diwank" not in GREETING  # it greeted every stranger by the name of its owner
    assert "cannot see" not in CARD.lower()
    assert '"' not in CARD and "'" not in CARD
    assert len(CARD.split()) < 110
    assert "never a reason to hide an error" in BACKEND_BRIEF


@pytest.mark.parametrize("caps", [SessionCaps(tracking=True), SessionCaps(camera=False, motion=False)])
def test_live_voice_rules_wrap_the_unchanged_character_sheet_for_every_capability(caps):
    prompt = compose_gemini(caps).system_instruction
    assert prompt.startswith(LIVE_VOICE_RULES + "\n\n")
    assert prompt.count(character_sheet().rstrip()) == 1
    assert "English is your only fluent spoken language" in prompt
    assert "answer Hindi in English" in prompt
    assert "do not converse\nin Spanish" in prompt
    assert "say a few dry words in\ncharacter" in prompt
    assert "Do not finish or restart the old bit" in prompt


def test_movement_rules_leave_something_to_say_after_a_tool_result():
    """Forbidding speech after a successful movement result makes Gemini Live extended thinking
    answer "a system error occurred" instead (research/measurements/
    gemini-live-tool-followup-probe-2026-09-27.md). Keep the no-claim and failure rules."""
    flat = " ".join(compose_gemini(SessionCaps(tracking=True, sounds=True)).system_instruction.split())
    for banned in (
        "perform the gesture silently",
        "needs no spoken acknowledgement",
        "acknowledgement is internal",
        "I do the gesture silently",
        "Never announce movement preparation, progress, queue status or completion",
    ):
        assert banned not in flat
    assert "After a successful movement-tool result, say a few dry words in character" in flat
    assert "never call a queued movement done" in flat
    assert "After a queue acknowledgement I say a few dry words of my own" in flat
    assert "I never say a movement happened until the tool result says so" in flat
    assert "Explain a failed or unavailable action briefly and honestly" in flat
    assert "Failure still gets a brief, honest explanation" in flat


def test_no_source_character_names_and_no_runtime_imports():
    for path in PACKAGE.rglob("*"):
        if path.suffix not in {".py", ".md"}:
            continue
        assert not FORBIDDEN.search(path.read_text(encoding="utf-8")), path.name
        if path.suffix != ".py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                continue
            assert names.isdisjoint(REACHY_IMPORTS), path.name


def test_holding_utterance_is_turn_complete_while_in_progress():
    assert is_holding_utterance(turn_complete=True, interaction_status="IN_PROGRESS")
    assert is_holding_utterance(turn_complete=True, interaction_status="in-progress")
    assert not is_holding_utterance(turn_complete=True, interaction_status="IDLE")
    assert not is_holding_utterance(turn_complete=False, interaction_status="IN_PROGRESS")
    counter = HoldingCounter()
    assert counter.note(turn_complete=True, interaction_status="IN_PROGRESS")
    assert counter.note(turn_complete=True, interaction_status="IN_PROGRESS")
    assert not counter.note(turn_complete=True, interaction_status="IDLE", idle=True)
    assert (counter.utterances, counter.holdings, counter.turn_holdings) == (3, 2, 0)


def test_origin_vendor_swap_is_the_only_sheet_edit():
    swapped = character_sheet(mind_vendor="OpenAI")
    assert "made by OpenAI" in swapped
    assert "made by Google" not in swapped
    assert character_sheet().replace(
        "The mind is a large AI model made by Google.",
        "The mind is a large AI model made by OpenAI.",
        1,
    ) == swapped

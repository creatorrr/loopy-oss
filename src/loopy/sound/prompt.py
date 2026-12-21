"""First-person prompt block and Gemini Live tool for sound emoji.

Volume, duration and start offset are not model parameters. The mixer owns
those. The model picks a named sound and who it is about.
"""

from __future__ import annotations

from loopy.sound.catalog import (
    ABOUT,
    BEAT,
    ironic_names,
    load_manifest,
    names,
)

SOUNDS_OFF = (
    "Sound emoji are unavailable this session. I do not call sound_emoji "
    "or imitate those sounds with my voice."
)

_INTRO = """SOUND EMOJI
I have a small set of short non-speech sounds I can play through the speaker,
the way a person drops an emoji into a message. They are not my speaking voice.
I call sound_emoji only when a moment clearly fits that sound's use line. I do
not make the sound with my mouth, I do not announce that I am playing it, and
I do not use it as a substitute for an answer.

The application chooses the take, the loudness and the exact moment. It starts
the sound in a gap after speech so it does not talk over anyone. It may
decline; if it does I continue without the sound and without commenting on the
refusal. A matching small body move may accompany it; I do not narrate that
move, and I do not also call a movement tool for the same beat unless someone
asked for a specific gesture.

Ironic sounds ({ironic}) may be about me or the situation, never about the
person. These are rare punctuation, not a soundtrack. {beat} is a deliberate
silent pause, not a sound."""


def prompt_block(manifest: list[dict] | None = None) -> str:
    entries = manifest or load_manifest()
    ironic = ", ".join(ironic_names(entries)) or "none"
    lines = [
        _INTRO.format(ironic=ironic, beat=BEAT),
        "Catalog:",
    ]
    for entry in entries:
        ironic_mark = ", ironic" if entry.get("ironic") else ""
        lines.append(
            f"- {entry['name']} ({entry['primary']}, {entry['shade']}{ironic_mark}): "
            f"{entry['use']} Never: {entry['never']}"
        )
    return "\n".join(lines)


def sound_function(manifest: list[dict] | None = None) -> dict:
    entries = manifest or load_manifest()
    ironic = ", ".join(ironic_names(entries)) or "none"
    listed = "\n".join(
        f"- {entry['name']} ({entry['primary']}, {entry['shade']}): "
        f"{entry['use']} Never: {entry['never']}"
        for entry in entries
    )
    return {
        "name": "sound_emoji",
        "description": (
            "Play one short non-speech sound in a gap, or a silent beat. "
            "Use rarely, only when the moment fits the sound's use line. "
            f"Ironic sounds ({ironic}) may be about me or the situation, "
            "never about the person. The application may decline.\n"
            + listed
        ),
        "behavior": "NON_BLOCKING",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "sound": {
                    "type": "STRING",
                    "enum": list(names(entries)) + [BEAT],
                },
                "about": {
                    "type": "STRING",
                    "enum": list(ABOUT),
                    "description": "Who or what the sound comments on.",
                },
            },
            "required": ["sound", "about"],
        },
    }


def tool_line(manifest: list[dict] | None = None) -> str:
    entries = manifest or load_manifest()
    catalog = ", ".join(names(entries))
    return (
        f"sound_emoji: play one of {catalog}, or beat for a silent pause. "
        "about is self, situation or person. The application picks take, "
        "level and timing, and may decline. Queued is not yet audible."
    )

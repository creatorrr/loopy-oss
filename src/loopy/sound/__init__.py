"""Loopy sound emoji: prompt, gate, and gap-started mix onto live speaker PCM.

Independent of motion, attention, and the Gemini runtime modules. Wire with
SessionCaps(sounds=True) and SoundPlayer.attach(audio).
"""

from loopy.sound.catalog import BEAT, HERO, library_root, load_manifest, names
from loopy.sound.gate import Gate
from loopy.sound.library import SoundLibrary
from loopy.sound.mix import SidecarMixer
from loopy.sound.player import SoundPlayer
from loopy.sound.prompt import SOUNDS_OFF, prompt_block, sound_function, tool_line

__all__ = [
    "BEAT",
    "HERO",
    "Gate",
    "SOUNDS_OFF",
    "SidecarMixer",
    "SoundLibrary",
    "SoundPlayer",
    "library_root",
    "load_manifest",
    "names",
    "prompt_block",
    "sound_function",
    "tool_line",
]

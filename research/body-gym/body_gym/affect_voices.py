"""Cross the exact same words and voice with different audible emotional delivery."""

import argparse
from pathlib import Path

from .voice_variations import MODEL, synthesize

TEXTS = {
    "train": (
        "There's another one by the window.",
        "Look at the little blue one.",
        "I can see it from here.",
        "That's where it went.",
        "It looks different in this light.",
        "You brought the little box.",
        "I noticed it a moment ago.",
        "The second one is over there.",
        "There's a picture inside.",
        "It's right here on the table.",
        "I remember this part.",
        "That was the last one.",
    ),
    "validation": (
        "The little drawer is open.",
        "They left it beside the cup.",
        "It came around again.",
        "I found the corner piece.",
    ),
    "test": (
        "There it is beside the plant.",
        "You put a ribbon on it.",
        "I can hear it from the hallway.",
        "It has a tiny silver handle.",
        "The green light came back.",
        "I saw the page turn.",
    ),
}
VOICES = {
    "train": ("ash", "coral", "sage", "alloy"),
    "validation": ("fable", "echo"),
    "test": ("nova", "onyx", "shimmer"),
}
DIRECTIONS = {
    "delight": (
        "Light up with unmistakable, genuine delight. Let an audible smile brighten the words.",
        "Sound warmly thrilled by a small surprise, with buoyant melodic lift.",
    ),
    "curiosity": (
        "Be inquisitive. Lean into the observation with a puzzled, rising, searching intonation.",
        "You are quietly fascinated and wondering what this means. Let that question be audible.",
    ),
    "disappointment": (
        "Deliver this with unmistakable, subdued disappointment. Let the pitch and energy fall.",
        "You had hoped for something else. Let the letdown show, gently and without anger.",
    ),
    "plain": (
        "Give this as a matter-of-fact observation in an even conversational voice.",
        "Read this in your normal neutral speaking voice, without emphasis or excitement.",
    ),
}


def requests():
    for split, texts in TEXTS.items():
        for i, text in enumerate(texts):
            for j, voice in enumerate(VOICES[split]):
                for affect, styles in DIRECTIONS.items():
                    yield dict(
                        key=f"{split}/delivery-{i:02d}-{voice}-{affect}",
                        split=split,
                        act=affect,
                        text=text,
                        voice=voice,
                        model=MODEL,
                        instructions=styles[(i + j) % 2]
                        + " Say only the supplied words.",
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    synthesize(parser.parse_args(), requests())

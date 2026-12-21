"""Build the local, chaptered simulator review next to the four release MP4s."""

import json
import sys
from pathlib import Path

from .verify import FILES, read, sha

FILMS = [
    (
        "speech.mp4",
        "Speech",
        "Playful on the left, Stage C on the right. Listen to both endings of the trip.",
        [
            "Only the new controller acts out the question.",
            "Both celebrate. The new gesture starts a little earlier.",
            "A pause, then a double take when the key becomes a spoon.",
            "Watch the pilot’s question turn into Loopy’s own answer.",
            "Listen for the word that changes the second gesture.",
            "Same opening. Compare the ears and the dip at the end.",
            "Both keep still during the directions.",
            "The bow comes just after the quiet final word.",
            "The second look survived the Mac timing test. The first beat sometimes disappeared.",
        ],
    ),
    (
        "mirror.mp4",
        "Mirroring",
        "Current reflex on the left, learned timing on the right. Silent, with a scripted camera signal.",
        [
            "The new response starts while the face is still tilted.",
            "Watch the release when the face drops out of view.",
            "The lean is small. Use the gauge to check the timing.",
            "The face moves back. Watch when each robot follows.",
            "Fewer exposures give the tracker less time to respond.",
            "One answer while the head stays tilted.",
            "A small fidget fools the new controller.",
            "Both ignore the repeated bob.",
        ],
    ),
    (
        "four.mp4",
        "Original four",
        "The Playful version you liked is on the left. These four scenes were kept out of training.",
        [
            "The correction already worked. Both do the same double take.",
            "The new response starts at 4.68 s in the simulation, down from 6.60 s.",
            "One reads as a direct question. The other plays a guest asking it.",
            "Both versions give the same single nod.",
        ],
    ),
    (
        "endings.mp4",
        "New lines",
        "Six scenes from the final check, including a miss and a false reaction. Playful on the left, Stage C on the right.",
        [
            "The baker’s words are followed by Loopy’s own delight.",
            "The second word choice changes the expression after the quote.",
            "A happy host. Loopy can play that part and stop.",
            "Missed cue. Both stay still on “wonderful”.",
            "False reaction. The sadness belongs to the actors.",
            "The word “happy” is mentioned. No extra celebration.",
        ],
    ),
]


def build(root):
    films = []
    for filename, label, intro, notes in FILMS:
        local = root / FILES[filename]
        check = sha(local)
        if sha(root / filename) != check:
            raise ValueError(f"Movie mismatch for {filename}")
        chapters = read(local.with_name("timeline.json"))
        if filename == "four.mp4":
            for c, title in zip(
                chapters,
                ("Upside down", "Cello", "Local library", "Stained glass"),
                strict=True,
            ):
                c["title"] = title
        for c, note in zip(chapters, notes, strict=True):
            c["note"] = note
        films.append(dict(file=filename, label=label, intro=intro, chapters=chapters))
    template = Path(__file__).with_name("review.html").read_text()
    (root / "watch.html").write_text(
        template.replace(
            "__CHAPTERS__",
            json.dumps(films, ensure_ascii=False).replace("<", "\\u003c"),
        )
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))

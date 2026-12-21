"""Paired generated lines for distinct interpretations of a positive delivery."""

import json
import sys
from pathlib import Path

from .clauses import speech_scenes
from .prefix import build

# The bars mark an evaluation landmark. Only the rendered words are audible.
# These are authored expectations for this study, not labels from a user.
LINES = {
    "achievement": (
        "We did it!| The little engine runs on its own.",
        "Hooray!| We finally solved the crossword together.",
        "The play ends with the team saying we did it.",
        "The engine model uses a small brass valve.",
    ),
    "wonder": (
        "Wow, that's amazing!| The whole ceiling lights up.",
        "That's incredible!| A working piano the size of a matchbox.",
        "The listing describes the room as amazing.",
        "The ceiling uses a grid of tiny lamps.",
    ),
    "fondness": (
        "I love that!| A tiny blanket for the toy train.",
        "That is adorable!| Look at those little yellow boots.",
        "The note says she loves the yellow boots.",
        "The toy train is stored in the blue drawer.",
    ),
    "relief": (
        "Phew, what a relief!| The window was already closed.",
        "I'm so relieved| we found the missing button.",
        "The article mentions tax relief for small companies.",
        "The missing button was under the table.",
    ),
    "gratitude": (
        "Thank you so much!| You saved me a seat.",
        "I really appreciate| you remembering my birthday.",
        "The example on the card says thank you.",
        "The ticket has a seat number on the back.",
    ),
    "amusement": (
        "Ha ha, that's hilarious!| The parrot ordered a taxi.",
        "That is so funny!| A hat for every single pea.",
        "The review said the second act was funny.",
        "The taxi arrived at quarter past nine.",
    ),
}
VOICES = ("af_heart", "am_michael")


TRANSFER = {
    "achievement": (
        "It worked!| Our paper kite just cleared the roof.",
        "After six tries we finally won| the lantern race!",
        "The manual calls the second test a success.",
        "The kite string is coiled around a stick.",
    ),
    "wonder": (
        "Unbelievable!| Every single bead is made of ice.",
        "I am amazed| at how fast that little fern grew!",
        "The magazine headline read unbelievable results.",
        "Ferns grow in the shade under trees.",
    ),
    "fondness": (
        "How sweet!| That kitten fell asleep in your pocket.",
        "I absolutely adore| those crooked little pottery ducks.",
        "The caption says the kitten looks sweet.",
        "The pottery class meets on Wednesdays.",
    ),
    "relief": (
        "What a weight off my mind!| The ring is safe.",
        "I'm relieved| the parcel arrived in one piece.",
        "The sign mentions relief from the midday sun.",
        "The parcel weighs two pounds.",
    ),
    "gratitude": (
        "Thanks a million!| You kept my place in line.",
        "I'm really grateful| that you came back for me.",
        "The last line of the speech thanks the editor.",
        "The editor works two evenings a week.",
    ),
    "amusement": (
        "That's hilarious!| The crow just imitated the doorbell.",
        "That joke made me laugh| so hard I snorted!",
        "The narrator called the incident hilarious.",
        "The doorbell runs on two batteries.",
    ),
}


def lines(transfer=False):
    for group, items in (TRANSFER if transfer else LINES).items():
        for index, line in enumerate(items):
            for j, voice in enumerate(("af_alloy", "am_onyx") if transfer else VOICES):
                yield (
                    f"{group}-{index}-{j}",
                    line,
                    voice,
                    "delight" if index < 2 else "wait",
                    group,
                )


def scenes(root, panel="palette"):
    name = root / panel
    rows = json.loads((name / "catalog.json").read_bytes())
    for item, expected in zip(rows, lines(panel == "registers"), strict=True):
        if tuple(item[k] for k in ("id", "line", "voice", "goal", "group")) != expected:
            raise ValueError("Changed speech panel")
    yield from speech_scenes(name, len(rows))


if __name__ == "__main__":
    if "--transfer" in sys.argv:
        build(Path(sys.argv[1]), "registers", lambda: lines(True))
    else:
        build(Path(sys.argv[1]), "palette", lines)

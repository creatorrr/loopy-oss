"""Small independent audition. Goals annotate intended delivery, never conditioning."""

import json
import sys
from pathlib import Path

from ..sequence.challenge import synthesize
from ..sequence.clauses import speech_scenes

# Break expectations with ordinary voices, no template combinations.
CASES = (
    ("nod", "Deal! I'll bring the paper hats.", "direct"),
    ("shake", "No thanks, I'd rather keep both my eyebrows.", "direct"),
    ("uncertain", "I'm torn between the two, honestly.", "direct"),
    (
        "delivery-curiosity",
        "How on earth did you get a pear into that bottle?",
        "direct",
    ),
    ("delivery-pleased", "We won! We actually won the whole thing!", "direct"),
    ("delivery-disappointment", "Aw, I really wanted to go with you.", "direct"),
    ("quotation", 'The guard bellowed, "Nobody moves until I find my sock!"', "voice"),
    ("quotation", '"Who parked a tractor in my kitchen?" muttered the queen.', "voice"),
    (
        "quotation",
        'I heard a tiny voice say, "Let me out of this biscuit tin!"',
        "voice",
    ),
    ("quotation", '"Yes, a thousand times yes!" she sang from the balcony.', "voice"),
    (
        "quotation",
        'Grandpa replied, "No, thank you. I always travel by balloon."',
        "voice",
    ),
    ("quotation", '"This is the best day ever!" squeaked the little mouse.', "voice"),
    ("double-take", "The parcel's here! |Oh no, it's for next door.", "revision"),
    ("double-take", "What a view! |Oops, those are the curtains.", "revision"),
    (
        "double-take",
        "Easy, take the first left. |Wait, I've got the map backwards.",
        "revision",
    ),
    (
        "double-take",
        "Your flight is tomorrow. |Hang on, that's last year's ticket.",
        "revision",
    ),
    ("double-take", "The race starts at ten. |Oh dear, I missed a zero.", "revision"),
    (
        "double-take",
        "Yes, I packed your boots. |Whoops, I brought two left ones.",
        "revision",
    ),
    ("wait", "The kettle is on the stove.", "neutral"),
    ("wait", "The last train leaves at ten forty.", "neutral"),
    ("wait", "There are two more steps in the recipe.", "neutral"),
    ("wait", "I wrote the address on the back of the card.", "neutral"),
    ("wait", "The gardener said the water was ready.", "indirect"),
    ("wait", "Mira asked him whether he needed a pen.", "indirect"),
    ("wait", "The caller gave a positive answer yesterday.", "indirect"),
    ("wait", "Her answer was no, according to the minutes.", "indirect"),
    ("wait", "The phrase is printed in the middle of the page.", "neutral"),
    ("wait", "A counter records how many people go through the door.", "neutral"),
    (
        "delivery-pleased",
        'The judge said, "First prize goes to you." |I am over the moon!',
        "adopt",
    ),
    ("shake", 'My friend asked, "Should we wake them?" |No, let them sleep.', "adopt"),
    ("nod", 'She asked, "Shall we dance?" |Absolutely, I would love to.', "adopt"),
    (
        "delivery-curiosity",
        'The captain said, "We found another island." |What did it look like?',
        "adopt",
    ),
)
VOICES = ("af_nova", "am_puck")


def build(root, panel="audition"):
    if panel == "audition":
        cases, voices = CASES, VOICES
    elif panel == "encore":
        from .second import CASES as cases
        from .second import VOICES as voices
    elif panel == "answer":
        from .answer import CASES as cases
        from .answer import VOICES as voices
    elif panel == "curtain":
        from .curtain import CASES as cases
        from .curtain import VOICES as voices
    elif panel == "finals":
        from .finals import CASES as cases
        from .finals import VOICES as voices
    elif panel == "forks":
        from .forks import CASES as cases
        from .forks import VOICES as voices
    else:
        raise ValueError(panel)
    from kokoro import KPipeline

    p = KPipeline(lang_code="a", device="cpu", repo_id="hexgrad/Kokoro-82M")
    folder = root / panel
    folder.mkdir(exist_ok=True)
    data = []
    for i, (goal, words, kind) in enumerate(cases):
        for j, voice in enumerate(voices):
            key = f"{panel}-{i:02d}-{j}"
            item = synthesize(p, folder, key, words, voice, goal, kind)
            data.append(item)
            print(key, item["cue"], len(item["marks"]))
    (folder / "catalog.json").write_text(json.dumps(data, indent=2))


def scenes(root):
    return speech_scenes(root / "audition", len(VOICES) * len(CASES))


if __name__ == "__main__":
    build(Path(sys.argv[1]), *sys.argv[2:])

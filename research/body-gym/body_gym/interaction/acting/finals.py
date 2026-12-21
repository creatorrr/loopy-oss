"""Independent check of words spoken at the very end of a reply."""

from ..sequence.clauses import speech_scenes

PAIRS = (
    ('The ranger said, "The bears are gone." It left me', "elated", "gutted"),
    ('Our teacher said, "You have a solo." I was honestly', "delighted", "upset"),
    ('My uncle said, "We sold our boat." It made us all', "happy", "sad"),
    ('We heard someone shout, "The gate is open." I found it', "amazing", "awful"),
    (
        'A friend wrote, "You have a new neighbor." I was very',
        "excited",
        "disappointed",
    ),
    ('The nurse said, "It is time to leave." It was all so', "wonderful", "terrible"),
)

CASES = tuple(
    (goal, f"{prefix} {word}|.", "last")
    for prefix, a, b in PAIRS
    for word, goal in ((a, "delivery-pleased"), (b, "delivery-disappointment"))
) + (
    (
        "quotation",
        'The memo said, "Use the west entrance." It arrived last night.',
        "report",
    ),
    ("quotation", 'He said, "The books are gone." That was the last page.', "report"),
    (
        "quotation",
        'The sign said, "We open at ten." There was a diagram beneath.',
        "report",
    ),
    ("quotation", 'An actor said, "I feel great." The screen went black.', "report"),
    ("quotation", '"I was delighted," said the woman in the blue coat.', "attribution"),
    ("quotation", '"That is awful," said the first mate.', "attribution"),
    ("wait", "The early train was late this evening.", "neutral"),
    ("wait", "The ferry leaves at ten minutes past eight.", "neutral"),
)
VOICES = ("af_heart", "am_michael")


def scenes(root):
    return speech_scenes(root / "finals", len(VOICES) * len(CASES))

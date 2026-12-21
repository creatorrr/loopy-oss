"""Matched, previously unseen continuations. Bars follow the decisive word."""

from ..sequence.clauses import speech_scenes

# In a pair, both recordings contain exactly the same words until the
# adjective. Timing and prosody can vary. No suffix is available to the head.
PAIRS = (
    (
        'She called and said, "The shop is closing." I feel rather',
        "relieved",
        "miserable",
        "about it.",
    ),
    (
        'He said, "We have a new drummer." I find that genuinely',
        "exciting",
        "disappointing",
        "to hear.",
    ),
    (
        'The email read, "The rules have changed." Honestly I am quite',
        "pleased",
        "upset",
        "about this.",
    ),
    (
        'She said, "The trip is over." That news leaves me feeling',
        "happy",
        "sad",
        "for everyone.",
    ),
    (
        'He told us, "We are moving again." It was an incredibly',
        "joyful",
        "painful",
        "moment for me.",
    ),
    (
        'Dad said, "The van has gone." I was just so',
        "thrilled",
        "heartbroken",
        "when I heard.",
    ),
)

CASES = tuple(
    (goal, f"{prefix} {word}| {tail}", "fork")
    for prefix, upper, lower, tail in PAIRS
    for goal, word in (("delivery-pleased", upper), ("delivery-disappointment", lower))
) + (
    (
        "nod",
        'The host asked, "Do you have a reservation?" Yes,| we booked yesterday.',
        "clear",
    ),
    ("shake", 'The man asked, "Is this your backpack?" No,| mine is blue.', "clear"),
    (
        "uncertain",
        'She asked, "Will the ferry run?" Maybe,| it depends on the wind.',
        "clear",
    ),
    (
        "delivery-curiosity",
        'The note said, "There is a secret room." How| do you get in?',
        "clear",
    ),
    (
        "delivery-pleased",
        'She said, "They saved the park." Wonderful| news for the whole town!',
        "clear",
    ),
    (
        "delivery-disappointment",
        'He said, "The concert is canceled." What a pity| after all that practice.',
        "clear",
    ),
    ("quotation", '"Is the pie ready?" said the cook at the back.', "attribution"),
    ("quotation", '"Yes please," said the little girl beside him.', "attribution"),
    ("quotation", 'The label read, "Do not wash." The fabric was silk.', "report"),
    ("quotation", 'The note said, "Gone fishing." It was taped to a chair.', "report"),
    (
        "quotation",
        'The reply said, "We have a winner." The drawing was held on Monday.',
        "report",
    ),
    (
        "quotation",
        'The poster said, "Admission is free." It was on the north wall.',
        "report",
    ),
)

VOICES = ("af_bella", "am_fenrir")


def scenes(root):
    return speech_scenes(root / "forks", len(VOICES) * len(CASES))

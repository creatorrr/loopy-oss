"""Independent post-quote speech tasks with matched attribution controls."""

from ..sequence.clauses import speech_scenes

CASES = (
    ("nod", 'The porter asked, "Are you ready?" |Yes, bring it over here.', "answer"),
    (
        "nod",
        'She whispered, "We should invite him." |Exactly, I was thinking the same thing.',
        "answer",
    ),
    (
        "shake",
        'The pilot asked, "Can we leave early?" |No, we have to stay until noon.',
        "answer",
    ),
    (
        "shake",
        'A stranger said, "Let us cut in." |Absolutely not, wait your turn.',
        "answer",
    ),
    (
        "delivery-curiosity",
        'The guide said, "Everything is made from wool." |How did they make the windows?',
        "answer",
    ),
    (
        "delivery-curiosity",
        'I got a message saying, "We found it." |What did it look like inside?',
        "answer",
    ),
    (
        "uncertain",
        'The owner said, "It should still fly." |Hmm, I have my doubts about that.',
        "answer",
    ),
    (
        "uncertain",
        'My cousin asked, "Would you go back?" |Maybe, I really cannot decide.',
        "answer",
    ),
    (
        "delivery-pleased",
        'The text read, "We got the apartment!" |I am so excited for them!',
        "answer",
    ),
    (
        "delivery-pleased",
        'She said, "We have a puppy now." |That is the most wonderful news!',
        "answer",
    ),
    (
        "delivery-disappointment",
        'The host said, "There are no more tickets." |What a shame, we came all this way.',
        "answer",
    ),
    (
        "delivery-disappointment",
        'He told me, "The nest is empty." |That makes me really sad.',
        "answer",
    ),
    (
        "quotation",
        '"Are you ready?" asked the porter as he adjusted his cap.',
        "attribution",
    ),
    (
        "quotation",
        '"The next train is full," the station attendant explained.',
        "attribution",
    ),
    ("quotation", '"Do we have to go?" replied the twins.', "attribution"),
    ("quotation", '"That is amazing!" she cried from the next room.', "attribution"),
    ("quotation", '"Maybe it still works," suggested the clockmaker.', "attribution"),
    ("quotation", '"I disagree," said the captain in a quiet voice.', "attribution"),
    (
        "quotation",
        'The display reads, "Free admission." The sign is above the entrance.',
        "report",
    ),
    (
        "quotation",
        'Our guest wrote, "See you there!" The letter came yesterday.',
        "report",
    ),
    ("quotation", 'Ben said, "I am ready." Then the light turned green.', "report"),
    (
        "quotation",
        'The clerk replied, "No problem." The line started moving again.',
        "report",
    ),
    (
        "quotation",
        'Somebody yelled, "Stop the music!" The event ended at midnight.',
        "report",
    ),
    (
        "quotation",
        'The card says, "Thank you!" It has a drawing on the front.',
        "report",
    ),
)
VOICES = ("af_alloy", "am_eric")


def scenes(root):
    return speech_scenes(root / "answer", len(VOICES) * len(CASES))

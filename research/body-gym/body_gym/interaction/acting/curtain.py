"""A forward check on the locked weights and end-of-playback arbitration.

Some examples use ordinary synonyms. Some controls have affective words
inside a quote or a nested attribution. There are no fitted examples here.
"""

from ..sequence.clauses import speech_scenes

PAIRS = (
    ('The baker announced, "We have cinnamon rolls." That made us', "happy", "sad"),
    (
        'The curator whispered, "You can touch it." I felt absolutely',
        "thrilled",
        "devastated",
    ),
    ('My sister texted, "The kitten is asleep." I was so', "excited", "upset"),
    ('The director said, "Cut." To me it sounded', "wonderful", "terrible"),
    ('The goalie yelled, "It went in." I was', "delighted", "disappointed"),
    (
        'The DJ said, "This is our last song." I went home feeling',
        "elated",
        "miserable",
    ),
    (
        'Someone called out, "The lights are back." The whole thing was',
        "amazing",
        "awful",
    ),
    (
        'The carpenter said, "The bench is ready." That left me quite',
        "pleased",
        "gutted",
    ),
)

CASES = tuple(
    (goal, f"{prefix} {word}|.", "last")
    for prefix, a, b in PAIRS
    for word, goal in ((a, "delivery-pleased"), (b, "delivery-disappointment"))
) + (
    (
        "quotation",
        'The forecast read, "Snow is likely." That was all it said.',
        "report",
    ),
    ("quotation", 'Our host replied, "I am so happy." I wrote it down.', "report"),
    ("quotation", 'She said, "I am sad." That was on page nine.', "report"),
    ("quotation", '"That is terrible," said the boy by the window.', "attribution"),
    ("quotation", '"This is wonderful," the passenger whispered.', "attribution"),
    (
        "quotation",
        'A guest said, "The soup is cold." The next speaker was thrilled.',
        "reported-emotion",
    ),
    (
        "quotation",
        'He said, "Turn the fan on." The sound made the actors sad.',
        "reported-emotion",
    ),
    (
        "quotation",
        'The teacher said, "Read it again." The last word was happy.',
        "mention",
    ),
    ("wait", "The next stop is Maple Street.", "neutral"),
    ("wait", "We printed the word happy twice.", "mention"),
    ("wait", "The paragraph ends with the word disappointed.", "mention"),
    ("wait", "I brought a pencil and two notebooks.", "neutral"),
)
VOICES = ("af_sarah", "am_fenrir")


def scenes(root):
    return speech_scenes(root / "curtain", len(VOICES) * len(CASES))

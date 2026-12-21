"""Second locked audition for the incremental policy."""

from ..sequence.clauses import speech_scenes

CASES = (
    ("delivery-curiosity", "When did they start printing maps on napkins?", "direct"),
    ("nod", "Yes please, save me a seat by the window.", "direct"),
    ("shake", "No, I really can't recommend putting jam in the printer.", "direct"),
    ("uncertain", "I'm not convinced either way about this shortcut.", "direct"),
    (
        "delivery-pleased",
        "That's incredible! You fixed the telescope all by yourself!",
        "direct",
    ),
    (
        "delivery-disappointment",
        "I'm sorry. I was hoping the snow would stay a little longer.",
        "direct",
    ),
    (
        "quotation",
        '"What happened to my shadow?" the young magician demanded.',
        "voice",
    ),
    (
        "quotation",
        'A boy at the back yelled, "That was the greatest trick of all time!"',
        "voice",
    ),
    ("quotation", 'The voicemail began, "Please call me as soon as you can."', "voice"),
    ("quotation", '"Absolutely not!" protested the conductor.', "voice"),
    (
        "quotation",
        'His brother sighed, "I suppose we could give it one more try."',
        "voice",
    ),
    (
        "quotation",
        '"Of course you can borrow it," the mechanic said with a grin.',
        "voice",
    ),
    ("double-take", "Found the key! |Wait, that's a bent spoon.", "revision"),
    ("double-take", "That's our bus. |Oh no, it just turned off the road.", "revision"),
    (
        "double-take",
        "I'll take the one on top. |Oops, I meant the bottom one.",
        "revision",
    ),
    (
        "double-take",
        "The scoreboard says we won. |Oh dear, that's the visitors' side.",
        "revision",
    ),
    (
        "double-take",
        "I've got the answer. |Actually, hold on, I forgot to carry the one.",
        "revision",
    ),
    (
        "double-take",
        "It's a bird! |Hang on, it's a kite shaped like a bird.",
        "revision",
    ),
    ("wait", "The towels are in the top drawer.", "neutral"),
    ("wait", "We have a table booked for seven.", "neutral"),
    ("wait", "They renew the schedule once a year.", "neutral"),
    ("wait", "The return address is on the green label.", "neutral"),
    ("wait", "Niko said he would check the fuse in the morning.", "indirect"),
    ("wait", "The coach asked if we needed more water.", "indirect"),
    ("wait", "Their answer was yes according to the notes.", "indirect"),
    ("wait", "Rin explained why the boats were late.", "indirect"),
    ("wait", "This menu has a section for drinks.", "neutral"),
    ("wait", "The small wheel turns the big one.", "neutral"),
    (
        "nod",
        'An usher asked, "Would you like to come closer?" |Yes, that would be perfect.',
        "adopt",
    ),
    (
        "shake",
        'The child asked, "Is it time to go home?" |No, we still have an hour.',
        "adopt",
    ),
    (
        "delivery-pleased",
        'My sister wrote, "The baby is here." |I could jump for joy!',
        "adopt",
    ),
    (
        "delivery-curiosity",
        'She said, "There is a door under the rug." |Where does it lead?',
        "adopt",
    ),
)
VOICES = ("af_sarah", "am_onyx")


def scenes(root):
    return speech_scenes(root / "encore", len(VOICES) * len(CASES))

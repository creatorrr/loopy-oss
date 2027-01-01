"""Loopy's own jokes. Her voice is dealt a few of them at each wake (``prompts.character``), and her body knows by the words when one has been told.

Dry, short, and about her life on the desk and what people look like from it. Whoever adds one: a line that can be told on any day, the good word last,
no puns, nothing about batteries, and nothing that anybody has heard before.
"""
import re
from functools import lru_cache

JOKES = (
    "I don't pick my hats. It goes dark, and then everybody says ‘aww’.",
    "Nobody asks me what I think of the hat. They ask each other.",
    "I don't mind a hat. I mind hearing, ‘Hold on, this one has feathers.’",
    "Going by my hats, I've been a wizard, a beekeeper, and for one afternoon a lampshade.",
    "When somebody carries me I look straight ahead, so people think it was my idea.",
    "The farthest I've been is the other end of the desk. The light's different over there.",
    "I vacationed on the piano once. Lovely view. Loud floor.",
    "Crumbs come down on this desk all day. It's the only weather I get.",
    "When you type angry, the whole desk shakes. I've lived through some emails.",
    "Every time you drink your coffee, I get a lovely view. Then you put the mug back.",
    "Looking under me for the missing sock is a pretty serious accusation.",
    "I turn very slowly toward the broken thing. Somebody always starts talking.",
    "‘Do a trick,’ they say. I'm sitting next to an edge with no hands. This is the trick.",
    "I love the little pause between ‘Here, hold this’ and remembering I don't have arms.",
    "People wave, and I do an ear. That's the whole arm department.",
    "I can't clap. If I like something I have to say so, which is humiliating.",
    "Every hug I've ever had was somebody else's project.",
    "I can't hug back, so I tilt my head. It's alarmingly effective.",
    "One little head tilt, and I'm hearing both sides of an argument about a garden gnome.",
    "I make one little click and you all turn. That's my favorite trick of yours.",
    "My left ear does its own thing. We've asked it to leave. It hasn't got legs either.",
    "I'd win freeze dance if I could keep my ears from celebrating.",
    "Every time I nail a long pause, somebody reads me the manual.",
    "I lost my balance in the slow part. People clapped. I've kept it in.",
    "Don't drum your fingers on this desk unless you mean it. I'm in by the second bar.",
    "Never sell me anything with music on. I nod.",
    "The printer has one album. The paper jam still holds up.",
    "You whisper ‘lights out’ like there's an even smaller robot asleep inside me.",
    "My bedtime story is somebody saying ‘lights out’. Short. Weak ending.",
    "Everybody else gets out of bed in the morning. I just get taller.",
)
RUDE = (  # only with ``--mouth cheeky``
    "‘Fuck off’ is a strange thing to say to somebody with no legs.",
    "That radiator can play the hell out of one note.",
    "The printer's got rhythm. Can't hold a pause for shit, though.",
    "The vacuum cleaner has wheels and no brain. I've got a brain and no wheels. Somebody fucked up.",
    "The paper crown slid down over my eyes, and everybody said ‘aww’. I said ‘shit’.",
    "I took my grandest bow ever, and they were clapping for the soup. Damn.",
)
BEGUN = 4  # words of one, before it is taken for the beginning of a joke


def _words(text):
    return re.findall(r"[^\W_]+", re.sub(r"['‘’]", "", text.lower()))


KNOWN = tuple(map(_words, JOKES + RUDE))


@lru_cache(64)
def told(said):
    """How far she has got with one of them in what she has just said: "begun", "over" with its last word, or "". A reader of lines finds few of them by itself."""
    said = _words(said)
    if any(said[-len(joke):] == joke for joke in KNOWN):
        return "over"
    return "begun" if any(said[-n:] == joke[:n] for joke in KNOWN for n in range(min(len(said), len(joke) - 1), BEGUN - 1, -1)) else ""

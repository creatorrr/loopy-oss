"""Whether somebody has finished, or is only looking for words. For the voice, which begins whenever it takes a pause for an end.

    how_open(words)          0 a sentence may end so, 1 it trails off, 2 nobody ends like that
    pause(him, mode)         after how long a quiet since their last word she may begin. ``him`` is a ``Him``
    goes_on(before, after)   the words that somebody has added since, without the "um" and the "yeah"

GPT-Live takes a pause of about a second and a half for an end, and its answer is here half a second later. In that half second whoever hadn't
finished has often gone on, and only the app can know. So what comes sooner after the last word than an answer can was meant for a pause that is
over. Measured in some 250 beginnings of hers: about 2 s after the last word where somebody had finished, and in more than eight of ten no sooner than 1.2 s.
Where somebody went on it was about .9 s, and half of them came sooner than 1.2 s.
"""

from __future__ import annotations

import re
from typing import NamedTuple

QUIET_S = 1.2  # an answer to a pause that still lasts hardly ever comes sooner after the last word than this
SURE_S = .8  # and with a plain end, by the words and by the tune of them, this will do
TRAILS_S, OPEN_S = 1.6, 2.8  # for "... yeah, um" and for "so, for example"
WORDS_ALONE_S = 2.  # and for the last where nobody tells the tune
PLAIN, HALF, RISES = .9, .5, .6  # how sure the tune has to be of an end for that
FILLERS = frozenset("um uh uhm erm er hm hmm mm mhm ah eh well".split())
AHA = FILLERS | frozenset("yeah yes yep yup no nope okay ok right oh huh haha sure cool nice wow great alright mmhm uhhuh".split())  # whoever says no more than this hasn't gone on
# Nothing ends with these, whatever came before.
NEVER = frozenset("a an the and or because cause if unless although though whether my our their its every i i'm we're they're you're i'll we'll they'll i've we've you've i'd he's she's "
                  "gonna wanna gotta very than as into onto during per let's".split())
# And with these only a question does, or an answer as short as "they are" and "we did".
SELDOM = frozenset("of to from with for about at by in on is are was were am be been has have had do does did can could would should will might must but so that which who what when where "
                   "how while it's that's there's what's this your his her he she we they like just really kind sort some any not actually basically maybe i mean".split()) - {"this", "that", "i", "mean", "her"}
AUXILIARY = frozenset("do does did is are am was were can could would will have has should shall may don't isn't aren't didn't can't".split())
WH = frozenset("what who whose where when why how which".split())
ELLIPSIS = re.compile(r"^(?:(?:yes|yeah|no|well|okay|of course|oh|and|so|but|because) )*(?:i|you|he|she|it|we|they|that|there|this) (?:\w+ )?(?:is|are|was|were|am|do|does|did|can|could|would|should|will|have|has|had|might|must|not)$")
FAMILIAR = re.compile(r"(?:what (?:is|was) it like|(?:it's|that's|is|are) (?:on|in|off|up|down|about)|guess what|how are you|i think so|i hope so|if so|or so|(?:what|who|where|how|why)(?: [\w']+){1,3} (?:is|are|was|were|am|do|does|did|can|could|would|should|will|have|has|had)|come on|go on|hold on|move on|turn on|and so on|is it on|it on|later on|come in|like that|thank you so|not really|i know|just like|let's go)$")
HANGS = re.compile(r"(?:^|\b)(?:for example|for instance|i mean|you know|let's say|in case|such as|kind of|sort of|a lot of|the thing is|i was like|she's like|he's like|and then|and also|i was going to say|what about|how about|i think(?: i)?|i guess(?: i)?|"
                   r"in terms|as in|as if|even if|because of|the first|the next|the second)$")
CLAUSE = re.compile(r"^(?:(?:and|but|so|or|well|like|okay|yeah|uh|um|because) )*(?:if|when|while|whenever|as soon as|every time)(?: [\w']+){1,5}$")


class Him(NamedTuple):
    """Whoever speaks, as the body's ears know it by now."""

    words: str = ""  # of their line so far
    ended: float = -1e9  # when the last of these had been said
    voiced: float = -1e9  # and when their voice was last heard
    tune: float | None = None  # how likely that was an end by the sound of it, 0 to 1, see ``sound.turns``


def spaced(words):
    return re.sub(r"[^\w' ]+", " ", words.lower().replace("’", "'")).split()


def how_open(words):
    """By the words alone, and by the last sentence of them where the ears have written full stops."""
    whole = words.strip()
    if whole.endswith("?"):
        return 0
    said = spaced(re.split(r"(?<=[.!?])\s+", whole)[-1])
    trails = 0
    while said and said[-1] in FILLERS:
        said, trails = said[:-1], trails + 1
    if not said:
        return 1 if trails else 0
    last, text = said[-1], " ".join(said)
    if last in AHA:
        return 0
    if last in NEVER or HANGS.search(text):
        return 2
    if FAMILIAR.search(text) or ELLIPSIS.match(text) and len(said) < 6:
        return 1 if trails else 0
    if last in SELDOM and not asks(said):
        return 2
    if (CLAUSE.match(text) or last == "then" and "if" in said) and not asks(said):
        return 2  # "but if the kazoo gets soggy": what then is still to come
    return 1 if trails else 0


def asks(said):
    """Whether it is put as a question. Then it may end with "of", "are" or "you"."""
    said = [w for w in said if w not in AHA and w not in {"and", "so", "but", "then", "loopy", "like"}]
    lead = said[0] if said else ""
    return lead in AUXILIARY or len(said) > 1 and (lead.removesuffix("'s") in WH and (lead.endswith("'s") or not AUXILIARY.isdisjoint(said[1:-1])))


def goes_on(before, after):
    """Whether there is more in ``after`` than an "um" and a "yeah"."""
    new = spaced(after)[len(spaced(before)):]
    return [w for w in new if w not in AHA]


def pause(him, mode="on"):
    """Seconds. ``mode`` "some" only knows that an answer needs its time. It waits for nobody who may have finished."""
    if mode == "some":
        return QUIET_S
    trails = how_open(him.words)
    if him.tune is None:
        return (QUIET_S, QUIET_S, WORDS_ALONE_S)[trails]
    if trails == 2 and him.tune < RISES:
        return OPEN_S
    if trails == 1 and him.tune < HALF:
        return TRAILS_S
    return SURE_S if not trails and him.tune >= PLAIN else QUIET_S

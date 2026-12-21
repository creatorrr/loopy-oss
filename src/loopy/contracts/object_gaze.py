"""Recognize a single spoken gaze target, including a direction as a hint."""

import re

_PREFIX = (r"(?:(?:hey|okay|ok|yeah|so|now|hi|please|loopy|loopie|lupi|um+|uh+|erm+|"
           r"(?:can|could|would|will) you|try to)[,.! ]+)*")
_LOOK = (r"(?:(?:find and )?(?:take a )?look (?:over )?at|look for|find|follow|track|"
         r"turn (?:towards?|to)|face)")
_HINT = r"(?:turn (?:to )?(?:your )?(?:left|right) and )?"
_MORE = r"(?:turn more[.! ,]+)?turn more and face it[.! ,]+"


def gaze_subject(words: str) -> str | None:
    """Keep the whole utterance anchored. Never execute a second action."""
    if len(words) > 200 or re.search(r'["“”‘’]|[;]', words):
        return None
    # Live captions use em dashes for hesitations, sometimes attached to
    # the next word. Preserve ordinary hyphens inside a target name.
    words = " ".join(re.sub(r"[—–]", " ", words.lower()).split()).rstrip(".!? ")
    match = re.fullmatch(rf"{_PREFIX}(?:{_HINT}{_LOOK}|{_MORE}(?:track|follow|look at))"
                         r"[, ]+(?:(?:um+|uh+|erm+)[, ]+)*(.+)", words)
    if not match:
        return None
    subject = match[1].strip()
    if (re.search(r"[.!?]|\b(?:and|or|but|don[' ]t|do not|never|not|stop|instead|cancel|if|then)\b", subject)
            or re.match(r"(?:out|online|whether|how|what|when|why|who)\b", subject)
            or re.fullmatch(r"(?:(?:the|your) )?(?:left|right|up|down|center|centre)", subject)):
        return None
    return subject

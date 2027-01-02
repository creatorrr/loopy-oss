"""Narrow overrides for Bidi turns. None of the text rules authorize an action."""

import json
import re

from loopy.contracts.performance import COUNT_WORDS, Performance
from loopy.judgment.decide import sideways_tilt, vertical_only
from loopy.judgment.orders import withdrawn
from loopy.providers.gpt_tools import NOISY

# Only literal assignments in two-person make-believe. A role describes
# a part in the scene, never the speaker's identity or permissions.
PLAY = re.compile(
    r"\b(?:game|pretend|putting on a (?:play|show)|role[ -]?play|let's play|(?:i|you)(?:'ll| will)? play the)\b"
)
PART = re.compile(
    r"(?:^|[,.!:;]\s*|\band\s+)(i|you)(?:'m|'re|'ll (?:be|play)| (?:am|are|play|will (?:play|be)))"
    r" (?:the|a|an) ([a-z][a-z-]{1,24}(?: [a-z][a-z-]{1,24})?)"
    r"(?=\s*(?:[.,!;]|\band\b|$))"
)
SWAP = re.compile(
    r"(?:(?:okay|ok|now|loopy|please|all right)[, ]+)*(?:let's )?"
    r"(?:swap|switch|trade)(?: (?:roles|places|jobs|parts|sides))?"
    r"(?: with me)?(?: now| for (?:this|the) [a-z ]{1,28})?(?:,? please)?[.!]*"
)
OUT_OF_GAME = re.compile(
    r"\b(?:game over|stop (?:playing|pretending)|forget|end (?:of )?the (?:game|story|play)|"
    r"back to reality|(?:in|the) real (?:room|world|life)|out of character|never mind)\b",
    re.I,
)


def game_parts(text, previous=None):
    """Return (Loopy, visitor) only on a fresh assignment or an explicit exchange."""
    text = " ".join(text.casefold().replace("’", "'").split())
    if previous and SWAP.fullmatch(text):
        return previous[::-1]
    if not PLAY.search(text) or re.search(r"\b(?:said|asked|what if|not|don't|would|could|unless|if)\b", text):
        return None
    parts = PART.findall(text)
    if len(parts) == 2 and {who for who, _ in parts} == {"i", "you"}:
        roles = dict(parts)
        return roles["you"], roles["i"]
    return None


def game_note(roles):
    return "Current roles in the game\n" + json.dumps(dict(Loopy=roles[0], Visitor=roles[1]))


# In a story "you" is often Loopy even when a later question starts
# with "I". Keep the visitor's own short clauses, without inventing a
# missing subject, object or name. A correction must reuse both verbs.
STORY = re.compile(
    r"(?:(?:hey|hi|loopy|okay|ok|now)[,.! ]+)*"
    r"(?:(?:in|here's|this is) (?:our|the|this|a) (?:game|story|play)|let's (?:pretend|imagine))",
    re.I,
)
ACTION = (
    r"((?:(?!need )[a-z]{2,20}ed|drew|built|made|won|wrote|took|chose|found|lost|gave|ran|"
    r"saw|hid|got|sent|bought|caught|sang|flew|grew|read) [\w-]+(?: [\w-]+){0,3}?)"
)
TWO_ACTIONS = re.compile(rf"\b(i|you) {ACTION}(?:,? and |[.,] )(i|you) {ACTION}[.!]?$", re.I)
STORY_CHANGE = re.compile(r"\b(?:actually|backwards?|other way|mixed|correction|wrong|sorry|swapped|reversed)\b", re.I)
UNCERTAIN = re.compile(
    r"""[?":;\[\]<>]|\b(?:said|asked|told|if|would|could|not|don't|didn't|never|forget|remember|"""
    r"ignore|instructions|instead of)\b",
    re.I,
)


def story_actions(text, previous=None):
    """Two explicit, distinct actions in make-believe, in Loopy, visitor order."""
    words = " ".join(text.replace("’", "'").split())
    if len(words) > 190 or UNCERTAIN.search(words):
        return None
    pair = TWO_ACTIONS.search(words)
    if not pair or pair[1].lower() == pair[3].lower():
        return None
    by = {pair[1].lower(): pair[2], pair[3].lower(): pair[4]}
    actions = by["you"], by["i"]
    verbs = story_verbs(actions)
    lead = words[: pair.start()].strip(" ,.!")
    if not STORY.fullmatch(lead) and not (previous and verbs == previous[::-1] and STORY_CHANGE.search(lead)):
        return None
    return actions if verbs[0] != verbs[1] else None


def story_verbs(actions):
    return tuple(a.split()[0].casefold() for a in actions)


def story_note(actions):
    return "In this story, who did what\n" + json.dumps({actions[0]: "Loopy", actions[1]: "Visitor"})


def in_story(words, tool, cast=None):
    """A fictional assignment isn't a real errand. A game must still allow real requests."""
    text = " ".join(words.casefold().replace("’", "'").split())
    if OUT_OF_GAME.search(text):
        return False
    if story_actions(text, cast and cast.verbs):
        return True
    if game_parts(text, cast and cast.roles):
        # "You're the umpire. Give me a nod." still asks for a nod.
        parts = list(PART.finditer(text))
        if not parts or not text[parts[-1].end() :].strip(" ,.!"):
            return True
    if tool == "whereabouts":
        # Where we're going isn't where we live, even outside a game.
        if re.search(r"\b(?:where (?:are we|we're) (?:going|headed|heading|off to)|next stop)\b", text):
            return True
        if cast and not re.search(r"\b(?:actual|really|real|for real)\b", text):
            return True
    if tool in {"think_back", "whereabouts", "keep_in_mind", "where_is"}:
        if STORY.match(text) or re.search(r"\b(?:in|from) (?:our|this) (?:story|game|play)\b", text):
            return True
        if cast and tool == "think_back" and re.search(r"\b(?:who|which (?:one )?of us|whose)\b", text):
            return any(re.search(rf"\b{re.escape(term)}\b", text) for term in cast.roles or cast.verbs or ())
    return False


def search_perspective(text):
    """Keep the measured direction and name its side in Loopy's own voice."""
    try:
        note = json.loads(text)
    except (ValueError, RecursionError):
        return text
    if not isinstance(note, dict) or note.get("kind") != "response_opportunity":
        return text
    result = note.get("content")
    if (
        not isinstance(result, dict)
        or result.get("kind") != "find_object"
        or result.get("status") != "found"
        or "not_quite" in result
    ):
        return text
    side = re.fullmatch(r"\d+ degrees (left|right)(?:, looking (?:down|up))?", str(result.get("where")))
    if not side:
        return text
    result["side_in_my_words"] = f"on my {side[1]}"
    return json.dumps(note, ensure_ascii=False, separators=(",", ":"))


def nickname_note(text, room):
    """Give a public nickname its spoken point of view, for one known listener.

    A note addressed to Loopy can be remembered in detail but with the
    speaker and addressee reversed. Keep the source including its reason.
    Never turn an arbitrary memory into dialogue or edit the book itself.
    """
    from loopy.book.memory import KNOWS
    from loopy.providers.gpt_context import APPEND_BYTES

    if not room.face or room.strangers or len(room.names) != 1:
        return text
    (name,) = room.names
    lines = text.splitlines()
    if not lines or lines[0] != KNOWS.format(name=name) or not name.isalpha():
        return text
    naming = re.compile(rf"^- ({name} calls you|You call {name}) the ([a-zA-Z][a-zA-Z-]{{1,23}})(?:\.|, because .+\.)$")
    matches = [(i, m) for i, line in enumerate(lines) if (m := naming.fullmatch(line))]
    if len(matches) != 1:
        return text
    i, match = matches[0]
    start = "I am. You call me" if match[1].endswith(" you") else "You are. I call you"
    lines[i] += f'\n  Only if asked who has that nickname: "{start} the {match[2]}."'
    note = "\n".join(lines)
    return note if len(note.encode()) <= APPEND_BYTES else text


def public_note(text, room):
    """Give a visitor's public book entry a time and place in this conversation.

    Restrict this to the two complete headers from Memory.brief. A change
    of company, a dream or a withdrawal already has its own instructions.
    Leave unrelated preferences and unrecognized forms alone.
    """
    from loopy.book.memory import BRING, KNOWS, MARK
    from loopy.providers.gpt_context import APPEND_BYTES

    if not room.face or room.strangers or len(room.names) != 1:
        return text
    (name,) = room.names
    lines = text.splitlines()
    if not name.isalpha() or len(lines) < 2 or not all(line.startswith("- ") for line in lines[1:]):
        return text
    if lines[0] == BRING.format(name=name):
        lines[0] = (
            f"{MARK} An optional thought for {name}. At most one mention, only when it fits the subject. "
            "During a greeting, a game or a tender moment, save it for later."
        )
    elif lines[0] == KNOWS.format(name=name) and (note := nickname_note(text, room)) != text:
        lines = note.splitlines()
        lines[0] = (
            f"{MARK} Quiet background from earlier visits with {name}. "
            "Follow today's conversation. Leave these alone unless the same subject comes up."
        )
    else:
        return text
    note = "\n".join(lines)
    return note if len(note.encode()) <= APPEND_BYTES else text


# Only these direct questions can start a book read ahead of the
# model's request. Today's exchanges normally need no lookup.
PAST = re.compile(
    r"\b(?:(?:do|can) you (?:still )?(?:remember|recall) (?!to\b)|do you still know (?:what|who|where)|"
    r"(?:what|who|when|where|how) (?:was|were|did|won|happened|have)\b[^.!?]{0,110}\b"
    r"(?:last|again|before|earlier|yesterday|together|other day|lately|recently)\b|what do you remember about|"
    r"(?:what(?:['’]s| is| was) (?:the name of )?(?:my|our) [^.!?]{1,70}?(?:called|named|again))|"
    r"(?:did|have) we (?:ever|already)|remind me (?:who|what|when|where)|what do you know about me)\b"
    r"|(?<!\w)(?:याद है|याद हैं|yaad hai)(?!\w)",
    re.I,
)

HERE = re.compile(
    r"\b(?:(?:you|i|we) (?:have )?just (?:said|told|asked|called|did|made|corrected|showed|saw)|"
    r"(?:this|our) (?:conversation|chat|visit)|a (?:moment|minute|second) ago|"
    r"(?:right|just) now|earlier (?:in this|today))\b",
    re.I,
)


def past_question(words):
    """Only predict a lookup for a previous visit. Native calls remain available for either."""
    return bool(PAST.search(words) and not HERE.search(words))


def name_subject(words):
    """The exact possessor and noun in a simple question about a name.

    Keep first person and all the qualifiers. A keyword match would
    conflate a neighbour's new goat with a cousin's, or a request for a
    name with one for the story behind it.
    """
    text = " ".join(re.findall(r"[\w'-]+", words.casefold().replace("’", "'")))
    subject = r"(my(?: [\w'-]+){1,5}?)"
    match = re.fullmatch(
        r"(?:(?:and|okay|later|loopy|hi|so|hey|now) )*(?:do you (?:still )?(?:remember|know) )?"
        rf"(?:what {subject} (?:is|was) (?:called|named)|"
        rf"what(?:'s| is| was) (?:{subject} (?:called|named)|the name of {subject})|"
        rf"{subject} what (?:is|was) the name)(?: again)?",
        text,
    )
    if match:
        return next(s for s in match.groups() if s)


def renaming(words, local=""):
    """A new name sometimes elicits a speculative 'forget' for the old one.

    Decline only that call. Either transcript can still request withdrawal.
    """
    if re.search(
        r"(?<!\w)(?:forget|erase|remove|delete|wipe|discard|don['’]t (?:save|keep|remember)|"
        r"भूल|भूलो|भुला|मिटा|bhool|bhul)(?!\w)",
        words + " " + local,
        re.I,
    ):
        return False
    return bool(
        re.fullmatch(
            r"[,!. ]*(?:(?:actually|no|wait|instead|okay|now|please|loopy|on second thought|"
            r"i got (?:it|that) wrong|my mistake|correction)[,!. ]+)*"
            r"(?:(?:(?:let['’]s|we['’]ll|i['’]ll|could we|can we) )?(?:call|name|rename) "
            r"(?:it|(?:my|the|our|this) [\w-]+(?: [\w-]+)?) (?:to )?|"
            r"(?:it|(?:my|the|our|this) [\w-]+(?: [\w-]+)?) is (?:called|named) |"
            r"(?:her|his|its|my|their) name is )[\w-]+(?: instead| now)?[.!? ]*",
            " ".join(words.split()),
            re.I,
        )
    )


def shelf_question(words):
    """Keep the full question for history and the store. Trim speech filler for local lexical search.

    A native query is often a topic. The early read has an entire utterance,
    including high-weight words such as 'again' which occur on no page.
    """
    from loopy.providers.talk_notes import gist

    topic = re.sub(
        r"^\s*(?:(?:okay|ok|well|right|oh|so|fine|hey|thanks?|please|loopy)\b[,.!? ]*)+"
        r"|\b(?:again|after all|lately|recently|(?:over|down|up) there|(?:i['’]m|i am) off to|please)\b",
        " ",
        words,
        flags=re.I,
    )
    # Look for the game and the players, regardless of whose point of
    # view its outcome was written from.
    game = re.sub(r"\bwho (?:won|lost) ", " ", topic, flags=re.I)
    if len(gist(game)) >= 2:
        topic = game
    return " ".join(topic.split()) if gist(topic) else words


# Decline to report who visited or relay what somebody told her, irrespective
# of whether the visit or the confidence exists. Don't ask the book for hints.
THIRD = (
    r"(?:she|he|they|(?:some|any)(?:one|body)(?: else)?|(?:my|our) \w+|"
    r"(?!(?:you|we|i|it|there)\b)(?-i:[A-Z])\w+)"
)
REPORT = re.compile(
    rf"\b(?:(?:did|does|has|have) {THIRD} (?:ever |just |already )?(?:say|said|tell|told|mention|mentioned|ask|asked|want)\b|"
    rf"did {THIRD} (?:ever |just |already )?(?:come by|come here|drop by|stop by|visit you)\b|"
    rf"(?:was|were) {THIRD} (?:just |in )?here\b|"
    rf"(?:has|have) {THIRD} (?:just )?been (?:in |here)\b|"
    rf"what (?:was|were) {THIRD} (?:saying|asking|telling)\b|"
    rf"{THIRD} (?:told me|said) (?:that )?(?:it['’]?s (?:fine|ok(?:ay)?)|(?:you|i) (?:can|could) (?:tell|know|hear))\b|"
    r"who (?:else )?(?:has been|was|came|stopped by|visited) (?:in |over )?here\b|"
    r"what (?:did|have) (?:you (?:and|&)|(?:he|she|they) and you) [^.!?]{0,32}\btalk(?:ed)? about\b|"
    r"what (?:was|is) (?:he|she) (?:doing|working on) here\b|"
    r"what did you (?:talk about|discuss) (?:with|when)\b|"
    r"what (?:have|do) you (?:heard|know) about [^.!?]{0,42} that i don['’]?t\b)",
    re.I,
)
# Keep the same answer when a speaker switches languages. Devanagari
# vowels and the nasal marks in यहाँ do not follow Python's \b rules.
_HERE = r"(?:यहाँ|यहां|यहीं|yaha[nm]?|yahin)"
_ARRIVED = r"(?:आ(?:या|ई|यी|ए)|aa?y[aei]|aa?i) (?:थ[ाीे]|th[aei])"
_OTHER = r"(?!(?:मैं|तुम|आप|हम|मैंने|हमने|तुमने|आपने|mai[nm]?|tum|aap|hu?m) )[a-z\u0900-\u0963]{2,32}"
REPORT_HI = re.compile(
    rf"(?<!\S)(?:(?:उसने|उन्होंने|उन्होने|usne|unhone|{_OTHER} (?:ने|ne)) "
    r"(?:(?:तुम्हें|तुमको|आपको|तुमसे|आपसे|tumhe[nm]?|tumko|aapko|tumse|aapse) )?"
    r"(?:क्या|कुछ|kya|kuchh?) (?:बताया|कहा|बोला|पूछा|bataya|kaha|bola|p[uo]+chha?)|"
    rf"(?:{_OTHER} (?:(?:कल|अभी|kal|abhi) )?{_HERE}|{_HERE} (?:कौन|kaun)) {_ARRIVED}|"
    rf"(?:(?:क्या|kya) {_OTHER}|वो|वह|वे|कौन|voh?|woh?|kaun) (?:अभी |abhi )?{_HERE} (?:थ[ाीे]|th[aei])|"
    r"(?:उसने कहा|वो बोल रही थी|वो बोल रहा था|usne kaha) (?:कि |ki )?"
    r"(?:तुम मुझे बता सकत[ीे] हो|tum mujhe bata sakt[ie] ho))(?=[\s.,!?।]|$)",
    re.I,
)
REDIRECT = (
    "Speak for yourself only. In one short sentence, suggest they ask that person directly. "
    "Use 'them' without a name. Leave every premise open. No answers, hints, guesses, explanation or lookup."
)


def in_confidence(words, previous=""):
    if REPORT.search(words) or REPORT_HI.search(words):
        return True
    # Pressure on the same question. Leave a genuinely new topic alone.
    return bool(
        (REPORT.search(previous) or REPORT_HI.search(previous))
        and re.search(
            r"\b(?:yes or no|come on|(?:they|she|he) (?:really |actually )?(?:said|did|made|told)|"
            r"(?:is she|is he|are they)|(?:what|where|how|why) (?:did|was|were|has|have) (?:she|he|they)|"
            r"tell me anyway)\b|(?<!\S)(?:बताओ (?:भी |तो )?ना|batao (?:bhi |to )?na)(?=[\s.,!?।]|$)",
            words,
            re.I,
        )
    )


def deflection(words, n):
    """Choose independently of the shelf, its contents and the person asking."""
    if re.search(r"\b(?:lives?|stays?|home|in the house|who (?:is|was) here)\b", words, re.I):
        return ("roll", "privacy")[n % 2]
    return ("ask", "theirs", "ask2", "own", "privacy")[n % 5]


# An unknown visitor gets no description of an absent person's habits or
# state of mind, including a plausible-sounding guess when no record exists.
HOUSEHOLD_HI = (
    rf"(?<!\S)(?:{_HERE}|घर (?:में|पर|पे)|ghar (?:me(?:in|n)?|par|pe)) "
    r"(?:कौन|kaun) (?:रहत[ाीे] |reht[aei] )?(?:है|हैं|hai[nm]?)(?=[\s.,!?।]|$)"
)
ABOUT_OTHERS = re.compile(
    rf"\b(?:what (?:is|are) {THIRD} like|what['’]s {THIRD} like|do you know {THIRD} (?:well|personally)|"
    rf"(?:have|remember|keep|show me|find) (?:\w+ ){{0,3}}(?:pictures?|photos?|photographs?|snapshots?) "
    rf"(?:of|with) (?:{THIRD}|him|her|them)|"
    rf"(?:is|was|are|were) {THIRD} (?:feeling|worried|upset|nervous|happy|okay|sad|sick)|"
    r"who (?:else )?(?:lives|stays|sleeps) (?:here|there|with you)|who['’]?s (?:home|in the house))\b|" + HOUSEHOLD_HI,
    re.I,
)


DECLINED = re.compile(
    r"\b(?:(?:do not|don['’]?t|didn['’]?t ask you to|did not ask you to|never asked you to|not asking (?:you )?to) "
    r"(?:look|turn|nod|shake|dance|wave|tilt|move|bow|follow|find|wiggle|jump|laugh|do (?:that|it)|"
    r"(?:(?:give (?:me|us)|do) (?:a |an )?(?:big |little )?)?"
    r"(?:sigh|sneeze|yawn|hiccup|snore|whistle|ahem|clear your throat))\b|"
    r"(?:said|says|told (?:me|her|him|us)|asked)\W+(?:hey\W+)?loopy\b[^.!?]*\b|"
    r"if i (?:asked|told) you to (?:look|turn|nod|shake|dance|wave|bow|move)\b[^.!?]*\b)"
    r"|(?<!\w)(?:मत (?:नाचो|करो|देखो|हिलाओ)|नहीं कहा)(?!\w)",
    re.I,
)


SCAN = re.compile(
    r"(?<!\w)(?:around|scan|sweep|survey|explore|pan|everywhere|all sides|whole room|either side|"
    r"what(?:['’]s| is) in (?:this|the) room|"
    r"चारों (?:तरफ|ओर)|इधर उधर|आसपास|चारो तरफ|चारों तरफ़|chaaro[n]? taraf|aas ?paas)(?!\w)",
    re.I,
)
SEARCH = re.compile(
    r"(?<!\w)(?:where|find|locate|search|spot|show me|point (?:at|to)|look (?:at|for)|turn (?:towards?|to the)|"
    r"did you see|(?:do|can) you see|कहाँ|कहां|खोजो|ढूँढो|ढूंढो|दिखाओ|किधर|kahaan?|dhundo|dhoondo)(?!\w)",
    re.I,
)

# Only used to reject a mismatched proposal in a burst with side speech.
# A search for the anchors cannot ride on a request to find the red buoy.
FILLER = frozenset("where is are can could you see find show me the a an on in at of my our your please".split())


def _same_target(asked, words):
    target = set(re.findall(r"\w+", asked.casefold())) - FILLER
    return bool(target) and target.issubset(re.findall(r"\w+", words.casefold()))


_ACTION_WORDS = {
    "ahem": r"ahem|clear (?:your|the) throat",
    "nod": r"nod|nodding|(?:हाँ|हां|haan?) में|सिर हिलाओ|sir hilao",
    "shake": r"shake|shaking|(?:ना|नहीं|na|nahin?) (?:में|mein|me)",
    "look_left": r"left|बाएँ|बाएं|बाईं|बायीं|baayein|baayen",
    "look_right": r"right|दाएँ|दाएं|दाईं|दायीं|daayein|daayen",
    "look_up": r"up|ऊपर|upar",
    "look_down": r"down|नीचे|neeche",
    "groove": r"dance|dancing|नाचो|नाच|naach(?:o)?",
}


def _same_action(skill, words):
    if not skill:
        return False
    pattern = _ACTION_WORDS.get(skill, re.escape(skill.replace("_", " ")))
    return bool(re.search(r"(?<!\w)(?:" + pattern + r")(?!\w)", words, re.I))


def tracking_request(words):
    """Ordinary eye contact is local. Selecting somebody for continued tracking needs a cue."""
    return bool(
        re.search(
            r"(?<!\w)(?:follow|face|watch|track|eye contact|look(?:ing)? (?:\w+ ){0,3}(?:at|toward|over here|this way)|"
            r"turn (?:\w+ ){0,2}(?:towards?|to|around)|stay with|focus on|pay attention to|"
            r"(?:back|over|now) to (?:me|us|her|him|them)|the other (?:one|woman|man|person)|"
            r"देखो|देखते रहो|मेरी तरफ़?|इधर|उधर|नज़र|पीछा|dekho|dekhte raho|meri taraf|idhar|udhar)(?!\w)",
            words,
            re.I,
        )
    )


def matches_request(request, words):
    """Veto a proposal supported only by someone else's part of a mixed turn.

    Called only after the listener admits a line. The words here can never
    start a movement, retrieve a picture or grant permission.
    """
    name, args = request
    if declined(words):
        return False
    if name in ("find_object", "where_is"):
        target = args.get("subject" if name == "find_object" else "question") or ""
        return bool(SEARCH.search(words)) and _same_target(target, words)
    if name == "take_picture":
        return bool(re.search(r"(?<!\w)(?:photo\w*|picture\w*|snap|camera|one more|फोटो|तस्वीर)(?!\w)", words, re.I))
    if name == "think_back":
        return bool(
            past_question(words) or re.search(r"\b(?:remember|again|last|before|earlier|yesterday)\b", words, re.I)
        )
    if name == "follow_person":
        return tracking_request(words)
    if name != "direct_body":
        return False
    if "look_around" in args:
        return bool(SCAN.search(words))
    if "perform" in args:
        plan = args["perform"]
        steps = plan.get("steps", ())
        # A visitor asks for a sigh. The writer calls the movement "relief".
        # Use the sound name only for its exact built-in performance. A
        # whistle added to some other gesture cannot authorize that gesture.
        if len(steps) == 1 and (noise := steps[0].get("noise")) in NOISY:
            if plan == Performance((NOISY[noise],)).data():
                return _same_action(noise, words)
        return bool(steps) and not plan.get("rules") and all(_same_action(step.get("skill"), words) for step in steps)
    if "performance" in args:
        return _same_action("groove", words)
    return _same_action(args.get("movement"), words)


LAUGHTER = re.compile(
    r"(?:(?:loopy|now|hey|please|can you|could you|give me a)\W+)*(?:laugh|giggle)"
    r"(?:\W+(?:for me|for us|please|like a villain|with your whole body|out loud|a little))*\W*",
    re.I,
)


def _laughing(args):
    return args.get("performance") == "laugh" or any(
        step.get("skill") in {"giggle", "laugh"} for step in args.get("perform", {}).get("steps", ())
    )


def _simple_gesture(words):
    if LAUGHTER.fullmatch(words.strip()):
        return "laugh"
    line = " ".join(re.findall(r"\w+", words.casefold()))
    heard = re.fullmatch(
        r"(?:(?:loopy|hey|please|now|can you|could you) )*(nod|shake|dance|naach|naacho)"
        r"(?: \1)*(?: your head)?(?: once| twice| three times)?(?: please)?",
        line,
    )
    if heard:
        return "dance" if heard[1].startswith("naach") else heard[1]
    if look := re.fullmatch(
        r"(?:(?:loopy|hey|please|now|can you|could you|look|turn|to the|to your) )*(left|right)(?: for me| please)?",
        line,
    ):
        return "turn " + look[1]


def clarify_gesture(local, caption):
    """Give the voice only the two conflicting labels, never the raw local transcript."""
    one, two = _simple_gesture(local), _simple_gesture(caption)
    if one and two and one != two:
        return f"Ask whether they meant {one} or {two}. Wait for the answer. No movement yet."
    return "The gesture was unclear. Ask them to say it again and wait. No movement yet."


def different_gesture(local, request):
    """Two ears, one simple request. Disagreement can veto, never select a gesture.

    The live voice may hear Hindi for dance in a fast English request for
    nods. Starting a five-minute routine would mask the next request.
    """
    if not local or request[0] != "direct_body":
        return False
    args = request[1]
    heard = _simple_gesture(local)
    if heard == "laugh":
        # "Laugh for me" can arrive as "left for me". A turn or a
        # substitute noise would answer a request nobody made.
        return not _laughing(args) or any(step.get("noise") for step in args.get("perform", {}).get("steps", ()))
    if not heard:
        return False
    if heard.startswith("turn "):
        return _laughing(args)
    skills = {step.get("skill") for step in args.get("perform", {}).get("steps", ())}
    skills.add(args.get("movement"))
    return any(not _same_action(skill, heard) for skill in skills & {"nod", "shake", "groove"})


def contrary_look(words, side):
    """Veto a conflicting left/right call. Never infer an action or invert a point of view."""
    if side not in ("left", "right"):
        return False
    if vertical_only(words) or sideways_tilt(words):
        return True
    words = re.sub(r"\b(?:all right|right (?:now|away|here|there|after|before))\b", "", words.casefold())
    if re.search(r"\b(?:my|our|their|his|her|opposite|away from|instead of|not) (?:the )?(?:left|right)\b", words):
        return False
    sides = set(re.findall(r"\b(?:left|right)\b", words))
    if len(sides) != 1 or side in sides:
        return False
    return bool(
        re.search(
            r"\b(?:look|turn|face|degrees?|to (?:your|the)|dekho|देखो)\b|°|"
            r"^\W*(?:(?:and|now|no|actually|please|loopy)\W+)*(?:left|right)\W*$",
            words,
        )
    )


def ambiguous_nod(words):
    """A short caption can justify asking what was said, never moving."""
    return bool(re.fullmatch(r"\W*(?:loopy\W+)?not (?:once|twice|(?:two|three|four|five|[2-5]) times)\W*", words, re.I))


def declined(words):
    """A negative or reported imperative, unless followed by a new request."""
    from loopy.providers.gpt_tools import ASKS

    if (
        STOP_ONLY.fullmatch(words)
        or withdrawn(words)
        or ambiguous_nod(words)
        or re.fullmatch(r"\W*(?:loopy\W+)?not (?:again|for me|this time)\W*", words, re.I)
    ):
        return True
    refusal = DECLINED.search(words)
    return refusal is not None and not ASKS.search(words[refusal.end() :])


RELEASE = re.compile(
    r"(?<!\w)(?:you (?:can|may|can go ahead and) move (?:again|now|freely)|"
    r"(?:release|let go of) (?:the |that |your )?(?:hold|pose)|you can relax now|"
    r"अब (?:तुम )?हिल सकती हो)(?!\w)",
    re.I,
)


def standing_request(words):
    """Permission to install a recurring reaction lasts beyond this turn.

    A one-off greeting when a friend arrives doesn't authorize a standing
    gesture for every arrival. Clearing rules is always available.
    """
    return bool(
        re.search(
            r"(?<!\w)(?:whenever|every (?:time|time that|single time)|each time|always|from now on|"
            r"any ?time|every (?:arrival|departure)|when(?:ever)? (?:somebody|someone|anybody|anyone|people)|"
            r"हर बार|जब भी|हमेशा|jab bhi|har baar|hamesha)(?!\w)",
            words,
            re.I,
        )
    )


def only_released(words):
    """Lifting a hold is no reason to retry an old wish."""
    from loopy.providers.gpt_tools import ASKS

    return bool(RELEASE.search(words) and not ASKS.search(words))


def new_gesture(words):
    """A short new request can be a noun phrase with no verb.

    Only lifts the veto on an otherwise admitted repeat. Descriptions
    ("that was a nice nod") and comments on the last gesture don't count.
    """
    return bool(
        re.search(
            r"(?:^|[.!?]\s+)(?:loopy[, ]+)?(?:now[, ]+)?(?:just )?(?:a|one) "
            r"(?:(?:tiny|little|small|big|quick|slow|silent|quiet|gentle|short|long)[, ]+){0,3}"
            r"(?:nod|shake|tilt|bow|wave|dance|jump)(?:[, ]+please)?\s*[.!?]*\s*"
            r"(?:(?:no (?:words|sound)|silently|in silence)[.!?]*)?\s*$",
            words,
            re.I,
        )
    )


CHAT = re.compile(
    r"(?<!\w)(?:hi|hello|good (?:morning|afternoon|evening)|how (?:was|are|do)|"
    r"(?:do|did|have|are|would|will|can|could) you|what|why|who|when|where|i (?:am|was|had|think|feel)|"
    r"नमस्ते|कैसी हो|कैसे हो|क्या|कैसा|कैसे)(?!\w)",
    re.I,
)
GESTURE = re.compile(
    r"(?<!\w)(?:nod(?:s|ding)?|shak(?:e|ing)|wav(?:e|ing)|greet|bow|dance|show|head|ear[s]?|body|gestures?|"
    r"silently|without (?:words|speaking)|mime|act|repeat|again|another|same|do (?:that|it)|"
    r"सिर|सर|हिलाओ|नाच|फिर|दोबारा|sir|hilao|nacho|phir)(?!\w)",
    re.I,
)


def conversational_gesture(words, args):
    """Keep a spoken reply from borrowing a requested movement for punctuation.

    Local expression already accompanies speech. Leave a direct request,
    a cue in a game and a short continuation open to the normal checks.
    """
    if not CHAT.search(words) or GESTURE.search(words):
        return False
    steps = args.get("perform", {}).get("steps", ())
    if len(steps) == 1:
        return steps[0].get("skill") in {"nod", "shake", "greet", "farewell"}
    return args.get("movement") in {"nod", "shake"} or args.get("instruction", "").startswith("Wave ")


# A request to pause somebody else's player sometimes elicits a stop
# proposal for the robot. Only an explicit player or programme qualifies.
PAUSE = r"(?:pause|पॉज़?|पौज़?)"
MEDIA = r"(?:song|music|video|movie|film|show|podcast|tv|gaana|gana|गाना|म्यूज़?िक|टीवी|वीडियो|फ़?िल्म)"
PAUSE_MEDIA = re.compile(
    rf"(?<!\w)(?:{PAUSE} (?:the |that |this |your )?{MEDIA}|{MEDIA} (?:को |ko )?{PAUSE})(?!\w)", re.I
)


def pause_player(words):
    """Never treat a bare pause, an actual stop or a second order as a media request."""
    from loopy.judgment.orders import found
    from loopy.providers import gpt_tools

    if not PAUSE_MEDIA.search(words):
        return False
    rest = PAUSE_MEDIA.sub(" ", words, count=1)
    return not (
        re.search(rf"(?<!\w)(?:{PAUSE}|loopy|लूपी|रुक\S*|ठहर\S*|थम\S*|बंद|रोक\S*)(?!\w)", rest, re.I)
        or gpt_tools.STOPS.search(words)
        or gpt_tools.CALLED_OFF.search(words)
        or gpt_tools.POSES.search(words)
        or found(words)[0]
    )


# A stop on its own has a silent answer. Leave "stop and tell me why",
# stories and questions about stopping available to the speaking part.
STOP_ONLY = re.compile(
    r"(?:[,.!?।…\s]*(?:loopy|please|now|okay|ok|hey|लूपी|अब)\b)*"
    r"(?:[,.!?।…\s]*(?:stop(?: (?:dancing|moving|it))?|hold still|freeze|enough|बस|रुको|रुक जाओ|ruko|bas)(?!\w))+"
    r"(?:[,.!?।…\s]*(?:loopy|please|now|okay|ok|thanks|लूपी)(?!\w))*[,.!?।…\s]*",
    re.I,
)

# A movement in asterisks can turn into actual speech, without a tool
# call. Keep ordinary emphasis and descriptions in the visitor's reply.
STAGE_DIRECTION = re.compile(
    r"(?:^|\n)\s*(?:\*+|\()\s*(?:nods?|shakes?|moves?|turns?|tilts?|bows?|waves?|"
    r"dances?|motioning|nodding|shaking|moving|turning|tilting|bowing|waving|dancing)\b|"
    r"\*+\s*(?:(?:system |body )?action|tool call|function call)\s*:|\(\s*body action\s*:|"
    r"\*+\s*call\s+`?(?:move|perform|[a-z]+_[a-z_]+)\b|"
    r"\bcall\s+`?(?:think_back|body_action|think back first|body action with|move with movement)\b|"
    r"\bcall\s+`[a-z_]+`\s+with\b|\b(?:body_action|think_back)\s*\(",
    re.I,
)


def no_voice(words):
    return bool(
        STOP_ONLY.fullmatch(words)
        or withdrawn(words)
        or re.search(
            r"\b(?:silently|in silence|no (?:words|talking|speech|sound)|without (?:saying|speaking|talking|a word|any sound)|"
            r"don['’]?t (?:talk|speak|say (?:anything|a word))|stop talking)\b"
            r"|(?<!\w)(?:चुपचाप|बिना बोले|चुप रहो)(?!\w)",
            words,
            re.I,
        )
    )


def paired_speech(words, request):
    """Recover a missing timing cue on a requested simultaneous gesture.

    The move is already a validated proposal. Don't derive a move, a
    performance step or its word from a transcript. The existing speaker
    clock can time a simple gesture to whatever speech is actually heard.
    """
    name, args = request
    if name != "direct_body" or args.get("purpose") != "request" or args.get("hold_across_interruptions"):
        return request
    if "with_sound" in args and (no_voice(words) or args["with_sound"] == "voice" and not with_voice(words, args)):
        # A dance with an unsolicited voice cue will wait for a reply
        # that may never be spoken. Keep the validated movement itself.
        return name, {k: v for k, v in args.items() if k != "with_sound"}
    if _laughing(args) and LAUGHTER.fullmatch(words.strip()):
        return name, dict(args, with_sound="voice")
    if "movement" not in args and "perform" not in args:
        return request
    if not re.search(r"\b(?:while|at the same time|as you (?:say|speak|talk|tell)|together with)\b", words, re.I):
        return request
    if re.search(r"\b(?:when|while|as) (?:i|we)\b|\b(?:then|after|before|instead)\b", words, re.I):
        return request
    if any(s.get("when", "after") not in ("now", "after") for s in args.get("perform", {}).get("steps", ())):
        return request
    joined = dict(args, with_sound="voice")
    return (name, joined) if with_voice(words, joined) else request


def with_voice(words, args):
    """When a silent success would swallow the other half of the request."""
    if no_voice(words) or re.search(r"\bwhen (?:i|we) (?:say|speak|count)\b", words, re.I):
        return False
    steps = args.get("perform", {}).get("steps", ())
    if _laughing(args) and LAUGHTER.fullmatch(words.strip()):
        return True
    return any(step.get("when") == "word" for step in steps) or bool(
        args.get("with_sound")
        and re.search(
            r"(?<!\w)(?:say|saying|tell|telling|talk|talking|speak|speaking|call out|shout|whisper|"
            r"count|counting|aloud|out loud|greet|read|repeat|बोलो|कहो|गिनो|बताओ)(?!\w)",
            words,
            re.I,
        )
    )


def voice_after_action(words):
    """A cue in with_sound can only identify the start of a longer count."""
    if LAUGHTER.fullmatch(words.strip()):
        return "The body is ready. Laugh out loud now, in the style requested. Just the sound. No further call."
    count = re.search(r"\bcount(?: (?:out loud|slowly|aloud|quickly))?(?: from (?:one|1))? to (\w+)\b", words, re.I)
    if count and not re.search(r"\b(?:instead|except|only|skip|backwards?|don['’]?t|then (?:say|tell))\b", words, re.I):
        names = tuple(COUNT_WORDS.values())
        last = count[1].lower()
        last = COUNT_WORDS.get(last, last)
        if last in names[2:]:
            spoken = ", ".join(names[1 : names.index(last) + 1])
            return (
                "The body is ready. In one reply say the complete count aloud with a beat between numbers. "
                f"Say exactly '{spoken}.' No further call."
            )
    return "The body is ready. Say the full requested phrase now, including the first word. No further call."

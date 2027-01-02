"""Whether somebody tells Loopy to hold still, to stop, that it may move again, to go on or to dance, from their words as they come.

A stop must not wait for a model. So this takes only what is plain, at the word that makes it plain, and the line reader
and System 2 understand the rest a moment later. ``Orders`` is asked with every line that may have changed:

    orders = Orders()
    orders(line, "Okay, freeze")                 ("hold", True)
    orders(line, "Okay, freeze when I clap")     ("taken back", False), since it was not meant for now
"""

from __future__ import annotations

import itertools
import re
import unicodedata

_HER = "loopy|loopie|lupi|lupe|lukey|lookie"  # as either recogniser writes her name
_CALLED = _HER + "|whoopi|whoopee|rupee|ruby|robot|buddy|pal|mate|dude|bro|man|bot|babe|honey|love|darling|dear|sweetie|sweetheart|friend|little (?:one|guy|buddy|fella|dude|man|bot|robot|friend)"
# What may come before an order without changing it.
_FIRST = (rf"(?:{_CALLED}|okay|ok|hey|hi|oi|oh|ooh|ah|no|nope|yeah|yes|alright|all right|right|well|whoa|woah|wow|easy|please|now|just|and|but|so|there|uh|um|er|hmm|shh|"
          r"my (?:god|gosh|goodness)|god|careful|watch out|one two three|three two one|ek do teen|teen do ek|arre|arey|oye|achha|accha|acha|theek hai|haan|chalo|zara|ab|abhi|yaar|bhai|beta|actually|quick|quickly|everybody|everyone|(?:can|could|would|will) you|you (?:can|should|must|have to|need to|better)|you'd better|i (?:said|say|told you to)|maine (?:kaha|bola)|i (?:want|need) you to|"
          r"let's|try to|simon says|thanks|thank you)")
_DOING = "dancing|nodding|wiggling|wobbling|bouncing|jumping|spinning|swaying|twitching|fidgeting|rocking|headbanging|bobbing|whirring|buzzing|beeping"
_PERHAPS = "moving|turning|rolling|shaking|following|copying|mimicking|mirroring|staring|looking|laughing|giggling|performing|playing|acting"  # their own, too
_COUNTS = dict(one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, fifteen=15, twenty=20, thirty=30, forty=40, fifty=50, sixty=60, ninety=90)
_COUNT = "|".join(_COUNTS)
# What may come after it: words that only stress it, each by itself since they come one by one, and words that begin something new.
_MORE = (rf"(?:{_CALLED}|it|that|this|now|right|there|here|please|already|again|up|okay|ok|just|all|completely|everything|thanks|thank you|yourself|for|me|of|today|"
         rf"a|an|{_COUNT}|\d+|few|couple|half|another|little|whole|seconds?|secs?|minutes?|moments?|bit|ticks?|tic|while|inch|muscle|"
         rf"yahin|wahin|zara|ab|abhi|na|yaar|bhai|beta|ek|thoda|{_DOING}|{_PERHAPS}|stop|wait|freeze|halt)")
_NEW = (r"(?:i|i'm|i'll|i've|i'd|you|you're|you'll|you've|we|we're|we'll|he|he's|she|she's|they|they're|it's|that's|there's|what|why|who|how|not|let|lemme|let's|don't|do not|before|or|and|then|"
        r"because|cause|while|so|but|doing|where|exactly|as|like|with|main|mujhe|yeh?|woh?|kya|tum|aap|hum|pehle|kyunki)")
_THEN = rf"(?: {_MORE})*(?: {_NEW}(?: .*)?)?"
_STILL = (r"(?:hold|stay|keep|sit|stand|be|remain)(?: (?:very|really|perfectly|completely|absolutely|right|just|both|it|your head|your body|yourself|yourselves))* (?:still|steady)|"
          r"(?:stop|quit|no) moving|freeze|(?:don't|do not|don't you|don't you dare|don't even|no one|nobody) (?:move|budge|twitch)|(?:i told you |try )?not (?:to )?(?:move|budge|twitch)|"
          r"stay (?:exactly |just |right )?(?:like (?:that|this)|as you are)|hold (?:that|this|the|your) (?:pose|position)|"
          r"(?:mat|na) hil(?:o|na|iye)|hil(?:o|na) (?:mat|nahi)|(?:aise|waise) hi (?:raho|ruko)|(?:freeze|still) (?:ho jao|raho)")
# Romanized Hindi. A word that is not here makes a line something else: "ruko mat" is not to stop.
_RUKO = (r"(?:yahin |wahin )?(?:rukk?o|rukiye|ruk (?:jaa?o?|jaiye)|th[ae]ha?ro|tehro|th[ae]h[ae]r (?:jao?|jaiye))|"
         r"(?:(?:naa?chna|dance|hilna|yeh?|ise|isko|sab) )?(?:band|bandh|stop) (?:karo|kar do|kardo|kariye|kar)|bahut ho gaya")
_BAS = rf"bas(?: (?:{_CALLED}|bas|karo|kar|kariye|ab|abhi|ho gaya|bahut|na|yaar|bhai|beta|please))*"  # with anything else behind it, it only means "just"
_SOFTLY = (r"wait(?! for it\b)|pause|enough|hold (?:it|on|up|your (?:horses|wheels|fire|roll))|hang on|(?:sit|hang) tight|time out|cancel (?:that|it)|stay (?:right )?(?:put|there|here)|"
           r"(?:that's|that is) (?:quite |more than )?enough|(?:that'll|that will) do")
_FREE = (r"(?:(?:you (?:can|may)|you're allowed to) (?:move|dance|relax|breathe)(?: around| freely)?|(?:move|dance|start moving)(?: around)? again|you're free(?: to (?:move|go))?|"
         r"unfreeze|at ease|as you were|carry on|release|resume(?: moving)?|you don't (?:have|need) to (?:hold|stay|keep|be|stand|sit) still)"
         r"(?: (?:now|again|around|anymore|any more|please|if you (?:like|want)|" + _CALLED + "))*")
# That what somebody has just stopped goes on, in both languages of the house. It means nothing at any other time.
_AGAIN = (r"(?:(?:go|go on|go ahead|go for it|continue|keep (?:going|moving|it up|at it)|encore|once more|once again|(?:do (?:it|that) )?again|(?:one|some) more(?: time)?|more|start (?:again|over)|start|"
          r"chalo|chal|chalu(?: (?:karo|kar do|rakho|ho jao?))?|shuru(?: (?:karo|kar do|ho jao?))?|phir se|fir se|dobara|jaari rakho|(?:ek|1) baar (?:aur|phir(?: se)?)|"
          r"aur (?:karo|naa?cho)|(?:naa?chte|karte|chalte) raho|naa?cho|naa?ch)"
          r"(?: (?:now|again|please|already|on|loopy|then|go|na|naa?cho|karo|shuru|phir se|fir se|" + _CALLED + "))*)")
_DANCE = (r"(?:(?:(?!.*\b(?:when|if|said|says|asked|told|tell|he|she|they)\b).* )?can you |(?:do |don't )?you (?:want to|wanna) |wanna |why don't you |shall we |go on |come on )?(?:just |all )?"
          r"(?:dance|why aren't you dancing|(?:start|keep|get|be) dancing|(?:do|show (?:me|us)|give (?:me|us)) (?:a|your|another|some|that|us a|me a) (?:[a-z]+ ){0,2}?(?:dance|moves)|bust (?:a|some) moves?|get your groove on)"
          r"(?: (?:to|with|for|like|until|till|as long as|as)(?: .*)?| (?:now|again|please|already|around|a little|a bit|more|some more|too|loopy|then|harder|faster|bigger|crazy|dance))*")
_KINDS = [(kind, re.compile(rf"(?:{_FIRST} )*(?:{words})")) for kind, words in (
    ("dance", _DANCE), ("release", _FREE), ("go", _AGAIN), ("hold", f"(?:{_STILL}){_THEN}"), ("stop", rf"(?:(?:stop|quit) (?:{_DOING})(?: .*)?|(?:stop|quit) the (?:dance|dancing|show|performance)|"
                                                          rf"(?:stop|halt|(?:{_RUKO})(?: (?:{_RUKO}))*|quit (?:it|that)|(?:cut|knock) it (?:out|off)|no more dancing|(?:don't|do not) dance){_THEN}|{_BAS})"), ("wait", f"(?:{_SOFTLY}){_THEN}"))]
_HOLD = dict(_KINDS)["hold"]
_MENTIONS = re.compile(r"\b(?:stop\w*|fr(?:ee|o)z\w*|still|wait\w*|halt\w*|ruk\w*|bas)\b")
_ALONE = re.compile(rf"(?:{_FIRST} )*(?:hold|stay)")  # an order only when nothing comes after it
_THEIRS = dict(word.split("=") for word in (  # Transliterate supported Hindi words from captions.
    "रुको=ruko रुकिए=rukiye रुकिये=rukiye रुक=ruk जाओ=jao जा=ja जाइए=jaiye ठहरो=thehro ठहर=thehar बस=bas बंद=band बन्द=band करो=karo कर=kar दो=do करिए=kariye कीजिए=kariye "
    "मत=mat ना=na न=na नहीं=nahi हिलो=hilo हिलना=hilna हिलिए=hiliye नाचना=nachna डांस=dance स्टॉप=stop स्टाप=stop फ्रीज=freeze वेट=wait अरे=arre ओए=oye अच्छा=achha हाँ=haan हां=haan चलो=chalo "
    "जरा=zara अब=ab अभी=abhi यहीं=yahin वहीं=wahin यार=yaar भाई=bhai बेटा=beta प्लीज=please लूपी=loopy इसे=ise इसको=isko ये=ye यह=yeh वो=wo वह=woh सब=sab एक=ek मिनट=minute सेकंड=second "
    "थोडा=thoda मैं=main मुझे=mujhe क्या=kya तुम=tum आप=aap हम=hum पहले=pehle क्योंकि=kyunki ऐसे=aise वैसे=waise ही=hi रहो=raho हो=ho गया=gaya बहुत=bahut जब=jab तक=tak अगर=agar बाद=baad "
    "ने=ne उसने=usne उन्होंने=unhone कि=ki बोला=bola बोली=boli बोले=bole कहा=kaha कहता=kehta कहती=kehti कहते=kehte चिल्लाया=chillaya चिल्लाई=chillayi "
    "चल=chal चालू=chalu शुरू=shuru शुरु=shuru रखो=rakho फिर=phir से=se दोबारा=dobara दुबारा=dobara जारी=jaari बार=baar और=aur नाचो=nacho नाच=nach नाचते=nachte करते=karte चलते=chalte").split())
# GPT-Live writes "Nod twice Stop" when people pause between the two for less than a turn, or "on the ledgeWould you not budge".
# Only the capital shows where the second began.
_BEGINS = re.compile(r"(?:(?<=[^\W_])\s+|(?<=[a-z]))(?=(?:Can|Could|Would|Just|Please|Stop|Halt|Freeze|Unfreeze|Wait|Hold|Enough|Quit|Don['’]t|Do not|No|Okay|Hey|Keep|Stay|Hang|Cut|That['’]s|You can|Go|Dance)\b)")
# And whoever calls it by its name in the middle of a line begins anew: "the goose is winning okay Loopy stop". Unless somebody says that one should.
_CALLS = re.compile(rf"(?<=[^\W_])\s+(?=(?:okay|ok|hey|oh|no|now|alright)[ ,]+(?:{_HER})[ ,]+(?:stop|halt|freeze|wait|hold|enough|ruko|bas)\b)", re.I)
_CITES = re.compile(r"\b(?:sa(?:y|ys|id|ying)|tell|tells|told|i go|goes|went|like|yell\w*|shout\w*|call\w*)(?: (?:to )?\w+)?$", re.I)
# The quick recogniser writes neither capitals nor full stops. But nobody says "can you not move" in the middle of something else, unless they tell or wonder about it.
_PLEADS = re.compile(r"(?<=[^\W_])\s+(?=(?:can|could|would) you (?:(?:please|just) )*not (?:move|budge)\b)", re.I)
_WONDERS = re.compile(rf"{_CITES.pattern}|\b(?:ask\w*|how|why|what|when|where|if|whether)(?: \w+)?$", re.I)
_SOUNDS = re.compile(r"\[[\w ]{0,20}(?:\]|$)")  # "[laugh] Stop!" is how GPT-Live writes it when somebody laughs
_ONLY = re.compile(rf"{_FIRST}(?: {_FIRST})*")
_WHEN = re.compile(r"(?:.* )?(?:when|whenever|if|once|after|unless|every time|as soon as|jab|agar|jaise hi|baad)(?: .*)?")  # for later
_SPOKE = r"(?:said|says|yelled|yells|shouted|shouts|screamed|asked|bol[aei]|kaha|keht[aei]|bolt[aei]|chillay[ai])"
_TOLD = re.compile(rf".*\b(?<!i )(?<!maine )(?:{_SPOKE}|say|saying|told|tells|tell|goes|went|like|called|means|sang|sings|word)(?: ki| that)?")  # somebody's words
_WHO = re.compile(rf"(?:he|she|they|somebody|someone|everybody|usne|unhone|(?:[a-z]+ )?[a-z]+ ne) {_SPOKE}(?: (?:so|that|it|again|loudly|to (?:him|her|them|me|us)|tha|thi|hai))*")  # those before


def _latin(text):
    """In small letters from a to z. A word in others stays one, though nobody here knows it."""
    text = unicodedata.normalize("NFD", _SOUNDS.sub(" ", text).lower().replace("’", "'").replace("।", ". ")).replace("\u093c", "")  # without dots below and accents
    text = re.sub(r"[\u0900-\u0963\u0970-\u097f]+", lambda word: _THEIRS.get(word[0], "qq"), text)
    return re.sub(r"[^\W\d_a-z]+", "qq", re.sub(r"[\u0300-\u036f]", "", text))


# What makes a request of "dance", and what makes an order of it all the same.
_ASKS = re.compile(r"\b(?:please|(?:can|could|would|will|won't|do|don't|aren't) you|wanna|want to|shall we|let's|with|to|for|like|until|till|again|more|some|an?|your|keep|start|go on|come on|chalo)\b")
_BARKS = re.compile(r"\b(?:now|already|right away|immediately|robot|machine|monkey|thing)\b")
_INSISTS = re.compile(r"\b(?:i (?:said|say|told you)|maine (?:kaha|bola))\b")
_KINDLY = re.compile(r"\b(?:please|sorry|(?:can|could|would|will) you)\b")
_BEFORE = re.compile(rf".*[.!?…](?=.*\b(?:danc|na+ch|moves))|.*\b(?:{_CALLED})\b[ ,]*(?=dance)", re.S)  # a line may hold what was said to others before


def barked(text):
    """Whether a dance is ordered and not plainly asked for: "Dance!", "Loopy. Dance. Now.", "I said dance!". The words come one by one,
    so "Loopy, dance" is still open: "now" may follow, or "for me"."""
    text = _BEFORE.sub("", _latin(_BEGINS.sub(". ", text)), count=1)
    return not _KINDLY.search(text) and bool(_INSISTS.search(text) or _BARKS.search(text) or not _ASKS.search(text))


# Words right before "stop" that make it a part of what is said and no order, with nothing but a name or one of the second kind between.
_PART = re.compile(r"(?:to|not|never|\w+(?:n't|'ll|'d)|the|an?|my|your|his|her|our|their|next|last|first|second|third|final|any|every|each|long|short|quick|i|we|they|he|she|who|which|what|or|"
                   r"until|till|when|if|before|after|once|while|say|says|said|saying|tells?|told|yell(?:s|ed)?|shout(?:s|ed)?|call(?:s|ed)?|can|could|will|would|should|shall|must|may|might|"
                   r"did|does|do|gonna|wanna|gotta|makes?|made|lets?|had|has|have|be|is|are|was|were|been|am|almost|always|finally|ever|even|only|of|by|for|from|with|without|main|tak|usne|ne|mat|nahi)")
_NAMES = frozenset(re.findall(r"\w+", _CALLED))
_BETWEEN = _NAMES | {"really", "probably", "maybe", "just", "all", "both", "definitely"}
# After "it" or "you" it takes one of these a little before: "why did you stop" and "make it stop", but not "the gulls love you, stop".
_WHOM = ("you", "it", "him", "them", "us", "me", "that", "this", "people", "everybody", "everyone")
_LEADS = re.compile(r"\b(?:is|are|was|did|does|do|\w+n't|when|if|why|how|until|till|before|after|once|makes?|made|making|lets?|want|wants|should|can|could|will|would|must|may|might|have|had|help|see|saw|watch|hear|heard|need|get|got)\b")
_QUOTED = re.compile(rf".*\b(?:{_SPOKE}|say|saying|tell|tells|told)(?: (?:okay|ok|hey|oh|now|please))*")
_AFTER = re.compile(rf"(?: ?{_MORE})*(?: ?(?:l[aeiou]+[bcfkp]\w{{0,3}}|wh?oo\w+|r[ou]+[bp]\w*))?")  # and her name, however it was written down
_HOLDS = ("hold", "stay", "keep", "stand", "sit", "be", "halt")
_BEGUN = re.compile(r"(?:.*\s)?(?:sto?|stil?|fre?|freez|hal?|wai?|ruk)", re.S)


def begun(text):
    """Whether the last word may be the beginning of one that ``mentions`` finds. Whoever writes down what is said piece by piece ends it a moment later."""
    return bool(_BEGUN.fullmatch(_latin(text).strip()))


def explained(text):
    """Whether these words of the quick recogniser, in which there is no order although ``mentions`` finds a word for one, say themselves why:
    "don't stop", "till I say stop", "stop by the shop". If not, then they may have been written down wrongly, "a cake Lukey stop" for "Okay,
    Loopy, stop". And it writes no pauses: "there is a kite above me stop" is a stop, and "and freeze" may be "And... freeze!"."""
    words = re.findall(r"[a-z0-9']+", _latin(text))
    at = max((i for i, word in enumerate(words) if word in ("stop", "freeze", "halt", "wait", "still") or word[:3] == "ruk"), default=None)  # "cold still" may be "Hold still!"
    after = "" if at is None else " ".join(words[at + 1:])
    if at is None or not _AFTER.fullmatch(after) or words[at] == "wait" and after == "for it":
        return True
    before = words[:at - (words[at] == "still" and at > 0 and words[at - 1] in _HOLDS)]
    named = bool(before) and before[-1] in _NAMES
    while before and before[-1] in _BETWEEN:
        before.pop()
    if not before:
        return False
    line = " ".join(before)
    if before[-1] in _WHOM:  # "does it bite me, Loopy? Stop." But nobody makes her Loopy stop
        return not named and bool(_LEADS.search(" ".join(before[-4:-1])))
    return bool(_PART.fullmatch(before[-1]) or _WHEN.fullmatch(" ".join(before[-8:])) or words[at] == "stop" and words[at - 1] in ("bus", "train", "full", "pit") or _QUOTED.fullmatch(line))


# To bed. The whole line has to be that and nothing else: her name, a good night, and small words around it. Only her own names, since "go to bed, sailor" is for somebody else.
_GOOD_NIGHT = r"(?:good ?night|night night|nighty night|sweet dreams|sleep (?:well|tight))"
_NIGHT = re.compile(rf"\b{_GOOD_NIGHT}\b")
_BY_NAME = re.compile(rf"\b(?:{_HER})\b")
_TO_BED = re.compile(rf"(?:(?:{_HER}|robot|okay|ok|alright|all right|right|well|hey|oh|no|yes|yeah|so|and|now|then|please|just|uh|um|{_GOOD_NIGHT}|(?:can|could|will|would) you|you (?:can|may|should|have to|need to)) )*"
                     r"(?:(?:go|get)(?: on)?(?: back)? to (?:sleep|bed)|off to (?:bed|sleep) with you)"
                     rf"(?: (?:{_HER}|robot|now|then|please|okay|ok|for (?:now|today|tonight)|again|{_GOOD_NIGHT}|bye|bye bye|goodbye|thanks|thank you|see you (?:later|soon|tomorrow|in the morning)))*")


def says_good_night(text):
    return bool(_NIGHT.search(_plain(text)))


def _plain(text):
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", _latin(text)).split())


def to_bed(text, before=""):
    """Whether somebody sends her to sleep with these words and says nothing else: "" if not, "named" if her name is among them, "night" with a good night,
    and "bare" for a plain "go to bed", which may be for anybody. ``before`` is what they said until a pause: after "don't" or "she said" it is no order."""
    words, last = _plain(text), _plain(before).split()[-1:]
    if not _TO_BED.fullmatch(words) or "?" in text and not re.search(r"\b(?:can|could|will|would) you\b", words) or last and _PART.fullmatch(last[0]):  # "Go to bed?" asks
        return ""
    return "named" if _BY_NAME.search(words) else "night" if _NIGHT.search(words) else "bare"


def mentions(text):
    """Whether one of the words that the ear for stops listens for (``sound.stops``) is among these, order or not."""
    return bool(_MENTIONS.search(_latin(text)))


def again(text):
    """The order that follows the last word but one that ``mentions`` finds, or "". "Keep dancing till I say stop" goes on with "stop"."""
    text = _latin(text)
    ends = [m.end() for m in _MENTIONS.finditer(text)]
    return (found(text[ends[-2]:])[0] or [""])[-1] if len(ends) > 1 else ""


# A stop that is about nothing but being still. "Stop it" may be about anything, and "you can halt now" and "let's stop here" are not for her to obey.
_BARE = re.compile(rf"(?!(?:.* )?(?:you can|let's|try to)(?: (?:just|please|now))* (?:stop|halt))(?:(?:{_FIRST}|wait) )*(?:stop|halt)(?: (?!(?:it|that|this|up|again|today|staring|looking|laughing|giggling|following|copying|mimicking|mirroring|performing|playing|acting)\b){_MORE})*"
                   r"(?: (?:i|i'm|i'll|i've|i'd|we|we're|we'll|he|he's|she|she's|they|they're|there's|what|why|who|how|let|lemme)(?: .*)?)?")
_SPAN = re.compile(rf"\bfor (?:another )?(\d{{1,3}}|half a|(?:{_COUNT})(?:[ -](?:{_COUNT}))?) (?:whole )?(sec|min)\w*")
_LEADS_UP = re.compile(rf"(?:{_FIRST}|wait)(?: (?:{_FIRST}|wait))*")
# And it is none when it goes on about her, "stop, you're such a riot", or names somebody else, "Stop, Bruno!"
_BANTER = re.compile(r"(?:you|you'\w+|that's|that is|it's|this is)\b.*|\w+")
_FUNNY = re.compile(r"\b(?:funny|hilarious|silly|laugh\w*|giggl\w*|killing|dying|breathe|cute|adorable|sweet|love|blush\w*|flatter\w*|kidding|joking|ridiculous|embarrass\w*|tickl\w*|no way)\b")


def stills(text):
    """Whether the last order in these words is a plain wish that she keeps still, so that it counts as well when she only moves by herself.
    "Please halt for a while" is one. "Wait, wait" may be said to sad news, and "stop it, you silly turnip" in fun."""
    sentences = _sentences(text)
    at = next((i for i in reversed(range(len(sentences))) if {"hold", "stop"} & set(found(sentences[i])[0])), None)
    if at is None or _FUNNY.search(" ".join(sentences[at:at + 2])):
        return False
    clauses = [" ".join(re.sub(r"[^a-z0-9' ]", " ", c).split()) for c in re.split(r"[,;:—–]+|\s-+\s|\s(?=and\s)", sentences[at])]
    clauses = [*itertools.dropwhile(_LEADS_UP.fullmatch, filter(None, clauses))]
    if not clauses or not (_BARE.fullmatch(clauses[0]) or _HOLD.fullmatch(clauses[0])):
        return False
    more = [c for c in clauses[1:] if not (_LEADS_UP.fullmatch(c) or any(order.fullmatch(c) for _, order in _KINDS))]
    return not any(c.startswith("and ") or _BANTER.fullmatch(c) for c in more)


def lasts(text):
    """The seconds for which the last such wish in these words asks, or 0. "For a second" and "for a minute" are no measure of time."""
    spans = [_SPAN.search(sentence) for sentence in _sentences(text) if {"hold", "stop"} & set(found(sentence)[0])]
    if not spans or spans[-1] is None:
        return 0.
    many, unit = spans[-1].groups()
    many = .5 if many == "half a" else float(many) if many.isdigit() else sum(_COUNTS[word] for word in re.split("[ -]", many))
    return many * (60. if unit == "min" else 1.)


def _sentences(text):
    text = _BEGINS.sub(". ", _SOUNDS.sub(" ", text))
    text = _CALLS.sub(lambda m: m[0] if _CITES.search(text[:m.start()]) else ". ", text)
    text = _PLEADS.sub(lambda m: m[0] if _WONDERS.search(text[:m.start()]) else ". ", text)
    return re.findall(r"[^.!?…]+[.!?…]*", _latin(text))


_WITHDRAWN = re.compile(
    r"(?:^|[.!?,;…—।]\s*|(?<!\w)(?:no|wait|actually)\s+)"
    r"(?:(?:no|wait|actually|loopy|please)[,.!\s]+)*(?:never ?mind|cancel (?:it|that)|रहने दो|rehne do)"
    r"(?:[,!.\s]+(?:please|loopy|thanks))?[,.!?…।\s]*$", re.I)


def withdrawn(text):
    """A final change of mind. 'Never mind the rain' and 'Never mind. Dance!' leave the new wish open."""
    return bool(_WITHDRAWN.search(text.strip()))


def found(text):
    """(every order in these words, in turn, whether the last is all that is said): "hold", "stop", "release", "go" or "dance"."""
    if withdrawn(text):
        # Both requests may arrive at once. Never start the dance at the
        # beginning of a caption after the speaker has already cancelled it.
        return ["stop"], True
    out, last, asked = [], False, False  # ``asked``: something else than an order was said before
    for sentence in _sentences(text):
        only, plainly = True, True  # whether this sentence has been nothing but an order, and nothing that makes it somebody else's or one for later
        before = len(out)
        parts = re.split(r"([,;:.!?…—–\"“”]+|\s-+\s|\sand\s)", sentence)
        for clause, joined, end in zip(parts[::2], ["", *parts[1::2]], [*parts[1::2], ""], strict=False):
            clause = " ".join(re.sub(r"[^a-z0-9' ]", " ", clause).split())
            if not clause:
                continue
            if last and out and _WHO.fullmatch(clause):  # "Stop!" she said
                out.pop()
            later = bool(_WHEN.fullmatch(clause))
            kind = next((kind for kind, order in _KINDS if order.fullmatch(clause)), "wait" if end and _ALONE.fullmatch(clause) else "")
            # "The red one, wait, the blue one" is no order, and "nod twice and freeze" is a request that System 2 carries out.
            # So is "Turn to the left. And stay there", which a transcript may write as two sentences.
            goes_on = asked and kind == "wait" and ("and" in joined or clause.startswith("and "))
            if kind and plainly and not later and not goes_on and (only or kind not in ("wait", "go") and "and" not in joined and not clause.startswith("and ")):
                out.append("stop" if kind == "wait" else kind)
                last = only
            else:
                last = last and bool(_ONLY.fullmatch(clause))
            only = only and bool(kind or _ONLY.fullmatch(clause))
            plainly = (plainly or bool(kind)) and not later and not _TOLD.fullmatch(clause)
        asked = asked or not only
        if not only:  # "go on, tell me about it" and "chalo, something else now" are not about the dance
            out[before:] = [kind for kind in out[before:] if kind != "go"]
    return out, last


class Orders:
    """Tells of every order once, however often its line is read again."""

    def __init__(self):
        self.lines = {}

    def __call__(self, line, text):
        """(what is new in this line, whether that is all that is said). An order, "taken back" when the last one turns out to be the
        beginning of something else, "other" when something else is being said, or "" for nothing."""
        now, before = found(text), self.lines.get(line, ([], True))
        if now == before:
            return "", True
        self.lines = dict([*self.lines.items()][-31:]) | {line: now}
        orders, last = now
        new = "taken back" if len(orders) < len(before[0]) else orders[-1] if orders != before[0] else "" if last else "other"
        return new, last

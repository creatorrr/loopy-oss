"""Whether somebody tells Loopy to hold still, to stop, that it may move again, to go on or to dance, from their words as they come.

A stop must not wait for a model. So this takes only what is plain, at the word that makes it plain, and the line reader
and System 2 understand the rest a moment later. ``Orders`` is asked with every line that may have changed:

    orders = Orders()
    orders(line, "Okay, freeze")                 ("hold", True)
    orders(line, "Okay, freeze when I clap")     ("taken back", False), since it was not meant for now
"""

from __future__ import annotations

import re
import unicodedata

_CALLED = "loopy|loopie|lupi|whoopi|whoopee|rupee|ruby|robot|buddy|pal|mate|dude|bro|man|bot|babe|honey|love|darling|dear|sweetie|sweetheart|friend|little (?:one|guy|buddy|fella|dude|man|bot|robot|friend)"
# What may come before an order without changing it.
_FIRST = (rf"(?:{_CALLED}|okay|ok|hey|hi|oi|oh|ooh|ah|no|nope|yeah|yes|alright|all right|right|well|whoa|woah|wow|easy|please|now|just|and|but|so|there|uh|um|er|hmm|shh|"
          r"my (?:god|gosh|goodness)|god|careful|watch out|one two three|three two one|ek do teen|teen do ek|arre|arey|oye|achha|accha|acha|theek hai|haan|chalo|zara|ab|abhi|yaar|bhai|beta|actually|quick|quickly|everybody|everyone|(?:can|could|would|will) you|you (?:can|should|must|have to|need to|better)|you'd better|i (?:said|say|told you to)|maine (?:kaha|bola)|i (?:want|need) you to|"
          r"let's|try to|simon says|thanks|thank you)")
_DOING = "dancing|nodding|wiggling|wobbling|bouncing|jumping|spinning|swaying|twitching|fidgeting|rocking|headbanging|bobbing|whirring|buzzing|beeping"
_PERHAPS = "moving|turning|rolling|shaking|following|copying|mimicking|mirroring|staring|looking|laughing|giggling|performing|playing|acting"  # their own, too
# What may come after it: words that only stress it, each by itself since they come one by one, and words that begin something new.
_MORE = (rf"(?:{_CALLED}|it|that|this|now|right|there|here|please|already|again|up|okay|ok|just|all|completely|everything|thanks|thank you|yourself|for|me|of|today|"
         r"a|an|one|two|three|five|ten|twenty|thirty|few|couple|half|another|little|seconds?|secs?|minutes?|moments?|bit|ticks?|tic|while|inch|muscle|"
         rf"yahin|wahin|zara|ab|abhi|na|yaar|bhai|beta|ek|thoda|{_DOING}|{_PERHAPS}|stop|wait|freeze|halt)")
_NEW = (r"(?:i|i'm|i'll|i've|i'd|you|you're|you'll|you've|we|we're|we'll|he|he's|she|she's|they|they're|it's|that's|there's|what|why|let|lemme|let's|don't|do not|before|or|and|then|"
        r"because|cause|while|so|but|doing|where|exactly|as|like|with|main|mujhe|yeh?|woh?|kya|tum|aap|hum|pehle|kyunki)")
_THEN = rf"(?: {_MORE})*(?: {_NEW}(?: .*)?)?"
_STILL = (r"(?:hold|stay|keep|sit|stand|be|remain)(?: (?:very|really|perfectly|completely|absolutely|right|just|both|it|your head|your body|yourself|yourselves))* (?:still|steady)|"
          r"(?:stop|quit|no) moving|freeze|(?:don't|do not|don't you|don't you dare|don't even|no one|nobody) (?:move|budge|twitch)|"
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
_MENTIONS = re.compile(r"\b(?:stop\w*|fr(?:ee|o)z\w*|still|wait\w*|halt\w*|ruk\w*|bas)\b")
_ALONE = re.compile(rf"(?:{_FIRST} )*(?:hold|stay)")  # an order only when nothing comes after it
_THEIRS = dict(word.split("=") for word in (  # Transliterate supported Hindi words from captions.
    "रुको=ruko रुकिए=rukiye रुकिये=rukiye रुक=ruk जाओ=jao जा=ja जाइए=jaiye ठहरो=thehro ठहर=thehar बस=bas बंद=band बन्द=band करो=karo कर=kar दो=do करिए=kariye कीजिए=kariye "
    "मत=mat ना=na न=na नहीं=nahi हिलो=hilo हिलना=hilna हिलिए=hiliye नाचना=nachna डांस=dance स्टॉप=stop स्टाप=stop फ्रीज=freeze वेट=wait अरे=arre ओए=oye अच्छा=achha हाँ=haan हां=haan चलो=chalo "
    "जरा=zara अब=ab अभी=abhi यहीं=yahin वहीं=wahin यार=yaar भाई=bhai बेटा=beta प्लीज=please लूपी=loopy इसे=ise इसको=isko ये=ye यह=yeh वो=wo वह=woh सब=sab एक=ek मिनट=minute सेकंड=second "
    "थोडा=thoda मैं=main मुझे=mujhe क्या=kya तुम=tum आप=aap हम=hum पहले=pehle क्योंकि=kyunki ऐसे=aise वैसे=waise ही=hi रहो=raho हो=ho गया=gaya बहुत=bahut जब=jab तक=tak अगर=agar बाद=baad "
    "ने=ne उसने=usne उन्होंने=unhone कि=ki बोला=bola बोली=boli बोले=bole कहा=kaha कहता=kehta कहती=kehti कहते=kehte चिल्लाया=chillaya चिल्लाई=chillayi "
    "चल=chal चालू=chalu शुरू=shuru शुरु=shuru रखो=rakho फिर=phir से=se दोबारा=dobara दुबारा=dobara जारी=jaari बार=baar और=aur नाचो=nacho नाच=nach नाचते=nachte करते=karte चलते=chalte").split())
# GPT-Live writes "Nod twice Stop" when people pause between the two for less than a turn. Only the capital shows where the second began.
_BEGINS = re.compile(r"(?<=[^\W_])\s+(?=(?:Stop|Halt|Freeze|Unfreeze|Wait|Hold|Enough|Quit|Don['’]t|Do not|No|Okay|Hey|Keep|Stay|Hang|Cut|That['’]s|You can|Go|Dance)\b)")
_ONLY = re.compile(rf"{_FIRST}(?: {_FIRST})*")
_WHEN = re.compile(r"(?:.* )?(?:when|whenever|if|once|after|unless|every time|as soon as|jab|agar|jaise hi|baad)(?: .*)?")  # for later
_SPOKE = r"(?:said|says|yelled|yells|shouted|shouts|screamed|asked|bol[aei]|kaha|keht[aei]|bolt[aei]|chillay[ai])"
_TOLD = re.compile(rf".*\b(?<!i )(?<!maine )(?:{_SPOKE}|say|saying|told|tells|tell|goes|went|like|called|means|sang|sings|word)(?: ki| that)?")  # somebody's words
_WHO = re.compile(rf"(?:he|she|they|somebody|someone|everybody|usne|unhone|(?:[a-z]+ )?[a-z]+ ne) {_SPOKE}(?: (?:so|that|it|again|loudly|to (?:him|her|them|me|us)|tha|thi|hai))*")  # those before


def _latin(text):
    """In small letters from a to z. A word in others stays one, though nobody here knows it."""
    text = unicodedata.normalize("NFD", text.lower().replace("’", "'").replace("।", ". ")).replace("\u093c", "")  # without dots below and accents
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


def mentions(text):
    """Whether one of the words that the ear for stops listens for (``sound.stops``) is among these, order or not."""
    return bool(_MENTIONS.search(_latin(text)))


def again(text):
    """The order that follows the last word but one that ``mentions`` finds, or "". "Keep dancing till I say stop" goes on with "stop"."""
    text = _latin(text)
    ends = [m.end() for m in _MENTIONS.finditer(text)]
    return (found(text[ends[-2]:])[0] or [""])[-1] if len(ends) > 1 else ""


def found(text):
    """(every order in these words, in turn, whether the last is all that is said): "hold", "stop", "release", "go" or "dance"."""
    out, last, asked = [], False, False  # ``asked``: something else than an order was said before
    text = _latin(_BEGINS.sub(". ", text))
    for sentence in re.findall(r"[^.!?…]+[.!?…]*", text):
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

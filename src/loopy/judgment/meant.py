"""Whom a sentence is meant for: Loopy, somebody else, or somebody else although it is about Loopy.

The body and the voice must not come to two answers, so both ask here. Every sentence gets points for being meant for Loopy,
some from its words, in English, Hindi and both at once, and some from what goes on around it: who is there, who looks at whom,
who has spoken just before. A call by name outweighs all the rest. What does not come to enough either way is ``UNCLEAR``. Then
the body does as it always has, and the voice answers, unless people are talking with each other and nothing speaks for it.

    weigh("Loopy ने शहद गिरा दिया", Around(looks=.1)).kind      ABOUT
    listener = Listener()                                      keeps the talk, so that each line is judged by what came before it
    listener.hear(key, began, ended, words, voice=.., looks=..)     as often as there is more of a line. Returns what ``weigh`` does
    listener.says(began, ended, words)                         Loopy's own words

``watch.Watcher`` feeds it, and the voice asks it through ``StreamBody.meant``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache

LOOPY, ABOUT, OTHERS, UNCLEAR = "loopy", "about", "others", "unclear"
NOT_OURS = frozenset({ABOUT, OTHERS})
ENOUGH = 1.5  # points from which it is taken for settled, either way
NEARLY = -1.  # and so few are enough for what is said next, which is then said among others

# The words. They are matched between spaces, since Python takes the vowel signs of Devanagari for the end of a word.
_NAME = "(?:loopy|loopie|loopi|loopey|lupi|lopi|लूपी|लुपी|लूपि|लूप्पी|लोपी|लोपि)"
_ROBOT = "(?:robot|रोबोट|रोबॉट)"
_FIRST = ("(?:hey|hi|hello|ok|okay|oh|no|yes|yeah|now|and|so|but|please|well|wait|alright|all right|come on|good morning|good evening|good night|thanks|thank you|there"
          "|अरे|ओ|चलो|सुनो|हेलो|हैलो|हाय|अच्छा|ठीक है|और|तो|ज़रा|नमस्ते|शाबाश|ऐ|arre|chalo|suno|accha|namaste)")
# What follows a name that is told of and not called.
_TOLD_OF = ("(?:is|was|has|had|does|did|doesn't|didn't|isn't|wasn't|won't|can't|and i|and me|just|really|always|never|knocked|said|looked|looks|stopped|danced|likes|gets|got|"
            "ने|को|का|की|के|से|भी|है|था|थी|में|पर|वाला|वाली|के साथ|ne|ko|ka|ki|ke|se|hai|tha)")
_ASKED = "(?:can|could|will|would|do|did|are|were|is|was|have) (?:you|that|it|this)"
_CALLED = re.compile(f"^ (?:{_FIRST} )*{_NAME}(?! {_TOLD_OF} (?!you|that|it true))(?! (?:can|could|will|would) (?!you))|(?<=,) {_NAME} (?=[,.!?।…]|$)| {_NAME} [,.!?।…]* ?$| {_NAME} (?=(?:do|did|are|were|can|could|will|would|have) you )")
_CALLS_FIRST = re.compile(f"^ (?:{_FIRST} ,? ?)*{_NAME} ")
_NAMED = re.compile(f" {_NAME} ")
_CALLED_THEN = re.compile(f"(?<! at)(?<! to)(?<! of)(?<! for)(?<! the)(?<! with)(?<! ged)(?<!ed) {_NAME} , (?!and |but |so |then |और |तो )")  # "Bye. Loopy, sailors never spell anything", as a transcript may write it
_MENTION = re.compile(rf" (?:at|to|with|for|of|about|the|hurt|charged?|train(?:ing)?|making|make|show(?:ed)?|see|love|from|on|called|named|is|it's|this|that|meet|my|our|your|his|her|and|like|want|put|take|"
                      rf"मेरा|मेरी|हमारा|हमारी|अपना|अपनी|ये|वो|इस|उस) {_NAME} [,.!?।…]* ?$")

_CALLED_ROBOT = re.compile(f"(?:^|[,.!?]) (?:{_FIRST} ,? ?)*(?:little |dear |you )*{_ROBOT} (?=[,.!?…]|$)")  # nobody else is called that
_LITTLE_ONE = re.compile(f"(?:^|[,.!?]) (?:{_FIRST} )*(?:little|tiny) (?:one|guy|lady|friend|thing) (?=[,.!?…]|$)")  # and a child may be called this
_THAT_THEN_NAME = re.compile(rf" (?:you|your) .* (?:that|this|it) {_NAME} [,.!?।…]* ?$")  # A name at the end of a question can be a direct address.

_IT = ("(?:it|it's|its|this (?:thing|guy|little \\w+)|that thing|ये|यह|यही|इसका|इसकी|इसके|इसको|इसने|इससे|इसमें|इसे|इन्होंने|वो|उसने|उसका|उसकी|उसको|उसे|ye|yeh|iska|iski|iske|isko|isne|ise)")
_HE = re.compile(" (?:he|she|he's|she's|his|him|her) ")  # some call it that, but most who are called that are people
_ITS_WAYS = re.compile(
    f" (?:{_ROBOT}|danc(?:e|es|ing|ed)|talk(?:s|ing|ed)?|speaks?|listen(?:s|ing)?|hears?|sees?|understands?|mov(?:e|es|ing|ed)|movement|turn(?:s|ing|ed)?|nod(?:s|ding|ded)?|ears?|eyes?|antennas?|head|cute|adorable|"
    "alive|looks?|looked|looking|face|funny|clever|smart|sad|shy|creepy|stopped|stops|follow(?:s|ing)?|camera|cameras|charg(?:e|ed|ing)|train(?:ed|ing)?|battery|knocked|bobbing|voice|think|thinks|thinking|body|bug|forget|forgets|remembers?|learn|learns|learning|"
    "नाचता|नाचेगा|नाचा|नाच|नाचने|बोलता|बोलेगा|बोल|बोला|बोलने|सुनता|सुन|सुना|समझता|समझ|देखता|देख|देखने|देखो|घूमता|घूम|घुम|हिलता|हिला|हिल|कान|आँखें|आँख|आंखें|आँखों|सिर|प्यारा|बातें|बात|सीख|सिखा|गिरा|गिराया|रुक|कैमरा|चार्ज|शकल|शक्ल|"
    "करता|करेगा|naachta|bolta|sunta|samajhta) ")
_OF_IT = re.compile(f" {_IT} ")
_A_ROBOT = re.compile(f" (?:the|this|that|our|my|a|your new|new|ये|यह|हमारा|मेरा|नया|वो|एक)? ?(?:new |नया |little )?{_ROBOT} ")
# Whoever is told "you're just a robot" is the robot, if the one who says it looks at it, or while she is being shown to people.
_TELLS_IT = re.compile(rf" (?:you're|your'e|youre|you are|are you|aren't you|you were) (?:(?!(?:\S+ing|with|at|about|to|for|of|in|on|by|from|and|that|who|like|if|when|sure|[,.!?]) )\S+ ){{0,5}}{_ROBOT} ")
_LOOK_AT_IT = re.compile(r"^ (?:look|see|watch|देखो|dekho) , (?!at|there)| , (?:look|see|watch|देखो|dekho) [,.!]* ?$")

_YOU = re.compile(" (?:you|your|yours|you're|you've|you'd|you'll|तुम|तुम्हें|तुम्हे|तुम्हारा|तुम्हारी|तुम्हारे|तुमने|तुमको|तू|तुझे|तेरा|तेरी|tum|tumhe|tumhara|tumhari|tumne|tu) ")
_ASKS_YOU = re.compile("(?:^|[,.!?] )(?: ?(?:and|so|but|well|okay|wow|no|yes|now))* ?(?:are|do|did|don't|didn't|aren't|can|could|would|have|will|were|why|what|what's|how|how's|where|who|which) (?:\\S+ ){0,3}(?:you|your|you're) |"
                       "^ (?:(?:and|or|so|but|what about|how about) ,? ?)+you(?: ,? ?(?:then|though))? [,.!?]* ?$|^ (?:और|aur) (?:तुम|तू|tum|tu) [,.!?।]* ?$|"
                       " (?:तुम|तुम्हें|तुम्हे|तुमने|तुम्हारा|तुम्हारी|तू|तुझे) (?:\\S+ )*(?:क्या|कैसा|कैसी|कैसे|कौन|कब|कहाँ|क्यों|कितना|हो|है) [?।]?|(?:क्या|कैसे|क्यों|कहाँ|कब) (?:\\S+ ){0,2}(?:तुम|तुमने|तुम्हें) ")
_WONDERS = re.compile(f"^ (?:{_FIRST} ,? ?)*(?:how|what|what's|why|where|where's|who|who's|when|which|whose|is|are|do|does|did|can|could|should|shall|will|would|any|tell (?:me|us)) |[?]|"
                      " (?:क्या|कैसे|कैसा|कैसी|क्यों|कब|कहाँ|कहां|कौन|कितना|कितने|कितनी|सुनाओ|बताओ|kya|kaise|kyun|kab|kahan|kaun|kitna|kitne) ")  # the transcript seldom has the mark
_NAMES_SELF = re.compile(" (?:my name is|my name's|call me|मेरा नाम|mera naam) ")  # who live together do not tell each other
_ONLY_ITS = re.compile(" (?:आप|आपको|आपका|आपने) ")  # nobody is that polite to a toy
_MOVES_HOW = "(?:turn|look(?= (?:at|to|left|right|up|down|here|over|around|away|behind|back|there|closer|straight|out))|nod|shake|dance|wave|tilt|wiggle|spin|bow|blink|freeze|sing|giggle|sneeze|yawn|peek|lean|twist|bounce|bob)"
_DO = re.compile(
    f"(?:^|[,.!?]| then| and)(?: {_FIRST}| {_NAME}| ,| (?:can|could|would|will) you| you can| let's| try to| just| quickly| again| maybe| actually| instead| to)* "
    f"(?:{_MOVES_HOW}(?! , )(?! (?:who's|what|how|that|the (?:light|tv|lamp|volume|heater|music|fan|oven|page|key)|off|on|it|up the|down the|for|like|after|forward|out|into))"
    r"|(?:laugh|smile|sigh|follow|copy|face|watch) (?:me|us|again|a|for|like|now|along|please|\.|!)|do (?:a|your|that|the|some|another) (?:\w+ )?(?:danc\w+|trick|twist|wiggle|nod|bow|laugh|thing again|move|spin)|"
    r"(?:show|give) (?:me|us|him|her|them|everyone) (?:a|your|some|that|the) (?:\w+ ){0,2}(?:nod|wave|smile|dance|moves?|bow|laugh|sigh|look|wiggle|face|trick|ears?|spin)|hold still|stay still|keep (?:dancing|twisting|going)|go to sleep|wake up|pretend)"
    f"| (?:can|could|may) (?:i|we) see (?:the|your|that|another|a) (?:\\w+ )?(?:nod|dance|move|trick|bow|wave|twist|wiggle)")
_SEARCHES = re.compile(  # "look up when the museum opens", "look it up". That asks nobody to look anywhere, and people ask it of each other
    f" look (?:(?:it|that|this|them) up|up(?! (?:at|to|there|here|and|again|please|now|then|higher|a (?:bit|little)|for me|when i|{_NAME}|[,.!?…])| $)) ")
_RATHER = re.compile(" (?:i meant|not that one|i said|मेरा मतलब|मतलब था) ")  # somebody puts right what they have asked for
_ELSEWHERE = re.compile(" (?:(?:i'm|i am|we're|we are) (?:right |over |back )*(?:here|there|behind|back)|behind you|turn (?:right )?(?:around|round)|on your (?:left|right|other)|(?:मैं|हम) (?:\\S+ )?(?:पीछे|इधर|यहाँ|उधर)|"
                        "(?:तुम्हारे|आपके|लूपी के) पीछे|पीछे (?:देखो|मुड़ो|मुड़|घूमो|हूँ|हूं)|इधर (?:हूँ|हूं|देखो)|यहाँ (?:हूँ|हूं)) ")  # nobody says so whom it is looking at
_RESUMES = re.compile(" (?:where (?:were we|was i|did we stop)|(?:what )?(?:were you|you were) saying|as you were|carry on|go on then|फिर क्या हुआ|हम कहाँ थे|आगे (?:बताओ|क्या हुआ)) ")  # back to whoever they were talking with
_WISH = re.compile(f" (?:i|we) (?:want|need|would like|wanted|wish) (?:{_NAME}|it|him|her) to | (?:मैं|हम|मुझे) (?:\\S+ ){{0,2}}चाहत[ाेी] (?:\\S+ ){{0,2}}कि (?:{_NAME}|ये) ")
_DO_HINDI = re.compile(
    " (?:नाचो|नाचोगे|नाच के|नाचकर|घूमो|मुड़ो|मुड़|झूमो|हिलाओ|हिलो|मुस्कुराओ|हँसो|हंसो|गाओ|गाओगे|सुनाओ|सुनाओगे|(?:दाएँ|दायें|दाएं|बाएँ|बायें|बाएं|ऊपर|नीचे|तरफ़|तरफ|ओर|left|right|up|down|उधर|पीछे) (?:थोड़ा |ज़रा )?(?:देखो|देखना|देख|dekho|मुड़ो|घूमो)|"
    "(?:dance|nod|wave|डांस|डाँस) (?:करो|करके|कर|दिखाओ|करना)|(?:डांस|dance|डाँस) (?:\\w+ )?(?:करो|दिखाओ)|सिर (?:\\S+ )?हिलाओ|naacho|nacho|ghumo|mudo|hilao|gao|sunao) ")
_ITS_LIFE = re.compile(r" (?:do you (?:like|hear|see|feel|dream|sleep|remember|understand|know who|get|want)|are you (?:sad|happy|okay|ok|tired|sleepy|hungry too|a robot|alive|bored)|can you (?:hear|see|dance|understand|talk|feel)|"
                       r"(?:what's|what is|how's|tell me) (?:your|a (?:\w+ )?(?:joke|story|secret))|(?:pick|choose|guess|sing|name) (?:a|an|any|one|something|some)|(?:tell (?:me|us)|say) something|(?:समझते|सुनते|सुन|देख) (?:हो|सकते|पा|रहे)) ")
_WONDERS_WHY = re.compile(r" (?:(?:you're|are you|you are|you|you went|you've gone|you got) (?:\w+ )?(?:quiet|silent)|you(?:'re| are)? (?:not|didn't|never) (?:say|saying|answer|answering|talking)|did you hear me|why (?:didn't|don't|won't) you (?:say|answer)) ")  # that somebody says nothing

_PEOPLE_DO = re.compile(  # asked of somebody with hands and legs
    r"(?:^|[,.!?]| can you| could you| please| and| then| just| to| later| first| one second)(?: ,| please| go| just| also)* "
    r"(?:come (?:here|sit|in|over|on in|eat|with|help)|sit (?:down|here|there|with)|pass|bring|buy|cook|eat|feed|open|close|shut|lock|unlock|pause|unpause|mute|call|text|email|pick (?:up|it up|me up|him up|her up)|drop|hold (?:this|my|the)|carry|wash|wipe|clean|cut|pour|put|"
    r"take|grab|fetch|get (?:the|me|some|your|a)|send|sign|pay|drive|wear|hurry|check|write|charge|plug|"
    r"turn (?:(?:it|that|this|them|the \w+|\w+ \w+) (?:off|on|down|up)|on|off|up|down)|turning|say that again|move over|help me|give (?:me|him|her|it) (?:the|that|my|back|some)) "
    r"| (?:did|have|had|will) you (?:already )?(?:put|buy|bought|feed|fed|lock|locked|close|closed|call|called|pay|paid|send|sent|bring|brought|eat|eaten|cook|cooked|wash|washed|get|got|pick|book|booked|order|ordered|take|taken|finish|leave) ")
_PEOPLE_DO_HINDI = re.compile(
    " (?:बैठो|बैठ|बैठना|लाओ|लाना|ले (?:आओ|आना|लो|जाओ|जाना)|दे (?:दो|देना|दे)|दो ना|लगा (?:दो|देना|दूँ|दूं|दे)|रख (?:दो|देना|दे|दिया)|रखो|रखना|बंद (?:कर|करो|करना|कर दो)|खोल(?:ो)?|खोल (?:दो|देना)|pause (?:कर|करो|कर दो)|कम (?:कर|करो|करना|डालना)|"
    "डालना|डालो|डाल|डाली|खा (?:लो|लिया|ले)|पी लो|उठाओ|उठा|बुलाओ|बुला|भेजो|भेज|पकड़ो|साफ़|साफ|धो|काट|बनाओ|बना|(?:बंद|लॉक|on|off|charge) (?:कर )?(?:दिया|दी|लिया)|"
    "इधर (?:आओ|आके|आ|आना)|आ (?:जाओ|जा|रहा|रही)|आओ|जाओ|फ़ोन|फोन|जल्दी (?:करो|कर)|चाबी|"
    "baitho|lao|le aao|de do|laga do|rakh do|band karo|kholo|idhar aao|jaldi karo) ")
# Whom people call so is one of the family or a machine of another name. A "bro", "dude" or "yaar" may be anybody, her as well.
_KIN = ("(?:babe|baby|honey|mom|mum|mummy|mama|mumma|papa|dad|daddy|bhaiya|didi|beta|sir|madam|ma'am|guys|uncle|aunty|grandma|nani|dadi|claude|siri|alexa|google|"
        "मम्मी|मम्मा|माँ|मां|पापा|भैया|भइया|भैईया|दीदी|बेटा|यारों|अंकल|आंटी|नानी|दादी|नाना|दादा|चाचा|मासी|सर|जी)")
_NO_NAMES = re.compile(f"{_FIRST}|right|left|look|listen|fine|good|great|sorry|actually|really|wow|hmm|um|uh|maybe|first|then|also|today|tomorrow|yesterday|nice|sure|exactly|because|anyway|honestly|"
                       "monday|tuesday|wednesday|thursday|friday|saturday|sunday|tonight|usually|sometimes|once|besides|"
                       "cool|awesome|amazing|incredible|impressive|interesting|hilarious|funny|cute|aw+|omg|haha+|gosh|god|yep|yup|nope|nah|"
                       "stop|quick|ready|dance|nod|turn|again|freeze|later|finally|still|up|down|see|watch|phew|whew|ugh|oops|ouch|yikes|yay|huh|hey there|careful|perfect|brilliant|lovely|wonderful|seriously|obviously|luckily|sadly|whatever|true|same|everyone|everybody|folks|"
                       "हाँ|हां|नहीं|ना|बस|रुको|देखो|हम्म|यहाँ|वहाँ|अब|फिर|कल|आज|नाचो|बिल्कुल|सही|मतलब|वैसे|sach|haan|nahi|bas|ruko|dekho|"
                       "you|what|why|how|when|where|who|this|that|तुम|तू|आप|मैं|हम|ये|वो|क्या|कब|कहाँ|कौन|क्यों|कैसे|और")
_REPORTED = re.compile(" (?:(?:he|she|they|it|who|somebody|someone|i|we|and then \\w+) (?:said|says|told|yelled|shouted|asked|goes|was like)|(?:उसने|इसने|उन्होंने|किसने|मैंने|ने) (?:\\S+ ){0,3}(?:बोल|बोला|कहा|पूछा|बोल दिया)) ")
_REPLIES = re.compile("^ (?:no|yes|yeah|yep|nope|nah|हाँ|हां|नहीं|जी|haan|nahi) ")
_PHONE = re.compile("(?:^ (?:hi|hello|yes|yeah|हेलो|हैलो|हाँ|जी) [,.!]? ?(?:yes |yeah |हाँ |जी )?[,.]? ?(?:this is|speaking|who is this|who's this|मम्मी|पापा|बोलिए|बोलो|जी)|call you back|this is (?:\\S+ ){1,3}speaking|calling (?:about|from)|okay ,? ?thanks ,? bye|"
                    "फ़ोन कर(?:ता|ती|ूँगा|ूँगी)|फोन कर(?:ता|ती)| (?:bye|बाय) [,.!]* ?$)")
_BYE = re.compile(" (?:bye|goodbye|बाय|call you back) (?:now |then )?[,.!।]* ?$")  # and with that the call is over
_STOP = re.compile(f"^ (?:(?:{_FIRST}|{_NAME}|enough) ,? ?)*(?:stop|enough|रुको|बस|ruko|bas)(?: (?:stop|now|please|it|{_NAME}|enough|रुको|बस|ruko|bas|,))* [,.!?।…]* ?$")  # nothing but a stop
_QUIET = re.compile(" (?:be quiet|shut up|stop talking|hush|shush|shh+|चुप|chup) |(?<! was)(?<! is)(?<! it's)(?<! if)(?<! why) not (?:talking to |asking )?you(?= [,.!]|(?: loopy)? ?$)|^ (?:(?:okay|ok|please|now|loopy|just) ,? ?)*quiet(?: (?:now|please|loopy|,))* ?[,.!]* ?$")
_NO_WAY = re.compile(r"\bshut up[\s,.!…—–-]+(?=(?:no way|really|are you|(?:that|it|this|she|he)(?:['’]s| is| was| has| looks)? (?!enough|annoying))\b)", re.I)  # "Shut up, that is so shiny!" hushes nobody
_PASSES_ON = re.compile(  # what somebody has said about her or wants to know of her, told to her
    r"(?<! i)(?<! we)(?<! you)(?<! did) (?:said|says|say|thinks?|thought|asked|asks|(?:is|are|was) (?:asking|saying)|wants? to know|would like to know|wonders?|loves?|likes?) (?:\S+ ){0,9}?(?:you|your|you're|you've|you'll) ")
_PASSES_ON_HINDI = re.compile(
    " (?:कह|बोल|पूछ) (?:रहा|रही|रहे) (?:है|हैं) (?:\\S+ ){0,9}?(?:तुम|तुम्हारा|तुम्हारी|तुम्हारे|तुम्हें) | ने (?:कहा|बोला|पूछा) (?:\\S+ ){0,9}?(?:तुम|तुम्हारा|तुम्हारी|तुम्हारे|तुम्हें) ")
_THEM = "(?:them|him|her|everyone|everybody|these (?:guys|people)|(?:my|our) \\S+)"
_FRIENDS = "(?:friends?|mom|mum|mother|dad|father|parents|sister|brother|family|cousins?|colleagues?|wife|husband|boss|team|guests?|neighbou?rs?|roommates?|grand\\w+|aunt|uncle|kids?|son|daughter|folks|niece|nephew|girlfriend|boyfriend|partner|fiancée?|buddy|buddies|mates?|flatmates?|pals?|teacher|students?|co-founders?)"
_SHOW_OFF = re.compile(  # somebody wants her to meet people, or people to see what she can do
    f" say (?:hi|hello|hey|hiya|something|good \\w+)(?: {_NAME}| ,)*(?: [.!?]| ?$| to (?!your ).*(?<! for me)(?<! from me)(?: [.!?]| ?$))| introduce yourself | (?:show|tell) {_THEM} (?:what you|how you|who you|your |a |some)| (?:dance|sing|wave|do it|do something|nod) (?:for|to|at) {_THEM} |"
    f" (?:this is|these are|meet|here (?:is|are)|here's) (?:my|our) (?:\\S+ ){{0,2}}{_FRIENDS} | look who's here |"
    " (?:इन्हें|इनको|सबको|इनसे|उन्हें) (?:\\S+ ){0,4}(?:बोलो|कहो|दिखाओ|मिलो|बताओ) | (?:ये|यह) (?:है|हैं|मेरा|मेरी|मेरे|हमारे) (?:\\S+ ){0,2}(?:दोस्त|भाई|बहन|मम्मी|पापा) ")
_THIS_IS = re.compile(rf"\b(?:[Tt]his is|[Tt]hese are|[Mm]eet|[Hh]ere(?:'s| is| are)) (?!(?i:{_NAME}|the|my|our)\b)[A-Z][a-z]+\b")  # and a name
_PRESENTS = re.compile(f" (?:this is|meet|here is|here's|(?:ये|यह) (?:है|रही)?) (?:our |my |हमारी |मेरी )?{_NAME} ")  # her, to others
_GREETS = re.compile("^ (?:(?:u+m+|oh my \\w+|oh|wow|aw+|well) ,? ?)*(?:hi|hello|hey|hiya|howdy|good (?:morning|afternoon|evening)|nice to meet you|namaste|हाय|हेलो|हैलो|नमस्ते)(?: there| everyone| again)? [,.!?]")
_GREETS_HER = re.compile(f"(?:^|[,.!?]) (?:oh |and )?(?:hi|hello|hiya|howdy|good (?:morning|afternoon|evening)|namaste|हाय|हेलो|हैलो|नमस्ते) (?:there |, )?{_NAME} ")
_IM = re.compile("^ (?:hi|hello|hey|hiya|namaste|हाय|हेलो|हैलो|नमस्ते) (?:\\S+ ){0,3}?(?:this is|i'm|i am|it's me|मैं) ")
_BIDS = re.compile(f"(?:^|[,.!?]| can you| could you| and)(?: {_FIRST}| go on| just| ,)* (?:say (?:bye|goodbye|it|that)|tell (?:them|him|her|everyone|everybody|us) (?:about you|about yourself|a|some|something|your|what you|how you|who you|where you)|don't be shy) ")  # said to her with the eyes on a screen
_BYE_BYE = re.compile("(?:^|[,.!?] )(?: ?(?:okay|ok|and|well|so|alright|all right) ,?)* ?(?:bye|goodbye|good night|बाय)(?: bye| everyone| guys| now| little \\w+)* [,.!?]")
_ENDS = re.compile(r"[.!?।…]")

POINTS = dict(called=5., quiet=2.5, named=-1.5, about=-2., told=0., he=-.6, do=2.6, life=1., you=.2, asks=.6, introduces=3., polite=-.7, people=-2., kin=-2.5, name=-3., reported=-1.3, phone=-6., on_phone=-4.5,
              wish=4., rather=1.5, person=-.8, tongue=-1.2,
              alone=3., lone=.5, wonders=1.2, looks=1.2, away=-1.4, nobody=-2., answered=1.7, questioned=2.5, goes_on=1.7, reply=1., taken_up=3., among=-2., still_among=-1.2, turns=-1.4, whom=.3, turned=.8, resumes=1.,
              little=2., passes=1., presents=2.3, greets=1.5, lately=.5, tells=-1., screen=-.9, hushes=-4.)
ACTS = dict(call=1.5, command=.7, hello=.7)  # what the line reader makes of it. That somebody argues, quotes or counts it finds in lines for her as often as in others
LOOKS, AWAY = .6, .35  # how much of the time they had their face toward Loopy, to have spoken to it or to somebody else
SOON_S, NEXT_S, GOES_ON_S = 8., 5., 4.  # an answer to Loopy, an answer to somebody else, and more by the same voice come within so long


_PIECES = re.compile(r"[,.!?;:।…—–]+|[^\s,.!?;:।…—–“”\"()\[\]]+")


def _spaced(text):
    """Words and marks between single spaces, so that both scripts can be looked through in one way."""
    marks = str.maketrans({"’": "'", "‘": "'", ";": ",", "—": ",", "–": ","})
    return f" {' '.join(_PIECES.findall(text.lower().translate(marks)))} "


_ONLY_CALLED = re.compile(f"^ (?:{_FIRST} ,? ?)*(?:{_NAME} [,.!?।…]* ?)+(?:over here [,.!?।…]* ?)?$")


def only_calls(words):
    """Whether these are her name and nothing else, such as "Hey Loopy?"."""
    return _ONLY_CALLED.search(_spaced(words)) is not None


def by_name(words):
    """What somebody says to her by name, or None without it. That is what follows the last "Loopy", or the clause before it when nothing does, as in "What do you think,
    Loopy?". It is "" for no more than a call, whatever they had said before in the same line: "That oar is mine. Hey Loopy"."""
    x = _spaced(words)
    if (last := next(reversed([*re.finditer(f" {_NAME}(?= )", x)]), None)) is None:
        return None
    if after := x[last.end():].strip(" ,.!?।…"):
        return after
    before = re.split(r"[.!?।…]", x[:last.start()].rstrip(" ,"))[-1].strip(" ,")
    return "" if re.search(f"(?:^| )(?:hey|hi|hello|अरे|ओ|हेलो|हैलो|हाय)$|^(?:{_FIRST}[ ,]*)*$", before) else before


@lru_cache(512)
def signs(sentence, names=()):
    """What the words of one sentence say about whom it is for, as names of ``POINTS``. ``names`` are what people here are called."""
    x, out = _SEARCHES.sub(" find ", _spaced(sentence)), set()
    call, named = _CALLED.search(x) or _CALLED_THEN.search(x), _NAMED.search(x)
    if call and not (call.end() >= len(x) - 4 and call.start() > 0 and _MENTION.search(x) and not _THAT_THEN_NAME.search(x)):
        out.add("called")
    elif named:
        out.add("named")
    elif _CALLED_ROBOT.search(x):
        out.add("called")
    elif _LITTLE_ONE.search(x):
        out.add("little")
    if "called" not in out and ((_OF_IT.search(x) or _A_ROBOT.search(x)) and _ITS_WAYS.search(x) or _LOOK_AT_IT.search(x) and _OF_IT.search(x)):
        out.add("about")
    elif "called" not in out and _HE.search(x) and _ITS_WAYS.search(x):
        out.add("he")
    if "about" in out and _TELLS_IT.search(x):
        out.add("told")
    people = bool(_PEOPLE_DO.search(x) or _PEOPLE_DO_HINDI.search(x))
    if (_DO.search(x) or _DO_HINDI.search(x)) and not people:
        out.add("do")
    if people:
        out.add("people")
    if _ITS_LIFE.search(x):
        out.add("life")
    if _WONDERS_WHY.search(x):
        out.add("quiet")
    if _WISH.search(x):  # whoever it is said to, it is for Loopy to hear
        out = out - {"named", "about"} | {"wish"}
    if _YOU.search(x):
        out.add("you")
    if _ASKS_YOU.search(x) and not people:
        out.add("asks")
    if _NAMES_SELF.search(x):
        out.add("introduces")
    if _RATHER.search(x):
        out.add("rather")
    if _RESUMES.search(x):
        out.add("resumes")
    if _ONLY_ITS.search(x):
        out.add("polite")
    if "called" not in out:
        first = re.match(r"^ (?:(?:hey|ok|okay|oh|arre|अरे|सुनो|no|and|so) ,? ?)*(\S+) ,", x)
        last = re.search(r", (\S+) [.!?।]* ?$", x)
        known = {n.lower() for n in names}
        if re.search(rf"^ (?:\S+ ){{0,2}}{_KIN} (?!(?:को|ने|से|का|की|के|ko|ne|se|ka|ki|ke) )|[ ,]{_KIN} [,.!?।]* ?$", x):
            out.add("kin")
        elif any(w and w[1] in known for w in (first, last)):
            out.add("name")
        elif first and not _NO_NAMES.fullmatch(first[1]) and (sentence.strip()[:1].isupper() or not first[1].isascii()) and len(first[1]) > 2 and "'" not in first[1]:  # "So you're, you're .." calls nobody
            out.add("name")  # nobody is known by it, but who else is it that they call
    if "you" in out and not people and (_PASSES_ON_HINDI.search(x) or "asks" not in out and not _WONDERS.search(x) and _PASSES_ON.search(x)):
        out = out - {"about", "he", "kin"} | {"passes"}  # "Mom says it's odd that you have no shoes" is said to her
    if _PRESENTS.search(x):
        out = out - {"about"} | {"presents"}
    if _REPORTED.search(x):
        out = out - {"people", "do"} | {"reported"}  # whatever was asked for then was not asked for now
    if _REPLIES.search(x):
        out.add("reply")
    if not {"called", "name", "introduces"} & out and any(f" {n.lower()} " in x for n in names):
        out.add("person")  # it is about somebody here
    if _PHONE.search(x):
        out.add("phone")
    if _QUIET.search(x) and "called" not in out:
        out = {"hushes"}  # it is not for her to answer, whoever is meant
    return frozenset(out)


@dataclass(frozen=True)
class Around:
    """What went on as something was said. What nobody could tell is None."""

    alone: bool = False  # nobody else has been seen or heard for a while
    lone: bool = False  # nobody at all has been seen, and only this voice has been heard
    looks: float | None = None  # how much of the time whoever says it had their face toward Loopy
    nobody: bool = False  # it comes from a place in full view where nobody is, as from a television, although somebody is in view. If nobody is, it is the face that is missing
    own: float = math.inf  # seconds from Loopy's last words until this began
    own_to: bool | None = None  # whether those were for whoever speaks now
    asked: bool = False  # and whether they were a question
    before: str = ""  # whom the line before was meant for
    gap: float = math.inf  # seconds from its end until this began
    same: bool | None = None  # whether the same voice said it, or has gone on after it
    turned: bool = False  # whoever says it looked elsewhere with what they said just before, and looks at Loopy with this
    left_open: bool = False  # and whether it broke off
    phone: bool = False  # they are on the telephone
    talked: bool = False  # Loopy has had something to say within the last minute, and may be who they were talking with
    tongue: bool = False  # it is in another language than the one in which people here have been speaking to Loopy
    whom: bool = False  # Loopy is with whoever says it
    act: str = ""  # what the line reader takes it for
    lately: bool = False  # she has spoken just before, and nobody has said anything to somebody else since
    shown: bool = False  # she is being shown to people, by ``Listener.shown``, who may be on a screen
    with_her: bool = False  # they have just been talking with her, and have turned to nobody else since
    turns: bool = False  # somebody else has said something just before, and it was not plainly for her: then they take turns with each other
    blind: bool = False  # said over Loopy's own voice, with several people there. Then nobody can tell whose voice it is, and the talk before says nothing


NOTHING = Around()  # nobody could tell anything


def signs_around(a: Around):
    """What the moment says about whom a line is for, whatever its words."""
    out = {"alone"} if a.alone else {"lone"} if a.lone else set()
    if a.looks is not None and not a.alone:
        out |= {"looks"} if a.looks > LOOKS else {"away"} if a.looks < AWAY else set()
    if a.nobody:
        out.add("nobody")
    if a.phone:
        out.add("on_phone")
    if a.tongue:
        out.add("tongue")
    if a.turns:
        out.add("turns")
    if a.blind:
        return out - {"looks", "away", "nobody"}
    if a.turned:
        out.add("turned")
    talked = a.gap < a.own  # somebody else has spoken since Loopy did
    if a.own < SOON_S and not talked and a.own_to is not False:
        out.add("questioned" if a.asked else "answered")
    if a.before == LOOPY and a.gap < GOES_ON_S:
        if a.same is not False:
            out.add("goes_on")
        elif a.left_open:
            out.add("taken_up")  # somebody else finishes what one has begun to ask
    elif a.before in NOT_OURS and a.gap < NEXT_S and talked:
        out.add("still_among" if a.same else "among")
    if a.whom and not a.alone:
        out.add("whom")
    if a.lately and not a.alone:
        out.add("lately")
    if a.with_her:  # and what others say in between does not make it theirs
        return out - {"among", "still_among", "turns"}
    return out - {"turns"} if {"among", "still_among", "taken_up", "goes_on"} & out else out


@dataclass(frozen=True)
class Meant:
    kind: str = UNCLEAR
    points: float = 0.
    why: tuple = ()
    parts: tuple = field(default=(), repr=False)  # (sentence, kind) of each

    @property
    def sure(self):
        return 1 / (1 + math.exp(-abs(self.points)))


def _settle(points, why):
    if points >= ENOUGH:
        return LOOPY
    if points <= -ENOUGH:
        return ABOUT if {"about", "named"} & set(why) else OTHERS
    return UNCLEAR


def sentences(words):
    return [s for s in re.split(r"(?<=[.!?।…])\s+", words.strip().lstrip(" .,!?।…—-")) if re.search(r"[^\s.!?।…,]", s)]


TO_HER = frozenset({"quiet", "little", "you", "asks", "life", "do", "passes", "introduces", "greets"})


def _on_show(sentence, why):
    """While she is shown to people, whoever shows her looks at a screen, and what comes out of a loudspeaker is company if it speaks to her or answers her."""
    x, why = _spaced(sentence), why - {"on_phone"}
    if _IM.search(x):
        why = why - {"phone"} | {"introduces"}
    elif _BIDS.search(x):
        why = why - {"phone", "about", "he"} | {"do"}
    elif _GREETS.search(x) or _BYE_BYE.search(x):
        why = why - {"phone"} | {"greets"}  # and who leaves is told goodbye
    if TO_HER & why:
        return why - {"nobody", "away"}
    if {"goes_on", "answered", "questioned"} & why:
        why = why - {"nobody"}
    elif "nobody" in why:
        why = why - {"nobody"} | {"screen"}  # "Oh wow" is no sign that they have gone back to talking with each other
    if len(sentence.split()) <= MARVELS:
        why = why - {"turns"}
    if len(x.split()) > TELLS and "called" not in why:
        why = why - {"goes_on", "answered"} | {"tells"}  # they explain something to each other
    return why


def weigh(words, around: Around = NOTHING, names=()) -> Meant:
    """For whom a line is, sentence by sentence. One sentence for Loopy is enough to make the line Loopy's, and once it is spoken to,
    what the same voice goes on to say is for it, until that calls somebody else."""
    moment, rows, ours = signs_around(around), [], None
    for sentence in sentences(_NO_WAY.sub("", words)) or [""]:
        why = signs(sentence, tuple(names)) | moment
        if rows:  # it goes on for whoever it began with
            why = why - {"goes_on", "still_among", "among"} | ({"goes_on"} if ours == LOOPY else {"still_among"} if ours in NOT_OURS else set())
            why |= {"on_phone"} if "phone" in rows[-1][3] else set()
        if "called" in why:  # by name it is called in the middle of any talk
            why = why - {"among", "still_among", "nobody", "away", "reported", "on_phone"}
        elif {"name", "kin", "phone"} & why:  # and so is anybody else, whomever they have been talking to
            why = why - {"goes_on", "answered", "questioned", "whom"}
        if not {"answered", "questioned"} & why:
            why = why - {"reply"}  # to somebody else
        if not around.talked:
            why = why - {"resumes"}
        why = why - ({"about"} if "told" in why and ({"alone", "looks"} & why or around.shown) else {"told"})  # to somebody else it may be a joke about them
        if "hushes" in why:
            why = frozenset({"hushes"})
        elif around.shown:
            why = _on_show(sentence, why)
        if "away" in why:
            why = why - {"lately"}
        if "lone" in why and _WONDERS.search(_spaced(sentence)):
            why = why | {"wonders"}  # and there is nobody else to be asked
        points = sum(POINTS[w] for w in why) + ACTS.get(around.act, 0.) * ("called" not in why)
        kind = _settle(points, why)
        ours = kind
        rows.append((sentence, kind, points, why))
    spoke = next((i for i, r in enumerate(rows) if "phone" in r[3]), 0)
    if not any("called" in r[3] for r in rows[:spoke]):
        rows = rows[spoke:]  # and whoever says "Hi." and then their own name has said that into a telephone, too
    parts = tuple((s, k) for s, k, *_ in rows)
    if all(r[1] == UNCLEAR for r in rows):  # a long sentence says more than an "oh" before it
        long = [len(s.split()) or 1 for s, *_ in rows]
        points = min([r[2] for r in rows if {"about", "named"} & r[3]], default=sum(n * r[2] for n, r in zip(long, rows, strict=True)) / sum(long))
        return Meant(_settle(points, why := set().union(*(r[3] for r in rows))), round(points, 2), tuple(sorted(why)), parts)
    best = max(rows, key=lambda r: r[2]) if any(r[1] == LOOPY for r in rows) else min(rows, key=lambda r: r[2])
    return Meant(best[1], round(best[2], 2), tuple(sorted(best[3])), parts)


_PRAISE = re.compile(" (?:cute|adorable|sweet|lovely|clever|smart|amazing|great|awesome|brilliant|good|funny|beautiful|so well|best|love|प्यारा|प्यारी|क्यूट|मस्त|बढ़िया|कमाल|शानदार|अच्छा|होशियार|pyaara|mast|kamaal|badhiya) ")
_BLAME = re.compile(" (?:knocked|broke|dropped|fell|spilled|spilt|guilty|fault|mess|stupid|dumb|annoying|weird|creepy|wrong|bug|failed|stuck|गिरा|गिराया|गिर|तोड़|तोड़ा|टूट|बिगाड़|गड़बड़|गलती|बेवकूफ|पागल|gira|toda|galti|bewakoof) ")


_MARKS = frozenset(",.!?:।…") | {"...", ".."}
_AHA = frozenset("yeah yes ok okay right aha uh huh mm mhm hmm wow haha really nice cool oh हाँ हां अच्छा हम्म ठीक है सही वाह loopy लूपी".split())  # said while listening


_SHOWS = re.compile(" (?:this is (?:it|him|her|loopy|the robot|(?:our|my) (?:\\S+ )?(?:robot|loopy))|meet (?:loopy|(?:our|my) robot)|(?:look|watch) what (?:it|he|she|loopy)|(?:it|he|she|loopy) can (?:\\S+ ){0,3}(?:dance|nod|move|talk|listen)|"
                    "(?:ये|यह|yeh|ye) (?:है|रहा|hai|raha) (?:हमारा|मेरा|hamara|mera|लूपी|loopy)|(?:ये|यह) (?:हमारा|मेरा) (?:\\S+ )?(?:robot|रोबोट)) ")


def praised(words):
    """"praise" or "blame" if somebody speaks well or ill of it, "shown" if they show it to others, or ""."""
    x = _spaced(words)
    return "blame" if _BLAME.search(x) else "praise" if _PRAISE.search(x) else "shown" if _SHOWS.search(x) else ""


ALONE_S, FORGET_S, INVITED_S, PHONE_S = 45., 60., 15., 15.
LATELY_S, OWED_S, WORDS_S = 12., 9., 1.7  # what Loopy may be answering, how long a request waits for its answer, and how long words take to be known
MAYBE, PLAINLY = .2, 4.  # points above which it answers in company although that is not certain, and from which nobody doubts it
SHOWN_S, GOES_ON_SHOWN_S = 180., 60.  # she takes part more freely for so long after she has been shown to somebody, and after a line for her in that time
WITH_ONE_S = 60.  # but not once nobody else has been seen or heard for so long. Otherwise one person alone with her prolongs it line by line
TELLS, MARVELS = 18, 4  # but rather not to a sentence of more words than this without a "you", and in so few people only marvel at her, one after the other
LATELY_OURS_S = 15.  # a talk is still with her for so long after her last word
SILENT_S = 45.  # whoever has said nothing for so long has waited for long enough
BREATH_S = 1.5  # whoever goes on after no longer a pause is still in the same sentence, perhaps
HIDDEN_S = 20.  # whoever has said that they are elsewhere is still there for so long
LOOKED_S = 1.  # whoever has turned to Loopy has to speak for so long, for that alone to settle it
WITH_HER_S = 30.  # and whoever has said something to her is still talking with her for so long, unless they turn to somebody else
TURNS_S = 2.5  # who answers somebody does so within so long
THREAD_S = 12.  # a talk among others is still going on for so long after its last line, whatever was unclear since


def tongue(words):
    """"hindi", "english" or "" for a mixture, a name or nothing."""
    letters = [c for c in words if c.isalpha()]
    share = sum("\u0900" <= c <= "\u097f" for c in letters) / max(1, len(letters))
    return "" if len(words.split()) < 2 else "hindi" if share > .6 else "english" if share < .1 else ""


@dataclass
class Line:
    began: float
    ended: float
    words: str = ""
    who: str = ""  # which person in view, by ``with_whom.Names``
    voice: str = ""  # whose it is by its sound
    act: str = ""
    bearing: float | None = None  # where the array says it comes from
    hidden: bool = False  # nobody is to be seen who may have said it
    looks: float | None = None  # as in ``Around``
    nobody: bool = False  # as there
    loud: bool = False  # it comes out of a loudspeaker, it seems: from where nobody is, or from somebody who had another voice before
    beside: bool = False  # and whether anybody else was about, in the room or on a call, as far as eyes and ears could tell
    meant: Meant = Meant()

    def by(self, other):
        """Whether one and the same said both, or None when nobody can tell. The diarizer counts anew after every gap in the sound."""
        if self.voice and other.voice and self.voice.rpartition("-")[0] == other.voice.rpartition("-")[0]:
            return self.voice == other.voice
        return self.who == other.who if self.who and other.who else None


def company(line):
    """Whether somebody else may have been spoken to, for all that is known. If not, nobody has to wait for the words."""
    return "alone" not in line.meant.why or bool({"on_phone", "phone"} & set(line.meant.why))


def answered(line, bar=MAYBE):
    """Whether this gets an answer in words, if nothing else is said."""
    return line.meant.kind == LOOPY or line.meant.kind == UNCLEAR and (line.meant.points > bar or not company(line))


@lru_cache(512)
def _on_words(words):
    """Whether they present her to others, whether they show her to people if they are for her, whether they say hello to her, and whether they hush."""
    x = _spaced(_NO_WAY.sub("", words))
    return tuple(found is not None for found in (_PRESENTS.search(x), _SHOW_OFF.search(x) or _THIS_IS.search(words), _GREETS_HER.search(x), _QUIET.search(x)))


def shows_her_off(line, before=""):
    """For how many seconds she is being shown to people by this: if somebody does so, or for a while if somebody on a call says hello to her.
    ``before`` is what they said just before it: "Loopy, this", and after a breath, "is my friend Ida"."""
    presents, shows, greets, _ = (now and not then for now, then in zip(_on_words(f"{before} {line.words}"), _on_words(before), strict=True))
    if presents or shows and line.meant.kind == LOOPY:
        return SHOWN_S
    return GOES_ON_SHOWN_S if greets and line.loud and line.meant.kind == LOOPY else 0.


def hushes(line):
    return _on_words(line.words)[3]


def _go_on_showing(show, lines):
    """What ``Listener.show`` is after these lines. Two in a row that are plainly for others end it, until
    somebody speaks to her again, and "shh" or "not you" ends it for good. A line for her prolongs it while anybody else is about."""
    until, others, last, said, unhushed, beside = show
    for x in lines:
        if x.beside or last and last.by(x) is False:
            beside = x.ended
        before = said if last and x.began - last.ended < BREATH_S and last.by(x) is not False else ""
        last, said = x, f"{before} {x.words}"
        if unhushed and before and not _on_words(said)[3]:
            until, others = unhushed  # "Shut up!" and, after a breath, "That is so shiny!"
        unhushed = None
        if hushes(x):
            until, others, unhushed = -math.inf, 0, (until, others)
        elif seconds := shows_her_off(x, before):
            until, others, beside = max(until, x.ended + seconds), 0, x.ended
        elif x.meant.kind == LOOPY:
            until, others = max(until, x.ended + GOES_ON_SHOWN_S) if x.began < until and x.began - beside < WITH_ONE_S else until, 0
        elif x.meant.kind in NOT_OURS:
            others, beside = others + 1, x.ended  # and whoever that was for
    return until, others, last, said, unhushed, beside


class Listener:
    """Remembers a minute of talk, and for whom each line of it was."""

    def __init__(self):
        # Until when she is shown to people, how many lines in a row were plainly for others, the last line, what its voice said in one go, and
        # what the first two were before a hush, and when anybody else was last about. All of it up to the first line that is remembered.
        self.show = -math.inf, 0, None, "", None, -math.inf
        self.screen_at = -math.inf  # when the eyes last saw people on a screen while she was shown to them
        self.lines: dict = {}
        self.own = []  # [began, ended, words] of what Loopy has said, one entry for all that it said in one go
        self.names = ()  # what the people here are called
        # What else has a word in this, as ``decide.Quick.meant``: from a line and what was made of it to what counts. And whether its word may still come
        self.second, self.pending = None, lambda line: False

    def says(self, began, ended, words):
        """Loopy's own words, again as it goes on."""
        if self.own and began < self.own[-1][1] + 1.5:
            self.own[-1][1:] = max(ended, self.own[-1][1]), words
        else:
            self.own = [*self.own[-7:], [began, ended, words]]

    def hear(self, key, began, ended, words, *, who="", voice="", looks=None, others=False, seen=False, nobody=False, whom=False, act="", bearing=None, hidden=False, beside=None):
        """``others`` is whether more than one person has been seen lately, ``seen`` whether there is anybody who may be saying this, ``looks`` as in ``Around``, ``bearing`` where the voice comes from, ``hidden`` whether nobody is to be seen there,
        and ``beside`` whether there certainly is somebody else now. ``others`` is also true for a while after the eyes have seen one person twice."""
        before = self.lines.get(key)
        if before and "called" in before.meant.why and _CALLS_FIRST.match(_spaced(before.words)) and not _NAMED.search(_spaced(words)):
            words = "Loopy, " + words.lstrip(" ,")  # when that word was said is known only roughly, and now it counts for the line before
        old = {k for k, x in self.lines.items() if ended - x.ended >= FORGET_S and k != key}
        self.show = _go_on_showing(self.show, sorted((self.lines[k] for k in old), key=lambda x: x.began))
        self.lines = {k: x for k, x in self.lines.items() if k not in old}
        line = self.lines[key] = Line(began, ended, words, who, voice, act, bearing)
        line.nobody = nobody = nobody and seen or not who and any(x.nobody and line.by(x) for x in self.lines.values() if x.began < began)  # a television stays one
        # The eyes take whoever is in view for whoever speaks, until somebody says that they are elsewhere.
        line.hidden = hidden or bool(_ELSEWHERE.search(_spaced(words))) or any(x.hidden and x.voice == voice != "" and began - x.ended < HIDDEN_S for x in self.lines.values() if x.began < began)
        line.who = "" if line.hidden else who
        line.looks = looks = None if line.hidden else looks
        line.loud = nobody or line.who != "" and any(x.who == line.who and line.by(x) is False for x in self.lines.values() if x.began < began)
        line.beside = (others or line.hidden if beside is None else beside) or line.loud or began - self.screen_at < WITH_ONE_S
        line.meant = weigh(words, self._around(key, line, looks, others, seen, nobody, whom), self.names)
        if self.second is not None:
            line.meant = self.second(line, line.meant)
        return line.meant

    def lately(self, t, back=LATELY_S):
        """The lines of the last seconds that anybody could understand, the newest last."""
        return sorted((x for x in self.lines.values() if t - x.ended < back and x.words), key=lambda x: x.ended)

    def bar(self, line, t, kept=0):
        """The points above which Loopy answers what may be for her or not. When nobody can tell she speaks, since a shy Loopy is worse than one who
        butts in. Only while people talk with each other does a line need something in its favour, and less of it if they look at her, if she had a part
        in that until just now, if she is being shown to them, or if nobody has heard her last reply. After two of those only what is plainly for others
        keeps her quiet."""
        why, last = set(line.meant.why), next((x for x in reversed(self.lately(t, FORGET_S)) if x.meant.kind == LOOPY or hushes(x)), None)
        if last is not None and hushes(last) and t - last.ended < SILENT_S:
            return ENOUGH if "decided" in why else MAYBE  # she was told to be quiet, and nobody has spoken to her since. But not for good
        if kept > 1 or not {"among", "still_among", "turns", "away", "people"} & why:
            return -ENOUGH
        return NEARLY if kept or {"lately", "looks"} & why or self.shown(line.began) else MAYBE

    def _silent(self, t):
        return t - max((ended for _, ended, _ in self.own), default=-math.inf) > SILENT_S

    def shown(self, t, faces=False):
        """Whether she is being shown to people, in the room or on a screen, and they have neither gone back to talking with each other nor left her
        with one of them. ``faces`` is whether the eyes see people on a screen now."""
        self.screen_at = t if faces else self.screen_at
        until, others, *_, beside = _go_on_showing(self.show, sorted((x for x in self.lines.values() if x.began < t), key=lambda x: x.began))
        return t < until and others < 2 and t - max(beside, self.screen_at) < WITH_ONE_S

    def floor(self, t, done=-math.inf, waited=False, kept=0):
        """Whether Loopy may speak now: True, or False when people are talking among themselves, or None while the words of whoever has just
        spoken are still on their way. ``waited`` is for whoever will not wait for them any longer: somebody may talk on and on.
        ``done`` is when a movement was last begun for somebody, which was their answer, and ``kept`` how many replies in a row were not heard."""
        lines = self.lately(t)
        newest = max(self.lines.values(), key=lambda x: x.ended, default=None)
        if lines and lines[-1] is newest and newest.meant.kind == LOOPY or not lines and (newest is None or newest.ended < t - WORDS_S):
            return True  # or nobody has said anything, and it speaks of its own accord or because the app asked it to
        spoke = max((ended for _, ended, _ in self.own), default=-math.inf)
        if any(x.meant.kind == LOOPY and not hushes(x) and x.ended > max(spoke, done, t - OWED_S) for x in lines):
            return True  # somebody waits for an answer, whoever has talked since
        if newest.ended > t - WORDS_S and not waited:  # its last words may still say so
            return None if company(newest) else True
        if not lines:
            return True
        if not waited and lines[-1] is newest and company(newest) and self.pending(newest):
            return None
        return answered(lines[-1], self.bar(lines[-1], t, kept))

    def breaks_in(self, t):
        """When the newest line began, if somebody says it to Loopy over Loopy's own words, or None. An "aha" is no interruption, and
        nor is its own voice that comes back to it. "Be quiet" is one, whoever it was for."""
        line = next(iter(reversed(self.lately(t, 3.))), None)
        own = next((o for o in reversed(self.own) if o[1] > t - 1.), None)
        stop = line and _STOP.search(_spaced(line.words))
        quiet = stop or line and _QUIET.search(_spaced(line.words))  # whoever says that means whoever is talking
        if not line or not own or line.meant.kind != LOOPY and not quiet or line.began < own[0] + .3:
            return None
        words, mine = set(_spaced(line.words).split()) - _MARKS, set(_spaced(own[2]).split())
        return line.began if (stop or len(words - _AHA) > 1) and len(words & mine) < .6 * len(words) else None

    def question(self, t):
        """When the newest line ended, if it is a question and plainly for Loopy, or by somebody who has just turned to her, or None.
        Where they looked during half a second of "Don't you?" is not known well enough for that. With one person there the voice need not be
        told whom they mean, and what it says nothing to is mostly a television or a telephone. While she is shown to people, or has said nothing
        for long, a "you" that may be for her is enough, from somebody in view or a voice that has spoken to her before: she may have come to think
        that nobody means her. Then it may also be something that somebody passes on to her."""
        line = next(iter(reversed(self.lately(t))), None)
        if line is None or "alone" in line.meant.why or max(self.lines.values(), key=lambda x: x.ended) is not line:
            return None
        why = set(line.meant.why)
        known = line.who or any(x.meant.kind == LOOPY and line.by(x) for x in self.lines.values() if x.began < line.began)
        maybe = known and "you" in why and not {"among", "still_among"} & why and answered(line, self.bar(line, t)) and (self.shown(line.began) or self._silent(t))
        if line.meant.kind != LOOPY and not maybe:
            return None
        if not maybe and line.meant.points < PLAINLY and ("turned" not in line.meant.why or line.ended - line.began < LOOKED_S):
            return None
        return line.ended if maybe and "passes" in why or any(_ASKS_YOU.search(x) or _WONDERS.search(x) for x in map(_spaced, sentences(line.words))) else None

    def found(self):
        """Whoever was out of sight has come into view."""
        for line in self.lines.values():
            line.hidden = False

    def ours(self, begin, end):
        """Whether any of what was said between two moments may have been meant for Loopy. Of what nobody has heard anything may be true."""
        lines = [x for x in self.lines.values() if x.words and x.ended > begin and x.began < end]
        return not lines or any(x.meant.kind not in NOT_OURS for x in lines)

    def alone(self, begin, end):
        """Whether all that was said between two moments was for Loopy, with nobody else there whom it could have been said to."""
        lines = [x for x in self.lines.values() if x.words and x.ended > begin and x.began < end]
        return bool(lines) and all("alone" in x.meant.why and x.meant.kind == LOOPY for x in lines)

    def most(self, begin, end):
        """The most points that any of it has, or None if nothing was said."""
        return max((x.meant.points for x in self.lines.values() if x.words and x.ended > begin and x.began < end), default=None)

    def _around(self, key, line, looks, others, seen, nobody, whom):
        before = sorted((x for k, x in self.lines.items() if k != key and x.began < line.began), key=lambda x: x.ended)
        last = before[-1] if before else None
        settled = next((x for x in reversed(before) if x.meant.kind != UNCLEAR or x.meant.points <= NEARLY), None)
        company = others or any(line.began - x.ended < ALONE_S and line.by(x) is False for x in before)
        known = bool(line.who) or seen and not line.hidden or any(x.meant.kind == LOOPY and line.by(x) is not False for x in before)
        own = next((o for o in reversed(self.own) if o[0] < line.began), None)
        mine = next((x for x in reversed(before) if line.by(x) is not False), None)  # what they said last
        invited = own and next((x for x in reversed(before) if x.began < own[0] and own[0] - x.ended < INVITED_S and x.meant.kind == LOOPY), None)
        invited = None if invited and hushes(invited) else invited  # an "okay" to a "shh" asks for nothing more
        turned = company and mine and None not in (looks, mine.looks) and looks > max(LOOKS, mine.looks + .3) and line.began - mine.ended < THREAD_S
        blind = company and any(began < line.began < ended for began, ended, _ in self.own)
        phone = bool(mine) and line.began - mine.ended < PHONE_S and mine.meant.kind != LOOPY and bool({"phone", "on_phone"} & set(mine.meant.why)) and not _BYE.search(_spaced(mine.words))
        spoken = [t for x in before if x.meant.kind == LOOPY and (t := tongue(x.words))][-3:]
        gap = line.began - last.ended if last else math.inf
        ours = min(own[1], line.began) if invited else -math.inf  # what she has said to a line that may have been for others makes the talk no more hers
        lately = company and (not line.hidden or nobody) and line.began - ours < LATELY_OURS_S and not any(x.meant.kind in NOT_OURS and x.ended > ours for x in before)
        if settled is not None and settled.meant.kind == LOOPY and mine is not None and mine.meant.kind in NOT_OURS and line.by(mine) and settled.by(line) is False:
            settled = mine  # somebody else has turned to her in between, and they have not
        same = settled.by(line) if settled else None
        if settled is not None and settled.meant.kind != LOOPY and last.by(line):
            same = True  # they have had their say to somebody else already, however unclear that was, and this is no answer
        if settled is not None and settled is not last:
            gap = line.began - settled.ended
            gap = gap - THREAD_S + NEXT_S if settled.meant.kind != LOOPY else math.inf
        turns = bool(last) and last.by(line) is False and last.meant.kind == UNCLEAR and line.began - last.ended < TURNS_S and not (own and last.began < own[0] < line.began)
        theirs = max((x.ended for x in before if x.meant.kind == LOOPY and line.by(x) is not False and not hushes(x)), default=-math.inf)
        with_her = company and line.began - theirs < WITH_HER_S and mine.meant.points > NEARLY
        return Around(with_her=with_her, turns=turns, lately=lately, shown=self.shown(line.began), alone=not company and known, lone=not company and not known and not seen, looks=looks, nobody=nobody, own=max(0., line.began - own[1]) if invited else math.inf, own_to=invited and invited.by(line),
                      asked=bool(own) and own[2].rstrip().endswith("?"), before="" if settled is None else OTHERS if settled.meant.kind == UNCLEAR or hushes(settled) else settled.meant.kind, gap=max(0., gap), same=same, turned=bool(turned),
                      left_open=bool(last) and last.words.rstrip().endswith(("...", "…", " the", " to", ",")), phone=phone, whom=whom, act=line.act, blind=blind, talked=own is not None and line.began - own[1] < FORGET_S,
                      tongue=bool(spoken) and len(set(spoken)) == 1 and bool(t := tongue(line.words)) and t != spoken[0])

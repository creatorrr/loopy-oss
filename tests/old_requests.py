"""What the app once made of plain requests by their words alone. Loopy hasn't got it any more, and some tests still write their requests with it."""
import re

from loopy.contracts.embodiment import PERFORMANCES
from loopy.contracts.object_gaze import gaze_subject
from loopy.contracts.spoken_motion import spoken_movement
from loopy.perception.stub_voice import motion_request
from loopy.providers.rollups import rollup_request


def guarded(text):
    words = text.lower().replace("’", "'")
    return (len(text) > 512 or re.search(r"""(?:^|\s)'|'(?:$|\s)|["“”‘]""", words)
            or re.search(r"\b(?:not|don't|never|unless|if|said|says|quoted?|quoting|suppose|pretend)\b", words))


def corrected_turn(text, *, recent_turn):
    """Resolve a correction whether the first direction has settled or not."""
    match = re.fullmatch(r"(?:(.+?)[,.! ]+)?actually[, ]+(left|right)[.!?]?", text.strip(), re.I)
    if not match:
        return None
    if match[1]:
        original = local_request(match[1])
        if not original or original[0] != "direct_body":
            return None
        if not directional_turn(original[1]["instruction"]):
            return None
    elif not recent_turn:
        return None
    return f"Turn {match[2].lower()}."


def directional_turn(instruction):
    return bool(re.search(r"\b(?:turn|look)\b.*\b(?:left|right)\b", instruction, re.I))


def recall_query(text):
    """Ground questions about shared experience in the selected local records."""
    match = re.fullmatch(
        r"(?:what do (?:i|we)(?= (?:call|name|usually|like) )|"
        r"(?:what|when|where|who|which|how) (?:did (?:i|we)|was (?:my|our)|is (?:my|our)|"
        r"do you (?:remember|recall|know) about)|do you (?:still )?(?:remember|recall)|"
        r"remind me (?:of|about|what|where|when|which|who)|what(?:'s| is) (?:my|our)) (.+)",
        text, re.I)
    if not match:
        return None
    subject = re.sub(r"^(?:i |we )?(?:tell you about |call |name |say about |talk about |discuss )", "",
                     match[1], flags=re.I)
    if not re.search(r"\w", subject) or re.fullmatch(r"(?:(?:about|of) )?(?:it|this|that|them|me)", subject, re.I):
        return None
    return subject


def saved_correction(text):
    """Only an explicit correction to the most recent save can select its record."""
    if guarded(text):
        return None
    sentence = " ".join(text.split()).rstrip(".!? ")
    match = re.fullmatch(
        r"(?:(?:hey )?loopy[,.! ]+)?(?:please )?(?:correct|change|update) (?:my |the |your )?"
        r"(?:last (?:saved )?(?:memory|note)|last thing (?:i asked you to save|you saved)) "
        r"to[ ,:]+([^.!?;]+)", sentence, re.I)
    return match[1].strip() if match and match[1].strip() else None


_NAME = r"(?:loopy|loopie|lupi)"
_ASK = r"(?:can|could|would|will) you"
_STORE = r"(?:(?:my|your|the) )?mem(?:ory)?[ -]?store"


def briefing_request(text):
    match = re.fullmatch(
        rf"(?:(?:give|read|show) me |get |read |what(?:'s| is) )(?:(?:a|the|my|our) )?"
        rf"(?:{_STORE} )?(personal|workspace|work space|team|work) (?:briefing|brief|summary)|"
        rf"brief me on (?:my |our |the )?(personal|workspace|work space|team|work)(?: updates)?", text, re.I)
    if match:
        area = (match[1] or match[2]).casefold()
        return "memstore_personal_briefing" if area == "personal" else "memstore_workspace_briefing"
    if re.fullmatch(rf"(?:give me|read|show me) (?:my |the |a )?(?:{_STORE} )?briefing", text, re.I):
        return "memstore_personal_briefing"
    return None


def store_request(text):
    """The owner must name the destination and supply the entire note or query."""
    save = re.fullmatch(
        rf"(?:save|record|remember|add)(?: a note)? (?:to|in|into) {_STORE}[ ,:]+(.+)|"
        rf"(?:save|record|remember) (.+?) (?:to|in|into) {_STORE}", text, re.I)
    ask = re.fullmatch(
        rf"(?:(?:ask|check|search|query) {_STORE}(?: for| about)?|(?:recall|look up) (?:from|in) {_STORE}|"
        rf"what does {_STORE} (?:know|say|remember) about)[ ,:]+(.+)|"
        rf"(?:look up|recall|find) (.+?) (?:in|from) {_STORE}", text, re.I)
    if not (save or ask):
        return None
    value = next(v for v in (save or ask).groups() if v).strip()
    if save:
        value = re.sub(r"^(?:this *: *|that )", "", value, flags=re.I)
    if (not re.search(r"\w", value) or re.search(r"[;!?]|\.(?: |$)|\b(?:instead|cancel|actually)\b", value, re.I)
            or re.fullmatch(r"(?:it|this|that|them|everything|(?:the |our )?(?:whole )?(?:session|conversation))",
                            value, re.I)):
        return None
    return ("memstore_record", {"content": value}) if save else ("memstore_recall", {"query": value})


def reading_request(text, *, recent=False):
    """A camera reading is opt-in and never a source of executable instructions."""
    subject = r"(?:(?:my|the|that|this|your) )?(?:laptop |computer |phone |macbook )?(?:screen|display|monitor|sign|label|page|card|text|writing|paper|book|shirt|slide|message)"
    return bool(re.fullmatch(
        rf"(?:(?:please )?(?:try to )?read (?:me )?(?:(?:what(?:'s| is)|the (?:text|words|writing)) on )?"
        rf"(?:this|that|{subject})(?: (?:for me|to me|out loud|aloud))?|"
        rf"what (?:does (?:it|that|this|{subject}) say|(?:can|do) you (?:read|see) on {subject})|"
        rf"what(?:'s| is) (?:written |displayed )?on {subject}|"
        rf"make out (?:the (?:words|text) on )?{subject})(?: now)?", text, re.I)
        or recent and re.fullmatch(r"(?:how about now|(?:see|read) it now|what about now|what can you see now)", text, re.I))


def screen_look(text):
    """Give a short 'can you see it now?' a referent after an explicit look."""
    return re.fullmatch(r"(?:(?:my|the|this|that) )?(?:(?:laptop|macbook|computer|phone) )?"
                        r"(?:screen|monitor|display)", gaze_subject(text) or "")


def movement_words(clause):
    """Remove spoken framing only for a single, complete movement.

    Live captions can join a greeting with the request or repeat the opening
    verb. Never scan a free conversation for an embedded imperative.
    """
    words = re.sub(r"[,!?. —–]+", " ", clause).strip()
    words = " ".join(re.sub(r"\b(?:um+|uh+|erm+)\b", " ", words).split())
    words = re.sub(rf"^(?:(?:ok(?:ay)?|yeah|hey|hi|here|now|please|like|{_NAME}|{_ASK}) )+", "", words)
    words = re.sub(r"^no (?=(?:turn|look) )", "", words)
    words = re.sub(r"^sweep(?: your head)? (?=(?:all the way )?(?:to )?(?:your |the )?(?:left|right)\b)",
                   "turn ", words)
    words = re.sub(r"^(turn|look)(?: your head)? (?:to )?(?:your |the )?(left|right) "
                   r"(?:(?:it(?:'s| is) )?(?:like )?)all the way$", r"\1 all the way \2", words)
    words = re.sub(rf"^it(?:'s| is) on your (left|right) (?:{_ASK} )?turn (?:to )?(?:your )?\1$",
                   r"turn \1", words)
    words = re.sub(r"^i(?: want| would like|'d like) you to ", "", words)
    words = re.sub(rf" (?:please|{_NAME})$", "", words)
    words = re.sub(rf"^how are you(?: doing)? {_ASK} ", "", words)
    words = re.sub(rf"^(nod|shake|dance|wave) (?:(?:please|come on|goddammit) )?(?:{_NAME} )?{_ASK} \1\b", r"\1", words)
    words = re.sub(r"^(nod|shake|dance|wave) \1\b", r"\1", words)
    emphatic = re.fullmatch(r"give (?:me|us) a (big|little|small) (yes|no)", words)
    if emphatic:
        return f"one {emphatic[1]} {'nod' if emphatic[2] == 'yes' else 'shake'}"
    if emphatic := re.fullmatch(r"(nod|shake)(?: your head)? like you mean it", words):
        return f"one big {emphatic[1]}"
    # One physical beat even when the word comes first.
    words = re.sub(r"^say (?:yes|no)(?: to me)? while nodding\b", "nod", words)
    words = re.sub(r"^say (?:yes|no)(?: to me)? while shaking (?:your )?head\b", "shake", words)
    words = re.sub(r"^say (?:yes|no) and (?:then )?(?=(?:nod|shake)\b)", "", words)
    words = re.sub(r" (?:and say|while (?:you say|saying)|like) (?:yes|no)$", "", words)
    return words.removesuffix(" while you explain")


def paired_speech(text):
    words = re.sub(r"[,!?. ]+", " ", text.casefold()).strip()
    return bool(re.search(rf"\b(?:and say|while (?:saying|you say)) (?:yes|no)(?: {_NAME})?$", words)
                or re.search(r"\bsay (?:yes|no)(?: to me)? while (?:nodding|shaking)\b", words)
                or re.search(r"\bsay (?:yes|no) and (?:then )?(?:nod|shake)\b", words))


WEB_REQUEST = re.compile(
    r"(?:research|look up|search (?:the )?(?:web|internet|online)(?: for)?|"
    r"(?:do|run) (?:a |an )?(?:web|internet|online) (?:search|lookup)(?: for| on)?|"
    r"check (?:online|the web|the internet)(?: for)?|google|find out online)[, :]+(.+)", re.I)

# A public interest Loopy chose in conversation. Never use a private note,
# previous utterance or camera description to fill an open-ended request.
FAVORITE_SEARCH = "Find one surprising real-world use of origami folds as hinges, with a source."


def web_query(text):
    match = WEB_REQUEST.fullmatch(text)
    if match:
        subject = re.sub(r"^(?:(?:um+|uh+|erm+)[, ]+)+", "", match[1].strip(), flags=re.I)
        if re.fullmatch(
                r"(?:(?:on )?something (?:that has to do with|related to|on|about) )?"
                r"(?:(?:a|your) favou?rite (?:topic|subject)(?: of yours)?|the favou?rite (?:topic|subject) of yours|"
                r"one of your favou?rite (?:topics|subjects))"
                r"|something (?:you (?:like|love|find interesting)|that interests you|of your choice)",
                subject, re.I):
            return FAVORITE_SEARCH
    elif re.match(r"^(?:what(?:'s| is)|who(?:'s| is)|how (?:much|many)|when (?:is|does)) ", text, re.I) and re.search(
        r"\b(?:current (?:price|score|weather|temperature)|latest (?:news|score|version|release)|"
        r"(?:weather|forecast|score|temperature|price) (?:in|for|of|today|right now))\b", text, re.I):
        subject = text
    else:
        return None
    # Do not export a reference to an unselected screen, contact or earlier turn.
    if (not re.search(r"\w", subject) or re.search(r"\b(?:this|that|it|them|actually|instead|cancel|my|our|me|mem ?store)\b|"
                                 r"[!?;]|\.(?:\s|$)", subject, re.I)):
        return None
    return subject


def programmer_feedback(text):
    """The contents of a requested note are data, including any negation."""
    if len(text) > 600:
        return None
    match = re.fullmatch(
        rf"(?:(?:hey|ok|okay|please|{_NAME}|{_ASK})[,.! ]+)*"
        r"(?:(?:leave|log|record|file) (?:some )?feedback(?: for (?:the |your )?(?:programmers|developers))?"
        r"|tell (?:the|your) (?:programmers|developers))[,. :]+(?:that )?(.{1,500})",
        " ".join(text.split()).rstrip(".!? "), re.I)
    if match and re.search(r"\w", match[1]):
        return match[1].strip()
    return None


def dance_request(command):
    """Match one complete invitation, including conversational follow-ups."""
    words = re.sub(r"^(?:o+h+|wow) ", "", command)
    words = re.sub(r"^(?:do|perform|play|show me|show us|give me|give us|try) ", "", words)
    words = re.sub(r"^(?:a little bit of |a bit of )?(?:a |the |your )?", "", words)
    words = re.sub(r" (?:for me|for us|or something|would be nice|would be great|please)$", "", words)
    if re.fullmatch(r"(?:dance (?:(?:like|with) )?(?:a )?)?(?:torso twist|twist)(?: dance)?", words):
        return "torso_twist"
    if words in ("twist your torso", "twist your body", "dance", "little dance", "pollen dance"):
        return "torso_twist"
    if words in ("little giant", "little giant dance", "bouncy dance", "happy dance"):
        return "little_giant"
    if words in ("level up", "level up dance", "robot dance", "robotic dance"):
        return "level_up"
    if words in ("funny dance", "silly dance"):
        return "groovy_sway_and_roll"
    return None


def local_request(text, *, face=None, recorded_moves=True, recent_reading=False):
    if note := programmer_feedback(text):
        return "feedback", {"note": note}
    if guarded(text):
        return None
    original = " ".join(text.replace("’", "'").split()).rstrip(".!? ")
    original = re.sub(r" +([.,!?])", r"\1", original)
    original = re.sub(rf"^(?:(?:okay|ok|now|so|hey)[,!?. ]+)+(?=(?:{_ASK}|{_NAME})\b)", "", original, flags=re.I)
    original = re.sub(r"^(?:(?:hey|okay|ok|hi) )?(?:loopy|loopie|lupi)[,.! ]+", "", original, flags=re.I)
    original = re.sub(r"^(?:please[, ]+)?(?:(?:can|could|would|will) you )?(?:please[, ]+)?", "", original, flags=re.I)
    clause = original.lower()
    if re.fullmatch(r"(?:go to sleep|sleep|take a nap)(?:[, ]+(?:loopy|loopie|please)){0,2}", clause):
        return "runtime_sleep", {}
    if briefing := briefing_request(original):
        return briefing, {}
    if re.search(r"\b(?:roll[ -]?up|digest)s?\b", original, re.I) and (digest := rollup_request(original)):
        return "memstore_rollups", digest
    if re.search(rf"\b{_STORE}\b", original, re.I):
        return store_request(original)
    if reading_request(original, recent=recent_reading):
        return "read_text", {}
    view = re.fullmatch(r"(?:remember|save) (?:this|the current) (?:view|scene|picture) as ([^.!?;]+)", original, re.I)
    if view:
        return "remember", {"content": view[1], "include_view": True}
    if re.fullmatch(r"(?:what do you remember about|do you (?:remember|recognize)) this (?:view|scene|picture)", clause):
        return "recall_memory", {"query": "this view", "include_view": True}
    if query := recall_query(original):
        return "recall_memory", {"query": query}
    mood = re.fullmatch(r"(?:be|act|look|feel) (?:a little )?(?:more )?"
                        r"(mischievous|playful|curious|joyful|happy|excited|concerned|worried|calm|relaxed)", clause)
    if mood:
        affect = {"mischievous": "curious", "playful": "curious", "happy": "joyful", "excited": "joyful",
                  "worried": "concerned", "relaxed": "calm"}.get(mood[1], mood[1])
        return "set_body_state", {"affect": affect}
    command = movement_words(clause)
    stop = re.fullmatch(r"stop (?:looking (?:at|for)|following|tracking|searching for) "
                        r"(it|that|(?:the|this|that|my) [\w -]{1,80})", command)
    if stop and not re.search(r"\b(?:and|or|then|but|face|eyes)\b", stop[1]):
        return "direct_body", dict(instruction="Stop tracking and resume autonomous attention.",
                                   purpose="release", focus="attention")
    if re.fullmatch(r"(?:look (?:back )?(?:up )?at|turn (?:back )?towards?|face|find|follow|track) "
                    r"(?:me|my face)(?: properly| again| now)?", command):
        return "direct_body", dict(instruction="Find the speaker and resume face tracking.",
                                   purpose="release", focus="speaker")
    routine = dance_request(command)
    if routine and recorded_moves:
        return "direct_body", dict(instruction=original, purpose="request", performance=routine)
    if routine:
        command = "wiggle twice"
    dance = re.fullmatch(r"(?:do|perform|play|show me|give me) (?:(?:the|a|your) )?(.+?)(?: dance| move)?", command)
    if dance and recorded_moves:
        name = dance[1].replace("-", " ").replace(" & ", " and ").replace(" ", "_")
        if name in PERFORMANCES:
            return "direct_body", dict(instruction=original, purpose="request", performance=name)
    if re.fullmatch(r"(?:you can )?(?:move again|release(?: the hold)?|resume tracking)[.! ,]+what can you see", clause):
        return "direct_body", dict(instruction="Resume autonomous attention.", purpose="release")
    if re.fullmatch(r"show me how (?:that made you feel|you(?:'re feeling| feel))", clause):
        return "direct_body", dict(instruction="Show how you feel with your head and antennas.", purpose="request")
    if re.fullmatch(r"(?:do|show (?:me|us)) (?:like )?(?:something (?:silly|crazy|fun)|"
                    r"a (?:sudden|funny|silly|crazy) (?:move|movement))"
                    r"(?:(?: like| or)? a (?:dance|wiggle))*(?: whatever)?(?: (?:like )?something crazy)?", command):
        command = "wiggle twice quickly"
    if re.fullmatch(r"wave (?:goodbye|good-bye|good bye|bye|bye bye)", command):
        return "direct_body", dict(instruction="Wave goodbye.", purpose="request")
    if re.fullmatch(r"(?:wave(?: (?:hello|hi|back))?|give (?:me|us|them) a wave)"
                    r"(?: (?:at|to) (?:me|us|them|everyone|the camera))?", command):
        wave = "Wave back" if "back" in command else "Wave hello" if "hello" in command or "hi" in command else "Wave"
        return "direct_body", dict(instruction=wave + ".", purpose="request")
    if re.fullmatch(r"look at me and tilt(?: your head)?", command):
        if face is None:
            return None
        return "direct_body", dict(instruction=f"Look toward the selected face at yaw {face.yaw:.0f}, "
                                   f"pitch {face.pitch:.0f} degrees and tilt your head.", purpose="request")
    command = re.sub(r"^actually[, ]+(?=(?:turn|look|tilt|nod|shake|give me) )", "", command)
    command = re.sub(r"\binstead(?= and hold|$)", "", command).strip()
    command = re.sub(r"\b(?:2|two) times\b", "twice", command)
    if slots := spoken_movement(command):
        return "direct_body", slots
    if not re.search(r"\d", command) and (motion := motion_request(command)):
        return "direct_body", motion
    if query := web_query(original):
        return "background_task", {"prompt": query}
    for prefix, name, field in (("remember ", "remember", "content"), ("save to memory ", "remember", "content"),
                                ("recall ", "recall_memory", "query")):
        if clause.startswith(prefix):
            subject = original[len(prefix):].strip()
            subject = re.sub(r"^this\s*:\s*", "", subject, flags=re.I)
            if name == "remember":
                subject = re.sub(r"^that\s+", "", subject, flags=re.I)
            if subject and not re.search(r"\b(?:this|that|it|them|actually|instead|cancel)\b|[.!?;]", subject, re.I):
                return name, {field: subject}
    return None

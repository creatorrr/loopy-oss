"""Shared companion behavior and the GPT-Live WebRTC implementation for Play."""
import asyncio
import itertools
import json
import logging
import re
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import UTC
from uuid import uuid4

import numpy as np

from loopy.contracts.embodiment import COMPOSES, MAX_TURN
from loopy.contracts.wall import exact, short, wall
from loopy.judgment.live import TOLD_LATE_S
from loopy.judgment.meant import NOT_OURS, sentences
from loopy.judgment.orders import found, says_good_night, to_bed
from loopy.perception.views import thing, words_of
from loopy.prompts.character import MADE, on_her_mind
from loopy.prompts.play import greeting, play_instructions
from loopy.prompts.play_functions import OTHER_DAYS, STILL
from loopy.providers import gpt_tools
from loopy.providers.first_words import FirstWords
from loopy.providers.gemini_contracts import ProviderFault, SessionRollover
from loopy.providers.gemini_runtime import GeminiProvider, _Call
from loopy.providers.gpt_context import (
    APPEND_BYTES,
    encode,
    evidence_parts,
    memory_update,
    notebook,
    saved_report,
    saved_selection,
    sensor_report,
)
from loopy.providers.gpt_keepsake import Reminder
from loopy.providers.her_will import FOR_HERSELF, MOVES_APART_S, Will
from loopy.providers.live_voice import LiveVoice
from loopy.providers.outside import message
from loopy.providers.rollups import RollupChange
from loopy.providers.talk_notes import LOOPY, says
from loopy.runtime.runtime import Receipt, Scope, Source
from loopy.sound.level import Level

LOG = logging.getLogger("loopy.voice")

SAID = dict(forgotten="The app has dropped it. Do not use it again.",
            enrolled="The app has dropped it for this visit. Do not use it again. Their face is still in the gallery on this computer, and only its owner "
                     "can take it out there. Tell them that in a few words.",
            which_person="Several people are in view. Give x, or ask who it is.",
            nobody_in_view="No face is in view. Ask them to come into view.",
            known_face="Not kept. Loopy knows that face, and so the name that it has stays, whatever anybody calls them. Nothing is open.",
            still_on_disk="The app has dropped it, but its file on this computer could not be deleted. Say so.")
# With "nothing is open" the voice takes it that nothing was found, and says so before the answer is there
THINKS = "She is still thinking back. What comes of it goes to her by itself, seconds from now. Say only: You're still thinking back, and nothing is known yet."
NOBODY = "Nobody out there answered. Say so in a few words."
FEELS = "She is feeling for it. It goes to her by itself in a moment. Say only: You're feeling for it, and nothing is known yet."
LOOKS = "She is going through her pictures of this place. What comes of it goes to her by itself, seconds from now. Say only: You're still looking, and nothing is known yet."
HERS = "These are her own. She says it as hers, in one plain sentence."
TODAY = "What's on her mind today. She tells a piece of one that she hasn't told yet, a step further along, with nobody she knows in it. A look had no reason."
FINE = "Loopy feels fine"  # and with all that her own helper gets 500 bytes to her, so three of them have to do
HEARSAY = "Kept as something that somebody has spoken of. Loopy has not seen it."
SHOWN = re.compile(r"\b(?:this|these|here['’]s|here (?:is|are)|look at my)\b|(?<!\w)(?:ये|यह|इसे|इसको|इस)(?!\w)", re.I)  # words for what somebody holds up or stands beside
ENROLLED_S = 20.  # so long before the voice asks for it the words may have done it
HEARD = 12  # turns, in which somebody has said a name that the voice wants kept
BUSY = frozenset({"movement requested", "movement scheduled", "performing", "recorded performance"})
PRIVATE = ("Not sent, something private is in it. Ask only for the public name itself. If that won't do, she owns up that she didn't look, "
           "and may say what she knows.")  # she has said "let me look" by then
OUTSIDE_S = 14.  # the longest she waits for an answer from outside the house
STILL_S = 3.  # nobody has said anything or been given a movement for so long when she looks somewhere by herself
OWN_LOOK_S = 12.  # and by then that look is over
LONG_S = 6.  # most answers from there have come by then, and somebody who has asked begins to wonder
CALLED_OFF = re.compile(r"(?<!\w)(?:never ?mind|forget (?:it|about it)|cancel (?:it|that)|(?:doesn['’]t|does not) matter|stop (?:looking(?! at)|talking)|leave it|be quiet|shut up|hush"
                        r"|रहने दो|जाने दो|छोड़ो|चुप|rehne do|jaane do|chhodo|chup)(?!\w)", re.I)
FOLLOWS_S = 45.  # the longest a movement waits for the one before it
PICKED_S = .5  # the backend gets the pictures up to about so long after the last word
REACTS_S = 4.  # after a turn is over the voice has answered or passed it on by then. Ordinarily it takes one or two
DUE_S = 8.  # so long after the app has asked it to say something it may, whoever is talking
PAUSE_S = .6  # a voice that comes back after longer than this begins something new
WORDS_S = 1.2  # the longest the beginning of a reply is kept back until the words it answers are known. In company only
MISSED_S = 3.5  # and 98 of 100 answers to a question begin sooner after it than this
CLOCK_S, TALK_CLOCK_S = 300., 60.  # the time is told again so long after the last one, in the quiet and when somebody speaks
HELLO_S = 10.  # the first time not before she has said hello, or every hello is a good morning
LINE_S = 5.  # a line that led to a reply has ended so long before it at the most
BREATH_S = 3.  # but within a sentence it may pause for so long
BED_S, NIGHT_S = .6, 180.  # so long an order to go to bed has to stand with nothing after it, and so long a good night counts
BIDS_S, BIDDING_S = 2.5, 3.  # if she has not said her own good night yet, she has so long to begin with it, and so long for it
BIDS = re.compile(r"(?:^|[.!?,…—-])\s*(?:good ?)?night\b|\bgood ?night\b|\bsleep (?:well|tight)\b|\bsweet dreams\b", re.I)  # how she says it herself
STAYS_UP = re.compile(r"\b(?:do not|don['’]?t) (?:you )?(?:go(?! on)|sleep|leave)\b|\b(?:stay up|not yet)\b", re.I)
POINTS = re.compile(r"\b(?:it|that|this|they|them|those|these|there|one)\b", re.I)  # "is it far from here?" asks about what was said just before
POINTS_MS = 20000
UNHEARD_S = 1.5  # what nobody hears is over when nothing more of it has come for so long
# A model that is told to be quiet can stay so, also for the next direct question. One that is not told which of its words nobody has heard believes
# that it has answered, and waits for them. So this says what happened and no more. Nor does it ask for the words again, or they come at once, into a
# talk of others, where nobody hears them either.
UNHEARD = ("Nobody heard you say this: “{}” Your voice didn't come through, which is no fault of yours. To them you have said nothing, so nobody is about to answer it. "
           "Let it go for now. If the next words to you still ask for it, say it then as if for the first time. You're still part of the talk.")
# For the backend alone. Without it she asks which way was meant after she has already turned there
LOOKED = "[BODY] Loopy's body has just begun to look {}, because they asked for it. That wish is done. Call nothing for it and ask nothing about it."
ON_SHOW = ("You're being shown to people now. Some may be on a call: then their voices come out of a loudspeaker, whoever shows you looks at a screen, and they're company like anybody at the desk. "
         "Take part. Answer whoever greets you, asks you or talks about you to your face, also without your name. When they explain something to each other, let them.")
SHOW_OVER = "The showing is over. Nobody new is looking at you any more, and this is an ordinary talk again with whoever speaks to you. No need to mention it."
SHOW_OVER_S = 45.  # people talk among themselves for a while and come back to her. That is still the same showing
# What comes back before a question of hers can have been heard is no answer to it. She is heard 1.2 to 1.9 s after the caption of her words, and their
# caption comes 1.6 to 1.9 s after theirs, so the soonest true answers came 3 s after it. And a question that began this long before an answer on the
# connection's clock was no reaction to it: all but one of those began .8 s before it at the most, and the others 1.0 at the least. Measured in 27 made-up games
ANSWERS_S, ON_ITS_WAY_MS = 2.4, 900
ANSWER = re.compile(r"(?:yes|yeah|yep|yup|no|nope|nah|not|sure|definitely|absolutely|exactly|right|correct|wrong|never|always|sometimes|mostly|maybe|sort|kind|of course|(?:it |that )?depends|it is|it isn['’]?t|it does|it doesn['’]?t|haan|nahi|nahin|हाँ|हां|जी|नहीं|नही|बिल्कुल|शायद)(?!\w)", re.I)
# A question of hers, and one that she has broken off after at least four words, which she takes for asked as well
POSED = re.compile(r"\w\W+\w.*\?|\b(?:is|are|was|were|do|does|did|can|could|would|will|has|have)(?: [\w'’]+){3,} ?(?:—|…|\.\.\.)$", re.I)
SENTENCE = re.compile(r"(?<=[!?…—])|(?<=\.)(?!\.)")
SAID_OUT = re.compile(r"[.!?…—।][\"'”’)\]]*\s*$|^\s*$")  # and where one of hers ends, or she has broken it off
_FADE = np.linspace(0, 1, 320, dtype=np.float32)


def _level(pcm):
    samples = np.frombuffer(pcm, '<i2').astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples))), float(np.max(np.abs(samples)))


def _quiet_frame(pcm, room=0.):
    """A whole 20 ms capture packet with nobody's voice in it: well below the voice gate, or hardly louder than the room is by itself."""
    if len(pcm) != 640:
        return False
    most, (loud, peak) = max(164., min(1.6 * room, 500.)), _level(pcm)
    return loud < most and peak < 5 * most


def memory_receipt(outcome, zone=UTC):
    """Keep the operation status and complete matches within the append budget."""
    summary = {key: outcome[key] for key in ("operation", "status", "accepted", "committed")
               if key in outcome}
    if "matches" in outcome:
        summary.update(coverage="Selected local records only", matches=[], truncated=bool(outcome.get("truncated")))
        for match in outcome["matches"]:
            text = match.get("text")
            if not text or match.get("content_truncated"):
                summary["truncated"] = True
                continue
            summary["matches"].append(saved_report(match, zone))
            if len(encode(summary).encode()) > APPEND_BYTES:
                summary["matches"].pop()
                summary["truncated"] = True
    return encode(summary)


@dataclass(frozen=True)
class PlayConfig:
    model: str = "gpt-live-1.2"
    eagerness: str = "high"
    camera_enabled: bool = True
    motion_available: bool = True
    tracking: bool = False
    gemma_body: bool = False
    conversational_body: bool = False
    er_looks: bool = False
    recorded_moves: bool = False
    cards: bool = True  # show the voice the pictures the app keeps, in the camera's place for a moment
    character: str = "classic"  # or "new", see prompts/character.py
    mouth: str = "clean"  # or "cheeky", for the new one alone
    own_mind: str = ""  # "wishes" if she can be asked what she is thinking, and "all" if also how she feels, see judgment/inner.py and judgment/mood.py
    will: str = "off"  # "on" if the helper is her own, see prompts/play_functions.py and gpt_tools.HERS
    helper: tuple = ("gpt-6.2-astra", "ultrafast")  # the model behind her voice and the tier it is asked at, see gpt_tools.HELPER_USD
    own_pictures: bool = False  # whether she takes a picture when she wants one herself, see runtime/snaps.py
    draws: bool = False  # whether she draws on the screen on her chest, see providers/draws.py
    body_sounds: bool = False  # whether her body can be heard to sneeze, yawn, snore and so on, see motion/aloud.py
    curious: bool = False  # whether she reads and wonders by herself, see curious/curious.py
    decide: str = "off"  # "on" if the quick decision has a word in whom a line is for and begins plain looks, see judgment/decide.py
    talk: tuple = (None, 0)  # this run of the app and which wake of it, so that a new connection finds her with the same things on her mind
    voice: LiveVoice = LiveVoice()
    patience: str = "off"  # "some" or "on" if the beginning of a reply waits until whoever speaks has finished, see first_words.py
    reserve_s: float = .4  # so long before it is heard the loudspeaker gets it
    thinking_level: str = "MINIMAL"
    proactive_video: bool = False
    vad_silence_ms: int | None = 600
    search = er_gestures = False
    setup_timeout = 30
    max_tools = 8
    max_task_contexts = max_call_ids = 1024
    max_context = 32
    max_context_bytes = 16000
    input_queue_seconds = 2
    audio_queue_seconds = 3
    # The observation hub can publish at 1 Hz. Scheduling jitter on one
    # capture must not repeatedly interrupt speech with a vision withdrawal.
    camera_max_age = 3


# Existing GPT callers construct the same Play settings.
GPTConfig = PlayConfig


def history_messages(manifest, situation=None, *, include_memory=False, zone=UTC):
    result = deque()
    blocks = manifest.blocks if manifest is not None else ()
    if situation:
        state = situation.data()
        obligations = [{"purpose": a["purpose"][:180], "status": a["status"]}
                       for a in state.get("activities", ()) if a["status"] in ("active", "waiting")]
        saved = saved_selection(state.get("memory", {}), zone) if include_memory else []
        if obligations or saved:
            facts = json.dumps({"source": "current local records", "open_activities": obligations[-4:],
                                "selected_saved_reports": saved}, ensure_ascii=False)
            result.append(dict(type="message", role="user", content=[dict(type="input_text", text=facts)]))
    size = len(json.dumps(list(result), ensure_ascii=False).encode())
    omitted = False
    for block in reversed(blocks):
        messages = []
        for turn in block["turns"]:
            role = "assistant" if turn["role"] == "model" else "user"
            text = "\n".join(p.get("text", "[historical media unavailable]") for p in turn["parts"])
            messages.append(dict(type="message", role=role, content=[dict(
                type="output_text" if role == "assistant" else "input_text", text=text)]))
        # UTF-8 byte bound is conservative for byte-pair encodings. Keep intact blocks.
        cost = len(json.dumps(messages, ensure_ascii=False).encode())
        if size + cost > 8192 or len(result) + len(messages) > 128:
            omitted = True
            break
        result.extendleft(reversed(messages))
        size += cost
    return list(result), omitted


@dataclass
class Caption:
    scope: Scope
    ident: str
    start: int
    end: int
    at: float
    text: str = ""
    truncated: bool = False
    paired: bool = False
    speakers: object = None
    reserved_turn: str | None = None
    hers: str | None = None  # what she said to herself, if this is a wish of her own and nobody's turn
    resumed: bool = False  # it goes on after a lost connection
    outlived: bool = False  # others have spoken since, and what it asked for is wanted all the same
    settled: asyncio.Event = field(default_factory=asyncio.Event)
    intervals: list[tuple[int, int]] = field(default_factory=list)
    pieces: list[tuple[int, str]] = field(default_factory=list)  # when each of its words began
    told: list[float] = field(default_factory=list)  # and when each was told


def _incidental_voice(speakers, request):
    """Distinguish a short, separate noise label from overlapping voices.

    Only a single bounded body instruction can use this exception. Speaker
    identity, memory, research, sleep, and persistent holds never use it.
    """
    if (not request or request[0] != 'direct_body' or request[1].get('purpose') != 'request'
            or request[1].get('hold_across_interruptions') or 'perform' in request[1] or speakers.identities):
        return False
    if len(speakers.spans) != 2:
        return False
    a, b = sorted(speakers.spans, key=lambda span: span.start)
    short, long = sorted((a.end - a.start, b.end - b.start))
    return a.end <= b.start and short <= .25 and long >= max(.6, 3 * short)


def was_shown(talk, called):
    """Whether Loopy was the first to speak of this thing, or somebody has said "this is my mug". Then she has seen it, and has not only been told.
    What was named in another language counts by what was said last."""
    turns, noun = [] if talk is None else [t for t in talk.turns if t.text], thing(called)[0]
    first = next((t for t in turns if noun in words_of(t.text)), None)
    if first is not None:
        return first.who == LOOPY or any(SHOWN.search(x) and noun in words_of(x) for x in sentences(first.text))
    last = next((t for t in reversed(turns) if t.who != LOOPY), None)
    return last is not None and SHOWN.search(last.text) is not None


def was_said(talk, name):
    """Whether somebody has said this name lately, and it is not only the voice that has read it off its picture."""
    return talk is None or any(says(t.text, name) for t in talk.turns[-HEARD:] if t.who != LOOPY)


ALL_THE_WAY = 60.  # degrees aside: who is to look farther than this is to look as far as she can


def gpt_calls(deed, facing):
    """A ``judgment.decide.Deed`` as a call of the functions that the backend has for it, or ("", None) if there is nothing left to turn."""
    if deed.what == "voice":
        return "follow_person", dict(who="speaker")
    by = deed.to - facing
    if abs(by) > MAX_TURN and abs(deed.to) > ALL_THE_WAY:  # from one side to the other, which is more than anybody may ask for in degrees
        return "move", dict(movement="look_left" if by > 0 else "look_right", size="maximum", endpoint="hold")
    return ("move", dict(movement="look_left" if by > 0 else "look_right", degrees=float(min(MAX_TURN, max(1, round(abs(by))))), endpoint="hold")) if abs(by) > 2 or deed.again else ("", None)


def quick_look(request):
    """The look in a call of the backend in the words of the quick decision, or None if that does nothing of the kind."""
    name, args = request
    if name == "follow_person":
        return "voice" if args.get("who") == "speaker" else None
    if name != "direct_body":
        return None
    movement = args.get("movement", "")
    if (steps := args.get("perform", {}).get("steps")) and len([s for s in steps if s.get("skill") not in ("hold", "still")]) == 1:  # one thing, however it is put
        movement = f"look_{steps[0].get('name')}" if steps[0].get("skill") == "look" and steps[0].get("target") == "direction" else ""
    return movement[5:] if movement in ("look_left", "look_right") else None


class PlayProvider(GeminiProvider):
    """Share host admission, PCM drain and continuity contracts with the Live adapters."""
    mind_vendor = "OpenAI"
    transport_name = "gpt"
    # GPT offsets describe caption arrival. A transport with microphone offsets
    # can use those directly for listeners, tool ownership and photo cancellation.
    caption_lag_s = TOLD_LATE_S
    other_days = OTHER_DAYS
    history_images = False
    history_budget_tokens = 10 ** 9  # none: it takes the newest exchanges that fit by itself, see ``history_messages``, and says that others were left out
    movement_updates = True

    def __init__(self, *args, face=lambda: None, mark=None, task_status=lambda _: None,
                 history_required=lambda: False, body_context=None, coordination_ready=lambda: True,
                 memstore=None, reader=None, object_tool=None, people_tool=lambda: None, research_enabled=True, keepsake=None, talk=None, lookout=None, judging=lambda: None, outside=None, memory=None, album=None, errands=None, places=None, own_body=None, chest=None, deep=None, tune=None, hers=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.judging = judging  # the judgment of the body, which knows whom something was meant for, or None
        self._floor, self._stash, self._asked_at = True, [], -float("inf")  # whether its reply may be heard, what waits for that, and since when
        self._replied_at = self._began_at = -float("inf")  # when any of a reply last came, and when it began without a pause since
        self._knew = None  # the last judgment there was
        self._own_look, self._looks_away = -float("inf"), False  # when she last began to look somewhere because she wanted to, and whether nobody has said anything since
        self._moved_at = self._due = -float("inf")  # when a movement last began, and until when the app has asked for words
        self._kept_at = None  # when a reply was last kept back, until it is known that this was right
        self._kept = self._kept_was = 0  # to how many lines that may have been for her nobody has heard its reply since one was heard, and how many that were before the newest
        self._kept_line = -float("inf")  # when the last line began to which its reply was kept back
        self._reply, self._unheard = "", None  # the words of its reply so far, and those that nobody has heard, until it is told so
        self._told_shown, self._shown_at = False, -float("inf")  # whether it believes that people are being shown Loopy, and when that was last so
        self._broke_in = None  # the last line that has cut its voice short
        self._first = FirstWords(self, self.config.patience, tune, self.config.reserve_s) if self.config.patience != "off" else None
        self.face, self.mark = face, mark
        self.task_status = task_status
        self.body_context = body_context
        self.view = None
        self.coordination_ready = coordination_ready
        self._awaiting_coordination = None
        self._orientation_pending = {}
        self._orientation_sent = {}
        self._last_sensor_candidate = None
        self._known_reports = []
        self._pending_save = self._last_save = None
        self._next_sensors = self._next_notebook = self._next_notes = 0.
        self._told_time = None  # as the clock on the wall showed it. None if the voice knows of none
        self.history_required = history_required
        self.memstore = memstore
        self.reader = reader if self.config.camera_enabled else None
        self.research_enabled = research_enabled
        self.outside, self._errands, self._sent_out = outside, set(), {}  # the web, the weather and the like, what is on its way from there, and when it was asked for
        self.memory = memory  # a ``book.memory.Memory``, what she knows from before today
        self.album = album  # a ``runtime.album.Photographer``, who takes pictures and finds them again
        self.errands = errands  # an ``errands.Errands``, what she has set out to find and hasn't yet
        self.places = places  # a ``providers.where.Where``, what she knows of her home
        self.own_body = own_body  # a ``runtime.own_body.OwnBody``, how her body is doing
        self.chest = chest  # a ``runtime.chest.Chest``, the screen that she wears
        self.deep = deep  # a ``runtime.deep_thought.DeepThought``, what she has gone quiet over
        self._lookups = {}
        self._rollup_confirmation = None
        self.object_tool, self.people_tool = object_tool, people_tool
        self.lookout, self._captioned = lookout, 0  # it remembers what this model has seen. The last picture with a caption
        self._given = deque(maxlen=16)  # (when, picture) of the last that it was sent
        keepsake = keepsake if self.config.camera_enabled else None
        self.reminder = Reminder(keepsake, self.clock, self.config.cards, talk) if (keepsake or talk) is not None else None
        if self.reminder is not None:
            self.reminder.memory = memory
        self.media_status = dict(memstore_configured=memstore is not None, text_reader=self.reader is not None)
        self.captions = {}
        self.settled_end = {}
        self._result_events = deque(maxlen=256)
        self._moved, self._next = [], deque()  # the last request that moved the body, with its delegation and movements, and what waits for them
        self.will = None  # what she wants herself, see ``her_will``
        self.hers = hers  # a ``runtime.one_thing.OneThing``, which all that she does unasked goes by
        self._saying = []  # the words of its sentence so far
        self._posed = deque(maxlen=4)  # its last questions, when each began and when its end was told
        self._bade = -float("inf")  # when she last said good night herself
        self._bed, self._bed_said = None, 0  # the turn that has sent her to bed, and how much of it there was then
        self._waiting = None  # a turn that asks for something, as long as the voice has neither said nor done anything about it
        self._spoke_from = -1  # when the voice's newest words began
        self._asked, self._missed = -float("inf"), False  # when the last question to it was over, and whether nothing has come of that yet
        self.seen = set()
        self.acks = {}
        self.tail = b""
        self.tail_sequence = 0
        self._quiet_run = 0
        self._quiet_compacted = 0
        self._lately, self._tenths = [], deque(maxlen=40)  # how loud the last packets were, and each tenth of a second of the last four
        self._correction_end_ms = None
        self._reply_finished = False
        self.last_task = None
        self.camera_live = None
        self._next_stats = 0.0
        self._started_at = None
        self._last_remote_voice = -float("inf")
        self._last_sent_voice = -float("inf")
        self._camera_stale_since = None

    @property
    def capabilities(self):
        return replace(super().capabilities, search=False, sounds=False, mind_vendor=self.mind_vendor)

    @property
    def _zone(self):
        """Where the dates of saved reports are read. A voice that knows the day here, see ``_tell_time``, gets them by the same calendar."""
        return None if COMPOSES in self.capabilities.body_reactions else UTC

    @property
    def replacement_ready(self):
        return super().replacement_ready and not self.captions and not self.tail

    @property
    def reconstruction_requested(self):
        return False

    async def open(self):
        try:
            await super().open()
        except (ProviderFault, TimeoutError, OSError) as exc:
            stage = getattr(self._ws, "stage", "opening")
            reason = str(exc) if isinstance(exc, ProviderFault) else type(exc).__name__
            self.transport_diagnostics.append(dict(stage=stage, reason=reason))
            self.recoverable_fault = f"{self.transport_name}_open_failed:{stage}:{reason}"
            self.supervisor.fail(self.supervisor.snapshot.scope, self.recoverable_fault)
            raise

    async def _open(self):
        self._provider_epoch = self.supervisor.snapshot.scope.epoch
        self.history_timings["open_started_at"] = self.clock()
        if self.history_loader:
            loaded = await self.history_loader()
            if loaded:
                self._history, self._history_valid = loaded
            elif self._history is not None or self.history_required():
                raise ProviderFault("history_rebuild_unavailable")
        names = {t["name"] for t in self._extra_tools}
        if not self.research_enabled:
            names.discard("background_task")
        if self.outside is not None:  # which answers sooner
            names -= {"background_task", "revise_task", "cancel_task"}
        if self.memory is not None:  # and she has one memory, not two
            names -= {"remember", "correct_memory", "recall_memory"}
        self._orientation_baseline = None
        initial = self._situation() if self._situation else None
        self._memory_enabled = "remember" in names
        if initial and self._memory_enabled:
            self._known_reports = saved_selection(initial.data().get("memory", {}), self._zone)
        history, omitted = history_messages(self._history, initial, include_memory="remember" in names, zone=self._zone)
        workspace = bool(self.memstore and self.memstore.workspace_available)
        self.functions = gpt_tools.Functions(gpt_tools.catalog(
            self.config, names, reader=self.reader is not None, objects=self.object_tool is not None,
            memstore=self.memstore is not None, workspace=workspace,
            composes=COMPOSES in self.capabilities.body_reactions, cues=self.capabilities.performance_cues,
            people=self.people_tool() is not None, looks=self.lookout is not None,
            keepsake=self.reminder is not None and self.reminder.keepsake is not None, outside=self.outside.kinds if self.outside is not None else (), memory=self.memory is not None, album=self.album is not None,
            places=self.places is not None, body=self.own_body is not None, chest=self.chest is not None, talks=getattr(self.memory, "talks", None) is not None, deep=self.deep is not None),
            patient=COMPOSES in self.capabilities.body_reactions)
        self.functions.ours = self._ours
        self.functions.own = lambda request: self.own_turn(request, None, f"p{len(self.functions.calls)}")
        self.functions.will = self.will = Will(self, self.config.talk) if self.config.will == "on" and self.functions.patient else None
        instructions = play_instructions(self.config, names, memstore=self.memstore is not None,
                                         workspace=workspace, reading=self.reader is not None,
                                         functions=self.functions.validators,
                                         notes=self.reminder is not None and self.reminder.talk is not None,
                                         memory="" if self.memory is None else "on" if self.memory.keeps else "read")
        if getattr(self.memory, "talks", None) is not None:
            instructions += "\n\n" + self.other_days
        if self.reminder:
            self.reminder.replayed = self._history is not None and bool(self._history.blocks)
        if self.config.voice.sound:
            instructions += f"\n\nHow you sound, always: {self.config.voice.sound}\n"
        if omitted:
            instructions += " Earlier exchanges were omitted from the available history."
        self.view = self.observations.voice_view if self.functions.patient and self.config.camera_enabled else None
        LOG.info("%s camera: %s", self.config.model, self.view.mode if self.view else "clean" if self.config.camera_enabled else "disabled")
        if self.view:
            instructions += self.view.legend()
        if self.reminder:
            await asyncio.to_thread(self.reminder.opens)
        self._ws = await self._open_transport()
        self._ws.glances = self.functions.patient
        self._ws.view = self.view
        self._ws.level = Level(self.config.voice.gain_db, self.config.voice.tone) if self.config.voice.id else None  # anew each time, for no two sessions are equally loud
        self._check_history()
        self.history_timings["hydration_started_at"] = self.clock()
        await self._start_session(instructions, history)
        self._check_history()
        self._started_at = self.clock()
        self._ready = True
        if self.outside is not None:
            self._errand(self.outside.woke(self.config.talk[1]))
        if self.errands is not None:
            self._take_up_errands()
        if self.deep is not None:
            self.deep.woke(self)

    @property
    def _quick(self):
        """The quick decision of the body's judgment, if it is on. In its shadow nobody here knows of it."""
        quick = getattr(self.judging(), "quick", None)
        return quick if quick is not None and quick.mode == "on" else None

    def _decided(self, now):
        """Where the quick decision has her look, in the way of any other movement that was asked for. The backend keeps all its tools, since it knows
        people by name and does what is not plain. Whichever of the two is first looks, and the other one leaves it."""
        cap = self.captions.get("user") or self.functions.turn or self.captions.get("model")
        if (quick := self._quick) is None or cap is None:
            return
        t = now - self.judging().began
        for deed in quick.deeds(t):
            name, args = gpt_calls(deed, quick.facing)
            item = dict(call_id=f"quick-{uuid4().hex}", name=name, arguments=json.dumps(args), answered=name)
            done = self._dispatch(cap, gpt_tools.normalize(name, args), item) if name else True
            where = "at whoever speaks" if deed.what == "voice" else deed.what + (f", {round(abs(deed.to))} degrees to her {'left' if deed.to > 0 else 'right'}" if deed.to else "")
            if done:
                self._waiting = None  # something has come of what they asked for
                self._quick_result(LOOKED.format(where))
            else:
                quick.came_to_nothing(deed)
            quick.happened.note("body", f"{'begins to' if done else 'could not'} look {where}, as they asked", t)

    def _looks_for_herself(self, now):
        """Where her inner voice would like to look, in the way of a look that was asked for and with its limits. Only while nobody says anything, she included,
        and nothing is under way. The voice hears nothing of it: whoever asks why gets the truth from ``own_mind``."""
        mind = self.judging() if self.config.own_mind else None
        self._knew = mind or self._knew
        if self._looks_away and mind is not None and mind.somebody_since(self._own_look):  # by her ears, since the level alone also rises with her own motors
            self._look_back(now)
        if (inner := getattr(mind, "inner", None)) is None or inner.mode != "look" or mind.quick is None or not self.silent or self._next or self._ponders:
            return
        if now - max(self._last_sent_voice, self._last_remote_voice, self._moved_at) < STILL_S or any(r.pending or not r.finished and now - r.created < LONG_S for r in self.functions.requests.values()):
            return
        if self.will is not None and now - self.will.moved < MOVES_APART_S:
            return  # what she does of her own accord counts together, however it came about
        if (look := inner.look(now - mind.began, mind.quick.facing)) is None:
            return
        by, _ = look
        side = f"look_{by}" if isinstance(by, str) else "look_left" if by > 0 else "look_right"
        args = dict(movement=side, endpoint="return", speed="slow", **({} if isinstance(by, str) else dict(degrees=float(max(1, round(abs(by)))))))
        self._looks_away = self._moves_herself("move", args, now)
        self._note("body", f"{'looks' if self._looks_away else 'could not look'} {side[5:]} of its own accord")  # without the wish, which is in the log already: this line goes to the other house

    def _moves_herself(self, name, args, now):
        """Nobody has asked for it, so it answers nobody, and the voice hears nothing of it."""
        if name == "move" and getattr(self.judging(), "watches", False):
            return False  # somebody has something to show her, and that is more than a wish of her own
        cap, moved = Caption(self.supervisor.snapshot.scope, f"wish-{uuid4().hex}", 0, 0, now), self._moved_at
        done = self._dispatch(cap, gpt_tools.normalize(name, args), dict(call_id=cap.ident, name=name, arguments=json.dumps(args), answered="", own=True))
        self._moved_at, self._own_look = moved, now if done else -float("inf")
        return done

    def _look_back(self, now):
        """Somebody begins to speak while she looks elsewhere because she wanted to. That is over then: nobody is told of a death by a look at the wall."""
        self._looks_away = False
        if now - self._own_look < OWN_LOOK_S:
            self._moves_herself("body_action", dict(action="release"), now)

    def _own_mind(self):
        """What goes on in her, for whoever has asked: her mood, and what she has wished for in the last minute. If that is nothing, whoever asks what she is thinking gets a piece of
        what is on her mind today, as her own pages have it. "Nothing in particular" would be true and dull. A mood with a reason needs no daydream beside it."""
        mind = self.judging() or self._knew  # it is None while her body recovers, and she has not lost her mind over that
        quick, inner = getattr(mind, "quick", None), getattr(mind, "inner", None)
        t, out = self.clock() - mind.began if mind else 0., {}
        if quick is None and self.config.own_mind == "all":
            return dict(mood="She can't tell just now.", tell=HERS)
        if quick is not None and quick.feel == "on":
            out["mood"] = f"Loopy {quick.why(t)}"
        if inner is not None and (wish := inner.now(t)) is not None:
            out["thought"] = wish.words
        if "thought" in out or out.get("mood", FINE) != FINE:
            return dict(out, tell=HERS)
        return dict(out, thought="; ".join(on_her_mind(self.config.talk)[:3]), tell=("Asked how she feels, only the mood. " if out else "") + TODAY)

    def _looked(self, request, item):
        """Whether the quick decision has already done the look that the backend calls for now."""
        if (quick := self._quick) is None or self._started_at is None or not (gpt_tools.only_looks(request) or request[0] == "find_object"):
            return False
        passed_on = self._started_at + self.functions.requests[item["of"]].offset / 1000 - self.caption_lag_s - self.judging().began
        return not quick.helper_looks(quick_look(request), passed_on)

    def _note(self, who, what, picture=None):
        """For the list of what has happened. The quick decision reads it in its shadow as well, and nobody else does then."""
        mind = self.judging()
        if (quick := getattr(mind, "quick", None)) is not None:
            quick.happened.note(who, what, self.clock() - mind.began, picture=picture)

    def _tell_time(self, now):
        """The voice and its backend have no clock. They get the time every five minutes while nobody speaks, and when somebody does and the last one is
        over a minute old, so that it is there before the question ends. The first time and after a compaction they get all of it."""
        talks = now - self._last_sent_voice < .3
        if not talks and (not self.silent or now - self._started_at < HELLO_S):
            return
        shown, first = wall(), self._told_time is None
        seen = shown.replace(tzinfo=None)  # as people read it, so one that was put forward or back is news at once
        if first or abs((seen - self._told_time).total_seconds()) > (TALK_CLOCK_S if talks else CLOCK_S):
            self._orient("clock", f"[APP NOTES] The clock says {exact(shown)}. Loopy has been awake since {short(self.supervisor.woke_at)}." if first else
                         encode({"clock": short(shown)}), now)
            self._told_time = seen

    def _check_history(self):
        if self._context_refresh_requested or (self._history_valid and not self._history_valid()):
            raise ProviderFault(f"{self.transport_name}_history_invalidated")

    def _current(self):
        return (self.ready and self._history_activation.is_set() and not self.rollover_requested
                and self._provider_epoch == self.supervisor.snapshot.scope.epoch
                and self.supervisor.is_current(self.supervisor.snapshot.scope))

    def _snapshot(self):
        peeks = self.chest is not None and self.chest.secret  # there may be a mirror
        frame = self.observations.voice_snapshot(max_age=self.config.camera_max_age) if self._current() and not peeks else None
        return self.reminder.frame(frame, self.clock()) if self.reminder else frame

    def _frame(self, frame, *, view=None):
        if self.view:
            self.view.sent(frame, view)
        if self.reminder and self.reminder.is_card(frame):
            return  # no view of the room, and nobody is to write it down as one
        if self.lookout is not None:
            self._given.append((self.clock(), frame))
            self.lookout.shown(frame)
            if frame.context and frame.sequence != self._captioned and not getattr(self._ws, "congested", False):
                self._append("thinking", encode({"camera": "The picture you have now was taken " + frame.context}))
                self._note("eyes", "take a picture " + frame.context, picture=frame.sequence)
                self._captioned = frame.sequence
        self.media_status["camera_source_size"] = frame.source_size
        self.metrics["video_frames"] += 1
        self._source("delivered_frame", frame=frame, data=frame.jpeg, mime_type="image/jpeg", view=view)

    def _pull(self, size):
        if not self._current():
            return b""
        # Unlike a WebSocket, a paced WebRTC track cannot drain pre-roll any
        # faster than the microphone produces it. Recover time inside sustained
        # quiet using overlap-add, preserving the edges on either side of speech.
        # Every packet still passes the FIFO and sequence accounting below.
        data, room = self._read_pcm(size), self._room()
        if size == 640 and _quiet_frame(data, room):
            self._quiet_run += 1
            follow = None
            while (self._quiet_run > 3 and not self.tail and self._input_bytes >= 5120
                   and len(self._input) >= 4 and all(
                       self._input[i].sequence == self.tail_sequence + i + 1 and _quiet_frame(self._input[i].pcm, room)
                       for i in range(4))):
                follow = self._read_pcm(size)
                self._quiet_compacted += 1
            if follow:
                data = ((1 - _FADE) * np.frombuffer(data, '<i2')
                        + _FADE * np.frombuffer(follow, '<i2')).round().astype('<i2').tobytes()
        else:
            self._quiet_run = 0
        if data and self._voiced(data):
            self._last_sent_voice = self.clock()
        return data

    def offer_audio(self, pcm, *, captured_at=None):
        taken = super().offer_audio(pcm, captured_at=captured_at)
        if self._first is not None and self._first.tune is not None:
            self._first.tune.hear(getattr(pcm, "pcm", pcm), getattr(pcm, "captured_at", captured_at))
        if taken and len(pcm := getattr(pcm, "pcm", pcm)) == 640:
            self._lately.append(_level(pcm)[0])
            if len(self._lately) == 5:
                self._tenths.append(sum(self._lately) / 5)
                self._lately.clear()
        return taken

    def _room(self):
        """How loud the room is by itself: the quietest tenth of the last four seconds, in which everybody draws a breath. The microphone array turns itself
        up while nobody speaks, some 25 dB, and only a voice brings it down. So after a wake the empty room can be ten times as loud as later."""
        return min(self._tenths) if len(self._tenths) >= 10 else 0.

    def _read_pcm(self, size):
        data = bytearray()
        while len(data) < size and (self.tail or self._input):
            if not self.tail:
                item = self._input.popleft()
                self.tail, self.tail_sequence = item.pcm, item.sequence
            count = min(len(self.tail), size - len(data))
            data.extend(self.tail[:count])
            self.tail = self.tail[count:]
            self._input_bytes -= count
            if not self.tail:
                if self.last_audio_sequence_sent and self.tail_sequence != self.last_audio_sequence_sent + 1:
                    self.metrics["mic_sequence_gaps"] = self.metrics.get("mic_sequence_gaps", 0) + 1
                self.last_audio_sequence_sent = self.tail_sequence
        return bytes(data)

    def _revoke_pcm(self):
        super()._revoke_pcm()
        if self._first is not None:
            self._first.revoked()

    def interrupt(self):
        if not self._current():
            return Receipt(False, "not_current", self.supervisor.snapshot.scope)
        receipt = self.supervisor.interrupt()
        if receipt.accepted:
            self.rollover_requested = True
            self._revoke_pcm()
            self._observe("interrupted")
        return receipt

    def request_context_refresh(self):
        self._last_save = self._pending_save = None
        self._known_reports.clear()
        super().request_context_refresh()
        if self.ready and not self.rollover_requested:
            self.interrupt()

    def _workers(self):
        return ((f"{self.transport_name}-events", self._events), (f"{self.transport_name}-incoming-media", self._audio),
                (f"{self.transport_name}-playback", self._drain_pcm), (f"{self.transport_name}-local-updates", self._updates))

    async def run(self):
        try:
            await super().run()
        except ProviderFault:
            failure = getattr(self._ws, "failure", None)
            if failure and not self._closing and not self.rollover_requested:
                self._abort(failure, recoverable=True)
            raise

    async def _audio(self):
        async for pcm in self._ws.audio():
            if self._current() and self._correction_end_ms is None:
                # WebRTC carries silence outside replies. Admit natural phrase pauses.
                peak = np.max(np.abs(np.frombuffer(pcm, "<i2").astype(np.int32)), initial=0)
                if not self._has_floor(pcm, peak):
                    continue
                pieces = (pcm,) if self._first is None else self._first.take(pcm, peak)
                if pieces and (peak > 16 or pieces[0] is not pcm):  # the latter is from a reply that has waited, and goes on when nothing more comes
                    self._last_remote_voice = self.clock()
                    if self.interaction_status == "IDLE":
                        self.interaction_status = "IN_PROGRESS"
                        self.supervisor.note_speaking(self.supervisor.snapshot.scope, Source.PRIMARY, True)
                for piece in pieces if self.clock() - self._last_remote_voice < .25 else ():
                    self._queue_pcm(piece, self.supervisor.snapshot.scope)
                    self.metrics["audio_received_bytes"] += len(piece)

    def _begins(self, now):
        """A reply begins, or goes on after a pause. May it be heard? A sentence that people have heard the beginning of is finished, whoever talks."""
        paused = now - self._replied_at
        if paused > PAUSE_S and not (self._floor and paused < BREATH_S and not SAID_OUT.search(self._reply)):
            self._began_at, self._reply = now, ""
            self._floor, self._asked_at, self._stash = self._may_speak(now), now, []
            if self._floor is False:
                self._keep_back()
        self._replied_at = now

    def _ours(self, begin, end):
        """Whether anything said between two moments of the connection's clock may have been meant for Loopy."""
        mind = self.judging()
        if mind is None or self._started_at is None:
            return True
        return mind.ours(*(self._started_at + ms / 1000 - self.caption_lag_s for ms in (begin, end)))

    def _for_her(self, begin, end):
        """How much speaks for it, in points, that anything said between two moments of the connection's clock was for Loopy."""
        return self.judging().most(*(self._started_at + ms / 1000 - self.caption_lag_s for ms in (begin, end)))

    def _may_speak(self, now, waited=False):
        """The more of its replies in a row nobody has heard, the plainer it has to be that others were meant."""
        mind = self.judging()
        if mind is None or now < self._due:
            return True
        return mind.floor(now, self._moved_at, waited, self._kept_was if self._goes_on(mind) else self._kept)

    def _goes_on(self, mind):
        """Whether what it says now is still about the line to which its last reply was kept back, and not the next one."""
        line = mind.meant()
        return line is not None and line[0] < self._kept_line + 1

    def _has_floor(self, pcm, peak):
        """Whether this piece of the voice goes on to the loudspeaker. With one person there it always does, and at once. In company the
        beginning of a reply waits until it is known whom the words before it were for, and is dropped if they were not for Loopy.
        ``playback_reserve_ms`` hides most of that wait, because words are known before the sound would have been heard."""
        now = self.clock()
        if peak > 16:
            self._begins(now)
        if self._floor is None:
            self._floor = self._may_speak(now, waited=now - self._asked_at > WORDS_S)
            if self._floor is None:
                self._stash.append(pcm)
                return False
            if self._floor is False:
                self._keep_back()
        if self._floor is False:
            if peak > 16 and now - self._asked_at > PAUSE_S and self._may_speak(now) and self._called_since(self._asked_at):
                self._floor = True  # somebody has spoken to it meanwhile, and it answers without a pause
            return self._floor
        self._floor = True
        if peak > 16:
            self._kept, self._kept_line = 0, -float("inf")
        for waiting in self._stash:
            for piece in (waiting,) if self._first is None else self._first.take(waiting, np.max(np.abs(np.frombuffer(waiting, "<i2").astype(np.int32)), initial=0)):
                self._last_remote_voice = now
                self._queue_pcm(piece, self.supervisor.snapshot.scope)
        self._stash = []
        return True

    def _hush(self, now):
        """Somebody who means Loopy speaks over it, and GPT-Live, which mostly yields by itself, goes on. Then the app stops it in the
        middle of the word. A movement that was asked for goes on."""
        mind = self.judging()
        if mind is None or now - self._last_remote_voice > .25:
            return
        line, cap = mind.breaks_in(now), self.captions.get("user") or self.functions.turn
        if line is None or cap is None or line == self._broke_in or self._began_at > line:
            return
        self._broke_in = line
        LOG.info("Somebody speaks to Loopy, so its voice stops")
        effect = self._speech_effect
        self._revoke_pcm()
        if effect is not None:
            self.supervisor.revoke_effect(effect.id)
        self._drop_reply(cap)

    def _called_since(self, t):
        mind = self.judging()
        line = mind and mind.meant()
        return bool(line) and line[1] == "loopy" and line[0] > t - WORDS_S

    def _called_until(self, t):
        """However long ago they began."""
        mind = self.judging()
        line = mind and mind.meant()
        return bool(line) and line[1] == "loopy" and line[4] > t

    def _was_for_it(self, now):
        """The words of a line may turn out to be for Loopy after all, when a reply to them has been kept back. Then it may give it."""
        if self._kept_at is None or now - self._kept_at > REACTS_S:
            self._kept_at = None
        elif self._called_until(self._kept_at - LINE_S) and self._may_speak(now) and self._floor is False and now - self._replied_at > PAUSE_S:
            self._kept_at, cap = None, self.captions.get("user") or self.functions.turn
            if cap is not None:
                self._unheard = None  # or it would give its answer once more when it is told of that, too
                self._bring_up(f"That was for you after all: “{cap.text.strip()[-200:]}” Nobody has heard your answer. Answer what was said to you now.")

    def _is_shown(self, now):
        """The voice takes most of what people say near it for theirs. While somebody shows her to others that is wrong, and it is told so once,
        and once more when that is over."""
        mind = self.judging()
        if mind is None:
            return
        if mind.shown(now):
            self._shown_at = now
            if not self._told_shown:
                LOG.info("Loopy is being shown to people")
                self._told_shown = True
                self._append("instructions", ON_SHOW)
        elif self._told_shown and now - self._shown_at > SHOW_OVER_S:
            LOG.info("The showing of Loopy is over")
            self._told_shown = False
            self._append("instructions", SHOW_OVER)

    def _was_missed(self, now):
        """The voice goes by the sound alone, and when people also talk with each other it takes one question in twenty for theirs and says nothing.
        The app sees whom somebody looks at, and asks for the answer, once."""
        mind = self.judging()
        if mind is None:
            return
        if (asked := mind.question(now)) is not None and asked > self._asked:  # and that stays so, whatever is found out later about the lines before it
            self._asked, self._missed = asked, self._missed or asked > self._asked + 1
        if not self._missed or now - self._asked < MISSED_S or not self.silent:
            return
        self._missed, asked, cap, line = False, self._asked, self.functions.turn, mind.meant()
        if self._replied_at > asked or line and line[4] > asked + 1 or any(r.created > asked - LINE_S for r in self.functions.requests.values()):
            return  # it has answered, or asked the backend, or somebody has gone on
        if cap is not None and self._may_speak(now) and not gpt_tools.ASKS.search(gpt_tools.spoken(cap.text)):  # which ``_remind`` sees to
            LOG.info("A question for Loopy has no answer, so the voice is asked for it")
            self._bring_up(f"Somebody turned to you with this, and you have said nothing: “{cap.text.strip()[-200:]}” If the end of it was for you, "
                           "answer that now. If it was for somebody else, stay quiet.")

    def _unheard_note(self, content):
        self.correct(content)

    def _tell_unheard(self, now):
        """The model believes that it has said what was kept back. So it is told which words nobody has heard, once, when it has come to their end."""
        if self._unheard is not None and (self._floor is not False or now - self._replied_at > UNHEARD_S):
            self._unheard_note(UNHEARD.format(" ".join(self._unheard.split())[-300:] or "…"))
            self._unheard = None

    def _keep_back(self):
        """What it says now is for nobody."""
        now, mind = self.clock(), self.judging()
        again, self._stash, self._kept_at = mind is not None and self._goes_on(mind), [], now
        began, kind, *_ = (mind and mind.meant()) or (now, "")
        if not again:
            self._kept_was, self._kept_line = self._kept, began
        self._kept = self._kept_was + (kind not in NOT_OURS)  # or beside a call that is plainly for others she would cut in every third time
        self.metrics["kept_back"] = self.metrics.get("kept_back", 0) + 1
        self.media_status["kept_back"] = self.metrics["kept_back"]
        LOG.info("That was not meant for Loopy, so the voice stays silent")
        self._unheard = f"{self._unheard or ''} {self._reply}"
        if reply := self.captions.pop("model", None):
            self._source("transcript_final", role="model", utterance=reply.ident, status="interrupted")
            self._utterance_number += 1

    async def _admit_pcm(self, packet):
        # A simultaneous request can receive the whole word before the input
        # caption settles. Buffer its first packet in the normal revocable
        # queue. Wait only for the text boundary, never for movement or a
        # sensor threshold. Ordinary speech and ongoing replies go straight out.
        cap = self.captions.get("user")
        if (cap and cap.reserved_turn == packet.utterance and self._admitted_utterance != packet.utterance
                and cap.paired):
            start = self.clock()
            try:
                await asyncio.wait_for(cap.settled.wait(), 1.25)
            except TimeoutError:
                pass
            self.metrics["paired_speech_wait_s"] = round(self.clock() - start, 3)
            if not self._current() or not self.supervisor.permits(packet.effect):
                return False
        return await super()._admit_pcm(packet)

    # Semantic operations shared by both transports. Delivery and actor admission
    # remain separate. In particular the speaker need not accept an invitation.
    def tell(self, text, *, provenance=None):
        return self._append("thinking", text, provenance=provenance)

    def invite(self, text, *, provenance=None):
        return self._append("commentary", text, provenance=provenance)

    def correct(self, text):
        return self._append("instructions", text)

    def retract(self, prefix):
        self.invalidate_context_prefix(prefix)

    def refresh(self):
        self.request_context_refresh()

    def _bring_up(self, content):
        """Tell the voice of something that somebody waits for."""
        if self.will is not None:
            self.will.brought_up(self.clock())
        self.correct(content)

    def offer_movement(self, event, expiry):
        """Silent, correlated writer events. No synthesized speech or gesture callback."""
        if event.get("source") != "autonomous":  # what an ear does by itself carries out nothing
            self._note("body", " ".join(str(x) for x in (dict(start="begins", end="has done").get(event.get("phase"), "broke off"), event.get("movement"), event.get("observation"), event.get("reason")) if x))
            if self.clock() - self._own_look < OWN_LOOK_S or self.deep is not None and self.deep.away:
                return True  # nobody has asked for it, and what is pushed to her makes her talk
        if self.functions.patient and event["source"] == "autonomous" and event["phase"] == "end":
            return True  # that an ear came back is no news, and the backend reads every update again with each request
        return self.enqueue_context(encode(event), response=False, expires_at=expiry,
                                    provenance="movement:" + event["phase"])

    def _orient(self, key, text, now, baseline=None):
        stamp = (text, baseline.revision if baseline else None)
        if self._orientation_sent.get(key) == stamp or len(text.encode()) > APPEND_BYTES:
            return
        if any(item[0] == key for item in self._orientation_pending.values()):
            return
        ident = self.tell(text)
        self._orientation_pending[ident] = (key, stamp, baseline, now)
        self.media_status["orientation_sent"] = self.media_status.get("orientation_sent", 0) + 1

    def _orientation_result(self, ident, acknowledged, *, written=False):
        pending = self._orientation_pending.pop(ident, None)
        if pending is None:
            return False
        key, stamp, baseline, sent_at = pending
        field = "orientation_written" if written else "orientation_acknowledged" if acknowledged else "orientation_failed"
        self.media_status[field] = self.media_status.get(field, 0) + 1
        if (acknowledged or written) and not self._context_refresh_requested:
            self._orientation_sent[key] = stamp
            if key == "memory":
                self._known_reports.extend(json.loads(stamp[0])["newly_available_saved_reports"])
                self._known_reports = self._known_reports[-12:]
            if baseline is not None:
                self._orientation_baseline = baseline
            if acknowledged:
                self._observe("context_ack", provenance="orientation:" + key)
        elif key.startswith(("keepsake", "room", "memory")):
            self._next_notes = self.clock() + 10  # and then once more
        return True

    def _sync_orientation(self, now):
        if self._context_refresh_requested or getattr(self._ws, "congested", False):
            return
        for ident, (_, _, _, sent_at) in tuple(self._orientation_pending.items()):
            if now - sent_at > 8:
                self._orientation_result(ident, False)
        if self.functions.patient:
            self._tell_time(now)
            speaks, before = (mind.speaker(now) if (mind := self.judging()) is not None else ""), self._orientation_sent.get("speaker", ("",))[0]
            if speaks and speaks.partition(" speaking")[0] not in before:  # that the same one has gone out of her view meanwhile is no news
                self._orient("speaker", f"[APP NOTES] {speaks}", now)
            elif before and not speaks and mind is not None and not mind.in_company(now):  # and once the other one has long gone nobody is told it again
                self._orientation_sent.pop("speaker")
                getattr(self._ws, "with_one", lambda: None)()
            if looks := mind.promised(now) if mind is not None else "":
                self._orient("looks", f"[APP NOTES] {looks}", now)
        if self.body_context and now >= self._next_sensors:
            self._next_sensors = now + .75
            diarization = self.observations.diarization
            voices = diarization.recent() if diarization and not self.functions.patient and not getattr(self.outputs, "speech_audible", False) else None
            controls = self.body_context(now)
            text = sensor_report(controls, voices)
            previous = self._orientation_sent.get("sensors")
            # Immediately withdraw a lost target or acknowledge a new one.
            # Brief face/voice flicker doesn't merit another Live update.
            if (not previous or self._last_sensor_candidate == text
                    or json.loads(previous[0])["local"].get("target") != json.loads(text)["local"].get("target")):
                self._orient("sensors", text, now)
            self._last_sensor_candidate = text
        if self._situation and now >= self._next_notebook:
            self._next_notebook = now + 1.5
            view = self._situation()
            if self._memory_enabled:
                saved = saved_selection(view.data().get("memory", {}), self._zone)
                if update := memory_update(saved, self._known_reports):
                    self._orient("memory", update, now)
            text, snapshot = notebook(view)
            if snapshot.data()["occupation"] or "notebook" in self._orientation_sent:
                self._orient("notebook", text, now, snapshot)
        if self.reminder and now >= self._next_notes:
            self._next_notes = now + .5
            for key, text in self.reminder.news(now, self.silent).items():
                if not key.startswith(("room", "memory")) or self._told_time is not None:  # one is full of times of day, and she would greet people by them, and by what they did last with the other
                    self._orient(key, text, now)

    def _delta(self, role, value):
        scope = self.supervisor.snapshot.scope
        # Event IDs identify packets. The ordered media interval also fences
        # a reissued caption after its original command has already settled.
        if value["end_ms"] <= self.settled_end.get(role, -1):
            self.metrics["late_transcript_deltas"] = self.metrics.get("late_transcript_deltas", 0) + 1
            return
        if role == "model" and self._correction_end_ms is not None:
            if value["start_ms"] < self._correction_end_ms:
                return
            self._correction_end_ms = None
        if role == "model" and value["delta"].strip():
            self._begins(self.clock())
        if role == "model":
            self._reply += value["delta"]
            if self._floor is False:
                self._unheard = f"{self._unheard or ''}{value['delta']}"
                return  # nobody hears it, so it has not been said
            if self._first is not None and self._first.swallows(value, self.clock()):
                return
        cap = self.captions.get(role)
        if cap is None and role == "user" and self.functions.patient and not value["delta"].strip():
            return  # a space that comes after a sentence is no new one, and takes nothing back
        if cap is None:
            if role == "user":
                self._user_number += 1
                self._decided_user = None
                ident = f"{scope.epoch}:{scope.revision}:u:{self._user_number}"
                self._user_utterance = ident
                # A delayed acknowledgement during this utterance must not
                # turn speech already in progress into a valid confirmation.
                if self._rollup_confirmation:
                    _, previous, _, key, _ = self._rollup_confirmation
                    if self._user_number != previous + 1 or self.context_deliveries.get(key) != "acknowledged":
                        self._rollup_confirmation = None
                # New speech withdraws the opportunity to answer. A write
                # already handed off may finish, but must never be replayed.
                for task, name in self._lookups.items():
                    if name not in ("memstore_record", "rollup_change"):
                        task.cancel()
            else:
                ident = f"{scope.epoch}:{scope.revision}:a:{self._utterance_number}"
            cap = self.captions[role] = Caption(scope, ident, value["start_ms"], value["end_ms"], self.clock())
            if role == "user":
                self.functions.user(cap)
            else:
                self._spoke_from = cap.start
        cap.at, cap.end = self.clock(), max(cap.end, value["end_ms"])
        cap.start = min(cap.start, value["start_ms"])
        cap.intervals.append((value["start_ms"], value["end_ms"]))
        cap.pieces.append((value["start_ms"], value["delta"]))
        cap.told.append(cap.at)
        text = cap.text + value["delta"]
        cap.truncated |= len(text) > 8192
        cap.text = text[:8192]
        if role == "model":
            self._note_question(value)
        self._source("transcript_delta", role=role, text=value["delta"], utterance=cap.ident,
                     start_ms=value["start_ms"], end_ms=value["end_ms"])
        if role == "user":
            if self._on_text:
                self._on_text("user", value["delta"])
        if role == "model" and self.playback_words:
            self.playback_words(cap.ident, cap.text)
        self._publish(role, cap, provisional=True)

    def _reserve_accent(self, cap, request):
        if cap.reserved_turn or not request or request[0] != "direct_body":
            return
        gesture = request[1].get("movement")
        if gesture not in ("nod", "shake"):
            return
        cap.paired = request[1].get("paired", False)
        # A previous reply can still be waiting for its quiet interval
        # when the next command arrives. Its audio cannot answer that
        # command. Reserve the next reply even before this one settles.
        number = self._utterance_number
        previous = self.captions.get("model")
        if previous is not None and previous.end <= cap.start:
            number += 1
        cap.reserved_turn = f"{cap.scope.epoch}:{cap.scope.revision}:a:{number}"
        if self.mark:
            self.mark(cap.reserved_turn, 0, gesture)

    def enqueue_context(self, text, **options):
        if not isinstance(text, str):
            return False
        if options.get("provenance", "").startswith("memory_receipt:"):
            try:
                outcome = json.loads(text)
            except ValueError:
                outcome = None
            if isinstance(outcome, dict) and "operation" in outcome:
                if (self._pending_save and outcome["operation"] == "memory_add"
                        and self._pending_save == outcome.get("request_id")
                        and options["provenance"] == "memory_receipt:" + self._pending_save):
                    self._pending_save = None
                    record = outcome.get("record") or {}
                    if (outcome.get("committed") is True and outcome.get("status") == "committed"
                            and isinstance(record.get("id"), str) and record["id"]):
                        self._last_save = (record["id"], self.clock())
                text = memory_receipt(outcome, self._zone)
        if len(text.encode()) > APPEND_BYTES:
            if (len(text.encode()) > self.config.max_context_bytes
                    or not options.get("provenance", "").startswith(("activity:", "cognition:", "development:"))
                    or not evidence_parts(text)):
                return False
        accepted = super().enqueue_context(text, **options)
        if accepted and options.get("response"):
            self._due = max(self._due, self.clock() + DUE_S)
        if accepted:
            self._observe("context_enqueued", provenance=options.get("provenance", "host"),
                          expires_at=options.get("expires_at"))
        return accepted

    def _publish(self, role, cap, *, provisional, claimed=False, status="complete"):
        fields = dict(text=cap.text, event_utterance=cap.ident, provisional=provisional,
                      start_ms=cap.start, end_ms=cap.end,
                      status="truncated" if cap.truncated else status)
        if role == "user":
            said = None if self._started_at is None else tuple(self._started_at + ms / 1000 - self.caption_lag_s + wider for ms, wider in ((cap.start, -.5), (cap.end, .3)))
            if not self.caption_lag_s and self._started_at is not None and cap.intervals:
                fields["mic_interval"] = tuple(self._started_at + ms / 1000 for ms in cap.intervals[-1])
            self._observe("user_text", user_id=self._user_number, user_utterance=cap.ident,
                          body_claimed=claimed, tool_routed=True, said=said, **fields)
        else:
            self._observe("assistant_text", holding=False, **fields)

    def _settle(self, role, cap):
        del self.captions[role]
        cap.settled.set()
        self.settled_end[role] = cap.end
        self._source("transcript_final", role=role, utterance=cap.ident,
                     status="truncated" if cap.truncated else "complete")
        if role == "model":
            if self.will is not None:
                self.will.said(cap.start, cap.end, cap.text)
            self._publish(role, cap, provisional=False)
            if self._on_text:
                self._on_text("assistant", cap.text)
            self._observe("turn_end", event_utterance=cap.ident)
            self._utterance_number += 1
            self._reply_finished = True
            return
        cap.speakers = self._speakers()
        self._decided_user = cap.ident
        if self.will is not None:
            self.will.heard(cap)
        self._place_answers(cap)
        self._publish(role, cap, provisional=False, claimed=True)
        asks = [m.end() - 1 for m in gpt_tools.ASKS.finditer(gpt_tools.spoken(cap.text))] if self.functions.patient else ()
        # What the body obeys by itself, as "dance for us", needs nobody to bring it up.
        if asks and not found(cap.text)[0] and not any(r.offset > cap.start and r.called for r in self.functions.requests.values()):
            asked = asks[-1]
            starts = itertools.accumulate((len(words) for _, words in cap.pieces), initial=0)
            heard = max((at for (at, _), n in zip(cap.pieces, starts, strict=False) if n <= asked), default=cap.start)
            if self.functions.ours(heard - 300, heard + 300):
                self._waiting = cap, self.clock() + REACTS_S, heard

    def _note_question(self, value):
        """It goes by the words alone, because a caption may be over before the question mark comes."""
        self._saying = [v for v in self._saying if value["start_ms"] - self._saying[-1]["end_ms"] < 1500] + [value]
        if BIDS.search("".join(v["delta"] for v in self._saying)):
            self._bade = self.clock()
        *whole, rest = SENTENCE.split("".join(v["delta"] for v in self._saying))
        for sentence in filter(POSED.search, whole):
            self._posed.append((sentence.strip(), self._saying[0]["start_ms"], self.clock()))
        if whole:
            self._saying = [dict(value, delta=rest)] if rest.strip() else []

    def _place_answers(self, cap):
        """In a game of questions a short answer may come when the next question is already on its way to the loudspeaker. The voice takes it for the answer
        to that one, so it is told to which one it belongs."""
        if not self.functions.patient or len(cap.text.split()) > 8:
            return
        for n, (told, (began, words)) in enumerate(zip(cap.told, cap.pieces, strict=True)):
            if not ANSWER.match(words.lstrip(" .,!")):
                continue
            heard = [question for question, _, at in self._posed if at + ANSWERS_S <= told]
            early = [question for question, since, at in self._posed if at + ANSWERS_S > told and since < began - ON_ITS_WAY_MS]
            if heard and early and early[0] != heard[-1]:
                answer = "".join(words for _, words in cap.pieces[n:]).strip(" .,")
                self._append("thinking", f"Their “{answer}” was said before they could hear “{early[0]}” It answers “{heard[-1]}” “{early[0]}” has no answer yet.")

    def _speakers(self):
        return self.observations.diarization.recent() if self.observations.diarization is not None else None

    def _remind(self, now):
        """Now and then GPT-Live hears a request and neither answers nor passes it on, or the backend finds nothing in it.
        It gets the words once more, and judges whether they were for it."""
        if self._waiting is None or now < self._waiting[1] or not self.silent:
            return
        cap, _, heard = self._waiting
        if self._quick is not None and self._moved_at > cap.at - REACTS_S:
            self._waiting = None  # the body has done it, and nobody had to bring it up
            return
        passed = [r for r in self.functions.requests.values() if r.offset > heard]
        if any(not r.called and not r.finished for r in passed):
            return  # the backend is still thinking
        self._waiting = None
        before, words, _ = self.functions.since(cap, heard)
        if self._spoke_from > heard or any(r.called for r in passed) or gpt_tools.takes_back(before, words):
            return  # it has answered, and not only what was said before, or they do not want it any more
        LOG.info("Nothing has come of a request, so the voice is asked about it")
        self._bring_up(f"Nothing has come of this yet: “{cap.text.strip()[-300:]}” If it was said to you, do it now or say why not. "
                       "If it was not, stay quiet.")

    def good_night(self):
        """Whether her own good night is still to come or being said, once somebody has sent her to bed, for the host to wait for. The helper and the words are quicker than her
        voice, which begins some 2.7 s after theirs. Sent to bed in the same breath as the good night she would be gone before a word of it."""
        cap, now, hers = self.functions.turn, self.clock(), self._last_remote_voice
        if cap is None or not self.functions.patient or now - cap.at > BIDS_S + BIDDING_S:
            return False
        if hers > min(cap.at, max(self._last_sent_voice, cap.at - TOLD_LATE_S)):  # their words are written down up to two seconds after they were said
            return now - hers < BED_S / 2 or self.outputs.speech_pending or getattr(self.outputs, "speech_audible", False)
        return now - cap.at < BIDS_S and not (now - self._bade < NIGHT_S and hers > self._bade - 1)  # or she has said it already, and it has been heard

    def wanted_up(self):
        """Whether somebody has changed their mind since they sent her to bed, while she was saying good night: "No, wait, stay up." She must not lie down in the middle of that."""
        cap = self.functions.turn
        if cap is None or self._bed is None or cap.start < self._bed.start or not self.functions.ours(cap.start - 300, cap.end + 300):
            return False
        since = cap.text[self._bed_said:] if cap is self._bed else cap.text  # it may be written down as one line with the order
        return bool(STAYS_UP.search(since)) or bool({"hold", "stop"} & {*found(since)[0]})

    def _goes_to_bed(self, now):
        """Somebody sends her to bed by name, or after a good night with nobody else there. She goes by the words, like a stop, because the voice and the
        helper take seconds over it. Anything that is not as plain as that is still for them: in company "now go to bed" is
        for somebody else as often as for her."""
        cap = self.functions.turn
        if not self.functions.patient or cap is None or cap is self._bed or not BED_S <= now - cap.at < LINE_S / 2:
            return
        if now - self._last_sent_voice < BED_S or "runtime_sleep" not in self.functions.validators or "runtime_sleep" in self.functions.used:
            return  # somebody is still talking, or she has been told already
        rests = [n for n, (a, b) in enumerate(itertools.pairwise(cap.pieces), 1) if b[0] - a[0] > 1000]  # a turn goes on over a pause, and only the end of it counts
        before, words = ("".join(w for _, w in part) for part in (cap.pieces[:rests[-1] if rests else 0], cap.pieces[rests[-1] if rests else 0:]))
        before = before or next((c.text for c in reversed(self.functions.turns) if c is not cap and 0 <= cap.start - c.end < 1000 * BREATH_S), "")  # "Please don't", and a caption later "go to bed"
        speakers = cap.speakers if cap.settled.is_set() else self._speakers()
        if speakers and len({s.speaker for s in speakers.spans}) > 1:
            return  # one calls her, and the other sends somebody else to bed
        if not (how := to_bed(words, before)) or not self.supervisor.is_current(cap.scope) or not self.functions.ours(cap.start - 300, cap.end + 300):
            return
        if how != "named":
            mind, night = self.judging(), how == "night" or any(says_good_night(c.text) for c in self.functions.turns if now - c.at < NIGHT_S)
            if not night or mind is None or self._started_at is None or not mind.alone(*(self._started_at + ms / 1000 - self.caption_lag_s for ms in (cap.start - 300, cap.end + 300))):
                return
        self._bed, self._bed_said = cap, len(cap.text)
        self.functions.used.add("runtime_sleep")
        result = self._tool_result(_Call(f"bed-{uuid4().hex}", "runtime_sleep", {}, cap.scope))
        LOG.info("Tool runtime_sleep by the words: %s, %.1f s after the last of them", result.get("reason"), now - cap.at)
        self._source("tool_outcome", utterance=cap.ident, name="runtime_sleep", response=result)
        if result.get("result"):  # her hat is still on
            self._bring_up(result["result"])

    def _reply_function(self, item, **result):
        self._log_call(item, result)
        if "answered" in item:  # it was told to wait for the movement before it, and only hears more if nothing came of it
            if not result.get("accepted") and "own" not in item:
                self._append("thinking", encode(dict(kind="not_done", asked=item["answered"], **result)))
            return
        self._function_result(item, result)
        self.media_status.update(last_tool=item.get("name"), last_tool_status=result.get("status"), last_tool_reason=result.get("reason"),
                                 function_calls=len(self.functions.calls))

    def _log_call(self, item, result):
        """What became of a call and why. The words of a movement are nobody's secret, those of a note may be."""
        asked = self.functions.turn
        since = f", {self.clock() - asked.at:.1f} s after the last word" if asked else ""
        about = " " + str(item.get("arguments"))[:200] if item.get("name") in gpt_tools.BODY else ""
        why = "" if result.get("accepted") else str(result.get("result") or result.get("reason") or "")
        why = why if item.get("name") in gpt_tools.BODY else re.sub(r"“.*”", "“..”", why, flags=re.S)  # what was said meanwhile stands there for her helper
        LOG.info("Tool %s%s: %s%s%s", item.get("name"), about, result.get("status"), since, f". {why}" if why else "")

    def _run_functions(self, now):
        self.functions.voiced = self._last_sent_voice
        for item, cap, request in self.functions.ready(now, self.supervisor.is_current):
            if not cap or not self._lookup_current(cap):
                self._reply_function(item, accepted=False, status="superseded", **({"reason": item["problem"]} if "problem" in item else {}))
                continue
            if not request:
                self._reply_function(item, accepted=False, status="invalid_or_unavailable",
                                     **({"reason": item["problem"]} if "problem" in item else {}))
                continue
            if self.functions.patient and self._looked(request, item):
                self._reply_function(item, accepted=False, status="already_handled", reason="The body has looked there by itself. Nothing is open.")
                continue
            if self.functions.patient and request[0] in gpt_tools.MOVES:
                self._move(cap, request, item, now)
                continue
            speakers = cap.speakers if cap.settled.is_set() else self._speakers()
            if (speakers and len({s.speaker for s in speakers.spans}) > 1
                    and request[0] not in gpt_tools.OUTLASTS | gpt_tools.LOOKS_UP and not _incidental_voice(speakers, request)):
                self._reply_function(item, accepted=False, status="multiple_voices")
                continue
            name, args = request
            group = "motion" if name in ("direct_body", "face_tilt", "find_object") else name
            if group in self.functions.used - gpt_tools.OUTLASTS - gpt_tools.LOOKS_UP or "runtime_sleep" in self.functions.used:
                self._reply_function(item, accepted=False, status="already_handled")
                continue
            self.functions.used.add(group)
            if name in ("background_task", "revise_task", "recall_memory") and not self.coordination_ready():
                if self._awaiting_coordination:
                    self._reply_function(item, accepted=False, status="busy")
                else:
                    self._awaiting_coordination = (cap, request, item, now + 4)
                continue
            self._dispatch(cap, request, item)

    def _busy(self, now):
        return self.body_context is None or self.body_context(now).get("body") in BUSY

    def _move(self, cap, request, item, now):
        """A movement for a body that composes. It is no matter who else spoke. One request may have several, one after the other."""
        same = json.dumps([request[0], {k: v for k, v in request[1].items() if k != "correction"}], sort_keys=True)
        if self._moved and (self._moved[0] != cap.ident or self.functions.asked_anew(cap, self._moved[1], item["of"], same in self._moved)):
            self._moved = []
            self._give_up("Something else was asked for before its turn came.")
        still = gpt_tools.holds_still(request) and not ("perform" in request[1] and self._moved and item["of"] == self._moved[1])  # "look left, and then be still" is one request
        if still:
            request = gpt_tools.as_a_hold(request, self.functions.news(cap, self.functions.requests[item["of"]])[1])
            self._give_up("Loopy was told to stop.")
        waits = self._moved and not still and not request[1].get("correction") and (self._next or self._busy(now))
        if same in self._moved or waits and (item["of"] != self._moved[1] or self.body_context is None):
            self._reply_function(item, accepted=False, status="already_handled",
                                 reason="A movement for the same request is still under way." if waits else "This very movement was begun for the same request already.")
            return
        if waits:
            self._reply_function(item, accepted=True, status="queued", result="It follows as soon as the movement before it is over.")
            item["answered"] = item.get("name")
            self._next.append((cap, request, item, now, self.functions.requests[item["of"]]))
        elif not self._dispatch(cap, request, item):
            return  # so it may be asked for once more
        self._moved = [cap.ident, item["of"], *self._moved[2:], same]

    def own_turn(self, request, words, number):
        """Something that she passes on for herself, in the place of somebody's turn."""
        scope = request.scope
        cap = Caption(scope, f"{scope.epoch}:{scope.revision}:w:{number}", request.offset, request.offset, self.clock(), hers=words, outlived=True)
        cap.settled.set()
        return cap

    def resumed_turn(self, words, hers=None):
        """A turn that was spoken on a connection that is gone."""
        cap = Caption(self.supervisor.snapshot.scope, f"resumed-{uuid4().hex}", 0, 0, self.clock(), text=words, hers=hers, resumed=True, outlived=True)
        cap.settled.set()
        return cap

    @property
    def _ponders(self):
        return self.deep is not None and self.deep.now is not None

    def _offer(self, now):
        """Now and then a quiet moment is hers."""
        if self.will is not None and not self._ponders and (self.hers is None or self.hers.free(now)) and (offer := self.will.offer(now)):
            if self.hers is not None:
                self.hers.begins(now, "a wish")
            LOG.info("A quiet moment is left to Loopy")
            self._due = max(self._due, now + DUE_S)
            self.invite(offer)

    def _give_up(self, why):
        while self._next:
            self._reply_function(self._next.popleft()[2], accepted=False, status="superseded", reason=why)

    def _go_on(self, now):
        """The next movement of a request begins when the one before it is over, unless somebody has said stop."""
        if not self._next:
            return
        cap, request, item, since, delegation = self._next[0]
        before, words, _ = self.functions.news(cap, delegation)
        cap.outlived = True
        if self.body_context(now).get("body") == "still requested" or not self._lookup_current(cap):
            self._give_up("Loopy was told to stop.")
        elif gpt_tools.takes_back(before, words):
            self._give_up(f"Somebody said meanwhile: “{words.strip()[-240:]}”. Ask for it again if it is still wanted.")
        elif now - since > FOLLOWS_S:
            self._give_up("The movement before it took too long.")
        elif not self._busy(now):
            self._next.popleft()
            self._dispatch(cap, request, item)

    def _resume_request(self, now):
        if self._awaiting_coordination is None:
            return
        cap, request, item, deadline = self._awaiting_coordination
        if not self._lookup_current(cap):
            self._reply_function(item, accepted=False, status="superseded")
        elif now >= deadline:
            self._reply_function(item, accepted=False, status="coordinator_unavailable")
        elif self.coordination_ready():
            self._dispatch(cap, request, item)
        else:
            return
        self._awaiting_coordination = None

    def _yield_to_correction(self, cap):
        self.supervisor.interrupt()
        self._revoke_pcm()
        self._observe("interrupted")
        self._drop_reply(cap)
        before, cap.scope = cap.scope, self.supervisor.snapshot.scope
        if self.functions.patient:
            self.functions.rescope(before, cap.scope)

    def _drop_reply(self, cap):
        """Nothing more of what the voice was saying when this turn began. What comes after it is heard."""
        self.interaction_status, self._reply = "IDLE", ""
        self._last_remote_voice = -float("inf")
        self._correction_end_ms = cap.end
        old_reply = self.captions.pop("model", None)
        if old_reply:
            self._source("transcript_final", role="model", utterance=old_reply.ident, status="interrupted")
            self._publish("model", old_reply, provisional=False, status="interrupted")
            self._utterance_number += 1
        self.correct("Yield immediately to the correction. Do not finish the superseded reply.")

    def _dispatch(self, cap, request, item):
        if request[0] == "runtime_sleep":
            self._bed, self._bed_said = cap, len(cap.text)
        name, args = request
        if self.chest is not None and (name == "chest" or (why := self.chest.forbids(name))):
            return self._reply_function(item, action=name, **(self.chest.wish(**args) if name == "chest" else dict(accepted=False, status="not_now", result=why)))
        if name == "background_task":
            args["task_id"] = f"research-{cap.scope.epoch}-{self._user_number}"
        elif name in ("revise_task", "cancel_task"):
            if not self.last_task:
                return self._reply_function(item, accepted=False, status="no_current_task")
            args["task_id"] = self.last_task
            if name == "revise_task":
                task = self.task_status(self.last_task)
                if not task or type(task.get("revision")) is not int:
                    return self._reply_function(item, accepted=False, status="revision_unavailable")
                args["expected_revision"] = task["revision"]
        elif name == "correct_memory":
            if not self._last_save or self.clock() - self._last_save[1] >= 120:
                return self._reply_function(item, accepted=False, status="no_recent_save")
            args["record_id"] = self._last_save[0]
        elif name == "face_tilt":
            face = self.face()
            if not face or not 0 <= self.clock() - face.seen <= .45:
                return self._reply_function(item, accepted=False, status="face_unavailable")
            name = "direct_body"
            args = dict(purpose="request", instruction=f"Look toward the selected face at yaw {face.yaw:.0f}, "
                        f"pitch {face.pitch:.0f} degrees and tilt your head.")
            if COMPOSES in self.capabilities.body_reactions:
                args["perform"] = dict(steps=[dict(skill="tilt", target="speaker", hold_s=1)])
        if name == "direct_body":
            if args.pop("correction", False):
                self._yield_to_correction(cap)
                cap.reserved_turn = None
            self._reserve_accent(cap, (name, args))
        paired = args.pop("paired", False) and bool(cap.reserved_turn)
        if name.startswith("memstore_") or name == "read_text":
            result = self._begin_lookup(cap, name, args)
        elif name == "find_object":
            result = self.object_tool(cap.ident, **args)
        elif name == "follow_person":
            follow = self.people_tool()
            result = follow(**args) if follow else dict(accepted=False, status="unavailable")
        elif name == "own_mind":
            return self._reply_function(item, action=name, accepted=True, status="found", **self._own_mind())
        elif name == "deep_thought":
            return self._reply_function(item, action=name, **self.deep.wish(self, cap, args["question"], args.get("see", False)))
        elif name == "keep_in_mind":
            result = self._keep_in_mind(**args)
            if args["action"] == "forget":
                if self.errands is not None:
                    self.errands.forget()
                if self.deep is not None:
                    self.deep.forget()
                if (forget := getattr(self._ws, "forget", None)) is not None:  # a helper of our own keeps the last lines itself
                    forget()
            self._note("book", f"{args['action']} {args['called']}: {result['status']}")
        elif name == "take_picture":
            if args["what"] == "hers":
                return self._reply_function(item, action=name, **self.own_picture(args["of"], args.get("about", ""), item["call_id"], cap.start))
            until = cap.end

            def called_off(by=None):
                span = cap, until, float("inf") if by is None or self._started_at is None else (by - self._started_at + self.caption_lag_s) * 1000
                return gpt_tools.no_picture(*self.functions.since(*span)[:2], self.functions.everything(*span))
            result = self.album.wish(args["what"], args["of"], body=lambda how, request: self._tool_result(_Call(f"{item['call_id']}-{how}", *request, cap.scope)), called_off=called_off)
        elif name in gpt_tools.LOOKS_UP:
            result = self._go_outside(cap, name, args, item)
            if result is None:  # a native function is waiting for the actual answer
                return True
        else:
            result = self._tool_result(_Call(item["call_id"], name, args, cap.scope,
                                             playback_turn=cap.reserved_turn if paired else "", paired=paired))
        if name in ("direct_body", "set_body_state"):
            self._observe("body_tool_result", event_id=cap.ident, action=name,
                          result=result["result"], details=result)
        accepted = result.get("accepted", result.get("status") in ("admitted", "queued", "accepted", "released", "set"))
        if accepted and name in gpt_tools.MOVES:
            self._moved_at, self._own_look, self._looks_away = self.clock(), -float("inf"), False
            if self.deep is not None:
                self.deep.yields()
        if accepted and cap.hers is not None:
            self.will.done(request, cap, self.clock())
            LOG.info("She wanted that herself")
            self._note("voice", f"wants something herself: {cap.hers or name}")
        if name in ("remember", "correct_memory"):
            self._last_save = None
            self._pending_save = result.get("request_id") if accepted and name == "remember" else None
        if accepted and name == "background_task":
            self.last_task = args["task_id"]
        if accepted and name == "cancel_task":
            self.last_task = None
        self._source("tool_outcome", utterance=cap.ident, name=name, response=result)
        if not accepted and cap.hers is not None:
            return self._reply_function(item, action=name, status="not_now", accepted=False, reason=self.will.refused(cap, result.get("result"), request))
        advice = dict(reason="If you can put that right and nobody has said stop, call the function again now. Otherwise say why it was not done.")
        self._reply_function(item, action=name, status=result.get("status") or ("accepted" if accepted else "rejected"),
                             accepted=accepted, result=str(result.get("result", result.get("reason", "")))[:160],
                             **(advice if self.functions.patient and not accepted else {}))
        return accepted

    def own_picture(self, of, about="", ident="", offset=None):
        """She wants a picture herself. Whatever anybody has said since she began to say so, or passed it on at ``offset`` without a word, may take that back."""
        scope, asker = self.supervisor.snapshot.scope, self.functions.turn
        since = self._spoke_from if offset is None or self.album.snaps.announced(self.clock()) else offset - gpt_tools.SAME_BREATH_MS
        if self.chest is not None and (why := self.chest.forbids("take_picture")) or not self._current():
            return dict(accepted=False, status="not_now", result=why or "She is interrupted.")

        def called_off(by=None):
            until = float("inf") if by is None or self._started_at is None else (by - self._started_at + self.caption_lag_s) * 1000
            words = " ".join("".join(w for c in tuple(self.functions.turns) for at, w in c.pieces if since <= at < until).split())
            return gpt_tools.no_picture("", words, words) or "wait" * self.album.snaps.refused(words)
        ident = ident or f"own-picture-{uuid4().hex}"
        self.album.snaps.passed_on = self.clock()
        if called_off():
            self.album.snaps.over(self.clock())
            return dict(accepted=False, status="let_go", result="Not taken: somebody has just said no. She lets it go, kindly.")
        LOG.info("She wants a picture herself%s", "" if asker is None else f", {self.clock() - asker.at:.1f} s after anybody's last word")
        return self.album.wish("hers", of, about=about, body=lambda how, request: self._tool_result(_Call(f"{ident}-{how}", *request, scope)), called_off=called_off)

    def _keep_in_mind(self, action, called, x=None, y=None, mobile=False):
        now, keepsake, x = self.clock(), self.reminder.keepsake, None if x is None else x / 1000
        if self.reminder.talk is not None:  # "I'm not Ada, I'm Eve": first the one, and then the other
            self.reminder.talk.tell(keepsake, now)
        if action == "thing":
            pointed = mobile or None not in (x, y) or keepsake.place(called) is not None  # or a search has found one like it
            told = bool(self.view) and not pointed and not was_shown(self.reminder.talk, called)
            status = keepsake.keep(now, called, .5 if x is None else x, .5 if y is None else y / 1000, told=told)
            if status == "kept" and self.view:
                item = keepsake.things[-1]
                if mobile or (x is None or y is None) and item.seen == now:  # nobody pointed at it, and no search has placed it before
                    item.lose(was=False)
            if status == "kept" and not mobile and self.lookout is not None and self._given:
                asked = self.functions.turn.at if self.functions.turn else now  # it was picked in what was seen then, and the head may have turned on since
                then = [frame for at, frame in self._given if at <= asked + PICKED_S]
                self.lookout.chosen(called, list({frame.sequence: frame for frame in (*then[-1:], self._given[-1][1])}.values()))
        else:
            status = (keepsake.name(now, called, x, heard=was_said(self.reminder.talk, called), own=None if self.reminder.talk is None else self.reminder.talk.their_own(called)) if action == "person"
                      else keepsake.forget(now, called, x))
            if action == "forget" and self.reminder.talk is not None:
                self._source("forgotten", utterances=self.reminder.talk.forget_called(called))
                status = "forgotten" if self.reminder.talk.just_forgot and status != "still_on_disk" else status
            left = self.album.left(called) if action == "forget" and self.album else ""
            if action == "forget" and (how := self.album and self.album.forget(called) or self.memory and self.memory.forget(called)) and not (self.places is not None and status == "still_on_disk"):  # they know whether some of that is elsewhere too
                return dict(accepted=how[0] == "forgotten", status=how[0], result=left + how[1])
        hearsay = action == "thing" and status == "kept" and keepsake.things[-1].told
        said = "enrolled" if action == "forget" and status == "forgotten" and now - keepsake.stays < ENROLLED_S else status
        return dict(accepted=status in ("kept", "forgotten", "known_face"), status=status, result=HEARSAY if hearsay else (left if action == "forget" else "") + SAID.get(said, status))

    def _errand(self, work):
        """Something that may take seconds and that nothing here waits for."""
        async def run():
            try:
                await work
            except Exception as wrong:
                LOG.warning("Nothing came of something from outside (%s)", type(wrong).__name__)
        task = asyncio.create_task(run(), name="errand")
        self._errands.add(task)
        task.add_done_callback(self._errands.discard)

    def _asks(self, cap):
        """What somebody asks with. If that only points at something ("is it far from here?"), then with the lines just before, where it has its name."""
        before = [c.text for c in self.functions.turns if c is not cap and 0 <= cap.start - c.end < POINTS_MS and self.functions.ours(c.start - 300, c.end + 300)] if POINTS.search(cap.text) else []
        return " ".join([*before, cap.text])

    def _lookup_reply(self, cap, name, item):
        """By default, deliver the answer as an invitation after the pending receipt."""
        return None

    def _go_outside(self, cap, name, args, item=None):
        """Asked of the world outside. The answer goes to the voice by itself, also if people have said more meanwhile, since most of what
        they say then is "okay" or "take your time"."""
        if name in gpt_tools.OUTSIDE and self.outside.private_in(args, self._asks(cap)):  # and which words those are stays out of the log
            return dict(accepted=False, status="private", result=PRIVATE)
        now, same = self.clock(), json.dumps([cap.ident, name, args], sort_keys=True)
        if len(self._errands) >= 4 or now - self._sent_out.get(same, -float("inf")) < OUTSIDE_S:
            return dict(accepted=False, status="already_handled", result="She is looking for that already, or for enough other things.")
        self._sent_out = {k: at for k, at in self._sent_out.items() if now - at < OUTSIDE_S} | {same: now}
        reply = self._lookup_reply(cap, name, item) if item is not None else None
        self._errand(self._bring(cap, name, args, cap.end, self._sets_out(cap, name, args), reply=reply))
        if reply is not None:
            return None
        return dict(accepted=True, status="pending", result="She gets the answer herself in a moment. Nothing is open." if name in gpt_tools.OUTSIDE else LOOKS if name == "where_is" else FEELS if name == "own_body" else THINKS)

    def _sets_out(self, cap, name, args):
        if self.errands is None or cap.hers is not None and self.will.confided:  # what she wonders about then may give it away, in days and to whoever is there
            return None
        private = name not in gpt_tools.OUTSIDE or self.outside is None or bool(self.outside.private_in(dict(question=cap.hers or "")))
        return self.errands.begin(cap.hers or cap.text or name, name, args, hers=cap.hers is not None, wake=self.config.talk[1], private=private)

    def _take_up_errands(self):
        """What somebody still waits for when the connection broke is asked for once more, by itself."""
        self.errands.woke(self.config.talk[1])
        for errand in self.errands.broken(self.config.talk[1]):
            source = self._knows_it(errand.name)
            if source is None or errand.tries:  # twice is enough, and whoever waits for it hears that
                self.errands.over(errand)
                self.enqueue_context(message(errand.name, dict(status="no_answer", text=NOBODY)), provenance=f"outside:{uuid4().hex}", response=True, expires_at=self.clock() + 20)
                continue
            errand.tries += 1
            cap = Caption(self.supervisor.snapshot.scope, f"errand-{uuid4().hex}", 0, 0, self.clock(), text=errand.wish, resumed=True, outlived=True)
            cap.settled.set()
            self._errand(self._bring(cap, errand.name, errand.args, 0, errand))

    def _knows_it(self, name):
        """Who knows the answer to it."""
        return self.outside if name in gpt_tools.OUTSIDE else self.places if name == "where_is" else self.own_body if name == "own_body" else self.album or self.memory

    def _lookup_permission(self, name):
        return lambda: True

    async def _bring(self, cap, name, args, until, errand=None, *, reply=None):
        source = self._knows_it(name)
        era = source.era
        valid = self._lookup_permission(name)

        def called_off():
            """All was to be forgotten, or they have said "never mind"."""
            return not valid() or source.era != era or CALLED_OFF.search(self.functions.since(cap, until)[1])
        company = asyncio.create_task(self._still_at_it(cap, name, called_off)) if reply is None else None
        try:
            async with asyncio.timeout(OUTSIDE_S):
                found = await source.run(name, args)
        except Exception as wrong:
            LOG.warning("No answer from outside (%s)", type(wrong).__name__)
            found = dict(status="no_answer", text=NOBODY)
        finally:
            if company is not None:
                company.cancel()
        self.media_status[name] = found["status"]
        self._note("helper", f"has the answer to {name}: {found.get('text', found['status'])}")
        if errand is not None and (cap.hers is None or found["status"] == "found" or called_off()):
            self.errands.over(errand)
        if reply is not None:
            return reply(None if called_off() else found)
        if called_off():
            return
        if cap.hers is not None:
            if found["status"] != "found":
                if errand is not None:
                    self.errands.missed(errand, "nobody out there knew")
                return  # nobody has asked, so nobody hears of it now. She may try once more, or let it go, in a moment of her own
            found["tell"] = FOR_HERSELF
        self.enqueue_context(message(name, found), provenance=f"outside:{uuid4().hex}", response=True,
                             applicable=lambda: valid() and self.supervisor.is_current(cap.scope) and (name != "where_is" or source.era == era), expires_at=self.clock() + 20)

    async def _still_at_it(self, cap, name, called_off):
        """One word from her when an answer takes long, or people think that she has forgotten them."""
        await asyncio.sleep(LONG_S)
        if self.silent and cap.hers is None and not called_off():
            self.enqueue_context(message(name, STILL), provenance=f"outside:{uuid4().hex}", response=True, applicable=lambda: self.supervisor.is_current(cap.scope), expires_at=self.clock() + 1)

    def _begin_lookup(self, cap, name, arguments):
        reading = name == "read_text"
        if reading and self.reader is None or not reading and (not self.memstore or not self._memory_enabled):
            return dict(accepted=False, status="unavailable")
        if name == "memstore_rollups" and arguments.get("action") == "confirm":
            confirmation, self._rollup_confirmation = self._rollup_confirmation, None
            if not confirmation:
                return dict(accepted=False, status="no_pending_rollup")
            scope, number, expires, key, proposal = confirmation
            if (cap.scope != scope or self._user_number != number + 1 or self.clock() >= expires
                    or self.context_deliveries.get(key) != "acknowledged"):
                return dict(accepted=False, status="rollup_confirmation_expired")
            arguments = proposal
        tag = "rollup_change" if isinstance(arguments, RollupChange) else name
        if len(self._lookups) >= 2 or tag in ("memstore_record", "rollup_change") and tag in self._lookups.values():
            return dict(accepted=False, status="busy")
        task = asyncio.create_task(self._lookup(cap, name, arguments), name=name)
        self._lookups[task] = tag
        task.add_done_callback(self._lookups.pop)
        return dict(accepted=True, status="pending")

    def _lookup_current(self, cap):
        return (self._current() and not self._context_refresh_requested
                and (self._user_utterance == cap.ident or cap.outlived) and self.supervisor.is_current(cap.scope))

    async def _lookup(self, cap, name, arguments):
        def current():
            return self._lookup_current(cap)

        frame = None
        reading = name == "read_text"
        try:
            async with asyncio.timeout(6 if reading else 110):
                if reading:
                    outcome, frame = await self._read_camera(current)
                else:
                    outcome = await self.memstore.run(name, arguments, current)
        except Exception:
            # Do not put a transport exception or a remote error body on air.
            outcome = dict(status="save_unconfirmed" if name == "memstore_record" else
                           "change_unconfirmed" if isinstance(arguments, RollupChange) else "unavailable")
        if outcome is not None:
            self._lookup_result(cap, name, outcome, frame=frame)

    def _lookup_result(self, cap, name, outcome, *, frame=None):
        def current():
            return self._lookup_current(cap) and (frame is None or (
                self._snapshot() is not None and frame.fresh(self.clock(), 2.5)))

        if not current():
            return
        key = f"cognition:{cap.ident}:{name}"
        if isinstance(outcome, RollupChange):
            self._rollup_confirmation = (cap.scope, self._user_number, self.clock() + 45, key, outcome)
            outcome = dict(status="needs_confirmation", text=outcome.summary)
        self.media_status[name] = outcome["status"]
        evidence = encode(dict(kind="response_opportunity", content=dict(kind=name, **outcome)))
        accepted = self.enqueue_context(evidence, provenance=key, response=True,
                                        user_utterance=cap.ident, applicable=current,
                                        expires_at=self.clock() + (3 if name == "read_text" else 20))
        self._source("tool_outcome", utterance=cap.ident, name=name,
                     response=dict(status=outcome["status"], queued=accepted))

    async def _read_camera(self, current):
        # Sample the same native frames as Live before the H.264 pass. A
        # second frame can catch text after a head turn or a moment of blur.
        first = None
        for _ in range(2):
            frame = self.observations.video_snapshot(max_age=1.25)
            if frame is None or not current():
                return dict(status="camera_unavailable"), None
            if frame is first:
                break
            if self.view:
                self.view.clean_until = self.clock() + 2.5
            text = await asyncio.to_thread(self.reader, frame.jpeg)
            if not current() or not self._snapshot() or not frame.fresh(self.clock(), 2.5):
                return dict(status="stale_view"), None
            if text:
                return dict(status="visible_text", text=text), frame
            first = frame
            if _ == 0:
                await asyncio.sleep(.55)
        return dict(status="no_legible_text"), None

    async def _updates(self):
        while self.ready:
            if self.rollover_requested:
                raise SessionRollover(f"{self.transport_name}_peer_revoked")
            now = self.clock()
            if (self.interaction_status == "IN_PROGRESS" and now - self._last_remote_voice >= .6
                    and not self.queued_audio_seconds and not self.outputs.speech_pending):
                self.interaction_status = "IDLE"
                self.supervisor.note_speaking(self.supervisor.snapshot.scope, Source.PRIMARY, False)
            for role, cap in tuple(self.captions.items()):
                if role == "model" and (self.interaction_status == "IN_PROGRESS" or self._first is not None and self._first.state == "waits"):
                    continue
                # Input deltas for adjacent 200 ms spans can arrive >600 ms
                # apart. Allow unfinished clauses more time on the ordered channel.
                quiet = .6
                if role == "user":
                    # A finished function supplies a turn boundary even when
                    # the transcription never receives final punctuation.
                    ready = self.functions.has_call(cap)
                    if now - self._last_sent_voice < (.3 if ready else .6):
                        continue
                    if ready:
                        quiet = .25
                    elif not cap.text.rstrip().endswith((".", "!", "?")):
                        quiet = 1.2
                if now - cap.at >= quiet and self._current() and self.captions.get(role) is cap:
                    self._settle(role, cap)
            if self._reply_finished and not self.captions:
                self._reply_finished = False
                self._source("interaction_idle")
            if self._current():
                if self._first is not None:
                    self._first.tick(now)
                self._hush(now)
                self._tell_unheard(now)
                self._was_for_it(now)
                self._is_shown(now)
                self._was_missed(now)
                self._decided(now)
                self._goes_to_bed(now)
                self._looks_for_herself(now)
                self._run_functions(now)
                self._go_on(now)
                self._remind(now)
                if self.deep is not None:
                    self.deep.step(self)
                self._offer(now)
                self._resume_request(now)
                self._deliver_updates(now)
                if self.reminder:
                    await self._show_card(now)
                    if remark := self.reminder.remark(now, not self.captions and self.interaction_status != "IN_PROGRESS" and not self.outputs.speech_pending):
                        self.enqueue_context(remark, provenance=f"alone:{now:.0f}", response=True, expires_at=now + 4)
                if now >= self._next_stats and hasattr(self._ws, "media_status"):
                    self.media_status.update(await self._ws.media_status())
                    self._next_stats = now + 1
                    if self._first is not None:
                        self.media_status["patience"] = self._first.status()
                    if self.reminder:
                        self.media_status["keepsake"] = self.reminder.status()
                    self.media_status["microphone_queue_bytes"] = self._input_bytes
                    self.media_status["microphone_sequence_gaps"] = self.metrics.get("mic_sequence_gaps", 0)
                    self.media_status["microphone_quiet_compacted_ms"] = self._quiet_compacted * 20
            await asyncio.sleep(.025)

    @property
    def silent(self):
        return not self.captions and self.interaction_status != "IN_PROGRESS" and not self.outputs.speech_pending

    @property
    def speaking(self):
        """Whether she is saying something herself, whoever else talks."""
        return "model" in self.captions or self.interaction_status == "IN_PROGRESS" or self.outputs.speech_pending

    async def _show_card(self, now):
        """GPT-Live takes pictures from the camera's track alone, so those the app keeps go there, between two sentences."""
        quiet = self.silent and getattr(self.observations, "shown", None) is None  # nor is there a picture from a look around
        live = self._snapshot() if self.reminder.wants_card(now, quiet) else None
        if live is not None:
            store = self.reminder.wanted[0]
            revision, picture = store.revision, await asyncio.to_thread(store.card, now)
            self.reminder.show(picture, revision, self.clock(), store)
            LOG.info("%s is shown a card by the %s", self.config.model, type(store).__name__.lower())

    def _deliver_updates(self, now):
        if self.config.camera_enabled:
            live = self._snapshot() is not None
            if live != self.camera_live:
                self.camera_live = live
                if live and self._camera_stale_since is not None:
                    self.media_status["last_camera_stale_seconds"] = now - self._camera_stale_since
                    self._camera_stale_since = None
                if not live:
                    self._camera_stale_since = now
                    self.media_status["camera_stale_intervals"] = self.media_status.get("camera_stale_intervals", 0) + 1
                self._append("instructions", "Fresh camera input is available." if live else
                             "The camera is unavailable. Treat the earlier view as historical.")
        if self._behavior_context:
            text, scope, expires = self._behavior_context
            self._behavior_context = None
            if self.supervisor.is_current(scope) and expires > now:
                self.enqueue_context(text, provenance="behavior", response=False, expires_at=expires)
        if self._greeting and self._greeting[1] <= now:
            if not self._input_voiced and now < self._greeting[2]:
                self.invite(greeting(self.config))
            self._greeting = None
        while self._contexts:
            if getattr(self._ws, "congested", False):
                self._contexts = deque(item for item in self._contexts if self._context_current(item))
                break
            item = self._contexts.popleft()
            if not self._context_current(item):
                continue
            self._send_context(item)
        self._sync_orientation(now)

    async def close(self):
        pending = (*self._lookups, *self._errands)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for role, cap in self.captions.items():
            self._source("transcript_final", role=role, utterance=cap.ident, status="disconnected")
            self._publish(role, cap, provisional=False, status="disconnected")
        self.captions.clear()
        self.tail = b""
        if self._started_at is not None:
            elapsed = self.clock() - self._started_at
            self.media_status.update(session_seconds=round(elapsed, 2),
                                     estimated_session_usd=round(self._session_cost(elapsed), 4))
            self._started_at = None
            helper = self.media_status.get("helper") or dict(requests=0, usd=0.)
            LOG.info("This session has cost some $%.2f for %.0f s of her voice and $%.2f for %d requests of the helper", self.media_status["estimated_session_usd"], elapsed, helper["usd"], helper["requests"])
        await super().close()


class GPTLiveProvider(PlayProvider):
    """Play with GPT-Live WebRTC and Responses delegation."""

    def _session_cost(self, elapsed):
        return elapsed / 60 * (.07 if self.config.camera_enabled else .05)

    async def _start_session(self, instructions, history):
        delegation = gpt_tools.delegation(self.functions.tools, self.config.will, " and ".join(["a picture she wants"] * (self.config.own_pictures and self.album is not None) + ["a drawing"] * (self.config.draws and self.chest is not None)), self.config.helper)
        if self.config.character == "new":
            delegation["responses"]["instructions"] += MADE
        if self.view:
            delegation["responses"]["instructions"] += self.view.legend()
        session = dict(model=self.config.model, audio={"output": {"voice": self.config.voice.asked}},
                       speech_eagerness=self.config.eagerness, store=False,
                       delegation=delegation,
                       input=history, instructions=instructions)
        active = await self._ws.start(session, self._pull,
                                      self._snapshot if self.config.camera_enabled else None, self._frame)
        self.history_timings["setup_complete_at"] = self.clock()
        expected = delegation["responses"]
        delegation = active.get("delegation") or {}
        observed = delegation.get("responses") or {}
        if (active.get("model") != session["model"] or active.get("speech_eagerness") != self.config.eagerness
                or not self.config.voice.is_it(active.get("audio", {}).get("output", {}).get("voice"))
                or delegation.get("type") != "responses" or delegation.get("acknowledgement_delay_ms", 800) != 800
                or any(observed.get(k) != expected[k] for k in ("model", "service_tier"))
                or (observed.get("reasoning") or {}).get("effort") != expected["reasoning"]["effort"]
                or active.get("store") is True):
            raise ProviderFault("gpt_session_settings_mismatch")
        self.media_status.update(delegation=delegation["type"], tool_model=observed["model"],
                                 tool_reasoning=observed["reasoning"]["effort"],
                                 tool_service_tier=observed["service_tier"], tools=list(self.functions.validators))

    def _quick_result(self, text):
        self._result_events.append(ident := uuid4().hex)
        self._ws.send_event(dict(type="response.item.create", event_id=ident, item=dict(type="message", role="user", content=[dict(type="input_text", text=text)])))

    def _append(self, kind, content, delegation=None, provenance=None):
        if provenance and len(self.acks) >= self.config.max_task_contexts:
            raise ProviderFault("gpt_ack_capacity")
        ident = uuid4().hex
        self._ws.send_event(dict(type=f"session.{kind}.append", event_id=ident,
                                 delegation_id=delegation, content=content))
        if provenance:
            self.acks[ident] = provenance
        return ident

    async def _events(self):
        while self.ready:
            value = await self._ws.recv()
            if not self._current():
                continue
            kind = value["type"]
            if kind == "session.closed":
                self._abort("gpt_session_closed", recoverable=True)
            if kind == "error":
                event = value.get("error", {}).get("client_event_id")
                if event in self._result_events:
                    self.metrics["tool_reply_errors"] = self.metrics.get("tool_reply_errors", 0) + 1
                    LOG.warning("The result of a function was not taken: %s", value["error"].get("code") or value["error"].get("type"))
                    continue
                if self._orientation_result(event, False):
                    continue
                provenance = self.acks.pop(event, None)
                if not provenance:
                    raise ProviderFault("gpt_session_event_rejected")
                self.context_deliveries[provenance] = "rejected"
            elif kind.endswith(".appended"):
                if self._orientation_result(value.get("client_event_id"), True):
                    continue
                provenance = self.acks.pop(value.get("client_event_id"), None)
                if provenance:
                    self.context_deliveries[provenance] = "acknowledged"
                    if provenance.startswith("movement:"):
                        self.media_status["movement_acks"] = self.media_status.get("movement_acks", 0) + 1
                    self._observe("context_ack", provenance=provenance)
            elif kind == "session.usage.updated":
                if self.reminder and self.reminder.usage(value):
                    # The body's state and the notebook were told to an engine that is gone.
                    self._orientation_sent.clear()
                    self._told_time, self._told_shown = None, False
            elif kind == "response.event":
                if (spent := gpt_tools.spent(value, self.media_status.get("helper"), self.media_status.get("tool_model"), self.media_status.get("tool_service_tier"))) is not None:
                    self.media_status["helper"] = spent
                request = self.functions.receive(value)
                if request:
                    self._reserve_accent(self.functions.turn, request)
                if len(self.functions.calls) >= self.config.max_call_ids:
                    self._rollover("gpt_tool_ledger_full")
            elif kind in ("session.input_transcript.delta", "session.output_transcript.delta",
                          "session.delegation.created"):
                ident = value["event_id"]
                if ident in self.seen:
                    continue
                if len(self.seen) >= 16384:
                    self._rollover("gpt_session_ledger_full")
                self.seen.add(ident)
                if kind == "session.delegation.created":
                    self.functions.created(value, self.supervisor.snapshot.scope, self.clock())
                else:
                    self._delta("user" if ".input_" in kind else "model", value)

    def _function_result(self, item, result):
        # The Live data channel routes results by call ID, not delegation ID.
        output = dict(type="function_call_output", call_id=item["call_id"], output=encode(result))
        for event in (dict(type="response.item.create", item=output), dict(type="response.create")):
            ident = uuid4().hex
            self._result_events.append(ident)
            self._ws.send_event(dict(event, event_id=ident))

    def _send_context(self, item):
        parts = evidence_parts(item.text)
        if not parts:
            self.context_deliveries[item.provenance] = "rejected"
            return
        # Recheck expiry and revision once for the whole item, then send
        # without yielding. Only the final part can invite a spoken reply.
        for part in parts[:-1]:
            self.tell(part)
        (self.invite if item.response else self.tell)(parts[-1], provenance=item.provenance)
        if not item.provenance.startswith("task_receipt:"):
            self._external_context_sent.add(item.provenance)
        self.context_deliveries[item.provenance] = "sent"
        self._observe("context_delivery", provenance=item.provenance, activity_id=item.activity_id, status="sent")

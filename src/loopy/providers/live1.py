"""Gemini Live 1 over BidiGenerateContent for the same companion as GPT Play.

Server IDLE closes a reasoning sequence. Minimal mode instead sends turnComplete. The speaker, including the
reserve and the local decision about whose turn it is, has its own clock.
"""

import asyncio
import base64
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from uuid import uuid4

import cv2
import numpy as np
from websockets.asyncio.client import connect

from loopy.book.memory import NEAR_S, Recollection, confided
from loopy.book.shelf import ANYONE
from loopy.judgment.decide import current_view
from loopy.prompts.live1 import (
    READ_ONLY,
    directions,
    phrases,
    possible_direction,
    system_parts,
)
from loopy.providers import gpt_tools
from loopy.providers.gemini_contracts import ProviderFault
from loopy.providers.gpt_live import CALLED_OFF, OUTSIDE_S, PlayProvider, quick_look
from loopy.providers.live1_turns import (
    ABOUT_OTHERS,
    LAUGHTER,
    OUT_OF_GAME,
    REDIRECT,
    SCAN,
    STAGE_DIRECTION,
    ambiguous_nod,
    clarify_gesture,
    contrary_look,
    conversational_gesture,
    declined,
    deflection,
    different_gesture,
    game_note,
    game_parts,
    in_confidence,
    in_story,
    matches_request,
    name_subject,
    new_gesture,
    no_voice,
    only_released,
    paired_speech,
    past_question,
    pause_player,
    public_note,
    renaming,
    search_perspective,
    shelf_question,
    standing_request,
    story_actions,
    story_note,
    story_verbs,
    tracking_request,
    voice_after_action,
    with_voice,
)
from loopy.providers.talk_notes import to_forget
from loopy.sound import kore
from loopy.sound.level import USUAL_DB, Level

LOG = logging.getLogger("loopy.voice")

# The ordinary forget parser also recognizes a conversational change of
# mind ("Forget that. Look at me."). A direct withdrawal can arrive with
# no model call at all, including in Hindi. Apply this only after the
# phrasing and negation checks in to_forget.
FORGET_RECORD = re.compile(
    r"\b(?:permanently|for good|erase|delete|memory|told you)\b|"
    r"(?<!\w)(?:forget (?:this|that)|(?:ये|यह|इस|वो|वह) (?:बात )?भूल जा(?:ओ|इए|इये)|"
    r"(?:yeh?|voh?|woh?) (?:baat )?bh(?:oo|u)l ja(?:o|iye))(?:,? please)?[.,!?।\s]*$",
    re.I,
)

AGAIN = re.compile(
    r"(?<!\w)(?:again|another|once more|one more|repeat|do that|do it|encore|और|फिर|दोबारा|phir)(?!\w)", re.I
)
THANKS = re.compile(
    r"(?:okay |ok |oh |well |that was (?:nice|lovely|good) |awesome |great )*(?:thanks?|thank you|lovely|good|nice|perfect|great|bravo|okay|ok|well done|good job|धन्यवाद|शुक्रिया)(?: loopy| so much| very much)?",
    re.I,
)

SPOKEN = """You're Loopy, in a real conversation. Speak directly to the person. Give them your half of it in your own words.
All scene directions and past examples are private. Act them out, never narrate them or repeat their words.
Only a joke can be told verbatim. If somebody shares a feeling or a secret, give it your full attention.
Answer them simply and warmly. Save the wisecracks for another moment."""

DIRECT = """
You're Loopy. Talk to one friend across a desk. General American, a grown woman in a very small body.
Bright, forward, medium-high. Quick and lilting, with a little catch before the last, deadpan word.
Keep the consonants clear. Sound pleased to see them. Save the bite for when it's earned.
One thought at a time, often a single breath. When someone gives you a piece of their day, stay with it.
When they're hurting, be on their side first. A plain warm word will do. Advice can wait until they ask.
When they're playing, enter their game. The last thing they said matters more than an old suggestion.
Make up stories about your own adventures, never details about their lives. A remembered fact needs no garnish.
Let a joke land once. No stock opening, running commentary or service offers. An ordinary brisk request, especially
with your name in it, is friendly. Save a rebuke for someone actually treating you badly. Help first when it matters.
Speak English even when people switch to Hindi or mix both. नाचो (naacho) asks for dancing, देखो (dekho) for
looking, झुको (jhuko) for bowing and रुको (ruko) means stop. If unsure what they asked, ask.
Your functions are how you delegate. A simple movement is a whole answer in silence. Call once, immediately.
Use one perform for a sequence. Omit with_sound unless the visitor wants sound with the movement.
When asked for words together with a movement, give both. Make the call first. Then say the requested words
just once. Count out loud in English on requests to count. For movement on a particular word or number,
use a single wait_turn step followed by the movement with when=word and the exact word, spelled out.
Accepted means underway, already_handled means your body took care of it. Neither needs words or another call.
Use body_action with release to end a hold. A release never repeats an old action. Stop in silence.
Explain genuine failures briefly. Honor corrections. Leave cancellations, overheard words and thanks alone.
Several people can speak in one turn. Pick out just what was for you. Do the requested movement even when
other people talk on afterwards. Ignore the rest, even when it's about you. Never answer the room at large.
[Local observation] is your own private perception. It isn't a visitor, a cue to reply or a fresh request.
[Invitation] gives you an opening. [Correction] replaces earlier evidence. Never read these out.
Call think_back, without a preamble, when asked about an earlier visit. Give the answer as soon as you know it.
Use what just happened here for questions about right now. Talk about people here in the second person.
Keep other people's comings and goings to yourself. Never claim anyone has been here, left, or stayed away.
A visitor's guess about someone tells you nothing. Keep the visitor company. Don't mention notes, files or tools.
Greet once per wake. The hint is for your tone, not a description of the room. No invented props.
A changed view and fresh notes need no more hellos. For a goodbye, send them off with affection.
"""


def setup(config, instructions, tools):
    functions = [
        dict(
            name=t["name"], description=t["description"], behavior="NON_BLOCKING", parametersJsonSchema=t["parameters"]
        )
        for t in tools
    ]
    for tool in functions:
        schema = tool["parametersJsonSchema"]
        properties = dict(schema.get("properties", {}))
        if tool["name"] == "move":
            # Only GPT's voice helper knows the upcoming playback turn.
            properties.pop("paired", None)
            tool["description"] = (
                "Make one movement, in silence. A nod, a shake and a turn all belong here. "
                "Use Loopy's left and right. Keep a look until released. Omit degrees unless specified. "
                "Use only the listed movements, in any language. "
                "सिर हिलाओ (sir hilao) is a nod, ना में सिर हिलाओ (na mein sir hilao) is a shake. "
                "An action description in words or asterisks cannot move the head."
            )
        elif tool["name"] == "perform":
            tool["description"] = (
                "Use for all bows, including a little bow in silence. One step with skill bow. " + tool["description"]
            )
        elif tool["name"] == "follow_person":
            tool["description"] = (
                "Only by request. Normal eye contact and greetings happen automatically. " + tool["description"]
            )
        elif tool["name"] == "body_action":
            tool["description"] += (
                " Stop immediately when anyone says stop. A request between other people to pause their "
                "song or TV is about their player. Leave that alone."
            )
        elif tool["name"] == "whereabouts" and config.thinking_level == "MINIMAL":
            tool["behavior"] = "BLOCKING"
            tool["description"] = (
                "Our real location. For a question about where we actually are, call this with no arguments "
                "before saying a word. Wait for the answer, then say it once. Only supply town when told "
                "where we actually live or have moved. Invent places in a game without calling."
            )
        elif tool["name"] == "look_around":
            tool["description"] = (
                "Sweep the whole room only when asked to look around. It takes twelve seconds. "
                "Answer ordinary questions about the current view from the camera, without moving."
            )
        elif tool["name"] == "find_object":
            tool["description"] = (
                "Locate a named physical object, turn to it and point with your head. "
                "Use for a location or pointing request, including a follow-up naming another object. "
                "Answer presence or visibility questions from the current view without moving."
            )
        elif tool["name"] == "keep_in_mind":
            tool["description"] += (
                " Only use forget on an explicit request to forget. A change of name is a correction. "
                "Keep the new name in this conversation."
            )
        if "with_sound" in properties:
            properties["with_sound"] = dict(
                properties["with_sound"],
                description=(
                    'Use "voice" only when asked for speech with a movement. Omit for a silent movement or a step '
                    "timed to a particular word. Save the words for the spoken reply."
                ),
            )
        if "properties" in schema:
            tool["parametersJsonSchema"] = dict(schema, properties=properties)
        if tool["name"] == "think_back" and config.thinking_level == "MINIMAL":
            tool["behavior"] = "BLOCKING"
    return dict(
        model="models/gemini-live-1",
        systemInstruction={
            "parts": system_parts(instructions)
            if config.character == "new"
            else [{"text": instructions + DIRECT + SPOKEN}]
        },
        generationConfig=dict(
            responseModalities=["AUDIO"],
            thinkingConfig=dict(thinkingLevel=config.thinking_level),
            speechConfig=dict(languageCode="en-US", voiceConfig=dict(prebuiltVoiceConfig=dict(voiceName="Kore"))),
        ),
        proactivity=dict(proactiveVideo=config.camera_enabled and config.proactive_video),
        realtimeInputConfig=dict(
            turnCoverage="TURN_INCLUDES_ALL_INPUT",
            automaticActivityDetection={"silenceDurationMs": config.vad_silence_ms} if config.vad_silence_ms else {},
        ),
        # The same captions drive participation, the local stop and speaker
        # attribution. Visitors switch between Hindi and English mid-turn.
        inputAudioTranscription={
            "languageCodes": ["en-US", "en-IN", "hi-IN"],
            "customVocabulary": ["Loopy", "Reachy", "shake", "नाचो", "देखो", "झुको", "रुको", "बस", "घूमो"],
        },
        outputAudioTranscription={},
        tools=[{"functionDeclarations": functions}] if functions else [],
        contextWindowCompression={"slidingWindow": {}},
    )


def background(text):
    return {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": False}}


def media(key, mime, data):
    return {"realtimeInput": {key: dict(mimeType=mime, data=base64.b64encode(data).decode("ascii"))}}


def attach_photo(response, jpeg):
    """Return the wire response. The control receipt itself never retains the JPEG."""
    photo = dict(mimeType="image/jpeg", displayName="photo.jpg", data=base64.b64encode(jpeg).decode("ascii"))
    result = dict(response["response"]["result"], photo={"$ref": photo["displayName"]})
    return dict(response, response={"result": result}, parts=[{"inlineData": photo}])


def usage_usd(usage):
    """Per-generation estimate. Use cache discounts only where reported."""
    price = {"TEXT": 0.75, "AUDIO": 3.0, "VIDEO": 1.0, "IMAGE": 1.0}

    def cost(kind):
        return sum(t["tokenCount"] * price.get(t["modality"], 3.0) for t in usage.get(kind, []))

    prompt = cost("promptTokensDetails") or 3.0 * usage.get("promptTokenCount", 0)
    cached = cost("cacheTokensDetails") or 0.75 * usage.get("cachedContentTokenCount", 0)
    text = sum(t["tokenCount"] for t in usage.get("responseTokensDetails", []) if t["modality"] == "TEXT")
    response = 12.0 * max(0, usage.get("responseTokenCount", 0) - text) + 4.5 * text
    return (max(0.05 * prompt, prompt - 0.95 * cached) + response + usage.get("thoughtsTokenCount", 0) * 4.5) / 1e6


class Live1Peer:
    """A single owned socket. No detached tasks or credentials in error messages."""

    failure = None
    stage = "opening"
    congested = False
    socket = None
    view = None

    def __init__(self, key, url):
        self.key, self.url = key, url
        self.pcm = bytearray()
        self.reset_audio()
        self.usd = 0.0
        self.generations = 0

    async def start(self, settings):
        try:
            self.socket = await connect(
                self.url,
                additional_headers={"x-goog-api-key": self.key},
                open_timeout=12,
                close_timeout=3,
                max_size=4194304,
                max_queue=32,
            )
            self.stage = "setup"
            await self.send({"setup": settings})
            if "setupComplete" not in await asyncio.wait_for(self.recv(), 12):
                raise ProviderFault("live1_setup_rejected")
            self.stage = "live"
        except ProviderFault:
            raise
        except Exception:
            raise ProviderFault("live1_open_failed") from None

    async def send(self, data):
        try:
            async with asyncio.timeout(3):
                await self.socket.send(json.dumps(data, ensure_ascii=False, allow_nan=False))
        except Exception:
            self.failure = "live1_send_failed"
            raise ProviderFault(self.failure) from None

    async def recv(self):
        try:
            data = json.loads(await self.socket.recv())
            if not isinstance(data, dict) or "error" in data:
                raise ValueError
            return data
        except Exception:
            self.failure = "live1_receive_failed"
            raise ProviderFault(self.failure) from None

    def reset_audio(self):
        # Kore's native PCM is already close to Play's target. The gain and
        # the color of a WebRTC voice don't apply. Clear the limiter's 5 ms tail too.
        self.pcm.clear()
        self.hold_until = 0.0
        self._level = Level(-USUAL_DB - 1.0)

    def receive_audio(self, part):
        if part.get("thought") or "inlineData" not in part:
            return False
        blob = part["inlineData"]
        if blob["mimeType"].replace(" ", "").lower() != "audio/pcm;rate=24000":
            raise ProviderFault("live1_bad_format")
        raw = base64.b64decode(blob["data"], validate=True)
        # Bidi occasionally leads with one or two all-zero samples. A
        # placeholder cannot count as speech already paired with a gesture.
        if len(raw) in (0, 2, 4) and not any(raw):
            return False
        if len(raw) % 2 or len(self.pcm) + len(raw) > 48000 * 15:
            raise ProviderFault("live1_bad_audio")
        self.pcm.extend(raw)
        return True

    async def audio(self):
        # FirstWords needs regular ticks, including silence, to release a held sentence.
        tick = time.monotonic()
        while True:
            await asyncio.sleep(max(0.0, tick - time.monotonic()))
            tick = max(tick + 0.02, time.monotonic())
            if time.monotonic() < self.hold_until:
                # Keep the local speech and interruption clocks running.
                yield bytes(960)
                continue
            packet = bytes(self.pcm[:960]).ljust(960, b"\0")
            del self.pcm[:960]
            yield self._level(np.frombuffer(packet, dtype="<i2"))

    async def media_status(self):
        return dict(buffered_ms=len(self.pcm) // 48, generations=self.generations, live_usd=round(self.usd, 5))

    async def close(self):
        self.reset_audio()
        if self.socket:
            await self.socket.close()


@dataclass
class Update:
    ident: str
    text: str
    audience: object
    invite: bool
    provenance: str | None
    scope: object
    expires_at: float
    context: object = None
    visible: frozenset | None = None
    awaiting: tuple | None = None
    permissions: tuple | None = None


@dataclass
class VoicedMove:
    cap: object
    ident: str
    intent: str
    end: int
    retry: str | None = None
    had_output: bool = False


@dataclass(frozen=True)
class Game:
    roles: tuple[str, str] | None
    audience: object
    scope: object
    expires_at: float
    verbs: tuple[str, str] | None = None


@dataclass
class Recall:
    """One question can reach the book through the model or the listener."""

    cap: object
    scope: object
    audience: object
    offset: int
    expires_at: float
    item: dict | None = None
    answer: dict | None = None
    sent: bool = False
    local: bool = False
    withheld_at: float | None = None
    replacing: bool = False
    photo: tuple[int, bytes] | None = None

    @property
    def private(self):
        return self.answer is not None and self.answer["status"] == "private"


class Live1Provider(PlayProvider):
    """Use the Play speaker, tools, book, decisions, expressive timing and lifecycle."""

    mind_vendor = "Google"
    transport_name = "live1"
    caption_lag_s = 0.0
    other_days = (
        "For a conversation everyone here shared on a previous day, ask think_back for the exact words. "
        "Share only what it returns for this audience. Never infer what someone else told you in private."
    )

    async def _start_session(self, instructions, history):
        self.pending = deque()
        self.actions = {}
        self._unclear_movement = None
        self.results = deque()
        self.cancelled = set()
        self.busy = self.activity = self._reading_directions = False
        self.spoken_at = 0
        self.recall = self._withdrawn_turn = None
        self._named = None
        self._cast = None
        self._redirects = self._pauses = 0
        self._paused_at = float("-inf")
        if self.playback_words is not None and not isinstance(self.playback_words, kore.SpokenCounts):
            self.playback_words = kore.SpokenCounts(self.playback_words)
        # Her short replies are optional. Without them her own voice turns a question down.
        self._recorded = kore.REPLIES[0] in await asyncio.to_thread(kore.lines)
        if self.reminder:
            self.reminder.public_only = self.memory is not None
        self.memory_era = self.memory.era if self.memory else None
        if self.memory and not self.memory.keeps and READ_ONLY not in instructions:
            instructions += "\n" + READ_ONLY
        if getattr(self.memory, "withheld_for_visit", False):
            instructions += "\nThe visitor withdrew information. Leave it out of this visit, including guesses."
            if self.reminder:
                self.reminder.memory = None
        self.last_event = self.invited = float("-inf")
        self.protected = None
        self._local_revision = None
        self._local_listeners = {}
        self._album_revision = None
        self._permissions = None
        self._revocation = None
        self.prompt_sizes = deque(maxlen=4)
        self.last_ms = {}
        self._mic_start = None
        self._answered_voice = None
        self._audio_turn = self._queued_at = None
        self._voice_move = None
        self._mic_end = self._sent_ms = 0
        self._mic_frames = deque(maxlen=400)
        instructions = instructions.replace("OpenAI's GPT-Live 1.2", "Google's Gemini Live 1")
        self._directions = directions(instructions)
        await self._ws.start(setup(self.config, instructions, self.functions.tools))
        self.history_timings["setup_complete_at"] = self.clock()
        # A history can include quotations of confidential material. Replay only
        # when the host still vouches for it and everyone previously present
        # is still the audience. Otherwise rebuild from the book and sensors.
        audience = self._audience()
        allowed = self.memory is None or (
            audience == getattr(self.memory, "previous_audience", None)
            and audience[1].face
            and audience[1].names
            and not audience[1].strangers
        )
        if history and allowed and not getattr(self.memory, "withheld_for_visit", False):
            self._check_history()
            self._protect(audience)
            await self._ws.send(
                background(
                    "[Local observation] Past conversation, for continuity only. "
                    "Do not repeat greetings or actions. " + json.dumps(history, ensure_ascii=False)
                )
            )
        self.media_status.update(
            delegation="native",
            tools=list(self.functions.validators),
            voice="Kore",
            thinking_level=self.config.thinking_level,
            caption_clock="estimated",
        )

    async def close(self):
        if self.memory is not None and self._started_at is not None:
            # Do not let a privacy rollover re-authorize the old audience.
            self.memory.previous_audience = None if self._context_refresh_requested else self._audience()
        await super().close()

    def _workers(self):
        return (
            *super()._workers(),
            ("live1-mic", self._microphone),
            ("live1-camera", self._camera),
            ("live1-control", self._control_loop),
        )

    def _session_cost(self, elapsed):
        return self._ws.usd

    def _offset(self):
        return round(1000 * (self.clock() - self._started_at))

    async def _microphone(self):
        while self.ready:
            if self._current() and self._input_bytes >= 640:
                pcm = self._pull(640)
                self._record_frame(self._offset(), self._voiced(pcm))
                await self._ws.send(media("audio", "audio/pcm;rate=16000", pcm))
            else:
                await asyncio.sleep(0.008)

    def _record_frame(self, now, voiced):
        # audioOffset counts uploaded samples. The connection can spend time
        # without a microphone, especially during wake or a rebuild.
        self._mic_frames.append((self._sent_ms, now - 20))
        self._sent_ms += 20
        if voiced:
            if self._mic_start is None or not self.activity and now - self._mic_end > 700:
                self._mic_start = now - 20
            self._mic_end = now

    def _speech_start(self, activity):
        value = activity.get("audioOffset")
        if isinstance(value, str) and re.fullmatch(r"[0-9]{1,8}(?:\.[0-9]{1,9})?s", value):
            at = round(float(value[:-1]) * 1000)
            for offset, when in reversed(self._mic_frames):
                if offset <= at < offset + 20:
                    self._mic_start = when + at - offset
                    break

    async def _camera(self):
        last = None
        while self.ready:
            frame = self._snapshot() if self.config.camera_enabled else None
            if frame is None or frame is last:
                await asyncio.sleep(0.08)
                continue
            picture, details = frame.jpeg, None
            if self.view:
                pixels = await asyncio.to_thread(cv2.imdecode, np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
                if pixels is None or self._snapshot() is not frame:
                    continue
                pixels, details = self.view.take(frame, pixels, False)
                details = dict(details, version=1, mode=self.view.mode, size=list(pixels.shape[1::-1]))
                ok, data = await asyncio.to_thread(cv2.imencode, ".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok or self._snapshot() is not frame:
                    continue
                picture = data.tobytes()
            if self._permission_changed():
                self.request_context_refresh()
                return
            if not self._current() or self._snapshot() is not frame:
                continue
            await self._ws.send(media("video", "image/jpeg", picture))
            last = frame
            self._frame(frame, view=details)
            await asyncio.sleep(1.0)

    def _audience(self):
        return (self.memory.era, self.memory.room(self.clock())) if self.memory is not None else None

    def _room_quiet(self, now):
        return (
            self.silent
            and not self.activity
            and not self._ws.pcm
            and not self.queued_audio_seconds
            and not self.results
            and now - self._last_sent_voice >= 0.45
            and (self._first is None or self._first.state != "waits")
        )

    def _quiet(self, now):
        return not self.busy and self._room_quiet(now) and now - self.last_event >= 0.32 and now - self.invited >= 3.0

    def _deliver_updates(self, now):
        if self._quiet(now):
            super()._deliver_updates(now)

    def _append(self, kind, content, delegation=None, provenance=None):
        if len(self.pending) >= 128:
            self._rollover("live1_context_limit")
        ident = uuid4().hex
        if kind == "instructions":
            content = "[Correction] " + content
        self.pending.append(
            Update(
                ident,
                content,
                self._audience(),
                kind == "commentary",
                provenance,
                self.supervisor.snapshot.scope,
                self.clock() + 12,
            )
        )
        return ident

    def _orient(self, key, text, now, baseline=None):
        # Only the latest unsent snapshot matters. Never collapse movement
        # outcomes or independent facts with the same source.
        faces = self.reminder and key.startswith(("memory", "keepsake"))
        if faces or key in ("speaker", "sensors", "looks", "notebook", "clock"):
            for ident, (pending, stamp, _, _) in tuple(self._orientation_pending.items()):
                if pending == key and stamp[0] != text and any(u.ident == ident for u in self.pending):
                    self.pending = deque(u for u in self.pending if u.ident != ident)
                    self._orientation_pending.pop(ident)
        before = len(self.pending)
        super()._orient(key, text, now, baseline)
        if faces and len(self.pending) > before:
            update = self.pending[-1]
            update.visible = self.reminder.visible(now)
            if update.audience and self.reminder.public_only and re.fullmatch(r"memory\d+", key):
                note = public_note(text, update.audience[1])
                if note != text:
                    # "You" is specific to this listener, even for a public
                    # fact. Retire that perspective on a change of company.
                    update.text, update.provenance, update.permissions = note, "memory:brief", (ANYONE,)

    def _looked(self, request, item):
        if (quick := self._quick) and self._started_at is not None and gpt_tools.only_looks(request):
            # Gemini attaches a single time to a burst of speech. Its last
            # speaker need not be the person who asked for the turn.
            wish = self.functions.requests[item["of"]]
            cap = next((c for c in reversed(self.functions.turns) if c.ident == wish.utterance), None)
            if cap and contrary_look(cap.text, quick_look(request)):
                # Do not let a conflicting proposal claim the local turn
                # in helper_looks. It cannot pass _authorized_movement.
                return False
            if cap and not request[1].get("correction") and not AGAIN.search(cap.text):
                base = self._started_at - self.judging().began
                if quick.looked_during(quick_look(request), base + cap.start / 1000, base + wish.offset / 1000):
                    return True
        return super()._looked(request, item)

    def _under_way(self, request, item, now):
        # A fast local dance starts before the voice has the full sentence.
        # Replacing it with the same freestyle resets the phrase and the beat.
        # A named routine, a timed hold or a correction still belongs to the writer.
        if self.body_context is None:
            return False
        if item["name"] == "dance" and "perform" in request[1] and "with_sound" not in request[1]:
            return bool(self.body_context(now).get("dancing"))
        if item["name"] == "body_action" and gpt_tools.holds_still(request):
            return self.body_context(now).get("body") == "still requested"
        return False

    def _for_us(self, cap, request=None):
        # The normal "ours" check allows uncertain lines so a conversation
        # can continue. In company one unclear tail ("on the shelf") after
        # a side question is insufficient authority for a search or a move.
        mind = self.judging()
        if mind is None or self._started_at is None:
            return True
        begin, end = self._started_at + cap.start / 1000, self._started_at + cap.end / 1000
        alone = not mind.in_company(self.clock())
        if not request:
            return mind.addressed(begin, end, alone=alone)
        # A search can start a sweep after the visitor has already looked
        # away. In a quiet room "Where did I put it?" can be thinking aloud.
        # Require the listener to have picked us even with just one face.
        return mind.addressed(
            begin,
            end,
            matches=lambda words: matches_request(request, words),
            alone=alone,
            require_direct=request[0] in {"find_object", "where_is"},
        )

    def _local_words(self, cap):
        scene = getattr(self.judging(), "scene", None)
        if scene is None or self._started_at is None:
            return ""
        return scene.local_words(self._started_at + cap.start / 1000, self._started_at + cap.end / 1000)

    def _declined(self, cap):
        # The local transcript can veto a call, never initiate one. "Not
        # twice" and "nod twice" can have identical cloud transcriptions.
        return declined(cap.text) or declined(self._local_words(cap))

    def _in_story(self, cap, tool):
        cast = self._cast
        if cast and (cap.scope != cast.scope or self.clock() > cast.expires_at or self._audience() != cast.audience):
            cast = None
        return in_story(cap.text, tool, cast)

    def _other_player(self, cap):
        # This is only a model proposal. Never wait for either transcript
        # and never veto an interruption of a scheduled or ongoing action.
        if not pause_player(cap.text) or self._next or self.body_context is None or self._started_at is None:
            return False
        now, mind = self.clock(), self.judging()
        body = self.body_context(now)
        if body.get("body") != "attending" or body.get("dancing") or not mind or not mind.in_company(now):
            return False
        if self._for_us(cap) or getattr(mind, "scene", None) is None:
            return False
        begin, end = self._started_at + cap.start / 1000, self._started_at + cap.end / 1000
        return pause_player(mind.scene.local_words(begin, end, dialogue=True))

    def _authorized_movement(self, cap, request, item):
        if item.get("name") == "body_action" and gpt_tools.holds_still(request) and self._other_player(cap):
            self._reply_function(item, accepted=False, status="superseded", reason="Their player, no request for you.")
            return False
        # A single Bidi interaction can span several speakers and emit the same
        # action with brand new IDs. A later acknowledgement is no new command.
        if not gpt_tools.holds_still(request) and not gpt_tools.lets_go(request) and cap.hers is None:
            words = " ".join(re.findall(r"\w+", cap.text.lower()))
            signature = json.dumps(
                [request[0], {k: v for k, v in request[1].items() if k not in ("with_sound", "correction")}],
                sort_keys=True,
            )
            previous = self.actions.get(signature)
            repeated = (
                previous is not None
                and previous != cap.ident
                and not (gpt_tools.ASKS.search(cap.text) or AGAIN.search(cap.text) or new_gesture(cap.text))
            )
            if (
                THANKS.fullmatch(words)
                or repeated
                or self._in_story(cap, request[0])
                or "look_around" in request[1]
                and not SCAN.search(cap.text)
                or (request[0] == "find_object" or quick_look(request) in ("left", "right", "voice"))
                and current_view(cap.text)
                or contrary_look(cap.text, quick_look(request))
                or request[0] == "direct_body"
                and conversational_gesture(cap.text, request[1])
                or self._declined(cap)
                or request[1].get("perform", {}).get("rules")
                and not standing_request(cap.text)
                or not self._for_us(cap, request)
                or only_released(cap.text)
                and request[1].get("purpose") != "release"
                or cap is not self.functions.turn
            ):
                self._reply_function(
                    item, accepted=False, status="superseded", reason="No new request for that action. Stay quiet."
                )
                return
            local = self._local_words(cap)
            if (
                self._unclear_movement == cap.ident
                or different_gesture(local, request)
                or different_gesture(cap.text, request)
            ):
                self._unclear_movement = cap.ident
                self._reply_function(item, accepted=False, status="unclear", reason=clarify_gesture(local, cap.text))
                return
            # The first call can be waiting for her voice. A second call
            # without the cue would replace it with an immediate silent
            # movement. Keep the original until another request arrives.
            move = self._voice_move
            if move and move.cap is cap and move.intent == signature and move.end == cap.end:
                if move.retry is None:
                    move.retry = item["call_id"]
                self._reply_function(item, accepted=False, status="already_handled", reason="Already accepted.")
                return False
            item["intent"] = signature, cap.ident
            if request[0] == "direct_body" and with_voice(cap.text, request[1]):
                item["speak_for"] = cap
        return True

    def _move(self, cap, request, item, now):
        if item["name"] in {"move", "perform", "dance"} and cap is not self._answered_voice:
            request = paired_speech(cap.text, request)
        if self._under_way(request, item, now):
            if gpt_tools.holds_still(request):
                self._give_up("Loopy was told to stop.")
            self._reply_function(item, accepted=False, status="already_handled", reason="Already under way here.")
            return
        if self._authorized_movement(cap, request, item):
            return super()._move(cap, request, item, now)

    def _withdraw_memory(self):
        if getattr(self.memory, "withheld_for_visit", False):
            return
        self.memory.withheld_for_visit = True
        self.memory.era += 1
        if self.errands is not None:
            self.errands.forget()
        if self.deep is not None:
            self.deep.forget()
        self.refresh()
        if self.album is not None:
            # Withdrawing retires the connection before a model request to
            # remove a picture can arrive. Retire trial photos locally too.
            self.album.withdraw_trial()

    def _dispatch(self, cap, request, item):
        # A pending receipt can elicit a guess before recall finishes. Keep the
        # native call open instead. The mic, speaker and local stop keep running.
        name, args = request
        if item.get("call_id") in self.cancelled:
            return
        if self.recall and self.recall.cap is cap and self.recall.private:
            if not (gpt_tools.holds_still(request) or gpt_tools.lets_go(request)):
                return self._reply_function(item, accepted=False, status="private", reason="Handled here. No lookup.")
        if not self.functions.patient and name in gpt_tools.MOVES and not self._authorized_movement(cap, request, item):
            return
        if (
            cap.hers is None
            and name in gpt_tools.OUTSIDE | gpt_tools.OUTLASTS | {"think_back", "where_is"}
            and args.get("action") != "forget"
            and self._in_story(cap, name)
        ):
            return self._reply_function(
                item,
                accepted=False,
                status="in_story",
                reason="No real place or record was requested. Use the conversation. In a game, invent the rest together.",
            )
        if (
            name in gpt_tools.OUTLASTS | gpt_tools.OUTSIDE | {"think_back", "where_is", "read_text", "deep_thought"}
            and not item.get("answered")
            and cap.hers is None
            and not (name == "take_picture" and args.get("what") == "hers")
            and (
                not self._ours(cap.start, cap.end)
                or not self._for_us(cap, request)
                or name == "follow_person"
                and (
                    self._declined(cap)
                    or args.get("who") != "by_itself"
                    and not (tracking_request(cap.text) or tracking_request(self._local_words(cap)))
                )
            )
        ):
            return self._reply_function(item, accepted=False, status="superseded", reason="No request for you.")
        if name == "keep_in_mind" and args.get("action") == "forget" and self.memory and not self.memory.keeps:
            if renaming(cap.text, self._local_words(cap)):
                return self._reply_function(
                    item,
                    accepted=False,
                    status="superseded",
                    reason="Use the new name in this visit. No deletion requested.",
                )
            self._withdraw_memory()
            return self._reply_function(item, accepted=False, status="withdrawn", result="Only for this visit.")
        if name in {"think_back", "deep_thought"} and getattr(self.memory, "withheld_for_visit", False):
            return self._reply_function(
                item, accepted=False, status="withdrawn", result="Set aside for this visit. Do not guess."
            )
        if name != "think_back":
            accepted = super()._dispatch(cap, request, item)
            if (
                accepted
                and name == "direct_body"
                and args.get("with_sound") == "voice"
                and item.get("speak_for") is cap
            ):
                self._voice_move = VoicedMove(cap, item["call_id"], item["intent"][0], cap.end)
            return accepted
        if self._withdrawn_turn is cap:
            return self._reply_function(item, accepted=False, status="withdrawn")
        read = self.recall
        if read and read.cap is cap and read.sent and read.offset == cap.end:
            return self._reply_function(item, accepted=False, status="already_handled")
        if read and read.cap is cap and not read.sent:
            if read.item is None and set(args) - {"question"} and not self._redirect(cap):
                # Only a native lookup knows such things as an exact date
                # or speaker. Discard the speculative answer in that case.
                self._start_lookup(cap, args, item)
            elif read.item is None:
                # A native call overtook the fallback. Keep the existing read,
                # give its result to this call, and never invite a second reply.
                read.item = item
                if read.answer is not None:
                    self._answer_lookup(read)
            else:
                self._reply_function(item, accepted=False, status="already_pending")
            return
        self._start_lookup(cap, args, item)

    def _prior_name(self, read):
        if not self._named:
            return
        earlier, subject, source = self._named
        cap = read.cap
        turns = list(self.functions.turns)
        if (
            earlier.scope == read.scope
            and earlier in turns
            and earlier is not cap
            and subject == name_subject(cap.text)
            and not any(
                c.truncated or set(re.findall(r"[\w'-]+", c.text.casefold())) & set(subject.split()[1:])
                for c in turns[turns.index(earlier) + 1 :]
                if c is not cap
            )
        ):
            return source

    def _start_lookup(self, cap, args, item=None):
        read = self.recall = Recall(cap, cap.scope, self._audience(), cap.end, self.clock() + OUTSIDE_S + 8, item)
        # Even a blocking call can arrive after the first words. Keep the
        # model's own query. Withdraw only an unheard start to this answer.
        if (
            item is not None
            and self.config.thinking_level == "MINIMAL"
            and cap is self.functions.turn is self._answered_voice
            and (spoken := self.captions.get("model"))
            and spoken.scope == cap.scope
            and spoken.told[0] >= cap.at
            and self._opening_buffered()
        ):
            self._discard_reply()
            read.withheld_at = self.clock()
            self._answered_voice = None
            self._observe("withheld_before_lookup")
        if self._redirect(cap):
            read.answer = {"status": "private", "text": REDIRECT}
            self._answer_lookup(read)
        elif len(self._errands) >= 4:
            read.answer = {"status": "busy"}
            self._answer_lookup(read)
        else:
            if item is None:
                args = dict(args, _visitor_question=True, _shelf_question=shelf_question(args["question"]))
                if source := self._prior_name(read):
                    args["_just_read"] = source
            self._errand(self._recall(read, args))

    def _still_asked(self, read):
        # Keep these reasons free of questions, retrieved material and
        # names. A wait followed by silence is otherwise hard to diagnose.
        if self.recall is not read:
            return False
        if not self._current() or not self.supervisor.is_current(read.scope):
            reason = "scope changed"
        elif self.clock() >= read.expires_at:
            reason = "expired"
        elif read.cap is not self.functions.turn:
            reason = "new turn"
        elif read.audience != (current := self._audience()):
            if not current or not read.audience or current[0] != read.audience[0]:
                reason = "book changed"
            elif (current[1].names, current[1].strangers) != (read.audience[1].names, read.audience[1].strangers):
                reason = "listeners changed"
            else:
                reason = "face visibility changed"
        elif read.photo and (not self.config.camera_enabled or self.album.revision != read.photo[0]):
            reason = "photo withdrawn"
        elif getattr(self.memory, "withheld_for_visit", False):
            reason = "memory withdrawn"
        elif CALLED_OFF.search(self.functions.since(read.cap, read.offset)[1]):
            reason = "called off"
        else:
            return True
        LOG.info("Live 1 withheld a lookup (%s)", reason)
        return False

    def _may_show_photo(self, read):
        # The photo can reach the video track before the text result. Its
        # permission must apply from the first frame, and through every await.
        if not self.config.camera_enabled or not self._still_asked(read):
            return False
        self._protect(read.audience)
        return True

    def _hold_photo(self, read, jpeg, revision):
        # Keep the bytes out of the text, log and result queue. A native
        # call can also overtake the passive read while the card is up.
        read.photo = (revision, jpeg)
        if read.item is None:
            self._album_revision = revision
            return False
        return True

    async def _recall(self, read, args):
        try:
            async with asyncio.timeout(OUTSIDE_S):
                if self.album is not None:
                    read.answer = await self.album.run(
                        "think_back",
                        args,
                        showing=lambda: self._may_show_photo(read),
                        attach=lambda jpeg, revision: self._hold_photo(read, jpeg, revision),
                    )
                    if read.answer["status"] == "not_for_them":
                        # A free-form denial can imply that the picture exists.
                        # Never forward the album's explanation or a picture.
                        read.photo = None
                        read.answer = {"status": "private", "text": REDIRECT}
                else:
                    read.answer = await self.memory.run("think_back", args)
                # The room can still include the person who just left. A
                # miss on "you and me" may mean the speaker was ambiguous.
                # Don't attach a name based on a voice or narrow the audience.
                if read.audience and read.answer.get("status") == "nothing":
                    room = read.audience[1]
                    if (
                        len(room.names) > 1
                        and not room.strangers
                        and re.search(
                            r"\b(?:you and (?:me|i)|me and you|the two of us|just us two)\b", read.cap.text, re.I
                        )
                    ):
                        read.answer = {
                            "status": "clarify",
                            "text": "Ask for a clue about the occasion. No names or guesses.",
                        }
        except Exception:
            read.answer = dict(status="unavailable")
        if self._current():
            self._answer_lookup(read)

    def _answer_lookup(self, read):
        if not self._still_asked(read):
            if read.item and read.item["call_id"] not in self.cancelled:
                self._reply_function(read.item, accepted=False, status="withdrawn")
            return
        if isinstance(read.answer, Recollection) and read.answer.source and (subject := name_subject(read.cap.text)):
            self._named = read.cap, subject, read.answer.source
        self._source(
            "tool_outcome", utterance=read.cap.ident, name="think_back", response={"status": read.answer["status"]}
        )
        if read.item:
            self._reply_function(read.item, accepted=True, **read.answer)

    def _redirect(self, cap):
        previous = next((c.text for c in reversed(self.functions.turns) if c is not cap), "")
        heard = (cap.text, self._local_words(cap))
        if self.memory and any(ABOUT_OTHERS.search(words) for words in heard):
            room = self.memory.room(self.clock())
            if room.strangers or not room.names:
                return True
        return any(in_confidence(words, previous) for words in heard)

    def _drop_read(self):
        if self.recall and (not self.recall.sent or self.recall.private or self.recall.replacing):
            # A cancellation can be followed by the rest of the first
            # speculative reply. Don't let it start the same lookup again.
            self._withdrawn_turn = self.recall.cap
        self.recall = None

    def _waiting_for_book(self):
        # Start while the model is deciding. If it tries to guess, the
        # unverified attempt must stay out of the speaker and history.
        cap = self.functions.turn
        if cap and self._withdrawn_turn is cap:
            return True
        if self.recall:
            # A recorded reply is all that anybody hears of a question about others. Without one her voice has the word once it has been asked to turn it down.
            return self.recall.cap is cap and (self.recall.private and self._recorded or self.recall.replacing or not self.recall.sent)
        if (
            self.memory
            and cap
            and not self.activity
            and not self.memory.withheld_for_visit
            and self._lookup_current(cap)
            and self.clock() - cap.at < 4
            and (
                self._redirect(cap)
                or self.config.thinking_level == "MINIMAL"
                and past_question(cap.text)
                and not self._in_story(cap, "think_back")
            )
            and not CALLED_OFF.search(cap.text)
            and self._ours(cap.start, cap.end)
            and self._for_us(cap, ("think_back", {}))
            and not self.functions.has_call(cap)
        ):
            self._start_lookup(cap, {"question": cap.text.strip()[-400:]})
            key = (
                "local_redirect" if self.recall.answer and self.recall.answer["status"] == "private" else "local_recall"
            )
            self.metrics[key] = self.metrics.get(key, 0) + 1
            return True
        return False

    def _local_line(self, read, key):
        """A vetted, context-free clip goes through the same queue and admission as streamed speech."""
        if (
            key not in kore.lines()
            or self.activity
            or self._ws.pcm
            or self.queued_audio_seconds
            or not self.silent
            or not self._still_asked(read)
            or not self._ours(read.cap.start, read.cap.end)
            or not self._for_us(read.cap)
            or no_voice(read.cap.text)
            or not self._may_speak(self.clock())
        ):
            return False
        self._queue_line(key, read.cap)
        return True

    def _queue_line(self, key, cap):
        words, pcm = kore.lines()[key]
        self._caption("model", words)
        self._ws.pcm.extend(pcm)
        self._reply_finished = True
        self._observe("local_reply", kind_of_reply=key, event_utterance=cap.ident)

    def _missed_giggle(self, move):
        """A second silent call can replace the whole vocal part of a requested giggle."""
        cap = move.cap
        waiting = getattr(self.outputs, "waiting_for_sound", None)
        now = self.clock()
        if (
            "giggle" not in kore.lines()
            or self.config.thinking_level != "MINIMAL"
            or cap is not self.functions.turn
            or cap is not self._answered_voice
            or cap.end != move.end
            or move.had_output
            or not LAUGHTER.fullmatch(cap.text.strip())
            or not re.search(r"\bgiggle\b", cap.text, re.I)
            or not waiting
            or (waiting.id, waiting.scope) != (move.ident, cap.scope)
            or not self.supervisor.permits(waiting)
            or move.ident in self.cancelled
            or move.retry in self.cancelled
            or self.busy
            or self._permission_changed()
            or not self._room_quiet(now)
            or not self._lookup_current(cap)
            or not self._ours(cap.start, cap.end)
            or not self._for_us(cap)
            or self._declined(cap)
            or no_voice(self._local_words(cap))
            or not self._may_speak(now)
        ):
            return
        # Use the same speaker clock as the live voice. Only the original
        # writer can start the movement, when these samples actually play.
        self._queue_line("giggle", cap)

    def _keep_private(self, read):
        # Even after the most careful instruction she may say "they
        # haven't". Withhold the whole remote reply, including late audio,
        # whether or not the model proposed a lookup.
        if not self._still_asked(read):
            self._drop_read()
            return
        key = deflection(read.cap.text, self._redirects)
        if self._local_line(read, key):
            self._redirects += 1
            read.local = read.sent = True
            self.correct(f"The visitor heard only this from you: {kore.lines()[key][0]} Leave it there.")
            self.pending[-1].awaiting = self._opportunity()

    def _acknowledge_wait(self, read, now):
        # Do not ask a guest to wait for an answer we may have to
        # withdraw. A mixed room can change while the store is reading.
        room = read.audience and read.audience[1]
        if not room or room.strangers or len(room.names) != 1 or not room.face:
            return
        # A slow search can take longer than a person is willing to wait
        # without any sign she heard them. Give it a moment first.
        if (
            not read.local
            and read.answer is None
            and self.config.thinking_level == "MINIMAL"
            and now - read.cap.at > 1.45
            and now - self._paused_at > 12
            and self._answered_voice is not read.cap
            and self._local_line(read, ("wait", "hmm", "second")[self._pauses % 3])
        ):
            self._paused_at = now
            self._pauses += 1
            read.local = True

    def _can_replace(self, read, now):
        # Only a reply muted from its very first packet can be replaced.
        # Give a blocking native call time to overtake the speculative read.
        return (
            self.config.thinking_level == "MINIMAL"
            and self.busy
            and read.withheld_at is not None
            and now - read.withheld_at >= 0.75
            and self._answered_voice is not read.cap
            and not self.functions.has_call(read.cap)
            and self._room_quiet(now)
        )

    async def _offer_recall(self, read):
        if (
            not self._still_asked(read)
            or not self._ours(read.cap.start, read.cap.end)
            or not self._for_us(read.cap)
            or no_voice(read.cap.text)
        ):
            self._drop_read()
            return
        text = "Your last attempt was unheard. " + REDIRECT if read.private else (
            "Your last attempt was unheard. This is the answer from think_back for the people here. "
            "Answer just their memory question now, without another lookup. Use only the evidence below. "
            "For clarify, ask for a clue. For nothing, say you don't recall. "
            + json.dumps(read.answer, ensure_ascii=False)
        )
        # The old reply can have audio in flight until its turnComplete.
        # Set both flags before yielding, even for a very fast connection.
        read.replacing = self.busy
        read.sent = True
        await self._send_update(
            Update(
                uuid4().hex,
                text,
                read.audience,
                True,
                ("memory:recall:" if read.answer["status"] == "found" else "reply:recall:") + read.cap.ident,
                read.scope,
                read.expires_at,
                permissions=self._allowed_for(read.answer),
            )
        )

    def _was_missed(self, now):
        if not self.recall or self.recall.sent:
            super()._was_missed(now)

    def _lookup_permission(self, name):
        audience = self._audience()
        return lambda: audience == self._audience()

    def _lookup_reply(self, cap, name, item):
        # With a pending receipt the voice may insist that she doesn't
        # know the town while the map already has it. Keep this short call
        # open. The microphone, local stops and other errands stay live.
        if name != "whereabouts" or self.config.thinking_level != "MINIMAL" or cap.hers is not None:
            return None
        allowed = self._lookup_permission(name)
        era = self.outside.era

        def current():
            return self.outside.era == era and allowed() and self._lookup_current(cap)

        def reply(found):
            if item["call_id"] in self.cancelled or not self.supervisor.is_current(cap.scope):
                return
            if found is None or not current():
                return self._reply_function(item, action=name, accepted=False, status="withdrawn")
            accepted = found["status"] in {"found", "kept"}
            item["applicable"] = current
            self._source("tool_outcome", utterance=cap.ident, name=name, response=dict(status=found["status"]))
            self._reply_function(item, action=name, accepted=accepted, **found)

        return reply

    def _send_context(self, item):
        # Retain the host predicate and original expiry through the last await.
        text = item.text
        if item.response and (item.provenance or "").startswith("look:"):
            text = search_perspective(text)
        (self.invite if item.response else self.tell)(text, provenance=item.provenance)
        self.pending[-1].context = item
        self.pending[-1].expires_at = item.expires_at

    def invalidate_context_prefix(self, prefix):
        for update in getattr(self, "pending", ()):
            if update.provenance and update.provenance.startswith(prefix):
                self.context_deliveries[update.provenance] = "superseded"
        if hasattr(self, "pending"):
            self.pending = deque(u for u in self.pending if not (u.provenance or "").startswith(prefix))
        super().invalidate_context_prefix(prefix)

    def _quick_result(self, text):
        self.tell(text)

    def _function_result(self, item, result):
        if item.get("name") in gpt_tools.BODY and result.get("status") == "already_handled":
            self._moved_at = self.clock()
            self._waiting = None
        if result.get("accepted") and "intent" in item:
            intent, turn = item["intent"]
            self.actions[intent] = turn
        if not self._context_refresh_requested and item["call_id"] not in self.cancelled:
            self.results.append(
                (
                    dict(id=item["call_id"], name=item["name"], response={"result": result}),
                    self._audience(),
                    self.supervisor.snapshot.scope,
                    item.get("speak_for"),
                    item.get("applicable"),
                )
            )

    def _opportunity(self):
        return self._user_number, self._admitted_utterance, self._moved_at

    def _unheard_note(self, content):
        # The other voice receives a repair immediately. Ours may have
        # answered the rest of the sentence by the time the room is quiet.
        self.correct(content)
        self.pending[-1].awaiting = self._opportunity()

    def _bring_up(self, content):
        if self.will is not None:
            self.will.brought_up(self.clock())
        self.pending = deque(u for u in self.pending if u.awaiting is None or not u.invite)
        self.invite(content)
        self.pending[-1].awaiting = self._opportunity()

    @staticmethod
    def _allowed_for(answer):
        # Photos, verbatim history, private speech and untyped results keep
        # the exact audience check. A regular book read has an ACL per line.
        return answer.permissions if isinstance(answer, Recollection) else None

    def _protect(self, audience, permissions=None):
        if self.protected is None:
            self._permissions = permissions
        elif self._permissions and permissions:
            self._permissions = tuple(dict.fromkeys((*self._permissions, *permissions)))
        else:
            self._permissions = None  # a later ordinary read never loosens a confidence
        self.protected = audience

    def _protect_local_speech(self):
        # A live caption may stop at "Loopy" while the local recognizer
        # already has "this stays between us". Do this before any caption
        # or reply is required. Keep only the first audience of each phrase.
        if self._started_at is None or (self.protected is not None and not self._permissions):
            return
        scene = getattr(self.judging(), "scene", None)
        if not hasattr(scene, "local_revision"):
            return
        revision = scene.began, scene.local_revision
        if self._local_revision == revision:
            return
        self._local_revision = revision
        previous, self._local_listeners = self._local_listeners, {}
        for began, words in scene.local_phrases(self._started_at):
            audience = previous.get(began) or self._audience()
            self._local_listeners[began] = audience
            if confided(words):
                self._protect(self.protected or audience)
                return

    def _permission_changed(self):
        if self.memory is None:
            return False
        self._protect_local_speech()
        if self.memory.era != self.memory_era:
            reason = "book revision"
        elif self._album_revision is not None and self.album.revision != self._album_revision:
            reason = "album revision"
        elif self.protected:
            previous = self.protected[1]
            room = self._audience()[1]
            if room.names != previous.names or room.strangers != previous.strangers:
                reason = "listeners"
            elif room.face == previous.face:
                return False
            elif (
                self._permissions
                and room.names
                and not room.strangers
                and self.clock() - getattr(self.memory, "beside_at", float("-inf")) > NEAR_S
                and all(room.may_hear(permission) for permission in self._permissions)
            ):
                # The same identified listener glanced away. The book only
                # allows this for shared material, never a one-person secret.
                return False
            else:
                reason = "face visibility"
        else:
            return False
        if self._revocation is None:
            self._revocation = reason
            LOG.info("Live 1 retiring the connection after a change in %s", reason)
        return True

    def _may_speak(self, now, waited=False):
        allowed = super()._may_speak(now, waited)
        if not allowed:
            return allowed
        cap = self.functions.turn
        if not cap or now - cap.at >= 8:
            return True
        if no_voice(cap.text):
            return False
        if now < self._due:
            return True
        # A long Bidi caption may belong to several people. Hearing Loopy's
        # name quoted back is no opening. A stop still reaches the body.
        if not self._for_us(cap):
            return False
        refused = self._declined(cap)
        if gpt_tools.STOPS.search(cap.text) or refused:
            mind = self.judging()
            line = mind and mind.meant()
            if line and "alone" not in line[3] and mind.in_company(now):
                # Kore can ask "nod or not?" in company too, but only
                # after both the listener and the floor gave her the turn.
                if line[1] != "loopy" or (refused and not ambiguous_nod(cap.text)):
                    return False
        return True

    def _has_floor(self, pcm, peak):
        if self._permission_changed():
            self.request_context_refresh()
            return False
        return super()._has_floor(pcm, peak)

    def _queue_pcm(self, data, scope):
        if self._audio_turn != self._utterance_number:
            self._audio_turn, self._queued_at = self._utterance_number, self.clock()
        if isinstance(self.playback_words, kore.SpokenCounts):
            # Mark before pcm_receipt advances the estimated playback position.
            self.playback_words.packet(f"{scope.epoch}:{scope.revision}:a:{self._utterance_number}", data)
        super()._queue_pcm(data, scope)

    def _opening_buffered(self):
        """Use the same conservative speaker reserve as FirstWords."""
        if getattr(self.outputs, "speech_audible", False):
            return False
        if self._audio_turn != self._utterance_number:
            return not self.outputs.speech_pending
        return self.clock() - self._queued_at < self.config.reserve_s - 0.05

    def _revoke_pcm(self):
        self._audio_turn = self._queued_at = None
        if isinstance(self.playback_words, kore.SpokenCounts):
            self.playback_words.reset()
        if self._ws is not None:
            self._ws.reset_audio()
        super()._revoke_pcm()

    def request_context_refresh(self):
        self._cast = None
        self.recall = None
        if hasattr(self, "pending"):
            for update in self.pending:
                if update.provenance:
                    self.context_deliveries[update.provenance] = "superseded"
            self.pending.clear()
            self.results.clear()
        super().request_context_refresh()

    async def _control_loop(self):
        while self.ready:
            if self._current():
                now = self.clock()
                if (self.busy or self.activity) and now - self.last_event > 30:
                    self._rollover("live1_reasoning_timeout")
                if self._permission_changed():
                    self.request_context_refresh()
                    continue
                if self.results:
                    result, audience, scope, cue, applicable = self.results.popleft()
                    if result["id"] not in self.cancelled:
                        recall = self.recall if result["name"] == "think_back" else None
                        if (
                            self._audience() != audience
                            or not self.supervisor.is_current(scope)
                            or applicable is not None
                            and not applicable()
                            or result["name"] == "think_back"
                            and (
                                not recall
                                or not recall.item
                                or recall.item["call_id"] != result["id"]
                                or not self._still_asked(recall)
                            )
                        ):
                            result["response"] = {"result": {"accepted": False, "status": "withdrawn"}}
                        elif result["name"] == "whereabouts" and result["response"]["result"].get("town"):
                            self._protect(audience)
                        elif result["name"] == "think_back" and result["response"]["result"].get("status") == "found":
                            self._protect(audience, self._allowed_for(recall.answer))
                            if recall.photo:
                                # Only after rechecking the current listener,
                                # call, revision and cancellation, just above.
                                self._album_revision, jpeg = recall.photo
                                result = attach_photo(result, jpeg)
                            if recall.withheld_at is not None:
                                # Bidi can issue a blocking call mid-sentence.
                                # Only the part after the call will be audible.
                                result["response"]["result"]["delivery"] = (
                                    "Your words before the lookup were unheard. Start the answer afresh. "
                                    "Give the name or fact they asked for in one complete sentence."
                                )
                        if (
                            self.config.thinking_level == "MINIMAL"
                            and result["name"] in gpt_tools.BODY
                            and isinstance(result["response"]["result"], dict)
                            and (
                                result["response"]["result"].get("accepted")
                                or result["response"]["result"].get("status") in {"already_handled", "superseded"}
                            )
                        ):
                            result["scheduling"] = "SILENT"
                            if (
                                cue
                                and result["response"]["result"].get("accepted")
                                and cue is self.functions.turn
                                and cue is not self._answered_voice
                                and self._lookup_current(cue)
                                and not self.activity
                            ):
                                # Success usually needs no voice. A count or a
                                # greeting with a gesture needs exactly one.
                                self._answered_voice = cue
                                result["scheduling"] = "WHEN_IDLE"
                                result["response"]["result"] = dict(
                                    result["response"]["result"], result=voice_after_action(cue.text)
                                )
                        await self._ws.send({"toolResponse": {"functionResponses": [result]}})
                        if self._voice_move and result["id"] == self._voice_move.retry and audience == self._audience():
                            self._missed_giggle(self._voice_move)
                        if recall and recall.item and recall.item["call_id"] == result["id"]:
                            recall.sent = True
                elif (read := self.recall) and read.private and self._recorded and not read.local:
                    self._keep_private(read)
                elif (read := self.recall) and not read.sent:
                    if not self._still_asked(read):
                        self._drop_read()
                    elif read.answer is None:
                        self._acknowledge_wait(read, now)
                    elif read.item is None and (self._quiet(now) or self._can_replace(read, now)):
                        await self._offer_recall(read)
                elif self.pending and self._quiet(now):
                    await self._send_update(self.pending.popleft())
            await asyncio.sleep(0.01)

    async def _send_update(self, update):
        game = update.provenance == "memory:game"
        mind = self.judging() if game else None
        if (
            not self.supervisor.is_current(update.scope)
            or game
            and (not self._cast or mind and mind.in_company(self.clock()))
            or self.clock() >= update.expires_at
            or update.audience != self._audience()
            or update.awaiting is not None
            and update.awaiting != self._opportunity()
            or update.visible is not None
            and update.visible != self.reminder.visible(self.clock())
            or update.context is not None
            and not self._context_current(update.context)
        ):
            self._orientation_result(update.ident, False)
            if update.provenance:
                self.context_deliveries[update.provenance] = "discarded"
            return
        # Register before the socket await, so an in-flight withdrawal also
        # retires this session. A write is never evidence of comprehension.
        if update.provenance:
            self._external_context_sent.add(update.provenance)
        if (update.provenance or "").startswith(("outside:", "memory", "activity:")):
            self._protect(update.audience, update.permissions)
        if update.invite:
            self.invited = self.clock()
            await self._ws.send({"realtimeInput": {"text": "[Invitation] " + update.text}})
        else:
            await self._ws.send(background("[Local observation] " + update.text))
        if not self._current() or self._context_refresh_requested:
            if update.provenance:
                self.context_deliveries[update.provenance] = "superseded"
            return
        self._orientation_result(update.ident, False, written=True)
        if update.provenance:
            self.context_deliveries[update.provenance] = "sent"
            self._observe(
                "context_delivery",
                provenance=update.provenance,
                activity_id=getattr(update.context, "activity_id", None),
                status="sent",
            )

    def _settle(self, role, cap):
        super()._settle(role, cap)
        if role != "user":
            return
        mind = self.judging()
        now, audience = self.clock(), self._audience()
        unavailable = (
            self._context_refresh_requested
            or cap.truncated
            or not self.supervisor.is_current(cap.scope)
            or self.memory
            and self.memory.withheld_for_visit
            or mind
            and mind.in_company(now)
            or audience
            and len(audience[1].names) > 1
            or cap.speakers
            and len({s.speaker for s in cap.speakers.spans}) > 1
            or not self._ours(cap.start, cap.end)
            or OUT_OF_GAME.search(cap.text.casefold())
        )
        old = self._cast
        if unavailable or old and (now > old.expires_at or audience != old.audience or cap.scope != old.scope):
            self._cast = None
            self.pending = deque(u for u in self.pending if u.provenance != "memory:game")
        if unavailable:
            return
        if roles := game_parts(cap.text, self._cast and self._cast.roles):
            self._cast = Game(roles, audience, cap.scope, now + 120)
            note = game_note(roles)
        elif actions := story_actions(cap.text, self._cast and self._cast.verbs):
            self._cast = Game(None, audience, cap.scope, now + 120, story_verbs(actions))
            note = story_note(actions)
        else:
            return
        self.pending = deque(u for u in self.pending if u.provenance != "memory:game")
        self.tell(note, provenance="memory:game")
        self.pending.appendleft(self.pending.pop())

    def _caption(self, role, text):
        if not isinstance(text, str) or not text:
            return
        now = self._offset()
        end = self._mic_end if role == "user" and self._mic_end else now
        end = max(self.last_ms.get(role, 0) + 1, end)
        start = self._mic_start if role == "user" and self._mic_start is not None else end - 100
        start = min(end - 1, max(start, self.last_ms.get(role, 0)))
        self.last_ms[role] = end
        self._delta(role, dict(start_ms=start, end_ms=end, delta=text))
        if role == "user" and self._voice_move and self._voice_move.cap is not self.functions.turn:
            # The next reply mustn't set off a gesture whose voice never
            # came. A new request can just change mood ("now be sad"),
            # without a movement of its own to displace the old one.
            cap, ident = self._voice_move.cap, self._voice_move.ident
            self._voice_move = None
            waiting = getattr(self.outputs, "waiting_for_sound", None)
            if waiting and waiting.id == ident and waiting.scope == cap.scope:
                if self.supervisor.revoke_effect(ident, scope=cap.scope).accepted:
                    self._observe("superseded_before_sound", event_id=cap.ident)
                    self.correct("The previous gesture was waiting for your voice. It never started. Leave it there.")
        if role == "user" and self.memory:
            if self.recall and self.recall.cap is not self.functions.turn:
                self._drop_read()
            words = self.functions.turn.text if self.functions.turn else text
            if confided(words):
                self._protect(self.protected or self._audience())
            if not self.memory.keeps and (what := to_forget(words)) and (what != "that" or FORGET_RECORD.search(words)):
                # A read-only visit cannot erase anything. Fail closed even
                # if no tool call arrives or a previous answer is in flight.
                self._withdraw_memory()

    def _interrupted(self):
        self._reading_directions = False
        self.supervisor.interrupt()
        self._revoke_pcm()
        self._observe("interrupted")
        self.metrics["interruptions"] += 1
        self._stash.clear()
        self._floor = None
        self._last_remote_voice = float("-inf")
        if cap := self.captions.pop("model", None):
            self._source("transcript_final", role="model", utterance=cap.ident, status="interrupted")
            self._publish("model", cap, provisional=False, status="interrupted")
            self._utterance_number += 1
        if cap := self.captions.get("user"):
            cap.scope = self.supervisor.snapshot.scope
        self.busy = False

    def _silent_output(self, text):
        """Keep a stop silent even if the output audio precedes its transcript.

        Separately, a late caption can expose a spoken stage direction. Cancel
        any remaining sound in that case, leaving the body and its receipts alone.
        Sound that already reached the loudspeaker cannot be withdrawn.
        """
        cap = self.functions.turn
        if cap and self.clock() - cap.at < 8 and no_voice(cap.text):
            return True
        if self._reading_directions:
            return True
        spoken = self.captions.get("model")
        if not text:
            return False
        tail = (spoken.text[-128:] if spoken else "") + text
        if not STAGE_DIRECTION.search(tail) and self._directions.isdisjoint(phrases(tail)):
            # Only the opening packet may start a wait. A later match
            # mustn't insert a pause into a sentence already on the speaker.
            if self._ws.hold_until or spoken is None and self._opening_buffered():
                if possible_direction(self._directions, tail):
                    self._ws.hold_until = self._ws.hold_until or time.monotonic() + 0.6
                else:
                    self._ws.hold_until = 0.0
            return False
        self._reading_directions = True
        self._discard_reply()
        self._observe("withheld_directions")
        return True

    def _discard_reply(self):
        """Retract only the current voice. Motion, user input and tools stay live."""
        effect = self._speech_effect
        self._revoke_pcm()
        if effect is not None:
            self.supervisor.revoke_effect(effect.id)
        self._stash.clear()
        self._floor = None
        self._reply = ""
        self._last_remote_voice = float("-inf")
        if spoken := self.captions.pop("model", None):
            spoken.settled.set()
            self._source("transcript_final", role="model", utterance=spoken.ident, status="interrupted")
            self._utterance_number += 1

    async def _events(self):
        while self.ready:
            event = await self._ws.recv()
            if not self._current():
                continue
            try:
                self._receive(event)
            except (KeyError, ValueError, TypeError, AttributeError, IndexError):
                self._abort("live1_invalid_event", recoverable=True)

    def _receive(self, event):
        if self._permission_changed():
            self.request_context_refresh()
            return
        if activity := event.get("voiceActivity"):
            self.activity = activity["type"] == "ACTIVITY_START"
            self.last_event = self.clock()
            if self.activity:
                self._speech_start(activity)
                self.spoken_at = self._offset()
                self._drop_read()
            else:
                # Allow the first reasoning or output packet to arrive before
                # declaring the gap between end of speech and reply a pause.
                self.invited = self.clock()
        if "goAway" in event:
            self._rollover("live1_go_away")
        if usage := event.get("usageMetadata"):
            self._ws.usd += usage_usd(usage)
            self._ws.generations += 1
            if self.reminder and usage.get("promptTokenCount", 0) > 0:
                # Reasoning turns can bill several prompts in one usage packet.
                # A momentary spike (sometimes >128k) is no evidence of a
                # compaction. Follow the lower envelope of recent generations.
                self.prompt_sizes.append(usage["promptTokenCount"])
                if self.reminder.usage({"context_window": {"usage_ratio": min(self.prompt_sizes) / 131072}}):
                    self._orientation_sent.clear()
                    self._told_time, self._told_shown = None, False
        sc = event.get("serverContent", {})
        if sc or "toolCall" in event:
            self.last_event = self.clock()
        replacing = self.recall and self.recall.replacing
        if sc.get("interrupted") and not replacing:
            self._interrupted()
        if text := sc.get("inputTranscription", {}).get("text"):
            self._caption("user", text)
        if self._context_refresh_requested:
            return
        if activity and not self.activity and not sc.get("interrupted"):
            self._waiting_for_book()
        output = sc.get("modelTurn") or sc.get("outputTranscription")
        if self._voice_move and (output or sc.get("interrupted")):
            self._voice_move.had_output = True
        muted = bool(output and self._waiting_for_book())
        if muted and (read := self.recall) and read.withheld_at is None:
            read.withheld_at = self.clock()
        spoken = sc.get("outputTranscription", {}).get("text", "")
        if not sc.get("interrupted") and output and not muted and not self._silent_output(spoken):
            for part in sc.get("modelTurn", {}).get("parts", ()):
                if self._ws.receive_audio(part):
                    self._answered_voice = self.functions.turn
            if spoken:
                self._answered_voice = self.functions.turn
                self._caption("model", spoken)
        ids = event.get("toolCallCancellation", {}).get("ids", [])
        if not isinstance(ids, list) or not all(isinstance(i, str) and 0 < len(i) <= 256 for i in ids):
            raise ValueError
        if ids:
            self.cancelled.update(ids)
            if self.recall and self.recall.item and self.recall.item["call_id"] in ids:
                self._drop_read()
            self._next = deque(entry for entry in self._next if entry[2].get("call_id") not in self.cancelled)
            if self._awaiting_coordination and self._awaiting_coordination[2].get("call_id") in self.cancelled:
                self._awaiting_coordination = None
            for ident in self.cancelled & self.functions.requests.keys():
                self.functions.requests[ident].pending.clear()
        if len(self.cancelled) >= self.config.max_call_ids:
            self._rollover("live1_call_limit")
        for call in event.get("toolCall", {}).get("functionCalls", ()):
            if not isinstance(call["id"], str) or not 0 < len(call["id"]) <= 256 or not isinstance(call["name"], str):
                raise ValueError
            if call["id"] in self.cancelled:
                continue
            cap = self.functions.turn
            if call["id"] in self.functions.calls:
                continue
            if self.activity and (not cap or cap.end < self.spoken_at):
                self.functions.calls.add(call["id"])
                self._function_result(
                    dict(call_id=call["id"], name=call["name"]), dict(status="superseded", accepted=False)
                )
                continue
            request = self.functions.native_call(
                call, self.supervisor.snapshot.scope, self.clock(), cap.end if cap else self._offset()
            )
            if request:
                self._reserve_accent(cap, request)
            if len(self.functions.calls) >= self.config.max_call_ids:
                self._rollover("live1_call_limit")
        status = sc.get("interactionStatus") or event.get("interactionStatus")
        if not status and self.config.thinking_level == "MINIMAL" and sc.get("turnComplete"):
            status = "IDLE"
        if status == "IDLE":
            self._reading_directions = False
            self._ws.hold_until = 0.0
            if self.recall and self.recall.replacing:
                self.recall.replacing = False
                self.invited = self.clock()
                return
            self._reply_finished = True
            self.busy = False
            self.invited = float("-inf")
        elif status == "IN_PROGRESS" or sc.get("modelTurn") or event.get("toolCall"):
            self.busy = True

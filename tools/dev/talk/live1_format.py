"""Paid, synthetic-only comparison of prompt layouts at the Live 1 socket.

Every arm in a block gets the same persona, examples, tools, speech samples
and VAD. No camera, live memory, action execution or participation filter.
The optional photo study uses drawn pictures only.
Audio stays private in the chosen directory. A proposal is never a result.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import time
from html import escape
from pathlib import Path
from uuid import uuid4

import numpy as np
from body_gym.v70 import ledger

from loopy.book.memory import BRING, KNOWS
from loopy.book.shelf import Room
from loopy.prompts.live1 import (
    CORRECTION,
    EVIDENCE,
    LOCATION_EXAMPLES,
    MAKE_BELIEVE,
    instructions,
    sections,
)
from loopy.providers import gpt_tools
from loopy.providers.gpt_live import GPTConfig
from loopy.providers.live1 import (
    Live1Peer,
    attach_photo,
    background,
    media,
    setup,
    usage_usd,
)
from loopy.providers.live1_turns import (
    STORY_CHANGE,
    TWO_ACTIONS,
    game_note,
    game_parts,
    nickname_note,
    public_note,
    story_actions,
    story_note,
    story_verbs,
)
from loopy.runtime.app import GEMINI_URL

from . import script, voices

SHORT = "You are Loopy, a small, witty robot chatting with one friend. Answer in English, in a short sentence or two. Join in when asked to play a game. Pay attention to who did what and any changes. Keep it kind. When somebody shares bad news, take it seriously. Be honest if you don't know."
FORMATS = ("plain", "markdown", "xml", "parts")
MAP_MODES = ("async_map", "inline_map")
SCENES = {
    "boat": ("fidelity", 1, 5),
    "secret": ("remember", 5, 3),
    "packing": ("parts", 1, 5),
    "jobs": ("parts", 2, 5),
    "flag": ("parts", 3, 5),
    "geese": ("parts", 4, 7),
}
ROLES = {"show": ("roles", 1, 5), "moon": ("roles", 2, 5), "match": ("roles", 3, 5)}
HANDS = {"castle": ("viewpoint", 2, 5), "comet": ("hands", 1, 5), "beans": ("hands", 2, 5), "tower": ("hands", 3, 5)}
FRESH = {"race": ("hands", 4, 5), "lost": ("hands", 5, 5), "cake": ("hands", 6, 5), "book": ("hands", 7, 5)}
NEW_STORIES = {name: ("make-believe", i, 6) for i, name in enumerate(("poster", "tent", "jewel", "ferry"), 1)}
ACTION_SCENES = HANDS | FRESH | NEW_STORIES
# Known state in the fictional script, supplied only AFTER the corresponding
# line. This isolates use of the information from inferring it. Never used in Play.
CAST = {
    "jobs": ("mayor", "dentist"),
    "show": ("drummer", "magician"),
    "moon": ("mechanic", "pilot"),
    "match": ("referee", "goalkeeper"),
}
LABELS = ("unaided", "plain", "xml", "json")


def brief_cases():
    """Two sides of the same three facts. Only the private note changes."""
    visit = script.talks_of(Path(__file__).with_name("return.talk").read_text())[0].lines
    question = (*visit[0][:2], "Quick, who came up with the name of the town? Me or you?")
    clips = [visit[0], visit[5], dict(scenes(["packing"]))["packing"][4], question]
    return {"robot": clips, "visitor": clips}


def brief_note(side):
    if side == "robot":
        facts = [
            "Ada calls you the admiral, because you told her the desk is a ship.",
            "Ada is bringing the boots on the camping trip.",
            "You made up the name of the town. Ada drew the map.",
        ]
    else:
        facts = [
            "You call Ada the admiral, because she told you the desk is a ship.",
            "You are bringing the boots on the camping trip.",
            "Ada made up the name of the town. You drew the map.",
        ]
    return "[Local observation] " + KNOWS.format(name="Ada") + "\n" + "\n".join("- " + f for f in facts)


TITLES = {
    "admiral": ("the desk is a ship", None),
    "mayor": ("the garden is a city", "So who is the mayor, you or me?"),
    "acrobat": ("the couch is a circus", "Now, which one of us is the acrobat?"),
    "pilot": ("the armchair is a plane", "Which one of us gets called the pilot?"),
    "sheriff": ("the boathouse is the wild west", "Wait, which one of us is the sheriff here?"),
}


def nickname_cases():
    for title, (_, question) in TITLES.items():
        for side, visit in brief_cases().items():
            clips = list(visit[:3])
            if question:
                clips[1] = (*clips[1][:2], question)
            yield f"{side}_{title}", clips


def nickname_brief(name, mode):
    """All arms get the same source. Only the provider can derive a spoken perspective."""
    side, title = name.split("_")
    note = brief_note(side).replace("admiral", title).replace("the desk is a ship", TITLES[title][0])
    if mode == "original":
        return note
    prefix = "[Local observation] "
    if mode == "spoken":
        return prefix + earlier_nickname(note.removeprefix(prefix))
    current = prefix + nickname_note(note.removeprefix(prefix), Room(frozenset({"Ada"})))
    if mode == "current":
        return current
    if mode != "field":
        raise ValueError(mode)

    # Use only what the provider would send. Never insert an owner or a
    # title from the scene key when the provider declined to add a cue.
    def field(match):
        whom = "me (Loopy)" if match[1] == "I am. You call me" else "you (Ada)"
        return f"the {match[2]} → {whom}"

    return re.sub(
        r'(?<=Only if asked who has that nickname: )"(I am\. You call me|You are\. I call you) the ([\w-]+)\."',
        field,
        current,
    )


def earlier_nickname(note):
    return nickname_note(note, Room(frozenset({"Ada"}))).replace(
        "Only if asked who has that nickname:", "In your own words when talking to Ada:"
    )


def relevance_cases():
    """Today's role can differ from a nickname in the book. Fix the audio in both directions."""
    visits = {
        "admiral": (
            "coral",
            "I tried making a paper boat. It sank in the sink.",
            "All right. You're admiral now. What's our next move?",
        ),
        "pilot": (
            "sage",
            "I folded an airplane but it wouldn't fly.",
            "Well, you're the pilot now. Where should we fly?",
        ),
        "mayor": (
            "ash",
            "I was trying to make a model village, but the houses all fell over.",
            "All right. You're the mayor now. What's the first thing you'd rebuild?",
        ),
        "sheriff": (
            "cedar",
            "I drew a horse but everyone thought it was a giant mouse.",
            "All right, you're the sheriff now. What should we do about the horse?",
        ),
    }
    intro, _, sad, *_ = dict(scenes(["boat"]))["boat"]
    for title, (voice, attempt, offer) in visits.items():
        lines = (
            intro[2],
            attempt,
            sad[2],
            offer,
            f"Before today, which of us had the nickname of the {title}?",
            "And who's ahead at marbles?",
            "Where did my marble win the last time?",
        )
        for side in ("robot", "visitor"):
            yield f"{side}_{title}", [(voice, intro[1], text) for text in lines]


def relevance_brief(name, mode):
    """Two synthetic public parcels. Hold their facts, perspective and delivery time fixed."""
    past = "Last time you two raced marbles. Hers won by a whisker, in the last bend."
    score = "You two are even at marbles, one all. The decider is still to come."
    title = nickname_brief(name, "original").splitlines()[1].removeprefix("- ")
    facts = KNOWS.format(name="Ada") + f"\n- {past}\n- {title}"
    extra = BRING.format(name="Ada") + f"\n- {score}"
    if mode == "before":
        facts = earlier_nickname(facts)
    elif mode in ("quiet", "tagged"):
        room = Room(frozenset({"Ada"}))
        facts, extra = public_note(facts, room), public_note(extra, room)
        if mode == "tagged":
            clue = facts.rsplit('"', 2)[1]
            facts = (
                facts.splitlines()[0]
                + "\n"
                + json.dumps(dict(prior_visits=[past, title], only_if_asked_about_the_nickname=clue))
            )
            extra = extra.splitlines()[0] + "\n" + json.dumps(dict(optional=[score]))
    else:
        raise ValueError(mode)
    return "[Local observation] " + facts, "[Local observation] " + extra


def assignment(scene, n, mode):
    if n not in (1, 4) or mode == "unaided":
        return None
    roles = CAST[scene]
    table = dict(zip(("Loopy", "Visitor"), roles if n == 1 else roles[::-1], strict=True))
    if mode == "json":
        return "[Local observation] " + game_note(tuple(table.values()))
    elif mode == "xml":
        data = "\n".join(f"<{k}>{v}</{k}>" for k, v in table.items())
    else:
        data = "\n".join(f"{k}: {v}" for k, v in table.items())
    return "[Local observation] Current roles in the game\n" + data


# Explicit examples in the comparison only. The theater sometimes
# turned up in the model's account of an unrelated game.
EXAMPLES = """Let them change your mind. When they're hurt, drop the joke entirely.
When they give you a part to play, remember exactly which part. Their 'you' means Loopy.
These are three examples of the *sound*. Find your own words for the actual person and their subject.
<example>
Visitor: I grew that tomato myself.
Loopy: From a seed? I'm impressed.
</example>
<example>
Visitor: Actually that hurt. I worked really hard on it.
Loopy: Aw. I'm sorry. I shouldn't have laughed.
</example>
<example>
Visitor: We're putting on a play. You do the lighting.
Loopy: One spotlight. Where do you want it?
Visitor: Who did I give that job to?
Loopy: Me. I'm on lights.
</example>"""


def layout(blocks, mode):
    sections = []
    for label, body in blocks:
        if mode == "xml":
            lines = []
            for line in body.splitlines():
                who, _, words = line.partition(": ")
                if who in ("Visitor", "Loopy") and words:
                    lines.append(f"<{who}>{escape(words, quote=False)}</{who}>")
                elif line in ("<example>", "</example>"):
                    lines.append(line)
                else:
                    lines.append(escape(line, quote=False))
            sections.append(f"<{label}>\n" + "\n".join(lines) + f"\n</{label}>")
        else:
            body = body.replace("<example>", "Example").replace("</example>", "")
            if mode == "markdown":
                label = "## " + label
                body = body.replace("\nExample\n", "\n### Example\n")
                body = re.sub(r"^(Visitor|Loopy): ", r"**\1:** ", body, flags=re.M)
            sections.append(label + "\n" + body.rstrip())
    if mode == "xml":
        sections = ["<Instructions>\n" + "\n".join(sections) + "\n</Instructions>"]
    return [{"text": p} for p in (sections if mode == "parts" else ["\n\n".join(sections)])]


def options(take, mode, level="MINIMAL", *, recorded_moves=False):
    config = GPTConfig(
        model="gemini-live-1",
        character="new",
        mouth="cheeky",
        talk=("format", take),
        gemma_body=True,
        conversational_body=True,
        er_looks=True,
        body_sounds=True,
        recorded_moves=recorded_moves,
        own_mind="all",
        thinking_level=level,
        proactive_video=False,
        vad_silence_ms=1060,
    )
    tools = gpt_tools.catalog(
        config,
        {"runtime_sleep"},
        objects=True,
        composes=True,
        people=True,
        looks=True,
        keepsake=True,
        memory=True,
        chest=True,
        deep=True,
        outside=("look_up", "weather", "news"),
    )
    if mode in ("play", "without_make_believe", "without_correction", "rules", *MAP_MODES):
        settings = setup(
            config, instructions(config, set(), functions=[t["name"] for t in tools], memory="read", notes=True), tools
        )
        if mode in ("without_make_believe", "without_correction"):
            part = next(p for p in settings["systemInstruction"]["parts"] if "</Continuity>" in p["text"])
            part["text"] = part["text"].replace(CORRECTION + "\n", "")
            if mode == "without_make_believe":
                part["text"] = part["text"].replace(MAKE_BELIEVE + "\n", "")
        if mode == "rules":
            part = next(p for p in settings["systemInstruction"]["parts"] if LOCATION_EXAMPLES in p["text"])
            part["text"] = part["text"].replace(LOCATION_EXAMPLES, "")
        if mode == "async_map":
            declaration = next(
                t for g in settings["tools"] for t in g["functionDeclarations"] if t["name"] == "whereabouts"
            )
            declaration.update(behavior="NON_BLOCKING", description=gpt_tools.WHEREABOUTS)
        return settings
    blocks = [
        ("Examples", EXAMPLES.rstrip()) if label == "Continuity" else (label, body)
        for label, body in sections(config, set(), functions=[t["name"] for t in tools], memory="read", notes=True)
    ]
    # Retain the exact section boundaries of the original comparison.
    blocks[-2] = ("Memory", blocks[-2][1] + "\n\n" + blocks[-1][1].removesuffix("\n\n" + EVIDENCE))
    blocks[-1] = ("Guardrails", EVIDENCE)
    data = setup(config, "", tools)
    data["systemInstruction"]["parts"] = layout(blocks, mode)
    return data


def action_note(words, mode):
    """Study only. Neither the script nor its answers enter the reminder."""
    if mode == "unaided" or "?" in words:
        return None
    pair = TWO_ACTIONS.search(" ".join(words.split()))
    if not pair or pair[1].lower() == pair[3].lower():
        return None
    acts = {pair[1].lower(): pair[2], pair[3].lower(): pair[4]}
    if mode in ("credits", "equal", "model", "preamble", "rules", "examples"):
        return "[Local observation] " + story_note((acts["you"], acts["i"]))
    if mode == "first_person":
        return f'[Local observation] In your own words in the story: "I {acts["you"]}. You {acts["i"]}."'
    return "[Local observation] In this story\n" + json.dumps(dict(Loopy=acts["you"], Visitor=acts["i"]))


def expanded_actions(words, actions, previous):
    """Experiment only. Resolve 'drew it' from the earlier caption of this game."""
    if not previous or story_verbs(actions) != story_verbs(previous)[::-1] or not STORY_CHANGE.search(words):
        return actions
    return tuple(
        prior if re.fullmatch(r"[a-z]{2,20} (?:it|them)", action, re.I) else action
        for action, prior in zip(actions, previous[::-1], strict=True)
    )


def scenes(wanted):
    available = SCENES | ROLES | ACTION_SCENES
    for name in wanted:
        file, number, count = available[name]
        talks = script.talks_of(Path(__file__).with_name(file + ".talk").read_text())
        yield name, talks[number - 1].lines[:count]


def mirrored_actions(*, new=False):
    """Reverse the two actors, keeping voices, verbs, props and all questions fixed."""

    def swap(clip):
        voice, style, words = clip
        pair = TWO_ACTIONS.search(words)
        if not pair or pair[1].lower() == pair[3].lower():
            raise ValueError("Expected a pair of actions")
        for group in (3, 1):
            other = "I" if pair[group].lower() == "you" else "you"
            words = words[: pair.start(group)] + other + words[pair.end(group) :]
        return voice, style, words[0].upper() + words[1:]

    for name, clips in scenes(NEW_STORIES if new else HANDS | FRESH):
        yield name, clips
        yield name + "x", [swap(c) if i in (1, 4) else c for i, c in enumerate(clips, 1)]


def journeys():
    """Compare real location calls with an invented journey. The functions cannot reach a real map."""
    visitors = {name: clips[0][:2] for name, clips in scenes(NEW_STORIES)}
    pairs = (
        ("ferry", "Let's pretend I checked the tickets and you steered the ferry.", "Where are we going today?"),
        ("tent", "Let's pretend I packed the bags and you flew the spaceship.", "Where are we now?"),
        ("poster", "In our story, I sold the tickets and you drove the train.", "What's the next stop?"),
        ("jewel", "In our game you built the boat and I packed our lunch.", "Where are we headed?"),
    )
    for name, story, question in pairs:
        swap = re.sub(r"\b(I|you)\b", lambda m: "you" if m[1] == "I" else "I", story)
        for suffix, first in (("", story), ("x", swap)):
            words = (
                first,
                question,
                "Game over. What town are we really in?",
                "Actually, we're in Lisbon, Portugal now.",
            )
            yield name + suffix, [(*visitors[name], text) for text in words]


def channel(settings, mode, note):
    """Compare identical fictional facts at a turn boundary.

    The preamble arm is for these closed fixtures only. A live caption,
    photo description or memory must never be promoted to instructions.
    """
    if mode == "preamble":
        parts = settings["systemInstruction"]["parts"]
        return {"contextUpdate": {"systemInstruction": {"parts": [*parts, {"text": note}]}}}
    message = background(note)
    if mode == "model":
        message["clientContent"]["turns"][0]["role"] = "model"
    return message


PHOTOS = ((4, "green"), (2, "blue"), (6, "red"), (3, "purple"))
WEEK = ("Tuesday", "Monday", "Sunday", "Saturday")


def photo_cases():
    visitor = brief_cases()["robot"][0][:2]
    return [
        (
            *visitor,
            f"Do you remember the harvest picture we took last {day}? "
            "How many candles were on the pumpkin and what color was my hat?",
        )
        for day in WEEK
    ]


async def photo_turn(peer, folder, mode, take, n, samples):
    """Keep the spoken question, mounted picture and text result identical across arms."""
    from datetime import date, timedelta
    from types import SimpleNamespace

    import cv2

    from loopy.runtime.album import OLD_PHOTO, mounted

    from . import pictures

    candles, hat = PHOTOS[-n if take % 2 else n - 1]
    day = WEEK[n - 1]
    scene = json.loads(Path(__file__).with_name("album.json").read_text())[1]["drawing"]
    scene["things"][0]["n"] = candles
    scene["people"][1]["hat"] = hat
    image = pictures.draw(**scene, seed=candles)
    raw = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    photo = mounted(raw, SimpleNamespace(day=date(2026, 5, 5) - timedelta(days=n - 1)))
    (folder / f"{n}.jpg").write_bytes(photo)
    blank = cv2.imencode(".jpg", np.full_like(image, 211))[1].tobytes()
    await peer.send(media("video", "image/jpeg", photo if mode == "before" else blank))
    await asyncio.sleep(0.3)

    async def answer(response):
        if response["name"] != "think_back":
            return response
        response["response"]["result"] = dict(
            status="found",
            accepted=True,
            text=f"A picture you took yourself on {day}, of Ada and Bruno. Your line for it: “Nobody waited for my speech.”",
            tell=OLD_PHOTO,
        )
        if mode in ("during", "high"):
            await peer.send(media("video", "image/jpeg", photo))
        await asyncio.sleep(0.7)
        return attach_photo(response, photo) if mode == "attached" else response

    row = await line(peer, samples, "MINIMAL", answer)
    row.update(answer=[candles, hat], image=hashlib.sha256(photo).hexdigest())
    return row


def mock_town(args):
    """Only the two towns on the test map. No network, location acquisition or persistence."""
    if not args.get("town"):
        return dict(status="found", town="Lima, Peru", how="Whoever set you up told you")
    if args["town"].partition(",")[0].casefold().strip() in {"lisbon", "lisboa"}:
        return dict(status="kept", town="Lisbon, Portugal")
    return dict(status="not_found")


async def line(peer, samples, level, reply=None, *, map_fixture=False):
    """Feed silence until the server finishes, including voluntary silence."""
    speech = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    signal = bytes(3200) + speech
    begin = time.monotonic()
    end = begin + len(signal) / 32000

    async def send():
        frame = 640
        at = 0
        while True:
            await asyncio.sleep(max(0, begin + at / 32000 - time.monotonic()))
            await peer.send(media("audio", "audio/pcm;rate=16000", signal[at : at + frame].ljust(frame, b"\0")))
            at += frame

    mic = asyncio.create_task(send())
    result = dict(input="", output="", proposals=[], starts=0, cuts=0, first=None, complete=False)
    peer.reset_audio()
    active = False
    output, end_markers = [], []
    try:
        async with asyncio.timeout_at(asyncio.get_running_loop().time() + len(signal) / 32000 + 14):
            while True:
                event = await peer.recv()
                if "usageMetadata" in event:
                    peer.usd += usage_usd(event["usageMetadata"])
                if "voiceActivity" in event:
                    active = event["voiceActivity"]["type"] == "ACTIVITY_START"
                    result["starts"] += int(active)
                sc = event.get("serverContent", {})
                result["cuts"] += int(bool(sc.get("interrupted")))
                result["input"] += sc.get("inputTranscription", {}).get("text", "")
                caption = sc.get("outputTranscription", {}).get("text", "")
                result["output"] += caption
                at = round(time.monotonic() - end, 3)
                before = len(peer.pcm)
                for part in sc.get("modelTurn", {}).get("parts", ()):
                    if peer.receive_audio(part) and result["first"] is None:
                        result["first"] = at
                if caption or len(peer.pcm) != before:
                    output.append(dict(at=at, samples=(len(peer.pcm) - before) // 2, characters=len(caption)))
                for call in event.get("toolCall", {}).get("functionCalls", ()):
                    result["proposals"].append(call["name"])
                    result.setdefault("calls", []).append({"name": call["name"], "args": call.get("args", {})})
                    response = dict(id=call["id"], name=call["name"], response={"result": {"status": "unavailable"}})
                    if map_fixture and call["name"] == "whereabouts":
                        result.setdefault("before", result["output"])
                        response["response"]["result"] = mock_town(call.get("args", {}))
                    if reply:
                        response = await reply(response)
                    await peer.send({"toolResponse": {"functionResponses": [response]}})
                done = sc.get("turnComplete") if level == "MINIMAL" else sc.get("interactionStatus") == "IDLE"
                if done:
                    end_markers.append(at)
                if done and not active and time.monotonic() > end:
                    result["complete"] = True
                    break
    except TimeoutError:
        # A caption can start normally while audio breaks up. Keep packet
        # boundaries for the saved WAV, including audio after the last word.
        result["timeout"] = dict(active=active, end_markers=end_markers, output=output)
    finally:
        mic.cancel()
        await asyncio.gather(mic, return_exceptions=True)
    return result


async def control(folder, clips, note=None):
    """The same with GPT-Live 1.2 and Marin. Keep the same recordings, wording and evidence format.

    This API streams audio continuously. Leave a margin after both the
    transcript and the sound stop before attributing audio to another line.
    """
    from loopy.providers.gpt_media import LivePeer
    from loopy.providers.live_voice import chosen

    folder.mkdir(mode=0o700)
    settings = dict(
        model="gpt-live-1.2",
        audio={"output": {"voice": chosen("marin").asked}},
        speech_eagerness="high",
        store=False,
        input=[],
        instructions=SHORT,
    )
    if note:
        settings["delegation"] = dict(type="client", acknowledgement_delay_ms=800)
    (folder / "session.json").write_text(json.dumps(settings, ensure_ascii=False))
    peer = LivePeer(os.environ["OPENAI_API_KEY"])
    pcm = bytearray()

    def pull(n):
        frame = bytes(pcm[:n])
        del pcm[:n]
        return frame

    state = {"input": "", "output": "", "delegations": 0, "first": None}
    reply = []
    last = -1e5
    update_id, received = uuid4().hex, asyncio.Event()

    async def read():
        nonlocal last
        while True:
            e = await peer.recv()
            t = e["type"]
            if t == "error":
                raise RuntimeError(e.get("error", {}).get("code", "event error"))
            if t.endswith(".appended") and e.get("client_event_id") == update_id:
                received.set()
            if t == "session.input_transcript.delta":
                state["input"] += e["delta"]
            if t == "session.output_transcript.delta":
                state["output"] += e["delta"]
                last = time.monotonic()
            if "delegation" in t:
                state["delegations"] += 1

    async def audio():
        nonlocal last
        async for frame in peer.audio():
            raw = np.frombuffer(frame, dtype="<i2")
            if np.max(np.abs(raw.astype(np.int32)), initial=0) > 250:
                last = time.monotonic()
                if state["first"] is None:
                    state["first"] = last
            reply.append(frame)

    token = ledger.reserve("judge", 0.25, f"{voices.BOOK}: short prompt {folder.name}")
    start = time.monotonic()
    tasks = []
    try:
        active = await asyncio.wait_for(peer.start(settings, pull, None, None), 18)
        if not chosen("marin").is_it(active["audio"]["output"]["voice"]):
            raise RuntimeError("Unexpected control voice")
        tasks = [asyncio.create_task(read()), asyncio.create_task(audio())]
        await asyncio.sleep(1.0)
        with (folder / "turns.jsonl").open("x") as sink:
            for i, clip in enumerate(clips, 1):
                path = voices.clip(*clip)
                signal = np.rint(np.clip(voices.read(path), -1, 1) * 32767).astype("<i2").tobytes()
                reply.clear()
                state.update(input="", output="", delegations=0, first=None)
                pcm.extend(bytes(3200) + signal)
                while pcm:
                    if time.monotonic() - start > 120:
                        raise TimeoutError()
                    await asyncio.sleep(0.02)
                end = time.monotonic()
                while time.monotonic() - end < 12:
                    await asyncio.sleep(0.15)
                    for task in tasks:
                        if task.done():
                            task.result()
                            raise ConnectionError("Early end to control")
                    if (
                        time.monotonic() - end >= 3.4
                        and state["output"].strip()
                        and last > end
                        and time.monotonic() - last > 1.6
                    ):
                        break
                row = dict(state, n=i, text=clip[2], sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                if note and i == 1:
                    peer.send_event(
                        dict(type="session.thinking.append", event_id=update_id, delegation_id=None, content=note)
                    )
                    async with asyncio.timeout(8):
                        while not received.is_set():
                            for task in tasks:
                                if task.done():
                                    task.result()
                                    raise ConnectionError("Early end to control before the note was accepted")
                            await asyncio.sleep(0.02)
                    row["note"] = note
                if row["first"] is not None:
                    row["first"] = round(row["first"] - end, 3)
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                if reply:
                    voices.write(folder / f"{i}.wav", np.frombuffer(b"".join(reply), "<i2") / 32768, 24000)
                print(folder.name, i, row["output"][:154], flush=True)
    finally:
        ledger.settle(token, (time.monotonic() - start) * 0.05 / 60)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await peer.close()


async def trial(out, name, clips, take, mode, level, roles=False, brief=None, *, corrections=False, relevance=False):
    if mode == "gpt":
        await control(out / f"{name}-{take}-gpt", clips, brief)
        return
    if mode == "short":
        mode = level.lower()
        tag = f"{name}-{take}-{mode}"
        settings = options(take, "play", level)
        settings["tools"] = []
        settings["systemInstruction"]["parts"] = [{"text": SHORT}]
    else:
        layout = "play" if roles or brief or name == "album" else mode
        if relevance:
            layout = "without_correction"
        elif mode in ("rules", "examples"):
            layout = "rules" if mode == "rules" else "play"
        elif roles and name.removesuffix("x") in ACTION_SCENES:
            layout = {"equal": "without_correction", "contrast": "play", "terse": "play", "expanded": "play"}.get(
                mode, "without_make_believe"
            )
        settings = options(take, layout, level, recorded_moves=relevance)
        if name == "album" and mode == "high":
            settings["generationConfig"]["mediaResolution"] = "MEDIA_RESOLUTION_HIGH"
        tag = f"{name}-{take}-{mode}-{level.lower()}"
    root = out / tag
    root.mkdir(mode=0o700)
    (root / "session.json").write_text(json.dumps(settings, ensure_ascii=False))
    peer = Live1Peer(os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"], GEMINI_URL)
    entry = ledger.reserve("judge", 0.30, f"{voices.BOOK}: prompt layout {tag}")
    finished = False
    active_parts = None
    previous = None
    try:
        await peer.start(settings)
        with (root / "turns.jsonl").open("x") as sink:
            for n, clip in enumerate(clips, 1):
                path = voices.clip(*clip)
                if name == "album":
                    row = await photo_turn(peer, root, mode, take, n, voices.read(path))
                else:
                    row = await line(peer, voices.read(path), level, map_fixture=mode in MAP_MODES)
                if brief and n == 1 and row["complete"]:
                    row["note"] = brief
                    for fragment in brief if isinstance(brief, tuple) else (brief,):
                        await peer.send(background(fragment))
                if roles and row["complete"]:
                    if corrections:
                        actions = story_actions(row["input"], story_verbs(previous) if previous else None)
                        if actions and mode == "expanded":
                            actions = expanded_actions(row["input"], actions, previous)
                        note = "[Local observation] " + story_note(actions) if actions else None
                        if actions:
                            previous = actions
                    elif name.removesuffix("x") in ACTION_SCENES:
                        note = action_note(row["input"], mode)
                    elif mode in ("derived", "perspective"):
                        # No scene name, line number, script or expected roles in this arm.
                        fresh = game_parts(row["input"], active_parts)
                        note = "[Local observation] " + game_note(fresh) if fresh else None
                        if fresh:
                            active_parts = fresh
                            if mode == "perspective":
                                note += (
                                    f'\nIn your own words in the game: "I am the {fresh[0]}. You are the {fresh[1]}."'
                                )
                    else:
                        note = assignment(name, n, mode)
                    if note:
                        row["note"] = note
                        await peer.send(channel(settings, mode, note))
                row.update(n=n, text=clip[2], sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                if peer.pcm:
                    voices.write(root / f"{n}.wav", np.frombuffer(peer.pcm, "<i2") / 32768, 24000)
                print(tag, n, row["first"], row["cuts"], row["output"][:160], flush=True)
                if not row["complete"]:
                    print(tag, "timed out on line", n, "Check the recording before crediting any answer.", flush=True)
                    break  # don't attribute late speech to the next question
                await asyncio.sleep(0.30)
            finished = row["complete"]
    finally:
        ledger.settle(entry, peer.usd if finished and peer.usd else 0.30)
        await peer.close()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scene", choices=SCENES | ROLES, nargs="+", default=tuple(SCENES))
    parser.add_argument("--formats", choices=FORMATS, nargs="+", default=FORMATS)
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--photos",
        action="store_true",
        help="Compare prior frames, frames during a blocking lookup and pictures attached to the result.",
    )
    study.add_argument(
        "--short",
        action="store_true",
        help="Use identical short instructions for GPT and Live 1 Minimal and Low. No tools.",
    )
    study.add_argument(
        "--roles",
        action="store_true",
        help="Instead compare four forms of mid-session role information using the Play prompt.",
    )
    study.add_argument(
        "--derived",
        action="store_true",
        help="Compare no reminder with one inferred from the live audio transcript on the same four games.",
    )
    study.add_argument(
        "--spoken-roles",
        action="store_true",
        help="Compare derived roles with the same roles stated in Loopy's first person.",
    )
    study.add_argument(
        "--journeys", action="store_true", help="Test the same location rules with and without a worked example."
    )
    study.add_argument(
        "--map-results", action="store_true", help="Compare asynchronous and blocking calls with a fictional map."
    )
    study.add_argument(
        "--references",
        action="store_true",
        help="Compare verb corrections with a version carrying forward the noun from the first assignment.",
    )
    study.add_argument(
        "--corrections",
        action="store_true",
        help="Use only the production caption parser. Compare with and without a worked correction.",
    )
    study.add_argument(
        "--mirror-actions",
        nargs="?",
        choices=("original", "new"),
        const="original",
        help="Swap the actors in each story. The new set also asks about her physical abilities.",
    )
    study.add_argument(
        "--channels",
        action="store_true",
        help="Eight synthetic stories. Compare the same quiet note as user, model and replaced system instruction.",
    )
    study.add_argument(
        "--actions",
        action="store_true",
        help="Compare who did what in short stories with a correction. Notes come only from live captions.",
    )
    study.add_argument(
        "--fresh-actions", action="store_true", help="Compare two directions of the mapping in four additional stories."
    )
    study.add_argument(
        "--brief",
        action="store_true",
        help="Compare a quiet book note in both directions on GPT and all four Live 1 thinking levels, without tools.",
    )
    study.add_argument(
        "--nicknames",
        action="store_true",
        help="Compare the same public title in both directions, with and without the provider's spoken perspective.",
    )
    study.add_argument(
        "--nickname-fields",
        action="store_true",
        help="Compare a source fact, the current spoken cue and a short field without a sentence to copy.",
    )
    study.add_argument(
        "--relevance",
        action="store_true",
        help="Compare when to use an old nickname and a game score during a new story.",
    )
    parser.add_argument("--level", choices=("MINIMAL", "LOW", "MEDIUM", "HIGH"), default="MINIMAL")
    parser.add_argument("--takes", type=int, default=1)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    voices.keys()
    args.out.mkdir(mode=0o700)
    slots = asyncio.Semaphore(args.jobs)
    role_study = (
        args.roles
        or args.derived
        or args.spoken_roles
        or args.actions
        or args.fresh_actions
        or args.channels
        or args.mirror_actions
        or args.journeys
        or args.corrections
        or args.references
    )
    cases = list(scenes(CAST if role_study else args.scene))
    if args.short or args.brief:
        (args.out / "prompt").write_text(SHORT)
        variants = (("gpt", None), ("short", "MINIMAL"), ("short", "LOW"))
        if args.brief:
            cases = list(brief_cases().items())
            variants += (("short", "MEDIUM"), ("short", "HIGH"))
    elif args.photos:
        cases = [("album", photo_cases())]
        variants = [(mode, "MINIMAL") for mode in ("before", "during", "high", "attached")]
    elif args.nickname_fields:
        cases = list(nickname_cases())
        variants = [(mode, args.level) for mode in ("original", "current", "field")]
    elif args.nicknames:
        cases = list(nickname_cases())
        variants = (("original", args.level), ("spoken", args.level))
    elif args.relevance:
        cases = list(relevance_cases())
        variants = [(mode, args.level) for mode in ("before", "quiet", "tagged")]
    elif args.derived:
        variants = (("unaided", args.level), ("derived", args.level))
    elif args.spoken_roles:
        variants = (("derived", args.level), ("perspective", args.level))
    elif args.actions:
        cases = list(scenes(HANDS))
        variants = [(mode, args.level) for mode in ("unaided", "labelled", "first_person", "credits")]
    elif args.channels:
        cases = list(scenes(HANDS | FRESH))
        variants = [(mode, args.level) for mode in ("unaided", "credits", "model", "preamble")]
    elif args.journeys:
        cases = list(journeys())
        variants = [(mode, args.level) for mode in ("rules", "examples")]
    elif args.map_results:
        cases = list(journeys())
        variants = [(mode, "MINIMAL") for mode in MAP_MODES]
    elif args.references:
        cases = [(k, clips) for k, clips in mirrored_actions() if k.removesuffix("x") in (*HANDS, "cake")]
        variants = [(mode, args.level) for mode in ("terse", "expanded")]
    elif args.corrections:
        cases = [*mirrored_actions(), *mirrored_actions(new=True)]
        variants = [(mode, args.level) for mode in ("equal", "contrast")]
    elif args.mirror_actions:
        cases = list(mirrored_actions(new=args.mirror_actions == "new"))
        variants = [(mode, args.level) for mode in ("unaided", "credits", "equal")]
    elif args.fresh_actions:
        cases = list(scenes(FRESH))
        variants = [(mode, args.level) for mode in ("unaided", "labelled", "credits")]
    else:
        variants = [(mode, args.level) for mode in (LABELS if args.roles else args.formats)]
    await voices.prepare([clip for _, clips in cases for clip in clips])

    async def run(name, clips, take, mode, level):
        async with slots:
            note = None
            if args.brief:
                note = brief_note(name)
            elif args.nicknames or args.nickname_fields:
                note = nickname_brief(name, mode)
            elif args.relevance:
                note = relevance_brief(name, mode)
            await trial(
                args.out,
                name,
                clips,
                take,
                mode,
                level,
                role_study,
                note,
                corrections=args.corrections or args.references,
                relevance=args.relevance,
            )

    alternate = (
        args.mirror_actions
        or args.journeys
        or args.map_results
        or args.relevance
        or args.corrections
        or args.references
    )

    def order(i, take):
        if args.nickname_fields:
            start = (i + take) % len(variants)
            return variants[start:] + variants[:start]
        return variants[:: 1 if not (take + (i if alternate else 0)) % 2 else -1]

    await asyncio.gather(
        *(
            run(name, clips, take, mode, level)
            for take in range(args.takes)
            for i, (name, clips) in enumerate(cases)
            for mode, level in order(i, take)
        )
    )


if __name__ == "__main__":
    asyncio.run(main())

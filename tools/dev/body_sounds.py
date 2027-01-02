"""Make the noises of her body, which are not supplied, in any of GPT-Live's voices, in one that you have designed (``--voice`` of Play) or in Kore, and Kore's short replies.

    python tools/dev/body_sounds.py record marin OUT [--sessions 2]        asks the live voice for them. Four sessions, some 14 cents each, paid with OPENAI_API_KEY
    python tools/dev/body_sounds.py record Kore OUT [--sessions 2]         the same of Gemini Live 1, paid with GEMINI_API_KEY or GOOGLE_API_KEY
    python tools/dev/body_sounds.py make marin OUT [--picks picks.json]    cuts out the best, builds the whistles and writes OUT/noises.{ogg,json}
    python tools/dev/body_sounds.py heard OUT TO                           one WAV for each noise, to listen to
    python tools/dev/body_sounds.py replies Kore OUT                       the sentences and the giggle that she can play with Gemini Live 1, one FLAC each

She plays them from ``assets/sound/body/marin``, so that is where both files of OUT go. The replies go into ``assets/sound/kore``. ``record`` keeps every session as OUT/raw/NAME.{wav,json}. The voice makes nearly all of them really, if it is asked for a noise and not for its
name. Whistling it cannot do, so that is built here: a tone as from round lips, at five times the pitch of the voice.

``--picks`` says which takes were chosen by ear: {"sneeze": [{"line": "SESSION#4"}, ..], ..}, and where the cuts are, if not where this finds them:
{"line": "SESSION#4", "pieces": {"snore": [1.12, 3.60]}, "marks": {"snore": 0.65}}, in seconds of that line and of the piece. A new voice has none. Then those are taken that are
most like the ones that were chosen for the first voice (``LIKE``), and somebody should listen to them.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import ssl
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "research/body-gym")]
RATE = 24000
MODEL, USD_A_MINUTE = "gpt-live-1.2", .07
# How loud each is beside her humming after a song, in dB as ears weigh it. She hums with about 0.1 and speaks with about 0.17
LOUD = dict(sneeze=3., yawn=0., snore=-7., hiccup=1., ahem=2., whistle=-5., sigh=-3.)
HUM = -20.3  # which is what her hums come to
PEAK = .8
LEAD_S = .012  # so much before a piece begins it is cut out
TAKES = dict(sneeze=4, yawn=3, snore=3, hiccup=3, ahem=3, whistle=4, sigh=3)
ACTS = ("You are a small robot who lives on a friend's desk: dry, warm, cheeky, never an assistant. Your friend is recording the little noises that your body makes. Each time you are told which one, "
        "you make that noise once, really, with your own voice, small and funny. You never say the name of the noise, never announce, explain or comment, and then you stay silent until the next one.")
READS = ("You are a small robot who lives on a friend's desk: dry, warm, cheeky, never an assistant. You speak only the lines you are given, exactly, acted as if it really happened to you. "
         "After a line you stay silent until the next one.")
SAYS = ("You are a small robot who lives on a friend's desk: dry, warm, cheeky, never an assistant. You speak only the lines you are given, exactly, short and light, as in the middle of a talk. "
        "After a line you stay silent until the next one.")
ASKS = [  # (noise, what to make, or in quotes what to read). Those that brought the best ones for the first voice
    ("sneeze", "a sneeze that takes its time: hah, haah, haaah, and then it bursts out, tiny and sharp: tchoo!"), ("yawn", "'Haaah-aaaaah... hum.'"), ("hiccup", "one hiccup. Not the word: your breath jumps in, and shuts at once. Hic!"),
    ("ahem", "'A-HEM!'"), ("snore", "'Hrrrrrnk... fwoooo.'"), ("sigh", "'Haaah.'"),
    ("sneeze", "'Hah... haah... haaaah... TCHOO!'"), ("yawn", "yawn, really, as after a long night: a breath in with your mouth wide open, then out with a soft falling haaaaah."), ("hiccup", "'*hic*'"),
    ("ahem", "'Hrm-hm!'"), ("snore", "snore softly, one breath: hrrrnk... fwooo."), ("sigh", "a sigh of relief: a breath in, and a long soft breath out."),
    ("sneeze", "'Heh... heh... HEH-tchoo!'"), ("yawn", "yawn like a sleepy person at their desk, two seconds, breathy, going down at the end."), ("hiccup", "'Hhic!'"),
    ("ahem", "'Ahem.'"), ("snore", "'Hrrrrrrnk... shhhoooo.'"), ("sneeze", "'Ah... ah... TCHEW!'"), ("yawn", "'Uaaaaaah.'"), ("hiccup", "'Mm-hic!'"), ("sneeze", "a sneeze with a wind-up that nearly fails: ah, ah, a pause, and then a very small high tchoo."),
]
# seconds, pitch over that of the voice, share of it that is voiced, brightness: the middle of those that were chosen by ear for the first voice, for one that nobody has listened to yet
LIKE = dict(sneeze=[.65, .7, 1.2, .14], yawn=[1.4, .3, 1.5, .02], snore=[1.25, -.45, 1., .01], hiccup=[-2.4, 1., 1.4, .2], ahem=[-.3, .15, 1.6, .01], sigh=[.55, -.05, 1.65, 0.])
# (seconds, semitones, whether it slides there from the note before)
TUNES = [((.2, 0, 0), (.13, 5, 0), (.34, 3, 1), (.46, -2, 0)), ((.12, 0, 0), (.12, 4, 0), (.3, -3, 0), (.52, 4, 1)),
         ((.36, 5, 0), (.16, 1, 1), (.16, 3, 0), (.52, -2, 0)), ((.14, -3, 0), (.14, 2, 0), (.14, -3, 0), (.3, 5, 0), (.5, 3, 1))]


# ----- asking -----

def ask(what):
    return f"Read the following exactly, without an introduction or explanation: <say>{what[1:-1]}</say>" if what[0] == "'" else f"Now make this noise, once, and nothing else: {what}"


def paid_calls():
    """The gym's ledger, in which every paid call is booked before it is made. A computer that keeps none goes without."""
    from body_gym.v70 import ledger
    return ledger if ledger.PATH.exists() else SimpleNamespace(reserve=lambda *_: None, settle=lambda *_: None)


async def session(voice, out, name, way):
    """One session that is asked for everything. ``way`` is how the voice is told what it is there for."""
    import certifi
    import websockets

    if (out / f"raw/{name}.json").exists():
        return name, "is there"
    ledger = paid_calls()
    entry, began = ledger.reserve("judge", .3, f"noises of her body: {voice.name} {name}"), time.monotonic()
    heard, state, places = [], dict(voice=None, last=0., words="", over=False, wrong=""), []
    try:
        async with websockets.connect("wss://api.openai.com/v1/live/sessions", additional_headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}, max_size=None,
                                      ssl=ssl.create_default_context(cafile=certifi.where())) as ws:
            await ws.send(json.dumps(dict(type="session.start", event_id="start", session=dict(
                model=MODEL, instructions=way + (" How you sound, always: " + voice.sound) * bool(voice.sound), store=False, audio=dict(format=dict(type="audio/pcm", rate=RATE), output=dict(voice=voice.asked))))))

            async def ears():
                async for message in ws:
                    event = json.loads(message)
                    if event["type"] == "session.started":
                        state["voice"] = event["session"].get("audio", {}).get("output", {}).get("voice")
                    elif event["type"] == "session.output_audio.delta":
                        heard.append(np.frombuffer(base64.b64decode(event["delta"]), "<i2"))
                        state["last"] = time.monotonic() if np.abs(heard[-1].astype(int)).max(initial=0) > 150 else state["last"]
                    elif event["type"] == "session.output_transcript.delta":
                        state["words"] += event.get("delta", "")
                    elif event["type"] in ("error", "session.closed"):
                        state["wrong"] = json.dumps(event.get("error", ""))[:300]
                        state["over"] = True
                        return

            async def silence():  # the session goes on only as long as it hears something
                n, since = 0, time.monotonic()
                while not state["over"]:
                    await ws.send(json.dumps(dict(type="session.input_audio.append", audio=base64.b64encode(bytes(RATE // 10 * 2)).decode())))
                    n += 1
                    await asyncio.sleep(max(0., since + n * .1 - time.monotonic()))

            tasks = [asyncio.create_task(ears())]
            while state["voice"] is None and not state["over"] and time.monotonic() - began < 30:
                await asyncio.sleep(.05)
            if not voice.is_it(state["voice"]):
                raise RuntimeError(f"no session with this voice {state['wrong']}")
            tasks.append(asyncio.create_task(silence()))
            for noise, what in ASKS:
                since, words, then = sum(map(len, heard)), len(state["words"]), time.monotonic()
                await ws.send(json.dumps(dict(type="session.instructions.append", delegation_id=None, content=ask(what))))
                while time.monotonic() - then < 14 and not (state["last"] > then and time.monotonic() - state["last"] > 1.6):
                    await asyncio.sleep(.05)
                places.append(dict(name=noise, asked=what, heard=state["words"][words:].strip(), begin=since, end=sum(map(len, heard))))
            await ws.send(json.dumps(dict(type="session.close")))
            await asyncio.wait(tasks, timeout=10)
            state["over"] = True
    finally:
        ledger.settle(entry, round((time.monotonic() - began) / 60 * USD_A_MINUTE, 4))
    sf.write(out / f"raw/{name}.wav", np.concatenate(heard), RATE, "PCM_16")
    (out / f"raw/{name}.json").write_text(json.dumps(dict(voice=voice.name, lines=places), indent=1))
    return name, round(time.monotonic() - began), "s"


async def kore_takes(asks, way, booked):
    """[(name, what was asked, what she said, samples)] of one session with Kore, without a book, a camera or tools. ``asks`` are names and what she is asked."""
    from loopy.providers.live1 import Live1Peer, usage_usd
    from loopy.runtime.app import GEMINI_URL

    peer = Live1Peer(os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"], GEMINI_URL)
    ledger, complete, takes = paid_calls(), False, []
    entry = ledger.reserve("judge", .30, booked)
    try:
        await peer.start(dict(
            model="models/gemini-live-1",
            systemInstruction={"parts": [{"text": way}]},
            generationConfig=dict(
                responseModalities=["AUDIO"], thinkingConfig={"thinkingLevel": "MINIMAL"},
                speechConfig=dict(languageCode="en-US", voiceConfig=dict(prebuiltVoiceConfig=dict(voiceName="Kore"))),
            ),
            outputAudioTranscription={},
        ))
        for name, what in asks:
            words, samples = "", bytearray()
            await peer.send({"realtimeInput": {"text": ask(what)}})
            async with asyncio.timeout(25):
                while True:
                    event = await peer.recv()
                    if usage := event.get("usageMetadata"):
                        peer.usd += usage_usd(usage)
                    content = event.get("serverContent", {})
                    words += content.get("outputTranscription", {}).get("text", "")
                    for part in content.get("modelTurn", {}).get("parts", ()):
                        if peer.receive_audio(part):
                            samples.extend(peer.pcm)
                            peer.pcm.clear()
                    if content.get("turnComplete"):
                        break
            takes.append((name, what, words.strip(), np.frombuffer(bytes(samples), "<i2")))
        complete = True
    finally:
        ledger.settle(entry, peer.usd if complete and peer.usd else .30)
        await peer.close()
    return takes


async def kore_session(voice, out, name, way):
    """``session`` for Kore, whom Gemini Live 1 speaks with."""
    path = out / "raw" / name
    if path.with_suffix(".json").exists():
        return name, "is there"
    places, sounds, at = [], [], 0
    for noise, what, words, sound in await kore_takes(ASKS, way, f"noises of her body: {voice} {name}"):
        if len(sound):
            places.append(dict(name=noise, asked=what, heard=words, begin=at, end=at + len(sound)))
            sounds.append(sound)
            at += len(sound)
    if not places:
        raise RuntimeError(f"{name} returned no audio")
    sf.write(path.with_suffix(".wav"), np.concatenate(sounds), RATE, "PCM_16")
    path.with_suffix(".json").write_text(json.dumps(dict(voice=voice, lines=places), indent=1))
    return name, len(places), "takes"


async def replies(out, tries=3):
    """Kore's short replies (``sound.kore``), one file for each, cut at its edges. A line counts only if her own transcript has just those words."""
    from loopy.sound.kore import WORDS

    def plain(text):
        return re.sub(r"[^a-z ]", "", text.lower().replace("’", "'")).split()

    out.mkdir(parents=True, exist_ok=True)
    left = [key for key in WORDS if not (out / f"{key}.flac").exists()]
    for _ in range(tries):
        if not left:
            break
        asks = [(key, "a short, soft giggle, without a word" if key == "giggle" else f"'{WORDS[key]}'") for key in left]
        for key, _, said, sound in await kore_takes(asks, SAYS, "Kore's short replies"):
            loud = np.flatnonzero(np.abs(sound.astype(int)) > 300)
            if not len(loud) or key != "giggle" and plain(said) != plain(WORDS[key]):
                continue
            sound = sound[max(0, loud[0] - RATE // 100): loud[-1] + RATE // 10]
            if len(sound) <= 3 * RATE:
                sf.write(out / f"{key}.flac", sound, RATE, "PCM_16")
                left.remove(key)
                print(f"{key}: {len(sound) / RATE:.1f} s, {said or 'no word'}")
    if left:
        raise SystemExit(f"These did not come out right: {', '.join(left)}. Run it again, and it asks only for them")


async def record(voice, out, sessions):
    (out / "raw").mkdir(mode=0o700, parents=True, exist_ok=True)
    studio = kore_session if voice == "Kore" else session
    jobs = [studio(voice, out, f"{how}{k}", way) for k in range(1, sessions + 1) for how, way in (("acts", ACTS), ("reads", READS))]
    results = await asyncio.gather(*jobs, return_exceptions=True)
    for done in results:
        print(done if not isinstance(done, Exception) else repr(done)[:300])
    if any(isinstance(done, Exception) for done in results):
        raise SystemExit("Not every session went through. Run it again, and it makes only those that are missing")


# ----- measuring -----

def envelope(x, wide=480, step=120):
    return 10 * np.log10(np.convolve(np.asarray(x, float)**2, np.ones(wide) / wide, "same")[::step] + 1e-9)


def spells(x, floor=-40., gap=.05, least=.025):
    """[(from, until)] in seconds of whatever sounds."""
    level, out = envelope(x), []
    for i in np.flatnonzero(level > max(level.max() + floor, -60.)).tolist():
        if out and i - out[-1][1] <= gap * 200:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a / 200, (b + 1) / 200) for a, b in out if b - a >= least * 200]


def pitches(x, low=90., high=700., wide=960, step=240):
    """Hz every 10 ms, 0 where there is no voice."""
    window = np.hanning(wide)
    flat, out = np.fft.irfft(np.abs(np.fft.rfft(window, 2 * wide))**2)[:wide], []
    for i in range(0, max(1, len(x) - wide), step):
        piece = np.pad(np.asarray(x[i:i + wide], float), (0, max(0, wide - len(x[i:i + wide]))))
        same = np.fft.irfft(np.abs(np.fft.rfft((piece - piece.mean()) * window, 2 * wide))**2)[:wide]
        if same[0] < 1e-6 * wide:
            out.append(0.)
            continue
        same = same / same[0] / np.maximum(flat / flat[0], .05)
        k = np.arange(int(RATE / high), int(RATE / low))
        tops = k[(same[k] >= same[k - 1]) & (same[k] >= same[k + 1])]
        best = tops[np.argmax(same[tops] > .88 * same[tops].max())] if len(tops) else 0
        out.append(RATE / best if best and same[best] > .5 else 0.)
    return np.array(out)


def bright(x, above=3000.):
    power, hz = np.abs(np.fft.rfft(np.asarray(x, float) * np.hanning(len(x))))**2, np.fft.rfftfreq(len(x), 1 / RATE)
    return float(power[hz > above].sum() / (power.sum() + 1e-12))


def loudness(x):
    """dB of its loud part, as ears weigh it: less of the bass, and more of what lies above 1.5 kHz."""
    hz = np.maximum(np.fft.rfftfreq(len(x), 1 / RATE), 1.)
    heard = np.fft.irfft(np.fft.rfft(x) * (hz / 60)**2 / (1 + (hz / 60)**2) * (1 + .585 * (hz / 1500)**2 / (1 + (hz / 1500)**2)), len(x))
    loud = heard[np.abs(heard) > .15 * np.abs(heard).max()]
    return 10 * np.log10(np.mean(loud**2) + 1e-12)


# ----- cutting -----

def onset(x, within=8.):
    """Second at which it is first nearly as loud as it gets."""
    level = envelope(x, 240)
    return float(np.argmax(level > level.max() - within)) / 200


def cut(noise, x):
    """{piece: (from, until)} of a line in seconds and {piece: its mark, if that is not where it begins}, or None if this is not one."""
    there = spells(x)
    while len(there) > 1 and there[-1][1] - there[-1][0] < .1 and there[-1][0] - there[-2][1] > .3:  # a click long after it
        there.pop()
    if not there:
        return None
    if noise == "sneeze":  # breath, breath, and a burst that begins with a hiss
        last = next((k for k in range(len(there) - 1, 1, -1) if there[k][1] - there[k][0] > .15), 0)
        voiced = [(a, b) for a, b in there[:last] if (pitches(x[int(a * RATE):int(b * RATE)]) > 0).mean() > .5 and b - a > .08]
        a, b = there[last]
        if last < 2 or len(voiced) < 2 or bright(x[int(a * RATE):int((a + .1) * RATE)], 2500) < .2 or a - voiced[-1][1] > .9:
            return None
        return dict(ah=voiced[-2], aah=voiced[-1], choo=(there[last - 1][0] if a - there[last - 1][1] < .15 and np.diff(there[last - 1])[0] < .12 else a, b)), {}
    whole = there[0][0], there[-1][1]
    if noise == "snore":
        gaps = max(((b[0] - a[1], a[1], b[0]) for a, b in zip(there, there[1:], strict=False)), default=(0., 0., 0.))
        return (dict(snore=whole), dict(snore=gaps[2] - whole[0] + LEAD_S)) if gaps[0] > .12 else None  # in, and out from there on
    if noise == "hiccup":  # what the mouth does after it makes a word of it
        loud = max(there, key=lambda s: np.abs(x[int(s[0] * RATE):int(s[1] * RATE)]).max())
        return dict(hic=(next(a for a, b in there if loud[0] - b < .1), loud[1])), {}
    return {noise: whole}, {}


def features(x, own):
    f0 = pitches(x)
    return [np.log2(len(x) / RATE), np.log2(np.median(f0[f0 > 0]) / own) if (f0 > 0).any() else 0., 2 * float((f0 > 0).mean()), 3 * bright(x)]


def lifted(x, least, most):
    """By how much it has to be made louder to be as loud as that, and no more than ``most`` times."""
    return min(most, 10**(max(0., least - loudness(x)) / 20))


def trimmed(x, first=.006, last=.03):
    x = np.array(x, float)
    a, b = min(len(x), round(first * RATE)), min(len(x), round(last * RATE))
    x[:a] *= np.sin(np.linspace(0, np.pi / 2, a))**2
    x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b))**2
    return x


def marked(noise, piece, x):
    """Second of the piece that has to meet the movement."""
    if piece == "aah":  # the last breath before a sneeze is over when the head lets go
        return len(x) / RATE
    if noise == "ahem":  # the second syllable is the one that counts
        there = spells(x, gap=.02)
        return there[-1][0] + onset(x[int(there[-1][0] * RATE):]) if len(there) > 1 else onset(x)
    if piece == "choo":  # it is loudest while the head falls, and that takes a moment longer than letting go
        return max(0., onset(x, 6.) - .12)
    return onset(x, 12. if noise == "yawn" else 8.) if piece != "ah" else float(np.argmax(envelope(x))) / 200


# ----- building -----

def whistled(tune, hz, seed):
    """Round lips: a tone with next to nothing over it, that wanders a little, slides, and has breath around it."""
    rng, f, loud, last = np.random.default_rng(seed), [], [], None
    for k, (seconds, semitones, slides) in enumerate(tune):
        ends = k + 1 == len(tune)
        t = np.arange(round((seconds + .12 * ends) * RATE)) / RATE
        goal = hz * 2**(semitones / 12)
        way = np.clip(t / (.11 if slides else .035), 0, 1)
        begin = last if slides else goal * 2**(-1.4 / 12)
        note = begin * (goal / begin)**(way * way * (3 - 2 * way)) * 2**(np.sin(2 * np.pi * 5.6 * t) * .18 * np.clip((t - .14) / .15, 0, 1) / 12)
        size = np.minimum(1, t / (.004 if slides else .03)) * np.minimum(1, np.maximum(0, t[-1] - t) / (.2 if ends else .05))**(1.5 if ends else 1.)
        if ends:
            note *= 2**(-np.clip((t - t[-1] + .15) / .15, 0, 1) * .8 / 12)
        f.append(note)
        loud.append(size * rng.uniform(.85, 1.))
        if not ends and tune[k + 1][2]:
            loud[-1] = np.where(t > t[-1] - .05, np.maximum(size, .9), size) * .95
        elif not ends:
            f.append(np.full(round(.03 * RATE), goal))
            loud.append(np.zeros(round(.03 * RATE)))
        last = goal
    f, loud = np.concatenate(f), np.convolve(np.concatenate(loud), np.ones(240) / 240, "same")
    breath, drift = (np.convolve(rng.normal(0, 1, len(f)), np.ones(n) / n**.5, "same") for n in (50, 900))
    phase = 2 * np.pi * np.cumsum(f) / RATE + .06 * drift
    return loud**1.3 * (np.sin(phase) + .03 * np.sin(2 * phase)) + .06 * loud**.7 * breath * np.cos(phase)


def make(voice, out, picks):
    lines = {}
    for file in sorted((out / "raw").glob("*.json")):
        sound, _ = sf.read(file.with_suffix(".wav"))
        for k, line in enumerate(json.loads(file.read_text())["lines"]):
            if line["end"] <= line["begin"]:
                continue
            lines[f"{file.stem}#{k}"] = line["name"], sound[line["begin"]:line["end"]]
    own = float(np.median(np.concatenate([f0[f0 > 0] for noise, x in lines.values() if noise in ("ahem", "yawn", "sigh") for f0 in [pitches(x)]])))
    print(f"{voice}: {len(lines)} lines. The voice is at {own:.0f} Hz")
    ogg, takes, at, like = [], [], 0, {}
    for noise, wanted in TAKES.items():
        if noise == "whistle":
            rows = [("built", dict(whistle=whistled(tune, 5 * own, k)), {}) for k, tune in enumerate(TUNES)]
        else:
            rows = []
            for name, (what, x) in lines.items():
                pick = next((p for p in picks.get(noise, ()) if p["line"] == name), None)
                if (pick is None if picks.get(noise) else what != noise):
                    continue
                found = (pick["pieces"], {}) if pick and "pieces" in pick else cut(noise, x)
                if found is None:
                    continue
                pieces, marks = {part: trimmed(x[max(0, round((a - LEAD_S) * RATE)):round((b + .03) * RATE)]) for part, (a, b) in found[0].items()}, found[1] | (pick or {}).get("marks", {})
                if noise == "snore":  # the breath in is what makes it a snore. It may be softer, but not lost beside the other
                    k = round(marks["snore"] * RATE)
                    pieces["snore"][:k] *= lifted(pieces["snore"][:k], loudness(pieces["snore"][k:]) - 5., 2.5)
                rows.append((name, pieces, marks))
            looks = {name: np.array(features(np.concatenate([*pieces.values()]), own)) for name, pieces, _ in rows}
            like[noise] = np.round(np.median([*looks.values()], 0), 2).tolist() if looks else None
            order = {p["line"]: k for k, p in enumerate(picks.get(noise, ()))}
            rows.sort(key=lambda row: order.get(row[0], 0) if order else float(np.abs(looks[row[0]] - LIKE.get(noise, like[noise])).sum()))
            rows = rows if order else rows[:wanted]
        for k, (name, pieces, marks) in enumerate(rows, 1):
            loud = max(loudness(x) for x in pieces.values())
            gain = 10**((HUM + LOUD[noise] - loud) / 20)
            gain = min(gain, PEAK / max(np.abs(x).max() for x in pieces.values()))
            row = {}
            for part, x in pieces.items():
                more = lifted(x, loud - dict(ah=8., aah=5.).get(part, 99.), 4.)
                row[part] = at, len(x), round(marks.get(part, marked(noise, part, x)), 3)
                ogg += [gain * more * x, np.zeros(1200)]
                at += len(x) + 1200
            takes.append(dict(noise=noise, name=f"{noise}-{k}", source=name, pieces=row))
            print(f"  {noise}-{k:<2} {name:12s} " + "  ".join(f"{part} {size / RATE:.2f} s, mark {mark:.2f}" for part, (_, size, mark) in row.items()) + f"  gain {20 * np.log10(gain):+.1f} dB")
    sf.write(out / "noises.ogg", np.concatenate(ogg).astype(np.float32), RATE, format="OGG", subtype="VORBIS", compression_level=.2)
    (out / "noises.json").write_text(json.dumps(dict(voice=voice, takes=takes), indent=1) + "\n")
    print("like", json.dumps(like))
    if none := [noise for noise in TAKES if noise not in {take["noise"] for take in takes}]:
        print(f"Nothing here can be used for: {', '.join(none)}. Record more sessions, or cut some out yourself with --picks. She uses a folder only if it has them all")


def heard(folder, to):
    """All takes of a noise one after the other, half a second between, as they lie on one of the movements that bring them."""
    from loopy.motion.bank import Bank
    from loopy.sound.body_sounds import WITH, Shelf, laid

    bank, to = Bank(ROOT / "research/body-gym/body_gym/v70/starter_bank.npz"), Path(to)
    to.mkdir(parents=True, exist_ok=True)
    for noise in TAKES:
        shelf, rows = Shelf(folder, seed=1), []
        clip = bank.clips({v: k for k, v in WITH.items()}.get(noise, dict(ahem="perk_up", whistle="daydream").get(noise)))[-1]
        for name, take in sorted(shelf.takes[noise].items()):
            shelf.takes[noise] = {name: take}
            cue = shelf.cues(noise, clip)[0]
            rows += [laid(cue, 0., dict(yawn=.84, snore=.77).get(noise, 1.), -9.)[0], np.zeros(RATE // 2, np.float32)]
        if rows:
            sf.write(to / f"{noise}.wav", np.concatenate(rows), RATE, "PCM_16")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("record", "make", "heard", "replies"))
    p.add_argument("voice", help="marin or another voice of GPT-Live, the name of yours in ~/.local/share/loopy/live-voices, or Kore. For heard the folder with the noises")
    p.add_argument("out", type=Path)
    p.add_argument("--sessions", type=int, default=2, help="of each of the two ways to ask")
    p.add_argument("--picks", type=Path)
    p.add_argument("--voices", type=Path, help="another folder of voices")
    a = p.parse_args()
    if a.step == "heard":
        return heard(Path(a.voice), a.out)
    if a.step == "make":
        return make(a.voice, a.out, json.loads(a.picks.read_text()) if a.picks else {})
    if (a.step == "replies") > (a.voice == "Kore"):
        p.error("Only Kore has short replies")
    if not any(map(os.environ.get, names := ("GEMINI_API_KEY", "GOOGLE_API_KEY") if a.voice == "Kore" else ("OPENAI_API_KEY",))):
        p.error(f"set {' or '.join(names)} in the environment, which pays for it")
    if a.step == "replies":
        return asyncio.run(replies(a.out))
    from loopy.providers.live_voice import chosen
    asyncio.run(record("Kore" if a.voice == "Kore" else chosen(a.voice, a.voices), a.out, a.sessions))


if __name__ == "__main__":
    main()

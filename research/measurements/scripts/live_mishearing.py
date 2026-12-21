"""Offline analysis of Gemini Live input transcription against recorded robot audio.

Reads recorded sessions under ~/loopy-data/sessions (never the robot or the running app) and
writes private per-utterance artefacts under ~/loopy-data/analysis/mishearing-2026-09-27.
Only the aggregate JSON written by `summary` belongs in git.

Subcommands (run in order):
  extract  segment every Live connection by voiceActivity START/END, attach inputTranscription,
           map outbound audio to mic capture time and speaker playback, write clips
  asr      reference transcripts with faster-whisper (local, CPU, int8)
  openai   optional second reference via OpenAI gpt-4o-transcribe (paid, small)
  score    WER, fragmentation, language flips, wake phrase; per session and per VAD group
  levels   microphone level and clipping per session
  confounders    echo level, transcript -> antenna chain, antenna noise, post-END transients, hangover
  replay-score   score live_replay.py runs of the same audio under each VAD/transcription variant
  replay-extras  missed utterances, activityEnd shift, run-to-run noise and token use of the replays
  summary        aggregate-only JSON for git (no transcripts)

Python: the analysis venv (faster-whisper, jiwer, soundfile, numpy).
"""

import argparse
import bisect
import json
import os
import re
import struct
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SESSIONS_DIR = Path.home() / "loopy-data" / "sessions"
OUT_DIR = Path.home() / "loopy-data" / "analysis" / "mishearing-2026-09-27"
RATE = 16000
FRAME = 320

# (stamp-label, VAD group, playback reserve ms)
SESSIONS = [
    ("20260927T080742Z-e00-baseline", "default", 1600),
    ("20260927T082525Z-e00-baseline-2", "default", 1600),
    ("20260927T083301Z-er-shadow", "default", 1600),
    ("20260927T090653Z-objects-800ms", "vad500", 800),
    ("20260927T092004Z-er-gate-fixed", "vad500", 800),
    ("20260927T093720Z-er-on", "vad500", 800),
    ("20260927T120157Z-retest-fixes", "vad500", 800),
    ("20260927T123925Z-er-audio-direction", "vad500", 800),
]

PRE_PAD_S = 0.30  # audio kept before ACTIVITY_START for the reference clip
SPEAKER_VOICED_PEAK = 0.02  # speaker frame peak above which the robot is audibly talking
SAME_TURN_GAP_S = 2.0  # fragments closer than this, with no completed reply between, form one user turn


def read_pcm(path):
    """PCM16 mono data after the header; tolerate unfinalized headers of running sessions."""
    raw = Path(path).read_bytes()
    pos = 12
    while pos + 8 <= len(raw):
        cid, size = raw[pos:pos + 4], struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        if cid == b"data":
            data = raw[pos + 8:]
            break
        pos += 8 + size
    else:
        data = raw[44:]
    data = data[: len(data) // 2 * 2]
    return np.frombuffer(data, dtype="<i2")


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.astype("<i2").tobytes())


def parse_offset(value):
    return float(value.rstrip("s")) if isinstance(value, str) else float(value)


def load_live(path):
    audio_rows, events = [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            m, t, d = r["msg"], r["t"], r["dir"]
            if d == "out":
                ri = m.get("realtimeInput", {})
                if "audio" in ri:
                    a = ri["audio"]
                    audio_rows.append((t, a["offset"], a["samples"]))
                elif "setup" in m:
                    events.append((t, "setup", m["setup"].get("realtimeInputConfig")))
                elif "clientContent" in m:
                    events.append((t, "client_content", None))
                elif "text" in ri:
                    events.append((t, "client_text", ri["text"][:80]))
                continue
            if "voiceActivity" in m:
                va = m["voiceActivity"]
                events.append((t, va["type"], parse_offset(va.get("audioOffset", "nan"))))
            if "toolCall" in m:
                events.append((t, "tool_call", [c.get("name") for c in m["toolCall"].get("functionCalls", [])]))
            sc = m.get("serverContent")
            if sc:
                if "inputTranscription" in sc:
                    events.append((t, "input_text", sc["inputTranscription"].get("text", "")))
                if "outputTranscription" in sc:
                    events.append((t, "output_text", sc["outputTranscription"].get("text", "")))
                if "modelTurn" in sc:
                    n = sum(p.get("inlineData", {}).get("samples", 0) for p in sc["modelTurn"].get("parts", []))
                    if n:
                        events.append((t, "model_audio", n))
                if sc.get("interrupted"):
                    events.append((t, "interrupted", None))
                if sc.get("generationComplete"):
                    events.append((t, "generation_complete", None))
                if sc.get("turnComplete"):
                    events.append((t, "turn_complete", sc.get("interactionStatus")))
    events.sort(key=lambda e: e[0])
    return audio_rows, events


class CaptureClock:
    """Map outbound-audio sample offsets to mic_16k capture time via exact PCM matching."""

    def __init__(self, session_dir, out_pcm, audio_rows):
        self.mic = read_pcm(session_dir / "mic_16k.wav")
        rows = [json.loads(line) for line in open(session_dir / "mic_16k.jsonl")]
        self.mic_off = np.array([r["offset"] for r in rows])
        self.mic_cap = np.array([r["captured_at"] for r in rows])
        self.mic_t = [r["t"] for r in rows]
        self.anchors = []  # (out_offset, mic_offset)
        for k in sorted(set([0, len(audio_rows) // 4, len(audio_rows) // 2, 3 * len(audio_rows) // 4, len(audio_rows) - 1])):
            t, off, n = audio_rows[k]
            m = self._locate(out_pcm[off:off + FRAME], t)
            if m is not None:
                self.anchors.append((off, m))
        deltas = {m - o for o, m in self.anchors}
        self.constant = len(deltas) == 1
        self.delta = self.anchors[0][1] - self.anchors[0][0] if self.anchors else None

    def _locate(self, block, t):
        if len(block) < FRAME or not np.any(block):
            return None
        i = bisect.bisect_left(self.mic_t, t)
        for j in range(min(len(self.mic_off) - 1, i + 50), max(-1, i - 4000), -1):
            mo = self.mic_off[j]
            if np.array_equal(self.mic[mo:mo + FRAME], block):
                return int(mo)
        return None

    def capture_time(self, out_sample):
        if self.delta is None:
            return float("nan")
        mo = out_sample + self.delta
        j = int(np.searchsorted(self.mic_off, mo, side="right") - 1)
        j = max(0, min(j, len(self.mic_off) - 1))
        return float(self.mic_cap[j] + (mo - self.mic_off[j]) / RATE)


def speaker_intervals(session_dir):
    """Audible robot speech intervals (host monotonic) from scheduled speaker frames."""
    path = session_dir / "speaker.jsonl"
    if not path.exists():
        return []
    spans = []
    for line in open(path):
        r = json.loads(line)
        if r.get("peak", 0) < SPEAKER_VOICED_PEAK:
            continue
        start = r["t"] + r.get("lead_s", 0.0)
        spans.append((start, start + r["samples"] / r.get("rate", RATE)))
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + 0.25:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def overlap(a0, a1, spans):
    total = 0.0
    i = bisect.bisect_left([s[1] for s in spans], a0)
    for s, e in spans[i:]:
        if s >= a1:
            break
        total += max(0.0, min(a1, e) - max(a0, s))
    return total


def extract(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips = OUT_DIR / "clips"
    clips.mkdir(exist_ok=True)
    all_segments, conns = [], []
    for stamp, group, reserve in SESSIONS:
        sdir = SESSIONS_DIR / stamp
        spk = speaker_intervals(sdir)
        for live in sorted((sdir / "ws").glob("*-live.jsonl")):
            label = live.name[:-len(".jsonl")]
            out_pcm = read_pcm(sdir / "ws" / f"{label}.out.wav")
            audio_rows, events = load_live(live)
            if not audio_rows:
                continue
            clock = CaptureClock(sdir, out_pcm, audio_rows)
            setup = next((e[2] for e in events if e[1] == "setup"), None)
            segs, cur = [], None
            replies, interrupted, turn_completes = 0, 0, 0
            reply_has_audio = False
            timeline = []  # (host t, kind) for reply bookkeeping
            for t, kind, val in events:
                if kind == "ACTIVITY_START":
                    cur = {"start_s": val, "start_rx": t, "texts": [], "end_s": None, "end_rx": None}
                    segs.append(cur)
                elif kind == "ACTIVITY_END":
                    if cur is not None and cur["end_s"] is None:
                        cur["end_s"], cur["end_rx"] = val, t
                elif kind == "input_text":
                    if segs:
                        segs[-1]["texts"].append((t, val))
                elif kind in ("model_audio", "output_text"):
                    reply_has_audio = True
                elif kind == "interrupted":
                    interrupted += 1
                    timeline.append((t, "interrupted"))
                elif kind == "turn_complete":
                    turn_completes += 1
                    if reply_has_audio:
                        replies += 1
                        timeline.append((t, "reply"))
                    reply_has_audio = False
            n_ends = sum(1 for e in events if e[1] == "ACTIVITY_END")
            model_audio_t = [t for t, k, _ in events if k == "model_audio"]
            completed_reply_t = [t for t, k in timeline if k == "reply"]
            for i, s in enumerate(segs):
                if s["end_s"] is None:
                    s["end_s"] = len(out_pcm) / RATE
                s["text"] = "".join(x[1] for x in s["texts"]).strip()
                a0 = max(0, int((s["start_s"] - PRE_PAD_S) * RATE))
                a1 = min(len(out_pcm), int(s["end_s"] * RATE))
                s["cap_start"] = clock.capture_time(int(s["start_s"] * RATE))
                s["cap_end"] = clock.capture_time(a1)
                dur = max(1e-6, s["cap_end"] - s["cap_start"])
                s["speaker_overlap_s"] = overlap(s["cap_start"], s["cap_end"], spk)
                s["speaker_overlap_frac"] = s["speaker_overlap_s"] / dur
                s["robot_talking_at_start"] = overlap(s["cap_start"] - 0.05, s["cap_start"] + 0.05, spk) > 0
                pcm = out_pcm[a0:a1].astype(np.float32) / 32768
                s["rms_dbfs"] = float(20 * np.log10(np.sqrt(np.mean(pcm ** 2)) + 1e-9)) if len(pcm) else None
                s["peak"] = float(np.max(np.abs(pcm))) if len(pcm) else None
                s["clip_samples"] = int(np.sum(np.abs(out_pcm[a0:a1]) >= 32767))
                sid = f"{stamp[:16]}-{label}-{i:03d}"
                s.update({"id": sid, "session": stamp, "group": group, "reserve_ms": reserve, "conn": label,
                          "index": i, "clip": f"clips/{sid}.wav", "clip_start_s": a0 / RATE, "clip_end_s": a1 / RATE})
                write_wav(clips / f"{sid}.wav", out_pcm[a0:a1])
            # user turns: merge fragments with short gaps and no completed reply between them
            turn = 0
            for i, s in enumerate(segs):
                if i:
                    prev = segs[i - 1]
                    gap = s["start_s"] - prev["end_s"]
                    reply_between = any(prev["end_rx"] <= t <= s["start_rx"] for t in completed_reply_t)
                    audio_between = any(prev["end_rx"] <= t <= s["start_rx"] for t in model_audio_t)
                    prev["gap_to_next_s"] = gap
                    prev["reply_audio_before_next"] = audio_between
                    if gap > SAME_TURN_GAP_S or reply_between:
                        turn += 1
                s["turn"] = f"{stamp[:16]}-{label}-t{turn:03d}"
            if segs:
                segs[-1]["gap_to_next_s"] = None
                segs[-1]["reply_audio_before_next"] = None
            for s in segs:
                s.pop("texts")
            all_segments += segs
            conns.append({"session": stamp, "group": group, "conn": label, "setup_vad": setup,
                          "activity_ends": n_ends, "replies": replies, "turn_completes": turn_completes,
                          "interrupted": interrupted, "segments": len(segs),
                          "audio_s": len(out_pcm) / RATE, "clock_constant": clock.constant,
                          "clock_anchors": len(clock.anchors), "speaker_spans": len(spk)})
            print(f"{stamp} {label}: {len(segs)} segs, {n_ends} ends, {replies} replies, "
                  f"{interrupted} interrupted, clock const={clock.constant} anchors={len(clock.anchors)}", flush=True)
    # merged user-turn clips
    by_turn = defaultdict(list)
    for s in all_segments:
        by_turn[s["turn"]].append(s)
    turns = []
    for tid, segs in by_turn.items():
        s0, s1 = segs[0], segs[-1]
        sdir = SESSIONS_DIR / s0["session"]
        out_pcm = read_pcm(sdir / "ws" / f"{s0['conn']}.out.wav")
        a0 = max(0, int((s0["start_s"] - PRE_PAD_S) * RATE))
        a1 = min(len(out_pcm), int(s1["end_s"] * RATE))
        write_wav(clips / f"{tid}.wav", out_pcm[a0:a1])
        turns.append({"turn": tid, "session": s0["session"], "group": s0["group"], "conn": s0["conn"],
                      "segments": [s["id"] for s in segs], "text": " ".join(s["text"] for s in segs if s["text"]),
                      "clip": f"clips/{tid}.wav", "start_s": s0["start_s"], "end_s": s1["end_s"],
                      "speaker_overlap_frac": float(np.mean([s["speaker_overlap_frac"] for s in segs]))})
    with open(OUT_DIR / "segments.jsonl", "w") as f:
        for s in all_segments:
            f.write(json.dumps(s) + "\n")
    with open(OUT_DIR / "turns.jsonl", "w") as f:
        for t in turns:
            f.write(json.dumps(t) + "\n")
    with open(OUT_DIR / "connections.json", "w") as f:
        json.dump(conns, f, indent=1)
    print(f"{len(all_segments)} segments, {len(turns)} turns")


def asr(args):
    from faster_whisper import WhisperModel

    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    key = args.key or args.model
    out_path = OUT_DIR / f"ref_{key}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in open(out_path)}
    from faster_whisper import decode_audio

    items = [dict(json.loads(line), kind="segment") for line in open(OUT_DIR / "segments.jsonl")]
    items += [dict(json.loads(line), id=json.loads(line)["turn"], kind="turn") for line in open(OUT_DIR / "turns.jsonl")]
    by_id = {json.loads(line)["id"]: json.loads(line) for line in open(out_path)} if out_path.exists() else {}
    with open(out_path, "a") as f:
        for it in items:
            if it["id"] in done:
                continue
            if it["kind"] == "turn" and len(it["segments"]) == 1 and it["segments"][0] in by_id:
                # a single-fragment turn is the same audio as its segment
                rec = dict(by_id[it["segments"][0]], id=it["id"])
            else:
                path = str(OUT_DIR / it["clip"])
                rec = {"id": it["id"]}
                segs, info = model.transcribe(path, language="en", beam_size=5, vad_filter=False,
                                              condition_on_previous_text=False, temperature=0.0)
                segs = list(segs)
                rec["text"] = " ".join(s.text.strip() for s in segs).strip()
                rec["no_speech_prob"] = max((s.no_speech_prob for s in segs), default=1.0)
                rec["avg_logprob"] = float(np.mean([s.avg_logprob for s in segs])) if segs else None
                if args.detect and it["kind"] == "segment":
                    # language identification only, no forced language
                    lang, prob, _ = model.detect_language(decode_audio(path, sampling_rate=RATE))
                    rec["detected_language"], rec["detected_language_prob"] = lang, float(prob)
            by_id[it["id"]] = rec
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(it["id"], "|", rec["text"][:80], flush=True)


def openai_ref(args):
    import urllib.request
    import uuid

    key = os.environ["OPENAI_API_KEY"]
    out_path = OUT_DIR / f"ref_openai_{args.model}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in open(out_path)}
    items = [json.loads(line) for line in open(OUT_DIR / "segments.jsonl")]
    items += [dict(json.loads(line), id=json.loads(line)["turn"]) for line in open(OUT_DIR / "turns.jsonl")]
    seconds = 0.0
    with open(out_path, "a") as f:
        for it in items:
            if it["id"] in done:
                continue
            data = (OUT_DIR / it["clip"]).read_bytes()
            seconds += (len(data) - 44) / 2 / RATE
            boundary = uuid.uuid4().hex
            parts = []
            for name, value in (("model", args.model), ("language", "en"), ("response_format", "json")):
                parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
            parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                         f"Content-Type: audio/wav\r\n\r\n".encode() + data + b"\r\n")
            parts.append(f"--{boundary}--\r\n".encode())
            req = urllib.request.Request("https://api.openai.com/v1/audio/transcriptions", data=b"".join(parts),
                                         headers={"Authorization": f"Bearer {key}",
                                                  "Content-Type": f"multipart/form-data; boundary={boundary}"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    text = json.loads(resp.read())["text"]
            except Exception as exc:  # keep going; record the failure
                text, err = None, str(exc)[:200]
            else:
                err = None
            f.write(json.dumps({"id": it["id"], "text": text, "error": err}) + "\n")
            f.flush()
            print(it["id"], "|", (text or err or "")[:80], flush=True)
    print(f"audio seconds sent: {seconds:.1f}")


# ---------------------------------------------------------------- scoring

NON_ENGLISH_CHARS = re.compile(r"[¿¡áéíóúñãõçàèìòùâêîôûäëïöüßЀ-ӿ؀-ۿऀ-ॿ぀-ヿ一-鿿가-힯]", re.I)
# generic function words of languages the Live transcript has drifted into (not taken from transcripts)
NON_ENGLISH_WORDS = {"que", "qué", "yo", "eh", "sí", "por", "favor", "gracias", "hola", "está", "esta", "este",
                     "esto", "bueno", "vale", "pero", "como", "ahora", "aquí", "mira", "vamos", "não", "dois", "sim",
                     "oui", "merci", "ja", "nein", "und", "das", "ist", "nicht", "hai", "hain", "kya", "nahi"}
NUMBER_WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
                "7": "seven", "8": "eight", "9": "nine", "10": "ten"}
CONTRACTIONS = {"i'm": "i am", "it's": "it is", "that's": "that is", "what's": "what is", "you're": "you are",
                "don't": "do not", "can't": "cannot", "i'll": "i will", "let's": "let us", "didn't": "did not",
                "isn't": "is not", "doesn't": "does not", "won't": "will not", "i've": "i have", "you've": "you have",
                "there's": "there is", "he's": "he is", "she's": "she is", "we're": "we are", "they're": "they are",
                "wasn't": "was not", "aren't": "are not", "couldn't": "could not", "wouldn't": "would not",
                "here's": "here is", "how's": "how is", "who's": "who is", "where's": "where is",
                "gonna": "going to", "wanna": "want to", "okay": "ok", "alright": "all right",
                "yeah": "yes", "yep": "yes", "hmm": "", "mm": "", "mhm": "", "um": "", "uh": ""}
# spellings of the robot's name, normalised so name spelling is not scored as a word error
NAME_VARIANTS = re.compile(r"^(loopy|loopie|lupi|lupe|loupy|looby|lubi|luppi|luppy|loopi|lupy|lupie)$")
WAKE_HIT = re.compile(r"\b(loopy|loopie|lupi|lupe|loupy|looby|lubi|luppi|luppy|loopi|lupy|lupie)\b", re.I)
GHOST_RMS_DBFS = -38.0  # below this clip RMS a Live activity segment carried no speech (see method)
AMBIGUOUS = {"20260927T120157Z-03-live-002"}  # soft sound under robot speech; references disagree
MID_SENTENCE_AUDIO_CUT = {"20260927T090653Z-01-live-012"}  # reference continues the sentence in the next segment
TRANSCRIPT_TAIL_CARRIED = {"20260927T093720Z-01-live-004"}  # sentence tail emitted with the following ghost


def normalize(text):
    text = (text or "").lower().replace("’", "'").replace("+", " plus ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^\w\s']", " ", text)
    words = []
    for w in text.split():
        w = w.strip("'")
        if not w:
            continue
        w = CONTRACTIONS.get(w, w)
        w = NUMBER_WORDS.get(w, w)
        if NAME_VARIANTS.match(w):
            w = "loopy"
        words += [x for x in w.split() if x]
    return " ".join(words)


def is_non_english(text):
    if not text:
        return False
    if NON_ENGLISH_CHARS.search(text):
        return True
    words = normalize(text).split()
    return bool(words) and sum(w in NON_ENGLISH_WORDS for w in words) >= max(1, len(words) / 2)


def wer_counts(ref, hyp):
    import jiwer

    r, h = normalize(ref), normalize(hyp)
    if not r and not h:
        return {"ref_words": 0, "S": 0, "D": 0, "I": 0, "H": 0}
    if not r:
        return {"ref_words": 0, "S": 0, "D": 0, "I": len(h.split()), "H": 0}
    if not h:
        return {"ref_words": len(r.split()), "S": 0, "D": len(r.split()), "I": 0, "H": 0}
    o = jiwer.process_words(r, h)
    return {"ref_words": len(r.split()), "S": o.substitutions, "D": o.deletions, "I": o.insertions, "H": o.hits}


def agg(rows):
    c = Counter()
    for r in rows:
        c.update({k: r[k] for k in ("ref_words", "S", "D", "I", "H")})
    n = c["ref_words"]
    return {"ref_words": n, "wer": round((c["S"] + c["D"] + c["I"]) / n, 3) if n else None,
            "sub": round(c["S"] / n, 3) if n else None, "del": round(c["D"] / n, 3) if n else None,
            "ins": round(c["I"] / n, 3) if n else None}


def load_refs(name):
    path = OUT_DIR / f"ref_{name}.jsonl"
    return {json.loads(line)["id"]: json.loads(line) for line in open(path)} if path.exists() else {}


def label_segment(s):
    if s["index"] == 0:
        return "wake"
    if s["id"] in AMBIGUOUS:
        return "ambiguous"
    if s["rms_dbfs"] is not None and s["rms_dbfs"] < GHOST_RMS_DBFS:
        return "ghost"
    return "user"


def score(args):
    segs = [json.loads(line) for line in open(OUT_DIR / "segments.jsonl")]
    conns = json.load(open(OUT_DIR / "connections.json"))
    primary, second = load_refs(args.ref), load_refs(args.second)
    for s in segs:
        s["label"] = label_segment(s)
        s["ref"] = primary.get(s["id"], {}).get("text", "")
        s["ref2"] = second.get(s["id"], {}).get("text", "")
        s["refs_agree"] = (lambda c: c["ref_words"] > 0 and (c["S"] + c["D"] + c["I"]) / c["ref_words"] <= 0.25)(
            wer_counts(s["ref"], s["ref2"]))
        s["live_non_english"] = is_non_english(s["text"])
        s["ref_lang"] = primary.get(s["id"], {}).get("detected_language")

    pcm_cache = {}

    def snr(s):
        """Speech level (90th percentile of 20 ms frames) over the median floor 1.0-0.2 s before START."""
        key = (s["session"], s["conn"])
        if key not in pcm_cache:
            pcm_cache[key] = read_pcm(SESSIONS_DIR / s["session"] / "ws" / f"{s['conn']}.out.wav").astype(np.float32) / 32768
        x = pcm_cache[key]
        a0, a1 = int(s["start_s"] * RATE), int(s["end_s"] * RATE)
        floor = x[max(0, a0 - RATE):max(0, a0 - RATE // 5)]
        if len(floor) < 10 * FRAME:
            return None
        return float(np.percentile(_frames_db(x[a0:a1]), 90) - np.median(_frames_db(floor)))

    def summarize(sessions):
        ss = [s for s in segs if s["session"] in sessions]
        cc = [c for c in conns if c["session"] in sessions]
        user = [s for s in ss if s["label"] == "user"]
        ghosts = [s for s in ss if s["label"] == "ghost"]
        wakes = [s for s in ss if s["label"] == "wake"]
        # user turns: merge user fragments of one turn; compare concatenated Live text with concatenated reference
        turns = defaultdict(list)
        for s in user:
            turns[s["turn"]].append(s)
        turn_rows, turn_rows2, turn_rows_hc = [], [], []
        for fr in turns.values():
            live = " ".join(f["text"] for f in fr)
            turn_rows.append(wer_counts(" ".join(f["ref"] for f in fr), live))
            turn_rows2.append(wer_counts(" ".join(f["ref2"] for f in fr), live))
            if all(f["refs_agree"] for f in fr):
                turn_rows_hc.append(wer_counts(" ".join(f["ref"] for f in fr), live))
        seg_rows = [wer_counts(s["ref"], s["text"]) for s in user]
        # a turn is split when it holds more than one Live activity (user fragments or ghosts)
        all_turns = defaultdict(list)
        for s in ss:
            if s["label"] != "wake":
                all_turns[s["turn"]].append(s)
        user_turns = {t: v for t, v in all_turns.items() if any(x["label"] == "user" for x in v)}
        split = [t for t, v in user_turns.items() if len(v) > 1]
        split_user_user = [t for t, v in user_turns.items() if sum(x["label"] == "user" for x in v) > 1]
        ghost_after_user = sum(1 for s in ghosts if any(
            o["turn"] == s["turn"] and o["label"] == "user" and o["index"] < s["index"] for o in ss))
        ends = sum(c["activity_ends"] for c in cc)
        replies = sum(c["replies"] for c in cc)
        return {
            "connections": len(cc), "live_audio_min": round(sum(c["audio_s"] for c in cc) / 60, 1),
            "activity_ends": ends, "replies": replies,
            "ends_per_reply": round(ends / replies, 2) if replies else None,
            "segments": len(ss), "wake_segments": len(wakes), "user_segments": len(user),
            "ghost_segments": len(ghosts), "ambiguous_segments": sum(s["label"] == "ambiguous" for s in ss),
            "ghosts_per_100_user_segments": round(100 * len(ghosts) / len(user), 1) if user else None,
            "ghosts_following_user_speech_in_same_turn": ghost_after_user,
            "ghosts_with_live_text": sum(1 for s in ghosts if s["text"]),
            "ghosts_live_non_english": sum(1 for s in ghosts if s["live_non_english"]),
            "user_turns": len(user_turns), "user_turns_split": len(split),
            "user_turns_split_into_user_fragments": len(split_user_user),
            "mid_sentence_audio_cuts": sum(1 for s in ss if s["id"] in MID_SENTENCE_AUDIO_CUT),
            "transcript_tail_carried": sum(1 for s in ss if s["id"] in TRANSCRIPT_TAIL_CARRIED),
            "user_segments_live_non_english": sum(1 for s in user if s["live_non_english"]),
            "user_segments_ref_detected_non_english": sum(1 for s in user if s["ref_lang"] not in (None, "en")),
            "wer_user_turns_vs_primary": agg(turn_rows),
            "wer_user_turns_vs_second": agg(turn_rows2),
            "wer_user_turns_high_confidence_refs": dict(agg(turn_rows_hc), turns=len(turn_rows_hc)),
            "wer_user_segments_vs_primary": agg(seg_rows),
            "wake_live_hits": sum(1 for s in wakes if WAKE_HIT.search(s["text"])),
            "wake_ref_hits": sum(1 for s in wakes if WAKE_HIT.search(s["ref"])),
            "user_segments_robot_speaking_gt50pct": sum(1 for s in user if s["speaker_overlap_frac"] > 0.5),
            "user_speech_rms_dbfs_median": round(float(np.median([s["rms_dbfs"] for s in user])), 1) if user else None,
            "user_segments_with_clipping": sum(1 for s in user if s["clip_samples"] > 0),
            "wake_segments_with_clipping": sum(1 for s in wakes if s["clip_samples"] > 0),
            "wake_rms_dbfs_median": round(float(np.median([s["rms_dbfs"] for s in wakes])), 1) if wakes else None,
            "refs_agree_user_segments": sum(1 for s in user if s["refs_agree"]),
            "primary_ref_avg_logprob_median": (round(float(np.median([primary[s["id"]]["avg_logprob"] for s in user
                                                                       if primary.get(s["id"], {}).get("avg_logprob")
                                                                       is not None])), 2) if user else None),
            "user_snr_db_median": round(float(np.median([v for v in (snr(s) for s in user) if v is not None])), 1)
            if user else None,
        }

    out = {"primary_ref": args.ref, "second_ref": args.second, "sessions": {}, "groups": {}}
    for stamp, group, _ in SESSIONS:
        out["sessions"][stamp] = dict(summarize({stamp}), group=group)
    for g in ("default", "vad500"):
        out["groups"][g] = summarize({s for s, gg, _ in SESSIONS if gg == g})
    with open(OUT_DIR / "score.json", "w") as f:
        json.dump(out, f, indent=1)
    with open(OUT_DIR / "segments_scored.jsonl", "w") as f:
        for s in segs:
            f.write(json.dumps(dict(s, **{"wer_" + k: v for k, v in wer_counts(s["ref"], s["text"]).items()})) + "\n")
    print(json.dumps(out["groups"], indent=1))


# ---------------------------------------------------------------- replay scoring

def replay_score(args):
    """Score replays of the same audio under each VAD/transcription variant."""
    segs = [json.loads(line) for line in open(OUT_DIR / "segments.jsonl")]
    primary = load_refs(args.ref)
    rdir = OUT_DIR / "replay"
    res = {}

    def finished(variant, stem):
        log = rdir / "logs" / f"{variant}-{stem}.log"
        return log.exists() and "done" in log.read_text()

    vdirs = [p for p in sorted(rdir.iterdir()) if p.is_dir() and p.name != "logs" and any(p.glob("*.jsonl"))]
    # compare variants on the connections every variant has finished
    common = set.intersection(*[{f.stem for f in v.glob("*.jsonl") if finished(v.name, f.stem)} for v in vdirs])
    res["_connections_compared"] = sorted(common)
    for vdir in vdirs:
        rows = defaultdict(Counter)
        wer_rows = defaultdict(list)
        per_conn = {}
        for stamp, group, _ in SESSIONS:
            for path in sorted(vdir.glob(f"{stamp[:16]}-*.jsonl")):
                if path.stem not in common:
                    continue
                conn = path.stem[17:]
                out_pcm = read_pcm(SESSIONS_DIR / stamp / "ws" / f"{conn}.out.wav").astype(np.float32) / 32768
                recs = [json.loads(line) for line in open(path)]
                acts, cur, replies, has_audio, interrupted = [], None, 0, False, 0
                for r in recs:
                    m = r.get("msg")
                    if not m:
                        continue
                    va = m.get("voiceActivity")
                    if va:
                        off = parse_offset(va.get("audioOffset", "nan"))
                        if va["type"] == "ACTIVITY_START":
                            cur = {"start": off, "end": None, "text": ""}
                            acts.append(cur)
                        elif cur is not None and cur["end"] is None:
                            cur["end"] = off
                    sc = m.get("serverContent", {})
                    if "inputTranscription" in sc and acts:
                        acts[-1]["text"] += sc["inputTranscription"].get("text", "")
                    if "modelTurn" in sc:
                        has_audio = True
                    if sc.get("interrupted"):
                        interrupted += 1
                    if sc.get("turnComplete"):
                        replies += int(has_audio)
                        has_audio = False
                if not acts:
                    continue
                for i, a in enumerate(acts):
                    a["end"] = a["end"] if a["end"] is not None else len(out_pcm) / RATE
                    x = out_pcm[max(0, int((a["start"] - PRE_PAD_S) * RATE)):int(a["end"] * RATE)]
                    a["rms"] = float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)) if len(x) else -99
                    a["ghost"] = a["rms"] < GHOST_RMS_DBFS
                    a["gap_prev"] = a["start"] - acts[i - 1]["end"] if i else None
                c = rows[group]
                c["connections"] += 1
                c["activities"] += len(acts)
                c["replies"] += replies
                c["interrupted"] += interrupted
                c["ghosts"] += sum(a["ghost"] for a in acts)
                c["ghosts_with_text"] += sum(a["ghost"] and bool(a["text"].strip()) for a in acts)
                c["non_english_transcripts"] += sum(is_non_english(a["text"]) for a in acts)
                c["non_english_on_speech"] += sum(is_non_english(a["text"]) and not a["ghost"] for a in acts[1:])
                c["speech_activities_after_first"] += sum(not a["ghost"] for a in acts[1:])
                # consecutive speech activities <2 s apart with no reply between them are one split turn
                c["speech_splits_lt2s"] += sum(1 for i, a in enumerate(acts) if i > 1 and not a["ghost"]
                                               and not acts[i - 1]["ghost"] and a["gap_prev"] < 2.0)
                c["wake_hit"] += int(bool(WAKE_HIT.search(acts[0]["text"])))
                # connection-level WER: all non-ghost Live text vs the references of every wake and user
                # segment of the original recording (independent of how each variant segments the audio)
                live = " ".join(a["text"] for a in acts if not a["ghost"])
                ghost_text = " ".join(a["text"] for a in acts[1:] if a["ghost"])
                ref = " ".join(primary.get(s["id"], {}).get("text", "") for s in segs
                               if s["session"] == stamp and s["conn"] == conn
                               and label_segment(s) in ("user", "wake"))
                wer_rows[group].append(wer_counts(ref, live))
                c["ghost_words"] += len(normalize(ghost_text).split())
                per_conn[path.stem] = {"activities": len(acts), "ghosts": sum(a["ghost"] for a in acts),
                                       "non_english": sum(is_non_english(a["text"]) for a in acts),
                                       "wer": agg([wer_counts(ref, live)])["wer"]}
        res[vdir.name] = {g: dict(rows[g], ends_per_reply=round(rows[g]["activities"] / rows[g]["replies"], 2)
                                   if rows[g]["replies"] else None, wer_speech=agg(wer_rows[g]))
                          for g in rows}
        res[vdir.name]["all"] = {"wer_speech": agg(wer_rows["default"] + wer_rows["vad500"]),
                                 **{k: rows["default"][k] + rows["vad500"][k] for k in
                                    set(rows["default"]) | set(rows["vad500"])}}
        res[vdir.name]["all"]["ends_per_reply"] = (round(res[vdir.name]["all"]["activities"] /
                                                         res[vdir.name]["all"]["replies"], 2)
                                                   if res[vdir.name]["all"].get("replies") else None)
        res[vdir.name]["per_connection"] = per_conn
    with open(OUT_DIR / "replay_score.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- confounders

def _targets(stamp):
    ts, an, rot = [], [], []
    for line in open(SESSIONS_DIR / stamp / "targets.jsonl"):
        r = json.loads(line)
        ts.append(r["t"])
        an.append(r["antennas"])
        rot.append(np.array(r["head"])[:3, :3])
    ts, an = np.array(ts), np.array(an)
    dt = np.diff(ts)
    dt[dt <= 0] = 1e-3
    ant_speed = np.max(np.abs(np.diff(an, axis=0)), axis=1) / dt  # rad/s
    head_speed = np.array([np.degrees(np.arccos(np.clip((np.trace(rot[i].T @ rot[i + 1]) - 1) / 2, -1, 1)))
                           for i in range(len(rot) - 1)]) / dt  # deg/s
    return ts[1:], ant_speed, head_speed


def _frames_db(x):
    fr = x[: len(x) // FRAME * FRAME].reshape(-1, FRAME)
    return 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)


def confounders(args):
    segs = [json.loads(line) for line in open(OUT_DIR / "segments.jsonl")]
    for s in segs:
        s["label"] = label_segment(s)
    by = {(s["session"], s["conn"], s["index"]): s for s in segs}
    out = {"echo": {}, "antenna": {}, "groups": {}}
    chain = defaultdict(lambda: [0, 0, []])
    envelopes = defaultdict(list)
    post_end = defaultdict(list)
    hang = defaultdict(list)
    ghost_motion = Counter()
    for stamp, group, _ in SESSIONS:
        sdir = SESSIONS_DIR / stamp
        spk = speaker_intervals(sdir)
        t_mot, ant_speed, head_speed = _targets(stamp)
        fast = t_mot[ant_speed > 2.0]
        mic = read_pcm(sdir / "mic_16k.wav").astype(np.float32) / 32768
        mrows = [json.loads(line) for line in open(sdir / "mic_16k.jsonl")]
        mcap = np.array([r["captured_at"] for r in mrows])
        moff = np.array([r["offset"] for r in mrows])
        speech_spans = [(s["cap_start"] - 0.3, s["cap_end"]) for s in segs
                        if s["session"] == stamp and s["label"] in ("user", "wake", "ambiguous")]
        for live in sorted((sdir / "ws").glob("*-live.jsonl")):
            conn = live.stem
            rows, events = load_live(live)
            out_pcm = read_pcm(sdir / "ws" / f"{conn}.out.wav")
            x = out_pcm.astype(np.float32) / 32768
            clock = CaptureClock(sdir, out_pcm, rows)
            # echo: mic level while only the robot is audible vs while nobody is
            n = len(x) // FRAME
            db = _frames_db(x)
            cap = np.array([clock.capture_time(i * FRAME) for i in range(n)])
            robot = np.zeros(n, bool)
            for a, b in spk:
                robot |= (cap >= a) & (cap < b)
            user = np.zeros(n, bool)
            pos = np.arange(n) * FRAME / RATE
            for s in segs:
                if s["session"] == stamp and s["conn"] == conn:
                    user |= (pos >= s["start_s"] - PRE_PAD_S) & (pos < s["end_s"])
            spk_rows = [json.loads(line) for line in open(sdir / "speaker.jsonl")]
            spk_pcm = read_pcm(sdir / "speaker.wav").astype(np.float32) / 32768
            spk_db = [20 * np.log10(np.sqrt(np.mean(spk_pcm[r["offset"]:r["offset"] + r["samples"]] ** 2)) + 1e-9)
                      for r in spk_rows if r.get("peak", 0) > SPEAKER_VOICED_PEAK]
            ro, qu = robot & ~user, ~robot & ~user
            out["echo"][f"{stamp[:16]}-{conn}"] = {
                "group": group, "robot_only_s": round(float(ro.sum() * 0.02), 1),
                "mic_dbfs_robot_only_median": round(float(np.median(db[ro])), 1) if ro.any() else None,
                "mic_dbfs_quiet_median": round(float(np.median(db[qu])), 1),
                "speaker_dbfs_median": round(float(np.median(spk_db)), 1) if spk_db else None,
                "live_starts_while_robot_audible": sum(1 for s in segs if s["session"] == stamp
                                                       and s["conn"] == conn and s["robot_talking_at_start"]),
            }
            # transcript arrival -> fast antenna move
            for t, kind, _ in events:
                if kind != "input_text":
                    continue
                chain[group][0] += 1
                j = np.searchsorted(fast, t)
                if j < len(fast) and fast[j] - t < 1.5:
                    chain[group][1] += 1
                    chain[group][2].append(float(fast[j] - t))
            # post-END transients and end-of-speech hangover for user and wake activities
            for s in segs:
                if s["session"] != stamp or s["conn"] != conn or s["label"] not in ("user", "wake"):
                    continue
                e = s["end_s"]
                pre, post = x[int((e - 0.4) * RATE):int(e * RATE)], x[int((e + 0.2) * RATE):int((e + 1.2) * RATE)]
                if len(pre) >= FRAME and len(post) >= 40 * FRAME:
                    nxt = by.get((stamp, conn, s["index"] + 1))
                    ghost = bool(nxt and nxt["label"] == "ghost" and nxt["start_s"] - e < 1.5)
                    post_end[group].append((float(_frames_db(post).max() - np.median(_frames_db(pre))), ghost))
                if s["label"] == "user":
                    seg_db = _frames_db(x[int(s["start_s"] * RATE):int(e * RATE)])
                    voiced = np.where(seg_db > max(np.percentile(seg_db, 95) - 25, -45))[0]
                    if len(voiced):
                        hang[group].append(e - (s["start_s"] + (voiced[-1] + 1) * FRAME / RATE))
        # isolated antenna bursts: mic envelope from -0.5 s to +1.5 s around the command
        onsets, prev, last = [], False, -9.0
        for i, v in enumerate(ant_speed > 2.0):
            if v and not prev and t_mot[i] - last > 1.0:
                onsets.append(t_mot[i])
            if v:
                last = t_mot[i]
            prev = v
        for t in onsets:
            if overlap(t - 1.0, t + 2.0, spk) > 0 or any(a - 1.5 <= t <= b + 1.5 for a, b in speech_spans):
                continue
            j = np.searchsorted(mcap, t - 0.5)
            if j >= len(mcap) - 200:
                continue
            o = moff[j] + int((t - 0.5 - mcap[j]) * RATE)
            env = _frames_db(mic[o:o + 2 * RATE])
            if len(env) == 100:
                envelopes[group].append(env - np.median(env[:20]))
        for s in segs:
            if s["session"] != stamp or s["label"] != "ghost":
                continue
            m = (t_mot >= s["cap_start"] - 1.0) & (t_mot <= s["cap_start"] + 0.3)
            a, h = bool((ant_speed[m] > 2).any()), bool((head_speed[m] > 15).any())
            ghost_motion["antenna" if a and not h else "antenna+head" if a else "head" if h else "none"] += 1
    for g in ("default", "vad500"):
        env = np.median(np.array(envelopes[g]), axis=0) if envelopes[g] else None
        pe = post_end[g]
        out["groups"][g] = {
            "transcripts": chain[g][0], "transcripts_followed_by_antenna_move_1p5s": chain[g][1],
            "transcript_to_antenna_ms_median": round(1000 * float(np.median(chain[g][2])), 1),
            "isolated_antenna_bursts": len(envelopes[g]),
            "mic_rise_db_0p4_0p6s_after_antenna_command": (round(float(env[45:55].mean()), 1)
                                                            if env is not None else None),
            "mic_rise_db_peak_after_0p2s": round(float(env[35:].max()), 1) if env is not None else None,
            "mic_rise_peak_time_s": round(float(np.argmax(env[35:]) * 0.02 + 0.2), 2) if env is not None else None,
            "post_end_windows": len(pe), "post_end_rise_gt12db": sum(1 for r, _ in pe if r > 12),
            "post_end_followed_by_ghost": sum(1 for _, gh in pe if gh),
            "end_of_speech_to_activity_end_s_median": round(float(np.median(hang[g])), 2),
        }
    out["ghost_motion_within_1s_before_start"] = dict(ghost_motion)
    with open(OUT_DIR / "confounders.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["groups"], indent=1), json.dumps(out["ghost_motion_within_1s_before_start"]))


def replay_extras(args):
    """Missed user utterances and activityEnd shift per variant, from the replays."""
    segs = [json.loads(line) for line in open(OUT_DIR / "segments.jsonl")]
    rdir = OUT_DIR / "replay"

    def activities(path):
        acts, cur = [], None
        for line in open(path):
            m = json.loads(line).get("msg")
            va = (m or {}).get("voiceActivity")
            if not va:
                continue
            off = parse_offset(va["audioOffset"])
            if va["type"] == "ACTIVITY_START":
                cur = [off, None]
                acts.append(cur)
            elif cur is not None and cur[1] is None:
                cur[1] = off
        return [a for a in acts if a[1] is not None]

    res = {}
    base = rdir / "vad500"
    for vdir in sorted(p for p in rdir.iterdir() if p.is_dir() and p.name != "logs" and any(p.glob("*.jsonl"))):
        missed, total, shift, missed_rms = Counter(), Counter(), [], []
        for s in segs:
            label = label_segment(s)
            path = vdir / f"{s['session'][:16]}-{s['conn']}.jsonl"
            if not path.exists():
                continue
            total[label] += 1
            if not any(a[0] < s["end_s"] - 0.3 and a[1] > s["start_s"] for a in activities(path)):
                missed[label] += 1
                if label == "user":
                    missed_rms.append(round(s["rms_dbfs"], 1))
        for f in base.glob("*.jsonl"):
            g = vdir / f.name
            if not g.exists():
                continue
            a_acts = activities(f)
            for bs, be in activities(g):
                ends = [ae for as_, ae in a_acts if bs - 0.05 <= ae <= be + 0.05]
                if ends:
                    shift.append(be - max(ends))
        res[vdir.name] = {"user_utterances": total["user"], "missed_user": missed["user"],
                          "missed_user_rms_dbfs": sorted(missed_rms),
                          "ghosts_not_triggered": missed["ghost"], "ghosts": total["ghost"],
                          "activity_end_shift_vs_vad500_s_median": round(float(np.median(shift)), 2) if shift else None}
    # run-to-run noise: the 500 ms replay against the recorded Live transcripts of the same audio
    rows = []
    for f in sorted(base.glob("*.jsonl")):
        texts = []
        for line in open(f):
            m = json.loads(line).get("msg") or {}
            if m.get("voiceActivity", {}).get("type") == "ACTIVITY_START":
                texts.append("")
            if "inputTranscription" in m.get("serverContent", {}) and texts:
                texts[-1] += m["serverContent"]["inputTranscription"].get("text", "")
        orig = " ".join(s["text"] for s in segs if f"{s['session'][:16]}-{s['conn']}" == f.stem)
        rows.append(wer_counts(orig, " ".join(texts)))
    res["_replay_vad500_vs_recorded_transcripts"] = agg(rows)
    # token usage of all replays (usageMetadata at turnComplete)
    tokens = Counter()
    for f in rdir.glob("*/*.jsonl"):
        for line in open(f):
            u = (json.loads(line).get("msg") or {}).get("usageMetadata")
            if not u:
                continue
            for d in u.get("promptTokensDetails", []):
                tokens["in_" + d["modality"].lower()] += d.get("tokenCount", 0)
            for d in u.get("responseTokensDetails", []):
                tokens["out_" + d["modality"].lower()] += d.get("tokenCount", 0)
            tokens["thoughts"] += u.get("thoughtsTokenCount", 0)
            tokens["total"] += u.get("totalTokenCount", 0)
    res["_replay_tokens"] = dict(tokens)
    with open(OUT_DIR / "replay_extras.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def summary(args):
    """Aggregate-only JSON for git: no transcripts, no per-utterance text."""
    score_ = json.load(open(OUT_DIR / "score.json"))
    replay = json.load(open(OUT_DIR / "replay_score.json"))
    out = {
        "note": "Aggregates from research/measurements/scripts/live_mishearing.py; private inputs under "
                "~/loopy-data/analysis/mishearing-2026-09-27",
        "references": {"primary": score_["primary_ref"], "second": score_["second_ref"]},
        "recorded": {"groups": score_["groups"], "sessions": score_["sessions"]},
        "replay": {k: v for k, v in replay.items()},
    }
    for name in ("replay_extras", "confounders", "levels", "face_width_summary"):
        p = OUT_DIR / f"{name}.json"
        if p.exists():
            out[name] = json.load(open(p))
    dest = Path(args.dest)
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {dest}")


# ---------------------------------------------------------------- levels

def levels(args):
    res = {}
    for stamp, group, _ in SESSIONS:
        sdir = SESSIONS_DIR / stamp
        mic = read_pcm(sdir / "mic_16k.wav").astype(np.float32) / 32768
        raw_path = sdir / "mic_raw.wav"
        raw = read_pcm(raw_path)
        raw = raw[: len(raw) // 2 * 2].reshape(-1, 2).astype(np.float32) / 32768
        frame = mic[: len(mic) // FRAME * FRAME].reshape(-1, FRAME)
        rms = np.sqrt(np.mean(frame ** 2, axis=1))
        db = 20 * np.log10(rms + 1e-9)
        res[stamp] = {
            "group": group,
            "mic16k_minutes": len(mic) / RATE / 60,
            "mic16k_noise_floor_dbfs_p10": float(np.percentile(db, 10)),
            "mic16k_median_dbfs": float(np.percentile(db, 50)),
            "mic16k_p95_dbfs": float(np.percentile(db, 95)),
            "mic16k_p99_dbfs": float(np.percentile(db, 99)),
            "mic16k_peak": float(np.max(np.abs(mic))),
            "mic16k_clipped_samples": int(np.sum(np.abs(mic) >= 0.999)),
            "mic_raw_peak_ch": [float(np.max(np.abs(raw[:, c]))) for c in range(2)],
            "mic_raw_clipped_samples": int(np.sum(np.abs(raw) >= 0.999)),
            "mic_raw_ch_corr": float(np.corrcoef(raw[::16, 0], raw[::16, 1])[0, 1]),
        }
        print(stamp, json.dumps(res[stamp]), flush=True)
    json.dump(res, open(OUT_DIR / "levels.json", "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract")
    a = sub.add_parser("asr")
    a.add_argument("--model", default="large-v3")
    a.add_argument("--key")
    a.add_argument("--threads", type=int, default=16)
    a.add_argument("--detect", action="store_true")
    o = sub.add_parser("openai")
    o.add_argument("--model", default="gpt-4o-transcribe")
    s = sub.add_parser("score")
    s.add_argument("--ref", default="large-v3-turbo")
    s.add_argument("--second", default="openai_gpt-4o-transcribe")
    r = sub.add_parser("replay-score")
    r.add_argument("--ref", default="large-v3-turbo")
    sub.add_parser("confounders")
    sub.add_parser("replay-extras")
    m = sub.add_parser("summary")
    m.add_argument("--dest", default=str(Path(__file__).resolve().parents[1] / "live-mishearing-2026-09-27.json"))
    sub.add_parser("levels")
    args = p.parse_args()
    {"extract": extract, "asr": asr, "openai": openai_ref, "score": score, "replay-score": replay_score,
     "confounders": confounders, "replay-extras": replay_extras, "summary": summary,
     "levels": levels}[args.cmd](args)


if __name__ == "__main__":
    main()

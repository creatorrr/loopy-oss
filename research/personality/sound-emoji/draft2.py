"""Draft 2: real recordings instead of synthesis, several candidates per slot, picked by ear.

  python draft2.py      # writes draft2/*.ogg and audition2.html (audio embedded)

Draft 1 was judged "garbage" on audio quality (checks/verdicts-draft1.json): ten
sounds kept, five slots dropped, seventeen to redo. This builds candidates for those
seventeen from human-made recordings in ~/reachy-sound-candidates (see _notes/sources.md
for licences): either a recording trimmed to its first gesture, or draft 1's score
replayed on sampled instruments (glockenspiel, kalimba, woodblock, single claps).
I cannot hear any of it; the page exists so Diwank can choose.
"""

import base64
import html
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).parent
SRC = Path.home() / "reachy-sound-candidates"
OUT = HERE / "draft2"
SR = 48000
NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def midi(name):  # "G#5" → 80
    return 12 * (int(name[-1]) + 1) + NOTE[name[:-1]]


def find(pattern):
    hits = sorted(SRC.rglob(pattern))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(float)


def fade(x, seconds=0.06):
    n = min(len(x), int(seconds * SR))
    x = x.copy()
    x[-n:] *= np.linspace(1, 0, n)
    return x


def first_gesture(x, max_s, *, start=0.0, gap=0.30, floor_db=-42):
    """Skip to the first sound after `start`, keep until `gap` seconds of quiet or max_s."""
    x = x[int(start * SR):]
    env = np.convolve(np.abs(x), np.ones(480) / 480, mode="same")
    live = env > np.max(env) * 10 ** (floor_db / 20)
    if not live.any():
        return x[: int(max_s * SR)]
    i = max(0, int(np.argmax(live)) - 240)
    quiet, end = 0, min(len(x), i + int(max_s * SR))
    for j in range(i, end, 480):
        quiet = 0 if live[j] else quiet + 480
        if quiet >= gap * SR:
            end = j
            break
    return fade(x[i:end], 0.04 if end - i < SR else 0.12)


def note(sample_path, sample_midi, target_midi, seconds, gain=1.0):
    """Replay one recorded note at another pitch (plain resampling, like a toy sampler)."""
    x = first_gesture(load(sample_path), 6.0, gap=2.0)
    ratio = 2 ** ((target_midi - sample_midi) / 12)
    idx = np.arange(0, len(x) - 1, ratio)
    y = np.interp(idx, np.arange(len(x)), x)[: int(seconds * SR)]
    return fade(y, min(0.15, seconds / 2)) * gain


def seq(events):
    total = max(int(t * SR) + len(s) for t, s in events)
    out = np.zeros(total)
    for t, s in events:
        i = int(t * SR)
        out[i:i + len(s)] += s
    return out


def glock(name, seconds=0.9, gain=1.0, level="soft"):
    near = min(("G4", "C5", "G5", "C6", "G6", "C7"), key=lambda n: abs(midi(n) - midi(name)))
    return note(find(f"glock_{level}_{near}_0*.wav"), midi(near), midi(name), seconds, gain)


KALIMBA = {"B3": "B3_k3", "C#4": "C#4_k2", "D#4": "D#4_k13", "F#4": "F#4_k14", "A4": "A4_k1", "B4": "B4_k15",
           "G#3": "G#3_k4", "F#3": "F#3_k5"}


def kalimba(name, seconds=0.9, gain=1.0):
    near = min(KALIMBA, key=lambda n: abs(midi(n) - midi(name)))
    return note(find(f"Mbira6_Normal_MainSpirit_{KALIMBA[near]}_*.wav"), midi(near), midi(name), seconds, gain)


def clip(pattern, max_s, **kw):
    return first_gesture(load(find(pattern)), max_s, **kw)


def claps(pattern_list, times, gains):
    return seq([(t, first_gesture(load(find(p)), 0.5) * g) for p, t, g in zip(pattern_list, times, gains)])


# slot → [(label, what it is, source note, builder)]
def build():
    solo = [f"SoloClap_vl{i}.wav" for i in (2, 3, 2, 4, 3, 2)]
    return {
        "tada": [
            ("glock rise", "three glockenspiel notes G5-C6-G6, last one rings", "VCSL CC0, replayed", lambda: seq([(0, glock("G5", 0.3, 0.7)), (0.12, glock("C6", 0.3, 0.8)), (0.25, glock("G6", 1.1))])),
            ("kalimba rise", "three kalimba notes F#4-B4-F#5", "VCSL CC0, replayed", lambda: seq([(0, kalimba("F#4", 0.3, 0.7)), (0.13, kalimba("B4", 0.3, 0.8)), (0.27, kalimba("F#5", 1.2))])),
            ("material celebration", "Google Material 'simple celebration 01'", "Material CC-BY 4.0", lambda: clip("hero_simple-celebration-01.ogg", 1.6, gap=0.6)),
            ("material complete", "Google Material 'selection complete celebration'", "Material CC-BY 4.0", lambda: clip("navigation_selection-complete-celebration.ogg", 1.3, gap=0.6)),
            ("ta-da voice/horn", "Freesound 'TaDa' by jimhancock", "Freesound, see manifest", lambda: clip("376318_*TaDa*.mp3", 2.0, gap=0.5)),
            ("cute complete", "OpenGameArt 'cute mission complete'", "OGA CC0", lambda: clip("complete_0.*", 1.2, gap=0.5)),
        ],
        "clap": [
            ("six solo claps", "one pair of hands, six claps, last one softer", "VCSL CC0, sequenced", lambda: claps(solo, np.cumsum([0, .17, .15, .16, .14, .19]), [.9, 1, .9, 1, .9, .6])),
            ("four solo claps", "one pair of hands, four unhurried claps", "VCSL CC0, sequenced", lambda: claps(solo[:4], [0, .22, .43, .66], [.9, 1, .9, .7])),
            ("small room applause", "real applause, first 2.2 s, faded", "Commons, see manifest", lambda: fade(clip("277021*applause*", 2.2, gap=3.0), 0.7)),
            ("one hand clapping", "Commons 'OneHandClapping', first gesture", "Commons, see manifest", lambda: clip("OneHandClapping*", 1.6, gap=0.5)),
        ],
        "rimshot": [
            ("bah-dum", "Kevin MacLeod rimshot 'Bah-dum'", "Commons CC-BY 3.0", lambda: clip("*rimshots - Bah-dum.*", 1.6, gap=0.6)),
            ("bu-doo", "Kevin MacLeod 'Bu-doo'", "Commons CC-BY 3.0", lambda: clip("*rimshots - Bu-doo.*", 1.6, gap=0.6)),
            ("d-dum-ping", "Kevin MacLeod 'D-dum-ping'", "Commons CC-BY 3.0", lambda: clip("*rimshots - D-dum-ping.*", 2.0, gap=0.6)),
            ("ba-da-dum", "Freesound 'Ba da dum' by Simon Lacelle", "Freesound, see manifest", lambda: clip("37215_*.mp3", 2.0, gap=0.6)),
            ("tiny: wood, wood, ting", "two woodblock clicks and a finger cymbal", "VCSL CC0, sequenced", lambda: seq([(0, clip("wood_click_mp.wav", 0.3)), (0.14, clip("wood_click_mp.wav", 0.3)), (0.32, clip("Fing_Cymb.wav", 1.0, gap=1.5) * 0.6)])),
        ],
        "got-it": [
            ("material confirm up", "Google Material 'state change confirm up'", "Material CC-BY 4.0", lambda: clip("state-change_confirm-up.ogg", 0.9)),
            ("material forward", "Google Material 'navigation forward selection'", "Material CC-BY 4.0", lambda: clip("navigation_forward-selection.ogg", 1.1)),
            ("kenney confirmation 2", "Kenney interface 'confirmation_002'", "Kenney CC0", lambda: clip("confirmation_002.ogg", 0.7)),
            ("kenney confirmation 4", "Kenney interface 'confirmation_004'", "Kenney CC0", lambda: clip("confirmation_004.ogg", 0.7)),
            ("glock fifth", "two soft glockenspiel notes C6 then G6", "VCSL CC0, replayed", lambda: seq([(0, glock("C6", 0.5, 0.8)), (0.09, glock("G6", 0.9))])),
            ("kalimba pair", "two kalimba notes B4 then F#5", "VCSL CC0, replayed", lambda: seq([(0, kalimba("B4", 0.5, 0.8)), (0.1, kalimba("F#5", 0.9))])),
        ],
        "sparkle": [
            ("bell tree stroke", "real bell tree glissando, first 1.4 s", "VCSL CC0", lambda: fade(clip("BellTree_Stroke_1_Mid.wav", 1.4, gap=2), 0.5)),
            ("wind chimes up", "real wind chimes, fast ascending, 1.3 s", "VCSL CC0", lambda: fade(clip("windchimes_fastAsc1.wav", 1.3, gap=2), 0.5)),
            ("glock arpeggio", "C6-E6-G6-C7 quick and light", "VCSL CC0, replayed", lambda: seq([(i * .075, glock(n, .5, .6 + .1 * i)) for i, n in enumerate(["C6", "E6", "G6", "C7"])])),
            ("kalimba arpeggio", "B4-D#5-F#5-B5", "VCSL CC0, replayed", lambda: seq([(i * .08, kalimba(n, .6, .6 + .1 * i)) for i, n in enumerate(["B4", "D#5", "F#5", "B5"])])),
        ],
        "womp-womp": [
            ("sad trombone", "the real thing (Commons 'Sad Trombone'), up to 3.5 s", "Commons, see manifest", lambda: clip("Sad Trombone.*", 3.5, gap=0.8)),
            ("sad trombone (Joe Lamb)", "another real one", "Commons, see manifest", lambda: clip("Sad Trombone-Joe Lamb*", 3.5, gap=0.8)),
            ("wah-wah", "Freesound 'wah wah sad trombone' by kirbydx", "Freesound, see manifest", lambda: clip("175409_*.mp3", 3.5, gap=0.8)),
            ("toy train whistle fall", "a toy whistle note that droops", "VCSL CC0", lambda: clip("Main_TrainLow_Fall-001.wav", 1.8, gap=0.6)),
            ("slide whistle down", "Freesound slide whistle down by FreqMan", "Freesound, see manifest", lambda: clip("88427_*.mp3", 1.6, gap=0.5)),
            ("kalimba womp-womp", "draft 1's two small falls, on kalimba", "VCSL CC0, replayed", lambda: seq([(0, kalimba("D#4", .3, .9)), (.16, kalimba("C#4", .4)), (.5, kalimba("B3", .3, .9)), (.68, kalimba("G#3", 1.0))])),
        ],
        "there-there": [
            ("kalimba, two soft", "B3 twice, second ends a step up", "VCSL CC0, replayed", lambda: seq([(0, kalimba("B3", .5, .6)), (.42, kalimba("B3", .4, .6)), (.62, kalimba("C#4", 1.0, .5))])),
            ("glock, two soft low", "G4 twice, gentle", "VCSL CC0, replayed", lambda: seq([(0, glock("G4", .6, .6)), (.45, glock("G4", 1.0, .55))])),
            ("marimba, two soft", "two soft low marimba notes", "VCSL CC0, replayed", lambda: seq([(0, note(find("Marimba_hit_Outrigger_C4_soft_01.wav"), 60, 60, .6, .8)), (.45, note(find("Marimba_hit_Outrigger_C4_soft_01.wav"), 60, 62, 1.0, .7))])),
        ],
        "drumroll": [
            ("snare roll intro", "Commons 'Drum Roll Intro', first 1.5 s", "Commons, see manifest", lambda: fade(clip("Drum Roll Intro*", 1.5, gap=2), 0.25)),
            ("quiet roll", "Kevin MacLeod 'Quiet-roll', first 1.5 s", "Commons CC-BY 3.0", lambda: fade(clip("*rimshots - Quiet-roll.*", 1.5, gap=2), 0.25)),
            ("fingers on table", "Freesound fingers drumming on a table, 1.4 s", "Freesound, see manifest", lambda: fade(clip("408478_*.mp3", 1.4, gap=2), 0.2)),
            ("woodblock roll", "26 tiny woodblock taps swelling", "VCSL CC0, sequenced", lambda: seq([(i * .034, clip("wood_click_pp_rr%d.wav" % (1 + i % 3), .12) * (.3 + .7 * i / 26)) for i in range(26)])),
        ],
        "steam": [
            ("toy train toot", "short toy train whistle", "VCSL CC0", lambda: clip("Main_TrainMed_Short-001.wav", 1.3, gap=0.6)),
            ("siren whistle up", "comic siren whistle rising, 1.5 s", "VCSL CC0", lambda: fade(clip("Main_SirenWhistle-005.wav", 1.5, gap=2), 0.3)),
            ("ball whistle", "short ball whistle blast", "VCSL CC0", lambda: clip("Main_BallWhistle_Short-001.wav", 1.0, gap=0.6)),
            ("slide whistle up", "Freesound slide whistle up by FreqMan", "Freesound, see manifest", lambda: clip("88428_*.mp3", 1.5, gap=0.5)),
        ],
        "shiver": [
            ("vibraslap", "a vibraslap rattle (the cartoon teeth-chatter)", "VCSL CC0", lambda: clip("vibraslap_rr1.wav", 1.3, gap=1.0) * 0.7),
            ("ratchet slow", "slow ratchet clicks", "VCSL CC0", lambda: clip("Ratchet1_Slow_rr1_Mid.wav", 1.2, gap=1.0) * 0.7),
            ("flexatone quiver", "fast flexatone wobble", "VCSL CC0", lambda: clip("flexatone_fast.wav", 1.2, gap=1.0) * 0.7),
        ],
        "boing (kept; alternatives)": [
            ("flexatone", "the real cartoon boing instrument", "VCSL CC0", lambda: clip("flexatone1.wav", 1.3, gap=1.0)),
            ("jaw harp", "Freesound jaw harp by James Keeble", "Freesound, see manifest", lambda: clip("431985_*.mp3", 1.3, gap=0.6)),
            ("boing", "Freesound 'Boing 2' by magnuswaker", "Freesound, see manifest", lambda: clip("540790_*.mp3", 1.3, gap=0.6)),
        ],
        "gulp": [
            ("pop", "OpenGameArt pop 5", "OGA CC0", lambda: clip("pop5.*", 0.6)),
            ("drop", "Kenney interface 'drop_004'", "Kenney CC0", lambda: clip("drop_004.ogg", 0.5)),
            ("marimba plunk", "falling kalimba blip into a low marimba note", "VCSL CC0, replayed", lambda: seq([(0, kalimba("A4", .12, .7)), (.1, note(find("Marimba_hit_Outrigger_C2_med_01.wav"), 36, 43, .5))])),
        ],
    }


# Voice-like slots have no clean free source; these creature clips are unsorted, so tag any that fit.
VOICE_SLOTS = ["giggle", "ooh", "bleh", "nuh-uh", "ahem", "psst", "gulp", "shiver", "there-there", "other"]
VOICES = ["cute_%02d" % i for i in range(1, 11)] + ["ooh", "breath", "nose", "snore", "cough_01", "cough_02", "cough_03",
          "spit_01", "spit_02", "burble_01", "misc_01", "misc_02", "misc_03", "misc_04", "misc_05", "misc_06",
          "misc_07", "misc_08", "misc_09", "weird_01", "weird_02", "weird_03", "weird_04", "weird_05", "grunt_02", "grunt_03"]
EXTRA_VOICES = [("huh (OGA)", "huh.*"), ("hm and sigh (Commons)", "Hm and sigh*"), ("three sighs (Commons)", "Three sighs*"),
                ("kazoo (Commons)", "NoiseCollector KazooA*"), ("rubber duck (Commons)", "Rubber Duck Squeaker*"),
                ("squeaky toy (Freesound)", "468443_*.mp3")]


def level(x, rms_db=-20.0):
    x = np.asarray(x, dtype=float)
    active = x[np.abs(x) > 0.02 * (np.max(np.abs(x)) + 1e-12)]
    x = x * (10 ** (rms_db / 20) / (np.sqrt(np.mean(active ** 2)) + 1e-12))
    peak = np.max(np.abs(x))
    return x * (0.89 / peak) if peak > 0.89 else x


def write(name, x):
    wav = OUT / f"{name}.wav"
    sf.write(wav, level(x).astype(np.float32), SR, subtype="PCM_16")
    ogg = wav.with_suffix(".ogg")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libvorbis", "-q:a", "5", str(ogg)], check=True)
    wav.unlink()
    return "data:audio/ogg;base64," + base64.b64encode(ogg.read_bytes()).decode(), len(x) / SR


def main():
    OUT.mkdir(exist_ok=True)
    sections, index = [], {}
    for slot, cands in build().items():
        key = slot.split(" ")[0]
        cards = []
        for i, (label, what, source, fn) in enumerate(cands):
            try:
                uri, secs = write(f"{key}-{chr(97 + i)}", fn())
            except Exception as exc:  # noqa: BLE001
                print("skip", slot, label, type(exc).__name__, exc)
                continue
            index[f"{key}-{chr(97 + i)}"] = {"slot": key, "label": label, "what": what, "source": source, "seconds": round(secs, 2)}
            cards.append(f'<label class="cand"><button class="play" data-src="{uri}">▶</button>'
                         f'<input type="radio" name="pick-{key}" value="{chr(97 + i)}"><b>{html.escape(label)}</b> '
                         f'<small>{secs:.1f}s · {html.escape(what)} · {html.escape(source)}</small></label>')
        cards.append(f'<label class="cand"><input type="radio" name="pick-{key}" value="none">none of these</label>'
                     f'<input type="text" data-note="{key}" placeholder="note">')
        sections.append(f"<section><h2>{html.escape(slot)}</h2>{''.join(cards)}</section>")

    options = "".join(f"<option>{s}</option>" for s in [""] + VOICE_SLOTS)
    voices = []
    for label, pattern in [(v, f"80-cc0-creature-sfx/**/{v}.*") for v in VOICES] + EXTRA_VOICES:
        try:
            uri, secs = write("voice-" + label.split(" ")[0], clip(pattern, 1.6, gap=0.5))
        except Exception as exc:  # noqa: BLE001
            print("skip voice", label, type(exc).__name__)
            continue
        voices.append(f'<span class="voice"><button class="play" data-src="{uri}">▶</button>{html.escape(label)} '
                      f'<select data-voice="{html.escape(label)}">{options}</select></span>')
    (OUT / "index.json").write_text(json.dumps(index, indent=1))

    page = f'''<!doctype html><meta charset="utf-8"><title>Loopy sound emoji: draft 2 candidates</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;margin:24px;background:#faf8f4;color:#222;max-width:1100px}}
h1{{font-size:20px;margin:0}} h2{{font-size:15px;margin:18px 0 4px;border-top:3px solid #e8843a;padding-top:6px}}
p{{color:#555;max-width:75ch}} small{{color:#777}} .cand{{display:flex;gap:8px;align-items:center;padding:3px 0}}
.play{{border:0;background:#2a6fb0;color:#fff;border-radius:50%;width:28px;height:28px;cursor:pointer}}
input[type=text]{{width:60%;border:1px solid #ddd;border-radius:4px;padding:3px 6px;margin:2px 0 0 36px}}
.voice{{display:inline-flex;gap:5px;align-items:center;margin:3px 10px 3px 0;padding:2px 6px;background:#fff;border:1px solid #e5e0d8;border-radius:14px}}
#bar{{position:sticky;top:0;background:#faf8f4;padding:8px 0}} textarea{{width:100%;height:120px;display:none}}</style>
<h1>Loopy sound emoji: draft 2 candidates (real recordings)</h1>
<p>For each sound you marked "tweak", pick the candidate you like best, or "none of these". Your ten keeps are untouched and the five drops are gone. Candidates are human-made recordings, either trimmed or replayed as notes on a sampled glockenspiel / kalimba. At the bottom are unsorted creature voices: tag any that would work for a voice-like slot.</p>
<div id="bar"><button id="copy">Copy picks</button> <span id="count"></span></div><textarea id="out" readonly></textarea>
{''.join(sections)}
<h2>Unsorted voices (tag the ones that fit a slot)</h2><div>{''.join(voices)}</div>
<script>
const audio = new Audio(), KEY = "loopy-sound-emoji-draft2";
const saved = JSON.parse(localStorage.getItem(KEY) || '{{"picks":{{}},"notes":{{}},"voices":{{}}}}');
document.querySelectorAll(".play").forEach(b => b.onclick = e => {{ e.preventDefault(); audio.src = b.dataset.src; audio.play(); }});
function collect() {{
  const out = {{picks: {{}}, notes: {{}}, voices: {{}}}};
  document.querySelectorAll("input[type=radio]:checked").forEach(r => out.picks[r.name.slice(5)] = r.value);
  document.querySelectorAll("input[data-note]").forEach(t => {{ if (t.value) out.notes[t.dataset.note] = t.value; }});
  document.querySelectorAll("select[data-voice]").forEach(s => {{ if (s.value) out.voices[s.dataset.voice] = s.value; }});
  localStorage.setItem(KEY, JSON.stringify(out));
  document.getElementById("count").textContent = Object.keys(out.picks).length + " slots picked, " + Object.keys(out.voices).length + " voices tagged";
  return out;
}}
for (const [k, v] of Object.entries(saved.picks)) {{ const r = document.querySelector(`input[name="pick-${{k}}"][value="${{v}}"]`); if (r) r.checked = true; }}
for (const [k, v] of Object.entries(saved.notes)) {{ const t = document.querySelector(`input[data-note="${{k}}"]`); if (t) t.value = v; }}
for (const [k, v] of Object.entries(saved.voices)) {{ const s = document.querySelector(`select[data-voice="${{k}}"]`); if (s) s.value = v; }}
document.addEventListener("input", collect); collect();
document.getElementById("copy").onclick = () => {{ const t = document.getElementById("out"); t.style.display = "block";
  t.value = JSON.stringify(collect(), null, 1); t.select(); navigator.clipboard?.writeText(t.value); }};
</script>'''
    (HERE / "audition2.html").write_text(page)
    print(len(index), "candidates,", len(voices), "voices →", HERE / "audition2.html")


if __name__ == "__main__":
    main()

"""Generate voice-like candidates with ElevenLabs Sound Effects v2 (through fal.ai), then build audition3.html.

  python eleven.py            # generates what is missing under eleven/, rebuilds the page

Cost is US$0.002 per generated second (fal.ai price on 2026-09-20); SPEND_CAP_S stops a run
at a fixed number of seconds. Raw generations are cached, so re-runs are free.
"""

import base64
import html
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).parent))
from draft2 import SR, first_gesture, load, write  # noqa: E402
import draft2  # noqa: E402

HERE = Path(__file__).parent
RAW = HERE / "eleven"
URL = "https://fal.run/fal-ai/elevenlabs/sound-effects/v2"
SPEND_CAP_S = 400  # 80 US cents
WHO = ("A tiny cute desk robot's voice: soft, small, high-pitched, gentle and a little dry, like a shy "
       "cartoon creature. Close and dry recording, no music, no reverb, no background. ")

# slot → [(prompt, seconds)]
PROMPTS = {
    "giggle": [("It gives one short quiet giggle, three or four bouncing syllables, amused not mocking.", 1.2),
               ("A brief soft chuckle from a small robot, 'heh-heh-heh', warm and understated.", 1.2)],
    "ooh": [("It says a single rising 'ooh?' of interest, curious and pleased, ending held and open.", 1.0),
            ("One short intrigued rising hum, 'oooh', as if shown something promising.", 1.0)],
    "bleh": [("It says one short 'bleh' of mild distaste, falling and flat, playful not rude.", 0.8),
             ("A small unimpressed 'ehh' sound, brief, falling pitch, dry.", 0.8)],
    "nuh-uh": [("It says a light two-note 'nuh-uh' meaning no, high then low, short and cheeky.", 0.8),
               ("Two quick staccato hums 'mm-mm' meaning no, gentle refusal.", 0.8)],
    "ahem": [("It clears its throat politely once, a tiny 'ahem', to ask for a turn to speak.", 0.8),
             ("A very small polite cough-like 'ahem' from a little robot.", 0.8)],
    "psst": [("It whispers one quick 'psst' to get attention, soft and breathy, just once.", 0.6),
             ("A quiet short 'pst!' whisper, secretive and friendly.", 0.6)],
    "there-there": [("It makes a soft sympathetic coo, two gentle level notes 'mm, mm', comforting and quiet.", 1.3),
                    ("A tender low 'aww' of sympathy, slow, soft, ending level, staying with someone sad.", 1.3)],
    "gulp": [("It makes one nervous cartoon 'gulp' swallow sound, small and quick.", 0.6),
             ("A tiny worried 'uh-oh' in two falling notes, quiet.", 0.8)],
    "shiver": [("It shivers with a quick quiet teeth-chattering 'brrr', slightly scared, short.", 1.0),
               ("A small trembling 'eee' whimper with a quiver, mock-scared, brief.", 1.0)],
    "sigh": [("It lets out one small wistful sigh, airy and falling, not dramatic.", 1.2)],
    "hmph": [("It says one short annoyed 'hmph', low and clipped, mildly put out, not angry.", 0.7)],
    "huh": [("It says one short puzzled 'huh?', rising, curious.", 0.6)],
    "yay": [("It says one small happy 'yay!' , bright and short, understated delight.", 0.8),
            ("A tiny pleased 'ta-da!' sung in two notes by a small robot voice.", 1.0)],
}
TAKES = 2


def generate(prompt, seconds, key):
    body = {"text": WHO + prompt, "duration_seconds": max(0.5, seconds), "prompt_influence": 0.45,
            "output_format": "mp3_44100_128"}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Key {key}", "content-type": "application/json"})
    res = json.load(urllib.request.urlopen(req, timeout=180))
    return urllib.request.urlopen(res["audio"]["url"], timeout=120).read()


def main(only):
    RAW.mkdir(exist_ok=True)
    draft2.OUT = RAW / "trimmed"
    draft2.OUT.mkdir(exist_ok=True)
    key = dotenv_values(HERE.parents[2] / ".env").get("FAL_API_KEY")
    ledger_path = RAW / "ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"seconds": 0.0, "items": {}}
    sections = []
    for slot, prompts in PROMPTS.items():
        if only and slot not in only:
            continue
        cards = []
        for pi, (prompt, seconds) in enumerate(prompts):
            for take in range(TAKES):
                name = f"{slot}-{pi + 1}{chr(97 + take)}"
                mp3 = RAW / f"{name}.mp3"
                if not mp3.exists():
                    if ledger["seconds"] + seconds > SPEND_CAP_S:
                        print("spend cap reached; skipping", name)
                        continue
                    mp3.write_bytes(generate(prompt, seconds, key))
                    ledger["seconds"] += max(0.5, seconds)
                    ledger["items"][name] = {"prompt": prompt, "seconds": seconds}
                    ledger_path.write_text(json.dumps(ledger, indent=1))
                    print("generated", name)
                uri, secs = write(name, first_gesture(load(mp3), 1.8, gap=0.45))
                cards.append(f'<label class="cand"><button class="play" data-src="{uri}">▶</button>'
                             f'<input type="checkbox" data-pick="{name}"><b>{name}</b> <small>{secs:.1f}s · {html.escape(prompt)}</small></label>')
        cards.append(f'<input type="text" data-note="{slot}" placeholder="note: what is wrong / what it should be more like">')
        sections.append(f"<section><h2>{slot}</h2>{''.join(cards)}</section>")
    page = f'''<!doctype html><meta charset="utf-8"><title>Loopy sound emoji: generated voices</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;margin:24px;background:#faf8f4;color:#222;max-width:1000px}}
h1{{font-size:20px;margin:0}} h2{{font-size:15px;margin:18px 0 4px;border-top:3px solid #8e5cc2;padding-top:6px}}
p{{color:#555;max-width:75ch}} small{{color:#777}} .cand{{display:flex;gap:8px;align-items:center;padding:3px 0}}
.play{{border:0;background:#8e5cc2;color:#fff;border-radius:50%;width:28px;height:28px;cursor:pointer;flex:none}}
input[type=text]{{width:70%;border:1px solid #ddd;border-radius:4px;padding:3px 6px;margin:2px 0 0 36px}}
#bar{{position:sticky;top:0;background:#faf8f4;padding:8px 0}} textarea{{width:100%;height:120px;display:none}}</style>
<h1>Loopy sound emoji: generated voice candidates (ElevenLabs)</h1>
<p>Tick every take you would be happy to hear from Loopy (more than one per slot is good: they become variations). Leave a note where none fit and I will re-prompt. Generated so far: {ledger["seconds"]:.0f} s of audio, about US${ledger["seconds"] * 0.002:.2f}.</p>
<div id="bar"><button id="copy">Copy picks</button> <span id="count"></span></div><textarea id="out" readonly></textarea>
{''.join(sections)}
<script>
const audio = new Audio(), KEY = "loopy-sound-emoji-eleven";
const saved = JSON.parse(localStorage.getItem(KEY) || '{{"picks":[],"notes":{{}}}}');
document.querySelectorAll(".play").forEach(b => b.onclick = e => {{ e.preventDefault(); audio.src = b.dataset.src; audio.play(); }});
function collect() {{
  const out = {{picks: [], notes: {{}}}};
  document.querySelectorAll("input[data-pick]:checked").forEach(c => out.picks.push(c.dataset.pick));
  document.querySelectorAll("input[data-note]").forEach(t => {{ if (t.value) out.notes[t.dataset.note] = t.value; }});
  localStorage.setItem(KEY, JSON.stringify(out));
  document.getElementById("count").textContent = out.picks.length + " takes ticked";
  return out;
}}
saved.picks.forEach(p => {{ const c = document.querySelector(`input[data-pick="${{p}}"]`); if (c) c.checked = true; }});
for (const [k, v] of Object.entries(saved.notes)) {{ const t = document.querySelector(`input[data-note="${{k}}"]`); if (t) t.value = v; }}
document.addEventListener("input", collect); collect();
document.getElementById("copy").onclick = () => {{ const t = document.getElementById("out"); t.style.display = "block";
  t.value = JSON.stringify(collect(), null, 1); t.select(); navigator.clipboard?.writeText(t.value); }};
</script>'''
    (HERE / "audition3.html").write_text(page)
    print(f"total generated: {ledger['seconds']:.1f} s ≈ ${ledger['seconds'] * 0.002:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])

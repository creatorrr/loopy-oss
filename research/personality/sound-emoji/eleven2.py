"""Round 2 of generated voices: less shrill. Builds audition4.html.

Round 1 was "too shrill" (checks/picks-draft3.json); the shared voice description said
"high-pitched", which is the likely cause. ElevenLabs Sound Effects takes text only, so
there is no way to hand it a reference sample. Two remedies are offered side by side:

  soft-*   the eleven takes Diwank picked, lowered 2 or 4 semitones (tempo kept) and with
           the top end rolled off
  m-*      new generations from a mellow voice description, three takes per slot
"""

import html
import json
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).parent))
import draft2  # noqa: E402
from draft2 import first_gesture, load, write  # noqa: E402
from eleven import RAW, SPEND_CAP_S, generate  # noqa: E402
import eleven  # noqa: E402

HERE = Path(__file__).parent
PICKS = json.loads((HERE / "checks" / "picks-draft3.json").read_text())["picks"]
eleven.WHO = ("The voice of a small, gentle desk robot: warm, soft, mellow and rounded, in a comfortable "
              "mid register like a quiet hum or a muted wooden flute. Never squeaky, shrill, piercing or "
              "chipmunk-like. Understated and a little dry. Close, quiet, dry recording; no music, no "
              "reverb, no background. ")
PROMPTS = {
    "giggle": "One short quiet chuckle, three soft bouncing syllables, amused, low-key.",
    "ooh": "One short intrigued rising hum, 'oooh', as if shown something promising; ends held and open.",
    "bleh": "One short 'bleh' of mild distaste, falling and flat, playful not rude.",
    "nuh-uh": "Two quick staccato hums, 'mm-mm', meaning no; a gentle refusal.",
    "ahem": "One tiny polite throat-clear, 'ahem', soft and breathy, asking for a turn.",
    "psst": "One quick whispered 'psst', soft air only, friendly and secretive.",
    "there-there": "A tender low 'aww' of sympathy, slow and soft, ending level.",
    "gulp": "One small nervous cartoon gulp, a quick swallow sound, quiet.",
    "shiver": "A quick quiet shivering 'brrr', soft teeth-chatter, mock-scared, brief.",
    "sigh": "One small wistful sigh, airy and falling, not dramatic.",
    "hmph": "One short 'hmph' through the nose, low and clipped, mildly put out, not angry.",
    "huh": "One short puzzled 'huh?', rising gently, curious.",
    "yay": "One small pleased 'yay', soft and short, understated delight.",
    "mm-hm": "A soft two-note affirmative hum, 'mm-hm', low then slightly higher, settled and agreeing.",
    "aww": "A soft fond 'aww', rising then settling, touched by something kind.",
    "eep": "One tiny startled 'eep', very short, soft rather than sharp.",
    "grumble": "A brief low muttering grumble under the breath, four or five mumbled syllables, no words.",
    "purr": "A short contented low purring hum, steady and cosy.",
}
SECONDS = {"psst": 0.6, "eep": 0.5, "huh": 0.6, "hmph": 0.7, "ahem": 0.8, "gulp": 0.6, "bleh": 0.8, "nuh-uh": 0.8}
TAKES = 3


def soften(src, dst, semitones):
    ratio = 2 ** (semitones / 12)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af",
                    f"rubberband=pitch={ratio:.5f},lowpass=f=5200,highshelf=f=3000:g=-5", str(dst)], check=True)


def card(name, uri, secs, what):
    return (f'<label class="cand"><button class="play" data-src="{uri}">▶</button>'
            f'<input type="checkbox" data-pick="{name}"><b>{name}</b> <small>{secs:.1f}s · {html.escape(what)}</small></label>')


def main():
    draft2.OUT = RAW / "trimmed"
    draft2.OUT.mkdir(parents=True, exist_ok=True)
    key = dotenv_values(HERE.parents[2] / ".env").get("FAL_API_KEY")
    ledger_path = RAW / "ledger.json"
    ledger = json.loads(ledger_path.read_text())
    slots = {}
    for pick in PICKS:
        slot = pick.rsplit("-", 1)[0]
        uri, secs = write("orig-" + pick, first_gesture(load(RAW / f"{pick}.mp3"), 1.8, gap=0.45))
        slots.setdefault(slot, []).append(card(pick, uri, secs, "your pick, unchanged"))
        for st in (-2, -4):
            tmp = RAW / f"soft{abs(st)}-{pick}.wav"
            soften(RAW / f"{pick}.mp3", tmp, st)
            uri, secs = write(f"soft{abs(st)}-{pick}", first_gesture(load(tmp), 1.8, gap=0.45))
            slots[slot].append(card(f"soft{abs(st)}-{pick}", uri, secs, f"your pick, {abs(st)} semitones lower, top rolled off"))
            tmp.unlink()
    for slot, prompt in PROMPTS.items():
        secs_req = SECONDS.get(slot, 1.1)
        for take in range(TAKES):
            name = f"m-{slot}-{chr(97 + take)}"
            mp3 = RAW / f"{name}.mp3"
            if not mp3.exists():
                if ledger["seconds"] + secs_req > SPEND_CAP_S:
                    print("spend cap reached; skipping", name)
                    continue
                mp3.write_bytes(generate(prompt, secs_req, key))
                ledger["seconds"] += max(0.5, secs_req)
                ledger["items"][name] = {"prompt": prompt, "seconds": secs_req, "round": 2}
                ledger_path.write_text(json.dumps(ledger, indent=1))
                print("generated", name)
            uri, secs = write(name, first_gesture(load(mp3), 1.8, gap=0.45))
            slots.setdefault(slot, []).append(card(name, uri, secs, "new, mellow voice: " + prompt))
    sections = "".join(f'<section><h2>{s}</h2>{"".join(c)}<input type="text" data-note="{s}" placeholder="note"></section>'
                       for s, c in slots.items())
    page = (HERE / "audition3.html").read_text()
    head, rest = page.split("<h1>", 1)
    script = "<script>" + rest.split("<script>", 1)[1]
    script = script.replace("loopy-sound-emoji-eleven", "loopy-sound-emoji-eleven2")
    body = f'''<h1>Loopy sound emoji: round 2 voices (less shrill)</h1>
<p>For each slot: your round-1 pick as it was, the same take lowered by 2 and by 4 semitones with the top end softened, and three new takes generated from a warmer, mid-register voice description. The last five slots (mm-hm, aww, eep, grumble, purr) are generated alternatives to synth sounds you kept, in case one voice for everything is nicer. Tick everything you would accept. Generated so far: {ledger["seconds"]:.0f} s, about US${ledger["seconds"] * 0.002:.2f}.</p>
<div id="bar"><button id="copy">Copy picks</button> <span id="count"></span></div><textarea id="out" readonly></textarea>
{sections}
'''
    (HERE / "audition4.html").write_text(head + body + script)
    print(f"total generated: {ledger['seconds']:.1f} s ≈ ${ledger['seconds'] * 0.002:.3f}")


if __name__ == "__main__":
    main()

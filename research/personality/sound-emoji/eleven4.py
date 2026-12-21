"""Round 4, the last for nuh-uh and snore: if nothing here works the slots are dropped. Builds audition6.html.

Direction from Diwank: nuh-uh "sassy, like a woman saying 'don't you dare' with a smirk"; snore "milder".
"""

import json
import sys
from pathlib import Path

from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).parent))
import draft2  # noqa: E402
import eleven  # noqa: E402
from draft2 import first_gesture, load, write  # noqa: E402
from eleven import RAW, SPEND_CAP_S  # noqa: E402
from eleven2 import card  # noqa: E402  (sets the mellow eleven.WHO)

HERE = Path(__file__).parent
MELLOW = eleven.WHO
DRY = " Close, dry, quiet recording; no music, no reverb, no background."
PROMPTS = {
    "nuh-uh": [
        ("sassy", False, "A woman's playful, sassy 'nuh-uh' said with a smirk, sing-song, as if warning 'don't you dare': two syllables, the second lower and drawn out." + DRY, 1.0),
        ("singsong", False, "A teasing three-note sing-song 'ah-ah-ahh' finger-wagging warning from a smirking woman, no real words, amused and confident." + DRY, 1.2),
        ("mmhm", False, "A woman's closed-mouth sassy 'mm-mm' meaning 'no you don't', falling pitch, raised-eyebrow attitude, warm low voice." + DRY, 1.0),
        ("robot", True, "A sassy sing-song 'nuh-uh' with a smirk, like 'don't you dare': two syllables, second lower and drawn out, playful attitude.", 1.0),
    ],
    "snore": [
        ("breath", False, "Very soft sleeping breath of a small creature with the faintest hint of a snore: slow quiet inhale, tiny sigh out. Barely audible, cosy." + DRY, 2.2),
        ("kitten", False, "A tiny kitten-like sleepy purring snore, one gentle cycle, extremely mild and soft, no honk, no rumble." + DRY, 2.2),
        ("robot", True, "One very mild sleepy snore: a soft airy inhale and a faint little whistle on the way out. Gentle, quiet, peaceful, not comic.", 2.2),
    ],
}
TAKES = 2


def main():
    draft2.OUT = RAW / "trimmed"
    key = dotenv_values(HERE.parents[2] / ".env").get("FAL_API_KEY")
    ledger_path = RAW / "ledger.json"
    ledger = json.loads(ledger_path.read_text())
    slots = {}
    for slot, variants in PROMPTS.items():
        for tag, shared, prompt, seconds in variants:
            eleven.WHO = MELLOW if shared else ""
            for take in range(TAKES):
                name = f"r4-{slot}-{tag}-{chr(97 + take)}"
                mp3 = RAW / f"{name}.mp3"
                if not mp3.exists():
                    if ledger["seconds"] + seconds > SPEND_CAP_S:
                        print("spend cap reached; skipping", name)
                        continue
                    mp3.write_bytes(eleven.generate(prompt, seconds, key))
                    ledger["seconds"] += seconds
                    ledger["items"][name] = {"prompt": prompt, "seconds": seconds, "round": 4, "shared_voice": shared}
                    ledger_path.write_text(json.dumps(ledger, indent=1))
                    print("generated", name)
                uri, secs = write(name, first_gesture(load(mp3), 2.6 if slot == "snore" else 1.8, gap=0.7, floor_db=-50))
                slots.setdefault(slot, []).append(card(name, uri, secs, prompt))
    sections = "".join(f'<section><h2>{s}</h2>{"".join(c)}<input type="text" data-note="{s}" placeholder="note"></section>'
                       for s, c in slots.items())
    page = (HERE / "audition3.html").read_text()
    head, rest = page.split("<h1>", 1)
    script = ("<script>" + rest.split("<script>", 1)[1]).replace("loopy-sound-emoji-eleven", "loopy-sound-emoji-round4")
    body = f'''<h1>Loopy sound emoji: last round for nuh-uh and snore</h1>
<p>nuh-uh: sassy, "don't you dare" with a smirk (three human takes on it and one in Loopy's voice). snore: milder. Tick anything acceptable; whatever gets no tick is dropped from the library. Generated so far in total: {ledger["seconds"]:.0f} s, about US${ledger["seconds"] * 0.002:.2f}.</p>
<div id="bar"><button id="copy">Copy picks</button> <span id="count"></span></div><textarea id="out" readonly></textarea>
{sections}
'''
    (HERE / "audition6.html").write_text(head + body + script)
    print(f"total generated: {ledger['seconds']:.1f} s ≈ ${ledger['seconds'] * 0.002:.3f}")


if __name__ == "__main__":
    main()

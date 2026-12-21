"""Round 3: the three slots still missing a good sound (ahem, nuh-uh, snore). Builds audition5.html.

Every generated ahem and nuh-uh so far was bad, and so were the CC0 creature stand-ins, so this
round varies the approach rather than the wording: with and without the shared robot-voice
description, as a human sound, and as a non-vocal stand-in. Also asks two small questions:
which raspberry (the kept synth `pbbt` or the creature clip Diwank heard as a raspberry), and
whether the rubber duck should join as `squeak`.
"""

import json
import sys
from pathlib import Path

from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).parent))
import draft2  # noqa: E402
import eleven  # noqa: E402
from draft2 import clip, first_gesture, kalimba, load, seq, write  # noqa: E402
from eleven import RAW, SPEND_CAP_S  # noqa: E402
from eleven2 import card  # noqa: E402  (also sets the mellow eleven.WHO)

HERE = Path(__file__).parent
MELLOW = eleven.WHO
# slot → [(tag, use shared voice description?, prompt, seconds)]
PROMPTS = {
    "ahem": [
        ("voice", True, "A single soft 'ahem': a small polite throat-clear, two short breathy syllables 'uh-hm', quiet.", 0.8),
        ("human", False, "A person politely clearing their throat once, softly, 'ahem'. Close, dry, quiet, no background.", 0.9),
        ("hum", True, "A short closed-mouth 'hm-hm' with a slight rise, a gentle verbal nudge for attention. No cough.", 0.8),
    ],
    "nuh-uh": [
        ("voice", True, "Says 'uh-uh' meaning no: two short level notes with a tiny stop between them, second note lower. Calm, a bit cheeky.", 0.8),
        ("human", False, "A person saying 'nuh-uh' (meaning no) softly and playfully, two syllables, second lower. Close, dry, no background.", 0.9),
        ("hum", True, "Two closed-mouth hums 'mm-mm' in a falling pattern that clearly means 'no', unhurried, soft.", 0.9),
    ],
    "snore": [
        ("voice", True, "One slow cute snore: a soft rumbly inhale, then a little whistling exhale. Sleepy and peaceful, quiet.", 2.2),
        ("cartoon", False, "One gentle cartoon snore cycle, soft 'honk' in, airy 'shoo' out, small creature asleep. Quiet, dry, no music.", 2.2),
    ],
}
TAKES = 2
LIMIT = {"snore": 2.6}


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
                name = f"r3-{slot}-{tag}-{chr(97 + take)}"
                mp3 = RAW / f"{name}.mp3"
                if not mp3.exists():
                    if ledger["seconds"] + seconds > SPEND_CAP_S:
                        print("spend cap reached; skipping", name)
                        continue
                    mp3.write_bytes(eleven.generate(prompt, seconds, key))
                    ledger["seconds"] += seconds
                    ledger["items"][name] = {"prompt": prompt, "seconds": seconds, "round": 3, "shared_voice": shared}
                    ledger_path.write_text(json.dumps(ledger, indent=1))
                    print("generated", name)
                uri, secs = write(name, first_gesture(load(mp3), LIMIT.get(slot, 1.8), gap=0.6))
                slots.setdefault(slot, []).append(card(name, uri, secs, prompt))
    # non-vocal stand-ins, in case a voice never works for these two
    uri, secs = write("r3-nuh-uh-kalimba", seq([(0, kalimba("F#4", .18, .9)), (.2, kalimba("D#4", .5))]))
    slots["nuh-uh"].append(card("r3-nuh-uh-kalimba", uri, secs, "not a voice: two kalimba notes, high then low"))
    uri, secs = write("r3-ahem-woodblock", seq([(0, clip("wood_click_pp_rr1.wav", .2) * .8), (.16, clip("wood_click_mp.wav", .3))]))
    slots["ahem"].append(card("r3-ahem-woodblock", uri, secs, "not a voice: two light knocks on wood, 'tap-tap, excuse me'"))
    # the two small questions
    uri, secs = write("r3-pbbt-synth", load(HERE / "library" / "pbbt-1.wav"))
    slots["pbbt (which raspberry?)"] = [card("r3-pbbt-synth", uri, secs, "the synth raspberry you kept in draft 1")]
    uri, secs = write("r3-pbbt-nose", clip("80-cc0-creature-sfx/**/nose.*", 1.2))
    slots["pbbt (which raspberry?)"].append(card("r3-pbbt-nose", uri, secs, "the creature clip 'nose', which you heard as a raspberry"))
    uri, secs = write("r3-squeak-duck", clip("Rubber Duck Squeaker*", 1.2, gap=0.4))
    slots["squeak (new: rubber duck)"] = [card("r3-squeak-duck", uri, secs, "Commons 'Rubber Duck Squeaker', first squeak; tick to add it as a playful `squeak`")]

    sections = "".join(f'<section><h2>{s}</h2>{"".join(c)}<input type="text" data-note="{s.split(" ")[0]}" placeholder="note"></section>'
                       for s, c in slots.items())
    page = (HERE / "audition3.html").read_text()
    head, rest = page.split("<h1>", 1)
    script = ("<script>" + rest.split("<script>", 1)[1]).replace("loopy-sound-emoji-eleven", "loopy-sound-emoji-round3")
    body = f'''<h1>Loopy sound emoji: round 3 (ahem, nuh-uh, snore, and two small questions)</h1>
<p>Only the open items. Tick anything acceptable; if nothing in a slot works, say in the note what a good one sounds like to you (or that the slot should go). Generated so far in total: {ledger["seconds"]:.0f} s, about US${ledger["seconds"] * 0.002:.2f}.</p>
<div id="bar"><button id="copy">Copy picks</button> <span id="count"></span></div><textarea id="out" readonly></textarea>
{sections}
'''
    (HERE / "audition5.html").write_text(head + body + script)
    print(f"total generated: {ledger['seconds']:.1f} s ≈ ${ledger['seconds'] * 0.002:.3f}")


if __name__ == "__main__":
    main()

"""Assemble library2/ from what Diwank chose by ear across the four audition rounds.

  python assemble.py     # writes library2/*.ogg, manifest.json, ATTRIBUTION.md

Sources per slot are recorded in CHOICES below; the verdict files are in checks/.
Every sound gets three takes: as chosen, and two with ±0.4 semitone and ∓4% pace, so
the identical waveform is rare. All takes are levelled to the same loudness. No other
processing: the small-speaker treatment of draft 1 is gone, since real recordings and
the generated voice were preferred as they are.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from draft2 import SR, clip, first_gesture, level, load  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "library2"
JITTER = ((0.0, 1.0), (0.4, 1.04), (-0.4, 0.96))  # (semitones, tempo)

VOICE = ("ElevenLabs Sound Effects v2 via fal.ai, generated 2026-09-20 from a text prompt (eleven/ledger.json)",
         "generated (the fal.ai listing marks the model for commercial use)", None)
SYNTH = ("synthesised in synth.py / library.py (draft 1, kept)", "original", None)
CC0_CREATURE = ("'80 CC0 creature SFX' by Chasersgaming, https://opengameart.org/content/80-cc0-creature-sfx", "CC0", None)
VCSL = ("Versilian Community Sample Library, https://github.com/sgossner/VCSL, sequenced/replayed in draft2.py", "CC0", None)

# name → (how to get the audio, (source, licence, required attribution or None))
CHOICES = {
    "tada": ("draft2:tada-c", ("Material Design sound resources by Google, 'hero_simple-celebration-01', trimmed", "CC BY 4.0",
                               "Material Design sound resources by Google, CC BY 4.0 (trimmed and levelled)")),
    "clap": ("draft2:clap-a", VCSL),
    "giggle": ("eleven:m-giggle-b", VOICE),
    "rimshot": ("draft2:rimshot-e", VCSL),
    "yay": ("eleven:m-yay-b", VOICE),
    "squeak": ("clip:Rubber Duck Squeaker*", ("'Rubber Duck Squeaker.ogg' by Dragonhawk12, https://commons.wikimedia.org/wiki/File:Rubber_Duck_Squeaker.ogg, first squeak", "CC BY-SA 4.0",
                                             "\"Rubber Duck Squeaker.ogg\" by Dragonhawk12, CC BY-SA 4.0, via Wikimedia Commons (trimmed and levelled; this derivative is also CC BY-SA 4.0)")),
    "snore": ("eleven:r4-snore-kitten-a|r4-snore-kitten-b|r4-snore-robot-a", VOICE),  # three different snores, used as the takes
    "mm-hm": ("eleven:m-mm-hm-a", VOICE),
    "got-it": ("draft2:got-it-d", ("Kenney Interface Sounds 'confirmation_004', https://kenney.nl/assets/interface-sounds", "CC0", None)),
    "purr": ("synth:purr", SYNTH),
    "aww": ("eleven:m-aww-b", VOICE),
    "eep": ("eleven:m-eep-c", VOICE),
    "shiver": ("eleven:m-shiver-b", VOICE),
    "gulp": ("eleven:m-gulp-c", VOICE),
    "boing": ("draft2:boing-b", ("'Jaw Harp' by James.Keeble, https://freesound.org/s/431985/ (preview mp3, first gesture)", "CC0", None)),
    "huh": ("eleven:m-huh-b", VOICE),
    "sparkle": ("draft2:sparkle-c", VCSL),
    "sigh": ("eleven:m-sigh-b", VOICE),
    "womp-womp": ("draft2:womp-womp-a", ("'Sad Trombone.wav' by Sad Tromboner, https://commons.wikimedia.org/wiki/File:Sad_Trombone.wav, trimmed", "CC BY 4.0",
                                         "\"Sad Trombone.wav\" by Sad Tromboner, CC BY 4.0, via Wikimedia Commons (trimmed and levelled)")),
    "there-there": ("eleven:m-there-there-b", VOICE),
    "bleh": ("eleven:m-bleh-c", VOICE),
    "pbbt": ("creature:nose", CC0_CREATURE),  # Diwank heard this clip as a raspberry and preferred it to the synth one
    "hmph": ("eleven:m-hmph-c", VOICE),
    "grumble": ("eleven:m-grumble-a", VOICE),
    "steam": ("draft2:steam-d", ("'Slide Whistle up 01.wav' by FreqMan, https://freesound.org/s/88428/ (preview mp3)", "CC BY 4.0",
                                 "\"Slide Whistle up 01.wav\" by FreqMan (https://freesound.org/s/88428/), CC BY 4.0 (trimmed and levelled)")),
    "ahem": ("eleven:r3-ahem-hum-b", VOICE),
    "ooh": ("eleven:m-ooh-b", VOICE),
    "drumroll": ("draft2:drumroll-a", ("'Drum Roll Intro' by Iwan Sounds and DIY, https://commons.wikimedia.org/wiki/File:Drum_Roll_Intro.ogg, first 1.5 s", "CC0", None)),
    "psst": ("eleven:m-psst-a", VOICE),
}
NEW = {"snore": {"name": "snore", "primary": "joy", "shade": "serenity, asleep", "kind": "own", "ironic": False,
                 "use": "Goodnight, or pretending to have nodded off during something dull. One soft snore; it runs two seconds, so it is a rare one.",
                 "never": "While the person is telling you something that matters to them.", "body": "slow sink into the sleep tuck, antennas down"},
       "squeak": {"name": "squeak", "primary": "surprise", "shade": "silliness (rubber duck)", "kind": "quoted", "ironic": False,
                  "use": "Pure play: a silly moment, a daft idea you like, punctuation for nonsense.",
                  "never": "When the person is serious, busy or low.", "body": "quick head bob"},
       "yay": {"name": "yay", "primary": "joy", "shade": "small delight", "kind": "own", "ironic": False,
               "use": "Something went well and you are plainly pleased. Small and soft.",
               "never": "About something the person is unhappy about.", "body": "quick antenna lift, tiny bounce"}}
REWORD = {  # where the chosen sound changed what the entry is
    "womp-womp": {"shade": "flop (the real sad trombone)", "use": "Your own plan, joke or guess fell flat; the printer jammed; the weather. It is the full three-second trombone, so it is a hero sound: rare."},
    "steam": {"shade": "exasperation (rising slide whistle)"},
    "rimshot": {"shade": "own joke (two wood taps and a ting)"},
    "boing": {"shade": "double-take (jaw harp)"},
}
ORDER = ["joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation"]


def audio(spec, limit=1.8):
    kind, ref = spec.split(":", 1)
    if kind == "draft2":
        return load(HERE / "draft2" / f"{ref}.ogg")
    if kind == "eleven":
        return first_gesture(load(HERE / "eleven" / f"{ref}.mp3"), limit, gap=0.7 if limit > 2 else 0.45, floor_db=-50 if limit > 2 else -42)
    if kind == "clip":
        return clip(ref, 1.2, gap=0.4)
    if kind == "creature":
        return clip(f"80-cc0-creature-sfx/**/{ref}.*", 1.6, gap=0.5)
    raise ValueError(spec)


def jitter(wav, out, semitones, tempo):
    af = f"rubberband=pitch={2 ** (semitones / 12):.5f}:tempo={tempo}" if semitones or tempo != 1 else "anull"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af", af, "-c:a", "libvorbis", "-q:a", "6", str(out)], check=True)


def main():
    OUT.mkdir(exist_ok=True)
    old = {e["name"]: e for e in json.loads((HERE / "library" / "manifest.json").read_text())} | NEW
    manifest, credits = [], []
    for name, (spec, (source, licence, attribution)) in CHOICES.items():
        entry = dict(old[name]) | REWORD.get(name, {})
        takes = []
        if "|" in spec:  # several different recordings chosen for one slot: each is a take, unjittered
            kind, refs = spec.split(":", 1)
            for i, ref in enumerate(refs.split("|"), 1):
                x = level(audio(f"{kind}:{ref}", limit=2.6))
                tmp = OUT / f"_{name}.wav"
                sf.write(tmp, x.astype(np.float32), SR, subtype="PCM_16")
                jitter(tmp, OUT / f"{name}-{i}.ogg", 0.0, 1.0)
                tmp.unlink()
                takes.append({"ogg": f"{name}-{i}.ogg", "seconds": round(len(x) / SR, 2)})
        elif spec.startswith("synth:"):
            for i in (1, 2, 3):
                src = HERE / "library" / f"{name}-{i}.ogg"
                (OUT / src.name).write_bytes(src.read_bytes())
                takes.append({"ogg": src.name, "seconds": old[name]["takes"][i - 1]["seconds"]})
        else:
            base = OUT / f"_{name}.wav"
            x = level(audio(spec))
            sf.write(base, x.astype(np.float32), SR, subtype="PCM_16")
            for i, (st, tempo) in enumerate(JITTER, 1):
                jitter(base, OUT / f"{name}-{i}.ogg", st, tempo)
                takes.append({"ogg": f"{name}-{i}.ogg", "seconds": round(len(x) / SR / tempo, 2)})
            base.unlink()
        entry.update(takes=takes, source=source, licence=licence)
        manifest.append(entry)
        if attribution:
            credits.append(f"- `{name}`: {attribution}")
        print(f"{entry['primary']:13}{name:12}{takes[0]['seconds']:5.2f}s  {licence}")
    manifest.sort(key=lambda e: ORDER.index(e["primary"]))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    (OUT / "ATTRIBUTION.md").write_text(
        "# Credits for Loopy's sound emoji\n\nRequired by licence (keep this file with the sounds):\n\n" + "\n".join(credits)
        + "\n\nNot required, with thanks: Kenney (kenney.nl), the Versilian Community Sample Library, Chasersgaming, "
          "James.Keeble and Iwan Sounds and DIY, all CC0.\n\nTwo files (`boing`, `steam`) were made from Freesound's lossy "
          "preview mp3s; fetch the originals while logged in if quality matters.\n\nFull per-sound sources are in `manifest.json`.\n")


if __name__ == "__main__":
    main()

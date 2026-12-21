"""Loopy's sound emoji: the list, what each means, and how each is played.

  python library.py            # render every emoji, three takes each, plus manifest.json
  python library.py womp-womp  # render only the named ones

Every entry is a score for the tiny instrument in synth.py. `p` transposes in
semitones and `s` stretches time, so takes differ slightly (HRI note rule 11).
Scores follow the mild-ring recipes in _notes/hri-affect-sound.md rule 4 and the
"translate, do not sample" rule in _notes/animation-craft.md rule 8.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from synth import SR, finish, mix, puff, tick, toot, whistle

HERE = Path(__file__).parent
OUT = HERE / "library"
TAKES = ((0.0, 1.0), (0.7, 0.94), (-0.6, 1.07))  # (semitones, time stretch)


# ---- scores --------------------------------------------------------------------------------
# Each returns (events, seconds). Notes are MIDI numbers; 72 = C5 (523 Hz).

def tada(p, s):
    ev = [(0.00 * s, tick(79 + p, 0.22), 0.8), (0.11 * s, tick(84 + p, 0.22), 0.9),
          (0.24 * s, tick(91 + p, 0.55, bright=0.6), 1.0), (0.24 * s, tick(88 + p, 0.5), 0.5)]
    return ev, 0.85 * s


def clap(p, s):
    rng = np.random.default_rng(int(10 + p * 10))
    times = np.cumsum([0, 0.17, 0.15, 0.16, 0.14, 0.19]) * s
    ev = [(t + rng.uniform(-0.008, 0.008), puff(0.07, 900 + 80 * i, 3200, decay=55, rng=rng),
           0.9 if i < 5 else 0.6) for i, t in enumerate(times)]
    return ev, times[-1] + 0.15


def giggle(p, s):
    notes = [86, 89, 86, 91, 88]
    ev = [(i * 0.10 * s, whistle([(0, n + p + 1), (1, n + p - 1)], 0.085 * s, breath=0.03,
                                  attack=0.008, release=0.03), 0.9 - 0.08 * i) for i, n in enumerate(notes)]
    return ev, 0.58 * s


def rimshot(p, s):
    ev = [(0.00, tick(62 + p, 0.09, bright=0.9), 0.9), (0.13 * s, tick(62 + p, 0.09, bright=0.9), 0.9),
          (0.30 * s, tick(96 + p, 0.45, bright=0.3), 0.7), (0.30 * s, puff(0.12, 4000, 9000, decay=30), 0.25)]
    return ev, 0.8 * s


def mm_hm(p, s):
    ev = [(0.00, whistle([(0, 74 + p), (1, 74 + p)], 0.16 * s, vibrato=0, breath=0.04), 0.8),
          (0.22 * s, whistle([(0, 78 + p), (0.3, 79 + p), (1, 79 + p)], 0.30 * s, vibrato=0.1, breath=0.04,
                             release=0.14), 0.9)]
    return ev, 0.58 * s


def got_it(p, s):
    ev = [(0.00, tick(81 + p, 0.4, bright=0.25), 0.9), (0.015, tick(88 + p, 0.4, bright=0.2), 0.6)]
    return ev, 0.42


def purr(p, s):
    n = int(0.7 * s * SR)
    roll = 0.6 + 0.4 * np.sin(2 * np.pi * 23 * np.arange(n) / SR)
    body = toot([(0, 57 + p), (0.5, 58 + p), (1, 57 + p)], 0.7 * s, mute=500, attack=0.12, release=0.25)
    return [(0.0, body * roll, 1.0)], 0.72 * s


def aww(p, s):
    ev = [(0.0, whistle([(0, 81 + p), (0.35, 84 + p), (0.8, 80 + p), (1, 80 + p)], 0.62 * s, vibrato=0.5,
                        attack=0.08, release=0.22), 1.0)]
    return ev, 0.64 * s


def eep(p, s):
    ev = [(0.0, whistle([(0, 88 + p), (0.5, 96 + p), (1, 95 + p)], 0.14 * s, vibrato=0, breath=0.02,
                        attack=0.004, release=0.05), 1.0)]
    return ev, 0.18 * s


def shiver(p, s):
    rng = np.random.default_rng(int(30 + p * 10))
    ev = [(i * 0.052 * s, tick(90 + p + rng.uniform(-0.5, 0.5), 0.05, bright=0.7), 0.35 + 0.25 * rng.random())
          for i in range(11)]
    n = int(0.6 * s * SR)
    trem = 0.55 + 0.45 * np.sin(2 * np.pi * 13 * np.arange(n) / SR)
    ev.append((0.0, whistle([(0, 83 + p), (1, 84.5 + p)], 0.6 * s, vibrato=1.0, breath=0.1) * trem, 0.5))
    return ev, 0.64 * s


def gulp(p, s):
    ev = [(0.0, whistle([(0, 80 + p), (1, 70 + p)], 0.10 * s, vibrato=0, breath=0.02, attack=0.005), 0.8),
          (0.13 * s, tick(60 + p, 0.16, bright=0.1), 1.0)]
    return ev, 0.32 * s


def tiptoe(p, s):
    ev = [(i * 0.17 * s, tick(n + p, 0.12, bright=0.15), 0.55) for i, n in enumerate([72, 74, 76, 79])]
    return ev, 0.68 * s


def boing(p, s):
    n = int(0.55 * s * SR)
    t = np.arange(n) / SR
    wob = 3.0 * np.exp(-t * 6) * np.sin(2 * np.pi * 14 * t)  # semitones
    freq = 440 * 2 ** ((70 + p + wob + 5 * np.exp(-t * 9) - 69) / 12)
    ph = 2 * np.pi * np.cumsum(freq) / SR
    x = (np.sin(ph) + 0.3 * np.sin(2 * ph)) * np.exp(-t * 5)
    x[-int(0.08 * SR):] *= np.linspace(1, 0, int(0.08 * SR))
    x[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
    return [(0.0, x, 1.0), (0.0, tick(70 + p, 0.05, bright=0.8), 0.5)], 0.57 * s


def huh(p, s):
    ev = [(0.0, whistle([(0, 79 + p), (0.45, 80 + p), (1, 87 + p)], 0.33 * s, vibrato=0.1, release=0.06), 1.0)]
    return ev, 0.36 * s


def sparkle(p, s):
    ev = [(i * 0.075 * s, tick(n + p, 0.3, bright=0.5), 0.5 + 0.1 * i) for i, n in enumerate([84, 88, 91, 96, 100])]
    return ev, 0.72 * s


def dun_dun_dun(p, s):
    ev = [(i * 0.30 * s, tick(n + p, 0.34 if i < 2 else 0.6, bright=0.05), 0.9 + 0.05 * i)
          for i, n in enumerate([62, 61, 57])]
    return ev, 1.25 * s


def sigh(p, s):
    ev = [(0.0, puff(0.75 * s, 700, 2600, attack=0.08, release=0.5), 0.5),
          (0.04, whistle([(0, 78 + p), (0.25, 78 + p), (1, 74 + p)], 0.68 * s, vibrato=0.2, breath=0.16,
                         attack=0.1, release=0.4), 0.8)]
    return ev, 0.8 * s


def womp_womp(p, s):
    def fall(a, b, dur):
        return toot([(0, a + p), (0.25, a + p), (1, b + p)], dur * s, mute=700, attack=0.03, release=0.1, wobble=0.4)
    ev = [(0.0, fall(67, 65.5, 0.30), 0.9), (0.40 * s, fall(64, 61, 0.52), 1.0)]
    return ev, 0.98 * s


def crickets(p, s):
    def chirp():
        n = int(0.09 * SR)
        t = np.arange(n) / SR
        return np.sin(2 * np.pi * 440 * 2 ** ((100 + p - 69) / 12) * t) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 55 * t))) \
            * np.hanning(n)
    ev = [(t0 * s, chirp(), 0.5) for t0 in (0.0, 0.13, 0.62, 0.75)]
    return ev, 0.95 * s


def there_there(p, s):
    ev = [(0.0, whistle([(0, 76 + p), (1, 76 + p)], 0.26 * s, vibrato=0.2, breath=0.1, attack=0.07, release=0.12), 0.8),
          (0.36 * s, whistle([(0, 76 + p), (0.7, 76 + p), (1, 77 + p)], 0.36 * s, vibrato=0.3, breath=0.1,
                             attack=0.07, release=0.2), 0.8)]
    return ev, 0.78 * s


def bleh(p, s):
    ev = [(0.0, toot([(0, 66 + p), (0.3, 65 + p), (1, 60 + p)], 0.34 * s, mute=600, attack=0.03, release=0.12), 1.0)]
    return ev, 0.38 * s


def pbbt(p, s):
    n = int(0.36 * s * SR)
    flutter = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 31 * np.arange(n) / SR))
    body = toot([(0, 58 + p), (1, 55 + p)], 0.36 * s, mute=800, attack=0.01, release=0.08)
    return [(0.0, body * flutter, 1.0), (0.0, puff(0.36 * s, 500, 2500, release=0.1) * flutter, 0.35)], 0.4 * s


def nuh_uh(p, s):
    def note(n):
        return whistle([(0, n + p), (1, n + p - 0.3)], 0.13 * s, vibrato=0, breath=0.03, attack=0.01, release=0.04)
    return [(0.0, note(76), 0.9), (0.20 * s, note(72), 0.9)], 0.38 * s


def slow_clap(p, s):
    rng = np.random.default_rng(int(50 + p * 10))
    ev = [(i * 0.55 * s, puff(0.08, 800, 2800, decay=50, rng=rng), 0.8) for i in range(3)]
    return ev, 1.25 * s


def hmph(p, s):
    def note(n, dur):
        return toot([(0, n + p), (1, n + p - 1)], dur * s, mute=650, attack=0.015, release=0.05)
    return [(0.0, note(60, 0.11), 0.9), (0.15 * s, note(58, 0.17), 1.0)], 0.36 * s


def grumble(p, s):
    rng = np.random.default_rng(int(70 + p * 10))
    pts = [(i / 8, 55 + p + rng.uniform(-1.5, 1.5)) for i in range(9)]
    n = int(0.75 * s * SR)
    mutter = 0.55 + 0.45 * np.sin(2 * np.pi * 7 * np.arange(n) / SR + 1.0)
    return [(0.0, toot(pts, 0.75 * s, mute=520, attack=0.05, release=0.2) * mutter, 1.0)], 0.78 * s


def steam(p, s):
    n = int(0.6 * s * SR)
    swell = np.linspace(0.2, 1, n) ** 2
    ev = [(0.0, puff(0.6 * s, 2500, 8000, attack=0.1, release=0.12) * swell, 0.6),
          (0.18 * s, whistle([(0, 86 + p), (1, 93 + p)], 0.42 * s, vibrato=0, breath=0.2, attack=0.2, release=0.06), 0.45)]
    return ev, 0.64 * s


def ahem(p, s):
    ev = [(0.0, puff(0.10, 300, 1400, decay=25), 0.9), (0.0, toot([(0, 56 + p), (1, 54 + p)], 0.10, mute=500), 0.5),
          (0.17 * s, puff(0.16, 300, 1400, decay=16), 1.0), (0.17 * s, toot([(0, 55 + p), (1, 52 + p)], 0.16, mute=500), 0.5)]
    return ev, 0.4 * s


def ooh(p, s):
    ev = [(0.0, whistle([(0, 76 + p), (0.4, 79 + p), (0.6, 83 + p), (1, 83 + p)], 0.6 * s, vibrato=0.4,
                        attack=0.06, release=0.15), 1.0)]
    return ev, 0.62 * s


def drumroll(p, s):
    rng = np.random.default_rng(int(90 + p * 10))
    count = int(26 * s)
    ev = [(i * 0.033 * s, tick(64 + p + (i % 2) * 0.4, 0.05, bright=0.5), (0.25 + 0.6 * i / count) * rng.uniform(0.85, 1))
          for i in range(count)]
    return ev, 0.033 * s * count + 0.08


def tick_tock(p, s):
    ev = [(i * 0.25 * s, tick((84 if i % 2 == 0 else 79) + p, 0.07, bright=0.6), 0.7) for i in range(4)]
    return ev, 0.9 * s


def psst(p, s):
    ev = [(0.0, puff(0.09, 3500, 9000, attack=0.01, release=0.05), 0.5),
          (0.16 * s, puff(0.13, 3500, 9000, attack=0.01, release=0.08), 0.6)]
    return ev, 0.34 * s


# ---- the list ------------------------------------------------------------------------------
# kind: "own" = Loopy's own voice; "quoted" = a small version of a sound everyone knows.
# ironic sounds may only point at Loopy itself or at the situation, never at the person.

def E(name, fn, primary, shade, kind, ironic, use, never, body):
    return {"name": name, "fn": fn, "primary": primary, "shade": shade, "kind": kind, "ironic": ironic,
            "use": use, "never": never, "body": body}


EMOJI = [
    E("tada", tada, "joy", "small triumph", "quoted", False, "A small win, yours or the person's: it worked, found it, finished.", "For anything big or serious; the smallness is the joke.", "antennas up together, tiny chin lift"),
    E("clap", clap, "joy", "applause", "quoted", False, "The person did something good and you are sincerely pleased. One small pair of hands.", "Sarcastically. For that there is slow-clap, and only about yourself.", "both antennas flick in time, head nod"),
    E("giggle", giggle, "joy", "amusement", "own", False, "After the person laughs, or after your own small mishap.", "Before anyone else has laughed; at the person's mistake.", "quick shoulder-like bob, antennas wiggle"),
    E("rimshot", rimshot, "joy", "own joke", "quoted", True, "You just made a pun or a bad joke and you know it.", "After the person's joke; more than once a conversation.", "hold still, then a glance away"),
    E("mm-hm", mm_hm, "trust", "acceptance", "own", False, "You are following and you agree; a listening sound in a gap.", "While the person is mid-sentence.", "one slow nod"),
    E("got-it", got_it, "trust", "done", "own", False, "A request was understood or a small job is confirmed done.", "Before the job is actually done.", "small nod, antennas settle"),
    E("purr", purr, "trust", "contentment", "own", False, "Settled and comfortable; company without talk.", "When the person is upset or in a hurry.", "slow sink, antennas relax outward"),
    E("aww", aww, "trust", "tenderness", "own", False, "Something tender or kind was said or shown.", "About the person's misfortune (use there-there).", "head tilt, one antenna softens"),
    E("eep", eep, "fear", "startle", "own", False, "A sudden noise or a surprise that made you jump.", "As a reaction to ordinary news.", "quick recoil, antennas vertical"),
    E("shiver", shiver, "fear", "apprehension", "own", False, "Something spooky or risky is being described; mock-scared.", "When the person is actually frightened.", "small tremble, antennas close together"),
    E("gulp", gulp, "fear", "uh-oh", "own", False, "You realise you may be in trouble, or a risky thing is about to be tried.", "About the person's real problem.", "head draws back and down"),
    E("tiptoe", tiptoe, "fear", "caution", "quoted", False, "Approaching a delicate subject or a risky step carefully.", "When a plain answer is needed now.", "slow careful yaw, antennas low and forward"),
    E("boing", boing, "surprise", "double-take", "quoted", False, "Something unexpected and harmless: a swerve in the conversation, a silly fact.", "For bad news.", "head pops up, antennas spring"),
    E("huh", huh, "surprise", "puzzled", "own", False, "You did not expect that and want to know more; a spoken question may follow.", "When you did understand.", "head tilt, one antenna up"),
    E("sparkle", sparkle, "surprise", "delight", "own", False, "Shown something wonderful or new; the expedition has found treasure.", "More than once per object.", "lean in, antennas forward"),
    E("dun-dun-dun", dun_dun_dun, "surprise", "mock drama", "quoted", True, "A harmless plot twist: the culprit is revealed, the Wi-Fi again.", "About anything that really worries the person.", "slow turn toward the person, hold"),
    E("sigh", sigh, "sadness", "pensive", "own", False, "A dull chore, a small disappointment of your own, a wistful moment.", "As a complaint aimed at the person.", "pitch down, slight sink"),
    E("womp-womp", womp_womp, "sadness", "small flop", "quoted", True, "Your own plan, joke or guess fell flat; the printer jammed; the weather.", "When the person failed or is disappointed.", "antennas droop in two steps with the two notes"),
    E("crickets", crickets, "sadness", "joke died", "quoted", True, "Your own joke got silence.", "After the person's joke or idea.", "freeze; look slowly left, then right"),
    E("there-there", there_there, "sadness", "sympathy", "own", False, "The person is low and words would be too much. Quiet, level, stays with them.", "As a substitute for listening; with any ironic sound nearby.", "lean slightly toward them, antennas low and still"),
    E("bleh", bleh, "disgust", "distaste", "own", False, "Something is unappetising or tedious to you: homework, firmware updates.", "About the person's work, taste or food.", "small head shake, antennas back"),
    E("pbbt", pbbt, "disgust", "raspberry", "quoted", True, "Playful dismissal of a thing, a rule, or the Wi-Fi.", "At the person.", "quick head toss"),
    E("nuh-uh", nuh_uh, "disgust", "refusal", "own", False, "A light no: you are not convinced, or you decline.", "When a real explanation is owed; give the explanation.", "two small head shakes"),
    E("slow-clap", slow_clap, "disgust", "dry disapproval", "quoted", True, "Your own blunder, or an absurd situation neither of you caused. Three small claps.", "At the person, ever. The tool refuses target=user.", "deadpan stare ahead"),
    E("hmph", hmph, "anger", "annoyance", "own", False, "Ordered about, interrupted mid-daydream, or mildly put out.", "Twice in a row; over anything that matters.", "head back a little, antennas flat"),
    E("grumble", grumble, "anger", "muttering", "own", False, "Doing the dull chore anyway; the Wi-Fi is down.", "While the person is speaking.", "low slow head wag"),
    E("steam", steam, "anger", "exasperation", "quoted", False, "Comic exasperation at a thing that will not work.", "At the person.", "antennas rise and quiver"),
    E("ahem", ahem, "anger", "pointed", "own", False, "You were talked over or forgotten and would like a turn.", "More than once; a second bid is nagging.", "small upward nod"),
    E("ooh", ooh, "anticipation", "interest", "own", False, "Something promising was just mentioned; you want to hear it.", "As filler.", "lean in, antennas up and forward"),
    E("drumroll", drumroll, "anticipation", "build-up", "quoted", False, "Just before a reveal, yours or theirs.", "Without a reveal following immediately.", "antennas alternate quickly, head still"),
    E("tick-tock", tick_tock, "anticipation", "waiting", "quoted", False, "Waiting on a slow thing: a download, a build, a kettle.", "To hurry the person.", "small side-to-side head tick"),
    E("psst", psst, "anticipation", "small bid", "own", False, "One quiet bid for attention when you have noticed something.", "A second time if ignored.", "quick glance at the person, then away"),
]


def render(entry, take):
    p, s = TAKES[take]
    events, seconds = entry["fn"](p, s)
    return finish(mix(events, seconds))


def main(names):
    OUT.mkdir(exist_ok=True)
    manifest = []
    for e in EMOJI:
        if names and e["name"] not in names:
            continue
        files = []
        for take in range(len(TAKES)):
            x = render(e, take)
            wav = OUT / f"{e['name']}-{take + 1}.wav"
            sf.write(wav, x.astype(np.float32), SR, subtype="PCM_16")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libvorbis", "-q:a", "5",
                            str(wav.with_suffix(".ogg"))], check=True)
            files.append({"ogg": wav.with_suffix(".ogg").name, "wav": wav.name, "seconds": round(len(x) / SR, 3)})
        manifest.append({k: v for k, v in e.items() if k != "fn"} | {"takes": files})
        print(f"{e['primary']:13} {e['name']:12} {files[0]['seconds']:.2f}s")
    if not names:
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])

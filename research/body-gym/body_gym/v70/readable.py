"""Does each gesture read? Somebody who sees only the robot, without sound, scene or label, says what it feels.

A machine can tell two movements apart that mean nothing to a person, so this is the test that counts for the bank.

    python -m body_gym.v70.readable films OUT [--takes 2] [--only droop,bow] [--bank B]     # OUT/films/NN.mp4 and brief.txt, and beside them OUT/key.json
    python -m body_gym.v70.readable tally OUT/key.json ANSWERS.json ...           # one file from each viewer
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .contract import HZ, Reaction, Situation

# What a viewer may say. The first word is the name of the answer.
ANSWERS = dict(
    happy="delighted, excited", laughing="amused, giggling", sad="sinking, disappointed", tender="gentle, comforting, close", startled="frightened, shocked",
    sulky="offended, grumpy, hurt", shy="bashful, hiding", suspicious="sceptical, not convinced", curious="interested, looking into something", proud="showing off, pleased with itself",
    sleepy="drowsy, yawning", yes="agreeing, nodding", no="disagreeing, shaking its head", dreamy="far away, lost in thought", listening="attentive, waiting for somebody", greeting="saying hello or goodbye",
    dancing="moving to music", sneezing="a sneeze or a hiccup", nothing="nothing in particular")
# (skill, mood): what it is for, best first. Any of them is right.
MEANT = {
    ("bounce", "delighted"): "happy dancing", ("wiggle", "delighted"): "happy laughing dancing", ("perk_up", "delighted"): "happy curious greeting", ("awe", "delighted"): "happy curious startled",
    ("laugh", "delighted"): "laughing happy", ("giggle", "delighted"): "laughing happy", ("giggle", "playful"): "laughing happy", ("droop", "sad"): "sad", ("bow", "sad"): "sad tender",
    ("lean_in", "tender"): "tender listening curious", ("listen", "tender"): "tender listening sad", ("listen", "curious"): "listening curious", ("startle", "startled"): "startled",
    ("flinch", "startled"): "startled shy", ("lean_back", "shy"): "shy startled suspicious", ("grumble", "sulky"): "sulky no", ("sulk", "sulky"): "sulky sad", ("shy", "shy"): "shy", ("peek", "shy"): "shy curious",
    ("side_eye", "suspicious"): "suspicious", ("inspect", "suspicious"): "suspicious curious", ("inspect", "curious"): "curious suspicious", ("tilt", "curious"): "curious listening", ("double_take", "curious"): "curious startled",
    ("ear_perk", "curious"): "curious listening startled", ("proud", "proud"): "proud happy", ("take_bow", "proud"): "proud greeting", ("doze", "sleepy"): "sleepy", ("yawn", "sleepy"): "sleepy",
    ("nod", "calm"): "yes", ("nod", "delighted"): "yes happy", ("agree_big", "delighted"): "yes happy", ("shake", "calm"): "no", ("doubt", "suspicious"): "suspicious no", ("daydream", "calm"): "dreamy sleepy",
    ("think", "curious"): "dreamy curious", ("relief", "calm"): "happy tender sleepy", ("forgive", "tender"): "tender shy happy", ("greet", "delighted"): "greeting happy", ("farewell", "tender"): "greeting tender sad",
    ("sneeze", "calm"): "sneezing startled", ("shiver", "startled"): "startled shy", ("shiver", "suspicious"): "suspicious startled", ("still", "calm"): "nothing listening"}
# These are done to somebody, who sits where the viewer does. Everything else is done to the room. Whoever is worth a second
# look has not been looked at before. The others have. What turns away needs somebody to turn away from.
AIMED, VIEWER = frozenset({"greet", "side_eye", "double_take", "forgive", "shy", "lean_back", "grumble"}), -26.0
# On the robot a sudden sound makes it jump by reflex, so these never come alone.
JOLTED = frozenset({"startle", "flinch"})
LEVEL = -9.0  # degrees: where it looks, a little up. People are taller, so 12 up is worth a look as well
BEFORE_S, AFTER_S, LEAD_S = 2.2, 5.0, 0.6  # the film begins this long before the gesture, when the body has come to rest
BRIEF = """You see short silent films of a small desk robot. Its two antennas are its ears and its head can turn, tilt, nod, rise and sink. There is no sound, and nothing tells you what happened around it.

For every film, watch it at normal speed as often as you like, and say what the robot seems to feel or do, as a person who happens to look at it would. Judge each film by itself. The same answer may come many times, and some answers may never come.

Answers to choose from:
{answers}

Write answers.json in this folder: a JSON list with one object for each film,
{{"film": "07", "first": "sad", "second": "tender", "sure": 0.7, "strength": 0.5, "words": "in your own words, at most 15"}}
first and second are your best and second best answer from the list, sure is the chance that the first is right, strength from 0 (hardly visible) to 1 (unmistakably big)."""


def show(job, bank=None, gaze=LEVEL):
    """Poses of the body, as measured, while it does one thing in an empty room."""
    from loopy.motion.motion_stream import MotionStream
    from loopy.motion.reach import use_model

    from .arena import Episode, Performer
    from .bank import STARTER, Bank
    from .plant import Plant

    use_model("refined")
    (skill, mood), seed = job
    who, bearing = ("viewer", VIEWER) if skill in AIMED else ("", 0.0)
    before = (who, bearing) if who and skill != "double_take" else ("room", 0.0)

    class Once:
        tracks, cues = {}, ()

        def reset(self, situation):
            self.left = [(0.1, Reaction("start", "look", *before)), (BEFORE_S, Reaction("start", skill, who, bearing, mood, 0.65, 0.5, 1.0))]

        def decide(self, obs):
            self.tracks = {"viewer": (obs.now, VIEWER, gaze), "room": (obs.now, 0.0, gaze)}
            out = [r for t, r in self.left if t <= obs.now]
            self.left = [x for x in self.left if x[0] > obs.now]
            if any(r.skill in JOLTED for r in out):
                performer.stream.reflex(obs.now, "start")
            return [(obs.now, r) for r in out]

    empty = Situation(id=f"show-{seed}", split="dev", family="show", seconds=BEFORE_S + AFTER_S, room="", perch="", persona="at_home", seed=seed)
    episode = Episode(empty, plant=Plant(seed), lanes={})  # without a lane there is nothing to perceive
    performer = Performer(Once(), engine=lambda seed, check: MotionStream(bank if isinstance(bank, Bank) else Bank(bank or STARTER), check, seed=seed, clock=lambda: 0.0))
    performer.reset(empty)
    while not episode.done:
        seen = episode.observe()
        episode.apply(performer.step(seen.tick, seen))
    return episode.trace().poses


def draw(job, out, bank=None, gaze=LEVEL):
    from . import demo

    number, item = job
    poses, (wide, tall) = show(item, bank, gaze), demo.SIDE
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{wide}x{tall}", "-r", str(demo.FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "18", "-pix_fmt", "yuv420p", "-map_metadata", "-1", "-fflags", "+bitexact", str(out / f"{number:02d}.mp4")], stdin=subprocess.PIPE)
    for t in np.arange(BEFORE_S - LEAD_S, BEFORE_S + AFTER_S - 0.05, 1 / demo.FPS):
        pipe.stdin.write(demo._body(poses[round(t * HZ)]).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg could not write the film")
    np.save(out.parent / f"{number:02d}.npy", poses)


def films(out, takes, only, workers, bank=None, first=0, gaze=LEVEL):
    items = [(k, seed) for k in MEANT if not only or k[0] in only for seed in range(first, first + takes)]
    order = np.random.default_rng(len(items)).permutation(len(items))
    (out / "films").mkdir(parents=True, exist_ok=True)
    jobs = [(n + 1, items[i]) for n, i in enumerate(order)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(partial(draw, out=out / "films", bank=bank, gaze=gaze), jobs))
    # A viewer gets the films of one ``seed``, every second take of each gesture.
    (out / "key.json").write_text(json.dumps({f"{n:02d}": dict(skill=k[0], mood=k[1], seed=seed % 2, take=seed) for n, (k, seed) in jobs}, indent=1))
    (out / "films" / "brief.txt").write_text(BRIEF.format(answers="\n".join(f"  {k}: {v}" for k, v in ANSWERS.items())))
    print(len(jobs), "films")


def tally(key, answers):
    """Share read as meant, for the first answer and for either of the two, and what each gesture is taken for."""
    key, seen = json.loads(key.read_text()), defaultdict(list)
    for path in answers:
        for a in json.loads(path.read_text()):
            k = key[a["film"]]
            seen[k["skill"], k["mood"]].append(a)
    rows = {}
    for k, given in seen.items():
        right = MEANT[k].split()
        rows[k] = dict(first=np.mean([a["first"] in right for a in given]), best=np.mean([a["first"] == right[0] for a in given]), either=np.mean([a["first"] in right or a["second"] in right for a in given]),
                       strength=np.mean([a["strength"] for a in given]), taken=Counter(a["first"] for a in given).most_common(3), n=len(given), words=[a["words"] for a in given][:2])
    # A viewer who always gave the commonest answers, or answered at random with the same habits, would score this.
    habits = Counter(a["first"] for given in seen.values() for a in given)
    total = sum(habits.values())
    chance = np.mean([sum(habits[w] for w in MEANT[k].split()) / total for k in rows])
    print(f"read as meant {np.mean([r['first'] for r in rows.values()]):.2f} (by chance {chance:.2f}), or as second answer {np.mean([r['either'] for r in rows.values()]):.2f}, "
          f"strength {np.mean([r['strength'] for r in rows.values()]):.2f}, {len(rows)} gestures, {total} answers")
    for (skill, mood), r in sorted(rows.items(), key=lambda x: (x[1]["first"], x[1]["either"])):
        print(f"{skill:12}{mood:11} {r['first']:.2f} {r['either']:.2f} strength {r['strength']:.2f}  meant {MEANT[skill, mood].split()[0]:11} taken for {', '.join(f'{w} {n}' for w, n in r['taken']):34} {r['words'][0]}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    does = p.add_subparsers(dest="do", required=True)
    f = does.add_parser("films")
    f.add_argument("out", type=Path)
    f.add_argument("--takes", type=int, default=2)
    f.add_argument("--first", type=int, default=0, help="the first take, for films nobody has seen yet")
    f.add_argument("--bank", type=Path, help="another bank than the starter bank")
    f.add_argument("--gaze", type=float, default=LEVEL, help="degrees, negative is up")
    f.add_argument("--only", type=lambda s: s.split(","), default=())
    f.add_argument("--workers", type=int, default=3)
    t = does.add_parser("tally")
    t.add_argument("key", type=Path)
    t.add_argument("answers", type=Path, nargs="+")
    a = p.parse_args()
    if a.do == "films":
        films(a.out, a.takes, a.only, a.workers, a.bank, a.first, a.gaze)
    else:
        tally(a.key, a.answers)


if __name__ == "__main__":
    main()

"""A fair blind comparison of two versions of Loopy's behaviour, for a viewer who sees only the films.

Each version plays the same frozen scenes in its own process. The films are then drawn here from the
measured poses, so that nothing but the movement differs, and Loopy's own label is left out. Pairs go
into one folder as A and B in random order. The key stays outside it. One pair in six shows the same film
twice, and one in six pits the rules against a controller that moves at the right moment with a blindly
chosen gesture. A viewer that cannot tell those is not evidence.

    python -m body_gym.v70.jury draw EXAM --first 8000 --count 36               # scenes nobody has tuned on; pass it on as --exam
    python -m body_gym.v70.jury draw EXAM --first 40000 --count 51 --clear      # only things with one plain meaning, in short films
    python -m body_gym.v70.jury films CHECKOUT OUT [--controller body_gym.v70.compare:shuffled]
    python -m body_gym.v70.jury pairs AFTER BEFORE SHUFFLED FOLDER KEY.json    # the first three from ``films``
    python -m body_gym.v70.jury tally KEY.json ANSWERS.json
    python -m body_gym.v70.jury choices CHECKOUT WORK FOLDER KEY.json          # for the rules marked unsure
    python -m body_gym.v70.jury picks KEY.json ANSWERS.json PICKS.json         # read by rules.load_picks
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from itertools import count, islice
from pathlib import Path
from string import ascii_uppercase
from types import SimpleNamespace

import numpy as np

# Absolute, because ``films`` also runs this file as a script on another checkout's modules.
from body_gym.v70 import people, soundscape, stage
from body_gym.v70.contract import Directive, Situation, situation
from body_gym.v70.episodes import assets, named, play
from body_gym.v70.persona import BRIEF
from body_gym.v70.situation import HOME, generate, steps_of
from loopy.perception import loopy_model

try:
    from loopy.judgment.rules import RULES, SAID, Context, Cue, react
except ImportError:  # a checkout from before 25 December
    from body_gym.v70.rules import RULES, SAID, Context, Cue, react

FROZEN = HOME / "taste/jury/scenes"
RULEBOOK, SHUFFLED = "body_gym.v70.watch:RulesController", "body_gym.v70.compare:shuffled"
SAME_DEG = 1.0  # poses closer than this all the way through are the same film
STAMP = 1_700_000_000  # one modification time for everything the viewer gets
FAINT_ODDS = 1e-3  # an answer that is not wanted keeps this weight, because a rule may drop the wanted one

FEELINGS = dict(
    startled="a fright or a jolt", curious="wants to know more, goes to look", listening="attentive, waits for someone or something",
    tender="sad or gentle with someone", amused="finds it funny", delighted="happy, excited or welcoming", musical="caught up in the music or rhythm",
    suspicious="doubtful, not taken in", hurt="wounded or sulking", shy="bashful", proud="pleased with itself", dreamy="calm, in its own thoughts",
    blank="no feeling to be seen")


@dataclass(frozen=True)
class Moment:
    """A dev scene and the instant in it that matters. ``feels`` fits the profile, or is empty where any feeling will do."""

    seed: int
    branch: int
    kind: str
    at: float
    feels: str = ""
    span: tuple = ()  # the seconds that are filmed, or all of them


SCENES = dict(
    # The eight films of the integration report.
    bangs=Moment(101, 0, "surprise", 4.4, "startled"),
    two_people_one_waving=Moment(279, 1, "wave", 3.2, "delighted"),
    sad_news=Moment(177, 2, "sad news", 8.0, "tender"),
    joke=Moment(189, 0, "joke", 12.2, "amused"),
    dance_then_silence=Moment(984, 2, "music cut", 6.7, "startled curious listening"),
    object_disappears=Moment(133, 4, "object gone", 7.4, "curious suspicious"),
    direction_with_word_cue=Moment(209, 0, "directed", 4.7),
    quiet=Moment(289, 2, "quiet", 7.0, "dreamy"),
    # New ones, that nobody has tuned on.
    shout_good_company=Moment(1665, 0, "surprise", 5.4, "startled"),
    shout_smarting=Moment(1713, 0, "surprise", 3.8, "startled"),
    three_shouts=Moment(2306, 2, "repeated surprise", 9.2, "curious suspicious"),
    burglary=Moment(1187, 0, "sad news", 9.0, "tender"),
    failed_exam=Moment(1144, 1, "sad news", 11.9, "tender"),
    ran_five_km=Moment(1911, 1, "good news", 10.0, "delighted"),
    dance_praised=Moment(1270, 0, "praise", 10.2, "suspicious shy proud"),
    mummy_joke=Moment(3033, 1, "joke", 10.6, "amused"),
    dinner_talk=Moment(2294, 1, "others talk", 9.2, "listening curious"),
    wave_behind=Moment(1509, 1, "wave", 5.9, "delighted"),
    music_drop=Moment(1531, 2, "music drop", 7.2, "musical delighted"),
    funk_cut=Moment(3144, 2, "music cut", 10.3, "startled curious listening"),
    tapping=Moment(1836, 0, "tapping", 6.0, "musical listening amused"),
    car_taken=Moment(3281, 2, "object gone", 3.9, "curious suspicious"),
    shake_sigh_away=Moment(1201, 1, "directed", 5.3),
    empty_afternoon=Moment(1708, 4, "quiet", 8.0, "dreamy"),
)


# What the profile would feel at the twist of a drawn scene. The others may be answered with any feeling.
FITS = dict(bang="startled", alarm="startled", waves="delighted", wave="delighted", bad_news="tender", good_news="delighted", joke="amused",
            praise="proud shy delighted", laughs="amused delighted", odd="curious suspicious", cut="startled curious listening") | {"someone dances": "musical delighted"}


def draw(folder, first, wanted) -> dict[str, Moment]:
    """A fresh exam: one branch from each of the next dev openings, so that every kind of scene and twist gets its turn."""
    folder, used, moments = Path(folder), Counter(), {}
    folder.mkdir(parents=True)  # an exam is drawn once
    for seed in count(first):
        siblings = generate("dev", seed, assets()[0])
        home = siblings[0].family.split("/")[0]
        if used[home] > min((used[h] for h in used if "/" not in h), default=0):
            continue
        s = min(siblings, key=lambda s: used[s.family])
        if s.diverge > s.seconds - 3:  # too late to see how Loopy answers
            continue
        used.update((home, s.family))
        twist = s.family.split("/")[1]
        name = f"{home}-{twist.replace(' ', '_')}-{seed}"
        moments[name] = Moment(seed, siblings.index(s), twist, round(max(s.diverge, 1.0), 1), FITS.get(twist, ""))
        (folder / f"{name}.json").write_text(json.dumps(s.json()))
        if len(moments) == wanted:
            (folder / "moments.json").write_text(json.dumps({k: asdict(m) for k, m in moments.items()}, indent=1))
            return moments


# One thing that has a clear meaning, by kind and by what it says. These are the words of ``FEELINGS`` that fit it.
CLEAR = dict(bang="startled", alarm="startled", wave="delighted", laugh="amused delighted", punchline="amused", dance="musical delighted", odd_sound="curious suspicious",
             drop_object="curious startled", take_object="curious suspicious hurt", show_object="curious delighted", pet="tender delighted shy", tap_rhythm="musical curious amused",
             bad_news="tender", good_news="delighted", praise="proud shy delighted", scold="hurt shy", cut="startled curious listening")
IDLE = ("nothing", "silence", "directive")  # nothing to answer, or a request that is over by then
ALONE_S, SHOWN = (3.0, 4.0), (-3.5, 6.0)  # nothing else happens from this long before to this long after, and what the viewer sees


def clear_moment(s: Situation):
    """The first event of ``s`` with nothing else near it to answer, as (kind, event). Its film leaves no doubt what Loopy answers."""
    said = [(e, e.text if e.text in CLEAR else e.kind) for e in s.events]
    for e, kind in said:
        at = e.t if e.evident is None else e.evident
        near = (e.t - ALONE_S[0], at + ALONE_S[1])
        others = [o for o, _ in said if o is not e and o.kind not in IDLE and o.t < near[1] and max(o.t, o.end or 0) > near[0] and o.kind not in ("music_start", "dance", "music_stop")]
        asked = [d for d in s.directives if near[0] - 5 < d.t < near[1]]
        talk = [x for x in s.speech if near[0] < x.t < near[1] and not e.t - 6 < x.t <= at]  # a line that begins after it, or somebody else's
        if kind in CLEAR and not others and not asked and not talk and near[0] > 1 and at + SHOWN[1] < s.seconds:
            return kind, e, at
    return None


def draw_clear(folder, first, wanted) -> dict[str, Moment]:
    """An exam of single things with one plain meaning, each kind as often as the others. A viewer can judge sense only in these."""
    folder, used, moments = Path(folder), Counter(), {}
    folder.mkdir(parents=True)
    for seed in islice(count(first), 40 * wanted):
        found = [(s, i, m) for i, s in enumerate(generate("dev", seed, assets()[0])) if (m := clear_moment(s))]
        if not found:
            continue
        s, branch, (kind, event, at) = min(found, key=lambda x: used[x[2][0]])
        if used[kind] > wanted // len(CLEAR):
            continue
        used[kind] += 1
        name = f"{kind}-{seed}"
        moments[name] = Moment(seed, branch, kind.replace("_", " "), round(at, 1), CLEAR[kind], (round(max(0.0, min(at + SHOWN[0], event.t - 1)), 1), round(at + SHOWN[1], 1)))
        (folder / f"{name}.json").write_text(json.dumps(s.json()))
        if len(moments) == wanted:
            break
    (folder / "moments.json").write_text(json.dumps({k: asdict(m) for k, m in moments.items()}, indent=1))
    return moments


def moments_of(folder) -> dict[str, Moment]:
    return {k: Moment(**{**m, "span": tuple(m.get("span", ()))}) for k, m in json.loads((Path(folder) / "moments.json").read_text()).items()}


def scene(name, folder=FROZEN) -> Situation:
    """The scene as it was when first used, so that work on the generator cannot change the exam."""
    path = folder / f"{name}.json"
    if not path.exists():
        m = SCENES[name]
        s = generate("dev", m.seed, assets()[0])[m.branch]
        if name == "direction_with_word_cue":  # no dev template waits for a word
            s.directives.append(Directive(1.6, "Look left. When you say 'character', nod twice, then tilt right and hold it.",
                                          steps_of("look >left | nod x2 when=word word=character | tilt >right hold=1.5")))
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(s.json()))
    return situation(json.loads(path.read_text()))


# Films --------------------------------------------------------------------------------------------


def version(root) -> dict:
    """An environment in which ``body_gym`` and ``loopy`` come from the checkout at ``root``."""
    here, root = Path(__file__).resolve().parents[4], Path(root).resolve()
    others = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and not Path(p).resolve().is_relative_to(here)]
    return {**os.environ, "PYTHONPATH": os.pathsep.join([*map(str, (root, root / "src", root / "research/body-gym")), *others])}


def perform(root, scenes, out, *, controller=RULEBOOK, picks=None, workers=3):
    """Let the code at ``root`` play ``scenes`` {name: Situation}. Writes the poses and what was decided, name by name."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = [dict(name=k, scene=s.json(), picks=(picks or {}).get(k), controller=controller, out=str(out)) for k, s in scenes.items()]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "jobs.json"
        path.write_text(json.dumps(dict(root=str(Path(root).resolve()), workers=workers, jobs=jobs)))
        subprocess.run([sys.executable, "-P", __file__, "play", str(path)], env=version(root), check=True)


def _play_all(path):
    """The other end of ``perform``, in the version's own process."""
    order = json.loads(Path(path).read_text())
    for module in (stage, loopy_model):
        if not Path(module.__file__).resolve().is_relative_to(order["root"]):
            raise RuntimeError(f"{module.__file__} is not the code of {order['root']}")
    with ProcessPoolExecutor(order["workers"]) as pool:
        list(pool.map(_play, order["jobs"]))


def _play(job):
    controller = named(job["controller"])(*([job["picks"]] if job["picks"] else []))
    chosen = _overhear(controller.judge)
    trace = play(situation(job["scene"]), controller)[2]
    np.savez_compressed(Path(job["out"]) / f"{job['name']}.npz", poses=trace.poses, chosen=json.dumps(chosen))


def _overhear(judge):
    """Every choice the judge makes from here on, with the rule it came from and what it chose among."""
    heard, choose = [], judge._choose

    def chosen(answer):
        taken = choose(answer)
        heard.append(dict(t=judge.read.watcher.t, key=answer.key, unsure=answer.unsure, skill=taken.skill,
                          options=[r.skill if r.phase in ("start", "wait") else r.phase for r in answer.reactions]))
        return taken
    judge._choose = chosen
    return heard


def films(root, scenes, out, *, workers=3, spans=None, **options) -> dict[str, Path]:
    """Silent films of ``scenes`` as the code at ``root`` plays them. One that would come out the same is kept."""
    perform(root, scenes, out, workers=workers, **options)
    return _shoot(scenes, out, workers, spans)


def _shoot(scenes, out, workers, spans=None):
    with ProcessPoolExecutor(workers) as pool:
        return dict(zip(scenes, pool.map(partial(_draw, out), scenes, scenes.values(), [(spans or {}).get(n) or None for n in scenes]), strict=True))


def _draw(out, name, s, span=None):
    from body_gym.v70 import demo

    poses, path, stamp, audio = _poses(out, name), out / f"{name}.mp4", out / f"{name}.sum", soundscape.render(s, assets()[1])
    code = [Path(m.__file__).read_bytes() for m in (demo, stage, people, soundscape, loopy_model)]
    shared = _sum(*code, json.dumps(s.json()).encode(), audio.room.tobytes(), audio.own.tobytes(), json.dumps(span).encode())
    if not (path.exists() and stamp.exists() and stamp.read_text().split() == [shared, _sum(poses.tobytes())]):
        demo.film(s, SimpleNamespace(poses=poses), audio, path, silent=True, workers=0, span=span)
        stamp.write_text(f"{shared} {_sum(poses.tobytes())}")
    return path


def _sum(*parts):
    return hashlib.sha256(b"".join(parts)).hexdigest()


def _alike(name, *folders):
    """Refuse films of one scene whose picture or sound was made differently, say with other voices."""
    if len({(Path(f) / f"{name}.sum").read_text().split()[0] for f in folders}) > 1:
        raise ValueError(f"the films of {name} differ in more than behaviour. Run films again for {', '.join(map(str, folders))}")


def _poses(folder, name):
    return np.load(Path(folder) / f"{name}.npz")["poses"]


def _apart(a, b, name, since=0.0):
    """The largest difference between two versions of a scene, in degrees on any axis, from ``since`` on."""
    return float(np.abs(_poses(a, name) - _poses(b, name))[int(since * 50) :, :6].max())


# Blinding -----------------------------------------------------------------------------------------


def _deal(rows, out, key, rng, marks, note):
    """Hide each row's films {what it is: file} behind letters in a random order. ``key`` gets what the viewer must not."""
    out, key = Path(out), Path(key)
    if key.resolve().is_relative_to(out.resolve()):
        raise ValueError("the viewer would see the key")
    out.mkdir(parents=True)  # a folder that is not empty could tell on an earlier deal
    cards = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        dealt = []
        for k, i in enumerate(rng.permutation(len(rows))):
            facts, shown = rows[i]
            order = [shown[j] for j in rng.permutation(len(shown))]
            letters, number = ascii_uppercase[: len(order)], f"{k + 1:02d}"
            cards[number] = dict(facts, films=dict(zip(letters, (what for what, _ in order), strict=True)))
            for letter, (_, source) in zip(letters, order, strict=True):
                clean = Path(folder) / f"{number}{letter}.mp4"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(source), "-map_metadata", "-1", "-c", "copy", "-fflags", "+bitexact",
                                "-movflags", "+faststart", str(clean)], check=True, stdin=subprocess.DEVNULL)
                dealt.append((clean, out / number / f"{letter}.mp4"))
        size = 1024 + max(clean.stat().st_size for clean, _ in dealt)  # livelier films are larger, so make all of them equal
        for clean, target in dealt:
            target.parent.mkdir(exist_ok=True)
            data = clean.read_bytes()
            spare = size - len(data)  # an MP4 "free" box, which players skip. Random, so that not even twins compare equal
            target.write_bytes(data + spare.to_bytes(4, "big") + b"free" + os.urandom(spare - 8))
    (out / "marks.json").write_text(json.dumps({n: marks[card["scene"]] for n, card in cards.items()}, indent=1))
    (out / "brief.txt").write_text(note)
    for path in (*out.rglob("*"), out):
        os.utime(path, (STAMP, STAMP))
    key.write_text(json.dumps(cards, indent=1))
    return cards


def pairs(after, before, shuffled, out, key, seed=None, moments=SCENES):
    """Deal the films in ``after`` against those in ``before``, with controls. Without a ``seed`` nobody can repeat the draw.

    ``shuffled`` holds films by the blind controller, from the same checkout as ``after``.
    """
    rng = np.random.default_rng(seed)
    names = [n for n in moments if all((Path(f) / f"{n}.mp4").exists() for f in (after, before))]
    controls = max(1, round(len(names) / 4))  # a sixth of all pairs each
    def row(role, name, *versions):
        folders = dict(after=after, before=before, shuffled=shuffled)
        return (dict(role=role, scene=name, kind=moments[name].kind, feels=moments[name].feels.split()),
                [(v, Path(folders[v]) / f"{name}.mp4") for v in versions])
    same = {n for n in names if _apart(after, before, n) < SAME_DEG}  # nothing to prefer, so they serve as twins
    spare = [str(n) for n in rng.permutation([n for n in names if n not in same])][: max(0, controls - len(same))]
    # The blind choice sometimes falls on the right gesture. That would test nobody.
    blind = {n: _apart(after, shuffled, n, moments[n].at - 0.5) for n in names if (Path(shuffled) / f"{n}.mp4").exists() and moments[n].feels}
    blind = [n for n in sorted(blind, key=blind.get, reverse=True) if blind[n] > 10][:controls]
    for n in names:
        _alike(n, after, before, *([shuffled] if n in blind else []))
    rows = [*(row("real", n, "after", "before") for n in names if n not in same),
            *(row("twin", n, *[str(rng.choice(["after", "before"]))] * 2) for n in (*same, *spare)),
            *(row("blind", n, "after", "shuffled") for n in blind)]
    return _deal(rows, out, key, rng, {n: moments[n].at for n in names}, brief(PAIR))


# What the viewer is told --------------------------------------------------------------------------

PAIR = """\
THE TASK
Each numbered folder holds two films, A.mp4 and B.mp4, of the same scene: the same people, the same sounds, the same \
moment. Only what Loopy does may differ. Say which one behaves more like the character described above, and more like \
someone you would enjoy having on your desk. If you cannot see a difference that matters, answer "tie". Some pairs may \
be very close, and a tie is a proper answer.

ANSWER
One JSON list with one object for each folder:
[{"pair": "01", "winner": "A", "confidence": 0.7, "moment": 6.4, "why": "one sentence", "feeling": {"A": "startled", "B": "blank"}}]
- winner: "A", "B" or "tie".
- confidence: from 0 (a guess) to 1 (certain).
- moment: the second in the film that decided it for you.
"""
SEVERAL = """\
THE TASK
Each numbered folder holds several films, A.mp4, B.mp4 and so on, of the same scene: the same people, the same sounds, the \
same moment. Loopy answers that moment differently in each. Put them in order, from the answer that suits the character \
described above best to the one that suits it least.

ANSWER
One JSON list with one object for each folder:
[{"pair": "01", "order": ["C", "A", "B"], "confidence": 0.7, "moment": 6.4, "why": "one sentence", "feeling": {"A": "startled", "B": "blank", "C": "curious"}}]
- order: every letter once, best first. Letters you cannot separate go into a list of their own: ["C", ["A", "B"]].
- confidence: from 0 (a guess) to 1 (certain).
- moment: the second in the film that decided it for you.
"""


def brief(task):
    words = "\n".join(f"  {k}: {v}" for k, v in FEELINGS.items())
    return f"""\
WHAT YOU SEE
Loopy is a small desk robot. On the left is the picture from the camera in its head, so the room swings when the head turns. \
On the right is Loopy itself from the front, with its two antennas, shown as in a mirror: it turns and leans to the side on \
which things are in the picture on the left. You hear the room, and Loopy's own voice when it speaks. A line that starts with "Asked:" is something Loopy was asked to do. The \
seconds are at the bottom right.

WHO LOOPY IS
{BRIEF}

{task}- why: what Loopy did, in one sentence.
- feeling: for each film, what you read from Loopy at the marked moment and the two seconds after it. The marked second of \
each folder, as the clock in the picture counts, is in marks.json. Read it from the movement of head, body and antennas, as if you did not know what had just \
happened. If the movement shows nothing, say "blank". Use one of these words:
{words}

HOW TO JUDGE
- Watch at normal speed, with the sound on, more than once.
- Judge the behaviour: whether Loopy notices, when it answers, whether it looks at the right thing, whether the gesture means \
something, and how it ends. The simulated room, the people, the voices and the picture quality are not Loopy's doing.
- More movement is not better, and neither is less.
- Go only by what you see and hear in the films. The order of A and B is random. The files tell you nothing else.
"""


# Counting the answers -----------------------------------------------------------------------------


def _score(rows, ours):
    """Preferences for ``ours``, with a two-sided sign test and an exact 95% interval on its share of the decided ones."""
    from scipy.stats import binomtest

    won = Counter("tie" if a["winner"] == "tie" else card["films"][a["winner"]] for card, a in rows)
    wins, ties = won[ours], won["tie"]
    decided = len(rows) - ties
    out = dict(wins=wins, losses=decided - wins, ties=ties, net=round((2 * wins - decided) / max(1, len(rows)), 3))
    if decided:
        test = binomtest(wins, decided)
        out.update(share=round(wins / decided, 3), interval=[round(float(x), 3) for x in test.proportion_ci(method="exact")], p=round(float(test.pvalue), 4))
    return out


def tally(key, answers) -> dict:
    """Preferences for the version called ``after``, beside what the controls say about the viewer."""
    wrong = [a for a in answers if a["pair"] not in key or a["winner"] not in ("A", "B", "tie")]
    if wrong or len({a["pair"] for a in answers}) < len(answers):
        raise ValueError(f"answers that fit no pair, or two for one pair: {wrong}")
    rows = [(key[a["pair"]], a) for a in answers]
    by = {role: [r for r in rows if r[0]["role"] == role] for role in ("real", "twin", "blind")}
    kinds = defaultdict(list)
    for r in by["real"]:
        kinds[r[0]["kind"]].append(r)
    twins, blind = Counter(a["winner"] for _, a in by["twin"]), _score(by["blind"], "after")
    left = Counter(a["winner"] for _, a in rows)
    return dict(
        missing=sorted(set(key) - {a["pair"] for a in answers}), preferred=_score(by["real"], "after"),
        kinds={k: _score(v, "after") for k, v in sorted(kinds.items())},
        # With six of each, someone who answers at random passes about one time in a hundred. Fewer controls prove less.
        controls=dict(twins_called_ties=twins["tie"], twins=len(by["twin"]), rules_over_shuffled=blind,
                      passed=bool(twins["tie"] >= 2 / 3 * len(by["twin"]) and blind["wins"] >= 2 / 3 * len(by["blind"]) and by["twin"] and by["blind"])),
        first_film_preferred=[left["A"], left["A"] + left["B"]], feelings=_feelings(by["real"] + by["blind"]))


def _feelings(rows):
    """How often the feeling read from a film is one that was meant. A film is counted once."""
    read = defaultdict(dict)
    for card, a in rows:
        for letter, version_ in card["films"].items():
            if card["feels"] and (word := a.get("feeling", {}).get(letter)):
                read[version_].setdefault(card["scene"], (word, word in card["feels"]))
    return {v: dict(films=len(r), as_meant=sum(ok for _, ok in r.values()), read={k: word for k, (word, _) in r.items()}) for v, r in read.items()}


# Rules that are not sure --------------------------------------------------------------------------


def doubts() -> dict[str, dict[str, list[str]]]:
    """{question: {key: the answers listed}} for the rules marked unsure in this checkout."""
    out = defaultdict(dict)
    for kind in RULES:
        for detail in SAID if kind == "speech" else ("",):
            for repeats, ease, age in ((r, e, a) for r in range(4) for e in (0.2, 0.6, 0.9) for a in (0.0, 3.0)):
                answer = react(Context((Cue(kind, age, detail=detail, repeats=repeats, ongoing=True),), ease=ease))
                if answer.unsure:
                    out[answer.unsure][answer.key] = [r.skill for r in answer.reactions]
    return dict(out)


def _may_raise(keys, taken, seeds):
    """Scenes with as many events of the kind as these rules wait for and little else, the emptiest first."""
    kinds, before, found = {tuple(k.split("/")[:2]) for k in keys}, min(int(k.split("/")[2]) for k in keys), []
    for seed in seeds:
        if seed in taken:
            continue
        for s in generate("dev", seed, assets()[0]):
            fits = [e.t for e in s.events if any(e.kind == k and d in ("", e.text) for k, d in kinds)][before:]
            if any(2.5 < t < s.seconds - 4 for t in fits) and not s.directives:
                found.append((sum(e.kind != "nothing" for e in s.events) + 2 * len(s.music), s.id, s))
    return [s for *_, s in sorted(found, key=lambda x: x[:2])]


def choices(root, work, out, key, seed=None, seeds=range(1100, 2600), tries=60, workers=3):
    """One set of films for each unsure rule: a scene in which it truly comes up, once with each of its listed answers.

    Returns the questions for which no scene was found. The scenes of ``SCENES`` are left out, so that
    settling a rule cannot tune it on the exam.
    """
    work, taken = Path(work), {m.seed for m in SCENES.values()}
    asked, sets, jobs, picks = doubts(), {}, {}, {}
    for i, (question, keys) in enumerate(sorted(asked.items())):
        trials = {s.id: s for s in islice(_may_raise(keys, taken, seeds), tries)}
        perform(root, trials, work / f"search-{i}", workers=workers)
        fired = []
        for name, s in trials.items():
            made = _chosen(work / f"search-{i}", name)
            hit = next((c for c in made if c["unsure"] == question and sorted(c["options"]) == sorted(keys.get(c["key"], ()))), None)
            if hit and 2 < hit["t"] < s.seconds - 3.5:
                # Another cue right afterwards is answered differently too, which blurs the comparison. Only keys of cues have a slash.
                fired.append((sum("/" in c["key"] and hit["t"] < c["t"] < hit["t"] + 2.5 for c in made), name, hit))
        if fired:
            _, name, hit = min(fired, key=lambda x: x[0])
            sets[question] = dict(scene=name, at=round(hit["t"], 1), key=hit["key"], t=hit["t"], films={k: f"{i}-{k}" for k in hit["options"]})
            for skill, film in sets[question]["films"].items():
                jobs[film] = trials[name]
                picks[film] = {hit["key"]: {k: 1.0 if k == skill else FAINT_ODDS for k in hit["options"]}}
    perform(root, jobs, work / "films", picks=picks, workers=workers)
    rows = []
    for question, x in sets.items():
        for skill, film in x["films"].items():
            if not any(c["key"] == x["key"] and c["skill"] == skill and abs(c["t"] - x["t"]) < 0.01 for c in _chosen(work / "films", film)):
                raise RuntimeError(f"{film} did not play the answer it stands for")
        rows.append((dict(role="choice", question=question, scene=x["scene"], keys=sorted(asked[question])),
                     [(skill, work / "films" / f"{film}.mp4") for skill, film in x["films"].items()]))
    _shoot(jobs, work / "films", workers)
    _deal(rows, out, key, np.random.default_rng(seed), {x["scene"]: x["at"] for x in sets.values()}, brief(SEVERAL))
    return [q for q in asked if q not in sets]


def _chosen(folder, name):
    return json.loads(str(np.load(Path(folder) / f"{name}.npz")["chosen"]))


def picks_from(key, answers) -> dict[str, dict[str, float]]:
    """What ``rules.load_picks`` reads. The first answer's weight is at most doubled and the last one's at most halved.

    A hesitant viewer moves them less. Several answers to one set are averaged.
    """
    votes = defaultdict(lambda: defaultdict(list))
    for a in answers:
        card, places = key[a["pair"]], [x if isinstance(x, list) else [x] for x in a["order"]]
        if sorted(sum(places, [])) != sorted(card["films"]):
            raise ValueError(f"every film once, please: {a}")
        rank = 0
        for group in places:
            place = rank + (len(group) - 1) / 2  # those that tie share the middle of their places
            rank += len(group)
            for letter in group:
                votes[a["pair"]][card["films"][letter]].append((1 - 2 * place / (len(card["films"]) - 1)) * min(1.0, max(0.0, a["confidence"])))
    return {k: {skill: round(2 ** float(np.mean(v)), 3) for skill, v in skills.items()} for number, skills in votes.items() for k in key[number]["keys"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    does = p.add_subparsers(dest="do", required=True)
    needs = dict(draw="out", films="root out", pairs="after before shuffled out key", tally="key answers", choices="root work out key", picks="key answers out", play="jobs")
    for name, files in needs.items():
        sub = does.add_parser(name)
        for file in files.split():
            sub.add_argument(file, type=Path)
        if name == "draw":
            sub.add_argument("--first", type=int, required=True)
            sub.add_argument("--count", type=int, default=36)
            sub.add_argument("--clear", action="store_true", help="only single things with one plain meaning")
        if name in ("films", "pairs"):
            sub.add_argument("--exam", type=Path, help="a folder made by draw, instead of the standing scenes")
        if name == "films":
            sub.add_argument("--controller", default=RULEBOOK)
            sub.add_argument("--only", help="comma separated scene names")
            sub.add_argument("--workers", type=int, default=3)
    a, began = p.parse_args(), time.time()
    def read(path):
        return json.loads(path.read_text())
    if a.do == "play":
        _play_all(a.jobs)
    elif a.do == "draw":
        print(Counter(m.kind for m in (draw_clear if a.clear else draw)(a.out, a.first, a.count).values()))
    elif a.do == "films":
        chosen = a.only.split(",") if a.only else moments_of(a.exam) if a.exam else SCENES
        done = films(a.root, {n: scene(n, a.exam or FROZEN) for n in chosen}, a.out, controller=a.controller, workers=a.workers,
                     spans={n: m.span for n, m in moments_of(a.exam).items()} if a.exam else None)
        print(f"{len(done)} films in {time.time() - began:.0f} s")
    elif a.do == "pairs":
        print(Counter(card["role"] for card in pairs(a.after, a.before, a.shuffled, a.out, a.key, moments=moments_of(a.exam) if a.exam else SCENES).values()))
    elif a.do == "tally":
        print(json.dumps(tally(read(a.key), read(a.answers)), indent=1))
    elif a.do == "choices":
        print("no scene found for:", choices(a.root, a.work, a.out, a.key))
    else:
        a.out.write_text(json.dumps(picks_from(read(a.key), read(a.answers)), indent=1))


if __name__ == "__main__":
    main()

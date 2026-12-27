"""Where expressivity is lost, stage by stage, kept as a history so that a regression is noticed.

What Loopy shows passes through the rules, the network and the movement. Each stage is measured on its
own, because a weak early stage hides behind a strong late one and an average hides both. The purpose,
the reviewer's part and the limits of these numbers are in EXPRESSIVITY.md.

    python -m body_gym.v70.expressive rules [--show speech/tease]
    python -m body_gym.v70.expressive movement --workers 3
    python -m body_gym.v70.expressive network --weights mind.npz --episodes DIR
    ... --record "what changed"      # append to expressivity.json after reading the comparison
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from loopy.judgment.feel import Feelings
from loopy.judgment.pastime import DOES
from loopy.judgment.rules import (
    MINE,
    RESTING,
    SAID,
    SEEN,
    Context,
    Cue,
    Doing,
    Show,
    Then,
    react,
)

from .contract import (
    DETERMINISTIC,
    EVENT_KINDS,
    MOODS,
    MOTION_EVERY,
    MUSICAL,
    PHASES,
    SKILLS,
    Reaction,
    Situation,
)
from .persona import SETTINGS

HISTORY = Path(__file__).with_name("expressivity.json")
CHOICES = [s for s in SKILLS if s not in DETERMINISTIC and s not in RESTING | {"recover"}]
ASKED = {"scan"}  # only for a request. By itself it looks at something and not all round
# Which way is better, and what share of the best score so far may be lost before it counts as a regression rather than
# luck. A share, because 0.05 of a bit is nothing to a score of 3 and all there is of a score of 0.04.
WATCH = {
    "rules.changed_by_mood_or_past": (1, 0.05), "rules.contexts_that_change_it": (1, 0.1), "rules.same_in_every_mood": (-1, 0.15), "rules.gestures_in_use": (1, 0.05),
    "rules.bits_from_event": (1, 0.05), "rules.bits_from_mood": (1, 0.15), "rules.never_varies": (-1, 0.1),
    "network.kept": (1, 0.1), "network.mood_kept": (1, 0.12), "network.accepted": (1, 0.05), "network.started_in_time": (1, 0.08),
    "movement.gesture": (1, 0.05), "movement.mood": (1, 0.05), "movement.size": (1, 0.07), "movement.speed": (1, 0.07),
    "movement.weakest_ten": (1, 0.12),
}


def bits(p):
    p = np.asarray(p, float)
    return float(-(p[p > 0] * np.log2(p[p > 0])).sum())


# The rules ----------------------------------------------------------------------------------------


VISIBLE = 0.15  # of the range of size or speed. Less than this nobody sees, so it does not count as a change
GAZE = frozenset({"look", "glance", "follow", "check_in", "scan"})  # these have a target and a pace, and no size to speak of
ONE = ("p1", 20.0)

# What may have gone before, as the fields of ``Context`` that it leaves behind.
PASTS = {
    "nothing": {},
    "just told off": dict(hurt=18.0, hurt_by=ONE, valence=-0.6, arousal=0.35),
    "somebody is sad": dict(sorrow=12.0, valence=-0.5, arousal=0.25),
    "its joke landed": dict(show=Show("joke", 2.5, True), valence=0.7, arousal=0.65),
    "its joke fell flat": dict(show=Show("joke", 5.0, False), valence=-0.1, arousal=0.35),
    "it has just danced": dict(recent=(("groove", "sound", 1.0),), show=Show("dance", 1.0), valence=0.7, arousal=0.75),
    "somebody new is here": dict(ease=0.25),
    "it was daydreaming": dict(doing=Doing("daydream", 3.0, 4.0, "self")),
    "it was dozing": dict(doing=Doing("doze", 5.0, 6.0), arousal=0.1),
    "it did that before": dict(recent="same"),
    "the third time": dict(repeats=2),
}


def situations():
    spoken = ("directive", "nothing", "silence", "speech", "own_speech")
    return ([(k, "") for k in EVENT_KINDS if k not in spoken] + [("speech", a) for a in SAID] + [("own_speech", a) for a in MINE] + [("own_speech", "punchline")]
            + [("music", pace) for pace in ("", "slow", "wild")])


def moment(kind, act, setting="at_home", past="nothing"):
    """One situation as Loopy meets it in a setting, after something."""
    more = dict(PASTS[past])
    about = "p1" if kind in SEEN | {"speech", "overlap", "quoted", "correction", "punchline", "own_speech"} else "sound"
    cue = Cue(kind, 4.0 if kind == "music" else 0.1, about, 20.0, 0.7, 0.9, more.pop("repeats", 0), detail=act, ongoing=kind == "music")
    x = Context((cue,), quiet_for=5.0, company=ONE, **Feelings(setting, SETTINGS[setting].modes).facts())
    if more.get("recent") == "same":
        more["recent"] = ((leading(x).skill, about, 3.0),)
    return Context(**{**x.__dict__, **more})


def leading(x):
    """The answer a person would most often see."""
    return max(react(x).reactions, key=lambda r: r.weight)


def differs(a, b):
    """Whether somebody watching could tell these two answers apart by gesture, size or speed. Jitter does not count."""
    if (a.phase, a.skill) != (b.phase, b.skill):
        return True
    if a.phase == "wait":
        return False
    size = 0.0 if a.skill in GAZE else abs(a.intensity - b.intensity)
    return max(size, abs(a.tempo - b.tempo)) >= VISIBLE - 1e-9


def _spread(answers):
    return any(differs(a, b) for a, b in itertools.combinations(answers, 2))


def rules():
    """How much the taught answers differ, and how much of that comes from who Loopy is, how it feels and what went before."""
    cases, index = situations(), {s: i for i, s in enumerate(SKILLS)}
    table, looks, taught = np.zeros((len(cases), len(SETTINGS), len(SKILLS))), {}, set()
    moods, pasts, often, gestures = [], [], [], []
    for i, case in enumerate(cases):
        for j, name in enumerate(SETTINGS):
            for r in react(moment(*case, name)).reactions:
                table[i, j, index[r.skill]] += r.weight
                looks.setdefault((i, r.skill), set()).add((r.intensity, r.tempo, r.mood))
        in_moods, after = [leading(moment(*case, name)) for name in SETTINGS], [leading(moment(*case, past=past)) for past in PASTS]
        moods.append(_spread(in_moods))
        pasts.append(_spread(after))
        gestures.append(len({a.skill for a in in_moods + after}) > 1)
        often.append(np.mean([differs(a, after[0]) for a in in_moods + after[1:]]))
        taught |= {r.skill for past in PASTS for r in react(moment(*case, past=past)).reactions}
    per_case = table.mean(1)
    return dict(changed_by_mood_or_past=np.mean(np.array(moods) | np.array(pasts)), contexts_that_change_it=np.mean(often), changed_by_past=np.mean(pasts), changes_the_gesture=np.mean(gestures),
                same_in_every_mood=1 - np.mean(moods), gestures_in_use=2 ** bits(per_case.mean(0)),
                bits_from_event=bits(per_case.mean(0)) - np.mean([bits(p) for p in per_case]),
                bits_from_mood=np.mean([bits(p) for p in per_case]) - np.mean([bits(p) for row in table for p in row]),
                never_varies=np.mean([len(v) == 1 for v in looks.values()]),
                never_taught=sorted(set(CHOICES) - ASKED - taught - {s for _, s in looks} - later()),
                same_whatever_happens=["/".join(filter(None, case)) for case, a, b in zip(cases, moods, pasts, strict=True) if not a and not b])


def later() -> set[str]:
    """Gestures taught in quiet moments and as second beats, which no event asks for."""
    quiet = [Context((), quiet_for=12.0, arousal=a, exploration=0.9, company=ONE, eyes=ONE) for a in (0.1, 0.5)]
    bang, sad = (Cue("bang", 1.2, "sound", 40.0),), dict(sorrow=12.0, valence=-0.5)
    beats = dict(sulk=dict(hurt=20.0, hurt_by=ONE), forgive=dict(hurt_by=ONE), comfort=sad, curious=dict(cues=bang), landed=dict(show=Show("joke", 2.0, True)),
                 look_round=dict(cues=(Cue("music_stop", 1.5, "sound", 40.0),)), face_them={}, noticed={}, pleased=dict(cues=(Cue("speech", 2.0, "p1", 20.0, detail="praise"),)))
    second = [Context(**{**dict(cues=(), company=ONE, then=Then(why, 2.5)), **facts}) for why, facts in beats.items()]
    return DOES.union(r.skill for x in quiet + second for r in react(x).reactions)


def show(case):
    """The leading answer to one situation in every setting and after every past, with the lines of ``manner`` behind it."""
    kind, _, act = case.partition("/")
    for title, moments in (("setting", [(n, moment(kind, act, n)) for n in SETTINGS]), ("after", [(n, moment(kind, act, past=n)) for n in PASTS])):
        print(f"{title:22s}{'share':>6s} {'gesture':14s}{'mood':12s}{'size':>5s}{'speed':>6s}{'pause':>6s}{'hold':>5s}  because")
        for name, x in moments:
            answer, r = react(x), leading(x)
            print(f"{name:22s}{r.weight:6.2f} {r.skill if r.phase != 'finish' else 'end ' + r.skill:14s}{r.mood:12s}{r.intensity:5.2f}{r.tempo:6.2f}{r.onset[0]:6.2f}{r.hold_s:5.1f}  "
                  + ", ".join(answer.because.get(r.skill, ())))


# The network --------------------------------------------------------------------------------------


def network(weights, episodes, slow=None):
    """Share of the rules' choice that survives, at held-out moments when a new movement is due.

    ``slow`` is a folder of Gemma's small vectors from ``train_context probe``. Without it the network is alone.
    """
    from .mind import Decider, Runner, softmax
    from .train_context import attach

    run, moving = Runner(weights), [PHASES.index("start"), PHASES.index("revise")]
    rest = [SKILLS.index(s) for s in ("hold", "still", "settle")]
    want, got, moods, mood_got, fine, prompt = [], [], [], [], [], []
    for path in sorted((Path(episodes) / "dev").glob("*.npz")):
        with np.load(path) as f:
            d = {k: f[k] for k in ("hear", "tracks", "me", "slow", "accept", "weight", "use", "reads")}
        n = len(d["hear"])
        if slow:
            d["slow"] = attach(d["reads"], np.load(Path(slow) / "dev" / f"{path.stem}.npy"), n)
        run.reset()
        outs = [run.step(*(d[k][t] for k in ("hear", "tracks", "me", "slow"))) for t in range(n)]
        go = np.array([softmax(o["phase"])[moving].sum() for o in outs])
        for t in range(n):
            a, w = d["accept"][t], d["weight"][t] * np.isin(d["accept"][t][:, 0], moving)
            if d["use"][t] <= 0 or w.sum() <= 0.5:
                continue
            q, m = np.zeros(len(SKILLS)), np.zeros(len(MOODS))
            np.add.at(q, a[w > 0, 1], w[w > 0] / w.sum())
            np.add.at(m, a[w > 0, 3], w[w > 0] / w.sum())
            want.append(q)
            moods.append(m)
            p = softmax(outs[t]["skill"])
            p[rest] = 0
            got.append(p / p.sum())
            mood_got.append(softmax(outs[t]["mood"]))
            fine.append(q[Decider(seed=t)._pick(outs[t]["skill"], rest)] > 0.03)
            prompt.append(go[t : t + round(0.4 / 0.08) + 1].max() > 0.5)

    def kept(q, p):
        """1 when the network says exactly what the rules say, 0 when it only knows how common each answer is."""
        q, p = np.array(q), np.maximum(np.array(p), 1e-6)
        chance, own = bits(q.mean(0)), np.mean([bits(x) for x in q])
        return 1 - (-(q * np.log2(p)).sum(1).mean() - own) / (chance - own)

    return dict(moments=len(want), kept=kept(want, got), mood_kept=kept(moods, mood_got), accepted=np.mean(fine), started_in_time=np.mean(prompt))


# The movement -------------------------------------------------------------------------------------


class _Once:
    """Asks for one gesture and does nothing else."""

    def __init__(self, reaction):
        self.reaction = reaction

    def reset(self, situation):
        self.tracks, self.cues, self.sent = {}, (), False

    def decide(self, obs):
        if self.sent or obs.now < 1:
            return []
        self.sent = True
        return [(obs.now, self.reaction)]


SCALE = np.array([4, 3.5, 4.5, 6, 14, 14, 0.0025, 0.0025, 0.003])  # about the smallest change a person notices


def _shown(job):
    """Features of the measured pose while one gesture plays through the engine, the writer and the fitted servo."""
    from loopy.motion.motion_stream import Beat
    from loopy.motion.reach import use_model

    from .arena import Performer, run
    from .plant import Plant

    skill, mood, size, tempo, seed = job
    use_model("refined")
    scene = Situation(f"probe-{seed}", "train", "probe", 5.0, "home-office", "desk", "at_home", seed)
    beats = [Beat(0.5 * float(np.ceil(k * MOTION_EVERY / 25)), 0.5) for k in range(80)] if skill in MUSICAL else ()
    trace = run(scene, Performer(_Once(Reaction("start", skill, "p1", 20.0, mood, size, tempo, 0.8))), plant=Plant(seed),
                perceive=lambda situation, t, poses: SimpleNamespace(t=t, facing=(0.0, 0.0), sounds=(), voices=(), own=(), sights=()), beats=beats)
    m = (trace.measured[45:225] - trace.measured[45]) / SCALE
    path = m.reshape(-1, 6, 9).mean(1)
    effort = np.abs(np.diff(m, axis=0))[:174].reshape(-1, 29, 9).sum(1)
    return np.concatenate([path.ravel(), 0.6 * effort.ravel(), 2 * m.std(0)])


def _read(x, said, seeds):
    """A shrunken linear reader that never sees the seeds it is tested on. Returns (true, read) pairs."""
    said, pairs = np.asarray(said), []
    for fold in np.unique(seeds):
        a, b = seeds != fold, seeds == fold
        middle, spread = x[a].mean(0), x[a].std(0) + 1e-3
        known, new = (x[a] - middle) / spread, (x[b] - middle) / spread
        names = np.unique(said[a])
        target = (said[a][:, None] == names).astype(float)
        k = known @ known.T / known.shape[1]
        score = new @ known.T / known.shape[1] @ np.linalg.solve(k + 0.1 * np.eye(len(k)), target - target.mean(0)) + target.mean(0)
        pairs += zip(said[b].tolist(), names[score.argmax(1)].tolist(), strict=True)
    return pairs


def movement(workers=3, takes=8):
    """Can the gesture, mood, size and speed be read back from the measured movement alone?"""
    some, seeds = ("tilt", "inspect", "lean_in", "perk_up", "nod", "greet", "droop", "giggle"), range(takes)
    sets = dict(gesture=[(s, "curious", 0.6, 0.5, k) for s in CHOICES for k in seeds],
                mood=[(s, m, 0.6, 0.5, k) for s in some for m in ("tender", "delighted", "suspicious", "sad") for k in seeds],
                size=[(s, "curious", z, 0.5, k) for s in some for z in (0.35, 0.6, 0.9) for k in seeds],
                speed=[(s, "curious", 0.6, z, k) for s in some for z in (0.2, 0.5, 0.8) for k in seeds])
    jobs = [j for group in sets.values() for j in group]
    with ProcessPoolExecutor(workers) as pool:
        x = np.array(list(pool.map(_shown, jobs, chunksize=8)))
    out, at = {}, 0
    for (name, group), column in zip(sets.items(), (0, 1, 2, 3), strict=True):
        part, at = x[at : at + len(group)], at + len(group)
        fold = np.array([j[4] % 4 for j in group])
        if name == "gesture":
            pairs = _read(part, [j[0] for j in group], fold)
            right = sorted((np.mean([a == b for a, b in pairs if a == s]), s) for s in CHOICES)
            out |= dict(gesture=np.mean([a == b for a, b in pairs]), weakest_ten=np.mean([r for r, _ in right[:10]]),
                        hard_to_read={s: round(float(r), 2) for r, s in right[:10]},
                        confused=[f"{a} looks like {b} ({n})" for (a, b), n in Counter(p for p in pairs if p[0] != p[1]).most_common(8)])
            continue
        each = []
        for s in some:
            pick = np.array([j[0] == s for j in group])
            each += [a == b for a, b in _read(part[pick], [str(j[column]) for j in group if j[0] == s], fold[pick])]
        out[name] = np.mean(each)
    return out


# History ------------------------------------------------------------------------------------------


def history(path=HISTORY):
    return json.loads(path.read_text()) if path.exists() else []


def judge(stage, now, past):
    """(name, value, best so far, verdict) for every watched number of this stage."""
    rows = []
    for key, (sign, slack) in WATCH.items():
        part, name = key.split(".")
        if part != stage or name not in now:
            continue
        old = [h["score"][name] for h in past if h["stage"] == stage and name in h["score"]]
        best = max(old, key=lambda v: sign * v, default=None)
        change, allowed = (0, 0) if best is None else (sign * (now[name] - best), slack * abs(best))
        rows.append((key, now[name], best, "first" if best is None else "WORSE" if change < -allowed else "better" if change > allowed else "same"))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("rules", "network", "movement"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--episodes", type=Path)
    p.add_argument("--slow", type=Path, help="folder of Gemma's small vectors")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--show", metavar="KIND[/ACT]", help="print the leading answer to one situation in every mood and after every past")
    p.add_argument("--record", metavar="WHAT", help="append the result to the history with this note")
    a = p.parse_args()
    if a.show:
        show(a.show)
        return
    score = rules() if a.stage == "rules" else movement(a.workers) if a.stage == "movement" else network(a.weights, a.episodes, a.slow)
    score = {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in score.items()}
    past, worse = history(), False
    for key, value, best, verdict in judge(a.stage, score, past):
        print(f"{key:28s}{value:8.3f}   best {'-' if best is None else format(best, '.3f'):>7s}   {verdict}")
        worse |= verdict == "WORSE"
    print(json.dumps({k: v for k, v in score.items() if f"{a.stage}.{k}" not in WATCH}, indent=1))
    if a.record:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        past.append(dict(at=time.strftime("%Y-%m-%d %H:%M"), commit=commit, stage=a.stage, what=a.record, score=score))
        HISTORY.write_text(json.dumps(past, indent=1) + "\n")
    raise SystemExit(1 if worse else 0)


if __name__ == "__main__":
    main()

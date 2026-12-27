"""Score controllers on the same generated scenes, beside policies that must do worse.

    python -m body_gym.v70.compare OUT --openings 45 --branches 2 [--also my.module:Controller]

Writes one file of score cards for each controller, as ``report`` reads them. What counts as a fine
answer comes from the rules, so the rules' own score is what this body and scorer allow, not a
measure of taste.

    python -m body_gym.v70.compare OUT --ear ear.npz --reader DIR --lines LINES \
        --copy mind.npz --told told.npz [--opinions]

adds the rules on learned evidence, and networks that copy the rules' choices alone or with the same
reader's summary. ``--opinions`` measures instead how much of the rules' choice each of them keeps.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import count
from pathlib import Path

import numpy as np

from loopy.judgment.rules import RESTING, react
from loopy.judgment.watch import Reader

from .arena import Performer, expected, public, run
from .baselines import CAST, glimpse
from .contract import (
    DELAYS,
    DETERMINISTIC,
    HZ,
    MOODS,
    MOTION_EVERY,
    PHASES,
    SKILLS,
    TRACK_FPS,
)
from .episodes import assets, episode, named, pulse
from .episodes import play as play_heard
from .mind import Decider, Runner, softmax
from .naive import always_inspect, always_look, names_many
from .perceived import perceived
from .plant import Plant
from .report import table
from .score import (
    ALONG_S,
    AXES,
    VISIBLE,
    Reading,
    actor_bearing,
    ignoring,
    judge,
    known_after,
    score,
    tick,
)
from .sense import Ear, Readings, Sense, SenseController, encoder, summary
from .situation import VISITS, generate
from .stage import Stage, Tracker
from .watch import RulesController, Told, accept_for, label, moments

BLIND = sorted(set(SKILLS) - DETERMINISTIC - RESTING)


class Shuffled(Told):
    """Moves when the rules would, toward the same thing, but picks the movement blindly."""

    def _choose(self, answer):
        chosen = super()._choose(answer)
        return replace(chosen, skill=str(self.rng.choice(BLIND))) if chosen.phase == "start" else chosen


def shuffled():
    return Performer(Shuffled())


@dataclass(frozen=True)
class Learned:
    """Where the trained parts are. A maker is given the scene, because a reader's passes were made beforehand."""

    ear: Path | None = None
    reader: Path | None = None  # folder of ``lines train``, a small encoder that reads every new word at once
    lines: Path | None = None  # folder of ``sense read``, the same words read on the slow lane, one part for each split
    copy: Path | None = None
    told: Path | None = None

    def sensed(self, s):
        return SenseController(self.ear, encoder(self.reader))

    def sensed_slowly(self, s):
        return SenseController(self.ear, slow=self.passes(s))

    def deaf_to_meaning(self, s):
        return SenseController(self.ear)

    def passes(self, s):
        return Readings(self.lines / s.split / f"{s.id}.npz")

    def copies(self, s):
        from .player import controller

        return controller(self.copy)

    def copies_told(self, s):
        from .player import controller

        rows = summary(s, self.passes(s))
        return controller(self.told, slow=lambda t: rows[min(round(t * HZ / MOTION_EVERY) - 1, len(rows) - 1)])


def _blind(make, situation):
    return make()


def cast(also=(), learned=None):
    """name -> (maker from a scene, whether it needs the full perception, the sound and the beat)."""
    ours = dict(rules=RulesController, **{path.rpartition(":")[2]: named(path) for path in also}, shuffled=shuffled,
                look=always_look, inspect=always_inspect, many=names_many)
    ours = {k: partial(_blind, v) for k, v in ours.items()}
    learned = learned or Learned()
    ours |= {k: v for k, v, needs in (("sensed", learned.sensed, (learned.ear, learned.reader)), ("sensed_slowly", learned.sensed_slowly, (learned.ear, learned.lines)),
                                      ("no_reader", learned.deaf_to_meaning, (learned.ear,)), ("copies", learned.copies, (learned.copy,)),
                                      ("copies_told", learned.copies_told, (learned.told, learned.lines))) if all(needs)}
    return {k: (v, True) for k, v in ours.items()} | {k: (partial(_blind, v), False) for k, v in CAST.items()}


SPOKEN = frozenset({"speech", "own_speech", "quoted", "correction", "punchline", "voice_offscreen"})


FOLLOWED = dict(tilt="roll", nod="pitch")
SHOWS = [VISIBLE[AXES.index(axis)] for axis in FOLLOWED.values()]  # degrees from one side to the other that a person across the desk can see
MOVED = dict(roll=5.6, pitch=4.9, yaw=6.3)  # degrees within a second that count as a movement somebody made
NEAR_M, EVERY_S = 2.4, 0.08
LATER = range(8, 16)  # company comes 0.6 to 1.2 s after the movement it follows
AIM_DEG = 24.0  # a voice without a face is answered in its direction, as well as the direction sensor can tell


def heads(situation, poses):
    """{person: rows of (roll, pitch, yaw)}, every 80 ms, NaN while they are away or far off. What they truly did."""
    stage, times, out = Stage(situation), np.arange(0, situation.seconds, EVERY_S), {}
    for i, t in enumerate(times):
        for r in stage.truth(t, poses):
            if r.kind == "person" and r.distance < NEAR_M:
                out.setdefault(r.id, np.full((len(times), 3), np.nan))[i] = r.roll, r.pitch, r.yaw
    return out


def tracked(situation, poses):
    """A function from a track's name and a time to whom it showed then, or "". The tracker goes over the same poses again."""
    follow, known = Tracker(Stage(situation)), {}
    for k in range(int(situation.seconds * TRACK_FPS)):
        follow.step(poses)
        for actor, state in follow.live.items():
            rows = known.setdefault(state["id"], [])
            if not rows or rows[-1][1] != actor:
                rows.append((k / TRACK_FPS, actor))
    return lambda track, when: next((actor for t, actor in reversed(known.get(track, ())) if t <= when), "")


def joined(people):
    """(start, stop) spans in which somebody near truly moved their head, for Loopy to go along with."""
    out, n = [], round(1 / EVERY_S)
    for rows in people.values():
        change = np.array([np.ptp(rows[max(0, i - n) : i + 1], axis=0) for i in range(len(rows))])
        out += [((i - n) * EVERY_S, i * EVERY_S + ALONG_S) for i in np.flatnonzero((change > list(MOVED.values())).any(1))]
    return out


def _moves(x, half=25):
    """What departs from the pose of the two seconds before and after, since how somebody holds themselves is no movement."""
    return x - np.array([np.nanmean(x[max(0, i - half) : i + half + 1]) if np.isfinite(x[i]) else np.nan for i in range(len(x))])


def _shown(x, least, half=12):
    """A movement of Loopy's as far as anybody can see it: nothing where the second before and after hold less than ``least``."""
    return np.where([np.ptp(x[max(0, i - half) : i + half + 1]) >= least for i in range(len(x))], x, 0.0)


def followed(situation, people, poses, partner):
    """{"tilt": .., "nod": ..}: sums at every delay for how Loopy's head went with the one person it kept company with at each
    moment, in scenes made for it. ``partner(t)`` is who that was, or "" for nobody."""
    if situation.family.split("/")[0] not in VISITS or not people:
        return {}
    ours = poses[:: round(EVERY_S * HZ)]
    n = min(len(ours), *(len(rows) for rows in people.values()))
    who, out = [partner(i * EVERY_S) for i in range(n)], {}
    for k, (name, least) in enumerate(zip(FOLLOWED, SHOWS, strict=True)):
        them = {p: _moves(rows[:n, k]) for p, rows in people.items()}
        a, b = np.array([them[p][i] if p in them else np.nan for i, p in enumerate(who)]), _shown(_moves(ours[:n, k]), least)
        out[name] = [_products(a[: n - lag], b[lag:]) for lag in LATER]
    return out


def _products(a, b):
    seen = np.isfinite(a)
    return [float(x) for x in ((a[seen] * b[seen]).sum(), (a[seen] ** 2).sum(), (b[seen] ** 2).sum())]


def company(cards):
    """{"tilt": (correlation, size), ..} over all scenes together, at the one delay that suits tilts and nods best. A size of 1
    is as large as theirs."""
    sums = {name: np.array([c["followed"][name] for c in cards if c["followed"]]).reshape(-1, len(LATER), 3).sum(0) for name in FOLLOWED}
    fit = {name: v[:, 0] / np.sqrt(np.maximum(v[:, 1] * v[:, 2], 1e-9)) for name, v in sums.items()}
    at = int(np.argmax(sum(fit.values())))
    return {name: (float(fit[name][at]), float(v[at, 0] / v[at, 1])) if v[at, 1] > 0 else (np.nan, np.nan) for name, v in sums.items()}


def understood(situation, trace, whom):
    """One row for every line that asks for an answer. ``understood``: Loopy decided on a gesture that the rules have for its act,
    between its first word and 1.15 s after its point could be known. ``answered``: such a gesture also began, was meant for
    whoever spoke, and could be seen in time. ``misplaced``: one began that the rules forbid.

    ``whom(track, t)`` is who a track showed. ``score`` calls it early when a line is caught before 70% of its words, which is
    no fault in a listener.
    """
    out, reading, taken = [], Reading(trace.measured), {(a["t"], a["skill"]) for a in trace.admissions}
    for e in (e for e in situation.events if e.kind in SPOKEN):
        answer = react(next(moments(situation, e)))
        if any(ignoring(r) for r in answer.reactions):
            continue
        known, fine = (e.t if e.evident is None else e.evident) + known_after(e), {r.skill: r for r in answer.reactions}
        made = [r for r in trace.issued if r["phase"] in ("start", "revise") and e.t <= r["t"] <= known + 1.15]
        began = [r for r in made if (r["t"], r["skill"]) in taken]
        seen = [r for r in began if r["skill"] in fine and _meant_for(situation, r, e, whom) and _seen(situation, reading, e, fine[r["skill"]], r["t"], known)]
        out.append(dict(understood=any(r["skill"] in fine for r in made), answered=bool(seen), misplaced=any(r["skill"] in answer.forbidden for r in began)))
    return out


def _meant_for(situation, r, e, whom):
    """Whether this reaction was for whoever spoke. Some gestures are for nobody in particular, and so is what Loopy does as it speaks."""
    if e.about == "self" or not r["about"]:
        return True
    if r["about"] in ("speaker", "sound"):
        actor = next((a for a in situation.actors if a.id == e.about and a.path), None)
        there = actor_bearing(actor, r["t"]) if actor else e.bearing
        return r["bearing"] is not None and there is not None and abs(r["bearing"] - there) < AIM_DEG
    return whom(r["about"], r["t"]) == e.about


def _seen(situation, reading, e, fine, since, known):
    """Whether the body showed it from then on, soon enough after the point of the line and toward the right place."""
    late = max(0.0, known - since)  # an answer decided before the point was plain has all the longer to show
    found = judge(situation, reading, replace(e, t=since - late), replace(fine, onset=(0.0, fine.onset[1])), tick(since), late)
    return bool(found["kind"] and found["timely"] and found["target"] is not False)


def lines_told(cards):
    """Rows below the table of ``report``."""
    told = {k: [x for c in v for x in c["lines"]] for k, v in cards.items()}
    along = {k: company(v) for k, v in cards.items()}
    rows = [(part, [np.mean([x[part] for x in v]) if v else np.nan for v in told.values()]) for part in ("understood", "answered", "misplaced")]
    rows += [(f"{name} {what}", [v[name][i] for v in along.values()]) for name in FOLLOWED for i, what in enumerate(("followed", "size"))]
    return "\n".join(f"{part:22s}" + "".join(f"{x:10.2f}" for x in values) for part, values in rows)


def card(job):
    name, (make, full), situation = job
    assets()  # also chooses the reach model that Play uses
    if full:
        trace = play_heard(situation, make(situation))[2]
    else:
        trace = run(situation, make(situation), perceive=glimpse, plant=Plant(situation.seed))
    return name, marked(situation, trace)


def marked(situation, trace):
    """The score card of one trace, with what only a comparison asks for."""
    people, whom = heads(situation, trace.poses), tracked(situation, trace.poses)

    def partner(t):
        return whom(next((who for since, who in reversed(trace.partners) if since <= t), ""), t)
    return score(situation, trace, accept_for(situation), joined(people)) | dict(
        lines=understood(situation, trace, whom), followed=followed(situation, people, trace.poses, partner))


def scenes(split, first, openings, branches, families=()):
    """Branches of the first ``openings`` families from seed ``first`` on, all kinds or only the named ones."""
    catalog, out = assets()[0], []
    for seed in count(first):
        found = generate(split, seed, catalog)
        if not families or found[0].family.split("/")[0] in families:
            out.append(found[:branches])
        if len(out) == openings:
            return [s for family in out for s in family]


# How much of the rules' choice survives -----------------------------------------------------------
# The measures of ``expressive.network``, for anything that has an opinion, at the same moments.

MOVING = [PHASES.index("start"), PHASES.index("revise")]
STILL = [SKILLS.index(s) for s in ("hold", "still", "settle")]
SOON = round(0.4 * HZ / MOTION_EVERY) + 1


def _spread(reactions):
    """(share that moves, skills, moods) of the rules' answer."""
    skill, mood = np.zeros(len(SKILLS)), np.zeros(len(MOODS))
    for r in reactions:
        if r.phase in ("start", "revise"):
            skill[SKILLS.index(r.skill)] += r.weight
            mood[MOODS.index(r.mood)] += r.weight
    go = skill.sum()
    return go, skill / max(go, 1e-9), mood / max(go, 1e-9)


def _sensed(sense, s, trace, views, hear, beats):
    """What the rules would answer on learned evidence, with the body that the true rules moved."""
    read, out, reads = Reader(public(s), meaning=sense.meanings, late_s=DELAYS.sound), [], list(trace.reads)
    for k, p in enumerate(views):
        while reads and reads[0][1] <= p.t + 1e-6:
            sense.land(*reads.pop(0))
        p = sense.scene(p, hear[k], expected(beats, (k + 1) * MOTION_EVERY))
        sense.lines(p)
        out.append(_spread(read(p, trace)[1].reactions))
    return out


def _network(weights, file, slow):
    run, out = Runner(weights), []
    for t in range(len(file["hear"])):
        o = run.step(file["hear"][t], file["tracks"][t], file["me"][t], slow[t])
        skill = softmax(o["skill"])
        skill[STILL] = 0
        out.append((softmax(o["phase"])[MOVING].sum(), skill / skill.sum(), softmax(o["mood"]), Decider(seed=t)._pick(o["skill"], STILL)))
    return out


def opinions(job):
    """One scene, played by the true rules: (what they want, what each arm wants) whenever a movement is due."""
    learned, s = job
    _, hear50, trace = play_heard(s, RulesController())
    rows, file, beats = label(s, trace)[1:], episode(s, trace, hear50), pulse(hear50)
    n = len(file["hear"])
    views = [perceived(s, (k + 1) * MOTION_EVERY / HZ, trace.poses) for k in range(n)]
    arms = {}
    if learned.reader:
        arms["sensed"] = _sensed(Sense(Ear(learned.ear), encoder(learned.reader)), s, trace, views, file["hear"], beats)
    if learned.lines:
        arms["sensed_slowly"] = _sensed(Sense(Ear(learned.ear), slow=learned.passes(s)), s, trace, views, file["hear"], beats)
    if learned.copy:
        arms["copies"] = _network(learned.copy, file, np.zeros_like(file["slow"]))
    if learned.told:
        arms["copies_told"] = _network(learned.told, file, summary(s, learned.passes(s)))
    out = []
    for t, row in enumerate(rows[:n]):
        go, skill, mood = _spread(row.reactions)
        if row.use > 0 and go > 0.5:
            soon = {k: max(a[0] for a in v[t : t + SOON]) for k, v in arms.items()}
            out.append(dict(opening=s.opening, skill=skill, mood=mood, arms={k: dict(skill=v[t][1], mood=v[t][2], pick=v[t][3] if len(v[t]) > 3 else None, soon=soon[k]) for k, v in arms.items()}))
    return out


def fidelity(moments, *, draws=2000, seed=0):
    """{arm: {measure: (value, low, high)}} with whole openings resampled, and the change against each other arm."""
    names = list(moments[0]["arms"])
    groups, at = np.unique([m["opening"] for m in moments], return_inverse=True)
    rng = np.random.default_rng(seed)
    times = np.r_[np.ones((1, len(groups))), rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), draws)][:, at]
    half, values = at % 2, {}
    for name in names:
        cost = {}
        for part in ("skill", "mood"):
            q, p = np.array([m[part] for m in moments]), np.array([m["arms"][name][part] for m in moments])
            if moments[0]["arms"][name]["pick"] is None:
                p = _soft(q, p, half)
            cost[part] = _kept(q, np.maximum(p, 1e-6), times)
        fine = np.array([_fine(m["skill"], m["arms"][name], np.random.default_rng(i)) for i, m in enumerate(moments)])
        prompt = np.array([m["arms"][name]["soon"] > 0.5 for m in moments])
        values[name] = dict(kept=cost["skill"], mood_kept=cost["mood"], accepted=times @ fine / times.sum(1), started_in_time=times @ prompt / times.sum(1))

    def show(v):
        return tuple(round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5])))
    out = {n: {k: show(v) for k, v in values[n].items()} for n in names}
    out["changes"] = {f"{a} - {b}": {k: show(values[a][k] - values[b][k]) for k in values[a]} for i, a in enumerate(names) for b in names[i + 1 :]}
    return dict(moments=len(moments), openings=len(groups), **out)


def _soft(q, p, half):
    """The rules on evidence are certain even when the evidence is wrong. Mixed with how common each answer is, in
    the share that suits the other half of the openings, they can be judged on the scale made for a network."""
    out = np.empty_like(p)
    for h in (0, 1):
        there, here = half != h, half == h
        prior = q[there].mean(0) + 1e-4
        prior /= prior.sum()
        none = p.sum(1, keepdims=True) < 0.5
        cost = {e: -(q[there] * np.log2(np.where(none, prior, (1 - e) * p + e * prior)[there] + 1e-9)).sum() for e in np.arange(0.02, 1, 0.02)}
        e = min(cost, key=cost.get)
        out[here] = np.where(none, prior, (1 - e) * p + e * prior)[here]
    return out


def _kept(q, p, times):
    """1 for exactly the rules' own distribution, 0 for how common each answer is. One value for each draw."""
    total = times.sum(1)
    own = -(q * np.log2(np.where(q > 0, q, 1))).sum(1)
    cost = times @ -(q * np.log2(p)).sum(1) / total
    common = times @ q / total[:, None]
    chance = -(common * np.log2(np.where(common > 0, common, 1))).sum(1)
    return 1 - (cost - times @ own / total) / (chance - times @ own / total)


def _fine(q, arm, rng):
    """Whether the gesture it would really make is one of the rules'."""
    if arm["pick"] is not None:
        return q[arm["pick"]] > 0.03
    return arm["skill"].sum() > 0.5 and q[int(rng.choice(len(q), p=arm["skill"] / arm["skill"].sum()))] > 0.03


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("train", "dev"), default="dev")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--openings", type=int, default=45)
    p.add_argument("--branches", type=int, default=2)
    p.add_argument("--families", default="", help="comma separated kinds of scene, such as music,long_song")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--also", action="append", default=[], help="module:name of another arena controller")
    p.add_argument("--only", help="comma separated names, to leave the rest out")
    p.add_argument("--ear", type=Path)
    p.add_argument("--reader", type=Path, help="folder of ``lines train``")
    p.add_argument("--lines", type=Path, help="folder of ``sense read``")
    p.add_argument("--copy", type=Path, help="weights of a network that copies the rules")
    p.add_argument("--told", type=Path, help="weights of one trained with the reader's summary")
    p.add_argument("--opinions", action="store_true", help="measure how much of the rules' choice each arm keeps")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    learned = Learned(a.ear, a.reader, a.lines, a.copy, a.told)
    if a.opinions:
        with ProcessPoolExecutor(a.workers) as pool:
            jobs = [(learned, s) for s in scenes(a.split, a.first, a.openings, a.branches)]
            moments = [m for rows in pool.map(opinions, jobs, chunksize=4) for m in rows]
        (a.out / "opinions.json").write_text(json.dumps(found := fidelity(moments), indent=1))
        print(json.dumps(found, indent=1))
        return
    chosen = {k: v for k, v in cast(a.also, learned).items() if not a.only or k in a.only.split(",")}
    jobs = [(k, v, s) for k, v in chosen.items() for s in scenes(a.split, a.first, a.openings, a.branches, a.families.split(",") if a.families else ())]
    cards = {k: [] for k in chosen}
    with ProcessPoolExecutor(a.workers) as pool:
        for name, row in pool.map(card, jobs, chunksize=4):
            cards[name].append(row)
    for name, rows in cards.items():
        (a.out / f"{name}.json").write_text(json.dumps(dict(name=name, cards=rows), default=float))
    print(table(cards), lines_told(cards), sep="\n")


if __name__ == "__main__":
    main()

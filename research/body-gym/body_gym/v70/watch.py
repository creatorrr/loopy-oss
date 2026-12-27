"""From what Loopy perceives to the rules: cues, the controller that acts on them, labels and score sets.

``Reader`` turns each ``Perceived`` and the record of what the body was asked to do into the rules'
answer. The controller and ``label`` both go through it, so a model is taught exactly what the
controller would have been allowed to do.

    python -m body_gym.v70.watch [--count 120]   # play dev scenes and print what Loopy did
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

from loopy.judgment.feel import Feelings
from loopy.judgment.rules import (
    RESTING,
    SEEN,
    SONG,
    Answer,
    Context,
    Cue,
    Doing,
    Show,
    Then,
    interrupted,
    react,
)
from loopy.judgment.watch import SPOKEN, Judge, Reader, scripted, so_far

from .arena import Performer, motion_stream, run
from .contract import DELAYS, HZ, MOTION_EVERY, Reaction, Situation
from .perceived import perceived

VISUAL_S, SPOKEN_S = 0.84, 0.65  # telling a sign from a still person, or a line by its words, deciding and starting to move take this long at least


class Told(Judge):
    """The rules, told by the script what each line means, but not before its words could be known."""

    def __init__(self, picks: dict | None = None):
        super().__init__(picks, DELAYS.sound)

    def reset(self, situation, meaning=None):
        super().reset(situation, meaning or scripted(situation, DELAYS.words))


class RulesController(Performer):
    """The rules driving the production motion stream, for ``arena.run``.

    Call ``loopy.motion.reach.use_model("refined")`` first, as Play does. Set ``judge.beat`` to a
    ``motion_stream.Beat`` before a step to dance on the beat.
    """

    def __init__(self, picks: dict | None = None, engine=motion_stream):
        super().__init__(Told(picks), engine)


def reader(situation, picks: dict | None = None) -> Reader:
    """What the controller goes by, for whoever wants its opinion without its body."""
    return Reader(situation, picks, scripted(situation, DELAYS.words), DELAYS.sound)


# Labels and score sets ----------------------------------------------------------------------------


@dataclass
class Label:
    """What would have been fine on one 80 ms tick."""

    t: float
    reactions: list[Reaction]  # weights sum to 1
    forbidden: tuple[str, ...]
    kind: str  # what the evidence is, "" when nothing is evident
    use: float  # how much this tick should count
    context: Context = field(repr=False)
    mirror: float = 0.0


def label(situation: Situation, trace, picks: dict | None = None) -> list[Label]:
    """The rules' answer at every quick view of an episode, given what the body really did in it."""
    read, out = reader(situation, picks), []
    poses = trace.poses
    for i in range(0, len(trace.measured), MOTION_EVERY):
        context, answer = read(perceived(situation, i / HZ, poses), trace)
        kind = answer.cue.kind if answer.cue else ""
        out.append(Label(i / HZ, so_far(answer, context.doing), answer.forbidden, kind, worth(context, answer), context, answer.mirror))
    return out


def worth(x: Context, answer: Answer) -> float:
    if x.held:  # the request path has the head, so there is nothing to judge
        return 0.0
    if answer.key.startswith("then/"):
        return 0.9
    if answer.cue is None:
        return 0.1 + 0.3 * math.exp(-x.quiet_for / 3)
    return 0.4 + 0.6 * math.exp(-answer.cue.age)


def accept_for(situation: Situation, picks: dict | None = None) -> dict[int, list[Reaction]]:
    """{event index: fine reactions} for ``score.score``: the rules on what truly happened. Not for a controller.

    Their windows count from when Loopy could know of the event, as the age of a cue does. ``score`` adds the delay."""
    out = {}
    for i, e in enumerate(situation.events):
        if e.kind in ("nothing", "directive", "pet"):  # nothing Loopy has can feel a hand on its head
            continue
        rows = {}
        for x in moments(situation, e):
            for r in react(x, picks).reactions:
                low, high = (v + x.then.since for v in r.onset) if x.then else r.onset
                least = VISUAL_S if e.kind in SEEN or e.kind == "look_away" else SPOKEN_S if e.kind in ("speech", "voice_offscreen", *SPOKEN.values()) else 0
                rows.setdefault((r.phase, r.skill), replace(r, onset=(low, max(high, least))))
        out[i] = list(rows.values())
    return out


def evident(e):
    return e.t if e.evident is None else e.evident


def true_cue(s, e, age=0.0):
    """What a perfect observer would have noticed of ``e``."""
    alike = sum(o.kind == e.kind and o.about == e.about and o.text == e.text and o.bearing == e.bearing and 0 < e.t - o.t < 15 for o in s.events)
    said = e.kind in ("speech", "own_speech", "voice_offscreen", *SPOKEN.values())
    return Cue(e.kind, age, e.about, e.bearing, max(0.5, e.salience), 1.0, alike if e.kind in ("bang", "odd_sound", "alarm", "speech") else 0, e.text if said and e.kind not in SPOKEN.values() else "")


def true_feelings(s, t) -> dict:
    """What everything that has happened by ``t`` should have left Loopy feeling. An event is felt before it is answered."""
    feel, people = Feelings(s.persona, s.modes), [a for a in s.actors if a.kind == "person" and a.asset]
    known = [e for e in s.events if e.kind not in ("nothing", "directive") and evident(e) <= t]
    for now in sorted({0.0, *map(evident, known), t}):
        feel.update(now, s.modes, [true_cue(s, e) for e in known if evident(e) == now], [a.id for a in people if a.path[0][0] < now + 0.01 <= a.path[-1][0]])
    return feel.facts()


def moments(s, e):
    """The contexts a body could be in when ``e`` is evident. What it was doing changes what is fine."""
    t = evident(e)
    music = next((m for m in s.music if m.t < t < m.end and not m.asset.startswith("rhythm")), None)
    cues = [true_cue(s, e)]
    song = Cue("music", t - music.t, "sound", music.bearing, 0.3, 1.0, ongoing=True) if music else None
    if music and e.kind in ("dance", "conduct"):
        cues.append(song)
    fresh = Context(tuple(cues), quiet_for=3.0, **Feelings(s.persona, s.modes).facts())
    for plain in (fresh, replace(fresh, **true_feelings(s, t))):  # as the scene began, and as it should feel by now
        yield plain
        yield from _besides(s, e, t, plain, song)
        yield from _afterwards(s, e, plain)


def _besides(s, e, t, plain, song):
    """What else could be going on in the same instant."""
    cue = plain.cues[0]
    if song and song.age > 2 and e.kind not in SONG | {"music_stop"}:  # already dancing
        yield replace(plain, cues=(*plain.cues, song), doing=Doing("groove", 3.0, 4.0, "sound"))
    if e.kind in ("speech", "overlap", "quoted", "correction", "punchline"):  # first the voice, from someone it is not looking at yet
        yield replace(plain, cues=(replace(cue, kind="speech", detail="", sure=0.3, ongoing=True, off=30.0),))
    if e.kind == "music_start":  # a sound, then music, and by the time a beat is evident, something to dance to
        yield replace(plain, cues=(Cue("odd_sound", 0.0, e.about, e.bearing, 0.5, 0.5),))
        yield replace(plain, cues=(replace(cue, age=2.0, ongoing=True),))
    if e.kind == "voice_offscreen":  # first the voice, then what it said
        yield replace(plain, cues=(replace(cue, kind="speech"),))
    if e.kind in ("drop", "tempo_change", "music_stop"):
        yield replace(plain, doing=Doing("groove", 3.0, 4.0, "sound"))
    if e.kind == "clap" and any(m.t < t for m in s.music):
        yield replace(plain, recent=(("groove", "sound", 1.0),))
    away = replace(plain, doing=Doing("daydream", 3.0, 4.0, "self"))
    if interrupted(cue, away):  # and where it would have to come back from
        yield away


SEQUELS = dict(speech=dict(bad_news="comfort", scold="sulk", praise="pleased"), own_speech=dict(punchline="landed"), bang={"": "curious"})


def _afterwards(s, e, plain):
    """A second beat is as fine as the first."""
    why = SEQUELS.get(e.kind, {}).get(e.text if e.kind != "bang" else "")
    if why is None:
        return
    facts = dict(bad_news=dict(sorrow=15.0), scold=dict(hurt=20.0, hurt_by=(e.about, e.bearing))).get(e.text, {})
    here = next(((a.id, e.bearing or 0.0) for a in s.actors if a.kind == "person" and a.asset), None)
    late = replace(plain, cues=(replace(plain.cues[0], age=2.0),), company=(e.about, e.bearing) if e.about[:1] == "p" else here, then=Then(why, 2.0), **facts)
    for landed in (True, False) if why == "landed" else (None,):
        yield replace(late, show=Show("joke", 2.0, landed)) if why == "landed" else late


# A look at the result -----------------------------------------------------------------------------


def play(job):
    """One dev scene with the rules in charge. Top level so that it can run in a pool."""
    from loopy.motion.reach import use_model

    from .plant import Plant

    situation, picks = job
    use_model("refined")
    controller = RulesController(picks)
    trace = run(situation, controller, plant=Plant(situation.seed % 1000))
    return situation, trace, label(situation, trace, picks)


def phase_of(trace, row: Label) -> str:
    said = [r["phase"] for r in trace.issued if row.t < r["t"] <= row.t + MOTION_EVERY / HZ]
    return said[0] if said else "wait" if row.context.doing.skill in RESTING else "continue"


def frights(situation, trace):
    """For each first loud noise that could be answered: did Loopy start, and did it then look that way?"""
    from .score import held_spans

    busy = [*held_spans(situation), *((d.t, d.t + 16, "") for d in situation.directives if d.kind == "perform")]
    heard = []
    for e in situation.events:
        first = not any(o.kind == "bang" and o.text == e.text and 0 < e.t - o.t < 15 for o in situation.events)
        if e.kind != "bang" or not first or e.t > situation.seconds - 3 or any(a - 3 < e.t < b for a, b, _ in busy):
            continue
        after = [r for r in trace.issued if e.t < r["t"] < e.t + 3.2 and r["phase"] == "start"]
        start = next((r["t"] for r in after if r["skill"] in ("startle", "flinch") and r["t"] < e.t + DELAYS.sound + 0.5), None)
        heard.append((start is not None, start is not None and any(r["t"] > start and r["skill"] in ("inspect", "look", "peek") and r["about"] == "sound" for r in after)))
    return heard


def report(played):
    phases, starts, by_kind, heard, obeyed, quotes = Counter(), Counter(), defaultdict(Counter), [], Counter(), 0
    for situation, trace, rows in played:
        at = {round(r.t, 2): r for r in rows}
        phases.update(phase_of(trace, r) for r in rows)
        for r in trace.issued:
            if r["phase"] == "start":
                kind = at[round(r["seen_at"], 2)].kind or "nothing"
                starts[r["skill"]] += 1
                by_kind[kind][r["skill"]] += 1
        heard += frights(situation, trace)
        for e in situation.events:
            if e.kind == "quoted":
                quotes += 1
                obeyed.update(r["skill"] for r in trace.issued if e.t < r["t"] < (e.end or e.t) + 3 and r["phase"] == "start"
                              and at[round(r["seen_at"], 2)].kind in ("speech", "quoted", "overlap", "voice_offscreen"))
    ticks, n = sum(phases.values()), sum(starts.values())
    print(f"{len(played)} scenes, {ticks} ticks. " + ", ".join(f"{k} {v / ticks:.1%}" for k, v in phases.most_common()))
    print(f"{n} starts. " + ", ".join(f"{k} {v / n:.1%}" for k, v in starts.most_common(20)))
    for kind, skills in sorted(by_kind.items(), key=lambda x: -sum(x[1].values())):
        print(f"  {kind:15s}{sum(skills.values()):4d}  " + ", ".join(f"{k} {v}" for k, v in skills.most_common(7)))
    startled, followed = (sum(x[i] for x in heard) for i in (0, 1))
    print(f"first bangs {len(heard)}: startled or flinched {startled}, then looked {followed}")
    print(f"quoted commands {quotes}, answered with {dict(obeyed)}")


def main():
    from .situation import generate, load_catalog

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=120)
    a = parser.parse_args()
    catalog, scenes, seed = load_catalog(), [], 0
    while len(scenes) < a.count:
        scenes += generate("dev", seed, catalog)
        seed += 1
    with ProcessPoolExecutor(3) as pool:
        report(list(pool.map(play, [(s, None) for s in scenes[: a.count]], chunksize=4)))


if __name__ == "__main__":
    main()

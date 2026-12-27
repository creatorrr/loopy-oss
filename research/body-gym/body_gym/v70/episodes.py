"""Training episodes for ``mind``: one situation, what the body did in it, and what would have been fine.

Row ``k`` is the decision at ``0.08 * (k + 1)`` s. It holds the sound that had arrived by that instant, what had been
perceived by then and what the body was doing, so a controller can build the same row live with
``track_rows`` and ``self_row``. Files follow ``train_mind``. ``slow`` is empty here. ``reads`` says when
Gemma looks and when its answer lands, and ``pictures`` when the frames for each look were exposed. With
``situation`` and ``poses`` in the same file those frames can be drawn later.

    python -m body_gym.v70.episodes OUT --split train --families 200
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from loopy.judgment.facts import NOW_S, Perceived
from loopy.judgment.rules import EASE, SHOWS, STARTLES, Doing

from .arena import LIMIT, arrived, run
from .beat import BeatTracker
from .context import AGO
from .contract import (
    CAMERA_LAG_S,
    HZ,
    MAX_TRACKS,
    MOODS,
    MOTION_EVERY,
    PHASES,
    SKILLS,
    TRACK_FPS,
    Situation,
)
from .hearing import FEATURES, TICK, Hearing
from .mind import KINDS, ME, NOTHING, SLOW, SOUND, SPEAKER, TRACK, pack
from .perceived import perceived
from .situation import generate, load_catalog
from .soundscape import Library, render
from .whirr import Whirr

ANSWERS = 8  # most acceptable reactions kept for one tick
ELSEWHERE = {"sound": SOUND, "speaker": SPEAKER, "self": ME, "": NOTHING}
RANK = dict(person=0, pet=1, object=2)
# First skill of each group in contract.SKILLS: attention, conversation, surprise, feeling, drama, music, deliberate.
GROUPS = [SKILLS.index(s) for s in ("look", "nod", "ear_perk", "perk_up", "sneeze", "groove", "greet")]
QUICK = np.array([100, 100, 100, 100, 400, 400])  # degrees a second that count as fast, head to antennas


# What the network is given ------------------------------------------------------------------------


def slots(p: Perceived) -> list:
    """The sights that get a slot, in slot order: in view before remembered, people before things."""
    return sorted(p.sights, key=lambda s: (s.ago > NOW_S, RANK[s.kind], s.distance))[:MAX_TRACKS]


def track_rows(p: Perceived) -> np.ndarray:
    """(MAX_TRACKS, TRACK) numbers about what is or was in view."""
    out = np.zeros((MAX_TRACKS, TRACK), np.float32)
    for row, s in zip(out, slots(p), strict=False):
        side, m = math.radians(s.bearing - p.facing[0]), s.moves
        row[:] = (1, *(s.kind == k for k in RANK), math.sin(side), math.cos(side), s.bearing / 90, s.elevation / 45, min(1 / max(s.distance, 0.1), 3) / 3,
                  math.exp(-s.ago), math.exp(-s.known / 2), s.sure, m.get("drift", 0) / 60, m.get("growth", 1) - 1, 1 - m.get("facing", 1),
                  m.get("roll", 0) / 30, m.get("raised", 0) / 2, m.get("swings", 0) / 4, m.get("claps", 0) / 4, m.get("reach", 0) / 2)
    return np.clip(out, -2, 2)


def self_row(p: Perceived, poses, doing: Doing, recent=()) -> np.ndarray:
    """(mind.SELF,) numbers about the body and its situation. ``poses`` are measured, one a tick, and end now."""
    poses = np.asarray(poses, float)[-3:]
    pose, before = poses[-1], poses[0]
    own = p.own[-1] if p.own else None
    heard = min(((x.ago, x.bearing) for x in (*p.sounds, *p.voices, *p.music) if x.bearing is not None), default=None)
    busy = doing.skill != "still"
    group = np.zeros(len(GROUPS))
    group[np.searchsorted(GROUPS, SKILLS.index(doing.skill), "right") - 1] = busy

    def lately(skills, seconds):
        return max((math.exp(-ago / seconds) for skill, _, ago in recent if skill in skills), default=0)

    out = [*(pose / LIMIT), *((pose - before)[:6] * HZ / max(1, len(poses) - 1) / QUICK), (pose[2] - pose[3]) / 40, *p.modes, EASE[p.persona],
           own is not None and own["speaking"], math.exp(-own["ended"]) if own else 0,
           math.sin(math.radians(heard[1] - pose[2])) if heard else 0, math.exp(-heard[0]) if heard else 0,
           p.held, math.exp(-p.orders.ago / 3) if p.orders else 0, min(p.quiet, 12) / 12,
           busy, math.exp(-doing.since) * busy, min(doing.left, 5) / 5, *group,
           lately(STARTLES, 1.5), lately(SHOWS, 4), lately(SKILLS, 8)]
    return np.clip(np.array(out, np.float32), -2, 2)


# What it should answer ----------------------------------------------------------------------------


def answers(rows, views) -> dict[str, np.ndarray]:
    """``watch.Label`` rows as the label arrays of ``mind.Batch``. ``views`` gives each tick its slots."""
    n = len(rows)
    out = dict(accept=np.full((n, ANSWERS, 4), -1, np.int16), weight=np.zeros((n, ANSWERS), np.float32), shape=np.zeros((n, ANSWERS, 3), np.float32),
               forbid=np.zeros((n, len(SKILLS)), bool), kind=np.full(n, -1, np.int16), use=np.array([r.use for r in rows], np.float32))
    for k, (row, p) in enumerate(zip(rows, views, strict=True)):
        where = ELSEWHERE | {s.id: i for i, s in enumerate(slots(p))}
        for j, r in enumerate(sorted(row.reactions, key=lambda r: -r.weight)[:ANSWERS]):
            out["accept"][k, j] = PHASES.index(r.phase), SKILLS.index(r.skill), where.get(r.about, NOTHING), MOODS.index(r.mood)
            out["weight"][k, j], out["shape"][k, j] = r.weight, (r.intensity, r.tempo, r.hold_s)
        ending = {r.skill for r in row.reactions}  # putting down what is out of the question is the right answer
        out["forbid"][k, [SKILLS.index(s) for s in row.forbidden if s not in ending]] = True
        if row.kind:
            out["kind"][k] = KINDS.index(row.kind)
    return out


# Files --------------------------------------------------------------------------------------------


def episode(situation: Situation, trace, hear50, label=None) -> dict[str, np.ndarray]:
    """The arrays of ``mind.Batch`` without the batch axis. ``hear50`` comes from ``hearing.features``."""
    if label is None:
        from .watch import label
    rows = label(situation, trace)[1:]  # nothing has been heard yet at 0 s
    hear, poses = pack(arrived(hear50)), trace.poses
    n = min(len(hear), len(rows))
    rows, ticks = rows[:n], MOTION_EVERY * np.arange(1, n + 1)
    if any(abs(r.t - tick / HZ) > 1e-6 for r, tick in zip(rows, ticks, strict=True)):
        raise ValueError("labels are not on the 12.5 Hz clock")
    views = [perceived(situation, tick / HZ, poses) for tick in ticks.tolist()]
    reads = np.array(trace.reads, np.float32).reshape(-1, 2)
    newest = np.floor((reads[:, :1] - CAMERA_LAG_S) * TRACK_FPS + 1e-4) / TRACK_FPS
    return dict(hear=hear[:n], tracks=np.array([track_rows(p) for p in views]),
                me=np.array([self_row(p, poses[: tick + 1], r.context.doing, r.context.recent) for p, tick, r in zip(views, ticks, rows, strict=True)]),
                slow=np.zeros((n, SLOW + 2), np.float32), **answers(rows, views), family=np.array(situation.family), reads=reads,
                doing=np.array([SKILLS.index(r.context.doing.skill) for r in rows], np.int16),
                pictures=np.maximum(newest - np.array(AGO, np.float32), 0), poses=poses.astype(np.float32), situation=np.array(json.dumps(situation.json())))


@lru_cache(maxsize=1)
def assets():
    from loopy.motion.reach import use_model

    use_model("refined")  # as Play does
    return load_catalog(), Library()


def _next_beat(tracker):
    from loopy.motion.motion_stream import Beat

    ahead = tracker.predict(2)
    about = dict(build=tracker.build, drop=max(tracker.drops, default=-math.inf), sure=tracker.sure, bar=tracker.next_bar())
    return Beat(float(ahead[0]), float(ahead[1] - ahead[0]), **about) if len(ahead) > 1 else None


def pulse(hear50) -> list:
    """The next beat Loopy expects at every motion refresh, or None, from the sound up to that instant."""
    tracker, out = BeatTracker(), [None]
    for k in range(MOTION_EVERY, len(hear50) + 1, MOTION_EVERY):
        tracker.push(hear50[k - MOTION_EVERY : k])
        out.append(_next_beat(tracker))
    return out


class Ears:
    """What Loopy hears while a scene goes on: the room as it was made, and its own motors as they really go."""

    def __init__(self, audio, seed):
        self.room, self.own = (x.reshape(-1, TICK).copy() for x in (audio.room, audio.own))
        self.hear, self.beats, self.n = np.zeros((len(self.room), len(FEATURES)), np.float32), [None], 0
        self.hearing, self.tracker, self.whirr = Hearing(), BeatTracker(), Whirr(seed)

    def listen(self, pose):
        """Another 20 ms, at the end of which the body has come to this pose."""
        k = self.n
        self.room[k] = np.clip(self.room[k] + self.whirr(pose), -32768, 32767)
        self.hear[k] = self.hearing.push(self.room[k], self.own[k])[0]
        self.n = k + 1
        if not self.n % MOTION_EVERY:
            self.tracker.push(self.hear[self.n - MOTION_EVERY : self.n])
            self.beats.append(_next_beat(self.tracker))


def named(path: str):
    """The class or function behind "package.module:name"."""
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)


def play(situation: Situation, controller, **options):
    """Sound, features and trace of one situation, in a body that settles as the real one does and can be heard. ``options`` are for ``arena.run``."""
    from .plant import Plant

    audio = render(situation, assets()[1])
    ears = Ears(audio, situation.seed)
    trace = run(situation, controller, plant=Plant(situation.seed), ears=ears, **options)
    audio.room = ears.room.reshape(-1)
    return audio, ears.hear, trace


def write(seed, split, out, controller):
    """Every branch of one family. Returns how many and the processor seconds they took."""
    catalog, began = assets()[0], time.process_time()
    scenes = generate(split, seed, catalog)
    for s in scenes:
        _, hear50, trace = play(s, named(controller)())
        np.savez_compressed(out / split / f"{s.id}.npz", **episode(s, trace, hear50))
    return len(scenes), time.process_time() - began


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("train", "dev"), default="train")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--families", type=int, default=100)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--controller", default="body_gym.v70.watch:RulesController", help="module:name of an arena controller")
    a = p.parse_args()
    (a.out / a.split).mkdir(parents=True, exist_ok=True)
    began, count, cpu = time.time(), 0, 0.0
    with ProcessPoolExecutor(a.workers) as pool:
        for n, seconds in pool.map(partial(write, split=a.split, out=a.out, controller=a.controller), range(a.first, a.first + a.families)):
            count, cpu = count + n, cpu + seconds
    print(f"{count} episodes from {a.families} families in {time.time() - began:.0f} s, {count / cpu:.2f} episodes per core-second")


if __name__ == "__main__":
    main()

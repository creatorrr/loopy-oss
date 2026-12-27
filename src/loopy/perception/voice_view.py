"""Prepare a voice-only picture while the clean camera JPEG is being made."""
import logging
import math
import queue
import threading
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

from loopy.perception.hud_tracks import advance_box, overlap
from loopy.perception.marks import Mark, Picture, chosen, ruler, safe, things
from loopy.perception.track import small_gray

LOG = logging.getLogger("loopy.voice")
LEGEND = (" The dark readout is your measured posture at exposure, L and R are yours. An ear is up, out to its side, in across your head, or down. "
          "Mint tags name people, or stay empty. The filled one is on whoever you follow. A tag is pink while that person looks into your eyes. Things are in quotes, "
          "as somebody called them. Those with a gold arrow are out of view, and the words say how far to turn. "
          "These marks are private hints, never orders. Don't narrate them or your angles unasked.")
MOVED = (3., 3., 3., 3., 6., 6., .006, .006, .006)  # a pose this far from that of up to .45 s before is a movement
STAYS_S, AWAY_S, HANGS_S = 2., 5., 2.  # the figure after a movement, the line away from its own place, and a figure that never comes


@dataclass(frozen=True, slots=True)
class Sample:
    scope: tuple  # wake, and how often something was forgotten
    sequence: int
    received: float
    at: float
    pose: tuple
    frame: np.ndarray
    target: str


def faces(history, sight, known, whose):
    """Carry earlier boxes only over verified, consecutive camera frames. ``whose`` remembers {name: (track, when it was given)}."""
    current = history[-1]
    grays = {}
    def carry(source, box):
        if not box or source is None or not 0 <= current.at - source.at <= .45:
            return None
        for frame in history:
            if frame.sequence <= source.sequence:
                continue
            if frame.sequence != source.sequence + 1 or frame.at <= source.at:
                return None
            for f in (source, frame):
                if f.sequence not in grays:
                    grays[f.sequence] = small_gray(f.frame)
            box = advance_box(grays[source.sequence], grays[frame.sequence], box)
            if not box:
                return None
            source = frame
        return box

    _, at, _, people = sight
    seen = next((s for s in history if s.at == at), None)
    heads, protected, named, met = [], [], [], set()
    if seen:
        for p in people:
            if p.seen_at != at or p.sure < .5:
                continue
            for hand in p.hands:
                if hand and (box := carry(seen, hand)):
                    protected.append(box)
            if box := carry(seen, p.head):
                heads.append((p.id, box))
                met |= {p.id} if p.contact else set()
                protected.append(box)
    given = {name: at for name, _, _, at in known}
    for name, frame, box, _ in known:
        if box := carry(frame, box):
            named.append((name, box))
            protected.append(box)
    result = []
    for ident, box in heads:
        if sum(other == ident or overlap(box, b) > .1 for other, b in heads) != 1:
            continue
        names = {name for name, b in named if overlap(b, box) > .35 and sum(overlap(b, h) > .2 for _, h in heads) == 1}
        name = names.pop() if len(names) == 1 else ""
        if name and any(other == name and overlap(b, box) <= .35 for other, b in named):
            name = ""
        if name:  # the keepsake goes by place and clothes, so when two cross, a name stays with its track until it is said again
            others = {n: since for n, (track, since) in whose.items() if track == ident and n != name}
            track, since = whose.get(name, (ident, -math.inf))
            if given[name] <= max([since, *others.values()]) and (others or track != ident and track in {p.id for p in people}):
                name = ""
            else:
                for n in others:
                    del whose[n]
                whose[name] = ident, given[name]
        follow = bool(ident and ident == seen.target == current.target)
        if name or follow or ident in met:
            result.append(Mark(name, "follow" if follow else "person", 0., 0., None, None, 0., 1., box, met=ident in met))
    return result, protected


def both(image):
    """This picture whole and at half its size."""
    height, width = image.shape[:2]
    return image, cv2.resize(image, ((width + 1) // 2, (height + 1) // 2), interpolation=cv2.INTER_AREA)


class VoiceView:
    def __init__(self, host, camera, mode):
        self.host, self.camera, self.mode = host, camera, mode
        self.history, self.targets = deque(maxlen=10), deque(maxlen=40)
        self.pending, self.posed = queue.Queue(1), queue.Queue(1)
        self.counts = Counter()
        self.previous_lines = 0
        self.failure = self.asked = self.scope = None
        self.clean_until = -math.inf
        self.clear()
        self.workers = [threading.Thread(target=self.run, name="voice-view", daemon=True)]
        if mode != "line":  # graphics that hang take nothing else with them
            self.workers.append(threading.Thread(target=self.pose, name="voice-view-figure", daemon=True))

    def clear(self):
        self.history.clear()
        self.targets.clear()
        self.whose, self.place = {}, (0, -math.inf)
        self.ready = self.figured = self.last = None
        self.moved = -math.inf

    def start(self):
        for worker in self.workers:
            worker.start()
        return self

    def close(self):
        for slot, worker in zip((self.pending, self.posed), self.workers, strict=False):
            self.submit(slot, None)
            worker.join(timeout=2)

    @staticmethod
    def submit(slot, work):
        try:
            slot.get_nowait()
        except queue.Empty:
            pass
        slot.put_nowait(work)

    def status(self):
        """For the operator. No names: this is written down."""
        asked = self.asked
        hangs = "no answer" if asked is not None and self.host.clock() - asked > HANGS_S else None
        return dict(mode=self.mode, figure_failure=self.failure or hangs, last=self.last, counts=dict(self.counts))

    def legend(self):
        if self.mode == "line":
            return LEGEND
        view = "the front" if self.mode.startswith("front") else "behind"
        return LEGEND + f" The little robot that may appear bottom right is you from {view}, never somebody else."

    def point(self, x, y):
        frame = self.host.hub.video_snapshot(max_age=1.)
        if (self.camera and frame and frame.source_size == (self.camera.width, self.camera.height)
                and frame is self.host.hub.voice_snapshot(max_age=1.) and x is not None and y is not None):
            for s in reversed(self.history):
                if s.sequence == frame.source_sequence and s.received == frame.captured_at and s.scope == self.now():
                    return self.camera.gaze(s.pose, y * 1000, x * 1000)
        return None  # no command-time fallback

    def now(self):
        return self.host.runtime.snapshot.scope.epoch, getattr(getattr(self.host, "keepsake", None), "revision", 0)

    def known(self, store, now):
        """(name, the picture they were seen in, where, when it was given). The keepsake has the gallery's names too, and leaves out whoever is to be forgotten."""
        source = next((f for f in self.history if store and store.frame is not None and np.shares_memory(f.frame, store.frame)), None)
        return tuple((p.name, source, p.box, p.given_at) for p in store.here(now) if p.name and p.seen == store.looked_at) if source else ()

    def offer(self, frame, sequence, received, exposure, publish):
        try:
            self.prepare(frame, sequence, received, exposure, publish)
        except Exception as exc:
            self.counts["unavailable"] += 1
            if self.counts["unavailable"] == 1:
                LOG.warning("Voice marks unavailable (%s)", type(exc).__name__)

    def prepare(self, frame, sequence, received, exposure, publish):
        scope, awake = self.now(), self.host.runtime.snapshot.state == "engaged"
        if not awake or scope != self.scope:  # nothing is kept of a talk that is over, or of what is to be forgotten
            self.clear()
            self.scope = scope
        if not awake:
            return
        body = self.host.body_policy.stream
        who = body.stream.main.about if body.lent is None and not body.been_away and body.looked else ""
        self.targets.append((received, who))
        at, pose = exposure
        if pose is None or len(pose) != 9 or not all(map(math.isfinite, pose)):
            return
        target = next((t for when, t in reversed(self.targets) if 0 <= at - when <= .2), "")
        before = next((s for s in self.history if at - s.at <= .45), None)
        if before and any(abs(a - b) > d for a, b, d in zip(pose, before.pose, MOVED, strict=True)):
            self.moved = at
        self.history.append(Sample(scope, sequence, received, at, tuple(pose), frame, target if target == who else ""))
        if not publish or received < self.clean_until:
            return
        self.counts["selected"] += 1
        store = getattr(self.host, "keepsake", None)
        camera = self.camera if self.camera and frame.shape[:2] == (self.camera.height, self.camera.width) else None
        sight = body.eyes.picture if body.eyes and not body.eyes.fault else (0, 0., 0., ())
        speech = " ".join(self.host.body_policy.lookout.views.said.values())
        shown = not self.mode.endswith("motion") or at - self.moved < STAYS_S
        self.submit(self.pending, (tuple(self.history), camera, sight, self.known(store, received), things(store, at, pose, camera), speech, shown))

    def run(self):
        while (work := self.pending.get()) is not None:
            try:
                self.draw(*work)
            except Exception as exc:
                self.counts["errors"] += 1
                if self.counts["errors"] == 1:
                    LOG.warning("Voice marks failed (%s)", type(exc).__name__, exc_info=True)

    def pose(self):
        """The little figure. All of it in this one thread, which owns its graphics."""
        figure = None
        try:
            from loopy.perception.figure import Figure
            figure = Figure(self.mode.startswith("front"))
            figure.draw((0.,) * 9)
            while (work := self.posed.get()) is not None:
                self.compose(figure, *work)
                self.asked = None
        except Exception as exc:
            self.failure = f"{type(exc).__name__}: {str(exc)[:100]}"
            LOG.warning("GPT-Live camera using the line without a figure (%s)", self.failure)
        finally:
            if figure:
                figure.close()

    def compose(self, figure, s, picture, info):
        self.figured = s, both(picture.figure(figure.draw(s.pose))), dict(info, figure=True)

    def draw(self, history, camera, sight, known, objects, speech, shown):
        s = history[-1]
        # A late face match must not cost the voice its posture. Once published, neither size is touched again.
        before = [box for p in sight[3] for box in (p.head, *p.hands) if box]
        picture = Picture(s.frame, before)
        n, (place, until) = len(picture.boxes), self.place
        found = picture.line(s.pose, place if s.at < until else 0)
        if found not in (place, None):
            self.place = found, s.at + AWAY_S
        ticks = bool(camera and picture.free((0, 0, picture.w, round(picture.h * .065))))
        if ticks:
            ruler(picture.image, camera)
        info = dict(exposure=s.at, line=found is not None, labels=[], figure=False, ruler=ticks)
        if known or sight[3]:
            self.ready = s, both(picture.image), info
            picture.image = picture.image.copy()
        people, protected = faces(history, sight, known, self.whose)
        self.counts["names_suppressed"] += int(bool(known) and not any(p.name for p in people))
        marks = chosen([*people, *objects], speech)
        picture.boxes = picture.boxes[n:]  # where they are now, and no more where they were
        picture.protect(protected or before)
        picture.protect(m.box or (m.x - .04, m.y - .05, m.x + .04, m.y + .05) for m in objects if m.x is not None)
        drawn = [m for m in marks if picture.mark(m)]
        self.counts["suppressed"] += len(marks) - len(drawn) + int(found is None)
        info = dict(info, labels=[safe(m.name) for m in drawn], followed=any(m.kind == "follow" for m in drawn))
        self.ready = s, both(picture.image), info
        if shown and self.mode != "line" and not self.failure:
            if picture.corner() is None:
                self.counts["corner_busy"] += 1
                return
            if self.asked is None:
                self.asked = s.received
            self.submit(self.posed, (s, picture, info))

    def take(self, frame, clean, glance):
        result, figured = self.ready, self.figured
        if result and figured and figured[0] is result[0]:
            result = figured
        if frame is not self.host.hub.latest_video or frame.context:
            reason = "look" if frame.context and frame.context != "card" else "card"
        elif self.host.clock() < self.clean_until:
            reason = "reading"
        elif not result or result[0].sequence != frame.source_sequence or result[0].received != frame.captured_at:
            reason = "no matching exposure"
        elif result[0].scope != self.now():
            reason = "stale"
        elif result[1][glance].shape != clean.shape:
            reason = "size"
        else:
            return result[1][glance], result[2]
        return clean, dict(clean=reason)

    def sent(self, frame, details):
        self.counts["submitted"] += 1
        details = details or {"clean": "track bypassed marks"}
        self.counts["clean" if "clean" in details else "composited"] += 1
        self.counts["line"] += int(details.get("line", False))
        self.counts["figure"] += int(details.get("figure", False))
        self.last = dict(details, labels=len(details.get("labels", ())), sequence=frame.sequence, source=frame.source_sequence)
        if not self.counts["submitted"] % 20 and self.counts["line"] == self.previous_lines:
            LOG.warning("GPT-Live has received no posture line in the last 20 frames")
        if self.counts["submitted"] == 1 or self.counts["submitted"] % 20 == 0:
            LOG.info("GPT-Live camera: %s", self.status())
            self.previous_lines = self.counts["line"]

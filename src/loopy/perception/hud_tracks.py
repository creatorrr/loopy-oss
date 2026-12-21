"""Bounded, observe-only box tracking. Owned by one perception worker thread."""
from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from loopy.perception.hud import Track, label
from loopy.perception.track import FrameRing, small_gray


def overlap(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union else 0.


def advance_box(previous, current, box):
    """Track the whole box with verified feature flow; abstain on bad support."""
    h, w = previous.shape
    x0, y0, x1, y1 = (int(v*s) for v, s in zip(box, (w, h, w, h), strict=True))
    mask = np.zeros_like(previous)
    mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 255
    points = cv2.goodFeaturesToTrack(previous, 48, .015, 4, mask=mask)
    if points is None or len(points) < 6:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None:
        return None
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    if back is None:
        return None
    keep = (status.ravel() != 0) & (back_status.ravel() != 0) & (np.linalg.norm(points-back, axis=2).ravel() < 1.5)
    if np.count_nonzero(keep) < 6 or np.mean(keep) < .6:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(points[keep], moved[keep], method=cv2.RANSAC,
                                                    ransacReprojThreshold=2)
    if transform is None or inliers is None or np.mean(inliers) < .7:
        return None
    scale = np.linalg.norm(transform[0, :2])
    if not .8 <= scale <= 1.25:
        return None
    corners = np.array([[x0,y0,1], [x1,y0,1], [x1,y1,1], [x0,y1,1]], dtype=float) @ transform.T
    result = (corners[:,0].min()/w, corners[:,1].min()/h, corners[:,0].max()/w, corners[:,1].max()/h)
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in result):
        return None
    return tuple(float(v) for v in result)


def project_detections(detections, frames):
    """Pure catch-up over immutable frames; heavy FIBO work runs off renderer."""
    projected = []
    for detection in detections[:8]:
        box = detection.box
        for old, new in zip(frames, frames[1:], strict=False):
            box = advance_box(old[2], new[2], box) if new[0]-old[0] <= .45 else None
            if box is None:
                break
        if box is not None:
            projected.append(replace(detection, box=box))
    return tuple(projected)


class BoxTracks:
    MAX_TRACKS = 8

    def __init__(self):
        self.ring = FrameRing(seconds=8, max_frames=160)
        self.tracks: dict[str, Track] = {}
        self.origins: dict[str, str] = {}
        self.counter = 0
        self.seen = {}
        self.history = {}  # immutable snapshots keyed by capture sequence

    def clear(self):
        self.ring.clear()
        self.tracks.clear()
        self.origins.clear()
        self.history.clear()
        self.seen.clear()

    def _drop(self, ident):
        self.tracks.pop(ident, None)
        self.origins.pop(ident, None)

    def step(self, frame, at, sequence):
        gray = small_gray(frame)
        gray.flags.writeable = False
        previous = self.ring.newest
        if previous is not None and sequence <= previous[1]:
            return
        for ident, track in list(self.tracks.items()):
            lifetime = 1.5 if self.origins[ident] == 'face' else 8.
            if previous is None or at-previous[0] > .45 or at-track.observed_at > lifetime:
                self._drop(ident)
                continue
            if track.identity_at is not None and at - track.identity_at > 5:
                track = replace(track, identity=None, identity_at=None, identity_confidence=None)
            box = advance_box(previous[2], gray, track.detection.box)
            if box is None:
                self._drop(ident)
            else:
                self.tracks[ident] = replace(track, detection=replace(track.detection, box=box))
        self.ring.push(at, sequence, gray)
        self._snapshot()

    def _snapshot(self):
        if self.ring.newest is None:
            return
        at, sequence, _ = self.ring.newest
        self.history[sequence] = (at, tuple(self.tracks.values()))
        while len(self.history) > 160:
            del self.history[next(iter(self.history))]

    def detections(self, detections, at, sequence, origin, observed_at=None):
        """Propagate results from their exact frame, never nearest arbitrary time."""
        if sequence <= self.seen.get(origin, -1):
            return
        index = self.ring.nearest(at)
        if index is None:
            return
        frames = self.ring.since(index)
        if not frames or frames[0][1] != sequence:
            return
        self.seen[origin] = sequence
        if frames[-1][0] - at > (1.5 if origin == 'face' else 8):
            return
        observed_at = at if observed_at is None else observed_at
        if frames[-1][0] - observed_at > (1.5 if origin == 'face' else 8):
            return
        projected = project_detections(detections, frames)
        candidates = {i: [ident for ident, track in self.tracks.items()
                          if self.origins[ident] == origin and track.detection.name == d.name
                          and track.detection.kind == d.kind and overlap(track.detection.box, d.box) >= .2]
                      for i, d in enumerate(projected)}
        # Many-to-one or one-to-many associations invalidate identity, not just its display.
        ambiguous = {ident for matches in candidates.values() for ident in matches
                     if len(matches) != 1 or sum(ident in m for m in candidates.values()) != 1}
        for ident in ambiguous:
            self._drop(ident)
        matched = set()
        for i, detection in enumerate(projected):
            matches = [ident for ident in candidates[i] if ident not in ambiguous]
            if matches:
                ident = matches[0]
                old = self.tracks[ident]
                # A changed object label is a new object, not a stable semantic identity.
                self.tracks[ident] = replace(old, detection=detection, observed_at=observed_at)
            else:
                if len(self.tracks) >= self.MAX_TRACKS:
                    if origin != 'face':
                        continue
                    victim = next((key for key in self.tracks if self.origins[key] != 'face'), None)
                    if victim is None:
                        continue
                    self._drop(victim)
                self.counter += 1
                ident = f'{"P" if detection.kind == "person" else "O"}{self.counter}'
                self.tracks[ident] = Track(ident, detection, observed_at, source=origin)
                self.origins[ident] = origin
            matched.add(ident)
        if origin == 'face':
            # A completed detector result is fresh negative evidence too.
            for ident in list(self.tracks):
                if self.origins[ident] == 'face' and ident not in matched:
                    self._drop(ident)
        self._snapshot()

    def identify(self, ident, result, expected_sequence):
        track = self.tracks.get(ident)
        if (track is None or result.sequence != expected_sequence
                or result.label in ('unknown', 'unclear') or not math.isfinite(result.confidence)
                or not .7 <= result.confidence <= 1):
            if track is not None:
                self.tracks[ident] = replace(track, identity=None, identity_at=None, identity_confidence=None)
            self._snapshot()
            return False
        # A known name cannot belong to two concurrently visible tracks.
        duplicates = [key for key, t in self.tracks.items() if key != ident and t.identity == result.label]
        if duplicates:
            for key in [ident, *duplicates]:
                self.tracks[key] = replace(self.tracks[key], identity=None, identity_at=None, identity_confidence=None)
            self._snapshot()
            return False
        self.tracks[ident] = replace(track, identity=label(result.label), identity_at=result.received_at,
                                     identity_confidence=result.confidence)
        self._snapshot()
        return True

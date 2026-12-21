"""Observe-only local identity trial. No speaker claims or familiarity updates.

Enrollment is explicitly supplied outside Git. Ordinary query pixels are held
in RAM only; reports contain labels, gallery versions, timings and sequence IDs.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from loopy.motion.motion import FrameSnapshot
from loopy.perception.attention import Candidate, Observation


@dataclass(frozen=True, slots=True)
class Reference:
    person: str
    ident: str
    jpeg: bytes


@dataclass(frozen=True, slots=True)
class Identity:
    label: str  # enrolled ID / unknown / unclear
    confidence: float
    sequence: int
    received_at: float
    completed_at: float
    gallery_version: str
    latency: float
    prefix_reused_tokens: int = 0


def face_jpeg(frame):
    """Bound visual tokens across a multiview gallery, preserving aspect ratio."""
    if frame is None or frame.size == 0 or frame.shape[0]*frame.shape[1] > 16_000_000:
        raise ValueError("Invalid face image")
    height, width = frame.shape[:2]
    scale = min(1., 256/max(width, height))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width*scale)), max(1, round(height*scale))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Image encoding failed")
    return encoded.tobytes()


class Gallery:
    def __init__(self, refs: tuple[Reference, ...]):
        if not refs or len(refs) > 15 or len({r.ident for r in refs}) != len(refs) or any(r.ident == "QUERY" for r in refs):
            raise ValueError("Use 1 to 15 uniquely identified reference images")
        if any(not r.jpeg or not r.person or r.person in ("unknown", "unclear") for r in refs):
            raise ValueError("Invalid enrollment")
        if len({r.person for r in refs}) > 24:
            raise ValueError("Too many identities")
        self.refs = refs
        self.people = tuple(sorted({r.person for r in refs}))
        self.version = hashlib.sha256(b"".join(r.person.encode()+b"\0"+r.ident.encode()+r.jpeg for r in refs)).hexdigest()[:16]
        self.questions = {"identity": {"type": "choice", "instructions":
            "Compare the QUERY face to the labeled reference faces. Identify the same person across pose, clothing and background. "
            "Use unknown for a clearly visible different person, unclear for insufficient or ambiguous visual evidence. Never guess.",
            "criteria": list(self.people)+["unknown", "unclear"]}}

    @classmethod
    def load(cls, manifest: Path, *, repo: Path):
        manifest, repo = manifest.resolve(), repo.resolve()
        def in_checkout(path):
            return path.is_relative_to(repo) or any((parent/".git").exists() for parent in path.parents)

        if in_checkout(manifest):
            raise ValueError("Enrollment must live outside the Git checkout")
        values = json.loads(manifest.read_text())
        refs = []
        for value in values:
            path = (manifest.parent/value["path"]).resolve()
            if in_checkout(path) or path.stat().st_size > 2_000_000:
                raise ValueError("Enrollment image location/size rejected")
            import numpy as np
            frame = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            refs.append(Reference(value["person"], value["id"], face_jpeg(frame)))
        return cls(tuple(refs))

    def images(self, query: bytes):
        return [{"id": r.ident, "data": base64.b64encode(r.jpeg).decode()} for r in self.refs] + [
            {"id": "QUERY", "data": base64.b64encode(query).decode()}]


def crop(snapshot: FrameSnapshot, observation: Observation, index: int) -> bytes | None:
    if snapshot.sequence != observation.sequence or snapshot.received_at != observation.received_at:
        return None
    if not 0 <= index < len(observation.candidates):
        return None
    box = observation.candidates[index]
    h, w = snapshot.frame.shape[:2]
    x0, y0 = max(0, int(box.x*w)), max(0, int(box.y*h))
    x1, y1 = min(w, math.ceil((box.x+box.width)*w)), min(h, math.ceil((box.y+box.height)*h))
    if x1-x0 < 24 or y1-y0 < 24:
        return None
    return face_jpeg(snapshot.frame[y0:y1, x0:x1])


class IdentityReader:
    def __init__(self, reads, gallery, *, clock=time.monotonic):
        self.reads, self.gallery, self.clock = reads, gallery, clock

    async def identify(self, query: bytes, *, sequence: int, received_at: float):
        start = self.clock()
        state = {"references": [{"id": r.ident, "person": r.person} for r in self.gallery.refs],
                 "query_image": "QUERY", "gallery_version": self.gallery.version}
        response = await self.reads.ask(state, self.gallery.questions, context="Observe face identity only. Do not infer who is speaking.",
                                        images=self.gallery.images(query))
        label, confidence, prefix = "unclear", 0., 0
        try:
            answer = response["answers"]["identity"]
            confidence = float(answer["_read"]["confidence"])
            candidate = answer["choice"]
            if math.isfinite(confidence) and .7 <= confidence <= 1 and candidate in (*self.gallery.people, "unknown", "unclear"):
                label = candidate
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                confidence = 0.
            prefix = int(response.get("cache", {}).get("prefix_reused_tokens", 0))
        except (TypeError, KeyError, ValueError):
            confidence = 0.
        end = self.clock()
        return Identity(label, confidence, sequence, received_at, end, self.gallery.version, end-start, prefix)


class Association:
    """Keep identity only through unique spatial associations. Miss != stranger."""
    def __init__(self, grace=1.5):
        self.grace = grace
        self.last: tuple[Candidate, Identity] | None = None
        self.seen_at = -math.inf

    def update(self, candidates, now):
        if self.last is None:
            return None
        previous, identity = self.last
        matches = [c for c in candidates if previous.matches(c)]
        if len(matches) > 1 or (candidates and len(matches) != 1) or now-self.seen_at > self.grace:
            self.last = None
            return None
        if len(matches) == 1:
            self.last = (matches[0], identity)
            self.seen_at = now
        return identity

    def accept(self, box, identity, *, current_sequence, now):
        if identity.sequence != current_sequence or identity.label in ("unknown", "unclear"):
            self.last = None
            return False
        self.last, self.seen_at = (box, identity), now
        return True


class IdentityTrial:
    """Latest matched face query, observe-only and awake-only, never a camera reader."""
    def __init__(self, tracker, motion, runtime, reader, *, trace, interval=2., clock=time.monotonic):
        self.tracker, self.motion, self.runtime = tracker, motion, runtime
        self.reader, self.trace, self.interval, self.clock = reader, trace, interval, clock
        self.latest = None

    async def run(self):
        import asyncio
        from dataclasses import asdict

        from loopy.runtime.runtime import State
        last_sequence = observed_sequence = -1
        pending = None
        scope = None
        track_box = None
        track_seen = -math.inf
        track_version = requested_version = 0
        next_read = -math.inf
        try:
            while True:
                now = self.clock()
                observation = self.motion.observation
                if observation is not None and observation.sequence != observed_sequence:
                    observed_sequence = observation.sequence
                    boxes = observation.candidates
                    if len(boxes) > 1 or (len(boxes) == 1 and track_box is not None and not track_box.matches(boxes[0])):
                        track_version += 1
                        self.latest = None
                        track_box = None
                    if len(boxes) == 1:
                        if track_box is None:
                            track_version += 1
                        track_box, track_seen = boxes[0], observation.received_at
                if now-track_seen > 1.5 and track_box is not None:
                    track_box = None
                    track_version += 1
                    self.latest = None
                if pending is not None:
                    if not self.runtime.is_current(scope) or requested_version != track_version:
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)
                        pending = None
                        self.latest = None
                    elif pending.done():
                        try:
                            result = pending.result()
                        except Exception:
                            self.trace.emit("identity_unavailable", at=now)
                            self.latest = None
                        else:
                            self.latest = result if track_box is not None else None
                            self.trace.emit("identity", **asdict(result), track_version=track_version,
                                            evidence_level="unaccepted_observation")
                        pending = None
                if self.runtime.snapshot.state != State.ENGAGED:
                    self.latest = None
                    track_box = None
                    await asyncio.sleep(.1)
                    continue
                if pending is None and now >= next_read:
                    snapshot = self.tracker.get_snapshot(detected=True)
                    if (snapshot is not None and observation is not None and snapshot.sequence != last_sequence
                            and len(observation.candidates) == 1):
                        query = crop(snapshot, observation, 0)
                        if query is not None:
                            # Only consume a sequence after provenance matches.
                            last_sequence = snapshot.sequence
                            next_read = now + self.interval
                            scope = self.runtime.snapshot.scope
                            requested_version = track_version
                            pending = asyncio.create_task(self.reader.identify(query, sequence=snapshot.sequence,
                                                                                received_at=snapshot.received_at))
                await asyncio.sleep(.1)
        finally:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            await self.reader.reads.close()
            self.trace.save()

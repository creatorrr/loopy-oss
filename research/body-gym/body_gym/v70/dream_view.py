"""A room of pictures for the lookout of an evening: it looks around and searches with them, and else gets one a second."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import cv2

from loopy.contracts.observations import PoseObservation
from loopy.motion.expression import FIELDS
from loopy.motion.look_around import Sweep
from loopy.runtime.lookout import Lookout


class View:
    LAG_S = .36

    def __init__(self, house):
        from tests.test_look_around import Room

        self.p, self.room = house, Room(drum=(-60, 8), cup=(20, 5), keys=(75, 0))
        house.policy.camera_lag = SimpleNamespace(value=self.LAG_S, fit_r2=1.)
        house.policy.measured_poses.clear()
        self.lookout = house.policy.lookout = Lookout(house.host, house.policy)

    async def run(self):
        p, w, number, published = self.p, self.p.world, 0, -1.
        while True:
            looks = isinstance(p.body.run, Sweep) or p.body.lent is not None
            await asyncio.sleep(1 / 15 if looks else 1.)
            now = w.now
            p.policy.note_pose(now)
            if not p.policy.ready() or w.now - w.trail[0][0] < 1:
                continue
            at, before = w.posed(now - self.LAG_S), w.posed(now - self.LAG_S - .04)
            frame = self.room.picture(at, 25 * (at[2] - before[2]))
            number += 1
            self.lookout.offer_frame(frame, received_at=now, sequence=number)
            if now - published >= .5:
                published = now
                p.host.hub.publish_video(cv2.imencode(".jpg", frame)[1].tobytes(), captured_at=now, source_size=(frame.shape[1], frame.shape[0]),
                                         pose=PoseObservation(tuple(getattr(p.motion.pose, f) for f in FIELDS), now, "commanded_target"))
            seen = p.host.hub.voice_snapshot()
            if seen is not None:
                self.lookout.shown(seen)

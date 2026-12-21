"""Independent 8 Hz hand observations delivered to the next body decision."""

import asyncio
import logging
import os
import struct
import sys
from pathlib import Path

import cv2

from loopy.perception.attention import CHECKOUT_ROOT


class TimedWaveReader:
    def __init__(self, path):
        self.path = path
        self.process = self.task = None
        self.generation = self.exposures = self.landmark_windows = self.greetings = (
            self.delivered
        ) = 0
        self.last_score = -24.0
        self.last_cue_outcome = None
        self.reset()

    def reset(self):
        self.generation += 1
        self.start_stamp = self.pending = None
        self.waiting_stamp = None
        self.last_tick = -1

    async def start(self):
        python = os.environ.get(
            "REACHY_FACE_PYTHON", str(CHECKOUT_ROOT / ".venv-face/bin/python")
        )
        body_python = Path(
            os.environ.get(
                "LOOPY_BODY_PYTHON", Path.home() / "loopy-body-gym/env/bin/python"
            )
        )
        packages = (
            body_python.parent.parent
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        module = (
            CHECKOUT_ROOT
            / "research/body-gym/experiments/social_mirroring/live_timed_wave.py"
        )
        self.process = await asyncio.create_subprocess_exec(
            python,
            "-I",
            "-u",
            module,
            self.path,
            packages,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        if await asyncio.wait_for(self.process.stdout.readline(), 35) != b"READY\n":
            raise RuntimeError("timed wave reader failed to load")

    def offer(self, frame, stamp):
        if self.process is None or self.process.returncode is not None:
            return
        if self.start_stamp is None:
            self.start_stamp = stamp
        tick = int((stamp - self.start_stamp) * 8)
        if tick <= self.last_tick or (self.task is not None and not self.task.done()):
            return
        self.last_tick = tick
        self.task = asyncio.create_task(
            self._sample(frame, stamp, tick, self.generation)
        )

    async def _sample(self, frame, stamp, tick, generation):
        import json

        try:
            thumb = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                return
            self.process.stdin.write(
                struct.pack("<III", generation, tick, len(jpg)) + jpg.tobytes()
            )
            await self.process.stdin.drain()
            result = await asyncio.wait_for(self.process.stdout.readline(), 2.0)
            score, event, hand = json.loads(result)
            if self.generation == generation:
                self.last_score = score
                self.exposures += 1
                self.landmark_windows += int(hand)
                if event:
                    self.pending = stamp
                    self.greetings += 1
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            logging.getLogger(__name__).warning(
                "Timed wave observation unavailable: %s", exc
            )
            # A late result must never be consumed as the following request.
            if self.process and self.process.returncode is None:
                self.process.kill()

    async def observe(self, observation):
        stamp = self.pending
        if stamp is None:
            return None
        at = observation["exposure"][-1]
        if at < stamp:
            return None
        age = observation["time"][0] - stamp
        if age > (1.20 if self.waiting_stamp == stamp else .55):
            self.pending = None
            self.last_cue_outcome = "expired"
            return None
        if (
            any(observation.get(k) for k in ("system2_directed", "playback_turn", "joy_onset", "mirroring_face_tilt"))
            or "room_onset_age" in observation
            or all(observation.get("sound_direction", (0, 0))[:2])
        ):
            self.pending = None
            self.last_cue_outcome = "yielded"
            return None
        if observation.get("remaining", [0.])[0] > .06 and not observation.get("wave_may_interrupt"):
            if observation.get("wave_plan_owner") == "hand_wave":
                self.pending = None
                self.last_cue_outcome = "already_waving"
            else:
                self.waiting_stamp = stamp
                self.last_cue_outcome = "waiting_for_owner"
            return None
        self.pending = None
        self.delivered += 1
        self.last_cue_outcome = "delivered"
        return at

    def status(self):
        return dict(
            reader="v57",
            exposures=self.exposures,
            landmark_windows=self.landmark_windows,
            score=self.last_score,
            greetings=self.greetings,
            delivered=self.delivered,
            last_cue_outcome=self.last_cue_outcome,
        )

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        if self.process is not None and self.process.returncode is None:
            self.process.terminate()
            await self.process.wait()

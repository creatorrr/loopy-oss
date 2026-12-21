#!/usr/bin/env python3
"""Synthetic end-to-end Loopy rehearsal: no credentials, internet or robot.

Exercises the real host, Gemini protocol adapter, audio/resamplers, motion writer
and Unix sidechannel. All sensor data, motor targets and cloud events stay local.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import tempfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopy.devices.audio import AudioBridge  # noqa: E402
from loopy.motion.motion import Motion  # noqa: E402
from loopy.operator.sidechannel import Sidechannel, request  # noqa: E402
from loopy.providers.gemini_runtime import GeminiConfig, GeminiProvider  # noqa: E402
from loopy.runtime.app import serve  # noqa: E402
from loopy.runtime.host import LoopyHost, runtime_tools  # noqa: E402
from loopy.runtime.runtime import State  # noqa: E402


class SimulatedMedia:
    def __init__(self):
        self.input = deque(maxlen=16)
        self.audio = SimpleNamespace(clear_player=self.clear)
        self.played = self.clears = 0

    def clear(self):
        self.clears += 1

    def get_input_audio_samplerate(self):
        return 16000

    def get_output_audio_samplerate(self):
        return 16000

    def get_audio_sample(self):
        return self.input.popleft() if self.input else None

    def push_audio_sample(self, sample):
        self.played += sample.size

    async def sample_source(self):
        while True:
            self.input.append(np.zeros(320, dtype=np.float32))
            await asyncio.sleep(.02)


class SimulatedRobot:
    def __init__(self):
        self.writes = 0
        self.writers = set()

    def set_target(self, **target):
        self.writers.add(asyncio.current_task().get_name())
        assert np.all(np.isfinite(target["head"]))
        self.writes += 1


class SimulatedSocket:
    def __init__(self):
        self.incoming = asyncio.Queue(64)
        self.sent = deque(maxlen=4096)
        self.closed = False
        self.push({"setupComplete": {}})

    def push(self, event):
        self.incoming.put_nowait(json.dumps(event))

    async def send(self, raw):
        if self.closed:
            raise RuntimeError("Closed synthetic socket")
        self.sent.append(json.loads(raw))

    async def recv(self):
        return await self.incoming.get()

    async def close(self):
        self.closed = True


async def until(predicate, timeout=8):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(.01)


async def simulate(*, report=True, behavior=False):
    from loopy.behavior.behavior import Act, Interpretation

    class SyntheticReads:
        async def interpret(self, evidence):
            await asyncio.sleep(.04)
            return Interpretation(evidence, Act.QUESTION, True, .95, asyncio.get_running_loop().time())

        async def close(self):
            pass

    sockets = []
    checks = []
    def checked(label):
        checks.append(label)
        if report:
            print(json.dumps({"passed": label}), flush=True)

    def factory(host):
        socket = SimulatedSocket()
        assert all(prior.closed for prior in sockets), "Two live owners overlapped"
        sockets.append(socket)
        async def opener():
            await asyncio.sleep(.05)
            return socket
        return GeminiProvider(host.runtime, host.outputs, host.hub, opener,
                              config=GeminiConfig(input_queue_seconds=.1),
                              capabilities=lambda: host.capabilities,
                              on_tool=host.on_tool, extra_tools=runtime_tools(False),
                              on_observation=host.observe_provider)

    media, robot = SimulatedMedia(), SimulatedRobot()
    motion = Motion(track=False, libraries={})
    audio = AudioBridge(media, motion, playback_lead_ms=1600)
    host = LoopyHost(audio, motion, factory,
                     behavior_options={"mode": "on", "reads": SyntheticReads()} if behavior else None)
    stop = asyncio.Event()
    with tempfile.TemporaryDirectory(prefix="loopy-rehearsal-") as directory:
        path = Path(directory) / "control.sock"
        sidechannel = Sidechannel(path, host.handle)
        app = asyncio.create_task(serve(host, sidechannel, {
            "sample-source": media.sample_source, "microphone": audio.capture,
            "speaker": audio.playback, "motor-writer": lambda: motion.run(robot),
            "output-watch": host.outputs.watch}, stop=stop), name="synthetic-app")
        counter = 0
        async def command(name, **args):
            nonlocal counter
            counter += 1
            return await request(path, {"id": f"simulation-{counter}", "command": name,
                                       **({"expected_epoch": host.runtime.snapshot.scope.epoch}
                                          if name != "status" else {}), **args})
        try:
            await until(path.exists)
            assert (await command("status"))["state"] == "asleep"
            assert not sockets
            checked("status has no cloud side effects; explicit sleep policy")
            assert (await command("wake"))["accepted"]
            await until(lambda: host.runtime.snapshot.state == State.ENGAGED)
            await until(lambda: host.outputs.motion_ready)
            await until(lambda: any("audio" in m.get("realtimeInput", {}) for m in sockets[0].sent))
            assert audio.capture_listener == host.capture and audio.incoming.empty()
            checked("wake, body readiness and single microphone fanout")

            if behavior:
                sockets[0].push({"serverContent": {"inputTranscription": {"text": "Loopy, why "}}})
                await asyncio.sleep(.1)
                assert not any(e.get("state") == "started" for e in host.behavior.trace.events)
                sockets[0].push({"serverContent": {"inputTranscription": {
                    "text": "does rain fall?", "finished": True}}})
                await until(lambda: any(e.get("state") == "emitted" for e in host.behavior.trace.events))
                checked("provisional transcript waits; confirmed local read reaches sole SDK writer")
                await asyncio.sleep(1.8)

            import cv2
            ok, frame = cv2.imencode('.jpg', np.zeros((8, 8, 3), dtype=np.uint8))
            assert ok
            host.hub.publish_video(frame.tobytes())
            await until(lambda: host.provider.metrics["video_frames"] > 0)
            socket = sockets[0]
            socket.push({"toolCall": {"functionCalls": [{"id": "view-once", "name": "move_view",
                                                         "args": {"horizontal": 10, "vertical": 0}}]}})
            await until(lambda: host.provider.metrics["motion_requests"] == 1)
            socket.push({"toolCallCancellation": {"ids": ["view-once"]}})
            await until(lambda: host.provider.metrics["tool_cancellations"] == 1)
            assert all(item.effect.id != "view-once" for item in tuple(motion.intents._queue))
            checked("vision delivery and accepted view cancellation")

            pcm = np.full(480 * 8, 7000, dtype="<i2").tobytes()
            socket.push({"serverContent": {"modelTurn": {"parts": [{"inlineData": {
                "mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(pcm).decode()}}]}}})
            await until(lambda: media.played > 0)
            socket.push({"serverContent": {"interrupted": True}})
            await until(lambda: host.provider.metrics["interruptions"] == 1)
            assert (await command("task", task_id="lookup", prompt="old"))["reason"] == "background_unavailable"
            checked("interrupt flushes speech; research needs the chord coordinator")

            host.hub.withdraw_camera("synthetic_loss")
            assert not host.provider.capabilities.camera
            assert host.runtime.snapshot.state == State.ENGAGED
            socket.push({"goAway": {"timeLeft": "30s"}})
            await until(lambda: len(sockets) == 2 and host.runtime.snapshot.state == State.ENGAGED)
            assert sockets[0].closed and not sockets[1].closed
            checked("camera loss preserves voice; rollover closes prior owner first")

            assert (await command("sleep"))["accepted"]
            await until(lambda: host.runtime.snapshot.state == State.ASLEEP)
            assert all(s.closed for s in sockets)
            assert host.runtime.snapshot.resources_closed
            assert robot.writers == {"motor-writer"}
            checked("explicit sleep closes cloud; exactly one motor writer")
        finally:
            stop.set()
            await app
            audio.close()
    return {"checks": checks, "sessions": len(sockets), "motor_writers": sorted(robot.writers),
            "simulated_targets": robot.writes, "synthetic_playback_samples": media.played,
            "cloud_closed": host.runtime.snapshot.resources_closed,
            "behavior_exercised": behavior,
            "behavior_events": list(host.behavior.trace.events) if behavior else [],
            "hardware_tested": False, "acoustics_tested": False, "wake_model_tested": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--behavior", action="store_true", help="Include deterministic synthetic local reads")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = asyncio.run(simulate(behavior=args.behavior))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))

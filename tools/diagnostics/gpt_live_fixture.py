"""File-backed Mac simulator rehearsal with a scripted loopback WebRTC peer."""
import argparse
import asyncio
import gzip
import json
import shutil
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from scipy import signal

from loopy.devices.sim_audio import SimAudio
from loopy.devices.sim_room import SimRoomCamera
from loopy.providers.gpt_media import LivePeer, MicrophoneTrack
from loopy.runtime import app

COMMAND = "Loopy, nod twice while saying yes."
ANSWER = "The book club meets Tuesday at seven PM."


class FixturePeer(LivePeer):
    """Negotiate actual Opus, H.264 and SCTP over local ICE candidates."""
    def __init__(self, _key, clips):
        local = RTCConfiguration(iceServers=[])
        super().__init__("")
        self.remote = RTCPeerConnection(local)
        self.clip = bytearray()
        self.clips = clips
        self.offered_answer = None
        self.media = {"audio": 0, "video": 0}
        self.command_start = None
        self.command_audio_s = 0.
        self.readers = []
        self.color = None
        self.serial = 0
        self.origin = time.monotonic()

    def emit(self, kind, **kwargs):
        self.serial += 1
        self.remote_channel.send(json.dumps(dict(type="session."+kind, event_id=str(self.serial), **kwargs)))

    def caption(self, role, text):
        end = round((time.monotonic() - self.origin)*1000)
        self.emit(role+"_transcript.delta", delta=text, start_ms=max(0, end-300), end_ms=end)
        return end

    def reply(self, text):
        self.caption("output", text)
        self.clip.extend(self.clips[text])

    def pull(self, count):
        data = bytes(self.clip[:count])
        del self.clip[:count]
        return data

    async def consume(self, track):
        try:
            while True:
                frame = await track.recv()
                self.media[track.kind] += 1
                if track.kind == "video":
                    pixels = frame.to_ndarray(format="bgr24")
                    patch = pixels[5:20, 5:20].mean(axis=(0, 1))
                    self.color = "blue" if patch[0] > patch[2] + 60 else "red" if patch[2] > patch[0] + 60 else None
                if track.kind == "audio":
                    if self.command_start is None and np.max(np.abs(frame.to_ndarray().astype(float))) > 500:
                        self.command_start = time.monotonic()
                    if self.command_start is not None:
                        self.command_audio_s += frame.samples / frame.sample_rate
        except MediaStreamError:
            return

    async def exchange(self, session, sdp):
        @self.remote.on("track")
        def track(incoming):
            self.readers.append(asyncio.create_task(self.consume(incoming)))

        @self.remote.on("datachannel")
        def opened(channel):
            self.remote_channel = channel
            self.emit("started", session=session)

            @channel.on("message")
            def message(raw):
                value = json.loads(raw)
                if value["type"].startswith("response."):
                    return
                self.emit(value["type"].removeprefix("session.")+"ed", client_event_id=value["event_id"])
                if value["type"] == "session.commentary.append" and ANSWER in value["content"]:
                    self.offered_answer = time.monotonic()
                    self.reply(ANSWER)

        await self.remote.setRemoteDescription(RTCSessionDescription(sdp, "offer"))
        self.remote.addTrack(MicrophoneTrack(self.pull))
        await self.remote.setLocalDescription(await self.remote.createAnswer())
        return self.remote.localDescription.sdp

    async def close(self):
        try:
            await super().close()
        finally:
            await self.remote.close()
            for reader in self.readers:
                reader.cancel()
            await asyncio.gather(*self.readers, return_exceptions=True)


async def until(condition, timeout=10):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(.025)


def match_playback(packets, reference):
    """Find the known complete spoken waveform in actual 24 kHz speaker samples."""
    ref = signal.resample_poly(np.frombuffer(reference, "<i2").astype(float), 3, 2)
    voiced = np.flatnonzero(abs(ref) > 100)
    ref = ref[voiced[0]:voiced[-1]+1]
    if not packets:
        return None
    samples = np.concatenate([x for _, x in packets])
    if len(samples) < len(ref):
        return None
    correlation = signal.correlate(samples, ref, mode="valid", method="fft")
    index = int(correlation.argmax())
    denom = np.linalg.norm(ref) * np.linalg.norm(samples[index:index+len(ref)])
    score = float(correlation[index] / denom) if denom else 0.
    if score < .80:
        return None
    for onset, chunk in packets:
        if index < len(chunk):
            return onset + index / 24000, score, len(ref) / 24000
        index -= len(chunk)


async def exercise(host, root, peer_factory, report, scene, packets):
    await until(lambda: host.coordination.policy.healthy and host._started and not host.health_fault, 25)
    assert host.connection_mode == "simulator" and host.body_policy is not None
    playback = []
    listener = host.audio.playback_listener
    capture = host.audio.capture_listener
    previous = None
    gaps = []

    def captured(pcm, at, sequence):
        nonlocal previous
        voiced = host.provider._voiced(pcm) if host.provider else False
        if previous is not None and sequence != previous[0] + 1:
            gaps.append(dict(interval_ms=round((at - previous[1]) * 1000, 1),
                             discontinuity=host.audio.stats().get("mic_last_discontinuity"),
                             adjacent_voice=voiced or previous[2]))
        previous = sequence, at, voiced
        capture(pcm, at, sequence)

    def scheduled(turn, at, duration):
        playback.append((turn, at, duration))
        listener(turn, at, duration)

    host.audio.playback_listener = scheduled
    host.audio.capture_listener = captured
    host._request_wake()
    await until(lambda: host.runtime.snapshot.state == "engaged", 30)
    provider, peer = host.provider, peer_factory[-1]
    await until(lambda: peer.media["video"] > 0 and host.body_policy.ready(), 10)
    shutil.copyfile(root/"command.wav", root/"audio/mic/command.wav")
    # Time the reply from decoded microphone samples, independently of when
    # the caption settles or the body worker accepts a request.
    voiced = np.flatnonzero(np.abs(np.frombuffer(peer.clips[COMMAND], "<i2").astype(float)) > 500)
    await until(lambda: peer.command_audio_s >= (voiced[-1] - voiced[0] + 1) / 16000, 8)
    end = round((time.monotonic() - peer.origin) * 1000)
    peer.emit("input_transcript.delta", delta=COMMAND, start_ms=round((peer.command_start - peer.origin) * 1000),
              end_ms=end)
    peer.emit("delegation.created", delegation=dict(id="fixture-nod", target="responses", response_id="r1"),
              offset_ms=end)
    call = dict(type="function_call", call_id="nod", name="move",
                arguments=json.dumps(dict(movement="nod", cycles=2, paired=True)))
    peer.remote_channel.send(json.dumps(dict(type="response.event", delegation_id="fixture-nod",
        event=dict(type="response.output_item.done", item=call))))
    body = host.body_policy
    admitted = body.admitted
    request_start = None
    peer.reply("Yes.")
    pitches, stamps = [], []
    for _ in range(150):
        if request_start is None and body.admitted > admitted and body.last_plan_source == "request":
            request_start = body.started
            report['admitted_movement'] = dict(body.last_movement or {})
        pitches.append(body.read_pose().pitch)
        stamps.append(time.monotonic())
        await asyncio.sleep(.04)
    start = int(np.searchsorted(stamps, request_start)) if request_start is not None else len(stamps)
    measured = pitches[start:]
    report.update(pitch_range_deg=round(max(measured)-min(measured), 2) if measured else None,
                  measured_pitch_samples=len(measured), body_requests=provider.metrics["motion_requests"])
    report["pitch_peaks"] = len(signal.find_peaks(measured, prominence=2, distance=5)[0])

    yes = match_playback(packets, peer.clips["Yes."])
    report["paired_speech_wait_s"] = provider.metrics.get("paired_speech_wait_s", 0.)
    report["input_end_to_yes_s"] = round(yes[0] - (peer.origin + end / 1000), 3) if yes else None
    report["yes_voiced_duration_s"] = round(yes[2], 3) if yes else None
    baseline_pitch = pitches[max(0, start-1)]
    movement = [t for t, pitch in zip(stamps[start:], measured, strict=True) if abs(pitch-baseline_pitch) >= 1]
    report["request_plan_minus_yes_onset_s"] = round(request_start-yes[0], 3) if request_start and yes else None
    report["motion_minus_yes_onset_s"] = round(movement[0]-yes[0], 3) if movement and yes else None
    report["yes_waveform_correlation"] = round(yes[1], 3) if yes else None
    report["motion_during_yes"] = any(yes[0] <= t <= yes[0] + yes[2] for t in movement) if yes and measured else None
    host.activities.start("fixture-club", "Find the book club meeting time")
    host.activities.attach("fixture-club", task="fixture-time")
    await until(lambda: peer.color == "red")
    scene["color"] = "blue"
    await until(lambda: peer.color == "blue")
    assert provider.enqueue_context("The marker is in view.", provenance="fixture-color", response=False)
    await until(lambda: provider.context_deliveries.get("fixture-color") == "acknowledged")
    peer.caption("input", "What color is the marker now?")
    peer.reply(peer.color.capitalize()+".")
    await until(lambda: provider._utterance_number >= 2 and not host.outputs.speech_pending)
    report["scripted_color_answer"] = peer.color
    ready = time.monotonic()
    first_packet = len(packets)
    request = dict(id="fixture-result", command="cognition_result", activity_id="fixture-club",
                   task_id="fixture-time", revision=1, text=ANSWER)
    report["result_accepted"] = host.coordination._command(request)["accepted"]
    await until(lambda: peer.offered_answer is not None and not peer.clip)
    # Opus jitter buffer, resampler and speaker reserve can all outlast the sending track.
    await asyncio.sleep(1.5)
    match = match_playback(packets[first_packet:], peer.clips[ANSWER])
    report["result_ready_to_offer_s"] = round(peer.offered_answer-ready, 3)
    report["result_ready_to_scripted_playback_s"] = round(match[0]-ready, 3) if match else None
    report["speaker_waveform_correlation"] = round(match[1], 3) if match else None
    host.activities.operation(dict(expected_revision=host.activities.items["fixture-club"].revision,
                                   activity_id="fixture-club", operation_id="withdraw", operation="CANCEL"))
    report["withdrawn_result_accepted"] = host.coordination._command(dict(request, id="late-result"))["accepted"]
    report.update(decoded_remote_frames=peer.media, playback_chunks=len(playback),
                  rtc_stats=await peer.media_status(), microphone_sequence_gaps=gaps,
                  microphone_discontinuities=host.audio.stats()["mic_discontinuities"])
    sleep = host.command(dict(id="fixture-sleep", command="sleep",
                              expected_epoch=host.runtime.snapshot.scope.epoch))
    assert sleep["accepted"], sleep
    await until(lambda: host.runtime.snapshot.resources_closed)
    report.update(peer_closed=peer.closed, history_ended=host.continuity.status()["ended"],
                  queued_motion=host.motion.view_status()["queued_moves_remaining"])


def generate_inputs(root):
    # Single colored point in the existing renderer's standalone SPZ convention.
    header = struct.pack("<IIIBBBB", 0x5053474e, 2, 1, 0, 12, 0, 0)
    xyz = b"".join(round(v*4096).to_bytes(3, "little", signed=True) for v in (.1, .05, -1))
    (root/"marker.spz").write_bytes(gzip.compress(header+xyz+bytes([255, 0, 0, 255, 130, 130, 130, 128, 128, 128])))
    clips = {}
    for filename, text in (("command", COMMAND), ("yes", "Yes."), ("blue", "Blue."), ("result", ANSWER)):
        path = root/(filename+".wav")
        subprocess.run(["say", "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(path), text], check=True)
        with wave.open(str(path), "rb") as stream:
            clips[text] = stream.readframes(stream.getnframes())
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix="loopy-gpt-fixture-", dir="/private/tmp"))
    clips = generate_inputs(root)
    peers, report = [], {"media_directory": str(root), "transport": "scripted loopback"}
    original_serve = app.serve
    scene = {"color": "red"}
    original_read = SimRoomCamera.read
    original_push = SimAudio.push_when_ready
    packets = []

    async def speaker(sink, samples, *, valid):
        lead = await original_push(sink, samples, valid=valid)
        chunk = np.ravel(samples).copy()
        packets.append((sink.playback_end - len(chunk)/24000, chunk))
        return lead

    async def read(room):
        pixels, pose = await original_read(room)
        pixels[:80, :80] = (255, 0, 0) if scene["color"] == "blue" else (0, 0, 255)
        return pixels, pose

    def build(key):
        peers.append(FixturePeer(key, clips))
        return peers[-1]

    async def serve(host, sidechannel, services, **options):
        trial = asyncio.create_task(exercise(host, root, peers, report, scene, packets))
        trial.add_done_callback(lambda _: options["stop"].set())
        try:
            await original_serve(host, sidechannel, services, **options)
            await trial
        finally:
            trial.cancel()
            await asyncio.gather(trial, return_exceptions=True)
            print(json.dumps(report, indent=2), flush=True)

    with (patch("loopy.providers.gpt_media.LivePeer", build), patch.object(app, "serve", serve),
          patch.object(SimRoomCamera, "read", read), patch.object(SimAudio, "push_when_ready", speaker),
          patch.dict("os.environ", OPENAI_API_KEY="loopback-fixture")):
        return app.main(["--run", "--mode", "simulator", "--live-model", "gpt-live-1.2",
                         "--coordination", "chord", "--coordination-database", str(root/"chord.sqlite"),
                         "--socket", str(root/"app.sock"), "--coordination-socket", str(root/"chord.sock"),
                         "--body-controller", "gemma", "--body-checkpoint", str(args.checkpoint),
                         "--body-camera-fps", "4", "--body-face-follow", "--body-idle-motion",
                         "--sim-audio-dir", str(root/"audio"), "--sim-room", str(root/"marker.spz")])


if __name__ == "__main__":
    raise SystemExit(main())

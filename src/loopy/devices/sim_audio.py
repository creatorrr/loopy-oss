"""File-backed microphone and speaker for experiments with the mockup daemon."""

import asyncio
import json
import logging
import math
import time
import wave
from pathlib import Path

import numpy as np

from .media import PlaybackRevoked

LOG = logging.getLogger(__name__)


def _speaker_location(wav_path):
    path = wav_path.with_suffix(".json")
    try:
        spec = json.loads(path.read_bytes())
        point = spec["speaker_position_m"]
        frame = spec.get("frame", "neutral_head")
        if (frame not in ("neutral_head", "room") or not isinstance(point, list) or len(point) != 3
                or not all(type(x) in (float, int) and math.isfinite(x) for x in point)):
            raise ValueError("expected three finite coordinates and frame neutral_head or room")
        return frame, np.asarray(point, dtype=float)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        LOG.warning("Ignoring speaker location in %s (%s)", path.name, exc)
        return None


class SimAudio:
    def __init__(self, directory):
        directory = Path(directory).expanduser()
        self.inbox = directory / "mic"
        self.inbox.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "speaker.wav"
        self.played = set()
        self.source = self.speaker = self.output_file = None
        self.source_location = self.direction_packet = None
        self.next_packet = self.next_scan = 0.0
        self.playback_end = 0.0

    def get_input_audio_samplerate(self):
        return 16000

    def get_output_audio_samplerate(self):
        return 24000

    def get_input_channels(self):
        return 1

    def get_output_channels(self):
        return 1

    def start_recording(self):
        self.next_packet = time.monotonic()

    def get_audio_sample(self):
        now = time.monotonic()
        if now < self.next_packet:
            return None
        self.next_packet = max(now - 0.02, self.next_packet) + 0.02
        if self.source is None and now >= self.next_scan:
            self.next_scan = now + 0.1
            path = next((p for p in sorted(self.inbox.glob("*.wav")) if p not in self.played), None)
            if path is not None:
                source = wave.open(str(path), "rb")
                if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
                    source.close()
                    raise ValueError(f"Simulator microphone requires mono 16 kHz PCM16 WAV: {path.name}")
                self.source = source
                self.source_location = _speaker_location(path)
                self.played.add(path)
        block = self.source.readframes(320) if self.source else b""
        location = self.source_location
        if self.source and len(block) < 640:
            self.stop_recording()
        samples = np.frombuffer(block.ljust(640, b"\0"), dtype="<i2").astype(np.float32) / 32768
        # Publish one immutable snapshot for the direction poller, including the final short packet.
        self.direction_packet = (now, location, bool(np.mean(abs(samples)) > 140 / 32768)) if location and block else None
        return samples

    def get_doa(self, read_head_pose, world_from_neutral_head=None):
        """Emulate the horizontal, front/back-ambiguous XVF reading for the current WAV."""
        packet = self.direction_packet
        if packet is None or time.monotonic() - packet[0] > 0.12:
            return None
        _, (frame, point), speech = packet
        if frame == "room":
            if world_from_neutral_head is None:
                return None
            room = world_from_neutral_head
            point = room[:3, :3].T @ (point - room[:3, 3])
        head = np.asarray(read_head_pose(), dtype=float)
        local = head[:3, :3].T @ (point - head[:3, 3])
        if not np.isfinite(local).all() or math.hypot(local[0], local[1]) < 1e-6:
            return None
        return {"angle": math.atan2(abs(local[0]), local[1]), "speech_detected": speech}

    def start_playing(self):
        if self.speaker is None:
            self.output_file = self.path.open("xb")
            self.speaker = wave.open(self.output_file, "wb")
            self.speaker.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            self.speaker.writeframes(b"")

    def push_audio_sample(self, data):
        samples = np.clip(np.ravel(data), -1, 1)
        self.speaker.writeframes(np.rint(samples * 32767).astype("<i2").tobytes())

    async def push_when_ready(self, samples, *, valid):
        """Admit at most one 20 ms packet ahead and return time to audible onset."""
        now = time.monotonic()
        delay = self.playback_end - now - 0.02
        if delay > 0:
            await asyncio.sleep(delay)
        if not valid():
            raise PlaybackRevoked
        now = time.monotonic()
        onset = max(now, self.playback_end)
        self.push_audio_sample(samples)
        self.playback_end = onset + np.size(samples) / self.get_output_audio_samplerate()
        return max(0.0, onset - time.monotonic())

    def clear_player(self):
        self.playback_end = 0.0

    def stop_recording(self):
        self.direction_packet = self.source_location = None
        if self.source:
            self.source.close()
            self.source = None

    def stop_playing(self):
        self.clear_player()
        if self.speaker:
            self.speaker.close()
            self.output_file.close()
            self.speaker = self.output_file = None

    def cleanup(self):
        self.stop_recording()
        self.stop_playing()

"""WebRTC media tracks backed exclusively by the host observation and playback paths."""
import asyncio
import json
import re
import time
from fractions import Fraction

import av
import cv2
import httpx
import numpy as np
from aiortc import (
    AudioStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCRtpSender,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.mediastreams import MediaStreamError

from loopy.providers.gemini_contracts import ProviderFault

AGAIN_S = .5
WHOLE_S = 5.  # how often the voice gets a sharp picture while it is only watching


def playback_pcm(samples, gain_db=0.):
    """Match Marin's WebRTC level to the usual speaker level, before the shared mixer. ``gain_db`` is what another voice needs on top."""
    # Compared on the same robot at fixed output volume, Marin was about
    # 8 dB quieter. Keep ordinary speech linear. Round off only louder peaks
    # with a continuous slope, leaving headroom for the output resampler.
    signal = samples.astype(np.float32) * (10 ** ((8 + gain_db) / 20) / 32768)
    peaks = np.abs(signal) > .65
    if np.any(peaks):
        level = .65 + .25 * np.tanh((np.abs(signal[peaks]) - .65) / .25)
        signal[peaks] = np.copysign(level, signal[peaks])
    return np.rint(signal * 32768).astype("<i2").tobytes()


class MicrophoneTrack(AudioStreamTrack):
    def __init__(self, pull):
        super().__init__()
        self.pull = pull
        self.deadline = None
        self.pts = 0
        self.resets = 0
        self.max_late_ms = 0
        self.padding_samples = 0

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        now = time.monotonic()
        if self.deadline is None:
            self.deadline = now
        self.max_late_ms = max(self.max_late_ms, round((now - self.deadline) * 1000))
        if now - self.deadline > .1:
            self.resets += 1
            # Keep RTP time sample-contiguous. Advancing PTS as well as the
            # send deadline inserted a second artificial gap after a stall.
            self.deadline = now
        await asyncio.sleep(max(0, self.deadline - now))
        self.deadline += .02
        data = self.pull(640)
        self.padding_samples += (640 - len(data)) // 2
        frame = av.AudioFrame(format="s16", layout="mono", samples=320)
        frame.planes[0].update(data.ljust(640, b"\0"))
        frame.pts, frame.time_base, frame.sample_rate = self.pts, Fraction(1, 16000), 16000
        self.pts += 320
        return frame


class CameraTrack(VideoStreamTrack):
    """``glances`` sends most pictures at half their size. GPT-Live hands up to eight of the last ones to the backend with every request,
    where a whole one costs about a thousand tokens. It still sees who is there, and one from a look around is always whole."""

    def __init__(self, snapshot, on_frame, *, glances=False, view=None):
        super().__init__()
        self.snapshot, self.on_frame, self.glances = snapshot, on_frame, glances
        self.view = view
        self.whole_at = float("-inf")
        self.sequence = 0
        self.origin = self.sent_at = time.monotonic()

    async def recv(self):
        while self.readyState == "live":
            observation = self.snapshot()
            # The service only samples the video, so a picture from a look around goes out until the next takes its place.
            again = observation and observation.context and time.monotonic() - self.sent_at >= AGAIN_S
            if observation and (observation.sequence > self.sequence or again):
                self.sequence = observation.sequence
                glance = self.glances and not observation.context and time.monotonic() - self.whole_at < WHOLE_S
                pixels = await asyncio.to_thread(cv2.imdecode, np.frombuffer(observation.jpeg, np.uint8),
                                                 cv2.IMREAD_REDUCED_COLOR_2 if glance else cv2.IMREAD_COLOR)
                if pixels is not None and self.snapshot() is observation:
                    details = None
                    if self.view:
                        pixels, details = self.view.take(observation, pixels, glance)
                        details = dict(details, version=1, mode=self.view.mode, size=list(pixels.shape[1::-1]))
                    frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
                    frame.pts = round((time.monotonic() - self.origin) * 90000)
                    frame.time_base = Fraction(1, 90000)
                    self.sent_at = time.monotonic()
                    self.whole_at = self.whole_at if glance or observation.context == "card" else self.sent_at  # after a card the camera's is still to come
                    self.submitted(observation, pixels, details)
                    return frame
            await asyncio.sleep(.025)
        raise MediaStreamError

    def submitted(self, observation, pixels, details):
        if details is None:
            self.on_frame(observation)
        else:
            self.on_frame(observation, view=details)


# The server repeats the whole session, instructions and functions, in one message, and closes the connection if that is larger than what the offer
# says we take. aiortc says 65,536 bytes, although it takes any size. Her instructions alone have about 50,000.
LARGEST = 256_000


class LivePeer:
    view = None
    glances = False  # see CameraTrack
    gain_db = 0.  # what this voice needs on top of Marin's, see live_voice.py

    def __init__(self, key, *, configuration=None):
        self.key = key
        # This client initiates checks to the service's public candidate.
        # Avoid an unrelated public STUN lookup on every wake and reconnect.
        # A paced microphone cannot catch up on seconds of negotiation audio.
        if configuration is None:
            configuration = RTCConfiguration(iceServers=[])
        self.pc = RTCPeerConnection(configuration)
        self.events = asyncio.Queue(128)
        self.channel = self.pc.createDataChannel("oai-events", ordered=True)
        self.remote_audio = None
        self.tracks = []
        self.closed = False
        self.failure = None
        self.stage = "creating_offer"

        @self.channel.on("message")
        def message(value):
            if self.closed:
                return
            if isinstance(value, str) and len(value) <= LARGEST and not self.events.full():
                self.events.put_nowait(value)
            else:
                self.fail("gpt_event_overload")

        @self.pc.on("track")
        def track(value):
            if value.kind == "audio" and self.remote_audio is None:
                self.remote_audio = value

        @self.pc.on("connectionstatechange")
        def state():
            if self.pc.connectionState in ("failed", "closed", "disconnected"):
                self.fail("gpt_peer_disconnected")

        self.channel.on("close", lambda: self.fail("gpt_channel_closed"))

    def fail(self, reason):
        if not self.closed and not self.failure:
            self.failure = reason
            if not self.events.full():
                self.events.put_nowait(None)

    async def start(self, session, pull, snapshot, on_frame):
        audio = MicrophoneTrack(pull)
        self.tracks.append(audio)
        self.pc.addTransceiver(audio, direction="sendrecv")
        if snapshot is not None:
            camera = CameraTrack(snapshot, on_frame, glances=self.glances, view=self.view)
            self.tracks.append(camera)
            transceiver = self.pc.addTransceiver(camera, direction="sendonly")
            codecs = [c for c in RTCRtpSender.getCapabilities("video").codecs if c.mimeType == "video/H264"]
            if not codecs:
                raise ProviderFault("gpt_h264_unavailable")
            transceiver.setCodecPreferences(codecs)
        await self.pc.setLocalDescription(await self.pc.createOffer())
        self.stage = "exchanging_sdp"
        answer = await self.exchange(session, re.sub(r"(?m)^a=max-message-size:\d+", f"a=max-message-size:{LARGEST}", self.pc.localDescription.sdp))
        self.stage = "applying_answer"
        await self.pc.setRemoteDescription(RTCSessionDescription(answer, "answer"))
        if any(t.currentDirection != t.direction for t in self.pc.getTransceivers()):
            raise ProviderFault("gpt_media_direction_rejected")
        self.stage = "waiting_for_session_started"
        started = await self.recv()
        if started.get("type") != "session.started" or self.remote_audio is None:
            raise ProviderFault("gpt_session_not_started")
        return started["session"]

    async def exchange(self, session, sdp):
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                response = await client.post("https://api.openai.com/v1/live/sessions",
                                             headers={"Authorization": f"Bearer {self.key}"},
                                             json={"session": session, "transport": {
                                                 "type": "webrtc", "sdp": sdp}})
        except httpx.RequestError as exc:
            raise ProviderFault(f"gpt_session_http_{type(exc).__name__}") from None
        if not response.is_success:
            raise ProviderFault(f"gpt_session_http_{response.status_code}")
        try:
            answer = response.json()["transport"]["sdp"]
        except (ValueError, TypeError, KeyError):
            raise ProviderFault("gpt_invalid_session_answer") from None
        if not isinstance(answer, str) or not answer:
            raise ProviderFault("gpt_invalid_session_answer")
        return answer

    @property
    def congested(self):
        return self.channel.bufferedAmount > 32768

    async def media_status(self):
        stats = await self.pc.getStats()
        result = {"audio_clock_resets": self.tracks[0].resets,
                  "audio_max_late_ms": self.tracks[0].max_late_ms,
                  "microphone_padding_samples": self.tracks[0].padding_samples}
        for report in stats.values():
            if report.type == "outbound-rtp":
                result[report.kind + "_outbound_bytes"] = report.bytesSent
        return result

    def send_event(self, event):
        if self.channel.readyState != "open" or self.channel.bufferedAmount > 65536:
            raise ProviderFault("gpt_channel_unavailable")
        self.channel.send(json.dumps(event, ensure_ascii=False))

    async def recv(self):
        if self.failure:
            raise ProviderFault(self.failure)
        value = await self.events.get()
        if self.failure or value is None:
            raise ProviderFault(self.failure or "gpt_peer_closed")
        return json.loads(value)

    async def audio(self):
        resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)
        while not self.closed:
            try:
                frame = await self.remote_audio.recv()
            except MediaStreamError:
                self.fail("gpt_remote_audio_ended")
                raise ProviderFault("gpt_remote_audio_ended") from None
            for pcm in resampler.resample(frame):
                yield playback_pcm(pcm.to_ndarray(), self.gain_db)

    async def close(self):
        self.closed = True
        for track in self.tracks:
            track.stop()
        if self.remote_audio:
            self.remote_audio.stop()
        await self.pc.close()

"""Gap-started sidecar mix onto the live 24 kHz speaker PCM.

The live model owns the voice. These clips are punctuation, mixed on the same
WebRTC playback path so they share the speaker clock, lead, and barge-in flush.
They never go through the daemon play_sound playbin, which is a second writer.

Mix policy (untested on the robot speaker; numbers from the HRI note plus
library2 measurements on 2026-09-20):

- Start only after a short unvoiced gap. Do not start on top of Loopy speech
  or while the host says the person is speaking.
- Once started, play the trimmed take. If Loopy speech returns, fade the clip
  out in one 20 ms frame; speech is never ducked or cut.
- Level: about RELATIVE_DB under a SPEECH_REF_RMS speaking voice, with a small
  per-primary offset, then a peak cap so impulsive takes cannot clip the mix.
- One clip at a time. Interrupt cancels immediately.
"""

from __future__ import annotations

import threading
import time

import numpy as np

RATE = 24000
SAMPLES = 480  # 20 ms, matches reachy_audio.FRAME
VOICED_RMS = 0.02
SPEECH_REF_RMS = 0.12  # about -18 dBFS; typical TTS, not yet measured on-bot
RELATIVE_DB = -8.0
PEAK_CAP = 0.45
VOICE_PEAK = 0.8  # her live voice peaks at 0.9
POST_SPEECH_S = 0.16
HERO_POST_SPEECH_S = 0.40
FADE_IN_S = 0.008
FADE_OUT_S = 0.040
FADE_YIELD_S = SAMPLES / RATE  # one playback frame; do not ride over the next sentence
TRIM_FLOOR_DB = -40.0
TRIM_PAD_S = 0.020
MIN_CLIP_S = 0.080
LATE_S = 0.06  # a sound that was to come on a beat and is later than this has missed it

PRIMARY_DB = {
    "joy": 2.0,
    "trust": -2.0,
    "fear": -2.0,
    "surprise": 2.0,
    "sadness": -2.0,
    "disgust": -1.0,
    "anger": 0.0,
    "anticipation": 0.0,
}


def delay_s(name: str, *, hero: bool) -> float:
    return HERO_POST_SPEECH_S if hero else POST_SPEECH_S


def _rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples) + 1e-18))


def trim_silence(
    samples: np.ndarray,
    sr: int,
    *,
    keep_lead_s: float = 0.0,
    floor_db: float = TRIM_FLOOR_DB,
    pad_s: float = TRIM_PAD_S,
) -> np.ndarray:
    """Drop near-silent padding; keep a musical pickup when keep_lead_s > 0."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return samples
    floor = 10 ** (floor_db / 20)
    live = np.abs(samples) > floor
    if not live.any():
        return samples[: max(1, int(MIN_CLIP_S * sr))]
    first = int(np.argmax(live))
    last = samples.size - int(np.argmax(live[::-1]))
    lead_pad = keep_lead_s if keep_lead_s > 0 else pad_s
    start = max(0, first - int(lead_pad * sr))
    end = min(samples.size, last + int(pad_s * sr))
    end = max(end, start + int(MIN_CLIP_S * sr))
    return samples[start:end]


def fade_edges(
    samples: np.ndarray,
    sr: int,
    *,
    fade_in_s: float = FADE_IN_S,
    fade_out_s: float = FADE_OUT_S,
) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32).copy()
    n = samples.size
    if n == 0:
        return samples
    fade_in = min(n, int(fade_in_s * sr))
    fade_out = min(n, int(fade_out_s * sr))
    if fade_in:
        samples[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out:
        samples[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return samples


def clip_gain(
    samples: np.ndarray,
    *,
    primary: str,
    hero: bool = False,
    speech_rms: float = SPEECH_REF_RMS,
    relative_db: float | None = None,
) -> float:
    """Scale a trimmed take to sit under speech without blowing the peak cap. With ``relative_db`` it is her own voice, so much louder than that
    speech, and may peak as high as she does when she speaks."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 1e-6:
        return 0.0
    active = samples[np.abs(samples) > 0.02 * peak]
    rms = _rms(active if active.size else samples)
    relative = RELATIVE_DB + PRIMARY_DB.get(primary, 0.0) + (-2.0 if hero else 0.0) if relative_db is None else relative_db
    target = max(speech_rms, 1e-4) * (10 ** (relative / 20.0))
    gain = target / (rms + 1e-12)
    cap = PEAK_CAP if relative_db is None else VOICE_PEAK
    if peak * gain > cap:
        gain = cap / peak
    return float(gain)


def prepare(
    samples: np.ndarray,
    sr: int,
    *,
    primary: str,
    hero: bool = False,
    keep_lead_s: float = 0.0,
    speech_rms: float = SPEECH_REF_RMS,
    relative_db: float | None = None,
) -> np.ndarray:
    trimmed = trim_silence(samples, sr, keep_lead_s=keep_lead_s)
    faded = fade_edges(trimmed, sr)
    return faded * clip_gain(faded, primary=primary, hero=hero, speech_rms=speech_rms, relative_db=relative_db)


class SidecarMixer:
    """Thread-safe overlay for 20 ms speaker frames. Duck-typed for AudioBridge."""

    def __init__(self):
        self._lock = threading.Lock()
        self.user_speaking = False
        self._state = "idle"
        self._clip: np.ndarray | None = None
        self._cursor = 0
        self._quiet_s = 0.0
        self._need_quiet = POST_SPEECH_S
        self._overlay_gain = 1.0
        self._name: str | None = None
        self._at: float | None = None
        self.speaking_fn = None
        self.eligible_fn = None
        self.valid_fn = None
        self.notify = None
        self.effect = None
        self.serial = 0
        self.admitted = False
        self.admitted_fn = None
        self.lead_fn = lambda: 0.0  # seconds until a frame given to the speaker now is heard
        self.last_outcome = None

    def offer(self, samples: np.ndarray, *, name: str, delay_s: float, effect=None, at: float | None = None) -> bool:
        """Queue a prepared 24 kHz clip. Refuses if one is already waiting or audible. ``at`` is when it is to be heard, on a beat for example."""
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return False
        with self._lock:
            if self._state != "idle":
                return False
            self.effect = effect
            self.serial += 1
            self.admitted = False
            self.last_outcome = "queued"
            self._clip = pcm
            self._cursor = 0
            self._quiet_s = 0.0
            self._need_quiet = max(0.0, float(delay_s))
            self._overlay_gain = 1.0
            self._name = name
            self._at = at
            self._state = "wait"
            if self.notify is not None:
                self.notify()
            return True

    def cancel(self) -> None:
        with self._lock:
            if self._state != "idle":
                self.last_outcome = "cancelled"
            self.serial += 1
            self._reset()

    def fade(self) -> None:
        """End what is heard within one frame, and forget what is not yet."""
        with self._lock:
            if self._state == "wait":
                self.last_outcome = "cancelled"
                self.serial += 1
                self._reset()
            elif self._state == "play":
                self.last_outcome = "yielded"
                self._state = "fade"

    def mark_admitted(self, serial: int, now: float) -> None:
        """First nonzero PCM accepted by the speaker path, not acoustic evidence."""
        with self._lock:
            if serial != self.serial or self.admitted:
                return
            self.admitted = True
            self.last_outcome = "admitted"
            callback = self.admitted_fn
        if callback is not None:
            callback(serial, now)

    def wants_idle(self) -> bool:
        """True when playback must keep ticking without live-model PCM."""
        with self._lock:
            if (self._state != "idle" and self.effect is not None and not self.admitted
                    and self.effect.start_before is not None
                    and time.monotonic() >= self.effect.start_before):
                self.last_outcome = "expired_before_start"
                self.serial += 1
                self._reset()
            if (self._state != "idle" and self.effect is not None
                    and self.valid_fn is not None and not self.valid_fn(self.effect)):
                self.last_outcome = "revoked_or_expired"
                self.serial += 1
                self._reset()
            if self._state == "idle":
                return False
            if self.eligible_fn is not None and not self.eligible_fn():
                if self._state == "play":
                    self.last_outcome = "yielded"
                    self._state = "fade"
                return self._state == "fade"  # one frame more, or it ends with a click
            if self._state == "wait" and self._person_speaking():
                return False
            return True

    def mix(self, speech: np.ndarray) -> np.ndarray:
        speech = np.asarray(speech, dtype=np.float32).reshape(-1)
        with self._lock:
            return self._mix(speech)

    def snapshot(self) -> tuple[str, str | None]:
        with self._lock:
            return self._state, self._name

    def _reset(self) -> None:
        self._state = "idle"
        self._clip = None
        self._cursor = 0
        self._quiet_s = 0.0
        self._overlay_gain = 1.0
        self._name = None

    def _person_speaking(self) -> bool:
        fn = self.speaking_fn
        if fn is not None:
            return bool(fn())
        return bool(self.user_speaking)

    def _mix(self, speech: np.ndarray) -> np.ndarray:
        n = speech.size
        if n == 0 or self._state == "idle" or self._clip is None:
            return speech
        dt = n / RATE
        rms = _rms(speech)
        voiced = rms > VOICED_RMS
        if self._state == "wait":
            if self._person_speaking() or voiced or (self.eligible_fn is not None and not self.eligible_fn()):
                self._quiet_s = 0.0
                return speech
            self._quiet_s += dt
            if self._quiet_s < self._need_quiet:
                return speech
            if self._at is not None:
                wait = self._at - time.monotonic() - self.lead_fn()
                if wait >= dt:
                    return speech
                if wait < -LATE_S:
                    self.last_outcome = "missed_its_beat"
                    self.serial += 1
                    self._reset()
                    return speech
                self._clip = np.concatenate([np.zeros(max(0, round(wait * RATE)), np.float32), self._clip])
            self._state = "play"
            self._overlay_gain = 1.0
        remaining = self._clip.size - self._cursor
        if remaining <= 0:
            self._reset()
            return speech
        if self._state == "play" and voiced:
            self._state = "fade"
        take = min(n, remaining)
        overlay = np.zeros(n, dtype=np.float32)
        overlay[:take] = self._clip[self._cursor : self._cursor + take]
        if self._state == "fade":
            end = max(0.0, self._overlay_gain - dt / FADE_YIELD_S)
            overlay *= np.linspace(
                self._overlay_gain, end, n, dtype=np.float32
            )
            self._overlay_gain = end
        else:
            overlay *= self._overlay_gain
        self._cursor += take
        mixed = np.clip(speech + overlay, -1.0, 1.0)
        if self._cursor >= self._clip.size or (
            self._state == "fade" and self._overlay_gain <= 0.001
        ):
            if self.last_outcome == "admitted":
                self.last_outcome = "played"
            self._reset()
        return mixed

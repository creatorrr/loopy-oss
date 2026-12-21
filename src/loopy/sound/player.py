"""NON_BLOCKING tool handler: gate, pick a take, queue it on the sidecar mixer."""

from __future__ import annotations

import time
from pathlib import Path

from loopy.sound.catalog import HERO
from loopy.sound.gate import Gate
from loopy.sound.library import SoundLibrary
from loopy.sound.mix import SidecarMixer, delay_s

_OK = "Sound queued."
_INVALID = "Invalid sound request. Nothing played."
_UNAVAILABLE = "Sound emoji are unavailable. Nothing played."
_BUSY = "A sound is already queued."


class SoundPlayer:
    def __init__(
        self,
        *,
        root: Path | None = None,
        library: SoundLibrary | None = None,
        gate: Gate | None = None,
        mixer: SidecarMixer | None = None,
    ):
        self.library = library or SoundLibrary(root)
        self.gate = gate or Gate(catalog=self.library.by_name)
        self.mixer = mixer or SidecarMixer()
        self._audio = None
        self._pending_commit = None
        self.mixer.admitted_fn = self._admitted

    def _admitted(self, serial, now):
        if self._pending_commit is not None and self._pending_commit[0] == serial:
            self.gate.commit(self._pending_commit[1], now)
            self._pending_commit = None

    def attach(self, audio) -> None:
        """Duck-typed: audio.sidecar, audio.mic_voiced, audio.speaker_voiced."""
        self._audio = audio
        audio.sidecar = self.mixer
        self.mixer.speaking_fn = self._person_speaking
        self.mixer.notify = getattr(audio, "wake_playback", None)
        self.mixer.eligible_fn = getattr(audio, "sound_idle", None)
        self.mixer.valid_fn = getattr(audio, "sound_permitted", None)

    def attached(self) -> bool:
        audio = self._audio
        return audio is not None and getattr(audio, "sidecar", None) is self.mixer

    def set_user_speaking(self, speaking: bool) -> None:
        self.mixer.user_speaking = bool(speaking)

    def note_distress(self, now: float | None = None) -> None:
        self.gate.note_distress(time.monotonic() if now is None else now)

    def cancel(self) -> None:
        self.mixer.cancel()

    def _person_speaking(self) -> bool:
        audio = self._audio
        if audio is None:
            return bool(self.mixer.user_speaking)
        expr = getattr(getattr(audio, "motion", None), "expression", None)
        if expr is not None:
            return expr.env.is_listening(time.monotonic())
        if getattr(audio, "speaker_voiced", False):
            return False
        return bool(getattr(audio, "mic_voiced", False))

    def handle(self, args, *, now: float | None = None, user_speaking: bool | None = None, effect=None) -> str:
        if not isinstance(args, dict) or set(args) != {"sound", "about"}:
            return _INVALID
        if effect is not None and (self._audio is None or not self._audio.sound_permitted(effect)):
            return "Expired sound. Nothing queued."
        when = time.monotonic() if now is None else now
        if user_speaking is not None:
            self.mixer.user_speaking = bool(user_speaking)
        take, reason = self.gate.check(args["sound"], args["about"], when)
        if take is None:
            return reason[0].upper() + reason[1:] + (
                "." if not reason.endswith(".") else ""
            )
        if not self.attached():
            return _UNAVAILABLE
        entry = self.library.by_name[args["sound"]]
        try:
            pcm = self.library.prepared(
                take, primary=entry["primary"], name=entry["name"]
            )
        except (OSError, ValueError):
            return "That sound is not available."
        if not self.mixer.offer(
            pcm,
            effect=effect,
            name=entry["name"],
            delay_s=delay_s(entry["name"], hero=entry["name"] in HERO),
        ):
            return _BUSY
        if effect is None:  # Legacy unscoped caller; supervised runtime is scoped.
            self.gate.commit(args["sound"], when)
        else:
            self._pending_commit = (self.mixer.serial, args["sound"])
        return _OK

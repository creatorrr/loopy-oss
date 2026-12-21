import ast
import asyncio
import random
import re
from pathlib import Path

import numpy as np
import pytest

from loopy.devices.audio import FRAME_BYTES, AudioBridge
from loopy.prompts import SessionCaps, compose_gemini
from loopy.sound.catalog import BEAT, HERO, library_root, load_manifest, names
from loopy.sound.gate import Gate
from loopy.sound.mix import (
    PEAK_CAP,
    POST_SPEECH_S,
    RATE,
    SAMPLES,
    SidecarMixer,
    clip_gain,
    prepare,
    trim_silence,
)
from loopy.sound.player import SoundPlayer
from loopy.sound.prompt import prompt_block, sound_function

ROOT = Path(__file__).resolve().parent
FORBIDDEN = re.compile(r"world.famous|snoopy|wall-?e|woodstock|roof|doghouse|peanuts", re.I)
REACHY_IMPORTS = {
    "loopy.motion.motion",
    "loopy.perception.attention",
    "loopy.perception.face_worker",
}


def _tone(seconds, hz=880, sr=RATE, amp=0.4):
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _silence(seconds, sr=RATE):
    return np.zeros(int(seconds * sr), dtype=np.float32)


def test_package_has_no_source_names_or_runtime_imports():
    package = ROOT / "loopy.sound"
    for path in package.rglob("*"):
        if path.suffix not in {".py", ".md"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert not FORBIDDEN.search(text), path.name
        if path.suffix != ".py":
            continue
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported = {node.module.split(".")[0]}
            else:
                continue
            assert imported.isdisjoint(REACHY_IMPORTS), path.name


def test_prompt_and_tool_match_library2_catalog():
    manifest = load_manifest()
    assert len(manifest) == 29
    assert len(names(manifest)) == 29
    block = prompt_block(manifest)
    assert block.startswith("SOUND EMOJI")
    assert "They are not my speaking voice." in block
    assert "loudness" in block
    assert "volume" not in block.lower()
    assert not FORBIDDEN.search(block)
    decl = sound_function(manifest)
    assert decl["name"] == "sound_emoji"
    assert decl["behavior"] == "NON_BLOCKING"
    enum = decl["parameters"]["properties"]["sound"]["enum"]
    assert enum == list(names(manifest)) + [BEAT]
    assert decl["parameters"]["properties"]["about"]["enum"] == [
        "self",
        "situation",
        "person",
    ]
    for entry in manifest:
        assert f"- {entry['name']} " in block
        assert entry["use"] in decl["description"]
        assert len(entry["takes"]) == 3
    assert set(HERO) <= set(names(manifest))


def test_compose_keeps_sounds_off_until_asked():
    default = compose_gemini()
    assert "sound_emoji" not in default.system_instruction
    decls = [
        item
        for tool in default.tools
        for item in tool.get("functionDeclarations") or []
    ]
    assert [item["name"] for item in decls] == ["move_view", "queue_moves", "set_emotion"]
    on = compose_gemini(SessionCaps(sounds=True))
    assert "SOUND EMOJI" in on.system_instruction
    sound = [
        item
        for tool in on.tools
        for item in tool.get("functionDeclarations") or []
        if item["name"] == "sound_emoji"
    ][0]
    assert sound["behavior"] == "NON_BLOCKING"


def test_gate_rations_and_blocks_irony_at_the_person():
    catalog = load_manifest()
    gate = Gate(
        catalog={entry["name"]: entry for entry in catalog}, rng=random.Random(0)
    )
    take, reason = gate.decide("tada", "self", 0)
    assert reason == "ok" and take.endswith(".ogg")
    take, reason = gate.decide("clap", "person", 5)
    assert take is None and "too soon" in reason
    take, reason = gate.decide("womp-womp", "person", 30)
    assert take is None and "never aimed" in reason
    take, reason = gate.decide("womp-womp", "self", 30)
    assert reason == "ok"
    take, reason = gate.decide("tada", "self", 60)
    assert take is None and "used recently" in reason
    take, reason = gate.decide(BEAT, "situation", 60)
    assert take is None and reason.startswith("beat:")


def test_trim_keeps_a_musical_pickup_and_drops_tail_padding():
    sr = RATE
    pickup = _silence(0.18)
    body = _tone(0.4, amp=0.3)
    tail = _silence(0.6)
    clip = np.concatenate([pickup, body, tail])
    trimmed = trim_silence(clip, sr, keep_lead_s=0.20)
    assert 0.15 < trimmed.size / sr < 0.65
    dropped = trim_silence(clip, sr, keep_lead_s=0.0)
    assert dropped.size < trimmed.size


def test_gain_respects_peak_cap_on_impulses():
    impulse = np.zeros(RATE, dtype=np.float32)
    impulse[100] = 0.9
    gain = clip_gain(impulse, primary="joy", hero=False)
    assert impulse.max() * gain <= PEAK_CAP + 1e-6
    prepared = prepare(impulse, RATE, primary="joy")
    assert float(np.max(np.abs(prepared))) <= PEAK_CAP + 1e-6


def test_mixer_starts_after_a_gap_and_does_not_cut_speech():
    mixer = SidecarMixer()
    clip = _tone(0.4, amp=0.3)
    assert mixer.offer(clip, name="tada", delay_s=POST_SPEECH_S)
    speech = _tone(0.02, amp=0.2)
    mixed = mixer.mix(speech)
    assert np.allclose(mixed, speech)
    assert mixer.snapshot()[0] == "wait"
    quiet_frames = int(POST_SPEECH_S / (SAMPLES / RATE)) + 2
    heard = []
    for _ in range(quiet_frames):
        frame = mixer.mix(_silence(SAMPLES / RATE)[:SAMPLES])
        heard.append(frame)
        if mixer.snapshot()[0] == "play":
            break
    assert mixer.snapshot()[0] in {"play", "idle"}
    assert max(float(np.max(np.abs(frame))) for frame in heard) > 0.05
    speech2 = _tone(0.02, hz=220, amp=0.25)
    overlapped = mixer.mix(speech2)
    speech_rms = float(np.sqrt(np.mean(speech2 * speech2)))
    mixed_rms = float(np.sqrt(np.mean(overlapped * overlapped)))
    assert mixed_rms >= speech_rms * 0.85


def test_mixer_yields_when_speech_returns_mid_hero():
    mixer = SidecarMixer()
    clip = _tone(1.0, amp=0.4)
    mixer.offer(clip, name="womp-womp", delay_s=0.0)
    mixer.mix(_silence(SAMPLES / RATE)[:SAMPLES])
    assert mixer.snapshot()[0] == "play"
    speech = _tone(0.02, hz=220, amp=0.3)
    out = mixer.mix(speech)
    assert mixer.snapshot()[0] == "idle"
    speech_rms = float(np.sqrt(np.mean(speech * speech)))
    assert float(np.sqrt(np.mean(out * out))) >= speech_rms * 0.85


def test_mixer_refuses_a_second_clip_while_waiting():
    mixer = SidecarMixer()
    assert mixer.offer(_tone(0.2), name="tada", delay_s=POST_SPEECH_S)
    assert mixer.offer(_tone(0.2), name="clap", delay_s=POST_SPEECH_S) is False
    assert mixer.snapshot() == ("wait", "tada")


def test_mixer_waits_while_the_person_is_speaking():
    mixer = SidecarMixer()
    mixer.user_speaking = True
    mixer.offer(_tone(0.3), name="mm-hm", delay_s=0.0)
    assert mixer.wants_idle() is False
    zeros = mixer.mix(_silence(SAMPLES / RATE)[:SAMPLES])
    assert mixer.snapshot()[0] == "wait"
    assert float(np.max(np.abs(zeros))) == 0.0
    mixer.user_speaking = False
    mixer.mix(_silence(SAMPLES / RATE)[:SAMPLES])
    assert mixer.snapshot()[0] == "play"


class _Audio:
    def __init__(self):
        self.sidecar = None
        self.mic_voiced = False
        self.speaker_voiced = False


def test_player_fails_closed_until_attached_and_does_not_spend_budget():
    if not (library_root() / "manifest.json").is_file():
        pytest.skip("library2 is not present")
    player = SoundPlayer()
    assert (
        player.handle({"sound": "tada", "about": "self"}, now=0.0)
        == "Sound emoji are unavailable. Nothing played."
    )
    assert player.mixer.snapshot()[0] == "idle"
    assert player.gate.played == []
    audio = _Audio()
    player.attach(audio)
    assert player.handle({"sound": "tada", "about": "self"}, now=0.0) == "Sound queued."
    assert player.mixer.snapshot() == ("wait", "tada")
    assert len(player.gate.played) == 1


def test_player_queues_a_real_take_and_rejects_bad_args():
    if not (library_root() / "manifest.json").is_file():
        pytest.skip("library2 is not present")
    player = SoundPlayer()
    player.library.preload()
    player.attach(_Audio())
    assert player.handle({"sound": "tada", "about": "self"}, now=0.0) == "Sound queued."
    assert player.mixer.snapshot()[0] == "wait"
    assert player.handle({"sound": "tada"} ) == "Invalid sound request. Nothing played."
    assert player.handle({"sound": BEAT, "about": "situation"}, now=1.0).lower().startswith("beat:")
    assert "never aimed" in player.handle(
        {"sound": "womp-womp", "about": "person"}, now=30.0
    ).lower()


def test_second_offer_while_waiting_does_not_replace_or_spend_budget():
    if not (library_root() / "manifest.json").is_file():
        pytest.skip("library2 is not present")
    player = SoundPlayer()
    player.attach(_Audio())
    assert player.handle({"sound": "tada", "about": "self"}, now=0.0) == "Sound queued."
    assert player.handle({"sound": "clap", "about": "self"}, now=30.0) == "A sound is already queued."
    assert player.mixer.snapshot() == ("wait", "tada")
    assert player.gate.played == [(0.0, "tada")]
    player.cancel()
    assert player.handle({"sound": "clap", "about": "self"}, now=31.0) == "Sound queued."
    assert player.mixer.snapshot() == ("wait", "clap")


def test_player_waits_on_echo_gated_mic_when_attached():
    audio = _Audio()
    audio.mic_voiced = True
    player = SoundPlayer()
    player.attach(audio)
    assert player.mixer.offer(_tone(0.3), name="mm-hm", delay_s=0.0)
    player.mixer.mix(_silence(SAMPLES / RATE)[:SAMPLES])
    assert player.mixer.snapshot()[0] == "wait"
    audio.mic_voiced = False
    player.mixer.mix(_silence(SAMPLES / RATE)[:SAMPLES])
    assert player.mixer.snapshot()[0] == "play"
    player.cancel()
    audio.mic_voiced = True
    audio.speaker_voiced = True
    assert player.mixer.offer(_tone(0.3), name="got-it", delay_s=0.0)
    player.mixer.mix(_silence(SAMPLES / RATE)[:SAMPLES])
    assert player.mixer.snapshot()[0] == "play"


def test_wait_deadline_expires_without_idle_and_retry_does_not_spend_budget(monkeypatch):
    from types import SimpleNamespace

    import loopy.sound.mix as mix

    now = [0.]
    monkeypatch.setattr(mix, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    audio = _Audio()
    audio.sound_permitted = lambda e: True
    audio.sound_idle = lambda: False
    player = SoundPlayer()
    player.attach(audio)
    effect = SimpleNamespace(start_before=1.)
    assert player.handle({'sound': 'tada', 'about': 'situation'}, now=0, effect=effect) == 'Sound queued.'
    now[0] = 2.
    assert not player.mixer.wants_idle()
    assert player.mixer.snapshot()[0] == 'idle'
    assert player.mixer.last_outcome == 'expired_before_start'
    assert player.gate.played == []
    effect.start_before = 10.
    assert player.handle({'sound': 'tada', 'about': 'situation'}, now=2, effect=effect) == 'Sound queued.'
    player.mixer.mark_admitted(player.mixer.serial, 3.)
    player.mixer.mark_admitted(player.mixer.serial, 4.)
    assert player.gate.played == [(3., 'tada')]


@pytest.mark.asyncio
async def test_audio_bridge_mixes_sidecar_onto_idle_and_speech_frames():
    class Media:
        def __init__(self):
            self.samples = []

        def get_input_audio_samplerate(self):
            return 16000

        def get_output_audio_samplerate(self):
            return 16000

        def push_audio_sample(self, sample):
            self.samples.append(np.asarray(sample, dtype=np.float32).copy())

    class Motion:
        energy = 0
        energy_at = 0
        expression = None

    audio = AudioBridge(Media(), Motion())
    mixer = SidecarMixer()
    audio.sidecar = mixer
    clip = _tone(0.3, amp=0.35)
    assert mixer.offer(clip, name="psst", delay_s=0.04)
    task = asyncio.create_task(audio.playback())
    try:
        async with asyncio.timeout(1):
            while True:
                if audio.media.samples:
                    peak = max(
                        float(np.max(np.abs(sample))) for sample in audio.media.samples
                    )
                    if peak > 0.05:
                        break
                await asyncio.sleep(0.01)
        played = audio.played
        await audio.output(np.full(480, 8000, dtype="<i2").tobytes())
        async with asyncio.timeout(1):
            while audio.played <= played:
                await asyncio.sleep(0.01)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        mixer.cancel()
    assert FRAME_BYTES == SAMPLES * 2



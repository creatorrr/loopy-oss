"""Session recorder: every stream lands on disk, media is extracted, the app never sees an error."""
from __future__ import annotations

import base64
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "feasibility"))

from loopy_feasibility import session_recorder as sr  # noqa: E402

HERE = __name__


class FakeHeaders(dict):
    pass


class FakeRequest:
    def __init__(self, host):
        self.headers = FakeHeaders(Host=host)
        self.path = "/ws/BidiGenerateContent?key=SECRET-KEY-VALUE"


class FakeConnection:
    """Stands in for websockets.asyncio.connection.Connection."""

    def __init__(self, host, incoming):
        self.request, self.incoming, self.sent = FakeRequest(host), list(incoming), []

    async def send(self, message, text=None):
        self.sent.append(message)

    async def recv(self, decode=None):
        return self.incoming.pop(0)


class FakePolicy:
    def offer_direction(self, bearing, speech):
        pass


class Exploding:
    def call(self, value):
        return value * 2


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def test_hud_records_full_telemetry_separately_from_live_context(tmp_path):
    from loopy.contracts.observations import ObservationHub
    rec = sr.SessionRecorder(tmp_path)
    rec.install((("loopy.contracts.observations", "ObservationHub", "publish_hud", "_hud_frame"),))
    try:
        hub = ObservationHub(clock=lambda:10.)
        raw = hub.publish_video(b'raw', source_sequence=42)
        assert hub.publish_hud(raw,b'native','full telemetry P74',live_jpeg=b'square',
                               live_context='Person A',camera_rect=(0,0,768,432))
    finally:
        report = rec.close()
    assert not report['failures']
    row = next(r for line in (tmp_path/'notes.jsonl').read_text().splitlines()
               if (r := json.loads(line))['kind'] == 'hud')
    assert row['context'] == 'full telemetry P74' and row['live_context'] == 'Person A'
    assert row['source_sequence'] == 42 and row['camera_rect'] == [0,0,768,432]


def test_raw_diarization_is_recorded_before_publication_filter(tmp_path):
    from loopy.contracts.observations import ObservationHub
    from loopy.perception.diarization import Diarization
    rec = sr.SessionRecorder(tmp_path)
    rec.install((("loopy.perception.diarization", "Diarization", "accept", "_diarization"),))
    d = Diarization(ObservationHub(), clock=lambda:10.5)
    d.sync()
    reply = {'chunks':[{'start':0, 'end':.24, 'spans':[[0,0,.24,.548]]}]}
    try:
        d.accept(reply=reply, generation=d.generation, origin=10, total_samples=5120)
    finally:
        report = rec.close()
    assert not report['failures'] and not d.recent().spans
    row = next(r for line in (tmp_path/'notes.jsonl').read_text().splitlines()
               if (r := json.loads(line))['kind'] == 'diarization_raw')
    assert row['reply'] == reply


def test_every_stream_is_written_and_media_extracted(tmp_path):
    import loopy.contracts.observations as loopy_observations
    import loopy.devices.audio as reachy_audio

    targets = (("loopy.devices.audio", "MicrophoneIngress", "feed", "_mic"),
               ("loopy.contracts.observations", "ObservationHub", "publish_video", "_cloud_frame"),
               (HERE, "FakeConnection", "send", "_ws_out"),
               (HERE, "FakeConnection", "recv", "_ws_in"))
    rec = sr.SessionRecorder(tmp_path)
    assert rec.install(targets) == []
    try:
        ingress = reachy_audio.MicrophoneIngress(48000, 16000)
        stereo = np.zeros((960, 2), dtype=np.float32)
        stereo[:, 0] = 0.25
        frames = [f for i in range(5) for f in ingress.feed(
            stereo, 100.0 + 0.02 * i, source_at=1.0 + 0.02 * i, discontinuity=i == 0)]
        assert frames  # the app still gets its frames (after the resampler's own delay)

        hub = loopy_observations.ObservationHub(clock=lambda: 50.0)
        pose = loopy_observations.PoseObservation(tuple(float(i) for i in range(9)), 49.9, "commanded_target")
        hub.publish_video(b"\xff\xd8jpeg\xff\xd9", captured_at=49.9, pose=pose)

        pcm16 = (np.ones(480, dtype="<i2") * 1000).tobytes()
        pcm24 = (np.ones(720, dtype="<i2") * 2000).tobytes()
        incoming = [json.dumps({"setupComplete": {}}),
                    json.dumps({"serverContent": {"modelTurn": {"parts": [
                        {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": _b64(pcm24)}}]},
                        "outputTranscription": {"text": "hello there"}}})]
        conn = FakeConnection("generativelanguage.googleapis.com", incoming)
        other = FakeConnection("reachy-mini.local:8000", [json.dumps({"state": 1})])

        import asyncio

        async def talk():
            await conn.send(json.dumps({"setup": {"model": "models/gemini-3.8-live-extended-thinking"}}))
            await conn.recv()
            await conn.send(json.dumps({"realtimeInput": {"audio": {"data": _b64(pcm16),
                                                                    "mimeType": "audio/pcm;rate=16000"}}}))
            await conn.send(json.dumps({"realtimeInput": {"video": {"mimeType": "image/jpeg",
                                                                    "data": _b64(b"\xff\xd8img\xff\xd9")}}}))
            await conn.recv()
            await other.send("not cloud")
            await other.recv()

        asyncio.run(talk())
        assert len(conn.sent) == 3  # originals ran untouched
    finally:
        summary = rec.close()

    assert not summary["failures"] and not summary["dropped"]
    with wave.open(str(tmp_path / "mic_raw.wav")) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (2, 48000, 4800)
    with wave.open(str(tmp_path / "mic_16k.wav")) as w:
        assert (w.getnchannels(), w.getframerate()) == (1, 16000) and w.getnframes() > 0
    mic = [json.loads(line) for line in (tmp_path / "mic_raw.jsonl").read_text().splitlines()]
    assert mic[0]['source_at'] == 1.0 and mic[0]['discontinuity'] is True
    assert mic[1]['source_at'] == 1.02 and mic[1]['discontinuity'] is False
    cloud = [json.loads(line) for line in (tmp_path / "cloud_frames.jsonl").read_text().splitlines()]
    assert cloud[0]["pose"]["values"][8] == 8.0
    assert (tmp_path / cloud[0]["file"]).read_bytes() == b"\xff\xd8jpeg\xff\xd9"

    connections = [json.loads(line) for line in (tmp_path / "ws/connections.jsonl").read_text().splitlines()]
    assert [c["label"] for c in connections] == ["01-live"]  # the robot connection is not a cloud stream
    rows = [json.loads(line) for line in (tmp_path / "ws/01-live.jsonl").read_text().splitlines()]
    assert [r["dir"] for r in rows] == ["out", "in", "out", "out", "in"]
    audio_out = rows[2]["msg"]["realtimeInput"]["audio"]
    assert audio_out["samples"] == 480 and "data" not in audio_out
    image = rows[3]["msg"]["realtimeInput"]["video"]
    assert (tmp_path / image["file"]).read_bytes() == b"\xff\xd8img\xff\xd9"
    assert rows[4]["msg"]["serverContent"]["outputTranscription"]["text"] == "hello there"
    with wave.open(str(tmp_path / "ws/01-live.in.wav")) as w:
        assert (w.getframerate(), w.getnframes()) == (24000, 720)
    everything = "".join(p.read_text(errors="ignore") for p in tmp_path.rglob("*") if p.suffix in (".jsonl", ".json"))
    assert "SECRET-KEY-VALUE" not in everything


def test_what_the_microphone_array_says_is_kept_with_its_time(tmp_path, monkeypatch):
    from loopy.recording import session_pollers
    rec = sr.SessionRecorder(tmp_path)
    assert rec.install(((HERE, "FakePolicy", "offer_direction", "_direction"),)) == []
    try:
        FakePolicy().offer_direction(41.5, True)
        FakePolicy().offer_direction(41.5, speech=False)
    finally:
        assert not rec.close()["failures"]
    rows = [json.loads(line) for line in (tmp_path / "directions.jsonl").read_text().splitlines()]
    assert [(r["bearing"], r["speech"]) for r in rows] == [(41.5, True), (41.5, False)] and rows[0]["t"] > 0

    asked = []

    async def once(out, name, period, fetch, stop):
        if name == "robot_state.jsonl":
            await fetch()

    monkeypatch.setattr(session_pollers, "_get", lambda host, path, timeout=2.: asked.append(path) or {})
    monkeypatch.setattr(session_pollers, "_poll", once)
    assert session_pollers.main([str(tmp_path), "--host", "127.0.0.2"]) == 0
    assert asked == ["/api/state/full?with_doa=true&with_imu=true"]  # the daemon leaves it out unless it is asked


def test_handler_failure_never_reaches_the_app(tmp_path):
    rec = sr.SessionRecorder(tmp_path)

    def broken(args, kwargs, result):
        raise RuntimeError("boom")

    rec._wrap(Exploding, "call", broken)
    try:
        assert Exploding().call(21) == 42
    finally:
        summary = rec.close()
    assert summary["failures"] == {"broken": 1}
    assert "call" in vars(Exploding) and Exploding().call(1) == 2  # unwrapped on close


def test_real_hook_points_resolve():
    found, missing = sr.SessionRecorder.resolve()
    assert missing == [], missing
    assert len(found) == len(sr.TARGETS)


@pytest.mark.parametrize("attended", [False])
def test_preview_does_not_create_a_session(tmp_path, monkeypatch, attended):
    from loopy_feasibility import e00_baseline

    monkeypatch.setattr(sr, "ROOT", tmp_path / "sessions")
    out, code = e00_baseline.app_trace(["--behavior", "off"], runs_root=tmp_path / "runs")
    assert code == 0 and not (tmp_path / "sessions").exists() and not (out / "session.json").exists()


def test_interrupter_fires_once_per_new_audible_utterance(tmp_path, monkeypatch):
    import asyncio
    import time

    from loopy_feasibility import e00_interrupter as ei

    calls = []

    async def fake_interrupt(socket):
        calls.append(time.monotonic())
        return {"ok": True}

    monkeypatch.setattr(ei, "interrupt", fake_interrupt)
    events = tmp_path / "app_events.jsonl"
    events.write_text(json.dumps({"event_type": "sdk_enqueue", "utterance": "old", "t_ms": 0}) + "\n")

    def row(utterance):
        now = time.monotonic() * 1000
        return json.dumps({"event_type": "sdk_enqueue", "episode_id": utterance, "t_ms": now - 1600,
                           "payload": {"utterance": utterance, "predicted_audible_ms": now}}) + "\n"

    async def scenario():
        args = ei.argparse.Namespace(run_dir=tmp_path, count=2, min_delay=0.01, max_delay=0.02, seed=1,
                                     socket=str(tmp_path / "sock"), log=None)
        task = asyncio.create_task(ei.main_async(args))
        await asyncio.sleep(0.1)
        ended = json.dumps({"event_type": "receipt", "episode_id": "u0",
                            "payload": {"kind": "turn_end"}}) + "\n"
        with events.open("a") as out:
            for line in (ended, row("u0"), row("u1"), row("u1"), json.dumps({"event_type": "tick"}) + "\n",
                         row("u2"), row("u3")):
                out.write(line)
                out.flush()
                await asyncio.sleep(0.05)
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(scenario()) == 0
    fired = [json.loads(line) for line in (tmp_path / "interrupts.jsonl").read_text().splitlines()]
    assert fired[0] == {"skipped": "u0", "reason": "turn_already_ended", "delay_s": fired[0]["delay_s"]}
    assert [f["utterance"] for f in fired[1:]] == ["u1", "u2"] and len(calls) == 2  # "old" predates arming


def test_er_gate_inputs_are_recorded(tmp_path):
    import loopy.perception.fusion as loopy_fusion

    rec = sr.SessionRecorder(tmp_path)
    assert rec.install((("loopy.perception.fusion", "PoseHistory", "sample", "_pose_sample"),
                        ("loopy.perception.fusion", "PoseHistory", "max_speed", "_pose_speed"))) == []
    try:
        history = loopy_fusion.PoseHistory()
        for i in range(30):
            history.sample(10 + i * .01, 0.0, 1.0, 2.0)
        history.sample(10.5, np.float64(0.0), 1.0, 2.0)  # the robot writer's numpy pose is kept since 6c48dc5
        history.sample(10.6, True, 1.0, 2.0)  # a boolean is still refused, and the refusal is recorded
        assert history.max_speed(10.05, 10.2) == 0.0
    finally:
        rec.close()
    rows = [json.loads(line) for line in (tmp_path / "er_gate.jsonl").read_text().splitlines()]
    refused = [r for r in rows if r["kind"] == "pose_sample_refused"]
    assert [r["at"] for r in refused] == [10.6] and refused[0]["types"][1] == "bool"
    speed = [r for r in rows if r["kind"] == "max_speed"][0]
    assert speed["result"] == 0.0 and speed["in_window"] > 10 and speed["max_gap"] < .02

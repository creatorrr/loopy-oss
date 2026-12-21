"""Ring 0: offline Robotics ER vertical slice. Real Supervisor, output boundary and
motion writer; a scripted in-memory ER socket; a fake clock. No cloud or robot."""
from __future__ import annotations

import asyncio
import base64
import datetime
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from loopy.contracts.observations import PoseObservation
from loopy.motion.body import BodyState
from loopy.motion.motion import Motion
from loopy.perception.fusion import (
    POSE_FIELDS,
    Calibration,
    ErRequest,
    FactRings,
    Frame,
    GeometryPolicy,
    PoseHistory,
    Segmenter,
    describe_bearing,
    doa_bearing,
    jpeg_size,
    validate_look,
)
from loopy.providers.er import (
    Budget,
    Embodied,
    ErConfig,
    ErSession,
    Trace,
    setup_message,
)
from loopy.runtime.runtime import Channel, Effect, Scope, Source, State
from tests.test_loopy_host import command, rig, sleep, until, wake

JPEG = cv2.imencode(".jpg", np.full((360, 640, 3), 90, np.uint8))[1].tobytes()
ZERO_POSE = (0.0,) * 9


class Wire:
    """In-memory ER socket. The responder decides tool calls per ordered turn."""

    def __init__(self, server):
        self.server = server
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []
        self.closed = False

    async def send(self, raw):
        message = json.loads(raw)
        self.sent.append(message)
        self.server.receive(self, message)

    async def recv(self):
        item = await self.inbox.get()
        if isinstance(item, BaseException):
            raise item
        return json.dumps(item)

    async def close(self):
        self.closed = True

    def push(self, event):
        self.inbox.put_nowait(event)

    def turns(self, complete=True):
        return [m["clientContent"] for m in self.sent
                if "clientContent" in m and m["clientContent"]["turnComplete"] is complete]


class Server:
    """Replies with the responder's calls after each complete turn or audio end."""

    def __init__(self, responder=None, *, hold=False):
        self.responder = responder or (lambda _turn: [("ack", {})])
        self.hold = hold
        self.wires: list[Wire] = []
        self.held: list[tuple[Wire, dict]] = []
        self.setups: list[dict] = []
        self.calls = 0
        self.fail_open = 0

    async def open(self):
        if self.fail_open:
            self.fail_open -= 1
            raise ConnectionError("refused")
        wire = Wire(self)
        self.wires.append(wire)
        return wire

    @property
    def wire(self):
        return self.wires[-1]

    def receive(self, wire, message):
        if "clientContent" in message and not message["clientContent"]["turnComplete"]:
            self.responder(message)  # lets a responder see audio-arm frames
        if "setup" in message:
            self.setups.append(message["setup"])
            wire.push({"setupComplete": {}})
        elif ("clientContent" in message and message["clientContent"]["turnComplete"]) or \
                message.get("realtimeInput", {}).get("audioStreamEnd"):
            if self.hold:
                self.held.append((wire, message))
            else:
                self.reply(wire, message)
        elif "toolResponse" in message:
            wire.push({"serverContent": {"turnComplete": True},
                       "usageMetadata": {"promptTokenCount": 1000, "responseTokenCount": 10}})

    def reply(self, wire, message):
        calls = []
        for name, args in self.responder(message):
            self.calls += 1
            calls.append({"id": f"call-{self.calls}", "name": name, "args": args})
        wire.push({"toolCall": {"functionCalls": calls}})

    def release(self):
        held, self.held = self.held, []
        for wire, message in held:
            self.reply(wire, message)


def config(**changes):
    return ErConfig(**{"mode": "on", "heartbeat_s": 0, "paid_tier": True, **changes})


def embodied_factory(server, now, trace=None, calibration="pinhole", live_decided=lambda _: True, **changes):
    async def instant(_seconds):
        await asyncio.sleep(0)

    def build(host):
        return Embodied(host.runtime, host.outputs, host.hub, host.motion, server.open, config=config(**changes),
                        calibration=Calibration.pinhole() if calibration == "pinhole" else calibration,
                        clock=lambda: now[0], trace=trace, audible=lambda: host.outputs.speech_audible,
                        live_decided=live_decided,
                        session_sleep=instant, today=lambda: datetime.date(2026, 9, 24))
    return build


async def engaged(host, motion, now):
    await wake(host)
    start = motion.now
    for tick in range(1, 501):
        motion.step(start + tick * .02, .02)
    assert motion.body.state == BodyState.AWAKE
    now[0] = max(now[0], motion.now)  # one clock domain for the writer and the host
    await until(lambda: host.embodied.session is not None and host.embodied.session.idle)


def publish_frame(host, now, *, quiet=True):
    """A frame with the writer's commanded pose, after quiet pose coverage around it."""
    pose = tuple(getattr(host.motion.pose, f) for f in POSE_FIELDS)
    start = now[0]
    now[0] += 1.0
    captured = now[0] - .15
    if quiet:
        for i in range(1, 61):  # through receipt plus the gate's margin
            host.embodied.poses.sample(start + i * .02, pose[0], pose[1], pose[2])
    return host.hub.publish_video(JPEG, captured_at=captured, pose=PoseObservation(pose, captured, "commanded_target"))


def say(host, text, live_id="e:0:u:1", provisional=False):
    host.observe_provider("user_text", utterance="e:0:a:0", at=0, text=text, user_id=1,
                          user_utterance=live_id, provisional=provisional)


def responses(wire):
    return [r for m in wire.sent if "toolResponse" in m for r in m["toolResponse"]["functionResponses"]]


def look_at_frame(y=500, x=750):
    seen = []

    def responder(message):
        parts = message["clientContent"]["turns"][0]["parts"] if "clientContent" in message else []
        seen.extend(int(p["text"][7:-1]) for p in parts if p.get("text", "").startswith("[FRAME "))
        if not message.get("clientContent", {"turnComplete": True})["turnComplete"]:
            return None  # audio-arm context: not a turn
        return [("look_at_point", {"frame": seen[-1] if seen else 1, "y": y, "x": x, "label": "mug"})]
    return responder


# ----- pure fusion ------------------------------------------------------------


def test_geometry_matches_sdk_look_at_image_for_stored_pose():
    from reachy_mini.media.camera_constants import ReachyMiniWirelessCamSpecs
    from reachy_mini.utils import create_head_pose
    from reachy_mini.vision.look_at import look_at_image_pose
    from scipy.spatial.transform import Rotation

    specs = ReachyMiniWirelessCamSpecs()
    calibration = Calibration(specs.K, specs.D, 3840, 2592)
    for pose in ((0, 0, 0), (0, 10, 20), (5, -8, -30)):
        values = (pose[0], pose[1], pose[2], 0, 0, 0, 0, 0, 0)
        for y, x in ((500, 500), (300, 800), (700, 150), (30, 30), (970, 970), (30, 970)):  # corners too
            yaw, pitch = calibration.gaze(values, y, x)
            head = create_head_pose(roll=pose[0], pitch=pose[1], yaw=pose[2], degrees=True)
            matrix = look_at_image_pose(x / 1000 * 3840, y / 1000 * 2592, specs.K, specs.D, head)
            _, sdk_pitch, sdk_yaw = Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz", degrees=True)
            assert yaw == pytest.approx(sdk_yaw, abs=.5) and pitch == pytest.approx(sdk_pitch, abs=.5)


def test_pixel_right_of_centre_turns_right_and_up_pitches_up():
    calibration = Calibration.pinhole()
    yaw, pitch = calibration.gaze(ZERO_POSE, 500, 750)
    assert yaw < -5 and abs(pitch) < .5  # positive yaw is left, as look_left
    _, pitch = calibration.gaze(ZERO_POSE, 200, 500)
    assert pitch < -5  # positive pitch is down, as look_down
    turned = calibration.gaze((0, 0, 30, 0, 0, 0, 0, 0, 0), 500, 500)
    assert turned[0] == pytest.approx(30, abs=.5)


def sdk_720p() -> Calibration:
    """The SDK's K and D for the Wireless camera's 1280x720 stream, as the app gets them."""
    from reachy_mini.media.camera_constants import (
        CameraResolution,
        ReachyMiniWirelessCamSpecs,
    )
    from reachy_mini.media.camera_utils import scale_intrinsics

    specs = ReachyMiniWirelessCamSpecs()
    full, res = CameraResolution.R3840x2592at30fps.value, CameraResolution.R1280x720at30fps.value
    return Calibration(scale_intrinsics(specs.K, full[:2], res[:2], res[3]), specs.D, 1280, 720)


def test_measured_focal_lengths_shrink_the_sdk_look_offsets():
    """pitch-calibration-2026-09-28: the SDK's 720p K (fx 667, fy 556) turns pixel offsets into
    ~1.3x too much yaw and ~1.55x too much pitch; the measured modes use fx 862, fy 868."""
    from loopy.perception.fusion import MEASURED_FOCAL_720P
    sdk = sdk_720p()
    assert sdk.with_measured_focal("sdk") is sdk
    assert sdk.K[1, 1] / sdk.K[0, 0] == pytest.approx(.834, abs=.005)  # anisotropic: the bug
    measured, pitch_only = sdk.with_measured_focal("measured"), sdk.with_measured_focal("measured-pitch")
    assert measured.source == "sdk+measured" and pitch_only.source == "sdk+measured-pitch"
    assert (measured.K[0, 0], measured.K[1, 1]) == MEASURED_FOCAL_720P and not measured.D.any()
    assert pitch_only.K[0, 0] == sdk.K[0, 0] and pitch_only.K[1, 1] == MEASURED_FOCAL_720P[1]
    assert (measured.K[0, 2], measured.K[1, 2]) == (sdk.K[0, 2], sdk.K[1, 2])
    cx, cy = sdk.K[0, 2], sdk.K[1, 2]
    below = (1000 * (cy + 150) / 720, 1000 * cx / 1280)  # 150 px below the principal point
    right = (1000 * cy / 720, 1000 * (cx + 250) / 1280)  # 250 px right of it
    _, pitch_sdk = sdk.gaze(ZERO_POSE, *below)
    _, pitch_measured = measured.gaze(ZERO_POSE, *below)
    assert pitch_sdk == pytest.approx(math.degrees(math.atan(150 / sdk.K[1, 1])), abs=.3)
    assert pitch_measured == pytest.approx(math.degrees(math.atan(150 / 868)), abs=.05)
    assert pitch_only.gaze(ZERO_POSE, *below)[1] == pytest.approx(pitch_measured, abs=.05)
    yaw_sdk, _ = sdk.gaze(ZERO_POSE, *right)
    assert measured.gaze(ZERO_POSE, *right)[0] == pytest.approx(-math.degrees(math.atan(250 / 862)), abs=.05)
    assert pitch_only.gaze(ZERO_POSE, *right)[0] == pytest.approx(yaw_sdk, abs=.3)  # yaw kept (no distortion)
    for mode, size in (("measured", (640, 360)), ("bogus", (1280, 720))):
        with pytest.raises(ValueError):
            Calibration(sdk.K, None, *size).with_measured_focal(mode)


def test_measured_focal_admits_a_look_the_sdk_calibration_sends_into_the_shell():
    """A level frame, target low in it: the SDK's fy asks for a pitch past the head's reach."""
    from loopy.motion.reach import PITCH_REACH
    from loopy.perception.fusion import FrameRef
    sdk = sdk_720p()
    ref = FrameRef(7, "f7", 10.0, 640, 360, (0.0, -5.0, 0.0, 0, 0, 0, 0, 0, 0), "commanded_target", 10.01)
    request = ErRequest("r1", "utterance", "transcript", Scope(1, 0), 1, 9.0, 20.0, "u", 1, True, None, (ref,), ())
    poses = PoseHistory()
    for i in range(60):
        poses.sample(9.4 + i * .02, 0, -5, 0)
    args = {"frame": 7, "y": 900, "x": 1000 * sdk.K[0, 2] / 1280}
    before = validate_look(request, args, now=11, poses=poses, calibration=sdk, policy=GeometryPolicy())
    after = validate_look(request, args, now=11, poses=poses, calibration=sdk.with_measured_focal("measured"),
                          policy=GeometryPolicy())
    assert before.reason == "out_of_reach" and before.pitch > PITCH_REACH
    assert after.status == "commanded" and 10 < after.pitch < PITCH_REACH


def test_app_er_calibration_flag_defaults_to_the_sdk_and_needs_the_wireless_720p_stream(caplog):
    import loopy.runtime.app as loopy_app

    args = loopy_app.parser().parse_args([])
    assert args.er_calibration == "sdk"
    with pytest.raises(ValueError, match="er-calibration"):
        loopy_app.validate_args(loopy_app.parser().parse_args(["--er-calibration", "measured"]))
    sdk = sdk_720p()

    def mini(name, resolution=(1280, 720)):
        specs = type("Specs", (), {"name": name})()
        camera = type("Camera", (), {"K": sdk.K, "D": sdk.D, "resolution": resolution, "camera_specs": specs})()
        return type("Mini", (), {"media": type("Media", (), {"camera": camera})()})()

    assert loopy_app.camera_calibration(mini("wireless")).source == "sdk"  # default unchanged
    assert loopy_app.camera_calibration(mini("wireless"), "measured").K[1, 1] == 868.0
    assert loopy_app.camera_calibration(mini("wireless"), "measured-pitch").K[0, 0] == sdk.K[0, 0]
    for other in (mini("lite"), mini("wireless", (1920, 1080))):
        kept = loopy_app.camera_calibration(other, "measured")
        assert kept.source == "sdk" and kept.K[1, 1] == sdk.K[1, 1]
    assert "keeping the SDK's intrinsics" in caplog.text


def test_quiet_head_gate_uses_the_frame_capture_window():
    poses, calibration, policy = PoseHistory(), Calibration.pinhole(), GeometryPolicy()
    frame = type("R", (), {})
    ref = __import__("loopy.perception.fusion", fromlist=["*"]).FrameRef(7, "f7", 10.0, 640, 360, ZERO_POSE, "commanded_target")
    request = ErRequest("r1", "utterance", "transcript", Scope(1, 0), 1, 9.0, 20.0, "u", 1, True, None,
                        (ref,), ())
    args = {"frame": 7, "y": 500, "x": 500, "label": "x"}
    assert validate_look(request, args, now=11, poses=poses, calibration=calibration,
                         policy=policy).reason == "untrusted_geometry"  # no coverage
    for i in range(60):
        poses.sample(9.4 + i * .02, 0, 0, i * .02 * 20)  # 20 deg/s sweep
    assert validate_look(request, args, now=11, poses=poses, calibration=calibration,
                         policy=policy).reason == "untrusted_geometry"
    still = PoseHistory()
    for i in range(60):
        still.sample(9.4 + i * .02, 0, 0, 0)
    assert validate_look(request, args, now=11, poses=still, calibration=calibration,
                         policy=policy).status == "commanded"
    assert validate_look(request, {**args, "frame": 8}, now=11, poses=still, calibration=calibration,
                         policy=policy).reason == "unknown_frame"
    assert validate_look(request, {**args, "y": 1200}, now=11, poses=still, calibration=calibration,
                         policy=policy).reason == "invalid_arguments"
    assert validate_look(request, args, now=11, poses=still, calibration=None,
                         policy=policy).reason == "no_calibration"
    del frame


def test_quiet_head_gate_accepts_the_live_writers_numpy_pose():
    """2026-09-27 on the robot: Motion.pose fields are numpy.float64; all were refused."""
    import numpy as np

    from loopy.perception.fusion import _finite
    poses, calibration, policy = PoseHistory(), Calibration.pinhole(), GeometryPolicy()
    ref = __import__("loopy.perception.fusion", fromlist=["*"]).FrameRef(7, "f7", 10.0, 640, 360, ZERO_POSE, "commanded_target")
    request = ErRequest("r1", "utterance", "transcript", Scope(1, 0), 1, 9.0, 20.0, "u", 1, True, None,
                        (ref,), ())
    for i in range(60):
        poses.sample(9.4 + i * .02, np.float64(0.1), np.float64(-12.3), np.float64(4.5))
    assert poses.max_speed(9.65, 10.1) == 0.0
    assert validate_look(request, {"frame": 7, "y": 500, "x": 500, "label": "x"}, now=11, poses=poses,
                         calibration=calibration, policy=policy).status == "commanded"
    assert not _finite(True) and not _finite(np.bool_(True)) and not _finite(np.float64("nan"))
    assert not _finite("1") and _finite(np.int64(3), np.float32(0.5), 2, 2.5)


def wide_look(frame_body, yaw=45.0):
    """A quiet frame whose centre is at world yaw ``yaw``, level, exposed with the body at ``frame_body``."""
    from loopy.perception.fusion import FrameRef
    ref = FrameRef(7, "f7", 10.0, 640, 360, (0.0, 0.0, yaw, frame_body, 0, 0, 0, 0, 0), "commanded_target", 10.01)
    request = ErRequest("r1", "utterance", "transcript", Scope(1, 0), 1, 9.0, 20.0, "u", 1, True, None, (ref,), ())
    poses = PoseHistory()
    for i in range(60):
        poses.sample(9.4 + i * .02, 0, 0, yaw)
    return request, poses


@pytest.mark.parametrize("frame_body, live_body, expected", [
    (0.0, 15.0, "commanded"),  # the body has turned toward it since: reachable now
    (15.0, 0.0, "out_of_reach"),  # the body has turned back: the writer would clip it
    (15.0, None, "commanded"),  # no live body given: the frame's own
])
def test_look_reach_is_judged_from_the_body_the_writer_will_turn_from(frame_body, live_body, expected):
    """S6: the writer clamps the head against its live body, so a look's reach is judged from
    that body when admitted, as a track's is (Motion.gaze_reachable), not the frame's body."""
    from loopy.motion.reach import reach_yaw
    # World yaw 30 is past the head's (worst-case) reach from body 0, not from 15.
    assert 30 - 15 < reach_yaw(0) < 30
    request, poses = wide_look(frame_body, yaw=30.0)
    look = validate_look(request, {"frame": 7, "y": 500, "x": 500}, now=11, poses=poses,
                         calibration=Calibration.pinhole(), policy=GeometryPolicy(), body=live_body)
    assert (look.reason or look.status) == expected and look.yaw == pytest.approx(30, abs=.5)


@pytest.mark.parametrize("frame_body, live_body, yaw, assist, admitted", [
    (0.0, 15.0, 30.0, False, True),  # 30 is past the head's own reach from body 0, not from 15
    (15.0, 0.0, 30.0, False, False),
    (0.0, 0.0, 55.0, False, False),
    (0.0, 0.0, 55.0, True, True),  # ER's look is pinned: the assist turns the body for it
])
async def test_er_judges_a_looks_reach_from_the_live_body_and_as_a_pinned_look(frame_body, live_body, yaw, assist,
                                                                                admitted):
    from dataclasses import replace
    now, server = [100.0], Server(look_at_frame(500, 500))
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        host.embodied.policy = GeometryPolicy(body_assist=assist)
        motion.pose = replace(motion.pose, yaw=yaw, body=frame_body)  # the frame's centre is at world yaw `yaw`
        publish_frame(host, now)
        motion.pose = replace(motion.pose, body=live_body)  # where the body is by the time ER answers
        now[0] += .2
        say(host, "Loopy, look at the mug")
        await until(lambda: responses(server.wire))
        if admitted:
            assert responses(server.wire)[0]["response"] == {"status": "commanded"}
            intent = motion.intents.get_nowait()
            assert intent.action == "look_at" and intent.value == pytest.approx(yaw, abs=.5)
        else:
            assert responses(server.wire)[0]["response"] == {"status": "rejected", "reason": "out_of_reach"}
            assert motion.intents.empty()


def test_bounded_retention_and_jpeg_header():
    rings = FactRings()
    assert jpeg_size(JPEG) == (640, 360)
    for i in range(50):
        rings.publish(Frame(f"f{i}", "camera", float(i), float(i), i + 10., i + 1, 640, 360, None, None, JPEG))
    assert rings.sizes()["frame"] == 12 and rings.published["frame"] == 50


def test_segmenter_mints_local_ids_and_bearing_convention():
    segmenter = Segmenter()
    loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
    quiet = bytes(640)
    events, t = [], 0.0
    for _ in range(20):
        t += .02
        events += segmenter.feed(loud, t, echo=False)
    for _ in range(40):
        t += .02
        events += segmenter.feed(quiet, t, echo=False)
    assert [e[:2] for e in events] == [("onset", "u1"), ("end", "u1")]
    assert doa_bearing(0) == 90 and doa_bearing(math.pi) == -90 and doa_bearing(math.pi / 2) == 0
    assert "ahead or behind" in describe_bearing(doa_bearing(math.pi / 2))


def test_setup_has_no_search_and_blocking_tools_and_requires_paid_tier():
    setup = setup_message(config(), None)["setup"]
    assert all(set(tool) == {"functionDeclarations"} for tool in setup["tools"])
    assert {d["behavior"] for t in setup["tools"] for d in t["functionDeclarations"]} == {"BLOCKING"}
    assert "googleSearch" not in json.dumps(setup) and "googleMaps" not in json.dumps(setup)
    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]
    assert setup["contextWindowCompression"]["triggerTokens"] < 131072
    assert setup_message(config(), "h")["setup"]["sessionResumption"] == {"handle": "h"}
    with pytest.raises(ValueError, match="paid-tier"):
        ErConfig()


def test_audio_arm_alone_asks_for_the_english_transcription_hint():
    assert "inputAudioTranscription" not in setup_message(config(), None)["setup"]
    setup = setup_message(config(arm="audio"), None)["setup"]
    assert setup["realtimeInputConfig"] == {"automaticActivityDetection": {"disabled": False}}
    assert setup["inputAudioTranscription"] == {
        "languageCodes": ["en-US"], "customVocabulary": ["Loopy", "Hey Loopy", "Diwank"]}


def test_budget_persists_and_doubles_price_in_2027(tmp_path):
    path = tmp_path / "er-budget.json"
    budget = Budget(1.0, path, lambda: datetime.date(2026, 9, 24))
    assert budget.charge({"promptTokenCount": 1_000_000, "responseTokenCount": 0}) == pytest.approx(1.0)
    budget.save(0.0)
    budget.writer.close()  # writes happen off the event loop
    assert Budget(1.0, path, lambda: datetime.date(2026, 9, 24)).exhausted
    path.write_text('{"2026-09-24": -5}')  # a ledger we cannot trust fails closed
    assert Budget(1.0, path, lambda: datetime.date(2026, 9, 24)).exhausted
    path.write_text('{"2026-09-24": 0.5}')
    assert not Budget(1.0, path, lambda: datetime.date(2026, 9, 25)).exhausted
    late = Budget(100, None, lambda: datetime.date(2027, 1, 1))
    assert late.charge({"promptTokenCount": 1_000_000, "thoughtsTokenCount": 100_000}) == pytest.approx(3.0)


# ----- host vertical slice ----------------------------------------------------


async def test_transcript_arm_admits_a_look_and_returns_an_honest_receipt(tmp_path):
    now, server = [100.0], Server(look_at_frame())
    trace = Trace(tmp_path / "er.jsonl", clock=lambda: now[0])
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, trace)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        video = publish_frame(host, now)
        now[0] += .2
        say(host, "Loopy, look at the mug")
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"] == {"status": "commanded"}
        turn = server.wire.turns()[0]["turns"][0]["parts"]
        assert turn[2] == {"text": f"[FRAME {video.sequence}]"} and "inlineData" in turn[3]
        assert turn[-2] == {"text": "[USER] Loopy, look at the mug"}
        intent = motion.intents.get_nowait()
        assert intent.action == "look_at" and intent.value < -5 and abs(intent.pitch) < 1
        assert intent.effect.source == Source.EMBODIED and host.runtime.permits(intent.effect)
        await until(lambda: host.embodied.session.state == "idle")
        status = host.status()["embodied"]
        assert status["counts"]["commanded"] == 1 and status["spent_today_usd"] > 0
        assert host.runtime.snapshot.state == State.ENGAGED
        request = next(e for e in trace.events if e["kind"] == "request")
        assert request["addressed"] is True and request["frames"] == [video.sequence]
    text = (tmp_path / "er.jsonl").read_text()
    assert "mug" not in text.replace('"label": "mug"', "")  # label only, never the transcript
    assert "inlineData" not in text and JPEG[:20].hex() not in text and "Loopy, look" not in text


async def test_shadow_mode_never_moves_but_reports_commanded_to_er():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, mode="shadow")) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look at that")
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"] == {"status": "commanded"}
        assert motion.intents.empty() and host.embodied.counts["shadow"] == 1


async def test_transcript_correction_and_expiry_reject_the_old_bundle():
    now, server = [100.0], Server(look_at_frame(), hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look at the mug")
        await until(lambda: server.held)
        say(host, "look at the plant")  # a corrected final for the same utterance
        server.release()
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"] == {"status": "rejected", "reason": "stale"}
        await until(lambda: host.embodied.session.state == "idle")
        publish_frame(host, now)
        say(host, "and the notebook", live_id="e:0:u:2")
        await until(lambda: len(server.held) == 1)
        now[0] += 9  # past request_ttl
        server.release()
        await until(lambda: len(responses(server.wire)) == 2)
        assert responses(server.wire)[1]["response"]["reason"] == "stale"
        assert motion.intents.empty()


async def test_wrong_generation_and_unknown_frames_are_rejected():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look")
        await until(lambda: host.embodied.counts["commanded"] == 1)
        entry = next(iter(host.embodied._ledger.values()))
        entry.status, entry.acted = "sent", False
        call = {"id": "late", "name": "look_at_point", "args": {"frame": 1, "y": 1, "x": 1, "label": "x"}}
        stale = host.embodied.on_calls(entry.request, 999, [call])
        assert stale[0]["response"]["reason"] == "wrong_generation"
        bogus = host.embodied.on_calls(entry.request, entry.request.generation,
                                       [{**call, "id": "bogus", "args": {**call["args"], "frame": 9999}}])
        assert bogus[0]["response"]["reason"] == "unknown_frame"


async def test_live_ownership_holds_in_both_arrival_orders():
    now, server = [100.0], Server(look_at_frame(), hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        scope = host.runtime.snapshot.scope
        # Live first: its gaze lease makes the later ER look busy.
        primary = Effect("live-look", scope, Source.PRIMARY, Channel.MOTION, "look_left", now[0] + 5)
        assert host.outputs.motion(primary).startswith("Queued")
        motion.step(motion.now + .02, .02)
        publish_frame(host, now)
        say(host, "look at the mug")
        await until(lambda: server.held)
        server.release()
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"] == {"status": "rejected", "reason": "busy"}
        # ER first: Live's later named action preempts and revokes it.
        host.runtime.revoke_effect("live-look")
        motion.step(motion.now + .02, .02)
        await until(lambda: host.embodied.session.state == "idle")
        publish_frame(host, now)
        say(host, "now the plant", live_id="e:0:u:2")
        await until(lambda: server.held)
        server.release()
        await until(lambda: host.embodied.counts["commanded"] == 1)
        er = motion.intents.get_nowait().effect
        motion.intents.put_nowait(__import__("loopy.motion.motion", fromlist=["*"]).Intent("look_at", 10, motion.now, 3, effect=er))
        motion.step(motion.now + .02, .02)
        later = Effect("live-2", host.runtime.snapshot.scope, Source.PRIMARY, Channel.MOTION, "look_right", now[0] + 5)
        assert host.outputs.motion(later).startswith("Queued")
        assert not host.runtime.permits(er) and host.runtime.permits(later)


async def test_cancellation_after_admission_revokes_the_effect():
    now, server = [100.0], Server(look_at_frame())
    server_receive = server.receive

    def no_turn_end(wire, message):
        if "toolResponse" not in message:
            server_receive(wire, message)
    server.receive = no_turn_end
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look at the mug")
        await until(lambda: host.embodied.counts["commanded"] == 1)
        effect = motion.intents.get_nowait().effect
        assert host.runtime.permits(effect)
        server.wire.push({"toolCallCancellation": {"ids": ["call-1"]}})
        await until(lambda: host.embodied.counts["cancelled"] == 1)
        assert not host.runtime.permits(effect) and host.embodied.counts["revoked"] == 1


async def test_er_failure_leaves_the_supervisor_engaged_and_stops_after_looping():
    now, server = [100.0], Server()
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        server.fail_open = 100
        server.wire.push(ConnectionError("lost"))
        await until(lambda: host.embodied.fault == "er_reconnect_limit", timeout=3)
        assert host.runtime.snapshot.state == State.ENGAGED and host.provider is not None
        assert host.status()["embodied"]["running"] is False


async def test_socket_loss_abandons_and_revokes_while_go_away_resumes():
    now, server = [100.0], Server(look_at_frame())
    server_receive = server.receive

    def no_turn_end(wire, message):
        if "toolResponse" not in message:
            server_receive(wire, message)
    server.receive = no_turn_end
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        first = server.wire
        first.push({"sessionResumptionUpdate": {"resumable": True, "newHandle": "handle-1"}})
        publish_frame(host, now)
        say(host, "look at the mug")
        await until(lambda: host.embodied.counts["commanded"] == 1)
        effect = motion.intents.get_nowait().effect
        first.push(ConnectionError("lost"))
        await until(lambda: len(server.wires) == 2 and host.embodied.session.idle)
        assert not host.runtime.permits(effect) and host.embodied.session.metrics["abandoned"] == 1
        assert server.setups[-1]["sessionResumption"] == {"handle": "handle-1"}
        server.receive = server_receive
        server.wire.push({"goAway": {"timeLeft": "5s"}})
        await until(lambda: len(server.wires) == 3 and host.embodied.session.idle)
        assert host.embodied.session.generation == 3 and host.embodied.session.metrics["go_away"] == 1


async def test_busy_er_suppresses_heartbeats_and_keeps_one_pending_request():
    now, server = [100.0], Server(lambda _m: [("ack", {})], hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, heartbeat_s=1.0)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        now[0] += 1.1
        await until(lambda: server.held)  # a heartbeat is outstanding
        assert "[HEARTBEAT]" in json.dumps(server.wire.turns()[0])
        publish_frame(host, now)
        now[0] += 1.1
        await until(lambda: host.embodied.counts["suppressed"] >= 1)  # due while busy: not sent
        say(host, "look at the mug", live_id="e:0:u:1")
        say(host, "no, the plant", live_id="e:0:u:2")
        await asyncio.sleep(.03)
        assert len(server.wire.turns()) == 1
        assert host.embodied.counts["replaced"] == 1 and host.embodied._pending is not None
        server.release()
        await until(lambda: len(server.wire.turns()) == 2)
        assert "[USER] no, the plant" in json.dumps(server.wire.turns()[1])


async def test_budget_runaway_stop_closes_er_only(tmp_path):
    now, server = [100.0], Server()
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, daily_budget_usd=.0005)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "hello")
        await until(lambda: host.embodied.fault == "er_budget_exhausted", timeout=3)
        assert host.runtime.snapshot.state == State.ENGAGED


async def test_sleep_closes_er_first_and_no_audio_reaches_it_asleep():
    now, server = [100.0], Server()
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, arm="audio")) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        reply = host.command({"id": "s", "command": "sleep", "expected_epoch": host.runtime.snapshot.scope.epoch})
        assert reply["accepted"]
        assert not host.embodied.running or host.embodied.session._stopping
        await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)
        await until(lambda: not host.embodied.running)
        sent = len(server.wire.sent)
        host.ingest_audio((np.ones(320) * 9000).astype("<i2").tobytes())
        await asyncio.sleep(.03)
        assert len(server.wire.sent) == sent and server.wire.closed


async def test_audio_arm_streams_user_speech_and_ends_the_stream_locally():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, arm="audio")) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        video = publish_frame(host, now)
        await asyncio.sleep(.03)  # frame ingested by a tick
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        for _ in range(40):
            now[0] += .02
            host.ingest_audio(loud)
        await until(lambda: server.wire.turns(complete=False))
        begin = server.wire.turns(complete=False)
        assert begin and f"[FRAME {video.sequence}]" in json.dumps(begin[0])
        assert "[AUDIO]" in json.dumps(begin[0])
        for _ in range(40):
            now[0] += .02
            host.ingest_audio(bytes(640))
        await until(lambda: responses(server.wire))
        audio = [m for m in server.wire.sent if "audio" in m.get("realtimeInput", {})]
        assert len(audio) >= 40  # pre-roll plus speech; silence after end is not sent
        ends = [i for i, m in enumerate(server.wire.sent) if m.get("realtimeInput", {}).get("audioStreamEnd")]
        assert len(ends) == 1 and all(i < ends[0] for i, m in enumerate(server.wire.sent)
                                      if "audio" in m.get("realtimeInput", {}))
        assert responses(server.wire)[0]["response"] == {"status": "commanded"}
        assert motion.intents.get_nowait().action == "look_at"


async def test_er_only_busy_microphone_preserves_the_first_action_and_sends_the_followup_once():
    now, server = [100.], Server(look_at_frame(x=550), hold=True)
    factory = embodied_factory(server, now, standalone=True, fixed_camera=True, arm="audio")
    async with rig(clock=lambda: now[0], embodied=factory, live=False) as (host, _, motion, _):
        await engaged(host, motion, now)
        publish_frame(host, now)
        first = (np.ones(320) * 1200).astype("<i2").tobytes()
        second = (np.ones(320) * 2300).astype("<i2").tobytes()

        def speak(chunk):
            for pcm in [chunk] * 15 + [bytes(640)] * 40:
                now[0] += .02
                host.ingest_audio(pcm)

        speak(first)
        await until(lambda: server.held)
        speak(second)
        assert len(server.wire.turns(complete=False)) == 1
        server.release()
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"] == {"status": "commanded"}
        assert motion.intents.get_nowait().action == "look_at"

        server.hold = False
        server.responder = lambda _: [("ack", {})]
        for _ in range(75):
            now[0] += .04
            host.embodied.tick()
            # Subthreshold microphone samples taken during replay must stay out.
            host.ingest_audio((np.ones(320) * 5).astype("<i2").tobytes())
            await asyncio.sleep(0)
        await until(lambda: len(responses(server.wire)) == 2)
        streams = [[]]
        for message in server.wire.sent:
            realtime = message.get("realtimeInput", {})
            if "audio" in realtime:
                streams[-1].append(base64.b64decode(realtime["audio"]["data"]))
            if realtime.get("audioStreamEnd"):
                streams.append([])
        assert len(streams) == 3 and not streams[-1]
        replay = np.frombuffer(b"".join(streams[1]), dtype="<i2")
        assert set(replay) == {0, 2300}
        assert np.count_nonzero(replay) == 15 * 320
        assert len(server.wire.turns(complete=False)) == 2


@pytest.mark.parametrize("discard", ("expire", "interrupt", "sleep", "disconnect"))
async def test_er_only_discards_stale_buffered_speech(discard):
    now, server = [100.], Server(hold=True)
    factory = embodied_factory(server, now, standalone=True, fixed_camera=True, arm="audio")
    async with rig(clock=lambda: now[0], embodied=factory, live=False) as (host, _, motion, _):
        await engaged(host, motion, now)
        assert command(host, "er-prompt", text="look up")["accepted"]
        await until(lambda: server.held)
        for pcm in [(np.ones(320) * 2300).astype("<i2").tobytes()] * 15 + [bytes(640)] * 40:
            now[0] += .02
            host.ingest_audio(pcm)
        assert host.embodied._buffered_audio.sealed
        if discard == "expire":
            now[0] += host.embodied.config.pending_ttl
        elif discard == "interrupt":
            command(host, "interrupt")
        elif discard == "sleep":
            await sleep(host)
        else:
            server.wire.push(ConnectionError("lost"))
            await until(lambda: len(server.wires) == 2 and host.embodied.session.idle)
        host.embodied.tick()
        assert host.embodied._buffered_audio is None
        assert all(not wire.turns(complete=False) for wire in server.wires)


@pytest.mark.parametrize("audio", [False, True])
async def test_clamp_feedback_is_text_on_the_next_matching_turn_only(audio):
    now, server = [100.], Server()
    factory = embodied_factory(server, now, standalone=True, fixed_camera=True, arm="audio")
    async with rig(clock=lambda: now[0], embodied=factory, live=False) as (host, _, motion, _):
        await engaged(host, motion, now)
        session = host.embodied.session
        scope = host.runtime.snapshot.scope
        session.note_motion_warning(Scope(scope.epoch - 1, scope.revision), "old warning")
        message = "Warning: requested yaw +30°, clamped to +18°."
        session.note_motion_warning(scope, message)
        assert session.idle and not server.wire.turns()
        if audio:
            for pcm in [np.full(320, 1000, dtype="<i2").tobytes()] * 12 + [bytes(640)] * 40:
                now[0] += .02
                host.ingest_audio(pcm)
        else:
            assert command(host, "er-prompt", text="hold")["accepted"]
        await until(lambda: len(responses(server.wire)) == 1 and session.idle)
        parts = server.wire.turns(complete=not audio)[0]["turns"][0]["parts"]
        assert parts[0] == {"text": "[BODY RESULT] " + message}
        assert "old warning" not in str(parts)
        assert command(host, "er-prompt", "second", text="hold")["accepted"]
        await until(lambda: len(responses(server.wire)) == 2)
        assert message not in str(server.wire.turns()[-1])


@pytest.mark.parametrize("arm", ("audio", "transcript"))
async def test_er_only_controls_without_live(arm):
    now, server = [100.], Server(look_at_frame(x=550))
    factory = embodied_factory(server, now, standalone=True, fixed_camera=True, arm=arm, live_decided=lambda _: False)
    async with rig(clock=lambda: now[0], embodied=factory, live=False, live_history_mode="reconstruct") as (host, _, motion, created):
        host.embodied.live_ready = lambda: False
        assert not command(host, "er-prompt", "asleep", text="look")["accepted"]
        await engaged(host, motion, now)
        publish_frame(host, now)
        status = host.status()
        assert not status["gemini_live_enabled"] and status["live_history"]["mode"] == "off"
        assert not host.capabilities.search
        assert host._history_task is None and host.continuity is None
        assert not command(host, "context", text="test")["accepted"]
        # Soft laptop speech is around 0.006 RMS here. A brief transient alone
        # must not open a turn, and typed-only mode must ignore both.
        soft = (np.sin(np.arange(320) / 3) * 280).astype("<i2").tobytes()
        for chunk in (soft, bytes(640)):
            now[0] += .02
            host.ingest_audio(chunk)
        assert not host.embodied.session.outstanding
        for chunk in [soft] * 40 + [bytes(640)] * 40:
            now[0] += .02
            host.ingest_audio(chunk)
        if arm == "audio":
            await until(lambda: host.embodied.counts["commanded"] == 1 and host.embodied.session.idle)
            assert any("audioStreamEnd" in m.get("realtimeInput", {}) for m in server.wire.sent)
        else:
            assert not any("realtimeInput" in m for m in server.wire.sent)
        count = host.embodied.counts["commanded"]
        for _ in range(275):
            now[0] += .02
            motion.step(now[0], .02)
        publish_frame(host, now)
        result = command(host, "er-prompt", "text-turn", text="Loopy, look at the mug.")
        assert result["accepted"] and result["reason"] == "er_prompt_queued"
        assert command(host, "er-prompt", "text-turn", text="Loopy, look at the mug.") == result
        await until(lambda: len(responses(server.wire)) == count + 1)
        assert responses(server.wire)[-1]["response"] == {"status": "commanded"}
        assert len(server.wire.turns()) == 1
        assert "[USER] Loopy, look at the mug." in json.dumps(server.wire.turns())
        assert command(host, "interrupt")["accepted"]
        await sleep(host)
        await until(lambda: server.wire.closed)
        assert host.provider is None and not created and not host._pending_audio
        await wake(host, "wake-again")
        await until(lambda: len(server.wires) == 2)
        assert host.provider is None


def test_er_only_argument_defaults_and_paid_gate():
    from loopy.runtime.app import provider_factory
    from loopy.runtime.arguments import parser, validate_args

    for flags, expected in (([], ("off", "transcript", 2.)),
                            (["--er-only", "--er-paid-tier"], ("on", "audio", 0.)),
                            (["--er-only", "--er-paid-tier", "--er", "shadow", "--er-arm", "transcript",
                              "--er-heartbeat", "1"], ("shadow", "transcript", 1.))):
        args = parser().parse_args(flags)
        validate_args(args)
        assert (args.er, args.er_arm, args.er_heartbeat) == expected
        assert (provider_factory(args, "unused") is None) == args.er_only
    with pytest.raises(ValueError, match="paid-tier"):
        validate_args(parser().parse_args(["--er-only"]))


def test_managed_er_only_settings_preserve_input_overrides(tmp_path):
    from loopy.runtime import config
    from loopy.runtime.arguments import parser, validate_args

    settings = {"mode": "simulator", "er_only": True, "er_paid_tier": True, "er_pose_goals": True}
    for override, expected in (({}, ("on", "audio", 0.)),
                               ({"er": "shadow", "er_arm": "transcript", "er_heartbeat": 2.}, ("shadow", "transcript", 2.))):
        flags = config.app_arguments(config.validate(settings | override), tmp_path/"ctl", tmp_path/"coord", tmp_path)
        args = parser().parse_args(flags)
        validate_args(args)
        assert (args.er, args.er_arm, args.er_heartbeat) == expected
        assert args.er_only and args.er_pose_goals and args.er_trace == tmp_path/"er.jsonl"


@pytest.mark.parametrize("panel", [False, True])
async def test_er_dashboard_sends_square_pixels_and_maps_only_the_camera(panel):
    now = [100.]
    # A 640 x 360 camera centered in the dashboard's upper panel.
    point = {"x": 383.5 * 1000 / 767, "y": (600 if panel else 215.5) * 1000 / 767}
    server = Server(lambda _: [("look_at_point", {"frame": raw.sequence, "label": "mug", **point})])
    factory = embodied_factory(server, now, standalone=True, fixed_camera=True, dashboard=True)
    async with rig(clock=lambda: now[0], embodied=factory, live=False) as (host, _, motion, _):
        await engaged(host, motion, now)
        raw = publish_frame(host, now)
        host.embodied._ingest_frame(now[0])
        assert host.embodied.rings.latest("frame") is None
        square = cv2.imencode(".jpg", np.zeros((768, 768, 3), np.uint8))[1].tobytes()
        live_image = cv2.imencode(".jpg", np.full((768, 768, 3), 120, np.uint8))[1].tobytes()
        assert host.hub.publish_hud(raw, JPEG, "native overlay", live_jpeg=live_image,
                                    live_context="Live conversation diagram", camera_rect=(64, 36, 640, 360),
                                    er_jpeg=square, er_context="ER sensor diagram")
        preview = await host.handle({"id": "preview", "command": "hud_preview"})
        assert preview["view"] == "er" and preview["context"] == "ER sensor diagram"
        host.embodied._ingest_frame(now[0])
        assert command(host, "er-prompt", "look", text="Look at the mug.")["accepted"]
        await until(lambda: responses(server.wire))
        parts = server.wire.turns()[0]["turns"][0]["parts"]
        assert base64.b64decode(next(p["inlineData"]["data"] for p in parts if "inlineData" in p)) == square
        assert any("ER sensor diagram" in p.get("text", "") for p in parts)
        assert all("Live conversation diagram" not in p.get("text", "") for p in parts)
        assert next(e for e in host.embodied.trace.events if e["kind"] == "request")["dashboard_frames"] == [raw.sequence]
        response = responses(server.wire)[0]["response"]
        if panel:
            assert response == {"status": "rejected", "reason": "outside_camera"}
            assert motion.intents.empty()
        else:
            assert response == {"status": "commanded"}
            tool = next(e for e in host.embodied.trace.events if e["kind"] == "tool_call")
            assert abs(tool["yaw"]) < .2 and abs(tool["pitch"]) < .2


async def test_audio_arm_never_streams_loopys_own_voice():
    now, server = [100.0], Server()
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, arm="audio")) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        host.embodied.audible = lambda: True
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        for _ in range(40):
            now[0] += .02
            host.ingest_audio(loud)
        assert not [m for m in server.wire.sent if "realtimeInput" in m or "clientContent" in m]
        assert host.embodied.counts["echo_utterances"] == 1
        # Barge-in over Loopy reaches ER as Live's transcript, direction unknown.
        say(host, "stop, look here")
        await until(lambda: server.wire.turns())
        assert "direction unknown" in json.dumps(server.wire.turns()[0])


async def test_behavior_controller_must_be_off():
    now, server = [100.0], Server()
    with pytest.raises(ValueError, match="behavior controller off"):
        async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now),
                       behavior_options={"mode": "shadow"}):
            pass


def test_er_session_refuses_submission_unless_idle():
    session = ErSession(lambda: None, config(), handler=None, budget=Budget(1))
    request = ErRequest("r", "heartbeat", "vision", Scope(1, 0), 0, 0, 1, None, None, None, None, (), ())
    assert not session.submit(request, [])


async def test_audio_arm_speech_during_a_heartbeat_uses_the_transcript_and_pauses_heartbeats():
    now, server = [100.0], Server(look_at_frame(), hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, arm="audio", heartbeat_s=1.0)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        now[0] += 1.1
        await until(lambda: server.held)  # heartbeat outstanding
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        for chunk in [loud] * 20 + [bytes(640)] * 40:
            now[0] += .02
            host.ingest_audio(chunk)
        say(host, "look at the mug")  # arrives while the heartbeat still holds the socket
        assert host.embodied.counts["audio_fallbacks"] == 1
        assert not [m for m in server.wire.sent if "realtimeInput" in m]  # never folded into the heartbeat
        server.hold = False
        server.release()
        await until(lambda: len(server.wire.turns()) == 2)
        assert "[USER] look at the mug" in json.dumps(server.wire.turns()[1])
        await until(lambda: host.embodied.session.state == "idle")
        publish_frame(host, now)
        now[0] += 1.5  # heartbeat interval passed, but speech was recent
        await asyncio.sleep(.05)
        assert len(server.wire.turns()) == 2
        now[0] += 6
        publish_frame(host, now)
        await until(lambda: len(server.wire.turns()) == 3)


async def test_audio_arm_falls_back_to_transcript_while_a_spoken_request_is_outstanding():
    now, server = [100.0], Server(look_at_frame(), hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, arm="audio")) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        for chunk in [loud] * 20 + [bytes(640)] * 40 + [loud] * 20 + [bytes(640)] * 40:
            now[0] += .02
            host.ingest_audio(chunk)
            await asyncio.sleep(0)
        await until(lambda: server.held)
        assert host.embodied.counts["audio_fallbacks"] == 1
        audio_before = len([m for m in server.wire.sent if "realtimeInput" in m])
        say(host, "and the plant", live_id="e:0:u:9")  # Live's transcript of the second utterance
        assert host.embodied._pending is not None
        server.hold = False
        server.release()
        await until(lambda: len(server.wire.turns()) == 1 and len(responses(server.wire)) == 2)
        assert "[USER] and the plant" in json.dumps(server.wire.turns()[0])
        assert len([m for m in server.wire.sent if "realtimeInput" in m]) == audio_before


async def test_audio_arm_nudges_once_when_enabled_and_server_vad_opens_no_turn():
    now, server = [100.0], Server(lambda _m: [("ack", {})])
    server_receive = server.receive

    def ignore_audio_end(wire, message):
        if not message.get("realtimeInput", {}).get("audioStreamEnd"):
            server_receive(wire, message)
    server.receive = ignore_audio_end
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, arm="audio", audio_grace_s=5.0)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        for chunk in [loud] * 20 + [bytes(640)] * 40:
            now[0] += .02
            host.ingest_audio(chunk)
        await until(lambda: host.embodied.session.state == "reasoning")
        now[0] += 5.5
        await until(lambda: host.embodied.session.metrics["nudges"] == 1)
        await until(lambda: responses(server.wire))
        assert "finished speaking" in json.dumps(server.wire.turns()[-1])


@pytest.mark.parametrize("argv, message", [
    (["--er", "shadow"], "paid-tier"),
    (["--er", "on", "--er-paid-tier"], "behavior off"),
    (["--er", "on", "--er-paid-tier", "--behavior", "off", "--no-camera"], "camera"),
    (["--er", "on", "--er-paid-tier", "--behavior", "off", "--er-heartbeat", ".2"], "heartbeat"),
    (["--er", "on", "--er-paid-tier", "--behavior", "off", "--er-budget-usd", "0"], "budget"),
])
def test_app_refuses_unsafe_er_configuration(argv, message):
    import loopy.runtime.app as loopy_app

    args = loopy_app.parser().parse_args(argv)
    with pytest.raises(ValueError, match=message):
        loopy_app.validate_args(args)


def test_app_builds_er_without_io(tmp_path):
    import loopy.runtime.app as loopy_app

    args = loopy_app.parser().parse_args(["--er", "shadow", "--er-paid-tier", "--behavior", "off",
                                          "--er-trace", str(tmp_path / "t.jsonl")])
    loopy_app.validate_args(args)
    build = loopy_app.embodied_factory(args, "not-a-key", Calibration.pinhole())
    assert callable(build) and not (tmp_path / "t.jsonl").exists()
    assert loopy_app.camera_calibration(object()) is None  # no SDK camera: gaze stays rejected



# ----- review round 1 regressions ---------------------------------------------


def no_turn_end(server):
    receive = server.receive

    def patched(wire, message):
        if "toolResponse" not in message:
            receive(wire, message)
    server.receive = patched
    return receive


async def admitted(host, server, now, text="look at the mug", live_id="e:0:u:1"):
    publish_frame(host, now)
    before = host.embodied.counts["commanded"]
    say(host, text, live_id=live_id)
    await until(lambda: host.embodied.counts["commanded"] == before + 1)
    return host.motion.intents.get_nowait().effect


async def test_interrupted_turn_revokes_and_waits_for_its_terminal_boundary():
    now, server = [100.0], Server(look_at_frame())
    restore = no_turn_end(server)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        effect = await admitted(host, server, now)
        server.wire.push({"serverContent": {"interrupted": True}})
        await until(lambda: host.embodied.session.state == "interrupted")
        assert not host.runtime.permits(effect)
        say(host, "now the plant", live_id="e:0:u:2")
        await asyncio.sleep(.03)
        assert len(server.wire.turns()) == 1  # no submission before the old turn's boundary
        server.receive = restore
        server.wire.push({"serverContent": {"turnComplete": True}})
        await until(lambda: len(server.wire.turns()) == 2)


async def test_one_action_per_request_across_messages_and_cached_duplicates():
    now, server = [100.0], Server(look_at_frame())
    no_turn_end(server)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        await admitted(host, server, now)
        tag = host.embodied.session.outstanding.frames[-1].tag
        again = {"id": "call-2", "name": "look_at_point", "args": {"frame": tag, "y": 500, "x": 300, "label": "x"}}
        server.wire.push({"toolCall": {"functionCalls": [again]}})
        server.wire.push({"toolCall": {"functionCalls": [again]}})  # a repeated id
        await until(lambda: len(responses(server.wire)) == 3)
        assert [r["response"].get("reason") for r in responses(server.wire)[1:]] == ["one_action_per_turn"] * 2
        assert motion.intents.empty()


async def test_go_away_revokes_outstanding_work_and_reconnects_by_its_deadline():
    now, server = [100.0], Server(look_at_frame())
    no_turn_end(server)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        effect = await admitted(host, server, now)
        first = server.wire
        tag = host.embodied.session.outstanding.frames[-1].tag
        first.push({"goAway": {"timeLeft": "1s"}})
        await until(lambda: host.embodied.session.metrics["go_away"] == 1)
        assert not host.runtime.permits(effect)
        first.push({"toolCall": {"functionCalls": [{"id": "late", "name": "look_at_point",
                                                    "args": {"frame": tag, "y": 1, "x": 1, "label": "x"}}]}})
        await until(lambda: len(responses(first)) == 2)
        assert responses(first)[1]["response"]["status"] == "rejected"
        now[0] += 1
        await until(lambda: len(server.wires) == 2 and host.embodied.session.idle)


async def test_budget_exhaustion_in_the_same_event_blocks_the_call():
    now, server = [100.0], Server(hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, daily_budget_usd=.5)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look")
        await until(lambda: server.held)
        tag = host.embodied.session.outstanding.frames[-1].tag
        server.wire.push({"usageMetadata": {"promptTokenCount": 1_000_000},
                          "toolCall": {"functionCalls": [{"id": "c", "name": "look_at_point",
                                                          "args": {"frame": tag, "y": 1, "x": 1, "label": "x"}}]}})
        await until(lambda: any(e["kind"] == "tool_call" for e in host.embodied.trace.events))
        call = next(e for e in host.embodied.trace.events if e["kind"] == "tool_call")
        assert (call["outcome"], call["reason"]) == ("rejected", "draining")
        await until(lambda: host.embodied.fault == "er_budget_exhausted")
        assert motion.intents.empty() and host.runtime.snapshot.state == State.ENGAGED


async def test_stop_revokes_effects_from_completed_turns():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        effect = await admitted(host, server, now)
        await until(lambda: host.embodied.session.state == "idle")
        assert host.runtime.permits(effect)
        host.embodied.stop("test")
        assert not host.runtime.permits(effect)


async def test_failing_trace_file_cannot_fault_live_or_block_sleep(tmp_path):
    now, server = [100.0], Server(look_at_frame())
    (tmp_path / "blocker").write_text("a file where the trace directory should be")
    trace = Trace(tmp_path / "blocker" / "t.jsonl", clock=lambda: now[0])
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, trace)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        await admitted(host, server, now)
        await until(lambda: trace.failed)
        assert host.runtime.snapshot.state == State.ENGAGED and host.local_fault is None
        assert host.command({"id": "s", "command": "sleep", "expected_epoch": host.runtime.snapshot.scope.epoch})["accepted"]
        await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)


async def test_rejected_resumption_handle_is_dropped():
    now, server = [100.0], Server()
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        server.wire.push({"sessionResumptionUpdate": {"resumable": True, "newHandle": "expired"}})
        receive = server.receive

        def reject_handle(wire, message):
            if "setup" in message and message["setup"]["sessionResumption"]:
                server.setups.append(message["setup"])
                wire.push({"error": {"message": "handle expired"}})
            else:
                receive(wire, message)
        server.receive = reject_handle
        await asyncio.sleep(.02)
        server.wire.push(ConnectionError("lost"))
        await until(lambda: len(server.wires) == 3 and host.embodied.session.idle)
        assert server.setups[-1]["sessionResumption"] == {}


async def test_newer_speech_and_live_motion_supersede_an_older_look():
    now, server = [100.0], Server(look_at_frame(), hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look at the mug")
        await until(lambda: server.held)
        now[0] += .1
        say(host, "no, the plant", live_id="e:0:u:2")  # pending, newer
        server.release()
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"]["reason"] == "superseded"
        await until(lambda: len(server.held) == 1)
        now[0] += .1
        primary = Effect("live-look", host.runtime.snapshot.scope, Source.PRIMARY, Channel.MOTION, "nod", now[0] + 5)
        assert host.outputs.motion(primary).startswith("Queued")
        host.runtime.revoke_effect("live-look")  # Live's move is over, but it was newer
        server.release()
        await until(lambda: len(responses(server.wire)) == 2)
        assert responses(server.wire)[1]["response"]["reason"] == "superseded"


async def test_shadow_applies_the_same_ownership_check():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, mode="shadow")) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        primary = Effect("live-look", host.runtime.snapshot.scope, Source.PRIMARY, Channel.MOTION, "look_left", now[0] + 5)
        host.outputs.last_primary_motion_at = -math.inf
        assert host.outputs.motion(primary).startswith("Queued")
        host.outputs.last_primary_motion_at = -math.inf  # isolate ownership from attention history
        motion.step(motion.now + .02, .02)
        say(host, "look at the mug")
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"] == {"status": "rejected", "reason": "busy"}


@pytest.mark.parametrize("order", ["er_first", "live_first", "no_primary_motion"])
async def test_live_decision_prevents_two_actors_serving_one_utterance(order):
    from loopy.providers.gemini_runtime import GeminiProvider
    from tests.test_gemini_runtime import Socket, nod

    now, server, socket = [100.0], Server(look_at_frame()), Socket()
    async def opener():
        return socket
    async with rig(clock=lambda: now[0], embodied=embodied_factory(
            server, now, live_decided=lambda ident: host.provider.decision_complete(ident))) as (host, _a, motion, _c):
        host._factory = lambda h: GeminiProvider(h.runtime, h.outputs, h.hub, opener, clock=lambda: now[0],
                                                on_observation=h.observe_provider)
        await engaged(host, motion, now)
        publish_frame(host, now)
        socket.push({"serverContent": {"inputTranscription": {"text": "Look at the mug"}}})
        await until(lambda: host.embodied.rings.all("transcript"))
        ident = host.provider._user_utterance
        assert not host.provider.decision_complete(ident)
        now[0] += .01
        if order == "live_first":
            socket.push(nod())
            await until(lambda: host.provider.metrics["motion_requests"] == 1)
            now[0] += .01
        # A completed holding phrase is not the end of a multi-step interaction.
        socket.push({"serverContent": {"inputTranscription": {"finished": True},
                                      "turnComplete": True, "interactionStatus": "IN_PROGRESS"}})
        await until(lambda: responses(server.wire))
        entry = next(iter(host.embodied._ledger.values()))
        assert not host.provider.decision_complete(ident)
        assert not entry.effects
        first = responses(server.wire)[0]["response"]
        assert first["status"] == ("rejected" if order == "live_first" else "deferred")
        if order == "er_first":
            now[0] += .01
            socket.push(nod())
            await until(lambda: host.provider.metrics["motion_requests"] == 1)
        if order != "no_primary_motion":
            host.runtime.revoke_effect("nod-1")  # Finished lease must not let ER take over this request.
        socket.push({"serverContent": {"turnComplete": True, "interactionStatus": "IDLE"}})
        await until(lambda: host.provider.decision_complete(ident))
        await until(lambda: host.embodied._deferred is None)
        if order == "no_primary_motion":
            assert len(entry.effects) == 1
            assert host.embodied.counts["commanded"] == 1
        else:
            assert not entry.effects and host.embodied.counts["commanded"] == 0
            assert next(iter(entry.outcomes.values())).reason == "superseded"
        assert host.runtime.snapshot.state == State.ENGAGED and host.local_fault is None


@pytest.mark.parametrize("ending", ["cancel", "expire", "interrupt", "sleep", "correction", "new_speech",
                                   "generation", "fault", "geometry"])
async def test_deferred_look_never_replays_after_invalidation(ending):
    now, server, decided = [100.0], Server(look_at_frame()), [False]
    async with rig(clock=lambda: now[0], embodied=embodied_factory(
            server, now, live_decided=lambda _: decided[0])) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look at the mug")
        await until(lambda: responses(server.wire) and host.embodied.session.idle)
        owner, generation, args, ident = host.embodied._deferred
        entry = host.embodied._ledger[owner]
        assert not entry.effects
        # A retransmission is cached, and a second call cannot allocate another slot.
        calls = [{"id": ident, "name": "look_at_point", "args": args}]
        assert host.embodied.on_calls(entry.request, generation, calls)[0]["response"]["status"] == "deferred"
        if ending == "cancel":
            host.embodied.on_cancel(entry.request, [ident])
        elif ending == "expire":
            now[0] = entry.request.valid_until + .01
        elif ending == "interrupt":
            host.runtime.interrupt()
        elif ending == "sleep":
            host.runtime.sleep()
        elif ending == "correction":
            say(host, "look at the plant")
        elif ending == "new_speech":
            now[0] += .1
            say(host, "look elsewhere", live_id="e:0:u:2")
        elif ending == "generation":
            host.embodied.session.generation += 1
        elif ending == "fault":
            host.embodied.stop("synthetic_fault")
        elif ending == "geometry":
            host.embodied.poses = PoseHistory()  # Evidence lost before actual admission.
        decided[0] = True
        host.embodied._drain_deferred()
        assert host.embodied._deferred is None
        assert not entry.effects and host.embodied.counts["commanded"] == 0


async def test_admitted_look_leases_gaze_for_look_ttl_and_a_settle_inside_its_effect():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        while motion.now + .02 <= now[0]:  # one clock for the writer and the supervisor
            motion.step(motion.now + .02, .02)
        now[0] = motion.now
        say(host, "look at the mug")
        await until(lambda: host.embodied.counts["commanded"] == 1)
        effect = next(e for entry in host.embodied._ledger.values() for e in entry.effects.values())
        applied = end = None
        for _ in range(300):
            now[0] = motion.now + .02
            motion.step(now[0], .02)
            if applied is None and motion.embodied_gaze():
                applied, end = motion.now, motion._embodied_gaze[1]
            if end is not None and motion.now < end:
                # The effect outlives the lease: expiry never cuts the look short.
                assert host.runtime.permits(effect) and motion.embodied_gaze()
        assert end == pytest.approx(applied + host.embodied.config.look_ttl + Motion.EMBODIED_SETTLE_S)
        assert effect.expires_at > end and not motion.embodied_gaze()


async def test_revoked_look_never_reaches_the_writer():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        effect = await admitted(host, server, now)
        motion.intents.put_nowait(__import__("loopy.motion.motion", fromlist=["*"]).Intent("look_at", -20, motion.now, 3, effect=effect))
        host.embodied.stop("test")
        motion.step(motion.now + .02, .02)
        assert motion.expression.gaze_yaw != -20 and not motion.expression.look_override


async def test_bookkeeping_stays_bounded():
    now, server = [100.0], Server(hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        for i in range(2000):
            say(host, f"words {i}", live_id=f"e:0:u:{i}")
        embodied = host.embodied
        assert len(embodied._live_map) <= 256 + 64 and len(embodied._versions) <= 256 + 64
        assert len(embodied._requested) <= 256 + 64 and embodied.rings.sizes()["transcript"] == 64


async def test_audio_arm_seals_on_loopys_voice_and_keeps_echo_out_of_preroll():
    now, server = [100.0], Server(look_at_frame(), hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, arm="audio")) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        for _ in range(20):
            now[0] += .02
            host.ingest_audio(loud)
        await until(lambda: host.embodied.session.state == "listening")
        host.embodied.audible = lambda: True
        now[0] += .02
        host.ingest_audio(loud)
        await until(lambda: [m for m in server.wire.sent if m.get("realtimeInput", {}).get("audioStreamEnd")])
        sent = len([m for m in server.wire.sent if "audio" in m.get("realtimeInput", {})])
        for _ in range(10):
            now[0] += .02
            host.ingest_audio(loud)
        await asyncio.sleep(.03)
        assert len([m for m in server.wire.sent if "audio" in m.get("realtimeInput", {})]) == sent
        assert len(host.embodied._preroll) == 0


async def test_direction_poller_failure_never_ends_the_app(monkeypatch):
    import loopy.devices.health as reachy_health
    import loopy.runtime.app as loopy_app

    class Broken:
        def __init__(self, _host):
            raise OSError("no route")
    monkeypatch.setattr(reachy_health, "RobotHealth", Broken)
    task = asyncio.create_task(loopy_app.direction_watch(object(), "robot"))
    await asyncio.sleep(.05)
    assert not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_transcript_correction_revokes_an_admitted_look():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        effect = await admitted(host, server, now, text="look at the mug")
        say(host, "look at the plant")  # Live corrects the same utterance
        assert not host.runtime.permits(effect)



# ----- review round 2 regressions ---------------------------------------------


async def test_interrupted_without_terminal_boundary_reconnects_instead_of_idling():
    now, server = [100.0], Server(look_at_frame())
    no_turn_end(server)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        await admitted(host, server, now)
        first = server.wire
        first.push({"serverContent": {"interrupted": True}})
        await until(lambda: host.embodied.session.state == "interrupted")
        now[0] += 3.1
        await until(lambda: len(server.wires) == 2 and host.embodied.session.idle)
        first.push({"serverContent": {"turnComplete": True}})  # too late: fenced by generation
        assert host.embodied.session.generation == 2


async def test_interrupted_and_turn_complete_in_one_frame_frees_the_socket():
    now, server = [100.0], Server(look_at_frame())
    no_turn_end(server)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        await admitted(host, server, now)
        server.wire.push({"serverContent": {"interrupted": True, "turnComplete": True}})
        await until(lambda: host.embodied.session.state == "idle")


async def test_calls_in_an_interrupted_turn_get_no_reply():
    now, server = [100.0], Server(look_at_frame())
    no_turn_end(server)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        await admitted(host, server, now)
        server.wire.push({"serverContent": {"interrupted": True}})
        server.wire.push({"toolCall": {"functionCalls": [{"id": "late", "name": "ack", "args": {}}]}})
        await until(lambda: host.embodied.session.metrics["discarded_calls"] == 1)
        await asyncio.sleep(.03)
        assert len(responses(server.wire)) == 1


async def test_ambiguity_survives_provisional_to_final():
    now, server = [100.0], Server(hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        host.embodied.on_direction(45.0, True)
        for chunk in ([loud] * 20 + [bytes(640)] * 40) * 2:  # two local utterances
            now[0] += .02
            host.embodied.on_direction(45.0, True)
            host.ingest_audio(chunk)
        say(host, "look at the mug", provisional=True)
        say(host, "look at the mug")
        await until(lambda: server.held)
        assert "direction unknown" in json.dumps(server.wire.turns()[0])


def test_admission_rejects_an_expired_frame():
    from loopy.perception.fusion import FrameRef

    ref = FrameRef(7, "f7", 10.0, 640, 360, ZERO_POSE, "commanded_target", 10.0)
    request = ErRequest("r1", "utterance", "audio", Scope(1, 0), 1, 9.0, 40.0, "u", None, None, None, (ref,), ())
    still = PoseHistory()
    for i in range(60):
        still.sample(9.4 + i * .02, 0, 0, 0)
    outcome = validate_look(request, {"frame": 7, "y": 500, "x": 500}, now=20.7, poses=still,
                            calibration=Calibration.pinhole(), policy=GeometryPolicy())
    assert outcome.reason == "expired_frame"


async def test_budget_end_revokes_effects_from_completed_turns():
    now, server = [100.0], Server(look_at_frame())
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, daily_budget_usd=.5)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        effect = await admitted(host, server, now)
        await until(lambda: host.embodied.session.state == "idle")
        server.wire.push({"usageMetadata": {"promptTokenCount": 1_000_000}})
        await until(lambda: host.embodied.fault == "er_budget_exhausted")
        assert not host.runtime.permits(effect)


async def test_resumption_rejected_by_close_drops_the_handle():
    now, server = [100.0], Server()
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        server.wire.push({"sessionResumptionUpdate": {"resumable": True, "newHandle": "expired"}})
        receive = server.receive

        def close_on_handle(wire, message):
            if "setup" in message and message["setup"]["sessionResumption"]:
                server.setups.append(message["setup"])
                wire.push(ConnectionError("policy close"))
            else:
                receive(wire, message)
        server.receive = close_on_handle
        await asyncio.sleep(.02)
        server.wire.push(ConnectionError("lost"))
        await until(lambda: len(server.wires) == 3 and host.embodied.session.idle)
        assert server.setups[-1]["sessionResumption"] == {}


async def test_newer_onset_supersedes_before_its_transcript_exists():
    now, server = [100.0], Server(look_at_frame(), hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look at the mug")
        await until(lambda: server.held)
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        now[0] += .5
        for _ in range(20):
            now[0] += .02
            host.ingest_audio(loud)  # the person starts talking again
        server.release()
        await until(lambda: responses(server.wire))
        assert responses(server.wire)[0]["response"]["reason"] == "superseded"


async def test_usage_is_charged_at_most_once_per_turn():
    now, server = [100.0], Server(hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "look")
        await until(lambda: server.held)
        for _ in range(3):  # the same snapshot three times in one turn
            server.wire.push({"usageMetadata": {"promptTokenCount": 10_000, "responseTokenCount": 5}})
        await until(lambda: host.embodied.budget.tokens["prompt"] >= 10_000)
        await asyncio.sleep(.03)
        assert host.embodied.budget.tokens["prompt"] == 10_000


async def test_audio_bookkeeping_is_bounded_without_transcripts():
    now, server = [100.0], Server(hold=True)
    async with rig(clock=lambda: now[0], embodied=embodied_factory(server, now, arm="audio")) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        embodied = host.embodied
        for i in range(2000):
            embodied._fallback.add(f"x:{i}")
            embodied._requested[f"y:{i}"] = None
        await asyncio.sleep(.03)  # ticks prune
        assert len(embodied._fallback) <= 256 and len(embodied._requested) <= 256 + 64


def test_writer_keeps_file_io_off_the_event_loop(tmp_path):
    from loopy.providers.er import Writer

    writer = Writer(limit=2)
    blocker = threading_event = __import__("threading").Event()
    original = Path.open

    def slow_open(self, *args, **kwargs):
        blocker.wait(2)
        return original(self, *args, **kwargs)
    Path.open = slow_open
    try:
        started = __import__("time").monotonic()
        for i in range(10):
            writer.put("append", tmp_path / "t.jsonl", f"{i}\n")
        assert __import__("time").monotonic() - started < .1 and writer.dropped > 0
    finally:
        threading_event.set()
        Path.open = original
        writer.close()


@pytest.mark.asyncio
async def test_repeated_trailing_acks_release_socket_and_preserve_unsubmitted_speech():
    from types import SimpleNamespace

    class AckLoop(Server):
        def receive(self, wire, message):
            if wire is self.wires[0] and "toolResponse" in message:
                ident = f"trailing-{len(responses(wire))}"
                wire.push({"toolCall": {"functionCalls": [{"id": ident, "name": "ack", "args": {"reason": "still"}}]}})
            else:
                super().receive(wire, message)

    now = [100.]
    server = AckLoop(lambda _: [("perform_gesture", {"instruction": "Turn left."})], hold=True)
    factory = embodied_factory(server, now, gestures=True, standalone=True, fixed_camera=True, arm="audio")
    applied = []

    def build(host):
        er = factory(host)
        er.gestures = SimpleNamespace(last="none", worker=object(), effect=None, cancel=lambda reason: None,
                                      submit=lambda effect, instruction, **kwargs: applied.append(effect))
        return er

    async with rig(clock=lambda: now[0], embodied=build, live=False) as (host, _, motion, _):
        await engaged(host, motion, now)
        publish_frame(host, now)
        for amplitude in (1200, 2300):
            for pcm in [(np.ones(320) * amplitude).astype("<i2").tobytes()] * 15 + [bytes(640)] * 40:
                now[0] += .02
                host.ingest_audio(pcm)
            await until(lambda: bool(server.held))
        assert host.embodied._buffered_audio.sealed
        server.release()
        server.hold = False
        server.responder = lambda _: [("ack", {"reason": "still"})]
        # The host may bind the buffered turn as soon as the new connection opens.
        await until(lambda: len(server.setups) == 2 and server.wires[0].closed, timeout=3)
        assert server.wires[0].closed and len(responses(server.wires[0])) == 3
        assert responses(server.wires[0])[0]["response"]["next"].endswith("DONE.")
        assert len(applied) == 1 and host.runtime.permits(applied[0])
        assert server.setups[-1]["sessionResumption"] == {}
        for _ in range(66):
            now[0] += .04
            host.embodied.tick()
            await asyncio.sleep(0)
        await until(lambda: host.embodied.session.idle and bool(responses(server.wire)))
        assert len(server.wire.turns(complete=False)) == 1 and len(applied) == 1
        assert host.embodied._buffered_audio is None


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True])
async def test_gesture_tool_receives_transcript_and_one_action_per_turn(standalone):
    from types import SimpleNamespace

    now = [100.]
    args = {"instruction": "Nod twice slowly and return."}
    server = Server(lambda _turn: [("perform_gesture", args), ("ack", {"reason": "still"}), ("perform_gesture", args)])
    factory = embodied_factory(server, now, gestures=True, standalone=standalone)
    received = []

    def build(host):
        er = factory(host)
        er.gestures = SimpleNamespace(last="none", worker=object(), effect=None, cancel=lambda reason: None,
                                      submit=lambda effect, instruction, **kw: received.append((effect, instruction, kw)))
        return er

    async with rig(clock=lambda: now[0], embodied=build) as (host, _audio, motion, _control):
        await engaged(host, motion, now)
        host.embodied.on_live("assistant_text", utterance="a", at=now[0], text="I remember.", provisional=False)
        publish_frame(host, now)
        now[0] += .2
        say(host, "Loopy, nod twice slowly.")
        await until(lambda: len(responses(server.wire)) >= 3)
        replies = [r["response"] for r in responses(server.wire)]
        assert replies[0]["status"] == "queued" and replies[0]["request_id"]
        assert replies[1]["status"] == ("acknowledged" if standalone else "rejected")
        assert replies[2] == {"status": "rejected", "reason": "one_action_per_turn"}
        assert len(received) == 1 and received[0][1] == args["instruction"]
        assert "twice" in received[0][2]["user_words"]
        parts = server.wire.turns()[0]["turns"][0]["parts"]
        assert "perform_gesture" in parts[-1]["text"]
        assert any("I remember." in p.get("text", "") for p in parts)
        assert "instruction" not in next(row for row in host.embodied.trace.events if row["kind"] == "tool_call")["args"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "args", "expected"), [
    ("shadow", {"goals": [{"frame": "absolute", "target": [{"axis": "yaw_deg", "value": 9}], "move_s": 1}]}, "shadow"),
    ("on", {"goals": [{"frame": "start_offset", "target": [{"axis": "pitch_deg", "value": 8}], "move_s": 1, "hold_s": .5}]}, "queued"),
    ("on", {"instruction": "Tilt your head."}, "rejected"),
])
async def test_pose_goal_transport(mode, args, expected):
    from types import SimpleNamespace

    from loopy.motion.pose_goals import PoseGoals

    now = [100.]
    received = []
    server = Server(lambda _: [("perform_gesture", args)])
    factory = embodied_factory(server, now, gestures=True, pose_goals=True, mode=mode)

    def build(host):
        er = factory(host)
        er.gestures = SimpleNamespace(effect=None, last="none", last_gesture=None, worker=object(),
                                      cancel=lambda _: None,
                                      submit=lambda effect, goals, **kw: received.append(goals))
        return er

    async with rig(clock=lambda: now[0], embodied=build) as (host, _audio, motion, _control):
        await engaged(host, motion, now)
        publish_frame(host, now)
        say(host, "Loopy, move your head.")
        await until(lambda: bool(responses(server.wire)))
        assert responses(server.wire)[0]["response"]["status"] == ("commanded" if mode == "shadow" else expected)
        assert host.embodied.counts[expected] == 1
        assert received == ([PoseGoals.parse(args)] if expected == "queued" else [])
        parts = server.wire.turns()[0]["turns"][0]["parts"]
        assert any("roll_deg=" in part.get("text", "") for part in parts)
        assert "center_pose" not in parts[-1]["text"]


@pytest.mark.asyncio
async def test_camera_heartbeat_yields_to_pending_gesture_and_center_levels_held_pose():
    from loopy.motion.expression import Offsets
    from loopy.motion.generated import GeneratedGestures

    now = [100.]
    server = Server(lambda _: [("center_pose", {})])
    factory = embodied_factory(server, now, gestures=True, heartbeat_s=1, speech_quiet_s=0)

    def build(host):
        er = factory(host)
        er.gestures = GeneratedGestures(None, None, host, lambda *_: None)
        return er

    async with rig(clock=lambda: now[0], embodied=build) as (host, _audio, motion, _control):
        await engaged(host, motion, now)
        er = host.embodied
        motion.expression.hold_offsets(Offsets(roll=-13, pitch=3, yaw=8), motion.now, keep_gaze=False)
        for _ in range(100):
            now[0] += .02
            motion.step(now[0], .02)
        assert motion.pose.roll < -10
        held = Effect("test-gesture", host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION,
                      "perform_gesture", now[0]+30)
        er.gestures.effect = held
        publish_frame(host, now)
        er._ingest_frame(now[0])
        er._dispatch(now[0])
        assert er.counts["heartbeats"] == 0
        say(host, "Loopy, straighten your head and face forward.")
        await until(lambda: er.counts["commanded"] == 1)
        assert er.gestures.effect is None
        for _ in range(100):
            now[0] += .02
            motion.step(now[0], .02)
        assert max(abs(getattr(motion.pose, k)) for k in ("roll", "pitch", "yaw")) < 1


async def test_sim_room_gesture_frame_keeps_measured_head_pose():
    now = [100.]
    lens = Calibration.pinhole(640, 360, hfov_deg=72)
    factory = embodied_factory(Server(), now, sim_room=True, gestures=True, calibration=lens)
    async with rig(clock=lambda: now[0], embodied=factory, live=False) as (host, *_):
        measured = PoseObservation((4, 8, 20, 12, 0, 0, .01, 0, 0), now[0], 'exposure_synchronized')
        host.hub.publish_video(JPEG, captured_at=now[0], pose=measured, capture_provenance='sensor_monotonic')
        host.embodied._ingest_frame(now[0])
        frame = host.embodied.rings.latest('frame')
        assert frame.pose == measured.values
        assert host.embodied.calibration is lens

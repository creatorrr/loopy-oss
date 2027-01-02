import asyncio
import contextlib
import json
import sys
import urllib.error
from types import SimpleNamespace

import pytest

import loopy.runtime.app as loopy_app


def test_live_factory_passes_owned_continuation_and_current_provenance(monkeypatch):
    import loopy.providers.gemini_runtime as loopy_gemini_runtime

    captured = {}
    def build(*args, **kwargs):
        captured.update(kwargs)
        return object()
    monkeypatch.setattr(loopy_gemini_runtime, 'GeminiProvider', build)
    continuation = object()
    coordination = SimpleNamespace(policy=SimpleNamespace(promoted=set()), _provider_sources={'memory:one'})
    host = SimpleNamespace(runtime=None, outputs=None, hub=None,
                           motion=SimpleNamespace(expression=None), coordination=coordination,
                           situation=lambda: None, activity_effect=None, on_tool=None,
                           observe_provider=None, provider_continuation=continuation)
    args = loopy_app.parser().parse_args(['--live-model', 'gemini-3.8-live'])
    loopy_app.provider_factory(args, 'unused-fake-key')(host)
    assert captured['config'].model == 'gemini-3.8-live'
    assert captured['continuation'] is continuation
    assert captured['context_sources']() == {'memory:one'}
    coordination._provider_sources.add('observation:two')
    assert captured['context_sources']() == {'memory:one', 'observation:two'}


@pytest.mark.parametrize("argv, character", [([], "classic"), (["--character", "new"], "new")])
def test_live_factory_says_who_loopy_is_and_which_talk_this_is(monkeypatch, argv, character):
    import loopy.providers.gpt_live as gpt_live

    configs, outside = [], []
    monkeypatch.setattr(gpt_live, "GPTLiveProvider", lambda *_, config, **more: (configs.append(config), outside.append(more["outside"])))
    host = SimpleNamespace(runtime=None, outputs=None, hub=None, motion=SimpleNamespace(expression=None), coordination=None, situation=lambda: None,
                           activity_effect=None, on_tool=None, observe_provider=None, provider_continuation=None, live_body_context=None,
                           wakes=1, outside="the world")
    args = loopy_app.parser().parse_args(["--live-model", "gpt-live-1.2", *argv])
    build = loopy_app.provider_factory(args, "unused-fake-key")
    build(host)
    build(host)  # the connection was lost
    host.wakes = 2  # it slept
    build(host)
    loopy_app.provider_factory(args, "unused-fake-key")(host)  # the app was started again
    (run, wake), again, later, (other, _) = (c.talk for c in configs)
    assert [c.character for c in configs] == [character] * 4 and wake == 1 and again == (run, 1) and later == (run, 2) and other != run
    assert loopy_app.live_settings(args)["character"] == character and outside == ["the world"] * 4
    loopy_app.provider_factory(args, "unused-fake-key", deck_seed="0:the story")(host)
    loopy_app.provider_factory(args, "unused-fake-key", deck_seed="0:the story")(host)
    assert [c.talk for c in configs[-2:]] == [("0:the story", 2)] * 2


@pytest.mark.parametrize("words, patience", [((), "off"), (("--quick-words", "/somewhere/bin/python"), "on")])
def test_her_patience_keeps_nothing_back_where_nobody_hears_the_words(monkeypatch, words, patience):
    import loopy.providers.gpt_live as gpt_live

    configs = []
    monkeypatch.setattr(gpt_live, "GPTLiveProvider", lambda *_, config, **more: configs.append(config))
    host = SimpleNamespace(runtime=None, outputs=None, hub=None, motion=SimpleNamespace(expression=None), coordination=None, situation=lambda: None,
                           activity_effect=None, on_tool=None, observe_provider=None, provider_continuation=None, live_body_context=None, wakes=1)
    args = loopy_app.parser().parse_args(["--live-model", "gpt-live-1.2", "--patience", "on", *words])
    loopy_app.provider_factory(args, "unused-fake-key")(host)
    assert configs[0].patience == patience


@pytest.mark.parametrize("options,source", [
    ([], "gemini_live"),
    (["--live-model", "gpt-live-1.2"], "gpt_live"),
    (["--live-model", "gemini-live-1"], "gemini_live_1"),
])
def test_embodied_factory_uses_current_primary_utterance_decision(monkeypatch, options, source):
    import loopy.providers.er as loopy_er

    captured = {}
    def build(*args, **kwargs):
        captured.update(kwargs)
        return object()
    monkeypatch.setattr(loopy_er, 'Embodied', build)
    host = SimpleNamespace(runtime=None, outputs=None, hub=None, motion=None, provider=None)
    args = loopy_app.parser().parse_args(['--er', 'on', '--er-paid-tier', *options])
    loopy_app.embodied_factory(args, 'unused-fake-key', None)(host)
    assert captured["config"].transcript_source == source
    assert not captured['live_decided']('u1')
    host.provider = SimpleNamespace(decision_complete=lambda ident: ident == 'u1')
    assert captured['live_decided']('u1')
    assert not captured['live_decided']('u2')
    host.provider = SimpleNamespace(decision_complete=lambda ident: False)
    assert not captured['live_decided']('u1')  # A fresh wake cannot borrow the old provider's turn.


def test_thinking_level_preserves_latest_attended_choice_and_explicit_low():
    assert loopy_app.parser().parse_args([]).thinking_level == "LOW"
    assert loopy_app.parser().parse_args(["--thinking-level", "LOW"]).thinking_level == "LOW"

def test_latency_settings_default_to_the_user_choice_and_are_bounded():
    args = loopy_app.parser().parse_args([])
    assert (args.playback_reserve_ms, args.vad_silence_ms) == (800, 600)
    loopy_app.validate_args(args)
    loopy_app.validate_args(loopy_app.parser().parse_args(["--playback-reserve-ms", "1600", "--vad-silence-ms", "0"]))
    for argv in (["--playback-reserve-ms", "100"], ["--playback-reserve-ms", "2600"], ["--vad-silence-ms", "50"]):
        with pytest.raises(ValueError):
            loopy_app.validate_args(loopy_app.parser().parse_args(argv))

def test_er_tuning_flags_default_to_measured_values_and_are_bounded():
    base = ["--er", "shadow", "--er-paid-tier", "--behavior", "off"]
    args = loopy_app.parser().parse_args(base)
    assert (args.er_look_hold, args.er_speech_pause, args.er_thinking) == (1.5, 2.0, "low")  # user, 2026-09-27
    loopy_app.validate_args(args)
    loopy_app.validate_args(loopy_app.parser().parse_args(base + ["--er-look-hold", "1.5", "--er-speech-pause", "2"]))
    for extra in (["--er-look-hold", "0.5"], ["--er-look-hold", "7"], ["--er-speech-pause", "-1"],
                  ["--er-speech-pause", "31"]):
        with pytest.raises(ValueError):
            loopy_app.validate_args(loopy_app.parser().parse_args(base + extra))

def test_default_is_offline_and_does_not_invoke_run(monkeypatch, capsys):
    def forbidden(*args):
        raise AssertionError("Preview must not touch runtime or credentials")
    monkeypatch.setattr(loopy_app, "run_connected", forbidden)
    assert loopy_app.main([]) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["cloud_open"] is False and reply["robot_connected"] is False
    assert reply["wake_phrase"] == "Hey Loopy"


def test_coordination_preserves_rebased_robot_defaults_and_preview_is_offline(monkeypatch, capsys):
    args = loopy_app.parser().parse_args([])
    assert (args.reach_model, args.body_assist, args.er_calibration) == ("worst", "off", "sdk")
    assert (args.coordination, args.coordination_promote) == ("chord", [])
    assert (args.playback_reserve_ms, args.vad_silence_ms) == (800, 600)

    def forbidden(*args, **kwargs):
        raise AssertionError("Combined preview must not load the writer, credentials, or runtime")

    import loopy.motion.reach as reachy_reach

    monkeypatch.setattr(reachy_reach, "use_model", forbidden)
    monkeypatch.setattr(loopy_app, "run_connected", forbidden)
    assert loopy_app.main([
        "--coordination", "chord", "--coordination-promote", "interaction",
        "--reach-model", "refined", "--body-assist", "on",
        "--er", "shadow", "--er-paid-tier", "--er-calibration", "measured-pitch",
        "--behavior", "off",
    ]) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["reach_model"] == "refined"
    assert reply["coordination"] == "chord" and reply["coordination_promoted"] == ["interaction"]
    assert reply["cloud_open"] is False and reply["robot_connected"] is False


@pytest.mark.parametrize("argv", [["--seconds", "nan"], ["--seconds", "-1"],
                                 ["--wake-model", "/tmp/missing"],
                                 ["--wake-trial"],
                                 ["--mode", "local", "--host", "remote"]])
def test_bad_config_rejected_before_run(argv):
    with pytest.raises(SystemExit) as raised:
        loopy_app.main(argv)
    assert raised.value.code == 2


def test_run_exceptions_cannot_expose_key_uri(monkeypatch, caplog):
    from pathlib import Path

    async def broken(args):
        private_local = "PRIVATE_LOCAL_DO_NOT_LEAK"
        assert private_local
        raise RuntimeError("wss://secret.example/?key=DO_NOT_LEAK")
    monkeypatch.setattr(loopy_app, "run_connected", broken)
    assert loopy_app.main(["--run", "--host", "reachy.example"]) == 1
    line = broken.__code__.co_firstlineno + 3
    assert f"RuntimeError at test_loopy_app.py:{line} in broken" in caplog.text
    assert "DO_NOT_LEAK" not in caplog.text and "secret.example" not in caplog.text
    assert "PRIVATE_LOCAL" not in caplog.text
    assert str(Path(__file__).resolve().parents[1]) not in caplog.text


@pytest.mark.parametrize("trial", [False, True])
async def test_candidate_opt_in_is_forwarded_to_local_detector_loader(monkeypatch, trial):
    import loopy.behavior.wake as loopy_wake

    calls = []
    sentinel = object()
    def load(model, manifest, *, evaluation):
        calls.append((str(model), str(manifest), evaluation))
        return sentinel
    monkeypatch.setattr(loopy_wake, "LivekitDetector", load)
    argv = ["--wake-model", "model.onnx", "--wake-manifest", "model.json"]
    args = loopy_app.parser().parse_args(argv + (["--wake-trial"] if trial else []))
    loopy_app.validate_args(args)
    assert await loopy_app.load_wake_detector(args) is sentinel
    assert calls == [("model.onnx", "model.json", trial)]


async def test_manual_default_never_loads_a_wake_detector(monkeypatch):
    import loopy.behavior.wake as loopy_wake

    def forbidden(*args, **kwargs):
        raise AssertionError("Manual mode must not construct a model")
    monkeypatch.setattr(loopy_wake, "LivekitDetector", forbidden)
    assert await loopy_app.load_wake_detector(loopy_app.parser().parse_args([])) is None


def test_trial_preview_does_not_open_models_or_robot(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Preview must remain offline and not load weights")
    monkeypatch.setattr(loopy_app, "load_wake_detector", forbidden)
    monkeypatch.setattr(loopy_app, "run_connected", forbidden)
    assert loopy_app.main(["--wake-model", "missing.onnx", "--wake-manifest", "missing.json", "--wake-trial"]) == 0
    assert json.loads(capsys.readouterr().out)["wake_mode"] == "candidate_trial"


def test_preview_reports_link_loss_policies(capsys):
    assert loopy_app.main([]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["motion_recovery"] is True and preview["robot_outage"] == "exit"
    assert loopy_app.main(["--no-motion-recovery", "--robot-outage", "wait"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["motion_recovery"] is False and preview["robot_outage"] == "wait"


class Health:
    def __init__(self, hardware_id="expected", app=None, ready=True):
        self.values = {"/api/daemon/status": {"hardware_id": hardware_id, "state": "running",
                                              "backend_status": {"ready": ready}},
                       "/api/apps/current-app-status": app,
                       "/api/state/full": {"control_mode": "disabled"}}
    def get(self, path):
        return self.values[path]


@pytest.mark.parametrize("health", [Health("wrong"), Health(app={"name": "other"}), Health(ready=False)])
def test_health_refuses_wrong_identity_owner_and_unready(health):
    with pytest.raises(RuntimeError):
        loopy_app.health_snapshot(health, "expected")


def test_health_preserves_disabled_motors_as_fact():
    assert loopy_app.health_snapshot(Health(), "expected")["control_mode"] == "disabled"


@pytest.mark.parametrize("path,payload", [
    ("/api/daemon/status", None),
    ("/api/daemon/status", {"hardware_id": "expected", "state": "running"}),
    ("/api/state/full", {}),
])
def test_incomplete_health_is_distinct_from_confirmed_fault(path, payload):
    health = Health()
    health.values[path] = payload
    with pytest.raises(loopy_app.HealthReadError):
        loopy_app.health_snapshot(health, "expected")


async def health_until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(.001)


@pytest.mark.parametrize("failure", [TimeoutError(), json.JSONDecodeError('bad', '', 0),
                                    loopy_app.HealthReadError('incomplete')])
async def test_transient_health_failure_preserves_voice_and_latches_motion_off(failure):
    from loopy.motion.body import BodyState
    from loopy.motion.motion import Motion

    failures = []
    host = SimpleNamespace(audio=SimpleNamespace(last_capture=10), motion=Motion(),
                           health_fault=None, fail_local=failures.append)
    class Recovering(Health):
        calls = 0
        def get(self, path):
            if path == '/api/daemon/status':
                self.calls += 1
                if self.calls == 1:
                    raise failure
            return super().get(path)
    health = Recovering()
    task = asyncio.create_task(loopy_app.health_watch(host, health, 'expected', interval=.001, clock=lambda: 10))
    try:
        await health_until(lambda: health.calls >= 2 and host.health_fault is None)
        assert not task.done() and not failures
        assert not host.motion.enabled and host.motion.body.state == BodyState.HELD
        assert 'restart_after_recovery' in host.last_notice
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("failure", [RuntimeError('ownership changed'),
                                    urllib.error.HTTPError('fake', 500, 'error', None, None)])
async def test_confirmed_health_failures_never_get_voice_grace(failure):
    failures = []
    host = SimpleNamespace(audio=SimpleNamespace(last_capture=10),
                           motion=SimpleNamespace(enabled=True, hold_body=lambda: None),
                           health_fault=None, fail_local=failures.append)
    class Broken:
        def get(self, path):
            raise failure
    with pytest.raises(RuntimeError, match='health or ownership'):
        await loopy_app.health_watch(host, Broken(), 'expected', interval=.001, clock=lambda: 10)
    assert failures == ['robot_health_unavailable'] and not host.motion.enabled


@pytest.mark.parametrize("stale_mic", [True, False])
async def test_health_grace_requires_fresh_audio_and_expires_from_last_success(stale_mic):
    now, failures = [10.], []
    host = SimpleNamespace(audio=SimpleNamespace(last_capture=0),
                           motion=SimpleNamespace(enabled=False, hold_body=lambda: None),
                           health_fault=None, fail_local=failures.append)
    class Broken:
        calls = 0
        def get(self, path):
            self.calls += 1
            now[0] += 5
            if not stale_mic:
                host.audio.last_capture = now[0]
            raise TimeoutError()
    health = Broken()
    with pytest.raises(RuntimeError, match='health or ownership'):
        await loopy_app.health_watch(host, health, 'expected', interval=.001, clock=lambda: now[0])
    assert health.calls == (1 if stale_mic else 3)
    assert failures == ['robot_health_unavailable']


class FakeHost:
    def __init__(self, events):
        self.events = events
        self.motion = SimpleNamespace(enabled=True, hold_body=lambda: events.append("hold"))
        self.maintenance_task = None
    async def start(self):
        self.events.append("host_start")
    async def close(self):
        self.events.append("host_close")
    def fail_local(self, reason):
        self.events.append("local_fault")


class FakeSidechannel:
    def __init__(self, events):
        self.events = events
    async def start(self):
        self.events.append("socket_start")
    async def close(self):
        self.events.append("socket_close")


@pytest.mark.asyncio
async def test_stop_joins_services_after_host_and_stops_motor_writes():
    events = []
    host = FakeHost(events)
    async def service():
        try:
            await asyncio.Event().wait()
        finally:
            events.append("service_joined")
    await loopy_app.serve(host, FakeSidechannel(events), {"capture": service}, seconds=.01)
    assert not host.motion.enabled
    assert events.index("host_close") < events.index("service_joined")


@pytest.mark.asyncio
async def test_peripheral_failure_closes_host_and_other_services(caplog):
    events = []
    host = FakeHost(events)
    host.audio = SimpleNamespace(stats=lambda: {"speaker_dropped_frames": 2,
                                               "sound_peak": .15,
                                               "transcript": "DO_NOT_LOG"})
    caplog.set_level('INFO', logger='loopy.app')
    async def failed():
        raise RuntimeError("credential-bearing error must not propagate")
    with pytest.raises(RuntimeError, match="Local service failed: speaker"):
        await loopy_app.serve(host, FakeSidechannel(events), {"speaker": failed})
    assert "local_fault" in events and "host_close" in events
    assert "service=speaker exception=RuntimeError" in caplog.text
    assert '"speaker_dropped_frames": 2' in caplog.text
    assert "credential-bearing" not in caplog.text and "DO_NOT_LOG" not in caplog.text


@pytest.mark.asyncio
async def test_partially_started_host_is_closed():
    events = []
    host = FakeHost(events)
    async def failed_start():
        raise RuntimeError("start failure")
    host.start = failed_start
    with pytest.raises(RuntimeError, match="start failure"):
        await loopy_app.serve(host, FakeSidechannel(events), {})
    assert "host_close" in events


@pytest.mark.asyncio
async def test_unconfirmed_close_retains_status_and_ownership_until_retry_succeeds():
    events = []
    host = FakeHost(events)
    release = asyncio.Event()
    async def close():
        events.append("close_attempt")
        if not release.is_set():
            raise RuntimeError("Native resource still pending")
        events.append("host_close")
    host.close = close
    run = asyncio.create_task(loopy_app.serve(host, FakeSidechannel(events), {}, seconds=.01))
    async with asyncio.timeout(1):
        while "close_attempt" not in events:
            await asyncio.sleep(.001)
    assert not run.done() and "socket_close" not in events
    assert not host.motion.enabled
    run.cancel()  # Cannot abandon the retained owner during cleanup.
    await asyncio.sleep(.01)
    assert not run.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run, 2)
    assert events.index("host_close") < events.index("socket_close")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,control", [("network", "enabled"), ("local", "disabled"), ("simulator", "enabled")])
@pytest.mark.parametrize("camera,tracking", [(True, True), (False, True), (True, False), (False, False)])
@pytest.mark.parametrize("outage,recovering", [(False, True), (True, False)])
async def test_real_entry_wiring_starts_asleep_without_cloud_or_torque(mode, control, camera, tracking, outage,
                                                                       recovering, monkeypatch, tmp_path):
    await _check_real_entry_wiring(mode, control, camera, tracking, outage, recovering, monkeypatch, tmp_path)


@pytest.mark.parametrize("coordination,reach_model,body_assist", [
    ("off", "worst", False), ("chord", "refined", True),
])
async def test_coordination_entry_preserves_selected_motion_model(
        coordination, reach_model, body_assist, monkeypatch, tmp_path):
    await _check_real_entry_wiring("network", "enabled", True, True, False, True, monkeypatch, tmp_path,
                                   coordination=coordination, reach_model=reach_model, body_assist=body_assist)


@pytest.mark.parametrize('history_mode', ['shadow', 'reconstruct'])
async def test_history_entry_passes_selected_mode_and_background_selector(history_mode, monkeypatch, tmp_path):
    await _check_real_entry_wiring('network', 'enabled', False, False, False, True, monkeypatch, tmp_path,
                                 coordination='chord', live_history_mode=history_mode)


async def _check_real_entry_wiring(mode, control, camera, tracking, outage, recovering, monkeypatch, tmp_path,
                                 *, coordination="off", reach_model="worst", body_assist=False,
                                 live_history_mode="native"):
    import dotenv

    import loopy.devices.audio as reachy_audio
    import loopy.devices.devices as loopy_devices
    import loopy.devices.health as reachy_health
    import loopy.motion.motion as reachy_motion
    import loopy.operator.sidechannel as loopy_sidechannel
    import loopy.runtime.host as loopy_host

    events, robot_args = [], []
    selector = object() if live_history_mode != 'native' else None
    monkeypatch.setattr(loopy_app, 'history_selector', lambda args, credential: selector)
    class Robot:
        def __init__(self, **kwargs):
            robot_args.append(kwargs)
            self.media = SimpleNamespace(audio=object(),
                start_recording=lambda: events.append("start_recording"),
                start_playing=lambda: events.append("start_playing"))
            self.client = SimpleNamespace(get_status=lambda: SimpleNamespace(
                model_dump=lambda: health.get("/api/daemon/status")))
            self.set_automatic_body_yaw(True)  # Must hit suppressed subclass method.
        def set_automatic_body_yaw(self, enabled):
            raise AssertionError("Constructor must preserve daemon control policy")
        def enable_motors(self):
            raise AssertionError("App must not enable motors")
        def __enter__(self):
            return self
        def __exit__(self, *args):
            events.append("robot_closed")
    class Audio:
        def __init__(self, media, motion, **kwargs):
            assert kwargs["playback_lead_ms"] == 800  # user-selected 2026-09-27 (was 1600)
        async def capture(self):
            raise AssertionError("Test does not open microphone")
        async def playback(self):
            raise AssertionError("Test does not play audio")
        def close(self):
            events.append("audio_closed")
    class Host:
        def __init__(self, audio, motion, provider_factory, **kwargs):
            self.audio, self.motion = audio, motion
            self.outputs = SimpleNamespace(watch=lambda: None)
            self.hub = object()
            assert motion.enabled == (control == "enabled")
            assert motion.reach.model == reach_model and motion.body_assist == body_assist
            assert kwargs['live_history_mode'] == live_history_mode
            assert kwargs['history_selector'] is selector
            options = kwargs["coordination_options"]
            if coordination == "off":
                assert options is None
            else:
                assert options["mode"] == coordination
                assert options["promoted"] == ["interaction"]
                assert options["credentials"] == {"OPENAI_API_KEY": "test-coordination-key-not-used",
                                                  "GEMINI_API_KEY": "test-key-not-used",
                                                  "GOOGLE_API_KEY": "test-google-key-not-used"}
            self.attention = kwargs["attention"]
            assert bool(self.attention) == tracking
        async def handle(self, request):
            return {}
        def microphone_stall(self, since, now):
            return "fail"
        def speaker_clear_deferrable(self, exc):
            return False
    health = Health()
    if mode == "simulator":
        health.values["/api/daemon/status"].update(hardware_id=None, mockup_sim_enabled=True,
            simulation_enabled=False, backend_status={"motor_control_mode": control})
    health.values["/api/state/full"] = {"control_mode": control}
    health.reset_connection = lambda: None
    monkeypatch.setitem(sys.modules, "reachy_mini", SimpleNamespace(ReachyMini=Robot))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-used")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key-not-used")
    monkeypatch.setenv("OPENAI_API_KEY", "test-coordination-key-not-used")
    monkeypatch.setattr(dotenv, "dotenv_values", lambda *a: pytest.fail("Must prefer environment"))
    monkeypatch.setattr(loopy_devices, "robot_owner", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(reachy_health, "RobotHealth", lambda *a: contextlib.nullcontext(health))
    async def prepare(*args, **kwargs):
        events.append("media_prepared")
    monkeypatch.setattr(loopy_devices, "prepare_media", prepare)
    monkeypatch.setattr(reachy_motion, "initial_pose", lambda *a: None)
    monkeypatch.setattr(reachy_audio, "AudioBridge", Audio)
    monkeypatch.setattr(loopy_host, "LoopyHost", Host)
    monkeypatch.setattr(loopy_sidechannel, "Sidechannel", lambda *a: object())
    def factory(*args, memstore_token, workspace_token, text_reader):
        assert memstore_token is None and workspace_token is None and text_reader is None
        return lambda h: pytest.fail("Must not open provider")
    monkeypatch.setattr(loopy_app, "provider_factory", factory)
    async def capture(media, hub, motion, **kwargs):
        assert kwargs["video_enabled"] == camera
        assert bool(kwargs["attention"]) == tracking
        assert kwargs["fps"] == (15 if tracking else 1)
    async def offered(tracker, mini, motion):
        assert tracking
    monkeypatch.setattr(loopy_devices, "camera_capture", capture)
    monkeypatch.setattr(reachy_motion.FaceTracker, "run_offered", offered)
    monkeypatch.setattr(reachy_motion.FaceTracker, "run", lambda *a: pytest.fail("Second camera reader"))
    async def guarded_motor(host, mini, *, recovery):
        from loopy.runtime.link import MotionRecovery
        assert isinstance(mini, Robot)
        if recovering:
            # Verified link recovery is on by default and reads the same SDK handle.
            assert isinstance(recovery, MotionRecovery) and host.motion_recovery is recovery
            assert recovery.sdk.mini is mini and recovery.sdk.expected_id == args.hardware_id
            assert recovery.sdk.simulator == (mode == "simulator")
        else:
            assert recovery is None and not hasattr(host, "motion_recovery")
        # Outage policies are installed only with --robot-outage wait; otherwise fail closed.
        assert (getattr(host.audio, "stall_policy", None) == host.microphone_stall) == outage
        assert (getattr(host.audio, "flush_policy", None) == host.speaker_clear_deferrable) == outage
        events.append("guarded_motor_wired")
    monkeypatch.setattr(loopy_app, "motor_writer", guarded_motor)
    async def serve(host, channel, services, **kwargs):
        expected = {"microphone", "speaker", "motor-writer", "output-watch", "robot-health", "hardware-control"}
        if mode == "simulator":
            expected.remove("hardware-control")
            assert host.hardware is None
        if recovering:
            expected.add("motion-recovery")
        await services["motor-writer"]()
        if camera or tracking:
            expected.add("camera")
            await services["camera"]()
        if tracking:
            expected.add("attention")
            await services["attention"]()
        assert set(services) == expected
        events.append("asleep_services")
    monkeypatch.setattr(loopy_app, "serve", serve)
    argv = ["--run", "--mode", mode, "--hardware-id", "expected"]
    if mode == "network":
        argv += ["--host", "reachy.example"]
    argv += ["--coordination", coordination, "--reach-model", reach_model,
             "--body-assist", "on" if body_assist else "off",
             "--live-history-mode", live_history_mode]
    if coordination == "chord":
        argv += ["--coordination-promote", "interaction"]
    if not camera:
        argv.append("--no-camera")
    if not tracking:
        argv.append("--no-face-tracking")
    if outage:
        argv += ["--robot-outage", "wait"]
    if not recovering:
        argv.append("--no-motion-recovery")
    args = loopy_app.parser().parse_args(argv)
    loopy_app.validate_args(args)
    await loopy_app.run_connected(args)
    assert "guarded_motor_wired" in events
    assert robot_args[0]["spawn_daemon"] is False
    assert robot_args[0]["connection_mode"] == ("network" if mode == "network" else "localhost_only")
    startup = ["start_recording", "start_playing"] if mode == "simulator" else []
    assert events == startup + ["media_prepared", "guarded_motor_wired", "asleep_services", "audio_closed", "robot_closed"]


@pytest.mark.parametrize("watchdog", ["stop", "monitor"])
@pytest.mark.parametrize("body_speed,error,trips", [
    (35.0, 20.0, False),  # a body-assist turn: the body's lag shows as world head error
    (0.0, 20.0, True),    # the same error with the body still: a stall
    (35.0, 30.0, True),   # beyond even a turn's allowance
    (0.0, 12.0, False),   # backlash and sag at rest
])
async def test_head_tracking_fault_counts_body_speed(body_speed, error, trips, watchdog):
    import math as _math

    from loopy.motion.body import Pose
    from loopy.motion.motion import Motion

    now = [0.0]
    motion = Motion()
    motion.vel = Pose(body=body_speed)
    faults = []
    host = SimpleNamespace(audio=SimpleNamespace(last_capture=0), motion=motion, health_fault=None,
                           motion_fault=None, fail_local=faults.append)
    host.head_tracking_watchdog = watchdog
    class Moving(Health):
        def get(self, path):
            if path == '/api/state/full':
                now[0] += 2
                return {"control_mode": "enabled",
                        "head_pose": {"roll": 0.0, "pitch": 0.0, "yaw": _math.radians(error)}}
            return super().get(path)
    task = asyncio.create_task(loopy_app.health_watch(host, Moving(), 'expected', interval=.001,
                                                      clock=lambda: now[0]))
    try:
        with contextlib.suppress(TimeoutError):
            await health_until(lambda: host.motion_fault is not None or now[0] > 40)
        should_stop = trips and watchdog == "stop"
        assert (host.motion_fault == "head_tracking_fault") == should_stop
        assert motion.enabled != should_stop
        assert (host.head_tracking_error["consecutive_misses"] >= 3) == trips
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("recovers", [True, False])
async def test_watchdog_relieves_tight_pose_once_then_verifies_tracking(recovers):
    import math

    from loopy.motion.body import Pose
    from loopy.motion.motion import Motion

    now = [0.]
    motion = Motion(initial=Pose(pitch=-14.0878, roll=-5.7121, yaw=19.1165, body=19.1135),
                    reach_model="refined")
    host = SimpleNamespace(motion=motion, motion_fault=None, health_fault=None)
    retreats = []

    class Stalled(Health):
        def get(self, path):
            if path != '/api/state/full':
                return super().get(path)
            now[0] += 2.
            if motion.tracking_relief:
                retreats.append(now[0])
            follows = recovers and now[0] >= 10.
            return {"control_mode": "enabled", "head_pose": {
                "roll": math.radians(motion.pose.roll), "pitch": math.radians(motion.pose.pitch),
                "yaw": math.radians(motion.pose.yaw if follows else -25.),
            }}

    task = asyncio.create_task(loopy_app.health_watch(
        host, Stalled(), 'expected', interval=.001, clock=lambda: now[0]))
    try:
        await health_until(lambda: now[0] >= 12.)
        assert retreats == [10.]
        assert motion.tracking_relief is None
        assert motion.enabled == recovers
        assert host.motion_fault == (None if recovers else "head_tracking_fault")
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_media_fault_retains_status_and_other_services_until_explicit_stop():
    events = []
    host = FakeHost(events)
    stop = asyncio.Event()
    host.fail_media = lambda service: events.append('media_fault:' + service)
    async def speaker():
        raise RuntimeError('private error details')
    async def writer():
        try:
            await asyncio.Event().wait()
        finally:
            events.append('writer_stopped')
    task = asyncio.create_task(loopy_app.serve(host, FakeSidechannel(events),
                               {'speaker': speaker, 'motor-writer': writer}, stop=stop))
    try:
        async with asyncio.timeout(1):
            while 'media_fault:speaker' not in events:
                await asyncio.sleep(.001)
        assert not task.done()
        assert 'socket_close' not in events and 'host_close' not in events
        assert host.motion.enabled
        stop.set()
        await task
        assert 'socket_close' in events and 'writer_stopped' in events
    finally:
        stop.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_real_control_socket_survives_speaker_failure_and_accepts_sleep(tmp_path):
    from loopy.motion.motion import Motion
    from loopy.operator.sidechannel import Sidechannel, request
    from loopy.runtime.host import LoopyHost
    from loopy.runtime.runtime import State
    from tests.test_loopy_host import Audio, Provider, until

    host = LoopyHost(Audio(), Motion(track=False), lambda owner: Provider(owner))
    path = tmp_path / 'control.sock'
    path.parent.chmod(0o700)
    channel = Sidechannel(path, host.handle)
    fail = asyncio.Event()
    stop = asyncio.Event()
    async def speaker():
        await fail.wait()
        raise RuntimeError('Speaker flush failed')
    serving = asyncio.create_task(loopy_app.serve(host, channel,
        {'speaker': speaker, 'output-watch': host.outputs.watch}, stop=stop))
    try:
        await until(path.exists)
        state = await request(path, {'id': 'status-before', 'command': 'status'})
        reply = await request(path, {'id': 'wake-before', 'command': 'wake', 'expected_epoch': state['scope']['epoch']})
        assert reply['accepted']
        await host.runtime.wait_for(lambda s: s.state == State.ENGAGED)
        fail.set()
        await until(lambda: host.local_fault is not None)
        await host.runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        assert not serving.done() and path.exists() and host.motion.enabled
        state = await request(path, {'id': 'status-fault', 'command': 'status'})
        reply = await request(path, {'id': 'sleep-fault', 'command': 'sleep', 'expected_epoch': state['scope']['epoch']})
        assert reply['accepted']
        await host.runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert path.exists() and not serving.done()
    finally:
        stop.set()
        await asyncio.wait_for(serving, 2)


def test_simulator_uses_loopback_and_rejects_remote_target():
    args = loopy_app.parser().parse_args(["--mode", "simulator"])
    loopy_app.validate_args(args)
    assert args.host == "127.0.0.1"
    args.host = "reachy-mini.local"
    with pytest.raises(ValueError, match="loopback"):
        loopy_app.validate_args(args)


def test_simulator_accepts_only_running_mockup_with_unowned_backend():
    health = Health(hardware_id=None)
    status = health.values["/api/daemon/status"]
    status.update(mockup_sim_enabled=True, simulation_enabled=False,
                  backend_status={"motor_control_mode": "enabled", "error": None})
    assert loopy_app.health_snapshot(health, "physical", simulator=True)["control_mode"] == "disabled"
    with pytest.raises(loopy_app.HealthReadError):
        loopy_app.health_snapshot(health, "physical")
    for flags in ({"mockup_sim_enabled": False}, {"simulation_enabled": True}, {"mockup_sim_enabled": None}):
        health.values["/api/daemon/status"] = status | flags
        with pytest.raises(RuntimeError, match="mockup-sim"):
            loopy_app.health_snapshot(health, "physical", simulator=True)
    health.values["/api/daemon/status"] = status
    health.values["/api/apps/current-app-status"] = {"name": "another-app"}
    with pytest.raises(RuntimeError, match="owns"):
        loopy_app.health_snapshot(health, "physical", simulator=True)


def test_simulator_reconnect_rejects_physical_sdk_client(monkeypatch):
    from loopy.runtime.link import SdkLink

    disconnected = []
    client = SimpleNamespace(
        wait_for_connection=lambda **kwargs: None,
        get_status=lambda **kwargs: SimpleNamespace(model_dump=lambda: {
            "mockup_sim_enabled": False, "simulation_enabled": False, "hardware_id": "physical",
        }),
        disconnect=lambda: disconnected.append(True),
    )
    monkeypatch.setitem(sys.modules, "reachy_mini.io.ws_client", SimpleNamespace(WSClient=lambda *args: client))
    with pytest.raises(RuntimeError, match="mockup-sim"):
        SdkLink(None, host="127.0.0.1", simulator=True).connect()
    assert disconnected == [True]


def test_physical_run_requires_a_configured_address():
    args = loopy_app.parser().parse_args(["--run", "--mode", "network", "--behavior", "off"])
    with pytest.raises(ValueError, match="--host"):
        loopy_app.validate_args(args)


@pytest.mark.parametrize("motion, reactions, loads", [("plans", False, True), ("stream", False, False), ("stream", True, True)])
async def test_gemma_is_loaded_only_for_a_body_that_asks_it(monkeypatch, tmp_path, motion, reactions, loads):
    from loopy.motion import body_policy
    did = []

    class Worker(body_policy.PolicyWorker):
        async def start(self):
            did.append("loaded")
            self.started = True

        async def close(self):
            did.append("closed")

    async def goes_on(args, gesture_worker=None, body_worker=None):
        did.append(body_worker.started)

    (tmp_path / "backbone.json").write_text(json.dumps(dict(conversation=True, reactions=reactions)))
    monkeypatch.setattr(body_policy, "PolicyWorker", Worker)
    monkeypatch.setattr(loopy_app, "_run_connected", goes_on)
    args = loopy_app.parser().parse_args(["--mode", "network", "--host", "127.0.0.2", "--body-controller", "gemma", "--body-checkpoint", str(tmp_path), "--body-motion", motion])
    await loopy_app.run_connected(args)
    assert did == ["loaded"] * loads + [loads, "closed"]


@pytest.mark.parametrize("mode", ["network", "simulator"])
async def test_a_missing_checkpoint_is_named_though_the_stream_never_loads_it(monkeypatch, tmp_path, caplog, mode):
    async def goes_on(args, gesture_worker=None, body_worker=None):
        pass

    monkeypatch.setattr(loopy_app, "_run_connected", goes_on)
    args = loopy_app.parser().parse_args(["--mode", mode, "--body-controller", "gemma", "--body-checkpoint", str(tmp_path / "nothing"), "--body-motion", "stream"])
    with caplog.at_level("INFO"), pytest.raises(ValueError, match="conversational") if mode == "network" else contextlib.nullcontext():
        await loopy_app.run_connected(args)
    assert f"no {'conversational ' * (mode == 'network')}checkpoint at {tmp_path / 'nothing'}" in caplog.text
    assert ("setup-body-policy" in caplog.text) == (mode == "network") and "tells how she speaks" not in caplog.text

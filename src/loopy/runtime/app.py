"""Robust Loopy host. Preview by default; --run explicitly opens robot media."""
from __future__ import annotations

import argparse
import asyncio
import gc
import http.client
import json
import logging
import math
import os
import secrets
import signal
import time
import urllib.error
from contextlib import AsyncExitStack, nullcontext
from pathlib import Path

from loopy.contracts.wall import pretend
from loopy.devices.health import verify_mockup
from loopy.paths import CHECKOUT_ROOT
from loopy.providers import live_voice
from loopy.providers.gemini_contracts import DUPLEX_MODEL
from loopy.runtime.arguments import (
    GPT_LIVE_MODEL,
    LIVE1_MODEL,
    PLAY_MODELS,
    asks_openai,
    er_input_settings,
)
from loopy.runtime.arguments import parser as parser
from loopy.runtime.arguments import validate_args as validate_args

ROOT = CHECKOUT_ROOT
LOG = logging.getLogger("loopy.app")
LOCAL_SERVICES = frozenset({"microphone", "speaker", "motor-writer", "output-watch",
                            "robot-health", "identity-trial", "attention", "camera", "loopy-host",
                            "er-direction", "motion-recovery", "er-tracker",
                            "perception", "hud-telemetry", "hud-fibo", "hud-identity", "diarization", "voice-recognition"})
FINAL_AUDIO_FIELDS = ("speaker_dropped_frames", "mic_dropped_frames", "mic_discontinuities",
                      "speech_rebuffers", "playback_rebuffers", "playback_reserve_ms", "sdk_output_overruns",
                      "speaker_queue_ms", "playback_current_lead_ms", "playback_max_lead_ms",
                      "playback_capacity_waits", "speaker_peak", "sound_peak", "sound_admitted_seconds")
GEMINI_URL = ("wss://generativelanguage.googleapis.com/ws/"
              "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")






async def load_wake_detector(args):
    """Local validation and loading only; no robot, microphone or credentials."""
    if not args.wake_model:
        return None
    from loopy.behavior.wake import LivekitDetector

    detector = await asyncio.to_thread(LivekitDetector, args.wake_model, args.wake_manifest,
                                       evaluation=args.wake_trial)
    if guest := os.environ.get('LOOPY_WAKE_GUEST'):
        from loopy.behavior.wake_worker import LocalWakeModel
        detector.model = await asyncio.to_thread(LocalWakeModel, guest, args.wake_model,
                                                args.wake_manifest, args.wake_trial)
    return detector


class HealthReadError(RuntimeError):
    """Incomplete telemetry, distinct from an observed ownership/fault change."""


class RobotDaemonUnavailable(RuntimeError):
    """The daemon answered but is not running/ready (e.g. restarting); robot out of reach."""


HEALTH_TRANSIENT = (HealthReadError, json.JSONDecodeError, urllib.error.URLError, TimeoutError,
                    ConnectionError, http.client.HTTPException)


def health_snapshot(health, expected_id: str, *, simulator=False) -> dict:
    """Read identity, ownership and body facts without mutating the daemon."""
    status = health.get("/api/daemon/status")
    if not isinstance(status, dict):
        raise HealthReadError("Daemon status incomplete")
    if simulator:
        verify_mockup(status)
    elif not isinstance(status.get("hardware_id"), str):
        raise HealthReadError("Robot identity telemetry incomplete")
    elif status.get("hardware_id") != expected_id:
        raise RuntimeError("Robot hardware identity mismatch")
    if "state" not in status:
        raise HealthReadError("Robot daemon state incomplete")
    if status["state"] != "running":
        raise RobotDaemonUnavailable("Robot daemon unavailable")
    backend = status.get("backend_status")
    if isinstance(backend, dict) and backend.get("error"):
        raise RuntimeError("Robot daemon fault")
    if simulator:
        # MockupSimBackendStatus publishes motor control mode in place of ready.
        if not isinstance(backend, dict) or not backend.get("motor_control_mode"):
            raise HealthReadError("Simulator backend telemetry incomplete")
    elif not isinstance(backend, dict) or type(backend.get("ready")) is not bool:
        raise HealthReadError("Robot daemon telemetry incomplete")
    elif not backend["ready"]:
        raise RobotDaemonUnavailable("Robot daemon unavailable")
    if health.get("/api/apps/current-app-status") is not None:
        raise RuntimeError("Another managed app owns the robot")
    state = health.get("/api/state/full")
    if not isinstance(state, dict) or "control_mode" not in state:
        raise HealthReadError("Robot control telemetry incomplete")
    return state


def outage_eligible(exc) -> bool:
    """Unreachable or restarting robot; never identity, ownership, daemon fault or HTTP refusal."""
    return (isinstance(exc, RobotDaemonUnavailable)
            or (isinstance(exc, HEALTH_TRANSIENT) and not isinstance(exc, urllib.error.HTTPError)))


def _withdraw_permanently(host, reason, message):
    """Not a link fault: no automatic recovery lifts this latch."""
    host.motion.enabled = False
    host.motion.hold_body()
    host.motion_fault = reason
    LOG.warning(message)


async def health_watch(host, health, expected_id: str, *, simulator=False, interval=2.0, clock=time.monotonic,
                       outage=None):
    """Identity/ownership loss is fatal; motor faults withdraw motion only.

    Without an outage policy, health that stays unreadable past the 15-second
    voice grace stops the host (unchanged). With one (--robot-outage wait) the
    host instead enters a robot-unavailable state, keeps polling and re-arms
    asleep only after identity, ownership and fresh microphone audio verify.
    """
    from loopy.motion.motion import head_error_deg

    started, misses = clock(), 0
    last_verified = started  # Startup has already verified identity and ownership.
    returned_at = None
    grace = outage.grace_s if outage is not None else 15
    while True:
        unavailable = outage is not None and getattr(host, "robot_unavailable", None) is not None
        await asyncio.sleep(outage.poll_s if unavailable else interval)
        try:
            measured = await asyncio.to_thread(health_snapshot, health, expected_id, simulator=simulator)
        except Exception as exc:
            had_motion = host.motion.enabled
            host.motion.enabled = False
            host.motion.hold_body()
            returned_at = None
            if unavailable:
                if outage_eligible(exc):
                    continue  # Still out of reach; keep polling.
                # Reachable again but wrong identity, other owner or daemon fault.
                host.fail_local("robot_health_unavailable")
                raise RuntimeError("Robot health or ownership unavailable") from None
            host.health_fault = "robot_health_unavailable"
            if had_motion:
                recovering = getattr(host, "motion_recovery", None) is not None
                host.last_notice = ("motion_disabled_after_health_read; " +
                                    ("verified_recovery_pending" if recovering else "restart_after_recovery"))
                if getattr(host, "motion_fault", None) is None:
                    host.motion_fault = "robot_health_unavailable"
            transient = isinstance(exc, HEALTH_TRANSIENT)
            now = clock()
            fresh_mic = 0 <= now - getattr(host.audio, "last_capture", -math.inf) < 1
            if (transient and not isinstance(exc, urllib.error.HTTPError)
                    and 0 <= now - last_verified < grace and fresh_mic):
                LOG.warning("Health read unavailable (%s); voice continues within %g-second grace, motion disabled",
                            type(exc).__name__, grace)
                continue
            if outage is not None and outage_eligible(exc):
                LOG.warning("Robot unavailable (%s, microphone %s); cloud closed, motion off, wake paused; "
                            "polling every %g s for the robot", type(exc).__name__,
                            "fresh" if fresh_mic else "stalled", outage.poll_s)
                host.enter_robot_unavailable(type(exc).__name__)
                continue
            host.fail_local("robot_health_unavailable")
            raise RuntimeError("Robot health or ownership unavailable") from None
        last_verified = clock()
        host.health_verified_at = last_verified
        if unavailable:
            if returned_at is None:
                returned_at = last_verified
                LOG.info("Robot reachable again with the same identity; verifying microphone before re-arming")
            if getattr(host.audio, "clear_pending", False):
                # The robot's speaker queue could not be cleared while unreachable.
                await host.audio.interrupt()
            why = host.robot_returned()
            if why is None:
                LOG.info("Robot verified again; asleep with the wake listener re-armed; motion %s",
                         "recovery verifies separately" if not host.motion.enabled else "enabled")
                returned_at = None
            elif last_verified - returned_at >= outage.mic_return_s:
                host.fail_local(why)
                # In-process media reconnection is not implemented; a restart rebuilds it.
                raise RuntimeError("Robot returned without its microphone; restart required") from None
            continue
        if host.health_fault is not None:
            LOG.info("Robot health verified again; motion %s",
                     "recovery verifies the SDK link and measured pose"
                     if getattr(host, "motion_recovery", None) is not None else "remains disabled until app restart")
        host.health_fault = None
        if host.motion.enabled and measured.get("control_mode") != "enabled":
            _withdraw_permanently(host, "motor_control_changed", "Motor control changed externally; motion unavailable")
        if host.motion.enabled and clock() - started > 4:
            head = measured.get("head_pose")
            if not isinstance(head, dict):
                _withdraw_permanently(host, "motor_telemetry_unavailable", "Motor telemetry unavailable; motion withdrawn")
                continue
            error = head_error_deg(host.motion.pose, head)
            # Head and body speed both widen it: a body turn (a take or the body assist)
            # shows the body's ~0.2 s lag as head error in the world frame.
            allowance = host.motion.tracking_allowance_deg()
            misses = misses + 1 if error > allowance else 0
            host.head_tracking_error = {"error_deg": round(error, 2), "allowance_deg": round(allowance, 2),
                                        "consecutive_misses": misses}
            if not misses and getattr(host.motion, "tracking_relief", None) is not None:
                host.motion.tracking_relief = None
            if (misses == 2 and getattr(host, "head_tracking_watchdog", "stop") == "stop"
                    and host.motion.relieve_tracking_error()):
                host.head_tracking_error["backing_off"] = True
                LOG.warning("Head tracking error near shell, backing off once")
            if misses == 3 and getattr(host, "head_tracking_watchdog", "stop") == "monitor":
                LOG.warning("Sustained head tracking error %.1f° (allowance %.1f°), monitor mode", error, allowance)
            elif misses >= 3 and getattr(host, "head_tracking_watchdog", "stop") == "stop":
                _withdraw_permanently(host, "head_tracking_fault",
                                      "Head tracking fault; motion withdrawn, voice remains available")


def motor_transport_snapshot(host, mini, exc):
    """Bounded local facts only; never exception text, URLs or close reasons."""
    from loopy.runtime.link import sdk_transport

    age = time.monotonic() - getattr(host.audio, "last_capture", -math.inf)
    return {"at_unix_s": time.time(), "exception_type": type(exc).__name__,
            **sdk_transport(getattr(mini, "client", None)),
            "microphone_age_s": round(age, 3) if math.isfinite(age) and age >= 0 else None,
            "body_phase": host.motion.body.phase,
            "runtime_state": host.runtime.snapshot.state}


async def motor_writer(host, mini, *, recovery=None):
    """A lost SDK state heartbeat withdraws motion, not healthy wake/audio.

    The same Motion.run stays the only writer. After a transport failure it
    keeps ticking with writes disabled; only a verified MotionRecovery can
    re-enable it (from measured pose), and a later failure latches again.
    """
    from websockets.exceptions import ConnectionClosed

    while True:
        try:
            await host.motion.run(getattr(host, 'hardware', None) or mini)
        except (ConnectionError, TimeoutError, ConnectionClosed) as exc:
            # Latch before inspecting diagnostics; do not retry a target or torque.
            phase = host.motion.body.phase
            host.withdraw_motion(None)
            try:
                diagnostics = motor_transport_snapshot(host, mini, exc)
            except Exception:
                diagnostics = {"exception_type": type(exc).__name__, "diagnostics_unavailable": True}
            diagnostics["body_phase"] = phase
            host.motion_diagnostics = diagnostics
            if recovery is not None:
                recovery.note_fault()
            LOG.warning("Motor transport unavailable; motion disabled until %s: %s",
                        "verified recovery" if recovery is not None else "verified restart",
                        json.dumps(diagnostics))
            # Preserve the composer's local clock/envelopes: the loop re-enters
            # Motion.run with enabled=False, which cannot emit targets. The
            # independent microphone/robot-health services still fail closed.


async def serve(host, sidechannel, services: dict, *, stop: asyncio.Event | None = None, seconds=0):
    """Host and peripheral lifetime, independently testable without any devices."""
    stop = stop or asyncio.Event()
    host.operator_stop = stop
    tasks: list[asyncio.Task] = []
    try:
        await host.start()
        await sidechannel.start()
        maintenance = getattr(host, "maintenance_task", None)
        if maintenance is not None:
            tasks.append(maintenance)
        for name, factory in services.items():
            tasks.append(asyncio.create_task(factory(), name=name))
        coordinator = getattr(host, 'coordination', None)
        if coordinator is not None:
            async def coordinated_stop():
                await coordinator.stop_requested.wait()
                stop.set()
            tasks.append(asyncio.create_task(coordinated_stop(), name='coordinator-stop'))
        waiter = asyncio.create_task(stop.wait(), name="operator-stop")
        tasks.append(waiter)
        pending = set(tasks)
        deadline = asyncio.get_running_loop().time() + seconds if seconds else None
        while pending:
            timeout = max(0, deadline - asyncio.get_running_loop().time()) if deadline else None
            done, pending = await asyncio.wait(pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if not done or waiter in done or any(task.get_name() == "coordinator-stop" for task in done):
                break
            for task in done:
                exception = None if task.cancelled() else task.exception()
                service = task.get_name() if task.get_name() in LOCAL_SERVICES else "other"
                LOG.error("Local service stopped: service=%s exception=%s", service,
                          type(exception).__name__ if exception is not None else "none")
                if task.get_name() in ("speaker", "microphone") and hasattr(host, 'fail_media'):
                    # A failed media loop cannot take away status, sleep, or the
                    # sole motion writer. Voice remains latched off until restart.
                    host.fail_media(task.get_name())
                    continue
                host.fail_local("local_service_ended")
                if exception is not None:
                    raise RuntimeError(f"Local service failed: {task.get_name()}") from None
                raise RuntimeError(f"Local service ended: {task.get_name()}")

    finally:
        # Read while media is still alive. Diagnostics must never block cleanup.
        try:
            stats = host.audio.stats()
            bounded = {key: stats[key] for key in FINAL_AUDIO_FIELDS
                       if key in stats and type(stats[key]) in (int, float)
                       and math.isfinite(stats[key])}
            LOG.info("Final audio counters: %s", json.dumps(bounded))
        except Exception:
            LOG.info("Final audio counters unavailable")
        async def finish():
            # Stop application writes immediately; this does not disable torque.
            # The SDK, lock and status socket remain owned until closure is real.
            host.motion.enabled = False
            host.motion.hold_body()
            closed = False
            try:
                await host.close()
                closed = True
            except Exception:
                host.fail_local("shutdown_pending")
                LOG.error("Shutdown pending; retaining ownership and status socket")
            for task in tasks:
                task.cancel()
            pending = set(tasks)
            while pending:
                _, pending = await asyncio.wait(pending, timeout=1)
                # Retrieve exceptions once completed so no raw payload is logged.
                for task in tuple(set(tasks) - pending):
                    if not task.cancelled():
                        task.exception()
            while not closed:
                await asyncio.sleep(.5)
                try:
                    await host.close()  # Retry retained handles; never re-open.
                    closed = True
                except Exception:
                    pass
            while True:
                try:
                    await sidechannel.close()
                    break
                except Exception:
                    LOG.error("Control handler closure pending; retaining ownership")
                    await asyncio.sleep(.5)

        cleanup = asyncio.create_task(finish(), name="loopy-owned-cleanup")
        cancelled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                # A second cancellation must not abandon partly closed provider
                # tasks and release the robot lock while they are still alive.
                cancelled = True
        cleanup.result()
        if cancelled:
            raise asyncio.CancelledError


def play_memstore_token(args, credential, *, workspace=False):
    if (args.live_model not in PLAY_MODELS or args.mode != "network" or not args.memstore
            or "memory" not in args.coordination_promote):
        return None
    if workspace:
        token = (credential("LOOPY_MEMSTORE_SERVICE_TOKEN") or "").strip()
        return token if token.startswith("msa_") else None
    token = (credential("LOOPY_MEMSTORE_TOKEN") or "").strip()
    return token if token and not token.startswith("msa_") else None


def provider_factory(args, key: str, *, memstore_token=None, workspace_token=None, text_reader=None, deck_seed=None):
    """Build the selected conversational provider on wake."""
    if getattr(args, "er_only", False) or getattr(args, "body_stub", False):
        return None
    from urllib.parse import quote

    from websockets.asyncio.client import connect

    from loopy.providers.gemini_runtime import GeminiConfig, GeminiProvider
    from loopy.runtime.host import runtime_tools

    provider_class = GeminiProvider
    config_class = GeminiConfig
    play = args.live_model in PLAY_MODELS
    live1 = args.live_model == LIVE1_MODEL
    if play:
        from loopy.providers.gpt_live import GPTLiveProvider, PlayConfig

        # Load the media stack before wake retention starts. First-use imports
        # on the event loop can otherwise stall microphone delivery on wake.
        if live1:
            from loopy.providers.live1 import Live1Peer, Live1Provider
        else:
            from loopy.providers.gpt_media import LivePeer
        if memstore_token:
            from loopy.providers.memstore import store_client
        provider_class, config_class = (Live1Provider if live1 else GPTLiveProvider), PlayConfig
    duplex = args.live_model == DUPLEX_MODEL
    if duplex:
        from loopy.providers.duplex import DuplexProvider, LiveSocket
        provider_class = DuplexProvider

    # Only the synthetic conversation harness fixes the order of the
    # character cards. Without a seed every wake draws a fresh deck.
    run = secrets.token_hex(8) if deck_seed is None else deck_seed

    async def open_transport():
        if live1:
            return Live1Peer(key, GEMINI_URL)
        if play:
            if args.helper == "own":
                from loopy.providers.own_helper import OwnHelperPeer
                return OwnHelperPeer(key)
            return LivePeer(key)
        if duplex:
            return LiveSocket(key)
        try:
            return await connect(f"{GEMINI_URL}?key={quote(key, safe='')}",
                                 open_timeout=15, close_timeout=3, max_queue=32,
                                 max_size=2 * 1024 * 1024, ping_interval=20, ping_timeout=20)
        except Exception:
            # The underlying exception can include the credential-bearing URI.
            raise RuntimeError("Gemini connection failed") from None

    def build(host):
        marked = getattr(getattr(host, "body_policy", None), "marked_playback", None)
        def on_text(role, text):
            expression = host.motion.expression
            now = time.monotonic()
            if role == "user":
                expression.note_user_text(now, text)
            elif role == "assistant":
                expression.note_output_text(now, text)

        shared = dict(model=args.live_model, camera_enabled=not args.no_camera,
                      motion_available=not args.no_motion, tracking=not args.no_face_tracking,
                      gemma_body=getattr(args, "body_controller", "classic") == "gemma",
                      conversational_body=getattr(getattr(host, "body_policy", None), "conversation", False))
        if play:
            config = config_class(**shared, eagerness=args.speech_eagerness, character=args.character, mouth=args.mouth, will=args.will, helper=(args.helper_model, args.helper_tier), decide=args.decide, own_mind="all" if args.feel == "on" else "wishes" if args.inner != "off" else "", voice=live_voice.LiveVoice("Kore") if live1 else live_voice.chosen(args.voice),
                                  thinking_level=args.thinking_level, proactive_video=args.proactive_video == "on", vad_silence_ms=args.vad_silence_ms or None,
                                  body_sounds=getattr(getattr(getattr(host, "body_policy", None), "stream", None), "aloud", None) is not None,  # she is told of them only if they are there
                                  curious=args.curious != "off", own_pictures=args.own_pictures == "on", draws=args.draws == "on",
                                  patience=args.patience if args.quick_words else "off",  # by the sound of a voice alone it would hold back what answers somebody
                                  reserve_s=args.playback_reserve_ms / 1000,
                                  talk=(run, host.wakes),
                                  er_looks=args.er == "on" and args.er_track == "on", cards=getattr(args, "keepsake", "on") == "on",
                                  recorded_moves=bool(getattr(getattr(host, 'motion', None), 'libraries', None)))
        else:
            config = config_class(**shared, voice="Fola" if duplex else "Laomedeia",
                                  recorded_moves=bool(getattr(getattr(host, 'motion', None), 'libraries', None)),
                                  er_gestures=getattr(args, "er_gestures", False),
                                  er_looks=args.er == "on" and args.er_track == "on",
                                  thinking_level=args.thinking_level,
                                  media_resolution="MEDIA_RESOLUTION_" + args.media_resolution.upper(),
                                  include_thoughts=args.include_thoughts == "on",
                                  video_mime="image/" + args.video_format,
                                  vad_silence_ms=args.vad_silence_ms or None)
        local_options = {}
        tool_handler = host.on_tool
        if play:
            def selected_face():
                observation = host.motion.observation
                if observation and len(observation.candidates) == 1 and host.motion.attention.visibility == "visible":
                    return host.motion.attention.face
                return None

            def task_status(ident):
                return next((task for task in host.coordination._cognition.get("tasks", ())
                             if task["id"] == ident), None)

            def tool_handler(name, arguments, ident):
                if name in ("background_task", "revise_task"):
                    cognition = host.coordination._cognition
                    worker = cognition.get("worker_availability") or {}
                    if not worker.get("available") or cognition.get("autonomy_enabled") is False:
                        return {"accepted": False, "reason": "research_worker_unavailable"}
                return host.on_tool(name, arguments, ident)

            local_options = dict(face=selected_face, task_status=task_status, body_context=host.live_body_context,
                                 object_tool=getattr(getattr(host, "embodied", None), "find_object", None),
                                 people_tool=lambda: getattr(getattr(host, "body_policy", None), "people_tool", None),
                                 lookout=getattr(getattr(host, "body_policy", None), "lookout", None),
                                 judging=lambda: getattr(getattr(host, "body_policy", None), "judging", None),
                                 memstore=store_client(memstore_token, workspace_token) if memstore_token else None,
                                 reader=text_reader, keepsake=getattr(host, "keepsake", None), talk=getattr(host, "talk", None), outside=getattr(host, "outside", None), memory=getattr(host, "memory", None), errands=getattr(host, "errands", None),
                                 album=getattr(host, "album", None), places=getattr(host, "places", None), own_body=getattr(host, "own_body", None), chest=getattr(host, "chest", None), deep=getattr(host, "deep", None), tune=getattr(host, "tune", None), hers=getattr(host, "hers", None),
                                 research_enabled="autonomy" in args.coordination_promote,
                                 coordination_ready=lambda: host.coordination is None or host.coordination.policy.healthy,
                                 history_required=lambda: host.history_required())
        return provider_class(host.runtime, host.outputs, host.hub, open_transport, config=config,
                              **local_options,
                              capabilities=lambda: host.capabilities,
                              on_tool=tool_handler, extra_tools=runtime_tools(
                                  host.coordination is not None and 'cognition' in host.coordination.policy.promoted,
                                  host.coordination is not None and 'memory' in host.coordination.policy.promoted),
                              situation=host.situation, activity_effect=host.activity_effect,
                              on_text=on_text, on_observation=host.observe_provider,
                              playback_words=marked.words if marked is not None else None,
                              mark=marked.mark if marked is not None else None,
                              continuation=host.provider_continuation,
                              context_sources=lambda: (set(host.coordination._provider_sources)
                                                       if host.coordination else set()))
    return build


def world_outside(args, host, key):
    """What looks things up for the voice. Whom the owner has enrolled and what is in the notebook stays here as much as whoever has been met."""
    from loopy.providers.gpt_tools import OUTSIDE
    from loopy.providers.outside import Outside, household, private_place

    kinds = OUTSIDE - {"weather", "news"} if args.web == "search" else OUTSIDE

    def private():
        notebook = host.coordination._cognition.get("memories", ()) if host.coordination else ()
        return household(getattr(host, "keepsake", None), host.talk, known_by_name(host), [str(m.get("text", "")) for m in notebook])
    logging.getLogger("httpx").setLevel(logging.WARNING)  # or every address it asks stands in the log, and with it whose weather that was
    LOG.info("The world outside: %s, place %s, at most $%.2f a day", ", ".join(sorted(kinds)), "given" if args.place not in ("auto", "off") else args.place, args.web_budget_usd)
    isolated = args.mode == "simulator" or args.live_model == LIVE1_MODEL and args.her_memory == "read"
    return Outside(key, place=args.place, folder=None if isolated else private_place(), keeps=args.keepsake != "off", limit=args.web_budget_usd, private=private, kinds=kinds)


def her_home(args, host, policy, key, owned):
    """What she remembers of the places she stands at, and whoever answers questions about them."""
    from loopy.perception import faces
    from loopy.perception.footing import apart
    from loopy.perception.home import Home, Silhouettes, fetched, private_place
    from loopy.perception.keepsake import ago
    from loopy.perception.views import thing, whereabouts, words_of
    from loopy.providers.where import Where

    try:
        network = fetched()
    except Exception as wrong:
        network = None
        LOG.warning("What finds people in a picture cannot be read (%s)", type(wrong).__name__)
    if network is None:
        LOG.warning("She takes no pictures of her home: python -m loopy.perception.home fetch has to download first what finds the people in them")
    else:
        try:
            looks = faces.fetched() is not None
        except Exception:
            looks = False
        if not looks:  # a face on a telephone would be kept, and leave with a question
            network = None
            LOG.warning("She takes no pictures of her home: python -m loopy.perception.faces fetch has to download first what takes the last look for a face in them")
    folder, simulated = args.places_folder, args.mode == "simulator"
    folder = folder or (None if simulated else private_place())
    home = host.keepsake.home = Home(folder, keeps=args.places == "on", people=Silhouettes(network) if network else None, shows_a_face=host.keepsake.shows_a_face)

    def asks():
        """Where whoever has just spoken sits, if the eyes and the judgment can tell."""
        eyes, mind = getattr(getattr(policy, "stream", None), "eyes", None), getattr(policy, "judging", None)
        people = [p for p in eyes.picture[3] if p.kind == "person"] if eyes is not None and eyes.fault is None else []
        if mind is not None and mind.scene.lines and mind.scene.lines[-1].near == "":  # that came from where she sees nobody
            return None
        if len(people) > 1 and mind is not None:
            watcher = mind.judge.read.watcher
            people = [p for p in people if watcher.names.get(p.id) == (watcher.spoke[0] or watcher.near)]
        return (float(people[0].bearing), float(people[0].distance)) if len(people) == 1 else None

    def shown():
        """What somebody has shown her in this visit, as far as she knows where it is, and not if they have told her of it in confidence: whoever asks may be the one it is hidden from."""
        now, secret = host.clock(), {w for row in getattr(getattr(host, "memory", None), "turns", ()) if row["secret"] for w in words_of(row["text"])}
        lines = [f"{t.name}, {whereabouts(apart(t.yaw + home.offset, 0.), t.pitch)}, {ago(now - t.seen)}" for t in host.keepsake.things
                 if t.placed and home.sure and math.isfinite(t.seen) and thing(t.name)[0] not in secret]
        return ["Things that came up in this visit and where she saw them last: " + "; ".join(lines) + "."] if lines else []

    LOG.info("Her home: %s, %d places, %d visits with pictures", args.places, len(home.places), len(home.visits))
    host.places = Where(key, home, folder=folder if home.keeps else None, asker=asks, things=shown, shows_a_face=host.keepsake.shows_a_face)
    owned.push_async_callback(host.places.close)


def known_by_name(host):
    """Everybody who is enrolled, by face or voice, and whom she remembers. They may be spoken of without being here."""
    faces = getattr(getattr(host, "identity_reader", None), "gallery", None)
    enrolled = [p.name for p in host.faces.gallery.people] if getattr(host, "faces", None) is not None else []
    voices = getattr(getattr(getattr(host, "diarization", None), "voice", None), "gallery", None)
    before = host.memory.names() if getattr(host, "memory", None) is not None else ()
    return (*before, *enrolled, *getattr(faces, "people", ()), *getattr(voices, "profiles", ()))


def seen_by_memory(host, names):
    """Whoever is in the newest picture is also who may hear what she remembers. ``names`` as they are."""
    if host.memory is not None:
        host.memory.saw(host.clock(), names, denied={name.casefold() for name in host.keepsake.denied} & host.keepsake.unsaid)
    return names


def memory_store(args, credential):
    """How to open her store, or None. With Gemini Live 1 she can only ask it, and the simulator never looks for the key of the real one."""
    from loopy.book.store import Store
    if getattr(args, "live_model", None) == LIVE1_MODEL:
        if args.mode != "network" or args.her_memory != "read":
            return None
        from loopy.book.trial import RecallOnly as Store
    token = (credential("LOOPY_MEMSTORE_TOKEN") or "").strip()
    if token and not token.startswith("msa_"):  # never the key of everybody in her organization
        return lambda thread: Store(token, thread)


def her_memory(args, credential, voice=None, mind=lambda: None):
    """What Loopy knows from before today, or None. Without a book, or with one that cannot be read, she wakes up without it, as she did before there was any."""
    from loopy.book.memory import Memory
    from loopy.book.shelf import Shelf, place

    def strange():
        """A voice that is surely nobody's in the gallery, just now. Whoever sings in a song is none, or music would close what is theirs for as long as it plays."""
        tune = getattr(getattr(mind(), "scene", None), "tune", None)
        return voice is not None and (tune is None or tune["quiet"] is not None) and any(turn.known is None and voice.clock() - turn.known_at < 5 for turn in voice.turns.values())
    try:
        shelf = Shelf(args.memory_folder or place())
        empty = not [*shelf.lines()]  # and every line of it is whole, or she would stumble over it in the middle of a talk
        state = shelf.status(), shelf.people, shelf.called("")
    except Exception as wrong:  # whatever has happened to those files, she wakes up
        LOG.warning("She wakes up without her memory, because her book cannot be read (%s)", type(wrong).__name__)
        return None
    if empty and (args.her_memory == "read" or not shelf.book["home"]):  # a new book fills by itself, once somebody has said who is at home
        LOG.warning("She wakes up without her memory, because nothing is written yet and nothing of this talk is kept. %s", "--her-memory on lets a new book fill" if shelf.book["home"]
                    else "Say who is at home with python -m loopy.book seed, and a book begins")
        return None
    store = memory_store(args, credential)
    LOG.info("Her memory: %s, %s, %s", args.her_memory, state[0], "her store can be asked" if store else "from this computer alone" + ", because LOOPY_MEMSTORE_TOKEN is not set or not her own" * (getattr(args, "live_model", None) != LIVE1_MODEL or args.mode == "network"))
    return Memory(shelf, store, keeps=args.her_memory == "on", strange=strange)


def keep_moments(memory, mind):
    """How she feels goes into the moments of her life, when it clearly leaves its rest. What happened then is written while she sleeps."""
    from loopy.book.memory import NEAR_S
    from loopy.book.moment import Moment, Moments
    from loopy.book.shelf import ANYONE
    from loopy.judgment.mood import Kept

    def around():
        """Who is there now, whether anybody else is, and who may hear of it: what was said between two people stays with them."""
        now = memory.clock()
        names = tuple(sorted({n for n, (_, until) in memory.faces.items() if now - until < NEAR_S} | {n for n, at in memory.voices.items() if now - at < NEAR_S}))
        return names, memory.listening.strangers, (names or tuple(memory.shelf.book["home"])) if memory.turns and memory.turns[-1]["secret"] else ANYONE
    try:
        moments = Moments(memory.shelf)
    except Exception as wrong:
        LOG.warning("Her moments cannot be read, so none are written (%s)", type(wrong).__name__)
        return
    if (quick := getattr(mind, "quick", None)) is not None:
        def bare(since):
            moments.load()
            return [(m.id, m.began) for m in moments.all if m.kind == "happened" and m.began >= since and m.pleased is None]

        def write(work):
            try:
                work()
            except OSError:
                raise  # the disk is full, and may not be for long. That is counted where the rest of her memory is written
            except Exception as wrong:  # a file that nobody can read. Without this the memory's service would end, and Play with it
                LOG.error("No more moments are written (%s)", type(wrong).__name__)
                quick.kept = None
        quick.kept = Kept(lambda **parts: moments.add(Moment(**parts)).id, moments.learn, lambda work: memory.todo.append(lambda: write(work)), around, lambda: mind.began + time.time() - memory.clock(), bare)


def her_album(host, body_policy, own=False):
    """Who takes the pictures for her album, or None. As with her memory: whatever has happened to those files, she wakes up."""
    from loopy.book.album import Album
    from loopy.runtime.album import Photographer

    if getattr(host, "memory", None) is None or getattr(host, "keepsake", None) is None:
        LOG.warning("She wakes up without her album, because she has no memory that it could be in")
        return None
    try:
        album = Album(host.memory.shelf)
        for moment in [*album.moments.all, *album]:  # every row is whole, or she would stumble over it in the middle of a talk
            album.tells(moment)
        LOG.info("Her album: %s", {state: sum(row["state"] == state for row in album.rows.values()) for state in ("waiting", "sending", "sent", "here", "unwanted")})
    except Exception as wrong:
        LOG.warning("She wakes up without her album (%s)", type(wrong).__name__)
        return None
    return Photographer(host, album, exposure=body_policy.exposure, known=lambda: known_by_name(host), own=own)


def er_transport(key: str):
    """Lazy ER socket; the credential-bearing URI never reaches an exception or log."""
    from urllib.parse import quote

    from websockets.asyncio.client import connect

    async def open_transport():
        try:
            return await connect(f"{GEMINI_URL}?key={quote(key, safe='')}", open_timeout=15, close_timeout=3,
                                 max_queue=32, max_size=4 * 1024 * 1024, ping_interval=20, ping_timeout=20)
        except Exception:
            raise RuntimeError("Robotics ER connection failed") from None
    return open_transport


def camera_calibration(mini, mode: str = "sdk"):
    """Full-resolution intrinsics from the SDK; None leaves look_at_point rejected.

    ``mode`` (--er-calibration) swaps in the focal lengths measured for the Wireless camera's
    1280x720 stream; any other camera or stream keeps the SDK's, with a warning."""
    from loopy.perception.fusion import Calibration

    try:
        camera = mini.media.camera
        width, height = camera.resolution
        if camera.K is None:
            return None
        calibration = Calibration(camera.K, camera.D, width, height, getattr(mini, "T_head_cam", None))
    except Exception:
        LOG.warning("Camera calibration unavailable; ER gaze will be rejected")
        return None
    if mode == "sdk":
        return calibration
    specs = getattr(getattr(camera, "camera_specs", None), "name", None)
    if specs != "wireless" or (width, height) != (1280, 720):
        LOG.warning("--er-calibration %s is measured for the Wireless camera at 1280x720, not %s at %dx%d; "
                    "keeping the SDK's intrinsics", mode, specs or "unknown", width, height)
        return calibration
    return calibration.with_measured_focal(mode)


def pointer_trace_path(args) -> Path | None:
    """--pointer-trace, else beside the ER trace, so er_review finds both."""
    if getattr(args, "pointer_trace", None) is not None:
        return args.pointer_trace
    er_trace = getattr(args, "er_trace", None)
    return None if er_trace is None else er_trace.with_name(er_trace.stem + ".pointer.jsonl")


def pointer_client(args, credential):
    """The Perceptron pointer; its keys come from the environment or the ignored .env."""
    import loopy.providers.pointer as loopy_pointer

    perceptron, openrouter = credential("PERCEPTRON_API_KEY"), credential("OPENROUTER_API_KEY")
    if not perceptron and not openrouter:
        raise RuntimeError("PERCEPTRON_API_KEY or OPENROUTER_API_KEY is required for --pointer perceptron")
    return loopy_pointer.build(perceptron_key=perceptron, openrouter_key=openrouter,
                               timeout_s=args.pointer_timeout, budget_usd=args.pointer_budget_usd)


def embodied_factory(args, key: str, calibration, *, clock=time.monotonic, tracker=None, pointer=None,
                     gesture_worker=None, read_state=None):
    from loopy.providers.er import Embodied, ErConfig, Trace
    from loopy.providers.er_glance import Glances

    track = getattr(args, "er_track", "off") == "on"
    find_again = track and getattr(args, 'body_controller', '') == 'gemma'
    pointing = getattr(args, "pointer", "off") != "off" and pointer is not None
    arm, heartbeat = er_input_settings(args)
    sim_room = bool(getattr(args, "sim_room", None))
    webcam_trial = getattr(args, "er_only", False) or getattr(args, "er_gestures", False)
    fixed_camera = webcam_trial and args.mode == "simulator" and not sim_room
    source = {GPT_LIVE_MODEL: "gpt_live", LIVE1_MODEL: "gemini_live_1"}.get(getattr(args, "live_model", None), "gemini_live")
    config = ErConfig(fixed_camera=fixed_camera, sim_room=sim_room, standalone=getattr(args, "er_only", False),
                      transcript_source=source,
                      audio_grace_s=4. if getattr(args, "er_only", False) and arm == "audio" else 0.,
                      # In Play, ER and the local tracker should see the
                      # same camera frame at the same aspect ratio.
                      dashboard=getattr(args, "hud", "off") == "on" and not find_again,
                      gestures=getattr(args, "er_gestures", False), pose_goals=getattr(args, "er_pose_goals", False),
                      mode=args.er, arm=arm, thinking_level=args.er_thinking,
                      heartbeat_s=heartbeat, daily_budget_usd=args.er_budget_usd,
                      look_ttl=args.er_look_hold, speech_quiet_s=args.er_speech_pause,
                      paid_tier=args.er_paid_tier,
                      media_resolution=None if args.er_media_resolution == "default"
                      else f"MEDIA_RESOLUTION_{args.er_media_resolution.upper()}",
                      find_again=find_again,
                      track=track, track_s=getattr(args, "er_track_seconds", 8.0),
                      reground_s=getattr(args, "er_reground", 3.0),
                      pointer=args.pointer_mode if pointing else "off",
                      pointer_reground_s=getattr(args, "pointer_reground", 1.5))

    def build(host):
        embodied = Embodied(host.runtime, host.outputs, host.hub, host.motion, er_transport(key), config=config,
                        calibration=calibration, clock=clock, trace=Trace(args.er_trace, clock=clock),
                        budget_path=ROOT / ".loopy-er" / "budget.json",
                        live_ready=lambda: host.provider is not None and getattr(host.provider, "ready", False),
                        live_decided=lambda utterance: host.provider is not None
                        and host.provider.decision_complete(utterance),
                        audible=lambda: host.outputs.speech_audible or host.outputs.speech_pending,
                        tracker=tracker, pointer=pointer if pointing else None,
                        glances=Glances(key) if getattr(args, "body_motion", "") == "stream" else None,
                        pointer_trace=Trace(pointer_trace_path(args), clock=clock) if pointing else None)
        if config.gestures:
            from loopy.motion.generated import GeneratedGestures

            host.er_owns_gestures = True
            host.motion.expression.behavior_controlled = True

            def report(effect, status, details):
                embodied.trace.emit("gesture", id=effect.id, state=status, **details)
                warning = details.get("warning")
                if status in ("rejected", "expired", "unavailable"):
                    reason = str(details.get("reason") or status).replace("_", " ")
                    warning = f"Gesture did not start ({reason})."
                if warning and host.runtime.is_current(effect.scope):
                    LOG.warning("%s", warning)
                    host.observe_provider("body_tool_result", utterance=effect.id, at=clock(),
                                          event_id=f"{effect.id}:{status}", action=effect.value, result=warning)
                    if embodied.session is not None:
                        embodied.session.note_motion_warning(effect.scope, warning)
                    if status == "admitted" and host.provider is not None:
                        host.provider.enqueue_context("[BODY RESULT] " + warning, provenance="body_result", response=False)
                terminal = status not in ("queued", "clamped", "retimed", "generated", "residual_limited", "admitted", "first_writer_output")
                if terminal and host.provider and host.runtime.is_current(effect.scope):
                    gesture = embodied.gestures.last_gesture if embodied.gestures.effect == effect else None
                    result = {"state": status, **details}
                    if gesture:
                        result["gesture"] = gesture
                    host.provider.enqueue_context("[BODY RESULT] " + json.dumps(
                        result), provenance="body_result", response=False)

            if gesture_worker is not None:
                embodied.trace.emit("gesture_worker_ready", **gesture_worker.info)
            else:
                embodied.trace.emit("gesture_worker_unavailable")
            embodied.gestures = GeneratedGestures(gesture_worker, read_state, host, report)
            host.motion.gesture_listener = embodied.gestures.writer_event
        return embodied
    return build


async def tracker_service(tracker):
    """The ER object tracker's worker thread lives exactly as long as this task."""
    tracker.start()
    try:
        await asyncio.Future()
    finally:
        await asyncio.to_thread(tracker.close)


async def feel_moved(lookout, mini, *, interval=.03):
    """Pass on what the robot's motion sensor says. The SDK has the last reading, so this asks nothing of the network. A Lite has none."""
    misses, began, felt = 0, lookout.clock(), False  # felt: whether it has said anything yet, or that has been noted
    while misses < 20:  # an optional service that ends must not stop the app
        await asyncio.sleep(interval if not misses else 1.)
        try:
            lookout.feel(lookout.clock(), reading := mini.imu)
            misses = 0
            if not felt and (reading is not None or lookout.clock() - began > 10):
                felt = True
                LOG.info("The motion sensor tells when Loopy is moved" if reading is not None else "No motion sensor: only the pictures tell when Loopy has been moved")
        except (AssertionError, AttributeError, ValueError, RuntimeError, OSError) as exc:  # the link is away, or this SDK has no sensor
            misses, last = misses + 1, exc
    LOG.warning("Nobody feels any more whether Loopy is moved (%s)", type(last).__name__)
    await asyncio.Future()


async def direction_watch(host, robot_host: str, *, interval=.1, sim_read=None):
    """Share the active microphone's direction readings with the body, ER and HUD."""
    from loopy.devices.health import RobotHealth
    from loopy.perception.fusion import doa_bearing

    misses = 0
    try:
        with (nullcontext() if sim_read is not None else RobotHealth(robot_host)) as health:
            read = sim_read if sim_read is not None else lambda: health.get("/api/state/doa")
            while True:
                await asyncio.sleep(interval)
                perception = getattr(host, 'perception', None)
                er_running = host.embodied is not None and host.embodied.running
                policy = getattr(host, "body_policy", None)
                spatial = policy is not None and getattr(policy.worker, "uses_direction", False)
                if not er_running and perception is None and not spatial:
                    continue
                try:
                    reading = await asyncio.to_thread(read)
                except Exception:
                    misses += 1
                    if misses % 20 == 0:
                        LOG.warning("Direction of arrival unavailable (%d reads); direction unknown", misses)
                    await asyncio.sleep(min(5, .5 * misses))
                    continue
                misses = 0
                if reading is None and sim_read is not None and spatial:
                    policy.offer_direction(None, False)
                if isinstance(reading, dict) and isinstance(reading.get("angle"), (int, float)):
                    bearing = doa_bearing(float(reading["angle"]))
                    if math.isfinite(bearing):
                        speech = bool(reading.get("speech_detected"))
                        if spatial and type(reading.get("speech_detected")) is bool:
                            policy.offer_direction(bearing, speech)
                        if er_running:
                            if sim_read is None:
                                host.embodied.on_direction(bearing, speech)
                            else:
                                host.embodied.on_direction(bearing, speech, source="sim_room_audio")
                        if perception is not None:
                            perception.on_direction(bearing, speech)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        LOG.warning("Direction poller stopped (%s). Speech direction is unavailable.", type(exc).__name__)
    await asyncio.Future()  # an optional service ending must not stop the app


def decision_client(args, consumer, credential):
    timeout = 1.5 if consumer == 'behavior' else 5.
    provider = getattr(args, consumer + '_provider')
    if provider == 'openai':
        from loopy.providers.decisions import DecisionsClient
        key = credential('OPENAI_API_KEY')
        if not key:
            raise RuntimeError('OPENAI_API_KEY is required for OpenAI Decisions')
        return DecisionsClient(key, timeout=timeout)
    if provider == 'celeris':
        from loopy.providers.decisions import CelerisDecisionsClient
        key = credential('CELERIS_API_KEY')
        if not key:
            raise RuntimeError('CELERIS_API_KEY is required for Celeris Decisions')
        return CelerisDecisionsClient(key, timeout=timeout)
    from loopy.behavior.behavior import ReadsClient
    return ReadsClient(args.reads_url, timeout=timeout, lane=consumer)


def own_voices(args):
    """Whom she may know by the voice: from what tools/dev/voices.py made for this computer, or else from the older file of a saved setting.
    None if neither is there or can be read. Then voices have no names, and that is no reason not to wake."""
    from loopy.perception import voice
    for path in (None if args.mode == "simulator" else voice.place(), args.voice_gallery):
        try:
            if path is not None and path.is_file():
                gallery = voice.VoiceGallery.load(path)
                LOG.info("Voices are matched on this computer, %s in the gallery", len(gallery.profiles))
                return gallery
        except Exception as wrong:
            LOG.warning("The gallery of voices in %s cannot be read (%s: %s)", path.parent.name, type(wrong).__name__, str(wrong)[:120])
    return None


def own_faces(args, host, body_policy):
    """What matches faces on this computer, or None. She does without if anything of it is missing."""
    from loopy.perception import faces
    eyes = body_policy.stream.senses[1] if getattr(body_policy, "stream", None) is not None else None
    if eyes is None or not faces.chosen(args.body_motion, args.identity_provider):
        return None
    try:
        if (files := faces.fetched()) is None:
            raise FileNotFoundError("run python -m loopy.perception.faces fetch")
        gallery, matcher = faces.Gallery.load(), faces.Matcher(files)
    except Exception as wrong:
        LOG.warning("Loopy knows nobody by the face (%s: %s)", type(wrong).__name__, str(wrong)[:120])
        return None
    LOG.info("Faces are matched on this computer, %s in the gallery", len(gallery.people))

    def hides(name):  # without a keepsake nobody could say "that's not me"
        keepsake = getattr(host, "keepsake", None)
        return keepsake is None or name.casefold() in keepsake.unsaid

    def mistaken(name):
        body_policy.stream.forget_names()
        if (keepsake := getattr(host, "keepsake", None)) is not None:
            keepsake.take_back(host.clock(), name)
        if host.memory is not None:
            host.memory.doubt(host.clock(), name)
    return faces.Faces(gallery, matcher, eyes, awake=lambda: host.runtime.snapshot.state == "engaged", mistaken=mistaken,
                       hides=hides, clock=host.clock)


def history_selector(args, credential):
    """Construct the optional background selector; never perform a provider read."""
    if args.live_history_mode == 'native' or args.coordination != 'chord':
        return None
    key = credential('OPENAI_API_KEY')
    if not key:
        # Rich candidate history remains available; unavailable selection must
        # never be represented as a successful zero-image decision.
        return None
    from loopy.providers.decisions import DecisionsClient
    from loopy.providers.history_selection import HistorySelector
    return HistorySelector(DecisionsClient(key, timeout=8., model='gpt-6-luna'))


async def run_connected(args: argparse.Namespace):
    if args.body_controller == "gemma":
        from loopy.motion.body_policy import PolicyWorker
        worker = PolicyWorker(args.body_checkpoint or Path.home()/"loopy-body-gym/adapter")
        if args.speech_director:
            worker.speech_director = args.speech_director.expanduser()
        # The stream never asks the model, which takes about 18 s and 12 GB to load. Only a checkpoint that answers in reactions is there for the stream.
        asked = args.body_motion != "stream" or worker.uses_reactions
        try:
            try:
                if asked:
                    await worker.start()
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                LOG.error("Gemma startup failed (%s). Check the checkpoint at %s and "
                          "the worker installed by scripts/loopy-sim setup-body-policy.",
                          type(exc).__name__, worker.checkpoint)
                raise
            if args.mode == "network" and not worker.uses_conversation:
                LOG.error("There is no conversational checkpoint at %s. Check the path and the worker installed by "
                          "scripts/loopy-sim setup-body-policy.", worker.checkpoint)
                raise ValueError("Physical Gemma trials require a conversational checkpoint with path rehearsal")
            folder = "%s only tells how she speaks" if worker.checkpoint.is_dir() else "There is no checkpoint at %s"
            LOG.info("Gemma body policy loaded from %s" if asked else "Gemma is not loaded, since the stream moves the body. " + folder, worker.checkpoint)
            return await _run_connected(args, body_worker=worker)
        finally:
            await worker.close()
    if not args.er_gestures:
        return await _run_connected(args)
    from loopy.motion.generated import GestureWorker
    worker = GestureWorker(ROOT, pose_goals=args.er_pose_goals)
    try:
        try:
            info = await worker.start()
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            await worker.close()
            LOG.warning("Gesture worker unavailable (%s); run scripts/loopy-sim setup-gestures. "
                        "Continuing with ER gaze.", type(exc).__name__)
            return await _run_connected(args)

        LOG.info("Gesture worker ready: %s (%.1fs)", info["models"], info["warmup_s"])
        return await _run_connected(args, worker)
    finally:
        await worker.close()


async def _run_connected(args, gesture_worker=None, body_worker=None):
    """What is put on ``owned`` is closed even if the rest of the setup fails."""
    pretend(args.pretend_time)
    async with AsyncExitStack() as owned:
        if args.live_model == LIVE1_MODEL and args.her_memory != "off":
            from loopy.book.trial import simulated_folders, snapshot
            try:
                if args.mode == "network":
                    args = owned.enter_context(snapshot(args))
                elif args.mode == "simulator":
                    simulated_folders(args)
            except ValueError as why:  # main prints only the type and the place of an error, so the sentence is said here
                LOG.error("%s", str(why)[:1].upper() + str(why)[1:])
                raise
        return await _run_owned(args, owned, gesture_worker, body_worker)


async def _run_owned(args, owned, gesture_worker, body_worker):
    # All credential loading, SDK imports and local hardware I/O stay behind run.
    from dotenv import dotenv_values
    from reachy_mini import ReachyMini

    from loopy.devices.audio import AudioBridge
    from loopy.devices.devices import (
        VerifiedPlayerClear,
        camera_capture,
        prepare_media,
        robot_locks,
        robot_owner,
    )
    from loopy.devices.health import RobotHealth
    from loopy.motion.motion import FaceTracker, Motion, initial_pose
    from loopy.operator.sidechannel import Sidechannel, default_socket
    from loopy.perception.attention import GazeFollower
    from loopy.runtime.host import LoopyHost

    configuration = None
    def credential(name):
        nonlocal configuration
        if os.environ.get(name):
            return os.environ[name]
        if configuration is None:
            configuration = dotenv_values(ROOT / ".env")
        return configuration.get(name)

    voice_key, er_key = provider_credentials(args, credential)
    key = credential("OPENAI_API_KEY") if args.live_model == LIVE1_MODEL else voice_key
    memstore_token = play_memstore_token(args, credential)
    workspace_token = play_memstore_token(args, credential, workspace=True) if memstore_token else None
    high_detail = args.live_model in PLAY_MODELS and args.media_resolution == "high" and not args.no_camera
    text_reader = None
    if high_detail:
        from loopy.perception import reading
        if reading.available():
            text_reader = reading.read_text
    if args.live_model in PLAY_MODELS:
        # Load the HTTP client's asyncio backend before audio and motion begin.
        from anyio.lowlevel import checkpoint

        await checkpoint()
    detector = await load_wake_detector(args)
    if detector is not None:
        LOG.info("Hey Loopy %s loaded; threshold %.6f; acoustic acceptance pending",
                 "candidate trial" if args.wake_trial else "detector", detector.threshold)

    class HeldPolicyMini(ReachyMini):
        def _configure_mediamanager(self, media_backend, log_level):
            if args.sim_audio_dir:
                from reachy_mini.media.media_manager import MediaBackend, MediaManager

                from loopy.devices.sim_audio import SimAudio
                media = MediaManager(backend=MediaBackend.NO_MEDIA, log_level=log_level)
                media.audio = SimAudio(args.sim_audio_dir)
                return media
            if args.sim_room:
                # The simulator's room replaces SDK video. Keep local laptop audio
                # even when the mockup daemon was started with --no-media.
                from reachy_mini.media.audio_gstreamer import GStreamerAudio
                from reachy_mini.media.media_manager import MediaBackend, MediaManager

                media = MediaManager(backend=MediaBackend.NO_MEDIA, log_level=log_level)
                media.audio = GStreamerAudio(log_level=log_level)
                return media
            return super()._configure_mediamanager(media_backend, log_level)

        def set_automatic_body_yaw(self, enabled):
            # SDK construction normally writes this policy. Preserve its current
            # setting, including during no-motion operation and asleep startup.
            return None

    simulator = args.mode == "simulator"
    local = args.mode in ("local", "simulator")
    locks = robot_locks(ROOT, args.hardware_id, mode=args.mode, host=args.host)
    with robot_owner(*locks), RobotHealth(args.host) as health:
        state = await asyncio.to_thread(health_snapshot, health, args.hardware_id, simulator=simulator)
        with HeldPolicyMini(host=args.host, connection_mode="localhost_only" if local else "network",
                            spawn_daemon=False, media_backend="local" if local else "webrtc",
                            log_level="WARNING") as mini:
            if simulator:
                verify_mockup(mini.client.get_status().model_dump())
                mini.media.start_recording()
                mini.media.start_playing()
            mic_decoder = None
            if not args.sim_audio_dir:
                mic_decoder = await prepare_media(mini.media, local=local)
            await asyncio.to_thread(health.reset_connection)
            state = await asyncio.to_thread(health_snapshot, health, args.hardware_id, simulator=simulator)
            motion = Motion(initial_pose(mini, state),
                            enabled=not args.no_motion and state.get("control_mode") == "enabled",
                            track=not args.no_face_tracking, sway=False, libraries={},
                            body_assist=args.body_assist == "on" and args.body_controller != "gemma",
                            reach_model=args.reach_model, halfway=args.body_motion == "stream")
            if not args.no_motion:
                from loopy.motion.stalls import Stalls
                motion.stalls = Stalls().start()
                owned.callback(motion.stalls.close)
            if motion.body_assist:
                LOG.info("Body assist on: the body turns up to 45 deg toward wide gaze targets")
            if getattr(args, 'recorded_moves', False):
                from loopy.motion.moves import load_libraries
                try:
                    motion.libraries = await asyncio.to_thread(load_libraries)
                except (OSError, ValueError) as exc:
                    LOG.warning("Recorded performances unavailable (%s)", type(exc).__name__)
            motion.gaze_follower = GazeFollower(max_speed=args.tracking_speed, responsive=args.body_face_follow)
            motion.object_follower = GazeFollower(max_speed=args.tracking_speed)
            if args.body_idle_motion:
                from loopy.motion.idle import IdleMotion
                motion.idle_motion = IdleMotion(responsive=args.tracking_speed > 30, assist=args.body_assist == "on")
            room_camera = None
            if args.sim_room:
                from loopy.devices.sim_room import SimRoomCamera
                room_camera = SimRoomCamera(args.sim_room, mini, toys=args.sim_room_toys)
            room_calibration = room_camera.calibration if room_camera else None
            face_calibration = room_calibration
            if args.body_face_follow:
                from loopy.perception.attention import Attention
                from loopy.perception.face_movement import FaceMovement
                fixed_camera = args.live_model in PLAY_MODELS and simulator and not room_camera
                motion.attention = Attention(fixed_camera=fixed_camera, responsive=True,
                                             conversational=not fixed_camera)
                motion.face_movement = FaceMovement(mirror_distance=args.body_mirror_distance)
                from loopy.perception.face_pursuit import FacePursuit
                if not fixed_camera:
                    motion.face_pursuit = FacePursuit.from_checkpoint(body_worker.checkpoint)
            if args.body_face_follow and not simulator:
                from loopy.perception.attention import FaceYawFeedback
                face_calibration = camera_calibration(mini)
                if face_calibration is not None:
                    motion.face_yaw_feedback = FaceYawFeedback()
            if args.body_mirror_policy:
                from loopy.perception.mirror_session import MirrorSession
                motion.mirror_session = MirrorSession.load(args.body_mirror_policy.expanduser())
            if args.body_mirror_tilt:
                from loopy.perception.puppy_tilt import PuppyTilt, SDKFaceDetector
                if face_calibration is None:
                    raise ValueError("Face tilt mirroring requires calibrated camera geometry")
                if motion.mirror_session is not None:
                    from loopy.perception.mirror_session import ResponsiveTilt
                    motion.puppy_tilt = ResponsiveTilt(args.body_mirror_tilt)
                else:
                    motion.puppy_tilt = PuppyTilt(args.body_mirror_tilt)
                attention = FaceTracker(calibration=face_calibration)
                attention.detector = SDKFaceDetector()
            else:
                attention = None if args.no_face_tracking else FaceTracker(calibration=face_calibration)
            audio = AudioBridge(mini.media, motion, playback_lead_ms=args.playback_reserve_ms)
            audio.mic_decoder = mic_decoder
            audio.player_clear = (mini.media.audio.clear_player if args.sim_audio_dir else
                                  VerifiedPlayerClear(mini.media.audio, args.host, local=local))
            from loopy.sound import SoundPlayer
            audio.onset_delay = args.onset_delay_ms / 1000
            behavior_options = None
            if args.behavior != "off":
                from loopy.behavior.behavior import CelerisReadGate, ReadGate, Trace

                behavior_options = {"mode": args.behavior, "reads": decision_client(args, 'behavior', credential),
                                    "gate": (CelerisReadGate() if args.behavior_gate == "celeris"
                                             else ReadGate(addressed_probability=.85) if args.behavior_gate == "distill" else ReadGate()),
                                    "trace": Trace(args.behavior_trace), "disposition": args.behavior_disposition,
                                    "autonomy": args.behavior_autonomy}
            embodied = tracker = pointer = None
            if args.er != "off":
                calibration = room_calibration if simulator else camera_calibration(mini, args.er_calibration)
                if args.er_track == "on":
                    from loopy.perception.track import ObjectTracker, TrackPolicy

                    tracker = ObjectTracker(policy=TrackPolicy(gap_s=.4) if args.keeps_looking == "on" else None)
                if args.pointer != "off":
                    pointer = pointer_client(args, credential)
                    LOG.info("Pointer %s, %s; providers %s; trace %s", args.pointer, args.pointer_mode,
                             " then ".join(p.name for p in pointer.client.providers),
                             pointer_trace_path(args) or "in memory only")
                if simulator and room_camera is None and (args.er_gestures or args.er_only):
                    from loopy.perception.fusion import Calibration
                    calibration = Calibration.pinhole()
                embodied = embodied_factory(args, er_key, calibration, tracker=tracker, pointer=pointer,
                                            gesture_worker=gesture_worker,
                                            read_state=lambda: health.get("/api/state/full"))
                LOG.info("Robotics ER %s, %s arm; calibration %s; thinking %s, heartbeat %gs, look hold %gs, "
                         "speech pause %gs; object tracking %s", args.er, args.er_arm,
                         f"{calibration.width}x{calibration.height} {calibration.source}"
                         if calibration is not None else "missing",
                         args.er_thinking, args.er_heartbeat, args.er_look_hold, args.er_speech_pause, args.er_track)
            build_provider = provider_factory(args, voice_key, memstore_token=memstore_token,
                                              workspace_token=workspace_token, text_reader=text_reader)
            host = LoopyHost(audio, motion, provider_factory=build_provider, detector=detector,
                             attention=attention, behavior_options=behavior_options,
                             live_history_mode=args.live_history_mode,
                             history_selector=None if args.er_only or args.live_model in PLAY_MODELS else history_selector(args, credential),
                             supervisor_options={"open_timeout": 32} if args.live_model in PLAY_MODELS else None,
                             sound_player=SoundPlayer() if args.sounds else None, behavior_vision=args.behavior_vision,
                             embodied=embodied,
                             coordination_options=None if args.coordination == 'off' else {
                                 'mode': args.coordination, 'promoted': args.coordination_promote,
                                 'path': args.coordination_socket, 'database': args.coordination_database,
                                 'model': args.worker_model, 'pricing': args.coordination_research_pricing,
                                 'effort': args.worker_effort, 'speed': args.worker_speed,
                                 'credentials': {key: value for key in ('OPENAI_API_KEY', 'GOOGLE_API_KEY', 'GEMINI_API_KEY')
                                                 if (value := credential(key))}})
            host.configuration = json.loads(args.operator_config.read_text()) if args.operator_config else None
            host.body_stub = args.body_stub
            host.head_tracking_watchdog = args.head_tracking_watchdog
            host.motion_configured = not args.no_motion
            from loopy.runtime.hardware import HardwareController
            body_policy = None
            if body_worker is not None:
                from loopy.motion.body_policy import BodyPolicy
                from loopy.motion.motion import pose_from_measurement
                def read_pose():
                    matrix = mini.get_current_head_pose()
                    joints, antennas = mini.get_current_joint_positions()
                    return pose_from_measurement(matrix, {"body_yaw":joints[0], "antennas_position":list(antennas)})
                motion.movements.read_pose = read_pose
                fixes = args.body_fixes or args.body_motion == "stream"
                body_policy = host.body_policy = motion.body_policy = BodyPolicy(
                    host, body_worker, read_pose, hud=args.body_hud,
                    speech_gestures=args.speech_gestures,
                    # Two pictures are compared after undoing the head's turn. The SDK's focal
                    # lengths undo 25-35% too little, and a still room then looks alive.
                    camera_geometry=(room_calibration if simulator else camera_calibration(mini, "measured") if fixes
                                     else camera_calibration(mini)),
                    camera_fps=args.body_camera_fps,
                    camera_lag=args.body_camera_lag if fixes and not simulator else 0., fixes=fixes,
                )
                if args.body_motion == "stream":
                    from loopy.contracts.playback_words import MarkedPlayback
                    from loopy.motion.bank import Bank
                    from loopy.motion.stream_body import StreamBody
                    from loopy.runtime.senses import open_senses
                    bank = args.motion_bank or ROOT / "research/body-gym/body_gym/v70/starter_bank.npz"
                    body_policy.marked_playback = body_policy.marked_playback or MarkedPlayback()
                    wireless = args.mode == "network"
                    if wireless and args.quick_ears == "auto":
                        from loopy.devices.quick_media import BodySound
                        audio.body_sound = BodySound(lambda: getattr(mini.media.audio, "_pipeline_record", None))
                    if wireless and args.quick_pictures:
                        from loopy.devices.quick_media import quicken
                        await quicken(mini.media)
                    senses = await owned.enter_async_context(open_senses(
                        simulated=simulator, calibration=room_calibration, camera=not args.no_camera,
                        lines=args.line_reader and (args.line_reader.expanduser(), args.line_reader_python.expanduser()),
                        words=args.quick_words and args.quick_words.expanduser(),
                        looks=args.look_reader and (args.look_reader.expanduser(), args.look_reader_python.expanduser()),
                        sound=audio.body_sound, decide=None if args.decide == "off" else (args.decide, er_key if args.decider == "gemini" else (
                            args.decider_model.expanduser(), args.line_reader_python.expanduser())),
                        feel=args.feel, inner=(args.inner, key) if args.inner != "off" else None))
                    body_policy.stream = StreamBody(body_policy, motion, await asyncio.to_thread(Bank, bank.expanduser()), **senses,
                                                      wants_a_please=args.character == "new", glide=args.glide, body_sounds=args.voice if args.body_sounds == "on" else "",
                                                      keeps_looking=args.keeps_looking == "on")
                    if args.patience != "off" and not args.quick_words:
                        LOG.warning("Her patience does nothing: it goes by the quick words, and --quick-words names none. Their model is not supplied")
                    elif args.patience == "on":
                        from loopy.sound.turns import Turns, fetched
                        host.tune = Turns(place) if (place := await asyncio.to_thread(fetched)) else None
                        LOG.info("Her patience has %s", "an ear for the tune of a sentence" if host.tune else "the words alone: run python -m loopy.sound.turns fetch")
                    if not args.no_camera:
                        from loopy.runtime.lookout import Lookout
                        body_policy.lookout = Lookout(host, body_policy)
                        if args.held != "off":
                            from loopy.perception.held import Held
                            body_policy.stream.hands = Held(args.held)
                        if host.embodied is not None:
                            host.embodied.lookout = body_policy.lookout
                    if (quick := getattr(senses.get("mind"), "quick", None)) is not None:
                        quick.private = lambda: known_by_name(host)
                    # The ears take what is played out of the room, so they must also know what was cut.
                    audio.room_listener, audio.interrupt_listener = body_policy.offer_room, body_policy.interrupt_playback
                    LOG.info("Body motion: stream, with clips from %s, eyes %s, line reader %s, quick words %s, look reader %s, quick ears %s", bank,
                             *("on" if x else "off" for x in (senses["eyes"], args.line_reader, args.quick_words, args.look_reader, audio.body_sound)))
                    gc.collect()  # what is here stays, and to look through it again would hold the body up for 40 ms or more
                    gc.freeze()
                if body_policy.conversation:
                    audio.speech_listener = body_policy.offer_playback
                    audio.interrupt_listener = body_policy.interrupt_playback
                    if body_policy.marked_playback is not None:
                        audio.marked_chunk_listener = body_policy.marked_playback.schedule
            host.connection_mode, host.owner_lock = args.mode, str(locks[0])
            host.live_settings = live_settings(args)
            if args.live_model in PLAY_MODELS:
                host.live_settings.update(memstore_configured=bool(memstore_token),
                                          workspace_briefing_configured=bool(workspace_token), text_reader=bool(text_reader),
                                          media_resolution=args.media_resolution)
            host.hardware = None if simulator else HardwareController(host, mini, args.host, args.hardware_id)
            if host.hardware is not None:
                host.hardware.on_wake = args.motors_on_wake and not args.no_motion
            sidechannel = Sidechannel(args.socket or default_socket(), host.handle)
            recovery = outage = None
            if not args.no_motion and not args.no_motion_recovery:
                from loopy.runtime.link import MotionRecovery, SdkLink
                recovery = MotionRecovery(host, SdkLink(mini, host=args.host, expected_id=args.hardware_id, simulator=simulator),
                                          lambda: health_snapshot(health, args.hardware_id, simulator=simulator))
                host.motion_recovery = recovery
            if args.robot_outage == "wait":
                from loopy.runtime.link import OutagePolicy
                outage = OutagePolicy()
                audio.stall_policy = host.microphone_stall
                audio.flush_policy = host.speaker_clear_deferrable
            LOG.info("Link loss: motion %s; robot outage %s", "recovers after verification" if recovery
                     else "stays latched until restart", "waits for the robot" if outage else "stops the app")
            services = {"microphone": audio.capture, "speaker": audio.playback,
                        "motor-writer": lambda: motor_writer(host, mini, recovery=recovery),
                        "output-watch": host.outputs.watch,
                        "robot-health": lambda: health_watch(host, health, args.hardware_id, simulator=simulator, outage=outage)}
            if body_policy is not None:
                services["body-policy"] = body_policy.run
            if args.hats != "off":
                from loopy.runtime import hats
                services["hats"] = hats.wear(host, motion, body_policy.stream, script=args.hats_file if args.hats == "replay" else None)
            if args.chest != "off":
                from loopy.runtime import chest
                services["chest"] = chest.wear(host, body_policy, args.chest_folder, simulated=simulator, draws=(credential("OPENAI_API_KEY"), lambda: known_by_name(host)) if args.draws == "on" else None)
            if args.body_stub_voice:
                from loopy.perception.stub_voice import StubVoice
                host.stub_voice = StubVoice(host)
                services["stub-voice"] = host.stub_voice.run
            if host.hardware is not None:
                services["hardware-control"] = host.hardware.run
            if recovery is not None:
                services["motion-recovery"] = recovery.run
            perception, faces = None, None if simulator else own_faces(args, host, body_policy)
            if faces is not None:
                host.faces, services["faces"] = faces, faces.run
            voice = None
            if args.diarization != 'off':
                from loopy.perception.diarization import Diarization
                if (gallery := own_voices(args)) is not None:
                    from loopy.perception.voice import VoiceRecognition, VoiceWorker
                    voice = VoiceRecognition(gallery,
                        active=lambda: host.runtime.snapshot.state == 'engaged', clock=host.clock,
                        hides=lambda name: name.casefold() in getattr(getattr(host, 'keepsake', None), 'unsaid', ()),
                        worker_factory=lambda: VoiceWorker(args.voice_python, args.voice_model))
                    services['voice-recognition'] = voice.run
                host.diarization = Diarization.for_host(host, mode=args.diarization,
                    python=args.diarization_python, model=args.diarization_model, voice=voice)
                services['diarization'] = host.diarization.run
            if args.live_model in PLAY_MODELS and args.talk_notes == "on":
                from loopy.providers.talk_notes import SmallModel, TalkNotes, write_down
                host.talk = TalkNotes()
                services["talk-notes"] = lambda: write_down(host.talk, SmallModel(key))
            if args.will == "on":
                from loopy.providers.errands import Errands
                from loopy.providers.errands import private_place as errands_place
                host.errands = Errands(None if args.mode == "simulator" or args.live_model == LIVE1_MODEL and args.her_memory == "read" else errands_place())
                from loopy.runtime.own_body import OwnBody
                host.own_body = OwnBody(host.status, None if simulator else health.get, lambda: host.runtime.woke_at)
            if args.her_memory != "off" and (memory := her_memory(args, credential, voice, lambda: getattr(body_policy, "judging", None))) is not None:
                host.memory, services["memory"] = memory, memory.attend
                if args.history == "on":
                    from loopy.history import lacks, place
                    from loopy.history.talks import Talks
                    if why := lacks(folder := args.history_folder or place()):
                        LOG.warning("She can't find the words of other days: %s", why)
                    else:
                        memory.talks = Talks(folder, memory)
                        services["history"] = memory.talks.attend
                owned.enter_context(memory.shelf.awake())
                if args.feel != "off" and memory.keeps:
                    keep_moments(memory, getattr(getattr(body_policy, "stream", None), "mind", None))
            from loopy.providers.outside import Saved, household, private_place
            if args.web in ("on", "search"):
                host.outside = world_outside(args, host, key)
                owned.push_async_callback(host.outside.close)
            if args.deep_thought != "off":
                from loopy.providers.talk_notes import SmallModel
                from loopy.providers.thoughts import Thinker
                from loopy.runtime.deep_thought import DeepThought
                host.deep = DeepThought(Thinker(key), SmallModel(key, timeout=5.), memory=getattr(host, "memory", None), names=lambda: household(getattr(host, "keepsake", None), host.talk, known_by_name(host), places=True)[0])
                owned.push_async_callback(host.deep.close)
            streaming_voice = args.body_motion == "stream" and args.live_model in PLAY_MODELS and not args.no_camera
            if args.hud != 'off':
                from loopy.perception.hud import HudCalibration
                from loopy.perception.perception import Perception, optional_service
                reader = None
                if args.identity_gallery and faces is None:
                    from loopy.perception.identity import Gallery, IdentityReader
                    reader = IdentityReader(decision_client(args, 'identity', credential),
                                            Gallery.load(args.identity_gallery, repo=ROOT))
                    host.identity_reader = reader
                perception = Perception.for_host(host, mode=args.hud,
                    er_dashboard=host.embodied is not None and host.embodied.config.dashboard,
                    sound_direction=args.hud_sound_direction,
                    camera_geometry=room_calibration if simulator else camera_calibration(mini),
                    calibration=HudCalibration.load(args.hud_calibration, args.hardware_id),
                    attention=attention, identity_reader=reader,
                    fibo_url=args.hud_fibo_url, fibo_harness=args.hud_fibo_harness)
                if streaming_voice and not perception.er_dashboard and args.hud != "preview":
                    perception.render_live = False
                    host.hub.hud_mode = "off"
                host.perception = perception
                host.hub.live_video_mime = 'image/jpeg' if args.er_only else 'image/' + args.video_format
                services['perception'] = lambda: optional_service(perception, 'worker', perception.run)
                services['hud-telemetry'] = lambda: optional_service(perception, 'telemetry', lambda: perception.telemetry(args.host))
                services['hud-fibo'] = lambda: optional_service(perception, 'fibo', perception.fibo)
                if reader is not None:
                    services['hud-identity'] = lambda: optional_service(perception, 'identity', perception.identities)
            if args.identity_gallery and perception is None and faces is None:
                from loopy.perception.identity import (
                    Gallery,
                    IdentityReader,
                    IdentityTrial,
                )
                host.identity_reader = IdentityReader(decision_client(args, 'identity', credential), Gallery.load(args.identity_gallery, repo=ROOT))
                identity = IdentityTrial(attention, motion, host.runtime, host.identity_reader,
                    trace=Trace(args.identity_trace))
                services["identity-trial"] = identity.run
            if attention is not None:
                services["attention"] = lambda: attention.run_offered(mini, motion)
                if args.live_model in PLAY_MODELS and args.keepsake != "off" and not args.no_camera:
                    from loopy.perception.faces import face_finder
                    from loopy.perception.keepsake import (
                        Keepsake,
                        attend,
                        gallery_names,
                        gaze_through,
                    )

                    def forgotten():
                        """What others keep for a search are whole pictures of the room, with whoever is in it. The body keeps the names."""
                        if host.embodied is not None:
                            host.embodied._object = None
                        if (lookout := getattr(body_policy, "lookout", None)) is not None:
                            lookout.forget()
                        if (stream := getattr(body_policy, "stream", None)) is not None:
                            stream.forget_names()
                    lookout = getattr(body_policy, "lookout", None)
                    host.keepsake = Keepsake(gaze_through(lookout.calibration if lookout else attention.calibration, host.hub), forgotten)
                    host.keepsake.outside = getattr(host, "outside", None) or Saved(None if simulator or args.live_model == LIVE1_MODEL and args.her_memory == "read" else private_place())
                    host.keepsake.shows_a_face = face_finder()
                    if args.places == "off" and (args.places_folder or not simulator):  # what there is from before can be forgotten all the same
                        from loopy.perception import home
                        if (folder := args.places_folder or home.private_place()).is_dir():
                            host.keepsake.shut = home.Shut(folder)
                    host.keepsake.voices = tuple(voice.gallery.profiles) if voice is not None else ()
                    if faces is not None:
                        host.keepsake.certain = faces.certain
                    if getattr(body_policy, "stream", None) is not None:
                        host.keepsake.nameless = body_policy.stream.forget_names
                    if lookout is not None:
                        lookout.keepsake = host.keepsake  # one list of things and places
                        from loopy.perception.room import Room, private_place
                        host.keepsake.room = Room(args.room_file or (None if simulator else private_place()), keeps=args.keepsake == "on")
                        if args.places != "off":
                            her_home(args, host, body_policy, key, owned)
                        if args.keepsake == "on":
                            lookout.remember()
                            owned.callback(lookout.keep, now=True, wait=True)
                    if (stream := getattr(body_policy, "stream", None)) is not None and (mind := stream.senses[3]) is not None:
                        host.keepsake.mind, mind.thing_at = mind, host.keepsake.called
                    services["keepsake"] = lambda: attend(
                        host.keepsake, attention, motion, lambda: host.runtime.snapshot.state in ("opening", "engaged"),
                        names=lambda seen: seen_by_memory(host, faces.of(seen) if faces is not None else gallery_names(perception, seen.candidates)),
                        found=lambda: None if lookout else getattr(host.embodied, "_object", None))  # a search with a lookout tells the keepsake itself
            if args.curious != "off":
                from loopy.curious import curious
                if (wonders := curious.wear(host, body_policy, key, args.curious, known=lambda: known_by_name(host), decide_key=er_key if args.decide != "off" and args.decider == "gemini" else None)) is not None:
                    services["curious"] = wonders
            album = None
            if args.album == "on" and (album := her_album(host, body_policy, args.own_pictures == "on")) is not None:
                host.album, services["album"] = album, album.attend
            if (embodied is not None or perception is not None or (body_worker and body_worker.uses_direction)) and not args.no_er_direction:
                sim_read = None
                if args.sim_audio_dir:
                    placement = room_camera.world_from_head_base if room_camera else None
                    def sim_read():
                        return mini.media.audio.get_doa(mini.get_current_head_pose, placement)
                services["er-direction"] = lambda: direction_watch(host, args.host, sim_read=sim_read)
            if tracker is not None:
                services["er-tracker"] = lambda: tracker_service(tracker)
            lookout = getattr(body_policy, "lookout", None)
            if lookout is not None and not simulator:
                services["balance"] = lambda: feel_moved(lookout, mini)
            if streaming_voice and args.voice_view != "off":
                from loopy.perception.voice_view import VoiceView
                camera = room_calibration if simulator else camera_calibration(mini, "measured")
                host.hub.voice_view = VoiceView(host, camera, args.voice_view).start()
                owned.push_async_callback(asyncio.to_thread, host.hub.voice_view.close)
            if not args.no_camera or attention is not None or args.behavior_vision or perception is not None:
                services["camera"] = lambda: camera_capture(
                    mini.media, host.hub, motion, attention=attention, room_camera=room_camera,
                    fps=FaceTracker.FPS if attention is not None or perception is not None else 8 if body_worker else 2 if high_detail else 1,
                    high_detail=lambda: high_detail and host.runtime.snapshot.state == "engaged",
                    **({"body_policy": body_policy} if body_policy is not None else {}),
                    video_enabled=not args.no_camera or args.behavior_vision or perception is not None,
                    consumers=tuple(c for c in (tracker, perception, lookout, faces, album) if c is not None),
                    video_format=None if args.er_only else args.video_format,
                )
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            installed = []
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, stop.set)
                    installed.append(sig)
                except NotImplementedError:
                    pass
            try:
                if args.er_only:
                    inputs = "microphone audio and typed prompts" if args.er_arm == "audio" else "typed prompts"
                    LOG.info("Gemini Live disabled. Robotics ER accepts %s while awake.", inputs)
                elif args.live_model == LIVE1_MODEL:
                    LOG.info("Gemini Live 1, Kore, thinking %s, proactive video %s", args.thinking_level, args.proactive_video)
                    if not args.er_paid_tier:
                        LOG.warning("Nobody has said that your Google project has paid billing (LOOPY_ER_PAID_TIER=1). On a free tier Google may use what is said and shown here")
                elif args.live_model == GPT_LIVE_MODEL:
                    LOG.info("GPT-Live %s, %s, the %s character, %s mouth, eagerness %s, Responses delegation", args.mode, args.voice.capitalize(), args.character, args.mouth, args.speech_eagerness)
                elif args.video_format == "png":
                    from loopy.perception.video import (
                        LIVE_HEIGHT,
                        LIVE_WIDTH,
                        PNG_COMPRESSION,
                    )
                    LOG.info("Live PNG: max %dx%d, compression %d; 1 FPS, 0.5 FPS while speaking",
                             LIVE_WIDTH, LIVE_HEIGHT, PNG_COMPRESSION)
                else:
                    from loopy.perception.video import (
                        JPEG_QUALITY,
                        LIVE_HEIGHT,
                        LIVE_WIDTH,
                    )
                    LOG.info("Live JPEG: max %dx%d, quality %d; %s",
                             LIVE_WIDTH, LIVE_HEIGHT, JPEG_QUALITY,
                             "1 FPS throughout" if args.live_model == DUPLEX_MODEL else "1 FPS, 0.5 FPS while speaking")
                if args.live_model == DUPLEX_MODEL:
                    LOG.info("Duplex simulator, continuous audio, playback reserve %d ms", args.playback_reserve_ms)
                elif not args.er_only and args.live_model != GPT_LIVE_MODEL:
                    LOG.info("Playback reserve %d ms; Live end-of-speech silence %s",
                             args.playback_reserve_ms, f"{args.vad_silence_ms} ms" if args.vad_silence_ms else "server default")
                LOG.info("Starting asleep; %s; manual wake available through the private control socket",
                         "Hey Loopy candidate trial enabled" if args.wake_trial else
                         "Hey Loopy enabled" if detector is not None else "wake weights not configured")
                if room_camera and "camera" in services:
                    await room_camera.start()
                    LOG.info("Simulator camera rendering local room %s", room_camera.splat.name)
                await serve(host, sidechannel, services, stop=stop, seconds=args.seconds)
            finally:
                for sig in installed:
                    loop.remove_signal_handler(sig)
                audio.close()
                if room_camera:
                    await room_camera.close()


def provider_credentials(args, credential):
    """Separate the two service endpoints even when running them in one host."""
    google = credential("GEMINI_API_KEY") or credential("GOOGLE_API_KEY")
    if args.live_model == GPT_LIVE_MODEL:
        voice = credential("OPENAI_API_KEY")
        if not voice:
            raise RuntimeError("OPENAI_API_KEY is required for GPT-Live")
    else:
        voice = google
    if args.live_model == LIVE1_MODEL and (asks := asks_openai(args)) and not credential("OPENAI_API_KEY"):
        LOG.error("With Gemini Live 1 these still ask OpenAI: %s. Set OPENAI_API_KEY as well, or switch them off", ", ".join(asks))
        raise RuntimeError("OPENAI_API_KEY is required for what Gemini Live 1 does not do")
    if args.decide != "off" and args.decider == "gemini" and not google:
        # main prints only the type and the place of an error, so the sentence is said here
        LOG.error("--decide needs GEMINI_API_KEY or GOOGLE_API_KEY. Set it in .env, or leave --decide off")
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required for --decide")
    if args.er != "off" and not google:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required for Robotics ER")
    if not voice and not args.body_stub:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required for --run")
    return voice, google


def live_settings(args):
    if args.live_model == LIVE1_MODEL:
        return dict(live_provider="gemini", live_model=args.live_model, voice="Kore", character=args.character,
                    mouth=args.mouth, thinking_level=args.thinking_level, proactive_video=args.proactive_video,
                    camera=not args.no_camera, delegation="native")
    if args.live_model == GPT_LIVE_MODEL:
        return dict(live_provider="openai", live_model=args.live_model, voice=args.voice, character=args.character, mouth=args.mouth,
                    speech_eagerness=args.speech_eagerness, camera=not args.no_camera, delegation="responses")
    return dict(live_provider=None if args.er_only or args.body_stub else "gemini",
                vad_silence_ms=None if args.live_model == DUPLEX_MODEL else args.vad_silence_ms or "server_default")


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        p.error(str(exc))
    if not args.run:
        print(json.dumps({"mode": "preview", "connection_mode": args.mode, "robot_connected": False, "cloud_open": False,
                          "gemini_live_enabled": not (args.er_only or args.body_stub or args.live_model == GPT_LIVE_MODEL), "body_controller": args.body_controller, "er_mode": args.er, "er_arm": args.er_arm,
                          "wake_phrase": "Hey Loopy", "sleep_policy": "explicit_only",
                          "wake_mode": "candidate_trial" if args.wake_trial else "configured" if args.wake_model else "manual",
                          "playback_reserve_ms": args.playback_reserve_ms,
                          "live_model": args.live_model if not args.er_only else None,
                          **live_settings(args),
                          "motion_recovery": not (args.no_motion or args.no_motion_recovery),
                          "robot_outage": args.robot_outage,
                          "reach_model": args.reach_model,
                          "coordination": args.coordination,
                          "coordination_promoted": args.coordination_promote,
                          "live_history_mode": "off" if args.er_only else args.live_history_mode,
                          "next": "Use --run to start asleep; then loopy-ctl wake."}, indent=2))
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("websockets").setLevel(logging.CRITICAL)
    if args.live_model == GPT_LIVE_MODEL:
        # ICE candidate-pair logs include private addresses and ports.
        logging.getLogger("aioice.ice").setLevel(logging.WARNING)
    import loopy.motion.reach as reachy_reach

    reachy_reach.use_model(args.reach_model)  # a refined table that fails its checksum stops here, before motion
    if args.reach_model != "worst":
        LOG.info("Reach model %s: the writer's servo model sets the head-shell envelope", args.reach_model)
    try:
        asyncio.run(run_connected(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        # Never serialize provider exceptions, raw payloads or secret-bearing URLs.
        # Traceback metadata identifies the failing code without formatting the
        # exception, source line, frame locals, or any chained exception payload.
        frame = exc.__traceback__
        while frame is not None and frame.tb_next is not None:
            frame = frame.tb_next
        location = "unknown"
        if frame is not None:
            code = frame.tb_frame.f_code
            location = f"{Path(code.co_filename).name}:{frame.tb_lineno} in {code.co_name}"
        LOG.error("Application stopped (%s at %s); inspect local status before restarting",
                  type(exc).__name__, location)
        return 1
    LOG.info("Application stopped; motor torque and power state unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

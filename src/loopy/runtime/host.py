"""One local lifetime owner for sessions, observations and operator commands.

No network/device I/O at construction. The application owns capture/playback and
the single Motion.run task; this host owns only wake inference and maintenance.
"""
from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import logging
import math
import secrets
import time
from collections import deque
from dataclasses import asdict

import numpy as np

from loopy.behavior.wake import WakeService
from loopy.contracts.observations import AudioObservation, ObservationHub
from loopy.motion.body import wrong_wake_fold
from loopy.motion.outputs import RuntimeOutputs
from loopy.prompts import SessionCaps
from loopy.prompts.body import gemini_tools
from loopy.providers.history import BUDGET_TOKENS
from loopy.runtime.one_thing import OneThing
from loopy.runtime.runtime import Channel, Effect, Source, State, Supervisor
from loopy.runtime.tools import runtime_tools as runtime_tools

LOG = logging.getLogger("loopy.host")
GOOD_NIGHT_S, WHOLE_S = 2., 6.  # so long she may go on being heard once somebody has sent her to bed, and so long at the most if that is her own good night. A quick helper would cut her off in the middle of it


def _text(value, limit=128):
    return isinstance(value, str) and 0 < len(value) <= limit


def _number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high




class _LocalSession:
    """Keep the supervisor's wake, revocation and close barriers without network I/O."""

    async def open(self):
        pass

    async def run(self):
        await asyncio.Future()

    async def close(self):
        pass


class LoopyHost:
    def __init__(self, audio, motion, provider_factory, *, hub=None,
                 detector=None, attention=None, clock=time.monotonic, max_commands=4096,
                 opening_seconds=8.0, supervisor_options=None, behavior_options=None, sound_player=None, behavior_vision=False,
                 embodied=None, coordination_options=None, live_history_mode=None, history_selector=None,
                 history_media_root=None):
        if type(max_commands) is not int or max_commands < 1:
            raise ValueError("Positive command history bound required")
        if not _number(opening_seconds, 1, 15):
            raise ValueError("Opening retention must be 1 to 15 seconds")
        if live_history_mode is None:
            live_history_mode = 'reconstruct' if coordination_options else 'native'
        if live_history_mode not in ('native', 'shadow', 'reconstruct'):
            raise ValueError('Invalid Live history mode')
        self.live_history_mode = live_history_mode if provider_factory is not None else "off"
        self.body_policy = None
        self.stub_voice = None
        self.history_selector = history_selector
        self.history_media_root = history_media_root
        self.continuity = self.history_manifest = None
        self.talk = None  # the notes of the talk, for a voice model that forgets
        self.errands = None  # what she has set out to find or see and hasn't yet, see providers/errands.py
        self.memory = None  # a ``book.memory.Memory``, what she knows from before today
        self.wakes = 0  # a connection that is lost and made again belongs to the same one
        self._history_task = None
        self._history_hold = False
        self._history_pending = None
        self._history_prepared_revision = None
        self._history_selections = {}
        self._handoff_audio = deque()
        self._handoff_bytes = 0
        self._handoff_contexts = deque()
        self._handoff_context_bytes = 0
        self._last_capture_sequence = 0
        self._last_voice_capture = -math.inf
        self._history_last_handoff = None
        self._seed_updates = ()
        self._history_error = None
        self._history_delivery = {}
        self._history_end_tasks = set()
        self.audio, self.motion = audio, motion
        self.attention = attention
        self.hub = hub or ObservationHub(clock=clock)
        self.clock = clock
        self.provider = None
        self.provider_continuation = None
        self._factory = provider_factory
        options = {"initial_epoch": secrets.randbits(52), **(supervisor_options or {})}
        self.runtime = Supervisor(self._new_provider if provider_factory is not None else _LocalSession, clock=clock, **options)
        self.outputs = RuntimeOutputs(self.runtime, audio, motion)
        self.wake = WakeService(detector, self._wake_hit, clock=clock, retention_s=opening_seconds)
        self._maintenance = None
        self._started = self._closed = False
        self._state_epoch = secrets.token_hex(12)
        self._commands = {}
        self._max_commands = max_commands
        self._pending_audio = deque()
        self._pending_bytes = 0
        self._max_input_bytes = int((opening_seconds + 2) * 32000)
        self._opening_epoch = None
        self._greeting_epoch = None
        self._last_state = None
        self._allow_rollover = False
        self._rollovers = deque()
        self._rollover_notice = False
        self._deferred_sleep, self._sent_to_bed = False, -math.inf  # and when somebody last sent her to bed
        self.hats = None  # a ``runtime.hats.Hats``, with --hats
        self.chest = None  # a ``runtime.chest.Chest``, with --chest
        self.curious = None  # a ``curious.curious.Curious``, with --curious
        self.hers = OneThing()  # what she does unasked comes one after the other
        self.deep = None  # a ``runtime.deep_thought.DeepThought``, with --deep-thought
        self.last_notice = None
        self.local_fault = None
        self.last_cloud_fault = None
        self.health_fault = None
        self.motion_fault = None
        self.motion_diagnostics = None
        # Robot link (research/measurements/network-blip-recovery-2026-09-27.md).
        # motion_recovery is the app's verifier; robot_unavailable names why the
        # robot is out of reach during a long outage (--robot-outage wait).
        self.motion_recovery = None
        self.robot_unavailable = None
        self.robot_unavailable_since = None
        self.robot_wait_reason = None
        self.health_verified_at = None
        self.behavior_vision = behavior_vision
        self.sound_player = sound_player
        self._sound_requests = deque(maxlen=8)
        if sound_player is not None:
            output_idle = audio.sound_idle
            audio.sound_idle = lambda: (output_idle() and self.provider is not None
                                       and getattr(self.provider, "queued_audio_seconds", 0) == 0)
            sound_player.attach(audio)
        self.behavior = None
        self._behavior_context = None
        self._behavior_ends = {}
        self._behavior_pcm = {}
        self._distress_seen = None
        audio.playback_listener = self._playback_event
        if behavior_options is not None:
            from loopy.behavior.behavior import BehaviorController
            self.behavior = BehaviorController(self.runtime, self.outputs, motion.expression,
                                               clock=clock, **behavior_options)
            if sound_player is not None:
                self.behavior.sound_callback = lambda effect: self.outputs.sound(
                    effect, sound_player, {"sound": effect.value, "about": "self"})
            audio.playback_listener = self._playback_event
            motion.performance_listener = self.behavior.started
            motion.target_listener = lambda effect, at: self.behavior.trace.emit(
                "performance", id=effect.id, at=at, state="emitted", evidence_level="sdk_call_returned_not_measured")
        # Robotics ER: a child of this host, opened only while the supervisor is ENGAGED.
        from loopy.contracts.activities import Activities
        self.activities = Activities(changed=self._activity_changed, revoke=self.runtime.revoke_effect)
        self.coordination = None
        if coordination_options is not None:
            from loopy.coordination.coordination import Coordination
            self.activities.ready = False
            self.coordination = Coordination(self, **coordination_options)
            self.outputs.policy_admission = self.coordination.admit
            self.outputs.policy_receipt = self.coordination.receipt
        motion.view_listener = self._view_correction
        self.er_owns_gestures = False
        self.embodied = embodied(self) if embodied is not None else None
        if self.embodied is not None and self.behavior is not None and self.behavior.mode != "off":
            raise ValueError("Robotics ER runs with the behavior controller off")


    def _activity_sources(self):
        if self.coordination is None:
            return ()
        sources = [m['id'] for m in self.coordination._cognition.get('memories', [])]
        if self.coordination._last_user_evidence:
            sources.append(self.coordination._last_user_evidence)
        return tuple(sources)

    def _activity_changed(self, value):
        if self.continuity is not None:
            self.continuity.record('activity', payload={'activity': value},
                                   lineage=tuple(value.get('evidence_ids', ())) + (value['id'],)
                                   + tuple(value.get('task_ids', ())))
        if self.coordination is not None:
            self.coordination.event('activity', activity=value)
        if value['status'] in ('cancelled', 'superseded'):
            if value.get('outcome'):
                self.withdraw_activity_history(value['id'])
            if self.provider is not None:
                self.provider.invalidate_context_prefix('activity:' + value['id'] + ':')

    def withdraw_activity_history(self, ident):
        if self.continuity is None:
            return
        # Exclude the old exchange by event ID. A revised answer may reuse
        # both the activity ID and the task ID in a later interaction.
        events = [e['event_id'] for e in self.continuity.events
                  if e['kind'] == 'activity' and e['payload']['activity']['id'] == ident
                  and e['payload']['activity'].get('outcome')]
        if events:
            self.continuity_invalidated(events)

    def activity_effect(self, activity_id, effect):
        if activity_id is None:
            return True
        try:
            self.activities.attach(activity_id, effect=effect.id)
            return True
        except (KeyError, ValueError, TypeError):
            return False

    def live_body_context(self, now):
        """Read local owners without polling any device or serializing the full notebook."""
        policy = self.body_policy
        data = policy.shared_context(now) if policy else {"body": "unavailable"}
        if getattr(self.motion, "take", None) is not None:
            data["body"] = "recorded performance"
        if self.capabilities.camera:
            evidence = getattr(self.embodied, 'object_evidence', None)
            target = evidence() if evidence else None
            if target:
                data["target"] = dict(label=target["label"][:48], state=target["state"])
            else:
                data["target"] = None
            attention = getattr(self.motion, 'attention', None)
            if attention is not None:
                data["face"] = str(attention.visibility)
        return data

    def situation(self):
        from loopy.contracts.situation import freeze
        from loopy.prompts.capabilities import CONTRACT_VERSION, registry
        coord = self.coordination
        cognition = coord._cognition if coord else {}
        if coord:
            coord.note_context_sources(
                [m['id'] for m in cognition.get('memories', [])]
                + [t['id'] for t in cognition.get('threads', [])]
                + [e['evidence_id'] for e in coord._conversation if e.get('evidence_id')])
        caps = self.capabilities
        live = self._factory is not None
        declared = []
        gpt = getattr(self, "live_settings", {}).get("live_provider") == "openai"
        if live and gpt:
            declared.append("runtime_sleep")
            if caps.gemma_body and caps.motion:
                declared.extend(("direct_body", "set_body_state"))
            if coord and "memory" in coord.policy.promoted:
                declared.extend(("remember", "recall_memory", "correct_memory"))
            if coord and "cognition" in coord.policy.promoted:
                declared.extend(("background_task", "revise_task", "cancel_task"))
        elif live:
            groups = gemini_tools(motion=caps.motion and not caps.er_gestures, gemma_body=caps.gemma_body, conversational_body=caps.conversational_body, speech_accents="word-timed speech gestures" in caps.body_reactions, tracking=caps.tracking,
                                  search=caps.search, recorded_moves=caps.recorded_moves,
                                  sounds=caps.sounds, object_looks=caps.object_looks)
            declared.extend(f['name'] for group in groups for f in group.get('functionDeclarations', []))
            declared.extend(f['name'] for f in runtime_tools(bool(coord and 'cognition' in coord.policy.promoted),
                                                            bool(coord and 'memory' in coord.policy.promoted)))
        frame = self.hub.model_video_snapshot(max_age=.45) if caps.camera else None
        features = registry(caps, live=live, coordinated=bool(coord and 'cognition' in coord.policy.promoted),
                            memory=bool(coord and 'memory' in coord.policy.promoted),
                            healthy=bool(coord and coord.policy.healthy), stale=bool(coord and coord._memory_stale),
                            autonomy=bool(cognition.get('autonomy_enabled')), declared=declared,
                            retrieval=cognition.get('retrieval'))
        worker = cognition.get('worker_availability')
        if worker and not worker.get('available'):
            for key in ('notebook_interests', 'research_external_tools'):
                if features[key]['configured']:
                    features[key]['availability'] = 'blocked'
                    features[key]['reason'] = worker.get('reason', 'worker_unavailable')
        # Live and local capabilities do not depend on the coordinator connection.
        for key, ready in (('live_camera_audio', live and self.runtime.snapshot.state == State.ENGAGED),
                           ('perception_identity', caps.camera), ('body_expression', caps.motion),
                           ('conversation_continuity', live)):
            features[key]['availability'] = 'ready' if ready else 'unavailable'
        target = getattr(self.embodied, 'object_evidence', None)
        return freeze(coord.boot if coord else self._state_epoch, {
            'capabilities': {'contract': CONTRACT_VERSION, 'features': features},
            'situation': {'state': str(self.runtime.snapshot.state),
                          'object_tracking': target() if target and caps.camera else None,
                          'frame': None if frame is None else {'sequence': frame.sequence, 'captured_at': frame.captured_at,
                                                               'context': frame.context},
                          'body': 'Existing runtime authority; restored activities never restore physical holds.'},
            'activities': [asdict(a) for a in self.activities.items.values() if a.status not in ('settled', 'cancelled', 'superseded')]
                          + [asdict(a) for a in list(self.activities.items.values())[-4:] if a.status in ('settled', 'cancelled', 'superseded')],
            'conversation': list(coord._conversation) if coord else [],
            'memory': {'records': [] if coord and coord._memory_stale else cognition.get('memories', []),
                       'coverage': 'Selected saved text/media; not a complete transcript or recording archive',
                       'retrieval': cognition.get('retrieval', {'configured': False}),
                       'history_gaps': ('Fresh-session history uses verified dialogue and selected historical images when ready.'
                                        if self.live_history_mode == 'reconstruct' else 'Only retained bounded exchanges are supplied.'),
                       'operation_outcomes': list(coord._memory_outcomes.values()) if coord else [],
                       'pending_operations': [{'id': ident, 'command': p['command']} for ident, p in coord._live_requests.items()
                                              if p['command'].startswith('memory_')] if coord else [],
                       'retained_operation_receipts': cognition.get('memory_operations', []),
                       'invalidation_pending': bool(coord and coord._memory_stale)},
            'occupation': [] if coord and coord._memory_stale else cognition.get('threads', []),
            'background': cognition.get('associative', {'state': 'unavailable'}),
            'local_behavior': self._behavior_context[1] if self._behavior_context else None,
            'source_revisions': {'activity': self.activities.revision,
                                 'memory': coord._memory_revision if coord else 0,
                                 'notebook': cognition.get('notebook', {}).get('revision', 0),
                                 'frame': frame.sequence if frame else None},
        })

    def _view_correction(self, effect, result):
        self.observe_provider('body_tool_result', utterance=effect.id, at=self.clock(),
                              event_id=f'{effect.scope.epoch}:{effect.id}:correction',
                              action=effect.value, result=result['result'], details=result)
        if self.provider is not None and effect.scope.epoch == self.runtime.snapshot.scope.epoch:
            import json
            self.provider.enqueue_context(json.dumps(result), provenance='body_result')

    @property
    def maintenance_task(self):
        return self._maintenance

    def _new_provider(self):
        self._behavior_context = None
        if self.live_history_mode != 'native' and (self.continuity is None or self.continuity.status()['ended']):
            from loopy.recording.continuity import ContinuityRecorder
            persist = self.coordination.continuity_append if self.coordination is not None else None
            artifact = self.coordination.continuity_request if self.coordination is not None else None
            self.continuity = ContinuityRecorder(media_root=self.history_media_root, persist=persist,
                                                persist_artifact=artifact, clock=self.clock)
            self.history_manifest = None
            self._history_delivery.clear()
        try:
            self.provider = self._factory(self)
            if hasattr(self.provider, "prepare_open"):
                self.provider.prepare_open(greeting=self._greeting_epoch == self.runtime.snapshot.scope.epoch,
                                           updates=self._seed_updates)
            if self.live_history_mode != 'native':
                self.provider.continuity_listener = self.record_continuity
            if self.live_history_mode == 'reconstruct':
                self.provider.history_loader = self._load_history
            if self._history_pending is not None:
                manifest, recorder, revision = self._history_pending
                self.provider.set_history(manifest, valid=lambda: (
                    self.continuity is recorder and recorder.invalidation_revision == revision
                    and not recorder.status()['ended'] and not self._closed
                    and self.runtime.snapshot.desired_awake))
        finally:
            self.provider_continuation = None
        state = self.outputs._motion.view_status()
        if (state['held'] or state['emotion']) and hasattr(self.provider, 'enqueue_context'):
            import json
            self.provider.enqueue_context('Current body state: ' + json.dumps(state), provenance='body_state', response=False)
        return self.provider

    @property
    def capabilities(self):
        return SessionCaps(camera=self.hub.video_snapshot(max_age=3) is not None,
                           motion=self.outputs.motion_ready and not (self.body_policy and self.body_policy.error),
                           er_gestures=self.er_owns_gestures, gemma_body=self.body_policy is not None,
                           conversational_body=getattr(self.body_policy, "conversation", False),
                           body_reactions=getattr(self.body_policy, "reactions", ()),
                           performance_cues=getattr(self.body_policy, "performance_cues", ()),
                           tracking=bool(self.outputs.motion_ready and self.attention is not None
                                         and self.attention.available),
                           recorded_moves=bool(getattr(self.motion, 'libraries', None)),
                           search=(self._factory is not None
                                   and getattr(self, "live_settings", {}).get("live_provider") != "openai"),
                           sounds=self.sound_player is not None)

    def lifecycle_status(self):
        """Keep End and sleep usable independently of optional telemetry."""
        snap = self.runtime.snapshot
        return {"state": snap.state, "scope": asdict(snap.scope),
                "connection_mode": getattr(self, "connection_mode", None),
                "owner_lock": getattr(self, "owner_lock", None),  # the first that it took and the last that it gives back
                "configuration": getattr(self, "configuration", None),
                "hardware": self.hardware.status() if getattr(self, 'hardware', None) is not None else None,
                "desired_awake": snap.desired_awake, "resources_closed": snap.resources_closed,
                "fault": snap.fault, "primary_fault": snap.primary_fault,
                "provider_reconnecting": bool(self._allow_rollover
                                              and getattr(self.provider, "rollover_requested", False)),
                "local_fault": self.local_fault, "health_fault": self.health_fault,
                "motion_fault": self.motion_fault,
                "movement_events": self.motion.movements.status() if hasattr(self.motion, "movements") else None,
                "body": asdict(self.outputs.body_snapshot), **({} if self.hats is None else {"hat": self.hats.status()}), **({} if self.chest is None else {"chest": self.chest.status()}), **({} if self.curious is None else {"curious": self.curious.status()}), **({} if self.deep is None else {"deep_thought": self.deep.status()})}

    def status(self):
        caps = self.provider.capabilities if self.provider is not None else self.capabilities
        return {**self.lifecycle_status(), **getattr(self, "live_settings", {}),
                "body_controller": self.body_policy.status() if self.body_policy else {"mode": "classic"},
                "puppy_tilt": (self.motion.puppy_tilt.status() if getattr(self.motion, "puppy_tilt", None) else None),
                "mirror_policy": (self.motion.mirror_session.status() if getattr(self.motion, "mirror_session", None) else None),
                "idle_motion": (self.motion.idle_motion.status() if getattr(self.motion, "idle_motion", None) else None),
                "face_follow": (dict(active=self.motion.gaze_follower.active,
                                     visibility=self.motion.attention.visibility,
                                     observed_pitch_deg=(self.motion.attention.selected.pitch
                                                         if self.motion.attention.selected is not None
                                                         and self.motion.attention.visibility == "visible" else None),
                                     reacquiring_upper_face=self.motion.attention.reacquiring_upper_face(
                                         self.motion.observation, self.clock()),
                                     image_yaw_error_deg=self.motion.face_yaw_feedback.error,
                                     yaw_trim_deg=self.motion.face_yaw_feedback.trim)
                                if getattr(self.motion, "face_yaw_feedback", None) else None),
                "body_stub": getattr(self, "body_stub", False),
                "stub_voice": self.stub_voice.status() if getattr(self, "stub_voice", None) else None,
                "face_movement": (dict(update=self.motion.face_movement.note
                                      if self.clock() - self.motion.face_movement.note_at <= 1.25 else None,
                                      lean_mm=round(self.motion.face_movement.offset * 1000, 1))
                                  if getattr(self.motion, "face_movement", None) else None),
                "head_tracking_watchdog": getattr(self, "head_tracking_watchdog", "stop"),
                "head_tracking_error": getattr(self, "head_tracking_error", None),
                "gemini_live_enabled": self._factory is not None and getattr(self, "live_settings", {}).get("live_provider") != "openai",
                "live_media": getattr(self.provider, "media_status", None),
                "live_history": self.history_status(),
                "talk_notes": self.talk.status() if self.talk else None,
                **({"memory": self.memory.status()} if self.memory else {}),
                "camera_fault": self.hub.camera_fault,
                "voice_view": self.hub.voice_view.status() if self.hub.voice_view else {"mode": "off"},
                "perception": self.perception.status() if getattr(self, 'perception', None) else None,
                "faces": self.faces.status() if getattr(self, 'faces', None) else None,
                "diarization": self.diarization.status() if getattr(self, 'diarization', None) else None,
                "cloud_close_phase": getattr(self.provider, "close_phase", None),
                "transport_diagnostics": list(getattr(self.provider, "transport_diagnostics", [])) if self.provider else [],
                "last_cloud_fault": self.last_cloud_fault,
                "motion_diagnostics": self.motion_diagnostics,
                "motion_recovery": None if self.motion_recovery is None else self.motion_recovery.status(),
                "robot_link": self.robot_link(),
                "body_evidence": "commanded lifecycle; not measured arrival or torque state",
                "commanded_pose": asdict(self.outputs._motion.pose),
                "body_orders": self.motion.stalls.status() if getattr(self.motion, "stalls", None) else None,
                "embodiment": self.outputs._motion.view_status(),
                "audio": self.audio.stats(),
                "sounds": None if self.sound_player is None else {
                    "mixer": self.sound_player.mixer.snapshot(),
                    "outcome": self.sound_player.mixer.last_outcome,
                    "eligible": bool(self.audio.sound_idle()),
                    "provider_status": getattr(self.provider, "interaction_status", None),
                    "requests": list(self._sound_requests)},
                "capabilities": asdict(caps),
                "attention": ({"available": self.attention.available,
                               "frames": self.attention.frames,
                               "detections": self.attention.detections,
                               "fault": self.attention.fault}
                              if self.attention is not None else None),
                "input_buffer_seconds": self._pending_bytes / 32000,
                "wake": {**self.wake.status(), "phrase": "Hey Loopy", "sleep_policy": "explicit_only",
                         "paused": self.wake_paused_reason()},
                "command_slots_remaining": self._max_commands - len(self._commands),
                "notice": self.last_notice,
                "coordination": None if self.coordination is None else self.coordination.status(),
                "situation": self.situation().data(),
                "embodied": None if self.embodied is None else self.embodied.status(),
                "behavior": None if self.behavior is None else {"mode": self.behavior.mode,
                    "schema": getattr(self.behavior.reads, "behavior_schema", "legacy"),
                    "schema_sha256": getattr(self.behavior.reads, "behavior_contract_sha256", None),
                    "manner": self.behavior.manner, "disposition": asdict(self.behavior.disposition),
                    "coalesced": self.behavior.broker.coalesced if self.behavior.broker else 0,
                    "delta_reads": ({"submitted": self.behavior.broker.submitted,
                                     "sent": self.behavior.broker.sent,
                                     "dropped": self.behavior.broker.dropped}
                                    if self.behavior.streaming_reads else None),
                    "recent_decisions": list(reversed([
                        e for e in reversed(self.behavior.trace.events)
                        if e["kind"] in ("interpretation", "performance", "read_rejected")
                        and not e.get("provisional", False)][:12]))}}

    def observe_provider(self, kind, *, utterance, at, **values):
        if (kind in ("user_text", "assistant_text") and values.get("status", "complete") == "complete"
                and not values.get("holding") and (values.get("tool_routed") or not values.get("body_claimed"))):
            dialogue = getattr(self.body_policy, "observe_dialogue", None)
            if dialogue:
                dialogue(kind, values.get("user_utterance", utterance), at, values.get("text"))
        if (lookout := getattr(self.body_policy, "lookout", None)) is not None:
            lookout.heard(kind, values.get("text"))
        if (chest := getattr(self, "chest", None)) is not None and kind in ("user_text", "assistant_text"):
            chest.heard(kind == "assistant_text", values.get("text") or "", not values.get("provisional"))
        if self.talk is not None and kind in ("user_text", "assistant_text") and not values.get("provisional"):
            self._write_talk(kind == "assistant_text", utterance, at, values)
        if kind == "user_text" and (words := getattr(self.body_policy, "offer_words", None)) is not None:
            timing = {"mic_interval": values["mic_interval"]} if values.get("mic_interval") else {}
            words(values.get("user_utterance"), values.get("text"), at, **timing)
        if (kind == "user_text" and self.body_policy is not None
                and not values.get("body_claimed") and not values.get("tool_routed")
                and values.get("provisional") is False and values.get("status") == "complete"):
            self.body_policy.offer_user_text(values.get("user_utterance"), values.get("text"), at)
        marked = getattr(self.body_policy, "marked_playback", None)
        if marked is not None and kind == "pcm_receipt":
            marked.receive(utterance, values["bytes"])
        if self.coordination is not None:
            self.coordination.observe(kind, utterance=utterance, at=at, **values)
        if self.embodied is not None:
            self.embodied.on_live(kind, utterance=utterance, at=at, **values)
        behavior = self.behavior
        if behavior is None:
            return
        frame = self.hub.video_snapshot(max_age=.45) if self.behavior_vision else None
        visual = {"image": frame.jpeg, "frame_sequence": frame.sequence} if frame is not None else {}
        if kind == "pcm_receipt":
            count, size, first = self._behavior_pcm.get(utterance, (0, 0, at))
            self._behavior_pcm[utterance] = (count+1, size+values["bytes"], first)
            return
        if kind == "turn_end" and utterance in self._behavior_pcm:
            count, size, first = self._behavior_pcm.pop(utterance)
            behavior.trace.emit("pcm_receipt_summary", utterance=utterance, first_at=first,
                                final_at=at, packets=count, bytes=size)
        if kind == "assistant_text":
            behavior.observe("assistant", values["text"], utterance=utterance,
                             provisional=values["provisional"], holding=values["holding"], ttl=8., **visual)
            if not values["provisional"] and not values["holding"]:
                self._behavior_ends[utterance] = (self.runtime.snapshot.scope, at+8.)
        elif kind == "user_text":
            ident = values.get("user_utterance", f"{utterance}:user:{values['user_id']}")
            provisional = values.get("provisional", False)
            behavior.observe("user", values["text"], utterance=ident, provisional=provisional, **visual)
            if not provisional:
                behavior.opportunity("listening", ident, ttl=2.)
        else:
            behavior.trace.emit(kind, utterance=utterance, at=at, **values)

    def _write_talk(self, own, utterance, at, values):
        from loopy.providers.talk_notes import LOOPY, speaker
        voices, said = None if own else self.hub.diarization, values.get("said")
        voices = voices and (voices.between(*said) if said else voices.recent())
        who, text, cut = LOOPY if own else speaker(voices), values.get("text", ""), own and values.get("status") != "complete"
        gone = self.talk.hear(at, utterance, who, text, cut=cut)
        self.withdraw_talk(gone)
        if getattr(self, "memory", None) is not None and (private := self.memory.hears(at, utterance, who, text, cut=cut, gone=gone)):
            self.talk.withdraw(private)
            self.withdraw_talk(private, kept=True)

    def withdraw_talk(self, utterances, kept=False):
        """What somebody asked to forget must not come back with the history of the next connection either, nor what is ``kept`` for one person alone."""
        if utterances and self.memory is not None and not kept:
            self.memory.withdraw(utterances)
        if utterances and self.deep is not None and not kept:
            self.deep.forget()
        if utterances and self.errands is not None:
            self.errands.forget()  # one of them may have come of it, and it is no loss
        if utterances and self.continuity is not None:
            self.continuity.invalidate([e["event_id"] for e in self.continuity.events if e["utterance"] in utterances])
            self.history_manifest = None

    def _playback_event(self, utterance, at, duration):
        schedule = getattr(self.body_policy, "schedule_reply", None)
        if schedule:
            schedule(utterance, at)
        handoff = self._history_last_handoff
        if (handoff is not None and str(utterance).startswith(str(handoff.get('new_epoch')) + ':')
                and 'first_estimated_playback_at' not in handoff):
            handoff['first_estimated_playback_at'] = at
            handoff['activation_to_estimated_playback_seconds'] = at - handoff['activated_at']
            if self.continuity is not None:
                self.continuity.record('handoff_playback', utterance=utterance, payload=dict(handoff))
        if self.continuity is not None and utterance in self._history_delivery:
            record = self._history_delivery[utterance]
            record['audible_at'] = min(record.get('audible_at', at), at)
            record['audible_until'] = max(record.get('audible_until', at), at + duration)
        if self.coordination is not None:
            self.coordination.observe('estimated_audibility', utterance=utterance, at=at, duration=duration)
        if self.behavior is not None:
            self.behavior.trace.emit("estimated_audibility", utterance=utterance, at=at, duration=duration)
            self.behavior.opportunity("onset", utterance, at=at, ttl=1.2)

    def history_status(self):
        recorder = self.continuity
        reason = None if recorder is None else self._history_error or self._history_wants()
        return {'mode': self.live_history_mode,
                'image_selector': ('off' if self.history_selector is None else
                                   'authentication_failed' if self.history_selector.auth_failed else 'enabled'),
                'image_selection': (dict(self.history_selector.metrics)
                                    if self.history_selector is not None else None),
                'ready': recorder is not None and reason is None,
                'reason': ('gemini_live_disabled' if self._factory is None else
                           'native_compression' if self.live_history_mode == 'native' else
                           'coordinator_unavailable' if self.coordination is None else
                           'prepares_when_awake' if recorder is None else reason),
                'prepared_through': recorder.prepared_through if recorder is not None else None,
                'estimated_tokens': self._history_tokens() if recorder is not None else None,
                'provider_prompt_tokens': getattr(self.provider, '_last_prompt_tokens', None),
                'source': recorder.status() if recorder is not None else None,
                'handoff_buffer_seconds': self._handoff_bytes / 32000,
                'last_handoff': self._history_last_handoff}

    def _history_tokens(self):
        return getattr(self.provider, 'history_system_tokens', 12000) + self.continuity.estimated_tokens

    def _history_wants(self):
        """Why a new voice could not be told all of this talk, as far as that shows before it is put together, or None."""
        source = self.continuity.status()
        return ('conversation_ended' if source['ended'] else 'source_gap' if source['gaps'] else source['reason']
                or ('compact_history_budget_exhausted' if self._history_tokens() > getattr(self.provider, 'history_budget_tokens', BUDGET_TOKENS) else None))

    def record_continuity(self, kind, *, provider_epoch, at=None, **values):
        recorder = self.continuity
        if recorder is None or recorder.status()['ended']:
            return
        # Each transport is bound to its creation epoch. Late A packets cannot
        # borrow B's physical or history authority during replacement.
        if provider_epoch != self.runtime.snapshot.scope.epoch:
            return
        utterance = values.pop('utterance', '')
        if kind in ('transcript_delta', 'transcript_final'):
            role = values['role']
            interval = {key: values[key] for key in ('start_ms', 'end_ms') if key in values}
            source = recorder.record_text(role, values.get('text'), utterance=utterance, epoch=provider_epoch,
                                          delta=True, final=kind == 'transcript_final',
                                          status=values.get('status', 'complete'), source_at=at,
                                          lineage=self._activity_sources(), **interval)
            if source is None:
                return
            if role == 'model':
                delivery = self._history_delivery.setdefault(utterance, {})
                if kind == 'transcript_final':
                    delivery['final'] = values.get('status', 'complete')
                    if delivery['final'] != 'complete':
                        recorder.record('delivery', epoch=provider_epoch, utterance=utterance,
                                        payload={'status': 'interrupted', 'meaning': 'Playback coverage unknown; no word-level boundary.'})
                        delivery['recorded'] = True
        elif kind == 'interaction_idle':
            recorder.close_interaction(epoch=provider_epoch)
        elif kind == 'forgotten':
            self.withdraw_talk(values['utterances'])
        elif kind == 'delivered_frame':
            frame = values['frame']
            recorder.offer_media(values['data'], captured_at=frame.captured_at,
                                 mime_type=values['mime_type'], frame_id=frame.sequence,
                                 model_delivered=not values.get("view") or "clean" in values["view"], epoch=provider_epoch)
        elif kind in ('tool_outcome', 'local_abstention'):
            recorder.record(kind, epoch=provider_epoch, utterance=utterance,
                            source_at=at, payload=values, lineage=self._activity_sources())
        elif kind == 'playback_revoked':
            for ident, delivery in tuple(self._history_delivery.items()):
                if not delivery.get('recorded'):
                    recorder.record('delivery', epoch=provider_epoch, utterance=ident,
                                    payload={'status': 'interrupted', 'cause': values.get('reason'),
                                             'meaning': 'Playback revoked; complete word coverage is unknown.'})
                self._history_delivery.pop(ident, None)
        elif kind == 'response_audio':
            handoff = self._history_last_handoff
            if handoff is not None and handoff.get('new_epoch') == provider_epoch and 'first_audio_received_at' not in handoff:
                handoff['first_audio_received_at'] = at
                handoff['activation_to_first_audio_seconds'] = at - handoff['activated_at']
                recorder.record('handoff_response', epoch=provider_epoch, payload=dict(handoff))

    def continuity_invalidated(self, ids, *, revision=None, uncertain_scope=False):
        if self.continuity is not None:
            # Unknown legacy lineage cannot safely be certified for replay.
            withdrawn = set(ids)
            if uncertain_scope:
                withdrawn.update(e['event_id'] for e in self.continuity.events
                                 if e['kind'] not in ('invalidation', 'conversation_end'))
            self.continuity.invalidate(withdrawn)
            self.history_manifest = None
            if self.talk is not None:
                self.talk.withdraw({e["utterance"] for e in self.continuity.events if e["event_id"] in withdrawn} - {""})

    def _settle_history_delivery(self):
        if self.continuity is None or self.provider is None:
            return
        if (getattr(self.provider, 'queued_audio_seconds', 0) or self.outputs.speech_pending
                or self.outputs.speech_audible):
            return
        for utterance, delivery in tuple(self._history_delivery.items()):
            if delivery.get('recorded'):
                self._history_delivery.pop(utterance, None)
                continue
            if not delivery.get('final'):
                continue
            until = delivery.get('audible_until')
            if until is not None and self.clock() < until:
                continue
            self.continuity.record('delivery', utterance=utterance,
                                   payload={'status': 'completed' if until is not None else 'unknown',
                                            'estimated_audible_at': delivery.get('audible_at'),
                                            'estimated_audible_until': until,
                                            'meaning': 'Device queue estimate; not proof a person heard the words.'})
            delivery['recorded'] = True
            self._history_delivery.pop(utterance, None)

    def _history_orientation(self):
        from loopy.providers.orientation import conversation_view, project
        value = project(conversation_view(self.situation()))
        value['sections'].pop('conversation', None)
        value.pop('provider_session', None)
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    async def _prepare_history(self):
        recorder = self.continuity
        if recorder is None:
            return None
        self._settle_history_delivery()
        await recorder.flush()
        revision = recorder.revision
        manifest = await recorder.prepare_async(
            orientation=self._history_orientation(),
            system_tokens=getattr(self.provider, 'history_system_tokens', 12000),
            budget_tokens=getattr(self.provider, 'history_budget_tokens', BUDGET_TOKENS),
            include_images=getattr(self.provider, 'history_images', True),
        )
        if self.continuity is recorder and recorder.revision == revision:
            self.history_manifest = manifest
            self._history_prepared_revision = revision
            if manifest.ready:
                self._history_error = None
            return manifest
        return None

    def history_required(self):
        """Whether a new voice has to know what was said. Not of a talk that is over, or lost."""
        recorder = self.continuity
        return recorder is not None and bool(recorder.cursor) and not recorder.status()['ended']

    async def _load_history(self):
        """Fresh GoAway/rejected-resume recovery and corrected-B rebuilding.

        A guarded resume retains its remote context and never calls this loader.
        Each fresh open derives history from sources, not a previous summary.
        """
        recorder = self.continuity
        if recorder is None or (not recorder.cursor and self._history_pending is None) or recorder.status()['ended']:
            return None
        pending = self._history_pending
        if pending is not None and pending[1] is recorder and pending[2] == recorder.invalidation_revision:
            manifest = pending[0]
        else:
            manifest = await self._prepare_history()
        if manifest is None or not manifest.ready:
            self._history_error = 'fresh_recovery_history_incomplete'
            if self._history_pending is None and recorder.status()['gaps']:
                # What is missing never comes back, so no voice could ever be told this talk. Better awake without it than in bed with it.
                self._end_history('source_gap')
            return None
        revision = recorder.invalidation_revision
        if self._history_pending is not None:
            self._history_pending = (manifest, recorder, revision)
        return manifest, lambda: (self.continuity is recorder and recorder.invalidation_revision == revision
                                  and not recorder.status()['ended'] and not self._closed
                                  and self.runtime.snapshot.desired_awake)

    async def _history_loop(self):
        while not self._closed:
            try:
                recorder = self.continuity
                if recorder is not None and not recorder.status()['ended']:
                    if self.history_selector is not None:
                        for key, task in tuple(self._history_selections.items()):
                            if task.done():
                                self._history_selections.pop(key)
                                if not task.cancelled() and task.exception() is None:
                                    recorder.apply_selection(task.result())
                        # After an authentication failure keep full candidate
                        # history without rereading media on every loop.
                        requests = () if self.history_selector.auth_failed else await recorder.selection_requests()
                        for request in requests:
                            key = request.interaction_id
                            if key not in self._history_selections:
                                task = self.history_selector.submit(request, current_revision=lambda key=key, recorder=recorder:
                                                                    recorder.source_revision(key))
                                if task is not None:
                                    self._history_selections[key] = task
                    # The whole talk is put together when it is handed over, with the
                    # current orientation and the media verified again.
                    self._settle_history_delivery()
                    await recorder.flush()
                    await recorder.prepare_finished(include_images=getattr(self.provider, 'history_images', True))
                    if self._history_wants() is None:
                        self._history_error = None
                    if self.live_history_mode == 'reconstruct' and getattr(self.provider, 'reconstruction_requested', False):
                        await self.request_history_handoff()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # A preparation error degrades history, not the native session;
                # a transient failure must not kill this worker permanently.
                self._history_error = f'history_preparation_failed:{type(exc).__name__}'
                self.last_notice = self._history_error
                self.history_manifest = None
                await asyncio.sleep(1)
            await asyncio.sleep(.25)

    def _hold_context(self, text, **options):
        if not isinstance(text, str) or not text.strip():
            return False
        expiry = options.get('expires_at')
        if expiry is None:
            options['expires_at'] = self.clock() + 30
        elif not _number(expiry, self.clock(), math.inf):
            return False
        size = len(text.encode())
        if not self._history_hold or len(self._handoff_contexts) >= 16 or self._handoff_context_bytes + size > 16000:
            return False
        self._handoff_contexts.append((text, options))
        self._handoff_context_bytes += size
        return True

    async def request_history_handoff(self, *, force=False):
        """Internal/test seam. Force bypasses only the watermark, never ownership."""
        provider, recorder = self.provider, self.continuity
        def boundary():
            return (not self._closed and self.runtime.snapshot.state == State.ENGAGED
                    and not self._history_hold and not self._pending_audio
                    and not self.local_fault and self.robot_unavailable is None
                    and self.clock() - self._last_voice_capture >= .4
                    and bool(getattr(provider, 'replacement_ready', False)))
        if self.live_history_mode != 'reconstruct' or recorder is None:
            return {'accepted': False, 'reason': 'reconstruction_disabled'}
        if not force and not getattr(provider, 'reconstruction_requested', False):
            return {'accepted': False, 'reason': 'below_watermark'}
        if not boundary():
            return {'accepted': False, 'reason': 'boundary_not_drained'}
        prepared_n = self.history_manifest.cursor if self.history_manifest is not None else 0
        manifest = await self._prepare_history()
        if (manifest is None or not manifest.ready or not boundary() or self.provider is not provider
                or recorder.revision != self._history_prepared_revision):
            return {'accepted': False, 'reason': manifest.reason if manifest is not None and not manifest.ready else 'source_changed'}
        # No await between the final source/input checks and ingress ownership.
        revision = recorder.invalidation_revision
        self._history_hold = True
        self._history_pending = (manifest, recorder, revision)
        self._handoff_audio.clear()
        self._handoff_bytes = 0
        self._seed_updates = provider.seal_replacement(self._hold_context) or ()
        started = time.monotonic()
        old_epoch = self.runtime.snapshot.scope.epoch
        last_sent = getattr(provider, 'last_audio_sequence_sent', 0)
        reason = 'forced' if force else ('context_update' if self._seed_updates else 'watermark')
        outcome = {'reason': reason, 'prepared_n': prepared_n,
                   'final_m': manifest.cursor, 'old_epoch': old_epoch,
                   'last_audio_sequence_sent_to_a': last_sent,
                   'first_held_sequence': self._last_capture_sequence + 1}
        try:
            receipt = await self.runtime.replace_provider(timeout=8.0)
            pending = self._history_pending
            if pending is not None and pending[1] is recorder:
                revision = pending[2]
                outcome['final_m'] = pending[0].cursor
            valid = (receipt.accepted and self.continuity is recorder and recorder.invalidation_revision == revision
                     and not recorder.status()['ended'] and not self._closed
                     and self.runtime.snapshot.state == State.ENGAGED)
            if valid:
                # Offers admitted while A was closing belong to B. They retain
                # their expiry, applicability and response-opportunity identity.
                for text, options in self._handoff_contexts:
                    if not self.provider.enqueue_context(text, **options):
                        self.runtime.fail(self.runtime.snapshot.scope, 'handoff_context_transfer_failed')
                        valid = False
                        break
            if valid:
                self.provider.activate_history()
                for sample in self._handoff_audio:
                    self._append_input(sample)
                outcome.update(result='activated', new_epoch=receipt.scope.epoch,
                               activated_at=self.clock(),
                               provider_timings=dict(getattr(self.provider, 'history_timings', {})),
                               buffered_seconds=self._handoff_bytes / 32000,
                               last_held_sequence=self._handoff_audio[-1].sequence if self._handoff_audio else None)
            else:
                outcome.update(result='failed', failure=receipt.reason,
                               incomplete_input_seconds=self._handoff_bytes / 32000)
                self._allow_rollover = False
                self.last_notice = 'handoff_failed_please_repeat' if self._handoff_bytes else 'handoff_failed'
                if self.runtime.snapshot.state == State.ENGAGED:
                    self.runtime.fail(self.runtime.snapshot.scope, 'history_handoff_invalidated')
            return {'accepted': valid, 'reason': outcome['result']}
        except asyncio.CancelledError:
            outcome.update(result='cancelled', incomplete_input_seconds=self._handoff_bytes / 32000)
            if self.runtime.snapshot.state == State.ENGAGED:
                self.runtime.fail(self.runtime.snapshot.scope, 'history_handoff_cancelled')
            raise
        except Exception as exc:
            outcome.update(result='failed', failure=type(exc).__name__,
                           incomplete_input_seconds=self._handoff_bytes / 32000)
            if self.runtime.snapshot.state == State.ENGAGED:
                self.runtime.fail(self.runtime.snapshot.scope, 'history_handoff_failed')
            raise
        finally:
            outcome['duration_seconds'] = time.monotonic() - started
            self._history_last_handoff = outcome
            self._seed_updates = ()
            self._history_pending = None
            self._history_hold = False
            self._handoff_audio.clear()
            self._handoff_bytes = 0
            self._handoff_contexts.clear()
            self._handoff_context_bytes = 0
            if not recorder.status()['ended']:
                recorder.record('handoff', payload=outcome)

    def _end_history(self, reason):
        if self.continuity is not None and not self.continuity.status()['ended']:
            recorder = self.continuity
            recorder.end(reason)
            task = asyncio.create_task(recorder.aclose(reason), name='continuity-end')
            self._history_end_tasks.add(task)
            task.add_done_callback(self._history_end_tasks.discard)
        self._history_hold = False
        self._handoff_audio.clear()
        self._handoff_bytes = 0

    async def start(self):
        if self._started or self._closed:
            raise RuntimeError("Host lifetime can only start once")
        if self.audio.capture_listener is not None:
            raise RuntimeError("Microphone ingress already has an owner")
        self._started = True
        self.audio.capture_listener = self.capture
        if self.coordination is not None:
            await self.coordination.start()
        await self.wake.start()
        self.wake.set_listening(True)
        self._maintenance = asyncio.create_task(self._maintain(), name="loopy-host")
        if self.live_history_mode in ('shadow', 'reconstruct'):
            self._history_task = asyncio.create_task(self._history_loop(), name='loopy-history')

    async def _wake_hit(self, _event):
        if (self._closed or self.runtime.snapshot.state != State.ASLEEP or self.local_fault
                or self.robot_unavailable is not None):
            self.wake.take_audio()
            return
        hardware = getattr(self, 'hardware', None)
        if getattr(hardware, 'on_wake', False) and not (self.motion.enabled or hardware.wake_blocked):  # started in bed, with the motors off
            why = await hardware.motors_on()
            if why or self.runtime.snapshot.state != State.ASLEEP:
                if why:
                    LOG.warning("Hey Loopy was heard, but the motors stay off: %s", why)
                    self.last_notice = "motors_stay_off"
                    self.wake.set_listening(True)
                return
        self._request_wake(retained=True)

    def _request_wake(self, *, retained=False, continuation=None):
        if getattr(getattr(self, 'hardware', None), 'wake_blocked', False):
            return self._reply(False, 'motors_released_or_parking')
        if not self._started or self._closed:
            return self._reply(False, "host_not_running")
        if self.local_fault:
            return {"accepted": False, "reason": "local_device_fault"}
        if self.robot_unavailable is not None:
            # No robot microphone/speaker to talk through; never open cloud.
            return {"accepted": False, "reason": "robot_unavailable"}
        before = self.runtime.snapshot
        if before.state not in (State.OPENING, State.ENGAGED) and self.motion.enabled:
            wrong = wrong_wake_fold(self.motion.pose)
            if wrong:
                return self._reply(False, "antenna_start_wrong_side", antennas=wrong,
                                   detail="Park the antennas in their normal sleep positions before waking.")
        previous_continuation = self.provider_continuation
        if before.state not in (State.OPENING, State.ENGAGED):
            self.provider_continuation = continuation
        self.wakes += before.state == State.ASLEEP  # first, because waking makes the provider, and that asks
        receipt = self.runtime.wake()
        if not receipt.accepted:
            self.provider_continuation = previous_continuation
        if receipt.accepted:
            self._deferred_sleep = False
        if receipt.accepted and before.state not in (State.OPENING, State.ENGAGED):
            if self._factory is None:
                self._clear_input()
                return asdict(receipt)
            if not retained:
                self.wake.retain()
            self._opening_epoch = receipt.scope.epoch
            self._greeting_epoch = (receipt.scope.epoch
                                    if before.state == State.ASLEEP and not retained else None)
            self._allow_rollover = True
            self._pending_audio.clear()
            self._pending_bytes = 0
        return asdict(receipt)

    def _reply(self, accepted, reason, **extra):
        return {"accepted": accepted, "reason": reason,
                "scope": asdict(self.runtime.snapshot.scope), **extra}

    async def handle(self, request):
        if isinstance(request, dict) and request.get("command") == "hud_capture":
            if not _text(request.get("id")) or set(request) - {"id", "command", "capture", "offset", "after"}:
                return self._reply(False, "invalid_request")
            return await self._capture_hud(request)
        if (self.coordination is not None and isinstance(request, dict)
                and request.get('command') in ('task', 'revise', 'cancel')
                and 'cognition' in self.coordination.policy.promoted):
            allowed = {'id', 'command', 'expected_epoch', 'task_id', 'prompt',
                       'timeout', 'include_vision', 'expected_revision', 'activity_id'}
            if not _text(request.get('id')) or set(request) - allowed:
                return self._reply(False, 'invalid_request')
            if type(request.get('expected_epoch')) is not int or request['expected_epoch'] != self.runtime.snapshot.scope.epoch:
                return self._reply(False, 'stale_epoch')
            return await self.coordination.request(request)
        return self.command(request)

    async def _capture_hud(self, request):
        import base64
        import uuid
        if getattr(self, 'perception', None) is None:
            return self._reply(False, 'preview_unavailable')
        caches = getattr(self, '_hud_captures', {})
        now = self.clock()
        self._hud_captures = caches
        for key in tuple(caches):
            if now-caches[key][0] >= 4:
                del caches[key]
        if 'offset' not in request:
            after = request.get('after', 0)
            if type(after) is not int or after < 0:
                return self._reply(False, 'invalid_frame')
            # One expensive render in flight, independently of capture/model loops.
            if getattr(self, '_hud_capture_busy', False):
                return self._reply(False, 'preview_busy')
            self._hud_capture_busy = True
            try:
                result = await self.perception.capture_native(after)
            finally:
                self._hud_capture_busy = False
            if result is None:
                return self._reply(False, 'preview_unavailable')
            jpeg, snapshot = result
            if len(jpeg) > self.hub.max_jpeg_bytes:
                return self._reply(False, 'preview_too_large')
            while len(caches) >= 2:
                del caches[next(iter(caches))]
            token = uuid.uuid4().hex
            caches[token] = (now, jpeg, self.runtime.snapshot.scope.epoch)
            return self._reply(True, 'preview', capture=token, frame=snapshot.source_sequence,
                               context=snapshot.summary(), bytes=len(jpeg), at=snapshot.received_at)
        entry = caches.get(request.get('capture'))
        if entry is None or entry[2] != self.runtime.snapshot.scope.epoch or self.runtime.snapshot.state != State.ENGAGED:
            return self._reply(False, 'preview_changed')
        offset = request['offset']
        if type(offset) is not int or not 0 <= offset < len(entry[1]):
            return self._reply(False, 'invalid_offset')
        return self._reply(True, 'preview_chunk',
                           jpeg_base64=base64.b64encode(entry[1][offset:offset+6000]).decode('ascii'))

    def command(self, request):
        """Validate, deduplicate and execute synchronously on the owning loop."""
        if not isinstance(request, dict) or not _text(request.get("id")):
            return self._reply(False, "invalid_request_id")
        name = request.get("command")
        fields = {"status": (), "lifecycle_status": (), "hud_preview": ("frame", "offset", "view"),
                  "wake": (), "sleep": (), "interrupt": (), "coordinator_retry": (),
                  "full_stop": (), "er-prompt": ("text",),
                  "body-mirror-direction": ("direction",), "body-prompt": ("text",), "body-state": ("affect", "arousal", "exploration", "valence"),
                  "hardware": ("action",),
                  "task": ("task_id", "prompt", "timeout", "include_vision", "activity_id"),
                  "revise": ("task_id", "prompt", "timeout", "include_vision", "expected_revision", "activity_id"),
                  "cancel": ("task_id", "activity_id"), "context": ("text", "ttl", "provenance")}
        if not isinstance(name, str) or name not in fields or set(request) - {"id", "command", "expected_epoch", *fields[name]}:
            return self._reply(False, "invalid_command")
        if name == "status":
            return self.status()
        if name == "lifecycle_status":
            return self.lifecycle_status()
        if name == "hud_preview":
            import base64
            frame = self.hub.hud_video
            if frame is None or not frame.fresh(self.clock(), 1.5):
                return self._reply(False, 'preview_unavailable')
            view = request.get('view', 'er' if self._factory is None and frame.er_jpeg is not None else 'live')
            if view not in ('er', 'live'):
                return self._reply(False, 'invalid_view')
            if view == 'er':
                mime, data, context = 'image/jpeg', frame.er_jpeg, frame.er_context
            else:
                mime = self.hub.live_video_mime if frame.camera_rect else 'image/jpeg'
                data = (frame.png if mime == 'image/png' else frame.live_jpeg) if frame.camera_rect else frame.jpeg
                context = frame.live_context or frame.context
            if data is None:
                return self._reply(False, 'preview_unavailable')
            if 'offset' not in request:
                return self._reply(True, 'preview', frame=frame.sequence, context=context, view=view,
                                   bytes=len(data), mime_type=mime, camera_rect=frame.camera_rect,
                                   dashboard=json.loads(frame.dashboard) if frame.dashboard else None)
            offset = request['offset']
            if request.get('frame') != frame.sequence:
                return self._reply(False, 'preview_changed')
            if type(offset) is not int or not 0 <= offset < len(data):
                return self._reply(False, 'invalid_offset')
            return self._reply(True, 'preview_chunk', frame=frame.sequence,
                               jpeg_base64=base64.b64encode(data[offset:offset+6000]).decode('ascii'))
        if not self._started or self._closed:
            return self._reply(False, "host_not_running")
        try:
            encoded = json.dumps(request, sort_keys=True, allow_nan=False).encode()
        except (ValueError, TypeError):
            return self._reply(False, "invalid_json")
        if len(encoded) > 16384:
            return self._reply(False, "request_too_large")
        fingerprint = hashlib.sha256(encoded).digest()
        ident = request["id"]
        if ident in self._commands:
            previous, result = self._commands[ident]
            return dict(result) if previous == fingerprint else self._reply(False, "request_id_conflict")
        if len(self._commands) >= self._max_commands:
            return self._reply(False, "command_history_full")
        epoch = request.get("expected_epoch")
        if type(epoch) is not int or epoch != self.runtime.snapshot.scope.epoch:
            result = self._reply(False, "stale_epoch")
        else:
            result = self._dispatch(name, request)
        self._commands[ident] = fingerprint, dict(result)
        return result

    def _dispatch(self, name, request):
        if name == 'full_stop':
            stop = getattr(self, 'operator_stop', None)
            if stop is None:
                return self._reply(False, 'stop_unavailable')
            stop.set()
            return self._reply(True, 'stopping')
        if name == 'hardware':
            hardware = getattr(self, 'hardware', None)
            return hardware.submit(request['id'], request.get('action')) if hardware else self._reply(False, 'hardware_unavailable')
        if name == 'coordinator_retry':
            return self.coordination.retry() if self.coordination is not None else self._reply(False, 'coordination_disabled')
        if name == "wake":
            return self._request_wake()
        if name == "sleep":
            if self.hats is not None and self.runtime.snapshot.state == State.ENGAGED and self.hats.holds_back():
                self.hats.ask()
                self._deferred_sleep, self._allow_rollover = True, False
                return self._reply(True, "waits_for_her_hat")
            self._end_history('sleep')
            self._allow_rollover = False
            self._clear_input()
            if self.embodied is not None:
                self.embodied.stop("sleep")  # ER closes first
            return asdict(self.runtime.sleep())
        if name == "interrupt":
            if self.runtime.snapshot.state != State.ENGAGED:
                return self._reply(False, "not_engaged")
            return asdict(self.provider.interrupt() if self.provider is not None else self.runtime.interrupt())
        if name in ('task', 'revise', 'cancel', 'memory_recall', 'memory_add', 'memory_correct', 'memory_forget'):
            # Background research belongs to the chord coordinator alone.
            if self.coordination is not None and 'cognition' in self.coordination.policy.promoted:
                return self.coordination.submit(request)
            return self._reply(False, "background_unavailable")
        if name == "body-mirror-direction":
            mirror = getattr(self.motion, "puppy_tilt", None)
            direction = request.get("direction")
            if mirror is None or direction not in ("mirror", "opposite"):
                return self._reply(False, "invalid_mirror_selection")
            mirror.direction = direction
            return self._reply(True, "selected", direction=direction)
        if name in ("body-prompt", "body-state"):
            from loopy.contracts.embodiment import valid_body_args
            if not getattr(self, "body_stub", False) or self.runtime.snapshot.state != State.ENGAGED:
                return self._reply(False, "awake_body_stub_required")
            tool = "direct_body" if name == "body-prompt" else "set_body_state"
            args = ({"instruction": request.get("text"), "purpose": "request"} if name == "body-prompt"
                    else {k: request[k] for k in ("affect", "arousal", "exploration", "valence") if k in request})
            if not valid_body_args(tool, args):
                return self._reply(False, "invalid_body_request")
            effect = Effect(request["id"], self.runtime.snapshot.scope, Source.PRIMARY, Channel.MOTION, tool, self.clock() + 20)
            result = self.outputs.body_tool(effect, args)
            return self._reply(result["status"] != "rejected", result["status"], receipt=result)
        if name == "er-prompt":
            if self._factory is not None or self.embodied is None:
                return self._reply(False, "er_only_required")
            text = request.get("text")
            if not _text(text, 4000) or not text.strip():
                return self._reply(False, "invalid_prompt")
            accepted, reason = self.embodied.operator_prompt(text.strip())
            return self._reply(accepted, reason)
        if name == "context":
            text, ttl = request.get("text"), request.get("ttl", 30)
            provenance = request.get("provenance", "operator")
            if not _text(text, 4000) or not _number(ttl, 1, 120) or not _text(provenance, 128):
                return self._reply(False, "invalid_context")
            if self.runtime.snapshot.state != State.ENGAGED:
                return self._reply(False, "not_engaged")
            if self.provider is None:
                return self._reply(False, "gemini_live_disabled")
            ok = self.provider.enqueue_context(text, provenance=provenance, expires_at=self.clock() + ttl)
            return self._reply(ok, "context_queued" if ok else "context_capacity")
        return self._reply(False, "invalid_command")

    def on_tool(self, name, args, call_id):
        if name == "feedback":
            if (not isinstance(args, dict) or set(args) != {"note"} or not _text(args["note"], 500)
                    or not args["note"].strip()
                    or not _text(call_id, 128) or not self.coordination):
                return self._reply(False, "invalid_feedback")
            source = self.coordination._last_user_evidence
            return self.coordination.submit({
                "id": f"tool:{self.runtime.snapshot.scope.epoch}:{call_id}",
                "command": "feedback", "note": args["note"].strip(), "evidenceIds": [source] if source else [],
            })
        if name == "sound_emoji" and self.sound_player is not None:
            from loopy.runtime.runtime import Channel, Effect, Source
            if not isinstance(args, dict) or set(args) != {"sound", "about"}:
                return {"result": "Invalid sound. Nothing queued."}
            effect = Effect(call_id, self.runtime.snapshot.scope, Source.PRIMARY, Channel.SOUND,
                            str(args.get("sound", "")), self.clock()+16, start_before=self.clock()+8)
            result = self.outputs.sound(effect, self.sound_player, args)
            name = args.get("sound")
            self._sound_requests.append({"at": self.clock(),
                                         "sound": name if isinstance(name, str) and name in self.sound_player.library.by_name else "invalid",
                                         "result": result})
            return {"result": result}
        if name in ('start_activity', 'activity_operation'):
            try:
                if name == 'start_activity':
                    return {'accepted': True, 'activity': asdict(self.activities.start(args['activity_id'], args['purpose'], evidence_ids=self._activity_sources()))}
                result = self.activities.operation({**args, 'operation_id': f'tool:{call_id}'})
                if result.get('accepted') and args.get('operation') in ('CANCEL', 'REPLACE') and self.coordination:
                    for activity in self.activities.items.values():
                        if activity.status in ('cancelled', 'superseded'):
                            for task in activity.task_ids:
                                self.coordination.submit({'id': f'cancel:{call_id}:{task}'[:128], 'command': 'cancel', 'task_id': task})
                return result
            except (ValueError, KeyError, TypeError) as exc:
                return self._reply(False, str(exc))
        memory_names = {'recall_memory': 'memory_recall', 'remember': 'memory_add',
                        'correct_memory': 'memory_correct', 'forget_memory': 'memory_forget'}
        if name in memory_names:
            if not self.coordination or 'memory' not in self.coordination.policy.promoted:
                return self._reply(False, 'memory_unavailable')
            args = {**args, 'text': args.get('content', args.get('correction')),
                    'memory_id': args.get('record_id'),
                    'source': 'user_correction' if name == 'correct_memory' else 'user_report',
                    'category': 'observation',
                    'evidenceIds': [self.coordination._last_user_evidence] if self.coordination._last_user_evidence else []}
            request_id = f'tool:{self.runtime.snapshot.scope.epoch}:{call_id}'
            activity_id = 'memory:' + hashlib.sha256(request_id.encode()).hexdigest()[:24]
            try:
                self.activities.start(activity_id, f'Complete the requested {name} operation',
                                      evidence_ids=args['evidenceIds'])
                self.activities.attach(activity_id, task=request_id)
            except ValueError as exc:
                return self._reply(False, str(exc))
            request = {**args, 'id': request_id, 'activity_id': activity_id, 'command': memory_names[name]}
            if args.get('include_view') is True and name in ('remember', 'recall_memory'):
                frame = self.hub.video_snapshot(max_age=.45)
                result = (self.coordination.submit_with_view(request, frame) if frame else
                          self._reply(False, 'current_view_unavailable'))
            else:
                result = self.coordination.submit(request)
            if not result['accepted']:
                self.activities.operation({'operation_id': request_id, 'activity_id': activity_id,
                    'expected_revision': self.activities.items[activity_id].revision, 'operation': 'CANCEL'})
            return result
        names = {"runtime_sleep": "sleep", "background_task": "task", "cancel_task": "cancel", "revise_task": "revise"}
        if name not in names or not isinstance(args, dict) or not _text(call_id):
            return self._reply(False, "unknown_tool")
        # No await/I/O in the receiver's tool worker. Sleep is applied on the
        # next host tick; its receipt means accepted, never physically asleep.
        if name == "runtime_sleep":
            if args:
                return self._reply(False, "invalid_sleep")
            self._deferred_sleep, self._sent_to_bed = True, self.clock()
            self._allow_rollover = False
            if self.hats is not None and self.hats.holds_back():
                return self._reply(True, "waits_for_her_hat", result=self.hats.ASK)
            return self._reply(True, "sleep_requested")
        if name == 'background_task':
            try:
                activity_id = args.get('activity_id', args.get('task_id'))
                if activity_id not in self.activities.items:
                    self.activities.start(activity_id, args.get('prompt'), evidence_ids=self._activity_sources())
                self.activities.attach(activity_id, task=args.get('task_id'))
                args = {**args, 'activity_id': activity_id}
            except (ValueError, KeyError, TypeError) as exc:
                return self._reply(False, str(exc))
        result = self.command({**args, "id": f"tool:{self.runtime.snapshot.scope.epoch}:{call_id}",
                               "command": names[name], "expected_epoch": self.runtime.snapshot.scope.epoch})
        if name == 'background_task' and not result.get('accepted'):
            self.activities.reject_task(args.get('task_id'), result.get('reason', 'Task admission rejected'))
        return result

    def capture(self, pcm, captured_at, sequence):
        """Canonical 16k SDK ingress; preserve PCM and discontinuities; no I/O."""
        if self._closed:
            return
        self.ingest_audio(pcm, captured_at=captured_at, sequence=sequence)

    def ingest_audio(self, pcm16, *, captured_at=None, sequence=None):
        """16k seam for a device adapter or deterministic offline test."""
        if self._closed:
            return
        observation = self.hub.publish_audio(pcm16, captured_at=captured_at,
                                             capture_provenance="receipt_estimate", sequence=sequence)
        if self.body_policy is not None:
            self.body_policy.offer_audio(observation)
        if self.stub_voice is not None:
            self.stub_voice.offer(observation)
        self._last_capture_sequence = observation.sequence
        samples = np.frombuffer(observation.pcm, dtype='<i2').astype(np.float32)
        if samples.size and float(np.mean(samples * samples)) > (32768 * .02) ** 2:
            self._last_voice_capture = self.clock()
        if getattr(self, 'diarization', None) is not None:
            self.diarization.offer(observation)
        self.wake.offer(np.frombuffer(observation.pcm, dtype="<i2"), observation.captured_at,
                        observation.sequence, speaking=(self.outputs.speech_pending or self.clock() < getattr(self.audio, "_speaker_voiced_until", 0)))
        if self.runtime.snapshot.state == State.ENGAGED:
            if self._history_hold:
                if self._handoff_bytes + len(observation.pcm) > 320000:
                    self.last_notice = 'handoff_input_incomplete_please_repeat'
                    self.runtime.fail(self.runtime.snapshot.scope, 'handoff_input_buffer_exhausted')
                else:
                    self._handoff_audio.append(observation)
                    self._handoff_bytes += len(observation.pcm)
            elif self.provider is not None:
                self._append_input(observation)
            if self.embodied is not None:
                self.embodied.on_audio(observation)

    def _append_input(self, observation):
        if self._pending_bytes + len(observation.pcm) > self._max_input_bytes:
            self.fail_local("microphone_delivery_overflow")
            return
        self._pending_audio.append(observation)
        self._pending_bytes += len(observation.pcm)

    def _clear_input(self):
        self._pending_audio.clear()
        self._pending_bytes = 0
        self._opening_epoch = None
        self._greeting_epoch = None
        self.wake.take_audio()

    def withdraw_motion(self, diagnostics):
        """Latch motor writes off without revoking healthy speech or local wake.

        Only a verified MotionRecovery may lift this latch (from measured pose);
        without one it holds until an attended restart.
        """
        self.motion.enabled = False
        self.motion.hold_body()  # Clears active/pending gestures and trajectories.
        self.motion_fault = "sdk_connection_lost"
        self.motion_diagnostics = diagnostics
        self.last_notice = ("motion_disabled_after_sdk_loss; restart_after_recovery"
                            if self.motion_recovery is None else
                            "motion_disabled_after_sdk_loss; verified_recovery_pending")

    # -- robot link ------------------------------------------------------------
    def _microphone_fresh(self, limit=1.0):
        return 0 <= self.clock() - getattr(self.audio, "last_capture", -math.inf) < limit

    def robot_link(self):
        """Bounded link facts for status; commanded state, not a physical claim."""
        from loopy.runtime.link import RECOVERABLE_MOTION_FAULTS

        if self.robot_unavailable is not None:
            state = "unavailable"
        elif self.health_fault is not None or self.motion_fault in RECOVERABLE_MOTION_FAULTS:
            state = "degraded"  # Health failing, or motion still latched by a link loss.
        else:
            state = "connected"
        since = self.robot_unavailable_since
        return {"state": state, "reason": self.robot_unavailable or self.health_fault,
                "unavailable_s": round(self.clock() - since, 1) if since is not None else None,
                "waiting_for": self.robot_wait_reason,
                "microphone": "fresh" if self._microphone_fresh() else "stalled",
                "speaker_clear_pending": bool(getattr(self.audio, "clear_pending", False))}

    def wake_paused_reason(self):
        """Why the local wake listener is not armed while asleep, or None."""
        if self.local_fault:
            return "local_fault"
        if self.robot_unavailable is not None:
            return self.robot_wait_reason or "robot_unavailable"
        if self.runtime.snapshot.state == State.ASLEEP and not self._microphone_fresh(2.0):
            return "robot_microphone_unavailable"
        return None

    def enter_robot_unavailable(self, reason):
        """The robot stayed unreachable past its grace: a disconnected state.

        Cloud work closes (a normal sleep, not a cloud fault), motor writes stay
        off and the wake listener pauses: there is no robot microphone to trust
        and no speaker to answer through. The status socket stays up and the
        health service keeps polling. Identity/ownership failures stay fatal.
        """
        if self._closed:
            return
        first = self.robot_unavailable is None
        self.robot_unavailable = reason
        self.robot_wait_reason = "robot_unreachable"
        self.health_fault = "robot_unavailable"
        if self.motion.enabled:
            self.motion.enabled = False
            if self.motion_fault is None:
                self.motion_fault = "robot_unavailable"
        self.motion.hold_body()
        self._allow_rollover = False
        self._deferred_sleep = False
        self.wake.set_listening(False)
        if first:
            self.robot_unavailable_since = self.clock()
            self._clear_input()
            if self.embodied is not None:
                self.embodied.stop("robot_unavailable")
            if self.runtime.snapshot.desired_awake:
                self.motion.body.before = None  # nobody has told her to sleep, so once it is back she is held as she is
            self.runtime.sleep()
            self.last_notice = "robot_unavailable; cloud_closed; motion_off; wake_paused"

    def robot_returned(self):
        """After a verified health read: re-arm asleep, or say what is missing."""
        if self.robot_unavailable is None:
            return None
        if not self._microphone_fresh():
            why = "robot_microphone_unavailable"
        elif getattr(self.audio, "clear_pending", False):
            why = "robot_speaker_clear_pending"
        elif (self.runtime.snapshot.state != State.ASLEEP or not self.runtime.snapshot.resources_closed):
            why = "cloud_closing"
        else:
            why = None
        if why is not None:
            self.robot_wait_reason = why
            return why
        self.robot_unavailable = self.robot_unavailable_since = self.robot_wait_reason = None
        self.health_fault = None
        self.wake.set_listening(not self.local_fault)
        self.last_notice = ("robot_returned; wake_rearmed" +
                            ("; motion_recovery_pending" if self.motion_recovery is not None
                             and not self.motion.enabled else ""))
        return None

    def microphone_stall(self, stalled_since, now):
        """AudioBridge stall verdict with --robot-outage wait: fail, tolerate or wait.

        A stall is tolerated only while the robot is known unreachable. If the
        robot verifies healthy after the stall began, the local media path is
        broken and the host stops, as before.
        """
        if self.robot_unavailable is not None or self.health_fault is not None:
            return "tolerate"
        verified = self.health_verified_at
        if verified is not None and verified > stalled_since + 1:
            return "fail"
        return "wait" if now - stalled_since < 10 else "fail"

    def speaker_clear_deferrable(self, exc):
        """A robot speaker-queue clear that could not reach an unreachable robot.

        Deferred (retried before the wake listener re-arms) only for transport
        errors while robot health is failing; a refusal stays fatal.
        """
        return (isinstance(exc, (OSError, TimeoutError, http.client.HTTPException))
                and (self.robot_unavailable is not None or self.health_fault is not None))

    def fail_media(self, service):
        """Latch voice off while retaining the sole writer and operator controls."""
        self.local_fault = f"{service}_unavailable_restart_required"
        self.last_notice = self.local_fault
        self._allow_rollover = False
        self.runtime.fail(self.runtime.snapshot.scope, self.local_fault)
        self._clear_input()
        if self.coordination is not None:
            self.coordination.event('fault', reason=self.local_fault)

    def fail_local(self, reason):
        """A fatal local failure needs explicit host restart, not retry."""
        self.local_fault = reason
        self.motion.enabled = False
        self._allow_rollover = False
        self.runtime.fail(self.runtime.snapshot.scope, reason)
        self.motion.hold_body()
        self._clear_input()

    def _says_good_night(self):
        """Whether she is still to be heard after somebody has sent her to bed."""
        since = self.clock() - self._sent_to_bed
        if since < GOOD_NIGHT_S and (self.outputs.speech_audible or self.outputs.speech_pending):
            return True
        return since < WHOLE_S and (night := getattr(self.provider, "good_night", None)) is not None and night()

    async def _maintain(self):
        try:
            while True:
                if self.hats is not None and not self._deferred_sleep:
                    self.hats.forget_sleep()
                if self._deferred_sleep and self.hats is not None and (waits := self.hats.holds_back()) is not False:
                    self._deferred_sleep, self._allow_rollover = waits is not None, waits is None  # None: the talk goes on after all
                    self._sent_to_bed = -math.inf  # and "hold still" while the hat comes off keeps nobody up
                elif self._deferred_sleep and self.clock() - self._sent_to_bed < WHOLE_S and (up := getattr(self.provider, "wanted_up", None)) is not None and up():
                    self._deferred_sleep, self._allow_rollover = False, True
                elif self._deferred_sleep and not self._says_good_night():
                    self._deferred_sleep = False
                    self._end_history('sleep')
                    self._clear_input()
                    if self.embodied is not None:
                        self.embodied.stop("sleep")
                    self.runtime.sleep()
                if self.embodied is not None:
                    self.embodied.tick()
                snap = self.runtime.snapshot
                if events := getattr(self.motion, "movements", None):
                    events.deliver(self.clock(), self.provider, snap.scope.epoch, self.motion_fault)
                if self.behavior is not None:
                    self.behavior.tick()
                    for ident, (scope, expiry) in tuple(self._behavior_ends.items()):
                        if not self.runtime.is_current(scope) or self.clock() >= expiry:
                            self._behavior_ends.pop(ident)
                        elif (not self.outputs.speech_pending and not self.outputs.speech_audible
                              and self.provider is not None and self.provider.queued_audio_seconds == 0):
                            self.behavior.opportunity("end", ident, ttl=1.2)
                            self._behavior_ends.pop(ident)
                    if (self.sound_player is not None and self.behavior.distress_at is not None
                            and self.behavior.distress_at != self._distress_seen):
                        self.sound_player.note_distress(self.behavior.distress_at)
                        self._distress_seen = self.behavior.distress_at
                    context = self.behavior.context()
                    if (self.behavior.mode == "on" and self.behavior.semantic_seen
                            and snap.state == State.ENGAGED
                            and (snap.scope.epoch, context) != self._behavior_context and self.provider is not None):
                        if getattr(self.provider, '_situation', None) is not None or self.provider.enqueue_behavior(context, scope=snap.scope, expires_at=self.clock()+5):
                            self._behavior_context = (snap.scope.epoch, context)
                if snap.state != self._last_state:
                    if snap.state in (State.ASLEEP, State.CLOSING, State.FAULT):
                        self._behavior_context = None
                        self._behavior_pcm.clear()
                    if snap.state == State.ASLEEP:
                        self.wake.set_listening(not self.local_fault and self.robot_unavailable is None)
                    elif snap.state != State.OPENING:
                        self.wake.set_listening(False)
                    if snap.state in (State.ASLEEP, State.FAULT, State.CLOSING):
                        self._clear_input()
                    self._last_state = snap.state
                if snap.state == State.ENGAGED and self.provider is not None:
                    if self._opening_epoch == snap.scope.epoch:
                        retained = self.wake.take_audio()
                        self._opening_epoch = None
                        # A capture callback can run just before this first tick.
                        incomplete = self.wake.retention_overflow
                        existing = () if incomplete else tuple(self._pending_audio)
                        self._pending_audio.clear()
                        self._pending_bytes = 0
                        for item in retained:
                            self._append_input(AudioObservation(item.sequence, item.pcm, item.captured_at,
                                                               self.clock(), "receipt_estimate"))
                        last = retained[-1].sequence if retained else -1
                        for item in existing:
                            if item.sequence > last:
                                self._append_input(item)
                        if incomplete:
                            self.last_notice = "opening_audio_incomplete_please_repeat"
                            self.provider.enqueue_context("The opening microphone buffer was incomplete. Briefly ask the person to repeat their request.")
                        elif self._greeting_epoch == snap.scope.epoch:
                            self.provider.request_greeting(self._pending_audio)
                        self._greeting_epoch = None
                        if self._rollover_notice:
                            if not getattr(self.provider, '_situation', None) and not getattr(self.provider, 'resumed', False):
                                self.provider.enqueue_context("A fresh connection is ready. Earlier conversation context was not replayed; do not pretend to remember it.")
                            self._rollover_notice = False
                    while not self._history_hold and self._pending_audio and self.provider.try_offer_audio(self._pending_audio[0]):
                        self._pending_bytes -= len(self._pending_audio.popleft().pcm)
                elif (snap.state == State.FAULT and snap.resources_closed and not self.local_fault
                      and snap.fault is not None
                      and snap.fault == getattr(self.provider, "recoverable_fault", None)):
                    # The failed owner is fully closed. Re-arm local wake via
                    # sleep; the existing output watcher winds down only an
                    # enabled body. Do not replay a revoked tool or open cloud.
                    self.last_cloud_fault = snap.fault
                    self._allow_rollover = False
                    self.last_notice = "cloud_session_closed; local_sleep_rearmed"
                    self.runtime.sleep()
                elif (snap.state == State.FAULT and snap.resources_closed and self._allow_rollover
                      and self.provider is not None and self.provider.rollover_requested):
                    now = self.clock()
                    while self._rollovers and now - self._rollovers[0] > 60:
                        self._rollovers.popleft()
                    if len(self._rollovers) < 3:
                        continuation = getattr(self.provider, 'take_continuation', lambda: None)()
                        receipt = self._request_wake(continuation=continuation)
                        if receipt["accepted"]:
                            self._rollovers.append(now)
                            self._rollover_notice = True
                    else:
                        self._allow_rollover = False
                        self.last_notice = "rollover_limit_manual_wake_required"
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.fail_local(f"host_failed:{type(exc).__name__}")
            raise

    async def close(self):
        self._closed = True
        # Withdraw output authority before awaiting persistence or HTTP-client
        # cleanup. Shutdown must also win an independently requested handoff.
        self.runtime.sleep()
        self._end_history('shutdown')
        if self._history_task is not None:
            self._history_task.cancel()
            await asyncio.gather(self._history_task, return_exceptions=True)
        for task in self._history_selections.values():
            task.cancel()
        if self._history_selections:
            await asyncio.gather(*self._history_selections.values(), return_exceptions=True)
        if self.history_selector is not None:
            await self.history_selector.close()
            await self.history_selector.client.close()
        if self._history_end_tasks:
            await asyncio.gather(*self._history_end_tasks, return_exceptions=True)
        if self.coordination is not None:
            await self.coordination.close()
        self._allow_rollover = False
        self.audio.capture_listener = None
        self._clear_input()
        if self._maintenance is not None:
            self._maintenance.cancel()
            await asyncio.gather(self._maintenance, return_exceptions=True)
        if self.behavior is not None:
            await self.behavior.close()
        if self.embodied is not None:
            await self.embodied.close()
        results = await asyncio.gather(self.runtime.aclose(), self.wake.close(),
                                       return_exceptions=True)
        # Supervisor invalidation requests the player barrier synchronously.
        # Always join it even when another cleanup component failed.
        await self.audio.finish_flush()
        for result in results:
            if isinstance(result, BaseException):
                raise result
        if not self.runtime.snapshot.resources_closed or self.wake.status()["worker_pending"]:
            raise RuntimeError("Host closure remains unconfirmed; ownership retained")

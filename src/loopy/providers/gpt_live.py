"""GPT-Live voice and vision for Play. Local observations authorize every effect."""
import asyncio
import json
import re
from collections import deque
from dataclasses import dataclass, field, replace
from uuid import uuid4

import numpy as np

from loopy.contracts.spoken_motion import revise_movement
from loopy.prompts.play import play_instructions
from loopy.prompts.texts import GREETING
from loopy.providers.gemini_contracts import ProviderFault, SessionRollover
from loopy.providers.gemini_runtime import GeminiProvider, _Call
from loopy.providers.gpt_context import (
    APPEND_BYTES,
    encode,
    evidence_parts,
    memory_update,
    notebook,
    saved_report,
    saved_selection,
    sensor_report,
)
from loopy.providers.gpt_intent import (
    corrected_turn,
    directional_turn,
    guarded,
    local_request,
    paired_speech,
    programmer_feedback,
    saved_correction,
    screen_look,
)
from loopy.providers.rollups import RollupChange
from loopy.runtime.runtime import Receipt, Scope, Source

_FADE = np.linspace(0, 1, 320, dtype=np.float32)


def _quiet_frame(pcm):
    """A whole quiet 20 ms capture packet, well below the voice gate."""
    if len(pcm) != 640:
        return False
    samples = np.frombuffer(pcm, '<i2').astype(np.float32)
    return np.max(np.abs(samples)) < 820 and np.mean(samples * samples) < 164**2


def memory_receipt(outcome):
    """Keep the operation status and complete matches within the append budget."""
    summary = {key: outcome[key] for key in ("operation", "status", "accepted", "committed")
               if key in outcome}
    if "matches" in outcome:
        summary.update(coverage="Selected local records only", matches=[], truncated=bool(outcome.get("truncated")))
        for match in outcome["matches"]:
            text = match.get("text")
            if not text or match.get("content_truncated"):
                summary["truncated"] = True
                continue
            summary["matches"].append(saved_report(match))
            if len(encode(summary).encode()) > APPEND_BYTES:
                summary["matches"].pop()
                summary["truncated"] = True
    return encode(summary)


@dataclass(frozen=True)
class GPTConfig:
    model: str = "gpt-live-1.2"
    eagerness: str = "high"
    camera_enabled: bool = True
    motion_available: bool = True
    tracking: bool = False
    gemma_body: bool = False
    conversational_body: bool = False
    er_looks: bool = False
    recorded_moves: bool = False
    voice = "marin"
    search = er_gestures = False
    setup_timeout = 30
    max_tools = 8
    max_task_contexts = max_call_ids = 1024
    max_context = 32
    max_context_bytes = 16000
    input_queue_seconds = 2
    audio_queue_seconds = 3
    # The observation hub can publish at 1 Hz. Scheduling jitter on one
    # capture must not repeatedly interrupt speech with a vision withdrawal.
    camera_max_age = 3


def history_messages(manifest, situation=None, *, include_memory=False):
    result = deque()
    blocks = manifest.blocks if manifest is not None else ()
    if situation:
        state = situation.data()
        obligations = [{"purpose": a["purpose"][:180], "status": a["status"]}
                       for a in state.get("activities", ()) if a["status"] in ("active", "waiting")]
        saved = saved_selection(state.get("memory", {})) if include_memory else []
        if obligations or saved:
            facts = json.dumps({"source": "current local records", "open_activities": obligations[-4:],
                                "selected_saved_reports": saved}, ensure_ascii=False)
            result.append(dict(type="message", role="user", content=[dict(type="input_text", text=facts)]))
    size = len(json.dumps(list(result), ensure_ascii=False).encode())
    omitted = False
    for block in reversed(blocks):
        messages = []
        for turn in block["turns"]:
            role = "assistant" if turn["role"] == "model" else "user"
            text = "\n".join(p.get("text", "[historical media unavailable]") for p in turn["parts"])
            messages.append(dict(type="message", role=role, content=[dict(
                type="output_text" if role == "assistant" else "input_text", text=text)]))
        # UTF-8 byte bound is conservative for byte-pair encodings. Keep intact blocks.
        cost = len(json.dumps(messages, ensure_ascii=False).encode())
        if size + cost > 8192 or len(result) + len(messages) > 128:
            omitted = True
            break
        result.extendleft(reversed(messages))
        size += cost
    return list(result), omitted


@dataclass
class Caption:
    scope: Scope
    ident: str
    start: int
    end: int
    at: float
    text: str = ""
    truncated: bool = False
    reserved_turn: str | None = None
    settled: asyncio.Event = field(default_factory=asyncio.Event)
    intervals: list[tuple[int, int]] = field(default_factory=list)


def _incidental_voice(speakers, text):
    """Distinguish a short, separate noise label from overlapping voices.

    Only a single bounded body instruction can use this exception. Speaker
    identity, memory, research, sleep, and persistent holds never use it.
    """
    request = local_request(text)
    if (not request or request[0] != 'direct_body' or request[1].get('purpose') != 'request'
            or request[1].get('hold_across_interruptions') or speakers.identities):
        return False
    if len(speakers.spans) != 2:
        return False
    a, b = sorted(speakers.spans, key=lambda span: span.start)
    short, long = sorted((a.end - a.start, b.end - b.start))
    return a.end <= b.start and short <= .25 and long >= max(.6, 3 * short)


class GPTLiveProvider(GeminiProvider):
    """Share host admission, PCM drain and continuity contracts with the Live adapters."""
    history_images = False
    movement_updates = True

    def __init__(self, *args, face=lambda: None, mark=None, task_status=lambda _: None,
                 history_required=lambda: False, body_context=None, coordination_ready=lambda: True,
                 memstore=None, reader=None, research_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.face, self.mark = face, mark
        self.task_status = task_status
        self.body_context = body_context
        self.coordination_ready = coordination_ready
        self._awaiting_coordination = None
        self._orientation_pending = {}
        self._orientation_sent = {}
        self._last_sensor_candidate = None
        self._known_reports = []
        self._pending_save = self._last_save = None
        self._next_sensors = self._next_notebook = 0.
        self.history_required = history_required
        self.memstore = memstore
        self.reader = reader if self.config.camera_enabled else None
        self.research_enabled = research_enabled
        self._lookups = {}
        self._rollup_confirmation = None
        self._reading_until = 0.
        self.media_status = dict(memstore_configured=memstore is not None, text_reader=self.reader is not None)
        self.captions = {}
        self.settled_end = {}
        self.hints = {}
        self.acknowledged_hints = set()
        self.receipts = deque(maxlen=32)
        self.seen = set()
        self.acks = {}
        self.tail = b""
        self.tail_sequence = 0
        self._quiet_run = 0
        self._quiet_compacted = 0
        self._correction_end_ms = None
        self._reply_finished = False
        self.last_motion = None
        self.last_directive = None
        self.last_task = None
        self.camera_live = None
        self._next_stats = 0.0
        self._started_at = None
        self._last_remote_voice = -float("inf")
        self._last_sent_voice = -float("inf")
        self._camera_stale_since = None

    @property
    def capabilities(self):
        return replace(super().capabilities, search=False, sounds=False, mind_vendor="OpenAI")

    @property
    def replacement_ready(self):
        return super().replacement_ready and not self.captions and not self.tail

    @property
    def reconstruction_requested(self):
        return False

    async def open(self):
        try:
            await super().open()
        except (ProviderFault, TimeoutError, OSError) as exc:
            stage = getattr(self._ws, "stage", "opening")
            reason = str(exc) if isinstance(exc, ProviderFault) else type(exc).__name__
            self.transport_diagnostics.append(dict(stage=stage, reason=reason))
            self.recoverable_fault = f"gpt_open_failed:{stage}:{reason}"
            self.supervisor.fail(self.supervisor.snapshot.scope, self.recoverable_fault)
            raise

    async def _open(self):
        self._provider_epoch = self.supervisor.snapshot.scope.epoch
        self.history_timings["open_started_at"] = self.clock()
        if self.history_loader:
            loaded = await self.history_loader()
            if loaded:
                self._history, self._history_valid = loaded
            elif self._history is not None or self.history_required():
                raise ProviderFault("history_rebuild_unavailable")
        names = {t["name"] for t in self._extra_tools}
        if not self.research_enabled:
            names.discard("background_task")
        instructions = play_instructions(self.config, names, memstore=self.memstore is not None,
                                         workspace=bool(self.memstore and self.memstore.workspace_available),
                                         reading=self.reader is not None)
        self._orientation_baseline = None
        initial = self._situation() if self._situation else None
        self._memory_enabled = "remember" in names
        if initial and self._memory_enabled:
            self._known_reports = saved_selection(initial.data().get("memory", {}))
        history, omitted = history_messages(self._history, initial, include_memory="remember" in names)
        if omitted:
            instructions += " Earlier exchanges were omitted from the available history."
        session = dict(model=self.config.model, audio={"output": {"voice": "marin"}},
                       speech_eagerness=self.config.eagerness, store=False,
                       delegation={"type": "client", "acknowledgement_delay_ms": 800},
                       input=history, instructions=instructions)
        self._ws = await self._open_transport()
        self._check_history()
        self.history_timings["hydration_started_at"] = self.clock()
        active = await self._ws.start(session, self._pull,
                                      self._snapshot if self.config.camera_enabled else None, self._frame)
        self.history_timings["setup_complete_at"] = self.clock()
        delegation = active.get("delegation") or {}
        if (active.get("model") != session["model"] or active.get("speech_eagerness") != self.config.eagerness
                or active.get("audio", {}).get("output", {}).get("voice") != "marin"
                or delegation.get("type") != "client" or delegation.get("acknowledgement_delay_ms", 800) != 800
                or active.get("store") is True):
            raise ProviderFault("gpt_session_settings_mismatch")
        self._check_history()
        self._started_at = self.clock()
        self._ready = True

    def _check_history(self):
        if self._context_refresh_requested or (self._history_valid and not self._history_valid()):
            raise ProviderFault("gpt_history_invalidated")

    def _current(self):
        return (self.ready and self._history_activation.is_set() and not self.rollover_requested
                and self._provider_epoch == self.supervisor.snapshot.scope.epoch
                and self.supervisor.is_current(self.supervisor.snapshot.scope))

    def _snapshot(self):
        return self.observations.video_snapshot(max_age=self.config.camera_max_age) if self._current() else None

    def _frame(self, frame):
        self.media_status["camera_source_size"] = frame.source_size
        self.metrics["video_frames"] += 1
        self._source("delivered_frame", frame=frame, data=frame.jpeg, mime_type="image/jpeg")

    def _pull(self, size):
        if not self._current():
            return b""
        # Unlike a WebSocket, a paced WebRTC track cannot drain pre-roll any
        # faster than the microphone produces it. Recover time inside sustained
        # quiet using overlap-add, preserving the edges on either side of speech.
        # Every packet still passes the FIFO and sequence accounting below.
        data = self._read_pcm(size)
        if size == 640 and _quiet_frame(data):
            self._quiet_run += 1
            if (self._quiet_run > 3 and not self.tail and self._input_bytes >= 5120
                    and len(self._input) >= 4 and all(
                        self._input[i].sequence == self.tail_sequence + i + 1 and _quiet_frame(self._input[i].pcm)
                        for i in range(4))):
                follow = self._read_pcm(size)
                data = ((1 - _FADE) * np.frombuffer(data, '<i2')
                        + _FADE * np.frombuffer(follow, '<i2')).round().astype('<i2').tobytes()
                self._quiet_compacted += 1
        else:
            self._quiet_run = 0
        if data and self._voiced(data):
            self._last_sent_voice = self.clock()
        return data

    def _read_pcm(self, size):
        data = bytearray()
        while len(data) < size and (self.tail or self._input):
            if not self.tail:
                item = self._input.popleft()
                self.tail, self.tail_sequence = item.pcm, item.sequence
            count = min(len(self.tail), size - len(data))
            data.extend(self.tail[:count])
            self.tail = self.tail[count:]
            self._input_bytes -= count
            if not self.tail:
                if self.last_audio_sequence_sent and self.tail_sequence != self.last_audio_sequence_sent + 1:
                    self.metrics["mic_sequence_gaps"] = self.metrics.get("mic_sequence_gaps", 0) + 1
                self.last_audio_sequence_sent = self.tail_sequence
        return bytes(data)

    def interrupt(self):
        if not self._current():
            return Receipt(False, "not_current", self.supervisor.snapshot.scope)
        receipt = self.supervisor.interrupt()
        if receipt.accepted:
            self.rollover_requested = True
            self._revoke_pcm()
            self._observe("interrupted")
        return receipt

    def request_context_refresh(self):
        self._last_save = self._pending_save = None
        self._known_reports.clear()
        super().request_context_refresh()
        if self.ready and not self.rollover_requested:
            self.interrupt()

    def _workers(self):
        return (("gpt-events", self._events), ("gpt-incoming-media", self._audio),
                ("gpt-playback", self._drain_pcm), ("gpt-local-updates", self._updates))

    async def run(self):
        try:
            await super().run()
        except ProviderFault:
            failure = getattr(self._ws, "failure", None)
            if failure and not self._closing and not self.rollover_requested:
                self._abort(failure, recoverable=True)
            raise

    async def _audio(self):
        async for pcm in self._ws.audio():
            if self._current() and self._correction_end_ms is None:
                # WebRTC carries silence outside replies. Admit natural phrase pauses.
                if np.max(np.abs(np.frombuffer(pcm, "<i2").astype(np.int32)), initial=0) > 16:
                    self._last_remote_voice = self.clock()
                    if self.interaction_status == "IDLE":
                        self.interaction_status = "IN_PROGRESS"
                        self.supervisor.note_speaking(self.supervisor.snapshot.scope, Source.PRIMARY, True)
                if self.clock() - self._last_remote_voice < .25:
                    self._queue_pcm(pcm, self.supervisor.snapshot.scope)
                    self.metrics["audio_received_bytes"] += len(pcm)

    async def _admit_pcm(self, packet):
        # A simultaneous request can receive the whole word before the input
        # caption settles. Buffer its first packet in the normal revocable
        # queue. Wait only for the text boundary, never for movement or a
        # sensor threshold. Ordinary speech and ongoing replies go straight out.
        cap = self.captions.get("user")
        if (cap and cap.reserved_turn == packet.utterance and self._admitted_utterance != packet.utterance
                and paired_speech(cap.text)):
            start = self.clock()
            try:
                await asyncio.wait_for(cap.settled.wait(), 1.25)
            except TimeoutError:
                pass
            self.metrics["paired_speech_wait_s"] = round(self.clock() - start, 3)
            if not self._current() or not self.supervisor.permits(packet.effect):
                return False
        return await super()._admit_pcm(packet)

    def _append(self, kind, content, delegation=None, provenance=None):
        if provenance and len(self.acks) >= self.config.max_task_contexts:
            raise ProviderFault("gpt_ack_capacity")
        ident = uuid4().hex
        self._ws.send_event(dict(type=f"session.{kind}.append", event_id=ident,
                                 delegation_id=delegation, content=content))
        if provenance:
            self.acks[ident] = provenance
        return ident

    def offer_movement(self, event, expiry):
        """Silent, correlated writer events. No synthesized speech or gesture callback."""
        return self.enqueue_context(encode(event), response=False, expires_at=expiry,
                                    provenance="movement:" + event["phase"])

    def _orient(self, key, text, now, baseline=None):
        stamp = (text, baseline.revision if baseline else None)
        if self._orientation_sent.get(key) == stamp or len(text.encode()) > APPEND_BYTES:
            return
        if any(item[0] == key for item in self._orientation_pending.values()):
            return
        ident = self._append("thinking", text)
        self._orientation_pending[ident] = (key, stamp, baseline, now)
        self.media_status["orientation_sent"] = self.media_status.get("orientation_sent", 0) + 1

    def _orientation_result(self, ident, acknowledged):
        pending = self._orientation_pending.pop(ident, None)
        if pending is None:
            return False
        key, stamp, baseline, sent_at = pending
        field = "orientation_acknowledged" if acknowledged else "orientation_failed"
        self.media_status[field] = self.media_status.get(field, 0) + 1
        if acknowledged and not self._context_refresh_requested:
            self._orientation_sent[key] = stamp
            if key == "memory":
                self._known_reports.extend(json.loads(stamp[0])["newly_available_saved_reports"])
                self._known_reports = self._known_reports[-12:]
            if baseline is not None:
                self._orientation_baseline = baseline
            self._observe("context_ack", provenance="orientation:" + key)
        return True

    def _sync_orientation(self, now):
        if self._context_refresh_requested or getattr(self._ws, "congested", False):
            return
        for ident, (_, _, _, sent_at) in tuple(self._orientation_pending.items()):
            if now - sent_at > 8:
                self._orientation_result(ident, False)
        if self.body_context and now >= self._next_sensors:
            self._next_sensors = now + .75
            diarization = self.observations.diarization
            voices = diarization.recent() if diarization and not getattr(self.outputs, "speech_audible", False) else None
            controls = self.body_context(now)
            text = sensor_report(controls, voices)
            previous = self._orientation_sent.get("sensors")
            # Immediately withdraw a lost target or acknowledge a new one.
            # Brief face/voice flicker doesn't merit another Live update.
            if (not previous or self._last_sensor_candidate == text
                    or json.loads(previous[0])["local"].get("target") != json.loads(text)["local"].get("target")):
                self._orient("sensors", text, now)
            self._last_sensor_candidate = text
        if self._situation and now >= self._next_notebook:
            self._next_notebook = now + 1.5
            view = self._situation()
            if self._memory_enabled:
                saved = saved_selection(view.data().get("memory", {}))
                if update := memory_update(saved, self._known_reports):
                    self._orient("memory", update, now)
            text, snapshot = notebook(view)
            if snapshot.data()["occupation"] or "notebook" in self._orientation_sent:
                self._orient("notebook", text, now, snapshot)

    async def _events(self):
        while self.ready:
            value = await self._ws.recv()
            if not self._current():
                continue
            kind = value["type"]
            if kind == "session.closed":
                self._abort("gpt_session_closed", recoverable=True)
            if kind == "error":
                event = value.get("error", {}).get("client_event_id")
                if self._orientation_result(event, False):
                    continue
                provenance = self.acks.pop(event, None)
                if not provenance:
                    raise ProviderFault("gpt_session_event_rejected")
                self.context_deliveries[provenance] = "rejected"
            elif kind.endswith(".appended"):
                if self._orientation_result(value.get("client_event_id"), True):
                    continue
                provenance = self.acks.pop(value.get("client_event_id"), None)
                if provenance:
                    self.context_deliveries[provenance] = "acknowledged"
                    if provenance.startswith("movement:"):
                        self.media_status["movement_acks"] = self.media_status.get("movement_acks", 0) + 1
                    self._observe("context_ack", provenance=provenance)
            elif kind in ("session.input_transcript.delta", "session.output_transcript.delta",
                          "session.delegation.created"):
                ident = value["event_id"]
                if ident in self.seen:
                    continue
                if len(self.seen) >= 16384:
                    self._rollover("gpt_session_ledger_full")
                self.seen.add(ident)
                if kind == "session.delegation.created":
                    hint = value["delegation"]
                    if hint["target"] == "client" and hint["id"] not in self.acknowledged_hints:
                        self.acknowledged_hints.add(hint["id"])
                        self._append("thinking", "", hint["id"])
                        self.hints[hint["id"]] = (value["offset_ms"], self.clock()+2)
                        self._match()
                else:
                    self._delta("user" if ".input_" in kind else "model", value)

    def _delta(self, role, value):
        scope = self.supervisor.snapshot.scope
        # Event IDs identify packets. The ordered media interval also fences
        # a reissued caption after its original command has already settled.
        if value["end_ms"] <= self.settled_end.get(role, -1):
            self.metrics["late_transcript_deltas"] = self.metrics.get("late_transcript_deltas", 0) + 1
            return
        if role == "model" and self._correction_end_ms is not None:
            if value["start_ms"] < self._correction_end_ms:
                return
            self._correction_end_ms = None
        cap = self.captions.get(role)
        if cap is None:
            if role == "user":
                self._user_number += 1
                self._decided_user = None
                ident = f"{scope.epoch}:{scope.revision}:u:{self._user_number}"
                self._user_utterance = ident
                # A delayed acknowledgement during this utterance must not
                # turn speech already in progress into a valid confirmation.
                if self._rollup_confirmation:
                    _, previous, _, key, _ = self._rollup_confirmation
                    if self._user_number != previous + 1 or self.context_deliveries.get(key) != "acknowledged":
                        self._rollup_confirmation = None
                # New speech withdraws the opportunity to answer. A write
                # already handed off may finish, but must never be replayed.
                for task, name in self._lookups.items():
                    if name not in ("memstore_record", "rollup_change"):
                        task.cancel()
            else:
                ident = f"{scope.epoch}:{scope.revision}:a:{self._utterance_number}"
            cap = self.captions[role] = Caption(scope, ident, value["start_ms"], value["end_ms"], self.clock())
        cap.at, cap.end = self.clock(), max(cap.end, value["end_ms"])
        cap.start = min(cap.start, value["start_ms"])
        cap.intervals.append((value["start_ms"], value["end_ms"]))
        text = cap.text + value["delta"]
        cap.truncated |= len(text) > 8192
        cap.text = text[:8192]
        self._source("transcript_delta", role=role, text=value["delta"], utterance=cap.ident,
                     start_ms=value["start_ms"], end_ms=value["end_ms"])
        if role == "user":
            if self._on_text:
                self._on_text("user", value["delta"])
            # Reserve the automatic yes accent during provisional recognition.
            # Settlement still gates the deliberate directive, including late negation.
            self._reserve_accent(cap, self._request(cap.text))
        if role == "model" and self.playback_words:
            self.playback_words(cap.ident, cap.text)
        self._publish(role, cap, provisional=True)

    def _request(self, text, *, face=None):
        if corrected := saved_correction(text):
            if self._last_save and self.clock() - self._last_save[1] < 120:
                return "correct_memory", {"record_id": self._last_save[0], "correction": corrected}
            return None
        if self.last_directive and self.clock() - self.last_directive[1] < 25 and not guarded(text):
            if revised := revise_movement(text, self.last_directive[0]):
                return "direct_body", revised
        return local_request(text, face=face, recorded_moves=self.config.recorded_moves,
                             recent_reading=self._reading_until > self.clock())

    def _reserve_accent(self, cap, request):
        if cap.reserved_turn or not request or request[0] != "direct_body":
            return
        gesture = re.search(r"\b(nod|shake)\b", request[1]["instruction"], re.I)
        if not gesture:
            return
        # A previous reply can still be waiting for its quiet interval
        # when the next command arrives. Its audio cannot answer that
        # command. Reserve the next reply even before this one settles.
        number = self._utterance_number
        previous = self.captions.get("model")
        if previous is not None and previous.end <= cap.start:
            number += 1
        cap.reserved_turn = f"{cap.scope.epoch}:{cap.scope.revision}:a:{number}"
        if self.mark:
            self.mark(cap.reserved_turn, 0, gesture[1].lower())

    def enqueue_context(self, text, **options):
        if not isinstance(text, str):
            return False
        if options.get("provenance", "").startswith("memory_receipt:"):
            try:
                outcome = json.loads(text)
            except ValueError:
                outcome = None
            if isinstance(outcome, dict) and "operation" in outcome:
                if (self._pending_save and outcome["operation"] == "memory_add"
                        and self._pending_save == outcome.get("request_id")
                        and options["provenance"] == "memory_receipt:" + self._pending_save):
                    self._pending_save = None
                    record = outcome.get("record") or {}
                    if (outcome.get("committed") is True and outcome.get("status") == "committed"
                            and isinstance(record.get("id"), str) and record["id"]):
                        self._last_save = (record["id"], self.clock())
                text = memory_receipt(outcome)
        if len(text.encode()) > APPEND_BYTES:
            if (len(text.encode()) > self.config.max_context_bytes
                    or not options.get("provenance", "").startswith(("activity:", "cognition:", "development:"))
                    or not evidence_parts(text)):
                return False
        accepted = super().enqueue_context(text, **options)
        if accepted:
            self._observe("context_enqueued", provenance=options.get("provenance", "host"),
                          expires_at=options.get("expires_at"))
        return accepted

    def _publish(self, role, cap, *, provisional, claimed=False, status="complete"):
        fields = dict(text=cap.text, event_utterance=cap.ident, provisional=provisional,
                      start_ms=cap.start, end_ms=cap.end,
                      status="truncated" if cap.truncated else status)
        if role == "user":
            self._observe("user_text", user_id=self._user_number, user_utterance=cap.ident,
                          body_claimed=claimed, **fields)
        else:
            self._observe("assistant_text", holding=False, **fields)

    def _settle(self, role, cap):
        del self.captions[role]
        cap.settled.set()
        self.settled_end[role] = cap.end
        self._source("transcript_final", role=role, utterance=cap.ident,
                     status="truncated" if cap.truncated else "complete")
        if role == "model":
            self._publish(role, cap, provisional=False)
            if self._on_text:
                self._on_text("assistant", cap.text)
            self._observe("turn_end", event_utterance=cap.ident)
            self._utterance_number += 1
            self._reply_finished = True
            return
        face = self.face()
        if face and not 0 <= self.clock() - face.seen <= .45:
            face = None
        diarization = self.observations.diarization
        speakers = diarization.recent() if diarization is not None else None
        ambiguous = speakers and len({s.speaker for s in speakers.spans}) > 1
        if ((ambiguous and not _incidental_voice(speakers, cap.text)) or cap.truncated
                or guarded(cap.text) and not programmer_feedback(cap.text)
                and not re.fullmatch("never mind[.!?]?", cap.text.strip(), re.I)):
            self.last_directive = self.last_motion = None
            self._source("local_abstention", utterance=cap.ident,
                         reason="multiple_voices" if ambiguous else "incomplete" if cap.truncated else "guarded")
            self._publish(role, cap, provisional=False, claimed=True)
            return
        recent_turn = self.last_motion is not None and self.clock() - self.last_motion < 25
        correction = corrected_turn(cap.text, recent_turn=recent_turn)
        if correction:
            self._yield_to_correction(cap)
        request = self._request(correction or cap.text, face=face)
        revised = re.fullmatch(r"actually[, ]+(?:research|look up) (.+)", cap.text.strip(), re.I)
        if not correction and request and request[0] == "direct_body" and self.last_directive and re.match(
                r"actually[, ]+", cap.text.strip(), re.I):
            self._yield_to_correction(cap)
        # A different subject, release, refusal or failed admission ends the
        # referent. Never replay instructions, resolved faces, or old scopes.
        self.last_directive = self.last_motion = None
        if revised and self.last_task and not guarded(revised[1]):
            parsed = local_request("research " + revised[1])
            task = self.task_status(self.last_task)
            if parsed and task and type(task.get("revision")) is int:
                request = ("revise_task", {"prompt": parsed[1]["prompt"], "task_id": self.last_task,
                                           "expected_revision": task["revision"]})
        if self.last_task and re.fullmatch(r"(?:cancel (?:that|the research)|never mind)[.!?]?", cap.text.strip(), re.I):
            request = ("cancel_task", {"task_id": self.last_task})
        if screen_look(cap.text) or request and request[0] == "read_text":
            self._reading_until = self.clock() + 40
        elif request and request[0] != "direct_body":
            self._reading_until = 0.
        # A note or query may contain movement words. Never replay them
        # as a second, independently inferred command through Gemma or ER.
        self._publish(role, cap, provisional=False, claimed=bool(request))
        self._decided_user = cap.ident
        if not request or not self.supervisor.is_current(cap.scope):
            return
        if request[0] in ("background_task", "revise_task", "recall_memory") and not self.coordination_ready():
            # Chord qualifies its heartbeat for three seconds after a stall.
            # Nothing has been submitted yet. Never retry an admitted task or
            # defer a write, a cancellation, or a motor command.
            self._awaiting_coordination = (cap, request, correction, self.clock() + 4)
            self._append("thinking", encode(dict(action=request[0], status="awaiting local service")))
            return
        self._dispatch(cap, request, correction)

    def _resume_request(self, now):
        if self._awaiting_coordination is None:
            return
        cap, request, correction, deadline = self._awaiting_coordination
        if (cap.ident != self._user_utterance or not self.supervisor.is_current(cap.scope)
                or self._context_refresh_requested or self.rollover_requested):
            self._awaiting_coordination = None
            return
        if not self.coordination_ready() and now < deadline:
            return
        self._awaiting_coordination = None
        self._dispatch(cap, request, correction, expired=now >= deadline)

    def _yield_to_correction(self, cap):
        self.supervisor.interrupt()
        self._revoke_pcm()
        self._observe("interrupted")
        self.interaction_status = "IDLE"
        self._last_remote_voice = -float("inf")
        self.receipts.clear()
        self.hints.clear()
        self._correction_end_ms = cap.end
        old_reply = self.captions.pop("model", None)
        if old_reply:
            self._source("transcript_final", role="model", utterance=old_reply.ident, status="interrupted")
            self._publish("model", old_reply, provisional=False, status="interrupted")
            self._utterance_number += 1
        self._append("instructions", "Yield immediately to the correction. Do not finish the superseded reply.")
        cap.scope = self.supervisor.snapshot.scope

    def _dispatch(self, cap, request, correction, *, expired=False):
        name, args = request
        if name == "background_task":
            args["task_id"] = f"research-{cap.scope.epoch}-{self._user_number}"
        paired = bool(name == "direct_body" and args.get("movement") in ("nod", "shake")
                      and cap.reserved_turn and paired_speech(cap.text))
        if name.startswith("memstore_") or name == "read_text":
            result = self._begin_lookup(cap, name, args)
        elif expired:
            result = {"accepted": False, "reason": "coordinator_unavailable"}
        else:
            result = self._tool_result(_Call(cap.ident, name, args, cap.scope,
                                             playback_turn=cap.reserved_turn if paired else "", paired=paired))
        if name in ("direct_body", "set_body_state"):
            self._observe("body_tool_result", event_id=cap.ident, action=name,
                          result=result["result"], details=result)
        accepted = result.get("accepted", result.get("status") in ("admitted", "queued", "accepted", "released", "set"))
        if name in ("remember", "correct_memory"):
            self._last_save = None
            self._pending_save = result.get("request_id") if accepted and name == "remember" else None
        if accepted and name == "background_task":
            self.last_task = args["task_id"]
        if accepted and name == "cancel_task":
            self.last_task = None
        if accepted and name == "direct_body":
            if "movement" in args:
                self.last_directive = (dict(args), self.clock())
            self.last_motion = self.clock() if directional_turn(args["instruction"]) else None
            self._reserve_accent(cap, request)
        self._source("tool_outcome", utterance=cap.ident, name=name, response=result)
        receipt = json.dumps({"action": name, "status": result.get("status"),
                              "accepted": accepted, "result": str(result.get("result", result.get("reason", "")))[:160]})
        self.receipts.append((cap.intervals, receipt))
        if not self._match():
            self._append("thinking", receipt)
        if not accepted and (name.startswith("memstore_") or name in ("read_text", "background_task", "revise_task")):
            # Thinking alone cannot invite a reply to an unavailable lookup.
            status = result.get("status") or ("coordinator_unavailable" if expired else "unavailable")
            self._lookup_result(cap, name, dict(status=status))

    def _begin_lookup(self, cap, name, arguments):
        reading = name == "read_text"
        if reading and self.reader is None or not reading and (not self.memstore or not self._memory_enabled):
            return dict(accepted=False, status="unavailable")
        if name == "memstore_rollups" and arguments.get("action") == "confirm":
            confirmation, self._rollup_confirmation = self._rollup_confirmation, None
            if not confirmation:
                return dict(accepted=False, status="no_pending_rollup")
            scope, number, expires, key, proposal = confirmation
            if (cap.scope != scope or self._user_number != number + 1 or self.clock() >= expires
                    or self.context_deliveries.get(key) != "acknowledged"):
                return dict(accepted=False, status="rollup_confirmation_expired")
            arguments = proposal
        tag = "rollup_change" if isinstance(arguments, RollupChange) else name
        if len(self._lookups) >= 2 or tag in ("memstore_record", "rollup_change") and tag in self._lookups.values():
            return dict(accepted=False, status="busy")
        task = asyncio.create_task(self._lookup(cap, name, arguments), name=name)
        self._lookups[task] = tag
        task.add_done_callback(self._lookups.pop)
        return dict(accepted=True, status="pending")

    def _lookup_current(self, cap):
        return (self._current() and not self._context_refresh_requested
                and self._user_utterance == cap.ident and self.supervisor.is_current(cap.scope))

    async def _lookup(self, cap, name, arguments):
        def current():
            return self._lookup_current(cap)

        frame = None
        reading = name == "read_text"
        try:
            async with asyncio.timeout(6 if reading else 110):
                if reading:
                    outcome, frame = await self._read_camera(current)
                else:
                    outcome = await self.memstore.run(name, arguments, current)
        except Exception:
            # Do not put a transport exception or a remote error body on air.
            outcome = dict(status="save_unconfirmed" if name == "memstore_record" else
                           "change_unconfirmed" if isinstance(arguments, RollupChange) else "unavailable")
        if outcome is not None:
            self._lookup_result(cap, name, outcome, frame=frame)

    def _lookup_result(self, cap, name, outcome, *, frame=None):
        def current():
            return self._lookup_current(cap) and (frame is None or (
                self._snapshot() is not None and frame.fresh(self.clock(), 2.5)))

        if not current():
            return
        key = f"cognition:{cap.ident}:{name}"
        if isinstance(outcome, RollupChange):
            self._rollup_confirmation = (cap.scope, self._user_number, self.clock() + 45, key, outcome)
            outcome = dict(status="needs_confirmation", text=outcome.summary)
        self.media_status[name] = outcome["status"]
        evidence = encode(dict(kind="response_opportunity", content=dict(kind=name, **outcome)))
        accepted = self.enqueue_context(evidence, provenance=key, response=True,
                                        user_utterance=cap.ident, applicable=current,
                                        expires_at=self.clock() + (3 if name == "read_text" else 20))
        self._source("tool_outcome", utterance=cap.ident, name=name,
                     response=dict(status=outcome["status"], queued=accepted))

    async def _read_camera(self, current):
        # Sample the same native frames as Live before the H.264 pass. A
        # second frame can catch text after a head turn or a moment of blur.
        first = None
        for _ in range(2):
            frame = self.observations.video_snapshot(max_age=1.25)
            if frame is None or not current():
                return dict(status="camera_unavailable"), None
            if frame is first:
                break
            text = await asyncio.to_thread(self.reader, frame.jpeg)
            if not current() or not self._snapshot() or not frame.fresh(self.clock(), 2.5):
                return dict(status="stale_view"), None
            if text:
                return dict(status="visible_text", text=text), frame
            first = frame
            if _ == 0:
                await asyncio.sleep(.55)
        return dict(status="no_legible_text"), None

    def _match(self):
        matched = False
        for ident, pending in tuple(self.hints.items()):
            offset, expiry = pending
            if expiry <= self.clock():
                del self.hints[ident]
                continue
            matches = [receipt for intervals, receipt in self.receipts
                       if any(start <= offset <= end for start, end in intervals)]
            if len(matches) == 1:
                self._append("thinking", matches[0], ident)
                del self.hints[ident]
                matched = True
        return matched

    async def _updates(self):
        while self.ready:
            if self.rollover_requested:
                raise SessionRollover("gpt_peer_revoked")
            now = self.clock()
            if (self.interaction_status == "IN_PROGRESS" and now - self._last_remote_voice >= .6
                    and not self.queued_audio_seconds and not self.outputs.speech_pending):
                self.interaction_status = "IDLE"
                self.supervisor.note_speaking(self.supervisor.snapshot.scope, Source.PRIMARY, False)
            for role, cap in tuple(self.captions.items()):
                if role == "model" and self.interaction_status == "IN_PROGRESS":
                    continue
                # Input deltas for adjacent 200 ms spans can arrive >600 ms
                # apart. Allow unfinished clauses more time on the ordered channel.
                quiet = .6
                if role == "user":
                    if now - self._last_sent_voice < .6:
                        continue
                    if not cap.text.rstrip().endswith((".", "!", "?")):
                        quiet = 1.2
                if now - cap.at >= quiet and self._current() and self.captions.get(role) is cap:
                    self._settle(role, cap)
            if self._reply_finished and not self.captions:
                self._reply_finished = False
                self._source("interaction_idle")
            self._match()
            if self._current():
                self._resume_request(now)
                self._deliver_updates(now)
                if now >= self._next_stats and hasattr(self._ws, "media_status"):
                    self.media_status.update(await self._ws.media_status())
                    self._next_stats = now + 1
                    self.media_status["microphone_queue_bytes"] = self._input_bytes
                    self.media_status["microphone_sequence_gaps"] = self.metrics.get("mic_sequence_gaps", 0)
                    self.media_status["microphone_quiet_compacted_ms"] = self._quiet_compacted * 20
            await asyncio.sleep(.025)

    def _deliver_updates(self, now):
        if self.config.camera_enabled:
            live = self._snapshot() is not None
            if live != self.camera_live:
                self.camera_live = live
                if live and self._camera_stale_since is not None:
                    self.media_status["last_camera_stale_seconds"] = now - self._camera_stale_since
                    self._camera_stale_since = None
                if not live:
                    self._camera_stale_since = now
                    self.media_status["camera_stale_intervals"] = self.media_status.get("camera_stale_intervals", 0) + 1
                self._append("instructions", "Fresh camera input is available." if live else
                             "The camera is unavailable. Treat the earlier view as historical.")
        if self._behavior_context:
            text, scope, expires = self._behavior_context
            self._behavior_context = None
            if self.supervisor.is_current(scope) and expires > now:
                self.enqueue_context(text, provenance="behavior", response=False, expires_at=expires)
        if self._greeting and self._greeting[1] <= now:
            if not self._input_voiced and now < self._greeting[2]:
                self._append("commentary", GREETING)
            self._greeting = None
        while self._contexts:
            if getattr(self._ws, "congested", False):
                self._contexts = deque(item for item in self._contexts if self._context_current(item))
                break
            item = self._contexts.popleft()
            if not self._context_current(item):
                continue
            parts = evidence_parts(item.text)
            if not parts:
                self.context_deliveries[item.provenance] = "rejected"
                continue
            # Recheck expiry and revision once for the whole item, then send
            # without yielding. Only the final part can invite a spoken reply.
            for part in parts[:-1]:
                self._append("thinking", part)
            self._append("commentary" if item.response else "thinking", parts[-1], provenance=item.provenance)
            if not item.provenance.startswith("task_receipt:"):
                self._external_context_sent.add(item.provenance)
            self.context_deliveries[item.provenance] = "sent"
            self._observe("context_delivery", provenance=item.provenance, activity_id=item.activity_id, status="sent")
        self._sync_orientation(now)

    async def close(self):
        pending = tuple(self._lookups)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for role, cap in self.captions.items():
            self._source("transcript_final", role=role, utterance=cap.ident, status="disconnected")
            self._publish(role, cap, provisional=False, status="disconnected")
        self.captions.clear()
        self.tail = b""
        if self._started_at is not None:
            elapsed = self.clock() - self._started_at
            self.media_status.update(session_seconds=round(elapsed, 2),
                                     estimated_session_usd=round(elapsed / 60 * (.07 if self.config.camera_enabled else .05), 4))
            self._started_at = None
        await super().close()

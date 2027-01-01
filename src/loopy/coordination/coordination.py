"""Local policy leases and owned Chord process; never a second robot writer.

All physical deadlines and effect admission stay on the Python event loop.
Reliable controls are not dropped: a full queue withdraws the lease. Telemetry
is replaceable. A bounded spool records degraded intervals without blocking IO.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import fcntl
import hashlib
import inspect
import json
import logging
import math
import os
import secrets
import socket
import stat
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from jsonschema import ValidationError

from loopy.coordination.coordination_protocol import encode, read_message
from loopy.operator.sidechannel import private_directory, same_user
from loopy.paths import CHECKOUT_ROOT

CAPABILITIES = frozenset({'interaction', 'cognition', 'memory', 'autonomy'})
SOURCES = frozenset({'primary', 'embodied', 'local_behavior'})
ROOT = CHECKOUT_ROOT
LOG = logging.getLogger('loopy.coordination')
STARTS_S, LEAVES_S = 15., 2.  # so long a new process may take to make its link, and one whose link is gone to go, and as long again when it is told to


def plain(value, odd, path):
    """The same as JSON has it. What JSON has no word for, like an infinite number, becomes null, and ``odd`` gets where it was."""
    if isinstance(value, dict):
        return {str(k): plain(v, odd, f'{path}.{k}') for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v, odd, f'{path}[{i}]') for i, v in enumerate(value)]
    if value is None or isinstance(value, (str, int)) or isinstance(value, float) and math.isfinite(value):
        return value
    odd.append(path)
    return None


@dataclass(frozen=True)
class PolicyBinding:
    utterance: str
    generation: int
    version: int
    owner: str
    sources: frozenset[str]


class PolicyLease:
    """A local, deterministic gate. No awaits on the immediate body-tool path."""
    def __init__(self, *, mode='chord', promoted=(), clock=time.monotonic):
        if mode != 'chord' or set(promoted) - CAPABILITIES:
            raise ValueError('Invalid coordination configuration')
        self.mode, self.promoted, self.clock = mode, frozenset(promoted), clock
        self.generation = 0
        self.version = 0
        self.connected = False
        self.since = self.last_heartbeat = -float('inf')
        self.sources = frozenset()
        self.binding = None
        self.reason = 'not_connected'
        self.withdrawn = True
        self.on_withdraw = lambda: None

    def connect(self):
        self.withdraw('new_connection')
        self.generation += 1
        self.connected = True
        self.since = self.last_heartbeat = self.clock()
        self.version = 0
        self.sources = frozenset()
        self.withdrawn = False
        return self.generation

    def heartbeat(self):
        if self.connected and not self.withdrawn:
            # Any suspect gap restarts the full health qualification interval.
            if self.clock() - self.last_heartbeat >= .5:
                self.since = self.clock()
            self.last_heartbeat = self.clock()

    def grant(self, generation, version, sources):
        if (generation != self.generation or self.withdrawn or not self.connected
                or type(version) is not int or version <= self.version
                or not isinstance(sources, list) or any(s not in SOURCES for s in sources)):
            return False
        self.version, self.sources = version, frozenset(sources)
        return True

    def withdraw(self, reason):
        if not self.withdrawn:
            self.on_withdraw()
        self.withdrawn = True
        self.connected = False
        self.reason = reason
        self.sources = frozenset()
        if self.binding is not None:
            # Local primary takes over, but recovery cannot reclaim this utterance.
            self.binding = PolicyBinding(self.binding.utterance, 0, 0, 'degraded',
                                         frozenset({'primary'}))

    @property
    def healthy(self):
        gap = self.clock() - self.last_heartbeat
        if self.connected and gap >= 2:
            self.withdraw('heartbeat_expired')
        return (self.connected and not self.withdrawn and self.version > 0
                and gap < .5 and self.clock() - self.since >= 3)

    def begin(self, utterance):
        if self.binding is not None and self.binding.utterance == utterance:
            return self.binding
        if 'interaction' in self.promoted and self.healthy:
            binding = PolicyBinding(utterance, self.generation, self.version, 'chord', self.sources)
        else:
            binding = PolicyBinding(utterance, 0, 0, 'degraded', frozenset({'primary'}))
        self.binding = binding
        return binding

    def permits(self, source, *, utterance):
        if 'interaction' not in self.promoted:
            return True
        # Evaluating health can withdraw an expired lease. Do so before reading
        # its binding, so the first primary request after expiry also falls back.
        healthy = self.healthy
        binding = self.begin(utterance)
        if binding.owner == 'degraded':
            return source == 'primary'
        # During a short heartbeat gap, keep the already granted primary
        # responsive. Other sources wait for health to requalify. Explicit
        # withdrawals and changed source grants still win.
        return ((healthy or source == 'primary') and binding.generation == self.generation
                and source in binding.sources and source in self.sources)

    def status(self):
        healthy = self.healthy
        return {'mode': self.mode, 'promoted': sorted(self.promoted),
                'healthy': healthy, 'connected': self.connected, 'generation': self.generation,
                'policy_version': self.version, 'reason': None if healthy else self.reason,
                'owner': self.binding.owner if self.binding else 'degraded',
                'utterance': self.binding.utterance if self.binding else None}


class Coordination:
    def __init__(self, host, *, mode='chord', promoted=(), path=None, database=None,
                 model='gpt-6.2-astra', pricing=None, effort='high', speed='ultrafast',
                 credentials=None, launch=True, clock=time.monotonic):
        self.host, self.clock, self.model = host, clock, model
        self.policy = PolicyLease(mode=mode, promoted=promoted, clock=clock)
        self.policy.on_withdraw = self._withdraw_effects
        tmp = Path('/private/tmp' if sys.platform == 'darwin' else '/tmp')
        self.path = Path(path or tmp / f'loopy-{os.getuid()}' / 'coordination.sock').absolute()
        self.console_path = Path(str(self.path) + '.console')
        self.database = Path(database or Path.home() / '.local/share/loopy/coordinator/state.sqlite')
        self.launch = launch
        self.pricing = pricing
        self.effort, self.speed = effort, speed
        self._credentials = credentials or {}
        self._restart_exhausted = False
        self.boot = secrets.token_hex(16)
        self._server = self._writer = self._process = self._task = None
        self._client = None
        self._identity = None
        self._socket_lock = None
        self._closing = False
        self._seq = self._in_seq = 0
        self._control = deque()
        self._bytes = 0
        self._telemetry = {}
        self._spool = deque()
        self._spool_bytes = 0
        self._spool_sizes = deque()
        self._spool_seq = self.spool_gaps = 0
        self._pending = {}
        self._continuity_pending = {}
        self._continuity_ack = {}
        self._live_requests = {}
        self._withdrawn_revisions = {}
        self._requests = {}
        self._restarts = deque()
        self._last_start = -float('inf')
        self._unlinked_at = -float('inf')  # when this process was started, or lost its link
        self._linked = self._met = self._told = False  # whether there is a link, this process has had one, and has been told to go
        self._lost_at = None  # when the notebook went away that is not back yet
        self._said = set()
        self._last_status = -float('inf')
        self._scope = None
        self._utterance = ''
        self._primary_utterance = None
        self._memory_stale = False
        self._memory_refresh_epoch = None
        self._memory_revision = 0
        self.last_fault = None
        self.stop_requested = asyncio.Event()
        self._cognition = {}
        self._conversation = deque(maxlen=8)
        self._hydrated = False
        self._hydration_task = None
        self._provider_sources = set()
        self._memory_outcomes = {}
        self._memory_deliveries = set()
        self._media_tasks = set()
        self._cognitive_effects = set()
        self._cognitive_proposals = {}
        self._last_user_evidence = None
        self._log = None

    def _withdraw_effects(self):
        self._cognitive_proposals.clear()
        for effect in self._cognitive_effects:
            self.host.runtime.revoke_effect(effect)
        self._cognitive_effects.clear()
        if 'interaction' not in self.policy.promoted:
            return
        motion = self.host.outputs._motion
        gaze = getattr(motion, '_embodied_gaze', None)
        if gaze is not None and getattr(motion, 'tracking_object', False):
            self.host.runtime.revoke_effect(gaze[0].id)

    def current_utterance(self):
        scope = self.host.runtime.snapshot.scope
        return f'{scope.epoch}:{scope.revision}:{self._utterance}'

    def admit(self, effect, *, continuous=False):
        ok = self.policy.permits(str(effect.source), utterance=self.current_utterance())
        if ('interaction' in self.policy.promoted
                and str(effect.source) != 'primary' and self._primary_utterance == self.current_utterance()):
            ok = False
        self.event('decision', effect_id=effect.id, source=str(effect.source),
                   action=effect.value, accepted=ok, owner=self.policy.status()['owner'])
        return ok

    def receipt(self, effect, result):
        if str(effect.source) == 'primary' and result.startswith('Queued'):
            self._primary_utterance = self.current_utterance()
        self.event('receipt', effect_id=effect.id, source=str(effect.source), action=effect.value, result=result,
                   evidence='admission_only_not_physical_completion')

    def observe(self, kind, *, utterance, at, **values):
        if kind == 'pcm_receipt':
            return  # Dense media stays out of the coordination plane.
        if kind == 'provider_context_restored':
            self.note_context_sources(values.get('evidenceIds', ()))
        if kind == 'assistant_text' and self._memory_stale:
            return  # A retiring provider can still emit text from withdrawn context.
        if kind == 'user_text':
            self._utterance = values.get('user_utterance', utterance)
            self.policy.begin(self.current_utterance())
        if kind == 'assistant_text':
            values['evidenceIds'] = sorted(self._provider_sources | set(values.get('evidenceIds', [])))
        if not values.get('provisional') and kind in ('user_text', 'assistant_text'):
            self._conversation.append({'kind': kind, 'text': str(values.get('text', ''))[:1500],
                                       'status': values.get('status', 'reported'), 'at': at,
                                       'delivery': 'user report' if kind == 'user_text' else 'generated; playback not established'})
        if kind == 'context_delivery' and values.get('activity_id'):
            self.host.activities.delivery(values['activity_id'], 'offered')
        if kind in ('transport_fault', 'interrupted', 'provider_disconnected'):
            for activity in tuple(self.host.activities.items.values()):
                if activity.answer == 'offered':
                    self.host.activities.delivery(activity.id, 'delivery_unknown')
        if kind == 'provider_disconnected':
            self._provider_sources.clear()
        # Provisional transcript telemetry may coalesce; final turns are control.
        payload = {'kind': kind, 'utterance': utterance, 'at': at,
                   'conversation_epoch': self.host.runtime.snapshot.scope.epoch, **values}
        display_utterance = values.get('user_utterance', values.get('feed_utterance', utterance))
        if values.get('provisional'):
            key = 'transcript:' + kind + ':' + str(display_utterance)
            self._telemetry[key] = payload
            while len(self._telemetry) > 32:
                self._telemetry.pop(next(iter(self._telemetry)))
        else:
            key = 'transcript:' + kind + ':' + str(display_utterance)
            self._telemetry.pop(key, None)
            event_id = self.event('observation', **payload)
            if kind in ('user_text', 'assistant_text') and self._conversation:
                self._conversation[-1]['evidence_id'] = 'observation:' + event_id
            if kind == 'user_text':
                self._last_user_evidence = 'observation:' + event_id

    def note_context_sources(self, sources):
        """Conservative provenance for text generated from this provider's context."""
        self._provider_sources.update(source for source in sources if isinstance(source, str))

    async def _hydrate_activities(self):
        try:
            offset = 0
            while not self._closing:
                page = await self.request({'id': f'activity-history:{self.boot}:{offset}',
                                           'command': 'activity_history', 'offset': offset, 'limit': 32})
                if not isinstance(page.get('items'), list) or page.get('truncated'):
                    return  # Keep admission closed; the pump retries after recovery.
                self.host.activities.restore(page['items'])
                if page.get('done'):
                    self._hydrated = True
                    self.host.activities.ready = True
                    return
                next_offset = page.get('next')
                if not isinstance(next_offset, int) or next_offset <= offset:
                    return
                offset = next_offset
        finally:
            self._hydration_task = None

    def status(self):
        hub = getattr(self.host, 'hub', None)
        frame = hub.video_snapshot(max_age=.45) if hub is not None and self.host.runtime.snapshot.state == 'engaged' else None
        reference = None if frame is None else {
            'sequence': frame.sequence, 'captured_at': frame.captured_at,
            'received_at': frame.received_at, 'authority': 'Python latest frame; receipt estimate',
            'expires_after_ms': 450}
        return {**self.policy.status(), 'boot': self.boot, 'fault': self.last_fault,
                'control_bytes': self._bytes, 'spool_gaps': self.spool_gaps,
                'frame_reference': reference,
                'spool_sequence': self._spool_seq, 'console_socket': str(self.console_path),
                'restart_exhausted': self._restart_exhausted,
                'pending_requests': len(self._pending), 'user_utterance': self._utterance, 'cognition': self._cognition,
                'pending_live_receipts': len(self._live_requests),
                'continuity': dict(self._continuity_ack),
                'memory_context_stale': self._memory_stale,
                'memory_context_revision': self._memory_revision,
                'cloud_cognition_separate_from_live': True}

    def _envelope(self, kind, payload, *, ordered=True, ident=''):
        if ordered:
            self._seq += 1
        return {'version': 1, 'kind': kind, 'id': ident, 'boot': self.boot,
                'generation': self.policy.generation, 'sequence': self._seq if ordered else 0,
                'payload': payload}

    def _say_once(self, key, text, *args):
        if key not in self._said and len(self._said) < 256:
            self._said.add(key)
            LOG.error(text, *args)

    def _plain(self, value, what):
        """For JSON. One infinite number in the status, for a third of a second, must not cost a whole talk its notebook."""
        odd = []
        value = plain(value, odd, what)
        for path in odd[:4]:
            self._say_once(path, 'The notebook is not told %s, because JSON has no word for it', path)
        return value

    def _send(self, kind, payload, *, ordered=True, ident=''):
        if self._writer is None or self._writer.is_closing():
            return False
        try:
            packet = encode(self._envelope(kind, payload, ordered=ordered, ident=ident))
        except (ValueError, TypeError, RecursionError, ValidationError) as exc:
            self._seq -= ordered  # It is left out by itself, and the other side misses nothing.
            self._say_once((kind, type(exc)), 'A message to the notebook is left out: %s, %s', kind,
                           exc if type(exc) is ValueError else type(exc).__name__)
            return False
        if self._bytes + len(packet) > 1_048_576:
            if not ordered:
                return False  # Telemetry is latest-value; never displace reliable controls.
            self.disconnect('control_overflow')
            return False
        self._control.append(packet)
        self._bytes += len(packet)
        return True

    def event(self, event, **payload):
        self._spool_seq += 1
        item = {'event': event, 'id': f'{self.boot}:{self._spool_seq}',
                'spool_sequence': self._spool_seq, 'at': self.clock(), **payload}
        # Keep even individual observations bounded independently of provider limits.
        try:
            size = len(json.dumps(item, allow_nan=False))
        except (ValueError, TypeError):
            item = self._plain(item, event)
            size = len(json.dumps(item, allow_nan=False))
        if size > 24_000:
            item = {'event': 'observation_oversize', 'id': item['id'], 'spool_sequence': self._spool_seq}
        size = len(json.dumps(item, allow_nan=False).encode())
        while self._spool and (len(self._spool) >= 256 or self._spool_bytes + size > 262_144):
            self._spool.popleft()
            self._spool_bytes -= self._spool_sizes.popleft()
            self.spool_gaps += 1
        self._spool.append(item)
        self._spool_sizes.append(size)
        self._spool_bytes += size
        self._send('event', item)
        return item['id']

    def disconnect(self, reason):
        if self._writer is not None and self.policy.withdrawn:
            reason = self.policy.reason  # Whoever closes first knows why. The other end only sees it closed.
        if self._linked and not self._closing:
            self._lost_at = self.clock()
            LOG.warning('The link to the notebook is closed (%s). It is brought back, and is told then what it misses', reason)
        self._linked = False
        self.policy.withdraw(reason)
        self.last_fault = reason
        if self._writer is not None:
            self._writer.close()
        self._control.clear()
        self._bytes = 0
        self._telemetry.clear()
        for future in self._pending.values():
            if not future.done():
                future.set_result({'accepted': False, 'reason': 'outcome_unknown', 'retry_same_id_only': True})
        self._pending.clear()
        for future in self._continuity_pending.values():
            if not future.done():
                future.set_result({'accepted': False, 'reason': 'continuity_outcome_unknown'})
        self._continuity_pending.clear()

    async def _claim_socket_path(self):
        """Serialize cooperating owners; reclaim only a proven dead private socket."""
        private_directory(self.path.parent)
        lock_path = Path(str(self.path) + '.lock')
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o600):
                raise PermissionError('Coordination lock must be a private same-user file')
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            current = lock_path.lstat()
            if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
                raise RuntimeError('Coordination lock changed during validation')
            await self._remove_stale_socket()
        except BaseException:
            os.close(fd)
            raise
        self._socket_lock = fd

    async def _remove_stale_socket(self):
        try:
            before = self.path.lstat()
        except FileNotFoundError:
            return
        if (not stat.S_ISSOCK(before.st_mode) or before.st_uid != os.getuid()
                or stat.S_IMODE(before.st_mode) != 0o600):
            raise PermissionError('Refusing to replace unknown coordination socket')
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.setblocking(False)
        try:
            await asyncio.wait_for(asyncio.get_running_loop().sock_connect(probe, str(self.path)), .5)
        except ConnectionRefusedError:
            pass
        except FileNotFoundError:
            return
        else:
            raise FileExistsError('Coordination socket already has an active owner')
        finally:
            probe.close()
        # Timeout, permission errors and a replaced path must never authorize unlink.
        current = self.path.lstat()
        if ((current.st_dev, current.st_ino, current.st_mode, current.st_uid)
                != (before.st_dev, before.st_ino, before.st_mode, before.st_uid)):
            raise RuntimeError('Coordination socket changed during validation')
        self.path.unlink()

    def _release_socket_lock(self):
        if self._socket_lock is not None:
            os.close(self._socket_lock)
            self._socket_lock = None
        # Retain the lock inode: unlinking it lets another owner lock a new inode.

    async def start(self):
        if self._server is not None or self._closing:
            raise RuntimeError('Coordination already started or closed')
        await self._claim_socket_path()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(self.path))
            info = self.path.lstat()
            self._identity = info.st_dev, info.st_ino
            self.path.chmod(0o600)
            sock.listen(1)
            sock.setblocking(False)
            self._server = await asyncio.start_unix_server(self._admit, sock=sock)
            self._task = asyncio.create_task(self._run(), name='loopy-coordination')
        except BaseException:
            sock.close()
            self._unlink_owned_socket()
            self._release_socket_lock()
            raise

    def _unlink_owned_socket(self):
        if self._identity is not None:
            with contextlib.suppress(FileNotFoundError):
                info = self.path.lstat()
                if (info.st_dev, info.st_ino) == self._identity:
                    self.path.unlink()
            self._identity = None

    def _admit(self, reader, writer):
        if self._closing or self._client is not None or not same_user(writer.get_extra_info('socket')):
            writer.close()
            return
        self._client = asyncio.create_task(self._serve(reader, writer), name='loopy-coordination-peer')

    async def _serve(self, reader, writer):
        try:
            async with asyncio.timeout(3):
                hello = await read_message(reader)
            if hello['kind'] != 'hello' or not isinstance(hello['payload'].get('instance'), str):
                raise ValueError('Hello required')
            self._writer, self._met, self._linked = writer, True, True
            self.policy.connect()
            self._seq = self._in_seq = 0
            if not self._send('welcome', {'mode': self.policy.mode,
                                          'capabilities': sorted(self.policy.promoted),
                                          'snapshot': self._snapshot(initial=True)}, ordered=False):
                raise ValueError('Welcome refused')
            self.last_fault = None
            if self._lost_at is not None:
                LOG.info('The notebook is back after %.1f s and is told the last %d events again', self.clock() - self._lost_at, len(self._spool))
                self._lost_at = None
            for item in self._spool:
                self._send('event', {**item, 'replayed': True})
            while not self._closing:
                message = await read_message(reader)
                if message['boot'] != self.boot or message['generation'] != self.policy.generation:
                    raise ValueError('Stale generation')
                kind, payload = message['kind'], message['payload']
                if kind == 'heartbeat':
                    if message['sequence'] != 0:
                        raise ValueError('Heartbeat sequence')
                    self.policy.heartbeat()
                    continue
                if message['sequence'] != self._in_seq + 1:
                    raise ValueError('Control sequence gap')
                self._in_seq = message['sequence']
                if kind == 'grant':
                    if not self.policy.grant(message['generation'], payload.get('version'), payload.get('allowed_sources')):
                        raise ValueError('Invalid policy grant')
                elif kind == 'command':
                    result = self._attempt(self._command, payload) or {'accepted': False, 'reason': 'command_failed'}
                    self._send('reply', {'id': payload.get('id'), 'result': result})
                elif kind == 'reply':
                    ident = payload.get('id')
                    future = self._pending.pop(ident, None)
                    if future is not None and not future.done():
                        future.set_result(payload.get('result', {}))
                    else:
                        self._attempt(self._live_reply, ident, payload.get('result', {}))
                elif kind == 'continuity_ack':
                    future = self._continuity_pending.pop(payload.get('request_id'), None)
                    if future is not None and not future.done():
                        result = payload.get('result', {})
                        if isinstance(result, dict) and result.get('accepted') is not False:
                            self._continuity_ack = {key: result[key] for key in (
                                'conversation_id', 'contiguous_cursor', 'acknowledged_cursor',
                                'revision', 'incomplete', 'ended', 'gap_cursor') if key in result}
                        future.set_result(result)
                elif kind == 'event' and payload.get('event') == 'cognition_status':
                    self._cognition = payload.get('status', {})
                    if not self._hydrated and not self._conversation:
                        self._conversation.extend(self._cognition.get('conversation', []))
                else:
                    raise ValueError('Unexpected message')
        except (Exception, asyncio.CancelledError) as exc:
            self.disconnect('peer_closed' if isinstance(exc, asyncio.IncompleteReadError) else 'protocol_or_peer_failure')
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            self._writer = None
            self._client = None
            self._unlinked_at = self.clock()

    def _attempt(self, do, *args):
        """What the notebook asks for may fail by itself. That is no reason to hang up."""
        try:
            return do(*args)
        except Exception as exc:
            self._fell(do, exc)

    def _fell(self, do, exc):
        at = exc.__traceback__
        while at.tb_next is not None:
            at = at.tb_next
        where = f'{Path(at.tb_frame.f_code.co_filename).name}:{at.tb_lineno}'
        self._say_once((do.__name__, where), 'Something for the notebook failed and is left out: %s, %s at %s', do.__name__, type(exc).__name__, where)

    def _command(self, request):
        ident = request.get('id')
        if not isinstance(ident, str) or not 0 < len(ident) <= 128:
            return {'accepted': False, 'reason': 'invalid_id'}
        fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if ident in self._requests:
            previous, result = self._requests[ident]
            return result if previous == fingerprint else {'accepted': False, 'reason': 'id_conflict'}
        if len(self._requests) >= 4096:
            return {'accepted': False, 'reason': 'request_capacity'}
        command = request.get('command')
        if command == 'full_stop':
            self.stop_requested.set()
            result = {'accepted': True, 'reason': 'full_stop_requested'}
        elif command == 'autonomy_changed':
            self._cognition['autonomy_enabled'] = request.get('enabled') is True
            if not request.get('enabled'):
                self._cognitive_proposals.clear()
                for effect in self._cognitive_effects:
                    self.host.runtime.revoke_effect(effect)
                self._cognitive_effects.clear()
            if self.host.provider is not None and not request.get('enabled'):
                self.host.provider.invalidate_context_prefix('development:')
            result = {'accepted': True, 'reason': 'autonomy_updated'}
        elif command == 'cognition_invalidate':
            task_id = request.get('task_id')
            if not isinstance(task_id, str) or not task_id:
                return {'accepted': False, 'reason': 'invalid_task_id'}
            revision = request.get('revision')
            if revision is not None:
                if type(revision) is not int or revision < 1 or revision < self._withdrawn_revisions.get(task_id, 0):
                    return {'accepted': False, 'reason': 'invalid_task_revision'}
                if revision == self._withdrawn_revisions.get(task_id):
                    return {'accepted': True, 'reason': 'task_context_invalidated'}
                self._withdrawn_revisions[task_id] = revision
            activity = self.host.activities.for_task(task_id) if hasattr(self.host, 'activities') else None
            if activity and activity.outcome and hasattr(self.host, 'withdraw_activity_history'):
                self.host.withdraw_activity_history(activity.id)
            if activity and activity.status not in ('cancelled', 'superseded', 'settled'):
                from dataclasses import replace
                if request.get('operation') == 'cancel':
                    self.host.activities.reject_task(task_id, reason='Task withdrawn', withdraw_result=True)
                else:
                    self.host.activities._commit(replace(activity, revision=activity.revision+1, outcome=None,
                                                         status='waiting', answer='pending'))
            if self.host.provider is not None:
                if activity:
                    self.host.provider.invalidate_context_prefix(f'activity:{activity.id}:')
                self.host.provider.invalidate_context_prefix(f'cognition:{task_id}:')
                self.host.provider.invalidate_context_prefix(f'task_receipt:{task_id}:')
            result = {'accepted': True, 'reason': 'task_context_invalidated'}
        elif command == 'memory_invalidated':
            revision = request.get('revision')
            if type(revision) is not int or revision <= 0:
                return {'accepted': False, 'reason': 'invalid_memory_revision'}
            if revision < self._memory_revision:
                return {'accepted': False, 'reason': 'stale_memory_revision'}
            if revision == self._memory_revision:
                return {'accepted': True, 'reason': 'provider_refresh_pending' if self._memory_stale
                        else 'provider_context_refreshed', 'revision': revision}
            self._spool.clear()
            self._cognitive_proposals.clear()
            for effect in self._cognitive_effects:
                self.host.runtime.revoke_effect(effect)
            self._cognitive_effects.clear()
            self._spool_sizes.clear()
            self._spool_bytes = 0
            self._telemetry = {k: v for k, v in self._telemetry.items() if not k.startswith('transcript:')}
            withdrawn = set(request.get('memory_ids', []))
            known = [m for m in self._cognition.get('memories', []) if m['id'] in withdrawn]
            for memory in known:
                withdrawn.update(memory.get('evidenceIds', []))
            uncertain_scope = not known and not request.get('complete_lineage')
            self._memory_revision = revision
            callback = getattr(self.host, 'continuity_invalidated', None)
            if callback is not None:
                callback(tuple(withdrawn), revision=revision, uncertain_scope=uncertain_scope)
            self._conversation.clear()
            self._memory_outcomes.clear()
            self._cognition = {}
            if hasattr(self.host, 'activities'):
                self.host.activities.operations.clear()
            if hasattr(self.host, 'activities'):
                for activity in tuple(self.host.activities.items.values()):
                    if uncertain_scope or activity.id in withdrawn or withdrawn.intersection(activity.evidence_ids):
                        from dataclasses import replace
                        for effect_id in activity.effect_ids:
                            self.host.runtime.revoke_effect(effect_id)
                        terminal = activity.status in ('settled', 'cancelled', 'superseded')
                        self.host.activities._commit(replace(activity, revision=activity.revision+1,
                            purpose='', task_ids=(), answer=activity.answer if terminal else 'withdrawn',
                            outcome=None, evidence_ids=(), effect_ids=(), reason='memory context invalidated',
                            status=activity.status if terminal else 'cancelled'))
            if self.host.provider is not None:
                self.host.provider.invalidate_context_prefix('cognition:')
                self.host.provider.invalidate_context_prefix('task_receipt:')
                self.host.provider.invalidate_context_prefix('activity:')
                self.host.provider.invalidate_context_prefix('memory_receipt:')
                self.host.provider.invalidate_context_prefix('development:')
                self.host.provider.request_context_refresh()
            self._memory_stale = True
            self._memory_refresh_epoch = self.host.runtime.snapshot.scope.epoch
            result = {'accepted': True, 'reason': 'local_context_invalidated_provider_refresh_pending'}
        elif command == 'cognitive_offer':
            thread_id, revision = request.get('thread_id'), request.get('thread_revision')
            offered_during, generation = self.current_utterance(), self.policy.generation
            def applicable():
                return (self.policy.healthy and generation == self.policy.generation
                        and 'autonomy' in self.policy.promoted and self.host.runtime.snapshot.state == 'engaged'
                        and offered_during == self.current_utterance()
                        and not self._memory_stale and self._cognition.get('autonomy_enabled') is True
                        and any(t.get('id') == thread_id and t.get('revision') == revision
                                for t in self._cognition.get('threads', []))
                        and not any(a.status in ('active', 'waiting') and a.answer == 'pending'
                                    for a in self.host.activities.items.values()))
            text = request.get('text')
            if applicable() and self.host.provider and isinstance(text, str) and len(text) <= 500:
                from loopy.providers.orientation import opportunity
                content = opportunity(self.host.situation(), ident=request['id'], content={'kind': request.get('kind'), 'text': text})
                ok = bool(text) and self.host.provider.enqueue_context(content, provenance='development:' + request['id'],
                                                       expires_at=self.clock()+30, applicable=applicable)
                proposed = False
                behavior = getattr(self.host, 'behavior', None)
                if ((behavior or getattr(self.host, 'body_policy', None)) and request.get('expression') in ('perk', 'reflect', 'curious')
                        and len(self._cognitive_proposals) < 8):
                    self._cognitive_proposals[request['id']] = (request, self.clock()+30, applicable)
                    proposed = True
                result = {'accepted': bool(ok or proposed), 'reason': 'offered' if ok or proposed else 'not_applicable',
                          'expression_status': 'pending' if proposed else 'not_proposed'}
            else:
                result = {'accepted': False, 'reason': 'not_applicable'}
        elif command == 'cognition_result':
            # Never speak on wake or submit saved scene/old-turn evidence automatically.
            provider = self.host.provider
            text = request.get('text')
            task_id = request.get('task_id')
            revision = request.get('revision')
            if not isinstance(task_id, str) or type(revision) is not int or revision <= 0:
                return {'accepted': False, 'reason': 'invalid_task_revision'}
            if revision <= self._withdrawn_revisions.get(task_id, 0):
                return {'accepted': False, 'reason': 'withdrawn_task_revision'}
            activity = self.host.activities.for_task(task_id) if hasattr(self.host, 'activities') else None
            if activity and request.get('activity_id') not in (None, activity.id):
                return {'accepted': False, 'reason': 'activity_mismatch'}
            linked = bool(activity and activity.status in ('active', 'waiting'))
            # A known activity's lifecycle is authoritative, even within the same turn.
            legacy = activity is None and not request.get('activity_id')
            current = linked or (legacy and request.get('conversation_epoch') == self.host.runtime.snapshot.scope.epoch
                       and request.get('user_utterance') == self._utterance and bool(self._utterance))
            if hasattr(self.host, 'activities') and not self.host.activities.ready:
                current = False
            if (not self._memory_stale and current and self.host.runtime.snapshot.state == 'engaged'
                    and provider is not None and isinstance(text, str) and 0 < len(text) <= 8000):
                citations = request.get('citations', [])
                sources = [{'url': c['url'][:256]} for c in citations[:4]
                           if isinstance(c, dict) and isinstance(c.get('url'), str)
                           and c['url'].startswith(('http://', 'https://'))] if isinstance(citations, list) else []
                content = json.dumps({'text': text.encode()[:6000].decode('utf-8', 'ignore'),
                                      'status': request.get('task_status', 'completed'),
                                      'sources': sources}, ensure_ascii=False)
                if linked:
                    self.host.activities.result(request.get('task_id'), content, evidence_ids=request.get('memory_ids', []))
                if hasattr(self.host, 'situation'):
                    from loopy.providers.orientation import opportunity
                    content = opportunity(self.host.situation(), ident=request['id'], content=json.loads(content),
                                          activity_id=activity.id if linked else None)
                provenance = (f'activity:{activity.id}:{request.get("task_id")}:{request.get("revision")}' if linked else
                              f'cognition:{request.get("task_id")}:{request.get("revision")}')
                options = {'activity_id': activity.id} if linked else {'user_utterance': self._utterance}
                # A handoff can temporarily hold an offer outside either provider's queue.
                options['applicable'] = lambda: revision > self._withdrawn_revisions.get(task_id, 0)
                self.note_context_sources(request.get('memory_ids', []))
                accepted = provider.enqueue_context(content, provenance=provenance,
                                                    expires_at=self.clock()+30, **options)
                result = {'accepted': bool(accepted), 'reason': 'evidence_queued' if accepted else 'context_full'}
            else:
                result = {'accepted': False, 'reason': 'retain_for_relevance'}
        else:
            result = self.host.command(request)
        self._requests[ident] = (fingerprint, result)
        return result

    def _drain_cognitive_cues(self):
        """The matching occupation must reach the primary before a new salient cue."""
        provider, behavior = self.host.provider, getattr(self.host, 'behavior', None)
        body = getattr(self.host, 'body_policy', None)
        if behavior is not None:
            self._cognitive_effects.intersection_update(behavior.requests)
        elif body is not None:
            self._cognitive_effects.intersection_update([getattr(body.effect, 'id', None)])
        for ident, (request, expires, applicable) in tuple(self._cognitive_proposals.items()):
            if self.clock() >= expires or not applicable():
                self._cognitive_proposals.pop(ident, None)
                self.event('cognitive_expression', development=ident, status='withdrawn')
                continue
            baseline = getattr(provider, '_orientation_baseline', None)
            if (provider is None or (behavior is None and body is None) or baseline is None
                    or provider.interaction_status != 'IDLE' or provider._context_refresh_requested
                    or not any(t.get('id') == request['thread_id'] and t.get('revision') == request['thread_revision']
                               for t in baseline.data().get('occupation', []))):
                continue
            self._cognitive_proposals.pop(ident, None)
            if behavior is not None:
                effect = behavior.cognitive_cue(ident, request['expression'])
            elif body.request_owns_body() or body.visual_yields(self.clock()):
                effect = None
            else:
                from loopy.runtime.runtime import Channel, Effect, Source
                cue = Effect('cognition:' + ident, self.host.runtime.snapshot.scope,
                             Source.LOCAL_BEHAVIOR, Channel.MOTION, 'direct_body', self.clock() + 3)
                gestures = {'perk': 'Perk your antennas briefly.', 'reflect': 'Dip your head thoughtfully.',
                            'curious': 'Tilt your head curiously.'}
                receipt = self.host.outputs.body_tool(cue, {'purpose': 'initiative',
                                                           'instruction': gestures[request['expression']]})
                effect = cue.id if receipt['status'] == 'accepted' else None
            if effect:
                self._cognitive_effects.add(effect)
            self.event('cognitive_expression', development=ident, effect=effect,
                       status='admitted' if effect else 'rejected', physical_completion='unconfirmed')

    def submit_with_view(self, request, frame):
        """Stage one explicitly selected frame off-loop; admission is still pending."""
        if len(self._media_tasks) >= 2 or not self.policy.healthy or self._closing:
            return {'accepted': False, 'reason': 'media_capture_unavailable'}
        epoch, revision = self.host.runtime.snapshot.scope.epoch, self._memory_revision
        captured_at = (time.time() - max(0., self.clock()-frame.captured_at)) * 1000
        filename = secrets.token_hex(16) + '.media'
        directory = self.database.parent / 'media-inbox'
        target = directory / filename

        def stage():
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            parent = directory.lstat()
            if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid() or parent.st_mode & 0o077:
                raise ValueError('Media inbox must be private and owned')
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'wb') as out:
                out.write(frame.jpeg)

        async def run():
            pending = {'command': request['command'], 'activity_id': request.get('activity_id'),
                       'memory_revision': revision}
            try:
                await asyncio.to_thread(stage)
                if (self._closing or epoch != self.host.runtime.snapshot.scope.epoch
                        or revision != self._memory_revision):
                    raise ValueError('Capture context changed')
                enriched = {**request, 'media': [{'file': filename, 'mimeType': 'image/jpeg',
                             'capturedAt': captured_at, 'frameSequence': frame.sequence}]}
                result = self.submit(enriched)
                if result['accepted']:
                    return
                self._memory_reply(request['id'], pending, result)
            except Exception:
                self._memory_reply(request['id'], pending, {'accepted': False, 'status': 'failed',
                                                           'reason': 'selected_view_unavailable'})
            await asyncio.to_thread(target.unlink, missing_ok=True)

        task = asyncio.create_task(run(), name='selected-memory-view')
        self._media_tasks.add(task)
        task.add_done_callback(self._media_tasks.discard)
        return {'accepted': True, 'reason': 'pending_consideration', 'request_id': request['id']}

    def submit(self, request):
        """Synchronous, bounded admission only; acknowledgement is not task execution."""
        required = 'memory' if request.get('command', '').startswith('memory_') else 'cognition'
        if not self.policy.healthy or (required not in self.policy.promoted and request.get('command') != 'activity_history'):
            return {'accepted': False, 'reason': 'coordinator_unavailable'}
        if request.get('include_vision'):
            return {'accepted': False, 'reason': 'coordinator_research_is_text_only'}
        live = request['id'].startswith('tool:') and request['id'] not in self._pending
        if live and len(self._live_requests) >= 64:
            return {'accepted': False, 'reason': 'request_capacity'}
        if request.get('command') in ('task', 'revise'):
            sources = [m['id'] for m in self._cognition.get('memories', [])]
            sources += [t['id'] for t in self._cognition.get('threads', [])]
            if self._last_user_evidence:
                sources.append(self._last_user_evidence)
            request = {**request, 'evidenceIds': list(dict.fromkeys([*request.get('evidenceIds', []), *sources]))}
        payload = {**request, 'trustedOrigin': 'autonomous' if request['id'].startswith('tool:') else 'explicit',
                   'conversation_epoch': self.host.runtime.snapshot.scope.epoch,
                   'user_utterance': self._utterance}
        ok = self._send('command', payload, ident=request['id'])
        if ok and live:
            self._live_requests[request['id']] = {
                'task_id': request.get('task_id'), 'command': request['command'],
                'epoch': payload['conversation_epoch'], 'utterance': self._utterance,
                'expires_at': self.clock()+30, 'activity_id': request.get('activity_id'),
                'memory_revision': self._memory_revision}
        return {'accepted': ok, 'reason': 'pending_consideration' if ok else 'coordinator_unavailable',
                'request_id': request['id']}

    def _live_reply(self, ident, result):
        """Deliver durable task admission facts at provider idle, never a second tool response."""
        pending = self._live_requests.pop(ident, None)
        if pending is None:
            return
        provider = self.host.provider
        if pending['command'].startswith('memory_'):
            self._memory_reply(ident, pending, result)
            return
        result = result if isinstance(result, dict) else {}
        terminal = result.get('result', {}) if result.get('duplicate') else result
        terminal = terminal if isinstance(terminal, dict) else {}
        if pending['command'] == 'task' and terminal.get('accepted') is False:
            self.host.activities.reject_task(pending.get('task_id'))
        if (provider is None or self._memory_stale
                or self.host.runtime.snapshot.state != 'engaged'
                or pending['epoch'] != self.host.runtime.snapshot.scope.epoch
                or pending['utterance'] != self._utterance or not self._utterance):
            return
        result = result if isinstance(result, dict) else {}
        if result.get('duplicate'):
            result = result.get('result', {})
            result = result if isinstance(result, dict) else {}
        task = result.get('task', {})
        task = task if isinstance(task, dict) else {}
        task_id = task.get('id', result.get('task_id', pending['task_id']))
        revision = task.get('revision', result.get('revision'))
        status = task.get('status', result.get('status'))
        # Error strings and task prompts never enter the model through this receipt.
        accepted = self.clock() < pending['expires_at'] and result.get('accepted') is True
        if pending['command'] == 'feedback':
            accepted = accepted and status == 'committed'
        notice = {'kind': 'task_receipt', 'request_id': ident, 'command': pending['command'],
                  'accepted': accepted, 'outcome': 'acknowledged' if accepted else 'rejected_or_unknown'}
        if isinstance(task_id, str) and 0 < len(task_id) <= 128:
            notice['task_id'] = task_id
        else:
            task_id = 'unknown'
        if accepted and type(revision) is int and revision > 0:
            notice['revision'] = revision
        if accepted and status in ('queued', 'running', 'completed', 'cancelled', 'failed', 'interrupted', 'forgotten',
                                  'committed'):
            notice['task_status'] = status
        # Admission metadata is not research evidence: revising it must not force
        # rollover of an otherwise clean Live session. Forget still refreshes all context.
        provider.enqueue_context(json.dumps(notice), provenance=f'task_receipt:{task_id}:{ident}',
                                 expires_at=self.clock()+30, user_utterance=self._utterance, response=False)

    def _memory_reply(self, ident, pending, result):
        result = result if isinstance(result, dict) else {}
        if result.get('duplicate'):
            result = result.get('result', {})
        if pending['command'] == 'memory_recall' and pending.get('memory_revision', self._memory_revision) != self._memory_revision:
            result = {'accepted': False, 'status': 'cancelled', 'reason': 'source_context_changed'}
        committed = result.get('accepted') is True and result.get('status') == 'committed'
        outcome = {**result, 'request_id': ident, 'operation': pending['command'],
                   'status': result.get('status', 'unknown'), 'committed': committed}
        self.note_context_sources(m['id'] for m in result.get('matches', []))
        if isinstance(result.get('record'), dict) and result['record'].get('id'):
            self.note_context_sources([result['record']['id']])
        activity_id = pending.get('activity_id')
        if activity_id and hasattr(self.host, 'activities'):
            outcome['activity_id'] = activity_id
            self.host.activities.result(ident, json.dumps(outcome),
                                        evidence_ids=[m['id'] for m in result.get('matches', [])])
        self._memory_outcomes[ident] = outcome
        while len(self._memory_outcomes) > 16:
            self._memory_outcomes.pop(next(iter(self._memory_outcomes)))
        provider = self.host.provider
        if provider is not None and self.host.runtime.snapshot.state == 'engaged' and not self._memory_stale:
            if provider.enqueue_context(json.dumps(outcome), provenance='memory_receipt:' + ident,
                                        expires_at=self.clock()+120, response=True, activity_id=activity_id):
                self._memory_deliveries.add(ident)

    async def request(self, request):
        if request.get('id') in self._pending:
            return {'accepted': False, 'reason': 'request_in_flight', 'request_id': request['id']}
        future = asyncio.get_running_loop().create_future()
        if len(self._pending) >= 64:
            return {'accepted': False, 'reason': 'request_capacity'}
        self._pending[request['id']] = future
        reply = self.submit(request)
        if not reply['accepted']:
            self._pending.pop(request['id'], None)
            return reply
        try:
            return await asyncio.wait_for(asyncio.shield(future), 3)
        except TimeoutError:
            return {'accepted': False, 'reason': 'outcome_unknown', 'request_id': request['id']}
        finally:
            self._pending.pop(request['id'], None)

    async def continuity_append(self, event):
        """Persist one bounded, immutable source record; no media bytes cross IPC."""
        return await self.continuity_request('append', {'event': event})

    async def continuity_request(self, operation, payload, *, timeout=5.0):
        if operation not in ('append', 'status', 'snapshot', 'media_ready', 'block',
                             'manifest', 'invalidate', 'end'):
            raise ValueError('Invalid continuity operation')
        if (self._closing or self._writer is None or self._writer.is_closing()
                or len(self._continuity_pending) >= 32):
            return {'accepted': False, 'reason': 'continuity_unavailable'}
        # Background history admission must not disconnect ordinary coordination
        # if a source producer violates the bounded-record contract.
        if len(json.dumps(payload, allow_nan=False).encode()) > 60_000:
            return {'accepted': False, 'reason': 'continuity_record_too_large'}
        ident = 'continuity:' + secrets.token_hex(16)
        future = asyncio.get_running_loop().create_future()
        self._continuity_pending[ident] = future
        try:
            if not self._send('continuity', {**payload, 'operation': operation,
                                             'request_id': ident}):
                return {'accepted': False, 'reason': 'continuity_unavailable'}
            return await asyncio.wait_for(asyncio.shield(future), timeout)
        except TimeoutError:
            # A timed-out database write may have committed. Only an identical
            # immutable event retry or status reconciliation can establish that.
            return {'accepted': False, 'reason': 'continuity_outcome_unknown'}
        finally:
            self._continuity_pending.pop(ident, None)

    def _snapshot(self, *, initial=False):
        snapshot = self.host.status()
        try:
            size = len(json.dumps(snapshot, allow_nan=False).encode())
        except (ValueError, TypeError):
            snapshot = self._plain(snapshot, 'status')
            size = len(json.dumps(snapshot, allow_nan=False).encode())
        if size > 524_288 or (initial and size > 48_000):
            return {key: snapshot[key] for key in ('state', 'scope', 'capabilities', 'coordination', 'fault')
                    if key in snapshot} | {'snapshot_pending': size <= 524_288, 'snapshot_oversize': size > 524_288}
        return snapshot

    def retry(self):
        self._restart_exhausted = False
        self._restarts.clear()
        self._last_start = -float('inf')
        return {'accepted': True, 'reason': 'coordinator_retry_requested'}

    async def _spawn(self):
        now = self.clock()
        while self._restarts and now-self._restarts[0] >= 60:
            self._restarts.popleft()
        if now-self._last_start < 1:
            return
        if len(self._restarts) >= 3:
            if not self._restart_exhausted:
                LOG.error('The notebook has gone three times in a minute. It is started again when the first of them is a minute ago')
            self._restart_exhausted = True
            self.last_fault = 'coordinator_restart_exhausted'
            return
        self._restart_exhausted = self._met = self._told = False
        self._restarts.append(now)
        self._last_start = self._unlinked_at = now
        try:
            self.database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            private_directory(self.database.parent)
            # Credential values only travel through the inherited environment.
            # Child stderr is private diagnostic text, never printed by the host.
            self._log = open(self.database.parent / 'coordinator.log', 'ab')
            os.chmod(self.database.parent / 'coordinator.log', 0o600)
            self._process = await asyncio.create_subprocess_exec(
                'node', str(ROOT / 'coordinator/dist/main.js'), '--socket', str(self.path),
                '--console-socket', str(self.console_path), '--database', str(self.database),
                '--mode', self.policy.mode, '--model', self.model,
                '--worker-effort', self.effort, '--worker-speed', self.speed,
                *(['--research-pricing', str(self.pricing)] if self.pricing else []),
                env={name: value for name, value in {**os.environ, **self._credentials}.items()
                     if not name.startswith('LOOPY_MEMSTORE_')},
                stdout=self._log, stderr=self._log)
            self.last_fault = None
        except (OSError, ValueError):
            self.last_fault = 'coordinator_launch_failed'
            if self._log is not None:
                self._log.close()
                self._log = None

    async def _run(self):
        """Nobody else brings the notebook back, so whatever goes wrong with one of these, the others go on, and it is tried again."""
        duties = (self._watch_process, self._drain_cognitive_cues, self._expire_receipts, self._watch_link, self._report, self._write_out,
                  self._offer_memories, self._note_scope, self._refresh_context)
        while not self._closing:
            for duty in duties:
                try:
                    if inspect.isawaitable(done := duty()):
                        await done
                except Exception as exc:  # Background coordination failure never faults local media/motion.
                    self._fell(duty, exc)
            await asyncio.sleep(.05)

    async def _watch_process(self):
        if not self.launch:
            return
        if self._process is None or self._process.returncode is not None:
            if self._log is not None:
                self._log.close()
                self._log = None
            await self._spawn()
        elif self._client is None:  # It goes by itself when its link is closed, but perhaps something holds it.
            alone, patience = self.clock() - self._unlinked_at, LEAVES_S if self._met else STARTS_S
            if alone > patience + LEAVES_S:
                self._process.kill()
            elif alone > patience and not self._told:
                self._told = True
                LOG.warning('The notebook runs on without a link. It is told to go')
                self._process.terminate()

    def _expire_receipts(self):
        for ident, pending in tuple(self._live_requests.items()):
            if self.clock() >= pending['expires_at']:
                self._live_reply(ident, {})  # Unknown admission, never replay automatically.

    def _watch_link(self):
        _ = self.policy.healthy  # Expiry cannot depend on a tool arriving.
        if (not self._hydrated and self._hydration_task is None and self.policy.healthy
                and hasattr(self.host, 'activities')):
            self._hydration_task = asyncio.create_task(self._hydrate_activities(), name='activity-history')
        if self.policy.withdrawn and self._writer is not None:
            self.disconnect('lease_withdrawn')

    def _report(self):
        if self._writer is None or self._writer.is_closing() or self.clock() - self._last_status < .25:
            return
        self._last_status = self.clock()
        self._send('heartbeat', {}, ordered=False)
        snapshot = self._snapshot()
        raw = json.dumps(snapshot, allow_nan=False).encode()
        if len(raw) <= 48_000:
            self._telemetry['status'] = snapshot
            return
        ident = secrets.token_hex(8)
        chunks = [raw[start:start+24_000] for start in range(0, len(raw), 24_000)]
        for index, chunk in enumerate(chunks):
            self._send('telemetry', {'topic': 'snapshot_chunk', 'value': {
                'id': ident, 'index': index, 'total': len(chunks),
                'data': base64.b64encode(chunk).decode()}}, ordered=False)

    async def _write_out(self):
        if self._writer is None or self._writer.is_closing():
            return
        for topic, value in tuple(self._telemetry.items()):
            self._telemetry.pop(topic, None)
            self._send('telemetry', {'topic': topic, 'value': value}, ordered=False)
        while self._control:
            packet = self._control.popleft()
            self._bytes -= len(packet)
            try:
                self._writer.write(packet)
                async with asyncio.timeout(.2):
                    await self._writer.drain()
            except (TimeoutError, ConnectionError, OSError):
                self.disconnect('peer_backpressure')
                break

    def _offer_memories(self):
        if self.host.provider is None or self._memory_stale:
            return
        for ident, outcome in tuple(self._memory_outcomes.items()):
            if ident not in self._memory_deliveries and self.host.runtime.snapshot.state == 'engaged':
                if self.host.provider.enqueue_context(json.dumps(outcome), provenance='memory_receipt:' + ident,
                                                      expires_at=self.clock()+120, activity_id=outcome.get('activity_id')):
                    self._memory_deliveries.add(ident)

    def _note_scope(self):
        scope = self.host.runtime.snapshot.scope
        if scope != self._scope:
            self._scope = scope
            self.event('scope', epoch=scope.epoch, revision=scope.revision,
                       state=str(self.host.runtime.snapshot.state))

    def _refresh_context(self):
        if not self._memory_stale:
            return
        provider = self.host.provider
        if self.host.runtime.snapshot.scope.epoch != self._memory_refresh_epoch or self.host.runtime.snapshot.state == 'asleep':
            self._memory_stale = False
            self.event('provider_context_refreshed', revision=self._memory_revision)
        elif (provider is not None and provider.decision_complete(None)
              and not self.host.outputs.speech_pending and not self.host.outputs.speech_audible):
            provider.request_context_refresh()

    async def close(self):
        if self._closing:
            return
        self._closing = True
        if self._media_tasks:
            await asyncio.gather(*self._media_tasks, return_exceptions=True)
        if self._hydration_task is not None:
            self._hydration_task.cancel()
            await asyncio.gather(self._hydration_task, return_exceptions=True)
        self._send('shutdown', {})
        if self._writer is not None and not self._writer.is_closing():
            for packet in self._control:
                self._writer.write(packet)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._writer.drain(), .25)
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        if self._process is not None and self._process.returncode is None:
            try:
                await asyncio.wait_for(self._process.wait(), 3)
            except TimeoutError:
                self._process.terminate()
                try:
                    await asyncio.wait_for(self._process.wait(), 2)
                except TimeoutError:
                    self._process.kill()
                    await self._process.wait()
        self.disconnect('application_stopped')
        if self._client is not None:
            self._client.cancel()
            await asyncio.gather(self._client, return_exceptions=True)
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        try:
            self._unlink_owned_socket()
        finally:
            self._release_socket_lock()
        if self._log is not None:
            self._log.close()

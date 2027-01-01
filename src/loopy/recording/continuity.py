"""Host-owned source ordering and bounded asynchronous continuity persistence.

Logical conversations survive provider replacements. Explicit sleep/shutdown
ends the conversation; a later wake starts a new recorder. Process restarts do
not automatically rehydrate an earlier conversation or replay physical effects.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import io
import os
import secrets
import time
from collections import deque
from pathlib import Path

from loopy.providers.history import (
    BUDGET_TOKENS,
    block_of,
    build_history,
    canonical,
    digest,
    image_limit,
    interactions,
    protected_ids,
    verified_media_bytes,
    withdrawn_interactions,
)


def without_words(events, excluded=(), **options):
    """What is stored about the exchanges of these events. Their words are in the events."""
    return [{k: v for k, v in block_of(group, **options)[0].items() if k != 'turns'} for group in interactions(events, excluded)]


class ContinuityRecorder:
    # While nobody talks, so many pictures at most wait for the next exchange.
    QUIET_PICTURES = 200
    # What is stored about an exchange or about the whole talk names so many of its parts, the newest. The store takes no record of more than 48,000
    # bytes, which is about 1,140 pieces of one exchange or 445 exchanges, and without it a new voice is told nothing. It holds no words, nobody
    # reads it back, and an exchange is always withdrawn as a whole.
    NAMED = 250

    def __init__(self, conversation_id=None, *, media_root=None, persist=None, persist_artifact=None,
                 max_pending_bytes=4 * 1024 * 1024, max_source_bytes=64 * 1024 * 1024,
                 clock=time.monotonic):
        self.conversation_id = conversation_id or secrets.token_hex(16)
        if not self.conversation_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in self.conversation_id):
            raise ValueError('Invalid conversation identity')
        self.media_root = Path(media_root or Path.home() / 'loopy-data' / 'continuity')
        self.persist = persist
        self.persist_artifact = persist_artifact
        self.storage_revision = 0
        self._stored_artifacts = set()
        self.clock = clock
        self.max_pending_bytes, self.max_source_bytes = max_pending_bytes, max_source_bytes
        self.cursor = self.acknowledged_cursor = self.revision = 0
        self.invalidation_revision = 0
        self._interaction_number = 1
        self._utterances = {}
        self._content_interactions = set()
        self._events = {}
        self._group_versions = {}
        self._revision_cache = {}
        self._source_generation = 0
        self._groups_cache = None
        self._cursors = {}  # of each exchange
        self._finished = {}  # exchanges that are over: about how many tokens each takes, or None while it is new or has changed
        self.prepared_through = 0
        self._ids = {}
        self._queue = deque()
        self._pending_bytes = self._source_bytes = 0
        self._pending_highwater_bytes = 0
        self._media_count = {}
        self._media_ids = set()
        self._selections = {}
        self._excluded = set()
        self._gaps = []
        self._worker = None
        self._flush_lock = asyncio.Lock()
        self._ended = False
        self._admission_stopped = False
        self._discarded_events = self._left_out_pictures = 0
        self._failure = None
        self._permanent_failure = self._artifact_failure = None

    @property
    def active_interaction(self):
        return f'{self.conversation_id}:i{self._interaction_number}'

    @property
    def active_interaction_id(self):
        return self.active_interaction

    @property
    def has_open_interaction(self):
        return self.active_interaction in self._content_interactions

    @property
    def events(self):
        return tuple(self._events.values())  # nobody changes one. To copy a long talk would hold the body up

    def _kick(self):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self.flush(), name='continuity-persistence')

    def record(self, kind, *, epoch='', interaction_id=None, utterance='', payload=None,
               source_at=None, event_id=None, revision=1, lineage=(), clock_provenance='receipt_estimate',
               _media_bytes=None, **values):
        if self._ended:
            return None
        if self._admission_stopped:
            self._discarded_events += 1
            return None
        if utterance in self._utterances and interaction_id is None:
            interaction_id = self._utterances[utterance]
        interaction_id = interaction_id or self.active_interaction
        payload = copy.deepcopy(payload or {})
        payload.update(values)
        event_id = event_id or f'{self.conversation_id}:{self.cursor + 1}'
        # A duplicate is only idempotent if its immutable semantic body agrees.
        signature = digest({'kind': kind, 'epoch': str(epoch), 'interaction_id': interaction_id,
                            'utterance': utterance, 'payload': payload, 'source_at': source_at,
                            'revision': revision, 'lineage': list(lineage)})
        if event_id in self._ids:
            old_cursor, old_signature = self._ids[event_id]
            if signature != old_signature:
                self._failure = 'conflicting_source_event'
                self._permanent_failure = self._failure
                self._admission_stopped = True
            return copy.deepcopy(self._events.get(old_cursor))
        self.cursor += 1
        self.revision += 1
        now = self.clock()
        event = {'version': 1, 'conversation_id': self.conversation_id, 'cursor': self.cursor,
                 'event_id': event_id, 'epoch': str(epoch), 'interaction_id': interaction_id,
                 'utterance': utterance, 'kind': kind, 'source_at': source_at,
                 'received_at': now, 'clock_provenance': clock_provenance,
                 'revision': revision, 'lineage': list(lineage), 'payload': payload}
        source_size = len(canonical(event).encode()) + (512 if _media_bytes else 0)
        size = source_size + len(_media_bytes or b'')
        if self._pending_bytes + size > self.max_pending_bytes or self._source_bytes + source_size > self.max_source_bytes:
            self._gaps.append(self.cursor)
            self._failure = 'continuity_queue_overflow'
            self._permanent_failure = self._failure
            self._admission_stopped = True
            self._discarded_events += 1
            return None
        self._ids[event_id] = (self.cursor, signature)
        self._events[self.cursor] = event
        self._cursors.setdefault(interaction_id, []).append(self.cursor)
        self._changed(interaction_id, over=kind == 'interaction_end')
        if kind in ('transcript_delta', 'transcript_final', 'text', 'tool_result', 'body_tool_result', 'activity_result'):
            self._content_interactions.add(interaction_id)
        self._source_bytes += source_size
        self._queue.append((self.cursor, _media_bytes, size))
        self._pending_bytes += size
        self._pending_highwater_bytes = max(self._pending_highwater_bytes, self._pending_bytes)
        if utterance:
            self._utterances[utterance] = interaction_id
        self._kick()
        return copy.deepcopy(event)

    def _changed(self, interaction_id, *, over=False):
        self._group_versions[interaction_id] = self._group_versions.get(interaction_id, 0) + 1
        if over or interaction_id in self._finished:
            self._finished[interaction_id] = None
            self._source_generation += 1

    def record_text(self, role, text=None, *, utterance, epoch='', interaction_id=None,
                    delta=True, final=False, status='complete', **kwargs):
        if role not in ('user', 'assistant', 'model') or text is not None and not isinstance(text, str):
            raise ValueError('Invalid transcript')
        # Chunks bound protocol packets without shortening the utterance.
        if text is not None and len(canonical(text).encode()) > 12000:
            result = None
            pieces, piece, size = [], '', 0
            for character in text:
                width = len(canonical(character)[1:-1].encode())
                if size + width > 11900:
                    pieces.append(piece)
                    piece, size = '', 0
                piece += character
                size += width
            pieces.append(piece)
            for index, piece in enumerate(pieces):
                result = self.record_text(role, piece, utterance=utterance, epoch=epoch,
                                          interaction_id=interaction_id,
                                          delta=delta or index > 0, final=final and index == len(pieces)-1,
                                          status=status, **kwargs)
            return result
        return self.record('transcript_final' if final else 'transcript_delta', epoch=epoch,
                           utterance=utterance, interaction_id=interaction_id,
                           payload={'role': role, 'text': text, 'delta': delta, 'final': final, 'status': status}, **kwargs)

    def close_interaction(self, interaction_id=None, *, epoch='', status='complete'):
        ident = interaction_id or self.active_interaction
        if ident == self.active_interaction and not self.has_open_interaction:
            return None
        result = self.record('interaction_end', interaction_id=ident, epoch=epoch, payload={'status': status})
        if ident == self.active_interaction:
            self._interaction_number += 1
        return result

    def offer_media(self, data, *, interaction_id=None, captured_at, mime_type='image/jpeg',
                    model_delivered=True, frame_id=None, epoch=''):
        if self._ended or mime_type not in ('image/jpeg', 'image/png') or not isinstance(data, bytes):
            return False
        if interaction_id is None and not self.has_open_interaction and self._media_count.get(self.active_interaction, 0) >= self.QUIET_PICTURES:
            self.record('interaction_end', epoch=epoch, payload={'status': 'complete'})
            self._interaction_number += 1
        ident = interaction_id or self.active_interaction
        frame_id = str(frame_id if frame_id is not None else f'frame-{self.cursor + 1}')
        key = (ident, frame_id)
        if key in self._media_ids:
            return True
        if self._pending_bytes + len(data) > self.max_pending_bytes / 2:
            # The other half is for words. While the store is away, pictures would fill all of it in ten seconds, and what overflows
            # once keeps the rest of the talk out for good.
            self._left_out_pictures += 1
            return False
        event = self.record('media', interaction_id=ident, epoch=epoch,
                            payload={'id': frame_id, 'captured_at': captured_at, 'mime_type': mime_type,
                                     'model_delivered': bool(model_delivered)}, _media_bytes=data)
        if event is None:
            return False
        self._media_ids.add(key)
        self._media_count[ident] = self._media_count.get(ident, 0) + 1
        return True

    def _write_media(self, event, data):
        sha = hashlib.sha256(data).hexdigest()
        extension = '.png' if event['payload']['mime_type'] == 'image/png' else '.jpg'
        relative = Path(self.conversation_id) / 'media' / (sha + extension)
        path = self.media_root / relative
        for directory in (self.media_root, self.media_root / self.conversation_id, path.parent):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if path.is_symlink():
            raise ValueError('Unsafe continuity media path')
        if not path.exists():
            # Rename a complete private file; only then publish media readiness.
            temporary = path.with_name(path.name + '.' + secrets.token_hex(8) + '.tmp')
            try:
                with temporary.open('xb') as output:
                    os.chmod(temporary, 0o600)
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                temporary.replace(path)
                descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            finally:
                temporary.unlink(missing_ok=True)
        if path.read_bytes() != data:
            raise ValueError('Continuity media hash collision or changed sidecar')
        source_id = event['payload']['id']
        identity = source_id if len(source_id) <= 128 else hashlib.sha256(source_id.encode()).hexdigest()
        return {'id': f'{self.conversation_id}:frame:{identity}', 'sha256': sha, 'path': str(relative),
                'mime_type': event['payload']['mime_type'], 'bytes': len(data),
                'captured_at': event['payload']['captured_at'],
                'model_delivered': event['payload']['model_delivered'], 'ready': True}

    async def flush(self):
        async with self._flush_lock:
            while self._queue:
                cursor, media_bytes, size = self._queue[0]
                event = self._events[cursor]
                try:
                    if media_bytes is not None and 'media' not in event:
                        media = await asyncio.to_thread(self._write_media, event, media_bytes)
                        event = {**event, 'media': media}
                        self._events[cursor] = event
                        self._changed(event['interaction_id'])
                        self.revision += 1
                    if self.persist is None:
                        self._failure = 'coordinator_unavailable'
                        return
                    result = self.persist(copy.deepcopy(event))
                    if inspect.isawaitable(result):
                        result = await result
                    ack = result.get('acknowledged_cursor', result.get('contiguous_cursor')) if isinstance(result, dict) else None
                    if type(ack) is not int or ack < self.acknowledged_cursor or ack > self.cursor:
                        raise ValueError('Invalid continuity acknowledgment')
                    self.acknowledged_cursor = ack
                    self.storage_revision = result.get('revision', self.storage_revision)
                    if result.get('withdrawn') is True and event['event_id'] not in self._excluded:
                        # The store saw a correction before its invalidation
                        # reached us. Never reconstruct this exchange from the
                        # in-memory copy of the now content-free source.
                        self.invalidate([event['event_id']])
                    if self.persist_artifact is not None and event['kind'] in ('invalidation', 'conversation_end'):
                        operation = 'invalidate' if event['kind'] == 'invalidation' else 'end'
                        state = self.persist_artifact(operation, {'conversation_id': self.conversation_id,
                                                               **event['payload']})
                        if inspect.isawaitable(state):
                            state = await state
                        self.storage_revision = self._artifact_ack(state)
                except Exception:
                    # Leave the immutable head queued; retry with the same ID.
                    self._failure = 'continuity_persistence_failed'
                    return
                self._queue.popleft()
                self._pending_bytes -= size
                self._failure = self._permanent_failure

    def invalidate(self, ids):
        ids = set(ids)
        if not ids or self._ended:
            return
        affected = withdrawn_interactions(self._events.values(), ids)
        ids.update(e['event_id'] for e in self._events.values() if e['interaction_id'] in affected)
        self._excluded.update(ids)
        self.invalidation_revision += 1
        self.revision += 1
        self._selections.clear()
        self._finished = {i: None for i in self._finished if i not in affected}
        self._source_generation += 1
        self.record('invalidation', payload={'ids': sorted(ids), 'invalidation_revision': self.invalidation_revision})
        # A withdrawn exchange is excluded as a whole, including activity-only
        # groups. Keep late fragments on their old utterances, but give fresh
        # evidence (e.g. a corrected result) its own interaction.
        if self.active_interaction in affected:
            self._interaction_number += 1

    def _snapshot(self, options):
        # Source dictionaries are immutable after insertion; media readiness
        # replaces a whole dictionary. A tuple of references is a consistent
        # event-loop snapshot without copying megabytes of transcript text.
        return tuple(self._events.values()), {'acknowledged_cursor': self.acknowledged_cursor,
                            'media_root': self.media_root, 'selections': copy.deepcopy(self._selections),
                            'excluded': tuple(self._excluded), 'gaps': tuple(self._gaps),
                            'pending': bool(self._queue), 'conversation_ended': self._ended,
                            'conversation_id': self.conversation_id,
                            'invalidation_revision': self.invalidation_revision, **options}, self._permanent_failure or self._failure

    @staticmethod
    def _bind_failure(result, failure):
        if failure and result.ready:
            value = result.to_dict()
            value.update(ready=False, reason=failure, reasons=[failure], completeness='incomplete')
            return type(result)(canonical(value))
        return result

    def prepare(self, *, orientation='', system_tokens=0, budget_tokens=BUDGET_TOKENS):
        events, options, failure = self._snapshot({'orientation': orientation, 'system_tokens': system_tokens,
                                                 'budget_tokens': budget_tokens})
        result = self._bind_failure(build_history(events, **options), failure)
        self._cache_revisions(result.blocks, dict(self._group_versions), self.invalidation_revision)
        return result

    async def prepare_async(self, **options):
        # File reads, verification, encoding and rendering stay off media loops.
        # Freeze *before* yielding; the worker never iterates live dictionaries.
        events, frozen_options, failure = self._snapshot(options)
        versions, invalidation_revision = dict(self._group_versions), self.invalidation_revision
        storage_revision = self.storage_revision
        result = await asyncio.to_thread(build_history, events, **frozen_options)
        result = self._bind_failure(result, failure)
        self._cache_revisions(result.sources, versions, invalidation_revision)
        if result.ready and self.persist_artifact is not None:
            try:
                await self._persist_preparation(result, storage_revision)
            except Exception:
                result = self._bind_failure(result, 'history_artifact_persistence_failed')
        return result

    async def prepare_finished(self, *, most=4, include_images=True):
        """Make ready ahead what can be: each exchange that is over, once and by itself, a few at a time.

        The whole talk is put together in ``prepare_async``, only when a voice asks for it. While that was done again for every new
        word and picture it took longer from minute to minute, and the body waited for the interpreter twice a second.
        """
        if self._queue:
            return  # the store takes nothing about sources that it does not have yet
        waiting = [ident for ident, tokens in self._finished.items() if tokens is None][:most]
        for ident in waiting:
            token, storage_revision = (self._group_versions[ident], self.invalidation_revision), self.storage_revision
            events, excluded = tuple(self._events[c] for c in self._cursors[ident]), tuple(self._excluded)
            options = dict(media_root=self.media_root, selection=copy.deepcopy(self._selections.get(ident)), include_images=include_images)
            blocks = await asyncio.to_thread(without_words, events, excluded, **options)
            self._cache_revisions(blocks, {ident: token[0]}, token[1])
            if ident not in self._finished:
                continue  # withdrawn meanwhile
            if self.persist_artifact is not None:
                try:
                    for block in blocks:
                        await self._persist_block(block, storage_revision)
                    self._artifact_failure = None
                except Exception:
                    self._artifact_failure = 'history_artifact_persistence_failed'
                    if ident in self._finished:
                        self._finished[ident] = self._finished.pop(ident)  # once more, after the others
                    continue
            if ident in self._finished and token == (self._group_versions[ident], self.invalidation_revision):
                self._finished[ident] = sum(block['estimated_tokens'] for block in blocks)
                self.prepared_through = max(self.prepared_through, events[-1]['cursor'])

    @property
    def estimated_tokens(self):
        """Of the exchanges that are over. The rules and the present come on top."""
        return sum(tokens or 0 for tokens in self._finished.values())

    async def _persist_block(self, block, storage_revision):
        metadata = {**block, 'source_ids': block['source_ids'][-self.NAMED:], 'conversation_id': self.conversation_id,
                    'invalidation_revision': storage_revision}
        metadata['id'] = f'{self.conversation_id}:block:{digest(metadata)}'
        if metadata['id'] not in self._stored_artifacts:
            state = await self.persist_artifact('block', {'block': metadata})
            self.storage_revision = self._artifact_ack(state)
            self._stored_artifacts.add(metadata['id'])
        return metadata['id']

    async def _persist_preparation(self, manifest, storage_revision):
        blocks = [await self._persist_block(block, storage_revision) for block in manifest.sources]
        value = manifest.outline
        metadata = {k: value[k] for k in ('version', 'conversation_id', 'cursor', 'revision',
                                        'estimated_tokens', 'budget_tokens', 'protected_tail', 'excluded')}
        metadata.update(source_ids=blocks[-self.NAMED:], exchanges=len(blocks), invalidation_revision=storage_revision)
        metadata['id'] = f'{self.conversation_id}:manifest:{digest(metadata)}'
        if metadata['id'] not in self._stored_artifacts:
            state = await self.persist_artifact('manifest', {'manifest': metadata})
            self.storage_revision = self._artifact_ack(state)
            self._stored_artifacts.add(metadata['id'])

    @staticmethod
    def _artifact_ack(state):
        # The coordination bridge returns an explicit negative result on
        # disconnect/timeout. Awaiting it alone is not proof of persistence.
        if (not isinstance(state, dict) or state.get('accepted') is False
                or type(state.get('revision')) is not int or state['revision'] < 0):
            raise ValueError('Continuity artifact acknowledgment unavailable')
        return state['revision']

    def _cache_revisions(self, blocks, versions, invalidation_revision):
        for block in blocks:
            ident = block.get('interaction_id', block.get('id'))
            token = (versions.get(ident, 0), invalidation_revision)
            if token == (self._group_versions.get(ident, 0), self.invalidation_revision):
                self._revision_cache[ident] = (token, block['source_revision'])

    def source_revision(self, interaction_id):
        token = (self._group_versions.get(interaction_id, 0), self.invalidation_revision)
        previous = self._revision_cache.get(interaction_id)
        if previous and previous[0] == token:
            return previous[1]
        # Constant-time stale fence until the off-loop source fold is ready.
        return f'pending:{interaction_id}:{token[0]}:{token[1]}'

    async def selection_requests(self):
        from loopy.providers.history_selection import FrameCandidate, SelectionRequest
        events = tuple(self._events.values())
        excluded = tuple(self._excluded)
        versions, invalidation_revision = dict(self._group_versions), self.invalidation_revision
        generation = self._source_generation
        if self._groups_cache is not None and self._groups_cache[0] == generation:
            groups = self._groups_cache[1]
        else:
            groups = await asyncio.to_thread(interactions, events, excluded)
            self._cache_revisions(groups, versions, invalidation_revision)
            if generation == self._source_generation:
                self._groups_cache = (generation, groups)
        requests = []
        protected = protected_ids(groups)
        for group in groups:
            if not group['complete'] or not group['media']:
                continue
            prior = self._selections.get(group['id'])
            if prior and prior.get('source_revision') == group['source_revision']:
                continue
            candidates = []
            for media in group['media']:
                if not media.get('model_delivered'):
                    continue
                try:
                    data = await asyncio.to_thread(verified_media_bytes, media, self.media_root)
                    if media['mime_type'] == 'image/png':
                        data = await asyncio.to_thread(self._selection_jpeg, data)
                    candidates.append(FrameCandidate(media['id'], media['captured_at'], data))
                except (OSError, ValueError, KeyError):
                    # Never ask for a complete selection over a partial candidate set.
                    break
            else:
                if candidates:
                    requests.append(SelectionRequest(group['id'], group['source_revision'],
                                                     '\n'.join(d['text'] for d in group['dialogue']),
                                                     tuple(candidates), image_limit(group['id'] in protected)))
            if len(requests) >= 16:
                break
        return tuple(requests)

    @staticmethod
    def _selection_jpeg(data):
        # DecisionsClient's image contract is JPEG; history keeps the exact PNG.
        from PIL import Image
        with Image.open(io.BytesIO(data)) as image:
            output = io.BytesIO()
            image.convert('RGB').save(output, format='JPEG', quality=90)
            return output.getvalue()

    def apply_selection(self, result):
        if self._ended or result.source_revision != self.source_revision(result.interaction_id):
            return False
        self._selections[result.interaction_id] = {'source_revision': result.source_revision,
                                                  'selected_ids': list(result.selected_ids),
                                                  'complete': result.complete, 'reason': result.reason}
        if result.interaction_id in self._finished:
            self._finished[result.interaction_id] = None
        self.revision += 1
        return True

    def end(self, reason='sleep'):
        if not self._ended:
            self.record('conversation_end', payload={'reason': reason})
            self._ended = True

    async def aclose(self, reason='shutdown'):
        self.end(reason)
        await self.flush()
        worker = self._worker
        if worker is not None and worker is not asyncio.current_task():
            await worker

    def status(self):
        return {'conversation_id': self.conversation_id, 'source_cursor': self.cursor,
                'acknowledged_cursor': self.acknowledged_cursor, 'revision': self.revision,
                'pending_events': len(self._queue), 'pending_bytes': self._pending_bytes,
                'pending_highwater_bytes': self._pending_highwater_bytes,
                'source_bytes': self._source_bytes, 'gaps': tuple(self._gaps),
                'discarded_events': self._discarded_events, 'left_out_pictures': self._left_out_pictures,
                'ended': self._ended, 'reason': self._failure or self._artifact_failure}

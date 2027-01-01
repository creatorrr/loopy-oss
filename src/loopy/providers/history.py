"""Deterministic, source-grounded initial history; no provider or device authority.

The renderer deliberately does not use ``freeze``: an unavailable reconstruction
is preferable to silently shortening the newest exchange.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VERSION = 1
BUDGET_TOKENS = 40000


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def text_tokens(text: str) -> int:
    # A conservative local estimate, not a provider tokenizer or cache claim.
    return (len(text.encode('utf-8')) + 2) // 3


@dataclass(frozen=True, slots=True)
class HistoryManifest:
    """Canonical JSON internally prevents callers mutating a prepared snapshot."""
    serialized: str
    _value: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, '_value', json.loads(self.serialized))

    def to_dict(self) -> dict:
        return copy.deepcopy(self._value)

    @property
    def ready(self):
        return self._value['ready']

    @property
    def reason(self):
        return self._value['reason']

    @property
    def turns(self):
        return copy.deepcopy(self._value['turns'])

    @property
    def cursor(self):
        return self._value['cursor']

    @property
    def revision(self):
        return self._value['revision']

    @property
    def blocks(self):
        return copy.deepcopy(self._value['blocks'])

    @property
    def sources(self):
        """The blocks without what was said in them, which nobody may change. To copy the words takes long after an hour."""
        return [{k: v for k, v in block.items() if k != 'turns'} for block in self._value['blocks']]

    @property
    def outline(self):
        return {k: v for k, v in self._value.items() if k not in ('turns', 'blocks')}

    @property
    def estimated_tokens(self):
        return self._value['estimated_tokens']


def withdrawn_interactions(events, excluded):
    # Media and playback records may have no independent memory lineage. Withdraw
    # their associated exchange too, rather than replaying an orphaned visual or
    # generated outcome from a span whose source has been forgotten.
    return {e.get('interaction_id') or 'unassigned' for e in events
            if e['event_id'] in excluded or e.get('utterance') in excluded
            or not excluded.isdisjoint(e.get('lineage', ()))
            or (e.get('media') or {}).get('id') in excluded}


def interactions(events: tuple[dict, ...] | list[dict], excluded=()) -> list[dict]:
    """Fold immutable deltas/revisions without conflating model and user roles."""
    excluded = set(excluded)
    withdrawn_groups = withdrawn_interactions(events, excluded)
    groups: dict[str, dict] = {}
    utterances: dict[str, dict] = {}
    for event in sorted(events, key=lambda e: e['cursor']):
        if event['event_id'] in excluded or set(event.get('lineage', ())) & excluded:
            continue
        ident = event.get('interaction_id') or 'unassigned'
        if ident in withdrawn_groups:
            continue
        if event['kind'] in ('conversation_end', 'invalidation'):
            continue
        group = groups.setdefault(ident, {'id': ident, 'events': [], 'dialogue': [], 'media': [],
                                         'evidence': [], 'complete': False, 'first_cursor': event['cursor']})
        group['events'].append(event)
        payload = event.get('payload') or {}
        if event['kind'] in ('transcript_delta', 'transcript_final', 'text'):
            role = payload.get('role')
            if role not in ('user', 'model', 'assistant'):
                continue
            utterance = event.get('utterance') or event['event_id']
            if utterance in excluded:
                continue
            item = utterances.get(utterance)
            if item is None:
                item = {'utterance': utterance, 'role': 'model' if role == 'assistant' else role,
                        'text': '', 'status': 'in_progress', 'first_cursor': event['cursor']}
                utterances[utterance] = item
                group['dialogue'].append(item)
            value = payload.get('text')
            if value is not None:
                if payload.get('delta', event['kind'] == 'transcript_delta'):
                    item['text'] += value
                else:
                    item['text'] = value
            if payload.get('final') or event['kind'] == 'transcript_final':
                item['status'] = payload.get('status', 'complete')
        elif event['kind'] == 'media':
            if event.get('media') and event['media']['id'] not in excluded:
                group['media'].append({**event['media'], 'source_cursor': event['cursor']})
        elif event['kind'] == 'interaction_end':
            group['complete'] = payload.get('status', 'complete') == 'complete'
        else:
            # Tool and delivery evidence remain plain labeled text, never function
            # parts or fabricated human dialogue. No word-level audibility guess.
            group['evidence'].append({'kind': event['kind'], 'utterance': event.get('utterance', ''),
                                      'source_at': event.get('source_at'), 'payload': payload,
                                      'source_cursor': event['cursor']})
    result = []
    for group in groups.values():
        if not group['dialogue'] and not group['evidence']:
            continue
        sources = group.pop('events')
        group['source_revision'] = digest(sources)
        group['source_ids'] = [e['event_id'] for e in sources]
        group['last_cursor'] = max(e['cursor'] for e in sources)
        # Candidate eligibility keeps establishing views and the newest correction
        # even in a long interaction. Immutable older source media stays recorded.
        unique_media = {}
        for media in group['media']:
            unique_media.setdefault(media['sha256'], media)
        media = list(unique_media.values())
        if len(media) <= 8:
            group['media'] = media
        else:
            corrections, references = [], []
            for source in sources:
                if source['kind'] not in ('transcript_delta', 'transcript_final', 'text'):
                    continue
                text = (source.get('payload', {}).get('text') or '').casefold()
                if re.search(r'\b(wrong|instead|correct|actually)\b|not that|no,', text):
                    corrections.append(source['cursor'])
                elif re.search(r'\b(this|that|point|here|look|remember)\b', text):
                    references.append(source['cursor'])
            if not corrections and not references:
                group['media'] = media[:4] + media[-4:]
            else:
                eligible = {m['id'] for m in media[:2] + media[-2:]}
                for cursor in corrections[::-1] + references:
                    # Keep both sides of an asynchronous cue, whose exact image
                    # exposure/transcript alignment is not established.
                    before = [m for m in media if m['source_cursor'] <= cursor]
                    after = [m for m in media if m['source_cursor'] > cursor]
                    for item in (before[-1:] + after[:1]):
                        if len(eligible) < 8:
                            eligible.add(item['id'])
                for item in media[:4] + media[-4:]:
                    if len(eligible) < 8:
                        eligible.add(item['id'])
                group['media'] = [m for m in media if m['id'] in eligible]
        group['dialogue'].sort(key=lambda d: d['first_cursor'])
        result.append(group)
    return sorted(result, key=lambda g: g['first_cursor'])


def verified_media_bytes(media: dict, media_root: Path) -> bytes:
    if not media.get('ready'):
        raise ValueError('media_not_ready')
    relative = Path(media['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('invalid_media_path')
    root = media_root.resolve()
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError('invalid_media_path')
    data = path.read_bytes()
    if len(data) != media['bytes'] or hashlib.sha256(data).hexdigest() != media['sha256']:
        raise ValueError('media_hash_mismatch')
    mime = media['mime_type']
    if mime not in ('image/png', 'image/jpeg'):
        raise ValueError('unsupported_history_media')
    return data


def _media_part(media: dict, data: bytes) -> list[dict]:
    mime = media['mime_type']
    return [{'text': canonical({'kind': 'remembered_view', 'id': media['id'],
                                'captured_at': media['captured_at'],
                                'meaning': 'Historical image previously sent to the model; not the current view.'})},
            {'inlineData': {'mimeType': mime, 'data': base64.b64encode(data).decode('ascii')}}]


def protected_ids(groups, recent_count=3):
    complete = [g['id'] for g in groups if g['complete']]
    recent = complete[-recent_count:] if recent_count else []
    return set(recent) | {g['id'] for g in groups if not g['complete']}


def image_limit(protected):
    return 4 if protected else 2


def block_of(group, *, media_root: Path, protected=False, selection=None, include_images=True) -> tuple[dict, list[str]]:
    """One exchange with all that is replayed of it, and why it is not complete, if so."""
    reasons = []
    ordered_turns = []
    for item in group['dialogue']:
        if not item['text']:
            continue
        ordered_turns.append((item['first_cursor'], {'role': item['role'], 'parts': [{'text': item['text']}]}))
        if item['status'] != 'complete':
            ordered_turns.append((item['first_cursor'], {'role': 'user', 'parts': [{'text': canonical({
                'kind': 'internal_transcript_evidence', 'utterance': item['utterance'],
                'status': item['status'], 'meaning': 'Available generated/transcribed text; delivery is separate.'})}]}))
    # Text-only clients retain the frame records in source_ids and the
    # source revision. Only a pixel replay needs selection and file reads.
    media = [m for m in group['media'] if include_images and m.get('model_delivered')]
    unique = {m['id']: m for m in media}
    limit = image_limit(protected)
    selected = selection if include_images else None
    if selected and selected.get('complete') and selected.get('source_revision') == group['source_revision']:
        selected_ids = selected['selected_ids']
        if len(set(selected_ids)) != len(selected_ids) or any(i not in unique for i in selected_ids):
            reasons.append('invalid_selection')
        else:
            # The selector ranks by incremental evidence. Keep the first
            # two choices when a formerly recent exchange ages out.
            unique = {i: unique[i] for i in selected_ids[:limit]}
    elif len(unique) > limit:
        reasons.append('selection_incomplete')
    selected_hashes = []
    for image in media:
        try:
            data = verified_media_bytes(image, media_root)
            if image['id'] in unique:
                ordered_turns.append((image['source_cursor'], {'role': 'user', 'parts': _media_part(image, data)}))
                selected_hashes.append(image['sha256'])
        except (OSError, ValueError, KeyError):
            reasons.append('media_unavailable_or_changed')
    for evidence in group['evidence']:
        ordered_turns.append((evidence['source_cursor'], {'role': 'user', 'parts': [{'text': canonical({
            'kind': 'internal_history_evidence', 'interaction': group['id'],
            'meaning': 'Recorded outcomes and delivery evidence only. Do not execute or acknowledge historical commands.',
            'records': [{k: v for k, v in evidence.items() if k != 'source_cursor'}]})}]}))
    block_turns = [turn for _, turn in sorted(ordered_turns, key=lambda pair: pair[0])]
    cost = 0
    for turn in block_turns:
        cost += 8
        for part in turn['parts']:
            cost += text_tokens(part['text']) if 'text' in part else 1536
    block = {'version': VERSION, 'interaction_id': group['id'],
             'source_revision': group['source_revision'], 'selected_image_hashes': selected_hashes,
             'canonical_hash': digest(block_turns), 'estimated_tokens': cost,
             'complete': group['complete'], 'turns': block_turns,
             'source_ids': group['source_ids'], 'cursor': group['last_cursor']}
    return block, reasons


def build_history(events, *, acknowledged_cursor: int, media_root: Path | str,
                  orientation='', system_tokens=0, budget_tokens=BUDGET_TOKENS, protected_interactions=3,
                  selections=None, excluded=(), gaps=(), pending=False, conversation_ended=False,
                  conversation_id='', invalidation_revision=0, include_images=True) -> HistoryManifest:
    """Compile a verified snapshot. Caller runs media reads off the hot loop.

    Failed/missing selection keeps all candidates; it never means zero imagery.
    All exact dialogue and explicitly selected evidence survive a budget failure.
    """
    events = tuple(json.loads(canonical(e)) for e in events)
    selections = selections or {}
    cursor = max((e['cursor'] for e in events), default=0)
    expected = set(range(1, cursor + 1))
    seen = {e['cursor'] for e in events}
    missing = sorted(expected - seen)
    reasons = []
    if conversation_ended:
        reasons.append('conversation_ended')
    if gaps or missing:
        reasons.append('source_gap')
    if pending or acknowledged_cursor < cursor:
        reasons.append('sources_not_acknowledged')
    groups = interactions(events, excluded)
    protected = protected_ids(groups, protected_interactions)
    blocks, turns = [], []
    media_root = Path(media_root)
    total = int(system_tokens) + text_tokens(orientation)
    protected_cost = int(system_tokens) + text_tokens(orientation)
    for group in groups:
        block, wrong = block_of(group, media_root=media_root, protected=group['id'] in protected,
                                selection=selections.get(group['id']), include_images=include_images)
        reasons += wrong
        total += block['estimated_tokens']
        if group['id'] in protected:
            protected_cost += block['estimated_tokens']
        blocks.append(block)
        turns.extend(block['turns'])
    if total > budget_tokens:
        reasons.append('protected_tail_too_large' if protected_cost > budget_tokens else 'compact_history_budget_exhausted')
    if orientation:
        turns.append({'role': 'user', 'parts': [{'text': orientation}, {'text':
            'Internal current state only. Historical dialogue is context; do not repeat greetings, replies or actions. Wait for new input.'}]})
        total += 48  # Orientation envelope and instruction, included in total budget.
        if total > budget_tokens and not any('budget' in r or 'too_large' in r for r in reasons):
            reasons.append('total_budget_exhausted')
    identity = {'version': VERSION, 'conversation_id': conversation_id, 'cursor': cursor,
                'blocks': [{k: v for k, v in b.items() if k != 'turns'} for b in blocks],
                'orientation': orientation, 'invalidation_revision': invalidation_revision,
                'excluded': sorted(excluded)}
    result = {**identity, 'revision': digest(identity), 'ready': not reasons,
              'reason': reasons[0] if reasons else None, 'reasons': list(dict.fromkeys(reasons)),
              'acknowledged_cursor': acknowledged_cursor, 'gaps': list(gaps) + missing,
              'protected_tail': [g['id'] for g in groups if g['id'] in protected],
              'estimated_tokens': total, 'budget_tokens': budget_tokens, 'turns': turns,
              'blocks': blocks, 'completeness': 'complete' if not reasons else 'incomplete'}
    return HistoryManifest(canonical(result))

"""Local intentions outlive turns; effect leases still belong to the runtime."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

TERMINAL = {'settled', 'cancelled', 'superseded'}


@dataclass(frozen=True, slots=True)
class Activity:
    id: str
    purpose: str
    revision: int = 1
    status: str = 'active'
    owner: str = 'primary'
    prerequisite: str | None = None
    successor: str | None = None
    task_ids: tuple[str, ...] = ()
    effect_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    answer: str = 'pending'
    outcome: str | None = None
    reason: str | None = None


class Activities:
    def __init__(self, *, changed=lambda value: None, revoke=lambda ident: None):
        self.items: dict[str, Activity] = {}
        self.operations = {}
        self.changed, self.revoke = changed, revoke
        self.revision = 0
        self.ready = True

    def _require_ready(self):
        if not self.ready:
            raise ValueError('Activity history is loading; retry after recovery')

    def _commit(self, value):
        self.items[value.id] = value
        self.revision += 1
        self.changed(asdict(value))
        return value

    def start(self, ident, purpose, *, prerequisite=None, evidence_ids=()):
        self._require_ready()
        if not isinstance(ident, str) or not 0 < len(ident) <= 128:
            raise ValueError('Invalid activity ID')
        if not isinstance(purpose, str) or not 0 < len(purpose.strip()) <= 2000:
            raise ValueError('Invalid purpose')
        old = self.items.get(ident)
        if old:
            if old.status in TERMINAL:
                raise ValueError('Activity is terminal; start a successor')
            if old.purpose != purpose or old.prerequisite != prerequisite:
                raise ValueError('Activity ID conflict')
            return old
        if len([a for a in self.items.values() if a.status not in TERMINAL]) >= 12:
            raise ValueError('Active activity capacity reached')
        if len(self.items) >= 1024:
            raise ValueError('Activity capacity reached')
        return self._commit(Activity(ident, purpose, prerequisite=prerequisite, evidence_ids=tuple(evidence_ids),
                                     status='proposed' if prerequisite else 'active'))

    def operation(self, request):
        self._require_ready()
        ident = request['operation_id']
        if not isinstance(ident, str) or not 0 < len(ident) <= 128:
            raise ValueError('Invalid operation ID')
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        if ident in self.operations:
            fingerprint, result = self.operations[ident]
            if fingerprint != digest:
                raise ValueError('Operation ID conflict')
            return result
        if len(self.operations) >= 4096:
            raise ValueError('Operation capacity reached')
        old = self.items.get(request.get('activity_id'))
        if old is None:
            raise ValueError('Unknown activity')
        if type(request.get('expected_revision')) is not int or old.revision != request['expected_revision']:
            return {'accepted': False, 'reason': 'revision_conflict', 'activity': asdict(old)}
        if old.status in TERMINAL:
            raise ValueError('Activity is terminal; start a successor')
        op = request.get('operation')
        reason = request.get('reason', 'primary request')
        if not isinstance(reason, str) or len(reason) > 512:
            raise ValueError('Invalid reason')
        if op == 'MERGE':
            # Purpose and ownership never change under a merge.
            note = request.get('note', '')
            if not isinstance(note, str) or len(note) > 2000:
                raise ValueError('Invalid note')
            state = request.get('state', old.status)
            if state not in ('active', 'waiting', 'paused', 'settled'):
                raise ValueError('Invalid activity state')
            new = replace(old, revision=old.revision+1, reason=note or old.reason,
                          status=state, answer='reported_complete' if state == 'settled' else old.answer)
        elif op in ('APPEND', 'REPLACE'):
            successor = request.get('successor_id')
            if successor == old.id or successor in self.items:
                raise ValueError('Successor must be a new activity')
            child = self.start(successor, request.get('purpose'),
                               prerequisite=old.id if op == 'APPEND' else None, evidence_ids=old.evidence_ids)
            new = replace(old, revision=old.revision+1, successor=child.id,
                          status='superseded' if op == 'REPLACE' else old.status,
                          answer='withdrawn' if op == 'REPLACE' else old.answer, reason=reason)
        elif op == 'CANCEL':
            new = replace(old, revision=old.revision+1, status='cancelled', answer='withdrawn', reason=reason)
        else:
            raise ValueError('Unknown activity operation')
        if op in ('CANCEL', 'REPLACE'):
            self._withdraw(old)
        self._commit(new)
        if new.status == 'settled':
            for child in tuple(self.items.values()):
                if child.prerequisite == new.id and child.status == 'proposed':
                    self._commit(replace(child, revision=child.revision+1, status='active'))
        result = {'accepted': True, 'activity': asdict(new)}
        self.operations[ident] = digest, result
        return result

    def _withdraw(self, activity):
        for ident in activity.effect_ids:
            self.revoke(ident)
        for child in tuple(self.items.values()):
            if child.prerequisite == activity.id and child.status not in TERMINAL:
                self._withdraw(child)
                self._commit(replace(child, revision=child.revision+1, status='cancelled', answer='withdrawn',
                                     reason='prerequisite withdrawn'))

    def attach(self, ident, *, task=None, effect=None):
        self._require_ready()
        old = self.items[ident]
        if old.status not in ('active', 'waiting'):
            raise ValueError('Activity is not executable')
        tasks = tuple(dict.fromkeys((*old.task_ids, *([task] if task else []))))
        effects = tuple(dict.fromkeys((*old.effect_ids, *([effect] if effect else []))))
        if (tasks, effects) == (old.task_ids, old.effect_ids):
            return old
        return self._commit(replace(old, revision=old.revision+1, task_ids=tasks, effect_ids=effects,
                                    status='waiting' if task else old.status))

    def for_task(self, task):
        return next((a for a in self.items.values() if task in a.task_ids), None)

    def reject_task(self, task, reason='Task admission rejected', *, withdraw_result=False):
        """Release a single task without cancelling other work."""
        old = self.for_task(task)
        if old is None or old.status in TERMINAL:
            return
        tasks = tuple(t for t in old.task_ids if t != task)
        empty = not tasks and not old.effect_ids
        if withdraw_result:
            old = replace(old, outcome=None, answer='pending')
        self._commit(replace(old, revision=old.revision+1, task_ids=tasks,
                             status='cancelled' if empty else 'waiting' if tasks else 'active',
                             answer='withdrawn' if empty else old.answer, reason=reason))

    def result(self, task, outcome, *, evidence_ids=()):
        old = self.for_task(task)
        if old is None or old.status in TERMINAL:
            return False
        if old.outcome == outcome:
            return True
        sources = tuple(dict.fromkeys((*old.evidence_ids, *evidence_ids)))
        self._commit(replace(old, revision=old.revision+1, outcome=outcome[:6500], status='active', evidence_ids=sources))
        return True

    def delivery(self, ident, state):
        old = self.items.get(ident)
        if old is None or old.status in TERMINAL or old.answer == 'withdrawn':
            return
        if state not in ('offered', 'delivery_unknown', 'reported_complete'):
            raise ValueError('Invalid delivery state')
        self._commit(replace(old, revision=old.revision+1, answer=state,
                             status='settled' if state == 'reported_complete' else old.status))
        if state == 'reported_complete':
            for child in tuple(self.items.values()):
                if child.prerequisite == ident and child.status == 'proposed':
                    self._commit(replace(child, revision=child.revision+1, status='active'))

    def restore(self, records):
        # Host recovery never replays speech, effects, or queued offers.
        for record in records:
            if record['id'] in self.items:
                continue
            fields = {k: v for k, v in record.items() if k in Activity.__dataclass_fields__}
            for key in ('task_ids', 'effect_ids', 'evidence_ids'):
                fields[key] = tuple(fields.get(key, ()))
            old = Activity(**fields)
            if old.status not in TERMINAL:
                old = replace(old, revision=old.revision+1, status='paused', effect_ids=(),
                              answer='delivery_unknown' if old.answer == 'offered' else old.answer,
                              reason='host restarted; execution needs reconciliation')
            self._commit(old)

"""Freeze common references without taking ownership of sensors or durable state."""
import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Situation:
    epoch: str
    revision: str
    sections: tuple[tuple[str, str], ...]

    def data(self):
        return {key: json.loads(value) for key, value in self.sections}


def freeze(epoch, sections):
    # A complete snapshot covers every category, with explicitly bounded content.
    # Source IDs stay intact (the coordination contract limits them to 128 chars).
    def bounded(value, text_limit, item_limit, key=''):
        if isinstance(value, str):
            return value if len(value) <= text_limit else value[:text_limit] + ' [truncated]'
        if isinstance(value, (list, tuple)):
            # Conversation is chronological: preserve the latest exchanges
            # when the shared projection budget shrinks, still in that order.
            selected = value[-item_limit:] if key == 'conversation' else value[:16 if key == 'activities' else item_limit]
            return [bounded(item, text_limit, item_limit)
                    for item in selected]
        if isinstance(value, dict):
            return {name: bounded(item, text_limit, item_limit, name) for name, item in value.items()}
        return value

    for limit, items in ((1200, 16), (600, 8), (256, 4), (128, 2)):
        selected = bounded(sections, limit, items)
        selected['projection_limits'] = {'text_characters': limit, 'list_items': items, 'activity_items': 16,
                                         'coverage': 'bounded selection; full records remain with their owners'}
        encoded = tuple((key, json.dumps(value, sort_keys=True, ensure_ascii=False))
                        for key, value in selected.items())
        if sum(len(value.encode()) for _, value in encoded) <= 28000:
            break
    revision = hashlib.sha256(repr(encoded).encode()).hexdigest()[:20]
    return Situation(epoch, revision, encoded)

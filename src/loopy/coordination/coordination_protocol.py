"""Shared schema boundary. No credentials, media, or provider-specific objects."""
from __future__ import annotations

import asyncio
import json
import struct

from jsonschema import Draft7Validator

from loopy.operator.sidechannel import unique_object
from loopy.paths import CHECKOUT_ROOT

MAX_MESSAGE = 65_536
SCHEMA_PATH = CHECKOUT_ROOT / 'coordinator/protocol/envelope.schema.json'
VALIDATOR = Draft7Validator(json.loads(SCHEMA_PATH.read_text()))


def _finite(value):
    raise ValueError('Non-finite JSON')


def decode(raw: bytes, *, envelope=True):
    if not 0 < len(raw) <= MAX_MESSAGE:
        raise ValueError('Message size')
    value = json.loads(raw, object_pairs_hook=unique_object, parse_constant=_finite)
    if not isinstance(value, dict):
        raise ValueError('Object required')
    # JSON numeric overflow (1e999) bypasses parse_constant.
    json.dumps(value, allow_nan=False)
    if envelope:
        VALIDATOR.validate(value)
    return value


def encode(value: dict, *, envelope=True):
    if envelope:
        VALIDATOR.validate(value)
    raw = json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
    if not 0 < len(raw) <= MAX_MESSAGE:
        raise ValueError('Message size')
    return struct.pack('!I', len(raw)) + raw


async def read_message(reader: asyncio.StreamReader):
    size, = struct.unpack('!I', await reader.readexactly(4))
    if not 0 < size <= MAX_MESSAGE:
        raise ValueError('Message size')
    return decode(await reader.readexactly(size))

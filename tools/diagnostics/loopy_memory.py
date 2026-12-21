#!/usr/bin/env python3
"""Save/search explicitly selected media through Loopy's existing coordinator."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import mimetypes
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from loopy.operator.sidechannel import private_directory  # noqa: E402
from loopy.runtime.session import Paths, coordinator_request, load_config  # noqa: E402


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--socket', type=Path)
    p.add_argument('--database', type=Path, help='Must match the running coordinator database')
    p.add_argument('--id', help='Reuse after an unknown mutation outcome')
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('save', 'search'):
        command = sub.add_parser(name)
        command.add_argument('text')
        command.add_argument('--media', type=Path)
        command.add_argument('--mime-type')
        command.add_argument('--duration-ms', type=float, help='Required for selected audio/video clips')
        command.add_argument('--clip-start-ms', type=float)
        command.add_argument('--captured-at-ms', type=float, help='Capture time, default file mtime')
    correct = sub.add_parser('correct')
    correct.add_argument('memory_id')
    correct.add_argument('text')
    forget = sub.add_parser('forget')
    forget.add_argument('memory_id')
    sub.add_parser('status')
    return p


async def run(args):
    config = load_config(Paths())
    socket = args.socket or Path(config['coordination_socket'] + '.console')
    database = args.database or Path(config['settings'].get('coordination_database') or
                                     Path.home() / '.local/share/loopy/coordinator/state.sqlite')
    ident = args.id or str(uuid.uuid4())
    payload = {'id': ident, 'command': {'save': 'memory_add', 'search': 'memory_recall',
               'correct': 'memory_correct', 'forget': 'memory_forget', 'status': 'status'}[args.command]}
    if hasattr(args, 'text'):
        payload['query' if args.command == 'search' else 'text'] = args.text
    if hasattr(args, 'memory_id'):
        payload['memory_id'] = args.memory_id
    staged = None
    if getattr(args, 'media', None):
        path = args.media.expanduser().resolve(strict=True)
        if not path.is_file() or not 0 < path.stat().st_size <= 8 * 1024 * 1024:
            raise ValueError('Selected media must be a file of at most 8 MiB')
        inbox = database.parent / 'media-inbox'
        private_directory(inbox)
        filename = hashlib.sha256(ident.encode()).hexdigest()[:32] + '.media'
        staged = inbox / filename
        data = await asyncio.to_thread(path.read_bytes)
        try:
            fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'wb') as out:
                out.write(data)
        except FileExistsError:
            if staged.is_symlink() or staged.read_bytes() != data:
                raise ValueError('Request ID already stages different media') from None
        mime = args.mime_type or mimetypes.guess_type(path)[0]
        if mime == 'audio/x-wav':
            mime = 'audio/wav'
        payload['media'] = [{'file': filename, 'mimeType': mime,
                             'capturedAt': args.captured_at_ms if args.captured_at_ms is not None else path.stat().st_mtime*1000,
                             **({'durationMs': args.duration_ms} if args.duration_ms is not None else {}),
                             **({'clipStartMs': args.clip_start_ms} if args.clip_start_ms is not None else {})}]
        payload['source'] = 'operator_selected_media'
        payload['observedAt'] = payload['media'][0]['capturedAt']
    try:
        result = await coordinator_request(socket, payload, timeout=15)
    except (OSError, TimeoutError, ValueError):
        return {'accepted': False, 'status': 'unknown', 'request_id': ident,
                'hint': 'Inspect request_status before retrying with the same --id. Staged media remains private.'}
    if staged:
        staged.unlink(missing_ok=True)
    return result


if __name__ == '__main__':
    print(json.dumps(asyncio.run(run(parser().parse_args())), indent=2))

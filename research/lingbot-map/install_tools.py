#!/usr/bin/env python3
"""Install the tested tool snapshot into an external, private trial directory."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent.parent


def plan(destination):
    destination = destination.expanduser().resolve()
    if destination == REPOSITORY or REPOSITORY in destination.parents:
        raise ValueError('Use a trial directory outside this repository; runtime data is private.')
    manifest = json.loads((HERE/'source-manifest.json').read_text())
    changes = []
    for item in manifest['files']:
        name = item['name']
        if Path(name).name != name:
            raise ValueError('Invalid source filename in manifest.')
        source = HERE/'tools'/name
        if hashlib.sha256(source.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Snapshot hash mismatch: {name}')
        target = destination/name
        if target.is_symlink():
            raise ValueError(f'Refusing to replace a symlink: {target}')
        if target.exists() and not target.is_file():
            raise ValueError(f'Target is not a regular file: {target}')
        status = 'missing' if not target.exists() else (
            'same' if hashlib.sha256(target.read_bytes()).hexdigest() == item['sha256'] else 'changed')
        changes.append((source, target, status))
    return destination, changes


def install(destination, *, dry_run=False, check=False):
    destination, changes = plan(destination)
    differing = [(s, t, state) for s, t, state in changes if state != 'same']
    for _, target, state in differing:
        print(f'{state}: {target.name}')
    if check or dry_run:
        print(f'{len(differing)} of {len(changes)} files need installation; no files written.')
        return bool(differing) if check else False
    if not differing:
        print('Installed tools match the snapshot.')
        return False
    os.umask(0o077)
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    backup = destination/'tool-backups'/(
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid.uuid4().hex[:6])
    for source, target, status in differing:
        if status == 'changed':
            backup.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copy2(target, backup/target.name)
        temporary = target.with_name('.'+target.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            temporary.write_bytes(source.read_bytes())
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f'Installed {len(differing)} source files into {destination}.')
    if backup.exists():
        print(f'Previous source files: {backup}')
    print('Captures, results, dependencies and running services were not changed.')
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--check', action='store_true', help='Exit 1 when installed source differs.')
    args = parser.parse_args()
    try:
        return int(install(args.destination, dry_run=args.dry_run, check=args.check))
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    raise SystemExit(main())

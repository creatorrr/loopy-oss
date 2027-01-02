#!/usr/bin/env python3
"""One-command Loopy launch, independent basic controls and session configuration."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from loopy.operator.sidechannel import private_directory, request  # noqa: E402
from loopy.runtime.config import (  # noqa: E402
    ROOT,
    catalog,
    disk_check,
    feature_rows,
    readiness,
)
from loopy.runtime.session import (  # noqa: E402
    Paths,
    basic_control,
    envelope,
    find_robot,
    load_config,
    runtime_status,
    serve_manager,
)


def _album_arguments(p):
    """Here and not beside the page: that loads the pictures' library, for which neither ``loopy end`` nor any other command should wait."""
    p.add_argument("--strike", nargs="+", default=[], metavar="ID", help="Take pictures out for good, also from her store")
    p.add_argument("--hide", nargs="+", default=[], metavar="ID", help="Put pictures away. The files stay")
    p.add_argument("--show", nargs="+", default=[], metavar="ID", help="Bring back what was put away")
    p.add_argument("--all", action="store_true", help="Also those that were put away")
    p.add_argument("--add", type=Path, metavar="FILE", help="Put in a picture that she has not taken herself")
    p.add_argument("--line", default="", help="What stands under it")
    p.add_argument("--words", nargs="+", default=[], help="Words by which she finds it again: hat, frog")
    p.add_argument("--who", nargs="+", default=[], help="Who is in it")
    p.add_argument("--when", type=datetime.fromisoformat, help="When it was taken, as 2026-05-04 16:30. Now by default")
    p.add_argument("--no-open", action="store_true", help="Only write the page")
    p.add_argument("--yes", action="store_true", help="Strike without being asked")
    p.add_argument("--folder", type=Path, help="Another book than hers")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json', action='store_true')
    p.add_argument('--id', default=None)
    sub = p.add_subparsers(dest='command')
    sub.add_parser('demo', help='Open the offline speech and mirroring comparison player')
    models = sub.add_parser('models', help='Install pinned Loopy weights')
    models.add_argument('action', choices=['download'])
    models.add_argument('--with-base', action='store_true', help='Also cache Gemma E4B and Whisper')
    sim = sub.add_parser('sim', help='Render a seeded offline body gym rollout')
    sim.add_argument('--output', type=Path, default=Path('loopy-demo.html'))
    sim.add_argument('--seed', type=int, default=30000)
    sim.add_argument('--desk', action='store_true', help='Render with MuJoCo (needs OpenGL)')
    sim.add_argument('--open', action='store_true', help='Open the rollout in a browser')
    sub.add_parser('play', help='Prepare the motors and wake Loopy')
    end = sub.add_parser('end', help='Tuck Loopy, verify motor release and close the app')
    end.add_argument('--bare', action='store_true', help='You have looked and she has no hat on, whatever the sensor in it says')
    sub.add_parser('status', help='Show progress and anything that needs attention')
    hats = sub.add_parser('hats', help='Show in big letters whether her hat is on, and learn its sensor. Moves nothing')
    hats.add_argument('--forget', action='store_true', help='Learn another sensor')
    history = sub.add_parser('history', help='Search what was said and seen on other days, on this computer alone: search, build, close, forget, status, setup', add_help=False)
    history.add_argument('words', nargs=argparse.REMAINDER)
    chest = sub.add_parser('chest', help='Tell the app where the screen on her chest is, and try it. Moves nothing')
    chest.add_argument('--at', metavar='ADDRESS', help='Its address in the home network')
    for name, what in (('--show', 'These words, as a message'), ('--word', 'This word, as in the guessing game')):
        chest.add_argument(name, help=what)
    chest.add_argument('--asleep', action='store_true', help='What it shows while she sleeps')
    _album_arguments(sub.add_parser('album', help='Open Loopy’s photo album, strike a picture out of it or put one away'))
    feedback = sub.add_parser('feedback', help='Read private notes for Loopy’s programmers')
    feedback.add_argument('--limit', type=int, default=20)
    for command in ('start', 'snapshot', 'config', 'wake', 'sleep', 'interrupt', 'tui', 'manager', 'ensure-manager', 'logs', 'autonomy-pause', 'autonomy-resume'):
        sub.add_parser(command)
    for command in ('stop', 'restart'):
        sp = sub.add_parser(command)
        sp.add_argument('--adopt', action='store_true', help='Explicitly adopt an externally launched backend')
    apply = sub.add_parser('apply')
    apply.add_argument('--config', type=Path, help='Complete settings object or saved configuration JSON')
    apply.add_argument('--set', action='append', default=[], metavar='KEY=JSON')
    apply.add_argument('--revision', type=int, required=True)
    apply.add_argument('--adopt', action='store_true')
    receipt = sub.add_parser('receipt')
    receipt.add_argument('request_id')
    hardware = sub.add_parser('hardware')
    hardware.add_argument('action', choices=['inspect', 'release_antennas', 'enable_motors', 'release_all', 'recover_motors'])
    check = sub.add_parser('check', help='Run a private, bounded Mac play session')
    check.add_argument('mode', nargs='?', choices=['scripted', 'interactive', 'explore', 'objects', 'audio', 'voice'], default='scripted')
    check.add_argument('--camera', action='store_true', help='Record a cropped view of Loopy with the MacBook camera')
    check.add_argument('--seconds', type=int, choices=range(15, 421), metavar='15..420')
    doctor = sub.add_parser('doctor')
    doctor.add_argument('--no-robot', action='store_true', help='Only local installation and configuration checks')
    return p


async def manager_request(paths, payload):
    return await request(paths.socket, payload, timeout=8, max_packet=262144)


async def ensure_manager(paths):
    try:
        response = await manager_request(paths, {'id': str(uuid.uuid4()), 'command': 'status'})
        if response.get('schema_version') != 1:
            raise RuntimeError('Incompatible manager')
        return
    except (ConnectionRefusedError, FileNotFoundError):
        pass
    private_directory(paths.runtime)
    log = (paths.runtime / 'manager.log').open('ab')
    try:
        subprocess.Popen([sys.executable, '-m', 'loopy.operator.cli', 'manager'],
                         cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True, close_fds=True)
    finally:
        log.close()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            await manager_request(paths, {'id': str(uuid.uuid4()), 'command': 'status'})
            return
        except (ConnectionRefusedError, FileNotFoundError):
            await asyncio.sleep(.1)
    raise RuntimeError('Manager did not start; inspect manager.log')


async def snapshot(paths):
    try:
        return await manager_request(paths, {'id': str(uuid.uuid4()), 'command': 'status'})
    except (OSError, TimeoutError, ConnectionError):
        config = load_config(paths)
        status = await runtime_status(config)
        applied = (status or {}).get('configuration', {}).get('settings')
        return envelope({'manager': {'progress': 'unavailable', 'managed': False},
                         'config': config, 'runtime': status, 'applied': applied,
                         'features': feature_rows(config['settings'], applied, status),
                         'catalog': catalog(), 'fallback': True})


async def doctor(paths, *, no_robot=False):
    config = load_config(paths)
    checks = []
    def add(name, ok, hint='', **details):
        checks.append({'name': name, 'ok': ok, 'hint': hint, **details})
    add('python_environment', Path(sys.executable).exists(), 'Run uv sync')
    add('pi_installation', (ROOT / 'coordinator/node_modules/@earendil-works/pi-coding-agent/dist/cli.js').exists(), 'Run pnpm install in coordinator')
    build = ROOT / 'coordinator/dist/operator/pi-extension.js'
    sources = list((ROOT / 'coordinator/src').rglob('*.ts')) + [ROOT / 'coordinator/package.json', ROOT / 'coordinator/pnpm-lock.yaml']
    fresh = build.exists() and all(p.stat().st_mtime <= build.stat().st_mtime for p in sources)
    add('coordinator_build', fresh, 'Run pnpm build in coordinator')
    blocked = await asyncio.to_thread(readiness, config['settings'])
    for key, problem in blocked.items():
        add(key, False, problem['remedy'], error=problem['reason'])
    if not blocked:
        add('configured_assets_and_credentials', True)
    if config['settings']['face_tracking'] and config['settings'].get('body_mirror_tilt'):
        from loopy.perception.puppy_tilt import SDKFaceDetector
        add('face_detector', bool(await asyncio.to_thread(SDKFaceDetector.model_file)), 'Run loopy models download, or Loopy cannot follow faces')
    disk = disk_check(paths.session_root)
    add('recording_disk', disk['writable'] and disk['free_bytes'] > 0, 'Select a writable recording destination with free space', **disk)
    idle = False
    try:
        reply = await manager_request(paths, {'id': str(uuid.uuid4()), 'command': 'status'})
        state = reply.get('result') or {}
        manager = state.get('manager') or {}
        idle = bool(reply.get('ok') and manager and not manager.get('managed') and
                    not manager.get('operation') and not state.get('runtime'))
        add('manager', bool(reply.get('ok') and manager))
    except FileNotFoundError:
        idle = not Path(config['control_socket']).exists()
        add('manager', None, 'Starts with loopy play', state='idle')
    except (OSError, TimeoutError):
        add('manager', False, 'Run loopy ensure-manager and check the manager log')
    for name, path in [('control_socket', config['control_socket']), ('coordinator_socket', config['coordination_socket'] + '.console')]:
        try:
            if name == 'control_socket':
                result = await request(Path(path), {'id': str(uuid.uuid4()), 'command': 'status'}, timeout=2)
            else:
                from loopy.runtime.session import coordinator_request
                result = await coordinator_request(Path(path), {'id': str(uuid.uuid4()), 'command': 'status'}, timeout=2)
            add(name, bool(result and result.get('ok') is not False), 'Inspect the backend log', path=path)
        except FileNotFoundError:
            if idle:
                add(name, None, 'Starts with loopy play', state='idle', path=path)
            else:
                add(name, False, 'Inspect the backend log', path=path)
        except (OSError, ValueError, TimeoutError, ConnectionError):
            add(name, False, 'Start Loopy or inspect the backend log', path=path)
    if not no_robot:
        try:
            await asyncio.to_thread(find_robot, config)
            add('robot_identity', True)
        except Exception as exc:
            add('robot_identity', False, str(exc) or 'Check power, LAN, configured host and hardware identity', error=type(exc).__name__)
    return envelope({'checks': checks, 'ready': all(c['ok'] or c.get('state') == 'idle' for c in checks)})


def feedback_notes(limit):
    """Read recent notes locally, including while Play is stopped."""
    from contextlib import closing
    from datetime import UTC, datetime

    if not 1 <= limit <= 100:
        raise ValueError('Choose a limit from 1 to 100')
    path = Path(os.environ.get('LOOPY_PLAY_DATABASE', Path.home() / '.local/share/loopy/play/state.sqlite'))
    if not path.exists():
        return []
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=2)) as db:
            rows = db.execute("SELECT data FROM objects WHERE kind='feedback' ORDER BY rowid DESC LIMIT ?", (limit,))
            notes = [json.loads(row[0]) for row in rows]
    except sqlite3.Error as exc:
        raise RuntimeError('Cannot read the local Play database') from exc
    return [dict(id=n['id'], at=datetime.fromtimestamp(n['at']/1000, UTC).isoformat(),
                 source=n['source'], note=n['note']) for n in notes]


async def execute(args, paths):
    ident = args.id or str(uuid.uuid4())
    command = args.command
    if command == 'feedback':
        return envelope({'notes': feedback_notes(args.limit)}, ident=ident)
    if command == 'check':
        from loopy.operator.partner import check
        return envelope(await check(args, paths), ident=ident)
    if command == 'manager':
        await serve_manager(paths)
        return envelope({'stopped': True})
    if command == 'doctor':
        return await doctor(paths, no_robot=args.no_robot)
    if command in ('status', 'snapshot'):
        return await snapshot(paths)
    if command == 'config':
        return envelope(load_config(paths))
    if command in ('wake', 'sleep', 'interrupt'):
        return await basic_control(load_config(paths), command, ident)
    await ensure_manager(paths)
    if command == 'ensure-manager':
        return envelope({'ready': True})
    payload = {'id': ident, 'command': command.replace('-', '_') if command else 'start'}
    if command == 'receipt':
        payload.update(command='request_status', request_id=args.request_id)
    elif command == 'apply':
        settings = load_config(paths)['settings']
        if args.config:
            imported = json.loads(args.config.read_text())
            settings = imported.get('settings', imported)
        for item in args.set:
            key, sep, text = item.partition('=')
            if not sep:
                raise ValueError('--set requires KEY=JSON')
            try:
                settings[key] = json.loads(text)
            except json.JSONDecodeError:
                settings[key] = text
        payload.update(settings=settings, expected_revision=args.revision, adopt=args.adopt)
    elif command in ('stop', 'restart'):
        payload['adopt'] = args.adopt
    elif command == 'end':
        if args.bare:
            payload['bare'] = True
        elif not args.json and hat_on(await runtime_status(load_config(paths))):
            print('She has her hat on, and waits for somebody to take it off.', file=sys.stderr, flush=True)
    elif command == 'hardware':
        payload['action'] = args.action
    result = await manager_request(paths, payload)
    if command in ('play', 'end') and result['ok']:
        if result['result']['status'] == 'pending' and not args.json:
            print('Starting Loopy. Loading the local model can take a minute.' if command == 'play'
                  else 'Putting Loopy away and checking motor release.', file=sys.stderr, flush=True)
        deadline = time.monotonic() + (420 if command == 'play' else 110)
        while result['result']['status'] == 'pending' and time.monotonic() < deadline:
            await asyncio.sleep(.35)
            result = await manager_request(paths, {'id': str(uuid.uuid4()), 'command': 'request_status',
                                                   'request_id': ident})
            if not result['ok']:
                return result
        receipt = result['result']
        if receipt['status'] != 'completed':
            return envelope(error=receipt.get('error', 'outcome_unknown'), ident=ident,
                            hint=receipt.get('hint', f'Inspect loopy receipt {ident} and loopy status'))
        return envelope(receipt['result'], ident=ident)
    if command is None and (result['ok'] or result.get('error') == 'operation_in_progress'):
        # Startup belongs to the manager. Open the UI immediately, including
        # when another terminal already started an operation, so cold model
        # loading never looks like a hung CLI.
        print('Opening Pi; /loopy shows startup progress and controls.', file=sys.stderr, flush=True)
        launch_pi(paths)
    return result


def hat_on(runtime):
    hat = (runtime or {}).get('hat') or {}
    return hat.get('last_word') == 'on' and not hat['said_to_be_bare']


def launch_pi(paths):
    config = load_config(paths)
    os.environ['LOOPY_MANAGER_SOCKET'] = str(paths.socket)
    os.environ['LOOPY_CONTROL_SOCKET'] = config['control_socket']
    os.environ['LOOPY_CONSOLE_SOCKET'] = config['coordination_socket'] + '.console'
    os.environ.pop('LOOPY_OPEN_DASHBOARD', None)
    os.execv(str(ROOT / 'scripts/loopy_pi.sh'), [str(ROOT / 'scripts/loopy_pi.sh')])


def play_message(command, result):
    if command == 'end':
        return {'disabled': 'Loopy is tucked away. All nine motors are off. The power switch stays on.',
                'simulator': 'Loopy left the simulator.'}.get(
                    result.get('torque'), 'No app is running. Motor state is unconfirmed.')
    if command == 'play':
        text = 'Loopy is already awake.' if result.get('attached') else 'Loopy is awake.'
        if result.get('blocked'):
            text += ' Unavailable features include ' + ', '.join(sorted(result['blocked'])) + '. See loopy status.'
        return text + ' Say “go to sleep” for a nap, or run loopy end to put Loopy away.'

    manager = result['manager']
    runtime = result.get('runtime')
    if manager.get('operation'):
        text = f"Loopy is {manager['progress']}."
    elif runtime is None:
        text = ('The app is unreachable. Check loopy logs.' if manager.get('managed') else
                'Loopy is stopped. Run loopy play to wake up.')
    else:
        text = f"Loopy is {runtime['state']}. Body is {(runtime.get('body') or {}).get('state', 'unknown')}."
        if runtime['state'] == 'asleep' and (runtime.get('wake') or {}).get('ready'):
            text += ' Say “Hey Loopy” to wake up.'
        if manager.get('managed'):
            text += ' Run loopy end to put Loopy away.'
        if hat := runtime.get('hat'):
            text += f"\nHer hat is {'on' if hat['state'] == 'on' else 'off' if hat['state'] == 'off' else 'nobody knows where'}."
            text += ''.join(f' {hat[key]}.'.replace('..', '.') for key in ('stays_up', 'why') if hat.get(key))
        if chest := runtime.get('chest'):
            text += f"\nThe screen on her chest {'is there' if chest['screen'] else 'does not answer'}" + (f", {chest['battery']} percent left" if chest.get('battery') is not None else '') + '.'
            text += f" {chest['why']}.".replace('..', '.') if chest.get('why') else ''
    for row in result.get('features', []):
        if row['state'] in ('Blocked', 'Fault'):
            text += f"\n{row['label']} is {row['state'].lower()} ({row['reason']})."
            if row.get('remedy'):
                text += ' ' + row['remedy']
    return text


def doctor_message(result):
    """What is there, what is missing and what to do about it. The whole of it is in ``--json``."""
    text = [f"{'--' if c['ok'] is None else 'ok' if c['ok'] else 'NO'}  {c['name'].replace('_', ' ')}{'' if c['ok'] else ': ' + c['hint']}" for c in result['checks']]
    wrong = sum(c['ok'] is False for c in result['checks'])
    return '\n'.join([*text, 'Ready.' if result['ready'] else f"Not ready. {wrong} thing{'s' * (wrong != 1)} to mend, marked NO."])


def main():
    if sys.argv[1:2] == ['history']:  # it has words and switches of its own, --help too, which the parser here would refuse
        from loopy.history.__main__ import main as history
        return history(sys.argv[2:] or ['--help'])
    args = parser().parse_args()
    if args.command in ('demo', 'sim', 'models'):
        from loopy.operator.lab import run_lab
        return run_lab(args)
    paths = Paths()
    if args.command == 'tui':
        launch_pi(paths)
    if args.command == 'album':
        from loopy.operator.album import main as open_album
        return open_album(args)
    if args.command == 'history':
        from loopy.history.__main__ import main as history
        return history(args.words or ['--help'])
    if args.command == 'chest':
        from loopy.operator.chest import main as try_chest
        return try_chest(args)
    if args.command == 'hats':
        from loopy.operator.hats import main as show_hats
        show_hats(forget=args.forget)
        return 0
    try:
        result = asyncio.run(execute(args, paths))
    except (OSError, ValueError, RuntimeError, TimeoutError, ConnectionError) as exc:
        result = envelope(error=type(exc).__name__, hint=str(exc), ident=args.id)
    if args.json:
        print(json.dumps(result, allow_nan=False))
    elif not result['ok']:
        print(f"{result['error']}: {result['hint']}")
    elif args.command in ('play', 'end', 'status'):
        print(play_message(args.command, result['result']))
    elif args.command == 'logs':
        print(result['result']['text'])
    elif args.command == 'doctor':
        print(doctor_message(result['result']))
    elif args.command == 'apply':
        print(f"Saved as revision {args.revision + 1}. The app starts again with it, which can take a minute, and leaves Loopy asleep.\n"
              f"To see whether it did: loopy receipt {result.get('id')}")
    elif args.command == 'feedback':
        notes = result['result']['notes']
        if not notes:
            print('No feedback recorded yet.')
        for n in notes:
            note = ''.join(c if c.isprintable() else ' ' for c in n['note'])
            print(f"{n['at']}  {n['source']}  {note}")
    elif args.command in ('start', 'stop', 'restart', 'hardware', 'autonomy-pause', 'autonomy-resume'):
        print(f"{result.get('id')}: {json.dumps(result['result'])}\nInspect with loopy receipt {result.get('id')}")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

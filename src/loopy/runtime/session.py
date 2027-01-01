"""Recoverable local session manager. The robot host remains the only SDK owner."""
from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import uuid
from pathlib import Path

from loopy.operator.sidechannel import (
    Sidechannel,
    default_socket,
    private_directory,
    request,
)
from loopy.runtime.config import (
    NO_HOST,
    NO_ROBOT,
    ROOT,
    app_arguments,
    defaults,
    effective,
    feature_rows,
    imported_settings,
    named_robot,
    readiness,
    validate,
)
from loopy.runtime.hardware import verify_fold


def envelope(result=None, *, error=None, hint=None, ident=None):
    value = {'schema_version': 1, 'ok': error is None}
    if error is None:
        value['result'] = result
    else:
        value.update(error=error, hint=hint or 'Inspect loopy status and doctor')
    if ident:
        value['id'] = ident
    return value


class Paths:
    def __init__(self):
        self.config_dir = Path(os.environ.get('LOOPY_CONFIG_HOME', str(Path.home() / '.config/loopy')))
        self.config = self.config_dir / 'config.json'
        existing = Path(f'/tmp/loopy-{os.getuid()}')
        saved_runtime = None
        if self.config.exists():
            saved_runtime = Path(json.loads(self.config.read_text())['control_socket']).parent
        self.runtime = Path(os.environ.get('LOOPY_RUNTIME_DIR', str(saved_runtime or
            (existing if (existing / 'control.sock').exists() else default_socket().parent))))
        self.socket = self.runtime / 'session.sock'
        self.identity = self.runtime / 'manager.json'
        self.state = self.config_dir / 'session-state.sqlite'
        self.session_root = Path(os.environ.get('LOOPY_SESSION_ROOT', str(Path.home() / 'loopy-data/sessions')))


def atomic_json(path: Path, value):
    private_directory(path.parent)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def managed_recording(folders, process_group: int) -> str | None:
    """Identify the recording by the launched process, even during side-camera checks."""
    for folder in folders:
        if not folder.name.endswith('-managed'):
            continue
        try:
            pid = int((folder / 'app.pid').read_text())
            if pid > 0 and os.getpgid(pid) == process_group:
                return str(folder)
        except (OSError, ValueError, OverflowError):
            continue
    return None


def process_identity(pid: int) -> dict | None:
    try:
        if sys.platform == 'darwin':
            # A shell launcher may exec Python. Compare creation time across exec.
            row = subprocess.run(['/bin/ps', '-p', str(pid), '-o', 'stat=,lstart='],
                                 capture_output=True, text=True, env=os.environ | {'LC_ALL': 'C'})
            fields = row.stdout.split()
            if row.returncode or len(fields) < 6 or 'Z' in fields[0]:
                return None
            return {'pid': pid, 'start': ' '.join(fields[1:])}
        raw = Path(f'/proc/{pid}/stat').read_text()
        tail = raw[raw.rindex(')') + 2:].split()
        if tail[0] == 'Z':
            return None
        return {'pid': pid, 'start': tail[19],
                'cmdline': Path(f'/proc/{pid}/cmdline').read_bytes().hex(),
                'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError, ValueError, IndexError):
        return None


def matches_process(identity: dict | None) -> bool:
    return bool(identity and process_identity(identity['pid']) == identity)


def load_config(paths: Paths) -> dict:
    if paths.config.exists():
        value = json.loads(paths.config.read_text())
        if value.get('schema_version') != 1:
            raise ValueError('Unsupported Loopy configuration version')
        # Until somebody applies settings, and while no app runs, whoever corrects the robot in .env is heard.
        first = value.get('revision') == 0 and sys.platform == 'darwin' and not Path(value['control_socket']).exists()
        value['settings'] = validate(value['settings'] | (named_robot() if first else {}), saved=True)
        return value
    if sys.platform == 'darwin':
        from loopy.runtime.config import play_defaults
        settings = play_defaults()
    else:
        settings = defaults()
    control, coordination = paths.runtime / 'control.sock', paths.runtime / 'coordination.sock'
    # Import only a live recorded process, never a historical session's flags.
    if paths.session_root.exists():
        for folder in sorted(paths.session_root.iterdir(), reverse=True):
            try:
                pid = int((folder / 'app.pid').read_text())
                identity = process_identity(pid)
                if not identity or b'app-trace' not in bytes.fromhex(identity.get('cmdline', '')):
                    continue
                args = json.loads((folder / 'run_pointer.json').read_text())['app_args']
                settings = imported_settings(args)
                from loopy.runtime.app import parser
                parsed = parser().parse_args(args)
                control = parsed.socket or control
                coordination = parsed.coordination_socket or coordination
                break
            except (OSError, ValueError, KeyError):
                continue
    return {'schema_version': 1, 'revision': 0, 'settings': settings,
            'control_socket': str(control), 'coordination_socket': str(coordination)}


def find_robot(config: dict) -> dict:
    """The state of the configured robot, only read and checked as the app does it. What is wrong is said in plain words."""
    from loopy.devices.health import RobotHealth
    from loopy.runtime.app import health_snapshot
    host, ident, revision = config['settings']['host'], config['settings']['hardware_id'], config['revision']

    def change(name, key, value):
        return f'set {name}={value} in .env' if revision == 0 else f"run loopy apply --revision {revision} --set '{key}=\"{value}\"'"

    address = change('LOOPY_HOST', 'host', 'ADDRESS')
    if host == NO_HOST:
        raise RuntimeError(f"Loopy does not know where your Reachy is. To tell her, {address}")
    with RobotHealth(host) as health:
        try:
            status = health.get('/api/daemon/status')
            found = status.get('hardware_id') if isinstance(status, dict) else None
            if isinstance(found, str) and found != ident:
                raise RuntimeError(f"The robot at {host} has the hardware ID {found}{'' if ident == NO_ROBOT else f', and Loopy expects {ident}'}. "
                                   f"If this is your robot, {change('LOOPY_HARDWARE_ID', 'hardware_id', found)}")
            return health_snapshot(health, ident)
        except (urllib.error.HTTPError, json.JSONDecodeError) as exc:
            raise RuntimeError(f'Something answers at {host}, but it is not a Reachy. To give another address, {address}') from exc
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"Reachy does not answer at {host}. Check that it is switched on and on this Mac's network. "
                               f'If that is not its address, {address}') from exc


async def coordinator_request(path: Path, payload: dict, timeout=4):
    import struct

    from loopy.coordination.coordination_protocol import encode
    async with asyncio.timeout(timeout):
        reader, writer = await asyncio.open_unix_connection(str(path))
        try:
            writer.write(encode(payload, envelope=False))
            await writer.drain()
            size, = struct.unpack('!I', await reader.readexactly(4))
            if not 0 < size <= 65536:
                raise ValueError('Invalid coordinator response size')
            return json.loads(await reader.readexactly(size))
        finally:
            writer.close()
            await writer.wait_closed()


async def runtime_status(config: dict) -> dict | None:
    try:
        status = await request(Path(config['control_socket']), {'id': str(uuid.uuid4()), 'command': 'status'}, timeout=2)
    except (OSError, ValueError, TimeoutError, ConnectionError):
        return None
    if status.get('ok') is False and status.get('error') in ('invalid_response', 'response_too_large', 'command_failed'):
        # A diagnostic (e.g. an unserializable tracker event) must not strand
        # a powered session. Read the live epoch and hardware receipt directly.
        error = status['error']
        try:
            status = await request(Path(config['control_socket']),
                                   {'id': str(uuid.uuid4()), 'command': 'lifecycle_status'}, timeout=2)
        except (OSError, ValueError, TimeoutError, ConnectionError) as exc:
            raise RuntimeError('Backend lifecycle unavailable after ' + error) from exc
        status['telemetry_error'] = error
    # A reachable host returning a protocol error is not a stopped backend.
    # Refuse lifecycle changes rather than indexing an error as a snapshot or
    # starting a second owner.
    if status.get('ok') is False or not isinstance(status.get('scope'), dict) or 'epoch' not in status['scope']:
        raise RuntimeError('Backend status unavailable: ' + str(status.get('error', 'invalid snapshot')) +
                           '; inspect backend.log before retrying')
    return status


async def basic_control(config: dict, command: str, ident: str) -> dict:
    """No manager dependency and no retry through a second mutation route."""
    status = await runtime_status(config)
    if status is None:
        return envelope(error='backend_unavailable', hint='Run loopy start', ident=ident)
    if command == 'status':
        return envelope(status, ident=ident)
    # Persist the original epoch as well as the ID. Re-reading an epoch on
    # retry would change the fingerprint and could invalidate deduplication.
    import fcntl
    folder = Paths().config_dir / 'control-receipts'
    private_directory(folder)
    digest = hashlib.sha256(ident.encode()).hexdigest()
    lock = os.open(folder / (digest + '.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt_path = folder / (digest + '.json')
    try:
        if receipt_path.exists():
            previous = json.loads(receipt_path.read_text())
            payload = previous['request']
            if payload['command'] != command:
                return envelope(error='request_id_conflict', ident=ident)
            if 'response' in previous:
                return previous['response']
        else:
            payload = {'id': ident, 'command': command, 'expected_epoch': status['scope']['epoch']}
            atomic_json(receipt_path, {'request': payload})
        try:
            result = await request(Path(config['control_socket']), payload)
            response = envelope(result, ident=ident)
            atomic_json(receipt_path, {'request': payload, 'response': response})
            return response
        except (OSError, TimeoutError, ConnectionError):
            return envelope(error='outcome_unknown', hint='Inspect status; retry only with the same request ID', ident=ident)
    finally:
        os.close(lock)


class SessionManager:
    def __init__(self, paths: Paths):
        self.paths = paths
        private_directory(paths.config_dir)
        self.config = load_config(paths)
        if not paths.config.exists():
            atomic_json(paths.config, self.config)
        self.db = sqlite3.connect(paths.state)
        paths.state.chmod(0o600)
        self.db.execute('CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, fingerprint TEXT, result TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)')
        self.db.commit()
        self.boot = uuid.uuid4().hex
        self.operation: asyncio.Task | None = None
        self.active_operation: dict | None = None
        self.progress = 'idle'
        self.children: list[subprocess.Popen] = []
        self.blocked: dict = self.get_state('blocked', {})
        self.stop_event = asyncio.Event()
        self.health_checked = False

    def get_state(self, key, default=None):
        row = self.db.execute('SELECT value FROM state WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_state(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO state VALUES (?,?)', (key, json.dumps(value)))
        self.db.commit()

    def receipt(self, ident):
        row = self.db.execute('SELECT fingerprint,result FROM receipts WHERE id=?', (ident,)).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def save_receipt(self, ident, fingerprint, result):
        self.db.execute('INSERT OR REPLACE INTO receipts VALUES (?,?,?)', (ident, fingerprint, json.dumps(result)))
        self.db.commit()

    async def status(self):
        runtime = await runtime_status(self.config)
        actual = (runtime or {}).get('configuration')
        applied = actual.get('settings') if actual else None
        identity = self.get_state('backend')
        managed = bool(identity and matches_process(identity['process']))
        return {'manager': {'boot': self.boot, 'progress': self.progress, 'managed': managed,
                            'operation': self.active_operation},
                'config': self.config, 'runtime': runtime, 'applied': applied,
                'features': feature_rows(self.config['settings'], applied, runtime, self.blocked),
                'live_controls': __import__('loopy.runtime.config', fromlist=["*"]).LIVE_CONTROLS,
                'recording': self.get_state('recording'), 'dependencies': self.get_state('dependencies', [])}

    async def handle(self, payload):
        ident = payload.get('id')
        command = payload.get('command')
        if not isinstance(ident, str) or not 1 <= len(ident) <= 128:
            return envelope(error='invalid_request_id')
        if command == 'status':
            return envelope(await self.status(), ident=ident)
        if command == 'request_status':
            found = self.receipt(payload.get('request_id'))
            return envelope(found[1] if found else {'status': 'unknown'}, ident=ident)
        if command == 'check':
            self.blocked = await asyncio.to_thread(readiness, self.config['settings'])
            self.set_state('blocked', self.blocked)
            return envelope({'blocked': self.blocked}, ident=ident)
        if command == 'logs':
            folder = self.get_state('recording')
            log = Path(folder) / 'app.log' if folder else self.paths.runtime / 'backend.log'
            try:
                with log.open('rb') as stream:
                    stream.seek(max(0, log.stat().st_size - 12000))
                    content = stream.read().decode(errors='replace')
            except OSError:
                content = 'No backend log yet'
            return envelope({'text': content}, ident=ident)
        if command not in ('play', 'end', 'start', 'stop', 'restart', 'apply', 'hardware', 'autonomy_pause', 'autonomy_resume'):
            return envelope(error='invalid_command', ident=ident)
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        prior = self.receipt(ident)
        if prior:
            return envelope(prior[1], ident=ident) if prior[0] == fingerprint else envelope(error='request_id_conflict', ident=ident)
        if self.operation and not self.operation.done():
            operation = self.active_operation or {}
            label = str(operation.get('command', 'Session operation')).capitalize()
            return envelope(error='operation_in_progress',
                            hint=f'{label} in progress: {self.progress}. No changes applied; retry when it finishes.',
                            ident=ident) | {'operation': operation, 'progress': self.progress}
        if command == 'apply':
            if payload.get('expected_revision') != self.config['revision']:
                return envelope(error='revision_conflict', hint=f"The saved settings are at revision {self.config['revision']} by now, and nothing was changed. Look at them (loopy config) and send yours again with that number", ident=ident)
            try:
                settings = validate(payload['settings'])
            except (KeyError, ValueError, TypeError) as exc:
                return envelope(error='invalid_configuration', hint=str(exc), ident=ident)
            payload = dict(payload, settings=settings)
        result = {'status': 'pending', 'command': command, 'manager_boot': self.boot}
        self.save_receipt(ident, fingerprint, result)
        self.active_operation = {'id': ident, 'command': command}
        self.operation = asyncio.create_task(self.perform(payload, fingerprint))
        return envelope(result, ident=ident)

    async def perform(self, payload, fingerprint):
        ident, command = payload['id'], payload['command']
        try:
            self.progress = command
            if command in ('autonomy_pause', 'autonomy_resume'):
                if not self.config['settings']['autonomy']:
                    raise RuntimeError('Enable Autonomous work in Features, then Apply. Resume only unpauses an enabled feature.')
                result = await coordinator_request(Path(self.config['coordination_socket'] + '.console'),
                    {'id': ident, 'command': 'autonomy', 'enabled': command == 'autonomy_resume'})
                if not result.get('ok'):
                    if 'cognition' in self.blocked:
                        raise RuntimeError('Autonomous work is blocked: ' + self.blocked['cognition']['remedy'])
                    raise RuntimeError('Autonomous work is not active in the running session. Check Features, finish Apply, then retry Resume.')
            elif command == 'play':
                result = await self.play()
            elif command == 'end':
                result = await self.end(bare=payload.get('bare') is True)
            elif command == 'hardware':
                result = await self.hardware(payload)
            else:
                if command == 'apply':
                    # Persist only a fully validated submission, never an editor draft.
                    self.config = self.config | {'revision': self.config['revision'] + 1, 'settings': payload['settings']}
                    atomic_json(self.paths.config, self.config)
                if command in ('stop', 'restart', 'apply'):
                    await self.stop_backend(adopt=bool(payload.get('adopt')))
                if command in ('start', 'restart', 'apply'):
                    result = await self.start_backend()
                else:
                    result = {'stopped': True}
            self.save_receipt(ident, fingerprint, {'status': 'completed', 'result': result})
        except Exception as exc:
            self.save_receipt(ident, fingerprint, {'status': 'failed', 'error': type(exc).__name__,
                                                   'hint': str(exc)[:800]})
        finally:
            self.progress = 'idle'
            self.active_operation = None

    def owned_backend(self):
        backend = self.get_state('backend')
        if not backend or not matches_process(backend['process']):
            raise RuntimeError('This manager does not own the backend')
        return backend

    async def load(self):
        """Everything that Play needs, loaded and asleep. No motor is asked for. Gives the status of the app."""
        if self.config['revision'] == 0:  # .env may have been corrected since this manager started
            self.config = load_config(self.paths)
            atomic_json(self.paths.config, self.config)
        if self.config['settings']['mode'] == 'network':
            self.progress = 'checking Reachy'
            verify_fold(await asyncio.to_thread(find_robot, self.config))
        await self.start_backend()
        self.owned_backend()
        return await runtime_status(self.config)

    async def play(self):
        status = await runtime_status(self.config)
        if status:
            self.owned_backend()
            if status['state'] == 'engaged':
                # An existing voice connection can outlive a body fault. Do
                # not announce a successful Play or restart that session.
                if any(status.get(k) for k in ('fault', 'local_fault', 'health_fault', 'motion_fault')):
                    raise RuntimeError('The active session reported a fault. Inspect loopy status and loopy logs.')
                if (status.get('body') or {}).get('state') != 'awake':
                    raise RuntimeError('The conversation is active but the body is not awake. Check loopy status.')
                return {'state': 'engaged', 'body': 'awake', 'attached': True, 'blocked': self.blocked}
            if status['state'] != 'asleep':
                raise RuntimeError('Wait for the current transition to finish')
        else:
            status = await self.load()
        if not status or status['state'] != 'asleep':
            raise RuntimeError('Expected a sleeping backend, inspect status')
        try:
            if status.get('connection_mode') != 'simulator':
                self.progress = 'preparing motors'
                await self.hardware({'id': str(uuid.uuid4()), 'action': 'enable_motors'})
            self.progress = 'waking'
            reply = await basic_control(self.config, 'wake', str(uuid.uuid4()))
            if not reply['ok'] or not reply['result'].get('accepted'):
                raise RuntimeError('Wake rejected: ' + str(reply.get('result', {}).get('reason', reply.get('error'))))
            deadline = time.monotonic() + 55
            while time.monotonic() < deadline:
                state = await runtime_status(self.config)
                if not state or any(state.get(k) for k in ('fault', 'local_fault', 'health_fault', 'motion_fault')):
                    raise RuntimeError('Wake failed, inspect loopy logs')
                if state['state'] == 'engaged' and state['body']['state'] == 'awake':
                    return {'state': 'engaged', 'body': 'awake', 'blocked': self.blocked}
                await asyncio.sleep(.2)
            raise RuntimeError('Wake timed out')
        except Exception as exc:
            try:
                await self.end()
            except Exception as cleanup:
                raise RuntimeError(f'{exc}. Shutdown unconfirmed: {cleanup}') from exc
            raise

    async def end(self, *, bare=False):
        """``bare`` is the word of somebody who has looked that she has no hat on, whatever its sensor says."""
        runtime = await runtime_status(self.config)
        if runtime is None:
            await self.stop_backend()
            return {'stopped': True, 'torque': 'unknown'}
        identity = self.owned_backend()
        simulator = runtime.get('connection_mode') == 'simulator'
        if not simulator:
            self.progress = 'tucking and releasing motors'
            if bare:
                await self.hardware({'id': str(uuid.uuid4()), 'action': 'bare_head'})
            operation = str(uuid.uuid4())
            await self.hardware({'id': operation, 'action': 'release_all'})
            # Parking an engaged host advances its epoch. Address full_stop to
            # that same host after release, never to a replacement or the
            # pre-sleep epoch. Do not retry an already submitted mutation.
            runtime = await runtime_status(self.config)
            if runtime is None or self.owned_backend() != identity:
                raise RuntimeError('Motors released but backend ownership changed before stop')
            hardware = runtime.get('hardware') or {}
            if hardware.get('operation') != operation or hardware.get('status') != 'completed':
                raise RuntimeError('Hardware operation changed before stop; inspect current status')
        await self.finish_stop(runtime, identity, True)
        return {'stopped': True, 'torque': 'simulator' if simulator else 'disabled'}

    async def stop_backend(self, *, adopt=False):
        runtime = await runtime_status(self.config)
        identity = self.get_state('backend')
        managed = bool(identity and matches_process(identity['process']))
        if runtime is None:
            if managed:
                raise RuntimeError('Backend is alive but unreachable; inspect logs before stopping it')
            await self.stop_dependencies()
            return
        if not managed and not adopt:
            raise RuntimeError('Backend started externally. Confirm a managed restart to adopt it')
        if runtime.get('connection_mode') == 'simulator':
            await self.finish_stop(runtime, identity, managed)
            return
        if runtime.get('hardware') is not None:
            self.progress = 'tucking'
            await self.hardware({'id': str(uuid.uuid4()), 'action': 'park'})
            runtime = await runtime_status(self.config)
        else:
            already_tucked = False
            if runtime.get('state') == 'asleep' and runtime.get('resources_closed'):
                from loopy.devices.health import RobotHealth
                from loopy.runtime.hardware import is_tucked
                def measured_sleep():
                    from loopy.runtime.app import health_snapshot
                    with RobotHealth(self.config['settings']['host']) as health:
                        return is_tucked(health_snapshot(health, self.config['settings']['hardware_id']))
                already_tucked = await asyncio.to_thread(measured_sleep)
            if already_tucked:
                await self.finish_stop(runtime, identity, managed)
                return
            self.progress = 'tucking'
            reply = await basic_control(self.config, 'sleep', str(uuid.uuid4()))
            if not reply['ok']:
                raise RuntimeError('Sleep request failed; backend left running')
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                runtime = await runtime_status(self.config)
                if runtime and runtime.get('state') == 'asleep' and runtime.get('resources_closed') and runtime.get('body', {}).get('state') == 'asleep':
                    break
                if runtime is None or runtime.get('motion_fault') or runtime.get('local_fault'):
                    raise RuntimeError('Tuck could not be confirmed; use Hardware recovery')
                await asyncio.sleep(.2)
            else:
                raise RuntimeError('Tuck timed out; backend left running')
        await self.finish_stop(runtime, identity, managed)

    async def finish_stop(self, runtime, identity, managed):
        self.progress = 'stopping'
        told = [lock] if (lock := (runtime or {}).get('owner_lock')) else []
        # Stop through the host too: coordinator failure must not trap a healthy
        # local application. Older externally launched hosts use the console.
        try:
            if runtime and runtime.get('configuration') is not None:
                result = await request(Path(self.config['control_socket']),
                    {'id': str(uuid.uuid4()), 'command': 'full_stop', 'expected_epoch': runtime['scope']['epoch']})
                if not result.get('accepted'):
                    raise RuntimeError(f"Stop was not accepted ({result.get('reason', 'unknown')}). Inspect current status")
            else:
                result = await coordinator_request(Path(self.config['coordination_socket'] + '.console'),
                                                    {'id': str(uuid.uuid4()), 'command': 'full_stop'})
                if not result.get('ok'):
                    raise RuntimeError('Stop was not accepted; inspect current status')
        except (asyncio.IncompleteReadError, ConnectionError, TimeoutError):
            # Full stop can close its socket before the reply is flushed.
            # Never resend: independently prove closure below.
            pass
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if (await runtime_status(self.config) is None and
                    not Path(self.config['control_socket']).exists() and
                    (not managed or not matches_process(identity['process'])) and self.owner_released(*told)):
                self.set_state('backend', None)
                await self.stop_dependencies()
                return
            await asyncio.sleep(.2)
        raise RuntimeError('Shutdown not confirmed; no replacement was started')

    def owner_released(self, lock=None):
        """Whether the app that was stopped has let go of the robot. It gives back last the lock that it took first, so that one speaks for both.

        ``lock`` is the one that the app itself named while it ran. The saved settings may be newer than it, and it may be another
        checkout's. An app from before they told takes the lock of this checkout. Without the file nobody can say. The robot's own
        lock is not asked, since another repository's app may rightly have it by now.
        """
        from loopy.devices.devices import lock_state, owner_lock_path
        return lock_state(Path(lock) if lock else owner_lock_path(ROOT, self.config['settings']['hardware_id'])) == 'free'

    async def start_dependencies(self, settings):
        local_keys = []
        if settings['behavior'] != 'off' and settings.get('behavior_provider', 'local') == 'local':
            local_keys.append('behavior')
        from loopy.perception.faces import chosen
        if settings.get('identity_gallery') and settings.get('identity_provider', 'local') == 'local' and not chosen(settings.get('body_motion'), 'local'):
            local_keys.append('identity_gallery')
        if not local_keys:
            return
        def block(reason, remedy):
            for key in local_keys:
                self.blocked[key] = {'reason': reason, 'remedy': remedy}
        from urllib.request import urlopen
        def healthy():
            try:
                with urlopen(settings['reads_url'].rstrip('/') + '/healthz', timeout=2) as response:
                    value = json.load(response)
                return value if value.get('status') == 'ok' else None
            except Exception:
                return None
        observed = await asyncio.to_thread(healthy)
        expected = {'distill': 'Qwen3.8-35B-A3B-Q6_K.gguf',
                    'q6': 'Qwen3.8-27B-UD-Q6_K.gguf'}[settings['reads_model']]
        if observed:
            if Path(observed.get('backend', '')).name != expected:
                block('model_mismatch', 'Stop the external model or select its model in Setup')
            return
        if settings['reads_url'] != 'http://127.0.0.1:8080':
            block('service_unavailable', 'Start the configured external service or use the local default endpoint')
            return
        log = (self.paths.runtime / 'reads.log').open('ab')
        child = subprocess.Popen(['bash', str(ROOT / 'services/structured_reads/run_service.sh'),
                                  '--managed', settings['reads_model']], cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
        log.close()
        self.children.append(child)
        self.set_state('dependencies', [{'process': process_identity(child.pid), 'owned': True}])
        # Match run_service.sh's bounded cold-load window. Loading the local
        # GPU model can exceed two minutes even when all weights are cached.
        deadline = time.monotonic() + 600
        self.progress = 'starting local model'
        while time.monotonic() < deadline and child.poll() is None:
            observed = await asyncio.to_thread(healthy)
            if observed:
                if Path(observed.get('backend', '')).name == expected:
                    return
                block('model_mismatch', 'The external model differs; stop it or select its model in Setup')
                await self.stop_dependencies()
                return
            await asyncio.sleep(.5)
        block('service_start_failed', 'Inspect reads.log, installed model assets and GPU availability; Retry')
        await self.stop_dependencies()

    async def stop_dependencies(self):
        stopping = []
        for dep in self.get_state('dependencies', []):
            if dep.get('owned') and matches_process(dep.get('process')):
                os.killpg(dep['process']['pid'], signal.SIGTERM)
                stopping.append(dep['process'])
        # The managed launcher waits for its model/API children in its TERM
        # trap. Join that shutdown before a replacement tries the same ports.
        deadline = time.monotonic() + 30
        while any(matches_process(identity) for identity in stopping):
            if time.monotonic() >= deadline:
                raise RuntimeError('Local model shutdown is not confirmed; no replacement was started')
            await asyncio.sleep(.05)
        self.set_state('dependencies', [])

    async def start_backend(self):
        runtime = await runtime_status(self.config)
        if runtime:
            return {'attached': True, 'state': runtime.get('state')}
        previous = self.get_state('backend')
        if previous and matches_process(previous['process']):
            raise RuntimeError('Existing backend is still alive; refusing a duplicate start')
        settings = self.config['settings']
        self.progress = 'checking dependencies'
        self.blocked = await asyncio.to_thread(readiness, settings)
        if 'session' in self.blocked:
            raise RuntimeError(self.blocked['session']['remedy'])
        await self.start_dependencies(settings)
        self.set_state('blocked', self.blocked)
        selected = effective(settings, self.blocked)
        trace = self.paths.runtime / 'traces'
        private_directory(trace)
        metadata = self.paths.runtime / 'applied.json'
        atomic_json(metadata, {'revision': self.config['revision'], 'settings': selected})
        args = app_arguments(selected, Path(self.config['control_socket']), Path(self.config['coordination_socket']), trace)
        args += ['--operator-config', str(metadata)]
        if sys.platform == 'darwin' and selected['mode'] == 'network':
            database = os.environ.get('LOOPY_PLAY_DATABASE', str(Path.home() / '.local/share/loopy/play/state.sqlite'))
            args += ['--coordination-database', database]
        before = set(self.paths.session_root.iterdir()) if self.paths.session_root.exists() else set()
        if selected['recording']:
            cmd = ['bash', str(ROOT / 'research/feasibility/record_session.sh'), 'managed']
            if not selected['laptop_mic']:
                cmd.append('--no-laptop-mic')
            cmd += ['--', *args]
        else:
            cmd = [sys.executable, '-u', '-m', 'loopy', *args]
        env = os.environ | {'LOOPY_SESSION_ROOT': str(self.paths.session_root), 'PY': sys.executable}
        if sys.platform != 'darwin':
            env['GST_PLUGIN_PATH'] = '/opt/gst-plugins-rs/lib/x86_64-linux-gnu' + (
                ':' + os.environ['GST_PLUGIN_PATH'] if os.environ.get('GST_PLUGIN_PATH') else '')
            if (ROOT / '.venv-face/bin/python').exists():
                env.setdefault('REACHY_FACE_PYTHON', str(ROOT / '.venv-face/bin/python'))
        log = (self.paths.runtime / 'backend.log').open('ab')
        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
        log.close()
        self.children.append(child)
        self.set_state('backend', {'process': process_identity(child.pid), 'revision': self.config['revision']})
        self.progress = 'starting backend'
        deadline = time.monotonic() + (220 if selected["body_controller"] == "gemma" else 60)
        while time.monotonic() < deadline and child.poll() is None:
            status = await runtime_status(self.config)
            if status:
                if status.get('configuration') != {'revision': self.config['revision'], 'settings': selected}:
                    raise RuntimeError('Unexpected backend identity/configuration; refusing adoption')
                # Re-read after exec so a recovered manager validates the final command line.
                self.set_state('backend', {'process': process_identity(child.pid), 'revision': self.config['revision']})
                if selected['recording'] and self.paths.session_root.exists():
                    added = set(self.paths.session_root.iterdir()) - before
                    self.set_state('recording', managed_recording(added, child.pid))
                else:
                    self.set_state('recording', None)
                return {'state': status['state'], 'blocked': self.blocked}
            await asyncio.sleep(.2)
        raise RuntimeError('Backend did not become ready; inspect loopy logs and doctor')

    async def hardware(self, payload):
        runtime = await runtime_status(self.config)
        if runtime is None:
            raise RuntimeError('Start Loopy before using Hardware controls')
        result = await request(Path(self.config['control_socket']),
            {'id': payload['id'], 'command': 'hardware', 'action': payload.get('action'),
             'expected_epoch': runtime['scope']['epoch']}, timeout=4)
        if not result.get('accepted'):
            raise RuntimeError(str(result.get('reason', 'Hardware request rejected')))
        operation = result.get('operation')
        if operation:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                status = await runtime_status(self.config)
                hardware = (status or {}).get('hardware') or {}
                if hardware.get('operation') == operation and hardware.get('status') in ('completed', 'failed'):
                    if hardware['status'] == 'failed':
                        raise RuntimeError(hardware.get('reason', 'Hardware action failed'))
                    return hardware
                await asyncio.sleep(.2)
            raise RuntimeError('Hardware outcome unknown; inspect measured state before retrying')
        return result


async def serve_manager(paths: Paths):
    import fcntl
    private_directory(paths.runtime)
    private_directory(paths.config_dir)
    lock = os.open(paths.config_dir / 'session.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        if paths.socket.exists():
            try:
                await request(paths.socket, {'id': str(uuid.uuid4()), 'command': 'status'}, timeout=2)
            except (ConnectionRefusedError, FileNotFoundError):
                info = paths.socket.lstat()
                import stat
                if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                    raise RuntimeError('Unknown manager socket owner') from None
                paths.socket.unlink()
            else:
                return
        manager = SessionManager(paths)
        # Old in-flight receipts are evidence, never a restart queue.
        for ident, fingerprint, encoded in manager.db.execute('SELECT * FROM receipts').fetchall():
            if json.loads(encoded).get('status') == 'pending':
                manager.save_receipt(ident, fingerprint, {'status': 'unknown', 'hint': 'Manager restarted; inspect live state before taking another action'})
        server = Sidechannel(paths.socket, manager.handle, max_packet=262144, timeout=10)
        await server.start()
        atomic_json(paths.identity, process_identity(os.getpid()))
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, manager.stop_event.set)
        try:
            await manager.stop_event.wait()
        finally:
            if manager.operation and not manager.operation.done():
                manager.operation.cancel()
                await asyncio.gather(manager.operation, return_exceptions=True)
            await server.close()
            manager.db.close()
    finally:
        os.close(lock)

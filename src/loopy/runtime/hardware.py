"""Explicit operator maintenance inside the sole robot-owning application."""
from __future__ import annotations

import asyncio
import json
import math
import time

from loopy.motion.body import BodyState, Pose, wrong_wake_fold

HAT_S = 25.  # End waits so long for somebody to take her hat off. A manager gives up on the whole of it after a minute
HAT_ON = ('Loopy still has her hat on, as far as its sensor says. She stays up and still, and her motors stay on. '
          'Take the hat off and run loopy end again. If you can see that her head is bare, run loopy end --bare.')


def verify_fold(state):
    try:
        right, left = map(math.degrees, state['antennas_position'])
    except (KeyError, TypeError, ValueError):
        raise RuntimeError('Missing antenna position. Inspect Reachy before Play.') from None
    if not (math.isfinite(right) and math.isfinite(left)):
        raise RuntimeError('Missing antenna position. Inspect Reachy before Play.')
    # The encoder counts continuously with torque off. The daemon pins the
    # reported position before enable, so never feed it a wrapped origin.
    for side, angle in (('right', right), ('left', left)):
        if not -180 <= angle < 180:
            raise RuntimeError(
                f'The {side} antenna encoder reads {angle:.1f}° outside one turn. '
                'Leave the antennas still. With Loopy tucked and motors off, '
                'switch off, wait five seconds, switch on and retry Play.')
    wrong = wrong_wake_fold(Pose(right=right, left=left))
    if wrong:
        raise RuntimeError('Antenna folded on wrong side: ' + ', '.join(wrong) +
                           '. Only with motors off, gently bring it upright. Stop if it resists.')


def is_tucked(state):
    """Measured central supported sleep region, never a commanded-state label."""
    head = state.get('head_pose', {})
    return (-.055 <= head.get('z', 1) <= -.033 and
            18 <= math.degrees(head.get('pitch', 0)) <= 35 and
            abs(math.degrees(head.get('roll', 100))) <= 8 and
            abs(math.degrees(head.get('yaw', 100) - state.get('body_yaw', 0))) <= 12)


class HardwareController:
    ACTIONS = {'inspect', 'park', 'release_antennas', 'enable_motors', 'release_all', 'recover_motors'}

    def __init__(self, host, mini, robot_host, identity, *, health_factory=None):
        from loopy.devices.health import RobotHealth
        self.host, self.mini = host, mini
        self.robot_host, self.identity = robot_host, identity
        self.health_factory = health_factory or RobotHealth
        self.queue = asyncio.Queue(maxsize=1)
        self.busy = False
        self.on_wake = False  # whether a wake word may switch the motors on
        self.wake_blocked = False
        self.antennas_released = False
        self.current = {'status': 'unknown', 'motors': [], 'measured_at': None}

    def __getattr__(self, name):
        return getattr(self.mini, name)

    @property
    def pause_motion(self):
        return self.busy

    def status(self):
        return self.current | {'busy': self.busy, 'antennas_released': self.antennas_released,
                               'age_seconds': None if self.current['measured_at'] is None else time.time() - self.current['measured_at']}

    def submit(self, ident, action):
        if action == 'bare_head':
            if getattr(self.host, 'hats', None) is not None:
                self.host.hats.look()
            return self.host._reply(True, 'bare_head')
        if action not in self.ACTIONS:
            return self.host._reply(False, 'invalid_hardware_action')
        if self.busy or not self.queue.empty():
            return self.host._reply(False, 'hardware_busy')
        if action == 'release_all':
            self.wake_blocked = True
        self.current = self.current | {'operation': ident, 'status': 'pending', 'reason': None}
        self.queue.put_nowait((ident, action))
        return self.host._reply(True, 'queued', operation=ident)

    async def motors_on(self, limit=20.):
        """Switches the motors on for a wake word that finds them off, in the way that Play does it. Why not, or None."""
        ident = f'wake-{time.monotonic():.3f}'
        reply = self.submit(ident, 'enable_motors')
        deadline = time.monotonic() + limit
        while reply['accepted'] and time.monotonic() < deadline:
            if self.current.get('operation') == ident and self.current['status'] in ('completed', 'failed'):
                return self.current['reason']
            await asyncio.sleep(.02)
        return 'the motors did not answer in time' if reply['accepted'] else reply['reason']

    def set_target(self, **target):
        # The existing Motion.run is still the only target producer. During
        # maintenance it continues ticking locally but cannot overwrite pinning.
        if self.busy:
            return
        if self.antennas_released:
            target.pop('antennas', None)
        self.mini.set_target(**target)

    async def read_motors(self):
        from websockets.asyncio.client import connect

        from tools.diagnostics.reachy_motor_readings import (
            DIAGNOSTIC_MODELS,
            read_registers,
        )
        motors = []
        async with connect(f'ws://{self.robot_host}:8000/api/move/ws/raw/write', proxy=None,
                           open_timeout=3, close_timeout=1) as ws:
            for ident in range(10, 19):
                model = int.from_bytes((await read_registers(ws, ident, 0, 7))[:2], 'little')
                if model not in DIAGNOSTIC_MODELS:
                    raise RuntimeError('Unrecognized motor; maintenance refused')
                flags = await read_registers(ws, ident, 64, 7)
                motors.append({'id': ident, 'name': 'right_antenna' if ident == 17 else 'left_antenna' if ident == 18 else 'body' if ident == 10 else f'head_{ident - 10}',
                               'torque': bool(flags[0]), 'error': flags[6]})
        self.current = self.current | {'motors': motors, 'measured_at': time.time()}
        return motors

    async def verified_state(self):
        from loopy.runtime.app import health_snapshot
        def read():
            with self.health_factory(self.robot_host) as health:
                return health_snapshot(health, self.identity)
        return await asyncio.to_thread(read)

    async def hat_off(self):
        """She asks for her hat to be taken off and waits for a while. With it on she does not lie down, and her motors stay on.
        If somebody has put it on her as she lay there, it is in nobody's way."""
        hats = getattr(self.host, 'hats', None)
        if hats is None or not hats.in_the_way() or is_tucked(await self.verified_state()):
            return
        hats.ask()
        deadline = time.monotonic() + HAT_S
        while hats.in_the_way() and (time.monotonic() < deadline or not hats.hat.worn(hats.clock())):  # at last it is off, and only the hands are still there
            hats.hat.waited_for = True
            await asyncio.sleep(.05)
        hats.hat.waited_for = False
        if hats.in_the_way():
            self.wake_blocked = False
            self.host.runtime.sleep()  # the talk ends. Her body stays up and still, and lies down once the hat is off
            raise RuntimeError(HAT_ON)

    async def park(self):
        await self.hat_off()
        # Sleep closes live sessions; explicit wind_down also handles startup's
        # already-asleep runtime with a HELD body.
        self.host.runtime.sleep()
        if is_tucked(await self.verified_state()):
            return
        if not self.host.motion.enabled:
            raise RuntimeError('Cannot tuck with motion unavailable; enable/recover motors first')
        self.host.motion.wind_down()
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if self.host.motion.body.state == BodyState.ASLEEP:
                return
            if getattr(self.host.motion, 'waits_for_hat', False):
                raise RuntimeError(HAT_ON)  # it was put back on as she lay down
            if not self.host.motion.enabled or self.host.motion_fault:
                raise RuntimeError('Cannot tuck with motion unavailable; enable/recover motors first')
            await asyncio.sleep(.05)
        raise RuntimeError('Tuck timed out; torque remains enabled')

    async def set_mode(self, mode):
        def send():
            import http.client
            connection = http.client.HTTPConnection(self.robot_host, 8000, timeout=3)
            try:
                connection.request('POST', f'/api/motors/set_mode/{mode}')
                response = connection.getresponse()
                response.read()
                if response.status != 200:
                    raise RuntimeError('Motor mode request rejected')
            finally:
                connection.close()
        await asyncio.to_thread(send)

    async def release_antennas(self):
        from websockets.asyncio.client import connect
        async with connect(f'ws://{self.robot_host}:8000/ws/sdk', proxy=None,
                           open_timeout=3, close_timeout=1) as ws:
            await ws.send(json.dumps({'type': 'set_torque', 'on': False,
                                      'ids': ['right_antenna', 'left_antenna']}))
        self.antennas_released = True

    async def run(self):
        while True:
            ident, action = await self.queue.get()
            previous = self.host.motion.enabled
            held = action != 'park'
            try:
                if action in ('park', 'release_all'):
                    await self.park()
                self.busy = held
                measured = await self.verified_state()
                if action == 'release_antennas':
                    await self.release_antennas()
                elif action == 'release_all':
                    if not is_tucked(measured):
                        raise RuntimeError('Measured head is not tucked; torque remains enabled')
                    await self.set_mode('disabled')
                    self.host.motion.enabled = False
                    previous = False
                    self.antennas_released = True
                elif action in ('enable_motors', 'recover_motors'):
                    motors = await self.read_motors()
                    if any(m['error'] & 0x3c for m in motors):
                        raise RuntimeError('Motor fault remains latched; power-cycle the tucked robot and recheck')
                    verify_fold(measured)
                    # Daemon enable pins actual position before torque. Never
                    # fully disable an upright head as a mixed-mode workaround.
                    self.host.motion.enabled = False
                    await self.set_mode('enabled')
                    state = await self.verified_state()
                    from loopy.motion.motion import initial_pose
                    self.host.motion.reseed(initial_pose(self.mini, state))
                    self.host.motion_fault = None
                    self.antennas_released = False
                    previous = getattr(self.host, 'motion_configured', True)
                motors = await self.read_motors()
                if action == 'release_antennas' and any(m['torque'] for m in motors if m['id'] in (17, 18)):
                    raise RuntimeError('Antenna release was not confirmed')
                if action in ('enable_motors', 'recover_motors') and not all(m['torque'] for m in motors):
                    previous = False
                    raise RuntimeError('Motor enable was not confirmed')
                if action == 'release_all' and any(m['torque'] for m in motors):
                    raise RuntimeError('Full motor release was not confirmed')
                if action in ('enable_motors', 'recover_motors'):
                    self.wake_blocked = False
                self.current = self.current | {'operation': ident, 'status': 'completed', 'reason': None}
            except Exception as exc:
                if action in ('enable_motors', 'recover_motors'):
                    previous = False
                    self.host.motion_fault = 'hardware_recovery_failed'
                self.current = self.current | {'operation': ident, 'status': 'failed', 'reason': str(exc)[:500]}
            finally:
                self.host.motion.enabled = previous and not bool(self.host.health_fault or self.host.local_fault)
                self.busy = False

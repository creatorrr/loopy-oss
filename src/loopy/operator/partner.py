"""Bounded Mac-side conversation using the same Play backend and recorder."""
from __future__ import annotations

import asyncio
import json
import os
import runpy
import struct
import sys
import tempfile
import time
import uuid
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from loopy.operator.mac_audio import RATE, MacAudio, synthesize
from loopy.paths import CHECKOUT_ROOT
from loopy.runtime.hardware import verify_fold
from loopy.runtime.session import (
    Paths,
    SessionManager,
    atomic_json,
    load_config,
    runtime_status,
)

SCRIPT = (
    'Hi Loopy. Please say the words purple balloon and tell me a short joke.',
    'Give me two quick nods.',
    'Give me three slow nods.',
    'Please remember that my imaginary boat is called Blueberry.',
    'Go to sleep, Loopy.',
    'Hey Loopy!',
    'What did I call my imaginary boat?',
)
EXPLORE = (
    'Tell me a short story about a little robot.',
    'Wait, change the ending. Make it funny.',
    'Show me how that made you feel.',
    'Look to your left and hold it.',
    'Actually, turn your head to your right instead and hold it there.',
    'You can move again. What can you see?',
    'Show me your groovy sway and roll dance.',
    'Nod twice while saying yes.',
    'Wave goodbye.',
)


def analyze(samples, reference, start):
    path = CHECKOUT_ROOT / '.agents/skills/reachy-acoustic-loop/scripts/signal_analysis.py'
    return runpy.run_path(str(path))['analyze_speech'](samples, reference, start)


class Listener:
    """Only the local Whisper subprocess receives independent microphone PCM."""
    async def __aenter__(self):
        self.child = await asyncio.create_subprocess_exec(
            Path.home() / 'loopy-body-gym/env/bin/python',
            CHECKOUT_ROOT / 'research/body-gym/body_gym/stub_asr.py',
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            if await asyncio.wait_for(self.child.stdout.readline(), 45) != b'READY\n':
                raise RuntimeError('Local Whisper failed to start')
        except BaseException:
            await self.__aexit__()
            raise
        return self

    async def __aexit__(self, *args):
        if self.child.returncode is None:
            # A clean EOF lets the local model release its worker resources.
            self.child.stdin.close()
            try:
                await asyncio.wait_for(self.child.wait(), 5)
            except TimeoutError:
                self.child.kill()
                await self.child.wait()

    async def hear(self, samples):
        from scipy.signal import resample_poly

        if len(samples) < RATE // 4 or np.max(np.abs(samples)) < .001:
            return ''
        pcm = (resample_poly(samples, 2, 3).clip(-1, 1) * 32767).astype('<i2').tobytes()
        parts = []
        for offset in range(0, len(pcm), 192000):
            chunk = pcm[offset:offset + 192000]
            self.child.stdin.write(struct.pack('>I', len(chunk)) + chunk)
            await self.child.stdin.drain()
            parts.append(json.loads(await asyncio.wait_for(self.child.stdout.readline(), 12)))
        return ' '.join(parts)


def recent_rows(path, since):
    if not path.exists():
        return []
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size - 1024 * 1024))
        lines = f.readlines()
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
            if row.get('t', 0) >= since:
                rows.append(row)
        except (ValueError, UnicodeError):
            continue  # concurrent append or partial first line
    return rows


def speaker_reference(folder, rows):
    """Restore gaps between SDK cues. The WAV itself concatenates all pushes."""
    first, last = rows[0], rows[-1]
    if first['file'] != last['file']:
        return np.empty(0)
    rate = first['rate']
    with (folder / first['file']).open('rb') as f:
        # The recorder uses writeframesraw and patches the WAV length only at exit.
        f.seek(44 + first['offset'] * 2)
        data = f.read(2 * (last['offset'] + last['samples'] - first['offset']))
    source = np.frombuffer(data, dtype='<i2').astype(float) / 32768
    chunks = []
    offset = 0
    for previous, current in zip(rows, rows[1:], strict=False):
        previous_end = previous['t'] + (previous.get('lead_s') or 0.) + previous['samples'] / rate
        gap = current['t'] + (current.get('lead_s') or 0.) - previous_end
        if gap > .015:
            at = current['offset'] - first['offset']
            chunks.extend((source[offset:at], np.zeros(round(gap * rate))))
            offset = at
    return np.concatenate([*chunks, source[offset:]])


def waveform_onset(samples, reference, gate):
    """Locate even a short reply in the room, independently of motor times.

    Restrict the search to the two seconds after the first SDK push. The
    absolute score tolerates microphone phase inversion. Reject competing
    peaks, silence and partial captures. This is timing evidence only.
    """
    from scipy.signal import butter, correlate, sosfilt

    first = round(gate * RATE)
    reference = reference[:int(2.5 * RATE)]
    n = len(reference)
    if first < RATE or n < RATE // 6 or len(samples) < first + n + RATE // 5:
        return None
    sos = butter(3, [250, 4600], fs=RATE, output="sos", btype="bandpass")
    ref = sosfilt(sos, reference)
    heard = sosfilt(sos, samples[first:first + 2 * RATE + n])
    window = RATE // 100
    rms = np.sqrt(np.mean(ref[:n // window * window].reshape(-1, window) ** 2, axis=1))
    active = np.flatnonzero(rms > max(.0005, .1 * float(rms.max())))
    if len(active) < 6:
        return None
    energy = np.cumsum(np.r_[0., heard ** 2])
    powers = np.maximum(0., energy[n:] - energy[:-n])
    scores = np.abs(correlate(heard, ref, mode="valid")) / np.sqrt(np.maximum(1e-12, np.sum(ref ** 2) * powers))
    index = int(scores.argmax())
    other = scores[np.abs(np.arange(len(scores)) - index) > .08 * RATE]
    if (not np.isfinite(scores[index]) or scores[index] < .30 or powers[index] < n * 1e-8
            or not other.size or scores[index] - other.max() < .10):
        return None
    offset = (first + index) / RATE
    return dict(correlation=round(float(scores[index]), 3), reference_start_s=round(offset, 3),
                voice_start_s=round(offset + int(active[0]) / 100, 3))


def movement_evidence(states, movement, started):
    """Compare the admitted interval against telemetry, independently of speech."""
    if not movement or movement['issued_at'] < started:
        return None
    result = dict(movement, request_delay_s=round(movement['issued_at'] - started, 3))
    if movement['status'] != 'admitted':
        return result
    origin = movement['started_at']
    result['plan_delay_s'] = round(origin - started, 3)
    window = [(r['t'] - origin, r.get('value') or {}) for r in states
              if origin - .3 <= r['t'] <= origin + movement['duration_s'] + .45]
    rows = [(at, v['head_pose']) for at, v in window if v.get('head_pose')]
    result['measurement_count'] = len(rows)
    if len(rows) >= 3 and movement['movement'] == 'nod':
        from scipy.signal import find_peaks

        pitch = np.degrees([p['pitch'] for _, p in rows])
        peaks, detail = find_peaks(pitch, prominence=1.5)
        result['observed_pitch_peaks_s'] = [round(rows[i][0], 3) for i in peaks if rows[i][0] >= 0]
        result['pitch_span_deg'] = round(float(np.ptp(pitch)), 2)
        # The torso can begin repositioning well before the first nod.
        # Bracket its pitch onset using actual samples, independent of
        # the speech detection, choreography and requested count.
        for peak, base in zip(peaks, detail['left_bases'], strict=True):
            if rows[peak][0] < 0:
                continue
            crossing = next(i for i in range(base + 1, peak + 1) if pitch[i] - pitch[base] >= 1.5)
            if rows[crossing][0] >= 0:
                result['first_nod_interval_s'] = [round(rows[i][0], 3) for i in (crossing - 1, crossing)]
            break
    if len(rows) >= 3 and movement['movement'].startswith('look_'):
        axis = 'yaw' if movement['movement'] in ('look_left', 'look_right') else 'pitch'
        angles = np.degrees([p[axis] for _, p in rows])
        result[axis + '_change_deg'] = round(float(angles[-1] - angles[0]), 2)
    if movement['movement'] == 'wave':
        ears = [v['antennas_position'] for _, v in window if len(v.get('antennas_position') or ()) == 2]
        if len(ears) >= 3 and np.isfinite(ears).all():
            result['antenna_span_deg'] = dict(zip(
                ('right', 'left'), np.degrees(np.ptp(ears, axis=0)).round(2).tolist(), strict=True))
    return result


def evidence(folder, started, samples, capture_start, movement=None):
    from scipy.signal import resample_poly
    from scipy.spatial.transform import Rotation

    states = recent_rows(folder / 'robot_state.jsonl', started)
    poses = [r['value']['head_pose'] for r in states if 'head_pose' in r.get('value', {})]
    spans = {k: round(float(np.degrees(np.ptp([p[k] for p in poses]))), 2)
             for k in ('yaw', 'pitch', 'roll') if len(poses) >= 2 and all(k in p for p in poses)}
    targets = [r['head'] for r in recent_rows(folder / 'targets.jsonl', started) if r.get('head')]
    commanded = {}
    if len(targets) >= 2:
        angles = Rotation.from_matrix(np.asarray(targets)[:, :3, :3]).as_euler('xyz', degrees=True)
        commanded = {k: round(float(v), 2) for k, v in zip(('roll', 'pitch', 'yaw'), np.ptp(angles, axis=0), strict=True)}
    rows = recent_rows(folder / 'speaker.jsonl', started)
    active = [i for i, r in enumerate(rows) if r.get('peak', 0) > .002]
    report = {'measured_span_deg': spans, 'measurements': len(poses),
              'commanded_span_deg': commanded, 'targets': len(targets), 'prompt_end_t': started,
              'movement': movement_evidence(states, movement, started),
              'audio': {'status': 'inconclusive', 'reason': 'No recorded speaker signal'}}
    if not active:
        return report
    first = rows[active[0]]
    ref = speaker_reference(folder, rows[active[0]:active[-1] + 1])
    if len(ref):
        ref = resample_poly(ref, RATE, first['rate'])
        report['audio'] = analyze(samples, ref, first['t'] - capture_start)
        match = waveform_onset(samples, ref, first['t'] - capture_start)
        if match:
            report['waveform_match'] = match
            report['mic_voice_start_t'] = capture_start + match['voice_start_s']
        report['speaker_latency_s'] = round(first['t'] - started, 3)
    return report


async def checked_status(manager):
    """A correction withdraws the old provider before the next one connects."""
    deadline = time.monotonic() + 12
    while True:
        state = await runtime_status(manager.config)
        if not state or any(state.get(k) for k in ('motion_fault', 'health_fault', 'local_fault')):
            raise RuntimeError('Check lost a healthy host')
        if not state.get('provider_reconnecting'):
            if state.get('fault'):
                raise RuntimeError('Check lost its provider')
            return state
        if time.monotonic() >= deadline:
            raise RuntimeError('Check timed out waiting for provider replacement')
        await asyncio.sleep(.2)


def research_answers(state):
    """Only newly submitted work may extend the partner's listening window."""
    activities = (state.get('situation') or {}).get('activities', ())
    return {a['id']: a.get('answer') for a in activities if a['id'].startswith('research-')
            and a.get('status') in ('active', 'waiting')}


async def turn(audio, listener, words, manager=None, interrupt=False, *, retry=False):
    if manager and words == SCRIPT[5]:
        deadline = time.monotonic() + 18
        while time.monotonic() < deadline:
            before = await runtime_status(manager.config)
            if before and before['state'] == 'asleep' and before.get('wake', {}).get('ready'):
                break
            await asyncio.sleep(.25)
        else:
            return {'prompt': words, 'state': 'wake_not_ready', 'heard': ''}
    previous = research_answers(await checked_status(manager)) if manager and not interrupt else {}
    pcm = await asyncio.to_thread(synthesize, words, retry=retry)
    start = len(audio.chunks)
    capture_start = time.monotonic()
    await asyncio.sleep(1.15)
    played = time.monotonic()
    await asyncio.to_thread(audio.play, pcm)
    finished = time.monotonic()
    state = None
    if manager is None:
        await asyncio.sleep(.8)
    else:
        folder = Path(manager.get_state('recording'))
        deadline = finished + 16
        offered = None
        while time.monotonic() < deadline:
            await asyncio.sleep(.35)
            state = await checked_status(manager)
            if 'sleep' in words.lower():
                if state['state'] == 'asleep':
                    break
                continue
            if words == SCRIPT[5] and state['state'] == 'engaged':
                break
            if words == SCRIPT[5] and time.monotonic() - finished > 5:
                break
            active = [r for r in recent_rows(folder / 'speaker.jsonl', finished) if r.get('peak', 0) > .002]
            idle = (state.get('sounds') or {}).get('provider_status') in (None, 'IDLE')
            move = (state.get('body_controller') or {}).get('last_movement')
            if not interrupt:
                answers = research_answers(state)
                new = [answers[key] for key in answers.keys() - previous.keys()]
                if 'pending' in new or 'offered' in new:
                    # "I'm looking" can finish several seconds before the
                    # answer. Wait for actual audio after the result arrives.
                    deadline = finished + 45
                    if 'pending' in new:
                        continue
                    if offered is None:
                        offered = time.monotonic()
                    if (not active or active[-1]['t'] < offered) and time.monotonic() - offered < 12:
                        continue
            if (state.get("embodied") or {}).get("searching") and any(
                    term in words.lower() for term in ("find", "look for")):
                # Let a multi-view search finish before changing the display.
                continue
            if move and move['issued_at'] >= finished and move['status'] == 'admitted':
                since_end = time.monotonic() - move['started_at'] - move['duration_s']
                if since_end < .45:
                    continue
                # A gesture can be the whole answer. Keep the short response
                # window, then give the next prompt while a hold is still active.
                if not active and idle and since_end > 1.8:
                    break
            if active and (interrupt or (idle and time.monotonic() - active[-1]['t'] > 2.2)):
                break
        if not interrupt:
            await asyncio.sleep(.6)
    samples = np.concatenate(audio.chunks[start:])
    if manager is None:
        result = {'audio': analyze(samples, pcm, played - capture_start)}
        reply = samples[round((played - capture_start) * RATE):]
    else:
        # Exclude our own prompt from the noise floor. Retain the quiet
        # pre-roll and align the speaker clock to the shortened capture.
        quiet = samples[:RATE]
        after = samples[round((finished - capture_start) * RATE):]
        result = evidence(folder, finished, np.concatenate((quiet, after)), finished - 1.,
                          (state.get('body_controller') or {}).get('last_movement'))
        result['mic_prompt_end_sample'] = sum(map(len, audio.chunks[:start])) + round((finished - capture_start) * RATE)
        result['state'] = state['state']
        result['live_model'] = state.get('live_model')
        result['live_media'] = state.get('live_media')
        result['movement_events'] = [e for e in (state.get('movement_events') or {}).get('recent', ())
                                     if e['at'] >= finished]
        result['input_buffer_seconds'] = state.get('input_buffer_seconds')
        result['memory'] = [{k: item.get(k) for k in ('operation', 'status', 'committed')}
                            for item in (state.get('situation') or {}).get('memory', {}).get('operation_outcomes', [])]
        result['wake_hits'] = state.get('wake', {}).get('hits')
        if state.get('telemetry_error'):
            result['telemetry_error'] = state['telemetry_error']
        observed = next((e for e in result['movement_events'] if e.get("first_change_at") is not None
                         and e['source'] == 'request' and e['phase'] == 'end'), None)
        if observed and 'mic_voice_start_t' in result:
            result['motion_minus_speech_s'] = round(observed['first_change_at'] - result['mic_voice_start_t'], 3)
        beat = result.get('movement') or {}
        if 'first_nod_interval_s' in beat and 'mic_voice_start_t' in result:
            result['nod_minus_speech_s'] = [round(beat['started_at'] + t - result['mic_voice_start_t'], 3)
                                            for t in beat['first_nod_interval_s']]
        aligned = (result.get('waveform_match') or {}).get('reference_start_s',
                                                          result['audio'].get('aligned_reference_start_seconds'))
        if aligned is not None:
            result['audible_latency_s'] = round(aligned - 1, 3)
            reply = after[round(max(.15, result['audible_latency_s'] - .15) * RATE):]
        elif 'speaker_latency_s' in result:
            # A short reply may not have enough signal for reliable correlation.
            # Transcribe the room anyway and keep audible latency unverified.
            reply = after[round(max(.15, result['speaker_latency_s'] - .15) * RATE):]
        else:
            reply = np.empty(0)
        result['audio_counters'] = {k: v for k, v in state.get('audio', {}).items()
                                    if k in ('mic_dropped_frames', 'speaker_dropped_frames',
                                             'mic_discontinuities', 'mic_discontinuity_reasons',
                                             'mic_last_discontinuity', 'mic_opus')}
        history = state.get('live_history') or {}
        result['history'] = {k: history.get(k) for k in ('ready', 'reason', 'image_selector', 'image_selection')}
        if embodied := state.get('embodied'):
            counts = embodied.get('counts', {})
            sight = (state.get('situation') or {}).get('situation', {}).get('object_tracking')
            result['objects'] = {'sight': sight, 'requests': counts.get('object_requests', 0),
                                 'tracks': counts.get('tracks', 0), 'searching': bool(embodied.get('searching'))}
    result['heard'] = ''
    if not interrupt and len(reply):
        if listener is not None:
            result['heard'] = await listener.hear(reply)
        else:
            end = sum(map(len, audio.chunks[:start])) + len(samples)
            result['mic_reply_samples'] = [end - len(reply), end]
    result['prompt'] = words
    return result


async def read_prompt():
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    fd = sys.stdin.fileno()

    def line():
        loop.remove_reader(fd)
        if not future.done():
            future.set_result(sys.stdin.readline(513).strip())

    loop.add_reader(fd, line)
    try:
        return await future
    finally:
        loop.remove_reader(fd)


async def object_game(audio, listener, manager, folder, turns):
    from loopy.operator.mac_target import target

    async def ask(words):
        result = await turn(audio, listener, words, manager)
        turns.append(result)
        atomic_json(folder / 'partner.json', turns)
        return result

    async with target(folder) as show:
        # Only the spoken request and the image seen by Reachy's camera reach
        # Loopy. No coordinates or target state are sent to the application.
        await ask('Hello Loopy. Let’s play a game. Say ready when you can see my laptop.')
        prompt = asyncio.create_task(ask('Loopy, follow the red ball with the white star on the laptop screen.'))
        try:
            deadline = time.monotonic() + 14
            while time.monotonic() < deadline:
                if prompt.done():
                    prompt.result()
                state = await runtime_status(manager.config)
                track = (state.get('embodied') or {}).get('track') if state else None
                if track and any(s in track.get('label', '').lower() for s in ('ball', 'star', 'circle')):
                    break
                await asyncio.sleep(.35)
            await show('sweep')
            await asyncio.sleep(5.5)
            await prompt
        finally:
            prompt.cancel()
            await asyncio.gather(prompt, return_exceptions=True)
        await show('hidden')
        await asyncio.sleep(3)
        await show('right')
        await ask('Can you find the same ball again?')
        away = await ask('Now turn your head all the way to your right and stay there.')
        await show('hidden')
        await asyncio.sleep(2)
        await show('left')
        again = await ask('Please find that same red ball again.')
        before, after = away.get('objects'), again.get('objects')
        if (before and after and after['requests'] == before['requests'] and after['tracks'] == before['tracks']
                and (after['sight'] or {}).get('state') != 'tracking'):
            # A noisy room can turn "red ball" into a completely different
            # phrase. Keep both attempts, and never inject a command or point.
            await ask('Loopy, please look for that ball with a star again.')
        await asyncio.sleep(2)
        await show('hidden')
        await ask('Where is the ball now?')
        await ask('Stop looking for it. Nod your head once.')
        await show('sign')
        await ask('Loopy, please find my laptop screen.')
        await ask('What does the laptop screen say?')


async def listen_for_initiative(audio, manager):
    """Leave a full minute of quiet, then listen for an independent opening."""
    folder = Path(manager.get_state('recording'))
    start = time.monotonic()
    first_chunk, capture_start = len(audio.chunks), start
    revisions = []
    while True:
        state = await checked_status(manager)
        revision = state.get('situation', {}).get('source_revisions', {}).get('notebook')
        if not revisions or revisions[-1] != revision:
            revisions.append(revision)
        elapsed = time.monotonic() - start
        if state['state'] != 'engaged' or elapsed >= 112 or (
                elapsed >= 100 and (state.get('sounds') or {}).get('provider_status') in (None, 'IDLE')):
            break
        if elapsed < 55:
            # Exclude the tail of the answer that preceded the quiet interval.
            first_chunk, capture_start = len(audio.chunks), time.monotonic()
        await asyncio.sleep(1)
    report = {'kind': 'quiet', 'prompt': '', 'state': state['state'], 'heard': '',
              'seconds': round(elapsed, 2), 'notebook_revisions': revisions}
    if elapsed >= 60 and len(audio.chunks) > first_chunk:
        samples = np.concatenate(audio.chunks[first_chunk:])
        evidence_start = capture_start + 1
        observed = evidence(folder, evidence_start, samples, capture_start)
        observed.pop('prompt_end_t')
        report.update(observed, observed_from=evidence_start)
        if 'speaker_latency_s' in report:
            start_sample = sum(map(len, audio.chunks[:first_chunk]))
            onset = report['audio'].get('aligned_reference_start_seconds') or (1 + report['speaker_latency_s'])
            report['mic_reply_samples'] = [start_sample + round(max(0., onset - .3) * RATE),
                                           start_sample + len(samples)]
    return report


async def conversation(audio, listener, args, manager, folder):
    prompts = iter(EXPLORE + SCRIPT if args.mode == 'explore' else SCRIPT)
    if args.mode == 'voice':
        prompts = iter((SCRIPT[5], SCRIPT[0], SCRIPT[4], SCRIPT[5]))
    turns = []
    try:
        # Explore adds up to 112 seconds of quiet after the ordinary prompts.
        default_limit = {'scripted': 180, 'explore': 420}.get(args.mode, 300)
        async with asyncio.timeout(args.seconds or default_limit):
            if args.mode == 'objects':
                await object_game(audio, listener, manager, folder, turns)
                return {'turns': turns, 'timed_out': False}
            while True:
                if args.mode == 'interactive':
                    print('Mac prompt (empty to finish)', file=sys.stderr, flush=True)
                    words = await read_prompt()
                else:
                    words = next(prompts, '')
                if not words:
                    break
                result = await turn(audio, listener, words, manager, interrupt=words == EXPLORE[0])
                turns.append(result)
                if words == SCRIPT[5] and result['state'] == 'asleep':
                    result = await turn(audio, listener, words, manager, retry=True)
                    turns.append(result)
                if words == SCRIPT[5] and result['state'] != 'engaged':
                    atomic_json(folder / 'partner.json', turns)
                    break
                atomic_json(folder / 'partner.json', turns)
                if args.mode == 'interactive':
                    print(json.dumps(result), file=sys.stderr, flush=True)
            if args.mode == 'explore' and turns and turns[-1]['state'] == 'engaged':
                turns.append(await listen_for_initiative(audio, manager))
                atomic_json(folder / 'partner.json', turns)
    except TimeoutError:
        return {'turns': turns, 'timed_out': True}
    return {'turns': turns, 'timed_out': False}


async def run_check(audio, listener, args, manager, root):
    voice = args.mode == 'voice'
    # A cancelled launcher cannot abandon a host or an in-flight motor enable.
    # Wait for the pending operation so its completion or rollback is known.
    start = asyncio.create_task(manager.start_backend() if voice else manager.play())
    try:
        await asyncio.shield(start)
        results = await conversation(audio, listener, args, manager, root)
    finally:
        await start
        if voice:
            await manager.finish_stop(await runtime_status(manager.config), manager.owned_backend(), True)
            shutdown = {'stopped': True, 'torque': 'unchanged'}
        else:
            shutdown = await manager.end()
    return results | {'end': shutdown, 'folder': str(root)}


async def check(args, paths):
    if sys.platform != 'darwin':
        raise RuntimeError('Use scripts/loopy on the Mac or from OrbStack')
    if args.camera and args.mode in ('audio', 'voice'):
        raise ValueError('Use --camera with a movement check')
    if args.mode == 'audio':
        async with Listener() as listener:
            with MacAudio() as audio:
                return await turn(audio, listener, 'Testing the microphone with a purple balloon and a yellow submarine.')
    current = load_config(paths)
    if await runtime_status(current):
        raise RuntimeError('A session is already running. Leaving it alone.')
    from loopy.devices.health import RobotHealth
    from loopy.runtime.app import health_snapshot

    settings = current['settings']
    if settings['mode'] != 'network':
        raise RuntimeError('The Mac partner requires the physical profile')
    with RobotHealth(settings['host']) as health:
        state = health_snapshot(health, settings['hardware_id'])
        if args.mode != 'voice':
            verify_fold(state)
    # Keep diagnostic memories, control receipts and media out of personal sessions.
    root = paths.session_root / ('check-' + uuid.uuid4().hex)
    root.mkdir(parents=True, mode=0o700)
    runtime = Path(tempfile.mkdtemp(prefix='loopy-check-', dir='/private/tmp'))
    overrides = dict(LOOPY_CONFIG_HOME=str(root / 'config'), LOOPY_RUNTIME_DIR=str(runtime),
                     LOOPY_SESSION_ROOT=str(root / 'recordings'), LOOPY_PLAY_DATABASE=str(root / 'db/state.sqlite'))
    previous = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        private = Paths()
        if args.mode == 'voice':
            settings = settings | dict(body_controller='classic', body_checkpoint=None, speech_director=None, motion=False,
                                       body_motion='plans',
                                       body_face_follow=False, body_idle_motion=False, body_assist='off', body_mirror_tilt=None,
                                       body_mirror_distance=False, body_mirror_policy=None, body_hud=False, body_camera_fps=None,
                                       recorded_moves=False, er='off', er_track='off', autonomy=False)
        atomic_json(private.config, current | {'settings': settings | {'recording': True, 'laptop_mic': False, 'memstore': False},
                    'control_socket': str(runtime / 'control.sock'), 'coordination_socket': str(runtime / 'coord.sock')})
        manager = SessionManager(private)
        try:
            from loopy.operator.mac_camera import side_view
            # Scripted checks can transcribe after End. Keep Whisper out of
            # memory during the live body model and keep a natural turn pace.
            interactive = args.mode == 'interactive'
            async with Listener() if interactive else nullcontext() as listener, side_view(root) if args.camera else nullcontext():
                with MacAudio() as audio:
                    try:
                        report = await run_check(audio, listener, args, manager, root)
                        # Preserve the verified shutdown even if the terminal
                        # disappears while Whisper is transcribing the run.
                        atomic_json(root / 'partner-end.json', report['end'])
                    finally:
                        if audio.chunks:
                            import soundfile as sf
                            pcm = np.concatenate(audio.chunks)
                            sf.write(root / 'partner-mic.wav', pcm, RATE)
            pending = [t for t in report['turns'] if 'mic_reply_samples' in t]
            if pending:
                async with Listener() as listener:
                    for t in pending:
                        start, end = t['mic_reply_samples']
                        t['heard'] = await listener.hear(pcm[start:end])
                atomic_json(root / 'partner.json', report['turns'])
            return report
        finally:
            manager.db.close()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

#!/usr/bin/env python3
"""Opt-in synthetic Live uptake probe. Real adapter; discarded audio; no robot/media capture."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from dotenv import dotenv_values  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402

from loopy.contracts.observations import ObservationHub  # noqa: E402
from loopy.contracts.situation import freeze  # noqa: E402
from loopy.prompts import SessionCaps  # noqa: E402
from loopy.providers.gemini_runtime import GeminiConfig, GeminiProvider  # noqa: E402
from loopy.runtime.runtime import State, Supervisor  # noqa: E402
from tests.test_gemini_runtime import Outputs  # noqa: E402


async def run():
    env = {**dotenv_values(ROOT/'.env'), **os.environ}
    key = env.get('GEMINI_API_KEY') or env.get('GOOGLE_API_KEY')
    if not key:
        raise RuntimeError('Gemini credential unavailable')
    current = {'memory': {'records': [{'id': 'synthetic-color', 'revision': 1,
                'text': 'The user reports the imaginary boat Minnow has a blue flag.', 'source': 'user_report'}]},
               'occupation': [{'id': 'synthetic-play', 'kind': 'imagination', 'revision': 1,
                'subject': 'Paper boat expedition', 'account': 'Minnow is imagined, not a real observed boat.'}],
               'activities': [], 'conversation': []}
    provider = None
    observations = []
    audio_bytes = 0

    class DiscardAudio(Outputs):
        motion_ready = False
        async def speech(self, effect, data):
            nonlocal audio_bytes
            audio_bytes += len(data)
            return True
        def motion(self, effect, **kwargs):
            raise AssertionError('Probe has no physical outputs')

    def observe(kind, **values):
        if kind == 'assistant_text' and not values.get('provisional') and values.get('text'):
            observations.append(values['text'])

    async def opener():
        try:
            return await connect('wss://generativelanguage.googleapis.com/ws/'
                'google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=' + quote(key, safe=''),
                open_timeout=15, close_timeout=3, max_size=2*1024*1024)
        except Exception:
            raise RuntimeError('Gemini probe connection failed') from None

    def build():
        nonlocal provider
        provider = GeminiProvider(runtime, outputs, hub, opener,
            config=GeminiConfig(camera_enabled=False, motion_available=False, search=False, include_thoughts=False),
            capabilities=lambda: SessionCaps(motion=False, camera=False, search=False),
            situation=lambda: freeze('synthetic-probe', current), on_observation=observe)
        return provider

    runtime = Supervisor(build)
    outputs, hub = DiscardAudio(runtime), ObservationHub()
    async def wait(check):
        async with asyncio.timeout(30):
            while not check():
                await asyncio.sleep(.05)
    async def question(text):
        count = len(observations)
        await provider._ws.send(json.dumps({'realtimeInput': {'text': text}}))
        await wait(lambda: len(observations) > count and provider.interaction_status == 'IDLE')
        return observations[-1]

    try:
        runtime.wake()
        await wait(lambda: runtime.snapshot.state == State.ENGAGED and provider and provider.ready)
        await asyncio.sleep(1.5)
        silent = not observations and audio_bytes == 0
        first = await question('Synthetic test: in one brief English sentence, what is the saved name and flag color of our imaginary boat?')
        current['memory']['records'][0].update(revision=2,
            text='Correction from the user: the imaginary boat Minnow has a red flag, replacing the earlier blue report.')
        provider._orientation_refresh = True
        provider._send_ready.set()
        await wait(lambda: provider._orientation_baseline == freeze('synthetic-probe', current))
        correction = await question('What is the latest flag color? One brief English sentence, please.')
        runtime.sleep()
        await wait(lambda: runtime.snapshot.state == State.ASLEEP)
        runtime.wake()
        await wait(lambda: runtime.snapshot.state == State.ENGAGED and provider.ready)
        restored = await question('After the fresh context, what is our boat called, what color is its flag, and is it real or imaginary? One brief English sentence.')
        return {'model': 'gemini-3.8-live-extended-thinking', 'evidence': 'synthetic real-provider uptake, no hardware',
                'orientation_silent': silent, 'initial': first, 'after_revision_refresh': correction,
                'fresh_session': restored, 'passed': silent and 'blue' in first.lower() and 'red' in correction.lower()
                and 'minnow' in restored.lower() and 'red' in restored.lower() and 'imagin' in restored.lower(),
                'physical_acceptance': False, 'actual_server_compaction_exercised': False}
    finally:
        await runtime.aclose()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = asyncio.run(run())
    except Exception as error:
        result = {'passed': False, 'error_type': type(error).__name__, 'physical_acceptance': False}
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))
"""Run with the structured-reads venv; fake inference, real HTTP handler."""
import asyncio
import contextlib
import threading
import unittest
from types import SimpleNamespace

import httpx
from ar_read import ARReader, SlotPool
from read_budget import ReadBudget, ReadExpired
from server_ar import create_app


class BlockingReader:
    model_path = 'test-model'
    n_probs = 64

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.budget = None

    def read_auto(self, *args, budget, **kwargs):
        self.calls += 1
        self.budget = budget
        self.started.set()
        self.release.wait(2)
        budget.check()
        return {'answers': {}, 'log': {'prompt_tokens': 1, 'wall_ms': 1, 'forward_ms': []},
                'escalated': []}


class LifetimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnected_read_keeps_lane_until_worker_finishes(self):
        reader = BlockingReader()
        app = create_app(reader)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            body = {'state': {}, 'questions': {}, 'think': 'never'}
            headers = {'X-Loopy-Read-Lane': 'behavior', 'X-Loopy-Read-Timeout-Ms': '1000'}
            first = asyncio.create_task(client.post('/v1/systemone', json=body, headers=headers))
            await asyncio.to_thread(reader.started.wait, 1)
            first.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await first
            second = await client.post('/v1/systemone', json=body, headers=headers)
            self.assertEqual(second.status_code, 429)
            self.assertEqual(reader.calls, 1)
            self.assertEqual(app.state.read_stats['active'], 1)
            reader.release.set()
            async with asyncio.timeout(2):
                while app.state.read_stats['active']:
                    await asyncio.sleep(.01)
            self.assertEqual(app.state.read_stats['expired'], 1)
            third = await client.post('/v1/systemone', json=body, headers=headers)
            self.assertEqual(third.status_code, 200)

    async def test_deadline_stops_completed_worker_without_returning_stale_result(self):
        reader = BlockingReader()
        app = create_app(reader)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            task = asyncio.create_task(client.post('/v1/systemone',
                json={'state': {}, 'questions': {}, 'think': 'never'},
                headers={'X-Loopy-Read-Lane': 'identity', 'X-Loopy-Read-Timeout-Ms': '10000'}))
            await asyncio.to_thread(reader.started.wait, 1)
            self.assertIsNotNone(reader.budget)
            reader.budget.deadline = 0
            reader.release.set()
            response = await task
            self.assertEqual(response.status_code, 504)
            self.assertEqual(app.state.read_stats['active'], 0)

    async def test_cancelled_slot_wait_does_not_claim_a_slot(self):
        pool = SlotPool(1)
        slot, _ = pool.take()
        budget = ReadBudget(1)
        budget.cancel()
        with self.assertRaises(ReadExpired):
            pool.take(budget=budget)
        pool.give(slot)
        self.assertEqual(len(pool.free), 1)

    async def test_expiry_after_forward_is_observed_before_next_question(self):
        reader = ARReader.__new__(ARReader)
        reader.n_probs = 64
        budget = ReadBudget(1)
        calls = []
        def post(*args, **kwargs):
            calls.append(args)
            budget.cancel()
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {})
        reader.http = SimpleNamespace(post=post)
        with self.assertRaises(ReadExpired):
            reader.next_token([], budget=budget)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()

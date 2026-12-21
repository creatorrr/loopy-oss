import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Worker } from 'node:worker_threads';
import { once } from 'node:events';
import { DatabaseSync } from 'node:sqlite';
import { Store, type StoreOptions } from '../src/memory/store.js';

async function withStore(
  fn: (store: Store, path: string) => Promise<void>,
  options: StoreOptions = {},
) {
  const dir = await mkdtemp(join(tmpdir(), 'loopy-store-'));
  const path = join(dir, 'state.db');
  const store = new Store(path, options);
  try {
    await fn(store, path);
  } finally {
    await store.close();
    await rm(dir, { recursive: true, force: true });
  }
}
test('transactional reservations refuse concurrent overspend and duplicate calls', async () =>
  withStore(async (store) => {
    const reserve = (id: string) =>
      store.call('reserve', {
        id,
        day: '2026-09-28',
        task: 't',
        ceilingMicros: 12000000,
        limitMicros: 20000000,
      });
    const attempts = await Promise.allSettled([reserve('a'), reserve('b')]);
    assert.equal(attempts.filter((r) => r.status === 'fulfilled').length, 1);
    const budget = await store.call('budget', { day: '2026-09-28' });
    assert.equal(budget.usedMicros, 12000000);
    await assert.rejects(reserve(budget.reservations[0].id), /already exists/);
    await store.call('settle', { id: budget.reservations[0].id, actualMicros: 5000000 });
    assert.equal((await store.call('budget', { day: '2026-09-28' })).usedMicros, 5000000);
  }));
test('unknown usage and restart retain reservation; admission day does not move', async () =>
  withStore(async (store, path) => {
    await store.call('reserve', {
      id: 'call',
      day: '2026-09-28',
      task: 't',
      ceilingMicros: 1000000,
      limitMicros: 20000000,
    });
    await store.call('settle', { id: 'call' });
    await store.close();
    const reopened = new Store(path);
    try {
      assert.equal((await reopened.call('budget', { day: '2026-09-28' })).usedMicros, 1000000);
      assert.equal((await reopened.call('budget', { day: '2026-09-29' })).usedMicros, 0);
    } finally {
      await reopened.close();
    }
  }));
test('cost overrun is retained and latches autonomous pricing fault', async () =>
  withStore(async (store) => {
    await store.call('reserve', {
      id: 'call',
      day: 'd',
      task: 't',
      ceilingMicros: 10,
      limitMicros: 20,
    });
    assert.equal((await store.call('settle', { id: 'call', actualMicros: 12 })).overrun, true);
    assert.ok((await store.call('budget', { day: 'd' })).fault);
    await store.call('settle', { id: 'call', actualMicros: 0 });
    assert.equal((await store.call('budget', { day: 'd' })).usedMicros, 12);
  }));
test('forget removes memory lineage and invalidates tasks, summaries and diagnostic content', async () =>
  withStore(async (store) => {
    await store.call('put', {
      kind: 'memory',
      id: 'raw',
      value: { id: 'raw', text: 'private detail', evidenceIds: [] },
    });
    await store.call('put', {
      kind: 'memory',
      id: 'summary',
      value: { id: 'summary', text: 'derived secret', evidenceIds: ['raw'] },
    });
    await store.call('put', {
      kind: 'task',
      id: 't',
      value: {
        id: 't',
        revision: 1,
        cancellationGeneration: 0,
        status: 'running',
        prompt: 'secret',
        evidenceIds: ['summary'],
      },
    });
    await store.call('event', {
      at: 1,
      event: { kind: 'task_progress', taskId: 't', text: 'secret' },
    });
    const forgotten = await store.call('forget', { id: 'raw', at: 2 });
    assert.deepEqual(new Set(forgotten.ids), new Set(['raw', 'summary', 't']));
    assert.deepEqual(forgotten.tasks, ['t']);
    assert.equal((await store.call('list', { kind: 'memory' })).length, 0);
    assert.equal((await store.call('get', { kind: 'task', id: 't' })).status, 'forgotten');
    assert.ok(!JSON.stringify(await store.call('events')).includes('secret'));
    assert.equal(
      await store.call('task_update', {
        id: 't',
        revision: 1,
        cancellationGeneration: 0,
        patch: { result: 'late' },
      }),
      false,
    );
    await assert.rejects(
      store.call('put', {
        kind: 'memory',
        id: 'resurrect',
        value: { text: 'secret', evidenceIds: ['raw'] },
      }),
      /Forgotten/,
    );
  }));
test('correct atomically supersedes memory and retains noncontent deletion marker', async () =>
  withStore(async (store) => {
    await store.call('put', {
      kind: 'memory',
      id: 'old',
      value: { id: 'old', text: 'wrong', evidenceIds: [] },
    });
    const result = await store.call('correct', {
      id: 'old',
      at: 10,
      value: { id: 'new', text: 'correct', evidenceIds: [] },
    });
    assert.equal(result.replacement.text, 'correct');
    assert.equal(await store.call('get', { kind: 'memory', id: 'old' }), null);
    await assert.rejects(
      store.call('put', { kind: 'memory', id: 'old', value: { text: 'wrong' } }),
      /Forgotten/,
    );
  }));
test('retention removes old and overflow diagnostics without deleting memories or budget', async () =>
  withStore(async (store) => {
    await store.call('put', { kind: 'memory', id: 'm', value: { text: 'keep' } });
    await store.call('event', { at: 1, event: { text: 'old' } });
    await store.call('event', { at: 100000000, event: { text: 'fresh one' } });
    await store.call('event', { at: 100000000, event: { text: 'fresh two' } });
    await store.call('retain', { now: 100000000, days: 1, maxBytes: 25 });
    assert.equal((await store.call('events')).length, 1);
    assert.ok(await store.call('get', { kind: 'memory', id: 'm' }));
  }));
test('idempotent request ledger distinguishes uncertain from completed', async () =>
  withStore(async (store) => {
    assert.equal(
      (await store.call('claim_request', { id: 'r', fingerprint: 'a', at: 1 })).claimed,
      true,
    );
    assert.equal(
      (await store.call('claim_request', { id: 'r', fingerprint: 'a', at: 2 })).existing.status,
      'pending',
    );
    await assert.rejects(
      store.call('claim_request', { id: 'r', fingerprint: 'different', at: 2 }),
      /conflict/,
    );
    await store.call('finish_request', { id: 'r', result: { accepted: true } });
    assert.equal(
      (await store.call('claim_request', { id: 'r', fingerprint: 'a', at: 3 })).existing.status,
      'completed',
    );
  }));
test('forget memory tombstones raw evidence so replay cannot reconstruct it', async () =>
  withStore(async (store) => {
    await store.call('put', {
      kind: 'evidence',
      id: 'observation:42',
      value: { text: 'private input' },
    });
    await store.call('put', {
      kind: 'memory',
      id: 'memory:42',
      value: { text: 'remembered', evidenceIds: ['observation:42'] },
    });
    await store.call('forget', { id: 'memory:42', at: 10 });
    assert.equal(await store.call('is_forgotten', { id: 'observation:42' }), true);
    await assert.rejects(
      store.call('put', {
        kind: 'memory',
        id: 'replay',
        value: { text: 'remembered', evidenceIds: ['observation:42'] },
      }),
      /Forgotten/,
    );
  }));

test('database watchdog rejects all RPCs, terminates hung worker and never replays committed work', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'loopy-store-watchdog-'));
  const path = join(dir, 'state.db');
  // This real worker commits before hanging without its RPC response. The host
  // cannot infer transaction success from the timeout and must never replay it.
  const worker = new Worker(
    `
    const { parentPort, workerData } = require('node:worker_threads');
    const { DatabaseSync } = require('node:sqlite');
    const db = new DatabaseSync(workerData.path);
    db.exec('CREATE TABLE writes (id INTEGER, op TEXT)');
    parentPort.on('message', ({ id, op }) => {
      db.prepare('INSERT INTO writes VALUES (?, ?)').run(id, op);
      parentPort.postMessage({ committed: id });
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0);
    });
    parentPort.postMessage({ ready: true });
  `,
    { eval: true, workerData: { path } },
  );
  await once(worker, 'message');
  const exited = once(worker, 'exit');
  const store = new Store(path, { worker, rpcTimeoutMs: 100 });
  try {
    const first = store.call('put', { id: 'unknown' });
    const second = store.call('budget', { day: 'today' });
    const results = await Promise.allSettled([first, second]);
    for (const result of results) {
      assert.equal(result.status, 'rejected');
      if (result.status === 'rejected')
        assert.match(result.reason.message, /timed out; outcome unknown/);
    }
    await exited;
    assert.equal(worker.threadId, -1);
    await assert.rejects(store.call('put', { id: 'retry' }), /timed out; outcome unknown/);
    await Promise.all([store.close(), store.close()]);
    const persisted = new DatabaseSync(path);
    try {
      const writes = persisted.prepare('SELECT id, op FROM writes').all();
      assert.equal(writes.length, 1);
      assert.equal(writes[0].op, 'put');
    } finally {
      persisted.close();
    }
  } finally {
    await store.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('day budget queries use the reservations index', async () =>
  withStore(async (store, path) => {
    await store.call('ping');
    // Closing a healthy store also clears its close RPC deadline.
    await store.close();
    const db = new DatabaseSync(path);
    try {
      const plan = db
        .prepare('EXPLAIN QUERY PLAN SELECT * FROM reservations WHERE day=?')
        .all('today');
      assert.match(JSON.stringify(plan), /reservations_day/);
    } finally {
      db.close();
    }
  }));

test('successful RPC clears its watchdog rather than failing the store later', async () =>
  withStore(
    async (store) => {
      await store.call('ping');
      await new Promise((resolve) => setTimeout(resolve, 1100));
      await store.call('ping');
    },
    { rpcTimeoutMs: 1000 },
  ));

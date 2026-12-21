import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CoordinatorServices } from '../src/cognition/services.js';
import { Cognition } from '../src/cognition/cognition.js';
import { Store } from '../src/memory/store.js';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}
async function promptly<T>(promise: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error('Blocked behind result acknowledgement')), 1000);
      }),
    ]);
  } finally {
    clearTimeout(timer!);
  }
}
async function fixture() {
  const db = new Store(':memory:');
  // Real cognition/storage, with worker execution disabled. No paid provider.
  const cognition = new Cognition(db, { mode: 'shadow' });
  const requests: Record<string, any>[] = [];
  const replies = new Map<string, ReturnType<typeof deferred<Record<string, any>>>>();
  const services = new CoordinatorServices(
    db,
    cognition,
    {
      request: (request) => {
        requests.push(request);
        if (request.command !== 'cognition_result') return Promise.resolve({ accepted: true });
        const response = deferred<Record<string, any>>();
        replies.set(request.task_id, response);
        return response.promise;
      },
      grant: () => {},
    },
    'chord',
    ['cognition', 'memory', 'autonomy'],
  );
  await services.start({
    state: 'engaged',
    scope: { epoch: 5 },
    coordination: { user_utterance: 'u1' },
  });
  async function complete(id = 't1', evidenceIds: string[] = []) {
    const added = await services.command({
      id: `add:${id}`,
      command: 'task',
      task_id: id,
      prompt: 'Question',
      evidenceIds,
    });
    await db.call('put', {
      kind: 'task',
      id,
      value: {
        ...added.task,
        status: 'completed',
        result: { text: 'Saved answer', citations: [] },
      },
    });
  }
  async function drained() {
    await promptly(
      (async () => {
        while (true) {
          await services.tick();
          if ((await services.command({ command: 'status' })).coordination.pending_deliveries === 0)
            return;
          await new Promise((resolve) => setTimeout(resolve, 5));
        }
      })(),
    );
  }
  return { db, cognition, requests, replies, services, complete, drained };
}

test('delayed result acknowledgement does not block cancellation and cannot revive its revision', async () => {
  const v = await fixture();
  try {
    await v.complete();
    await promptly(v.services.tick());
    assert.equal((await v.db.call('get', { kind: 'delivery', id: 't1:1' })).status, 'unknown');
    const cancelled = await promptly(
      v.services.command({
        id: 'cancel',
        command: 'cancel',
        task_id: 't1',
        expected_revision: 1,
      }),
    );
    assert.equal(cancelled.task.status, 'cancelled');
    assert.deepEqual(
      v.requests.map((r) => r.command),
      ['cognition_result', 'cognition_invalidate'],
    );
    v.replies.get('t1')!.resolve({ accepted: true });
    await v.drained();
    assert.equal((await v.db.call('get', { kind: 'task', id: 't1' })).revision, 2);
    assert.equal((await v.db.call('get', { kind: 'delivery', id: 't1:1' })).status, 'unknown');
  } finally {
    await v.services.close();
  }
});

test('forgetting while a result waits cannot recreate erased delivery evidence on late acknowledgement', async () => {
  const v = await fixture();
  try {
    const memory = await v.services.command({
      id: 'add-memory',
      command: 'memory_add',
      text: 'Reported preference',
    });
    await v.complete('t1', [memory.id]);
    await promptly(v.services.tick());
    await promptly(
      v.services.command({ id: 'forget', command: 'memory_forget', memory_id: memory.id }),
    );
    assert.equal((await v.db.call('get', { kind: 'task', id: 't1' })).status, 'forgotten');
    assert.equal(await v.db.call('get', { kind: 'delivery', id: 't1:1' }), null);
    v.replies.get('t1')!.resolve({ accepted: true });
    await v.drained();
    assert.equal(await v.db.call('get', { kind: 'delivery', id: 't1:1' }), null);
  } finally {
    await v.services.close();
  }
});

test('result deliveries are bounded and pause/close do not await a stuck acknowledgement', async () => {
  const v = await fixture();
  try {
    for (let n = 0; n < 5; n++) await v.complete(`t${n}`);
    await promptly(v.services.tick());
    assert.equal(v.replies.size, 4);
    await promptly(v.services.command({ id: 'pause', command: 'pause_autonomy' }));
    await v.services.tick();
    assert.equal(v.replies.size, 4);
    assert.equal(await v.db.call('get', { kind: 'delivery', id: 't4:1' }), null);
    await promptly(v.services.close());
    // A later transport failure is observed and cannot trigger unhandled rejection or store writes.
    for (const response of v.replies.values()) response.reject(new Error('Peer stopped'));
    await new Promise((resolve) => setImmediate(resolve));
  } finally {
    await v.services.close();
  }
});

test('unknown delivery claims are durable and never automatically retried', async () => {
  const v = await fixture();
  try {
    await v.complete();
    await v.services.tick();
    v.replies.get('t1')!.reject(new Error('Acknowledgement lost'));
    await v.drained();
    await v.services.tick();
    assert.equal(v.requests.filter((r) => r.command === 'cognition_result').length, 1);
    assert.equal((await v.db.call('get', { kind: 'delivery', id: 't1:1' })).status, 'unknown');
  } finally {
    await v.services.close();
  }
});

test('a current acknowledged result records one returned delivery without another send', async () => {
  const v = await fixture();
  try {
    await v.complete();
    await v.services.tick();
    v.replies.get('t1')!.resolve({ accepted: true });
    await v.drained();
    const delivered = await v.db.call('get', { kind: 'delivery', id: 't1:1' });
    assert.equal(delivered.status, 'returned');
    assert.equal(delivered.result.accepted, true);
    await v.services.tick();
    assert.equal(v.requests.filter((r) => r.command === 'cognition_result').length, 1);
  } finally {
    await v.services.close();
  }
});

test('a current status snapshot repairs a lost context-refreshed event only for the exact stale revision', async () => {
  const v = await fixture();
  try {
    for (let n = 0; n < 2; n++) {
      const memory = await v.cognition.command({ op: 'memory_add', text: `Preference ${n}` });
      await v.cognition.command({ op: 'memory_forget', memory_id: memory.id });
    }
    assert.equal((await v.cognition.snapshot()).contextRevision, 2);
    for (const coordination of [
      { memory_context_stale: false, memory_context_revision: 1 },
      { memory_context_stale: false, memory_context_revision: 3 },
      { memory_context_stale: true, memory_context_revision: 2 },
      { memory_context_stale: false },
    ]) {
      v.services.telemetry('status', { state: 'engaged', coordination });
      await v.services.tick();
      assert.equal((await v.cognition.snapshot()).providerContextStale, true);
    }
    v.services.telemetry('status', {
      state: 'engaged',
      coordination: { memory_context_stale: false, memory_context_revision: 2 },
    });
    await v.services.tick();
    assert.equal((await v.cognition.snapshot()).providerContextStale, false);
    assert.equal((await v.cognition.snapshot()).contextRevision, 2);
  } finally {
    await v.services.close();
  }
});

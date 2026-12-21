import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, chmod, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer, createConnection, type Socket } from 'node:net';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { CoordinatorServices, type CognitionService } from '../src/cognition/services.js';
import { InteractionPolicy } from '../src/cognition/policy.js';
import { Store } from '../src/memory/store.js';
import { Cognition, type ResearchWorker } from '../src/cognition/cognition.js';
import { SnapshotChunks } from '../src/main.js';
import { encode, Decoder } from '../src/protocol/protocol.js';
class FakeCognition implements CognitionService {
  commands: any[] = [];
  ticks: any[] = [];
  closed = false;
  state: any = { tasks: [], memories: [], agenda: [], budget: {}, providerContextStale: false };
  async command(request: any) {
    this.commands.push(request);
    return {
      accepted: true,
      task: { id: request.task_id ?? 'task', revision: 1, status: 'queued' },
    };
  }
  async snapshot() {
    return this.state;
  }
  async tick(state: any) {
    this.ticks.push(state);
  }
  async close() {
    this.closed = true;
  }
}
async function fixture(
  mode: 'shadow' | 'chord' = 'chord',
  caps = ['interaction', 'cognition', 'memory', 'autonomy'],
  now = Date.now,
) {
  const db = new Store(':memory:');
  const cognition = new FakeCognition();
  const requests: any[] = [];
  const grants: any[] = [];
  const services = new CoordinatorServices(
    db,
    cognition,
    {
      request: async (request) => {
        requests.push(request);
        return { accepted: true };
      },
      grant: (grant) => grants.push(grant),
    },
    mode,
    caps,
    now,
  );
  await services.start({
    state: 'asleep',
    scope: { epoch: 5 },
    coordination: { user_utterance: 7 },
  });
  return { db, cognition, requests, grants, services };
}
test('one private development reaches an engaged host only after a quiet minute', async () => {
  let now = 100;
  const v = await fixture('chord', undefined, () => now);
  try {
    const thread = { id: 'paper-boat', revision: 2 };
    Object.assign(v.cognition.state, { autonomyEnabled: true, threads: [thread] });
    const offer = {
      id: 'development:boat',
      threadId: thread.id,
      threadRevision: thread.revision,
      status: 'private',
      expiresAt: now + 90000,
      kind: 'imagination',
      text: 'An imaginary expedition on a paper boat.',
      expression: 'curious',
    };
    await v.db.call('put', { kind: 'development', id: offer.id, value: offer });
    v.services.telemetry('status', { state: 'engaged', situation: { activities: [] } });
    const openings = () => v.requests.filter((r) => r.command === 'cognitive_offer');
    now += 59999;
    await v.services.tick();
    assert.equal(openings().length, 0);
    now++;
    await v.services.tick();
    await v.services.tick();
    assert.equal(openings().length, 1);
    assert.equal(openings()[0].text, offer.text);
    assert.equal(openings()[0].thread_revision, thread.revision);
    assert.equal(openings()[0].expression, offer.expression);
  } finally {
    await v.services.close();
  }
});
test('Chord lifecycle and shadow prevent paid dispatch', async () => {
  const v = await fixture('shadow');
  try {
    assert.deepEqual(v.grants[0].allowed_sources, ['primary']);
    await assert.rejects(
      v.services.command({ id: 'shadow-task', command: 'task', prompt: 'Question' }),
      /not promoted/,
    );
    await v.services.tick();
    assert.equal(v.cognition.ticks[0].allowAutonomy, false);
    assert.equal(v.cognition.commands.length, 0);
    assert.equal(
      (await v.services.command({ id: 'attach', command: 'status' })).coordination.mode,
      'shadow',
    );
  } finally {
    await v.services.close();
  }
  assert.equal(v.cognition.closed, true);
});
test('durable mutation IDs admit once, reject changed payload and reconcile', async () => {
  const v = await fixture();
  try {
    const r = { id: 'operator-1', command: 'task', task_id: 't1', prompt: 'Research this' };
    const [first, second] = await Promise.all([v.services.command(r), v.services.command(r)]);
    assert.equal(first.accepted, true);
    assert.equal(second.duplicate, true);
    assert.equal(v.cognition.commands.length, 1);
    await assert.rejects(v.services.command({ ...r, prompt: 'Different' }), /ID conflict/);
    const known = await v.services.command({
      id: 'lookup',
      command: 'request_status',
      request_id: r.id,
    });
    assert.equal(known.found, true);
    assert.ok(!JSON.stringify(known).includes('Research this'));
    assert.deepEqual(
      await v.services.command({ id: 'lookup', command: 'request_status', request_id: 'missing' }),
      { found: false },
    );
    const context = await v.db.call('get', { kind: 'task_context', id: 't1:1' });
    assert.equal(context.conversation_epoch, 5);
    assert.equal(context.user_utterance, 7);
  } finally {
    await v.services.close();
  }
});
test('results and invalidations request Python admission without physical authority', async () => {
  const v = await fixture();
  try {
    await v.services.command({
      id: 'new-task',
      command: 'task',
      task_id: 't1',
      prompt: 'A question',
    });
    v.cognition.state.tasks = [
      {
        id: 't1',
        revision: 1,
        status: 'completed',
        evidenceIds: ['m1'],
        result: { text: 'An answer', citations: [] },
      },
    ];
    await v.db.call('put', { kind: 'task', id: 't1', value: v.cognition.state.tasks[0] });
    v.cognition.state.providerContextStale = true;
    v.cognition.state.contextRevision = 1;
    await v.services.tick();
    await v.services.tick();
    assert.equal(v.requests.filter((r) => r.command === 'cognition_result').length, 1);
    assert.equal(v.requests.find((r) => r.command === 'cognition_result').conversation_epoch, 5);
    assert.equal(v.requests.filter((r) => r.command === 'memory_invalidated').length, 1);
    assert.equal(v.cognition.ticks[0].asleep, true);
  } finally {
    await v.services.close();
  }
});
test('reported speech remains attributable evidence without automatic factual memory', async () => {
  const v = await fixture();
  try {
    const e = {
      event: 'observation',
      kind: 'user_text',
      text: 'A useful preference',
      id: 'u1',
      final: true,
    };
    await v.services.event(e);
    await v.services.event(e);
    assert.equal(v.cognition.commands.length, 1);
    assert.equal(v.cognition.commands[0].op, 'association_interrupt');
    assert.equal(
      (await v.db.call('get', { kind: 'evidence', id: 'observation:u1' })).source,
      'user_report',
    );
  } finally {
    await v.services.close();
  }
});
test('policy grants deterministic priority without a motor executor', () => {
  const p = new InteractionPolicy('chord');
  p.configure('chord', ['interaction']);
  const a = p.grant();
  const b = p.grant();
  assert.equal(b.version, a.version + 1);
  assert.equal(a.primary_preempts, true);
  assert.deepEqual(a.priority, ['primary', 'embodied', 'local_behavior']);
});
for (const ending of ['EOF', 'sequence gap'])
  test(
    `headless child is exclusive and exits on parent ${ending}`,
    { timeout: 12000 },
    async () => {
      const dir = await mkdtemp(join(tmpdir(), 'loopy-chord-host-'));
      await chmod(dir, 0o700);
      const socket = join(dir, 'python.sock');
      const consoleSocket = join(dir, 'console.sock');
      let peer: Socket | undefined;
      let heartbeat: NodeJS.Timeout | undefined;
      const messages: any[] = [];
      const server = createServer((client) => {
        peer = client;
        const decoder = new Decoder();
        client.on('data', (chunk) => {
          for (const m of decoder.feed(chunk)) {
            messages.push(m);
            if (m.kind === 'hello') {
              client.write(
                encode({
                  version: 1,
                  kind: 'welcome',
                  id: 'w',
                  boot: 'test-python',
                  generation: 1,
                  sequence: 0,
                  payload: { snapshot: { state: 'asleep' }, mode: 'shadow', capabilities: [] },
                }),
              );
              heartbeat = setInterval(
                () =>
                  client.write(
                    encode({
                      version: 1,
                      kind: 'heartbeat',
                      id: 'h',
                      boot: 'test-python',
                      generation: 1,
                      sequence: 0,
                      payload: {},
                    }),
                  ),
                250,
              );
            }
          }
        });
      });
      server.listen(socket);
      await once(server, 'listening');
      await chmod(socket, 0o600);
      const child = spawn(
        process.execPath,
        [
          'dist/main.js',
          '--socket',
          socket,
          '--console-socket',
          consoleSocket,
          '--database',
          join(dir, 'state.sqlite'),
          '--mode',
          'shadow',
        ],
        { cwd: new URL('../', import.meta.url), stdio: ['ignore', 'pipe', 'pipe'] },
      );
      let stderr = '';
      child.stderr.on('data', (chunk) => {
        stderr += chunk;
      });
      try {
        let response: any;
        const deadline = Date.now() + 7000;
        while (Date.now() < deadline) {
          try {
            response = await new Promise<any>((resolve, reject) => {
              const c = createConnection(consoleSocket);
              const d = new Decoder();
              c.setTimeout(500, () => {
                c.destroy();
                reject(new Error('timeout'));
              });
              c.once('connect', () => c.write(encode({ id: 'attach', command: 'status' })));
              c.on('data', (chunk) => {
                for (const v of d.feed(chunk)) {
                  c.destroy();
                  resolve(v);
                }
              });
              c.once('error', reject);
            });
            break;
          } catch {
            await new Promise((resolve) => setTimeout(resolve, 25));
          }
        }
        assert.equal(response?.ok, true, stderr);
        assert.equal(response.result.coordination.mode, 'shadow');
        assert.equal(messages.filter((m) => m.kind === 'grant').length, 1);
        assert.equal(
          messages.some((m) => m.kind === 'command'),
          false,
        );
        const duplicate = spawn(
          process.execPath,
          [
            'dist/main.js',
            '--socket',
            socket,
            '--console-socket',
            join(dir, 'duplicate-console.sock'),
            '--database',
            join(dir, 'state.sqlite'),
            '--mode',
            'shadow',
          ],
          { cwd: new URL('../', import.meta.url), stdio: 'ignore' },
        );
        const [duplicateCode] = await once(duplicate, 'exit');
        assert.equal(duplicateCode, 1);
        assert.equal(child.exitCode, null);
        const exited = once(child, 'exit');
        if (heartbeat) clearInterval(heartbeat);
        if (ending === 'EOF') peer?.destroy();
        else
          peer?.write(
            encode({
              version: 1,
              kind: 'event',
              id: 'gap',
              boot: 'test-python',
              generation: 1,
              sequence: 42,
              payload: { event: 'scope' },
            }),
          );
        const [code] = await exited;
        assert.equal(code, 0, stderr);
      } finally {
        if (heartbeat) clearInterval(heartbeat);
        child.kill('SIGKILL');
        peer?.destroy();
        await new Promise<void>((done) => server.close(() => done()));
        await rm(dir, { recursive: true, force: true });
      }
    },
  );

test('only selected saves seed consolidation, and forgetting prevents source replay', async () => {
  const db = new Store(':memory:');
  const cognition = new Cognition(db, { mode: 'shadow' });
  const requests: any[] = [];
  const services = new CoordinatorServices(
    db,
    cognition,
    {
      request: async (r) => {
        requests.push(r);
        return { accepted: true };
      },
      grant: () => {},
    },
    'chord',
    ['memory', 'autonomy', 'cognition'],
  );
  await services.start({ state: 'asleep', scope: { epoch: 1 } });
  try {
    for (let i = 0; i < 5; i++) {
      await services.event({
        event: 'observation',
        id: `u${i}`,
        kind: 'user_text',
        text: `Observation ${i}`,
      });
      assert.equal((await cognition.snapshot()).memories.length, i);
      await services.command({
        id: `save${i}`,
        command: 'memory_add',
        text: `Observation ${i}`,
        source: 'user_report',
        evidenceIds: [`observation:u${i}`],
      });
    }
    const snapshot = await cognition.snapshot();
    assert.equal(snapshot.memories.length, 5);
    assert.equal(snapshot.agenda.length, 1);
    assert.equal(snapshot.agenda[0].kind, 'consolidation');
    assert.equal(snapshot.agenda[0].evidenceIds.length, 5);
    const memory = snapshot.memories[0];
    await services.command({ id: 'forget-once', command: 'memory_forget', memory_id: memory.id });
    await services.event({
      event: 'observation',
      id: 'u0',
      kind: 'user_text',
      text: 'Observation 0',
    });
    assert.equal((await cognition.snapshot()).memories.length, 4);
    assert.equal(await db.call('is_forgotten', { id: 'observation:u0' }), true);
    const journal = await db.call('events', {});
    assert.ok(!JSON.stringify(journal).includes('Observation 0'));
    assert.equal(requests[0].command, 'memory_invalidated');
  } finally {
    await services.close();
  }
});
async function realTaskFixture(
  onInvalidate?: (request: any, db: Store) => Promise<any>,
  worker?: ResearchWorker,
) {
  const db = new Store(':memory:');
  // Shadow cognition keeps deterministic queued tasks without any provider calls.
  const cognition = new Cognition(db, { mode: worker ? 'chord' : 'shadow', worker });
  const requests: any[] = [];
  const services = new CoordinatorServices(
    db,
    cognition,
    {
      request: async (request) => {
        requests.push(request);
        if (request.command === 'cognition_invalidate' && onInvalidate)
          return onInvalidate(request, db);
        return { accepted: true };
      },
      grant: () => {},
    },
    'chord',
    ['cognition'],
  );
  await services.start({ state: 'asleep', scope: { epoch: 5 } });
  await services.command({ id: 'create', command: 'task', task_id: 'task', prompt: 'Original' });
  return { db, cognition, requests, services };
}

test('invalid task changes leave Python context and the current task unchanged', async () => {
  const v = await realTaskFixture();
  try {
    const original = await v.db.call('get', { kind: 'task', id: 'task' });
    const context = await v.db.call('get', { kind: 'task_context', id: 'task:1' });
    const invalid = [
      { command: 'cancel', task_id: 'missing' },
      { command: 'revise', task_id: 'missing', prompt: 'New' },
      { command: 'cancel', task_id: 'task', expected_revision: 0 },
      { command: 'revise', task_id: 'task', expected_revision: 0, prompt: 'New' },
      ...[undefined, null, true, false, 1.5, 2, Number.MAX_SAFE_INTEGER + 1].map(
        (expected_revision) => ({
          command: 'revise',
          task_id: 'task',
          expected_revision,
          prompt: 'New',
        }),
      ),
      { command: 'revise', task_id: 'task', expected_revision: 1, prompt: '' },
      { command: 'revise', task_id: 'task', expected_revision: 1, prompt: '   ' },
      { command: 'revise', task_id: 'task', expected_revision: 1, prompt: 'x'.repeat(8001) },
      { command: 'revise', task_id: 'task', expected_revision: 1, prompt: { text: 'New' } },
    ];
    for (const [index, change] of invalid.entries()) {
      await assert.rejects(v.services.command({ id: `invalid-${index}`, ...change }));
      assert.deepEqual(await v.db.call('get', { kind: 'task', id: 'task' }), original);
      assert.deepEqual(await v.db.call('get', { kind: 'task_context', id: 'task:1' }), context);
      assert.deepEqual(v.requests, []);
    }
  } finally {
    await v.services.close();
  }
});

for (const command of ['cancel', 'revise'])
  test(`${command} validates then waits for Python invalidation before mutating task`, async () => {
    let entered!: () => void;
    const invalidating = new Promise<void>((resolve) => (entered = resolve));
    let release!: () => void;
    const acknowledged = new Promise<void>((resolve) => (release = resolve));
    const v = await realTaskFixture(async (request, db) => {
      assert.equal(request.task_id, 'task');
      assert.equal(request.operation, command);
      assert.equal(request.revision, 1);
      assert.equal((await db.call('get', { kind: 'task', id: 'task' })).revision, 1);
      entered();
      await acknowledged;
      return { accepted: true };
    });
    try {
      const changing = v.services.command({
        id: 'change',
        command,
        task_id: 'task',
        expected_revision: 1,
        prompt: 'Updated',
      });
      await invalidating;
      assert.equal((await v.db.call('get', { kind: 'task', id: 'task' })).revision, 1);
      // Even direct cognition callers cannot sneak a newer revision between
      // validation and the external acknowledgment.
      const competing = v.cognition.command({
        op: 'cancel',
        task_id: 'task',
        expected_revision: 1,
      });
      const stale = assert.rejects(competing, /Stale task revision/);
      let tickFinished = false;
      const tick = v.services.tick().then(() => {
        tickFinished = true;
      });
      await new Promise<void>((resolve) => setImmediate(resolve));
      assert.equal(tickFinished, false);
      release();
      const result = await changing;
      await stale;
      await tick;
      assert.equal(result.task.revision, 2);
      assert.equal(result.task.status, command === 'cancel' ? 'cancelled' : 'queued');
      assert.equal(result.task.prompt, command === 'cancel' ? 'Original' : 'Updated');
      assert.deepEqual(
        v.requests.map((request) => request.command),
        ['cognition_invalidate'],
      );
    } finally {
      release();
      await v.services.close();
    }
  });

test('completion during cancellation invalidation cannot deliver the revoked result', async () => {
  let finishResearch!: () => void;
  const completed = new Promise<void>((resolve) => (finishResearch = resolve));
  let invalidate!: () => void;
  const entered = new Promise<void>((resolve) => (invalidate = resolve));
  let acknowledge!: () => void;
  const acknowledged = new Promise<void>((resolve) => (acknowledge = resolve));
  const v = await realTaskFixture(
    async () => {
      invalidate();
      await acknowledged;
      return { accepted: true };
    },
    async () => {
      await completed;
      return { text: 'Old answer', citations: [] };
    },
  );
  try {
    const cancelling = v.services.command({
      id: 'cancel',
      command: 'cancel',
      task_id: 'task',
      expected_revision: 1,
    });
    await entered;
    finishResearch();
    let task: any;
    for (let attempt = 0; attempt < 100; attempt++) {
      task = await v.db.call('get', { kind: 'task', id: 'task' });
      if (task.status === 'completed') break;
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    assert.equal(task.status, 'completed');
    const tick = v.services.tick();
    acknowledge();
    await cancelling;
    await tick;
    assert.deepEqual(
      v.requests.map((request) => request.command),
      ['cognition_invalidate'],
    );
    assert.equal((await v.db.call('get', { kind: 'task', id: 'task' })).status, 'cancelled');
  } finally {
    finishResearch();
    acknowledge();
    await v.services.close();
  }
});

test('cancel still accepts an omitted expected revision', async () => {
  const v = await realTaskFixture();
  try {
    const result = await v.services.command({
      id: 'cancel-current',
      command: 'cancel',
      task_id: 'task',
    });
    assert.equal(result.task.status, 'cancelled');
    assert.equal(result.task.revision, 2);
    assert.deepEqual(
      v.requests.map((request) => request.command),
      ['cognition_invalidate'],
    );
  } finally {
    await v.services.close();
  }
});

test('rejected Python invalidation does not cancel or revise the task', async () => {
  const v = await realTaskFixture(async () => ({ accepted: false }));
  try {
    const original = await v.db.call('get', { kind: 'task', id: 'task' });
    await assert.rejects(
      v.services.command({
        id: 'cancel',
        command: 'cancel',
        task_id: 'task',
        expected_revision: 1,
      }),
    );
    assert.deepEqual(await v.db.call('get', { kind: 'task', id: 'task' }), original);
    assert.equal(v.requests.length, 1);
  } finally {
    await v.services.close();
  }
});

test('chunked snapshots publish only complete latest strict JSON within budget', () => {
  const chunks = new SnapshotChunks();
  const data = Buffer.from(JSON.stringify({ state: 'asleep', text: 'x'.repeat(90000) }));
  const parts = [
    data.subarray(0, 30000),
    data.subarray(30000, 60000),
    data.subarray(60000, 90000),
    data.subarray(90000),
  ];
  let result: any;
  for (let index = 0; index < parts.length; index++) {
    result = chunks.feed(
      { id: 'a', index, total: parts.length, data: parts[index].toString('base64') },
      0,
    );
    if (index < 3) assert.equal(result, undefined);
  }
  assert.equal(result.text.length, 90000);
  chunks.feed({ id: 'old', index: 0, total: 2, data: Buffer.from('{').toString('base64') }, 0);
  assert.equal(
    chunks.feed({ id: 'old', index: 1, total: 2, data: Buffer.from('}').toString('base64') }, 4000),
    undefined,
  );
  chunks.feed({ id: 'old', index: 0, total: 2, data: Buffer.from('{').toString('base64') }, 0);
  assert.equal(
    chunks.feed({ id: 'new', index: 1, total: 2, data: Buffer.from('}').toString('base64') }, 0),
    undefined,
  );
  assert.equal(
    chunks.feed(
      { id: 'bad', index: 0, total: 1, data: Buffer.from('{"x":1,"x":2}').toString('base64') },
      0,
    ),
    undefined,
  );
});
test('urgent sleep bypasses a waiting ordinary command and carries Python epoch', async () => {
  const v = await fixture();
  let release!: () => void;
  let started!: () => void;
  const waiting = new Promise<void>((resolve) => {
    release = resolve;
  });
  const entered = new Promise<void>((resolve) => {
    started = resolve;
  });
  v.cognition.command = async (request) => {
    started();
    await waiting;
    return { accepted: true, task: { id: request.task_id, revision: 1 } };
  };
  const task = v.services.command({
    id: 'slow-task',
    command: 'task',
    task_id: 'slow',
    prompt: 'Question',
  });
  try {
    await entered;
    const result = await v.services.command({ id: 'urgent-sleep', command: 'sleep' });
    assert.equal(result.accepted, true);
    assert.equal(v.requests[0].command, 'sleep');
    assert.equal(v.requests[0].expected_epoch, 5);
  } finally {
    release();
    await task;
    await v.services.close();
  }
});
test('operator and Live task origins are trusted out of band and dedup retains actor', async () => {
  const db = new Store(':memory:');
  const cognition = new Cognition(db, { mode: 'shadow' });
  const services = new CoordinatorServices(
    db,
    cognition,
    { request: async () => ({ accepted: true }), grant: () => {} },
    'chord',
    ['cognition'],
  );
  await services.start({ state: 'engaged', scope: { epoch: 1 } });
  try {
    const model = {
      id: 'tool:task',
      command: 'task',
      task_id: 'model-task',
      prompt: 'Question',
      origin: 'explicit',
      trustedOrigin: 'explicit',
    };
    await services.command(model, 'autonomous');
    assert.equal((await db.call('get', { kind: 'task', id: 'model-task' })).origin, 'autonomous');
    await assert.rejects(services.command(model, 'explicit'), /ID conflict/);
    await services.command({
      id: 'operator',
      command: 'task',
      task_id: 'operator-task',
      prompt: 'Question',
      origin: 'autonomous',
      trustedOrigin: 'autonomous',
    });
    assert.equal((await db.call('get', { kind: 'task', id: 'operator-task' })).origin, 'explicit');
  } finally {
    await services.close();
  }
});

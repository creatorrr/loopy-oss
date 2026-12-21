import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer, type Socket } from 'node:net';
import { chmod, mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { PiController, compactStatus, boundedText } from '../src/operator/pi-controller.js';
import { Decoder, encode } from '../src/protocol/protocol.js';

async function fixture(handler?: (request: any, socket: Socket) => void, direct = false) {
  const directory = await mkdtemp(join(tmpdir(), 'loopy-pi-controller-'));
  await chmod(directory, 0o700);
  const socket = join(directory, 'operator.sock');
  const requests: any[] = [];
  const connections = new Set<Socket>();
  const server = createServer((client) => {
    connections.add(client);
    client.on('error', () => {});
    client.on('close', () => connections.delete(client));
    const decoder = new Decoder();
    client.on('data', (bytes) => {
      const items = direct ? [JSON.parse(bytes.toString())] : decoder.feed(bytes);
      for (const request of items) {
        requests.push(request);
        if (handler) handler(request, client);
        else
          client.end(
            encode({ id: request.id, ok: true, result: { accepted: true, state: 'asleep' } }),
          );
      }
    });
  });
  server.listen(socket);
  await once(server, 'listening');
  await chmod(socket, 0o600);
  return {
    directory,
    socket,
    requests,
    close: async () => {
      for (const client of connections) client.destroy();
      await new Promise<void>((resolve) => server.close(() => resolve()));
      await rm(directory, { recursive: true, force: true });
    },
  };
}

test('attach and paged reads do not create a journal, tasks or mutations', async () => {
  const f = await fixture();
  try {
    const app = new PiController({ socket: f.socket });
    await app.restoreUnknowns();
    await app.read();
    await app.read('tasks', undefined, 20);
    await app.read('memory');
    await app.read('timeline', undefined, 42);
    assert.deepEqual(
      f.requests.map((request) => request.command),
      ['status', 'tasks', 'memory_list', 'timeline'],
    );
    assert.equal(f.requests[1].offset, 20);
    assert.equal(f.requests[3].after, 42);
    assert.deepEqual(await readdir(f.directory), ['operator.sock']);
  } finally {
    await f.close();
  }
});

test('a confirmed request is persisted before dispatch; same call never replays after reload', async () => {
  const f = await fixture();
  try {
    const app = new PiController({ socket: f.socket });
    const result: any = await app.mutate('task Compare two clocks', 'session-a', 'tool-a');
    assert.equal(result.outcome, 'definitive');
    assert.ok(result.taskId);
    const restored = new PiController({ socket: f.socket });
    const second: any = await restored.mutate('task Compare two clocks', 'session-a', 'tool-a');
    assert.equal(second.replayed, false);
    assert.equal(second.receipt.id, result.request.id);
    assert.equal(second.receipt.taskId, result.taskId);
    assert.equal(f.requests.length, 1);
  } finally {
    await f.close();
  }
});

test('lost mutation ack survives reload, blocks another action, and reconciles read-only', async () => {
  let original = '';
  const f = await fixture((request, socket) => {
    if (request.command === 'sleep') {
      original = request.id;
      socket.destroy();
    } else
      socket.end(
        encode({
          id: request.id,
          ok: true,
          result: {
            found: true,
            status: 'completed',
            result: { status: 'completed', accepted: true },
          },
        }),
      );
  });
  try {
    const app = new PiController({ socket: f.socket });
    const outcome: any = await app.mutate('sleep', 'session', 'call');
    assert.equal(outcome.outcome, 'unknown');
    const reload = new PiController({ socket: f.socket });
    await reload.restoreUnknowns();
    assert.ok(reload.client.model.unknown.has(original));
    await assert.rejects(reload.mutate('wake', 'session', 'other'), /Unresolved/);
    assert.equal(f.requests.length, 1);
    await reload.reconcile(original);
    assert.equal((await reload.journal.unresolved()).total, 0);
    assert.deepEqual(
      f.requests.map((request) => request.command),
      ['sleep', 'request_status'],
    );
  } finally {
    await f.close();
  }
});

test('pending or failed-or-unknown server receipt never clears local uncertainty', async () => {
  const f = await fixture((request, socket) =>
    socket.end(
      encode({
        id: request.id,
        ok: true,
        result: { found: true, status: 'completed', result: { status: 'failed_or_unknown' } },
      }),
    ),
  );
  try {
    const app = new PiController({ socket: f.socket });
    const id = randomUUID();
    await app.journal.begin({ requestId: id, command: 'wake', sessionId: 's', toolCallId: 't' });
    await app.reconcile(id);
    assert.equal((await app.journal.unresolved()).total, 1);
    assert.deepEqual(
      f.requests.map((request) => request.command),
      ['request_status'],
    );
  } finally {
    await f.close();
  }
});

test('direct unknown requires fresh inspection and acknowledgement, never a fabricated completion', async () => {
  const f = await fixture((request, socket) => {
    if (request.command === 'status') socket.end(JSON.stringify({ scope: { epoch: 17 } }) + '\n');
    else socket.destroy();
  }, true);
  try {
    const app = new PiController({ socket: f.socket, controlSocket: f.socket });
    const result: any = await app.mutate('direct-sleep', 's', 'call');
    assert.equal(result.outcome, 'unknown');
    const id = result.request.id;
    const reload = new PiController({ socket: f.socket, controlSocket: f.socket });
    await reload.restoreUnknowns();
    await assert.rejects(reload.acknowledgeDirect(id), /fresh direct-status/);
    await reload.read('direct-status');
    await reload.acknowledgeDirect(id);
    assert.equal((await reload.journal.unresolved()).total, 0);
    const receipt = await reload.journal.read(id);
    assert.equal(receipt?.outcome, 'unknown');
    assert.ok(receipt?.acknowledgedAt);
    assert.equal(f.requests.filter((request) => request.command === 'sleep').length, 1);
    assert.equal(f.requests.find((request) => request.command === 'sleep').expected_epoch, 17);
  } finally {
    await f.close();
  }
});

test('abort before dispatch and unsupported commands cannot create side effects', async () => {
  const f = await fixture();
  try {
    const app = new PiController({ socket: f.socket });
    await assert.rejects(app.mutate('wake', 's', 't', AbortSignal.abort()), /Cancelled/);
    await assert.rejects(app.mutate('status', 's', 't'), /mutation/);
    assert.equal(f.requests.length, 0);
    assert.deepEqual(await readdir(f.directory), ['operator.sock']);
  } finally {
    await f.close();
  }
});

test('status distinguishes stale snapshots and untrusted output is bounded', () => {
  const app = new PiController({ socket: '/tmp/not-used/operator.sock' });
  app.client.model.update({ runtime: { state: 'awake', motion_fault: 'lost' } });
  assert.match(compactStatus(app, false), /offline\/stale/);
  assert.match(compactStatus(app, true), /awake.*motion_fault/);
  assert.ok(!boundedText('\u001b[2J\u202ehi').includes('\u001b'));
  assert.match(boundedText('x'.repeat(30), 10), /Truncated/);
});

test('uncertain research still permits urgent interrupt without retrying research', async () => {
  const f = await fixture();
  try {
    const app = new PiController({ socket: f.socket });
    await app.journal.begin({
      requestId: randomUUID(),
      command: 'task',
      sessionId: 's',
      toolCallId: 'crashed',
    });
    await assert.rejects(app.mutate('wake', 's', 'new'), /Unresolved/);
    const result: any = await app.mutate('interrupt', 's', 'urgent');
    assert.equal(result.outcome, 'definitive');
    assert.deepEqual(
      f.requests.map((request) => request.command),
      ['interrupt'],
    );
    assert.equal((await app.journal.unresolved()).total, 1);
  } finally {
    await f.close();
  }
});

test('session validity lost after journaling stops unsent dispatch with a not_sent receipt', async () => {
  const f = await fixture();
  try {
    const app = new PiController({ socket: f.socket });
    let calls = 0;
    const result: any = await app.mutate('wake', 's', 'late-cancel', undefined, () => ++calls < 3);
    assert.equal(result.outcome, 'not_sent');
    assert.equal((await app.journal.read(result.request.id))?.outcome, 'not_sent');
    assert.equal(f.requests.length, 0);
    assert.equal((await app.journal.unresolved()).total, 0);
  } finally {
    await f.close();
  }
});

test('explicit sleep uses Python despite an unresolved physical receipt and preserves that receipt', async () => {
  const coordinator = await fixture();
  const direct = await fixture(
    (request, socket) =>
      socket.end(
        JSON.stringify(
          request.command === 'status'
            ? { scope: { epoch: 42 } }
            : { accepted: true, reason: 'closing' },
        ) + '\n',
      ),
    true,
  );
  try {
    const app = new PiController({ socket: coordinator.socket, controlSocket: direct.socket });
    const unresolved = randomUUID();
    await app.journal.begin({
      requestId: unresolved,
      command: 'full_stop',
      sessionId: 'prior',
      toolCallId: 'prior',
    });
    const result: any = await app.mutate('sleep', 'session', 'sleep-now');
    assert.equal(result.outcome, 'definitive');
    assert.deepEqual(
      direct.requests.map((r) => r.command),
      ['status', 'sleep'],
    );
    assert.equal(direct.requests[1].expected_epoch, 42);
    assert.equal(coordinator.requests.length, 0);
    assert.equal((await app.journal.unresolved()).receipts[0].id, unresolved);
    await assert.rejects(app.mutate('wake', 'session', 'wake-later'), /Unresolved/);
  } finally {
    await coordinator.close();
    await direct.close();
  }
});

test('urgent sleep remains available while a coordinator command is in flight', async () => {
  let release!: () => void;
  const coordinator = await fixture((request, socket) => {
    release = () => socket.end(encode({ id: request.id, ok: true, result: { accepted: true } }));
  });
  const direct = await fixture(
    (request, socket) =>
      socket.end(
        JSON.stringify(
          request.command === 'status' ? { scope: { epoch: 17 } } : { accepted: true },
        ) + '\n',
      ),
    true,
  );
  try {
    const app = new PiController({ socket: coordinator.socket, controlSocket: direct.socket });
    const pending = app.mutate('task Check context', 's', 'task');
    while (!release) await new Promise((r) => setTimeout(r, 1));
    const result: any = await app.mutate('sleep', 's', 'urgent');
    assert.equal(result.outcome, 'definitive');
    release();
    await pending;
    assert.deepEqual(
      direct.requests.map((r) => r.command),
      ['status', 'sleep'],
    );
  } finally {
    await coordinator.close();
    await direct.close();
  }
});

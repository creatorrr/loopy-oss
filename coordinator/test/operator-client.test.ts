import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer, type Socket } from 'node:net';
import { chmod, mkdtemp, rm } from 'node:fs/promises';
import { once } from 'node:events';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ConsoleClient, requestSocket, RequestError } from '../src/operator-client.js';
import { type OperatorRequest } from '../src/operator/console-model.js';
import { Decoder, encode } from '../src/protocol/protocol.js';

async function fixture(
  handle: (request: OperatorRequest, socket: Socket) => void,
  newline = false,
) {
  const directory = await mkdtemp(join(tmpdir(), 'loopy-operator-client-'));
  await chmod(directory, 0o700);
  const path = join(directory, 'control.sock');
  const requests: OperatorRequest[] = [];
  const sockets = new Set<Socket>();
  const server = createServer((socket) => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    const decoder = new Decoder();
    socket.on('data', (data) => {
      for (const request of newline ? [JSON.parse(data.toString())] : decoder.feed(data)) {
        requests.push(request as OperatorRequest);
        handle(request as OperatorRequest, socket);
      }
    });
  });
  server.listen(path);
  await once(server, 'listening');
  await chmod(path, 0o600);
  return {
    path,
    requests,
    async close() {
      sockets.forEach((socket) => socket.destroy());
      await new Promise<void>((resolve) => server.close(() => resolve()));
      await rm(directory, { recursive: true });
    },
  };
}

test('shared client exposes structured admission and explicit rejection without replay', async () => {
  const server = await fixture((request, socket) =>
    socket.end(
      encode({
        id: request.id,
        ok: request.command === 'sleep',
        ...(request.command === 'sleep'
          ? { result: { accepted: true } }
          : { status: 'rejected', error: 'Unavailable' }),
      }),
    ),
  );
  try {
    const client = new ConsoleClient({ socket: server.path });
    const request = { id: 'operator-1', command: 'sleep' };
    const accepted = await client.executeRequest(request);
    assert.equal(accepted.outcome, 'definitive');
    assert.deepEqual(accepted.response?.result, { accepted: true });
    assert.deepEqual(accepted.request, request);
    assert.match(accepted.notice, /operator-1/);
    const rejected = await client.executeRequest({ id: 'operator-2', command: 'wake' });
    assert.equal(rejected.outcome, 'definitive');
    assert.equal(rejected.response?.ok, false);
    assert.equal(client.model.unknown.size, 0);
    assert.equal(server.requests.length, 2);
  } finally {
    await server.close();
  }
});

test('ambiguous structured outcome retains submitted request and reconciles read-only', async () => {
  const server = await fixture((request, socket) => {
    if (request.command === 'sleep') socket.destroy();
    else
      socket.end(
        encode({
          id: request.id,
          ok: true,
          result: { found: true, status: 'completed', result: { accepted: true } },
        }),
      );
  });
  try {
    const client = new ConsoleClient({ socket: server.path });
    const request = { id: 'uncertain-1', command: 'sleep' };
    const pending = client.executeRequest(request);
    request.command = 'wake';
    const result = await pending;
    assert.equal(result.outcome, 'unknown');
    assert.equal(result.request.command, 'sleep');
    assert.equal(client.model.unknown.get('uncertain-1')?.command, 'sleep');
    assert.match(result.notice, /reconcile uncertain-1/);
    await client.executeRequest({
      id: 'receipt-1',
      command: 'request_status',
      request_id: 'uncertain-1',
    });
    assert.equal(client.model.unknown.size, 0);
    assert.deepEqual(
      server.requests.map((request) => request.command),
      ['sleep', 'request_status'],
    );
  } finally {
    await server.close();
  }
});

test('unsent mutation reports not_sent and never uses direct fallback', async () => {
  const direct = await fixture(() => assert.fail('A mutation must not fall back'));
  try {
    const client = new ConsoleClient({
      socket: direct.path + '.missing',
      controlSocket: direct.path,
    });
    const result = await client.executeRequest({ id: 'not-sent', command: 'sleep' });
    assert.equal(result.outcome, 'not_sent');
    assert.equal(client.model.unknown.size, 0);
    assert.equal(direct.requests.length, 0);
  } finally {
    await direct.close();
  }
});

test('server ambiguity and mismatched IDs are unknown, never successful admission', async () => {
  const server = await fixture((request, socket) =>
    socket.end(
      encode(
        request.id === 'mismatch'
          ? { id: 'wrong', ok: true, result: { accepted: true } }
          : { id: request.id, ok: true, result: { status: 'outcome_unknown' } },
      ),
    ),
  );
  try {
    const client = new ConsoleClient({ socket: server.path });
    for (const id of ['ambiguous', 'mismatch']) {
      const result = await client.executeRequest({ id, command: 'sleep' });
      assert.equal(result.outcome, 'unknown');
      assert.ok(client.model.unknown.has(id));
    }
    assert.equal(server.requests.length, 2);
  } finally {
    await server.close();
  }
});

test('refresh explicitly distinguishes new coordinator snapshots from stale cached state', async () => {
  let available = true;
  const server = await fixture((request, socket) => {
    if (!available) return socket.destroy();
    socket.end(encode({ id: request.id, ok: true, result: { runtime: { state: 'asleep' } } }));
  });
  try {
    const client = new ConsoleClient({ socket: server.path });
    const first = await client.refresh();
    assert.equal(first.fresh, true);
    assert.equal(first.source, 'coordinator');
    assert.equal(typeof first.receivedAt, 'number');
    (first.snapshot.runtime as Record<string, unknown>).state = 'changed-by-caller';
    available = false;
    const second = await client.refresh();
    assert.equal(second.fresh, false);
    assert.equal(second.source, 'unavailable');
    assert.equal(second.receivedAt, first.receivedAt);
    assert.deepEqual(second.snapshot.runtime, { state: 'asleep' });
    assert.ok(server.requests.every((request) => request.command === 'status'));
  } finally {
    await server.close();
  }
});

test('fresh Python fallback reports its degraded source and does not count as direct inspection', async () => {
  const direct = await fixture(
    (_request, socket) =>
      socket.end(JSON.stringify({ state: 'engaged', scope: { epoch: 11 } }) + '\n'),
    true,
  );
  try {
    const client = new ConsoleClient({
      socket: direct.path + '.missing',
      controlSocket: direct.path,
    });
    client.model.markUnknown({ id: 'unknown-direct', command: 'interrupt' }, true);
    const result = await client.refresh();
    assert.equal(result.source, 'python');
    assert.equal(result.fresh, true);
    assert.deepEqual(result.snapshot.coordination, { connected: false });
    assert.throws(() => client.model.resolveDirect('unknown-direct'), /fresh direct-status/);
    assert.deepEqual(
      direct.requests.map((request) => request.command),
      ['status'],
    );
  } finally {
    await direct.close();
  }
});

test('status reads can be cancelled without spawning fallback or marking mutations unknown', async () => {
  const started = Promise.withResolvers<void>();
  const server = await fixture(() => started.resolve());
  try {
    const client = new ConsoleClient({ socket: server.path, controlSocket: server.path });
    const controller = new AbortController();
    const refresh = client.refresh({ signal: controller.signal });
    await started.promise;
    controller.abort();
    const result = await refresh;
    assert.equal(result.fresh, false);
    assert.equal(client.model.unknown.size, 0);
    assert.equal(server.requests.length, 1);
    assert.match(client.model.connection, /cancelled/);
  } finally {
    await server.close();
  }
});

test('transport refuses cancellable mutations before sending and pre-aborted reads do no I/O', async () => {
  const server = await fixture(() => assert.fail('Nothing should be sent'));
  try {
    const controller = new AbortController();
    await assert.rejects(
      requestSocket(
        server.path,
        { id: 'sleep-1', command: 'sleep' },
        { signal: controller.signal },
      ),
      (error: unknown) =>
        error instanceof RequestError && !error.sent && /Only read/.test(error.message),
    );
    controller.abort();
    await assert.rejects(
      requestSocket(
        server.path,
        { id: 'read-1', command: 'status' },
        { signal: controller.signal },
      ),
      (error: unknown) => error instanceof RequestError && !error.sent,
    );
    assert.equal(server.requests.length, 0);
  } finally {
    await server.close();
  }
});

test('all coordinator inspection commands are cancellable reads and errors never create unresolved mutations', async () => {
  const commands = [
    'status',
    'request_status',
    'timeline',
    'memory',
    'memory_list',
    'agenda',
    'agenda_list',
    'tasks',
  ];
  let dropped = false;
  const server = await fixture((request, socket) => {
    if (dropped) socket.destroy();
    else socket.end(encode({ id: request.id, ok: false, error: 'Read unavailable' }));
  });
  try {
    const client = new ConsoleClient({ socket: server.path });
    for (const command of commands) {
      const result = await client.executeRequest(
        { id: `read-${command}`, command },
        { signal: new AbortController().signal },
      );
      assert.equal(result.response?.ok, false);
      assert.equal(result.outcome, 'definitive');
      assert.equal(client.model.unknown.size, 0);
    }
    dropped = true;
    for (const command of commands) {
      const result = await client.executeRequest({ id: `drop-${command}`, command });
      assert.equal(result.outcome, 'unknown');
      assert.equal(client.model.unknown.size, 0);
    }
    assert.equal(server.requests.length, commands.length * 2);
  } finally {
    await server.close();
  }
});

test('paginated read timeout and cancellation never block later mutations', async () => {
  const started = Promise.withResolvers<void>();
  const server = await fixture(() => started.resolve());
  try {
    const client = new ConsoleClient({ socket: server.path });
    const controller = new AbortController();
    const pending = client.executeRequest(
      { id: 'page-1', command: 'tasks', offset: 20 },
      { signal: controller.signal },
    );
    await started.promise;
    controller.abort();
    assert.equal((await pending).outcome, 'unknown');
    assert.equal(client.model.unknown.size, 0);
    const timeout = await client.executeRequest({
      id: 'page-2',
      command: 'memory_list',
      offset: 20,
    });
    assert.equal(timeout.outcome, 'unknown');
    assert.match(timeout.notice, /timed out/);
    assert.equal(client.model.unknown.size, 0);
    assert.equal(server.requests.length, 2);
  } finally {
    await server.close();
  }
});

test('explicit direct mutation obtains a fresh epoch and exposes structured receipt', async () => {
  let epoch = 9;
  const server = await fixture((request, socket) => {
    socket.end(
      JSON.stringify(
        request.command === 'status' ? { scope: { epoch: ++epoch } } : { accepted: true },
      ) + '\n',
    );
  }, true);
  try {
    const client = new ConsoleClient({
      socket: server.path + '.missing',
      controlSocket: server.path,
    });
    await client.refresh();
    const result = await client.executeDirect('sleep', 'journalled-direct-sleep');
    assert.equal(result.outcome, 'definitive');
    assert.equal(result.request.id, 'journalled-direct-sleep');
    assert.equal(result.request.expected_epoch, 11);
    assert.equal(result.response?.accepted, true);
    assert.deepEqual(
      server.requests.map((request) => request.command),
      ['status', 'status', 'sleep'],
    );
  } finally {
    await server.close();
  }
});

test('failed direct epoch probe preserves caller ID and reports mutation not sent', async () => {
  const server = await fixture((_request, socket) => socket.destroy(), true);
  try {
    const client = new ConsoleClient({
      socket: server.path + '.missing',
      controlSocket: server.path,
    });
    const result = await client.executeDirect('sleep', 'planned-sleep');
    assert.equal(result.outcome, 'not_sent');
    assert.deepEqual(result.request, { id: 'planned-sleep', command: 'sleep' });
    assert.equal(client.model.unknown.size, 0);
    assert.deepEqual(
      server.requests.map((request) => request.command),
      ['status'],
    );
    assert.notEqual(server.requests[0].id, 'planned-sleep');
  } finally {
    await server.close();
  }
});

test('direct unknown retains caller ID, permits urgent sleep, and does not mistake an empty reply for admission', async () => {
  const server = await fixture((request, socket) => {
    socket.end(JSON.stringify(request.command === 'status' ? { scope: { epoch: 8 } } : {}) + '\n');
  }, true);
  try {
    const client = new ConsoleClient({
      socket: server.path + '.missing',
      controlSocket: server.path,
    });
    const result = await client.executeDirect('interrupt', 'journalled-interrupt');
    assert.equal(result.outcome, 'unknown');
    assert.ok(client.model.directUnknown.has('journalled-interrupt'));
    assert.equal(client.model.unknown.get('journalled-interrupt')?.expected_epoch, 8);
    const sleep = await client.executeDirect('sleep', 'new-sleep');
    assert.equal(sleep.outcome, 'unknown');
    assert.equal(sleep.request.id, 'new-sleep');
    assert.ok(client.model.unknown.has('journalled-interrupt'));
    assert.ok(client.model.unknown.has('new-sleep'));
    assert.deepEqual(
      server.requests.map((request) => request.command),
      ['status', 'interrupt', 'status', 'sleep'],
    );
  } finally {
    await server.close();
  }
});

test('preflight guard failures reject before opening or writing a request', async () => {
  const server = await fixture(() => assert.fail('Guarded request must not be written'));
  try {
    for (const beforeSend of [
      () => false,
      () => {
        throw new Error('Session replaced');
      },
    ]) {
      await assert.rejects(
        requestSocket(server.path, { id: 'guarded', command: 'sleep' }, { beforeSend }),
        (error: unknown) => error instanceof RequestError && !error.sent,
      );
    }
    const client = new ConsoleClient({ socket: server.path });
    const outcome = await client.executeRequest(
      { id: 'guarded-client', command: 'sleep' },
      { beforeSend: () => false },
    );
    assert.equal(outcome.outcome, 'not_sent');
    assert.equal(client.model.unknown.size, 0);
    assert.equal(server.requests.length, 0);
  } finally {
    await server.close();
  }
});

test('guard is checked again on connect before any mutation bytes are written', async () => {
  const server = await fixture(() => assert.fail('Session changed during connect'));
  try {
    for (const throws of [false, true]) {
      let checks = 0;
      await assert.rejects(
        requestSocket(
          server.path,
          { id: `connect-${throws}`, command: 'sleep' },
          {
            beforeSend: () => {
              checks++;
              if (checks === 1) return true;
              if (throws) throw new Error('Session changed');
              return false;
            },
          },
        ),
        (error: unknown) => error instanceof RequestError && !error.sent,
      );
      assert.equal(checks, 2);
    }
    assert.equal(server.requests.length, 0);
  } finally {
    await server.close();
  }
});

test('guard changes after a mutation is sent do not erase its definitive or unknown outcome', async () => {
  let allowed = true;
  let checks = 0;
  const server = await fixture((request, socket) => {
    allowed = false;
    if (request.id === 'sent-unknown') socket.destroy();
    else
      setTimeout(
        () => socket.end(encode({ id: request.id, ok: true, result: { accepted: true } })),
        10,
      );
  });
  try {
    const client = new ConsoleClient({ socket: server.path });
    for (const [id, expected] of [
      ['sent-ok', 'definitive'],
      ['sent-unknown', 'unknown'],
    ]) {
      allowed = true;
      checks = 0;
      const result = await client.executeRequest(
        { id, command: 'sleep' },
        {
          beforeSend: () => {
            checks++;
            return allowed;
          },
        },
      );
      assert.equal(allowed, false);
      assert.equal(checks, 2);
      assert.equal(result.outcome, expected);
    }
    assert.ok(client.model.unknown.has('sent-unknown'));
    assert.equal(server.requests.length, 2);
  } finally {
    await server.close();
  }
});

test('direct mutation rechecks operator guard after fresh epoch probe and preserves unsent request identity', async () => {
  let allowed = true;
  let checks = 0;
  const server = await fixture((request, socket) => {
    assert.equal(request.command, 'status');
    allowed = false;
    socket.end(JSON.stringify({ scope: { epoch: 21 } }) + '\n');
  }, true);
  try {
    const client = new ConsoleClient({
      socket: server.path + '.missing',
      controlSocket: server.path,
    });
    const result = await client.executeDirect('sleep', 'guarded-direct', {
      beforeSend: () => {
        checks++;
        return allowed;
      },
    });
    assert.equal(result.outcome, 'not_sent');
    assert.deepEqual(result.request, {
      id: 'guarded-direct',
      command: 'sleep',
      expected_epoch: 21,
    });
    assert.equal(checks, 1);
    assert.equal(client.model.unknown.size, 0);
    assert.deepEqual(
      server.requests.map((request) => request.command),
      ['status'],
    );
  } finally {
    await server.close();
  }
});

test('Python status above 16 KiB stays readable with the default bound', async () => {
  const status = { state: 'engaged', scope: { epoch: 42 }, telemetry: 'x'.repeat(24000) };
  const server = await fixture(
    (_request, socket) => socket.end(JSON.stringify(status) + '\n'),
    true,
  );
  try {
    assert.deepEqual(
      await requestSocket(
        server.path,
        { id: 'large-status', command: 'status' },
        { newline: true },
      ),
      status,
    );
  } finally {
    await server.close();
  }
});

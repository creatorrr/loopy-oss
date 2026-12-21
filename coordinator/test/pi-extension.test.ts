import test, { type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { createServer, type Socket } from 'node:net';
import { chmod, mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { once } from 'node:events';
import { setTimeout as delay } from 'node:timers/promises';
import {
  createEventBus,
  createExtensionRuntime,
  ExtensionRunner,
  SessionManager,
  type ExtensionContext,
  type ModelRegistry,
} from '@earendil-works/pi-coding-agent';
import loopyExtension from '../src/operator/pi-extension.js';
import { Decoder, encode } from '../src/protocol/protocol.js';
import { record } from '../src/operator/console-model.js';
import { SessionPanel } from '../src/operator/pi-session.js';
import { LiveFeed } from '../src/operator/live-feed.js';

// These are Pi's real pinned loader and runner, with no agent/model session.
const { loadExtensionFromFactory, loadExtensions } = await import(
  new URL('./core/extensions/loader.js', import.meta.resolve('@earendil-works/pi-coding-agent'))
    .href
);
type Request = Record<string, any>;

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

async function endpoint(t: TestContext) {
  const directory = await mkdtemp(join(tmpdir(), 'loopy-pi-extension-'));
  await chmod(directory, 0o700);
  const path = join(directory, 'operator.sock');
  const requests: Request[] = [];
  const feed = new LiveFeed();
  const sockets = new Set<Socket>();
  let drop: string | undefined;
  let statusGate:
    { seen: ReturnType<typeof deferred>; release: ReturnType<typeof deferred> } | undefined;
  const server = createServer((socket) => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    const decoder = new Decoder();
    socket.on('data', (data) => {
      for (const value of decoder.feed(data)) {
        const request = record(value);
        requests.push(request);
        if (request.command === 'watch') {
          feed.watch(socket, request.id, request.after);
          continue;
        }
        if (request.command === drop) {
          socket.destroy();
          continue;
        }
        const result =
          request.command === 'status'
            ? {
                runtime: { state: 'asleep' },
                coordination: { healthy: true },
                cognition: { tasks: [], memories: [] },
                timeline: [],
              }
            : request.command === 'request_status'
              ? { found: false }
              : ['tasks', 'memory_list', 'timeline'].includes(String(request.command))
                ? { items: [{ id: 'saved-1', text: 'Stored evidence' }], next_offset: 20 }
                : { accepted: true, status: 'completed' };
        const packet = encode({ id: request.id, ok: true, result });
        if (request.command === 'status' && statusGate) {
          const gate = statusGate;
          statusGate = undefined;
          gate.seen.resolve();
          void gate.release.promise.then(() => {
            socket.end(packet);
          });
        } else socket.end(packet);
      }
    });
  });
  server.listen(path);
  await once(server, 'listening');
  await chmod(path, 0o600);
  t.after(async () => {
    sockets.forEach((socket) => socket.destroy());
    await new Promise<void>((done) => server.close(() => done()));
    await rm(directory, { recursive: true, force: true });
  });
  return {
    path,
    requests,
    feed,
    setDrop: (command?: string) => {
      drop = command;
    },
    holdNextStatus: () => {
      const gate = { seen: deferred(), release: deferred() };
      statusGate = gate;
      return { seen: gate.seen.promise, release: gate.release.resolve };
    },
  };
}

async function harness(
  t: TestContext,
  path: string,
  options: {
    polling?: boolean;
    ui?: boolean;
    start?: boolean;
    manager?: string;
    feed?: boolean;
    control?: string;
  } = {},
) {
  const runtime = createExtensionRuntime();
  const extension = await loadExtensionFromFactory(
    loopyExtension,
    process.cwd(),
    createEventBus(),
    runtime,
  );
  const session = SessionManager.inMemory(process.cwd());
  const runner = new ExtensionRunner(
    [extension],
    runtime,
    process.cwd(),
    session,
    {} as ModelRegistry,
  );
  const entries: Array<{ kind: string; data: any }> = [];
  const notifications: string[] = [];
  const statuses = new Map<string, unknown>();
  const widgets = new Map<string, unknown>();
  const confirmations: string[] = [];
  let answer = true;
  let afterConfirm: (() => void | Promise<void>) | undefined;
  runtime.appendEntry = (kind, data) => {
    entries.push({ kind, data });
  };
  // Any accidental provider/model or shell path remains an unbound throwing stub.
  runner.setFlagValue('loopy-socket', path);
  runner.setFlagValue('loopy-control-socket', options.control ?? '');
  runner.setFlagValue('loopy-hud', true);
  runner.setFlagValue('loopy-manager-socket', options.manager ?? '');
  runner.setFlagValue('loopy-feed', options.feed ?? false);
  runner.setFlagValue('loopy-no-poll', !options.polling);
  runner.setUIContext(
    {
      ...runner.getUIContext(),
      confirm: async (title, message) => {
        confirmations.push(`${title}\n${message}`);
        await afterConfirm?.();
        return answer;
      },
      notify: (message) => {
        notifications.push(message);
      },
      setStatus: (key, value) => {
        statuses.set(key, value);
      },
      setWidget: (key, value) => {
        widgets.set(key, value);
      },
    },
    options.ui === false ? 'print' : 'tui',
  );
  const errors: unknown[] = [];
  runner.onError((error) => {
    errors.push(error);
  });
  if (options.start !== false) await runner.emit({ type: 'session_start', reason: 'startup' });
  t.after(async () => {
    await runner.emit({ type: 'session_shutdown', reason: 'quit' });
  });
  assert.deepEqual(errors, []);
  return {
    runner,
    runtime,
    session,
    entries,
    notifications,
    statuses,
    widgets,
    confirmations,
    setAnswer: (value: boolean) => {
      answer = value;
    },
    setAfterConfirm: (handler: () => void | Promise<void>) => {
      afterConfirm = handler;
    },
    command: (args: string) =>
      runner.getCommand('loopy')!.handler(args, runner.createCommandContext()),
    tool: (
      name: string,
      params: Record<string, unknown>,
      id = 'tool-call-1',
      signal?: AbortSignal,
    ) =>
      runner
        .getToolDefinition(name)!
        .execute(id, params, signal, undefined, runner.createContext()),
  };
}

test('official Pi module loader registers Loopy tools, command, flags and renderers', async () => {
  const loaded = await loadExtensions([resolve('src/operator/pi-extension.ts')], process.cwd());
  assert.deepEqual(loaded.errors, []);
  assert.equal(loaded.extensions.length, 1);
  const runner = new ExtensionRunner(
    loaded.extensions,
    loaded.runtime,
    process.cwd(),
    SessionManager.inMemory(),
    {} as ModelRegistry,
  );
  assert.ok(runner.getCommand('loopy'));
  assert.deepEqual(
    runner
      .getAllRegisteredTools()
      .map((tool) => tool.definition.name)
      .sort(),
    ['loopy_read', 'loopy_request'],
  );
  assert.ok(runner.getEntryRenderer('loopy-operator'));
  assert.ok(runner.getFlags().has('loopy-socket'));
  assert.ok(runner.hasHandlers('session_start'));
  assert.ok(runner.hasHandlers('session_shutdown'));
});

test('attach only reads an existing owner; explicit slash control is submitted once', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path);
  assert.deepEqual(
    server.requests.map((request) => request.command),
    ['status'],
  );
  assert.match(String(ui.statuses.get('loopy')), /asleep/);
  await ui.command('wake');
  assert.equal(server.requests.filter((request) => request.command === 'wake').length, 1);
  assert.equal(
    ui.confirmations.length,
    0,
    'An explicit operator slash command is already authorized',
  );
  assert.match(ui.entries.at(-1)!.data.text, /command receipt/);
  assert.ok(server.requests.every((request) => ['wake', 'status'].includes(request.command)));
});

test('model tools require confirmation, reject non-UI use, and deduplicate accepted calls', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path);
  ui.setAnswer(false);
  await assert.rejects(ui.tool('loopy_request', { command: 'sleep' }, 'denied'), /Not confirmed/);
  assert.equal(server.requests.filter((request) => request.command === 'sleep').length, 0);
  ui.setAnswer(true);
  await ui.tool('loopy_request', { command: 'sleep' }, 'accepted');
  await ui.tool('loopy_request', { command: 'sleep' }, 'accepted');
  assert.equal(server.requests.filter((request) => request.command === 'sleep').length, 1);
  await assert.rejects(
    ui.tool('loopy_request', { command: 'status' }, 'read-is-not-mutation'),
    /loopy_read/,
  );
  const context = Object.create(ui.runner.createContext(), {
    hasUI: { value: false },
  }) as ExtensionContext;
  await assert.rejects(
    ui.runner
      .getToolDefinition('loopy_request')!
      .execute('non-ui', { command: 'wake' }, undefined, undefined, context),
    /interactive operator confirmation/,
  );
  assert.equal(server.requests.filter((request) => request.command === 'wake').length, 0);
});

test('cancellation before or during confirmation sends nothing', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path);
  const before = new AbortController();
  before.abort();
  await assert.rejects(
    ui.tool('loopy_request', { command: 'wake' }, 'cancel-before', before.signal),
    /Cancelled/,
  );
  assert.equal(ui.confirmations.length, 0);
  const during = new AbortController();
  ui.setAfterConfirm(() => during.abort());
  await assert.rejects(
    ui.tool('loopy_request', { command: 'wake' }, 'cancel-during', during.signal),
    /Nothing sent/,
  );
  assert.ok(server.requests.every((request) => request.command === 'status'));
});

test('paged saved-state reads neither submit research nor consume a mutation receipt', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path);
  for (const view of ['tasks', 'memory', 'timeline']) {
    const result = await ui.tool('loopy_read', { view, offset: 40 });
    assert.match(JSON.stringify(result), /Stored evidence/);
  }
  const pages = server.requests.filter((request) => request.command !== 'status');
  assert.deepEqual(
    pages.map((request) => request.command),
    ['tasks', 'memory_list', 'timeline'],
  );
  assert.ok(
    pages.every((request) => request.limit === 20 && request.offset === 40 && request.after === 40),
  );
  const receipts = await ui.tool('loopy_read', { view: 'receipts' });
  assert.match(JSON.stringify(receipts), /receipts/);
  assert.doesNotMatch(JSON.stringify(receipts), /pending|unknown/);
  assert.equal(ui.confirmations.length, 0);
});

test('a failed paged read is not recorded as an uncertain mutation', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path);
  server.setDrop('tasks');
  await ui.tool('loopy_read', { view: 'tasks', offset: 20 });
  const receipts = await ui.tool('loopy_read', { view: 'receipts' });
  assert.doesNotMatch(JSON.stringify(receipts), /pending|unknown/);
  server.setDrop();
  await ui.command('sleep');
  assert.equal(server.requests.filter((request) => request.command === 'sleep').length, 1);
});

test('an approval prompt cannot submit after detach changes its session generation', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path);
  ui.setAfterConfirm(() => {
    void ui.command('detach');
  });
  await assert.rejects(
    ui.tool('loopy_request', { command: 'wake' }, 'stale-approval'),
    /Nothing sent/,
  );
  assert.ok(server.requests.every((request) => request.command === 'status'));
});

for (const eventType of [
  'session_before_tree',
  'session_before_fork',
  'session_before_switch',
] as const) {
  test(`${eventType} invalidates a confirmation already displayed to the operator`, async (t) => {
    const server = await endpoint(t);
    const ui = await harness(t, server.path);
    const displayed = deferred();
    const accepted = deferred();
    ui.setAfterConfirm(async () => {
      displayed.resolve();
      await accepted.promise;
    });
    const pending = ui.tool('loopy_request', { command: 'wake' }, `navigation-${eventType}`);
    const rejection = assert.rejects(pending, /Nothing sent/);
    await displayed.promise;
    await ui.runner.emit({ type: eventType } as any);
    accepted.resolve();
    await rejection;
    assert.equal(ui.confirmations.length, 1);
    assert.ok(server.requests.every((request) => request.command === 'status'));
  });
}

test('detach during initial attach discards the late status and installs no polling timer', async (t) => {
  const server = await endpoint(t);
  const gate = server.holdNextStatus();
  const ui = await harness(t, server.path, { polling: true, start: false });
  const realInterval = globalThis.setInterval;
  let intervals = 0;
  t.mock.method(globalThis, 'setInterval', ((...args: Parameters<typeof setInterval>) => {
    intervals++;
    return realInterval(...args);
  }) as typeof setInterval);
  const starting = ui.runner.emit({ type: 'session_start', reason: 'startup' });
  await gate.seen;
  await ui.command('detach');
  gate.release();
  await starting;
  assert.equal(intervals, 0, 'A late attach must not leak an inert or stale interval');
  assert.equal(ui.statuses.get('loopy'), undefined);
  assert.equal(ui.widgets.get('loopy'), undefined);
  assert.deepEqual(
    server.requests.map((request) => request.command),
    ['status'],
  );
});

test('unknown mutation survives tree navigation and extension reload without replay', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path);
  server.setDrop('sleep');
  await ui.command('sleep');
  assert.equal(server.requests.filter((request) => request.command === 'sleep').length, 1);
  await ui.runner.emit({ type: 'session_tree' } as any);
  await ui.runner.emit({ type: 'session_shutdown', reason: 'reload' });
  const replacement = await harness(t, server.path);
  assert.match(String(replacement.statuses.get('loopy')), /1 uncertain/);
  await replacement.command('wake');
  assert.match(replacement.entries.at(-1)!.data.text, /Unresolved/);
  assert.equal(server.requests.filter((request) => request.command === 'wake').length, 0);
  assert.equal(server.requests.filter((request) => request.command === 'sleep').length, 1);
});

test('detach and shutdown stop polling without stopping the robot or cognition', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path, { polling: true });
  await delay(1100);
  assert.ok(server.requests.length >= 2);
  await ui.command('detach');
  const detachedCount = server.requests.length;
  await delay(1100);
  assert.equal(server.requests.length, detachedCount);
  assert.equal(ui.statuses.get('loopy'), undefined);
  assert.equal(ui.widgets.get('loopy'), undefined);
  await ui.command('attach');
  await ui.runner.emit({ type: 'session_shutdown', reason: 'exit' });
  const stoppedCount = server.requests.length;
  await delay(1100);
  assert.equal(server.requests.length, stoppedCount);
  assert.ok(server.requests.every((request) => request.command === 'status'));
});

test('bundled dashboard uses a focused overlay, hides its duplicate widget and restores Pi on close', async (t) => {
  const server = await endpoint(t);
  t.mock.method(SessionPanel.prototype, 'refresh', async function (this: SessionPanel) {
    this.fresh = true;
    this.receivedAt = Date.now();
    this.snapshot = { runtime: { state: 'asleep' }, manager: { progress: 'idle' }, features: [] };
  });
  const ui = await harness(t, server.path, { manager: join(server.path, 'unused') });
  let overlays = 0;
  ui.runner.setUIContext(
    {
      ...ui.runner.getUIContext(),
      custom: async (factory, options) => {
        overlays++;
        assert.equal(options?.overlay, true);
        const size =
          typeof options?.overlayOptions === 'function'
            ? options.overlayOptions()
            : options?.overlayOptions;
        assert.equal(size?.anchor, 'center');
        assert.ok(Number(size?.width) <= 104);
        assert.equal(ui.widgets.get('loopy'), undefined);
        let finished = false;
        const component = await factory(
          { terminal: { columns: 120, rows: 40 }, requestRender() {} } as any,
          {
            fg: (_: string, text: string) => text,
            bg: (_: string, text: string) => text,
            bold: (text: string) => text,
          } as any,
          {} as any,
          () => {
            finished = true;
          },
        );
        assert.match(component.render(104).join('\n'), /Overview/);
        component.handleInput?.('\u001b');
        assert.equal(finished, true);
        component.dispose?.();
        return undefined as any;
      },
    },
    'tui',
  );
  await ui.command('');
  assert.equal(overlays, 1);
  assert.match(String(ui.widgets.get('loopy')), /controls/);
  assert.ok(server.requests.every((r) => r.command === 'status'));
});

test('provider thought summaries stream in the Pi widget and finalize as display-only entries', async (t) => {
  const server = await endpoint(t);
  const ui = await harness(t, server.path, { feed: true });
  const until = async (ready: () => boolean) => {
    for (let i = 0; i < 100; i++) {
      if (ready()) return;
      await delay(20);
    }
    assert.fail('Thought summary did not reach Pi');
  };
  await until(() => server.requests.some((r) => r.command === 'watch'));
  const summary = {
    kind: 'assistant_thought',
    session: 'provider',
    utterance: 'a1',
    text: 'Checking the result.',
    revision: 1,
    provisional: true,
  };
  server.feed.observe(summary);
  await until(() => String(ui.widgets.get('loopy')).includes(summary.text));
  assert.match(String(ui.widgets.get('loopy')), /Thinking summary.*streaming/);
  assert.equal(ui.entries.filter((e) => e.data.role === 'thinking').length, 0);

  server.feed.observe({ ...summary, provisional: false, revision: 2 });
  await until(() => ui.entries.some((e) => e.data.role === 'thinking'));
  const entry = ui.entries.find((e) => e.data.role === 'thinking')!;
  assert.equal(entry.kind, 'loopy-live');
  assert.equal(entry.data.text, summary.text);
  const renderer = ui.runner.getEntryRenderer('loopy-live')!;
  const component = renderer(
    { type: 'custom', customType: entry.kind, data: entry.data } as any,
    { expanded: false },
    { fg: (_: string, text: string) => text } as any,
  )!;
  assert.match(component.render(100).join('\n'), /Loopy · Thinking summary\s+Checking the result/);
  // Custom entries, unlike sendMessage(), remain outside model context.
  assert.ok(server.requests.every((r) => ['status', 'watch'].includes(r.command)));
  server.feed.observe({ ...summary, provisional: false, revision: 2 });
  await delay(30);
  assert.equal(ui.entries.filter((e) => e.data.role === 'thinking').length, 1);
});

test('native sensor widget is read-only, excluded from history, and removed on detach', async (t) => {
  const operator = await endpoint(t);
  const dir = await mkdtemp(join(tmpdir(), 'loopy-pi-hud-ui-'));
  await chmod(dir, 0o700);
  const control = join(dir, 'control.sock');
  const state = JSON.parse(await readFile(new URL('./fixtures/hud.json', import.meta.url), 'utf8'));
  const requests: Request[] = [];
  const sockets = new Set<Socket>();
  const server = createServer((socket) => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    let raw = '';
    socket.on('data', (chunk) => {
      raw += chunk.toString();
      if (!raw.includes('\n')) return;
      const request = JSON.parse(raw);
      requests.push(request);
      socket.end(
        JSON.stringify({
          id: request.id,
          accepted: true,
          frame: state.frame,
          dashboard: state,
          bytes: 1,
          mime_type: 'image/jpeg',
        }) + '\n',
      );
    });
  });
  server.listen(control);
  await once(server, 'listening');
  await chmod(control, 0o600);
  t.after(async () => {
    for (const socket of sockets) socket.destroy();
    await new Promise<void>((done) => server.close(() => done()));
    await rm(dir, { recursive: true, force: true });
  });
  const ui = await harness(t, operator.path, { control });
  const factory = ui.widgets.get('loopy-hud') as Function;
  assert.equal(typeof factory, 'function');
  const widget = factory({}, { fg: (_tone: string, value: string) => value });
  assert.match(widget.render(100).join('\n'), /FRAME 104.*1.6 MIN AWAKE/);
  assert(requests.every((request) => request.command === 'hud_preview'));
  assert.equal(ui.entries.length, 0);
  await ui.command('hud off');
  assert.equal(ui.widgets.get('loopy-hud'), undefined);
  await ui.command('hud on');
  assert.equal(typeof ui.widgets.get('loopy-hud'), 'function');
  await ui.command('detach');
  assert.equal(ui.widgets.get('loopy-hud'), undefined);
  assert.match(widget.render(100).join('\n'), /STALE/);
  assert.equal(ui.confirmations.length, 0);
});

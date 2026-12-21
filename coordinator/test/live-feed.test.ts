import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer, type Socket } from 'node:net';
import { mkdtemp, chmod, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { once } from 'node:events';
import { LiveFeed, type FeedEvent } from '../src/operator/live-feed.js';
import { PiLiveFeed } from '../src/operator/pi-live-feed.js';
import { Decoder } from '../src/protocol/protocol.js';
import { CoordinatorServices } from '../src/cognition/services.js';

const update = (kind: string, text: string, revision: number, provisional = true) => ({
  kind,
  text,
  revision,
  provisional,
  session: 'provider',
  utterance: 'a1',
  user_utterance: kind === 'user_text' ? 'u1' : undefined,
});
const wait = async (predicate: () => boolean) => {
  for (let i = 0; i < 300; i++) {
    if (predicate()) return;
    await new Promise((r) => setTimeout(r, 10));
  }
  throw new Error('Timed out');
};

test('separate text kinds accumulate, finalize once and deduplicate replay', () => {
  const feed = new LiveFeed();
  feed.observe(update('user_text', 'hello', 1));
  feed.observe(update('assistant_thought', 'consider', 2));
  feed.observe(update('assistant_text', 'hi', 3));
  feed.observe(update('assistant_text', 'hi there', 4, false));
  feed.observe(update('assistant_text', 'hi there', 4, false));
  const events = feed.replay().events;
  assert.equal(events.length, 4);
  assert.deepEqual(
    events.map((e) => e.role),
    ['user', 'thinking', 'assistant', 'assistant'],
  );
  assert.equal(events.filter((e) => e.final).length, 1);
  const finals: FeedEvent[] = [];
  const client = new PiLiveFeed(
    '/unused',
    (e) => finals.push(e),
    () => {},
  );
  events.forEach((e) => client.accept(e));
  events.forEach((e) => client.accept(e));
  assert.equal(finals.length, 1);
  assert.equal(client.active.size, 2);
  assert.equal(client.cursor?.seq, 4);
});

test('bounded replay reports gaps and excludes dense media and raw tool arguments', () => {
  const feed = new LiveFeed();
  feed.observe({ kind: 'pcm_receipt', text: 'raw audio' });
  feed.observe({ kind: 'heartbeat' });
  assert.equal(feed.replay().events.length, 0);
  for (let i = 0; i < 300; i++) feed.system(`event ${i}`);
  assert.equal(feed.replay({ stream: feed.stream, seq: 0 }).gap, true);
  assert.ok(feed.replay({ stream: feed.stream, seq: 0 }).events.length <= 256);
  assert.equal(feed.replay({ stream: 'old', seq: 0 }).gap, true);
  feed.observe({
    event: 'decision',
    id: 'decision',
    action: 'nod',
    accepted: true,
    args: { secret: 'do-not-render' },
  });
  assert.doesNotMatch(JSON.stringify(feed.replay().events), /do-not-render/);
});

test('empty terminal updates finalize existing partials, retain display text and deduplicate replay', () => {
  for (const kind of ['user_text', 'assistant_text', 'assistant_thought']) {
    const feed = new LiveFeed(),
      finals: FeedEvent[] = [];
    const client = new PiLiveFeed(
      '/unused',
      (e) => finals.push(e),
      () => {},
    );
    feed.observe(update(kind, 'last available words', 1));
    feed.replay().events.forEach((e) => client.accept(e));
    assert.equal(client.active.size, 1);
    feed.observe({ ...update(kind, '', 2, false), status: 'truncated' });
    feed.observe(update(kind, 'late old partial', 1));
    feed.replay().events.forEach((e) => client.accept(e));
    feed.replay().events.forEach((e) => client.accept(e));
    assert.equal(client.active.size, 0);
    assert.equal(finals.length, 1);
    assert.equal(finals[0].text, 'last available words');
    assert.equal(finals[0].status, 'truncated');
    feed.observe({ ...update(kind, '', 3, false), status: 'disconnected' });
    feed.replay().events.forEach((e) => client.accept(e));
    assert.equal(finals.length, 1);
  }
});

test('empty partials and empty finals without an active utterance create no display entries', () => {
  const feed = new LiveFeed();
  feed.observe(update('assistant_text', ' ', 1));
  feed.observe(update('assistant_text', '', 2, false));
  assert.deepEqual(feed.replay().events, []);
});

test('body tool results appear once in full; ordinary policy receipts remain visible', () => {
  const feed = new LiveFeed();
  const result = 'Queued 4 movements. ' + 'full details '.repeat(30);
  feed.observe({ kind: 'receipt', source: 'primary', action: 'queue_moves', result });
  feed.observe({
    kind: 'body_tool_result',
    event_id: 'queue:1',
    result,
    details: { clamped: true },
  });
  feed.observe({
    kind: 'receipt',
    source: 'local_behavior',
    action: 'nod',
    result: 'Policy unavailable. Nothing queued.',
  });
  const events = feed.replay().events;
  assert.equal(events.length, 2);
  assert.equal(events[0].text, result);
  assert.match(events[1].text, /Policy unavailable/);
});

test('interrupt scope revisions finalize the original display utterance', () => {
  const feed = new LiveFeed(),
    finals: FeedEvent[] = [];
  const client = new PiLiveFeed(
    '/unused',
    (e) => finals.push(e),
    () => {},
  );
  feed.observe({
    ...update('assistant_text', 'speaking', 1),
    utterance: 'epoch:1:a:0',
    feed_utterance: 'a:0',
  });
  feed.replay().events.forEach((e) => client.accept(e));
  feed.observe({
    ...update('assistant_text', 'speaking', 2, false),
    utterance: 'epoch:2:a:0',
    feed_utterance: 'a:0',
    status: 'interrupted',
  });
  feed.replay().events.forEach((e) => client.accept(e));
  assert.equal(client.active.size, 0);
  assert.equal(finals.length, 1);
  assert.equal(finals[0].status, 'interrupted');
});

test('truncated user final preserves display-only text without adding partial words to memory', async () => {
  const calls: [string, any][] = [];
  const services = new CoordinatorServices(
    {
      call: async (op: string, args: any) => {
        calls.push([op, args]);
        return null;
      },
      close: async () => {},
    } as any,
    { command: () => assert.fail('No memory/cognition command for truncated text') } as any,
    {} as any,
    'chord',
    ['memory'],
  );
  services.telemetry('transcript:user_text:u1', update('user_text', 'incomplete words', 1));
  await services.event({
    event: 'observation',
    id: 'final',
    ...update('user_text', '', 2, false),
    status: 'truncated',
  });
  const final = services.feed.replay().events.at(-1)!;
  assert.equal(final.final, true);
  assert.equal(final.text, 'incomplete words');
  assert.equal(final.status, 'truncated');
  assert.ok(!calls.some(([op]) => op === 'put'));
  assert.equal(calls.find(([op]) => op === 'event')?.[1].event.text, '');
});

test('provisional telemetry never writes memory or calls cognition', () => {
  const services = new CoordinatorServices(
    {
      call() {
        assert.fail('no database call');
      },
      close: async () => {},
    } as any,
    {
      command() {
        assert.fail('no cognition');
      },
    } as any,
    {} as any,
    'chord',
    ['memory'],
  );
  services.telemetry('transcript:user_text:u1', update('user_text', 'unfinished', 1));
  services.telemetry('transcript:assistant_thought:a1', update('assistant_thought', 'thinking', 2));
  assert.equal(services.feed.replay().events.length, 2);
});

test('a real read-only watch reconnects with cursor and does not duplicate completed text', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'loopy-feed-'));
  await chmod(dir, 0o700);
  const path = join(dir, 'feed.sock'),
    feed = new LiveFeed(),
    sockets = new Set<Socket>();
  const commands: string[] = [],
    finals: FeedEvent[] = [];
  const server = createServer((socket) => {
    sockets.add(socket);
    socket.once('close', () => sockets.delete(socket));
    const decoder = new Decoder();
    socket.on('data', (chunk) => {
      for (const req of decoder.feed(chunk) as any[]) {
        commands.push(req.command);
        feed.watch(socket, req.id, req.after);
      }
    });
  });
  server.listen(path);
  await once(server, 'listening');
  await chmod(path, 0o600);
  const client = new PiLiveFeed(
    path,
    (e) => finals.push(e),
    () => {},
  );
  try {
    client.start();
    await wait(() => commands.length === 1);
    feed.observe(update('assistant_text', 'first', 1, false));
    await wait(() => finals.length === 1);
    feed.observe({ ...update('assistant_text', 'bounded partial', 2), utterance: 'a2' });
    await wait(() => client.active.size === 1);
    for (const socket of sockets) socket.destroy();
    feed.observe({
      ...update('assistant_text', '', 3, false),
      utterance: 'a2',
      status: 'truncated',
    });
    feed.observe({ ...update('user_text', 'second', 4, false), user_utterance: 'u2' });
    await wait(() => finals.length === 3);
    assert.equal(client.active.size, 0);
    assert.ok(commands.length >= 2);
    assert.ok(commands.every((c) => c === 'watch'));
    assert.deepEqual(
      finals.map((e) => e.text),
      ['first', 'bounded partial', 'second'],
    );
    assert.equal(finals[1].status, 'truncated');
  } finally {
    client.stop();
    for (const s of sockets) s.destroy();
    await new Promise<void>((r) => server.close(() => r()));
    await rm(dir, { recursive: true, force: true });
  }
});

test('slow subscriber is disconnected without backpressuring feed producer', () => {
  const feed = new LiveFeed();
  let destroyed = false;
  const socket = {
    destroyed: false,
    writableLength: 2 * 1024 * 1024,
    destroy() {
      destroyed = true;
      this.destroyed = true;
    },
    write() {
      assert.fail('no write');
    },
    setTimeout() {},
    once() {},
  };
  feed.watch(socket as any, 'watch');
  feed.system('state changed');
  assert.equal(destroyed, true);
});

test('Pi shows the primary cloud failure together with cleanup timeout details', () => {
  const feed = new LiveFeed();
  feed.observe({
    kind: 'transport_fault',
    id: 'failure',
    diagnostics: {
      phase: 'receive',
      exception_type: 'ConnectionClosedError',
      rcvd_code: 1009,
      rcvd_reason: 'Frame too large',
    },
  });
  feed.snapshot({
    state: 'fault',
    fault: 'close_timeout',
    primary_fault: 'gemini_transport_lost',
    cloud_close_phase: 'closing_websocket',
  });
  const events = feed.replay().events;
  assert.match(events[0].text, /receive failed.*1009.*Frame too large/);
  assert.match(events[1].text, /gemini_transport_lost → close_timeout.*closing_websocket/);
  assert.match(events[1].details!, /primary_fault/);
});

test('body clamp receipts reach the transcript once, with corrections separate', () => {
  const feed = new LiveFeed();
  const receipt = {
    kind: 'body_tool_result',
    event_id: '1:move',
    result: 'Requested 25° right; only 15° was available. Queued 15° right.',
    details: { status: 'queued', clamped: true, physical_completion: 'unconfirmed' },
  };
  feed.observe(receipt);
  feed.observe(receipt);
  feed.observe({
    ...receipt,
    event_id: '1:move:correction',
    result: 'Movement shortened by current clearance.',
  });
  const events = feed.replay().events;
  assert.equal(events.length, 2);
  assert.equal(events[0].role, 'system');
  assert.equal(events[0].text, receipt.result);
  assert.equal(JSON.parse(events[0].details!).physical_completion, 'unconfirmed');
});

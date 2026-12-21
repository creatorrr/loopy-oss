import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  mkdtemp,
  rm,
  readdir,
  readFile,
  stat,
  unlink,
  chmod,
  symlink,
  mkdir,
  writeFile,
} from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { randomUUID } from 'node:crypto';
import { PiReceiptJournal, type BeginReceipt } from '../src/operator/pi-receipts.js';

async function fixture(run: (journal: PiReceiptJournal, endpoint: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'loopy-pi-receipts-'));
  const endpoint = join(root, 'console.sock');
  try {
    await run(new PiReceiptJournal(endpoint), endpoint);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}
const input = (extra: Partial<BeginReceipt> = {}): BeginReceipt => ({
  sessionId: 'private-session',
  toolCallId: randomUUID(),
  command: 'task',
  requestId: randomUUID(),
  ...extra,
});

test('read-only attach and missing inspection create no journal', () =>
  fixture(async (j) => {
    assert.equal(await j.read(randomUUID()), null);
    assert.deepEqual(await j.unresolved(), { receipts: [], total: 0, truncated: false });
    await assert.rejects(stat(j.directory), { code: 'ENOENT' });
    await assert.rejects(j.finish(randomUUID(), { outcome: 'unknown' }), /not found/);
    await assert.rejects(stat(j.directory), { code: 'ENOENT' });
  }));

test('begin persists private IDs before dispatch; pending becomes unknown on reload', () =>
  fixture(async (j, endpoint) => {
    const request = input({ taskId: 'task-123' });
    const result = await j.begin(request);
    assert.equal(result.fresh, true);
    assert.equal(result.receipt.id, request.requestId);
    assert.equal(result.receipt.outcome, 'pending');
    assert.equal(result.receipt.taskId, 'task-123');
    assert.equal((await stat(j.directory)).mode & 0o7777, 0o700);
    for (const name of await readdir(j.directory)) {
      assert.equal((await stat(join(j.directory, name))).mode & 0o7777, 0o600);
      const text = await readFile(join(j.directory, name), 'utf8');
      assert.ok(!text.includes(request.sessionId));
      assert.ok(!text.includes(request.toolCallId));
    }
    const reopened = new PiReceiptJournal(endpoint);
    assert.equal((await reopened.read(request.requestId))?.outcome, 'unknown');
    assert.equal((await reopened.unresolved()).total, 1);
    const retry = await reopened.begin({
      ...request,
      requestId: randomUUID(),
      taskId: 'new-unused-id',
    });
    assert.equal(retry.fresh, false);
    assert.equal(retry.receipt.id, request.requestId);
    assert.equal(retry.receipt.taskId, 'task-123');
  }));

test('concurrent retries have one durable sender and share its id', () =>
  fixture(async (j, endpoint) => {
    const request = input();
    const results = await Promise.all(
      Array.from({ length: 16 }, () =>
        new PiReceiptJournal(endpoint).begin({ ...request, requestId: randomUUID() }),
      ),
    );
    assert.equal(results.filter((r) => r.fresh).length, 1);
    assert.equal(new Set(results.map((r) => r.receipt.id)).size, 1);
    assert.equal((await j.unresolved()).total, 1);
    assert.ok((await readdir(j.directory)).every((name) => !name.startsWith('.tmp-')));
  }));

test('correlation claim alone after crash is unknown and cannot be resent', () =>
  fixture(async (j, endpoint) => {
    const request = input();
    await j.begin(request);
    await unlink(join(j.directory, `${request.requestId}.json`));
    const reopened = new PiReceiptJournal(endpoint);
    const retry = await reopened.begin({ ...request, requestId: randomUUID() });
    assert.equal(retry.fresh, false);
    assert.equal(retry.receipt.outcome, 'unknown');
    assert.equal((await reopened.read(request.requestId))?.outcome, 'unknown');
    assert.equal((await reopened.unresolved()).total, 1);
    assert.equal(
      (await reopened.resolve(request.requestId, { outcome: 'not_sent' })).outcome,
      'not_sent',
    );
    assert.equal((await reopened.unresolved()).total, 0);
  }));

test('session and endpoint scope are separate; command reuse fails closed', () =>
  fixture(async (j, endpoint) => {
    const request = input();
    await j.begin(request);
    await assert.rejects(j.begin({ ...request, command: 'sleep' }), /another command/);
    const otherSession = await j.begin({
      ...request,
      sessionId: 'another-session',
      requestId: randomUUID(),
    });
    assert.equal(otherSession.fresh, true);
    const otherEndpoint = await new PiReceiptJournal(endpoint + '-other').begin(request);
    assert.equal(otherEndpoint.fresh, true);
  }));

test('results are metadata only; explicit resolution wins over any late ack', () =>
  fixture(async (j) => {
    const request = input();
    await j.begin(request);
    const initial = await j.finish(request.requestId, {
      outcome: 'unknown',
      summary: {
        accepted: true,
        revision: 2,
        status: 'accepted',
        ...{ error: 'SECRET', prompt: 'PRIVATE' },
      },
    });
    assert.equal(initial.outcome, 'unknown');
    assert.deepEqual(initial.summary, { accepted: true, revision: 2, status: 'accepted' });
    // First result is immutable: an uncertain response is not silently changed on retry.
    assert.equal((await j.finish(request.requestId, { outcome: 'completed' })).outcome, 'unknown');
    const resolved = await j.resolve(request.requestId, {
      outcome: 'completed',
      summary: { status: 'confirmed' },
    });
    assert.ok(resolved.resolvedAt);
    assert.equal((await j.finish(request.requestId, { outcome: 'rejected' })).outcome, 'completed');
    assert.equal((await j.unresolved()).total, 0);
    for (const name of await readdir(j.directory)) {
      const text = await readFile(join(j.directory, name), 'utf8');
      assert.ok(!text.includes('SECRET') && !text.includes('PRIVATE'));
    }
  }));

test('direct acknowledgement preserves unknown and history but clears unresolved gate', () =>
  fixture(async (j, endpoint) => {
    const request = input({ command: 'interrupt', direct: true });
    await j.begin(request);
    await j.finish(request.requestId, { outcome: 'unknown' });
    const ack = await j.acknowledge(request.requestId);
    assert.equal(ack.outcome, 'unknown');
    assert.equal(ack.direct, true);
    assert.ok(ack.acknowledgedAt);
    assert.deepEqual(await j.acknowledge(request.requestId), ack);
    assert.equal((await j.unresolved()).total, 0);
    const reopened = new PiReceiptJournal(endpoint);
    assert.deepEqual(await reopened.read(request.requestId), ack);
    const retry = await reopened.begin(request);
    assert.equal(retry.fresh, false);
    assert.equal(retry.receipt.outcome, 'unknown');
    assert.ok(retry.receipt.acknowledgedAt);
  }));

test('bounded listings disclose truncation and retain all unresolved records', () =>
  fixture(async (j) => {
    const requests = Array.from({ length: 7 }, () => input());
    await Promise.all(requests.map((r) => j.begin(r)));
    const list = await j.unresolved({ limit: 2 });
    assert.equal(list.total, 7);
    assert.equal(list.receipts.length, 2);
    assert.equal(list.truncated, true);
    assert.equal((await j.unresolved()).receipts.length, 7);
    for (const request of requests)
      assert.equal((await j.read(request.requestId))?.outcome, 'unknown');
    await assert.rejects(j.unresolved({ limit: 0 }), /limit/);
    await assert.rejects(j.unresolved({ limit: 501 }), /limit/);
  }));

test('public and symlink journal directories are refused', () =>
  fixture(async (j, endpoint) => {
    await mkdir(j.directory, { mode: 0o755 });
    await assert.rejects(j.begin(input()), /0700/);
    await assert.rejects(j.unresolved(), /0700/);
    await rm(j.directory, { recursive: true });
    const target = endpoint + '-target';
    await mkdir(target, { mode: 0o700 });
    await symlink(target, j.directory);
    await assert.rejects(j.begin(input()), /unsafe/);
    assert.deepEqual(await readdir(target), []);
  }));

test('public, symlink, corrupt and mismatched records fail closed', () =>
  fixture(async (j) => {
    const request = input();
    await j.begin(request);
    const path = join(j.directory, `${request.requestId}.json`);
    const original = await readFile(path, 'utf8');
    await chmod(path, 0o644);
    await assert.rejects(j.read(request.requestId), /private/);
    await chmod(path, 0o600);
    await writeFile(path, '{');
    await assert.rejects(j.read(request.requestId), /incomplete/);
    await writeFile(path, JSON.stringify({ ...JSON.parse(original), id: randomUUID() }));
    await assert.rejects(j.read(request.requestId), /identity/);
    await writeFile(path, 'x'.repeat(8193));
    await assert.rejects(j.read(request.requestId), /bounded/);
    await unlink(path);
    await symlink('/etc/passwd', path);
    await assert.rejects(j.read(request.requestId), /unsafe/);
  }));

test('invalid arguments and unsafe summaries are rejected before journal writes', () =>
  fixture(async (j) => {
    await assert.rejects(j.begin(input({ requestId: '../escape' })), /id/);
    await assert.rejects(j.begin(input({ command: 'send a secret' })), /identity/);
    await assert.rejects(stat(j.directory), { code: 'ENOENT' });
    const request = input();
    await j.begin(request);
    await assert.rejects(
      j.finish(request.requestId, {
        outcome: 'completed',
        summary: { status: 'secret response text' },
      }),
      /status/,
    );
    await assert.rejects(
      j.finish(request.requestId, { outcome: 'completed', summary: { revision: NaN } }),
      /revision/,
    );
    assert.equal((await j.read(request.requestId))?.outcome, 'unknown');
  }));

test('public endpoint parent is refused before first journal write', () =>
  fixture(async (j, endpoint) => {
    const parent = endpoint.slice(0, endpoint.lastIndexOf('/'));
    await chmod(parent, 0o755);
    try {
      await assert.rejects(j.begin(input()), /parent.*0700/);
      await assert.rejects(j.unresolved(), /parent.*0700/);
      await assert.rejects(stat(j.directory), { code: 'ENOENT' });
    } finally {
      await chmod(parent, 0o700);
    }
  }));

test('symlinked endpoint parents and ancestors are refused without side effects', () =>
  fixture(async (_j, endpoint) => {
    const root = endpoint.slice(0, endpoint.lastIndexOf('/'));
    const target = join(root, 'target');
    await mkdir(target, { mode: 0o700 });
    const alias = join(root, 'alias');
    await symlink(target, alias);
    const leaf = new PiReceiptJournal(join(alias, 'console.sock'));
    await assert.rejects(leaf.begin(input()), /symlink ancestors/);
    await assert.rejects(leaf.read(randomUUID()), /symlink ancestors/);
    assert.deepEqual(await readdir(target), []);
    await mkdir(join(target, 'private'), { mode: 0o700 });
    const ancestor = new PiReceiptJournal(join(alias, 'private', 'console.sock'));
    await assert.rejects(ancestor.begin(input()), /symlink ancestors/);
    assert.deepEqual(await readdir(join(target, 'private')), []);
  }));

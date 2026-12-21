import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Store } from '../src/memory/store.js';
import { Cognition, type ResearchWorker } from '../src/cognition/cognition.js';
import { CoordinatorServices } from '../src/cognition/services.js';
import { Associative } from '../src/cognition/associative.js';

async function waitFor(check: () => Promise<boolean>) {
  for (let n = 0; n < 200; n++) {
    if (await check()) return;
    await delay(5);
  }
  throw new Error('Expected committed step');
}
const step = (account: string, extra = {}) => ({
  text: JSON.stringify({
    account,
    resume: 'Return to this question',
    kind: 'imagination',
    continuation: 'rest',
    progress: 'development',
    ...extra,
  }),
  citations: [],
});
const situation = {
  capabilities: {},
  activities: [],
  conversation: [],
  memory: { records: [] },
  occupation: [],
};

test('a reflection can leave private feedback without speaking or adding it to context', async () => {
  const store = new Store(':memory:');
  const note = 'The speaker reported that a requested turn immediately reversed.';
  const worker: ResearchWorker = async () => step('A tiny boat.', { feedback: note });
  worker.availability = () => ({ available: true });
  const c = new Cognition(store, { mode: 'chord', clock: () => 100000, worker });
  try {
    await c.tick({ asleep: false, idleMs: 70000, allowAutonomy: true, situation });
    await waitFor(async () => !!(await c.snapshot()).notebook);
    const snapshot = await c.snapshot();
    assert.equal(JSON.stringify(snapshot).includes(note), false);
    assert.deepEqual(await store.call('list', { kind: 'development' }), []);
    const notes = await store.call<any[]>('list', { kind: 'feedback' });
    assert.equal(notes.length, 1);
    assert.equal(notes[0].note, note);
    assert.equal(notes[0].source, 'loopy');
    assert.deepEqual(notes[0].evidenceIds, [snapshot.notebook.lastStep]);
    await store.call('forget', { id: snapshot.notebook.lastStep, at: Date.now() });
    assert.deepEqual(await store.call('list', { kind: 'feedback' }), []);
  } finally {
    await c.close();
    await store.close();
  }
});

test('spoken feedback has one local receipt and follows evidence removal', async () => {
  const store = new Store(':memory:');
  const c = new Cognition(store, { mode: 'chord' });
  const services = new CoordinatorServices(
    store,
    c,
    { request: async () => assert.fail('Feedback must stay local'), grant() {} },
    'chord',
    ['cognition'],
  );
  await services.start({ state: 'engaged' });
  try {
    const request = {
      command: 'feedback',
      id: 'from-play',
      note: 'The second tilt was missed.',
      evidenceIds: ['observation:42'],
    };
    assert.equal((await services.command(request)).status, 'committed');
    assert.equal((await services.command(request)).duplicate, true);
    await assert.rejects(services.command({ ...request, note: 'Different.' }), /conflict/);
    for (const [id, note] of [
      ['blank', '   '],
      ['long', 'x'.repeat(501)],
    ]) {
      await assert.rejects(services.command({ ...request, id, note }), /Invalid feedback/);
    }
    await assert.rejects(
      services.command({ ...request, id: 'empty-evidence', evidenceIds: [' '] }),
      /Invalid feedback evidence/,
    );
    const notes = await store.call<any[]>('list', { kind: 'feedback' });
    assert.equal(notes.length, 1);
    assert.equal(notes[0].source, 'conversation');
    assert.equal(notes[0].note, request.note);
    assert.deepEqual((await c.snapshot()).memories, []);
    await store.call('forget', { id: request.evidenceIds[0], at: Date.now() });
    assert.deepEqual(await store.call('list', { kind: 'feedback' }), []);
  } finally {
    await services.close();
  }
});

test('a playful and practical interest survive interruption, shared improvisation and restart', async () => {
  const root = await mkdtemp(join(tmpdir(), 'loopy-notebook-'));
  const path = join(root, 'state.sqlite');
  let now = 100000;
  const worker: ResearchWorker = async (task) => {
    if (task.kind !== 'association') return { text: 'Practical answer', citations: [] };
    const input = JSON.parse(task.prompt);
    const shared = input.events.some((e: any) => e.text?.includes('lighthouse'));
    return step(
      shared
        ? 'Shared play: the user made the bike light our imaginary lighthouse. The gull remains imaginary.'
        : task.association!.thread.id === 'interest:hinges'
          ? 'Question: could airflow move the hinge? No cause established.'
          : 'An imaginary expedition has found a small shore.',
      { kind: task.association!.thread.kind },
    );
  };
  worker.availability = () => ({ available: true });
  let store = new Store(path);
  let c = new Cognition(store, { mode: 'chord', clock: () => now, worker });
  try {
    await c.tick({ asleep: false, idleMs: 70000, allowAutonomy: true, situation });
    await waitFor(async () => !!(await c.snapshot()).notebook);
    assert.equal((await c.snapshot()).threads.length, 2);
    const first = (await c.snapshot()).threads.find((t: any) => t.id === 'interest:expedition');
    now += 60001;
    await c.tick({ asleep: false, idleMs: 70000, allowAutonomy: true, situation });
    await waitFor(async () =>
      (await c.snapshot()).threads.some((t: any) => t.account.includes('airflow')),
    );
    await c.command({ op: 'association_interrupt' });
    await c.command({ op: 'task', prompt: 'A practical question' });
    // The test worker needs no imaginary structure for ordinary work.
    await waitFor(async () => !(await c.snapshot()).tasks.some((t: any) => t.status === 'running'));
    assert.equal(
      (await c.snapshot()).threads.find((t: any) => t.id === first.id).account,
      first.account,
    );
    await store.call('put', {
      kind: 'evidence',
      id: 'shared',
      value: { id: 'shared', source: 'user_report' },
    });
    await store.call('event', {
      at: now,
      event: {
        event: 'observation',
        kind: 'user_text',
        text: 'The bike light is our lighthouse',
        evidenceIds: ['shared'],
      },
    });
    now += 60001;
    await c.tick({ asleep: false, idleMs: 70000, allowAutonomy: true, situation });
    await waitFor(async () =>
      (await c.snapshot()).threads.some((t: any) => t.account.includes('Shared play')),
    );
    const committed = (await c.snapshot()).threads;
    await c.close();
    await store.close();
    store = new Store(path);
    c = new Cognition(store, { mode: 'chord', clock: () => now, worker });
    assert.deepEqual((await c.snapshot()).threads, committed);
    assert.ok(!(await c.snapshot()).tasks.some((t: any) => t.status === 'running'));
  } finally {
    await c.close();
    await store.close();
    await rm(root, { recursive: true, force: true });
  }
});

test('a correction during sampling rejects the late draft and erases derived notebook and offers', async () => {
  const store = new Store(':memory:');
  let release!: () => void;
  let started = false;
  const worker: ResearchWorker = async () => {
    started = true;
    await new Promise<void>((resolve) => (release = resolve));
    return step('An imagined scene using the old secret', { offer: 'Old secret?' });
  };
  worker.availability = () => ({ available: true });
  const c = new Cognition(store, { mode: 'chord', worker });
  try {
    const m = await c.command({ op: 'memory_add', text: 'old secret', source: 'user_report' });
    await c.tick({
      asleep: false,
      idleMs: 70000,
      allowAutonomy: true,
      situation: { ...situation, memory: { records: [m] } },
    });
    await waitFor(async () => started);
    await c.command({ op: 'memory_correct', memory_id: m.id, text: 'corrected report' });
    release();
    await delay(20);
    assert.equal((await c.snapshot()).notebook, null);
    assert.deepEqual(await store.call('list', { kind: 'development' }), []);
    assert.equal((await c.snapshot()).memories[0].text, 'corrected report');
    assert.ok(!(await c.snapshot()).threads.some((t: any) => t.account.includes('old secret')));
  } finally {
    await c.close();
    await store.close();
  }
});

test('burst steps can continue without events, then back off for paraphrase and respect autonomy', async () => {
  const store = new Store(':memory:');
  let calls = 0;
  const worker: ResearchWorker = async () =>
    step(`scene version ${++calls}`, {
      continuation: 'continue',
      progress: calls <= 2 ? 'development' : 'restatement',
    });
  worker.availability = () => ({ available: true });
  const c = new Cognition(store, { mode: 'chord', worker });
  try {
    for (let n = 1; n <= 3; n++) {
      await c.tick({ asleep: false, idleMs: 70000, allowAutonomy: true, situation });
      await waitFor(async () => (await c.snapshot()).notebook?.revision === n);
    }
    await c.tick({ asleep: false, idleMs: 70000, allowAutonomy: true, situation });
    assert.equal(calls, 3);
    await c.command({ op: 'autonomy', enabled: false });
    assert.equal((await c.snapshot()).autonomyEnabled, false);
  } finally {
    await c.close();
    await store.close();
  }
});

test('thread commit is atomic, idempotent and rejects competing revision', async () => {
  const store = new Store(':memory:');
  const a = new Associative(store);
  try {
    const request = (await a.plan([], situation))!;
    const task: any = {
      id: request.task_id,
      revision: 1,
      cancellationGeneration: 0,
      status: 'completed',
      evidenceIds: [],
      association: request.association,
    };
    await store.call('put', { kind: 'task', id: task.id, value: task });
    const raw = step('A small imaginary island').text;
    const receipt = await a.commit(task, raw);
    assert.equal(receipt.accepted, true);
    assert.deepEqual(await a.commit(task, raw), receipt);
    const competing = { ...task, id: 'competing' };
    await store.call('put', { kind: 'task', id: competing.id, value: competing });
    assert.equal((await a.commit(competing, raw)).accepted, false);
    assert.equal((await store.call('get', { kind: 'notebook', id: 'current' })).revision, 1);
    await store.call('forget', { id: request.association.thread.id, at: Date.now() });
    assert.equal(await store.call('get', { kind: 'notebook', id: 'current' }), null);
    assert.equal((await a.commit(competing, raw)).accepted, false);
  } finally {
    await store.close();
  }
});

test('voice memory operations report actual saved, partial recall, correction and deletion scope', async () => {
  const store = new Store(':memory:');
  const c = new Cognition(store, { mode: 'shadow' });
  const requests: any[] = [];
  const services = new CoordinatorServices(
    store,
    c,
    {
      request: async (r) => {
        requests.push(r);
        return { accepted: true };
      },
      grant() {},
    },
    'chord',
    ['memory'],
  );
  await services.start({ state: 'engaged' });
  try {
    const saved = await services.command({
      id: 'save',
      command: 'memory_add',
      text: 'The bike light is amber',
      source: 'user_report',
    });
    assert.equal(saved.status, 'committed');
    assert.equal(
      (await services.command({ command: 'memory_recall', query: 'bike' })).matches[0].id,
      saved.id,
    );
    assert.equal(
      (await services.command({ command: 'memory_recall', query: 'missing' })).status,
      'completed_no_matches',
    );
    const corrected = await services.command({
      id: 'correct',
      command: 'memory_correct',
      memory_id: saved.id,
      text: 'The bike light is blue',
    });
    assert.equal(corrected.status, 'committed');
    assert.equal(corrected.invalidation_pending, true);
    assert.equal(requests[0].command, 'memory_invalidated');
    const forgotten = await services.command({
      id: 'forget',
      command: 'memory_forget',
      memory_id: corrected.record.id,
    });
    assert.match(forgotten.scope, /recordings excluded/);
    assert.equal(
      (await services.command({ command: 'memory_recall', query: 'bike' })).matches.length,
      0,
    );
    assert.equal(
      (
        await services.command({
          id: 'save',
          command: 'memory_add',
          text: 'The bike light is amber',
          source: 'user_report',
        })
      ).duplicate,
      true,
    );
    assert.equal((await c.snapshot()).memories.length, 0);
  } finally {
    await services.close();
  }
});

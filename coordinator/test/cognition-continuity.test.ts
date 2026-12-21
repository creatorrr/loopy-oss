import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import { Store } from '../src/memory/store.js';
import { Cognition, type ResearchWorker } from '../src/cognition/cognition.js';
import { Associative } from '../src/cognition/associative.js';
import { CoordinatorServices } from '../src/cognition/services.js';

async function waitFor(check: () => Promise<boolean>) {
  for (let i = 0; i < 200; i++) {
    if (await check()) return;
    await delay(5);
  }
  throw new Error('Expected state did not arrive');
}
const situation = { memory: { records: [] }, occupation: [], activities: [], conversation: [] };
const draft = (account: string) =>
  JSON.stringify({
    account,
    resume: 'Return here',
    kind: 'imagination',
    continuation: 'rest',
    progress: 'development',
  });

async function fixture(
  run: (s: Store, c: Cognition, services: CoordinatorServices, messages: any[]) => Promise<void>,
) {
  const s = new Store(':memory:');
  const c = new Cognition(s, { mode: 'shadow' });
  const messages: any[] = [];
  const services = new CoordinatorServices(
    s,
    c,
    {
      request: async (r) => {
        messages.push(r);
        return { accepted: true };
      },
      event: (e) => messages.push(e),
      grant() {},
    },
    'chord',
    ['cognition', 'memory'],
  );
  await services.start({ state: 'engaged', scope: { epoch: 1 } });
  try {
    await run(s, c, services, messages);
  } finally {
    await services.close();
  }
}

test('forget withdraws generated copies and their descendants from fresh context', async () =>
  fixture(async (s, c, services, messages) => {
    const saved = await services.command({
      id: 'save',
      command: 'memory_add',
      text: 'private BIRCH-731',
    });
    const independent = await services.command({
      id: 'other',
      command: 'memory_add',
      text: 'independent report',
    });
    await services.event({
      event: 'observation',
      id: 'reply',
      kind: 'assistant_text',
      text: 'Your saved code is BIRCH-731',
      evidenceIds: [saved.id],
      status: 'complete',
    });
    await services.event({
      event: 'observation',
      id: 'other-reply',
      kind: 'assistant_text',
      text: 'An independent report',
      evidenceIds: [independent.id],
      status: 'complete',
    });
    const derived = await services.command({
      id: 'derived',
      command: 'memory_add',
      text: 'BIRCH-731 repeated',
      evidenceIds: ['observation:reply'],
    });
    await services.command({ id: 'forget', command: 'memory_forget', memory_id: saved.id });
    assert.equal(await s.call('get', { kind: 'memory', id: derived.id }), null);
    assert.equal(await s.call('get', { kind: 'evidence', id: 'observation:reply' }), null);
    assert.ok(!JSON.stringify(await s.call('events')).includes('BIRCH-731'));
    await services.tick();
    const status = messages.findLast((m) => m.event === 'cognition_status').status;
    assert.ok(!JSON.stringify(status.conversation).includes('BIRCH-731'));
    assert.match(JSON.stringify(status.conversation), /independent report/);
    await services.event({
      event: 'observation',
      id: 'late-reply',
      kind: 'assistant_text',
      text: 'Late BIRCH-731',
      evidenceIds: [saved.id],
    });
    assert.equal(await s.call('get', { kind: 'evidence', id: 'observation:late-reply' }), null);
    assert.ok(!JSON.stringify(await s.call('events')).includes('Late BIRCH-731'));
    assert.equal((await c.snapshot()).memories.length, 1);
  }));

test('forget also withdraws legacy assistant copies without source attribution', async () =>
  fixture(async (s, _c, services) => {
    const saved = await services.command({
      id: 'save',
      command: 'memory_add',
      text: 'legacy secret',
    });
    await services.event({
      event: 'observation',
      id: 'legacy',
      kind: 'assistant_text',
      text: 'legacy secret',
    });
    // Older versions journaled assistant turns without creating evidence rows at all.
    await s.call('event', {
      at: Date.now(),
      event: {
        event: 'observation',
        id: 'old-turn',
        kind: 'assistant_text',
        text: 'legacy secret',
        evidenceIds: ['observation:old-turn'],
      },
    });
    await services.command({ id: 'forget', command: 'memory_forget', memory_id: saved.id });
    assert.ok(!JSON.stringify(await s.call('events')).includes('legacy secret'));
  }));

test('authoritative activity recovery pages include every terminal ID and full active purpose', async () =>
  fixture(async (_s, _c, services) => {
    for (let n = 0; n < 80; n++)
      await services.event({
        event: 'activity',
        activity: {
          id: `old-${n}`,
          revision: 3,
          purpose: 'private historical purpose',
          status: ['settled', 'cancelled', 'superseded'][n % 3],
          answer: 'withdrawn',
        },
      });
    const purpose = 'A long but authoritative purpose. '.repeat(40);
    await services.event({
      event: 'activity',
      activity: {
        id: 'active',
        revision: 2,
        purpose,
        status: 'waiting',
        answer: 'pending',
        task_ids: ['task'],
        effect_ids: ['obsolete-effect'],
      },
    });
    let offset = 0;
    const recovered = [];
    for (;;) {
      const page = await services.command({ command: 'activity_history', offset, limit: 7 });
      recovered.push(...page.items);
      if (page.done) break;
      assert.ok(page.next > offset);
      offset = page.next;
    }
    assert.equal(recovered.length, 81);
    assert.equal(recovered.find((a) => a.id === 'old-1').status, 'cancelled');
    assert.ok(
      !JSON.stringify(recovered.filter((a) => a.id !== 'active')).includes(
        'private historical purpose',
      ),
    );
    const active = recovered.find((a) => a.id === 'active');
    assert.equal(active.purpose, purpose);
    assert.deepEqual(active.effect_ids, []);
  }));

test('association cursor processes all 24 events in order without skipping a correction', async () => {
  const s = new Store(':memory:');
  const a = new Associative(s);
  try {
    for (let n = 1; n <= 24; n++)
      await s.call('event', {
        at: n,
        event: {
          event: 'observation',
          kind: 'user_text',
          text: n === 12 ? 'correction at 12' : `event ${n}`,
          evidenceIds: [`e${n}`],
        },
      });
    const seen = [];
    for (let n = 1; n <= 3; n++) {
      const request = (await a.plan([], situation))!;
      assert.equal(request.association.cursor, n * 8);
      seen.push(...JSON.parse(request.prompt).events.map((e: any) => e.text));
      const task: any = {
        ...request,
        id: request.task_id,
        revision: 1,
        cancellationGeneration: 0,
        status: 'completed',
      };
      await s.call('put', { kind: 'task', id: task.id, value: task });
      assert.equal((await a.commit(task, draft(`step ${n}`))).accepted, true);
      await s.call('put', { kind: 'meta', id: 'associative_pacing', value: { nextAt: 0 } });
    }
    assert.equal(seen.length, 24);
    assert.equal(seen[0], 'event 1');
    assert.equal(seen[11], 'correction at 12');
    assert.equal(seen[23], 'event 24');
  } finally {
    await s.close();
  }
});

test('long-running interests keep direct dependencies bounded without losing old lineage', async () => {
  const s = new Store(':memory:');
  let now = 100000,
    calls = 0;
  const worker: ResearchWorker = async () => ({ text: draft(`scene ${++calls}`), citations: [] });
  worker.availability = () => ({ available: true });
  const c = new Cognition(s, { mode: 'chord', clock: () => now, worker });
  try {
    for (let burst = 1; burst <= 30; burst++) {
      for (let n = 0; n < 20; n++)
        await s.call('event', {
          at: now,
          event: {
            event: 'observation',
            kind: 'user_text',
            text: `input ${burst}/${n}`,
            evidenceIds: [`source-${burst}-${n}`],
          },
        });
      await c.tick({ asleep: false, idleMs: 70000, allowAutonomy: true, situation });
      await waitFor(async () => (await c.snapshot()).notebook?.revision === burst);
      now += 60001;
    }
    const before = await c.snapshot();
    assert.equal(calls, 30);
    assert.ok(before.threads.every((t: any) => t.evidenceIds.length === 1));
    assert.ok(before.tasks.every((t: any) => t.evidenceIds.length <= 9));
    const latest = before.tasks
      .filter((t: any) => t.association?.thread.id === 'interest:expedition')
      .at(-1);
    await s.call('forget', { id: 'source-1-0', at: now });
    assert.equal((await s.call('get', { kind: 'task', id: latest.id })).status, 'forgotten');
    assert.equal(await s.call('get', { kind: 'notebook', id: 'current' }), null);
  } finally {
    await c.close();
    await s.close();
  }
});

for (const status of ['failed', 'cancelled', 'interrupted'])
  test(`requested work reports its ${status} outcome`, async () =>
    fixture(async (s, _c, services, messages) => {
      const { task } = await services.command({
        id: 'start',
        command: 'task',
        task_id: 't',
        prompt: 'Question',
        activity_id: 'a',
      });
      await s.call('put', { kind: 'task', id: 't', value: { ...task, status, result: null } });
      await services.tick();
      const notice = messages.find((m) => m.command === 'cognition_result');
      assert.equal(notice.task_status, status);
      assert.match(notice.text, new RegExp(status));
      assert.equal(notice.activity_id, 'a');
      assert.deepEqual(notice.citations, []);
      await waitFor(
        async () => (await s.call('get', { kind: 'delivery', id: 't:1' }))?.status === 'returned',
      );
    }));

test('an outdated host projection after forgetting defers association instead of faulting', async () => {
  const s = new Store(':memory:');
  const a = new Associative(s);
  try {
    await s.call('forget', { id: 'withdrawn-memory', at: Date.now() });
    assert.equal(
      await a.plan([], {
        ...situation,
        memory: { records: [{ id: 'withdrawn-memory', text: 'old' }] },
      }),
      null,
    );
    assert.ok(await a.plan([], situation));
  } finally {
    await s.close();
  }
});

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import { Store } from '../src/memory/store.js';
import { Cognition, singaporeDay, type ResearchWorker } from '../src/cognition/cognition.js';
import { createResearchWorker } from '../src/cognition/research-worker.js';
async function settled(c: Cognition, id: string) {
  for (let i = 0; i < 200; i++) {
    const task = (await c.snapshot()).tasks.find((t: any) => t.id === id);
    if (task && !['queued', 'running'].includes(task.status)) return task;
    await delay(5);
  }
  throw new Error('Task did not settle');
}
async function fixture(
  worker: ResearchWorker,
  fn: (c: Cognition, s: Store) => Promise<void>,
  options: any = {},
) {
  const s = new Store(':memory:');
  const c = new Cognition(s, { mode: 'chord', worker, ...options });
  try {
    await fn(c, s);
  } finally {
    await c.close();
    await s.close();
  }
}
const echo: ResearchWorker = async (task) => ({ text: task.prompt, citations: [] });
test('explicit tasks survive sleeping and do not create actuator commands', async () =>
  fixture(echo, async (c) => {
    const { id } = await c.command({ op: 'task', prompt: 'Read this' });
    await c.tick({ asleep: true, idleMs: 0, allowAutonomy: false });
    const result = await settled(c, id);
    assert.equal(result.result.text, 'Read this');
    assert.equal(result.origin, 'explicit');
    assert.equal('epoch' in result, false);
  }));
test('shadow mode never calls paid worker even for explicit research', async () =>
  fixture(
    async () => {
      throw new Error('must not run');
    },
    async (c) => {
      const { id } = await c.command({ op: 'task', prompt: 'Test' });
      await c.tick({ asleep: true, idleMs: 70000, allowAutonomy: true });
      assert.equal((await c.snapshot()).tasks.find((t: any) => t.id === id).status, 'queued');
    },
    { mode: 'shadow' },
  ));
test('revision invalidates old results and cancellation cannot restart old work', async () => {
  let first = true;
  let release: () => void = () => {};
  await fixture(
    async (task) => {
      if (first) {
        first = false;
        await new Promise<void>((r) => (release = r));
      }
      return { text: task.prompt, citations: [] };
    },
    async (c) => {
      const { id } = await c.command({ op: 'task', task_id: 't', prompt: 'old' });
      await delay(20);
      await c.command({ op: 'revise', task_id: id, prompt: 'new', expected_revision: 1 });
      release();
      const done = await settled(c, id);
      assert.equal(done.revision, 2);
      assert.equal(done.result.text, 'new');
      await assert.rejects(
        c.command({ op: 'revise', task_id: id, prompt: 'stale', expected_revision: 1 }),
        /Stale/,
      );
    },
  );
});
test('at most four workers run, explicitly requested work is dispatched first', async () => {
  let active = 0,
    peak = 0;
  const release: (() => void)[] = [];
  await fixture(
    async (task) => {
      active++;
      peak = Math.max(peak, active);
      await new Promise<void>((r) => release.push(r));
      active--;
      return { text: task.prompt, citations: [] };
    },
    async (c) => {
      for (let i = 0; i < 6; i++) await c.command({ op: 'task', task_id: `t${i}`, prompt: 'work' });
      await delay(20);
      assert.equal(peak, 4);
      assert.equal((await c.snapshot()).tasks.filter((t: any) => t.status === 'queued').length, 2);
      while (release.length) release.shift()!();
      await delay(30);
      while (release.length) release.shift()!();
    },
  );
});
test('deadline frees the slot even when worker ignores cancellation', async () =>
  fixture(
    async () => new Promise(() => {}),
    async (c) => {
      const { id } = await c.command({ op: 'task', prompt: 'blocked' });
      assert.equal((await settled(c, id)).status, 'cancelled');
    },
    { timeoutMs: 20 },
  ));
test('autonomy requires new evidence and quiet, reserves costs, and does not repeat completed agenda', async () => {
  let calls = 0;
  await fixture(
    async (task, ctx) =>
      ctx.paidCall({ route: 'test', verified: true, ceilingMicros: 1000000 }, async () => {
        calls++;
        return { value: { text: task.prompt, citations: [] }, actualMicros: 100 };
      }),
    async (c) => {
      const memory = await c.command({
        op: 'memory_add',
        text: 'Question to explore',
        source: 'operator',
      });
      const item = await c.command({
        op: 'agenda_add',
        prompt: 'Investigate',
        evidenceIds: [memory.id],
      });
      assert.equal(
        (await c.command({ op: 'agenda_add', prompt: 'Investigate', evidenceIds: [memory.id] })).id,
        item.id,
      );
      await c.tick({ asleep: false, idleMs: 59999, allowAutonomy: true });
      assert.equal(calls, 0);
      await c.tick({ asleep: false, idleMs: 60000, allowAutonomy: true });
      const snap = await c.snapshot();
      await settled(c, snap.tasks[0].id);
      await delay(10);
      await c.tick({ asleep: true, idleMs: 0, allowAutonomy: true });
      assert.equal(calls, 1);
      assert.equal((await c.snapshot()).budget.usedMicros, 100);
    },
  );
});
test('unknown pricing blocks autonomous network dispatch and failures back off', async () => {
  let network = 0;
  await fixture(
    async (task, ctx) =>
      ctx.paidCall(undefined, async () => {
        network++;
        return { value: { text: task.prompt, citations: [] } };
      }),
    async (c) => {
      const m = await c.command({ op: 'memory_add', text: 'Evidence' });
      await c.command({ op: 'agenda_add', prompt: 'Research', evidenceIds: [m.id] });
      await c.tick({ asleep: true, idleMs: 0, allowAutonomy: true });
      const snap = await c.snapshot();
      await settled(c, snap.tasks[0].id);
      assert.equal(network, 0);
      await c.tick({ asleep: true, idleMs: 0, allowAutonomy: true });
      assert.equal((await c.snapshot()).tasks.length, 1);
    },
  );
});
test('pause aborts autonomous tasks, explicit work continues, task origin cannot be spoofed', async () => {
  await fixture(
    async (task, ctx) => {
      if (task.origin === 'autonomous')
        return new Promise((_r, j) =>
          ctx.signal.addEventListener('abort', () => j(new Error('stopped'))),
        );
      return { text: 'explicit', citations: [] };
    },
    async (c) => {
      const m = await c.command({ op: 'memory_add', text: 'Evidence' });
      await c.command({ op: 'agenda_add', prompt: 'Background', evidenceIds: [m.id] });
      await c.tick({ asleep: true, idleMs: 0, allowAutonomy: true });
      await c.command({ op: 'autonomy', enabled: false });
      const { id } = await c.command({
        op: 'task',
        prompt: 'Please research',
        origin: 'autonomous',
      });
      assert.equal((await settled(c, id)).origin, 'explicit');
      assert.equal((await c.snapshot()).autonomyEnabled, false);
    },
  );
});
test('forget aborts memory-consuming work, prevents result replay and marks provider context stale', async () => {
  let read = false;
  let release: () => void = () => {};
  await fixture(
    async (_task, ctx) => {
      await ctx.readMemories();
      read = true;
      await new Promise<void>((r) => (release = r));
      return { text: 'secret result', citations: [] };
    },
    async (c) => {
      const m = await c.command({ op: 'memory_add', text: 'secret' });
      const { id } = await c.command({ op: 'task', prompt: 'Consolidate', complex: true });
      for (let i = 0; i < 100 && !read; i++) await delay(5);
      assert.equal(read, true);
      await c.command({ op: 'memory_forget', memory_id: m.id });
      release();
      await delay(20);
      const snap = await c.snapshot();
      assert.equal(snap.tasks.find((t: any) => t.id === id).status, 'forgotten');
      assert.equal(snap.providerContextStale, true);
      assert.equal(JSON.stringify(snap).includes('secret'), false);
      await c.command({ op: 'provider_context_refreshed', revision: 0 });
      assert.equal((await c.snapshot()).providerContextStale, true);
      await c.command({ op: 'provider_context_refreshed', revision: snap.contextRevision });
      assert.equal((await c.snapshot()).providerContextStale, false);
    },
  );
});
test('all nested calls share six-call limit and cannot spend after cancel', async () =>
  fixture(
    async (task, ctx) => {
      for (let i = 0; i < 7; i++) await ctx.paidCall(undefined, async () => ({ value: 1 }));
      return { text: task.prompt, citations: [] };
    },
    async (c) => {
      const { id } = await c.command({ op: 'task', prompt: 'too much' });
      assert.match((await settled(c, id)).error, /Six paid-call/);
    },
  ));
test('Singapore admission date is stable at local midnight', () => {
  assert.equal(singaporeDay(Date.parse('2026-09-28T15:59:59Z')), '2026-09-28');
  assert.equal(singaporeDay(Date.parse('2026-09-28T16:00:00Z')), '2026-09-29');
});
test('Responses worker bounds request and preserves provider citations without credentials in status', async () => {
  let sent: any;
  const worker = createResearchWorker({
    apiKey: () => 'test-secret',
    fetch: async (_url, init) => {
      sent = JSON.parse(init!.body as string);
      return new Response(
        JSON.stringify({
          status: 'completed',
          output: [
            {
              type: 'message',
              content: [
                {
                  type: 'output_text',
                  text: 'A sourced fact.',
                  annotations: [
                    { type: 'url_citation', url: 'https://example.org/fact', title: 'Source' },
                  ],
                },
              ],
            },
          ],
        }),
      );
    },
  });
  await fixture(worker, async (c) => {
    const { id } = await c.command({ op: 'task', prompt: 'Find a fact' });
    const task = await settled(c, id);
    assert.equal(task.result.citations[0].url, 'https://example.org/fact');
    assert.equal(sent.max_tool_calls, 2);
    assert.equal(sent.store, false);
    assert.equal(sent.model, 'gpt-6.2-astra');
    assert.equal(sent.service_tier, 'ultrafast');
    assert.equal(sent.reasoning.effort, 'high');
    assert.equal(JSON.stringify(await c.snapshot()).includes('test-secret'), false);
  });
});
test('verified rate card enables budgeted autonomous search; expired cards dispatch no network', async () => {
  let calls = 0;
  const make = (validUntil: string) =>
    createResearchWorker({
      apiKey: () => 'test',
      model: 'gpt-6.1-sol',
      speed: 'default',
      pricing: {
        ratesAreCeilings: true,
        model: 'gpt-6.1-sol',
        source: 'https://example.org/rates',
        verifiedAt: '2020-01-01',
        validUntil,
        inputMicrosPerMillion: 1000000,
        outputMicrosPerMillion: 2000000,
        searchCallMicros: 10000,
      },
      fetch: async () => {
        calls++;
        return new Response(
          JSON.stringify({ output: [{ content: [{ type: 'output_text', text: 'fact' }] }] }),
        );
      },
    });
  for (const expires of ['2100-01-01', '2021-01-01'])
    await fixture(make(expires), async (c) => {
      const m = await c.command({ op: 'memory_add', text: 'Evidence' });
      await c.command({ op: 'agenda_add', prompt: 'Research', evidenceIds: [m.id] });
      await c.tick({ asleep: true, idleMs: 0, allowAutonomy: true });
      const s = await c.snapshot();
      const done = expires.startsWith('2100') ? await settled(c, s.tasks[0].id) : s.tasks[0];
      assert.equal(done.status, expires.startsWith('2100') ? 'completed' : 'queued');
      if (done.status === 'completed') assert.ok((await c.snapshot()).budget.usedMicros > 400000);
    });
  assert.equal(calls, 1);
});
test('task metadata persists delivery relevance separately from cognition scope', async () =>
  fixture(echo, async (c) => {
    const { id } = await c.command({
      op: 'task',
      prompt: 'Remember this scope',
      conversation_epoch: 5,
      user_utterance: '5:0:u:9',
    });
    const task = await settled(c, id);
    assert.equal(task.conversation_epoch, 5);
    assert.equal(task.user_utterance, '5:0:u:9');
  }));
test('real Pi Agent consolidation reads provenance, lacks research tool, and persists inference lineage', async () => {
  const { createAssistantMessageEventStream } =
    await import('@earendil-works/pi-ai/utils/event-stream');
  let captured: any;
  const worker = createResearchWorker({
    piStream: async (model, context) => {
      captured = context;
      const stream = createAssistantMessageEventStream();
      const message: any = {
        role: 'assistant',
        api: model.api,
        provider: model.provider,
        model: model.id,
        content: [{ type: 'text', text: 'Tentative shared interest in astronomy.' }],
        stopReason: 'stop',
        timestamp: Date.now(),
        usage: {
          input: 10,
          output: 8,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 18,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
      };
      stream.push({ type: 'start', partial: message });
      stream.push({ type: 'done', reason: 'stop', message });
      return stream;
    },
  });
  await fixture(worker, async (c) => {
    const original = await c.command({
      op: 'memory_add',
      text: 'A person asked about the moon.',
      source: 'user_observation',
    });
    const { id } = await c.command({
      op: 'task',
      prompt: 'Consolidate',
      kind: 'consolidation',
      evidenceIds: [original.id],
    });
    assert.equal((await settled(c, id)).status, 'completed');
    let derived: any;
    for (let i = 0; i < 100; i++) {
      derived = (await c.snapshot()).memories.find((m: any) => m.source === 'consolidation');
      if (derived) break;
      await delay(5);
    }
    assert.equal(derived.category, 'inference');
    assert.ok(derived.evidenceIds.includes(original.id));
    assert.ok(derived.evidenceIds.includes(id));
    const tools = captured.messages.find((m: any) => m.role === 'system').toolsAdded;
    assert.deepEqual(
      tools.map((t: any) => t.name),
      ['memory_read'],
    );
    await c.command({ op: 'memory_forget', memory_id: original.id });
    assert.equal((await c.snapshot()).memories.length, 0);
  });
});
test('unexpected worker errors do not persist error text or provider addresses', async () =>
  fixture(
    async () => {
      throw new Error('https://secret.invalid/?api_key=secret');
    },
    async (c) => {
      const { id } = await c.command({ op: 'task', prompt: 'Research' });
      const done = await settled(c, id);
      assert.equal(done.error, 'Research worker failed');
      assert.equal(JSON.stringify(await c.snapshot()).includes('api_key'), false);
    },
  ));
test('trusted autonomous origin cannot be promoted to explicit by request payload', async () => {
  let network = 0;
  await fixture(
    async (task, ctx) =>
      ctx.paidCall(undefined, async () => {
        network++;
        return { value: { text: task.prompt, citations: [] } };
      }),
    async (c) => {
      const { id } = await c.command(
        { op: 'task', prompt: 'Model followup', origin: 'explicit' },
        'autonomous',
      );
      const task = await settled(c, id);
      assert.equal(task.origin, 'autonomous');
      assert.equal(task.status, 'failed');
      assert.equal(network, 0);
      assert.match(task.error, /verified bounded pricing/);
    },
  );
});
test('disabled autonomous route retains queued work without consuming agenda retries', async () => {
  let calls = 0;
  const worker = createResearchWorker({
    apiKey: () => 'test',
    fetch: async () => {
      calls++;
      throw new Error('must not run');
    },
  });
  await fixture(worker, async (c) => {
    const m = await c.command({ op: 'memory_add', text: 'Evidence' });
    await c.command({ op: 'agenda_add', prompt: 'Research', evidenceIds: [m.id] });
    for (let i = 0; i < 4; i++) await c.tick({ asleep: true, idleMs: 0, allowAutonomy: true });
    const snap = await c.snapshot();
    assert.equal(snap.tasks.length, 1);
    assert.equal(snap.tasks[0].status, 'queued');
    assert.equal(snap.tasks[0].routeBlockedReason, 'pricing_unavailable');
    assert.equal(snap.agenda[0].failures, 0);
    assert.equal(calls, 0);
  });
});
test('plain base rates are rejected unless explicitly declared tier/cache-write ceilings', async () => {
  assert.throws(
    () =>
      createResearchWorker({
        pricing: {
          model: 'x',
          source: 'https://example.org',
          verifiedAt: '2020-01-01',
          validUntil: '2100-01-01',
          inputMicrosPerMillion: 1,
          outputMicrosPerMillion: 1,
          searchCallMicros: 1,
        } as any,
      }),
    /ceiling rates/,
  );
});

test('individual task deadline is bounded and persisted', async () =>
  fixture(echo, async (c) => {
    for (const timeout of [0, 121, Infinity, '1']) {
      await assert.rejects(
        c.command({ op: 'task', prompt: 'Bounded research', timeout }),
        /timeout/,
      );
    }
    const { id } = await c.command({ op: 'task', prompt: 'Bounded research', timeout: 1 });
    assert.equal((await settled(c, id)).timeoutMs, 1000);
  }));

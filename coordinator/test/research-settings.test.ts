import test from 'node:test';
import assert from 'node:assert/strict';
import { createAssistantMessageEventStream } from '@earendil-works/pi-ai/utils/event-stream';
import {
  createResearchWorker,
  parseResearchPricing,
  type WorkerEffort,
  type WorkerSpeed,
} from '../src/cognition/research-worker.js';
import { parseOptions } from '../src/main.js';

const pricing = {
  model: 'gpt-6.1-sol',
  source: 'https://developers.openai.com/api/docs/models/gpt-6.1-sol',
  verifiedAt: '2020-01-01',
  validUntil: '2100-01-01',
  ratesAreCeilings: true as const,
  inputMicrosPerMillion: 5000000,
  outputMicrosPerMillion: 15000000,
  searchCallMicros: 10000,
  speedMultipliers: { default: 1, fast: 2, ultrafast: 6 },
};
function context(reservations: any[], charges: (number | undefined)[] = []) {
  return {
    signal: new AbortController().signal,
    readMemories: async () => [],
    paidCall: async (price: any, call: any) => {
      assert.ok(price?.verified);
      reservations.push(price);
      const { value, actualMicros } = await call();
      charges.push(actualMicros);
      return value;
    },
  } as any;
}
for (const speed of ['default', 'fast', 'ultrafast'] as WorkerSpeed[])
  for (const effort of ['low', 'medium', 'high', 'xhigh', 'max'] as WorkerEffort[])
    test(`search applies ${effort} effort and ${speed} speed with matching budget`, async () => {
      let sent: any;
      const reservations: any[] = [];
      const worker = createResearchWorker({
        model: 'gpt-6.1-sol',
        effort,
        speed,
        pricing,
        apiKey: () => 'test',
        fetch: async (_url, init) => {
          sent = JSON.parse(init!.body as string);
          return new Response(
            JSON.stringify({ output: [{ content: [{ type: 'output_text', text: 'fact' }] }] }),
          );
        },
      });
      const task = { prompt: 'Hello', complex: false, kind: 'research' } as any;
      assert.deepEqual(worker.availability?.(task), { available: true });
      const result = await worker(task, context(reservations));
      assert.equal(sent.tool_choice, 'required');
      assert.deepEqual(
        sent.tools.map((tool: any) => tool.type),
        ['web_search'],
      );
      assert.match(result.text, /^Unverified/);
      assert.equal(sent.model, 'gpt-6.1-sol');
      assert.deepEqual(sent.reasoning, { effort });
      assert.equal(sent.service_tier, speed);
      const baseTokens = 3 * (5 + 4096 + 128000);
      assert.equal(
        reservations[0].ceilingMicros,
        (baseTokens * 5 + 1500 * 15) * pricing.speedMultipliers[speed] + 20000,
      );
    });

test('Astra reconciles complete usage and retains the reservation on partial usage', async () => {
  const charges: (number | undefined)[] = [];
  const reservations: any[] = [];
  const worker = createResearchWorker({
    pricing: {
      ...pricing,
      model: 'gpt-6.2-astra',
      speedMultipliers: { default: 1, fast: 2, ultrafast: 3 },
    },
    apiKey: () => 'test',
    fetch: async (_url, init) => {
      const payload = JSON.parse(init!.body as string);
      assert.equal(payload.model, 'gpt-6.2-astra');
      assert.equal(payload.service_tier, 'ultrafast');
      assert.equal(payload.reasoning.effort, 'high');
      assert.equal(payload.store, false);
      const usage = charges.length ? { input_tokens: 42 } : { input_tokens: 42, output_tokens: 4 };
      return new Response(
        JSON.stringify({ usage, output: [{ content: [{ type: 'output_text', text: 'fact' }] }] }),
      );
    },
  });
  for (let i = 0; i < 2; i++)
    await worker(
      { prompt: 'Hello', complex: false, kind: 'research' } as any,
      context(reservations, charges),
    );
  assert.deepEqual(charges, [3 * (42 * 5 + 4 * 15) + 20000, undefined]);
  assert.ok(reservations[0].ceilingMicros > charges[0]!);
});

test('synthesis applies selected effort and speed after SDK payload mapping', async () => {
  const reservations: any[] = [];
  const charges: (number | undefined)[] = [];
  let requests = 0;
  const worker = createResearchWorker({
    model: 'gpt-6.1-sol',
    effort: 'max',
    speed: 'ultrafast',
    pricing,
    piStream: async (model, _ctx, opts) => {
      requests++;
      assert.equal(model.id, 'gpt-6.1-sol');
      assert.equal(opts?.reasoning, 'max');
      const body = (await opts?.onPayload?.(
        { reasoning: { effort: 'low', summary: 'auto' }, service_tier: 'default' },
        model,
      )) as any;
      assert.deepEqual(body.reasoning, { effort: 'max', summary: 'auto' });
      assert.equal(body.service_tier, 'ultrafast');
      assert.equal(body.store, false);
      const stream = createAssistantMessageEventStream();
      const message: any = {
        role: 'assistant',
        api: model.api,
        provider: model.provider,
        model: model.id,
        content: [{ type: 'text', text: 'Summary' }],
        stopReason: 'stop',
        timestamp: Date.now(),
        usage: {
          input: 1,
          output: 1,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 2,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
      };
      stream.push({ type: 'done', reason: 'stop', message });
      return stream;
    },
  });
  await worker(
    { prompt: 'Consolidate notes', complex: true, kind: 'consolidation' } as any,
    context(reservations, charges),
  );
  assert.equal(requests, 1);
  assert.deepEqual(charges, [6 * (5 + 15)]);
  assert.ok(reservations[0].ceilingMicros >= 1500 * 15 * 6);
});

test('unverified speed pricing prevents dispatch, and malformed multipliers are rejected', () => {
  const { speedMultipliers: _unused, ...standardOnly } = pricing;
  const worker = createResearchWorker({
    model: pricing.model,
    pricing: standardOnly,
    speed: 'ultrafast',
  });
  assert.equal(worker.availability!({ complex: false, prompt: 'Hello' } as any).available, false);
  for (const value of [{ ultrafast: 0 }, { ultrafast: 1.5 }, { default: 2 }, []])
    assert.throws(() => parseResearchPricing({ ...pricing, speedMultipliers: value }));
});

test('coordinator parses worker controls and rejects invalid selections', () => {
  const args = ['--socket', '/tmp/c', '--console-socket', '/tmp/d', '--database', '/tmp/db'];
  assert.equal(parseOptions(args).workerSpeed, 'ultrafast');
  assert.equal(parseOptions(args).workerEffort, 'high');
  assert.equal(
    parseOptions([...args, '--worker-effort', 'max', '--worker-speed', 'ultrafast']).workerSpeed,
    'ultrafast',
  );
  assert.throws(() => parseOptions([...args, '--worker-effort', 'none']));
  assert.throws(() => parseOptions([...args, '--worker-speed', 'turbo']));
});

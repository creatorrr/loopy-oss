import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, rm, symlink } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { Store } from '../src/memory/store.js';
import { Retrieval } from '../src/memory/retrieval.js';
import { MediaInbox } from '../src/memory/media.js';
import { Cognition } from '../src/cognition/cognition.js';
import { GeminiEmbeddings, type Embedder } from '../src/memory/embeddings.js';

const NOW = Date.parse('2026-10-27');
const fake: Embedder = {
  space: 'fixture:2:v1',
  dimensions: 2,
  async embed(parts) {
    return parts.some((p) =>
      'text' in p ? /red|warm|scarlet/.test(p.text) : Buffer.from(p.data).toString() === 'red',
    )
      ? [1, 0]
      : [0, 1];
  },
};
async function fixture(
  run: (db: Store, retrieval: Retrieval, c: Cognition, root: string) => Promise<void>,
  embedder: Embedder | undefined = fake,
) {
  const root = await mkdtemp(join(tmpdir(), 'loopy-retrieval-'));
  const db = new Store(join(root, 'state.sqlite'));
  const retrieval = new Retrieval(db, embedder, new MediaInbox(root), () => NOW);
  const c = new Cognition(db, { mode: 'shadow', retrieval });
  try {
    await run(db, retrieval, c, root);
  } finally {
    await c.close();
    await db.close();
    await rm(root, { recursive: true, force: true });
  }
}
async function indexAll(db: Store, r: Retrieval) {
  for (let i = 0; i < 30; i++) {
    if (!(await db.call('embedding_next', { space: fake.space, at: NOW }))) return;
    // Deterministic tick clock; expose the job by clearing only the wall-clock pacing gate.
    (r as any).nextIndex = 0;
    r.tick();
    for (let n = 0; n < 200 && (await r.status()).indexing; n++) await delay(5);
  }
  throw new Error('Index did not drain');
}
async function saveMedia(c: Cognition, root: string, caption = 'selected frame') {
  const file = 'a'.repeat(32) + '.media';
  await writeFile(join(root, file), 'red', { mode: 0o600 });
  return c.command({
    op: 'memory_add',
    text: caption,
    source: 'camera_selection',
    media: [{ file, mimeType: 'image/png', capturedAt: NOW - 1000, frameSequence: 12 }],
  });
}

test('multimodal hybrid recall resolves text to image and image to text in one versioned space', async () =>
  fixture(async (db, r, c, root) => {
    const picture = await saveMedia(c, root);
    const caption = await c.command({
      op: 'memory_add',
      text: 'scarlet object',
      entities: ['vase'],
    });
    await c.command({ op: 'memory_add', text: 'blue water' });
    await indexAll(db, r);
    const byText = await r.search({ query: 'warm' });
    assert.equal(byText.coverage.fullyIndexedRecords, 3);
    assert.ok(
      byText.matches.some(
        (m: any) => m.id === picture.id && m.retrieval.representation.startsWith('media:'),
      ),
    );
    const byImage = await r.search({ media_ids: [picture.media[0].id] });
    assert.ok(byImage.matches.some((m: any) => m.id === caption.id));
    assert.ok(byImage.matches.every((m: any) => m.retrieval.confidence.includes('not inferred')));
    assert.equal(byImage.matches.find((m: any) => m.id === picture.id).media[0].frameSequence, 12);
    const linked = await r.search({ links: [caption.id], entities: ['vase'], after: 0 });
    assert.equal(linked.matches[0].id, caption.id);
  }));

test('forget deletes selected bytes, every vector and canonical copy, preserving terminal activity markers', async () =>
  fixture(async (db, r, c, root) => {
    const m = await saveMedia(c, root, 'private red');
    await indexAll(db, r);
    for (const a of [
      { id: 'cancelled', status: 'cancelled', evidence_ids: [m.id], outcome: 'private red' },
      { id: 'settled', status: 'settled', evidence_ids: [], outcome: 'unrelated' },
    ])
      await db.call('activity_journal', {
        value: { ...a, revision: 2, purpose: 'purpose', answer: 'withdrawn' },
      });
    await c.command({ op: 'memory_forget', memory_id: m.id });
    assert.equal(await db.call('media_bytes', { id: m.media[0].id }), null);
    assert.deepEqual(await db.call('list', { kind: 'embedding' }), []);
    assert.equal((await db.call('get', { kind: 'activity', id: 'cancelled' })).status, 'cancelled');
    assert.equal((await db.call('get', { kind: 'activity', id: 'cancelled' })).outcome, null);
    assert.equal((await db.call('get', { kind: 'activity', id: 'settled' })).outcome, 'unrelated');
    assert.deepEqual((await r.search({ query: 'private' })).matches, []);
  }));

test('late index completion cannot resurrect a corrected source; model-space change rebuilds coverage', async () =>
  fixture(async (db, r, c) => {
    const m = await c.command({ op: 'memory_add', text: 'red source' });
    const old = await db.call('embedding_next', { space: 'old-space', at: NOW });
    const result = await c.command({
      op: 'memory_correct',
      memory_id: m.id,
      text: 'blue replacement',
    });
    const committed = await db.call('embedding_commit', {
      id: old.id,
      memoryId: m.id,
      sourceHash: old.sourceHash,
      space: 'old-space',
      view: old.view,
      vector: [1, 0],
      dimensions: 2,
    });
    assert.equal(committed, false);
    await indexAll(db, r);
    const fresh = await db.call('retrieval_search', {
      query: 'replacement',
      space: 'new-space',
      vector: [1, 0],
    });
    assert.equal(fresh.coverage.fullyIndexedRecords, 0);
    assert.equal(fresh.matches[0].id, result.replacement.id);
    assert.equal(fresh.matches[0].retrieval.similarity, undefined);
  }));

test('recall rechecks canonical sources after a provider call; unavailable embeddings preserve lexical recall', async () => {
  let release: (() => void) | undefined;
  const blocked: Embedder = {
    ...fake,
    async embed(_parts, purpose) {
      if (purpose === 'query')
        await new Promise<void>((done) => {
          release = done;
        });
      return [1, 0];
    },
  };
  await fixture(async (db, r, c, root) => {
    const m = await saveMedia(c, root, 'red source');
    await indexAll(db, r);
    const pending = r.search({ query: 'red', media_ids: [m.media[0].id] });
    while (!release) await delay(5);
    await c.command({ op: 'memory_forget', memory_id: m.id });
    release();
    assert.equal((await pending).status, 'cancelled');
    const fallback = new Retrieval(db);
    await c.command({ op: 'memory_add', text: 'retained keyword' });
    const result = await fallback.search({ query: 'keyword' });
    assert.equal(result.semantic.available, false);
    assert.equal(result.matches.length, 1);
    await fallback.close();
  }, blocked);
});

test('selected media references reject escapes and symlinks, and preserve audio/video metadata', async () =>
  fixture(async (_db, r, c, root) => {
    const outside = join(root, 'outside');
    await writeFile(outside, 'private');
    const file = 'b'.repeat(32) + '.media';
    await symlink(outside, join(root, file));
    await assert.rejects(r.prepare([{ file, mimeType: 'image/png', capturedAt: NOW }]));
    await assert.rejects(
      r.prepare([{ file: '../outside', mimeType: 'image/png', capturedAt: NOW }]),
    );
    await rm(join(root, file));
    await writeFile(join(root, file), 'sound', { mode: 0o600 });
    const m = await c.command({
      op: 'memory_add',
      text: 'selected sound',
      media: [
        { file, mimeType: 'audio/wav', durationMs: 2500, clipStartMs: 8000, capturedAt: NOW },
      ],
    });
    assert.equal(m.media[0].kind, 'audio');
    assert.equal(m.media[0].clipStartMs, 8000);
    assert.equal((await r.status()).videoAudio.includes('exclude sound'), true);
  }));

test('closing retrieval aborts even an uncooperative provider without replaying a paid call', async () => {
  let calls = 0;
  const blocked: Embedder = {
    ...fake,
    async embed() {
      calls++;
      return new Promise(() => {});
    },
  };
  await fixture(async (db, r, c) => {
    await c.command({ op: 'memory_add', text: 'red source' });
    while (!calls) await delay(5);
    await Promise.race([
      r.close(),
      delay(1000).then(() => {
        throw new Error('Close blocked');
      }),
    ]);
    assert.equal(calls, 1);
    assert.equal((await db.call('list', { kind: 'embedding' })).length, 0);
  }, blocked);
});

test('recall respects the smaller Live delivery limit while preserving canonical source IDs', async () => {
  const db = new Store(':memory:');
  const r = new Retrieval(db);
  try {
    for (let i = 0; i < 8; i++)
      await db.call('put', {
        kind: 'memory',
        id: `m${i}`,
        value: {
          id: `m${i}`,
          text: 'needle ' + 'long text '.repeat(300) + i,
          revision: 1,
          createdAt: NOW,
          evidenceIds: Array.from({ length: 100 }, (_, n) => 'source-' + n + 'x'.repeat(110)),
        },
      });
    const result = await r.search({ query: 'needle' });
    assert.ok(result.matches.length > 0 && result.truncated);
    assert.ok(Buffer.byteLength(JSON.stringify(result)) < 12000);
    assert.ok(result.matches.every((m: any) => m.id && m.evidence_truncated));
  } finally {
    await r.close();
    await db.close();
  }
});

test('Gemini adapter uses mixed parts, retrieval prefixes, no unsupported taskType and validated normalized dimensions', async () => {
  const requests: any[] = [];
  const transport = (async (_url: any, init: any) => {
    requests.push(JSON.parse(init.body));
    return Response.json({ embedding: { values: [2, ...Array(767).fill(0)] } });
  }) as typeof fetch;
  const model = new GeminiEmbeddings('fixture', transport);
  assert.equal((await model.embed([{ text: 'cue' }], 'query', new AbortController().signal))[0], 1);
  assert.match(requests[0].content.parts[0].text, /^task: search result/);
  await model.embed(
    [{ kind: 'image', mimeType: 'image/png', data: Buffer.from('image') }],
    'document',
    new AbortController().signal,
  );
  assert.equal(requests[1].content.parts[0].inlineData.mimeType, 'image/png');
  assert.equal(requests[0].taskType, undefined);
  const invalid = new GeminiEmbeddings('fixture', (async () =>
    Response.json({ embedding: { values: [1] } })) as typeof fetch);
  await assert.rejects(
    invalid.embed([{ text: 'cue' }], 'query', new AbortController().signal),
    /dimensions/,
  );
});

test('ordinary question wording ranks direct evidence above fragments and summaries', async () =>
  fixture(async (db, _r, c) => {
    const note = await c.command({
      op: 'memory_add',
      text: 'The imaginary boat is called Blueberry.',
      source: 'user_report',
      evidenceIds: ['utterance:1'],
    });
    for (let i = 0; i < 12; i++) {
      await c.command({
        op: 'memory_add',
        text: 'What did I tell you about my boats last time we talked? ' + i,
      });
    }
    await c.command({ op: 'memory_add', text: 'Imaginary boat.', category: 'inference' });
    const search = (query: string) => db.call<any>('retrieval_search', { query });
    const result = await search(
      'What did I tell you about my imaginary boat the last time we talked?',
    );
    assert.equal(result.matches[0].id, note.id);
    assert.deepEqual(result.matches[0].evidenceIds, ['utterance:1']);
    assert.equal(result.matches.length, 2);
    assert.deepEqual((await search('blue')).matches, []);
    assert.equal((await search('ＢＬＵＥＢＥＲＲＹ')).matches[0].id, note.id);
    const clock = await c.command({ op: 'memory_add', text: 'Time and tide' });
    assert.equal((await search('time and tide')).matches[0].id, clock.id);
    await c.command({ op: 'memory_forget', memory_id: note.id });
    assert.deepEqual((await search('blueberry')).matches, []);
  }));

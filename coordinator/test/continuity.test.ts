import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { Store } from '../src/memory/store.js';
import { validateEnvelope } from '../src/protocol/protocol.js';

const source = (cursor: number, extra: Record<string, any> = {}) => ({
  version: 1,
  conversation_id: 'conversation',
  cursor,
  event_id: `source:${cursor}`,
  epoch: 1,
  interaction_id: 'interaction',
  utterance: 'utterance',
  kind: 'transcript_final',
  source_at: cursor,
  received_at: cursor,
  clock_provenance: 'receipt_estimate',
  revision: 1,
  lineage: [],
  payload: { role: 'user', text: `turn ${cursor}` },
  ...extra,
});
const media = {
  id: 'media',
  sha256: 'a'.repeat(64),
  path: 'images/a.png',
  mime_type: 'image/png',
  bytes: 100,
  captured_at: 1,
  model_delivered: true,
};
test('continuity wire schema requires versioned source identity and correlated replies', () => {
  const envelope = {
    version: 1,
    kind: 'continuity',
    id: 'wire',
    boot: 'boot',
    generation: 1,
    sequence: 1,
    payload: { operation: 'append', request_id: 'request', event: source(1) },
  };
  validateEnvelope(envelope);
  assert.throws(() =>
    validateEnvelope({ ...envelope, payload: { ...envelope.payload, event: { cursor: 1 } } }),
  );
  assert.throws(() =>
    validateEnvelope({ ...envelope, payload: { ...envelope.payload, operation: 'arbitrary' } }),
  );
  assert.throws(() =>
    validateEnvelope({ ...envelope, kind: 'continuity_ack', payload: { result: {} } }),
  );
});
async function fixture(fn: (store: Store, path: string) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'loopy-continuity-'));
  const path = join(dir, 'state.db');
  const store = new Store(path);
  try {
    await fn(store, path);
  } finally {
    await store.close();
    await rm(dir, { recursive: true, force: true });
  }
}
test('acknowledgments stop at gaps; retry after durable commit is idempotent across restart', () =>
  fixture(async (store, path) => {
    const second = await store.call('continuity_append', { event: source(2) });
    assert.equal(second.contiguous_cursor, 0);
    assert.equal(second.gap_cursor, 1);
    assert.equal(
      (await store.call('continuity_append', { event: source(1) })).contiguous_cursor,
      2,
    );
    await store.close();
    const reopened = new Store(path);
    try {
      const retry = await reopened.call('continuity_append', { event: source(2) });
      assert.equal(retry.duplicate, true);
      assert.equal(retry.acknowledged_cursor, 2);
      await assert.rejects(
        reopened.call('continuity_append', { event: source(2, { payload: { text: 'conflict' } }) }),
        /conflict/,
      );
      await assert.rejects(
        reopened.call('continuity_append', { event: source(3, { event_id: 'source:2' }) }),
        /conflict/,
      );
    } finally {
      await reopened.close();
    }
  }));
test('source acknowledgment requires referenced media readiness and matching immutable hashes', () =>
  fixture(async (store) => {
    const value = await store.call('continuity_append', { event: source(1, { media }) });
    assert.equal(value.contiguous_cursor, 0);
    assert.equal(value.incomplete, true);
    const ready = await store.call('continuity_media_ready', {
      conversation_id: 'conversation',
      media,
    });
    assert.equal(ready.contiguous_cursor, 1);
    await assert.rejects(
      store.call('continuity_append', {
        event: source(2, { media: { ...media, sha256: 'b'.repeat(64), ready: true } }),
      }),
      /conflict/,
    );
    await assert.rejects(
      store.call('continuity_append', {
        event: source(2, { media: { ...media, path: '../escape' } }),
      }),
      /path/,
    );
  }));
test('immutable artifacts require complete acknowledged sources and current invalidation revision', () =>
  fixture(async (store) => {
    const block = {
      version: 1,
      id: 'block',
      conversation_id: 'conversation',
      cursor: 1,
      invalidation_revision: 0,
      source_ids: ['source:1'],
      text: 'turn 1',
    };
    await assert.rejects(store.call('continuity_block', { block }), /Unacknowledged/);
    await store.call('continuity_append', { event: source(1) });
    await store.call('continuity_block', { block });
    await store.call('continuity_block', { block });
    await assert.rejects(
      store.call('continuity_block', { block: { ...block, text: 'mutated' } }),
      /conflict/,
    );
    await store.call('continuity_manifest', {
      manifest: { ...block, id: 'manifest', source_ids: ['block'] },
    });
    await store.call('continuity_invalidate', {
      conversation_id: 'conversation',
      ids: ['source:1'],
      revision: 1,
    });
    assert.equal(await store.call('get', { kind: 'continuity_block', id: 'block' }), null);
    assert.equal(await store.call('get', { kind: 'continuity_manifest', id: 'manifest' }), null);
    const snapshot = await store.call('continuity_snapshot', { conversation_id: 'conversation' });
    assert.equal(snapshot.contiguous_cursor, 1);
    assert.deepEqual(snapshot.events, []);
    assert.deepEqual(snapshot.excluded, ['source:1']);
    await assert.rejects(
      store.call('continuity_block', { block: { ...block, id: 'new' } }),
      /Stale/,
    );
    await store.call('continuity_append', { event: source(1) });
    assert.equal(await store.call('get', { kind: 'continuity_event', id: 'source:1' }), null);
  }));
test('ordinary forgetting withdraws continuity descendants and prevents source resurrection', () =>
  fixture(async (store) => {
    await store.call('put', { kind: 'evidence', id: 'original', value: { id: 'original' } });
    await store.call('continuity_append', { event: source(1, { lineage: ['original'] }) });
    await store.call('continuity_manifest', {
      manifest: {
        version: 1,
        id: 'manifest',
        conversation_id: 'conversation',
        cursor: 1,
        source_ids: ['source:1'],
      },
    });
    await store.call('forget', { id: 'original', at: 1 });
    assert.equal(await store.call('get', { kind: 'continuity_event', id: 'source:1' }), null);
    assert.equal(await store.call('get', { kind: 'continuity_manifest', id: 'manifest' }), null);
    assert.equal(
      (await store.call('continuity_status', { conversation_id: 'conversation' })).revision,
      1,
    );
    await assert.rejects(
      store.call('continuity_append', { event: source(2, { lineage: ['original'] }) }),
      /Forgotten/,
    );
  }));
test('conversation closure is durable, source pages bounded and provider epochs do not end it', () =>
  fixture(async (store) => {
    await store.call('continuity_append', {
      event: source(1, { payload: { text: 'x'.repeat(30000) } }),
    });
    await store.call('continuity_append', {
      event: source(2, { epoch: 2, payload: { text: 'y'.repeat(30000) } }),
    });
    const page = await store.call('continuity_snapshot', { conversation_id: 'conversation' });
    assert.equal(page.events.length, 1);
    assert.equal(page.done, false);
    const final = await store.call('continuity_snapshot', {
      conversation_id: 'conversation',
      after: page.next_cursor,
    });
    assert.equal(final.done, true);
    await store.call('continuity_end', { conversation_id: 'conversation' });
    await assert.rejects(store.call('continuity_append', { event: source(3) }), /ended/);
    assert.equal(
      (await store.call('continuity_status', { conversation_id: 'conversation' })).ended,
      true,
    );
    await assert.rejects(
      store.call('continuity_append', {
        event: source(1, {
          conversation_id: 'new',
          event_id: 'new:1',
          payload: { text: 'x'.repeat(50000) },
        }),
      }),
      /chunk/,
    );
  }));

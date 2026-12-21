/** Immutable conversation continuity records. All methods run in the SQLite worker. */
import { createHash } from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';

type Value = Record<string, any>;
export function canonical(value: any): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (value && typeof value === 'object')
    return `{${Object.keys(value)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonical(value[key])}`)
      .join(',')}}`;
  return JSON.stringify(value);
}
function digest(value: any) {
  return createHash('sha256').update(canonical(value)).digest('hex');
}
function identifier(value: any, label: string) {
  if (typeof value !== 'string' || !value.length || value.length > 256)
    throw new Error(`Invalid continuity ${label}`);
  return value;
}
function integer(value: any, label: string, minimum = 0) {
  if (!Number.isSafeInteger(value) || value < minimum)
    throw new Error(`Invalid continuity ${label}`);
  return value;
}
function mediaReferences(event: Value): Value[] {
  return event.media ? (Array.isArray(event.media) ? event.media : [event.media]) : [];
}
function validateMedia(media: Value) {
  identifier(media.id, 'media id');
  if (!/^[a-f0-9]{64}$/.test(media.sha256)) throw new Error('Invalid continuity media hash');
  if (
    typeof media.path !== 'string' ||
    media.path.startsWith('/') ||
    media.path.includes('\\') ||
    media.path.split('/').some((p: string) => !p || p === '..' || p === '.')
  )
    throw new Error('Invalid continuity media path');
  integer(media.bytes, 'media size', 1);
  if (!['image/png', 'image/jpeg'].includes(media.mime_type))
    throw new Error('Invalid continuity media type');
}

export function continuityOperations(
  db: DatabaseSync,
  helpers: {
    get(kind: string, id: string): any;
    put(kind: string, id: string, value: any): any;
    invalid(id: string): boolean;
    transaction<T>(fn: () => T): T;
  },
) {
  const { get, put, invalid, transaction } = helpers;
  db.exec(`CREATE TABLE IF NOT EXISTS continuity_sources (
    conversation TEXT NOT NULL,cursor INTEGER NOT NULL,event_id TEXT NOT NULL UNIQUE,
    hash TEXT NOT NULL,ready INTEGER NOT NULL,PRIMARY KEY(conversation,cursor));
    CREATE TABLE IF NOT EXISTS continuity_sessions (
    id TEXT PRIMARY KEY,revision INTEGER NOT NULL DEFAULT 0,ended INTEGER NOT NULL DEFAULT 0,
    acknowledged INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS continuity_media (id TEXT PRIMARY KEY,hash TEXT NOT NULL,data TEXT NOT NULL);`);
  if (
    !(db.prepare('PRAGMA table_info(continuity_sessions)').all() as any[]).some(
      (row) => row.name === 'acknowledged',
    )
  )
    db.exec('ALTER TABLE continuity_sessions ADD COLUMN acknowledged INTEGER NOT NULL DEFAULT 0');
  const session = (id: string) => {
    identifier(id, 'conversation id');
    db.prepare('INSERT OR IGNORE INTO continuity_sessions(id) VALUES(?)').run(id);
    return db.prepare('SELECT * FROM continuity_sessions WHERE id=?').get(id) as any;
  };
  function status(id: string) {
    const state = session(id);
    const rows = db
      .prepare(
        'SELECT cursor,ready FROM continuity_sources WHERE conversation=? AND cursor>? ORDER BY cursor',
      )
      .iterate(id, state.acknowledged);
    let contiguous = state.acknowledged;
    let gap: number | null = null;
    for (const value of rows) {
      const row = value as any;
      if (row.cursor !== contiguous + 1 || !row.ready) {
        gap = contiguous + 1;
        break;
      }
      contiguous = row.cursor;
    }
    if (contiguous !== state.acknowledged)
      db.prepare('UPDATE continuity_sessions SET acknowledged=? WHERE id=?').run(contiguous, id);
    const latest = db
      .prepare(
        'SELECT cursor FROM continuity_sources WHERE conversation=? ORDER BY cursor DESC LIMIT 1',
      )
      .get(id) as any;
    return {
      conversation_id: id,
      contiguous_cursor: contiguous,
      acknowledged_cursor: contiguous,
      revision: state.revision,
      ended: !!state.ended,
      latest_cursor: latest?.cursor ?? 0,
      incomplete: gap !== null,
      gap_cursor: gap,
    };
  }
  function link(parents: string[], child: string) {
    for (const parent of parents) {
      identifier(parent, 'source id');
      if (invalid(parent)) throw new Error('Forgotten continuity source');
      db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(parent, child);
    }
  }
  function append(a: Value) {
    const event = a.event;
    if (!event || event.version !== 1) throw new Error('Invalid continuity version');
    const id = identifier(event.conversation_id, 'conversation id');
    const state = session(id);
    integer(event.cursor, 'cursor', 1);
    identifier(event.event_id, 'event id');
    identifier(event.kind, 'kind');
    integer(event.revision ?? 1, 'revision', 1);
    if (!Array.isArray(event.lineage ?? []) || (event.lineage ?? []).length > 256)
      throw new Error('Invalid continuity lineage');
    const data = canonical(event);
    if (Buffer.byteLength(data) > 48000) throw new Error('Continuity source too large; chunk text');
    const hash = digest(event);
    const old = db
      .prepare('SELECT * FROM continuity_sources WHERE (conversation=? AND cursor=?) OR event_id=?')
      .all(id, event.cursor, event.event_id) as any[];
    if (old.length) {
      if (
        old.length !== 1 ||
        old[0].conversation !== id ||
        old[0].cursor !== event.cursor ||
        old[0].event_id !== event.event_id ||
        old[0].hash !== hash
      )
        throw new Error('Continuity event identity conflict');
      return { ...status(id), duplicate: true, withdrawn: invalid(event.event_id) };
    }
    if (state.ended) throw new Error('Continuity conversation ended');
    // A late host fragment can race a durable correction. Store only the
    // same cursor and identity hash as a normally forgotten source. Retrying
    // can never restore its words, media, or change its identity.
    const parents = (event.lineage ?? []).map((v: unknown) => identifier(v, 'source id'));
    if (
      a.tombstoneIfWithdrawn === true &&
      event.event_id === `${id}:${event.cursor}` &&
      (invalid(event.event_id) || parents.some((parent: string) => invalid(parent)))
    ) {
      db.prepare('INSERT OR IGNORE INTO forgotten VALUES(?,?)').run(event.event_id, Date.now());
      db.prepare('INSERT INTO continuity_sources VALUES(?,?,?,?,1)').run(
        id,
        event.cursor,
        event.event_id,
        hash,
      );
      return { ...status(id), withdrawn: true };
    }
    if (invalid(event.event_id)) throw new Error('Forgotten continuity event');
    let ready = true;
    for (const media of mediaReferences(event)) {
      validateMedia(media);
      if (invalid(media.id)) throw new Error('Forgotten continuity media');
      const previous = db
        .prepare('SELECT hash FROM continuity_media WHERE id=?')
        .get(media.id) as any;
      if (previous && previous.hash !== media.sha256) throw new Error('Continuity media conflict');
      if (media.ready === true)
        db.prepare('INSERT OR IGNORE INTO continuity_media VALUES(?,?,?)').run(
          media.id,
          media.sha256,
          JSON.stringify(media),
        );
      if (media.ready !== true && !previous) ready = false;
      link([media.id], event.event_id);
    }
    link(parents, event.event_id);
    put('continuity_event', event.event_id, event);
    db.prepare('INSERT INTO continuity_sources VALUES(?,?,?,?,?)').run(
      id,
      event.cursor,
      event.event_id,
      hash,
      Number(ready),
    );
    return status(id);
  }
  function artifact(a: Value, kind: 'block' | 'manifest') {
    const value = a[kind] ?? a.value;
    if (!value || value.version !== 1) throw new Error('Invalid continuity artifact version');
    const id = identifier(value.id ?? value.canonical_hash, 'artifact id');
    const conversation = identifier(value.conversation_id, 'conversation id');
    const state = status(conversation);
    if (state.ended || state.incomplete) throw new Error('Continuity source incomplete or ended');
    if (value.invalidation_revision !== undefined && value.invalidation_revision !== state.revision)
      throw new Error('Stale continuity invalidation revision');
    if ((value.cursor ?? value.acknowledged_cursor ?? 0) > state.contiguous_cursor)
      throw new Error('Unacknowledged continuity artifact');
    const parents = value.source_ids ?? value.lineage ?? [];
    if (!Array.isArray(parents) || parents.length > 2048)
      throw new Error('Invalid continuity sources');
    if (Buffer.byteLength(canonical(value)) > 48000)
      throw new Error('Continuity artifact too large');
    const old = get(`continuity_${kind}`, id);
    if (old && canonical(old) !== canonical(value))
      throw new Error('Continuity artifact identity conflict');
    if (invalid(id)) throw new Error('Forgotten continuity artifact');
    for (const parent of parents) {
      const source = get('continuity_event', parent);
      const block = get('continuity_block', parent);
      if (!source && !block) throw new Error('Missing continuity artifact source');
      if ((source ?? block).conversation_id !== conversation)
        throw new Error('Continuity artifact source belongs to another conversation');
      if ((source?.cursor ?? block?.cursor ?? 0) > (value.cursor ?? value.acknowledged_cursor ?? 0))
        throw new Error('Continuity artifact source exceeds cursor');
    }
    link(parents, id);
    put(`continuity_${kind}`, id, value);
    return { ...state, id, hash: digest(value) };
  }
  return {
    continuity_append: (a: Value) => transaction(() => append(a)),
    continuity_status: (a: Value) => status(a.conversation_id),
    continuity_snapshot: (a: Value) => {
      const state = status(a.conversation_id);
      const rows = db
        .prepare(
          'SELECT cursor,event_id FROM continuity_sources WHERE conversation=? AND cursor>? ORDER BY cursor LIMIT ?',
        )
        .all(
          a.conversation_id,
          integer(a.after ?? 0, 'cursor'),
          Math.min(128, integer(a.limit ?? 128, 'limit', 1)),
        ) as any[];
      const events: Value[] = [];
      const excluded: string[] = [];
      let bytes = 0;
      let next = a.after ?? 0;
      for (const row of rows) {
        const value = get('continuity_event', row.event_id);
        if (!value || invalid(row.event_id)) {
          excluded.push(row.event_id);
          next = row.cursor;
          continue;
        }
        const size = Buffer.byteLength(JSON.stringify(value));
        if (bytes + size > 48000) break;
        events.push(value);
        bytes += size;
        next = row.cursor;
      }
      return { ...state, events, excluded, next_cursor: next, done: next >= state.latest_cursor };
    },
    continuity_media_ready: (a: Value) =>
      transaction(() => {
        validateMedia(a.media);
        const previous = db
          .prepare('SELECT hash FROM continuity_media WHERE id=?')
          .get(a.media.id) as any;
        if (invalid(a.media.id) || (previous && previous.hash !== a.media.sha256))
          throw new Error('Continuity media conflict or forgotten');
        db.prepare('INSERT OR IGNORE INTO continuity_media VALUES(?,?,?)').run(
          a.media.id,
          a.media.sha256,
          JSON.stringify(a.media),
        );
        const rows = db
          .prepare('SELECT event_id FROM continuity_sources WHERE conversation=? AND ready=0')
          .all(a.conversation_id) as any[];
        for (const row of rows) {
          const value = get('continuity_event', row.event_id);
          if (
            value &&
            mediaReferences(value).every(
              (m) =>
                !!db
                  .prepare('SELECT 1 FROM continuity_media WHERE id=? AND hash=?')
                  .get(m.id, m.sha256),
            )
          )
            db.prepare('UPDATE continuity_sources SET ready=1 WHERE event_id=?').run(row.event_id);
        }
        return status(a.conversation_id);
      }),
    continuity_block: (a: Value) => transaction(() => artifact(a, 'block')),
    continuity_manifest: (a: Value) => transaction(() => artifact(a, 'manifest')),
    continuity_invalidate: (a: Value) =>
      transaction(() => {
        const state = session(a.conversation_id);
        const revision = integer(a.revision ?? state.revision + 1, 'revision', 1);
        if (revision < state.revision) throw new Error('Stale continuity invalidation');
        db.prepare('UPDATE continuity_sessions SET revision=? WHERE id=?').run(
          revision,
          a.conversation_id,
        );
        for (const id of a.ids ?? []) {
          identifier(id, 'withdrawn source');
          const descendants = db
            .prepare(
              'WITH RECURSIVE d(id) AS (SELECT ? UNION SELECT edges.child FROM edges JOIN d ON edges.parent=d.id) SELECT id FROM d',
            )
            .all(id) as any[];
          for (const row of descendants) {
            db.prepare('INSERT OR IGNORE INTO forgotten VALUES(?,?)').run(row.id, Date.now());
            db.prepare(
              "DELETE FROM objects WHERE id=? AND kind IN ('continuity_event','continuity_block','continuity_manifest')",
            ).run(row.id);
            db.prepare('DELETE FROM continuity_media WHERE id=?').run(row.id);
          }
        }
        return status(a.conversation_id);
      }),
    continuity_end: (a: Value) =>
      transaction(() => {
        session(a.conversation_id);
        db.prepare('UPDATE continuity_sessions SET ended=1 WHERE id=?').run(a.conversation_id);
        return status(a.conversation_id);
      }),
  };
}

import { parentPort, workerData } from 'node:worker_threads';
import { DatabaseSync } from 'node:sqlite';
import { mkdirSync, chmodSync } from 'node:fs';
import { dirname } from 'node:path';
import { randomUUID } from 'node:crypto';
import { memoryOperations } from './memory-index.js';
import { continuityOperations } from './continuity.js';

const path = workerData.path as string;
if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
const db = new DatabaseSync(path);
if (path !== ':memory:') chmodSync(path, 0o600);
db.exec(`PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA busy_timeout=3000; PRAGMA secure_delete=ON;
CREATE TABLE IF NOT EXISTS objects (kind TEXT NOT NULL,id TEXT NOT NULL,data TEXT NOT NULL,PRIMARY KEY(kind,id));
CREATE TABLE IF NOT EXISTS edges (parent TEXT NOT NULL,child TEXT NOT NULL,PRIMARY KEY(parent,child));
CREATE TABLE IF NOT EXISTS forgotten (id TEXT PRIMARY KEY,at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS assets (id TEXT PRIMARY KEY,data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS vectors (id TEXT PRIMARY KEY,data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS reservations (id TEXT PRIMARY KEY,day TEXT NOT NULL,task TEXT NOT NULL,ceiling INTEGER NOT NULL,charged INTEGER NOT NULL,status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT,at INTEGER NOT NULL,data TEXT NOT NULL,bytes INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS events_at ON events(at);
CREATE INDEX IF NOT EXISTS reservations_day ON reservations(day);`);
const get = (kind: string, id: string): any => {
  const row = db.prepare('SELECT data FROM objects WHERE kind=? AND id=?').get(kind, id) as
    { data: string } | undefined;
  return row ? JSON.parse(row.data) : null;
};
const list = (kind: string): any[] =>
  (
    db.prepare('SELECT data FROM objects WHERE kind=? ORDER BY rowid').all(kind) as {
      data: string;
    }[]
  ).map((r) => JSON.parse(r.data));
const put = (kind: string, id: string, value: any) =>
  db
    .prepare(
      'INSERT INTO objects VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET data=excluded.data',
    )
    .run(kind, id, JSON.stringify(value));
const invalid = (id: string) => !!db.prepare('SELECT 1 FROM forgotten WHERE id=?').get(id);
function transaction<T>(fn: () => T): T {
  db.exec('BEGIN IMMEDIATE');
  try {
    const value = fn();
    db.exec('COMMIT');
    return value;
  } catch (e) {
    db.exec('ROLLBACK');
    throw e;
  }
}
function lineage(id: string): string[] {
  return (
    db
      .prepare(
        `WITH RECURSIVE descendants(id) AS (SELECT ? UNION SELECT edges.child FROM edges JOIN descendants ON edges.parent=descendants.id) SELECT id FROM descendants`,
      )
      .all(id) as { id: string }[]
  ).map((r) => r.id);
}
function writeMemory(value: any, media: any[] = []) {
  const selectedBytes = media.reduce((n, m) => n + m.data.byteLength, 0);
  if (selectedBytes) {
    const used = (
      db.prepare('SELECT COALESCE(SUM(length(data)),0) AS n FROM assets').get() as { n: number }
    ).n;
    if (used + selectedBytes > 512 * 1024 * 1024)
      throw new Error('Selected media store full; forget unused records first');
  }
  if (invalid(value.id) || (value.evidenceIds ?? []).some(invalid))
    throw new Error('Forgotten evidence');
  put('memory', value.id, value);
  for (const parent of value.evidenceIds ?? [])
    db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(parent, value.id);
  for (const part of media) {
    if (invalid(part.metadata.id)) throw new Error('Forgotten media');
    put('media', part.metadata.id, part.metadata);
    db.prepare('INSERT INTO assets VALUES(?,?)').run(part.metadata.id, part.data);
    db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(value.id, part.metadata.id);
  }
  return value;
}
function forget(id: string, at: number, preview = false) {
  // Forget retained raw evidence as well; otherwise consolidation could reconstruct the memory.
  const roots = [id];
  // Older transcripts predate source attribution. Withdraw those uncertain copies
  // conservatively; newly attributed replies follow ordinary dependency edges.
  for (const evidence of list('evidence')) {
    if (evidence.source === 'assistant_generated' && !evidence.evidenceIds?.length)
      roots.push(evidence.id);
  }
  for (const row of db.prepare('SELECT data FROM events').all() as { data: string }[]) {
    const event = JSON.parse(row.data);
    if (
      event.kind === 'assistant_text' &&
      event.evidenceIds?.length === 1 &&
      event.evidenceIds[0] === `observation:${event.id}` &&
      !get('evidence', event.evidenceIds[0])
    )
      roots.push(event.evidenceIds[0]);
  }
  if (get('memory', id)) {
    const ancestors = db
      .prepare(
        `WITH RECURSIVE parents(id) AS (SELECT ? UNION SELECT edges.parent FROM edges JOIN parents ON edges.child=parents.id) SELECT id FROM parents`,
      )
      .all(id) as { id: string }[];
    for (const source of ancestors) if (get('evidence', source.id)) roots.push(source.id);
  }
  const ids = [...new Set(roots.flatMap(lineage))];
  if (preview) return { ids, tasks: [], providerContextStale: true };
  // Source cursors remain as tombstones: removing content must not turn an
  // acknowledged interval into a silent gap or allow a late duplicate to restore it.
  const continuityConversations = new Set<string>();
  for (const id of ids) {
    for (const row of db
      .prepare('SELECT conversation FROM continuity_sources WHERE event_id=?')
      .all(id) as { conversation: string }[])
      continuityConversations.add(row.conversation);
    db.prepare('DELETE FROM continuity_media WHERE id=?').run(id);
  }
  for (const id of continuityConversations)
    db.prepare('UPDATE continuity_sessions SET revision=revision+1 WHERE id=?').run(id);
  const priorTasks = list('task');
  const priorThreads = list('thread');
  const priorActivities = list('activity');
  for (const item of ids) {
    db.prepare('INSERT OR IGNORE INTO forgotten VALUES(?,?)').run(item, at);
    db.prepare('DELETE FROM objects WHERE id=?').run(item);
    db.prepare('DELETE FROM assets WHERE id=?').run(item);
    db.prepare('DELETE FROM vectors WHERE id=?').run(item);
  }
  // Subjects are authored seeds and cannot be edited by worker patches.
  // Retain the interest under a new identity; never copy a withdrawn account or cue.
  for (const thread of priorThreads) {
    if (!ids.includes(thread.id)) continue;
    const fresh = {
      id: 'interest:' + randomUUID(),
      revision: 1,
      subject: thread.subject,
      kind: thread.kind,
      account: 'Earlier source-dependent account withdrawn.',
      resume: 'Reconsider from remaining sources; the earlier details are unavailable.',
      state: 'resting',
      evidenceIds: [],
    };
    put('thread', fresh.id, fresh);
  }
  // Invalidate tasks and erase their input/result, rather than retaining forgotten text in history.
  const tasks: string[] = [];
  for (const task of priorTasks) {
    if ((task.evidenceIds ?? []).some((i: string) => ids.includes(i)) || ids.includes(task.id)) {
      tasks.push(task.id);
      put('task', task.id, {
        id: task.id,
        revision: task.revision + 1,
        cancellationGeneration: task.cancellationGeneration + 1,
        origin: task.origin,
        status: 'forgotten',
        evidenceIds: [],
        prompt: '',
        result: null,
        updatedAt: at,
      });
    }
  }
  // Activity summaries may contain copied result text. Keep only non-content markers.
  for (const activity of priorActivities) {
    if (
      ids.includes(activity.id) ||
      (activity.evidence_ids ?? []).some((i: string) => ids.includes(i))
    ) {
      const terminal = ['settled', 'cancelled', 'superseded'].includes(activity.status);
      put('activity', activity.id, {
        id: activity.id,
        revision: activity.revision + 1,
        purpose: '',
        outcome: null,
        status: terminal ? activity.status : 'cancelled',
        answer: terminal ? activity.answer : 'withdrawn',
        task_ids: [],
        effect_ids: [],
        evidence_ids: [],
        reason: 'source withdrawn',
      });
    }
  }
  // Diagnostic payloads can themselves contain evidence; retain only non-content markers.
  for (const row of db.prepare('SELECT seq,data FROM events').all() as {
    seq: number;
    data: string;
  }[]) {
    const event = JSON.parse(row.data);
    if (
      ids.includes(event.taskId) ||
      tasks.includes(event.taskId) ||
      (event.evidenceIds ?? []).some((i: string) => ids.includes(i))
    ) {
      const data = JSON.stringify({ kind: 'forgotten', seq: row.seq });
      db.prepare('UPDATE events SET data=?,bytes=? WHERE seq=?').run(
        data,
        Buffer.byteLength(data),
        row.seq,
      );
    }
  }
  return { ids, tasks, providerContextStale: true };
}
const operations: Record<string, (a: any) => any> = {
  ...continuityOperations(db, { get, put, invalid, transaction }),
  ...memoryOperations(db, { get, list, put, invalid, transaction }),
  ping: () => ({ ready: true }),
  memory_write: (a) => transaction(() => writeMemory(a.value, a.media)),
  forget_preview: (a) => forget(a.id, 0, true),
  claim_request: (a) =>
    transaction(() => {
      const existing = get('request', a.id);
      if (existing) {
        if (existing.fingerprint !== a.fingerprint) throw new Error('Request ID conflict');
        return { claimed: false, existing };
      }
      const receipt = {
        id: a.id,
        fingerprint: a.fingerprint,
        command: a.command,
        status: 'pending',
        at: a.at,
      };
      put('request', a.id, receipt);
      return { claimed: true, receipt };
    }),
  finish_request: (a) =>
    transaction(() => {
      const old = get('request', a.id);
      if (!old) throw new Error('Unclaimed request');
      if (a.fingerprint !== undefined && a.fingerprint !== old.fingerprint)
        throw new Error('Request ID conflict');
      put('request', a.id, { ...old, status: 'completed', result: a.result });
      return true;
    }),
  get: (a) => get(a.kind, a.id),
  is_forgotten: (a) => invalid(a.id),
  list: (a) =>
    a.limit === undefined
      ? list(a.kind)
      : (
          db
            .prepare('SELECT data FROM objects WHERE kind=? ORDER BY rowid DESC LIMIT ?')
            .all(a.kind, Math.max(1, Math.min(10000, a.limit))) as { data: string }[]
        )
          .map((r) => JSON.parse(r.data))
          .reverse(),
  tasks_active: () =>
    (
      db
        .prepare(
          "SELECT data FROM objects WHERE kind='task' AND json_extract(data,'$.status') IN ('queued','running')",
        )
        .all() as { data: string }[]
    ).map((r) => JSON.parse(r.data)),
  put: (a) =>
    transaction(() => {
      if (invalid(a.id) || (a.value.evidenceIds ?? []).some(invalid))
        throw new Error('Forgotten evidence');
      put(a.kind, a.id, a.value);
      for (const parent of a.value.evidenceIds ?? [])
        db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(parent, a.id);
      return a.value;
    }),
  activity_journal: (a) =>
    transaction(() => {
      const old = get('activity', a.value.id);
      if (old && old.revision >= a.value.revision) return old;
      if (invalid(a.value.id)) return null;
      if ((a.value.evidence_ids ?? []).some(invalid)) return null;
      put('activity', a.value.id, a.value);
      for (const parent of a.value.evidence_ids ?? [])
        db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(parent, a.value.id);
      return a.value;
    }),
  association_seed: (a) =>
    transaction(() => {
      if (get('meta', 'associative_initialized')) return false;
      for (const seed of a.seeds) if (!invalid(seed.id)) put('thread', seed.id, seed);
      put('meta', 'associative_initialized', { ready: true });
      return true;
    }),
  association_commit: (a) =>
    transaction(() => {
      const { task, step } = a;
      const previous = get('association_receipt', task.id);
      if (previous) return previous;
      const current = get('task', task.id);
      const input = task.association;
      const thread = get('thread', input.thread.id);
      if (
        !current ||
        current.status !== 'completed' ||
        current.revision !== task.revision ||
        current.cancellationGeneration !== task.cancellationGeneration ||
        !thread ||
        thread.revision !== input.thread.revision ||
        input.generation !== a.generation ||
        current.evidenceIds.some(invalid)
      )
        return { accepted: false, reason: 'conflict' };
      const progress =
        step.progress === 'development' &&
        (thread.account !== step.account || thread.resume !== step.resume);
      // One direct reference is enough: task -> inputs -> prior thread history.
      // Keep all transitive edges so a later correction still invalidates descendants.
      const evidenceIds = [task.id];
      // The same revision and withdrawal checks govern the private tool.
      // It never becomes an offer, a spoken response or a retrieved memory.
      if (step.feedback) {
        const id = 'feedback:' + task.id;
        put('feedback', id, { id, at: a.at, source: 'loopy', note: step.feedback, evidenceIds });
        db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(task.id, id);
      }
      const revised = {
        ...thread,
        revision: thread.revision + 1,
        account: step.account,
        resume: step.resume,
        kind: step.kind,
        state: step.continuation === 'rest' ? 'resting' : 'active',
        evidenceIds,
      };
      put('thread', thread.id, revised);
      for (const parent of evidenceIds)
        db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(parent, thread.id);
      const old = get('notebook', 'current');
      const notebook = {
        id: 'current',
        revision: (old?.revision ?? 0) + 1,
        threads: [{ id: thread.id, revision: revised.revision }],
        cursor: input.cursor,
        lastStep: task.id,
        evidenceIds: [thread.id],
      };
      put('notebook', 'current', notebook);
      db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(thread.id, 'current');
      if (progress && (step.offer || step.expression)) {
        const id = 'development:' + task.id;
        put('development', id, {
          id,
          revision: 1,
          threadId: thread.id,
          threadRevision: revised.revision,
          text: step.offer ?? '',
          expression: step.expression,
          kind: step.kind,
          status: 'private',
          expiresAt: a.at + 60000,
          evidenceIds: [thread.id],
        });
        db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(thread.id, id);
      }
      const paidCalls = input.paidCalls + (current.paidCalls ?? 1);
      const resting =
        !progress || step.continuation === 'rest' || input.step >= 3 || paidCalls >= 4;
      const pacing = get('meta', 'associative_pacing');
      const backoff = progress ? 1 : Math.min((pacing?.backoff ?? 1) * 2, 16);
      const other = list('thread').find((t) => t.id !== thread.id && t.state !== 'archived');
      put('meta', 'associative_pacing', {
        nextAt: a.at + (resting ? 60000 * backoff : 0),
        paidCalls: resting ? 0 : paidCalls,
        nextThread: resting ? other?.id : thread.id,
        steps: resting ? 0 : input.step + 1,
        backoff,
      });
      const receipt = {
        accepted: true,
        threadId: thread.id,
        revision: revised.revision,
        cursor: input.cursor,
      };
      put('association_receipt', task.id, receipt);
      return receipt;
    }),
  task_update: (a) =>
    transaction(() => {
      const old = get('task', a.id);
      if (
        !old ||
        old.revision !== a.revision ||
        old.cancellationGeneration !== a.cancellationGeneration
      )
        return false;
      if ((old.evidenceIds ?? []).some(invalid)) return false;
      if ((a.patch.evidenceIds ?? []).some(invalid)) return false;
      put('task', a.id, { ...old, ...a.patch });
      for (const parent of a.patch.evidenceIds ?? [])
        db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(parent, a.id);
      return true;
    }),
  forget: (a) => transaction(() => forget(a.id, a.at)),
  correct: (a) =>
    transaction(() => {
      if (!get('memory', a.id)) throw new Error('Memory unavailable');
      const result = forget(a.id, a.at);
      writeMemory(a.value, a.media);
      return { ...result, replacement: a.value };
    }),
  reserve: (a) =>
    transaction(() => {
      if (get('meta', 'budgetFault')) throw new Error('Autonomous pricing fault');
      if (
        !Number.isSafeInteger(a.ceilingMicros) ||
        a.ceilingMicros <= 0 ||
        !Number.isSafeInteger(a.limitMicros) ||
        a.limitMicros <= 0
      )
        throw new Error('Known positive bounded price required');
      const previous = db.prepare('SELECT * FROM reservations WHERE id=?').get(a.id);
      if (previous) throw new Error('Call reservation already exists');
      const used = Number(
        (
          db
            .prepare('SELECT COALESCE(SUM(charged),0) AS used FROM reservations WHERE day=?')
            .get(a.day) as any
        ).used,
      );
      if (used + a.ceilingMicros > a.limitMicros)
        throw new Error('Autonomous daily budget exhausted');
      db.prepare('INSERT INTO reservations VALUES(?,?,?,?,?,?)').run(
        a.id,
        a.day,
        a.task,
        a.ceilingMicros,
        a.ceilingMicros,
        'reserved',
      );
      return {
        id: a.id,
        day: a.day,
        reservedMicros: a.ceilingMicros,
        usedMicros: used + a.ceilingMicros,
      };
    }),
  settle: (a) =>
    transaction(() => {
      const row = db.prepare('SELECT * FROM reservations WHERE id=?').get(a.id) as any;
      if (!row) throw new Error('Missing reservation');
      if (row.status !== 'reserved') return { settled: false };
      // Missing/untrusted usage retains the full reservation, including after a crash.
      if (!Number.isSafeInteger(a.actualMicros) || a.actualMicros < 0) return { settled: false };
      const charge = Math.max(0, a.actualMicros);
      db.prepare('UPDATE reservations SET charged=?,status=? WHERE id=?').run(
        charge,
        charge > row.ceiling ? 'overrun' : 'settled',
        a.id,
      );
      if (charge > row.ceiling)
        put('meta', 'budgetFault', { reason: 'Provider exceeded bounded price', id: a.id });
      return { settled: true, chargedMicros: charge, overrun: charge > row.ceiling };
    }),
  budget: (a) => ({
    day: a.day,
    usedMicros: Number(
      (
        db
          .prepare('SELECT COALESCE(SUM(charged),0) AS used FROM reservations WHERE day=?')
          .get(a.day) as any
      ).used,
    ),
    reservations: db.prepare('SELECT * FROM reservations WHERE day=?').all(a.day),
    fault: get('meta', 'budgetFault'),
  }),
  event: (a) => {
    const data = JSON.stringify(a.event);
    if (Buffer.byteLength(data) > 65536) throw new Error('Event too large');
    return Number(
      db
        .prepare('INSERT INTO events(at,data,bytes) VALUES(?,?,?)')
        .run(a.at, data, Buffer.byteLength(data)).lastInsertRowid,
    );
  },
  events: (a) => {
    const rows = db
      .prepare(
        `SELECT seq,at,data FROM events WHERE seq>? ORDER BY seq ${a.latest ? 'DESC' : 'ASC'} LIMIT ?`,
      )
      .all(a.after ?? 0, Math.min(a.limit ?? 200, 1000));
    if (a.latest) rows.reverse();
    return rows.map((r: any) => ({ seq: r.seq, at: r.at, ...JSON.parse(r.data) }));
  },
  retain: (a) =>
    transaction(() => {
      const cutoff = a.now - (a.days ?? 30) * 86400000;
      db.prepare('DELETE FROM events WHERE at<?').run(cutoff);
      for (const item of list('evidence')) {
        if (
          (item.observedAt ?? item.at) < cutoff &&
          !db.prepare('SELECT 1 FROM edges WHERE parent=?').get(item.id)
        )
          db.prepare("DELETE FROM objects WHERE kind='evidence' AND id=?").run(item.id);
      }
      const maxBytes = a.maxBytes ?? 1073741824;
      db.prepare(
        `DELETE FROM events WHERE seq IN (SELECT seq FROM (SELECT seq,SUM(bytes) OVER(ORDER BY seq DESC) total FROM events) WHERE total>?)`,
      ).run(maxBytes);
      return { retained: Number((db.prepare('SELECT COUNT(*) n FROM events').get() as any).n) };
    }),
  close: () => {
    db.close();
    return true;
  },
};
parentPort!.on('message', ({ id, op, args }) => {
  try {
    if (!operations[op]) throw new Error('Unknown database operation');
    parentPort!.postMessage({ id, result: operations[op](args) });
  } catch (error) {
    parentPort!.postMessage({
      id,
      error: error instanceof Error ? error.message : 'Database operation failed',
    });
  }
});

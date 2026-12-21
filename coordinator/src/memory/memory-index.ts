import { createHash } from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';

export const fingerprint = (value: any) =>
  createHash('sha256').update(JSON.stringify(value)).digest('hex');
type Helpers = {
  get: (kind: string, id: string) => any;
  list: (kind: string) => any[];
  put: (kind: string, id: string, value: any) => unknown;
  invalid: (id: string) => boolean;
  transaction: <T>(fn: () => T) => T;
};

// Ordinary questions share many more words with one another than with the
// answer. Compare complete words and weight the clues by corpus frequency.
const questionWords = new Set(
  'a an the this that these those our my your i you us we it is was were be are and or of to by for in on at from with me about did do does can could would please tell remind remember recall what how when where who which'.split(
    ' ',
  ),
);
function termsIn(text: string): string[] {
  return (
    text
      .normalize('NFKC')
      .toLowerCase()
      .match(/[\p{L}\p{N}]+/gu) ?? []
  );
}
/** Exact search is deliberately small/local and runs only on the SQLite worker. */
export function memoryOperations(db: DatabaseSync, h: Helpers) {
  const { get, list, put, invalid, transaction } = h;
  const memories = () =>
    (
      db
        .prepare("SELECT data FROM objects WHERE kind='memory' ORDER BY rowid DESC LIMIT 10000")
        .all() as { data: string }[]
    ).map((r) => JSON.parse(r.data));
  const views = (memory: any) => ['text', ...(memory.media ?? []).map((m: any) => m.id)];
  const indexId = (space: string, id: string, view: string) =>
    'embedding:' + fingerprint([space, id, view]);
  const current = (entry: any, memory: any) => entry && entry.sourceHash === fingerprint(memory);
  return {
    embedding_next: (a: any) => {
      for (const memory of memories())
        for (const view of views(memory)) {
          const id = indexId(a.space, memory.id, view);
          if (invalid(memory.id) || current(get('embedding', id), memory)) continue;
          const failed = get('index_failure', id);
          if (failed?.sourceHash === fingerprint(memory) && failed.retryAt > a.at) continue;
          return { id, memory, view, sourceHash: fingerprint(memory), space: a.space };
        }
      return null;
    },
    embedding_commit: (a: any) =>
      transaction(() => {
        const memory = get('memory', a.memoryId);
        if (
          !memory ||
          invalid(a.memoryId) ||
          fingerprint(memory) !== a.sourceHash ||
          !views(memory).includes(a.view) ||
          a.id !== indexId(a.space, a.memoryId, a.view)
        )
          return false;
        if (
          !Array.isArray(a.vector) ||
          a.vector.length !== a.dimensions ||
          a.vector.some((v: any) => typeof v !== 'number' || !Number.isFinite(v))
        )
          throw new Error('Invalid index vector');
        const bytes = Buffer.alloc(a.vector.length * 4);
        a.vector.forEach((v: number, i: number) => bytes.writeFloatLE(v, i * 4));
        db.prepare(
          'INSERT INTO vectors VALUES(?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data',
        ).run(a.id, bytes);
        put('embedding', a.id, {
          ...a,
          vector: undefined,
          evidenceIds: [memory.id],
          updatedAt: a.at,
        });
        db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(memory.id, a.id);
        db.prepare("DELETE FROM objects WHERE kind='index_failure' AND id=?").run(a.id);
        return true;
      }),
    embedding_failed: (a: any) => {
      const memory = get('memory', a.memoryId);
      if (!memory || invalid(a.memoryId) || fingerprint(memory) !== a.sourceHash) return false;
      put('index_failure', a.id, { ...a, evidenceIds: [a.memoryId] });
      db.prepare('INSERT OR IGNORE INTO edges VALUES(?,?)').run(a.memoryId, a.id);
      return true;
    },
    media_bytes: (a: any) => {
      if (invalid(a.id) || !get('media', a.id)) return null;
      const row = db.prepare('SELECT data FROM assets WHERE id=?').get(a.id) as
        { data: Uint8Array } | undefined;
      return row?.data ?? null;
    },
    retrieval_search: (a: any) => {
      if ((a.querySources ?? []).some(invalid))
        return {
          matches: [],
          cancelled: true,
          coverage: { scope: 'query source withdrawn', incomplete: true },
        };
      const all = memories().filter((m) => !invalid(m.id));
      const indices = new Map(
        list('embedding')
          .filter((e) => e.space === a.space)
          .map((e) => [e.id, e]),
      );
      const query = (a.query ?? '').replace(
        /\b(?:the )?(?:last|first) time we (?:talked|spoke|chatted)\b/gi,
        '',
      );
      const words = termsIn(query);
      const clues = words.filter((t) => !questionWords.has(t));
      // A short literal search can itself be a stop word (a title or name).
      const terms = [...new Set(clues.length ? clues : words.length === 1 ? words : [])];
      const counts = new Map<string, number>();
      const links = new Set<string>(a.links ?? []);
      const ranked = all
        .filter(
          (m) =>
            (a.after === undefined || (m.observedAt ?? m.createdAt) >= a.after) &&
            (a.before === undefined || (m.observedAt ?? m.createdAt) <= a.before),
        )
        .map((memory) => {
          const body = new Set(terms.length ? termsIn(memory.text) : []);
          const matching = terms.filter((t) => body.has(t));
          for (const term of matching) counts.set(term, (counts.get(term) ?? 0) + 1);
          const linked =
            links.has(memory.id) || memory.evidenceIds?.some((id: string) => links.has(id)) ? 1 : 0;
          const entity = (a.entities ?? []).filter((s: string) =>
            (memory.entities ?? []).includes(s),
          ).length;
          let semantic: number | undefined;
          let matchedView: string | undefined;
          for (const view of views(memory)) {
            const entry = indices.get(indexId(a.space, memory.id, view));
            if (!a.vector || !current(entry, memory) || entry.dimensions !== a.vector.length)
              continue;
            const row = db.prepare('SELECT data FROM vectors WHERE id=?').get(entry.id) as
              { data: Uint8Array } | undefined;
            if (!row || row.data.byteLength !== a.vector.length * 4) continue;
            const bytes = Buffer.from(row.data);
            const score = a.vector.reduce(
              (n: number, v: number, i: number) => n + v * bytes.readFloatLE(i * 4),
              0,
            );
            if (semantic === undefined || score > semantic) {
              semantic = score;
              matchedView = view;
            }
          }
          return {
            memory,
            lexical: 0,
            matching,
            linked,
            entity,
            semantic,
            matchedView,
            relevance: 0,
            routes: [] as string[],
          };
        });
      for (const row of ranked) {
        row.lexical = row.matching.reduce(
          (score, t) => score + Math.log1p(ranked.length / counts.get(t)!),
          0,
        );
        // A consolidation can repeat several reports. Prefer the original
        // source when it explains the same clues.
        if (row.memory.category === 'inference') row.lexical *= 0.8;
      }
      // Fuse ranks, not incompatible raw cosine, word-count and graph scores.
      for (const [route, weight] of [
        ['lexical', 1],
        ['semantic', 1],
        ['linked', 1.5],
        ['entity', 1.2],
      ] as const) {
        const routeRows = ranked
          .filter((r) => (r[route] ?? 0) > 0)
          .sort(
            (a, b) =>
              (b[route] ?? 0) - (a[route] ?? 0) ||
              (route === 'lexical' ? a.memory.text.length - b.memory.text.length : 0),
          );
        routeRows.forEach((r, i) => {
          r.relevance += weight / (60 + i + 1);
          r.routes.push(route);
        });
      }
      if (a.after !== undefined || a.before !== undefined)
        ranked
          .sort(
            (a, b) =>
              (b.memory.observedAt ?? b.memory.createdAt) -
              (a.memory.observedAt ?? a.memory.createdAt),
          )
          .forEach((r, i) => {
            r.relevance += 0.3 / (61 + i);
            r.routes.push('temporal');
          });
      const candidates = ranked
        .filter((r) => r.routes.length)
        .sort((a, b) => b.relevance - a.relevance);
      // Identical saved copies should not consume every slot or imply corroboration.
      const seen = new Set<string>();
      const matches = candidates
        .filter((r) => {
          const key = fingerprint([
            r.memory.text,
            (r.memory.media ?? []).map((m: any) => m.sha256),
          ]);
          if (seen.has(key)) return false;
          seen.add(key);
          return true;
        })
        .slice(0, 8)
        .map((r) => ({
          ...r.memory,
          text: r.memory.text.slice(0, 1000),
          content_truncated: r.memory.text.length > 1000,
          relevance: r.relevance,
          retrieval: {
            routes: r.routes,
            similarity: r.semantic,
            representation: r.matchedView,
            space: a.vector ? a.space : undefined,
            confidence: 'not inferred from retrieval score',
          },
        }));
      const total = (
        db.prepare("SELECT COUNT(*) AS n FROM objects WHERE kind='memory'").get() as { n: number }
      ).n;
      const indexed = all.filter((m) =>
        views(m).every((v) => current(indices.get(indexId(a.space, m.id, v)), m)),
      ).length;
      return {
        matches,
        coverage: {
          totalRecords: total,
          searchedRecords: all.length,
          fullyIndexedRecords: indexed,
          incomplete: indexed < total || all.length < total,
          scope: 'selected saved records; no match does not deny an event',
        },
        truncated: candidates.length > matches.length,
      };
    },
  };
}

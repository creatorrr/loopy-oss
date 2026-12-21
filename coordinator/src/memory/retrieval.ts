import { randomUUID } from 'node:crypto';
import type { Store } from './store.js';
import { normalize, type Embedder, type EmbeddingPart } from './embeddings.js';
import { MediaInbox, type PreparedMedia } from './media.js';

export class Retrieval {
  private stop = new AbortController();
  private pending = new Set<Promise<unknown>>();
  private indexing = false;
  private calls = 0;
  private nextIndex = 0;
  private lastFailure?: string;
  constructor(
    private db: Store,
    readonly embedder?: Embedder,
    readonly inbox?: MediaInbox,
    private clock = Date.now,
  ) {}
  private async embedded(
    parts: EmbeddingPart[],
    purpose: 'document' | 'query',
    signal?: AbortSignal,
  ) {
    if (!this.embedder || this.stop.signal.aborted) throw new Error('embedding_unavailable');
    if (this.calls >= 2) throw new Error('embedding_busy');
    // Verified 2026-12-20: 8192 input tokens, maximum modality rate $12/M.
    // Reserve a full-window ceiling, including uncertainty. Never report it as an actual bill.
    // https://ai.google.dev/gemini-api/docs/pricing#gemini-embedding-2
    const now = this.clock();
    if (
      now < Date.parse('2026-10-25T18:30:00Z') ||
      (now >= Date.parse('2026-11-26') && now < Date.parse('2026-12-20')) ||
      now >= Date.parse('2027-01-20')
    )
      throw new Error('embedding_pricing_expired');
    const rate = parts.some((p) => !('text' in p) && p.kind === 'video')
      ? 12
      : parts.some((p) => !('text' in p) && p.kind === 'audio')
        ? 6.5
        : parts.some((p) => !('text' in p))
          ? 0.45
          : 0.2;
    const id = 'embedding:' + randomUUID();
    this.calls++;
    const work = (async () => {
      const combined = AbortSignal.any([
        this.stop.signal,
        AbortSignal.timeout(8000),
        ...(signal ? [signal] : []),
      ]);
      combined.throwIfAborted();
      await this.db.call('reserve', {
        id,
        task: id,
        day: new Date(now + 8 * 3600000).toISOString().slice(0, 10),
        ceilingMicros: Math.ceil(8192 * rate),
        limitMicros: 20000000,
      });
      combined.throwIfAborted();
      let onAbort: () => void = () => {};
      const cancelled = new Promise<never>((_, reject) => {
        onAbort = () => reject(new Error('embedding_cancelled_or_timed_out'));
        combined.addEventListener('abort', onAbort, { once: true });
      });
      let vector: number[];
      try {
        vector = await Promise.race([this.embedder!.embed(parts, purpose, combined), cancelled]);
      } finally {
        combined.removeEventListener('abort', onAbort);
      }
      combined.throwIfAborted();
      await this.db.call('settle', { id }); // Unknown usage keeps the conservative charge.
      return normalize(vector, this.embedder!.dimensions);
    })();
    this.pending.add(work);
    try {
      return await work;
    } finally {
      this.calls--;
      this.pending.delete(work);
    }
  }
  private async storedPart(id: string): Promise<EmbeddingPart> {
    const metadata = await this.db.call('get', { kind: 'media', id });
    const data = metadata && (await this.db.call<Uint8Array | null>('media_bytes', { id }));
    if (!data) throw new Error('selected_media_unavailable');
    return { kind: metadata.kind, mimeType: metadata.mimeType, data };
  }
  /** One index job at a time; never await network from a coordinator tick/mutation. */
  tick() {
    if (
      !this.embedder ||
      this.indexing ||
      this.stop.signal.aborted ||
      this.clock() < this.nextIndex
    )
      return;
    this.indexing = true;
    const work = this.indexOne().finally(() => {
      this.indexing = false;
      this.nextIndex = this.clock() + 1000;
      this.pending.delete(work);
    });
    this.pending.add(work);
    void work.catch(() => {});
  }
  private async indexOne() {
    const job = await this.db.call('embedding_next', {
      space: this.embedder!.space,
      at: this.clock(),
    });
    if (!job) return;
    try {
      const part =
        job.view === 'text' ? { text: job.memory.text } : await this.storedPart(job.view);
      const vector = await this.embedded([part], 'document');
      await this.db.call('embedding_commit', {
        id: job.id,
        memoryId: job.memory.id,
        view: job.view,
        sourceHash: job.sourceHash,
        space: job.space,
        dimensions: this.embedder!.dimensions,
        vector,
        at: this.clock(),
      });
      this.lastFailure = undefined;
    } catch (error) {
      this.lastFailure = error instanceof Error ? error.message : 'embedding_failed';
      if (!this.stop.signal.aborted)
        await this.db.call('embedding_failed', {
          id: job.id,
          memoryId: job.memory.id,
          sourceHash: job.sourceHash,
          retryAt: this.clock() + 60000,
          reason: this.lastFailure.slice(0, 120),
        });
    }
  }
  async search(
    request: {
      query?: string;
      media_ids?: string[];
      media?: unknown;
      links?: string[];
      entities?: string[];
      after?: number;
      before?: number;
    },
    signal?: AbortSignal,
  ) {
    if (
      (request.query !== undefined &&
        (typeof request.query !== 'string' || request.query.length > 512)) ||
      (request.media_ids !== undefined &&
        (!Array.isArray(request.media_ids) ||
          request.media_ids.length > 4 ||
          request.media_ids.some((id) => typeof id !== 'string' || id.length > 128)))
    )
      throw new Error('Invalid retrieval query');
    for (const key of ['links', 'entities'] as const)
      if (
        request[key] !== undefined &&
        (!Array.isArray(request[key]) ||
          request[key]!.length > 16 ||
          request[key]!.some((v) => typeof v !== 'string' || v.length > 128))
      )
        throw new Error('Invalid retrieval filter');
    for (const key of ['after', 'before'] as const)
      if (request[key] !== undefined && !Number.isFinite(request[key]))
        throw new Error('Invalid retrieval time');
    const selected = request.media === undefined ? [] : await this.prepare(request.media);
    const querySources = request.media_ids ?? [];
    const parts: EmbeddingPart[] = request.query?.trim() ? [{ text: request.query.trim() }] : [];
    for (const id of querySources) parts.push(await this.storedPart(id));
    for (const part of selected)
      parts.push({ kind: part.metadata.kind, mimeType: part.metadata.mimeType, data: part.data });
    if (
      !parts.length &&
      !request.links?.length &&
      !request.entities?.length &&
      request.after === undefined &&
      request.before === undefined
    )
      throw new Error('A retrieval cue is required');
    let vector: number[] | undefined;
    let fallback: string | undefined;
    try {
      if (parts.length) vector = await this.embedded(parts, 'query', signal);
    } catch (error) {
      if (signal?.aborted || this.stop.signal.aborted) throw error;
      fallback = error instanceof Error ? error.message : 'embedding_failed';
    } finally {
      if (selected.length) await this.inbox!.consume(request.media as any);
    }
    const result = await this.db.call('retrieval_search', {
      ...request,
      media: undefined,
      vector,
      space: this.embedder?.space,
      querySources,
    });
    // Fit the Live context envelope as well as the larger IPC envelope. Full
    // lineage remains in SQLite; canonical IDs are sufficient to invalidate it.
    const page: any[] = [];
    for (const match of result.matches) {
      const item = {
        ...match,
        evidenceIds: (match.evidenceIds ?? []).slice(0, 8),
        entities: (match.entities ?? []).slice(0, 8),
        evidence_truncated: (match.evidenceIds?.length ?? 0) > 8,
      };
      if (Buffer.byteLength(JSON.stringify([...page, item])) > 10000) break;
      page.push(item);
    }
    result.truncated ||= page.length < result.matches.length;
    result.matches = page;
    return {
      accepted: true,
      status: result.cancelled
        ? 'cancelled'
        : result.matches.length
          ? 'completed_with_matches'
          : 'completed_no_matches',
      ...result,
      retrievedAt: this.clock(),
      scope: 'Hybrid retrieval over selected saved text and media',
      queryEvidenceIds: querySources,
      semantic: { available: !!vector, reason: fallback, space: this.embedder?.space },
      scoreMeaning: 'rank relevance, not truth or memory confidence',
    };
  }
  async prepare(inputs: unknown): Promise<PreparedMedia[]> {
    if (inputs === undefined) return [];
    if (!this.inbox) throw new Error('Selected media ingestion unavailable');
    return this.inbox.prepare(inputs);
  }
  async status() {
    const result = await this.db.call('retrieval_search', { space: this.embedder?.space });
    return {
      configured: !!this.embedder,
      space: this.embedder?.space,
      supportedModalities: this.embedder ? ['text', 'image', 'audio', 'video'] : ['text'],
      mediaIngestion: !!this.inbox,
      indexing: this.indexing,
      lastFailure: this.lastFailure,
      coverage: result.coverage,
      videoAudio: 'video vectors exclude sound; save audio separately',
    };
  }
  async close() {
    this.stop.abort();
    await Promise.allSettled([...this.pending]);
  }
}

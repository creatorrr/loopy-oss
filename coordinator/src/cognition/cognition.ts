import { randomUUID, createHash } from 'node:crypto';
import type { Store } from '../memory/store.js';
import { Associative, type AssociationInput } from './associative.js';
import { createResearchWorker } from './research-worker.js';
import { Retrieval } from '../memory/retrieval.js';

export type TaskOrigin = 'explicit' | 'autonomous';
export interface CognitionTask {
  id: string;
  revision: number;
  cancellationGeneration: number;
  origin: TaskOrigin;
  prompt: string;
  complex: boolean;
  timeoutMs?: number;
  kind?: 'research' | 'consolidation' | 'association';
  association?: AssociationInput;
  activity_id?: string;
  status: string;
  evidenceIds: string[];
  createdAt: number;
  updatedAt: number;
  result?: ResearchResult | null;
  error?: string;
  agendaId?: string;
  conversation_epoch?: number;
  user_utterance?: string;
}
export interface ResearchResult {
  text: string;
  citations: { url: string; title?: string }[];
  [key: string]: unknown;
}
export interface CallPrice {
  ceilingMicros: number;
  verified: boolean;
  route: string;
}
export interface WorkerContext {
  signal: AbortSignal;
  /** Every nested paid call must enter here before network dispatch. Unknown ceilings reject autonomy. */
  paidCall<T>(
    price: CallPrice | undefined,
    fn: () => Promise<{ value: T; actualMicros?: number }>,
  ): Promise<T>;
  readMemories(query?: string, mediaIds?: string[]): Promise<any[]>;
  retrievalStatus?(): Promise<Record<string, any>>;
  progress(text: string): Promise<void>;
}
export type ResearchWorker = ((
  task: CognitionTask,
  context: WorkerContext,
) => Promise<ResearchResult>) & {
  availability?: (task: CognitionTask) => { available: boolean; reason?: string };
};
export interface CognitionOptions {
  retrieval?: Retrieval;
  worker?: ResearchWorker;
  mode?: 'legacy' | 'shadow' | 'chord';
  clock?: () => number;
  timeoutMs?: number;
  dailyLimitMicros?: number;
}
export function singaporeDay(now: number): string {
  return new Date(now + 8 * 3600000).toISOString().slice(0, 10);
}
const text = (value: unknown, max = 8000): string => {
  if (typeof value !== 'string' || !value.trim() || value.length > max)
    throw new Error('Nonempty bounded text required');
  return value.trim();
};
/** Cognition owns no device handles and can only produce evidence. */
export class Cognition {
  readonly retrieval: Retrieval;
  private store: Store;
  private worker: ResearchWorker;
  private mode: string;
  private clock: () => number;
  private timeoutMs: number;
  private limit: number;
  private active = new Map<
    string,
    { abort: AbortController; done: Promise<void>; revision: number }
  >();
  private chain: Promise<unknown> = Promise.resolve();
  private initialized: Promise<void>;
  private associative: Associative;
  private closed = false;
  constructor(store: Store, options: CognitionOptions = {}) {
    this.store = store;
    this.retrieval = options.retrieval ?? new Retrieval(store);
    this.worker = options.worker ?? createResearchWorker();
    this.mode = options.mode ?? 'legacy';
    this.clock = options.clock ?? Date.now;
    this.timeoutMs = Math.min(options.timeoutMs ?? 120000, 120000);
    this.limit = Math.min(options.dailyLimitMicros ?? 20000000, 20000000);
    this.associative = new Associative(store, this.clock);
    this.initialized = this.initialize();
  }
  private async initialize() {
    await this.store.call('ping');
    // Never replay an uncertain paid request after process loss. Reservations remain charged.
    for (const task of await this.store.call<CognitionTask[]>('list', { kind: 'task' })) {
      if (task.status === 'running')
        await this.store.call('task_update', {
          id: task.id,
          revision: task.revision,
          cancellationGeneration: task.cancellationGeneration,
          patch: {
            status: 'interrupted',
            error: 'Coordinator restarted; retry explicitly',
            updatedAt: this.clock(),
          },
        });
    }
  }
  private serial<T>(fn: () => Promise<T>): Promise<T> {
    const result = this.chain.then(async () => {
      await this.initialized;
      if (this.closed) throw new Error('Cognition closed');
      return fn();
    });
    this.chain = result.catch(() => {});
    return result;
  }
  command(
    request: Record<string, any>,
    origin: TaskOrigin = 'explicit',
    beforeTaskChange?: (task: Readonly<CognitionTask>) => Promise<void>,
  ): Promise<any> {
    return this.serial(async () => {
      const op = request.op ?? request.command ?? request.type;
      const id = request.task_id ?? request.id;
      if (op === 'association_interrupt') {
        for (const task of await this.store.call<CognitionTask[]>('tasks_active')) {
          if (task.kind !== 'association') continue;
          this.active.get(task.id)?.abort.abort();
          await this.store.call('task_update', {
            id: task.id,
            revision: task.revision,
            cancellationGeneration: task.cancellationGeneration,
            patch: { status: 'cancelled', cancellationGeneration: task.cancellationGeneration + 1 },
          });
        }
        await this.store.call('put', {
          kind: 'meta',
          id: 'associative_pacing',
          value: { nextAt: this.clock() + 60000, steps: 0 },
        });
        return { accepted: true };
      }
      if (op === 'task') {
        if (!['explicit', 'autonomous'].includes(origin))
          throw new Error('Invalid trusted task origin');
        const task = await this.addTask(request, origin);
        await this.schedule();
        return { accepted: true, task, id: task.id };
      }
      if (op === 'revise' || op === 'cancel') {
        const task = await this.store.call<CognitionTask | null>('get', {
          kind: 'task',
          id: text(id, 128),
        });
        if (!task) throw new Error('Unknown task');
        if (
          (op === 'revise' || request.expected_revision !== undefined) &&
          (!Number.isSafeInteger(request.expected_revision) || request.expected_revision < 1)
        )
          throw new Error('Invalid expected revision');
        if (request.expected_revision !== undefined && request.expected_revision !== task.revision)
          throw new Error('Stale task revision');
        const prompt = op === 'revise' ? text(request.prompt) : task.prompt;
        // Validate before external invalidation, while holding the same serial lane
        // through the mutation. A rejected request cannot revoke current evidence,
        // and another command cannot make this validated revision stale meanwhile.
        await beforeTaskChange?.(task);
        this.active.get(task.id)?.abort.abort();
        const changed = {
          ...task,
          prompt,
          revision: task.revision + 1,
          cancellationGeneration: task.cancellationGeneration + 1,
          updatedAt: this.clock(),
          status: op === 'cancel' ? 'cancelled' : 'queued',
          result: null,
          error: undefined,
        };
        await this.store.call('put', { kind: 'task', id: task.id, value: changed });
        if (op === 'cancel' && task.agendaId) {
          const item = await this.store.call('get', { kind: 'agenda', id: task.agendaId });
          if (item)
            await this.store.call('put', {
              kind: 'agenda',
              id: item.id,
              value: { ...item, status: 'cancelled' },
            });
        }
        await this.schedule();
        return { accepted: true, task: changed };
      }
      if (op === 'autonomy') {
        if (typeof request.enabled !== 'boolean') throw new Error('enabled must be boolean');
        await this.store.call('put', {
          kind: 'meta',
          id: 'autonomy',
          value: { enabled: request.enabled },
        });
        if (!request.enabled)
          for (const task of await this.store.call<CognitionTask[]>('list', { kind: 'task' })) {
            if (task.origin === 'autonomous' && ['queued', 'running'].includes(task.status)) {
              this.active.get(task.id)?.abort.abort();
              await this.store.call('task_update', {
                id: task.id,
                revision: task.revision,
                cancellationGeneration: task.cancellationGeneration,
                patch: {
                  status: 'cancelled',
                  cancellationGeneration: task.cancellationGeneration + 1,
                  updatedAt: this.clock(),
                },
              });
              if (task.agendaId) {
                const item = await this.store.call('get', { kind: 'agenda', id: task.agendaId });
                if (item)
                  await this.store.call('put', {
                    kind: 'agenda',
                    id: item.id,
                    value: { ...item, status: 'pending', nextAt: this.clock() + 60000 },
                  });
              }
            }
          }
        return { enabled: request.enabled };
      }
      if (op === 'agenda_add') {
        const prompt = text(request.prompt);
        const evidenceIds = this.evidence(request.evidenceIds ?? request.evidence_ids);
        if (!evidenceIds.length) throw new Error('Agenda requires evidence');
        const key = createHash('sha256')
          .update(JSON.stringify([prompt, [...evidenceIds].sort()]))
          .digest('hex');
        const previous = await this.store.call('get', { kind: 'agenda', id: key });
        if (previous) return previous;
        const item = {
          id: key,
          prompt,
          evidenceIds,
          status: 'pending',
          failures: 0,
          nextAt: this.clock(),
          createdAt: this.clock(),
          complex: request.complex === true,
          kind: request.kind === 'consolidation' ? 'consolidation' : 'research',
        };
        await this.store.call('put', { kind: 'agenda', id: key, value: item });
        return item;
      }
      if (op === 'agenda_list') return this.store.call('list', { kind: 'agenda' });
      if (op === 'memory_list') return this.store.call('list', { kind: 'memory' });
      if (op === 'memory_add' || op === 'memory_correct') {
        const category = request.category ?? 'observation';
        if (!['fact', 'observation', 'inference'].includes(category))
          throw new Error('Invalid memory category');
        const media = await this.retrieval.prepare(request.media);
        const entities = request.entities ?? [];
        if (
          !Array.isArray(entities) ||
          entities.length > 16 ||
          entities.some((e: any) => typeof e !== 'string' || e.length > 128)
        )
          throw new Error('Invalid memory entities');
        const memory = {
          id: randomUUID(),
          text: text(request.text),
          category,
          source: text(request.source ?? 'operator', 256),
          evidenceIds: this.evidence(request.evidenceIds ?? request.evidence_ids),
          createdAt: this.clock(),
          observedAt: request.observedAt ?? null,
          revision: 1,
          media: media.map((m) => m.metadata),
          entities,
        };
        if (op === 'memory_add') {
          await this.store.call('memory_write', { value: memory, media });
          await this.retrieval.inbox?.consume(request.media);
          this.retrieval.tick();
          return memory;
        }
        const result = await this.store.call('correct', {
          id: text(request.memory_id ?? request.id, 128),
          at: this.clock(),
          value: memory,
          media,
        });
        await this.retrieval.inbox?.consume(request.media);
        await this.invalidate(result);
        this.retrieval.tick();
        return result;
      }
      if (op === 'memory_forget') {
        const result = await this.store.call('forget', {
          id: text(request.memory_id ?? request.id, 128),
          at: this.clock(),
        });
        await this.invalidate(result);
        return result;
      }
      if (op === 'provider_context_refreshed') {
        // Caller must supply the exact outstanding invalidation revision; old acks do not clear a newer forget.
        const stale = await this.store.call('get', { kind: 'meta', id: 'contextStale' });
        if (stale && stale.revision === request.revision)
          await this.store.call('put', {
            kind: 'meta',
            id: 'contextStale',
            value: { ...stale, stale: false },
          });
        return { accepted: !!stale && stale.revision === request.revision };
      }
      throw new Error('Unknown cognition command');
    });
  }
  private evidence(value: unknown, limit = 100): string[] {
    if (value === undefined) return [];
    if (!Array.isArray(value) || value.length > limit)
      throw new Error('Bounded evidence IDs required');
    return [...new Set(value.map((i) => text(i, 128)))];
  }
  private async invalidate(result: { tasks: string[] }) {
    for (const id of result.tasks) this.active.get(id)?.abort.abort();
    const old = await this.store.call('get', { kind: 'meta', id: 'contextStale' });
    await this.store.call('put', {
      kind: 'meta',
      id: 'contextStale',
      value: { stale: true, revision: (old?.revision ?? 0) + 1 },
    });
  }
  private async addTask(request: Record<string, any>, origin: TaskOrigin): Promise<CognitionTask> {
    const id = request.task_id === undefined ? randomUUID() : text(request.task_id, 128);
    const prompt = text(request.prompt, request.kind === 'association' ? 64000 : 8000);
    const timeoutMs = request.timeout === undefined ? this.timeoutMs : request.timeout * 1000;
    if (
      typeof request.timeout !== 'undefined' &&
      (typeof request.timeout !== 'number' ||
        !Number.isFinite(timeoutMs) ||
        timeoutMs < 1000 ||
        timeoutMs > 120000)
    )
      throw new Error('Invalid task timeout');
    const previous = await this.store.call<CognitionTask | null>('get', { kind: 'task', id });
    if (previous) {
      if (previous.prompt !== prompt || previous.origin !== origin)
        throw new Error('Task ID conflict');
      return previous;
    }
    const tasks = await this.store.call<CognitionTask[]>('list', { kind: 'task' });
    if (tasks.filter((t) => ['queued', 'running'].includes(t.status)).length >= 128)
      throw new Error('Task queue full');
    const task: CognitionTask = {
      id,
      revision: 1,
      cancellationGeneration: 0,
      origin,
      prompt,
      timeoutMs: Math.min(timeoutMs, this.timeoutMs),
      complex: request.complex === true || request.kind === 'consolidation',
      kind:
        request.kind === 'association'
          ? 'association'
          : request.kind === 'consolidation'
            ? 'consolidation'
            : 'research',
      association: request.association,
      activity_id: request.activity_id,
      status: 'queued',
      evidenceIds: this.evidence(
        request.evidenceIds ?? request.evidence_ids,
        request.kind === 'association' ? 256 : 100,
      ),
      createdAt: this.clock(),
      updatedAt: this.clock(),
      agendaId: request.agendaId,
      conversation_epoch: Number.isSafeInteger(request.conversation_epoch)
        ? request.conversation_epoch
        : undefined,
      user_utterance:
        typeof request.user_utterance === 'string' && request.user_utterance.length <= 256
          ? request.user_utterance
          : undefined,
    };
    await this.store.call('put', { kind: 'task', id, value: task });
    return task;
  }
  async snapshot() {
    await this.initialized;
    const [tasks, memories, agenda, budget, autonomy, stale] = await Promise.all([
      this.store.call('list', { kind: 'task', limit: 200 }),
      this.store.call('list', { kind: 'memory', limit: 100 }),
      this.store.call('list', { kind: 'agenda', limit: 100 }),
      this.store.call('budget', { day: singaporeDay(this.clock()) }),
      this.store.call('get', { kind: 'meta', id: 'autonomy' }),
      this.store.call('get', { kind: 'meta', id: 'contextStale' }),
    ]);
    const [threads, notebook, pacing] = await Promise.all([
      this.store.call('list', { kind: 'thread', limit: 8 }),
      this.store.call('get', { kind: 'notebook', id: 'current' }),
      this.store.call('get', { kind: 'meta', id: 'associative_pacing' }),
    ]);
    const workerAvailability =
      this.mode === 'chord'
        ? (this.worker.availability?.({
            id: 'capability-probe',
            revision: 1,
            cancellationGeneration: 0,
            origin: 'autonomous',
            prompt: 'Develop a saved interest',
            complex: true,
            kind: 'association',
            status: 'proposed',
            evidenceIds: [],
            createdAt: 0,
            updatedAt: 0,
          }) ?? { available: true })
        : { available: false, reason: 'execution_disabled' };
    return {
      retrieval: await this.retrieval.status(),
      workerAvailability,
      threads,
      notebook,
      associative: {
        state: tasks.some((t: CognitionTask) => t.kind === 'association' && t.status === 'running')
          ? 'running'
          : 'resting',
        lastCommittedStep: notebook?.lastStep,
        nextAt: pacing?.nextAt,
        inputScope: 'supplied and saved context only',
      },
      tasks,
      memories,
      agenda,
      budget: { ...budget, limitMicros: this.limit },
      autonomyEnabled: autonomy?.enabled !== false,
      providerContextStale: stale?.stale === true,
      contextRevision: stale?.revision ?? 0,
      mode: this.mode,
    };
  }
  tick(state: {
    asleep: boolean;
    idleMs: number;
    allowAutonomy: boolean;
    situation?: unknown;
  }): Promise<void> {
    return this.serial(async () => {
      this.retrieval.tick();
      if (state.asleep || state.idleMs < 60000 || !state.allowAutonomy) {
        for (const task of await this.store.call<CognitionTask[]>('tasks_active')) {
          if (task.kind !== 'association') continue;
          this.active.get(task.id)?.abort.abort();
          await this.store.call('task_update', {
            id: task.id,
            revision: task.revision,
            cancellationGeneration: task.cancellationGeneration,
            patch: { status: 'cancelled', cancellationGeneration: task.cancellationGeneration + 1 },
          });
        }
      }
      if (this.mode === 'chord' && state.allowAutonomy && (state.asleep || state.idleMs >= 60000)) {
        const autonomy = await this.store.call('get', { kind: 'meta', id: 'autonomy' });
        const fault = await this.store.call('get', { kind: 'meta', id: 'budgetFault' });
        const tasks = await this.store.call<CognitionTask[]>('list', { kind: 'task' });
        if (
          autonomy?.enabled !== false &&
          !fault &&
          !tasks.some((t) => t.origin === 'autonomous' && ['running', 'queued'].includes(t.status))
        ) {
          const agenda = await this.store.call<any[]>('list', { kind: 'agenda' });
          const next = agenda.find(
            (a) =>
              ['pending', 'retry'].includes(a.status) && a.nextAt <= this.clock() && a.failures < 3,
          );
          if (next) {
            const task = await this.addTask(
              { ...next, agendaId: next.id, task_id: randomUUID() },
              'autonomous',
            );
            await this.store.call('put', {
              kind: 'agenda',
              id: next.id,
              value: { ...next, status: 'running', taskId: task.id },
            });
          }
        }
      }
      if (
        this.mode === 'chord' &&
        state.allowAutonomy &&
        !state.asleep &&
        state.idleMs >= 60000 &&
        state.situation
      ) {
        const autonomy = await this.store.call('get', { kind: 'meta', id: 'autonomy' });
        if (autonomy?.enabled !== false) {
          const tasks = await this.store.call<CognitionTask[]>('list', { kind: 'task' });
          const request = await this.associative.plan(tasks, state.situation);
          if (request) await this.addTask(request, 'autonomous');
        }
      }
      await this.schedule();
      await this.store.call('retain', { now: this.clock() });
    });
  }
  private async schedule() {
    if (this.closed || this.mode !== 'chord') return;
    const queued = (await this.store.call<CognitionTask[]>('tasks_active')).filter(
      (t) => t.status === 'queued',
    );
    queued.sort(
      (a, b) =>
        Number(a.origin === 'autonomous') - Number(b.origin === 'autonomous') ||
        a.createdAt - b.createdAt,
    );
    for (const task of queued) {
      if (this.active.size >= 4) break;
      if (this.active.has(task.id)) continue;
      if (task.origin === 'autonomous') {
        const activeTasks = await this.store.call<CognitionTask[]>('list', { kind: 'task' });
        if (activeTasks.some((t) => this.active.has(t.id) && t.origin === 'autonomous')) continue;
        const autonomy = await this.store.call('get', { kind: 'meta', id: 'autonomy' });
        if (autonomy?.enabled === false) continue;
      }
      if (task.origin === 'autonomous' && this.worker.availability) {
        const route = this.worker.availability(task);
        if (!route.available) {
          await this.store.call('task_update', {
            id: task.id,
            revision: task.revision,
            cancellationGeneration: task.cancellationGeneration,
            patch: { routeBlockedReason: 'pricing_unavailable', updatedAt: this.clock() },
          });
          continue;
        }
      }
      const abort = new AbortController();
      const started = await this.store.call('task_update', {
        id: task.id,
        revision: task.revision,
        cancellationGeneration: task.cancellationGeneration,
        patch: { status: 'running', routeBlockedReason: null, updatedAt: this.clock() },
      });
      if (!started) continue;
      const done = Promise.resolve().then(() => this.run(task, abort));
      this.active.set(task.id, { abort, done, revision: task.revision });
      void done
        .finally(() => {
          if (this.active.get(task.id)?.revision === task.revision) this.active.delete(task.id);
          if (!this.closed) void this.serial(() => this.schedule()).catch(() => {});
        })
        .catch(() => {});
    }
  }
  private async run(task: CognitionTask, abort: AbortController) {
    const timeout = setTimeout(
      () => abort.abort(new Error('Task deadline exceeded')),
      Math.min(task.timeoutMs ?? this.timeoutMs, this.timeoutMs),
    );
    let calls = 0;
    let lastRetrieval: Record<string, any> | undefined;
    const context: WorkerContext = {
      signal: abort.signal,
      paidCall: async (price, fn) => {
        abort.signal.throwIfAborted();
        const current = await this.store.call<CognitionTask | null>('get', {
          kind: 'task',
          id: task.id,
        });
        if (
          !current ||
          current.revision !== task.revision ||
          current.cancellationGeneration !== task.cancellationGeneration ||
          current.status !== 'running'
        )
          throw new Error('Task invalidated');
        const maxCalls = task.kind === 'association' ? 4 - (task.association?.paidCalls ?? 0) : 6;
        if (++calls > maxCalls) throw new Error('Six paid-call limit reached');
        await this.store.call('task_update', {
          id: task.id,
          revision: task.revision,
          cancellationGeneration: task.cancellationGeneration,
          patch: { paidCalls: calls },
        });
        let reservation: string | undefined;
        if (task.origin === 'autonomous') {
          if (
            !price?.verified ||
            !Number.isSafeInteger(price.ceilingMicros) ||
            price.ceilingMicros <= 0
          )
            throw new Error('Autonomous route lacks verified bounded pricing');
          reservation = randomUUID();
          await this.store.call('reserve', {
            id: reservation,
            task: task.id,
            day: singaporeDay(this.clock()),
            ceilingMicros: price.ceilingMicros,
            limitMicros: this.limit,
          });
        }
        abort.signal.throwIfAborted();
        const result = await fn();
        if (reservation) {
          const charged = await this.store.call('settle', {
            id: reservation,
            actualMicros: result.actualMicros,
          });
          if (charged.overrun) throw new Error('Provider exceeded verified price ceiling');
        }
        return result.value;
      },
      retrievalStatus: async () => lastRetrieval ?? this.retrieval.status(),
      readMemories: async (query, mediaIds) => {
        const recalled =
          query || mediaIds?.length
            ? await this.retrieval.search(
                { query, media_ids: mediaIds, links: task.evidenceIds.slice(-16) },
                abort.signal,
              )
            : undefined;
        lastRetrieval = recalled
          ? { coverage: recalled.coverage, semantic: recalled.semantic, status: recalled.status }
          : { scope: 'eight most recent selected records, no semantic lookup' };
        const memories =
          recalled?.matches ?? (await this.store.call<any[]>('list', { kind: 'memory', limit: 8 }));
        const current = await this.store.call<CognitionTask>('get', { kind: 'task', id: task.id });
        if (
          !current ||
          current.revision !== task.revision ||
          current.cancellationGeneration !== task.cancellationGeneration
        )
          throw new Error('Task invalidated');
        const evidenceIds = [
          ...new Set([
            ...current.evidenceIds,
            ...memories.map((m: any) => m.id),
            ...(mediaIds ?? []),
          ]),
        ];
        const accepted = await this.store.call('task_update', {
          id: task.id,
          revision: task.revision,
          cancellationGeneration: task.cancellationGeneration,
          patch: { evidenceIds },
        });
        if (!accepted) throw new Error('Memory invalidated');
        return memories;
      },
      progress: async (value) => {
        await this.store.call('event', {
          at: this.clock(),
          event: {
            kind: 'task_progress',
            taskId: task.id,
            revision: task.revision,
            text: text(value, 1024),
            evidenceIds: task.evidenceIds,
          },
        });
      },
    };
    let status = 'completed';
    let error: string | undefined;
    let result: ResearchResult | null = null;
    try {
      abort.signal.throwIfAborted();
      // Race enforces host liveness even if an injected worker ignores abort. Its paidCall gate remains closed.
      result = await Promise.race([
        this.worker(task, context),
        new Promise<never>((_, reject) => {
          abort.signal.addEventListener(
            'abort',
            () => reject(new Error('Task cancelled or timed out')),
            { once: true },
          );
        }),
      ]);
      abort.signal.throwIfAborted();
      if (!result || typeof result.text !== 'string' || !Array.isArray(result.citations))
        throw new Error('Invalid research result');
      result = {
        text: result.text.slice(0, 8000),
        citations: result.citations
          .slice(0, 20)
          .filter((c) => typeof c.url === 'string' && /^https?:\/\//.test(c.url))
          .map((c) => ({ url: c.url.slice(0, 2048), title: c.title?.slice(0, 256) })),
      };
      if (Buffer.byteLength(JSON.stringify(result)) > 40000)
        result.citations = result.citations.slice(0, 8);
    } catch (e) {
      status = abort.signal.aborted ? 'cancelled' : 'failed';
      const known = [
        'Task cancelled or timed out',
        'Task deadline exceeded',
        'Task invalidated',
        'Memory invalidated',
        'Six paid-call limit reached',
        'Autonomous route lacks verified bounded pricing',
        'Autonomous daily budget exhausted',
        'Autonomous pricing fault',
        'Provider exceeded verified price ceiling',
        'Research credential unavailable',
        'Research prompt too large',
        'Research response too large',
        'Research provider failed',
        'Research returned no text',
        'Synthesis context limit reached',
        'Synthesis failed',
        'Invalid research result',
      ];
      error =
        e instanceof Error && known.includes(e.message) ? e.message : 'Research worker failed';
    } finally {
      clearTimeout(timeout);
    }
    const accepted = await this.store.call('task_update', {
      id: task.id,
      revision: task.revision,
      cancellationGeneration: task.cancellationGeneration,
      // Association results may include a private note for the programmers.
      // Only the validated step below can publish notebook entries and notes.
      patch: {
        status,
        result: task.kind === 'association' ? null : result,
        error,
        updatedAt: this.clock(),
      },
    });
    if (accepted && status !== 'completed' && task.kind === 'association') {
      await this.store.call('put', {
        kind: 'meta',
        id: 'associative_pacing',
        value: { nextAt: this.clock() + 120000, steps: 0 },
      });
    }
    if (accepted && status === 'completed' && task.kind === 'association' && result) {
      await this.associative.commit(task, result.text).catch(async () => {
        await this.store.call('put', {
          kind: 'meta',
          id: 'associative_pacing',
          value: { nextAt: this.clock() + 120000, steps: 0 },
        });
      });
    }
    if (accepted && status === 'completed' && task.kind === 'consolidation' && result) {
      const current = await this.store.call<CognitionTask | null>('get', {
        kind: 'task',
        id: task.id,
      });
      if (
        current &&
        current.revision === task.revision &&
        current.cancellationGeneration === task.cancellationGeneration
      ) {
        const memory = {
          id: randomUUID(),
          text: result.text.slice(0, 8000),
          category: 'inference',
          source: 'consolidation',
          evidenceIds: [...new Set([...current.evidenceIds, task.id])],
          createdAt: this.clock(),
        };
        await this.store
          .call('put', { kind: 'memory', id: memory.id, value: memory })
          .catch(() => {});
      }
    }
    if (accepted && task.agendaId) {
      const agenda = await this.store.call('get', { kind: 'agenda', id: task.agendaId });
      if (agenda) {
        const failures = agenda.failures + (status === 'completed' ? 0 : 1);
        await this.store.call('put', {
          kind: 'agenda',
          id: agenda.id,
          value: {
            ...agenda,
            status: status === 'completed' ? 'completed' : failures >= 3 ? 'failed' : 'retry',
            failures,
            nextAt: this.clock() + 60000 * 2 ** failures,
          },
        });
      }
    }
  }
  async close() {
    await this.chain;
    this.closed = true;
    for (const item of this.active.values()) item.abort.abort();
    await this.retrieval.close();
    await Promise.allSettled([...this.active.values()].map((item) => item.done));
  }
}

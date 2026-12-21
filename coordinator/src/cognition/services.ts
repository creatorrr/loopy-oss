import { createHash, randomUUID } from 'node:crypto';
import { LiveFeed } from '../operator/live-feed.js';
import {
  createFacetHost,
  defineFacet,
  defineService,
  replicatedState,
  type FacetHost,
} from '@earendil-works/chord';
import { BACKGROUND_CONTEXT } from '@earendil-works/chord/context';
import { InteractionPolicy, type Mode } from './policy.js';
import type { Cognition, CognitionTask } from './cognition.js';
import type { Store } from '../memory/store.js';
import type { Retrieval } from '../memory/retrieval.js';

type RecordValue = Record<string, any>;
export interface Database {
  call<T = any>(op: string, args?: RecordValue): Promise<T>;
  close(): Promise<void>;
}
export interface CognitionService {
  retrieval?: Retrieval;
  command(
    request: RecordValue,
    trustedOrigin?: 'explicit' | 'autonomous',
    beforeTaskChange?: (task: Readonly<CognitionTask>) => Promise<void>,
  ): Promise<any>;
  snapshot(): Promise<RecordValue>;
  tick(state: {
    asleep: boolean;
    idleMs: number;
    allowAutonomy: boolean;
    situation?: unknown;
  }): Promise<void>;
  close(): Promise<void>;
}
export interface PythonLink {
  request(request: RecordValue): Promise<RecordValue>;
  grant(value: RecordValue): void;
  event?(value: RecordValue): void;
}
const StoreToken = defineService<Database>('loopy.store', { local: true });
const CognitionToken = defineService<CognitionService>('loopy.cognition', { local: true });
const PolicyToken = defineService<InteractionPolicy>('loopy.policy', { local: true });
const ViewsToken = defineService<{ state: ReturnType<typeof replicatedState<RecordValue>> }>(
  'loopy.views',
  { local: true },
);
const READ = new Set([
  'status',
  'timeline',
  'memory',
  'memory_list',
  'memory_recall',
  'agenda',
  'agenda_list',
  'tasks',
  'request_status',
  'activity_history',
]);
const BODY = new Set(['wake', 'sleep', 'interrupt', 'stop', 'full_stop']);
const TASK = new Set(['task', 'revise', 'cancel']);
const MEMORY = new Set(['memory_add', 'memory_correct', 'memory_forget']);
function required(value: unknown, label: string, max = 128): string {
  if (typeof value !== 'string' || !value.trim() || value.length > max)
    throw new Error(`Invalid ${label}`);
  return value;
}
function canonical(value: any): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (value && typeof value === 'object')
    return `{${Object.keys(value)
      .sort()
      .filter((k) => value[k] !== undefined)
      .map((k) => `${JSON.stringify(k)}:${canonical(value[k])}`)
      .join(',')}}`;
  return JSON.stringify(value);
}
function callId(prefix: string, id: string) {
  return `${prefix}:${createHash('sha256').update(id).digest('hex')}`;
}
function accepted(result: RecordValue) {
  if (result.accepted === false || result.ok === false)
    throw new Error('Python rejected context invalidation');
}
function receipt(value: any): RecordValue {
  // The deduplication ledger never retains task prompts or forgotten memory text.
  const task = value?.task;
  return JSON.parse(
    JSON.stringify({
      accepted: value?.accepted ?? true,
      task_id: task?.id ?? value?.id,
      revision: task?.revision ?? value?.revision,
      status: task?.status ?? value?.status,
      enabled: value?.enabled,
      ids: value?.ids?.slice(0, 100),
      tasks: value?.tasks?.slice(0, 100),
      providerContextStale: value?.providerContextStale,
      record: value?.record,
      scope: value?.scope,
      invalidation_pending: value?.invalidation_pending,
    }),
  );
}
function boundedRow(value: any) {
  return Buffer.byteLength(JSON.stringify(value)) > 40000
    ? { ...short(value, 512), truncated: true }
    : value;
}
function short(value: any, textLimit = 512): any {
  if (typeof value === 'string')
    return value.length > textLimit ? `${value.slice(0, textLimit)}…` : value;
  if (Array.isArray(value)) return value.slice(-40).map((v) => short(v, textLimit));
  if (value && typeof value === 'object')
    return Object.fromEntries(
      Object.entries(value)
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => [k, short(v, textLimit)]),
    );
  return value;
}

/** Static Chord graph plus Loopy-owned durable command and event contracts. */
export class CoordinatorServices {
  readonly policy: InteractionPolicy;
  readonly views = replicatedState<RecordValue>({
    runtime: {},
    coordination: { ready: false },
    cognition: {},
    timeline: [],
  });
  private host?: FacetHost;
  private snapshot: RecordValue = {};
  private latestCognition: RecordValue = {};
  readonly feed = new LiveFeed();
  private lastActivity = Date.now();
  private closed = false;
  private mutationChain: Promise<unknown> = Promise.resolve();
  private queued = 0;
  private urgent = new Set<Promise<any>>();
  private deliveries = new Set<Promise<void>>();
  private deliveryStop = new AbortController();
  private refreshing = false;
  private contextNotice = 0;
  constructor(
    private db: Database,
    private cognition: CognitionService,
    private link: PythonLink,
    readonly mode: Mode,
    readonly capabilities: string[],
    private now = Date.now,
  ) {
    this.policy = new InteractionPolicy(mode);
    this.policy.configure(mode, capabilities);
    this.lastActivity = now();
  }
  async start(snapshot: RecordValue) {
    this.snapshot = snapshot;
    this.host = await createFacetHost({
      facets: [
        defineFacet({
          id: 'loopy.storage',
          setup: (env) => {
            env.provide(StoreToken, this.db);
            env.own(() => this.db.close());
          },
        }),
        defineFacet({
          id: 'loopy.cognition',
          setup: (env) => {
            env.use(StoreToken);
            env.provide(CognitionToken, this.cognition);
            env.own(() => this.cognition.close());
          },
        }),
        defineFacet({
          id: 'loopy.policy',
          setup: (env) => {
            env.use(CognitionToken);
            env.provide(PolicyToken, this.policy);
          },
        }),
        defineFacet({
          id: 'loopy.views',
          setup: (env) => {
            env.use(StoreToken);
            env.use(CognitionToken);
            env.use(PolicyToken);
            env.provide(ViewsToken, { state: this.views });
          },
        }),
      ],
    });
    await this.refresh();
    this.link.grant(this.policy.grant());
  }
  private exclusive<T>(run: () => Promise<T>): Promise<T> {
    const result = this.mutationChain.then(run);
    this.mutationChain = result.catch(() => {});
    return result;
  }
  async event(payload: RecordValue) {
    return this.exclusive(() => this.recordEvent(payload));
  }
  async continuity(payload: RecordValue) {
    if (this.closed) throw new Error('Coordinator closed');
    const operation = payload.operation;
    if (
      ![
        'append',
        'status',
        'snapshot',
        'media_ready',
        'block',
        'manifest',
        'invalidate',
        'end',
      ].includes(operation)
    )
      throw new Error('Invalid continuity operation');
    // A memory correction can commit while the host is still draining
    // events that depended on the old memory. Preserve cursor continuity
    // without materializing any of the withdrawn contents.
    return this.exclusive(() =>
      this.db.call(`continuity_${operation}`, {
        ...payload,
        tombstoneIfWithdrawn: operation === 'append',
      }),
    );
  }
  private async recordEvent(payload: RecordValue) {
    if (this.closed) return;
    const event = String(payload.event ?? 'unknown');
    // Record bounded immutable facts; these receipts explicitly do not prove motor motion.
    const observation =
      event === 'observation' && typeof payload.text === 'string' && !!payload.text.trim();
    const evidence = observation
      ? `observation:${required(payload.id ?? randomUUID(), 'observation id')}`
      : undefined;
    if (evidence && (await this.db.call('is_forgotten', { id: evidence }))) return;
    const seen = evidence ? await this.db.call('get', { kind: 'evidence', id: evidence }) : null;
    const evidenceIds = [
      ...(Array.isArray(payload.evidenceIds) ? payload.evidenceIds : []),
      ...(event === 'activity' ? (payload.activity?.evidence_ids ?? []) : []),
      ...(evidence ? [evidence] : []),
    ];
    // In-flight output from a withdrawn provider context must not re-enter history.
    for (const source of evidenceIds)
      if (await this.db.call('is_forgotten', { id: source })) return;
    this.feed.observe(payload);
    if (!seen) await this.db.call('event', { at: this.now(), event: { ...payload, evidenceIds } });
    if (event === 'activity' && payload.activity) {
      await this.db.call('activity_journal', { value: payload.activity });
    }
    if (event === 'observation' && payload.provisional !== true) {
      if (evidence && !seen)
        await this.db.call('put', {
          kind: 'evidence',
          id: evidence,
          value: {
            id: evidence,
            text: payload.text.slice(0, 8000),
            source: payload.kind === 'assistant_text' ? 'assistant_generated' : 'user_report',
            delivery: payload.status ?? 'unknown',
            observedAt: this.now(),
            revision: 1,
            evidenceIds: evidenceIds.filter((id) => id !== evidence),
          },
        });
      if (
        !seen &&
        payload.final !== false &&
        payload.status !== 'truncated' &&
        ['user_text', 'user_transcript', 'input_transcript', 'activity_start'].includes(
          payload.kind,
        )
      ) {
        this.lastActivity = this.now();
        await this.cognition.command({ op: 'association_interrupt' });
      }
    }
    if (event === 'provider_context_refreshed')
      await this.cognition.command({ op: event, revision: payload.revision });
  }
  private async seedConsolidation(memoryId: string) {
    const previous = await this.db.call('get', { kind: 'meta', id: 'consolidation_pending' });
    const pending = [...new Set<string>([...(previous?.ids ?? []), memoryId])];
    const live: string[] = [];
    for (const id of pending) if (await this.db.call('get', { kind: 'memory', id })) live.push(id);
    if (live.length >= 5) {
      await this.cognition.command({
        op: 'agenda_add',
        kind: 'consolidation',
        prompt:
          'Consolidate these saved reported observations. Distinguish facts, uncertainty and contradictions; preserve provenance. Do not infer speaker identity or change persona canon.',
        evidenceIds: live,
        complex: true,
      });
      await this.db.call('put', { kind: 'meta', id: 'consolidation_pending', value: { ids: [] } });
    } else
      await this.db.call('put', {
        kind: 'meta',
        id: 'consolidation_pending',
        value: { ids: live },
      });
  }
  telemetry(topic: string, value: RecordValue) {
    if (topic === 'transcript' || topic.startsWith('transcript:')) {
      this.feed.observe(value);
      if (value.kind === 'user_text' && value.text?.trim()) this.lastActivity = this.now();
    }
    if (topic === 'status') {
      this.snapshot = value;
      this.feed.snapshot(value);
    }
  }
  private async refresh() {
    this.latestCognition = await this.cognition.snapshot();
    this.feed.tasks(this.latestCognition.tasks ?? []);
    const timeline = await this.db.call('events', { latest: true, limit: 80 });
    this.views.replace(BACKGROUND_CONTEXT, {
      runtime: short(this.snapshot, 2048),
      coordination: {
        ready: !this.closed,
        ...this.policy.snapshot(),
        pending_deliveries: this.deliveries.size,
      },
      cognition: short(this.latestCognition),
      timeline: short(timeline.slice(-80)),
    });
    // Views are summaries. Full task/memory pages use explicit bounded read operations.
    if (Buffer.byteLength(JSON.stringify(this.views.value)) > 48000) {
      const compact = short(this.views.value, 192);
      compact.timeline = compact.timeline.slice(-15);
      for (const key of ['tasks', 'memories', 'agenda'])
        if (Array.isArray(compact.cognition[key]))
          compact.cognition[key] = compact.cognition[key].slice(-12);
      compact.coordination.truncated = true;
      if (Buffer.byteLength(JSON.stringify(compact)) > 48000) {
        compact.runtime = Object.fromEntries(
          ['state', 'scope', 'body', 'fault', 'motion_fault', 'health_fault', 'coordination']
            .filter((k) => k in this.snapshot)
            .map((k) => [k, short(this.snapshot[k], 128)]),
        );
        compact.timeline = compact.timeline.slice(-5);
        compact.cognition = short(compact.cognition, 96);
      }
      if (Buffer.byteLength(JSON.stringify(compact)) > 48000) {
        compact.cognition = { truncated: true };
        compact.timeline = [];
      }
      this.views.replace(BACKGROUND_CONTEXT, compact);
    }
  }
  async tick() {
    if (this.closed || this.refreshing) return;
    this.refreshing = true;
    try {
      await this.exclusive(() => this.tickExclusive());
    } finally {
      this.refreshing = false;
    }
  }
  private async tickExclusive() {
    if (this.closed) return;
    {
      const lifecycle = this.snapshot.state ?? this.snapshot.lifecycle ?? '';
      await this.cognition.tick({
        asleep: String(lifecycle).toLowerCase() === 'asleep',
        idleMs: this.now() - this.lastActivity,
        allowAutonomy: this.policy.promoted('autonomy'),
        situation: this.snapshot.situation,
      });
      await this.refresh();
      const context = this.snapshot.coordination;
      if (
        this.latestCognition.providerContextStale &&
        context?.memory_context_stale === false &&
        Number.isSafeInteger(context.memory_context_revision) &&
        context.memory_context_revision === this.latestCognition.contextRevision
      ) {
        // Status is replaceable and periodically refreshed. An exact durable
        // revision repairs a lost event without letting an older ack clear a forget.
        await this.cognition.command({
          op: 'provider_context_refreshed',
          revision: context.memory_context_revision,
        });
        await this.refresh();
      }
      this.link.event?.({
        event: 'cognition_status',
        status: {
          tasks: (this.latestCognition.tasks ?? [])
            .map((t: any) => ({ id: t.id, revision: t.revision, status: t.status }))
            .slice(-40),
          autonomy_enabled: this.latestCognition.autonomyEnabled ?? false,
          provider_context_stale: this.latestCognition.providerContextStale ?? false,
          budget: short(this.latestCognition.budget ?? {}),
          memories: (this.latestCognition.memories ?? [])
            .slice(-8)
            .map((m: any) => ({ ...m, text: m.text?.slice(0, 1000) })),
          threads: (this.latestCognition.threads ?? [])
            .filter((t: any) => t.state !== 'archived')
            .slice(-2),
          notebook: this.latestCognition.notebook ?? {},
          memory_operations: (await this.db.call<any[]>('list', { kind: 'request', limit: 40 }))
            .filter((r) => r.command?.startsWith('memory_'))
            .slice(-8)
            .map((r) => ({
              id: r.id,
              status: r.status === 'pending' ? 'unknown; reconcile request ID' : r.result?.status,
              record: r.result?.record,
              scope: r.result?.scope,
            })),
          associative: this.latestCognition.associative,
          retrieval: this.latestCognition.retrieval,
          worker_availability: this.latestCognition.workerAvailability,
          activities: short(
            (await this.db.call<any[]>('list', { kind: 'activity' }))
              .filter((a) => !['settled', 'cancelled', 'superseded'].includes(a.status))
              .slice(-12),
            512,
          ),
          conversation: (await this.db.call('events', { latest: true, limit: 100 }))
            .filter(
              (e: any) =>
                e.event === 'observation' &&
                !e.provisional &&
                ['user_text', 'assistant_text'].includes(e.kind),
            )
            .slice(-8)
            .map((e: any) => ({
              kind: e.kind,
              evidence_id: e.evidenceIds?.[0],
              text: e.text?.slice(0, 1500),
              at: e.at,
              status: e.status ?? 'unknown',
              delivery:
                e.kind === 'assistant_text' ? 'generated; playback not established' : 'user report',
            })),
        },
      });
      // Poll durable completion state: no dependency on task execution callbacks or volatile queues.
      for (const task of this.latestCognition.tasks ?? []) {
        if (this.deliveries.size >= 4) break;
        if (
          task.kind === 'association' ||
          !['completed', 'failed', 'cancelled', 'interrupted', 'forgotten'].includes(task.status) ||
          (task.status === 'completed' && !task.result)
        )
          continue;
        const key = `${task.id}:${task.revision}`;
        const relevance = await this.db.call('get', { kind: 'task_context', id: key });
        if (!relevance || (await this.db.call('get', { kind: 'delivery', id: key }))) continue;
        const current = await this.db.call('get', { kind: 'task', id: task.id });
        if (!current || current.revision !== task.revision || current.status !== task.status)
          continue;
        // Claim before transport. A lost reply is reconciled, never automatically spoken twice.
        await this.db.call('put', {
          kind: 'delivery',
          id: key,
          value: { id: key, status: 'unknown', evidenceIds: task.evidenceIds ?? [] },
        });
        try {
          // Enqueue under the mutation lane, before a later cancellation's
          // invalidation. Waiting for the transport acknowledgement must not
          // hold that lane or delay cancellation/autonomy pause.
          const response = this.link.request({
            id: callId('result', key),
            command: 'cognition_result',
            task_id: task.id,
            revision: task.revision,
            task_status: task.status,
            text: task.result?.text ?? `Background work ${task.status}; no answer was obtained.`,
            citations: task.result?.citations ?? [],
            conversation_epoch: relevance.conversation_epoch,
            user_utterance: relevance.user_utterance,
            memory_ids: task.evidenceIds ?? [],
            activity_id: task.activity_id,
          });
          const delivery = this.settleDelivery(response, task, key).finally(() =>
            this.deliveries.delete(delivery),
          );
          this.deliveries.add(delivery);
        } catch {
          /* Unknown delivery stays unknown until an operator reconciles it. */
        }
      }
      if (
        this.latestCognition.autonomyEnabled &&
        this.policy.promoted('autonomy') &&
        String(lifecycle).toLowerCase() === 'engaged' &&
        this.now() - this.lastActivity >= 60000 &&
        !this.snapshot.situation?.activities?.some(
          (a: any) => ['active', 'waiting'].includes(a.status) && a.answer === 'pending',
        )
      ) {
        const offer = (await this.db.call<any[]>('list', { kind: 'development' })).find(
          (d) => d.status === 'private' && d.expiresAt > this.now(),
        );
        if (offer) {
          // Claim before sending; ambiguous delivery never repeats a spontaneous opening.
          await this.db.call('put', {
            kind: 'development',
            id: offer.id,
            value: { ...offer, status: 'delivery_unknown' },
          });
          void this.link
            .request({
              id: callId('offer', offer.id),
              command: 'cognitive_offer',
              thread_id: offer.threadId,
              thread_revision: offer.threadRevision,
              text: offer.text,
              kind: offer.kind,
              expression: offer.expression,
            })
            .catch(() => {});
        }
      }
      const stale = this.latestCognition;
      if (stale.providerContextStale && stale.contextRevision > this.contextNotice) {
        this.contextNotice = stale.contextRevision;
        try {
          await this.link.request({
            id: `forget-context:${stale.contextRevision}`,
            command: 'memory_invalidated',
            revision: stale.contextRevision,
          });
        } catch {
          this.contextNotice = 0;
        }
      }
    }
  }
  private async settleDelivery(response: Promise<RecordValue>, task: RecordValue, key: string) {
    let stop!: () => void;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const abandoned = new Promise<null>((resolve) => {
      stop = () => resolve(null);
      this.deliveryStop.signal.addEventListener('abort', stop, { once: true });
      timer = setTimeout(stop, 3500);
      if (this.deliveryStop.signal.aborted) stop();
    });
    try {
      const result = await Promise.race([response, abandoned]);
      if (result === null || this.closed) return;
      await this.exclusive(async () => {
        if (this.closed) return;
        const current = await this.db.call('get', { kind: 'task', id: task.id });
        const claim = await this.db.call('get', { kind: 'delivery', id: key });
        if (
          !current ||
          current.revision !== task.revision ||
          current.cancellationGeneration !== task.cancellationGeneration ||
          current.status !== task.status ||
          claim?.status !== 'unknown'
        )
          return;
        await this.db.call('put', {
          kind: 'delivery',
          id: key,
          value: {
            id: key,
            status: 'returned',
            result: receipt(result),
            evidenceIds: task.evidenceIds ?? [],
          },
        });
      });
    } catch {
      // The claim remains unknown. Never retry or reintroduce retired evidence.
    } finally {
      clearTimeout(timer);
      this.deliveryStop.signal.removeEventListener('abort', stop);
    }
  }
  async command(
    request: RecordValue,
    trustedOrigin: 'explicit' | 'autonomous' = 'explicit',
  ): Promise<any> {
    if (this.closed) throw new Error('Coordinator closed');
    const command = required(request.command, 'command', 64);
    if (READ.has(command)) return this.read(request);
    required(request.id, 'request id');
    if (this.queued >= 32) throw new Error('Command queue full');
    this.queued++;
    const urgent = BODY.has(command);
    const result = urgent
      ? this.mutate(request, trustedOrigin)
      : this.exclusive(() => this.mutate(request, trustedOrigin));
    if (urgent) this.urgent.add(result);
    return result.finally(() => {
      this.queued--;
      this.urgent.delete(result);
    });
  }
  private async read(request: RecordValue) {
    if (request.command === 'activity_history') {
      const all = await this.db.call<any[]>('list', { kind: 'activity' });
      const offset = Math.max(0, Number(request.offset) || 0);
      const limit = Math.min(32, Math.max(1, Number(request.limit) || 32));
      const items = [];
      for (const activity of all.slice(offset, offset + limit)) {
        const terminal = ['settled', 'cancelled', 'superseded'].includes(activity.status);
        const value = terminal
          ? {
              id: activity.id,
              revision: activity.revision,
              status: activity.status,
              answer: activity.answer,
              purpose: '',
            }
          : { ...activity, effect_ids: [] };
        if (Buffer.byteLength(JSON.stringify([...items, value])) > 45000) break;
        items.push(value);
      }
      return {
        items,
        next: offset + items.length,
        done: offset + items.length >= all.length,
        truncated: items.length === 0 && offset < all.length,
      };
    }
    if (request.command === 'memory_recall') {
      if (!this.policy.promoted('memory')) return { accepted: false, status: 'unavailable' };
      if (this.cognition.retrieval) return this.cognition.retrieval.search(request);
      const query = required(request.query, 'query', 512).toLowerCase();
      const words = query.split(/\s+/).filter(Boolean);
      const memories = await this.db.call<any[]>('list', { kind: 'memory' });
      const matches = memories
        .map((m) => ({ ...m, score: words.filter((w) => m.text.toLowerCase().includes(w)).length }))
        .filter((m) => m.score > 0)
        .sort((a, b) => b.score - a.score);
      return {
        accepted: true,
        status: matches.length ? 'completed_with_matches' : 'completed_no_matches',
        matches: matches.slice(0, 8).map((m) => ({
          ...m,
          text: m.text.slice(0, 1000),
          content_truncated: m.text.length > 1000,
        })),
        retrievedAt: this.now(),
        scope: 'keyword search of selected local text records',
        coverage: 'partial; no match does not deny an event',
        truncated: matches.length > 8 || matches.some((m) => m.text.length > 1000),
      };
    }
    if (request.command === 'request_status') {
      const value = await this.db.call('get', {
        kind: 'request',
        id: required(request.request_id, 'request id'),
      });
      return value ? { found: true, ...value } : { found: false };
    }
    if (request.command === 'status') return this.views.value;
    if (request.command === 'timeline') {
      const items = await this.db.call('events', {
        after: Math.max(0, Number(request.after) || 0),
        limit: Math.min(50, Number(request.limit) || 30),
      });
      const page = [];
      for (const raw of items) {
        const item = boundedRow(raw);
        if (Buffer.byteLength(JSON.stringify([...page, item])) > 45000) break;
        page.push(item);
      }
      return { items: page, next: page.at(-1)?.seq ?? request.after ?? 0 };
    }
    const kind = request.command.startsWith('memory')
      ? 'memory'
      : request.command.startsWith('agenda')
        ? 'agenda'
        : 'task';
    const all = await this.db.call('list', { kind });
    const offset = Math.max(0, Number(request.offset) || 0);
    const items = [];
    for (const raw of all.slice(offset, offset + Math.min(20, Number(request.limit) || 20))) {
      const item = boundedRow(raw);
      if (Buffer.byteLength(JSON.stringify([...items, item])) > 45000) break;
      items.push(item);
    }
    return { items, offset, next: offset + items.length, total: all.length };
  }
  private async mutate(request: RecordValue, trustedOrigin: 'explicit' | 'autonomous') {
    const fingerprint = createHash('sha256')
      .update(canonical({ request, trustedOrigin }))
      .digest('hex');
    const claimed = await this.db.call('claim_request', {
      id: request.id,
      fingerprint,
      command: request.command,
      at: this.now(),
    });
    if (!claimed.claimed) {
      if (claimed.existing.fingerprint !== fingerprint) throw new Error('Request ID conflict');
      return { duplicate: true, ...claimed.existing };
    }
    try {
      const command = request.command;
      let result: any;
      if (BODY.has(command))
        result = await this.link.request({
          ...request,
          command: command === 'stop' ? 'full_stop' : command,
          expected_epoch: request.expected_epoch ?? this.snapshot.scope?.epoch,
        });
      else if (command === 'feedback') {
        if (!this.policy.promoted('cognition')) throw new Error('Cognition is not promoted');
        const id = callId('feedback', request.id);
        const note = required(request.note, 'feedback note', 500).trim();
        const evidenceIds = request.evidenceIds ?? [];
        if (
          !Array.isArray(evidenceIds) ||
          evidenceIds.length > 1 ||
          evidenceIds.some((s: unknown) => typeof s !== 'string' || !s.trim() || s.length > 256)
        )
          throw new Error('Invalid feedback evidence');
        await this.db.call('put', {
          kind: 'feedback',
          id,
          value: { id, at: this.now(), source: 'conversation', note, evidenceIds },
        });
        result = { accepted: true, status: 'committed' };
      } else if (TASK.has(command)) {
        if (!this.policy.promoted('cognition')) throw new Error('Cognition is not promoted');
        result = await this.cognition.command(
          { ...request, op: command, prompt: request.prompt ?? request.text },
          trustedOrigin,
          async (task) => {
            // Cognition invokes this only after validating the existing revision
            // and replacement prompt. Its serial lane spans invalidation + mutation;
            // our exclusive lane keeps completion delivery behind both.
            accepted(
              await this.link.request({
                id: callId('invalidate', request.id),
                command: 'cognition_invalidate',
                task_id: task.id,
                revision: task.revision,
                operation: command,
              }),
            );
          },
        );
        const task = result.task;
        if (task && command !== 'cancel')
          await this.db.call('put', {
            kind: 'task_context',
            id: `${task.id}:${task.revision}`,
            value: {
              id: `${task.id}:${task.revision}`,
              conversation_epoch: request.conversation_epoch ?? this.snapshot.scope?.epoch,
              user_utterance: request.user_utterance ?? this.snapshot.coordination?.user_utterance,
              evidenceIds: task.evidenceIds ?? [],
            },
          });
      } else if (MEMORY.has(command)) {
        if (!this.policy.promoted('memory')) throw new Error('Memory is not promoted');
        if (command === 'memory_forget' || command === 'memory_correct') {
          required(request.memory_id, 'memory id');
          if (!(await this.db.call('get', { kind: 'memory', id: request.memory_id })))
            throw new Error('Invalid memory target');
          if (command === 'memory_correct') required(request.text, 'correction', 8000);
          const withdrawal = await this.db.call('forget_preview', { id: request.memory_id });
          await this.refresh();
          accepted(
            await this.link.request({
              id: callId('forget', request.id),
              command: 'memory_invalidated',
              memory_ids: withdrawal.ids,
              complete_lineage: true,
              revision: (this.latestCognition.contextRevision ?? 0) + 1,
            }),
          );
        }
        const mutation = await this.cognition.command({ ...request, op: command });
        if (
          command === 'memory_add' &&
          this.policy.promoted('autonomy') &&
          this.policy.promoted('cognition')
        )
          await this.seedConsolidation(mutation.id);
        result = {
          accepted: true,
          status: 'committed',
          id: mutation.id ?? mutation.replacement?.id,
          revision: mutation.revision ?? 1,
          record: mutation.replacement
            ? { id: mutation.replacement.id, revision: 1 }
            : command === 'memory_add'
              ? { id: mutation.id, revision: mutation.revision ?? 1 }
              : undefined,
          ids: mutation.ids,
          providerContextStale: mutation.providerContextStale,
          invalidation_pending: mutation.providerContextStale === true,
          scope:
            command === 'memory_add'
              ? 'Selected local text and media; persists across normal restart until changed or forgotten'
              : 'Local record, selected media, derived indexes and dependent context; external logs and recordings excluded',
        };
      } else if (['autonomy', 'pause_autonomy', 'resume_autonomy'].includes(command)) {
        if (!this.policy.promoted('autonomy')) throw new Error('Autonomy is not promoted');
        result = await this.cognition.command({
          op: 'autonomy',
          enabled: command === 'autonomy' ? request.enabled : command === 'resume_autonomy',
        });
        if (result.enabled === false) {
          accepted(
            await this.link.request({
              id: callId('autonomy', request.id),
              command: 'autonomy_changed',
              enabled: false,
            }),
          );
          for (const offer of await this.db.call<any[]>('list', { kind: 'development' }))
            await this.db.call('put', {
              kind: 'development',
              id: offer.id,
              value: { ...offer, status: 'withdrawn' },
            });
        }
      } else if (command === 'agenda_add') {
        if (!this.policy.promoted('autonomy')) throw new Error('Autonomy is not promoted');
        result = await this.cognition.command({ ...request, op: command });
      } else throw new Error('Unknown command');
      const saved = receipt(result);
      await this.db.call('finish_request', {
        id: request.id,
        result: { status: 'completed', ...saved },
      });
      await this.refresh();
      return result;
    } catch (error) {
      // No raw provider exception is logged or returned across the operator boundary.
      const reason =
        error instanceof Error &&
        /^(Cognition is not promoted|Memory is not promoted|Autonomy is not promoted|Unknown command|Invalid |Stale task revision|Unknown task|Task ID conflict)/.test(
          error.message,
        )
          ? error.message
          : 'Command failed or outcome unknown; reconcile this request ID';
      await this.db.call('finish_request', {
        id: request.id,
        result: { status: 'failed_or_unknown', error: reason },
      });
      throw new Error(reason);
    }
  }
  async close() {
    if (this.closed) return;
    this.closed = true;
    this.deliveryStop.abort();
    await this.mutationChain;
    await Promise.allSettled([...this.deliveries]);
    await Promise.allSettled([...this.urgent]);
    await this.host?.dispose();
  }
}

// Type checks keep graph adapters aligned with the concrete worker implementations.
const _storeContract: (store: Store) => Database = (store) => store;
const _cognitionContract: (cognition: Cognition) => CognitionService = (cognition) => cognition;
void _storeContract;
void _cognitionContract;

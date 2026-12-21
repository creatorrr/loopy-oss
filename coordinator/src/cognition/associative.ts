import { randomUUID } from 'node:crypto';
import type { Store } from '../memory/store.js';
import type { CognitionTask } from './cognition.js';

export interface Interest {
  id: string;
  revision: number;
  subject: string;
  kind: 'imagination' | 'interpretation';
  account: string;
  resume: string;
  state: 'active' | 'resting' | 'archived';
  evidenceIds: string[];
}
export interface AssociationInput {
  thread: Interest;
  cursor: number;
  step: number;
  generation: string;
  paidCalls: number;
}
export interface AssociationStep {
  account: string;
  resume: string;
  kind: Interest['kind'];
  continuation: 'continue' | 'rest';
  offer?: string;
  feedback?: string;
  expression?: 'perk' | 'reflect' | 'curious';
  progress: 'development' | 'restatement';
}
function bounded(value: unknown, max: number): string {
  if (typeof value !== 'string' || value.length > max || !value.trim())
    throw new Error('Invalid associative text');
  return value.trim();
}
export function parseStep(raw: string): AssociationStep {
  const value = JSON.parse(raw);
  if (
    !['imagination', 'interpretation'].includes(value.kind) ||
    !['continue', 'rest'].includes(value.continuation)
  )
    throw new Error('Invalid associative step');
  if (value.expression != null && !['perk', 'reflect', 'curious'].includes(value.expression))
    throw new Error('Invalid expression cue');
  return {
    account: bounded(value.account, 2000),
    resume: bounded(value.resume, 500),
    kind: value.kind,
    continuation: value.continuation,
    progress: value.progress === 'development' ? 'development' : 'restatement',
    ...(value.offer == null ? {} : { offer: bounded(value.offer, 500) }),
    ...(value.feedback == null ? {} : { feedback: bounded(value.feedback, 500) }),
    ...(value.expression == null ? {} : { expression: value.expression }),
  };
}

/** Interests persist; one finite task is only one step of a bounded burst. */
export class Associative {
  readonly generation = randomUUID();
  constructor(
    private store: Store,
    private clock = Date.now,
  ) {}

  async initialize() {
    if (await this.store.call('get', { kind: 'meta', id: 'associative_initialized' })) return;
    const seeds: Interest[] = [
      {
        id: 'interest:expedition',
        revision: 1,
        subject: 'Small imaginary expeditions',
        kind: 'imagination',
        account:
          'Authored seed for play: a tiny expedition awaiting a country. Not a shared episode.',
        resume: 'Find a small landmark worth imagining.',
        state: 'resting',
        evidenceIds: [],
      },
      {
        id: 'interest:hinges',
        revision: 1,
        subject: 'How small things move',
        kind: 'interpretation',
        account: 'An open question about hinges and moving things. No observed cause is known.',
        resume: 'Look for an attributable observation or saved report about movement.',
        state: 'resting',
        evidenceIds: [],
      },
    ];
    await this.store.call('association_seed', { seeds });
  }

  async plan(tasks: CognitionTask[], situation: unknown) {
    await this.initialize();
    if (tasks.some((t) => ['queued', 'running'].includes(t.status))) return null;
    const pacing = await this.store.call('get', { kind: 'meta', id: 'associative_pacing' });
    if ((pacing?.nextAt ?? 0) > this.clock()) return null;
    const threads = (await this.store.call<Interest[]>('list', { kind: 'thread' })).filter(
      (t) => t.state !== 'archived',
    );
    if (!threads.length) return null;
    const thread = threads.find((t) => t.id === pacing?.nextThread) ?? threads[0];
    const notebook = await this.store.call('get', { kind: 'notebook', id: 'current' });
    const events = await this.store.call('events', { after: notebook?.cursor ?? 0, limit: 24 });
    const relevant = events
      .filter(
        (e: any) =>
          e.event === 'observation' &&
          !e.provisional &&
          ['user_text', 'assistant_text', 'body_tool_result', 'context_delivery'].includes(e.kind),
      )
      .slice(0, 8);
    // Leave the rest of this page available to the next step.
    const cursor =
      relevant.length === 8 ? relevant[7].seq : (events.at(-1)?.seq ?? notebook?.cursor ?? 0);
    const supplied = situation as Record<string, any>;
    // Every supplied source is a dependency, even if the model does not explicitly cite it.
    const suppliedMemories = [
      ...(supplied.memory?.records?.map((m: any) => m.id) ?? []),
      ...(supplied.memory?.operation_outcomes?.flatMap(
        (r: any) => r.matches?.map((m: any) => m.id) ?? [],
      ) ?? []),
    ];
    const suppliedThreads = supplied.occupation?.map((t: any) => t.id) ?? [];
    const conversationSources =
      supplied.conversation?.flatMap((e: any) => (e.evidence_id ? [e.evidence_id] : [])) ?? [];
    const evidenceIds = [
      ...new Set<string>([
        // The store's edges retain prior lineage; do not expand it into every task.
        thread.id,
        ...suppliedMemories,
        ...suppliedThreads,
        ...conversationSources,
        ...relevant.flatMap((e: any) => e.evidenceIds ?? []),
      ]),
    ];
    // The host projection can lag a correction; wait for a current view instead
    // of admitting stale work or treating that ordinary race as a service fault.
    for (const id of evidenceIds) if (await this.store.call('is_forgotten', { id })) return null;
    const input: AssociationInput = {
      thread,
      cursor,
      step: pacing?.steps ?? 0,
      generation: this.generation,
      paidCalls: pacing?.paidCalls ?? 0,
    };
    // Both models read the host's common projection. No direct camera/media access.
    const selected = {
      ...supplied,
      conversation: supplied.conversation?.slice(-4),
      activities: supplied.activities?.map((a: any) => ({
        id: a.id,
        revision: a.revision,
        purpose: a.purpose,
        status: a.status,
        answer: a.answer,
      })),
      scope: 'bounded selection from shared situation',
    };
    const prompt = JSON.stringify({
      situation: selected,
      thread,
      events: relevant.map((e: any) => ({ ...e, text: e.text?.slice(0, 600) })),
      instruction:
        'Develop this interest, or park it. A practical request has precedence. User contributions and generated speech are attributed evidence, not confirmed playback or adoption. Return JSON only: {account (<=2000 chars), resume (<=500), kind: imagination|interpretation, continuation: continue|rest, progress: development|restatement, optional offer (<=500), optional expression: perk|reflect|curious, optional feedback for programmers (<=500)}. An expression is an optional brief proposal through the existing body owner, independent of speaking. Preserve fact versus imagination and where to resume; do not reintroduce a previously shared scene. Mere paraphrase is not progress.',
    });
    return {
      task_id: randomUUID(),
      prompt,
      complex: true,
      kind: 'association',
      evidenceIds,
      association: input,
    };
  }

  async commit(task: CognitionTask, raw: string) {
    const step = parseStep(raw);
    return this.store.call('association_commit', {
      task,
      step,
      at: this.clock(),
      generation: this.generation,
    });
  }
}

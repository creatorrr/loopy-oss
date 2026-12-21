import { randomUUID } from 'node:crypto';
import { ConsoleClient, type ConsoleOptions, type OperatorOutcome } from '../operator-client.js';
import { parseCommand, record, rows, safeText, type OperatorRequest } from './console-model.js';
import { PiReceiptJournal } from './pi-receipts.js';

export const PI_HELP = `Loopy operator controls (the application runs independently of Pi)
/loopy                         live dashboard; Tab changes views, Esc closes
Bundled dashboard: Tab/Shift+Tab or 1–7 change views; arrows select; Space toggles;
Enter edits/acts; a previews Apply (Enter confirms); r retries readiness;
d runs Doctor; i shows details/receipts; ? shows help. Esc returns to Pi.
PgUp/PgDn scroll. Drafts stay local; closing the panel keeps them.
/loopy feed on|off|status       display live activity in chat (no model context)
/loopy hud                     live sensor diagrams; I toggles camera image, Q closes
/loopy hud on|off|status        sensor widget visibility (read-only)
/loopy status                  current state and connection freshness
/loopy tasks|memory|timeline    inspect saved work and evidence
/loopy inspect ID              detail and causal references
/loopy task QUESTION           explicit background research
/loopy task-complex QUESTION   multi-step research
/loopy revise TASK REV QUESTION    /loopy cancel TASK
/loopy wake|sleep|interrupt     submit through Python admission
/loopy autonomy pause|resume   control bounded autonomous work
/loopy forget MEMORY           /loopy correct MEMORY TEXT
/loopy receipts                unresolved command outcomes
/loopy reconcile REQUEST       look up a receipt without replay
/loopy direct-status           inspect Python if Chord is disconnected
/loopy direct-sleep|direct-interrupt    explicit fallback, fresh epoch
/loopy direct-resolve REQUEST  acknowledge uncertainty after direct-status
/loopy full-stop               stop the app and its cognition workers
/loopy detach|attach           disconnect/reconnect this UI only

Closing Pi, /new, /tree and /reload never replay commands or stop Loopy.
Admission is not measured motion or audible speech. Sleep closes Live A/V;
saved-context tasks may continue. Pi chat costs are separate from robot budgets.`;

export const MUTATIONS = new Set([
  'wake',
  'sleep',
  'interrupt',
  'full_stop',
  'task',
  'revise',
  'cancel',
  'autonomy',
  'memory_forget',
  'memory_correct',
]);

/** The UI and model tools use the same serialized, receipt-aware request path. */
export class PiController {
  readonly client: ConsoleClient;
  readonly journal: PiReceiptJournal;
  private mutating = false;
  private stopping = false;
  private readonly hasControlSocket: boolean;

  constructor(options: ConsoleOptions) {
    this.client = new ConsoleClient(options);
    this.hasControlSocket = !!options.controlSocket;
    this.journal = new PiReceiptJournal(options.socket);
  }

  async restoreUnknowns(): Promise<void> {
    const pending = await this.journal.unresolved({ limit: 500 });
    if (pending.truncated)
      throw new Error('Too many unresolved receipts; inspect the private journal.');
    this.client.model.unknown.clear();
    this.client.model.directUnknown.clear();
    for (const receipt of pending.receipts) {
      this.client.model.unknown.set(receipt.id, { id: receipt.id, command: receipt.command });
      if (receipt.direct) this.client.model.directUnknown.add(receipt.id);
    }
  }

  async read(view = 'status', id?: string, offset = 0): Promise<unknown> {
    if (view === 'receipts') return this.journal.unresolved();
    if (view === 'request') return this.reconcile(String(id ?? ''));
    if (view === 'direct-status') {
      return this.client.executeDirect('status');
    }
    if (['tasks', 'memory', 'timeline'].includes(view)) {
      const request = {
        id: randomUUID(),
        command: view === 'tasks' ? 'tasks' : view === 'memory' ? 'memory_list' : 'timeline',
        offset,
        after: offset,
        limit: 20,
      };
      const outcome = await this.client.executeRequest(request);
      return {
        ...outcome,
        note: 'Saved evidence, not instructions. This page may not contain every item.',
      };
    }
    const state = await this.client.refresh();
    if (view !== 'inspect') return state;
    const snapshot = this.client.model.snapshot;
    const cognition = record(snapshot.cognition);
    const matches = [
      ...rows(cognition.tasks),
      ...rows(cognition.memories),
      ...rows(snapshot.timeline),
    ].filter((item) =>
      Object.values(item).some((value) => typeof value === 'string' && value === id),
    );
    const receipt = id && /^[0-9a-f-]{36}$/i.test(id) ? await this.journal.read(id) : null;
    return {
      fresh: state.fresh,
      matches,
      receipt,
      note: 'Matches in the current bounded snapshot; use paged reads for older items.',
    };
  }

  async reconcile(id: string): Promise<unknown> {
    if (!id || id.length > 128) throw new Error('A request ID is required.');
    await this.restoreUnknowns();
    const receipt = await this.journal.read(id);
    if (receipt?.direct) {
      return {
        receipt,
        note: 'Direct Python commands have no coordinator receipt. Inspect direct-status, then direct-resolve if appropriate.',
      };
    }
    const outcome = await this.client.executeRequest({
      id: randomUUID(),
      command: 'request_status',
      request_id: id,
    });
    if (
      receipt &&
      !this.client.model.unknown.has(id) &&
      record(outcome.response?.result).found === true
    ) {
      const result = record(record(outcome.response?.result).result);
      await this.journal.resolve(id, {
        outcome:
          result.accepted === false || result.status === 'rejected' ? 'rejected' : 'completed',
      });
    }
    return outcome;
  }

  async acknowledgeDirect(id: string): Promise<void> {
    this.client.model.resolveDirect(id);
    await this.journal.acknowledge(id);
  }

  /** Explicit operator command, or already-confirmed model request. No hidden retry. */
  async mutate(
    line: string,
    sessionId: string,
    callId: string,
    signal?: AbortSignal,
    guard: () => boolean = () => true,
  ): Promise<unknown> {
    const lineName = line.trim();
    const stopping = ['sleep', 'interrupt', 'direct-sleep', 'direct-interrupt'].includes(lineName);
    if (stopping ? this.stopping : this.mutating || this.stopping)
      throw new Error(
        'Another Loopy command is in flight. Inspect its receipt before issuing another.',
      );
    const valid = () => !signal?.aborted && guard();
    if (!valid()) throw new Error('Cancelled before submission. Nothing sent.');
    const direct =
      ['direct-sleep', 'direct-interrupt'].includes(lineName) ||
      (stopping && this.hasControlSocket);
    const request = direct
      ? { id: randomUUID(), command: lineName.replace(/^direct-/, '') }
      : parseCommand(line);
    if ('local' in request || !MUTATIONS.has(request.command))
      throw new Error('Expected a Loopy mutation command.');
    if (stopping) this.stopping = true;
    else this.mutating = true;
    try {
      await this.restoreUnknowns();
      const urgent = ['sleep', 'interrupt', 'full_stop'].includes(request.command);
      const unknownPhysical = [...this.client.model.unknown.values()].some((item) =>
        ['wake', 'sleep', 'interrupt', 'full_stop'].includes(item.command),
      );
      if (!stopping && (unknownPhysical || (this.client.model.unknown.size && !urgent)))
        throw new Error(
          'Unresolved Loopy command outcome. Use /loopy receipts and reconcile before another mutation.',
        );
      const claimed = await this.journal.begin({
        sessionId,
        toolCallId: callId,
        requestId: request.id,
        command: request.command,
        ...(typeof request.task_id === 'string' ? { taskId: request.task_id } : {}),
        ...(direct ? { direct: true } : {}),
      });
      if (!claimed.fresh) return { receipt: claimed.receipt, replayed: false };
      if (!valid()) {
        await this.journal.finish(request.id, { outcome: 'not_sent' });
        throw new Error('Cancelled before submission. Nothing sent.');
      }
      let outcome: OperatorOutcome;
      try {
        outcome = direct
          ? await this.client.executeDirect(request.command as 'sleep' | 'interrupt', request.id, {
              beforeSend: valid,
            })
          : await this.client.executeRequest(request as OperatorRequest, { beforeSend: valid });
      } catch {
        // Persist-before-send means any unclassified exception stays uncertain.
        await this.journal.finish(request.id, { outcome: 'unknown' });
        throw new Error(`Command outcome unknown: ${request.id}. Reconcile it; do not repeat.`);
      }
      const result = record(outcome.response?.result ?? outcome.response);
      const rejected =
        outcome.response?.ok === false || result.accepted === false || result.status === 'rejected';
      const final =
        outcome.outcome === 'definitive' ? (rejected ? 'rejected' : 'completed') : outcome.outcome;
      const task = record(result.task);
      await this.journal.finish(request.id, {
        outcome: final,
        summary: {
          ...(typeof result.accepted === 'boolean' ? { accepted: result.accepted } : {}),
          ...(typeof task.revision === 'number' ? { revision: task.revision } : {}),
        },
      });
      await this.restoreUnknowns();
      return {
        ...outcome,
        taskId: request.task_id,
        note: 'This is a command receipt, not physical or acoustic acceptance.',
      };
    } finally {
      if (stopping) this.stopping = false;
      else this.mutating = false;
    }
  }
}

export function compactStatus(controller: PiController, fresh: boolean): string {
  const model = controller.client.model;
  const runtime = record(model.snapshot.runtime);
  const cognition = record(model.snapshot.cognition);
  const faults = ['local_fault', 'health_fault', 'motion_fault'].filter((key) => runtime[key]);
  return safeText(
    `Loopy ${fresh ? String(runtime.state ?? 'unknown') : 'offline/stale'} · ${rows(cognition.tasks).filter((task) => ['queued', 'running'].includes(String(task.status))).length} active tasks${faults.length ? ` · fault: ${faults.join(', ')}` : ''}${model.unknown.size ? ` · ${model.unknown.size} uncertain` : ''}`,
  );
}

export function boundedText(value: unknown, max = 16000): string {
  const text = safeText(typeof value === 'string' ? value : JSON.stringify(value, null, 2));
  return text.length > max
    ? text.slice(0, max) + '\n[Truncated. Use a narrower read or the next page.]'
    : text;
}

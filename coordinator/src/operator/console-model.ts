import { randomUUID } from 'node:crypto';

export type JsonRecord = Record<string, unknown>;
export const VIEWS = ['Overview', 'Timeline', 'Tasks', 'Memory'] as const;
export type View = (typeof VIEWS)[number];
export type OperatorRequest = { id: string; command: string } & JsonRecord;
export type LocalAction = {
  local: 'view' | 'inspect' | 'help' | 'quit' | 'direct-resolve';
  value?: string;
};
export type Command = OperatorRequest | LocalAction;
export const HELP = `Tab changes view; PgUp/PgDn scroll; Ctrl+C detaches (app continues).
Commands:
 view overview|timeline|tasks|memory   inspect ID   back   quit
 wake   sleep   interrupt   status   full-stop
 direct-status   direct-sleep   direct-interrupt (explicit Python fallback)
 direct-resolve REQUEST_ID (acknowledge uncertainty after inspecting direct-status)
 task QUESTION   task-complex QUESTION   revise TASK_ID REVISION QUESTION   cancel TASK_ID
 autonomy pause|resume   forget MEMORY_ID   correct MEMORY_ID TEXT
 reconcile REQUEST_ID (read-only lookup; never re-executes a command)
Forgetting removes local memory lineage; recordings/provider retention are separate.`;

export function record(value: unknown): JsonRecord {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as JsonRecord)
    : {};
}
export function rows(value: unknown): JsonRecord[] {
  return Array.isArray(value) ? value.map(record) : Object.values(record(value)).map(record);
}
// Provider/task text is untrusted terminal content. Never allow escape sequences,
// C0/C1 controls or bidi controls into the terminal renderer.
export function safeText(value: unknown): string {
  return String(value ?? '').replace(
    /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/g,
    '',
  );
}
export function pretty(value: unknown): string {
  return safeText(JSON.stringify(value, null, 2) ?? 'unknown');
}

export function parseCommand(raw: string, id = randomUUID()): Command {
  const [name, ...args] = raw.trim().split(/\s+/);
  const text = args.join(' ');
  const request = (command: string, fields: JsonRecord = {}): OperatorRequest => ({
    id,
    command,
    ...fields,
  });
  if (name === 'quit') return { local: 'quit' };
  if (name === 'help' || name === '?') return { local: 'help' };
  if (name === 'back') return { local: 'inspect', value: '' };
  if (name === 'view' && VIEWS.some((v) => v.toLowerCase() === text.toLowerCase()))
    return { local: 'view', value: text };
  if (name === 'inspect' && args.length === 1) return { local: 'inspect', value: text };
  if (name === 'direct-resolve' && args.length === 1)
    return { local: 'direct-resolve', value: text };
  if (['status', 'wake', 'sleep', 'interrupt', 'full-stop'].includes(name) && args.length === 0)
    return request(name.replace('-', '_'));
  if ((name === 'task' || name === 'task-complex') && text)
    return request('task', {
      task_id: randomUUID(),
      prompt: text,
      ...(name === 'task-complex' ? { complex: true } : {}),
    });
  if (name === 'revise' && args.length >= 3 && /^\d+$/.test(args[1])) {
    const revision = Number(args[1]);
    if (Number.isSafeInteger(revision))
      return request('revise', {
        task_id: args[0],
        expected_revision: revision,
        prompt: args.slice(2).join(' '),
      });
  }
  if (name === 'cancel' && args.length === 1) return request('cancel', { task_id: text });
  if (name === 'autonomy' && (text === 'pause' || text === 'resume'))
    return request('autonomy', { enabled: text === 'resume' });
  if (name === 'forget' && args.length === 1) return request('memory_forget', { memory_id: text });
  if (name === 'correct' && args.length >= 2)
    return request('memory_correct', { memory_id: args[0], text: args.slice(1).join(' ') });
  if (name === 'reconcile' && args.length === 1)
    return request('request_status', { request_id: text });
  throw new Error('Invalid command. Type help for syntax.');
}

export class ConsoleModel {
  view: View = 'Overview';
  snapshot: JsonRecord = {};
  connection = 'Connecting';
  receivedAt?: number;
  selected?: string;
  help = false;
  notice = '';
  readonly unknown = new Map<string, OperatorRequest>();
  readonly directUnknown = new Set<string>();
  readonly directAcknowledged = new Map<string, { request: OperatorRequest; epoch: number }>();
  private directInspection?: { ids: Set<string>; at: number; epoch: number };

  update(value: unknown, now = Date.now()): void {
    this.snapshot = record(value);
    this.receivedAt = now;
  }
  nextView(): void {
    this.view = VIEWS[(VIEWS.indexOf(this.view) + 1) % VIEWS.length];
    this.selected = undefined;
    this.help = false;
  }
  local(action: LocalAction): void {
    if (action.local === 'view') {
      this.view = VIEWS.find((v) => v.toLowerCase() === action.value?.toLowerCase()) ?? this.view;
      this.selected = undefined;
      this.help = false;
    }
    if (action.local === 'inspect') {
      this.selected = action.value || undefined;
      this.help = false;
    }
    if (action.local === 'help') this.help = !this.help;
  }
  markUnknown(request: OperatorRequest, direct = false): void {
    this.unknown.set(request.id, request);
    if (direct) {
      this.directUnknown.add(request.id);
      this.directInspection = undefined;
    }
    // Outstanding unknown outcomes are never evicted silently.
    this.notice = direct
      ? `Direct outcome unknown for ${request.id}. Inspect direct-status, then direct-resolve ${request.id} to acknowledge uncertainty without replay.`
      : `Outcome unknown for ${request.id}. Use reconcile ${request.id}; do not repeat with a new ID.`;
  }
  inspectDirectStatus(epoch?: number, now = Date.now()): void {
    this.directInspection =
      epoch === undefined ? undefined : { ids: new Set(this.directUnknown), at: now, epoch };
  }
  resolveDirect(id: string, now = Date.now()): void {
    if (!this.directUnknown.has(id))
      throw new Error('Only an unknown direct Python command can be acknowledged here');
    const inspection = this.directInspection;
    if (!inspection?.ids.has(id) || now - inspection.at > 30_000 || now < inspection.at)
      throw new Error(
        'Inspect a fresh direct-status first (within 30 seconds), then direct-resolve ID',
      );
    const request = this.unknown.get(id)!;
    this.directAcknowledged.set(id, { request, epoch: inspection.epoch });
    this.directUnknown.delete(id);
    this.unknown.delete(id);
    this.notice = `${id}: uncertainty acknowledged after inspecting Python epoch ${inspection.epoch}. Original outcome remains unknown; nothing replayed.`;
  }
  render(now = Date.now()): string {
    const header = `Loopy · ${VIEWS.map((v) => (v === this.view ? `[${v}]` : v)).join('  ')}\n${this.connection} · snapshot ${this.receivedAt === undefined ? 'unavailable' : `${Math.max(0, (now - this.receivedAt) / 1000).toFixed(1)}s old`}\n`;
    const outstanding = this.unknown.size
      ? `\nUnknown command outcomes: ${[...this.unknown.keys()].join(', ')}\n`
      : '';
    const acknowledged = this.directAcknowledged.size
      ? `\nAcknowledged direct uncertainty (original outcomes still unknown): ${[...this.directAcknowledged.keys()].join(', ')}\n`
      : '';
    const unknown = outstanding + acknowledged;
    if (this.help) return safeText(header + HELP + unknown);
    const cognition = record(this.snapshot.cognition);
    const runtime = record(this.snapshot.runtime);
    const coordination = record(this.snapshot.coordination);
    const tasks = rows(cognition.tasks);
    const memories = rows(cognition.memories);
    const timeline = rows(this.snapshot.timeline);
    const list = this.view === 'Tasks' ? tasks : this.view === 'Memory' ? memories : timeline;
    let body: string;
    if (this.selected) {
      const history = [...this.directAcknowledged].map(([id, entry]) => ({
        id,
        ...entry,
        original_outcome: 'unknown',
        operator_acknowledged_uncertainty: true,
      }));
      const matches = [...tasks, ...memories, ...timeline, ...history].filter((item) =>
        Object.values(item).some((v) => typeof v === 'string' && v === this.selected),
      );
      body = `Details / causal references: ${this.selected}\n${matches.length ? pretty(matches) : 'No matching item in current snapshot.'}\nType back to return.`;
    } else if (this.view === 'Overview') {
      body = `Runtime (admission is not physical completion)\n${pretty(runtime)}\n\nCoordination / ownership\n${pretty(coordination)}\n\nCognition budget / autonomy\n${pretty({ budget: cognition.budget, autonomy_enabled: cognition.autonomyEnabled, provider_context_stale: cognition.providerContextStale, agenda: cognition.agenda, active_tasks: tasks.length })}\n\nLive sessions closed does not imply all cloud work stopped.\nFull-stop closes the app; quit only detaches this console.`;
    } else {
      body = list.length
        ? list.map((item) => pretty(item)).join('\n\n')
        : `No ${this.view.toLowerCase()} in this snapshot.`;
      if (this.view === 'Memory')
        body +=
          '\n\nLocal forgetting does not delete separately retained recordings or provider data.';
      body += '\n\ninspect ID opens matching items and causal references.';
    }
    return safeText(header + '\n' + body + unknown + (this.notice ? `\n${this.notice}` : ''));
  }
}

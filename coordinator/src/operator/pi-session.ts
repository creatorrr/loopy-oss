import { randomUUID } from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { requestSocket, RequestError } from '../operator-client.js';
import { record, rows, type JsonRecord } from './console-model.js';
import { PiReceiptJournal } from './pi-receipts.js';

const exec = promisify(execFile);
const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');

export function settingValue(value: unknown, key?: string): string {
  if (key === 'reads_model') {
    if (value === 'distill') return '35B Q6_K';
    if (value === 'q6') return '27B Q6_K';
  }
  if (value === true) return 'On';
  if (value === false) return 'Off';
  if (value === undefined || value === null) return '—';
  if (typeof value === 'string' && ['on', 'off', 'configured', 'trial', 'shadow'].includes(value))
    return value[0].toUpperCase() + value.slice(1);
  return String(value);
}

const titles: Record<string, string> = {
  start: 'Start',
  stop: 'Stop',
  restart: 'Restart',
  apply: 'Apply',
  hardware: 'Motor operation',
  autonomy_pause: 'Pause autonomy',
  autonomy_resume: 'Resume autonomy',
};
const progress: Record<string, string> = {
  start: 'Starting…',
  stop: 'Stopping…',
  restart: 'Restarting…',
  apply: 'Applying changes…',
  hardware: 'Updating motors…',
  autonomy_pause: 'Pausing autonomy…',
  autonomy_resume: 'Resuming autonomy…',
};

/** Each Pi window owns its draft. Only submitApply transmits edited settings. */
export class SessionPanel {
  snapshot: JsonRecord = {};
  draft: JsonRecord = {};
  base: JsonRecord = {};
  revision = 0;
  receivedAt = 0;
  fresh = false;
  notice = '';
  noticeKind: 'info' | 'success' | 'warning' | 'error' = 'info';
  details: string[] = [];
  pending?: string;
  private pendingCommand = '';
  private directFresh = false;
  private readonly basicPending = new Set<string>();
  private initialized = false;
  private busy = false;
  private waitingForOperation = false;
  private readonly journal: PiReceiptJournal;

  constructor(readonly socket: string) {
    this.journal = new PiReceiptJournal(socket);
  }

  sampleFresh(now = Date.now()): boolean {
    return (this.fresh || this.directFresh) && this.receivedAt > 0 && now - this.receivedAt < 3000;
  }

  runtimeFresh(now = Date.now()): boolean {
    return this.sampleFresh(now) && Object.keys(record(this.snapshot.runtime)).length > 0;
  }

  report(message: string, kind: typeof this.noticeKind = 'info', detail?: unknown): void {
    this.notice = message;
    this.noticeKind = kind;
    if (detail !== undefined) this.details = [JSON.stringify(detail, null, 2)];
  }

  private outcome(command: string, response: JsonRecord, id?: string): void {
    const result = record(response.result);
    const title = titles[command] ?? command;
    if (response.error === 'operation_in_progress') {
      this.waitingForOperation = true;
      this.report(
        `${response.hint ?? 'Another session operation is in progress.'} Your draft is kept.`,
        'warning',
        { id, ...response },
      );
      return;
    }
    if (!response.ok || result.status === 'failed' || result.status === 'unknown') {
      const uncertain = result.status === 'unknown' || response.error === 'outcome_unknown';
      this.report(
        uncertain
          ? 'Outcome unknown; inspect details before repeating.'
          : `${title} failed: ${response.hint ?? result.hint ?? response.error ?? 'see details'}`,
        uncertain ? 'warning' : 'error',
        { id, ...response },
      );
    } else if (result.status === 'pending') {
      this.report(progress[command] ?? 'Working…', 'info', { id, ...response });
    } else {
      const state = record(result.result).state;
      this.report(
        `${title} completed${state === 'asleep' ? '; Loopy is asleep' : ''}.`,
        'success',
        { id, ...response },
      );
    }
  }

  async call(command: string, fields: JsonRecord = {}, id = randomUUID()): Promise<JsonRecord> {
    return record(
      await requestSocket(
        this.socket,
        { id, command, ...fields },
        { newline: true, timeoutMs: 8000, maxBytes: 262144 },
      ),
    );
  }

  async refresh(): Promise<void> {
    try {
      const response = await this.call('status');
      if (!response.ok) throw new Error(String(response.error));
      this.snapshot = record(response.result);
      this.fresh = true;
      this.directFresh = false;
      this.receivedAt = Date.now();
      const config = record(this.snapshot.config);
      if (!this.initialized || this.changes().length === 0) this.resetDraft(config);
      if (this.waitingForOperation && record(this.snapshot.manager).progress === 'idle') {
        this.waitingForOperation = false;
        this.report('Session is ready. Your draft is kept; press a to review and Apply.', 'info');
      }
      if (this.pending) {
        const receipt = await this.call('request_status', { request_id: this.pending });
        const result = record(receipt.result);
        if (receipt.ok && ['completed', 'failed', 'unknown'].includes(String(result.status))) {
          this.outcome(this.pendingCommand, receipt, this.pending);
          await this.journal.finish(this.pending, {
            outcome:
              result.status === 'completed'
                ? 'completed'
                : result.status === 'unknown'
                  ? 'unknown'
                  : 'rejected',
          });
          this.pending = undefined;
        }
      }
    } catch {
      this.fresh = false;
      this.directFresh = false;
      // No mutation is retried. Basic status and buttons retain the host path.
      try {
        const result = await exec(
          process.env.LOOPY_PYTHON ?? resolve(root, '.venv/bin/python'),
          ['-m', 'loopy.operator.cli', '--json', 'snapshot'],
          { timeout: 8000, maxBuffer: 524288, cwd: root },
        );
        this.snapshot = record(JSON.parse(result.stdout).result);
        this.receivedAt = Date.now();
        this.directFresh = true;
        if (!this.initialized) this.resetDraft(record(this.snapshot.config));
      } catch {
        /* Old samples remain explicitly Unknown. */
      }
    }
  }

  private resetDraft(config: JsonRecord): void {
    this.base = structuredClone(record(config.settings));
    this.draft = structuredClone(this.base);
    this.revision = Number(config.revision ?? 0);
    this.initialized = true;
  }

  discard(): void {
    this.resetDraft(record(this.snapshot.config));
    this.report('Draft discarded');
  }
  changes(): string[] {
    return Object.keys(this.draft).filter(
      (k) => JSON.stringify(this.draft[k]) !== JSON.stringify(this.base[k]),
    );
  }
  pendingChanges(): string[] {
    return [
      ...new Set([
        ...this.changes(),
        ...this.features()
          .filter((f) => f.pending === true)
          .map((f) => String(f.key)),
      ]),
    ];
  }
  features(): JsonRecord[] {
    return rows(this.snapshot.features);
  }

  set(key: string, value: unknown): void {
    this.draft[key] = value;
    if (key === 'autonomy' && value)
      Object.assign(this.draft, { cognition: true, memory: true, coordination: 'chord' });
    if (['interaction', 'cognition', 'memory'].includes(key) && value)
      this.draft.coordination = 'chord';
    if (key === 'er' && value !== 'off')
      Object.assign(this.draft, { behavior: 'off', camera: true });
    if (key === 'behavior' && value !== 'off')
      Object.assign(this.draft, { er: 'off', er_track: 'off', pointer: 'off' });
    if (key === 'er_track' && value === 'on') {
      this.draft.face_tracking = true;
      if (this.draft.er === 'off') this.draft.er = 'shadow';
      this.draft.behavior = 'off';
    }
    if (key === 'pointer' && value !== 'off' && this.draft.er === 'off')
      Object.assign(this.draft, { er: 'shadow', behavior: 'off', camera: true });
    this.report('Draft only; press a to review and Apply');
  }

  cycle(row: JsonRecord): void {
    if (row.available === false) {
      this.report(String(row.description), 'warning');
      return;
    }
    const key = String(row.key),
      value = this.draft[key];
    if (row.kind === 'boolean') this.set(key, !value);
    else if (Array.isArray(row.choices))
      this.set(key, row.choices[(row.choices.indexOf(value) + 1) % row.choices.length]);
  }

  preview(): string[] {
    const changes = this.pendingChanges();
    const restarting = changes.filter(
      (key) => this.features().find((f) => f.key === key)?.effect === 'restart',
    );
    const external = record(this.snapshot.manager).managed !== true && this.snapshot.runtime;
    return [
      `${changes.length} changes; ${restarting.length} require restart`,
      ...changes.map((key) => {
        const feature = this.features().find((f) => f.key === key);
        const previous = feature?.pending ? feature.applied : this.base[key];
        return `${feature?.label ?? key}: ${settingValue(previous, key)} → ${settingValue(this.draft[key], key)}${feature?.effect === 'restart' ? ' · restart' : ''}`;
      }),
      ...(external ? ['This explicitly adopts the externally started backend.'] : []),
      ...(restarting.length
        ? ['Loopy will tuck, close Live and background workers, restart once, and stay asleep.']
        : []),
    ];
  }

  async submitApply(): Promise<void> {
    if (!this.pendingChanges().length) {
      this.report('No changes');
      return;
    }
    await this.mutate('apply', {
      settings: structuredClone(this.draft),
      expected_revision: this.revision,
      adopt: !!this.snapshot.runtime && record(this.snapshot.manager).managed !== true,
    });
    // Keep the submitted draft until the server publishes its new committed revision.
    if (this.pending) this.base = structuredClone(this.draft);
  }

  async mutate(command: string, fields: JsonRecord = {}): Promise<void> {
    if (this.busy || this.pending) {
      this.report('An operation is in progress; i shows its receipt', 'warning');
      return;
    }
    const manager = record(this.snapshot.manager);
    if (manager.progress && manager.progress !== 'idle') {
      this.waitingForOperation = true;
      this.report(
        `Session busy: ${manager.progress}. Your draft is kept; Apply when it finishes.`,
        'warning',
        manager,
      );
      return;
    }
    this.waitingForOperation = false;
    this.busy = true;
    this.report(progress[command] ?? 'Working…');
    this.pendingCommand = command;
    const id = randomUUID();
    try {
      await this.journal.begin({
        sessionId: 'session-panel',
        toolCallId: id,
        requestId: id,
        command,
      });
      const response = await this.call(command, fields, id);
      if (!response.ok) {
        await this.journal.finish(id, { outcome: 'rejected' });
        this.outcome(command, response, id);
      } else {
        const result = record(response.result);
        this.pending = result.status === 'pending' ? id : undefined;
        this.outcome(command, response, id);
        if (!this.pending) await this.journal.finish(id, { outcome: 'completed' });
      }
    } catch (error) {
      const unknown = error instanceof RequestError && error.sent;
      await this.journal.finish(id, { outcome: unknown ? 'unknown' : 'not_sent' });
      this.report(
        unknown
          ? 'Outcome unknown; inspect details before repeating.'
          : `${titles[command] ?? command} could not be sent. See details.`,
        unknown ? 'warning' : 'error',
        { id, error: String(error) },
      );
    } finally {
      this.busy = false;
    }
  }

  async basic(command: 'wake' | 'sleep' | 'interrupt'): Promise<void> {
    if (this.basicPending.has(command)) return;
    this.basicPending.add(command);
    this.report(`Requesting ${command}…`);
    const id = randomUUID();
    try {
      // CLI directly contacts Python, independently of manager availability.
      const response = await exec(
        process.env.LOOPY_PYTHON ?? resolve(root, '.venv/bin/python'),
        ['-m', 'loopy.operator.cli', '--json', '--id', id, command],
        { timeout: 10000, cwd: root },
      );
      this.basicResult(command, JSON.parse(response.stdout), id);
    } catch (error) {
      const stdout = record(error).stdout;
      if (typeof stdout === 'string' && stdout.trim()) {
        try {
          this.basicResult(command, JSON.parse(stdout), id);
        } catch {
          this.report('Command outcome unavailable; inspect details before repeating.', 'warning', {
            id,
            error: String(error),
          });
        }
      } else
        this.report('Command outcome unavailable; inspect details before repeating.', 'warning', {
          id,
          error: String(error),
        });
    } finally {
      this.basicPending.delete(command);
    }
  }

  basicResult(command: string, response: JsonRecord, id: string): void {
    const result = record(response.result);
    if (!response.ok) {
      this.outcome(command, response, id);
      return;
    }
    if (result.accepted === false) {
      this.report(`${command} not accepted: ${result.reason ?? 'see details'}`, 'warning', {
        id,
        ...response,
      });
    } else {
      this.report(
        `${command[0].toUpperCase() + command.slice(1)} requested; watch robot status for completion.`,
        'info',
        { id, ...response },
      );
    }
  }

  async retry(): Promise<void> {
    this.report('Rechecking readiness…');
    if (!this.fresh) {
      await exec(
        process.env.LOOPY_PYTHON ?? resolve(root, '.venv/bin/python'),
        ['-m', 'loopy.operator.cli', '--json', 'ensure-manager'],
        { timeout: 15000, cwd: root },
      );
    }
    const response = await this.call('check');
    if (!response.ok) {
      this.outcome('Readiness check', response);
      return;
    }
    await this.refresh();
    this.report('Readiness refreshed. Apply to load pending changes.', 'success', response);
  }

  async doctor(): Promise<void> {
    this.report('Running Doctor…');
    const response = await exec(
      process.env.LOOPY_PYTHON ?? resolve(root, '.venv/bin/python'),
      ['-m', 'loopy.operator.cli', '--json', 'doctor'],
      { timeout: 30000, maxBuffer: 262144, cwd: root },
    );
    this.doctorResult(JSON.parse(response.stdout));
  }

  doctorResult(response: JsonRecord): void {
    if (!response.ok) {
      this.outcome('Doctor', response);
      return;
    }
    const checks = rows(record(response.result).checks);
    const failed = checks.filter((c) => !c.ok);
    this.report(
      failed.length
        ? `Doctor: ${failed.length} checks need attention. Press i for remedies.`
        : `Doctor: all ${checks.length} checks passed.`,
      failed.length ? 'warning' : 'success',
    );
    this.details = checks.flatMap((c) => [
      `${c.ok ? 'PASS' : 'NEEDS ATTENTION'}  ${String(c.name).replaceAll('_', ' ')}`,
      ...(!c.ok ? [String(c.error ?? ''), String(c.hint ?? '')].filter(Boolean) : []),
      '',
    ]);
    this.details.push('Raw diagnostics', JSON.stringify(response, null, 2));
  }
}

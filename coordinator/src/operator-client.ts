import { createConnection } from 'node:net';
import { lstat } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { randomUUID } from 'node:crypto';
import { encode, Decoder, strictParse } from './protocol/protocol.js';
import {
  ConsoleModel,
  parseCommand,
  record,
  pretty,
  type JsonRecord,
  type OperatorRequest,
} from './operator/console-model.js';

export class RequestError extends Error {
  constructor(
    message: string,
    readonly sent: boolean,
  ) {
    super(message);
  }
}

export type OperatorOutcome = Readonly<{
  request: OperatorRequest;
  response?: JsonRecord;
  /** Definitive means receipt/admission, never measured physical completion. */
  outcome: 'definitive' | 'unknown' | 'not_sent';
  notice: string;
}>;

export type OperatorSnapshot = Readonly<{
  /** True only if this refresh obtained a new snapshot. Cached data remains visible. */
  fresh: boolean;
  source: 'coordinator' | 'python' | 'unavailable';
  receivedAt?: number;
  snapshot: Readonly<JsonRecord>;
}>;

const isReadRequest = (request: OperatorRequest) =>
  [
    'status',
    'hud_preview',
    'request_status',
    'timeline',
    'memory',
    'memory_list',
    'agenda',
    'agenda_list',
    'tasks',
  ].includes(request.command);

export async function privateSocket(path: string): Promise<void> {
  const uid = process.getuid?.();
  let cursor = resolve(path);
  while (true) {
    if ((await lstat(cursor)).isSymbolicLink()) throw new Error('Socket path contains a symlink');
    const parent = dirname(cursor);
    if (cursor === parent) break;
    cursor = parent;
  }
  const [socket, directory] = await Promise.all([lstat(path), lstat(dirname(path))]);
  if (
    !socket.isSocket() ||
    socket.uid !== uid ||
    (socket.mode & 0o777) !== 0o600 ||
    directory.uid !== uid ||
    (directory.mode & 0o777) !== 0o700
  ) {
    throw new Error('Expected a same-user socket mode 0600 in directory mode 0700');
  }
}

/** One bounded request, no hidden retries. A timeout after write is an unknown outcome. */
export async function requestSocket(
  path: string,
  request: OperatorRequest,
  options: {
    newline?: boolean;
    timeoutMs?: number;
    maxBytes?: number;
    signal?: AbortSignal;
    beforeSend?: () => boolean;
  } = {},
): Promise<unknown> {
  // A UI disappearing cannot erase ambiguity after a mutation was sent. Only
  // read requests can be aborted; mutations always settle or become unknown.
  if (options.signal && !isReadRequest(request))
    throw new RequestError('Only read requests can be cancelled', false);
  if (options.signal?.aborted) throw new RequestError('Read cancelled', false);
  await privateSocket(path);
  if (options.signal?.aborted) throw new RequestError('Read cancelled', false);
  const checkBeforeSend = () => {
    try {
      if (options.beforeSend && !options.beforeSend())
        throw new Error('Cancelled before submission. Nothing sent.');
    } catch (error) {
      throw new RequestError(
        error instanceof Error ? error.message : 'Submission guard failed. Nothing sent.',
        false,
      );
    }
  };
  checkBeforeSend();
  const packet = options.newline ? Buffer.from(JSON.stringify(request) + '\n') : encode(request);
  const maxBytes = options.maxBytes ?? 262144;
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 256 || maxBytes > 262144)
    throw new Error('Invalid response bound');
  if (options.newline && packet.length > maxBytes) throw new Error('Control request too large');
  return new Promise((resolveReply, reject) => {
    const socket = createConnection(path);
    const decoder = new Decoder();
    let sent = false;
    let settled = false;
    let received = Buffer.alloc(0);
    const finish = (error?: Error, value?: unknown) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      options.signal?.removeEventListener('abort', abort);
      socket.destroy();
      if (error) reject(new RequestError(error.message, sent));
      else resolveReply(value);
    };
    const timer = setTimeout(
      () => finish(new Error('Request timed out')),
      options.timeoutMs ?? 3000,
    );
    const abort = () => finish(new Error('Read cancelled'));
    options.signal?.addEventListener('abort', abort, { once: true });
    socket.once('connect', () => {
      if (settled) return;
      try {
        // Recheck after connect: the Pi session may have changed while socket
        // setup was in flight. Once written, no UI cancellation hides its outcome.
        checkBeforeSend();
        sent = true;
        socket.write(packet);
      } catch (error) {
        finish(error instanceof Error ? error : new Error('Submission failed'));
      }
    });
    socket.on('error', (error) => finish(error));
    socket.once('close', () => finish(new Error('Connection closed before response')));
    socket.on('data', (chunk) => {
      try {
        let values: unknown[];
        if (options.newline) {
          received = Buffer.concat([received, chunk]);
          if (received.length > maxBytes) throw new Error('Control response too large');
          const newline = received.indexOf(10);
          if (newline === -1) return;
          values = [
            strictParse(
              new TextDecoder('utf-8', { fatal: true }).decode(received.subarray(0, newline)),
            ),
          ];
        } else values = decoder.feed(chunk);
        if (!values.length) return;
        const response = record(values[0]);
        if (!options.newline && response.id !== request.id) throw new Error('Response ID mismatch');
        finish(undefined, response);
      } catch (error) {
        finish(error instanceof Error ? error : new Error('Invalid response'));
      }
    });
  });
}

export function definitiveReceipt(value: unknown): boolean {
  const receipt = record(value);
  const detail = record(receipt.result);
  if (!['completed', 'rejected'].includes(String(receipt.status))) return false;
  // The durable ledger completes *recording* a failed-or-unknown result too.
  // Its outer completed flag alone never establishes the command outcome.
  if (['pending', 'failed_or_unknown', 'outcome_unknown'].includes(String(detail.status)))
    return false;
  if (/unknown/i.test(String(detail.reason ?? ''))) return false;
  return (
    receipt.status === 'rejected' ||
    ['completed', 'rejected'].includes(String(detail.status)) ||
    typeof detail.accepted === 'boolean'
  );
}

export interface ConsoleOptions {
  socket: string;
  controlSocket?: string;
  once?: boolean;
}
export class ConsoleClient {
  readonly model = new ConsoleModel();
  constructor(readonly options: ConsoleOptions) {}
  async refresh(options: { signal?: AbortSignal } = {}): Promise<OperatorSnapshot> {
    let source: OperatorSnapshot['source'] = 'unavailable';
    try {
      const response = record(
        await requestSocket(this.options.socket, { id: randomUUID(), command: 'status' }, options),
      );
      if (!response.ok) throw new Error(String(response.error ?? 'Status unavailable'));
      this.model.update(response.result);
      this.model.connection = 'Coordinator connected';
      source = 'coordinator';
    } catch (error) {
      this.model.connection = `Coordinator disconnected: ${(error as Error).message}`;
      // Only read-only status automatically falls back. Never resend a mutation.
      if (this.options.controlSocket && !options.signal?.aborted) {
        try {
          const runtime = await requestSocket(
            this.options.controlSocket,
            { id: randomUUID(), command: 'status' },
            { newline: true, ...options },
          );
          this.model.update({
            runtime,
            coordination: { connected: false },
            cognition: { available: false },
          });
          this.model.connection += ' · Python reachable; direct-sleep/direct-interrupt available';
          source = 'python';
        } catch {
          this.model.connection += ' · Python status unavailable';
        }
      }
    }
    return {
      fresh: source !== 'unavailable',
      source,
      receivedAt: this.model.receivedAt,
      // A tool or extension cannot accidentally modify the client's status view.
      snapshot: structuredClone(this.model.snapshot),
    };
  }
  async execute(line: string): Promise<'quit' | void> {
    if (['direct-sleep', 'direct-interrupt', 'direct-status'].includes(line.trim())) {
      const outcome = await this.executeDirect(
        line.trim().slice(7) as 'status' | 'sleep' | 'interrupt',
      );
      if (outcome.outcome === 'not_sent') throw new Error(outcome.notice);
      return;
    }
    const command = parseCommand(line);
    if ('local' in command) {
      if (command.local === 'direct-resolve') {
        this.model.resolveDirect(String(command.value));
        return;
      }
      this.model.local(command as import('./operator/console-model.js').LocalAction);
      if (command.local === 'quit') return 'quit';
      return;
    }
    await this.executeRequest(command as OperatorRequest);
  }

  /** Send exactly once. A returned receipt is admission, not physical completion. */
  async executeRequest(
    request: OperatorRequest,
    options: { signal?: AbortSignal; beforeSend?: () => boolean } = {},
  ): Promise<OperatorOutcome> {
    // Retain the exact submitted request even if its caller later reuses/mutates
    // an argument object. The ID is never silently replaced on error.
    request = structuredClone(request);
    try {
      const response = record(await requestSocket(this.options.socket, request, options));
      this.model.notice = `${request.id}: ${pretty(response)}`;
      // Reconciliation is lookup only. Unknown remains visibly unresolved when
      // the server has no durable receipt (including after a restart).
      if (
        request.command === 'request_status' &&
        !this.model.directUnknown.has(String(request.request_id)) &&
        response.ok &&
        record(response.result).found === true &&
        definitiveReceipt(response.result)
      )
        this.model.unknown.delete(String(request.request_id));
      if (!isReadRequest(request)) {
        const result = record(response.result);
        const certainRejection = response.status === 'rejected' || result.status === 'rejected';
        if (
          (!response.ok && !certainRejection) ||
          (result.duplicate === true && !definitiveReceipt(result)) ||
          ['pending', 'failed_or_unknown', 'outcome_unknown'].includes(String(result.status)) ||
          /unknown/i.test(String(result.reason ?? ''))
        )
          this.model.markUnknown(request);
      }
      if (request.command === 'status' && response.ok) this.model.update(response.result);
      return {
        request,
        response,
        outcome: this.model.unknown.has(request.id) ? 'unknown' : 'definitive',
        notice: this.model.notice,
      };
    } catch (error) {
      if (error instanceof RequestError && error.sent && !isReadRequest(request))
        this.model.markUnknown(request);
      else this.model.notice = (error as Error).message;
      return {
        request,
        outcome: error instanceof RequestError && error.sent ? 'unknown' : 'not_sent',
        notice: this.model.notice,
      };
    }
  }
  /** Explicit direct fallback only; always obtains the Python epoch afresh. */
  async executeDirect(
    command: 'status' | 'sleep' | 'interrupt',
    requestId: string = randomUUID(),
    options: { beforeSend?: () => boolean } = {},
  ): Promise<OperatorOutcome> {
    const request: OperatorRequest = { id: requestId, command };
    const path = this.options.controlSocket;
    // Do not treat a failed status probe as an ambiguously sent mutation.
    let probing = true;
    try {
      if (!path) throw new Error('No --control-socket supplied');
      // These explicit stop controls can supersede an uncertain earlier action.
      // Keep that action's receipt unresolved; never replay it or invent success.
      if (command === 'status') this.model.inspectDirectStatus();
      const statusRequest: OperatorRequest =
        command === 'status' ? request : { id: randomUUID(), command: 'status' };
      const status = record(await requestSocket(path, statusRequest, { newline: true }));
      if (command === 'status') {
        const epoch = record(status.scope).epoch;
        if (Number.isSafeInteger(epoch)) this.model.inspectDirectStatus(epoch as number);
        this.model.notice = pretty(status);
        return { request, response: status, outcome: 'definitive', notice: this.model.notice };
      }
      const epoch = record(status.scope).epoch;
      if (!Number.isSafeInteger(epoch)) throw new Error('Python status has no current epoch');
      request.expected_epoch = epoch;
      probing = false;
      const response = record(await requestSocket(path, request, { newline: true, ...options }));
      this.model.notice = `${request.id}: ${pretty(response)}`;
      if (typeof response.accepted !== 'boolean') this.model.markUnknown(request, true);
      return {
        request,
        response,
        outcome: this.model.unknown.has(request.id) ? 'unknown' : 'definitive',
        notice: this.model.notice,
      };
    } catch (error) {
      const sent =
        error instanceof RequestError && error.sent && (!probing || command === 'status');
      if (sent && command !== 'status') this.model.markUnknown(request, true);
      else this.model.notice = (error as Error).message;
      return { request, outcome: sent ? 'unknown' : 'not_sent', notice: this.model.notice };
    }
  }
}

/** Private operator receipts. Never stores arguments or replays commands. */
import { constants, fstatSync, lstatSync } from 'node:fs';
import { mkdir, open, link, unlink, readdir, type FileHandle } from 'node:fs/promises';
import { createHash, randomUUID } from 'node:crypto';
import { resolve, join, dirname, basename } from 'node:path';

export type ReceiptOutcome = 'pending' | 'completed' | 'rejected' | 'unknown' | 'not_sent';
export interface ReceiptSummary {
  accepted?: boolean;
  revision?: number;
  status?: string;
}
export interface PiReceipt {
  version: 1;
  id: string;
  command: string;
  taskId?: string;
  direct?: boolean;
  sessionHash: string;
  callHash: string;
  createdAt: string;
  updatedAt: string;
  outcome: ReceiptOutcome;
  summary?: ReceiptSummary;
  resolvedAt?: string;
  acknowledgedAt?: string;
}
export interface BeginReceipt {
  sessionId: string;
  toolCallId: string;
  command: string;
  requestId: string;
  taskId?: string;
  direct?: boolean;
}
export interface ReceiptResult {
  outcome: Exclude<ReceiptOutcome, 'pending'>;
  summary?: ReceiptSummary;
}
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const HASH = /^[0-9a-f]{64}$/;
const TOKEN = /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$/;
const COMMAND = /^[a-z][a-z0-9_-]{0,63}$/;
const OUTCOMES = new Set(['pending', 'completed', 'rejected', 'unknown', 'not_sent']);
const MAX_BYTES = 8192;
const hash = (text: string) => createHash('sha256').update(text).digest('hex');
const code = (error: unknown) => (error as NodeJS.ErrnoException)?.code;

function identifier(id: string): string {
  if (typeof id !== 'string' || !UUID.test(id)) throw new Error('Invalid receipt id');
  return id.toLowerCase();
}
function safeSummary(summary: ReceiptSummary | undefined): ReceiptSummary | undefined {
  if (summary === undefined) return undefined;
  if (!summary || typeof summary !== 'object' || Array.isArray(summary))
    throw new Error('Invalid receipt summary');
  const clean: ReceiptSummary = {};
  if (summary.accepted !== undefined) {
    if (typeof summary.accepted !== 'boolean') throw new Error('Invalid receipt acceptance');
    clean.accepted = summary.accepted;
  }
  if (summary.revision !== undefined) {
    if (!Number.isSafeInteger(summary.revision) || summary.revision < 0)
      throw new Error('Invalid receipt revision');
    clean.revision = summary.revision;
  }
  if (summary.status !== undefined) {
    if (typeof summary.status !== 'string' || !TOKEN.test(summary.status))
      throw new Error('Invalid receipt status');
    clean.status = summary.status;
  }
  return clean;
}
function parseRecord(text: string): PiReceipt {
  let data: PiReceipt;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error('Receipt journal contains an incomplete record; do not resend');
  }
  if (
    !data ||
    data.version !== 1 ||
    typeof data.id !== 'string' ||
    !UUID.test(data.id) ||
    typeof data.command !== 'string' ||
    !COMMAND.test(data.command) ||
    typeof data.sessionHash !== 'string' ||
    !HASH.test(data.sessionHash) ||
    typeof data.callHash !== 'string' ||
    !HASH.test(data.callHash) ||
    !OUTCOMES.has(data.outcome) ||
    typeof data.createdAt !== 'string' ||
    typeof data.updatedAt !== 'string' ||
    !Number.isFinite(Date.parse(data.createdAt)) ||
    !Number.isFinite(Date.parse(data.updatedAt)) ||
    (data.taskId !== undefined && (typeof data.taskId !== 'string' || !TOKEN.test(data.taskId))) ||
    (data.direct !== undefined && typeof data.direct !== 'boolean') ||
    (data.resolvedAt !== undefined &&
      (typeof data.resolvedAt !== 'string' || !Number.isFinite(Date.parse(data.resolvedAt)))) ||
    (data.acknowledgedAt !== undefined &&
      (typeof data.acknowledgedAt !== 'string' ||
        !Number.isFinite(Date.parse(data.acknowledgedAt))))
  )
    throw new Error('Receipt journal contains an invalid record; do not resend');
  return {
    version: 1,
    id: identifier(data.id),
    command: data.command,
    ...(data.taskId === undefined ? {} : { taskId: data.taskId }),
    ...(data.direct === undefined ? {} : { direct: data.direct }),
    sessionHash: data.sessionHash,
    callHash: data.callHash,
    createdAt: data.createdAt,
    updatedAt: data.updatedAt,
    outcome: data.outcome,
    ...(data.summary === undefined ? {} : { summary: safeSummary(data.summary) }),
    ...(data.resolvedAt === undefined ? {} : { resolvedAt: data.resolvedAt }),
    ...(data.acknowledgedAt === undefined ? {} : { acknowledgedAt: data.acknowledgedAt }),
  };
}
function unknownPending(receipt: PiReceipt): PiReceipt {
  return receipt.outcome === 'pending' ? { ...receipt, outcome: 'unknown' } : receipt;
}

/** The endpoint scopes receipts; construction and inspection never create files. */
export class PiReceiptJournal {
  readonly directory: string;
  private paths = new WeakMap<FileHandle, string>();
  constructor(consoleSocket: string) {
    if (!consoleSocket || consoleSocket.includes('\0')) throw new Error('Invalid console endpoint');
    this.directory = resolve(`${consoleSocket}.pi-receipts`);
  }
  private async parentHandle(create: boolean): Promise<FileHandle | null> {
    const flags = constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW;
    let parent = await open('/', flags);
    this.paths.set(parent, '/');
    try {
      // Check every component before creating anything; NOFOLLOW on only the leaf
      // would still permit a symlinked endpoint parent or ancestor.
      for (const component of dirname(this.directory).split('/').filter(Boolean)) {
        const path = this.path(parent, component);
        const next = await open(path, flags);
        this.paths.set(next, path);
        await parent.close();
        parent = next;
      }
      const stat = await parent.stat();
      if (stat.uid !== process.getuid?.() || (stat.mode & 0o7777) !== 0o700)
        throw new Error('Receipt endpoint parent must be owned by this user with mode 0700');
      return parent;
    } catch (error) {
      await parent.close();
      if (!create && code(error) === 'ENOENT') return null;
      throw new Error(
        'Receipt endpoint parent unavailable or unsafe; requires owner mode 0700 and no symlink ancestors',
      );
    }
  }
  private async directoryHandle(create: boolean): Promise<FileHandle | null> {
    const parent = await this.parentHandle(create);
    if (!parent) return null;
    try {
      const path = this.path(parent, basename(this.directory));
      if (create) {
        try {
          await mkdir(path, { mode: 0o700 });
          await parent.sync();
        } catch (error) {
          if (code(error) !== 'EEXIST') throw error;
        }
      }
      let handle: FileHandle;
      try {
        handle = await open(
          path,
          constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW,
        );
      } catch (error) {
        if (!create && code(error) === 'ENOENT') return null;
        throw new Error('Receipt directory unavailable or unsafe');
      }
      this.paths.set(handle, path);
      const stat = await handle.stat();
      if (
        !stat.isDirectory() ||
        stat.uid !== process.getuid?.() ||
        (stat.mode & 0o7777) !== 0o700
      ) {
        await handle.close();
        throw new Error('Receipt directory must be owned by this user with mode 0700');
      }
      return handle;
    } finally {
      await parent.close();
    }
  }
  // Linux dirfd anchoring prevents a renamed/replaced journal directory redirecting I/O.
  private path(handle: FileHandle, name: string): string {
    if (process.platform === 'darwin') {
      // Darwin cannot traverse directories through /dev/fd. Recheck the
      // opened directory before accessing each private, no-follow leaf.
      const path = this.paths.get(handle);
      if (!path) throw new Error('Unknown receipt directory');
      const opened = fstatSync(handle.fd);
      const current = lstatSync(path);
      if (current.dev !== opened.dev || current.ino !== opened.ino || !current.isDirectory())
        throw new Error('Receipt directory changed');
      return join(path, name);
    }
    return join(`/proc/self/fd/${handle.fd}`, name);
  }
  private async load(handle: FileHandle, name: string): Promise<PiReceipt | null> {
    let file: FileHandle;
    try {
      file = await open(
        this.path(handle, name),
        constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK,
      );
    } catch (error) {
      if (code(error) === 'ENOENT') return null;
      throw new Error('Receipt file unavailable or unsafe');
    }
    try {
      const stat = await file.stat();
      if (
        !stat.isFile() ||
        stat.uid !== process.getuid?.() ||
        (stat.mode & 0o7777) !== 0o600 ||
        stat.size > MAX_BYTES
      )
        throw new Error('Receipt file must be private, regular and bounded');
      const receipt = parseRecord(await file.readFile('utf8'));
      const namedId = /^([0-9a-f-]{36})\./.exec(name)?.[1];
      const namedCall = /^\.call-([0-9a-f]{64})\.json$/.exec(name)?.[1];
      if ((namedId && namedId !== receipt.id) || (namedCall && namedCall !== receipt.callHash))
        throw new Error('Receipt filename identity mismatch; do not resend');
      return receipt;
    } finally {
      await file.close();
    }
  }
  /** Publish a complete durable record without replacing an existing decision. */
  private async publish(handle: FileHandle, name: string, receipt: PiReceipt): Promise<boolean> {
    const temporary = `.tmp-${randomUUID()}`;
    const file = await open(
      this.path(handle, temporary),
      constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | constants.O_NOFOLLOW,
      0o600,
    );
    try {
      await file.writeFile(JSON.stringify(receipt) + '\n');
      await file.sync();
    } finally {
      await file.close();
    }
    try {
      try {
        await link(this.path(handle, temporary), this.path(handle, name));
      } catch (error) {
        if (code(error) === 'EEXIST') return false;
        throw error;
      }
      await handle.sync();
      return true;
    } finally {
      await unlink(this.path(handle, temporary));
      await handle.sync();
    }
  }
  private async current(handle: FileHandle, base: PiReceipt): Promise<PiReceipt> {
    const latest =
      (await this.load(handle, `${base.id}.resolved.json`)) ??
      (await this.load(handle, `${base.id}.result.json`)) ??
      base;
    if (
      latest.id !== base.id ||
      latest.sessionHash !== base.sessionHash ||
      latest.callHash !== base.callHash ||
      latest.command !== base.command ||
      latest.taskId !== base.taskId ||
      latest.direct !== base.direct
    )
      throw new Error('Receipt identity changed; do not resend');
    const acknowledgement = await this.load(handle, `${base.id}.acknowledged.json`);
    if (
      acknowledgement &&
      (acknowledgement.id !== base.id ||
        acknowledgement.callHash !== base.callHash ||
        !acknowledgement.acknowledgedAt)
    )
      throw new Error('Receipt acknowledgement identity changed');
    return unknownPending({
      ...latest,
      ...(acknowledgement ? { acknowledgedAt: acknowledgement.acknowledgedAt } : {}),
    });
  }
  async begin(input: BeginReceipt): Promise<{ fresh: boolean; receipt: PiReceipt }> {
    const id = identifier(input.requestId);
    if (
      typeof input.sessionId !== 'string' ||
      !input.sessionId ||
      input.sessionId.length > 4096 ||
      typeof input.toolCallId !== 'string' ||
      !input.toolCallId ||
      input.toolCallId.length > 4096 ||
      typeof input.command !== 'string' ||
      !COMMAND.test(input.command) ||
      (input.taskId !== undefined &&
        (typeof input.taskId !== 'string' || !TOKEN.test(input.taskId))) ||
      (input.direct !== undefined && typeof input.direct !== 'boolean')
    )
      throw new Error('Invalid receipt identity');
    const sessionHash = hash(input.sessionId);
    const callHash = hash(JSON.stringify([input.sessionId, input.toolCallId]));
    const now = new Date().toISOString();
    const initial: PiReceipt = {
      version: 1,
      id,
      command: input.command,
      ...(input.taskId === undefined ? {} : { taskId: input.taskId }),
      ...(input.direct === undefined ? {} : { direct: input.direct }),
      sessionHash,
      callHash,
      createdAt: now,
      updatedAt: now,
      outcome: 'pending',
    };
    const handle = (await this.directoryHandle(true))!;
    try {
      // Correlation claim is durable before dispatch, even if process dies before the id record.
      const claim = `.call-${callHash}.json`;
      const fresh = await this.publish(handle, claim, initial);
      const existing = (await this.load(handle, claim))!;
      if (
        existing.callHash !== callHash ||
        existing.sessionHash !== sessionHash ||
        existing.command !== input.command ||
        existing.direct !== input.direct
      )
        throw new Error('Tool call identity already used for another command; do not resend');
      if (!fresh) return { fresh: false, receipt: await this.current(handle, existing) };
      if (!(await this.publish(handle, `${id}.json`, initial)))
        throw new Error('Request id already exists; do not resend');
      return { fresh: true, receipt: initial };
    } finally {
      await handle.close();
    }
  }
  async read(requestId: string): Promise<PiReceipt | null> {
    const id = identifier(requestId);
    const handle = await this.directoryHandle(false);
    if (!handle) return null;
    try {
      const base = await this.load(handle, `${id}.json`);
      if (base) return await this.current(handle, base);
      // A crash between durable correlation claim and id publication is still uncertain.
      for (const name of await readdir(this.path(handle, '.'))) {
        if (!/^\.call-[0-9a-f]{64}\.json$/.test(name)) continue;
        const claim = await this.load(handle, name);
        if (claim?.id === id) return await this.current(handle, claim);
      }
      return null;
    } finally {
      await handle.close();
    }
  }
  async finish(requestId: string, result: ReceiptResult): Promise<PiReceipt> {
    return this.settle(requestId, result, false);
  }
  async resolve(
    requestId: string,
    result: ReceiptResult & { outcome: 'completed' | 'rejected' | 'not_sent' },
  ): Promise<PiReceipt> {
    return this.settle(requestId, result, true);
  }
  private async settle(
    requestId: string,
    result: ReceiptResult,
    explicit: boolean,
  ): Promise<PiReceipt> {
    const id = identifier(requestId);
    if (
      !OUTCOMES.has(result.outcome) ||
      result.outcome === ('pending' as string) ||
      (explicit && result.outcome === 'unknown')
    )
      throw new Error('Invalid receipt outcome');
    const summary = safeSummary(result.summary);
    const handle = await this.directoryHandle(false);
    if (!handle) throw new Error('Receipt not found');
    try {
      let base = await this.load(handle, `${id}.json`);
      if (!base) {
        for (const name of await readdir(this.path(handle, '.'))) {
          if (!/^\.call-[0-9a-f]{64}\.json$/.test(name)) continue;
          const candidate = await this.load(handle, name);
          if (candidate?.id === id) {
            base = candidate;
            break;
          }
        }
      }
      if (!base) throw new Error('Receipt not found');
      const now = new Date().toISOString();
      const receipt: PiReceipt = {
        ...base,
        outcome: result.outcome,
        updatedAt: now,
        ...(summary === undefined ? {} : { summary }),
        ...(explicit ? { resolvedAt: now } : {}),
      };
      await this.publish(handle, `${id}.${explicit ? 'resolved' : 'result'}.json`, receipt);
      return await this.current(handle, base);
    } finally {
      await handle.close();
    }
  }
  /** Acknowledgement is not proof of completion and never changes outcome. */
  async acknowledge(requestId: string): Promise<PiReceipt> {
    const id = identifier(requestId);
    const current = await this.read(id);
    if (!current) throw new Error('Receipt not found');
    if (current.outcome !== 'unknown' || current.acknowledgedAt) return current;
    const handle = await this.directoryHandle(false);
    if (!handle) throw new Error('Receipt not found');
    try {
      const now = new Date().toISOString();
      await this.publish(handle, `${id}.acknowledged.json`, {
        ...current,
        acknowledgedAt: now,
        updatedAt: now,
      });
      return await this.current(handle, current);
    } finally {
      await handle.close();
    }
  }
  async unresolved({ limit = 50 }: { limit?: number } = {}): Promise<{
    receipts: PiReceipt[];
    total: number;
    truncated: boolean;
  }> {
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 500)
      throw new Error('Invalid receipt listing limit');
    const handle = await this.directoryHandle(false);
    if (!handle) return { receipts: [], total: 0, truncated: false };
    try {
      const seen = new Set<string>();
      const receipts: PiReceipt[] = [];
      let total = 0;
      for (const name of await readdir(this.path(handle, '.'))) {
        if (!/^\.call-[0-9a-f]{64}\.json$/.test(name)) continue;
        const base = await this.load(handle, name);
        if (!base || seen.has(base.id)) continue;
        seen.add(base.id);
        const receipt = await this.current(handle, base);
        if (receipt.outcome !== 'unknown' || receipt.acknowledgedAt) continue;
        total++;
        if (receipts.length < limit) receipts.push(receipt);
      }
      return { receipts, total, truncated: total > receipts.length };
    } finally {
      await handle.close();
    }
  }
}

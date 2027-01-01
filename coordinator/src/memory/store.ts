import { Worker } from 'node:worker_threads';
import { existsSync } from 'node:fs';

export interface StoreOptions {
  /** Includes time queued behind other transactions. No timed-out call is replayed. */
  rpcTimeoutMs?: number;
  /** Inject an owned worker for deterministic watchdog fixtures. */
  worker?: Worker;
}

/** All SQLite access, including snapshots and retention, runs off the control loop. */
export class Store {
  private worker: Worker;
  private serial = 0;
  private pending = new Map<
    number,
    { resolve: (value: any) => void; reject: (error: Error) => void; timer: NodeJS.Timeout }
  >();
  private failure: Error | undefined;
  private closed = false;
  private timeoutMs: number;
  private stopping?: Promise<void>;
  private closing?: Promise<void>;
  constructor(path: string, options: StoreOptions = {}) {
    this.timeoutMs = options.rpcTimeoutMs ?? 5000;
    if (!Number.isSafeInteger(this.timeoutMs) || this.timeoutMs < 1 || this.timeoutMs > 120000)
      throw new Error('Invalid database RPC timeout');
    const compiled = new URL('./db-worker.js', import.meta.url);
    this.worker =
      options.worker ??
      new Worker(existsSync(compiled) ? compiled : new URL('./db-worker.ts', import.meta.url), {
        workerData: { path },
      });
    this.worker.on('message', ({ id, result, error }) => {
      const waiter = this.pending.get(id);
      if (!waiter) return;
      clearTimeout(waiter.timer);
      this.pending.delete(id);
      if (error) waiter.reject(new Error(error));
      else waiter.resolve(result);
    });
    this.worker.on('error', (error) => this.fail(error));
    this.worker.on('exit', (code) => this.fail(new Error(`Database worker exited (${code})`)));
  }
  /** Nothing can be stored any more until a new process opens the database again. */
  get failed(): boolean {
    return this.failure !== undefined;
  }
  private stopWorker(): Promise<void> {
    this.stopping ??= this.worker.terminate().then(
      () => {},
      () => {},
    );
    return this.stopping;
  }
  private fail(error: Error) {
    if (this.failure) return;
    this.failure = error;
    for (const waiter of this.pending.values()) {
      clearTimeout(waiter.timer);
      waiter.reject(error);
    }
    this.pending.clear();
    // A call may already have committed. Latch failure and terminate the worker;
    // restarting the coordinator must reconcile durable state, never replay it.
    void this.stopWorker();
  }
  call<T = any>(op: string, args: Record<string, unknown> = {}): Promise<T> {
    if (this.closed || this.failure)
      return Promise.reject(this.failure ?? new Error('Store closed'));
    if (this.pending.size >= 256) return Promise.reject(new Error('Database request queue full'));
    const id = ++this.serial;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => this.fail(new Error('Database request timed out; outcome unknown')),
        this.timeoutMs,
      );
      this.pending.set(id, { resolve, reject, timer });
      try {
        this.worker.postMessage({ id, op, args });
      } catch (error) {
        this.fail(error instanceof Error ? error : new Error('Database dispatch failed'));
      }
    });
  }
  close(): Promise<void> {
    if (this.closing) return this.closing;
    // Dispatch before marking closed, then reject all new callers immediately.
    const closing = this.failure ? Promise.resolve() : this.call('close');
    this.closed = true;
    this.closing = closing.finally(() => this.stopWorker());
    return this.closing;
  }
}

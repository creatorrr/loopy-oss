/** Read-only subscription. Reconnects may replay display events, never commands. */
import { createConnection, type Socket } from 'node:net';
import { randomUUID } from 'node:crypto';
import { Decoder, encode } from '../protocol/protocol.js';
import { privateSocket } from '../operator-client.js';
import type { FeedCursor, FeedEvent } from './live-feed.js';

export class PiLiveFeed {
  cursor?: FeedCursor;
  readonly active = new Map<string, FeedEvent>();
  private versions = new Map<string, number>();
  private socket?: Socket;
  private retry?: ReturnType<typeof setTimeout>;
  private stopped = true;
  private generation = 0;
  private state = '';
  constructor(
    readonly path: string,
    private onFinal: (event: FeedEvent) => void,
    private onChange: (state: string) => void,
  ) {}

  restore(events: FeedEvent[]): void {
    for (const event of events.slice(-2048)) {
      this.versions.set(event.id, event.revision);
      if (event.seq > 0) this.cursor = { stream: event.stream, seq: event.seq };
    }
  }
  accept(event: FeedEvent): void {
    if (
      !event ||
      !['user', 'assistant', 'thinking', 'system'].includes(event.role) ||
      typeof event.id !== 'string' ||
      event.id.length > 256 ||
      typeof event.text !== 'string' ||
      event.text.length > 8192 ||
      typeof event.final !== 'boolean' ||
      typeof event.stream !== 'string' ||
      !Number.isSafeInteger(event.seq) ||
      event.seq < 1 ||
      !Number.isSafeInteger(event.revision)
    )
      return;
    if (!this.cursor || this.cursor.stream !== event.stream || event.seq > this.cursor.seq)
      this.cursor = { stream: event.stream, seq: event.seq };
    if (this.versions.has(event.id) && this.versions.get(event.id)! >= event.revision) return;
    this.versions.set(event.id, event.revision);
    while (this.versions.size > 2048) this.versions.delete(this.versions.keys().next().value!);
    if (event.final) {
      this.active.delete(event.id);
      this.onFinal(event);
    } else this.active.set(event.id, event);
    while (this.active.size > 32) this.active.delete(this.active.keys().next().value!);
    this.onChange(this.state);
  }
  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    void this.connect(++this.generation);
  }
  stop(): void {
    this.stopped = true;
    this.generation++;
    clearTimeout(this.retry);
    this.retry = undefined;
    this.socket?.destroy();
    this.socket = undefined;
    this.active.clear();
  }
  private status(state: string): void {
    this.state = state;
    this.onChange(state);
  }
  private async connect(generation: number): Promise<void> {
    if (this.stopped || generation !== this.generation) return;
    try {
      await privateSocket(this.path);
      if (this.stopped || generation !== this.generation) return;
      const id = randomUUID(),
        decoder = new Decoder();
      const socket = createConnection(this.path);
      this.socket = socket;
      socket.setTimeout(15000, () => socket.destroy());
      socket.once('connect', () =>
        socket.write(
          encode({ id, command: 'watch', ...(this.cursor ? { after: this.cursor } : {}) }),
        ),
      );
      socket.on('data', (chunk) => {
        if (this.stopped || generation !== this.generation) return;
        try {
          for (const response of decoder.feed(chunk) as any[]) {
            if (response.id !== id) throw new Error('Mismatched feed');
            if (response.ok === false) throw new Error('Feed unavailable');
            if (response.result) {
              this.status('Live feed connected');
              if (response.result.gap) {
                for (const event of this.active.values())
                  this.onFinal({ ...event, final: true, status: 'disconnected' });
                this.active.clear();
                this.onFinal({
                  stream: response.result.stream,
                  seq: 0,
                  id: randomUUID(),
                  at: Date.now(),
                  role: 'system',
                  text: 'Live feed resumed; some activity is unavailable.',
                  final: true,
                  status: 'gap',
                  revision: 0,
                });
              }
            }
            if (response.event) this.accept(response.event);
          }
        } catch {
          socket.destroy();
        }
      });
      socket.on('error', () => {});
      socket.once('close', () => this.reconnect(generation));
    } catch {
      this.reconnect(generation);
    }
  }
  private reconnect(generation: number): void {
    if (this.stopped || generation !== this.generation) return;
    this.status('Live feed reconnecting');
    this.retry = setTimeout(() => void this.connect(generation), 1500);
    this.retry.unref();
  }
}

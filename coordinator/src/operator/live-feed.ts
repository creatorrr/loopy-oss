/** Display-only activity. No model context, memory writes or actuator authority. */
import { randomUUID } from 'node:crypto';
import type { Socket } from 'node:net';
import { encode } from '../protocol/protocol.js';

type RecordValue = Record<string, any>;
export interface FeedEvent {
  stream: string;
  seq: number;
  id: string;
  at: number;
  role: 'user' | 'assistant' | 'thinking' | 'system';
  text: string;
  final: boolean;
  status: string;
  revision: number;
  details?: string;
}
export interface FeedCursor {
  stream: string;
  seq: number;
}
const kinds: Record<string, FeedEvent['role']> = {
  user_text: 'user',
  assistant_text: 'assistant',
  assistant_thought: 'thinking',
};
const operational = new Set([
  'scope',
  'decision',
  'receipt',
  'interrupted',
  'video_frame_skipped',
  'transport_fault',
  'provider_context_refreshed',
  'fault',
  'connection',
  'gap',
  'body_tool_result',
]);

export class LiveFeed {
  readonly stream = randomUUID();
  private sequence = 0;
  private ring: FeedEvent[] = [];
  private active = new Map<string, FeedEvent>();
  private versions = new Map<string, number>();
  private listeners = new Set<(event: FeedEvent) => void>();
  private state = '';
  private taskStates = new Map<string, string>();

  observe(payload: RecordValue): void {
    const role = kinds[payload.kind];
    if (role && typeof payload.text === 'string') {
      const id = `${payload.session ?? 'host'}:${payload.kind}:${payload.user_utterance ?? payload.feed_utterance ?? payload.utterance ?? payload.id}`;
      const previousPartial = this.active.get(id);
      const hasText = !!payload.text.trim();
      // Empty terminal updates still close an existing partial. Retain its
      // text for display only; the original observation stays empty for memory.
      if (!hasText && (payload.provisional === true || !previousPartial)) return;
      const revision = Number(payload.revision ?? payload.spool_sequence ?? 0);
      const previous = this.versions.get(id);
      if (previous !== undefined && revision <= previous) return;
      this.versions.set(id, revision);
      while (this.versions.size > 2048) this.versions.delete(this.versions.keys().next().value!);
      this.publish({
        id,
        role,
        text: hasText ? payload.text.slice(0, 8192) : previousPartial!.text,
        final: payload.provisional !== true,
        status: payload.status ?? (payload.provisional ? 'streaming' : 'complete'),
        revision,
      });
      return;
    }
    const kind = String(payload.kind ?? payload.event ?? '');
    if (!operational.has(kind)) return;
    // Body tools also publish a full structured result. Keep the policy receipt
    // in telemetry, but do not display a second, truncated copy in the TUI.
    if (
      kind === 'receipt' &&
      payload.source === 'primary' &&
      ['move_view', 'queue_moves', 'set_emotion', 'direct_body', 'set_body_state'].includes(
        payload.action,
      )
    )
      return;
    if (kind === 'body_tool_result') {
      this.system(String(payload.result ?? ''), payload.event_id, payload.details);
      return;
    }
    if (kind === 'transport_fault') {
      const d = payload.diagnostics ?? {};
      const peer = d.rcvd_code
        ? ` · peer close ${d.rcvd_code}${d.rcvd_reason ? ': ' + d.rcvd_reason : ''}`
        : '';
      this.system(
        `Gemini ${d.phase ?? 'connection'} failed (${d.exception_type ?? 'unknown'})${peer}`,
        payload.id,
        d,
      );
      return;
    }
    const detail = Object.fromEntries(
      ['reason', 'state', 'epoch', 'revision', 'action', 'accepted', 'result', 'evidence']
        .filter((k) => payload[k] !== undefined)
        .map((k) => [k, payload[k]]),
    );
    const suffix = payload.reason ?? payload.state ?? payload.result ?? payload.action ?? '';
    this.system(
      `${kind.replaceAll('_', ' ')}${suffix ? `: ${String(suffix).slice(0, 240)}` : ''}`,
      payload.id,
      detail,
    );
  }

  snapshot(snapshot: RecordValue): void {
    const state = JSON.stringify([
      snapshot.state,
      snapshot.fault,
      snapshot.primary_fault,
      snapshot.cloud_close_phase,
      snapshot.motion_fault,
      snapshot.health_fault,
      snapshot.local_fault,
      snapshot.camera_fault,
      snapshot.perception?.faults,
      snapshot.diarization?.fault,
    ]);
    if (state !== this.state) {
      this.state = state;
      const fault =
        snapshot.fault ??
        snapshot.motion_fault ??
        snapshot.health_fault ??
        snapshot.local_fault ??
        snapshot.camera_fault ??
        snapshot.diarization?.fault;
      this.system(
        `Loopy ${snapshot.state ?? 'state unknown'}${fault ? ' · ' + (snapshot.primary_fault && snapshot.primary_fault !== fault ? snapshot.primary_fault + ' → ' : '') + String(fault) : ''}${fault === 'close_timeout' && snapshot.cloud_close_phase ? ' (' + snapshot.cloud_close_phase + ')' : ''}`,
        undefined,
        {
          state: snapshot.state,
          primary_fault: snapshot.primary_fault,
          close_phase: snapshot.cloud_close_phase,
          transport: snapshot.transport_diagnostics,
          fault:
            snapshot.fault ??
            snapshot.motion_fault ??
            snapshot.health_fault ??
            snapshot.local_fault ??
            snapshot.camera_fault,
          perception: snapshot.perception?.faults,
          diarization: snapshot.diarization?.fault,
        },
      );
    }
  }

  tasks(tasks: RecordValue[]): void {
    for (const task of tasks) {
      const value = `${task.revision}:${task.status}`;
      if (this.taskStates.get(task.id) !== value) {
        this.taskStates.set(task.id, value);
        this.system(`Task ${String(task.id).slice(0, 12)}: ${task.status}`, undefined, {
          id: task.id,
          status: task.status,
        });
      }
    }
    while (this.taskStates.size > 256) this.taskStates.delete(this.taskStates.keys().next().value!);
  }

  system(text: string, id = randomUUID(), details?: RecordValue): void {
    if (this.versions.has(id)) return;
    this.versions.set(id, 0);
    while (this.versions.size > 2048) this.versions.delete(this.versions.keys().next().value!);
    this.publish({
      id,
      role: 'system',
      text: text.slice(0, 1024),
      final: true,
      status: 'complete',
      revision: 0,
      ...(details ? { details: JSON.stringify(details).slice(0, 4096) } : {}),
    });
  }

  private publish(value: Omit<FeedEvent, 'stream' | 'seq' | 'at'>): void {
    const event = Object.freeze({
      ...value,
      stream: this.stream,
      seq: ++this.sequence,
      at: Date.now(),
    });
    if (event.final) this.active.delete(event.id);
    else this.active.set(event.id, event);
    while (this.active.size > 32) this.active.delete(this.active.keys().next().value!);
    this.ring.push(event);
    if (this.ring.length > 256) this.ring.shift();
    for (const listener of this.listeners) listener(event);
  }

  replay(cursor?: FeedCursor): { gap: boolean; events: FeedEvent[] } {
    const gap =
      !!cursor &&
      (cursor.stream !== this.stream ||
        cursor.seq < (this.ring[0]?.seq ?? 1) - 1 ||
        cursor.seq > this.sequence);
    const start = cursor && !gap ? cursor.seq : Math.max(0, this.sequence - 50);
    const events = new Map(this.ring.filter((e) => e.seq > start).map((e) => [e.seq, e]));
    for (const event of this.active.values()) events.set(event.seq, event);
    return { gap, events: [...events.values()].sort((a, b) => a.seq - b.seq) };
  }

  watch(socket: Socket, requestId: string, cursor?: FeedCursor): void {
    const send = (value: unknown) => {
      if (socket.destroyed) return;
      const packet = encode(value as object);
      if (socket.writableLength + packet.length > 1024 * 1024) {
        socket.destroy();
        return;
      }
      socket.write(packet);
    };
    socket.setTimeout(0);
    const replay = this.replay(cursor);
    send({ id: requestId, ok: true, result: { stream: this.stream, gap: replay.gap } });
    for (const event of replay.events) send({ id: requestId, event });
    const listener = (event: FeedEvent) => send({ id: requestId, event });
    this.listeners.add(listener);
    const heartbeat = setInterval(() => send({ id: requestId, heartbeat: true }), 5000);
    heartbeat.unref();
    socket.once('close', () => {
      clearInterval(heartbeat);
      this.listeners.delete(listener);
    });
  }
}

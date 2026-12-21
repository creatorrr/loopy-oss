/** Read-only, frame-matched sensor state. Pose/view retain SDK axes for geometry;
 * renderers convert readouts to right/up positive. Rulers already use display axes.
 * No transcript entries or model messages. */
import { randomUUID } from 'node:crypto';
import { requestSocket } from '../operator-client.js';
import { record } from './console-model.js';
import { stripTerminalSequences } from '@earendil-works/pi-tui';

export type HudState = {
  version: number;
  frame: number;
  awake_seconds: number | null;
  emotion_label?: string;
  pose: Record<string, number> | null;
  pose_lines: number[][];
  motion_ranges: number[][];
  view: number[];
  approximate: boolean;
  sound: number | null;
  sound_direction: boolean;
  horizontal_ruler: number[][];
  vertical_ruler: number[][];
  sound_uncertainty: number;
  direction_status: string;
  tracks: { name: string; box: number[] }[];
  voices: { name: string; spans: number[][] }[];
  overlap: boolean | null;
};
const clean = (v: unknown) =>
  stripTerminalSequences(String(v ?? ''))
    .replace(/[\r\n\t]/g, ' ')
    .slice(0, 40);
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
function vector(v: unknown, size: number): v is number[] {
  return Array.isArray(v) && v.length === size && v.every(finite);
}
export function parseHud(value: unknown): HudState {
  const s = record(value);
  const ruler = (value: unknown) =>
    value === undefined ||
    (Array.isArray(value) &&
      value.length <= 5 &&
      value.every((v) => vector(v, 2) && Math.abs(v[0]) <= 180 && v[1] >= 0 && v[1] <= 1));
  if (
    s.version !== 1 ||
    typeof s.frame !== 'number' ||
    !Number.isSafeInteger(s.frame) ||
    s.frame < 1 ||
    !(s.awake_seconds === null || (finite(s.awake_seconds) && s.awake_seconds >= 0)) ||
    !(
      s.pose === null ||
      ['roll', 'pitch', 'yaw', 'body', 'right', 'left'].every((k) => finite(record(s.pose)[k]))
    ) ||
    !Array.isArray(s.pose_lines) ||
    s.pose_lines.length > 32 ||
    !s.pose_lines.every((v) => vector(v, 4)) ||
    !Array.isArray(s.motion_ranges) ||
    ![0, 3].includes(s.motion_ranges.length) ||
    !s.motion_ranges.every((v) => vector(v, 3) && v[0] <= v[1] && v[1] <= v[2]) ||
    !Array.isArray(s.view) ||
    ![0, 3].includes(s.view.length) ||
    !s.view.every(finite) ||
    !(s.sound === null || finite(s.sound)) ||
    !finite(s.sound_uncertainty) ||
    s.sound_uncertainty < 0 ||
    s.sound_uncertainty > 180 ||
    !(s.sound_direction === undefined || typeof s.sound_direction === 'boolean') ||
    !ruler(s.horizontal_ruler) ||
    !ruler(s.vertical_ruler) ||
    !(s.overlap === null || typeof s.overlap === 'boolean') ||
    typeof s.approximate !== 'boolean' ||
    !Array.isArray(s.tracks) ||
    s.tracks.length > 8 ||
    !s.tracks.every((t) => vector(t.box, 4) && t.box.every((n: number) => n >= 0 && n <= 1)) ||
    !Array.isArray(s.voices) ||
    s.voices.length > 8 ||
    !s.voices.every(
      (v) =>
        Array.isArray(v.spans) &&
        v.spans.length <= 64 &&
        v.spans.every((p: unknown) => vector(p, 2) && p[0] >= -2 && p[1] <= 0 && p[0] < p[1]),
    )
  )
    throw new Error('Invalid sensor state');
  return {
    ...s,
    emotion_label: typeof s.emotion_label === 'string' ? clean(s.emotion_label) : undefined,
    sound_direction: s.sound_direction === true,
    horizontal_ruler: s.horizontal_ruler ?? [],
    vertical_ruler: s.vertical_ruler ?? [],
    direction_status: clean(s.direction_status),
    tracks: s.tracks.map((t) => ({ name: clean(t.name), box: t.box })),
    voices: s.voices.map((v) => ({ name: clean(v.name), spans: v.spans })),
  } as HudState;
}

export class PiHud {
  state?: HudState;
  image?: { frame: number; data: string; mime: string };
  receivedAt = 0;
  available = false;
  imageWanted = false;
  private busy = false;
  private generation = 0;
  private pending?: AbortController;
  constructor(readonly socket: string) {}
  fresh(now = Date.now()): boolean {
    return this.available && now - this.receivedAt < 2500;
  }
  stop(): void {
    this.generation++;
    this.pending?.abort();
    this.available = false;
    this.image = undefined;
  }
  async refresh(): Promise<void> {
    if (this.busy || !this.socket) return;
    this.busy = true;
    const generation = this.generation;
    const abort = new AbortController();
    this.pending = abort;
    const deadline = setTimeout(() => abort.abort(), 1400);
    const ask = async (fields = {}) =>
      record(
        await requestSocket(
          this.socket,
          { id: randomUUID(), command: 'hud_preview', ...fields },
          { newline: true, maxBytes: 32768, timeoutMs: 1200, signal: abort.signal },
        ),
      );
    try {
      const meta = await ask();
      if (!meta.accepted) throw new Error('No current HUD');
      const state = parseHud(meta.dashboard);
      if (state.frame !== meta.frame) throw new Error('Frame mismatch');
      if (generation !== this.generation) return;
      if (this.state?.frame !== state.frame || !this.available) this.receivedAt = Date.now();
      this.state = state;
      this.available = true;
      if (!this.imageWanted || this.image?.frame === state.frame) return;
      if (
        typeof meta.bytes !== 'number' ||
        !Number.isSafeInteger(meta.bytes) ||
        meta.bytes < 1 ||
        meta.bytes > 800000 ||
        typeof meta.mime_type !== 'string' ||
        !['image/jpeg', 'image/png'].includes(meta.mime_type)
      )
        return;
      const chunks: Buffer[] = [];
      let offset = 0;
      while (offset < meta.bytes) {
        const reply = await ask({ frame: state.frame, offset });
        if (!reply.accepted || reply.frame !== state.frame || typeof reply.jpeg_base64 !== 'string')
          throw new Error('Preview changed');
        const bytes = Buffer.from(reply.jpeg_base64, 'base64');
        if (!bytes.length || bytes.length > 6000 || offset + bytes.length > meta.bytes)
          throw new Error('Invalid image chunk');
        chunks.push(bytes);
        offset += bytes.length;
      }
      if (generation === this.generation)
        this.image = {
          frame: state.frame,
          data: Buffer.concat(chunks).toString('base64'),
          mime: meta.mime_type,
        };
    } catch {
      if (generation === this.generation) {
        this.available = false;
        this.image = undefined;
      }
    } finally {
      clearTimeout(deadline);
      if (this.pending === abort) this.pending = undefined;
      this.busy = false;
    }
  }
}

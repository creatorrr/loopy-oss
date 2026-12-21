import { constants } from 'node:fs';
import { open, mkdir, lstat, unlink, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import type { Modality } from './embeddings.js';

const TYPES: Record<string, Modality> = {
  'image/jpeg': 'image',
  'image/png': 'image',
  'audio/wav': 'audio',
  'audio/mpeg': 'audio',
  'video/mp4': 'video',
  'video/quicktime': 'video',
};
export interface MediaInput {
  file: string;
  mimeType: string;
  capturedAt: number;
  durationMs?: number;
  clipStartMs?: number;
  crop?: [number, number, number, number];
  frameSequence?: number;
}
export interface MediaRecord {
  id: string;
  kind: Modality;
  mimeType: string;
  capturedAt: number;
  durationMs?: number;
  clipStartMs?: number;
  crop?: [number, number, number, number];
  frameSequence?: number;
  sha256: string;
  bytes: number;
  preprocessing: string;
  revision: number;
}
export type PreparedMedia = { metadata: MediaRecord; data: Uint8Array };
/** Only explicit selections arrive here. The model never supplies a filesystem path. */
export class MediaInbox {
  private lastSweep = 0;
  constructor(readonly directory: string) {}
  async prepare(inputs: unknown): Promise<PreparedMedia[]> {
    if (inputs === undefined) return [];
    if (!Array.isArray(inputs) || inputs.length > 4)
      throw new Error('At most four selected media parts');
    await mkdir(this.directory, { recursive: true, mode: 0o700 });
    const parent = await lstat(this.directory);
    if (
      !parent.isDirectory() ||
      parent.isSymbolicLink() ||
      parent.uid !== process.getuid?.() ||
      parent.mode & 0o077
    )
      throw new Error('Media inbox must be private and owned');
    // Failed/unknown admissions can leave a staged selection. Never retain it
    // forever or treat it as a committed memory after a crash.
    if (Date.now() - this.lastSweep > 3600000) {
      this.lastSweep = Date.now();
      for (const name of (await readdir(this.directory)).slice(0, 1000)) {
        if (!/^[a-f0-9]{32}\.media$/.test(name)) continue;
        const path = join(this.directory, name);
        const stat = await lstat(path).catch(() => undefined);
        if (
          stat?.isFile() &&
          stat.uid === process.getuid?.() &&
          Date.now() - stat.mtimeMs > 86400000
        )
          await unlink(path).catch(() => {});
      }
    }
    const prepared: PreparedMedia[] = [];
    let bytes = 0;
    for (const input of inputs as MediaInput[]) {
      if (
        !input ||
        !/^[a-f0-9]{32}\.media$/.test(input.file) ||
        !TYPES[input.mimeType] ||
        !Number.isFinite(input.capturedAt) ||
        input.capturedAt < 0
      )
        throw new Error('Invalid media reference');
      const kind = TYPES[input.mimeType];
      if (
        kind !== 'image' &&
        (!Number.isFinite(input.durationMs) ||
          input.durationMs! <= 0 ||
          input.durationMs! > (kind === 'audio' ? 180000 : 120000))
      )
        throw new Error('Audio/video needs a bounded duration');
      if (
        input.clipStartMs !== undefined &&
        (!Number.isFinite(input.clipStartMs) || input.clipStartMs < 0)
      )
        throw new Error('Invalid clip offset');
      if (
        input.crop !== undefined &&
        (!Array.isArray(input.crop) ||
          input.crop.length !== 4 ||
          input.crop.some((v) => !Number.isFinite(v) || v < 0 || v > 1) ||
          input.crop[2] <= input.crop[0] ||
          input.crop[3] <= input.crop[1])
      )
        throw new Error(
          'Crop must describe the already selected image in normalized source coordinates',
        );
      const path = join(this.directory, input.file);
      const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW);
      try {
        const stat = await file.stat();
        if (
          !stat.isFile() ||
          stat.uid !== process.getuid?.() ||
          stat.mode & 0o077 ||
          stat.size < 1 ||
          stat.size > 8 * 1024 * 1024
        )
          throw new Error('Invalid selected media file');
        const data = await file.readFile();
        bytes += data.length;
        if (data.length !== stat.size || bytes > 8 * 1024 * 1024)
          throw new Error('Media byte limit exceeded');
        prepared.push({
          data,
          metadata: {
            id: 'media:' + randomUUID(),
            kind,
            mimeType: input.mimeType,
            capturedAt: input.capturedAt,
            durationMs: input.durationMs,
            clipStartMs: input.clipStartMs,
            crop: input.crop,
            frameSequence: input.frameSequence,
            sha256: createHash('sha256').update(data).digest('hex'),
            bytes: data.length,
            preprocessing: 'selected-original-v1',
            revision: 1,
          },
        });
      } finally {
        await file.close();
      }
    }
    return prepared;
  }
  async consume(inputs: MediaInput[] = []) {
    for (const input of inputs)
      if (/^[a-f0-9]{32}\.media$/.test(input.file))
        await unlink(join(this.directory, input.file)).catch(() => {});
  }
}

/** Loopy's transport, independent of Chord's service grammar. */
import fs from 'node:fs';
import { Ajv } from 'ajv';
import type { Envelope } from './protocol-types.js';
export type { Envelope } from './protocol-types.js';
export const MAX_MESSAGE = 65536;
const schema = JSON.parse(
  fs.readFileSync(new URL('../../protocol/envelope.schema.json', import.meta.url), 'utf8'),
);
const validate = new Ajv({ strict: true }).compile(schema);
export function validateEnvelope(value: unknown): asserts value is Envelope {
  if (!validate(value)) throw new Error('invalid_envelope');
}
// JSON.parse discards duplicate keys; walk the JSON token stream before parsing.
// Keys are decoded (so "a" and "\\u0061" conflict), nesting and scalar lengths bounded by framing.
export function strictParse(raw: string): Record<string, any> {
  const tokens = raw.match(/"(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^\s{}\[\]:,]+/g) ?? [];
  let i = 0;
  function value(depth: number): void {
    if (depth > 64) throw new Error('json_depth');
    const t = tokens[i++];
    if (t === '{') {
      const keys = new Set<string>();
      if (tokens[i] === '}') {
        i++;
        return;
      }
      while (i < tokens.length) {
        const key = JSON.parse(tokens[i++]);
        if (typeof key !== 'string' || keys.has(key)) throw new Error('duplicate_key');
        keys.add(key);
        if (tokens[i++] !== ':') throw new Error('json_syntax');
        value(depth + 1);
        const end = tokens[i++];
        if (end === '}') return;
        if (end !== ',') throw new Error('json_syntax');
      }
      throw new Error('json_syntax');
    }
    if (t === '[') {
      if (tokens[i] === ']') {
        i++;
        return;
      }
      while (i < tokens.length) {
        value(depth + 1);
        const end = tokens[i++];
        if (end === ']') return;
        if (end !== ',') throw new Error('json_syntax');
      }
      throw new Error('json_syntax');
    }
    const scalar = JSON.parse(t);
    if (typeof scalar === 'number' && !Number.isFinite(scalar)) throw new Error('nonfinite');
  }
  value(0);
  if (i !== tokens.length) throw new Error('json_syntax');
  const parsed = JSON.parse(raw);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed))
    throw new Error('object_required');
  return parsed;
}
export function encode(value: object): Buffer {
  const raw = Buffer.from(JSON.stringify(value));
  strictParse(raw.toString());
  if (!raw.length || raw.length > MAX_MESSAGE) throw new Error('message_size');
  const head = Buffer.alloc(4);
  head.writeUInt32BE(raw.length);
  return Buffer.concat([head, raw]);
}
export class Decoder {
  private buffer: Buffer = Buffer.alloc(0);
  feed(chunk: Buffer): Record<string, any>[] {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    const results: Record<string, any>[] = [];
    while (this.buffer.length >= 4) {
      const size = this.buffer.readUInt32BE();
      if (!size || size > MAX_MESSAGE) throw new Error('message_size');
      if (this.buffer.length < 4 + size) break;
      const raw = new TextDecoder('utf-8', { fatal: true }).decode(
        this.buffer.subarray(4, 4 + size),
      );
      results.push(strictParse(raw));
      this.buffer = this.buffer.subarray(4 + size);
    }
    if (this.buffer.length > MAX_MESSAGE + 4) throw new Error('buffer_size');
    return results;
  }
}

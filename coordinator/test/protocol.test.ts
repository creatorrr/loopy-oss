import test from 'node:test';
import assert from 'node:assert/strict';
import { Decoder, encode, strictParse, validateEnvelope } from '../src/protocol/protocol.js';

test('strict frames survive every byte split and reject duplicate decoded keys', () => {
  const value = {
    version: 1,
    kind: 'heartbeat',
    id: 'h',
    boot: 'b',
    generation: 1,
    sequence: 0,
    payload: {},
  };
  validateEnvelope(value);
  const frame = encode(value);
  for (let split = 0; split <= frame.length; split++) {
    const decoder = new Decoder();
    assert.deepEqual(
      [...decoder.feed(frame.subarray(0, split)), ...decoder.feed(frame.subarray(split))],
      [value],
    );
  }
  for (const raw of ['{"x":1,"x":2}', '{"x":1,"\\u0078":2}', '{"x":1e999}', '[]', '{"x":NaN}'])
    assert.throws(() => strictParse(raw));
  assert.throws(() => validateEnvelope({ ...value, version: 2 }));
  assert.throws(() => new Decoder().feed(Buffer.from([0, 1, 0, 1])));
  assert.throws(() => encode({ text: 'x'.repeat(65536) }));
});

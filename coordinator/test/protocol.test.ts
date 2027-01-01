import test from 'node:test';
import assert from 'node:assert/strict';
import { fitting, why } from '../src/main.js';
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

test('the log says why, and never what somebody said', () => {
  assert.match(
    why(new Error('Control sequence gap')),
    /^Control sequence gap \(protocol\.test\.ts:\d+\)$/,
  );
  for (const raw of ['{"text": something said}', '["said" "again"]'])
    try {
      JSON.parse(raw);
      assert.fail();
    } catch (error) {
      assert.match(why(error), /^SyntaxError, message withheld/);
    }
});
test('a status that is too long for one message keeps the newest', () => {
  const text = '\u0939'.repeat(1500);
  const status = {
    autonomy_enabled: true,
    conversation: Array.from({ length: 16 }, (_, at) => ({ at, text })),
    tasks: [{ id: 'one' }],
  };
  const short = fitting({ event: 'cognition_status', status });
  encode(short);
  assert.deepEqual(
    short.status.conversation.map((c: { at: number }) => c.at),
    [8, 9, 10, 11, 12, 13, 14, 15],
  );
  assert.deepEqual(short.status.tasks, status.tasks);
  assert.deepEqual(
    fitting({ event: 'cognition_status', status: { notebook: { text: text.repeat(20) } } }).status,
    {
      autonomy_enabled: false,
    },
  );
});

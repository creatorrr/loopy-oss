/** Offline-only fetch interception for scripts/coordination_e2e.py.
 * The production Node entry point, research worker, Pi Agent and OpenAI SDK run unchanged.
 * No real credentials or internet sockets are permitted by this fixture.
 */
import { appendFileSync } from 'node:fs';
import net from 'node:net';
import tls from 'node:tls';
import http from 'node:http';
import https from 'node:https';
import { syncBuiltinESMExports } from 'node:module';

if (!process.env.LOOPY_E2E_AUDIT || process.env.OPENAI_API_KEY !== 'offline-e2e-not-a-key') {
  throw new Error('The E2E preload requires its isolated synthetic credential and audit path');
}
const audit = (event) => appendFileSync(process.env.LOOPY_E2E_AUDIT, JSON.stringify(event) + '\n');
const forbidden = () => {
  audit({ kind: 'forbidden_network' });
  throw new Error('Internet transport is forbidden in the offline coordination rehearsal');
};
const connect = net.Socket.prototype.connect;
net.Socket.prototype.connect = function (...args) {
  const options = Array.isArray(args[0]) ? args[0][0] : args[0];
  if (!(typeof options === 'string' || (options && typeof options.path === 'string'))) {
    return forbidden();
  }
  return connect.apply(this, args);
};
tls.connect = http.request = https.request = http.get = https.get = forbidden;
syncBuiltinESMExports();

let serial = 0;
function streamReply(tool, text) {
  const number = ++serial;
  const item = tool
    ? {
        type: 'function_call',
        id: `fc_e2e_${number}`,
        call_id: `call_e2e_${number}`,
        name: tool,
        arguments: JSON.stringify(tool === 'research' ? { query: 'E2E nested research' } : {}),
        status: 'completed',
      }
    : {
        type: 'message',
        id: `msg_e2e_${number}`,
        role: 'assistant',
        status: 'completed',
        content: [{ type: 'output_text', text, annotations: [] }],
      };
  const response = {
    id: `resp_e2e_${number}`,
    status: 'completed',
    output: [item],
    usage: { input_tokens: 80, output_tokens: 30, total_tokens: 110 },
  };
  const events = [
    { type: 'response.created', response: { ...response, status: 'in_progress', output: [] } },
    { type: 'response.output_item.added', output_index: 0, item },
    ...(tool
      ? [
          {
            type: 'response.function_call_arguments.done',
            output_index: 0,
            arguments: item.arguments,
          },
        ]
      : [{ type: 'response.output_text.delta', output_index: 0, content_index: 0, delta: text }]),
    { type: 'response.output_item.done', output_index: 0, item },
    { type: 'response.completed', response },
  ];
  return new Response(
    events.map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join(''),
    { headers: { 'content-type': 'text/event-stream' } },
  );
}

globalThis.fetch = async (input, init = {}) => {
  const url = typeof input === 'string' || input instanceof URL ? String(input) : input.url;
  if (url !== 'https://api.openai.com/v1/responses') return forbidden();
  const body = JSON.parse(typeof init.body === 'string' ? init.body : await input.clone().text());
  const signal = init.signal ?? input.signal;
  const number = ++serial;
  audit({ kind: 'fetch', number, body });
  if (JSON.stringify(body.input).includes('[E2E_SLOW]')) {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        signal?.removeEventListener('abort', abort);
        resolve();
      }, 800);
      const abort = () => {
        clearTimeout(timer);
        audit({ kind: 'aborted', number });
        reject(new DOMException('Aborted', 'AbortError'));
      };
      if (signal?.aborted) abort();
      else signal?.addEventListener('abort', abort, { once: true });
    });
  }
  if (body.stream) {
    const outputs = body.input.filter((item) => item.type === 'function_call_output');
    return outputs.length === 0
      ? streamReply('memory_read')
      : outputs.length === 1
        ? streamReply('research')
        : streamReply(null, 'E2E Pi synthesis used saved evidence and nested research.');
  }
  return Response.json({
    status: 'completed',
    output: [
      {
        type: 'message',
        content: [
          {
            type: 'output_text',
            text: `E2E evidence: ${body.input}`,
            annotations: [
              {
                type: 'url_citation',
                url: 'https://example.org/offline-evidence',
                title: 'Synthetic source',
              },
            ],
          },
        ],
      },
    ],
  });
};

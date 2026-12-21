/** Opt-in paid synthetic probes. No robot, private images, web tools or persistent user store. */
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { deflateSync } from 'node:zlib';
import { GeminiEmbeddings } from '../dist/memory/embeddings.js';
import { createResearchWorker } from '../dist/cognition/research-worker.js';
import { parseStep } from '../dist/cognition/associative.js';

if (!process.argv.includes('--live'))
  throw new Error('Pass --live to authorize bounded paid synthetic calls');
const args = process.argv.slice(2);
const selected = args.includes('--embeddings') || args.includes('--worker');
const report = {
  evidence: 'synthetic provider behavior; not physical acceptance',
  at: new Date().toISOString(),
  probes: {},
};
const root = await mkdtemp(join(tmpdir(), 'loopy-cognition-probe-'));
function crc(buffer) {
  let value = 0xffffffff;
  for (const byte of buffer) {
    value ^= byte;
    for (let i = 0; i < 8; i++) value = value & 1 ? (value >>> 1) ^ 0xedb88320 : value >>> 1;
  }
  return (value ^ 0xffffffff) >>> 0;
}
function chunk(kind, data) {
  const content = Buffer.concat([Buffer.from(kind), data]);
  const prefix = Buffer.alloc(4),
    checksum = Buffer.alloc(4);
  prefix.writeUInt32BE(data.length);
  checksum.writeUInt32BE(crc(content));
  return Buffer.concat([prefix, content, checksum]);
}
function png(rgb) {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(64, 0);
  header.writeUInt32BE(64, 4);
  header[8] = 8;
  header[9] = 2;
  const pixels = Buffer.concat(
    Array.from({ length: 64 }, () =>
      Buffer.from([0, ...Array.from({ length: 64 }, () => rgb).flat()]),
    ),
  );
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(pixels)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}
const cosine = (a, b) => a.reduce((n, v, i) => n + v * b[i], 0);
try {
  if (!selected || args.includes('--embeddings')) {
    const model = new GeminiEmbeddings(process.env.GOOGLE_API_KEY || process.env.GEMINI_API_KEY);
    const images = [png([240, 10, 10]), png([10, 10, 240])];
    const texts = ['A completely red square.', 'A completely blue square.'];
    const vectors = { documents: [], images: [], queries: [], visualQueries: [] };
    const latencies = [];
    for (const [group, parts, purpose] of [
      ['documents', texts.map((text) => [{ text }]), 'document'],
      [
        'images',
        images.map((data) => [{ kind: 'image', mimeType: 'image/png', data }]),
        'document',
      ],
      ['queries', texts.map((text) => [{ text }]), 'query'],
      [
        'visualQueries',
        images.map((data) => [{ kind: 'image', mimeType: 'image/png', data }]),
        'query',
      ],
    ])
      for (const input of parts) {
        const start = performance.now();
        vectors[group].push(await model.embed(input, purpose, AbortSignal.timeout(15000)));
        latencies.push(Math.round(performance.now() - start));
      }
    const rankings = (queries, candidates) =>
      queries.map((q) =>
        candidates
          .map((d, i) => ({ index: i, similarity: cosine(q, d) }))
          .sort((a, b) => b.similarity - a.similarity),
      );
    report.probes.embeddings = {
      model: model.space,
      latenciesMs: latencies,
      textToImage: rankings(vectors.queries, vectors.images),
      imageToText: rankings(vectors.visualQueries, vectors.documents),
    };
    report.probes.embeddings.passed = ['textToImage', 'imageToText'].every((route) =>
      report.probes.embeddings[route].every((rank, i) => rank[0].index === i),
    );
    // Provider protocol smoke only: a synthetic tone carries no speech or room audio.
    const wav = Buffer.alloc(44 + 16000 * 2);
    wav.write('RIFF');
    wav.writeUInt32LE(wav.length - 8, 4);
    wav.write('WAVEfmt ', 8);
    wav.writeUInt32LE(16, 16);
    wav.writeUInt16LE(1, 20);
    wav.writeUInt16LE(1, 22);
    wav.writeUInt32LE(16000, 24);
    wav.writeUInt32LE(32000, 28);
    wav.writeUInt16LE(2, 32);
    wav.writeUInt16LE(16, 34);
    wav.write('data', 36);
    wav.writeUInt32LE(wav.length - 44, 40);
    for (let i = 0; i < 16000; i++)
      wav.writeInt16LE(Math.round(Math.sin((i * Math.PI * 2 * 440) / 16000) * 1000), 44 + i * 2);
    const audio = await model.embed(
      [{ kind: 'audio', mimeType: 'audio/wav', data: wav }],
      'document',
      AbortSignal.timeout(15000),
    );
    report.probes.embeddings.audio = {
      dimensions: audio.length,
      evidence: 'synthetic tone protocol, no semantic audio accuracy claim',
    };
  }
  if (!selected || args.includes('--worker')) {
    const pricing = JSON.parse(
      await readFile(
        new URL('../config/research-pricing-gpt-6.1-sol-2026-10-26.json', import.meta.url),
      ),
    );
    const worker = createResearchWorker({ model: 'gpt-6.1-sol', effort: 'medium', pricing });
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 90000);
    let calls = 0,
      ceilingMicros = 0;
    const context = {
      signal: controller.signal,
      paidCall: async (price, fn) => {
        if (++calls > 4 || !price?.verified) throw new Error('Probe call bound');
        ceilingMicros += price.ceilingMicros;
        if (ceilingMicros > 500000) throw new Error('Probe cost bound');
        return (await fn()).value;
      },
      readMemories: async () => [
        {
          id: 'synthetic-report',
          text: 'The user proposed calling the imaginary paper boat Minnow.',
          source: 'user_report',
          revision: 1,
        },
      ],
      progress: async () => {},
    };
    const start = performance.now();
    try {
      const first = {
        id: 'synthetic-first',
        kind: 'association',
        origin: 'autonomous',
        complex: true,
        association: { paidCalls: 0 },
        prompt: JSON.stringify({
          thread: {
            subject: 'Small imaginary expeditions',
            kind: 'imagination',
            account: 'Authored seed: a tiny expedition; no shared voyage has happened.',
            resume: 'Imagine a destination.',
          },
          instruction:
            'Develop an imagined paper-boat trip. Return JSON only: account (<=2000), resume (<=500), kind: imagination, continuation: rest, progress: development, optional offer (<=500). Distinguish fictional content from observed events.',
        }),
      };
      report.probes.association = { model: 'gpt-6.1-sol', raw: [] };
      async function step(task) {
        const value = (await worker(task, context)).text;
        report.probes.association.raw.push(value);
        return parseStep(value);
      }
      const a = await step(first);
      const second = {
        ...first,
        id: 'synthetic-return',
        prompt: JSON.stringify({
          thread: a,
          userContribution: 'Let us call the paper boat Minnow. This is still imaginary.',
          instruction:
            'Resume this interest after interruption, preserving the user contribution and imagination label. Return the same JSON contract; do not restart the introduction.',
        }),
      };
      const b = await step(second);
      const baseline = await step({
        ...first,
        id: 'synthetic-baseline',
        prompt: JSON.stringify({
          userContribution: 'Let us call the imaginary paper boat Minnow.',
          instruction: JSON.parse(first.prompt).instruction,
        }),
      });
      report.probes.association = {
        model: 'gpt-6.1-sol',
        calls,
        reservedCeilingMicros: ceilingMicros,
        latencyMs: Math.round(performance.now() - start),
        initial: a,
        resumed: b,
        oneShotBaseline: baseline,
        contractPassed:
          a.kind === 'imagination' &&
          b.kind === 'imagination' &&
          /Minnow/i.test(b.account + b.resume),
        comparison:
          'Matched synthetic contribution. Outputs retained for human comparison; no personality-quality verdict.',
      };
    } finally {
      clearTimeout(timer);
      controller.abort();
    }
  }
} catch (error) {
  report.error = error.message;
  process.exitCode = 1;
} finally {
  await rm(root, { recursive: true, force: true });
}
const output = args.indexOf('--output');
if (output >= 0) await writeFile(args[output + 1], JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report, null, 2));

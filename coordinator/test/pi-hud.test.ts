import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chmod, mkdtemp, rm } from 'node:fs/promises';
import { createServer, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { once } from 'node:events';
import { visibleWidth, setCapabilities, getCapabilities } from '@earendil-works/pi-tui';
import { PiHud, parseHud } from '../src/operator/pi-hud.js';
import { createHudView, sensorLines } from '../src/operator/pi-hud-view.js';
const fixture = () =>
  JSON.parse(readFileSync(new URL('./fixtures/hud.json', import.meta.url), 'utf8'));
test('native indicators preserve width, unknown direction, aliases and awake time', () => {
  const state = parseHud(fixture()),
    hud = { state, fresh: () => true };
  for (const width of [20, 40, 80, 120])
    assert(sensorLines(hud, width, true).every((line) => visibleWidth(line) <= width));
  const body = sensorLines(hud, 100, true).join('\n');
  for (const term of [
    'FRAME 104 / 1.6 MIN AWAKE',
    'PERSON A',
    'VOICE 1',
    'HEAD TURN',
    'HEAD TILT',
    'TORSO',
  ])
    assert(body.includes(term), term);
  assert(/[\u2801-\u28ff]/u.test(body));
  assert(!body.includes('P74') && !body.includes('D30'));
  assert(!body.includes('SOUND') && !body.includes('UNCALIBRATED'));
  assert.deepEqual(sensorLines({ state, fresh: () => false }, 80), [
    'LOOPY SENSORS · UNAVAILABLE / STALE',
  ]);
});
test('sound is opt-in and ruler labels use right/up positive', () => {
  const state = parseHud({
    ...fixture(),
    horizontal_ruler: [
      [-40, 0.05],
      [-20, 0.25],
      [0, 0.5],
      [20, 0.75],
      [40, 0.95],
    ],
    vertical_ruler: [
      [30, 0.05],
      [15, 0.25],
      [0, 0.5],
      [-15, 0.75],
      [-30, 0.95],
    ],
  });
  const body = sensorLines({ state, fresh: () => true }, 120, true).join('\n');
  assert(body.includes('LEFT -40  -20  0  +20  +40 RIGHT'));
  assert(body.includes('UP +30  +15  0  -15  -30 DOWN'));
  assert(body.includes('HEAD TURN -10°'));
  assert(body.includes('HEAD TILT +9°'));
  const enabled = sensorLines(
    { state: { ...state, sound_direction: true }, fresh: () => true },
    120,
    true,
  ).join('\n');
  assert(enabled.includes('UNCALIBRATED') && enabled.includes('CAMERA / SOUND'));
  // A sound bearing draws the sector and its front/back mirror in the view.
  const braille = (text: string) => (text.match(/[\u2801-\u28ff]/gu) ?? []).length;
  const quiet = sensorLines(
    { state: { ...state, sound_direction: true, sound: null }, fresh: () => true },
    120,
    true,
  ).join('\n');
  const heard = sensorLines(
    { state: { ...state, sound_direction: true, sound: 40 }, fresh: () => true },
    120,
    true,
  ).join('\n');
  assert(braille(heard) > braille(quiet));
});
test('malformed state is rejected and labels cannot inject terminal controls', () => {
  for (const patch of [
    { frame: -1 },
    { view: [NaN, 1, 2] },
    { motion_ranges: [[10, 0, -10]] },
    { pose_lines: Array(100).fill([0, 0, 1, 1]) },
    { horizontal_ruler: [[1, 2]] },
    { sound_direction: 'yes' },
  ])
    assert.throws(() => parseHud({ ...fixture(), ...patch }));
  const source = fixture();
  source.tracks[0].name = 'PERSON\x1b[31m\nA';
  const parsed = parseHud(source);
  assert(!parsed.tracks[0].name.includes('\x1b') && !parsed.tracks[0].name.includes('\n'));
});
test('read-only poll assembles one matching image and stops stale data on error', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'loopy-hud-'));
  await chmod(dir, 0o700);
  const path = join(dir, 'control.sock'),
    requests: Record<string, unknown>[] = [],
    sockets = new Set<Socket>();
  const image = Buffer.alloc(7000, 42);
  let unavailable = false;
  const server = createServer((socket) => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    let raw = '';
    socket.on('data', (chunk) => {
      raw += chunk.toString();
      if (!raw.includes('\n')) return;
      const request = JSON.parse(raw);
      requests.push(request);
      const response = unavailable
        ? { accepted: false }
        : request.offset === undefined
          ? {
              accepted: true,
              frame: 104,
              dashboard: fixture(),
              bytes: image.length,
              mime_type: 'image/jpeg',
            }
          : {
              accepted: true,
              frame: 104,
              jpeg_base64: image.subarray(request.offset, request.offset + 6000).toString('base64'),
            };
      socket.end(JSON.stringify({ id: request.id, ...response }) + '\n');
    });
  });
  server.listen(path);
  await once(server, 'listening');
  await chmod(path, 0o600);
  t.after(async () => {
    for (const s of sockets) s.destroy();
    await new Promise<void>((r) => server.close(() => r()));
    await rm(dir, { recursive: true, force: true });
  });
  const hud = new PiHud(path);
  hud.imageWanted = true;
  await hud.refresh();
  assert(hud.fresh());
  assert.equal(hud.state?.frame, 104);
  assert.deepEqual(Buffer.from(hud.image!.data, 'base64'), image);
  assert(requests.every((r) => r.command === 'hud_preview'));
  assert.equal(requests.length, 3);
  unavailable = true;
  await hud.refresh();
  assert(!hud.fresh());
  assert.equal(hud.image, undefined);
  hud.stop();
  assert(!hud.fresh());
});
test('expanded view closes without mutations and retains diagrams without image support', () => {
  const saved = getCapabilities();
  setCapabilities({ ...saved, images: null });
  try {
    const hud = new PiHud('');
    hud.state = parseHud(fixture());
    hud.available = true;
    hud.receivedAt = Date.now();
    let closed = false;
    const view = createHudView(hud, { requestRender() {}, terminal: { rows: 35 } }, () => {
      closed = true;
    });
    view.handleInput('i');
    assert.equal(hud.imageWanted, false);
    const lines = view.render(80);
    assert(lines.join('\n').includes('NO IMAGE SUPPORT'));
    assert(lines.join('\n').includes('HEAD TURN'));
    view.handleInput('j');
    view.handleInput('q');
    assert(closed);
    view.dispose();
    assert(!hud.imageWanted);
  } finally {
    setCapabilities(saved);
  }
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { ProcessTerminal, visibleWidth } from '@earendil-works/pi-tui';
import { ConsoleModel } from '../src/operator/console-model.js';
import { createDashboard } from '../src/operator/pi-dashboard.js';

function fixture(height = 18) {
  const model = new ConsoleModel();
  model.connection = 'Coordinator connected';
  model.update(
    {
      runtime: { state: 'asleep', motion_fault: null },
      coordination: { healthy: true },
      cognition: {
        tasks: [
          { id: 'task-1', status: 'complete', prompt: 'Compare methods', revision: 2 },
          { id: 'task-2', status: 'running', prompt: 'Check the evidence', revision: 1 },
        ],
        memories: [{ id: 'memory-1', text: 'A saved observation', provenance: 'operator' }],
        budget: { remaining: 18 },
      },
      timeline: [{ id: 'event-1', task_id: 'task-2', reason: 'admitted' }],
    },
    1000,
  );
  let renders = 0;
  let closes = 0;
  const dashboard = createDashboard(model, { requestRender: () => renders++ }, () => closes++, {
    height,
    now: () => 2000,
  });
  return { model, dashboard, renders: () => renders, closes: () => closes };
}

test('dashboard observes fresh model snapshots without owning a poller', () => {
  const { dashboard, model } = fixture();
  let output = dashboard.render(100).join('\n');
  assert.match(output, /\[Overview\]/);
  assert.match(output, /snapshot 1.0s old/);
  assert.match(output, /asleep/);
  model.update({ runtime: { state: 'engaged' } }, 1800);
  dashboard.invalidate();
  output = dashboard.render(100).join('\n');
  assert.match(output, /snapshot 0.2s old/);
  assert.match(output, /engaged/);
  assert.doesNotMatch(output, /asleep/);
});

test('native key navigation opens task details and related timeline evidence', () => {
  const { dashboard, model, renders } = fixture(30);
  dashboard.handleInput('\t');
  assert.equal(model.view, 'Timeline');
  dashboard.handleInput('\t');
  assert.equal(model.view, 'Tasks');
  dashboard.render(100);
  dashboard.handleInput('\u001b[B');
  assert.match(dashboard.render(100).join('\n'), /› task-2/);
  dashboard.handleInput('\r');
  const detail = dashboard.render(100).join('\n');
  assert.match(detail, /Details: task-2/);
  assert.match(detail, /Related timeline entries/);
  assert.match(detail, /admitted/);
  dashboard.handleInput('\u007f');
  assert.doesNotMatch(dashboard.render(100).join('\n'), /Details:/);
  dashboard.handleInput('\u001b[Z');
  assert.equal(model.view, 'Timeline');
  dashboard.handleInput('\u001b[Z');
  dashboard.handleInput('\u001b[Z');
  assert.equal(model.view, 'Memory');
  assert.match(dashboard.render(100).join('\n'), /saved observation/);
  assert.ok(renders() >= 8);
});

test('details retain identity across refresh and do not inspect a replacement item', () => {
  const { dashboard, model } = fixture();
  model.local({ local: 'view', value: 'tasks' });
  dashboard.render(80);
  dashboard.handleInput('\r');
  model.update({ cognition: { tasks: [{ id: 'replacement', text: 'Different item' }] } });
  const output = dashboard.render(80).join('\n');
  assert.match(output, /Details: task-1/);
  assert.match(output, /no longer in the latest snapshot/);
  assert.doesNotMatch(output, /Different item/);
});

test('page scrolling is bounded and remains usable after a snapshot shrinks', () => {
  const { dashboard, model } = fixture(8);
  model.local({ local: 'view', value: 'tasks' });
  model.update({
    cognition: {
      tasks: Array.from({ length: 35 }, (_, i) => ({ id: `task-${i}`, status: 'running' })),
    },
  });
  const start = dashboard.render(80).join('\n');
  assert.match(start, /› task-0 /);
  dashboard.handleInput('\u001b[6~');
  const next = dashboard.render(80).join('\n');
  assert.doesNotMatch(next, /task-0 /);
  assert.match(next, /› task-5 /);
  dashboard.handleInput('\u001b[5~');
  assert.match(dashboard.render(80).join('\n'), /› task-0 /);
  for (let i = 0; i < 20; i++) {
    dashboard.handleInput('\u001b[6~');
    dashboard.render(80);
  }
  assert.match(dashboard.render(80).join('\n'), /task-34 /);
  model.update({ cognition: { tasks: [{ id: 'only-one' }] } });
  assert.match(dashboard.render(80).join('\n'), /› only-one/);
});

test('content cannot emit control sequences or exceed terminal width and height', () => {
  const { dashboard, model } = fixture(7);
  model.connection = 'Connected\nspoofed line\u001b]52;c;malicious\u0007\u001b[2J\u009b\u202e';
  model.notice = 'Notice\nwith an extra line\tand title\u001b]0;bad\u0007';
  model.local({ local: 'view', value: 'memory' });
  model.update({
    cognition: { memories: [{ id: '世界'.repeat(30), text: 'abc\u001b[2J\nnext\u202e' }] },
  });
  for (const width of [1, 2, 5, 20, 80]) {
    const lines = dashboard.render(width);
    assert.ok(lines.length <= 7);
    assert.ok(lines.every((line) => visibleWidth(line) <= width));
    assert.ok(
      lines.every((line) => !/[\u0000-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/.test(line)),
    );
  }
  assert.deepEqual(dashboard.render(0), ['']);
});

test('height is recalculated on resize and invalid dimensions stay bounded', () => {
  const model = new ConsoleModel();
  let height = 20;
  const dashboard = createDashboard(model, { requestRender() {} }, () => {}, {
    height: () => height,
  });
  assert.ok(dashboard.render(50).length <= 20);
  height = 3;
  assert.ok(dashboard.render(50).length <= 3);
  assert.match(dashboard.render(50).join('\n'), /Esc\/q: close/);
  height = 1;
  assert.equal(dashboard.render(50).length, 1);
  height = Number.NaN;
  assert.ok(dashboard.render(Number.NaN).length <= 18);
});

test('close keys only finish the component once; disposal never shuts down Pi or Loopy', () => {
  for (const key of ['\u001b', 'q', '\u0003']) {
    const { dashboard, closes, model } = fixture();
    const snapshot = structuredClone(model.snapshot);
    dashboard.handleInput(key);
    dashboard.handleInput(key);
    dashboard.dispose();
    assert.equal(closes(), 1);
    assert.deepEqual(dashboard.render(80), []);
    assert.deepEqual(model.snapshot, snapshot);
  }
  const { dashboard, closes } = fixture();
  dashboard.dispose();
  dashboard.handleInput('q');
  assert.equal(closes(), 0);
});

test('component never takes over terminal streams or installs process listeners', (t) => {
  t.mock.method(ProcessTerminal.prototype, 'start', () => {
    assert.fail('Custom components must not start another terminal');
  });
  const before = {
    input: process.stdin.listenerCount('data'),
    resize: process.stdout.listenerCount('resize'),
    exit: process.listenerCount('exit'),
    signals: process.listenerCount('SIGINT'),
    raw: process.stdin.isRaw,
  };
  const { dashboard } = fixture();
  dashboard.render(80);
  dashboard.handleInput('\t');
  dashboard.invalidate();
  dashboard.handleInput('wake');
  dashboard.handleInput('sleep');
  dashboard.handleInput('full-stop');
  dashboard.handleInput('\u0003');
  dashboard.dispose();
  assert.deepEqual(
    {
      input: process.stdin.listenerCount('data'),
      resize: process.stdout.listenerCount('resize'),
      exit: process.listenerCount('exit'),
      signals: process.listenerCount('SIGINT'),
      raw: process.stdin.isRaw,
    },
    before,
  );
});

test('embedded history keeps its selected task visible after a height-only resize', () => {
  const model = new ConsoleModel();
  model.local({ local: 'view', value: 'tasks' });
  model.update({
    cognition: { tasks: Array.from({ length: 25 }, (_, i) => ({ id: `task-${i}` })) },
  });
  let height = 20;
  const dashboard = createDashboard(model, { requestRender() {} }, () => {}, {
    height: () => height,
    chrome: false,
  });
  for (let i = 0; i < 15; i++) dashboard.handleInput('\u001b[B');
  dashboard.render(80);
  height = 5;
  const lines = dashboard.render(80);
  assert.ok(lines.length <= 5);
  assert.match(lines.join('\n'), /› task-15/);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { visibleWidth, stripTerminalSequences } from '@earendil-works/pi-tui';
import { ConsoleModel } from '../src/operator/console-model.js';
import { SessionPanel, settingValue } from '../src/operator/pi-session.js';
import { createSessionDashboard, panelSize } from '../src/operator/pi-session-dashboard.js';
import { createServer } from 'node:net';
import { mkdtemp, chmod, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { once } from 'node:events';

test('local model labels distinguish model size without relabeling the interpretation gate', () => {
  assert.equal(settingValue('distill', 'reads_model'), '35B Q6_K');
  assert.equal(settingValue('q6', 'reads_model'), '27B Q6_K');
  assert.equal(settingValue('distill', 'behavior_gate'), 'distill');
});

function fixture() {
  const panel = new SessionPanel('/tmp/unused-session-test.sock');
  panel.base = { sounds: false, er: 'off', behavior: 'off', camera: true };
  panel.draft = structuredClone(panel.base);
  panel.snapshot = {
    config: { revision: 2, settings: panel.base },
    manager: { managed: true },
    runtime: { state: 'asleep', resources_closed: true },
    features: [
      { key: 'sounds', label: 'Sounds', state: 'Ready', effect: 'restart', kind: 'boolean' },
      {
        key: 'er',
        label: 'Robotics ER',
        state: 'Off',
        effect: 'restart',
        choices: ['off', 'shadow', 'on'],
        kind: 'text',
      },
    ],
  };
  panel.fresh = true;
  panel.receivedAt = Date.now();
  panel.revision = 2;
  return panel;
}

test('draft edits are local and previews list restart causes', () => {
  const panel = fixture();
  panel.set('sounds', true);
  assert.equal(panel.base.sounds, false);
  assert.equal((panel.snapshot.config as any).settings.sounds, false);
  assert.deepEqual(panel.changes(), ['sounds']);
  assert.match(panel.preview().join('\n'), /1 changes; 1 require restart/);
  assert.match(panel.preview().join('\n'), /Sounds: Off → On · restart/);
  panel.discard();
  assert.equal(panel.changes().length, 0);
});

test('dependent mode changes are visible in the same draft', () => {
  const panel = fixture();
  panel.set('behavior', 'on');
  panel.set('er', 'on');
  assert.equal(panel.draft.behavior, 'off');
  panel.set('autonomy', true);
  assert.equal(panel.draft.cognition, true);
  assert.equal(panel.draft.memory, true);
  assert.equal(panel.draft.coordination, 'chord');
});

test('separate Pi windows never share unapplied edits', () => {
  const first = fixture(),
    second = fixture();
  first.set('sounds', true);
  assert.equal(second.draft.sounds, false);
});

test('dashboard toggles, shows Apply preview, and supports narrow terminals', () => {
  const panel = fixture(),
    model = new ConsoleModel();
  let closes = 0;
  const dashboard = createSessionDashboard(panel, model, { requestRender() {} }, () => closes++, {
    height: () => 32,
  });
  dashboard.handleInput('\t');
  dashboard.handleInput(' ');
  assert.equal(panel.draft.sounds, true);
  dashboard.handleInput('a');
  assert.match(dashboard.render(120).join('\n'), /1 require restart/);
  assert.match(dashboard.render(120).join('\n'), /Enter: confirm/);
  dashboard.handleInput('\u001b');
  assert.equal(closes, 0);
  panel.receivedAt = Date.now() - 5000;
  assert.match(dashboard.render(120).join('\n'), /Unknown/);
  for (const width of [1, 20, 80]) {
    for (const line of dashboard.render(width)) assert.ok(visibleWidth(line) <= width);
  }
  dashboard.handleInput('\u001b');
  assert.equal(closes, 1);
});

test('Apply sends one complete revision-checked request, not individual edits', async () => {
  const panel = fixture();
  panel.set('sounds', true);
  const submitted: any[] = [];
  panel.mutate = async (command, fields) => {
    submitted.push({ command, fields });
  };
  await panel.submitApply();
  assert.equal(submitted.length, 1);
  assert.equal(submitted[0].command, 'apply');
  assert.equal(submitted[0].fields.expected_revision, 2);
  assert.equal(submitted[0].fields.settings.sounds, true);
});

test('full feature catalog crosses the manager socket without the legacy 16KB limit', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'loopy-panel-'));
  await chmod(dir, 0o700);
  const path = join(dir, 'manager.sock');
  const settings = { sounds: false };
  const features = Array.from({ length: 70 }, (_, i) => ({
    key: `feature_${i}`,
    label: 'A detailed feature',
    description: 'x'.repeat(500),
    effect: 'restart',
  }));
  const server = createServer((socket) =>
    socket.once('data', () => {
      socket.end(
        JSON.stringify({ ok: true, result: { config: { revision: 1, settings }, features } }) +
          '\n',
      );
    }),
  );
  server.listen(path);
  await once(server, 'listening');
  await chmod(path, 0o600);
  try {
    const panel = new SessionPanel(path);
    await panel.refresh();
    assert.equal(panel.fresh, true);
    assert.equal(panel.features().length, 70);
  } finally {
    server.close();
    await once(server, 'close');
    await rm(dir, { recursive: true, force: true });
  }
});

const down = '\u001b[B';
const enter = '\r';
const escape = '\u001b';
function screen(dashboard: ReturnType<typeof createSessionDashboard>, width = 104) {
  return dashboard.render(width).map(stripTerminalSequences).join('\n');
}
function ui(panel = fixture(), height = () => 32) {
  let closes = 0;
  const dashboard = createSessionDashboard(
    panel,
    new ConsoleModel(),
    { requestRender() {} },
    () => closes++,
    { height },
  );
  return { panel, dashboard, closes: () => closes };
}

test('freshness applies to Overview, feature values and measured motor errors', () => {
  const { panel, dashboard } = ui();
  Object.assign(panel.snapshot.runtime as object, {
    hardware: { age_seconds: 0.1, motors: [{ name: 'right antenna', torque: true, error: 1 }] },
  });
  assert.match(screen(dashboard), /Asleep/);
  panel.receivedAt -= 5000;
  const overview = screen(dashboard);
  assert.match(overview, /Unknown/);
  assert.doesNotMatch(overview, /Asleep|No faults reported|Voice session closed/);
  dashboard.handleInput('2');
  assert.doesNotMatch(screen(dashboard), /Ready/);
  dashboard.handleInput('3');
  assert.match(screen(dashboard), /torque Unknown.*error Unknown/);
  assert.doesNotMatch(screen(dashboard), /torque On|error 1/);
});

test('theme styles survive while terminal escapes in external data are removed', async () => {
  const { getThemeByName } = await import(
    new URL(
      './modes/interactive/theme/theme.js',
      import.meta.resolve('@earendil-works/pi-coding-agent'),
    ).href
  );
  for (const name of ['dark', 'light']) {
    const panel = fixture();
    panel.features()[0].label = '\u001b]52;c;bad\u0007Sounds\u001b[2J\u202e';
    const dashboard = createSessionDashboard(
      panel,
      new ConsoleModel(),
      { requestRender() {} },
      () => {},
      { theme: getThemeByName(name), height: () => 32 },
    );
    dashboard.handleInput('2');
    const output = dashboard.render(104).join('\n');
    assert.match(output, /\u001b\[/, 'trusted theme styling remains');
    assert.doesNotMatch(output, /\u001b\]52|\u001b\[2J|\u202e/);
    assert.match(stripTerminalSequences(output), /Sounds/);
    assert.ok(dashboard.render(104).every((line) => visibleWidth(line) <= 104));
  }
});

test('wrapped selection stays visible, survives tabs and resize, and rows stay bounded', () => {
  let height = 24;
  const { panel, dashboard } = ui(fixture(), () => height);
  panel.snapshot.features = Array.from({ length: 20 }, (_, i) => ({
    key: `long_${i}`,
    label: `Feature ${i} with a long descriptive name`,
    kind: 'boolean',
    state: 'Ready',
    effect: 'restart',
  }));
  dashboard.handleInput('2');
  for (let i = 0; i < 15; i++) {
    dashboard.handleInput(down);
    dashboard.render(44);
  }
  assert.match(screen(dashboard, 44), /› Feature 15/);
  dashboard.handleInput('1');
  dashboard.render(104);
  dashboard.handleInput('2');
  assert.match(screen(dashboard, 104), /› Feature 15/);
  height = 16;
  assert.match(screen(dashboard, 104), /› Feature 15/);
  assert.match(screen(dashboard, 44), /› Feature 15/);
  for (const width of [1, 20, 44, 80, 104]) {
    const rendered = dashboard.render(width);
    assert.ok(rendered.length <= height);
    assert.ok(rendered.every((line) => visibleWidth(line) <= width));
  }
  assert.deepEqual(panelSize(180, 50), { width: 104, height: 32 });
  assert.deepEqual(panelSize(60, 20), { width: 56, height: 16 });
});

test('native input owns shortcut keys, validates numbers and cancels back to the panel', () => {
  const { panel, dashboard, closes } = ui();
  panel.snapshot.features = [
    { key: 'path', label: 'Wake model file', kind: 'text', advanced: true },
    { key: 'count', label: 'Count', kind: 'number', advanced: true },
  ];
  dashboard.handleInput('4');
  dashboard.handleInput(enter);
  for (const char of 'rad?123') dashboard.handleInput(char);
  assert.match(screen(dashboard), /Edit Wake model file/);
  dashboard.handleInput(enter);
  assert.equal(panel.draft.path, 'rad?123');
  dashboard.handleInput(down);
  dashboard.handleInput(enter);
  dashboard.handleInput('x');
  dashboard.handleInput(enter);
  assert.equal(panel.draft.count, undefined);
  assert.match(screen(dashboard), /valid number/);
  dashboard.handleInput(escape);
  assert.equal(closes(), 0);
  dashboard.handleInput(escape);
  assert.equal(closes(), 1);
});

test('Apply confirms once; help and details cancel without closing or discarding drafts', async () => {
  const { panel, dashboard, closes } = ui();
  let applies = 0;
  panel.submitApply = async () => {
    applies++;
  };
  panel.set('sounds', true);
  dashboard.handleInput('?');
  assert.match(screen(dashboard), /Navigation/);
  dashboard.handleInput(escape);
  dashboard.handleInput('i');
  assert.match(screen(dashboard), /Saved revision/);
  dashboard.handleInput(escape);
  dashboard.handleInput('a');
  dashboard.handleInput(escape);
  assert.equal(applies, 0);
  dashboard.handleInput('a');
  dashboard.handleInput(enter);
  assert.equal(applies, 1);
  assert.equal(closes(), 0);
  assert.equal(panel.draft.sounds, true);
});

test('blocked features expose a remedy in details and a readable retry hint', () => {
  const { panel, dashboard } = ui();
  Object.assign(panel.features()[0], {
    state: 'Blocked',
    reason: 'pricing_expired',
    remedy: 'Update the pricing card. Expired cards are not extended.',
    description: 'Run saved-context background work.',
  });
  dashboard.handleInput('2');
  assert.match(screen(dashboard), /Blocked/);
  assert.match(screen(dashboard), /r: Retry/);
  dashboard.handleInput('i');
  assert.match(screen(dashboard), /Expired cards are not extended/);
});

test('readable outcomes distinguish admission, rejection and unknown results; details keep receipt', () => {
  const panel = fixture();
  panel.basicResult('wake', { ok: true, result: { accepted: true } }, 'receipt-123');
  assert.match(panel.notice, /Wake requested/);
  assert.doesNotMatch(panel.notice, /completed|receipt-123/);
  assert.match(panel.details.join('\n'), /receipt-123/);
  panel.basicResult(
    'wake',
    { ok: true, result: { accepted: false, reason: 'robot_unavailable' } },
    'receipt-456',
  );
  assert.match(panel.notice, /not accepted/);
  panel.basicResult('sleep', { ok: false, error: 'outcome_unknown' }, 'receipt-789');
  assert.equal(panel.noticeKind, 'warning');
  assert.match(panel.notice, /Outcome unknown/);
  panel.doctorResult({
    ok: true,
    result: {
      checks: [
        { name: 'pricing', ok: false, hint: 'Update pricing card' },
        { name: 'build', ok: true },
      ],
    },
  });
  assert.match(panel.notice, /1 checks need attention/);
  assert.match(panel.details.join('\n'), /Update pricing card/);
});

test('a recovered blocked feature previews loaded-to-desired values, not a fake no-op', () => {
  const panel = fixture();
  panel.base.sounds = panel.draft.sounds = true;
  Object.assign(panel.features()[0], { applied: false, pending: true });
  assert.match(panel.preview().join('\n'), /Sounds: Off → On/);
});

test('paging keeps an actionable selection visible rather than acting on a hidden row', () => {
  const { panel, dashboard } = ui(fixture(), () => 20);
  panel.snapshot.features = Array.from({ length: 30 }, (_, i) => ({
    key: `setting_${i}`,
    label: `Setting ${i}`,
    kind: 'boolean',
    state: 'Off',
  }));
  dashboard.handleInput('2');
  dashboard.render(60);
  dashboard.handleInput('\u001b[6~');
  const output = screen(dashboard, 60);
  const selected = /› Setting (\d+)/.exec(output);
  assert.ok(selected);
  assert.ok(Number(selected[1]) > 0);
  dashboard.handleInput(' ');
  assert.equal(panel.draft[`setting_${selected[1]}`], true);
  assert.equal(panel.draft.setting_0, undefined);
});

test('pending manager feedback does not gate direct sleep and interrupt', async () => {
  const { panel, dashboard } = ui();
  panel.pending = 'restart-receipt';
  const commands: string[] = [];
  panel.basic = async (command) => {
    commands.push(command);
  };
  dashboard.handleInput(down);
  dashboard.handleInput(enter);
  dashboard.handleInput(down);
  dashboard.handleInput(enter);
  assert.deepEqual(commands, ['sleep', 'interrupt']);
});

test('another window restarting keeps the draft and reports when Apply is available', async () => {
  const panel = fixture();
  let managerProgress = 'starting local model';
  const calls: string[] = [];
  panel.call = async (command) => {
    calls.push(command);
    return {
      ok: true,
      result: {
        ...panel.snapshot,
        manager: { managed: false, progress: managerProgress },
        config: {
          revision: 2,
          settings: { sounds: false, er: 'off', behavior: 'off', camera: true },
        },
      },
    };
  };
  await panel.refresh();
  panel.set('sounds', true);
  await panel.submitApply();
  assert.equal(panel.draft.sounds, true);
  assert.equal(panel.base.sounds, false);
  assert.equal(panel.pending, undefined);
  assert.equal(panel.noticeKind, 'warning');
  assert.match(panel.notice, /starting local model.*draft is kept/);
  assert.equal(calls.includes('apply'), false);
  managerProgress = 'idle';
  await panel.refresh();
  assert.match(panel.notice, /Session is ready.*review and Apply/);
  assert.equal(panel.draft.sounds, true);
  assert.equal(calls.includes('apply'), false); // Never automatically replay a mutation.
});

test('an operation admitted after the last snapshot is a wait notice rather than Apply failed', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'loopy-apply-busy-'));
  await chmod(directory, 0o700);
  const initial = fixture();
  const panel = new SessionPanel(join(directory, 'manager.sock'));
  Object.assign(panel, {
    base: initial.base,
    draft: initial.draft,
    snapshot: initial.snapshot,
    revision: initial.revision,
  });
  try {
    panel.set('sounds', true);
    panel.call = async () => ({
      ok: false,
      error: 'operation_in_progress',
      hint: 'Restart in progress: starting local model. No changes applied; retry when it finishes.',
    });
    await panel.submitApply();
    assert.equal(panel.noticeKind, 'warning');
    assert.match(panel.notice, /Restart in progress/);
    assert.doesNotMatch(panel.notice, /Apply failed/);
    assert.equal(panel.draft.sounds, true);
    assert.equal(panel.base.sounds, false);
    assert.equal(panel.pending, undefined);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

import type { Theme } from '@earendil-works/pi-coding-agent';
import {
  Input,
  matchesKey,
  stripTerminalSequences,
  truncateToWidth,
  visibleWidth,
  wrapTextWithAnsi,
  type Component,
} from '@earendil-works/pi-tui';
import { record, rows, safeText, type ConsoleModel, type JsonRecord } from './console-model.js';
import { createDashboard } from './pi-dashboard.js';
import { SessionPanel, settingValue } from './pi-session.js';

const views = ['Overview', 'Features', 'Hardware', 'Setup', 'Timeline', 'Tasks', 'Memory'];
const operations = [
  ['wake', 'Wake', 'Robot', 'Wake Loopy and open the voice session.'],
  [
    'sleep',
    'Sleep',
    'Robot',
    'Tuck Loopy and close the voice session. Background tasks may continue.',
  ],
  ['interrupt', 'Interrupt', 'Robot', 'Interrupt the current response.'],
  ['start', 'Start session', 'Session', 'Start asleep, or attach to the existing session.'],
  [
    'stop',
    'Stop session',
    'Session',
    'Tuck and stop the application and workers. Motor torque is separate.',
  ],
  ['restart', 'Restart session', 'Session', 'Tuck, restart once, and leave Loopy asleep.'],
  [
    'autonomy_pause',
    'Pause autonomy',
    'Autonomy',
    'Pause self-directed research and note consolidation; cancel active autonomous jobs. Explicit research requests stay separate. Saved settings do not change.',
  ],
  [
    'autonomy_resume',
    'Resume autonomy',
    'Autonomy',
    'Resume self-directed research and note consolidation during quiet time or sleep. Requires Autonomous work in Features; does not enable robot movement.',
  ],
  [
    'apply',
    'Review & Apply',
    'Pending changes',
    'Review all changes and restart requirements before applying.',
  ],
  ['discard', 'Discard draft', 'Pending changes', 'Discard only this Pi window’s unapplied edits.'],
];
const hardware = [
  ['inspect', 'Refresh motor readings', 'Read the measured torque and error flags for each motor.'],
  [
    'release_antennas',
    'Release both antennas',
    'Turn off antenna torque. Head support stays enabled.',
  ],
  [
    'enable_motors',
    'Enable motors',
    'Pin measured positions before enabling torque. Motion settings stay separate.',
  ],
  [
    'release_all',
    'Sleep & release all motors',
    'Tuck and verify the resting position before releasing torque.',
  ],
  [
    'recover_motors',
    'Recheck after power cycle',
    'Check faults and enable from measured positions. This does not clear overloads.',
  ],
];
const help = [
  'Navigation',
  'Tab / Shift+Tab   Next / previous view',
  '1–7              Jump to a view',
  '↑ / ↓            Select a row',
  'PgUp / PgDn      Scroll a page',
  'Settings',
  'Space            Toggle On/Off or cycle choices',
  'Enter            Edit a value or run an action',
  'a                Review Apply; Enter confirms once',
  'Esc              Cancel editing or return to the panel',
  'Tools',
  'r                Recheck readiness (does not apply settings)',
  'd                Run Doctor',
  'i                Full details and latest command receipt',
  '?                This help',
  'Esc / q          Close the panel and return to Pi',
  '',
  'Drafts belong to this Pi window. Closing the panel keeps them; exiting Pi discards them.',
  'Closing this panel leaves Loopy running. Sleep, application stop, and motor torque are separate states.',
];

type Palette = Pick<Theme, 'fg' | 'bg' | 'bold'>;
export interface SessionDashboardOptions {
  theme?: Palette;
  height?: () => number;
  now?: () => number;
}
const plain: Palette = {
  fg: (_color, text) => text,
  bg: (_color, text) => text,
  bold: (text) => text,
};
// Sanitize data before adding our own trusted theme escapes.
function clean(value: unknown): string {
  return safeText(stripTerminalSequences(String(value ?? ''))).replace(/\t/g, '  ');
}
function oneLine(value: unknown): string {
  return clean(value).replace(/\n/g, ' ');
}

export function panelSize(columns: number, rows: number): { width: number; height: number } {
  return {
    width: Math.max(1, Math.min(104, columns - (columns > 8 ? 4 : 0))),
    height: Math.max(1, Math.min(32, rows - (rows > 8 ? 4 : 0))),
  };
}

/** Pi owns the terminal, polling and lifecycle. This component owns only local UI state. */
export function createSessionDashboard(
  panel: SessionPanel,
  model: ConsoleModel,
  tui: { requestRender(): void },
  done: () => void,
  options: SessionDashboardOptions = {},
): Component & { handleInput(data: string): void; dispose(): void; focused: boolean } {
  const theme = options.theme ?? plain;
  const now = options.now ?? Date.now;
  let view = 0,
    closed = false,
    modal: 'apply' | 'help' | 'details' | undefined;
  let modalScroll = 0,
    pageSize = 10,
    contentLength = 0,
    lastWidth = 0,
    lastHeight = 0,
    follow = true;
  let editor: Input | undefined, editRow: JsonRecord | undefined;
  const cursors = views.map(() => 0),
    scrolls = views.map(() => 0);
  const legacy = new Map<number, ReturnType<typeof createDashboard>>();
  const height = () =>
    Math.max(1, Math.floor(options.height?.() ?? panelSize(104, process.stdout.rows || 24).height));
  let legacyHeight = 12;
  let renderedSpans: Array<{ start: number; end: number }> = [];
  const values = () => panel.features().filter((f) => (view === 3 ? f.advanced : !f.advanced));
  const wrap = (text: string, width: number) => wrapTextWithAnsi(text, Math.max(1, width));
  const fit = (text: string, width: number) => truncateToWidth(text, Math.max(0, width), '…');
  const pad = (text: string, width: number) => {
    const short = fit(text, width);
    return short + ' '.repeat(Math.max(0, width - visibleWidth(short)));
  };
  const muted = (text: string) => theme.fg('muted', text);
  const title = (text: string) => theme.bold(theme.fg('accent', text));
  const selected = (text: string, width: number) =>
    theme.bg('selectedBg', theme.bold(pad(text, width)));
  const stateText = (value: unknown) => {
    const text = oneLine(value ?? 'Unknown');
    const token = ['Fault', 'Failed'].includes(text)
      ? 'error'
      : ['Blocked', 'Unknown', 'Paused', 'Starting'].includes(text)
        ? 'warning'
        : ['Active', 'Ready'].includes(text)
          ? 'success'
          : 'text';
    return theme.fg(token, text);
  };
  const run = (work: Promise<unknown>) => {
    tui.requestRender();
    void work
      .catch((error) =>
        panel.report('Could not finish. Press i for details.', 'error', { error: String(error) }),
      )
      .finally(() => {
        if (!closed) tui.requestRender();
      });
  };
  const openModal = (which: typeof modal) => {
    modal = which;
    modalScroll = 0;
  };
  const changeView = (next: number) => {
    view = next;
    follow = true;
  };
  const fresh = () => panel.runtimeFresh(now());
  const runtime = () => (fresh() ? record(panel.snapshot.runtime) : {});
  function statusLines(): string[] {
    const state = runtime();
    const fault = state.motion_fault ?? state.local_fault ?? state.health_fault ?? state.fault;
    return [
      title('Status'),
      state.resources_closed === true
        ? 'Voice session closed'
        : state.resources_closed === false
          ? 'Voice session open'
          : 'Voice session: Unknown',
      !fresh()
        ? stateText('Unknown') + ' · robot telemetry unavailable'
        : fault
          ? theme.fg('error', oneLine(fault))
          : theme.fg('success', 'No faults reported'),
      `Wake word: ${fresh() ? stateText(panel.features().find((f) => f.key === 'wake')?.state ?? 'Unknown') : stateText('Unknown')}`,
      `${panel.pendingChanges().length} changes pending`,
      ...(panel.fresh &&
      panel.sampleFresh(now()) &&
      record(panel.snapshot.manager).progress !== 'idle' &&
      record(panel.snapshot.manager).progress
        ? [`Session: ${oneLine(record(panel.snapshot.manager).progress)}`]
        : []),
    ];
  }
  function detailLines(): string[] {
    if (view >= 4)
      return [
        title(views[view]),
        'Enter inspects the selected item; Backspace returns to the list.',
      ];
    const f = values()[cursors[view]];
    if (view === 1 || view === 3) {
      if (!f) return ['No settings in this view.'];
      const key = String(f.key);
      return [
        title(oneLine(f.label)),
        ...(fresh() && f.reason
          ? [
              `Reason: ${oneLine(f.reason)}`,
              `Remedy: ${oneLine(f.remedy || 'Recheck readiness for details')}`,
              '[r] Retry readiness',
            ]
          : []),
        oneLine(f.description || 'Changes stay in your draft until Apply.'),
        `Desired: ${oneLine(settingValue(panel.draft[key], key))} · Loaded: ${fresh() ? oneLine(settingValue(f.applied, key)) : 'Unknown'}`,
        `Effect: ${f.effect === 'restart' ? 'Restart required when applied' : 'Applies immediately'}`,
      ];
    }
    if (view === 2) return [title(hardware[cursors[view]][1]), hardware[cursors[view]][2]];
    return [title(operations[cursors[view]][1]), operations[cursors[view]][3]];
  }
  function allDetails(): string[] {
    return [
      ...detailLines().map(clean),
      '',
      'Session details',
      `Saved revision: ${record(panel.snapshot.config).revision ?? 'Unknown'}`,
      `Manager: ${panel.fresh && panel.sampleFresh(now()) ? 'Connected' : 'Unavailable'}`,
      `Robot telemetry: ${fresh() ? 'Fresh' : 'Unknown'}`,
      '',
      'Latest result',
      ...(panel.details.length ? panel.details : ['No command result yet.']),
    ];
  }
  function legacyView() {
    if (!legacy.has(view))
      legacy.set(
        view,
        createDashboard(model, tui, done, {
          height: () => legacyHeight,
          chrome: false,
          selected: (line, width) => selected(line, width),
        }),
      );
    model.view = views[view] as typeof model.view;
    return legacy.get(view)!;
  }
  function startEdit(row: JsonRecord) {
    if (row.available === false) {
      panel.cycle(row);
      return;
    }
    editRow = row;
    editor = new Input();
    editor.setValue(oneLine(panel.draft[String(row.key)] ?? ''));
    editor.focused = true;
    editor.onEscape = () => {
      editor = undefined;
      editRow = undefined;
    };
    editor.onSubmit = (text) => {
      const number = row.kind === 'number';
      if (number && (!text.trim() || !Number.isFinite(Number(text)))) {
        panel.report('Enter a valid number, or Esc to cancel.', 'warning');
        return;
      }
      panel.set(String(row.key), number ? Number(text) : text || null);
      editor = undefined;
      editRow = undefined;
    };
  }
  function action() {
    if (view === 0) {
      const command = operations[cursors[view]][0];
      if (command === 'apply') openModal('apply');
      else if (command === 'discard') panel.discard();
      else if (command === 'wake' || command === 'sleep' || command === 'interrupt')
        run(panel.basic(command));
      else run(panel.mutate(command));
    } else if (view === 2) run(panel.mutate('hardware', { action: hardware[cursors[view]][0] }));
    else {
      const row = values()[cursors[view]];
      if (row) {
        if (row.kind === 'boolean' || row.choices) panel.cycle(row);
        else startEdit(row);
      }
    }
  }

  return {
    focused: true,
    render(width) {
      if (closed) return [];
      width = Math.max(1, Math.floor(width));
      const maxHeight = height();
      if (width < 16 || maxHeight < 8)
        return [fit('Loopy · Esc closes', width)].slice(0, maxHeight);
      if (width !== lastWidth || maxHeight !== lastHeight) {
        follow = true;
        lastWidth = width;
        lastHeight = maxHeight;
      }
      const inner = width - 4;
      const robot = oneLine(runtime().state ?? 'Unknown');
      const age = panel.receivedAt ? Math.max(0, (now() - panel.receivedAt) / 1000) : Infinity;
      const connection =
        panel.fresh && panel.sampleFresh(now()) ? 'Connected' : 'Manager unavailable';
      const freshness = panel.sampleFresh(now())
        ? 'Updated just now'
        : Number.isFinite(age)
          ? `Stale · ${Math.floor(age)}s old`
          : 'No telemetry';
      const tabs = views.map((v, i) =>
        i === view ? theme.bg('selectedBg', title(` ${i + 1} ${v} `)) : muted(` ${i + 1} ${v} `),
      );
      const tabLines: string[] = [];
      for (const segment of tabs) {
        const last = tabLines.length - 1;
        if (last < 0 || visibleWidth(tabLines[last]) + visibleWidth(segment) + 1 > inner)
          tabLines.push(segment);
        else tabLines[last] += ' ' + segment;
      }
      const headers = [
        title('Loopy') +
          `  ${stateText(robot[0].toUpperCase() + robot.slice(1))}  ·  ${panel.pendingChanges().length} pending`,
        muted(`${connection} · ${freshness}`),
        ...tabLines,
      ];
      const footer = editor
        ? 'Enter: save draft · Esc: cancel'
        : modal === 'apply'
          ? 'Enter: confirm Apply · Esc: keep editing · PgUp/PgDn: scroll'
          : modal
            ? '↑↓ / PgUp/PgDn: scroll · Esc: back'
            : view === 1 || view === 3
              ? 'Space: change · Enter: edit · a: Apply · r: Retry · ?: help · Esc: close'
              : view >= 4
                ? '↑↓: select · Enter: inspect · Backspace: list · ?: help · Esc: close'
                : '↑↓: select · Enter: act · Tab: views · i: details · ?: help · Esc: close';
      // On short terminals reserve space for content, even when tabs/footer wrap.
      const footerLines = wrap(muted(footer), inner).slice(0, maxHeight >= 16 ? 2 : 1);
      const headerLimit = maxHeight >= 16 ? 5 : 3;
      const head = headers.slice(0, headerLimit);
      if (headers.length > headerLimit)
        head[head.length - 1] = title(`${view + 1} ${views[view]} · Tab / 1–7`);
      const notice = panel.notice
        ? theme.fg(panel.noticeKind === 'info' ? 'muted' : panel.noticeKind, oneLine(panel.notice))
        : muted('Closing this panel leaves Loopy running.');
      const available = Math.max(1, maxHeight - head.length - footerLines.length - 5);
      let lines: string[] = [];
      let spans: Array<{ start: number; end: number }> = [];
      let fixedHelp: string[] = [];
      const add = (text: string) => lines.push(...wrap(text, inner));
      const rowWidth = view === 0 && width >= 88 ? 32 : inner;
      const addRow = (text: string, index: number) => {
        const start = lines.length;
        const rendered = wrap(`${index === cursors[view] ? '›' : ' '} ${text}`, rowWidth);
        lines.push(
          ...rendered.map((line) => (index === cursors[view] ? selected(line, rowWidth) : line)),
        );
        spans[index] = { start, end: lines.length };
      };
      if (editor) {
        lines = [
          title(`Edit ${oneLine(editRow?.label)}`),
          muted('Saved to your local draft; Apply loads it.'),
          '',
          ...editor.render(inner),
        ];
      } else if (modal) {
        const text =
          modal === 'apply'
            ? ['Review changes', ...panel.preview()]
            : modal === 'help'
              ? ['Loopy controls', ...help]
              : allDetails();
        lines = text.flatMap((line, i) => wrap(i === 0 ? title(clean(line)) : clean(line), inner));
      } else if (view >= 4) {
        legacyHeight = available;
        lines = legacyView().render(inner);
      } else if (view === 0) {
        let group = '';
        operations.forEach(([, label, section], i) => {
          if (section !== group) {
            add(title(section));
            group = section;
          }
          addRow(label, i);
        });
        const right = [...statusLines(), '', ...detailLines()].flatMap((line) =>
          wrap(line, width >= 88 ? inner - 35 : inner),
        );
        if (width >= 88) {
          // Controls are short, fixed-width labels; selected row spans remain valid.
          lines = Array.from(
            { length: Math.max(lines.length, right.length) },
            (_, i) => pad(lines[i] ?? '', 32) + ' │ ' + (right[i] ?? ''),
          );
        } else {
          fixedHelp = [...statusLines().slice(1, 3), ...detailLines()].flatMap((line) =>
            wrap(line, inner),
          );
        }
      } else if (view === 1 || view === 3) {
        const table = inner >= 68;
        if (table)
          add(
            muted(
              pad('  Feature', inner - 54) +
                pad('Desired', 12) +
                pad('Loaded', 12) +
                'Status / Change',
            ),
          );
        values().forEach((f, i) => {
          const key = String(f.key),
            pending = panel.pendingChanges().includes(key);
          const desired = oneLine(settingValue(panel.draft[key], key));
          const loaded = fresh() ? oneLine(settingValue(f.applied, key)) : 'Unknown';
          const state = fresh() ? String(f.state) : 'Unknown';
          const draft = panel.changes().includes(key) ? 'DRAFT' : pending ? 'PENDING' : '';
          const suffix = draft ? ` · ${draft}${f.effect === 'restart' ? ' · restart' : ''}` : '';
          const label = oneLine(f.label);
          addRow(
            table
              ? pad(label, inner - 56) +
                  pad(desired, 12) +
                  pad(loaded, 12) +
                  stateText(state) +
                  theme.fg('warning', suffix)
              : `${label}  ${desired}${suffix}\n  Loaded: ${loaded} · ${stateText(state)}`,
            i,
          );
        });
        if (!values().length) add(muted('Settings unavailable. Press r to reconnect.'));
        fixedHelp = detailLines().flatMap((line) => wrap(line, inner));
      } else if (view === 2) {
        const motors = record(runtime().hardware);
        const motorAge = Number(motors.age_seconds ?? Infinity) + age;
        const measured = fresh() && motorAge < 3;
        add(title('Measured motors'));
        add(
          muted(
            measured
              ? `Readings ${motorAge.toFixed(1)}s old`
              : 'Unknown · Refresh motor readings to measure',
          ),
        );
        rows(record(record(panel.snapshot.runtime).hardware).motors).forEach((m) =>
          add(
            `${oneLine(m.name)}  ·  torque ${measured ? (m.torque ? 'On' : 'Off') : 'Unknown'}  ·  error ${measured ? oneLine(m.error) : 'Unknown'}`,
          ),
        );
        add(title('Controls'));
        hardware.forEach(([, label], i) => addRow(label, i));
        fixedHelp = detailLines().flatMap((line) => wrap(line, inner));
      }
      // Help is pinned; long details remain available through i.
      const helpLimit =
        available >= 12
          ? Math.min(6, fixedHelp.length)
          : available >= 9
            ? Math.min(3, fixedHelp.length)
            : 0;
      fixedHelp = fixedHelp.slice(0, helpLimit);
      if (helpLimit && detailLines().flatMap((l) => wrap(l, inner)).length > helpLimit)
        fixedHelp[helpLimit - 1] = muted('i: full description / remedy · r: Retry');
      pageSize = Math.max(1, available - fixedHelp.length - (fixedHelp.length ? 1 : 0));
      contentLength = lines.length;
      renderedSpans = spans;
      let offset = modal ? modalScroll : scrolls[view];
      if (!modal && follow && spans[cursors[view]]) {
        const span = spans[cursors[view]];
        if (span.start < offset) offset = span.start;
        if (span.end - span.start > pageSize) offset = span.start;
        else if (span.end > offset + pageSize) offset = Math.max(span.start, span.end - pageSize);
      }
      offset = Math.max(0, Math.min(offset, Math.max(0, lines.length - pageSize)));
      if (modal) modalScroll = offset;
      else scrolls[view] = offset;
      follow = false;
      const content = lines.slice(offset, offset + pageSize);
      while (content.length < pageSize) content.push('');
      if (fixedHelp.length) content.push(muted('─'.repeat(inner)), ...fixedHelp);
      const position =
        lines.length > pageSize
          ? ` ${offset + 1}–${Math.min(lines.length, offset + pageSize)} / ${lines.length} `
          : '';
      const border = (left: string, right: string, label = '') =>
        theme.fg(
          'borderMuted',
          left + pad(label, width - 2).replace(/ +$/, (s) => '─'.repeat(s.length)) + right,
        );
      const frame = (line: string) =>
        theme.fg('borderMuted', '│ ') + pad(line, inner) + theme.fg('borderMuted', ' │');
      return [
        border('╭', '╮'),
        ...head.map(frame),
        border('├', '┤'),
        ...content.map(frame),
        frame(fit(notice, inner)),
        ...footerLines.map(frame),
        border('╰', '╯', position),
      ].slice(0, maxHeight);
    },
    handleInput(data) {
      if (closed) return;
      if (editor) {
        editor.handleInput(data);
        tui.requestRender();
        return;
      }
      if (modal) {
        if (matchesKey(data, 'escape') || matchesKey(data, 'q')) modal = undefined;
        else if (modal === 'apply' && matchesKey(data, 'enter')) {
          modal = undefined;
          run(panel.submitApply());
        } else if (matchesKey(data, 'up') || matchesKey(data, 'pageUp'))
          modalScroll = Math.max(0, modalScroll - (matchesKey(data, 'up') ? 1 : pageSize));
        else if (matchesKey(data, 'down') || matchesKey(data, 'pageDown'))
          modalScroll += matchesKey(data, 'down') ? 1 : pageSize;
        tui.requestRender();
        return;
      }
      if (matchesKey(data, 'escape') || matchesKey(data, 'q') || matchesKey(data, 'ctrl+c')) {
        closed = true;
        done();
        return;
      }
      if (matchesKey(data, 'tab') || matchesKey(data, 'shift+tab'))
        changeView((view + (matchesKey(data, 'shift+tab') ? -1 : 1) + views.length) % views.length);
      else if (/^[1-7]$/.test(data)) changeView(Number(data) - 1);
      else if (data === '?') openModal('help');
      else if (matchesKey(data, 'i')) openModal('details');
      else if (matchesKey(data, 'a')) openModal('apply');
      else if (matchesKey(data, 'r')) run(panel.retry());
      else if (matchesKey(data, 'd')) run(panel.doctor());
      else if (view >= 4) legacyView().handleInput(data);
      else if (matchesKey(data, 'up') || matchesKey(data, 'down')) {
        const total =
          view === 0 ? operations.length : view === 2 ? hardware.length : values().length;
        cursors[view] = Math.max(
          0,
          Math.min(Math.max(0, total - 1), cursors[view] + (matchesKey(data, 'up') ? -1 : 1)),
        );
        follow = true;
      } else if (matchesKey(data, 'pageDown') || matchesKey(data, 'pageUp')) {
        scrolls[view] = Math.max(
          0,
          Math.min(
            Math.max(0, contentLength - pageSize),
            scrolls[view] + (matchesKey(data, 'pageUp') ? -pageSize : pageSize),
          ),
        );
        const next = renderedSpans.findIndex((span) => span.start >= scrolls[view]);
        if (renderedSpans.length) cursors[view] = next < 0 ? renderedSpans.length - 1 : next;
        follow = true;
      } else if (matchesKey(data, 'enter') || matchesKey(data, 'space')) {
        // Space only changes switches/choices; text editing is Enter-only.
        if (
          matchesKey(data, 'enter') ||
          view === 0 ||
          view === 2 ||
          values()[cursors[view]]?.kind === 'boolean' ||
          values()[cursors[view]]?.choices
        )
          action();
      }
      tui.requestRender();
    },
    invalidate() {
      for (const item of legacy.values()) item.invalidate();
    },
    dispose() {
      closed = true;
      for (const item of legacy.values()) item.dispose();
    },
  };
}

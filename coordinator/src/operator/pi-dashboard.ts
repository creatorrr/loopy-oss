import {
  matchesKey,
  stripTerminalSequences,
  truncateToWidth,
  wrapTextWithAnsi,
  type Component,
} from '@earendil-works/pi-tui';
import { ConsoleModel, VIEWS, record, rows, safeText, type JsonRecord } from './console-model.js';

export interface DashboardOptions {
  /** Available component rows; the default leaves room for Pi's own chrome. */
  height?: number | (() => number);
  now?: () => number;
  /** A containing panel supplies its own header/footer. */
  chrome?: boolean;
  selected?: (line: string, width: number) => string;
}

function clean(value: unknown): string {
  return safeText(stripTerminalSequences(String(value ?? ''))).replace(/\t/g, '  ');
}

function json(value: unknown): string {
  return clean(JSON.stringify(value, null, 2) ?? 'unavailable');
}

function itemId(item: JsonRecord, index: number): string {
  for (const field of ['id', 'task_id', 'memory_id', 'event_id']) {
    if (typeof item[field] === 'string') return item[field];
  }
  return `Item ${index + 1}`;
}

/**
 * A read-only Pi custom component. The caller owns polling and calls
 * requestRender after updating the shared model. This component never creates a
 * terminal, a timer, a socket, or a second controller. Closing only returns to Pi.
 */
export function createDashboard(
  model: ConsoleModel,
  tui: { requestRender(): void },
  done: () => void,
  options: DashboardOptions = {},
): Component & { handleInput(data: string): void; dispose(): void } {
  let closed = false;
  let view = model.view;
  let cursor = 0;
  let offset = 0;
  let pageSize = 1;
  let contentLength = 0;
  let detail: { id: string } | undefined;

  function items(): JsonRecord[] {
    const cognition = record(model.snapshot.cognition);
    return model.view === 'Tasks'
      ? rows(cognition.tasks)
      : model.view === 'Memory'
        ? rows(cognition.memories)
        : model.view === 'Timeline'
          ? rows(model.snapshot.timeline)
          : [];
  }

  function syncView(): void {
    if (view === model.view) return;
    view = model.view;
    cursor = 0;
    offset = 0;
    detail = undefined;
  }

  function height(): number {
    const supplied = typeof options.height === 'function' ? options.height() : options.height;
    const value = supplied ?? Math.max(1, (process.stdout.rows || 24) - 6);
    return Number.isFinite(value) ? Math.max(1, Math.min(200, Math.floor(value))) : 18;
  }

  function body(width: number): string[] {
    const cognition = record(model.snapshot.cognition);
    const entries = items();
    cursor = Math.min(cursor, Math.max(0, entries.length - 1));
    if (detail) {
      const entry = entries.find((item, index) => itemId(item, index) === detail!.id);
      const related = rows(model.snapshot.timeline).filter((item) =>
        Object.values(item).some((value) => value === detail!.id),
      );
      const text = `Details: ${detail.id}\n${entry ? json(entry) : 'This item is no longer in the latest snapshot.'}${related.length && model.view !== 'Timeline' ? `\n\nRelated timeline entries\n${json(related)}` : ''}`;
      return wrapTextWithAnsi(clean(text), width);
    }
    if (model.view === 'Overview') {
      const text = `Runtime (admission is not physical completion)\n${json(model.snapshot.runtime)}\n\nCoordination / ownership\n${json(model.snapshot.coordination)}\n\nCognition budget / autonomy\n${json({ budget: cognition.budget, autonomy_enabled: cognition.autonomyEnabled, provider_context_stale: cognition.providerContextStale, agenda: cognition.agenda, active_tasks: rows(cognition.tasks).length })}\n\nClosed live sessions do not imply all cloud work stopped. Closing this dashboard leaves Loopy running.`;
      return wrapTextWithAnsi(text, width);
    }
    if (!entries.length) return [`No ${model.view.toLowerCase()} in this snapshot.`];
    const list = entries.map((entry, index) => {
      const state = entry.status ?? entry.state ?? entry.kind ?? entry.type ?? '';
      const description = entry.prompt ?? entry.text ?? entry.summary ?? entry.reason ?? '';
      return clean(
        `${index === cursor ? '›' : ' '} ${itemId(entry, index)}  ${state}  ${description}`,
      ).replace(/\n/g, ' ');
    });
    if (model.view === 'Memory')
      list.push('', 'Local forgetting does not delete recordings or provider-retained data.');
    return list;
  }

  return {
    render(width: number): string[] {
      if (closed) return [];
      syncView();
      const columns = Number.isFinite(width) ? Math.max(0, Math.floor(width)) : 80;
      if (columns === 0) return [''];
      const maxRows = height();
      const now = (options.now ?? Date.now)();
      const age =
        model.receivedAt === undefined
          ? 'unavailable'
          : `${Math.max(0, (now - model.receivedAt) / 1000).toFixed(1)}s old`;
      const header = [
        `Loopy · ${VIEWS.map((v) => (v === model.view ? `[${v}]` : v)).join('  ')}`,
        `${model.connection} · snapshot ${age}`,
      ];
      if (model.unknown.size || model.directAcknowledged.size)
        header.push(
          `Uncertain commands: ${model.unknown.size}; acknowledged unknown: ${model.directAcknowledged.size}. Inspect with /loopy after closing.`,
        );
      if (model.notice) header.push(model.notice.replace(/\n/g, ' '));
      const footer = detail
        ? 'Esc/q: close · Backspace: list · PgUp/PgDn: scroll'
        : 'Esc/q: close · Tab/Shift+Tab: view · ↑/↓: select · Enter: inspect · PgUp/PgDn';
      // Keep the close hint reachable even when a notice or resize consumes rows.
      const fixed = options.chrome === false ? [] : header.slice(0, Math.max(0, maxRows - 2));
      pageSize = Math.max(0, maxRows - fixed.length - (options.chrome === false ? 0 : 1));
      const content = body(columns);
      contentLength = content.length;
      if (options.chrome === false && !detail && model.view !== 'Overview' && pageSize > 0) {
        if (cursor < offset) offset = cursor;
        if (cursor >= offset + pageSize) offset = cursor - pageSize + 1;
      }
      offset = Math.max(0, Math.min(offset, Math.max(0, content.length - pageSize)));
      const lines = [
        ...fixed,
        ...content.slice(offset, offset + pageSize),
        ...(options.chrome === false ? [] : [footer]),
      ];
      return lines.slice(0, maxRows).map((line) => {
        const text = clean(truncateToWidth(clean(line).replace(/\n/g, ' '), columns, '…'));
        return !detail && text.startsWith('›') && options.selected
          ? options.selected(text, columns)
          : text;
      });
    },
    handleInput(data: string): void {
      if (closed) return;
      syncView();
      if (matchesKey(data, 'escape') || matchesKey(data, 'q') || matchesKey(data, 'ctrl+c')) {
        closed = true;
        done();
        return;
      }
      if (matchesKey(data, 'tab') || matchesKey(data, 'shift+tab')) {
        const direction = matchesKey(data, 'shift+tab') ? -1 : 1;
        model.local({
          local: 'view',
          value: VIEWS[(VIEWS.indexOf(model.view) + direction + VIEWS.length) % VIEWS.length],
        });
        syncView();
      } else if (matchesKey(data, 'backspace') || matchesKey(data, 'left')) {
        detail = undefined;
        offset = Math.max(0, cursor - Math.max(1, pageSize) + 1);
      } else if (matchesKey(data, 'enter') && model.view !== 'Overview' && !detail) {
        const entry = items()[cursor];
        if (entry) {
          detail = { id: itemId(entry, cursor) };
          offset = 0;
        }
      } else if (matchesKey(data, 'pageDown') || matchesKey(data, 'pageUp')) {
        const direction = matchesKey(data, 'pageUp') ? -1 : 1;
        offset = Math.max(
          0,
          Math.min(
            Math.max(0, contentLength - pageSize),
            offset + direction * Math.max(1, pageSize),
          ),
        );
        if (!detail && model.view !== 'Overview')
          cursor = Math.max(0, Math.min(items().length - 1, offset));
      } else if (matchesKey(data, 'up') || matchesKey(data, 'down')) {
        const direction = matchesKey(data, 'up') ? -1 : 1;
        if (detail || model.view === 'Overview') offset = Math.max(0, offset + direction);
        else {
          cursor = Math.max(0, Math.min(items().length - 1, cursor + direction));
          if (cursor < offset) offset = cursor;
          if (cursor >= offset + pageSize) offset = Math.max(0, cursor - pageSize + 1);
        }
      } else return;
      tui.requestRender();
    },
    invalidate(): void {
      // No render cache: each frame observes the current model and terminal size.
    },
    dispose(): void {
      // Pi owns terminal teardown; no process exit, input listeners or timers.
      closed = true;
    },
  };
}

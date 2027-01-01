import { createConnection, createServer, type Socket, type Server } from 'node:net';
import { lstat, mkdir, chmod, unlink, readFile, realpath, open } from 'node:fs/promises';
import { constants } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { basename, dirname, join, resolve } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { encode, Decoder, validateEnvelope, strictParse } from './protocol/protocol.js';
import { Store } from './memory/store.js';
import { Cognition } from './cognition/cognition.js';
import { Retrieval } from './memory/retrieval.js';
import { GeminiEmbeddings } from './memory/embeddings.js';
import { MediaInbox } from './memory/media.js';
import {
  createResearchWorker,
  parseResearchPricing,
  type WorkerEffort,
  type WorkerSpeed,
} from './cognition/research-worker.js';
import { CoordinatorServices, type PythonLink } from './cognition/services.js';
import type { Mode } from './cognition/policy.js';

type Dict = Record<string, any>;
const MAX_PENDING_BYTES = 1024 * 1024;
export interface Options {
  socket: string;
  consoleSocket: string;
  database: string;
  mode: Mode;
  model: string;
  researchPricing?: string;
  workerEffort: WorkerEffort;
  workerSpeed: WorkerSpeed;
}
export function parseOptions(args: string[]): Options {
  const options: Dict = {
    mode: 'shadow',
    model: 'gpt-6.2-astra',
    workerEffort: 'high',
    workerSpeed: 'ultrafast',
  };
  const names: Record<string, string> = {
    '--socket': 'socket',
    '--console-socket': 'consoleSocket',
    '--database': 'database',
    '--mode': 'mode',
    '--model': 'model',
    '--research-pricing': 'researchPricing',
    '--worker-effort': 'workerEffort',
    '--worker-speed': 'workerSpeed',
  };
  for (let i = 0; i < args.length; i += 2) {
    if (!names[args[i]] || !args[i + 1] || args[i + 1].startsWith('--'))
      throw new Error('Expected named coordinator arguments');
    if (
      options[names[args[i]]] !== undefined &&
      !['mode', 'model', 'workerEffort', 'workerSpeed'].includes(names[args[i]])
    )
      throw new Error('Duplicate argument');
    options[names[args[i]]] = args[i + 1];
  }
  for (const key of ['socket', 'consoleSocket', 'database'])
    if (!options[key]) throw new Error('Missing coordinator path');
  if (!['shadow', 'chord'].includes(options.mode)) throw new Error('Invalid coordinator mode');
  if (!['low', 'medium', 'high', 'xhigh', 'max'].includes(options.workerEffort))
    throw new Error('Invalid worker effort');
  if (!['default', 'fast', 'ultrafast'].includes(options.workerSpeed))
    throw new Error('Invalid worker speed');
  return options as Options;
}
function note(text: string) {
  process.stderr.write(`${new Date().toISOString()} ${text}\n`);
}
/** What went wrong and where, for the log. JSON and SQL quote what they choke on, so a message with quotes in it is withheld. */
export function why(error: unknown): string {
  if (!(error instanceof Error)) return 'unknown reason';
  const message = /^[\w .,:;()-]{1,120}$/.test(error.message)
    ? error.message
    : `${error.name}, message withheld`;
  const place = /([\w.-]+\.[jt]s:\d+)/.exec(error.stack?.split('\n    at ')[1] ?? '')?.[1];
  return place ? `${message} (${place})` : message;
}
/** The status without the older halves of its longest lists, until it is short enough for one message. */
export function fitting(payload: Dict, limit = 60000): Dict {
  const size = (value: unknown) => Buffer.byteLength(JSON.stringify(value) ?? '');
  const status: Dict = { ...payload.status };
  while (size({ ...payload, status }) > limit) {
    const [longest] = Object.keys(status)
      .filter((key) => Array.isArray(status[key]) && status[key].length > 0)
      .sort((a, b) => size(status[b]) - size(status[a]));
    if (!longest)
      return { ...payload, status: { autonomy_enabled: status.autonomy_enabled === true } };
    status[longest] = status[longest].slice(Math.ceil(status[longest].length / 2));
  }
  return { ...payload, status };
}
async function privateDirectory(path: string) {
  await mkdir(path, { recursive: true, mode: 0o700 });
  const stat = await lstat(path);
  if (
    !stat.isDirectory() ||
    stat.isSymbolicLink() ||
    stat.uid !== process.getuid?.() ||
    (stat.mode & 0o077) !== 0
  )
    throw new Error('Coordinator directory must be private and owned by this user');
}
async function checkParentSocket(path: string) {
  await privateDirectory(dirname(path));
  const stat = await lstat(path);
  if (!stat.isSocket() || stat.uid !== process.getuid?.() || (stat.mode & 0o077) !== 0)
    throw new Error('Parent socket is not private');
}
function joinCanonical(directory: string, path: string) {
  return join(directory, basename(path));
}
function listen(server: Server, path: string): Promise<void> {
  return new Promise((accept, reject) => {
    server.once('error', reject);
    server.listen(path, () => {
      server.off('error', reject);
      accept();
    });
  });
}
function boundedWrite(socket: Socket, value: unknown) {
  const frame = encode(value as object);
  if (socket.destroyed || socket.writableLength + frame.length > MAX_PENDING_BYTES) {
    socket.destroy();
    throw new Error('Peer unavailable or backpressured');
  }
  socket.write(frame);
}
async function staleSocket(path: string) {
  let stat;
  try {
    stat = await lstat(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return;
    throw error;
  }
  if (!stat.isSocket() || stat.uid !== process.getuid?.() || (stat.mode & 0o077) !== 0)
    throw new Error('Refusing to replace unknown operator socket');
  const active = await new Promise<boolean>((done, reject) => {
    const probe = createConnection(path);
    probe.setTimeout(500);
    probe.once('connect', () => {
      probe.destroy();
      done(true);
    });
    probe.once('timeout', () => {
      probe.destroy();
      done(true);
    });
    probe.once('error', (error: NodeJS.ErrnoException) => {
      probe.destroy();
      if (error.code === 'ECONNREFUSED' || error.code === 'ENOENT') done(false);
      else reject(error);
    });
  });
  if (active) throw new Error('An operator endpoint is already active');
  const current = await lstat(path);
  if (current.ino !== stat.ino || current.dev !== stat.dev)
    throw new Error('Operator socket changed during validation');
  await unlink(path);
}
/** A droppable latest snapshot stream; partial transfers never become runtime state. */
export class SnapshotChunks {
  private current?: { id: string; total: number; parts: Buffer[]; bytes: number; at: number };
  feed(value: Dict, now = performance.now()): Dict | undefined {
    const valid =
      typeof value.id === 'string' &&
      value.id.length <= 128 &&
      Number.isInteger(value.index) &&
      Number.isInteger(value.total) &&
      value.index >= 0 &&
      value.total > 0 &&
      value.total <= 64 &&
      value.index < value.total &&
      typeof value.data === 'string' &&
      value.data.length <= 44000 &&
      /^[A-Za-z0-9+/]*={0,2}$/.test(value.data);
    if (!valid) {
      this.current = undefined;
      return;
    }
    if (value.index === 0)
      this.current = { id: value.id, total: value.total, parts: [], bytes: 0, at: now };
    const state = this.current;
    if (
      !state ||
      state.id !== value.id ||
      state.total !== value.total ||
      state.parts.length !== value.index ||
      now - state.at > 3000
    ) {
      this.current = undefined;
      return;
    }
    const data = Buffer.from(value.data, 'base64');
    if (data.toString('base64') !== value.data || state.bytes + data.length > MAX_PENDING_BYTES) {
      this.current = undefined;
      return;
    }
    state.parts.push(data);
    state.bytes += data.length;
    if (state.parts.length !== state.total) return;
    this.current = undefined;
    try {
      return strictParse(
        new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(state.parts)),
      );
    } catch {
      return;
    }
  }
}
async function claimDatabaseOwner(database: string): Promise<() => void | Promise<void>> {
  if (process.platform === 'linux') {
    const server = createServer((socket) => socket.destroy());
    await listen(
      server,
      `\0loopy-coordinator-${createHash('sha256').update(database).digest('hex')}`,
    );
    return () => new Promise<void>((done) => server.close(() => done()));
  }
  if (process.platform !== 'darwin') throw new Error('Unsupported coordinator platform');

  // Darwin has no abstract Unix sockets. A separate SQLite file holds an
  // exclusive transaction for this process lifetime, including crash recovery.
  const path = database + '.owner.sqlite';
  const file = await open(
    path,
    constants.O_CREAT | constants.O_RDWR | constants.O_NOFOLLOW | constants.O_NONBLOCK,
    0o600,
  );
  try {
    const stat = await file.stat();
    if (!stat.isFile() || stat.uid !== process.getuid?.() || (stat.mode & 0o077) !== 0)
      throw new Error('Coordinator lock must be a private owned file');
  } finally {
    await file.close();
  }
  const lock = new DatabaseSync(path);
  try {
    lock.exec('BEGIN EXCLUSIVE');
    return () => lock.close();
  } catch (error) {
    lock.close();
    throw error;
  }
}

/** Runs only as the Python application's child. EOF closes workers and returns. */
export async function runCoordinator(options: Options): Promise<void> {
  await privateDirectory(dirname(resolve(options.database)));
  const database = joinCanonical(
    await realpath(dirname(resolve(options.database))),
    options.database,
  );
  try {
    const stat = await lstat(database);
    if (stat.isSymbolicLink() || !stat.isFile() || stat.uid !== process.getuid?.())
      throw new Error('Database must be a regular owned file');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
  await checkParentSocket(options.socket);
  await privateDirectory(dirname(options.consoleSocket));
  const releaseOwner = await claimDatabaseOwner(database);
  let services: CoordinatorServices | undefined;
  let db: Store | undefined;
  let operator: Server | undefined;
  let socketIdentity: { ino: number; dev: number } | undefined;
  let parent: Socket | undefined;
  let timer: NodeJS.Timeout | undefined;
  let closed = false;
  let boot = '';
  let generation = 0;
  let incoming = 0;
  let outgoing = 0;
  let parentHeartbeat = performance.now();
  const instance = randomUUID();
  const clients = new Set<Socket>();
  const waiters = new Map<
    string,
    { resolve: (value: Dict) => void; reject: (error: Error) => void; timer: NodeJS.Timeout }
  >();
  let signalStop: () => void = () => {};
  const stopped = new Promise<void>((resolveStop) => {
    signalStop = resolveStop;
  });
  let welcomed = false;
  let eventChain: Promise<void> = Promise.resolve();
  let eventCount = 0;
  let eventBytes = 0;
  const send = (kind: string, payload: Dict, control = true) => {
    if (!parent || closed) throw new Error('Parent unavailable');
    boundedWrite(parent, {
      version: 1,
      kind,
      id: randomUUID(),
      boot,
      generation,
      sequence: control ? outgoing + 1 : 0,
      payload,
    });
    // A message that is refused for its size is not counted, or the next one would leave a gap.
    if (control) outgoing++;
  };
  const complaints = new Set<string>();
  const complain = (what: string, error: unknown) => {
    const text = `${what}: ${why(error)}`;
    if (closed || complaints.has(text) || complaints.size >= 100) return;
    complaints.add(text);
    note(text);
  };
  const link: PythonLink = {
    grant: (payload) => send('grant', payload),
    event: (payload) => send('event', fitting(payload)),
    request: (request) =>
      new Promise((resolveResult, reject) => {
        if (waiters.size >= 64) {
          reject(new Error('Parent request queue full'));
          return;
        }
        const id = String(request.id ?? randomUUID());
        if (waiters.has(id)) {
          reject(new Error('Request already in flight'));
          return;
        }
        const timeout = setTimeout(() => {
          waiters.delete(id);
          reject(new Error('Parent outcome unknown'));
        }, 3000);
        waiters.set(id, { resolve: resolveResult, reject, timer: timeout });
        try {
          send('command', { ...request, id });
        } catch (error) {
          clearTimeout(timeout);
          waiters.delete(id);
          reject(error as Error);
        }
      }),
  };
  const stop = (reason: string) => {
    if (!closed) {
      note(`Closing: ${reason}`);
      closed = true;
      signalStop();
      parent?.destroy();
    }
  };
  const fail = (error: unknown) => stop(why(error));
  const onSignal = (signal: string) => stop(signal);
  process.once('SIGTERM', onSignal);
  process.once('SIGINT', onSignal);
  try {
    parent = createConnection(options.socket);
    const decoder = new Decoder();
    const snapshots = new SnapshotChunks();
    parent.once('connect', () => {
      boundedWrite(parent!, {
        version: 1,
        kind: 'hello',
        id: randomUUID(),
        boot: '',
        generation: 0,
        sequence: 0,
        payload: { instance },
      });
    });
    parent.on('error', fail);
    parent.once('close', () => stop('the app has closed the link'));
    const handle = async (value: Dict) => {
      if (closed) return;
      if (value.kind === 'welcome') {
        if (!welcomed) throw new Error('Invalid welcome');
        const caps = Array.isArray(value.payload.capabilities)
          ? value.payload.capabilities.filter((v: any) => typeof v === 'string')
          : [];
        const mode: Mode =
          options.mode === 'chord' && value.payload.mode === 'chord' ? 'chord' : 'shadow';
        db = new Store(database);
        const embeddingKey = process.env.GEMINI_API_KEY ?? process.env.GOOGLE_API_KEY;
        const retrieval = new Retrieval(
          db,
          mode === 'chord' &&
            caps.includes('memory') &&
            embeddingKey &&
            process.env.LOOPY_EMBEDDINGS !== 'off'
            ? new GeminiEmbeddings(embeddingKey)
            : undefined,
          new MediaInbox(join(dirname(database), 'media-inbox')),
        );
        const cognition = new Cognition(db, {
          retrieval,
          mode: mode === 'chord' && caps.includes('cognition') ? 'chord' : 'shadow',
          worker: createResearchWorker({
            model: options.model,
            effort: options.workerEffort,
            speed: options.workerSpeed,
            pricing: options.researchPricing
              ? parseResearchPricing(JSON.parse(await readFile(options.researchPricing, 'utf8')))
              : ['gpt-6.1-sol', 'gpt-6.2-astra'].includes(options.model)
                ? parseResearchPricing(
                    JSON.parse(
                      await readFile(
                        new URL(
                          options.model === 'gpt-6.2-astra'
                            ? '../config/research-pricing-gpt-6.2-astra-2026-12-21.json'
                            : '../config/research-pricing-gpt-6.1-sol-2026-12-20.json',
                          import.meta.url,
                        ),
                        'utf8',
                      ),
                    ),
                  )
                : undefined,
          }),
        });
        services = new CoordinatorServices(db, cognition, link, mode, caps);
        await services.start(value.payload.snapshot ?? {});
        await staleSocket(options.consoleSocket);
        operator = createServer((client) => {
          if (clients.size >= 8) {
            client.destroy();
            return;
          }
          clients.add(client);
          client.setTimeout(5000, () => client.destroy());
          const decode = new Decoder();
          let busy = false;
          client.on('error', () => {});
          client.once('close', () => clients.delete(client));
          client.on('data', (chunk) => {
            try {
              for (const request of decode.feed(chunk)) {
                if (busy) {
                  client.destroy();
                  return;
                }
                busy = true;
                if (
                  !request ||
                  typeof request.id !== 'string' ||
                  typeof request.command !== 'string'
                )
                  throw new Error('Invalid request');
                if (request.command === 'watch') {
                  const cursor = request.after;
                  if (
                    cursor !== undefined &&
                    (!cursor ||
                      typeof cursor.stream !== 'string' ||
                      !Number.isSafeInteger(cursor.seq) ||
                      cursor.seq < 0)
                  )
                    throw new Error('Invalid feed cursor');
                  services!.feed.watch(client, request.id, cursor);
                  return;
                }
                void services!
                  .command(request)
                  .then(
                    (result) => {
                      // Pages prevent one large state from wedging a slow operator connection.
                      try {
                        boundedWrite(client, { id: request.id, ok: true, result });
                      } catch {
                        client.destroy();
                      }
                    },
                    () => {
                      try {
                        boundedWrite(client, {
                          id: request.id,
                          ok: false,
                          error: 'Command rejected or outcome unknown; reconcile the request ID',
                        });
                      } catch {
                        client.destroy();
                      }
                    },
                  )
                  .finally(() => {
                    busy = false;
                  });
              }
            } catch {
              client.destroy();
            }
          });
        });
        await listen(operator, options.consoleSocket);
        await chmod(options.consoleSocket, 0o600);
        const stat = await lstat(options.consoleSocket);
        socketIdentity = { ino: stat.ino, dev: stat.dev };
      } else if (value.kind === 'continuity') {
        try {
          send('continuity_ack', {
            request_id: value.payload.request_id,
            result: await services!.continuity(value.payload),
          });
        } catch {
          send('continuity_ack', {
            request_id: value.payload.request_id,
            result: { accepted: false, reason: 'continuity_rejected_or_outcome_unknown' },
          });
        }
      } else if (value.kind === 'event') {
        try {
          await services!.event(value.payload);
        } catch (error) {
          // The app sends its last events again to the next process, so hanging up would not get rid of a bad one.
          if (!db || db.failed) throw error;
          complain('An event is left out', error);
        }
      } else if (value.kind === 'command') {
        try {
          const origin = value.payload.trustedOrigin;
          if (origin !== undefined && origin !== 'explicit' && origin !== 'autonomous')
            throw new Error('Invalid origin');
          send('reply', {
            id: value.payload.id,
            result: await services!.command(value.payload, origin ?? 'explicit'),
          });
        } catch {
          // A transport/database failure can follow admission. Only release the
          // host's intention when the durable store proves no task was created.
          let rejected = false;
          if (value.payload.command === 'task' && typeof value.payload.task_id === 'string') {
            try {
              rejected = !(await db!.call('get', { kind: 'task', id: value.payload.task_id }));
            } catch {
              /* Unknown outcome remains reconcilable, never replayed. */
            }
          }
          send('reply', {
            id: value.payload.id,
            result: {
              ok: false,
              ...(rejected ? { accepted: false, status: 'rejected' } : {}),
              error: 'Coordinator command rejected or outcome unknown; reconcile request ID',
            },
          });
        }
      } else if (value.kind === 'shutdown') stop('the app is done');
      else throw new Error('Unknown control event');
    };
    parent.on('data', (chunk) => {
      try {
        for (const value of decoder.feed(chunk)) {
          validateEnvelope(value);
          if (value.kind === 'welcome') {
            if (
              welcomed ||
              !value.boot ||
              !Number.isSafeInteger(value.generation) ||
              value.generation < 1 ||
              value.sequence !== 0
            )
              throw new Error('Invalid welcome');
            welcomed = true;
            boot = value.boot;
            generation = value.generation;
          }
          if (
            value.kind !== 'welcome' &&
            (!welcomed || value.boot !== boot || value.generation !== generation)
          )
            throw new Error('Stale generation');
          if (value.kind === 'heartbeat') {
            if (value.sequence !== 0) throw new Error('Invalid heartbeat');
            parentHeartbeat = performance.now();
            continue;
          }
          if (value.kind === 'telemetry') {
            if (value.sequence !== 0) throw new Error('Invalid telemetry');
            if (value.payload.topic === 'snapshot_chunk') {
              const snapshot = snapshots.feed(value.payload.value ?? {});
              if (snapshot) services?.telemetry('status', snapshot);
            } else services?.telemetry(value.payload.topic, value.payload.value);
            continue;
          }
          if (value.kind !== 'welcome' && value.sequence !== ++incoming)
            throw new Error('Control sequence gap');
          if (value.kind === 'reply') {
            const waiter = waiters.get(value.payload.id);
            if (waiter) {
              clearTimeout(waiter.timer);
              waiters.delete(value.payload.id);
              waiter.resolve(value.payload.result);
            }
            continue;
          }
          const size = Buffer.byteLength(JSON.stringify(value));
          eventBytes += size;
          if (++eventCount > 512 || eventBytes > MAX_PENDING_BYTES)
            throw new Error('Control queue overflow');
          eventChain = eventChain
            .then(() => handle(value))
            .catch(fail)
            .finally(() => {
              eventCount--;
              eventBytes -= size;
            });
        }
      } catch (error) {
        fail(error);
      }
    });
    let ticking = false;
    let beats = 0;
    timer = setInterval(() => {
      if (closed) return;
      if (performance.now() - parentHeartbeat > 5000) {
        stop(welcomed ? 'no heartbeat of the app for 5 s' : 'no welcome from the app in 5 s');
        return;
      }
      if (!welcomed) return;
      try {
        send('heartbeat', {}, false);
      } catch (error) {
        fail(error);
        return;
      }
      if (++beats % 2 === 0 && services && !ticking) {
        ticking = true;
        void services
          .tick()
          .catch((error) => (db?.failed ? fail(error) : complain('A round is left out', error)))
          .finally(() => {
            ticking = false;
          });
      }
    }, 250);
    await stopped;
  } finally {
    closed = true;
    process.off('SIGTERM', onSignal);
    process.off('SIGINT', onSignal);
    if (timer) clearInterval(timer);
    parent?.destroy();
    for (const waiter of waiters.values()) {
      clearTimeout(waiter.timer);
      waiter.reject(new Error('Parent disconnected; outcome unknown'));
    }
    waiters.clear();
    for (const client of clients) client.destroy();
    if (operator) await new Promise<void>((done) => operator!.close(() => done()));
    await eventChain.catch(() => {});
    if (services) await services.close();
    else if (db) await db.close();
    if (socketIdentity)
      try {
        const stat = await lstat(options.consoleSocket);
        if (stat.ino === socketIdentity.ino && stat.dev === socketIdentity.dev)
          await unlink(options.consoleSocket);
      } catch {}
    await releaseOwner();
  }
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  runCoordinator(parseOptions(process.argv.slice(2))).catch((error) => {
    note(`Coordinator stopped: ${why(error)}`);
    process.exitCode = 1;
  });
}

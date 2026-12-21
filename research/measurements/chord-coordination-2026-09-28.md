# Chord coordination implementation: offline validation

Date: 2026-09-28. Base checkout: `4e404830a88e6876dbaaa81ead1a768380d64e0a`.
Implementation is uncommitted at the time of this report. No robot connection,
motion, media capture, or paid provider session was used for validation.

## Delivered

- Optional Python-owned Chord child with bounded framed transport, generation and
  utterance fencing, policy admission, restart limits and local fallback.
- Durable research tasks, conservative autonomous budget reservations, provenance
  memory, correction/forgetting propagation, and saved-context consolidation.
- Pi research worker and terminal console with read-only attachment, causal
  inspection, durable task controls and explicit urgent Python controls.
- Shared protocol schema, reproducible offline rehearsal and operator runbook:
  [coordinator/README.md](../../coordinator/README.md).

Legacy remains the default; promotion is explicit per capability. Python retains
the SDK/media owner and sole motor writer. Existing unrelated experiment traces
were preserved.

## Checks

| Check | Result |
|---|---|
| Full Python suite before final boundary fixes | 1,879 passed, 3 skipped; 285.77 s |
| Final affected Python suite | 203 passed; 7.75 s |
| Final TypeScript suite | 51 passed; no failures or skips |
| TypeScript build | Passed |
| Changed Python Ruff checks | Passed |
| TypeScript/schema/package formatting | Passed |
| Generated protocol freshness | Passed |
| Git whitespace check | Passed |

The full Python suite was not repeated after the final fixes. Its count and the
affected-suite count are separate runs, not additive. Final affected tests cover
coordination, Gemini runtime, app wiring, host and output admission:

```sh
uv run pytest -q test_coordination.py test_gemini_runtime.py test_loopy_app.py test_loopy_host.py test_outputs.py
cd coordinator
pnpm build
pnpm test
```

## Real-process rehearsal

`uv run python tools/evaluation/coordination_rehearsal.py` uses synthetic Python runtime
fixtures and a real Node child/private Unix socket. It passed handshake, read-only
console attachment, child crash recovery and full-stop cleanup.

| Synthetic loop measurement | Baseline | Coordinated |
|---|---:|---:|
| Samples | 99 | 97 |
| p95 interval | 20.309 ms | 21.365 ms |
| Maximum interval | 20.375 ms | 21.975 ms |

p95 increase: **1.056 ms**. No new 100 ms stalls. This short synthetic measurement
is not a production load benchmark or evidence of physical/audio acceptance.

## Remaining acceptance boundaries

- No attended shadow run, physical acceptance or paid research acceptance yet.
- Workers currently accept text/saved context only. Vision requests are rejected
  explicitly; frame references alone do not constitute vision-worker support.
- Research reservations are conservative accounting, not provider invoices.
  Autonomous execution requires explicit promotion and a valid dated price card.
- Forgetting removes logical retrieval and descendant evidence, not forensic
  database pages, independent recordings or provider retention.
- Existing robot stand-down remains in force. Running the synthetic rehearsal
  does not authorize a robot session.

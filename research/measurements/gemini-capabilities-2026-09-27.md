# E00 stale capability instructions

Offline follow-up to experiments' third E00 report. No robot access, app control,
cloud session, or reply to that agent during the investigation. These changes
are included in the runtime repair authorized for commit/push on September27;
deployment still requires user authorization.

## Evidence and qualification

Private evidence: `~/loopy-data/sessions/20260927T082525Z-e00-baseline-2/`
(`ws/01-live.jsonl`, `app_status.jsonl`). Raw media/transcripts are not copied
into this repo. Application baseline76c4e55; current checkout also includes
the recorded-session status note987c429 and the pending interruption repair.

Setup at host monotonic7942.76 freezes the waking snapshot into the system
instruction: motion and local tracking unavailable. Supported movement tools
were nevertheless declared. At7946.16 the ordinary context receives an updated
available notice. Code confirms that notices were previously sent only when
capability values changed, leaving a stale persistent instruction indefinitely.

Usage metadata reports prompt counts13,750 →16,451 →41,767 →42,684 →18,434.
The drop at7988.03 is consistent with context compression. It does not establish
exactly which notice survived or prove why the model refused motion. The report
places the first refusal around7984, before that usage event; usage receipt also
does not timestamp the server's actual compression. Treat compression as a
plausible contributor, not a demonstrated explanation for every refusal.

The reported incorrect sound tool choice is separate model behavior. Do not
claim that this capability repair fixes gesture choice or physical nod quality.

## Repair

- Keep supported tools and static session configuration in setup; remove the
  transient readiness snapshot from its persistent runtime-capability section.
- The persistent rule makes current notices/tool results authoritative. Missing
  notices do not imply a declared tool is disabled. For requested supported
  actions, use the tool and its actual admission result; never infer completion.
- Send the initial capability snapshot as an ordinary notice. Refresh after
  completed IDLE interactions, observed prompt-token decreases, or actual
  capability changes. A decrease is only a refresh hint, not a compression event.
- Coalesce refreshes to the latest snapshot. Send only at IDLE with playback
  drained, using `clientContent.turnComplete=false`; do not interrupt a multi-step
  thinking interaction or ask the model to acknowledge internal status.
- Keep backend capability/lease checks unchanged. A request during wake or after
  motion withdrawal still receives an unavailable result and queues nothing.
- Counters `capability_notices` and `prompt_token_drops` support later diagnosis.
  No unbounded per-turn history or new cloud calls are introduced.

The implementation remains in `loopy_gemini_runtime.py`; shared persona files,
body timing, tool declarations and the wake/cloud startup order are preserved.

## Large text-token jump

At7962.39, prompt TEXT tokens are13,073; at7973.14,36,130: +23,057.
Between those usage receipts the recorded outgoing stream contains548
`realtimeInput` messages carrying audio/video and one tiny `toolResponse`.
Their nonmedia string payloads total0 and42 characters respectively. No
`clientContent`, new setup or large outgoing text payload appears in that
interval. Received nonmedia fields are also small. This rules out a recorded
large client text injection in that interval, but does not explain server-side
context/accounting. No claim about hidden search or reasoning content is made.

## Validation

```sh
.venv/bin/python -m pytest -q test_gemini_runtime.py test_loopy_host.py
.venv/bin/python -m pytest -q
.venv/bin/ruff check loopy_gemini_runtime.py test_gemini_runtime.py
git diff --check
```

Focused provider/host suite:82 passed; behavior suite:45 passed. Final full
suite:1,329 passed,3 skipped. Ruff and diff checks passed. The existing behavior
context test now distinguishes its payload from the new initial capability notice.
New cases cover waking→awake capability changes,
unavailable-tool rejection, per-IDLE refresh without usage metadata, multiple
token drops coalescing during speech, latest-state replacement and invalid or
repeated accounting without a feedback loop. Existing interruption, startup
audio and cloud-failure/wake regressions remain covered.

Live behavior after compression remains unaccepted. When authorized, record a
long conversation spanning a token drop, request nods before/after, inspect
capability notices and tool results, and obtain the user's motion verdict.

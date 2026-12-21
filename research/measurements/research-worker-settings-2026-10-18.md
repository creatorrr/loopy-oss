# Research worker model, reasoning and speed — 2026-10-18

User selected GPT-6.1 Sol and requested independent effort and speed controls.
Added `worker_effort` / `--worker-effort` (low, medium, high, xhigh, max) and
`worker_speed` / `--worker-speed` (default, fast, ultrafast). Fresh defaults are
GPT-6.1 Sol, medium effort and default speed. Older saved selections are not
silently replaced; the user's live selection is applied explicitly.

The fields are catalogued under Pi Setup with descriptions and restart
semantics. Python passes them to the coordinator. Every direct research request
sets `reasoning.effort` and `service_tier`; every Pi synthesis/consolidation turn
sets them after SDK payload mapping, avoiding silent service-tier loss through
`streamSimple`. The model ID is preserved even if Pi's local catalogue lacks it.

The matching verified pricing card expires 2026-10-25. Standard ceilings include
long-context cache writes ($5/M input) and long-context output ($15/M), with $0.01
per web search. Optional `speedMultipliers` explicitly attest default=1, fast=2,
ultrafast=6. Input/output budget reservations use that multiplier; hosted search
fees do not. A speed lacking verified pricing remains blocked. Existing daily
and per-call limits remain in force.

Sources read on 2026-10-18:
- https://developers.openai.com/api/docs/models/gpt-6.1-sol
- https://developers.openai.com/api/docs/guides/ultrafast-mode
- https://developers.openai.com/api/docs/pricing

Validation: 87 Python session/coordination tests, 18 new worker-setting tests,
and 37 cognition/Pi session tests passed (142 total); TypeScript build, Ruff,
formatting and diff checks passed. One live synthetic request through the
production direct worker returned the expected answer using GPT-6.1 Sol,
medium effort and default speed. Fast/Ultrafast request construction and
reservations were checked offline, not billed live.

Apply `37023452-ab77-4bb4-8991-e464446f1617` completed at revision 24. Live
status confirms the selected model/effort/speed loaded with no pending changes;
research and autonomy Ready, robot asleep with wake Ready and fault null.
Recording: `~/loopy-data/sessions/20261018T115453Z-managed/`.

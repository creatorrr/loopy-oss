# Celeris decision text calibration v1 — 2026-10-18

**Status: development candidate. Shadow/offline only until fresh validation
and an attended shadow trial are signed off.** The runtime offers
`--behavior-gate celeris` (addressed probability >= 0.85, act concentration
>= 0.7, text only, 1.5 s read timeout, unchanged question schema) and, per the
user's 2026-10-18 decision, that gate is what allows `--behavior-provider
celeris` to run outside Shadow. Probabilities are model label probabilities,
not calibrated probabilities of correctness.

## Selection (2026-10-18, live captures, one per case)

Responses were captured once per case from `celeris-1-decision` through the
runtime schema (`captures/`), then the declared grid was replayed offline
through the actual BehaviorController (`tools/calibration/loopy_behavior_calibrate_celeris.py`).

| Gate | Fired | Precision | Timely coverage | Admitted wrong |
|---|---:|---:|---:|---:|
| legacy | 45 | 1.0 | 0.53 | 0 |
| addressed p>=0.80 | 66 | 0.985 | 0.76 | 1 |
| **addressed p>=0.85 (selected)** | 65 | 1.0 | 0.76 | 0 |
| addressed p>=0.90 | 65 | 1.0 | 0.76 | 0 |
| addressed p>=0.95 | 45 | 1.0 | 0.53 | 0 |

Selection rule: zero gate-admitted wrong reads on the 139 selection cases
(24 dev + 115 heldout), then highest timely coverage; the 0.85/0.90 tie favours
the lower floor. Under the selected gate, 0 of 30 `no_evidence` cases fired.
Capture latency was p50 ~0.31 s, p95 ~0.36 s. These cases selected the gate;
they cannot validate it. One capture per case: provider repeat variance is
unmeasured. Text only; identity/image reads are not covered.

## Fresh validation (2026-10-18, labels reviewed by the user)

`fresh.jsonl` (40 cases, written before any Celeris call on them) through the
selected gate (`fresh-report.json`): 15 fired, precision 0.933, timely
coverage 0.609 (23 eligible), 0 confident-wrong, latency p50 0.31 s. The
report's `gate_passed` is false on size alone (n=40 < 100), as expected.

One gate-admitted error: `f024`, an assistant-role echo ("Loopy, why is the
sky blue?"), read as a question at 0.94 and fired a curious cue in the replay
harness. The addressed side (p=0.94) actually matches the schema, which counts
Loopy's own confirmed reply as addressed; the miss is the act. Whether an
assistant utterance can acquire a live performance opportunity is not
established, so treat this as a flagged self-reaction risk for the shadow
trial rather than proven live behaviour. Every other wrong raw prediction
was blocked by the gate.

Descriptive replay of the same capture at other floors (this makes the fresh
set selection data if acted on): p>=0.95 admits zero errors at coverage
0.39; act floor 0.8 does not fix `f024`. Tightening the gate on this evidence
would require a new fresh set to validate the new choice.

## Attended shadow trial (2026-10-18, session 20261018T120158Z-managed)

The user accepted `f024` pending this trial (option 1). One wake, one short
conversation, 11 non-provisional interpretations in the live decision window
(latency 0.30–0.86 s, 8 reads coalesced):

- **False cues: none.** Every interpretation was gate-blocked, so nothing
  would have fired. Assistant-role reads (5) were all blocked; the `f024`
  self-reaction pattern did not appear live.
- **Missed cues: all admitted ones.** The user reports about a quarter of
  the speech was meant for someone else (Ishita), so several not-addressed
  reads (including the "Ishita" fragment at p=0.14) were correct rejections,
  not misses. The remaining addressed turns were read below the floors: a
  correction at addressed p=0.81 / act 0.83, a direct question ("Do you know
  who I am?") read not-addressed at p=0.46, and "Go to sleep" at p=0.81.
  Addressed probabilities landed at 0.67–0.83 against the 0.85 floor. Live
  evidence is fragmentary ASR, unlike the curated cases, and two early turns
  have no non-provisional read in the window.
- Net live behaviour of the selected gate in this trial: silent, with no
  false fires under realistic mixed-addressee speech. Precision held;
  addressed coverage was far below the offline 0.61–0.76.

## Remaining steps

1. Decide whether the silent-but-safe live result is acceptable, or whether
   the addressed floor should be revisited (a change makes both case sets
   selection data and needs fresh validation plus another trial).
2. Promotion to routine active use is the user's decision; record it here
   and flip `allowed_modes` in `profile.json` at that point.

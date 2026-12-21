# Offline candidate selection pilot

Authorized 2026-11-16: run the candidate-selection check proposed in chat.
No robot connection, motor commands, live-runtime changes, or training.

Question: can choosing among eight recipes improve modeled trajectory safety
from different starting poses without deleting the requested motion?

Freeze before generation:

- Model `binhpham/reachy-mini-motion-planner-4b`, revision
  `1b60d8f16b85473ceb20e3b62e464780c532b519` (unquantized BF16 planner).
- Upstream source `pham-tuan-binh/reachy-motion-generator` at
  `18ff98574a8f0652b21db32f204a8029f8930d88`.
- 30 prompts: three phrasings each for ten kinematically checkable motions.
- Eight settled, individually clearance-checked origins. No moving starts.
- Candidate 0: greedy, no retry; candidates 1–7: temperature 0.8, top-p .95.
  Keep invalid and duplicate outputs in the denominator. No model-state prompt
  change: this tests selection from the original policy, not state conditioning.
- Two selection seeds (101, 202), two untouched evaluation seeds (303, 404).
  Same seeds across recipes. Preserve stochastic timing/amplitude and generator
  noise; disable random mirroring so it cannot invert a directional request.
- Frozen generator, 8 steps, CFG 1.5, 2 Hz plan expansion, .25 s key spacing.
- Replay at 50 Hz through actual `MoveTake` and `Motion.step`, full scale/speed,
  no ear retargeting. Check authored anchored targets as well as emitted commands.
- Primary modeled-safe test: >=3 mm worst-case head-shell clearance, valid IK,
  bounded pose, and authored velocities within existing SLEW caps. Include entry
  and one-second held tail; score delayed-body clearance separately as a stress
  check. Mechanical contact/overload and interruptions are not proven safe.
- Semantic proxies: the existing motion-library kinematic predicates, re-used
  without tuning thresholds after seeing generated candidates. Evaluate both
  authored and played movement. These do not measure perceptual naturalness.
- Rank on selection seeds only: useful-and-safe rate, motion predicate rate,
  safety rate, clearance/rate violation magnitude, controller distortion;
  deterministic lowest-index tie break. Report a safety-only selector too.
- Report candidate-0 vs selected outcomes on held-out seeds, per origin/family,
  and held-out oracle coverage (diagnostic only, never used for selection).

Inference runs in an isolated native Mac environment. Large raw artifacts,
model files and dependencies live outside git. Save code, frozen configuration,
hashes and compact results in this worktree. First do a one-prompt smoke for
runtime compatibility, then run the frozen pilot. No training-performance or
hardware-safety claim follows from this check.

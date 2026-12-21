# Reachy motion candidate selection

Offline experiment requested 2026-11-16. The [frozen plan](plan.md) and
[configuration](config.py) predate generation. No robot or live Loopy process is
used. All model sampling and controller replay is local.

Current replay imports the reorganized `src/loopy` package. The completed pilot's
source hashes in `provenance.json` describe its original source layout.

## Completed pilot

See the [results](results.md), [chart](results.png) and [per-case data](results.json).
All 240 recipes parsed successfully, with eight distinct recipes per prompt.
The 960 generated clips produced 7,680 scored replays. Selection used two seeds;
each comparison arm has 480 outcomes on two separate evaluation seeds.

Joint selection increased useful-and-modeled-safe outcomes from 2.1% to 7.1%,
and played gesture-predicate success from 49.6% to 74.4%. Hindsight selection
from the same pool reached only 7.9% useful-and-modeled-safe outcomes.
Selection chose different recipes across origins for 23 of the 30 prompts.
This supports a useful scoring signal, while exposing limited acceptable
candidate coverage under this protocol. It is not evidence of an RL gain.

The report distinguishes paths before controller correction, guarded output,
and delayed-body stress. Some fixed gesture predicates cannot be satisfied
within the limits from some origins; these cases remain in the frozen results.

## Files

- `generate.py`: actual BF16 4B planner completions and frozen flow-generator
  trajectories, pinned upstream code and model revision. Resumes completed files.
- `evaluate.py`: actual `MoveTake` / `Motion.step` replay from eight origins;
  clearance, IK, pose/rate limits, gesture predicates and controller distortion.
- `test_evaluate.py`: state dependence, no-op rejection, interior collision,
  antenna rate, SDK isolation and held-out selection separation.
- `summarize.py`: completeness checks, paired outcomes, family-cluster bootstrap,
  diagnostics, artifact hashes and Markdown report.
- `plot_results.py`: standalone result chart.
- `results.md`, `results.json`, `results.png`: generated from the complete run.
- `provenance.json`, `inference-packages.txt`: revisions, executed source and
  artifact hashes, final source hashes, numerical scoring dependencies and the
  isolated model environment's package versions.

Raw model weights, output JSONs and the native environment are external:
`/Users/diwank/loopy-model-trials/motion-selection-20261116/`.
From OrbStack the same files are at `/mnt/mac/Users/diwank/...`.
The source worktree is `reachy-worktree`, branch `worktree/new`.

## Reproduce

Native Mac environment: `trial/.venv`, where `trial` is the external path above.
`trial/upstream` is the pinned `reachy-motion-generator` checkout;
`trial/bundle` is the model snapshot. Installed package versions are recorded in
`trial/pilot/installed.txt`. Use a fresh output directory for a new experiment.

```sh
# On native macOS, from this worktree (or invoke these commands through `mac`):
TRIAL=/Users/diwank/loopy-model-trials/motion-selection-20261116
"$TRIAL/.venv/bin/python" research/motion-candidate-selection/generate.py \
  --bundle "$TRIAL/bundle" --out "$TRIAL/pilot"
"$TRIAL/.venv/bin/python" research/motion-candidate-selection/evaluate.py \
  --data "$TRIAL/pilot" --upstream "$TRIAL/upstream" --workers 4
"$TRIAL/.venv/bin/python" research/motion-candidate-selection/summarize.py \
  --data "$TRIAL/pilot" --out research/motion-candidate-selection
"$TRIAL/.venv/bin/python" research/motion-candidate-selection/plot_results.py \
  --results research/motion-candidate-selection/results.json \
  --out research/motion-candidate-selection/results.png
```

The actual scoring run used the existing Linux application venv, with zlib and
libstdc++ exposed through a process-local `LD_LIBRARY_PATH`. It did not install
anything into the app environment. These were the available runtime paths:

```text
/nix/store/5zq11bibj72nvrhlx9fm0xl0xhxd6388-zlib-1.3.2/lib
/nix/store/pfs8y9z5d56gzqjyc90vc642lgz5qy58-gcc-15.3.0-lib/lib
```

Run tests with `MOTION_SELECTION_UPSTREAM` pointing at the external upstream
checkout and `pytest research/motion-candidate-selection/test_evaluate.py`.

## Evaluation contract

Candidate 0 is the unmodified greedy recipe, with no repair or retries. Seven
temperature-0.8 samples form the remaining pool. Each recipe is expanded four
times with paired seeds. Selection uses 101/202; reported evaluation uses
303/404. One recipe is selected for each prompt and origin. The same candidate
must therefore work under unseen generator randomness; individual lucky
trajectories are not selected and then scored on themselves.

The policy is not state-conditioned in this experiment. State enters the
anchoring, replay and selection only. This isolates whether the existing
policy's candidate pool contains better state-compatible recipes.

SDK numerical modules are loaded directly from the pinned submodule through
package namespaces, avoiding top-level media/robot initialization. Their
implementations are unchanged. Full-scale, full-speed `MoveTake` offsets are
anchored to each origin and driven through the real controller. Authored paths
are scored before clamping; emitted paths are scored separately afterward.
No fitting, retargeting or second motor writer is introduced.

The existing gesture predicates are loaded from `motion-library/quality.py`
without importing its unrelated embedding machinery. They are numerical
proxies, not human judgments of naturalness. For example, a nod needs repeated
pitch excursions of sufficient size; a barely moving safe clip does not pass.

The selector ranks by useful-and-safe rate, useful rate, safe rate, violation
severity, then distortion, breaking ties by candidate index. A safety-only
selector ranks safety, severity and distortion. Every criterion is computed
only on the selection seeds. “Useful” requires the expected predicate on both
authored and played paths, and at most eight seconds of motion.

Hard modeled checks are head-shell clearance (3 mm), the existing pitch/pose
limits, existing SLEW rates and analytical IK. A 250 ms delayed-body clearance
check is reported as a separate stress test. The experiment does not establish
physical safety, torque behavior, safety during interruption, or generalization
to moving starts. No runtime clearance check is removed.

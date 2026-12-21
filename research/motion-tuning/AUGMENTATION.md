# V2 data augmentation and qualitative selection

Implementation and runbook for the v2 pilot. The authorized 2026-11-16 experiment
is recorded in [the run report](runs/20261116-augmentation.md). The original v1
config, reward and public artifacts remain available. Training and publication
are explicit stages, separate from data preparation.

## Verification, 2026-11-16

25 offline tests pass, including real frozen-generator replay, preservation of
v1 metrics, the full 60-group feasibility check, SDK request serialization,
persistent budgets, order-bias abstention, calibration gates and SFT/GRPO
regressions. Ruff and whitespace checks pass. See
[the validation record](validation-augmentation.json).

Four live Responses calls succeeded after the user replaced the initially
rejected key: two Terra calls and the Luna comparison in both orders. The first
Terra call exposed ambiguity between returning to the starting pose and returning
to absolute zero. Cyclic specifications now use a null absolute target, validated
locally, and the prompt states the distinction explicitly. The corrected request
returned four valid recipes, of which **three passed all checks on both seeds**.
Both states had an accepted candidate, so the bounded repair path was not needed
live; its control flow is covered by offline tests.

This was one deliberately feasible nod smoke case, not a dataset-quality
benchmark. It produced four loader-verified SFT examples (two selected recipes,
each attached to two paraphrases), and no demonstrated state-contrast group.
Luna preferred the same reference motion in both orders, with confidences 0.62
and 0.78; the combined result correctly abstained. No human calibration or
qualitative training bonus has been enabled. The successful calls used 14,942
input and 2,312 output tokens in total. Both model-access checks also passed with
the updated GPU-host key. This initial smoke preceded the authorized bulk run;
its results are distinct from the later run report.

Implementation entrypoints: [augmentation](motion_tuning/augmentation.py),
[provider/cache](motion_tuning/augmentation_api.py),
[gesture scoring](motion_tuning/gesture.py),
[visual judgement](motion_tuning/qualitative.py) and
[curation/calibration](motion_tuning/curate.py).

## What is implemented

- Terra (`gpt-6.1-terra`, reasoning `low`) proposes two short paraphrases and two
  recipes per starting pose. Optional repair is bounded to one call per pose and
  receives actual generator/replay failures. The teacher cannot author origins,
  numeric acceptance thresholds, IDs, splits or generator seeds.
- The default config prepares **60 groups / 240 tasks**: 160 train, 40 dev,
  40 test across all ten existing gesture families. Every group has two poses
  and two paraphrases. The teacher only processes the 40 training groups.
- New absolute final-angle targets, relative excursions, duration bounds and
  minimum direction reversals supplement the original family predicates.
  Directional targets make the same instruction require different relative
  recipes from different origins. Initial states differ by at least four degrees
  on the relevant axis and have numerical existence witnesses.
- Recipes are screened on two fresh fixed generator seeds, before any IK
  projection, and replayed at 50 Hz. Acceptance requires the original safety and
  gesture checks **plus** the new specifications on both raw and played paths.
  Accepted recipes are cross-replayed on the other starting pose. A reported
  `state_contrast_group` requires both selected recipes to pass their own state
  and fail acceptance after swapping. Witnesses and different recipe text alone
  do not satisfy this criterion.
- Luna (`gpt-6-luna`, reasoning `medium`) compares the top two eligible distinct
  recipes, when available. It receives only task/state data, timestamped front
  and side **schematic replay** images for both draws, and measured temporal
  features. Recipe prose, policy identity, rewards and candidate IDs are hidden.
  It sees both orders. Disagreement or confidence below 0.7 becomes `unscorable`.
- A separate human-calibration command creates blinded image packets. Judge
  selection is blocked until at least 25 scored pairs across five families have
  >=80% agreement, >=70% coverage and >=90% order consistency. These are proposed
  screening thresholds, not a statistical guarantee of judge quality.
- Export produces loader-compatible SFT files, all candidate scores, coverage,
  cross-state counts and, in the judge arm, preference pairs. The numerical arm
  requires no judge calls. The judge arm adds at most **0.25** to selection score,
  after numerical admission. It does not redefine safety or silently discard
  unscorable candidates; they retain their numerical ranking.

**GRPO uses the new numerical reward, not live API judging.** Its formula is the
old bounded violation penalties plus, for numerically safe paths only,
`2 * min(raw_fidelity, played_fidelity) + 2 * full_task_success`. Fidelity combines
amplitude, direction/reversals, duration and endpoint. Unsafe motion gets no
positive task bonus; no-op/wrong-direction motion has zero fidelity. The
qualitative addition is currently an offline SFT-selection experiment. Preference
pairs are review artifacts, not a DPO trainer. Online judge reward is deferred
until calibration and the controlled comparison justify it.

The two new configs use a fresh scheduler: 20 SFT updates and 50 GRPO updates.
They are review defaults, not evidence that these are optimal hyperparameters.
`--gesture-metrics` adds v2 success/fidelity to evaluation, while preserving the
old success metrics. With v2 tasks, `--prompt-state permuted` swaps the matched
origins while keeping each instruction and the scoring state fixed.

## Run boundaries and reproducibility

`plan` has no network calls and needs no key or model weights. All other stages
are separate commands. No command creates cron jobs, starts training implicitly,
publishes to Hugging Face, or connects to the physical robot.

Each provider has a persistent SQLite call ledger. The default ceiling is 120
teacher attempts and 160 judge attempts; cache hits cost no new attempts. This is
a request/token bound, **not a dollar budget**. Each teacher request is capped at
6,000 output tokens and each judge request at 2,500, including reasoning. SDK
retries are disabled. API refusals, incomplete replies, schema errors and transport
failures stop the stage; failed/uncertain requests are not silently retried on
resume. After fixing a failed request, archive that ledger explicitly and review
the remaining request budget before retrying. Finished groups resume from disk;
completed API responses are cached by the entire request, schema, settings and
image bytes. Budget decisions are serialized in SQLite; use one stage worker,
not torchrun, for augmentation/judging.

The source, prepared model, groups and config are bound to a run manifest. A
source change requires a new run. Receipts record requested and returned models,
request hashes and token usage. Model aliases may evolve; no unavailable dated
snapshot is invented. Generated files, ledgers and credentials belong **outside
this repository**. Only parsed outputs are saved, never reasoning output or keys.
`--env-file` reads the literal OPENAI_API_KEY safely; it does not execute `.env`.
The endpoint is explicitly `https://api.openai.com/v1`.

Families are shared across splits so every family can be learned and evaluated.
Group IDs, state pairs, numeric targets, paraphrases and generator seeds stay
within a split; exact instruction overlap is rejected. This is **not** a held-out
family benchmark or proof against near-paraphrase leakage. Do not tune from the
test split. Eval tasks receive no teacher candidates, repair feedback or judge
selection. Multi-action compositions and exact repeat-count supervision are not
included in this first version; the cyclic spec uses minimum reversals explicitly.

## Commands after review

Run from this worktree or a fresh source package. Install optional dependencies
into the experiment venv first:

```sh
export PYTHONPATH="$PWD/research/motion-tuning"
PY=/home/diwank/.cache/reachy-motion-tuning-venv/bin/python
uv pip install --python "$PY" -r research/motion-tuning/requirements-augmentation.txt
"$PY" -m motion_tuning.augmentation plan
```

Example Lambda paths (choose a new run directory, retain the v1 trial):

```sh
BASE=/lambda/nfs/reach/motion-tuning-20261116
RUN=/lambda/nfs/reach/motion-augmentation-v2
PY="$BASE/venv/bin/python"

"$PY" -m motion_tuning.augmentation tasks --run "$RUN" \
  --upstream "$BASE/upstream" --bundle "$BASE/bundle"
"$PY" -m motion_tuning.augmentation augment --run "$RUN" \
  --upstream "$BASE/upstream" --bundle "$BASE/bundle" \
  --env-file /lambda/nfs/reach/.env --device cuda:0
"$PY" -m motion_tuning.augmentation export --run "$RUN" \
  --upstream "$BASE/upstream" --bundle "$BASE/bundle" --selection numeric

# Separate paid stage, only after numerical coverage review:
"$PY" -m motion_tuning.augmentation judge --run "$RUN" \
  --upstream "$BASE/upstream" --bundle "$BASE/bundle" \
  --env-file /lambda/nfs/reach/.env
"$PY" -m motion_tuning.curate --run "$RUN"
# View images in $RUN/human-review and fill labels.jsonl with A/B/tie/unscorable.
"$PY" -m motion_tuning.curate --run "$RUN" --labels "$RUN/human-review/labels.jsonl"
"$PY" -m motion_tuning.augmentation export --run "$RUN" \
  --upstream "$BASE/upstream" --bundle "$BASE/bundle" --selection judge \
  --calibration "$RUN/judge-calibration.json"
```

Review `export-numeric/review-summary.json` before training. Missing families or
few state-contrast groups warrant fixing candidate coverage, not assuming the
new dataset solves those problems. Proposed training commands (not scheduled):

```sh
ARM=numeric  # repeat with judge only after calibration; same seed and compute
DATA="$RUN/export-$ARM"
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 -m motion_tuning.train sft \
  --upstream "$BASE/upstream" --bundle "$BASE/bundle" --tasks "$DATA/tasks.jsonl" \
  --sft-data "$DATA" --config research/motion-tuning/configs/sft-augmented.json \
  --out "$RUN/sft-$ARM"
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 -m motion_tuning.train grpo \
  --upstream "$BASE/upstream" --bundle "$BASE/bundle" --tasks "$DATA/tasks.jsonl" \
  --warm-adapter "$RUN/sft-$ARM/final" --config research/motion-tuning/configs/grpo-gesture.json \
  --out "$RUN/grpo-$ARM"
```

Use `motion_tuning.evaluate --gesture-metrics` with the same new task file on
baseline, SFT and selected GRPO checkpoint. Choose checkpoints on dev only. Report
both original and v2 task success, state-swap delta, family coverage and fidelity;
compare numerical and judge-selection arms at equal compute. Keep old test
results historical. Schematic judgement and simulation are not attended physical
validation, and the runtime safety guard remains necessary.

API contracts checked against the official [Terra model page](https://developers.openai.com/api/docs/models/gpt-6.1-terra),
[Luna model page](https://developers.openai.com/api/docs/models/gpt-6-luna),
[Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs)
and [image-input guide](https://developers.openai.com/api/docs/guides/images-vision).

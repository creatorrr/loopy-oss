# Independent evaluation and effective-weight interpolation

This experiment evaluates the augmented SFT policy and its selected RL continuation
on a fresh suite, then tests whether interpolation improves their tradeoff. The
frozen design is [configs/eval-merge-v3.json](configs/eval-merge-v3.json). It makes
no training or teacher/judge API calls. Existing v1/v2 artifacts remain intact.

Completed results: [2026-11-16 run report](runs/20261116-eval-merge-v3.md).

## What the suite measures

Each split has 200 prompts: ten gesture families, five independent groups per
family, two settled poses per group, and natural/explicit instruction tracks.
Each prompt uses four fixed generator seeds. Uncertainty is estimated across
the 50 groups, preserving the paired poses, tracks and generator draws.

Natural instructions specify broad directional or cyclic gestures. Explicit
instructions add numerical endpoint and duration requirements. They are distinct
tasks, not interchangeable paraphrases. Wording varies little within a family;
this suite does not establish broad language generalization.

The explicit directional state pairs have nonoverlapping acceptable relative
offsets, with at least 1.25 degrees between their tolerance intervals. Swapping
the prompt pose while retaining the true scoring pose tests useful state
conditioning on those 70 prompts. Merely changing the recipe is not success.

Task fidelity is scored independently of the training reward: direction,
amplitude, endpoint/hold, requested duration, exact complete cycle count and
return to the origin where applicable. Constructive witness paths pass numerical
checks; they establish mathematical feasibility, not that the frozen flow
generator can realize every task. Negative-control tests reject no-op, wrong
direction/count, incomplete return and insufficient excursion.

Primary `joint_success` requires raw and played trajectories to satisfy both
nominal safety and the independent task rubric. `robust_success` additionally
requires clearance under the fixed 250ms body-lag stress. Reports retain raw
safety, task success, worst margins, all-four-draw success, family/track results
and raw-versus-played correction proxies. Invalid completions count as four
failures. Correction proxies are not literal controller activation counts.

## What the merger does

`motion_tuning.merge_weights` forms each endpoint as `W0 + scale * B @ A` in
FP32, interpolates the complete effective weights, and casts once to BF16. It
does not average LoRA factors or add the SFT update twice. Both endpoints pass
through the same export and reload path as the candidate blends.

The independent SLERP implementation follows the full-tensor formula and
absolute-cosine threshold of 0.9995 in
[MergeKit's implementation](https://github.com/arcee-ai/mergekit/blob/main/mergekit/merge_methods/slerp.py).
It does not invoke the MergeKit package. The geometry receipt records every
adapted tensor's cosine and fallback behavior. When all adapted tensors fall
back to linear interpolation, the matching SLERP points are documented as
duplicates and skipped.

The planned linear RL fractions are 0, .1, .25, .5, .75 and 1; distinct SLERP
fractions are .25, .5 and .75. Dev selection requires joint success and raw
safety at least as high as SFT, with at most a ten-percentage-point joint-success
loss in any family. Eligible candidates rank by joint success, lag-robust joint
success, raw safety, then smaller RL fraction. SFT is the fallback.

The selected candidate and both endpoints are evaluated on test only after
selection is sealed. Historical v2 test data are reported separately as a
regression benchmark. They do not affect selection or v3 confidence intervals.

## Running and reviewing

Use `package.py` to freeze a source-only archive and verify its portable manifest
after extraction. Copy the frozen configuration to `RUN/config.json`, and write
`CONTROL/source.json` with the extracted `root` and `archive_sha256`.

```sh
PYTHONPATH=SOURCE/research/motion-tuning BASE/venv/bin/python \
  SOURCE/research/motion-tuning/run_eval_merge_v3.py \
  --run RUN --control CONTROL --base BASE --v2 V2 --source SOURCE
```

The controller uses eight GPU ranks, bounded stages, a process lock, per-stage
logs, checksum-bound model identities and explicit task/rank assignments. It
resumes completed stages but stops on previous failed stages for investigation.
Analysis independently audits the source, suite, policy identities, four-draw
denominators, dev choice and selection-before-test chronology.

`review_eval_v3.py --run RUN --out FRESH_DIR` creates a standalone blind review
page from ten captured natural dev gestures, retaining all four draws. Share
only `review.html`; keep `private/mapping.json` separate. Human ratings are
pending until someone actually supplies them. Schematic trajectories and
numerical replay do not establish perceptual quality or physical acceptance.

All tasks start from settled poses. Interruption, nonzero velocity, live tracking
and attended robot validation remain outside this experiment's claims.

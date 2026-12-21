Training and bounded remote pilots authorized on the supplied eight-A100 instance.
1. Freeze state-conditioned prompt, feasible target definitions, new train/dev/test prompts/origins/seeds.
2. Reuse real numerical playback and clearance/IK checks; shape pre-guard safety, task fidelity, correction and lag.
3. Build verified SFT examples from seed recipes + candidates, reject unsafe / no-op / infeasible targets.
4. Implement Transformers+PEFT SFT and TRL GRPO entrypoints, 8-GPU DDP, per-rank rewards/logs, resume, checkpoints.
5. Add pinned isolated environment, download/prepare/launch/evaluate/package commands and hardware preflight.
6. Test rewards, splits, model gradients/adapter save+reload, actual frozen generator replay; distinguish CPU/tiny-model checks from 8xA100 acceptance.
7. Compare base, SFT and GRPO on dev before freezing the final-test comparison. Test state sensitivity by permuting prompt poses within each gesture family while preserving the true scoring poses and paired generator seeds.
8. User-authorized public Hugging Face release: selected merged model, comparison adapters, synthetic dataset, and result cards. Exclude credentials, machine metadata and private logs; verify public files and dataset loading after upload.

V3 evaluation and merge experiment authorized 2026-11-16:

1. Retain v2 sources and outcomes. Build fresh deterministic dev/test groups before model evaluation: five groups per family per split, two poses and natural/explicit tracks, four paired generator draws. The 200 prompts per split represent 50 independent groups, not 200 independent motion scenarios.
2. Construct reachable directional state pairs whose acceptable target-offset intervals do not overlap. Natural requests do not inherit unspoken absolute targets. Cyclic requests name an exact repeat count and must finish the requested cycles. Keep settled-state scope; velocity/history and actual hardware acceptance remain separate.
3. Independently score task completion, nominal raw/played safety, fixed-lag stress, worst draw, per-family failures and controller-correction proxies. Add adversarial no-op, wrong direction/count, incomplete return and unsafe cases. LLM judging remains excluded; no new API calls or training.
4. Interpolate the effective SFT and RL weights in FP32, casting once to BF16. Compare linear weights 0/.1/.25/.5/.75/1 and SLERP .25/.5/.75 only when it produces distinct weights. Export both endpoint baselines through the same path; validate shape, tokenizer/EOS, hashes and reload before evaluation.
5. Freeze config, code, suite and artifact fingerprints. On full dev, require both joint success and raw safety at least SFT, with at most 10 percentage points loss in any family's joint success. Rank eligible candidates by joint success, lag-robust joint success, raw safety, then smaller RL weight. SFT is the fallback. This gate is numerical selection, not physical certification.
6. Freeze selection before evaluating the sealed test. Compare selected/SFT/RL (deduplicating identical policies), and swap prompt poses only in explicit directional cases that require state. Retain actual scoring poses and paired generator seeds. Use group bootstrap intervals and report natural and explicit tracks separately.
7. Rerun v2 only as a named regression benchmark. Prepare honest public artifacts/results under distinct v3 names after checks, preserving all previous releases. Retain local evidence and record outstanding human/physical acceptance rather than simulating it.

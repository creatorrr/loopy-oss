# Conversational dynamics and expressive motion pilot

Use isolated checkpoints, public two-channel audio and robot poses. Keep v62 unmodified. Compare a causal GRU and transformer to voice activity alone, then compare flow matching and a residual decoder to template retrieval. Use three seeds, development selection, unseen audio and movement families, and paired A/B simulator rollouts. Lock metrics before fitting. Require at least 15% lower timing loss, 30% fewer false starts, at most five percentage points of coverage loss, 20% lower jerk, median amplitude ratio 0.90–1.10, no hold or cancellation violations, writer approval, and under 50 ms additional Mac p95 latency before an attended live trial. Preserve the existing single writer.

Maximum GPU cost $1,400 including evaluation within the existing instance ceiling. Use short bounded jobs, verify copies of all results, report failures and preserve independent tests.

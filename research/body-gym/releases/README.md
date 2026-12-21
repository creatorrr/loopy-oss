# Conversational E4B releases

The v62 release notes include the Mac settings for the attended wave trial and the matching Hugging Face artifacts. [v62 attended wave trial](v62.md)

## Assemble v48 and v50

Run these commands from this directory with paths to the local checkpoint archive. Each output must be a fresh directory.

```sh
python assemble.py "$V47_PARENT" "$V48_OUTPUT"
python assemble.py "$V48_OUTPUT" "$V50_OUTPUT" --v50-readout "$V50_ARCHIVE/run2.pt"
```

The v47 parent is the posture-control checkpoint. v48 adds the demonstrated slow-tilt timings. v50 adds the run 2 instruction readout. The script verifies each output file against the published experiment manifest before installing the directory. The suggested everyday checkpoint is v48. v50 is the simulator trial.

To reproduce the optional CUDA fit, use the body-gym training environment and the archived convergence experiment. Its features directory contains chat-0.pt through chat-7.pt and answer-token-weights.pt. Its prior directory contains the experimental v48 language readout under checkpoint/ and the original train and validation sets under tilt-training/. The release recipe supplies the frozen scope splits and chat template.

```sh
python fit_v50.py "$V50_FEATURES" "$V50_PRIOR" "$FRESH_FIT_OUTPUT"
```

[Selection and simulator results](../../measurements/body-gym-convergence-2026-11-24.md)

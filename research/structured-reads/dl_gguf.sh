#!/bin/bash
# usage: dl_gguf.sh REPO FILE [FILE...]  -- resumable, retried, into ./models/
cd "${DGEMMA_HOME:-$HOME/dgemma-reads}"; repo="$1"; shift
for i in 1 2 3 4 5 6; do
  .venv/bin/hf download "$repo" "$@" --local-dir "models/$(basename "$repo")" >> logs/dl_gguf.log 2>&1 && { echo "OK $repo $*" >> logs/dl_gguf.log; exit 0; }
  echo "attempt $i failed for $repo; retrying" >> logs/dl_gguf.log; sleep 20
done
echo "FAILED $repo $*" >> logs/dl_gguf.log; exit 1

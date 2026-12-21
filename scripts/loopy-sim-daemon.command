#!/bin/bash
# Launch Services opens this file in Terminal so camera consent has a GUI owner.
cd "$(dirname "$0")" || exit 1
exec ./loopy-sim daemon

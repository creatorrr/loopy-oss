#!/bin/bash
# Keep the viewer attached to a terminal in the Mac's graphical session.
cd "$(dirname "$0")" || exit 1
exec ./loopy-sim viewer

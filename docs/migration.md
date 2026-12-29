# Source-layout migration

The application now lives under `src/loopy`. Root `loopy_*.py` and `reachy_*.py`
imports are replaced by the subsystem modules listed in architecture.md.
Tests moved to `tests/`; utility scripts are grouped under `tools/diagnostics`,
`tools/calibration`, `tools/evaluation` and `tools/dev`.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/laundry-day-still.webp">
    <img src="illustrations/small/laundry-day.webp" width="400" alt="A pair of tiny socks dries on the line strung between Loopy’s antennae.">
  </picture></a>
</p>

Install with `uv sync --extra wake --extra hud`, then activate `.venv`
(`source .venv/bin/activate`) or prefix commands with `uv run`. Run `loopy-app` (preview),
`loopy-app --run` (explicit device operation), `loopy-ctl status`, or the managed
`loopy` command. `python -m loopy` also previews the direct app.

The SDK pin, settings, private data directories and protocol remain unchanged.
This is a checkout installation; assets and coordinator builds remain beside
source. Do not install into a shared active runtime environment during review.

The structured-read runtime is now in `services/structured_reads`; it retains
its external model environment. Research callers use this maintained implementation.
Recording code is in `loopy.recording`; the feasibility harness imports it.

# Development

Use Python 3.12+, `uv sync --extra wake --extra hud`, and the separate detector
environment described in the operating guide. Run `python -m pytest -q`,
`ruff check src tools tests`, and the coordinator build/tests before delivery.
Use `python tools/dev/generate_coordination_protocol.py --check` for protocol freshness.

On Nix hosts, native OpenCV, SciPy and audio wheels require the workstation's
C++ runtime, zlib, GL and GLib libraries to be visible to the loader.
GStreamer checks additionally need the GLib/GStreamer typelibs and the installed
GStreamer plugin directories (`GI_TYPELIB_PATH` and `GST_PLUGIN_PATH`). Keep the
separate MediaPipe environment on the same native-library search path.
An import error for these libraries is an environment failure, not a test assertion.

Offline validation never establishes physical motion or audible continuity.
Keep recording fixtures synthetic or redacted; recordings remain outside git.

# Development

Use Python 3.12+, `uv sync --extra wake --extra hud`, and the separate detector
environment described in the operating guide. Run `python -m pytest -q`,
`ruff check src tools tests`, and the coordinator build/tests before delivery.
Use `python tools/dev/generate_coordination_protocol.py --check` for protocol freshness.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/laundry-day-still.webp">
    <img src="illustrations/small/laundry-day.webp" width="400" alt="A pair of tiny socks dries on the line strung between Loopy’s antennae.">
  </picture></a>
</p>

On Nix hosts, native OpenCV, SciPy and audio wheels require the workstation's
C++ runtime, zlib, GL and GLib libraries to be visible to the loader.
GStreamer checks additionally need the GLib/GStreamer typelibs and the installed
GStreamer plugin directories (`GI_TYPELIB_PATH` and `GST_PLUGIN_PATH`). Keep the
separate MediaPipe environment on the same native-library search path.
An import error for these libraries is an environment failure, not a test assertion.

Offline validation never establishes physical motion or audible continuity.
Keep recording fixtures synthetic or redacted; recordings remain outside git.

## Streaming body

See [Loopy in motion](v70.md) for the architecture and the optional models.
Run the gym tests with `PYTHONPATH=src:research/body-gym python -m pytest tests research/body-gym/tests/test_v70_*.py`. Some use the gym’s optional training dependencies. The three `tests/data/live_*.json` fixtures use scripted harness timings with invented dialogue and local IDs. They contain no media.

The tools under `tools/robot/` are experimental diagnostics for a Mac and, where specified, a Linux guest. Use `--dry-run` for rehearsals. For hardware, export `LOOPY_HARDWARE_ID` and `LOOPY_HOST` in each environment and supply the address with `--robot` and a fresh clearance time. Stage needs `LOOPY_MAC_HOME` pointing to the mounted Mac home. A rehearsal goes without the readers, rooms and people that are not part of the public downloads, and says so. A run with the robot through `launch.sh` still demands the pinned readers. Without them use `loopy play`.

## Talk to Loopy without the robot

`python -m tools.dev.talk` holds a conversation with the real app. A person's
lines are typed, spoken by OpenAI's realtime voices and heard by the real
GPT-Live over its real connection. The motors, the room, the microphone and
the loudspeaker are pretended. Its `--help` lists what is real and how a
conversation is written down. It needs the gym’s rooms and people, API access and a paid account:
a minute costs about seven cents, and every request some cents more. The
default `--tier ultrafast`, which Play uses, costs three times `--tier default`.

    python -m tools.dev.talk script tools/dev/talk/forty.talk --only "05" --tier default
    python -m tools.dev.talk live --out ~/talk &
    python -m tools.dev.talk say ~/talk "coral: Loopy, turn ten degrees to the left."
    python -m tools.dev.talk end ~/talk

`report.txt` puts side by side what was said, what the app heard, which
functions the backend called and what came of each, what the body did, what
Loopy said and what a transcription model heard of it. `wire.jsonl` has every
event of the connection. `replay` plays it to this tree again without the
network, `manners` counts what Loopy made of the made-up rooms in
`tools/dev/talk/rooms.talk`, where people also talk to each other, to a
telephone and about Loopy, and `--save` cuts it down to a file for a test such as those in
`tests/test_talk_harness.py`.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/between-us-still.webp">
    <img src="illustrations/small/between-us.webp" width="400" alt="Two friends lean across the table to look at Loopy. Loopy looks from one to the other, then sneaks in a second glance.">
  </picture></a>
</p>

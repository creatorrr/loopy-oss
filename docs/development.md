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
GPT-Live over its real connection, or by Gemini Live 1 if you choose it. The motors,
the room, the microphone and the loudspeaker are pretended. Its `--help` lists what is real and how a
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

Every paid call is booked first in a ledger, `~/loopy-gym/ledger.json` or wherever
`LOOPY_V70_LEDGER` says, and refused once its limit is reached. Begin one
with what you want to spend at most, here 15 dollars for the talks and 5 in reserve:

```json
{"cap_usd": 20, "caps": {"judge": 15, "reserve": 5}, "locked": [], "entries": []}
```

### Compare two voices

[What came of it when we did](../research/measurements/gemini-live-1.md). Hold the same
conversations with each voice, in a folder for each. They need the keys of both services.

    python -m tools.dev.talk script tools/dev/talk/voices.talk --out ~/first --deck-seed 70
    python -m tools.dev.talk script tools/dev/talk/voices.talk --out ~/second --deck-seed 70 --live-model gemini-live-1 --voice Kore --memory read --thinking-level MINIMAL --vad-silence-ms 1060
    python -m tools.dev.talk.live_compare ~/first ~/second --paired --audit ~/results.json --review ~/listening

`--deck-seed` gives both the same jokes, examples of her voice and daydreams. What they
say and when still varies. The other files for this are `live1`, `confidences`,
`fidelity`, `hands`, `journeys`, `looking`, `make-believe`, `parts`, `precision`, `relevance`,
`return`, `roles`, `sounds`, `together` and `viewpoint`, and `album` is scored too. Everybody in them is made up.

`live_compare` wants one take of each scene in a folder, the reference first.

- `--paired` matches the lines of the same script and takes the difference on each. Negative
  means that the second was earlier. Read `first_only`, `second_only` and `neither` as well: no
  sound can be the right answer to a wish for a movement. `median_resampled_95_s` says how
  much the median varies if whole conversations are drawn again, 5,000 times. It says nothing
  about a new visitor.
- A movement counts only if the writer began it and the pose shows it. A search counts
  only if it found the thing, see `searches`.
- `segment_s` goes by an independent transcript of the loudspeaker. `captions` is what the
  model wrote down of itself, and that may never have been heard. Either can contain the
  word in a guess or a denial, so read the exchange.
- `locations` is what the map got, `answers` what was said. A voice can say the right town
  and leave the wrong one on the map.
- `albums` counts the pictures that are left after the scenes of `album.talk`. Whether she waited for a
  yes has to be looked up in the log.
- `--social` is for `rooms.talk` alone.
- The costs leave out the visitors' voices and the transcripts.

The review needs ffmpeg. Open `~/listening/index.html`. It shuffles the two voices of each
scene, so read and listen before you choose **Reveal voices**. Picks stay in the tab.

Two more tools speak with Gemini Live 1 directly, without the app, a book or a body.
`live1_format` compares ways of writing the instructions and the notes, and
`live1_probe` tries the connection itself. Use a new folder each time.

    python -m tools.dev.talk.live1_format ~/layouts --scene boat secret packing jobs flag --takes 2
    python -m tools.dev.talk.live1_format ~/titles --nickname-fields --takes 2

The first holds 40 short conversations with plain text, Markdown, XML and separate parts. The
second holds 60 about who has a nickname, with three ways of reminding her.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/between-us-still.webp">
    <img src="illustrations/small/between-us.webp" width="400" alt="Two friends lean across the table to look at Loopy. Loopy looks from one to the other, then sneaks in a second glance.">
  </picture></a>
</p>

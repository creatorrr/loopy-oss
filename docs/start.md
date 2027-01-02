# Play on a Mac and Reachy Mini Wireless

Start from the [checkout](../README.md). The tested development setup was an Apple Silicon Mac, a Wireless robot reachable over the local network and Python 3.12. The camera and microphone belong to Reachy during conversation. USB power alone does not select the control connection.

## First install

Use a native Mac terminal. You need Git, [uv](https://docs.astral.sh/uv/), Node 24 or later and pnpm. The media libraries (GStreamer, WebRTC) come with the setup, and no account is needed for any download. **It takes about 5 minutes on a fast line and 28 GB of disk**, 15 of them for Gemma and Whisper. Awake, Loopy uses about 14 GB of memory, 12 of them for Gemma, which the streaming body does not load. We tried her on a Mac with 36 GB.

Clone the repository with its submodules as in the [README](../README.md) and run these from its root.

```sh
scripts/loopy-sim setup
scripts/loopy-sim setup-body-policy e4b-speech
scripts/install_loopy.sh
cp -n .env.example .env
scripts/loopy models download
```

| Step | What it does | Time here |
|---|---|---|
| `setup` | Builds the Node coordinator, makes the environments of the app and of the face worker in `~/.local/share/loopy`, and lets GStreamer look through its plugins once | half a minute, more on a busy Mac |
| `setup-body-policy e4b-speech` | Makes the Torch environment in `~/loopy-body-gym` and caches Gemma and Whisper (15 GB) | 2 to 3 minutes |
| `install_loopy.sh` | Links `~/.local/bin/loopy` to this checkout. An older link is replaced | at once |
| `models download` | Puts the Loopy heads and the wake word into `~/.local/share/loopy/models`, checks them against the hashes in this checkout, and caches the face detector and Pollen’s emotion and dance libraries. Play downloads no model by itself | half a minute |

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/first-light-still.webp">
    <img src="illustrations/small/first-light.webp" width="400" alt="Loopy peers into a small brass telescope. A ringed planet appears, and Loopy throws both antennae wide.">
  </picture></a>
</p>

Each step can be repeated. Run them all again after an update. Only load trusted checkpoint files.

To see that everything works together, even before you have a robot or a key, try a [practice start](#a-practice-start-without-the-robot). For the real one, set the following values in the ignored `.env` **before first start**.

| Setting | Value |
|---|---|
| LOOPY_HOST | Reachy's network host name or IP, without `http://`. `reachy-mini.local` is its usual name |
| LOOPY_HARDWARE_ID | The robot's own number, so that Loopy never moves somebody else's. With the host set, `scripts/loopy doctor` reads it and says what to write here. Check that this is your robot. It is also the `hardware_id` in `http://HOST:8000/api/daemon/status` |
| OPENAI_API_KEY | Your own account with GPT-Live access. Background research and history selection may require additional model access. |
| GEMINI_API_KEY and LOOPY_ER_PAID_TIER | Optional object search, and the [quick decision](operation.md#conversation-settings) or [Google's voice](operation.md#a-second-voice-for-play-from-google) if you choose them. Set the key and set the tier flag to 1 only for a paid-tier account. |
| LOOPY_MEMSTORE_TOKEN and LOOPY_MEMSTORE_SERVICE_TOKEN | Optional personal and workspace MCP access. See [memory settings](operation.md#memstore-and-rollups). The first also opens the store of [her book](operation.md#her-book-a-memory-from-before-today), which is off by default. |

Use `scripts/loopy` directly or put `~/.local/bin` first on PATH. The Mac launcher sets paths for the media libraries. A shell with a different virtual environment active may select another executable. The first `loopy play` saves a profile in `~/.config/loopy`, which from then on takes precedence over first-run defaults. The host and the number of the robot are still read from `.env` until your first `loopy apply`. After that change them with `loopy apply` too, and Loopy's messages give you the command. See [operator settings](operation.md) for the rest. No face or voice enrollment is required.

## A practice start without the robot

```sh
tools/robot/launch.sh --dry-run
```

This starts the whole app on your Mac against a pretended robot, a drawn room with two songs in it and a scripted conversation. It opens no camera, microphone or loudspeaker and needs nothing in `.env`.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/slow-dance-still.webp">
    <img src="illustrations/small/slow-dance.webp" width="400" alt="A little wooden radio plays a waltz. Loopy sways, the antennae following just a moment later.">
  </picture></a>
</p>

1. It looks whether everything is there. What the public downloads do not have is named in one line, and she goes without: a line reader, a quick recogniser and the gym's filmed people ([what you get](v70.md#what-you-get-and-what-you-dont)).
2. She wakes, talks, nods, dances and looks round for two minutes.
3. The tool takes each of her helpers away once, to see that she goes on without it. It sends her to sleep and wakes her, cuts off the robot for six seconds and puts her away.

It takes five to six minutes. The end should say `time is up`, `Motors off: True` and `Left running: {}`, and names the folder with the recording and `report.json`. Her OpenAI key is made up, so about once a minute the notes of the talk are refused and `app.log` says `401 Unauthorized`. That is expected and costs nothing.

Without options this is the streaming body. `--plans` tries the default one, which nods but refuses the dance of this script. `--character new` is the other character, and `--no-kills` leaves the helpers alone. It wants 14 GB of free memory (24 with `--plans`), 20 GB of free disk, mains power and a Mac that is not busy, and says which of them is missing. Whether your robot, your network and your OpenAI account work, only `scripts/loopy doctor` and a first conversation can tell.

## One conversation

Play streams audio and camera input to configured services, records sessions locally in `~/loopy-data/sessions` and costs money for every minute she is awake (see [what it costs](#what-it-costs)). Let people nearby know before starting. Leave space around the head and antennas. Keep the robot's own stop control accessible.

```sh
scripts/loopy doctor --no-robot
scripts/loopy doctor
scripts/loopy play
```

The doctor marks what is missing with `NO` and says what to do. It should end with `Ready.` before you go on. The three lines marked `--` are for parts that start with Play.

Try “nod twice”, then “do that again but slower”. Ask for a joyful and a heartbroken reading of the same line. Say “go to sleep” and wait for the wake detector to rearm. Say “Hey Loopy” or use `scripts/loopy wake`. A sleeping companion can still hold its motors. When finished, run `scripts/loopy end` and check the release result. For diagnosis use `scripts/loopy status`.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/cherry-time-still.webp">
    <img src="illustrations/small/cherry-time.webp" width="400" alt="A cherry hangs from each antenna. Loopy nods twice quickly and then twice slowly. The cherries swing on after she stops.">
  </picture></a>
</p>

## What it costs

These are the project's own estimates, on your accounts. Check the current prices of each service.

| What | About | Limit for a day |
|---|---|---|
| The conversation, for every minute awake, spoken or silent | 7 cents for her voice, so 4 dollars for an hour | None. **Play never goes to sleep by itself** |
| The conversation with [Google's voice](operation.md#a-second-voice-for-play-from-google), only with `live_model=gemini-live-1` | 5 cents for every minute awake, with whatever she does in it, so 3 dollars for an hour. The rows below for the switches come on top | None. It never goes to sleep by itself either |
| Whatever she does or looks up for somebody in it | 75 cents each time, so a minute with requests comes to about a dollar. A quarter of that with `--helper-model gpt-6.2-sol`, a third with `--helper-tier default`, and 5 cents with `--helper own`, which is on trial. From March 1, 2027 the default speed costs twice as much | None. `live_media.helper` in `loopy --json status` counts it |
| Background research, which the first-run profile lets Loopy start by herself in quiet time and in her sleep | Depends on the task | 20 dollars. `--set autonomy=false` leaves research to your requests |
| Object search, only with `LOOPY_ER_PAID_TIER=1` | Half a cent for finding a thing | 100 dollars. Lower it with `--set er_budget_usd=5` |
| The quick decision about every line, only with `--decide` | 30 cents an hour | None. It stops at 2 dollars until the app starts again |
| What she wants and doesn't say, only with `--inner` | A cent each time, in pauses | None. It stops at 1 dollar until the app starts again |
| What she wants and does by herself, only with `--will on` | 75 cents each time, up to a dozen times in a quiet hour. 5 cents each with `--helper own` | None |
| A question about her home, only with `--places` | 16 cents | 3 dollars |
| A question that she goes quiet over, only with `--deep-thought on` | 3 cents | None. It stops at 10 dollars until the app starts again |
| A drawing on the screen on her chest, only with `--draws on` | 7 cents | 2 dollars |
| What she reads and wonders about, only with `--curious` | 12 cents a day, and 3 more at night | 12 cents, and the night |
| A night with her book, only after `--her-memory on` | 15 cents, and 5 to 10 for each session. Her store has its own price | None |
| Web lookups (`--web`) | A little over a cent for one | 1 dollar (`web_budget_usd`) |
| Notes of the talk (`--talk-notes`) | A third of a cent in ten minutes | None |

Say “go to sleep” when you stop talking to her, and run `scripts/loopy end` when you leave. Change a limit after End with `scripts/loopy apply --revision N --set ...`, with the revision from `scripts/loopy config`.

## Compare behaviors

Use `scripts/loopy config` to get the current revision. After End, switch to the v62 baseline with `scripts/loopy apply --revision N --set speech_director=null --set body_mirror_policy=null`. `apply` starts the app with the new settings, which can take a minute. `scripts/loopy receipt ID`, with the ID it prints, says `completed` when it is there, and `scripts/loopy play` wakes her. Restore the two paths with the same command and a fresh revision, using JSON strings for the absolute paths to `stage-c/director.npz` and `stage-c/mirror.npz` under the model directory. The current public defaults select both add-ons. Historical trials used temporary profiles.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/copycat-still.webp">
    <img src="illustrations/small/copycat.webp" width="400" alt="An orange kitten peers over the rim of a box and tilts its head. Loopy leans in to match it.">
  </picture></a>
</p>

The [full guide](operation.md) covers simulator voice sessions, provider alternatives, optional perception services and recording. Some historical commands reference private workstation paths. Never copy a recorded robot ID into a new profile.

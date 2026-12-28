# Play on a Mac and Reachy Mini Wireless

Start from the [checkout](../README.md). The tested development setup was an Apple Silicon Mac, a Wireless robot reachable over the local network and Python 3.12. The camera and microphone belong to Reachy during conversation. USB power alone does not select the control connection.

## First install

Use a native Mac terminal. Install uv, Node 24 or later, pnpm, and the native GStreamer and WebRTC dependencies in the [operating guide](operation.md). Run from the repository root.

```sh
scripts/loopy-sim setup
scripts/loopy-sim setup-body-policy e4b-speech
scripts/install_loopy.sh
cp -n .env.example .env
scripts/loopy models download
```

Setup builds the Node coordinator and creates separate host, face and Torch environments under your home directory. The body setup caches Gemma and Whisper. On macOS, the controller download also caches Pollen’s emotion and dance libraries for offline playback. The controller command downloads the Loopy heads and wake assets into `~/.local/share/loopy/models` and checks the file hashes shipped with this checkout. In a standalone lab environment use `loopy models download --with-base` to get the base models as well. Only load trusted checkpoint files.

Set the following values in the ignored `.env` **before first start**.

| Setting | Value |
|---|---|
| LOOPY_HOST | Reachy's network host name or IP, without a URL scheme |
| LOOPY_HARDWARE_ID | The hardware_id from the robot's `http://HOST:8000/api/daemon/status` response. Check that this is your robot. |
| OPENAI_API_KEY | Your own account with GPT-Live access. Background research and history selection may require additional model access. |
| GEMINI_API_KEY and LOOPY_ER_PAID_TIER | Optional object search. Set the key and set the tier flag to 1 only for a paid-tier account. |
| LOOPY_MEMSTORE_TOKEN and LOOPY_MEMSTORE_SERVICE_TOKEN | Optional personal and workspace MCP access. See [memory settings](operation.md). |

Use `scripts/loopy` directly or put `~/.local/bin` first on PATH. The Mac launcher sets paths for the media libraries. A shell with a different virtual environment active may select another executable. An existing saved profile takes precedence over first-run defaults. See [operator settings](operation.md) to change it. No face or voice enrollment is required.

## One conversation

Play streams audio and camera input to configured services, records sessions locally in `~/loopy-data/sessions` and costs money for every minute she is awake (see [what it costs](#what-it-costs)). Let people nearby know before starting. Leave space around the head and antennas. Keep the robot's own stop control accessible.

```sh
scripts/loopy doctor --no-robot
scripts/loopy doctor
scripts/loopy play
```

Try “nod twice”, then “do that again but slower”. Ask for a joyful and a heartbroken reading of the same line. Say “go to sleep” and wait for the wake detector to rearm. Say “Hey Loopy” or use `scripts/loopy wake`. A sleeping companion can still hold its motors. When finished, run `scripts/loopy end` and check the release result. For diagnosis use `scripts/loopy status`.

## What it costs

These are the project's own estimates, on your accounts. Check the current prices of each service.

| What | About | Limit for a day |
|---|---|---|
| The conversation, for every minute awake, spoken or silent | 7 cents and more, so 4 dollars or more for an hour | None. **Play never goes to sleep by itself** |
| Background research, which the first-run profile lets Loopy start by herself in quiet time and in her sleep | Depends on the task | 20 dollars. `--set autonomy=false` leaves research to your requests |
| Object search, only with `LOOPY_ER_PAID_TIER=1` | Half a cent for finding a thing | 100 dollars. Lower it with `--set er_budget_usd=5` |
| Web lookups (`--web`) | A little over a cent for one | 1 dollar (`web_budget_usd`) |
| Notes of the talk (`--talk-notes`) | A third of a cent in ten minutes | None |

Say “go to sleep” when you stop talking to her, and run `scripts/loopy end` when you leave. Change a limit after End with `scripts/loopy apply --revision N --set ...`, with the revision from `scripts/loopy config`.

## Compare behaviors

Use `scripts/loopy config` to get the current revision. After End, switch to the v62 baseline with `scripts/loopy apply --revision N --set speech_director=null --set body_mirror_policy=null`. Restore the two paths with the same command and a fresh revision, using JSON strings for the absolute paths to `stage-c/director.npz` and `stage-c/mirror.npz` under the model directory. The current public defaults select both add-ons. Historical trials used temporary profiles.

The [full guide](operation.md) covers simulator voice sessions, provider alternatives, optional perception services and recording. Some historical commands reference private workstation paths. Never copy a recorded robot ID into a new profile.

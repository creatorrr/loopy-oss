# Robust host operation and on-bot deployment

`loopy-app` has no robot, credential, media or cloud side effects by default.
Use the activated project `.venv`, or prefix the commands below with `uv run`:

```sh
loopy-app
loopy-app --help
```

An explicit run starts local microphone/camera and motion ownership **ASLEEP**.
Cloud sessions open only on manual wake or an available Hey Loopy detector.
The runner preserves the latest attended choice, Gemini extended-thinking
LOW / Laomedeia with search. `--thinking-level MEDIUM|HIGH` remain explicit
comparison options; they do not change playback reserve.
Camera frames never wake it. The current posture is held until a wake request.
No startup operation enables motors or changes gains, torque mode, or the
daemon's automatic-body-yaw setting. If motors are not already enabled, motion
capability is unavailable; voice can still work. An enabled-mode cache is not
proof of physical tracking.

Network mode from the laptop, during an authorized attended test:

```sh
GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" \
  loopy-app --run --mode network --host reachy-mini.local
loopy-ctl status
loopy-ctl wake
loopy-ctl interrupt
loopy-ctl sleep
```

Local mode is for the robot's CM4 with its existing daemon:

```sh
loopy-app --run --mode local
```

Both modes share the same supervisor, provider, expression composer and sole
`Motion.run()` writer. Only SDK media/connection adapters differ. This is source
portability and a launch path; CPU/thermal behavior and actual CM4 audio have
not been physically accepted. The app never spawns a hardware daemon.

Provide `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) through the process environment or existing project
configuration. Normal dotenv loading happens only with `--run`. Do not place
keys in command arguments, manifests, status output or logs. Optional evaluated
wake assets use `--wake-model PATH --wake-manifest PATH`; see [wake setup](../wake/README.md).
Without them, manual wake remains available and status reports the missing
weights. Sleep is explicit only, including the model's scoped `runtime_sleep`
tool; there is no inactivity timeout.

A quiet manual wake gets one short greeting after a one-second listening window.
Voiced opening audio (including retained audio), an input transcript, interruption
or expiry cancels it. Wake-word activation and connection rollover do not greet.

Prepare the local face worker in its separate environment before enabling tracking:

```sh
uv venv --python 3.12 .venv-face
uv pip install --python .venv-face/bin/python -r tools/dev/face-requirements.txt
```

The single camera reader offers frames to attention at 15 Hz and encodes cloud
video at most once per second. Sending slows to once per two seconds during
audible speech; future playback reserve alone does not slow it. Detection uses MediaPipe 0.10.18 at 320×240 and
rejects frames older than 0.45 s; cloud vision has a separate 3 s freshness bound.
The SDK environment uses NumPy 2; the detector uses NumPy 1.26.4. Preserve that
split on the CM4 too. `--no-camera` disables cloud video while retaining local
tracking; `--no-face-tracking` disables the detector. Set both to avoid camera
capture. A detector failure disables tracking until app restart while healthy
camera/video and voice continue; `status` exposes the attention fault.

Background research runs in the chord coordinator (`--coordination chord
--coordination-promote cognition`, model `--worker-model`, default `gpt-5.6-luna`)
and requires `OPENAI_API_KEY` plus the coordinator build; see
[coordinator/README.md](../coordinator/README.md). Without it the provider
advertises no background task tools and task commands are refused. Example
after waking:

```sh
loopy-ctl task sdk-version "Find the current Reachy Mini SDK release"
loopy-ctl cancel sdk-version
```

The Unix sidechannel defaults to `$XDG_RUNTIME_DIR/loopy/control.sock`, otherwise
`/tmp/loopy-UID/control.sock`. Its directory must be private mode0700 and socket
mode0600, owned by the current user. It never binds TCP. Socket peers must have
the same UID where the OS supports peer credentials. Existing paths are refused,
including stale sockets: verify the prior process has stopped before manually
removing a stale socket. Status is read-only and does not wake or open cloud
sessions. For any unknown timeout outcome, retry the **same request ID**, not a
new mutation. The CLI prints a generated ID on failure. Mutations automatically
read and attach the current epoch, or accept `--epoch`; stale commands are
refused by the host.

SIGINT/SIGTERM stops the application and closes resources; it preserves motor
torque state and power. To request the body sleep trajectory first, use `sleep`,
check commanded lifecycle completion and the head physically, then stop the app.
Camera loss withdraws vision and retries locally; stale detections stop face
following. Failure of the motors to follow their targets withdraws all motion.
Identity, ownership, microphone, or core service failure stops the app.
Transient HTTP transport, malformed JSON or incomplete health telemetry stops
motor writes immediately but allows voice up to 15 s from the last verified
snapshot, provided microphone frames remain fresh. A recovered read keeps voice
running; motion remains disabled until app restart. Status reports `health_fault`
while retrying. Confirmed identity/ownership/daemon faults and HTTP errors remain
fatal. Capability changes are enforced locally immediately; their model notices
wait for IDLE and drained speech.
Shutdown errors are failures, never reported as clean closure.
If provider/native-worker closure remains unconfirmed, the app disables further
motor writes, stops capture, keeps the robot ownership lock and private status
socket, and retries closing the same resources. It does not open another cloud
session or release ownership prematurely. A stuck native call can require
operator/process-manager termination; this state is reported as shutdown pending.

The example systemd user service is not installed or enabled. Adapt its paths,
create a mode0600 credentials file, verify the selected hardware identity, and
review device access before installing it. `Restart=no` prevents unobserved crash
restarts; a future supervised restart still must start ASLEEP with a fresh epoch.
Run the full offline suite and simulation before moving this source onto the CM4.
Finish acceptance with camera loss, interruption under backlog, wake-word
false-wake/recall measurements, first-request retention, repeated explicit
wake/sleep, laptop-disconnected operation and a sustained load/thermal test.

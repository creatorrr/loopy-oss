# Attended Hey Loopy runtime trial

User authorized integration and an attended robot trial. Robot was reported off
at preparation time. Ask the user to connect power/switch on after offline
preparation, verify identity/ownership read-only, then start voice-only. No motor
or torque operation is part of this first trial. No microphone recording starts
without the user's separate readiness confirmation; normal app operation saves
status/logs, not room audio.

## Wiring

`loopy_app.py --wake-trial` explicitly admits candidate/evaluation-only manifests.
It requires both model and manifest paths. Without the flag candidate manifests
are refused. Existing manual wake is unchanged. Status includes trial mode,
model hash and threshold. No weights are activated by default or promoted by
the flag. The existing capture tap and off-loop WakeService remain the sole wake
ingress; there is no second microphone consumer or new motion owner.

Sleeping closes cloud sessions. Wake-word activation retains opening audio once
and suppresses the manual-wake greeting. Sleep is explicit only. Playback inhibits
the local wake detector. Existing health, ownership and output fences remain.

## Environment

Install the optional dependency while retaining local media packages:

```bash
uv sync --extra wake --inexact
```

The SDK pins ONNX Runtime 1.27.0; the app uses NumPy 2.2.6. Original candidate
evidence used ORT 1.30.0 / NumPy 2.5.3. Both use LiveKit Wakeword 0.2.1 and the
same frozen mel/embedding binaries. Do not force an SDK dependency override.

`tools/evaluation/loopy_wake_requalify.py` compares every continuous 80 ms score, threshold
decision and production reset/rearm event against saved original-environment
traces. It publishes only a new evaluation-only manifest after all comparisons
pass. This is recorded-trace runtime qualification, not another full blind
synthetic/public corpus evaluation. Original aggregate metrics remain explicitly
attributed to the original runtime. The source model and manifest are unchanged.

The first strict comparison found maximum absolute score difference
1.25169754e-6 over 726 scored windows, with unchanged threshold decisions.
The cross-version numeric policy allows 1e-5 absolute difference, still requiring
every threshold decision and reset/rearm event to match. Same-runtime parity
criteria are unchanged. The initial failure is retained locally at
`wake/local/runtime-parity-initial-20260927.json`.

The full five-session comparison is written to
`wake/local/hey-loopy-runtime-trial-20260927/runtime-parity.json` on success.
Its sibling `hey_loopy.manifest.json` is the only SDK-environment trial manifest.
If these files are absent, qualification has not completed; do not substitute
the original manifest or disable identity checks.

Completed offline: five recordings, 3,098 scored windows, maximum absolute score
difference **1.3113021850585938e-6**. Every threshold decision and reset/rearm event
matched; scores are not bit-exact across these ORT versions. Exact measurement
source snapshot: `requalify-source.py` beside the report. Main app loader verified
the new manifest and exposed `candidate_trial`, the correct weight hash and
unchanged threshold. SDK/media imports and four required GStreamer factories
passed offline. Full suite: **1,301 passed, 3 skipped**; subsequent numeric-bound
regressions: **8 passed**. Ruff/diff checks passed. No robot test is implied.

## Launch after robot readiness

Model SHA256:
`e7aa731010890cce93b151e5ab4e6a4d2db3b83fdb24c738a204d4446d72fdf4`.
Frozen threshold: `0.9253780245780945`.

From the repository root, after the user is beside the booted robot:

```bash
GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" \
  .venv/bin/python loopy_app.py --run --host reachy-mini.local \
  --wake-model wake/local/hey-loopy-first-candidate-20260921/hey_loopy.onnx \
  --wake-manifest wake/local/hey-loopy-runtime-trial-20260927/hey_loopy.manifest.json \
  --wake-trial --no-motion --no-camera --no-face-tracking \
  --behavior off --er off --seconds 600
```

Omit `--run` for a side-effect-free configuration preview. Preview does not check
asset presence or open a model. The actual run performs manifest/frontend/weight
checks before robot connection. Verify the existing daemon, expected hardware ID
`configure-your-reachy`, no other managed app, and ownership lock before running.
Application `--no-motion` does not mean torque is off.

In a second terminal:

```bash
.venv/bin/python scripts/loopy_ctl.py status
.venv/bin/python scripts/loopy_ctl.py sleep
```

Start only after status says ASLEEP, wake available/listening/ready, trial true
and cloud resources closed. Say “Hey Loopy, what is two plus two?” and check
that the opening request survives. Ask “Go to sleep,” verify ASLEEP/cloud closed,
then repeat with another short question. While asleep try Ruby/look confusers.
Record the user's heard result and actual state transitions separately.
Manual `loopy_ctl.py wake` remains a fallback. Ctrl-C stops the app and preserves
torque/power. Finish by verifying the process, socket and ownership are released.

## Acoustic evidence so far

### September27 full motion cycle: accepted, wind-down needs polish

User requested full features and confirmed resting in shell, unobstructed,
hands clear for motor enable. One disabled-to-enabled transition used the
daemon's present-joint target pinning under identity/ownership checks. No gain
changes. User explicitly approved camera/video to Google Gemini. App ran with
the same wake assets, `--sounds --behavior off --er off --tracking-speed 24`,
motion/camera/face tracking enabled.

User verdict: **"both wake and sleep worked. sleep wind down was a little jerky
but fine"**. Read-only telemetry (roughly2Hz, not a synchronized control trace)
captured opening/lift at07:18:08UTC, unfurl at07:18:10, awake at07:18:11;
closing/center at07:18:36, cloud closed while centering at07:18:37, tuck at
07:18:38, body asleep at07:18:41. Final state asleep/resources_closed=true,
body asleep, one wake hit, no runtime faults. This confirms the basic physical
lifecycle with the user; not all enabled features were exercised (sound
admitted_seconds=0). No raw room audio/images saved.

**Follow-up:** investigate and smooth the wind-down transition and trajectory.
The user's jerk observation is unresolved; coarse telemetry alone cannot
establish its cause. Preserve this accepted baseline when tuning.

Private evidence: `wake/local/robot-motion-trial-20260927/` contains motor-enable
before/after, app log, acceptance.jsonl and186 read-only telemetry rows.
Final audio counters: mic discontinuities4, playback rebuffers1, speech
rebuffers0, dropped microphone/speaker frames0. After SIGINT a GStreamer
signalling receiver-gone error was logged; process exited0. At07:19:38UTC:
expected identity, daemon ready/no error, no managed app, free owner lock,
control socket removed, motors **enabled** holding tucked pose, power still on.
Wake trial remains optional/evaluation-only; no threshold/model changes.

### September27 robot trial: completed

After initial network unavailability, one user-performed power cycle restored
Wi-Fi and Bluetooth. Read-only identity/daemon verification succeeded. User
explicitly approved sending microphone audio to Google Gemini after wake.
Voice-only configuration above ran with motion/camera/tracking/behavior/ER off.

- User confirmed answers to both "Hey Loopy, what is two plus two?" and
  "Hey Loopy, what is three plus four?" Detector hits progressed1 then2.
- Each spoken "Go to sleep" returned to ASLEEP with resources_closed=true and
  the local detector listening/ready; first sleep also had a heard "good night".
- User said Loopy, Hey Lucy, Hey Ruby, Hey look here and reported no wakes.
  Subsequent status remained asleep with hits=2 and no runtime faults/overruns.
- Final detector status had2 discontinuities. Final audio counters: microphone
  discontinuities3, playback rebuffers4, speech rebuffers0, dropped microphone/
  speaker frames0, SDK output overruns0. These are saved observations, not an
  explanation or proof of pristine transport. No cutoff was reported in this trial.
- App stopped via SIGINT, exit0. At07:13:15UTC verified expected identity, ready
  daemon, no managed app, local lock free, motors disabled and volume100. Control
  socket removed. Robot remains powered on; no torque or motion changes performed.

Private evidence: `wake/local/robot-trial-20260927/app.log` and `acceptance.jsonl`.
No raw room audio was recorded during the app trial. This accepts the basic
robot-microphone wake/opening-request/sleep/rearm path. It is two target trials
and four confusers, not a household false-wake estimate or production promotion.
Model, threshold and evaluation-only status remain unchanged.

September 21 quiet target round: four planned targets detected; separate confirmed
negative round falsely woke on Ruby and look here. September 27 keyboard-guided
session: four marked targets detected, four confusers ignored, plus one unmarked
target the user confirmed; some clipping. Both remain local development evidence.
No fresh robot-microphone acceptance yet. Keep the candidate optional and preserve
both successes and failures; the clean later session does not erase earlier ones.

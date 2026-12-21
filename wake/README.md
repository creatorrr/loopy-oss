# Hey Loopy runtime and acceptance

**Operator-accepted default (2026-10-11):** the user confirmed an attended wake
and explicitly accepted this model as finalized for ordinary use. The app uses
`wake/local/hey-loopy-first-candidate-20260921/hey_loopy.onnx` (SHA256
`e7aa7310…`, threshold 0.9253780245780945) and the runtime manifest
`wake/local/hey-loopy-accepted-20261011/hey_loopy.manifest.json`. Both live
under ignored `wake/local/`. This separate manifest records `stage: operator_accepted`
and the explicit attended acceptance; the original trial manifest is unchanged.
Numerical metrics retain their original synthetic/public-corpus scope. This
acceptance does not claim a quantitative held-out household evaluation. The
`accept-operator` asset command records this distinction and checks the normal
model, runtime identity and operating-point requirements. Installed accepted
assets default to Configured; checkouts without them default to Off.
It pins `livekit-wakeword` 0.2.1, `onnxruntime` 1.27.0,
`numpy` 2.2.6 and the frontend hashes; `loopy_wake.py` refuses to load if the
installed versions differ, so any dependency change needs a requalify. Manual
wake remains available. Nothing in this workflow starts a robot or cloud session
automatically. Offline accuracy, attended runtime acceptance and on-bot
performance are different evidence.

**Training tooling was retired on 2026-10-11.** The retraining recipe, the
superseded Piper/Modal-fanout pipeline, `hey_loopy.yaml` and the AMD training lock
are in git history at 139f75a. How the deployed model was made:
[first model](../research/wake-first-model-20260921.md),
[corpus](../research/wake-corpus-20260921.md) and
[calibration](../research/wake-calibration-20260921.md). This page keeps the
tools that run, requalify and accept the model.

The chosen behavior is voice-agnostic **Hey Loopy**, including an external TV or
quoted phrase. Bare “Loopy” is a negative; “say hey loopy” contains a true target.
Loopy's own speaker is suppressed by the runtime. Sleep is explicit only and
cloud sessions close while asleep. A wake-word activation preserves the opening
request without a greeting over it; quiet manual wake may greet once.

## Acceptance data

- Room calibration: 60 deliberate human utterances from Diwank and willing
  volunteers. Cross 1 m / 3 m, ordinary / quiet / fast speech, standalone /
  wake-plus-command without a pause. Use these to choose the threshold.
- Final room test: 120 fresh utterances in **different recording sessions**,
  plus at least 12 distinct **scored** hours of target-free speech, TV, music
  and room audio. Collect more than 12 hours (e.g. 12 h 10 min) because actual
  detector warmup/debounce periods do not count as scored exposure. Keep original
  held-out sources separate from any training/augmentation sources.
  Same household speakers may appear in both sessions; this does not establish
  unseen-speaker generalization. Report speaker and condition breakdowns.

Human recordings stay local and ignored. Normal runtime operation saves none.
Only record deliberately with the participants' agreement. No voice cloning or
uploads are assumed. Additional OpenRouter stock voices are available for
development evaluation. ElevenLabs was not used because its reviewed use policy
excludes ML training/evaluation datasets.

For attended computer-microphone diagnostics, the user requested on2026-09-21
that future test clips be retained. Use the bounded recorder below; it saves
`audio.wav` and `report.json` under ignored `wake/local/`, including partial
recordings on an explicit stop or capture failure. Do not record while the user
is away. These clips remain local; that request does not authorize uploading
household speech. The earlier microphone tests retained scores only and cannot
be reconstructed.

```sh
.venv/bin/python tools/diagnostics/loopy_wake_mic_trial.py \
  --model MODEL.onnx --manifest CANDIDATE.manifest.json --source RDPSource \
  --seconds 60 --output wake/local/trials/UNIQUE-SESSION
```

Announce the capture start, wait2.5seconds of actual room audio, then use
four-second pauses: “Hey Loopy” three times, “Loopy”, “Hey Lucy”, “Hey Ruby”,
then “Hey Loopy” once. SIGINT or SIGTERM stops and finalizes the WAV/report.
The recorder opens only its explicit Pulse source and reaps only its own child.
It saves continuous detector scores with a2second hit debounce and no reset;
this is a diagnostic trace, not runtime WakeService acceptance. Sample offsets
refer directly to the saved WAV. Listen and annotate actual phrase boundaries
before assigning labels or calculating event recall. Report failed/partial takes
as such; absence of a captured utterance is not a detector miss.

Assign sources before augmentation. Source/session/content IDs must not cross
calibration and test. Never tune on a final test and call it held-out afterward:
collect a new test version if the weights, preprocessing or threshold change.

## Plan, annotate and freeze deliberate recordings

These commands are offline and open no microphone:

```sh
.venv/bin/python tools/calibration/loopy_wake_dataset.py plan \
  --speakers diwank volunteer-a --output wake/local/collection-plan.json
.venv/bin/python tools/calibration/loopy_wake_dataset.py template \
  --plan wake/local/collection-plan.json --recordings wake/local/recordings \
  --dataset-id room-v1 --origin robot_microphone --output wake/local/annotations.json
```

The plan contains 60 calibration and 120 test prompts, balanced across all 12
conditions. The template names each expected WAV and requires explicit origin.
It does not create recordings or infer that a file came from the robot. Other
origins (`local_microphone`, `synthetic`, `playback`) remain labeled and cannot
prove the real robot microphone acceptance gate. Keep calibration and test
sessions genuinely separate, rather than renaming the same take.

Record WAV PCM16 mono at 16 kHz, preserving at least 2 seconds of **actual room
sound** before phrase onset and a second afterward. The prompts request 2.5
seconds of lead-in. Do not insert zero padding to hide detector warmup. A cold
start has a separate `scenario: "cold_start"`; ordinary trials use
`"steady_state"`. Challenge recordings use `kind`/`scenario: "challenge"`.

An explicit PCM source can be saved with a bounded stdin recorder:

```sh
# The producer must supply raw s16le mono PCM at exactly 16 kHz.
# Choose/open the device explicitly outside this command; no default mic opens.
YOUR_EXPLICIT_PCM_PRODUCER | .venv/bin/python tools/calibration/loopy_wake_dataset.py record-stdin \
  --seconds 12 --output wake/local/recordings/calibration-001.wav
```

`record-stdin` caps recordings at 120 seconds and fails incomplete or stalled
input without saving a partial WAV. It does not transform channels/sample rate
or establish source provenance. Existing explicitly recorded WAVs can be imported
directly instead. Deliberate continuous negative recordings can be imported as
long WAVs; the importer hashes them incrementally.

Listen/view each recording with a local waveform editor and mark only the
**Hey Loopy** phrase, excluding the following command. Annotations are absolute,
end-exclusive sample offsets (seconds × 16000). For example:

```sh
.venv/bin/python tools/calibration/loopy_wake_dataset.py annotate \
  --catalog wake/local/annotations.json --clip-id calibration-001 --event 40000:57000
```

The catalog is editable until frozen. To add negatives, append entries with
unique `clip_id`, `source_id`, actual `session_id`, `speaker_id` (e.g. `mixed`),
`path`, `origin`, `split`, `kind: "negative"`, `scenario: "steady_state"`, and
`events: []`. A target-containing external voice belongs among annotated
positives/challenges, not negative exposure. Keep source IDs from original
recordings, including public audio identifiers. Every negative also needs explicit
original-source provenance; for example, a four-second excerpt at 16 kHz:

```json
{
  "source_provenance": {
    "kind": "source_excerpt",
    "original_source_id": "original-public-or-room-recording-id",
    "start_sample": 64000,
    "end_sample": 128000,
    "sample_rate": 16000,
    "audited": true,
    "auditor_id": "person-who-reviewed-the-original",
    "audit_note": "Original source and interval reviewed; no assembly or looping."
  }
}
```

Use `continuous_capture` for one continuous recording and `source_excerpt` for one
interval from a preserved original. The original interval duration must equal the
WAV's duration, even if its original sample rate differs. Source excerpts must not
overlap, and no original source may cross calibration/test splits. One original
capture or excerpt per WAV: assembled/looped audio is diagnostic-only unless split
back into independently identified original excerpts. Unknown, unaudited or
unsupported provenance is excluded from statistical exposure and blocks final
acceptance. Set `audited: true` only after actually reviewing the original source.

The importer reports identical one-second windows as a source-review diagnostic;
it does not automatically reject naturally silent or repetitive musical content.
Review those flags and document the conclusion in `audit_note`. Hashes alone do
not prove independent exposure, and these provenance assertions are not intended
as protection against deliberately dishonest dataset labels.

```sh
.venv/bin/python tools/calibration/loopy_wake_dataset.py freeze \
  --catalog wake/local/annotations.json --split calibration --output-dir wake/local/calibration-v1
.venv/bin/python tools/calibration/loopy_wake_dataset.py freeze \
  --catalog wake/local/annotations.json --split test --output-dir wake/local/test-v1 \
  --against wake/local/calibration-v1/manifest.json
.venv/bin/python tools/calibration/loopy_wake_dataset.py verify wake/local/test-v1/manifest.json
```

Frozen manifests are version 1, 16 kHz, with relative audio paths, file and PCM
hashes, sample counts, source/session/speaker IDs, origin, conditions and event
intervals. Their canonical JSON digest excludes only `manifest_sha256` itself.
The freeze step copies audio, marks files read-only, refuses overwrite, rejects
same-content WAVs even with changed headers, and requires test/calibration
source/session/content disjointness. Original negative-source intervals are checked
separately from clip/file IDs. Verification catches subsequent changes;
these are write-once tool snapshots, not protection against a filesystem owner
intentionally changing the files and hashes. Raw WAVs and private manifests stay
under ignored `wake/local/`; only sanitized measurements enter git.

## Exact robot capture route for an attended collection

Use the robot's native `MediaManager.get_audio_sample()` stream, mono-averaged at
16 kHz, the same canonical capture the runtime uses. Never start a second reader beside
a running Loopy app. Stop the app, refresh identity/ownership, and use the shared
`robot_owner(owner_lock_path(...))` lock. `MediaManager` avoids `ReachyMini`
construction's automatic body-yaw policy write; no Motion object, target writer,
model session or motor command is needed. `prepare_media` establishes the existing
WebRTC stream; it does not play a test sound. Keep the current motor state.

For a future attended single take, this concrete recipe writes 12 seconds and
fails if capture stalls. It is not invoked by the offline plan/import commands.
Set `RAW` to the current prompt's filename, and run with the documented
`GST_PLUGIN_PATH` after confirming the laptop is on the robot's network:

```python
import asyncio
import time
import wave
from pathlib import Path

import numpy as np
from reachy_mini.media.media_manager import MediaBackend, MediaManager

from loopy_app import health_snapshot
from loopy_devices import owner_lock_path, prepare_media, robot_owner
from reachy_health import RobotHealth

ROOT = Path.cwd()
RAW = ROOT / "wake/local/recordings/calibration-001.wav"
HOST, ID = "reachy-mini.local", "configure-your-reachy"
RAW.parent.mkdir(parents=True, exist_ok=True)
with robot_owner(owner_lock_path(ROOT, ID)), RobotHealth(HOST) as health:
    health_snapshot(health, ID)
    media = MediaManager(backend=MediaBackend.WEBRTC, signalling_host=HOST,
                         daemon_url=f"http://{HOST}:8000", log_level="WARNING")
    created = False
    try:
        asyncio.run(prepare_media(media))
        health.reset_connection()
        health_snapshot(health, ID)
        if media.get_input_audio_samplerate() != 16000:
            raise RuntimeError("Unexpected capture rate; normalize deliberately before import")
        remaining, deadline, last = 12 * 16000, time.monotonic() + 15, time.monotonic()
        print("Recording: wait 2.5 seconds, then read this prompt.", flush=True)
        with RAW.open("xb") as raw, wave.open(raw, "wb") as wav:
            created = True
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            while remaining:
                now = time.monotonic()
                if now > deadline or now - last > 0.5:
                    raise RuntimeError("Capture gap; discard this take and retry")
                sample = media.get_audio_sample()
                if sample is None:
                    time.sleep(0.005)
                    continue
                last = now
                mono = sample.mean(axis=1) if sample.ndim == 2 else sample
                pcm = (np.clip(mono[:remaining], -1, 1) * 32767).astype("<i2")
                wav.writeframes(pcm.tobytes())
                remaining -= len(pcm)
    except BaseException:
        if created:
            RAW.unlink(missing_ok=True)
        raise
    finally:
        media.close()
```

The SDK may initialize a shared video transport, but this recipe reads/stores no
camera frames. Its imports and method/constructor signatures were checked against
the locally installed SDK without creating connections. It still needs attended
validation;
importing a WAV is not proof that its capture had no losses. Save observed capture problems in the
recording metadata and discard compromised takes.

## Candidate, calibration, held-out evaluation

Commands below abbreviate the model path as `MODEL.onnx`. They need only the
inference extras (`uv sync --extra wake`):

```sh
.venv/bin/python tools/diagnostics/loopy_wake_assets.py prepare \
  --model MODEL.onnx --eval hey_loopy_eval.json --output wake/local/candidate.manifest.json
.venv/bin/python tools/diagnostics/loopy_wake_assets.py parity \
  --model MODEL.onnx --manifest wake/local/candidate.manifest.json --output wake/local/parity.json
.venv/bin/python tools/diagnostics/loopy_wake_assets.py evaluate \
  --model MODEL.onnx --manifest wake/local/candidate.manifest.json \
  --dataset wake/local/calibration-v1/manifest.json --output wake/local/calibration-report.json
# Calibration only may supply --threshold T. Choose it before opening test results.
.venv/bin/python tools/diagnostics/loopy_wake_assets.py evaluate \
  --model MODEL.onnx --manifest wake/local/candidate.manifest.json \
  --dataset wake/local/test-v1/manifest.json \
  --calibration-report wake/local/calibration-report.json --output wake/local/test-report.json
.venv/bin/python tools/diagnostics/loopy_wake_assets.py promote \
  --model MODEL.onnx --manifest wake/local/candidate.manifest.json \
  --calibration-report wake/local/calibration-report.json --test-report wake/local/test-report.json \
  --output wake/local/hey_loopy.manifest.json
```

Calibration locks the exact model and threshold used by the final test. Parity
must exercise **`loopy_wake.LivekitDetector`**, not only the skill's separate
example detector, with real exported weights and frontend hashes. Production now calls upstream
`predict()` on the complete latest 32,000 samples every 1,280 samples (80 ms),
using one intra/inter-op ONNX thread. Compare the exact same causal window: no
future samples or invented startup padding. Inference identity records
`full_window_predict_v1`, window, hop, versions and hashes; regenerate evaluation
manifests and rerun parity after inference/dependency changes.

The former 785 ms mel / cached-embedding optimization was not equivalent. A
75-hop noise probe passed, but 125 synthesized-speech hops exposed maximum score error
0.0003248453 (mel error about 3.96; embedding error about 5.17). Bundled mel ONNX
uses whole-input `ReduceMax` / top-dB clipping, so cached features from shorter
windows change the classifier's input. The old speedup and CM4 cost estimates do
not apply to the corrected path. Corrected laptop checks matched all 76 noise and
126 synthesized-speech hops exactly, with p95 step times about 17.1 ms and 16.9 ms
during concurrent checks, below the 80 ms hop budget. This is not a CM4 load test
or phrase-accuracy acceptance. Continue to include variable-level speech and
silence/noise transitions in parity regressions.

After reset there are 25 × 80 ms hops
before the first prediction; report cold-start/rearm and steady-state separately.

Balanced held-out gates: at least 120 event-annotated steady-state human positives,
>=90% event recall, p95 phrase-end detection latency <=500 ms on matched events;
at least 12 distinct **scored** target-free hours, empirical FPPH <=0.1 and
one-sided 95% Poisson upper bound <=0.5/h (at exactly 12 scored hours, at most one
false wake). Reports separate `negative_recorded_hours` from `negative_hours`
(scored exposure after actual warmup/debounce). Capture more than 12 hours; do
not pad many short clips or count their blind intervals as successful exposure.
Report early/late/duplicate hits, speaker/condition coverage and uncertainty.
Final statistical acceptance also requires the documented original-source audit
for every negative; unaudited exposure cannot inflate its denominator.
Repeated files, repeated source excerpts, synthetic validation and feature
arrays do not add independent streaming test hours.

Promotion remains `physical_acceptance: false`. Before enabling voice wake in an
attended app trial, check own-speaker suppression, one wake/session per utterance,
no-pause wake-plus-command delivery once/in order, startup delay and overflow
repeat handling, explicit sleep/rearm, and zero cloud sessions while asleep.
Compare a 30-minute load run with the detector disabled/enabled: p95 scoring
below the 80 ms hop budget, overruns, memory and motion-loop timing. CM4 acceptance
is a later on-bot measurement, not an extrapolation from laptop timings.

The runtime uses a single microphone producer and one detector worker. Its queue
now defaults to **32 frames**, with an independent **10,240-sample / 640 ms**
queued-audio bound, so larger offered packets cannot turn the frame limit into
several seconds of backlog. Native 200 ms SDK packets fan out into ten canonical
20 ms frames before the worker can drain them: the previous eight-frame default
reset the detector on ordinary bursts and prevented warmup. A regression through
the real `MicrophoneIngress` and `WakeService` classes feeds 20 SDK-sized bursts,
preserves all 64,000 samples, reaches readiness after 2 seconds, and has no queue
overrun/discontinuity. A separate test exceeds 640 ms with only four 200 ms
packets, proving the time bound is independent of frame count. These use synthetic
PCM and detector state, not a physical wake-word accuracy trial.

Overflow resets readiness and the streaming window; status exposes `queued_ms`
and `max_queued_ms`. Speaker activity plus a 500 ms tail resets detector context; hits debounce for 2 seconds.
Sequence gaps/overload reset its stream. It retains 0.8 seconds of preceding audio
plus opening-request audio up to an 8-second limit. Discontinuity/overflow requests
repetition rather than silently replaying a partial command. Candidate weights do
not activate automatically and no alternative phrase substitutes for Hey Loopy.

Primary reference: [LiveKit WakeWord](https://github.com/livekit/livekit-wakeword),
pinned to distribution 0.2.1.

# Face detector performance on Loopy's Pi — 2026-09-20

MediaPipe 0.10.18 is the provisional performance choice for this CM4. At
320×240 under the simulated application load it sustained 15 detector calls/s,
with 21.2 ms portrait p95 latency, 0.95 CPU cores, and 447 MiB sampled resident
memory including the 256 MiB workload allocation. YuNet at 320×240 with one
OpenCV worker is a viable fallback: 15 calls/s, 54.1 ms p95, 1.54 cores, 402 MiB.
Do not choose YuNet at 640×480 for this workload: it achieved only 6.2 calls/s,
competed with the daemon control loop, and had one sampled control-loop error.

This is a performance scan, not tracking-quality acceptance or an implementation
change. Normal-light distance, side-view, occlusion, and reacquisition checks are
still needed before choosing the detector for Loopy's interaction behavior.

## Hardware and compatibility

Measured on the robot itself: Raspberry Pi Compute Module 4 Rev 1.1, four CPU
cores, 1.5 GHz maximum configured frequency, aarch64, approximately 4 GB RAM.
See [hardware.json](hardware.json). Robot identity was verified as
`configure-your-reachy`; daemon version was 1.10.0.

All tabulated cases used isolated Python 3.12.14, MediaPipe 0.10.18,
OpenCV contrib 4.11.0.86, and NumPy 1.26.4. Exact packages are in
[requirements.txt](requirements.txt). System Python was 3.13.5. Existing daemon
packages were unchanged; the isolated environment reused the installed Python
3.12 GI binding read-only for GStreamer.

The attempted MediaPipe 1.0.1 ARM64 wheel imported but exited with status 255
when constructing the detector, reporting that its binary required AES support
unavailable on this processor. Hardware CPU flags lacked AES. Thus the working
older pin is essential; these results do not support installing the latest wheel.
That setup failure is an observed compatibility result, not a timed matrix case.

Follow-up requested by the user: **0.10.35 cannot install from the available
prebuilt distributions on this Linux ARM64 Pi**. A separate Python 3.12.14 venv
attempt returned `No matching distribution found for mediapipe==0.10.35`.
The [official release files](https://pypi.org/project/mediapipe/0.10.35/#files)
contain Linux x86-64, macOS ARM64, and Windows x86-64/ARM64 wheels, but no Linux
ARM64 wheel or source distribution. See the [saved package inventory](mediapipe-0.10.35-distributions.json)
and [pip output](mediapipe-0.10.35-install.log). No inference or load trial ran
for 0.10.35; this is a packaging limitation, not an observed CPU incompatibility.
A custom source build was not attempted. The working 0.10.18 environment and
daemon packages remain unchanged; post-attempt robot health was good.

## Measurements

Each case ran once for 30 seconds after ten model warmups; loaded cases also had
two seconds of workload warmup. OpenCV used two workers except `thread1`.
CPU cores means average benchmark-process CPU divided by 100%; the Pi has four.
RSS is the maximum once-per-second resident-memory sample, excluding the daemon.
Latency includes resize/color conversion and inference; worker-await timing is
also available in each raw JSON. The 50 Hz ticker performs no motor operations.
Daemon columns show the lowest sampled window-mean frequency and largest sampled
window maximum interval, not the absolute minimum instantaneous frequency.

| Case | Detector calls/s | Portrait p50 / p95 ms | CPU cores | RSS MiB | Ticker p95 ms | Lowest daemon mean Hz | Worst interval ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| control-idle | 15.00 | 0.0 / 0.0 | 0.38 | 109 | 1.74 | 49.55 | 21.4 |
| control-load | 15.00 | 0.0 / 0.0 | 0.65 | 378 | 3.23 | 49.26 | 30.7 |
| mediapipe-320-idle | 15.00 | 16.8 / 19.6 | 0.63 | 185 | 1.70 | 49.44 | 24.6 |
| mediapipe-320-load | 15.00 | 17.6 / 21.2 | 0.95 | 447 | 3.14 | 49.31 | 27.2 |
| mediapipe-640-idle | 15.00 | 19.7 / 24.6 | 0.73 | 195 | 2.33 | 49.19 | 26.1 |
| mediapipe-640-load | 15.00 | 18.7 / 22.5 | 1.01 | 460 | 3.75 | 49.17 | 28.1 |
| yunet-320-idle | 15.00 | 34.1 / 41.4 | 1.36 | 137 | 2.73 | 48.76 | 34.3 |
| yunet-320-load-thread1 | 15.00 | 48.7 / 54.1 | 1.54 | 402 | 3.89 | 48.97 | 34.2 |
| yunet-320-load | 15.00 | 39.9 / 48.7 | 1.82 | 401 | 6.83 | 48.42 | 35.2 |
| yunet-640-idle | 7.34 | 131.7 / 144.7 | 2.21 | 204 | 5.29 | 43.94 | 54.2 |
| yunet-640-load | 6.20 | 156.0 / 171.4 | 2.48 | 458 | 15.41 | 45.10 | 54.7 |

The camera supplied approximately **10 fresh frames/s** throughout. The detector
was paced at up to 15 calls/s, so it could process the same latest camera frame
more than once. These are detector throughput figures, not 15 distinct visual
observations per second. The camera IPC feed was continuously converted to BGR
640×480 even in control cases. Camera cost is included in all rows.

Inputs alternated in two-second blocks between an official public portrait and
the live dark camera. Both detectors found the face in every portrait inference;
neither reported a face in the dark frames. There was no annotated dark-room
person or varied face dataset, so this does not establish low-light accuracy.
Matching external dimensions also does not mean matching internal neural-network
resolution; MediaPipe resizes internally. Confidence thresholds were both 0.6,
which does not make their confidence scales equivalent.

No case reported thermal throttling (`throttled=0x0` before/after); maximum sampled
temperature was 54.0°C. All loaded cases had matching synthetic audio input and
decoded Opus buffer counts. One YuNet 640 loaded sample at 5.14 seconds reported
`nb_error=1`; all other samples reported zero. This is a windowed daemon counter,
not proof of the underlying error's cause. Daemon readiness remained true.
Post-benchmark health returned to 49.62 Hz, no backend error, and zero current
control-loop errors.

## Simulated application load and limits

- 256 MiB resident allocation, touched periodically.
- Two persistent encrypted WebSocket echo streams targeting 50 messages/s each,
  carrying JSON/base64 synthetic PCM payloads.
- Two HTTPS JSON requests/s, approximately 60 KB payload each way, with 100 ms
  mock server delay.
- Synthetic 20 ms audio frames, duplex soxr resampling and actual GStreamer Opus
  encode/decode to a fakesink, without accessing physical microphone or speaker.
- Continuous real camera IPC consumption and a no-op 50 Hz asyncio ticker.

TLS clients and mock servers both ran on the Pi's loopback interface, so server
CPU is included. This models protocol, serialization, codec, scheduling and memory
costs; it does not reproduce WAN behavior, actual external APIs, full WebRTC/AEC,
the complete Live application, or motion following. Short sequential single
trials are not a thermal soak or long-run reliability test. The modest differences
between MediaPipe input sizes should not be interpreted as statistically robust.

The older MediaPipe build logged an SVE capability-query warning while successfully
running its CPU XNNPACK backend. Loaded-process shutdown also printed soxr/nanobind
cleanup warnings about two CSoxr objects; all cases exited successfully. This is
recorded as a cleanup warning, not measured evidence of an ongoing memory leak.

## Reproduction and artifacts

Benchmark source: [tools/diagnostics/bench_face_pi.py](../../../tools/diagnostics/bench_face_pi.py).
Run in an isolated on-Pi directory, using Python 3.12 and the pinned requirements.
The existing daemon camera socket and GStreamer plugins must already be available.
Do not start another daemon. Place these public assets in the working directory:

- `yunet.onnx`: https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- `blaze_face.tflite`: https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
- `portrait.jpg`: https://storage.googleapis.com/mediapipe-assets/portrait.jpg

Every case JSON records the SHA256 of all three assets. Generate a disposable
localhost TLS certificate/key named `bench-cert.pem` and `bench-key.pem`, with a
DNS localhost subject alternative name. The certificate is trusted only by this
benchmark's loopback client. Do not use application credentials.

Example from that isolated directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1   timeout 60 venv312/bin/python bench_face_pi.py   --detector mediapipe --width 320 --height 240 --threads 2   --seconds 30 --fps 15 --load --output results/mediapipe-320-load.json
```

Omit `--load` for idle; use `--detector none` for the control; use 640×480 for
larger input. For the additional YuNet single-worker case, set both `--threads 1`
and `OMP_NUM_THREADS=1`. The original sequential driver is [run-matrix.sh](run-matrix.sh).
[summary.json](summary.json) is derived from the eleven raw case files in this folder.

The user approved the presented SSH fingerprint specifically for this benchmark.
Access used a temporary pinned host file; global known_hosts was unchanged.
No camera frames, room audio, API credentials, or TLS private keys are in these
artifacts. No motor commands, settings changes, daemon restarts, or product code
changes were made. Benchmark processes stopped; the daemon remained powered with
motors enabled. Isolated environments/assets remain in the robot's disposable
`/home/pollen/loopy-face-bench-20260919` directory for reproducibility.

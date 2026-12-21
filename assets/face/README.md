# Face detector asset

Google's short-range BlazeFace float16 task model, downloaded 2026-09-20 from
[the published model asset](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite).
This is the same published asset URL used by our Pi benchmark.

- File: `blaze_face_short_range.tflite` (229746 bytes)
- SHA-256: `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f`
- Runtime: MediaPipe 0.10.18, VIDEO mode, confidence 0.6, 320x240 input.

Keep these exact bytes; runtime startup performs no model download. The wheel's
bundled legacy model differs, so the worker explicitly uses this task asset.
[Official task documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/python).

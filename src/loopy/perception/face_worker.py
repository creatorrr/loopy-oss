
"""Private stdin/stdout detector worker. No SDK, camera, conversation or motion."""

import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np


def eye_landmarks():
    """Return eye centers on one SDK-proposed face crop, in normalized crop coordinates."""
    import mediapipe as mp

    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                          min_detection_confidence=.6) as mesh:
        print(json.dumps({"ready": mp.__version__}), flush=True)
        while header := sys.stdin.buffer.read(8):
            data = sys.stdin.buffer.read(320 * 240 * 3)
            if len(header) != 8 or len(data) != 320 * 240 * 3:
                raise RuntimeError("Incomplete landmark frame")
            frame = np.frombuffer(data, np.uint8).reshape(240, 320, 3)
            result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            eyes = []
            if result.multi_face_landmarks:
                points = result.multi_face_landmarks[0].landmark
                for a, b in ((33, 133), (362, 263)):
                    eyes.append(((points[a].x + points[b].x) / 2, (points[a].y + points[b].y) / 2))
            print(json.dumps(eyes), flush=True)


def pose_landmarks():
    """Track the nose, shoulders, elbows and wrists in the full camera image."""
    import mediapipe as mp

    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                min_detection_confidence=.4) as pose:
        print(json.dumps({"ready": mp.__version__}), flush=True)
        while header := sys.stdin.buffer.read(8):
            data = sys.stdin.buffer.read(320 * 240 * 3)
            if len(header) != 8 or len(data) != 320 * 240 * 3:
                raise RuntimeError("Incomplete pose frame")
            frame = np.frombuffer(data, np.uint8).reshape(240, 320, 3)
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            points = []
            if result.pose_landmarks:
                marks = result.pose_landmarks.landmark
                points = [(marks[i].x, marks[i].y, marks[i].visibility) for i in (0, 11, 12, 13, 14, 15, 16)]
            print(json.dumps(points, allow_nan=False), flush=True)


def run():
    import mediapipe as mp

    if mp.__version__ != "0.10.18":
        raise RuntimeError("This worker requires MediaPipe 0.10.18")
    cv2.setNumThreads(1)
    if sys.argv[1:] == ["--eye-landmarks"]:
        return eye_landmarks()
    if sys.argv[1:] == ["--pose-landmarks"]:
        return pose_landmarks()
    model = (
        Path(__file__).resolve().parents[3] / "assets/face/blaze_face_short_range.tflite"
    )
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        min_detection_confidence=0.6,
    )
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
        print(json.dumps({"ready": mp.__version__}), flush=True)
        timestamp = -1
        while header := sys.stdin.buffer.read(8):
            if len(header) != 8:
                raise RuntimeError("Incomplete face detector timestamp")
            (received_at,) = struct.unpack("<d", header)
            data = sys.stdin.buffer.read(320 * 240 * 3)
            if len(data) != 320 * 240 * 3:
                raise RuntimeError("Incomplete face detector frame")
            frame = np.frombuffer(data, np.uint8).reshape(240, 320, 3)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            timestamp = max(timestamp + 1, int(received_at * 1000))
            result = detector.detect_for_video(image, timestamp)
            boxes = []
            for detection in result.detections[:16]:
                box = detection.bounding_box
                boxes.append(
                    (
                        box.origin_x,
                        box.origin_y,
                        box.width,
                        box.height,
                        detection.categories[0].score,
                    )
                )
            print(json.dumps(boxes), flush=True)


if __name__ == "__main__":
    run()

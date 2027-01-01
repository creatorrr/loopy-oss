"""Private stdin/stdout worker that finds faces, bodies and hands. No SDK, camera, conversation or motion.

A request is ``HEADER`` (width, height, part) and that many BGR pixels. The answer is one line of JSON, every
place a share of the picture's width and height:

    faces    [x0, y0, x1, y1, sure, marks, lips, gaze]. ``marks`` are the points of ``watching.FACE`` in its order and
             ``lips`` left and right corner, then outer top and bottom, then inner top and bottom, or null. ``gaze`` is 0 to 1,
             how much they seem to look into the lens, or null. Only with ``--contact FILE`` (``contact.fetched``)
    bodies   ``JOINTS`` as [x, y, sure], left and right being the person's own
    hands    [x, y, sure, tip x, tip y]: the middle of a palm, and of its fingertips
    small    [x0, y0, x1, y1, sure] of the faces in one of the ``PARTS`` of the picture, looked at three times as large, such as those of
             people on a laptop that somebody holds up. Only for a ``part`` from 1 on, and with Apple Vision
    things   [x0, y0, x1, y1, sure] of what stands out, in one picture a second. Only with ``--things`` and Apple Vision, and not
             yet tried on a Mac: ``perception.curios`` does without

Apple Vision runs on the Neural Engine and sees small, turned and several faces. MediaPipe is the fallback
for the simulator on Linux and sees at most two faces near by, and one body.
"""

import json
import math
import struct
import sys

import cv2
import numpy as np

HEADER = struct.Struct("<HHH")
ACROSS, LARGER = 4, 3  # parts in a row, which overlap, and how much larger each is made
PARTS = ACROSS**2
JOINTS = ("nose", "right_ear", "left_ear", "right_shoulder", "left_shoulder", "right_elbow", "left_elbow", "right_wrist", "left_wrist")


RIGHT_EYE, LEFT_EYE = slice(0, 6), slice(19, 25)  # among ``watching.FACE``: corners and lids


def opened(eye):
    """How far the lids of an eye are apart, as a share of its width. ``eye`` has its corners, then the lower lid and the upper."""
    return float(np.linalg.norm(eye[2:4].mean(0) - eye[4:6].mean(0)) / max(1e-6, np.linalg.norm(eye[1] - eye[0])))


class Gaze:
    """How likely it is that somebody looks into the lens, from their whole face, so that head and pupils count together (``perception.contact``)."""

    WIDE, TALL, LOWER = 3., 3.9, .5  # the cut in eye distances, and how far its middle is below the eyes
    APART = 34.  # pixels between the eyes, about 1.5 m. With fewer there is too little of an eye to see where it looks
    MOST = 2  # faces in a picture, the nearest first
    MIDDLE, WIDTH = -7.4, 1.5  # the network's own middle is 0, for photographs. Seen from below and through glasses everything scores lower
    OPEN, LOWERED = .2, 25.  # lids less far apart than this share of the eye's width make it less likely, by so much
    MEAN, SPREAD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)

    def __init__(self, path):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.log_severity_level = 2, 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")  # its threads would go round and round for a while after every picture
        self.net = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def look(self, frame, faces):
        """Add to each row of ``faces`` how likely that is, or None."""
        size = np.array(frame.shape[1::-1])
        eyes = [None if row[5] is None else [np.array(row[5])[eye] * size for eye in (RIGHT_EYE, LEFT_EYE)] for row in faces]
        near = sorted((i for i, pair in enumerate(eyes) if pair), key=lambda i: -np.linalg.norm(np.subtract(*eyes[i]).mean(0)))[:self.MOST]
        for i, row in enumerate(faces):
            face = self.cut(frame, *(eye.mean(0) for eye in eyes[i])) if i in near else None
            row.append(None if face is None else round(self.chance(face, np.mean([opened(eye) for eye in eyes[i]])), 3))

    def cut(self, frame, right, left):
        """The face level and upright, 224 pixels a side, or None if its eyes are too small or not both in the picture."""
        apart = float(np.linalg.norm(left - right))
        if apart < self.APART or min(*right, *left) < 0 or (np.maximum(right, left) >= frame.shape[1::-1]).any():
            return None
        (cos, sin), scale = (left - right) / apart, 224 / apart / np.array([self.WIDE, self.TALL])
        turn = np.array([(cos, sin), (-sin, cos)]) * scale[:, None]
        middle = (right + left) / 2 + self.LOWER * apart * np.array([-sin, cos])
        return cv2.warpAffine(frame, np.column_stack((turn, 112 - turn @ middle)), (224, 224), borderMode=cv2.BORDER_REPLICATE)

    def chance(self, face, lids=1.):
        """``lids`` is how far they are open. With glasses, somebody who looks down on a bright telephone can pass for looking here but for them."""
        rows = (cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - self.MEAN) / self.SPREAD
        away, here = self.net.run(None, {self.net.get_inputs()[0].name: rows.transpose(2, 0, 1)[None]})[0][0].tolist()
        return 1 / (1 + math.exp(-(here - away - self.MIDDLE) / self.WIDTH + self.LOWERED * max(0., self.OPEN - lids)))


def rounded(rows):
    return [[round(float(v), 5) for v in row] for row in rows]


class Vision:
    MARKS = [0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19, 54, 53, 56, 58, 75, 74, 73,
             7, 8, 9, 10, 11, 12, 20, 21, 22, 23, 24, 25, 50, 51, 55, 57, 59, 60, 61, 46, 47, 48, 49, 52]
    LIPS = [26, 33, 30, 37, 40, 41]
    ROOM = 360
    BODY = ("head_joint", "right_ear_joint", "left_ear_joint", "right_shoulder_1_joint", "left_shoulder_1_joint",
            "right_forearm_joint", "left_forearm_joint", "right_hand_joint", "left_hand_joint")
    things, count = False, 0  # whether to look for what stands out, and pictures so far
    PALM, TIPS = ("VNHLKWRI", "VNHLKIMCP", "VNHLKPMCP"), ("VNHLKITIP", "VNHLKMTIP", "VNHLKRTIP")

    def __init__(self, things=False):
        import objc
        import Quartz
        import Vision

        self.pool, self.cv, self.vn = objc.autorelease_pool, Quartz, Vision
        self.handler, self.buffers = Vision.VNSequenceRequestHandler.alloc().init(), {}
        self.things = things

    def _load(self, name, picture):
        """Copy a picture into the buffer kept for that name. The one before it under that name is gone."""
        cv, (h, w) = self.cv, picture.shape[:2]
        if (buffer := self.buffers.get((name, w, h))) is None:
            _, buffer = cv.CVPixelBufferCreate(None, w, h, cv.kCVPixelFormatType_32BGRA, {cv.kCVPixelBufferIOSurfacePropertiesKey: {}}, None)
            self.buffers[name, w, h] = buffer
        cv.CVPixelBufferLockBaseAddress(buffer, 0)
        stride = cv.CVPixelBufferGetBytesPerRow(buffer)
        pixels = np.frombuffer(cv.CVPixelBufferGetBaseAddress(buffer).as_buffer(stride * h), np.uint8)
        cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA, dst=pixels.reshape(h, stride // 4, 4)[:, :w])
        cv.CVPixelBufferUnlockBaseAddress(buffer, 0)
        return buffer

    def _perform(self, buffer, *requests):
        done, error = self.handler.performRequests_onCVPixelBuffer_error_(requests, buffer, None)
        if not done:
            raise RuntimeError(f"Vision failed: {error}")

    @staticmethod
    def _joints(found, names):
        """(n, 3) of x, y and confidence. Vision counts y from the bottom."""
        points, _ = found.recognizedPointsForJointsGroupName_error_("VNIPOAll", None)
        return np.array([(p.x(), 1 - p.y(), p.confidence()) if (p := points.get(name)) else (0, 0, 0) for name in names], float)

    def look(self, frame):
        vn, (h, w) = self.vn, frame.shape[:2]
        # Somebody at a desk fills the picture, and the body model only knows people who do not: it finds 1 in 10
        # of them as they are, and nearly all with empty room around them.
        low, wide = round(self.ROOM * h / w), self.ROOM * 16 // 9
        roomy = np.full((self.ROOM, wide, 3), 110, np.uint8)
        edge = (wide - self.ROOM) // 2
        roomy[:low, edge:edge + self.ROOM] = cv2.resize(frame, (self.ROOM, low), interpolation=cv2.INTER_AREA)
        with self.pool():
            buffer = self._load("frame", frame)
            faces, bodies, hands = (kind.alloc().init() for kind in (
                vn.VNDetectFaceRectanglesRequest, vn.VNDetectHumanBodyPoseRequest, vn.VNDetectHumanHandPoseRequest))
            hands.setMaximumHandCount_(4)
            self._perform(buffer, faces, hands)
            self._perform(self._load("roomy", roomy), bodies)
            seen = list(faces.results() or ())[:6]
            if seen:
                # Landmarks alone would look with an older detector, which misses small and turned faces.
                # They come back in an order of their own, each with the box it was given.
                detail = vn.VNDetectFaceLandmarksRequest.alloc().init()
                detail.setInputFaceObservations_(seen)
                self._perform(buffer, detail)
                seen = detail.results() or seen
            self.count += 1
            more = self._things(buffer) if self.things and self.count % 15 == 0 else {}
            return dict(**more, faces=[self._face(face) for face in seen],
                        bodies=[rounded((self._joints(b, self.BODY) - (edge / wide, 0, 0)) * (wide / self.ROOM, self.ROOM / low, 1))
                                for b in bodies.results() or ()],
                        hands=rounded(row for h in hands.results() or () if (row := self._hand(h))))

    def small(self, frame, part):
        """The faces in one part of the picture. Of faces 30 to 50 pixels wide, as on a laptop, Vision misses most at the picture's own size and finds most of them so."""
        (h, w), (row, column) = frame.shape[:2], divmod(part - 1, ACROSS)
        high, wide = h // LARGER, w // LARGER
        top, left = (h - high) * row // (ACROSS - 1), (w - wide) * column // (ACROSS - 1)
        faces = self.vn.VNDetectFaceRectanglesRequest.alloc().init()
        with self.pool():
            self._perform(self._load("part", cv2.resize(frame[top:top + high, left:left + wide], (w, h), interpolation=cv2.INTER_LINEAR)), faces)
            boxes = [(face.boundingBox(), face.confidence()) for face in faces.results() or ()]
        return rounded(((left + b.origin.x * wide) / w, (top + (1 - b.origin.y - b.size.height) * high) / h,
                        (left + (b.origin.x + b.size.width) * wide) / w, (top + (1 - b.origin.y) * high) / h, sure) for b, sure in boxes)

    def _things(self, buffer):
        """What stands out, by Vision's saliency of objects. If it cannot, it is not asked again and nothing else suffers."""
        try:
            request = self.vn.VNGenerateObjectnessBasedSaliencyImageRequest.alloc().init()
            self._perform(buffer, request)
            boxes = [(thing.boundingBox(), thing.confidence()) for found in request.results() or () for thing in found.salientObjects() or ()]
            return dict(things=rounded((b.origin.x, 1 - b.origin.y - b.size.height, b.origin.x + b.size.width, 1 - b.origin.y, sure) for b, sure in boxes))
        except Exception:
            self.things = False
            return {}

    def _face(self, found):
        box, marks, lips = found.boundingBox(), None, None
        x, y, w, h = box.origin.x, 1 - box.origin.y, box.size.width, box.size.height  # y is its lower edge
        if (face := found.landmarks()) is not None:
            points = face.allPoints().normalizedPoints()
            place = np.array([(points[i].x, points[i].y) for i in self.MARKS + self.LIPS]) * (w, -h) + (x, y)
            marks, lips = rounded(place[:len(self.MARKS)]), rounded(place[len(self.MARKS):])
        return [*rounded([(x, y - h, x + w, y, face.confidence() if face else .3)])[0], marks, lips]

    def _hand(self, found):
        palm, tips = self._joints(found, self.PALM), self._joints(found, self.TIPS)
        if (palm[:, 2] > .2).sum() < 2:
            return None
        palm = palm[palm[:, 2] > .2].mean(0)
        tip = tips[tips[:, 2] > .2].mean(0) if (tips[:, 2] > .2).any() else palm
        return *palm, *tip[:2]


class MediaPipe:
    small = None  # it sees nobody farther than across a desk, however large the picture is made
    MARKS = [7, 133, 144, 153, 160, 157, 46, 52, 55, 107, 105, 70, 240, 99, 131, 218, 34, 227, 93,
             249, 362, 373, 380, 387, 384, 276, 282, 285, 336, 334, 300, 327, 328, 429, 438, 264, 447, 323, 168, 197, 5, 4, 2]
    LIPS = [61, 291, 0, 17, 13, 14]
    BODY = [0, 8, 7, 12, 11, 14, 13, 16, 15]
    PALM = (16, 18, 20), (15, 17, 19)

    def __init__(self):
        import mediapipe

        if mediapipe.__version__ != "0.10.18":
            raise RuntimeError("This worker requires MediaPipe 0.10.18")
        cv2.setNumThreads(1)
        self.face = mediapipe.solutions.face_mesh.FaceMesh(max_num_faces=2, min_detection_confidence=.5)
        self.body = mediapipe.solutions.pose.Pose(model_complexity=0, min_detection_confidence=.4)

    def look(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        faces, bodies, hands = [], [], []
        for found in self.face.process(rgb).multi_face_landmarks or ():
            points = np.array([(p.x, p.y) for p in found.landmark])
            faces.append([*rounded([(*points.min(0), *points.max(0), .8)])[0], rounded(points[self.MARKS]), rounded(points[self.LIPS])])
        if (found := self.body.process(rgb).pose_landmarks) is not None:
            points = np.array([(p.x, p.y, p.visibility) for p in found.landmark])
            bodies.append(rounded(points[self.BODY]))
            hands = rounded((*points[list(palm)].mean(0), *points[palm[2], :2]) for palm in self.PALM if points[palm[0], 2] > .5)
        return dict(faces=faces, bodies=bodies, hands=hands)


def looked(gaze, frame, faces):
    """Ask ``gaze`` about these faces. Returns who to ask the next time: nobody, once it has failed. All else that is seen matters more."""
    try:
        gaze.look(frame, faces)
        return gaze
    except Exception as error:
        print(f"no gaze any more: {error}", file=sys.stderr)
        return None


def main():
    source, engine, gaze = sys.stdin.buffer, Vision("--things" in sys.argv) if sys.argv[1] == "--vision" else MediaPipe(), None
    engine.look(np.zeros((720, 1280, 3), np.uint8))  # loads the models
    if "--contact" in sys.argv:
        try:
            gaze = Gaze(sys.argv[sys.argv.index("--contact") + 1])
        except Exception as error:  # then nobody knows where they look, and all else goes on
            print(f"no gaze: {error}", file=sys.stderr)
    print(json.dumps({"ready": type(engine).__name__ + ", gaze" * (gaze is not None)}), flush=True)
    while header := source.read(HEADER.size):
        w, h, part = HEADER.unpack(header)
        pixels = source.read(w * h * 3)
        if len(pixels) != w * h * 3:
            break
        frame = np.frombuffer(pixels, np.uint8).reshape(h, w, 3)
        seen = engine.look(frame)
        gaze = gaze and looked(gaze, frame, seen["faces"])
        if part and engine.small:
            seen["small"] = engine.small(frame, part)
        print(json.dumps(seen, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

"""Read one requested camera image locally, before WebRTC compression."""
import importlib.util
import re
import sys

import cv2
import numpy as np


def available():
    return sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None


def _recognize(data):
    import objc
    import Vision
    from Foundation import NSData, NSDictionary

    with objc.autorelease_pool():
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)
        request.setMinimumTextHeight_(.005)
        image = NSData.dataWithBytes_length_(data, len(data))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(image, NSDictionary.dictionary())
        ok, _ = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError("Camera text recognition unavailable")
        return [(float(word.confidence()), str(word.string()))
                for observation in request.results() for word in observation.topCandidates_(1)]


def _lines(candidates):
    result = []
    for confidence, line in candidates:
        line = " ".join(line.split())
        if (confidence < .75 or sum(c.isalnum() for c in line) < 3 or line in result
                or re.search(r"password|passcode|secret|token|authorization|bearer|api[ _-]?key|"
                             r"sk-[\w-]+|[\w-]{32,}|(?:\d[ -]?){13,}", line, re.I)):
            continue
        if len(result) == 12 or sum(len(s) for s in result) + len(line) > 900:
            break
        result.append(line)
    return "\n".join(result)


def read_text(jpeg):
    """Try a second sampling scale for small type. Never modify the source."""
    text = _lines(_recognize(jpeg))
    if text:
        return text
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return ""
    scale = min(2., 2880 / max(gray.shape))
    zoom = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    clear = cv2.addWeighted(zoom, 2., cv2.GaussianBlur(zoom, (0, 0), 1.7), -1., 0.)
    ok, data = cv2.imencode(".png", clear)
    return _lines(_recognize(data.tobytes())) if ok else ""

"""Bounded cloud image encoding; callers run this work off the control loop."""

import cv2

LIVE_WIDTH = 768
LIVE_HEIGHT = 432
PNG_COMPRESSION = 6
JPEG_QUALITY = 95


def _resize(image):
    """Fit the source into the Live frame bounds without stretching/upscaling."""
    height, width = image.shape[:2]
    scale = min(1.0, LIVE_WIDTH / width, LIVE_HEIGHT / height)
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    return image


def encode_live_png(image, *, dashboard=False) -> bytes:
    image = _live_pixels(image, dashboard)
    ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
    if not ok or len(encoded) > 4 * 1024 * 1024:
        raise ValueError('Live PNG encoding failed or exceeded size limit')
    return encoded.tobytes()


def encode_live_jpeg(image, *, dashboard=False) -> bytes:
    image = _live_pixels(image, dashboard)
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok or len(encoded) > 4 * 1024 * 1024:
        raise ValueError('Live JPEG encoding failed or exceeded size limit')
    return encoded.tobytes()


def _live_pixels(image, dashboard):
    if dashboard:
        if image.shape != (768, 768, 3):
            raise ValueError('Dashboard must be 768x768 BGR')
        return image
    return _resize(image)

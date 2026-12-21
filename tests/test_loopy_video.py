"""Outgoing video limits do not change native capture or local HUD exports."""
import cv2
import numpy as np

from loopy.perception.hud import HudSnapshot, render, render_image
from loopy.perception.video import encode_live_png


def test_live_png_resizes_native_pixels_and_uses_compression_six(monkeypatch):
    image = np.random.default_rng(7).integers(0,256,(720,1280,3),dtype=np.uint8)
    original = image.copy()
    encode = cv2.imencode
    options = []
    def record(extension, frame, params):
        options.append((extension, params))
        return encode(extension, frame, params)
    monkeypatch.setattr(cv2, 'imencode', record)
    result = encode_live_png(image)
    decoded = cv2.imdecode(np.frombuffer(result,np.uint8),1)
    assert decoded.shape == (432,768,3)
    assert np.array_equal(decoded, cv2.resize(image,(768,432),interpolation=cv2.INTER_AREA))
    assert np.array_equal(image, original)
    assert options == [('.png', [cv2.IMWRITE_PNG_COMPRESSION,6])]


def test_hud_downsizes_only_cloud_png():
    image = np.full((720,1280,3),80,np.uint8)
    snapshot = HudSnapshot(1,1,10.,1280,720)
    png = render(b'',snapshot,source=image,image_format='png')
    jpg = render(b'',snapshot,source=image)
    decoded = cv2.imdecode(np.frombuffer(png,np.uint8),1)
    assert np.array_equal(decoded,cv2.resize(render_image(image,snapshot),(768,432),interpolation=cv2.INTER_AREA))
    assert cv2.imdecode(np.frombuffer(jpg,np.uint8),1).shape == image.shape


def test_live_jpeg_uses_same_dimensions_and_quality_95(monkeypatch):
    from loopy.perception.video import encode_live_jpeg
    image = np.full((720,1280,3),80,np.uint8)
    encode=cv2.imencode
    options=[]
    def record(extension,frame,params):
        options.append((extension,params))
        return encode(extension,frame,params)
    monkeypatch.setattr(cv2,'imencode',record)
    result=encode_live_jpeg(image)
    assert result.startswith(b'\xff\xd8')
    assert cv2.imdecode(np.frombuffer(result,np.uint8),1).shape==(432,768,3)
    assert options==[('.jpg',[cv2.IMWRITE_JPEG_QUALITY,95])]
    hud=render(b'',HudSnapshot(1,1,10.,1280,720),source=image,image_format='live-jpeg')
    assert cv2.imdecode(np.frombuffer(hud,np.uint8),1).shape==(432,768,3)

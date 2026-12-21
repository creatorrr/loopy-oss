"""Export read-only depth-confidence evidence for source-photo annotators.

This never moves annotations or selects replacement anchors. The score is a
model confidence value, not a probability or evidence that a shape is correct.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np
from PIL import Image, ImageDraw

from annotated_cloud import inside_polygon, to_original, to_prediction
from annotation_tool import digest, save_json, validate


def analyze(bundle, annotations, depth, confidence):
    validate(annotations, bundle)
    if depth.ndim != 3 or confidence.shape != depth.shape:
        raise ValueError('Expected matching frame/height/width depth and confidence.')
    if len(bundle['frames']) != len(depth) or not np.isfinite(confidence).all():
        raise ValueError('Frame count mismatch or nonfinite confidence.')
    if sorted(item['frame_index'] for item in bundle['frames']) != list(range(len(depth))):
        raise ValueError('Bundle frame indices must match the zero-based prediction sequence.')
    size = np.asarray(bundle['image_size'])
    n, h, w = depth.shape
    if round(size[1] * w / size[0] / 14) * 14 != h or h > w:
        raise ValueError('Only the verified resize-only landscape preprocessing is supported.')
    threshold = float(np.median(confidence))
    valid = np.isfinite(depth) & (depth > 0)
    support = valid & (confidence >= threshold)
    v, u = np.indices((h, w))
    original = to_original(np.column_stack([u.ravel(), v.ravel()]), size, (h, w))

    def anchor(point, frame):
        pixel = np.clip(np.rint(to_prediction(point, size, (h, w))).astype(int), [0, 0], [w-1, h-1])
        x, y = pixel
        value = float(depth[frame, y, x])
        return {'photo_pixel': point, 'prediction_pixel': pixel.tolist(),
                'depth_raw': value if np.isfinite(value) else None,
                'confidence': float(confidence[frame, y, x]),
                'valid_depth': bool(valid[frame, y, x]),
                'meets_confidence_gate': bool(confidence[frame, y, x] >= threshold),
                'usable_anchor': bool(support[frame, y, x])}

    regions = []
    for region in annotations['regions']:
        frame = region['frame_index']
        mask = inside_polygon(original, region['polygon']).reshape(h, w)
        points = [dict(index=i, **anchor(p, frame)) for i, p in enumerate(region.get('fit_points', []))]
        regions.append({'id': region['id'], 'frame_index': frame, 'anchors': points,
                        'usable_anchor_count': sum(p['usable_anchor'] for p in points),
                        'polygon_pixels': int(mask.sum()),
                        'supported_polygon_pixels': int((mask & support[frame]).sum())})
    scale = annotations.get('scale_reference')
    report = {'version': 1, 'source': bundle['source'], 'image_size': size.tolist(),
              'prediction_size': [w, h], 'confidence_threshold': threshold,
              'gate': 'finite positive depth and confidence >= global median; same as explicit plane anchors',
              'limitations': ['Confidence is not a calibrated probability or proof of geometry.',
                              'Only choose visible points on the intended physical surface.',
                              'Three usable anchors still need noncollinear, consistent 3D support.',
                              'No annotations, thresholds or geometry are changed by this report.'],
              'frames': [{'frame_index': i, 'supported_fraction': float(support[i].mean())} for i in range(n)],
              'regions': regions,
              'scale_reference': {key: anchor(scale[key], scale['frame_index']) for key in ('a', 'b')} if scale else None}
    return report, support, valid


def export(root, workspace, frames='annotated'):
    bundle = json.loads((workspace/'bundle.json').read_text())
    annotations_path = workspace/'annotations.json'
    annotations = json.loads(annotations_path.read_text())
    predictions = (root/'results'/bundle['source']['scan']/'predictions.npz').resolve()
    if not predictions.is_relative_to(root.resolve()/'results'):
        raise ValueError('Predictions must be inside the trial results directory.')
    source_hash = digest(predictions)
    if source_hash != bundle['source']['predictions_sha256']:
        raise ValueError('Predictions do not match this source bundle.')
    annotations_hash = digest(annotations_path)
    with np.load(predictions, allow_pickle=False) as saved:
        depth, confidence = saved['depth'], saved['depth_conf']
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if confidence.ndim == 4 and confidence.shape[-1] == 1:
            confidence = confidence[..., 0]
        report, support, valid = analyze(bundle, annotations, depth, confidence)
    selected = set(range(len(bundle['frames']))) if frames == 'all' or not annotations['regions'] else {
        r['frame_index'] for r in annotations['regions']}
    if annotations.get('scale_reference'):
        selected.add(annotations['scale_reference']['frame_index'])
    stamp = datetime.now(timezone.utc).strftime('support-%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8]
    out = workspace/stamp
    out.mkdir(mode=0o700)
    size = tuple(bundle['image_size'])
    for item in bundle['frames']:
        frame = item['frame_index']
        if frame not in selected:
            continue
        with Image.open(item['path']) as raw:
            if raw.size != size:
                raise ValueError('Source image size differs from bundle.')
            photo = raw.convert('RGBA')
        overlay = np.zeros((*support.shape[1:], 4), np.uint8)
        overlay[support[frame]] = [0, 210, 175, 38]
        overlay[~support[frame]] = [255, 115, 0, 95]
        overlay[~valid[frame]] = [210, 0, 210, 125]
        photo = Image.alpha_composite(photo, Image.fromarray(overlay).resize(size, Image.Resampling.NEAREST)).convert('RGB')
        draw = ImageDraw.Draw(photo)
        for region in report['regions']:
            if region['frame_index'] != frame:
                continue
            for p in region['anchors']:
                x, y = p['photo_pixel']
                color = '#00ffd0' if p['usable_anchor'] else '#ff4030'
                draw.ellipse((x-5, y-5, x+5, y+5), outline=color, width=2)
                draw.text((x+6, y-10), f"{region['id']}:p{p['index']}", fill=color, stroke_width=1, stroke_fill='black')
        canvas = Image.new('RGB', (size[0], size[1]+48), '#10191e')
        canvas.paste(photo, (0, 0)); draw = ImageDraw.Draw(canvas)
        draw.text((8, size[1]+6), f'frame {frame}: teal=passes anchor gate; orange=below confidence gate; magenta=invalid depth', fill='white')
        draw.text((8, size[1]+25), 'Original photo coordinates. Model confidence does not prove geometry. Anchors: green=usable / red=unusable.', fill='white')
        canvas.save(out/f'frame-{frame:03d}.png')
    if digest(predictions) != source_hash or digest(annotations_path) != annotations_hash:
        raise ValueError('Inputs changed during evidence export; discard this incomplete directory.')
    report.update(annotations_sha256=annotations_hash, overlays=sorted(selected))
    save_json(out/'report.json', report)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--frames', choices=['annotated', 'all'], default='annotated')
    args = parser.parse_args()
    print(export(args.root.resolve(), args.workspace.resolve(), args.frames))


if __name__ == '__main__':
    main()

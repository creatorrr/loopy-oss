"""Export representative successes and every held-out RGB-finder failure."""

import json
import os
import tempfile

import cv2
import numpy as np
from scoring import image


def sequence(episode, row):
    ids = list(episode["prefix"])
    node = "away"
    for action in row["actions"]:
        ids.extend(episode["edges"][row["variant"]][f"{node}/{action}"][1:])
        node = action
    return ids


def export_pair(path, folder, episode, baseline, visual):
    seqs = [sequence(episode, r) for r in (baseline, visual)]
    labels = [
        f"{r['policy']}   {' → '.join(r['actions'])}".replace("→", ">")
        for r in (baseline, visual)
    ]
    fd, name = tempfile.mkstemp(suffix=".mp4", dir=path.parent)
    os.close(fd)
    try:
        writer = cv2.VideoWriter(
            name, cv2.VideoWriter_fourcc(*"avc1"), 12.5, (1280, 400)
        )
        if not writer.isOpened():
            raise RuntimeError("An H.264 encoder is required for example MP4s")
        try:
            for i in range(max(map(len, seqs))):
                canvas = np.zeros((400, 1280, 3), np.uint8)
                for side, (ids, caption) in enumerate(zip(seqs, labels, strict=True)):
                    x = side * 640
                    canvas[:360, x : x + 640] = image(folder, ids[min(i, len(ids) - 1)])
                    cv2.putText(
                        canvas,
                        caption,
                        (x + 12, 385),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (230, 230, 230),
                        1,
                        cv2.LINE_AA,
                    )
                writer.write(canvas)
        finally:
            writer.release()
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def examples(output, rows):
    folder = output / "examples"
    folder.mkdir(exist_ok=True)
    index = []
    controls = {
        (r["scene"], r["seed"], r["variant"]): r
        for r in rows
        if r["policy"] == "pose_only"
    }
    illustrated = set()
    for row in rows:
        if row["policy"] != "visual" or row["split"] != "held_out":
            continue
        scene, seed, variant = row["scene"], row["seed"], row["variant"]
        if row["success"] and (scene in illustrated or variant == "stationary"):
            continue
        if row["success"]:
            illustrated.add(scene)
        layout = output / f"{scene}-{seed:02d}"
        episode = json.loads((layout / "episode.json").read_text())
        filename = f"{scene}-{seed:02d}-{variant}-{'found' if row['success'] else 'missed'}.mp4"
        export_pair(
            folder / filename, layout, episode, controls[scene, seed, variant], row
        )
        index.append(
            {
                "file": filename,
                "scene": scene,
                "seed": seed,
                "variant": variant,
                "visual_success": row["success"],
                "visual_final_error_deg": row["error_deg"],
            }
        )
    from camera import write_json

    write_json(folder / "index.json", index)

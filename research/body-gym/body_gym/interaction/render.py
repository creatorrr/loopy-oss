"""Render only simulator controls. Run in the local Mac simulator environment."""

import json
import sys
from importlib.resources import files
from pathlib import Path

import cv2
import mujoco
import numpy as np

W, H = 480, 344
PAD = 16
WIDTH, HEIGHT = 2 * W + 3 * PAD, H + 148
INK = (244, 243, 242)
DIM = (170, 166, 160)
TEAL = (179, 224, 103)
GOLD = (113, 185, 254)


def text(img, x, y, s, size=0.49, color=INK, thick=1):
    cv2.putText(
        img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA
    )


def place_title(title):
    """Keep space on each side for the wordmark and chapter counter."""
    left, right = 272, WIDTH - 134
    size = 0.59
    width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]
    if width > right - left:
        size *= (right - left - 2) / width
        width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]
    return max(left, min(WIDTH // 2 - 85, right - width)), size


def camera_signals(frame, series, t, axis):
    """The gold trace is the person's input. Side values are simulated poses."""
    angle, size, seen, lr, lx, rr, rx = series[t]
    title = "FACE TILT" if axis == 0 else "FACE SIZE"
    value = f"{angle:+.0f} deg" if axis == 0 else f"{size:+.0f} %"
    text(frame, 23, H + 88, title, 0.47, DIM)
    text(frame, 133, H + 88, value if seen else "out of view", 0.53, GOLD, 1)
    left, right, base = 267, WIDTH - 29, H + 83
    cv2.line(frame, (left, base), (right, base), (67, 61, 56), 1)

    def position(i):
        return left + round((right - left) * i / max(1, len(series) - 1))

    def point(i):
        height = np.clip(series[i, axis] / (32 if not axis else 58), -1, 1)
        return (position(i), base - round(height * 19))

    for i in range(1, len(series)):
        if series[i, 2] and series[i - 1, 2]:
            cv2.line(
                frame,
                point(i - 1),
                point(i),
                GOLD if i <= t else (88, 79, 70),
                2,
                cv2.LINE_AA,
            )
    cv2.line(frame, (position(t), base - 19), (position(t), base + 19), INK, 1)
    if seen:
        cv2.circle(frame, point(t), 4, GOLD, -1, cv2.LINE_AA)
    for j, (roll, mm) in enumerate(((lr, lx), (rr, rx))):
        x = PAD + j * (W + PAD)
        color = TEAL if j else INK
        amount = mm if axis else roll
        label = "Lean" if axis else "Roll"
        units = "mm" if axis else "deg"
        text(frame, x + 6, H + 129, f"{label}  {amount:+.1f} {units}", 0.52, color)
        center = x + 325
        y = H + 123
        cv2.line(frame, (center - 145, y), (center + 145, y), (75, 68, 60), 4)
        cv2.line(frame, (center, y - 7), (center, y + 7), DIM, 1)
        u = center + round(np.clip(amount / (7 if axis else 15), -1, 1) * 145)
        cv2.line(frame, (center, y), (u, y), color, 4)
        cv2.circle(frame, (u, y), 4, color, -1, cv2.LINE_AA)


def draw(out):
    model = mujoco.MjModel.from_xml_path(
        str(files("reachy_mini") / "descriptions/reachy_mini/mjcf/scenes/empty.xml")
    )
    model.vis.quality.shadowsize = 512
    model.vis.quality.offsamples = 2
    dt = round(0.02 / model.opt.timestep)
    assert np.isclose(dt * model.opt.timestep, 0.02)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 0.66, 160, -14
    camera.lookat[:] = (0, 0, 0.195)
    bundle = np.load(out / "scenes.npz", allow_pickle=False)
    with mujoco.Renderer(model, H, W) as renderer:
        video = cv2.VideoWriter(
            str(out / "preview.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            25,
            (WIDTH, HEIGHT),
        )
        if not video.isOpened():
            raise RuntimeError("No video codec")
        timeline = []
        frames = 0
        try:
            for i, title in enumerate(bundle["titles"]):
                tracks = bundle["scene_" + str(i)]
                levels = bundle["levels_" + str(i)]
                social = bundle.get(f"social_{i}")
                axis = int(bundle.get(f"axis_{i}", 0))
                camera.azimuth = 113 if axis else 160
                timeline.append(
                    dict(
                        scene=i + 1,
                        title=str(title),
                        start_s=frames / 25,
                        duration_s=len(levels) / 25,
                    )
                )
                datas = [mujoco.MjData(model), mujoco.MjData(model)]
                for data, track in zip(datas, tracks, strict=True):
                    data.ctrl[:] = track[0]
                    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = data.ctrl
                    mujoco.mj_forward(model, data)
                    mujoco.mj_step(model, data, nstep=200)
                title_x, title_size = place_title(str(title))
                for t in range(len(levels)):
                    frame = np.full((HEIGHT, WIDTH, 3), (31, 28, 24), np.uint8)
                    text(frame, 20, 32, "LOOPY", 0.62, TEAL, 2)
                    text(frame, 102, 32, "/   MOTION STUDY", 0.49, DIM)
                    text(
                        frame,
                        WIDTH - 108,
                        32,
                        f"{i + 1:02d}  /  {len(bundle['titles']):02d}",
                        0.5,
                    )
                    text(frame, title_x, 32, str(title), title_size)
                    for j, data in enumerate(datas):
                        for tick in (2 * t, 2 * t + 1):
                            data.ctrl[:] = tracks[j, tick]
                            mujoco.mj_step(model, data, nstep=dt)
                        x = PAD + j * (W + PAD)
                        renderer.update_scene(data, camera=camera)
                        frame[53 : 53 + H, x : x + W] = renderer.render()[:, :, ::-1]
                        cv2.rectangle(
                            frame, (x + 12, 65), (x + 48, 101), (35, 30, 24), -1
                        )
                        text(frame, x + 23, 91, "XY"[j], 0.65, INK, 2)
                    if social is not None:
                        camera_signals(frame, social, t, axis)
                        if frames == 0:
                            cv2.imwrite(str(out / "first.png"), frame)
                        video.write(frame)
                        frames += 1
                        continue
                    for ch, label, color in [(0, "Room", GOLD), (1, "Loopy", TEAL)]:
                        y = H + 82 + ch * 28
                        text(frame, 22, y + 5, label, 0.48)
                        for k, power in enumerate(
                            np.interp(
                                np.linspace(0, len(levels) - 1, 215),
                                np.arange(len(levels)),
                                levels[:, ch],
                            )
                        ):
                            x = 96 + 4 * k
                            h = round(np.clip(np.sqrt(power) * 27, 0, 11))
                            cv2.line(
                                frame,
                                (x, y - h),
                                (x, y + h),
                                color if k * len(levels) <= 215 * t else (86, 77, 70),
                                2,
                            )
                    x = 96 + round(856 * t / max(1, len(levels) - 1))
                    cv2.line(frame, (x, H + 66), (x, H + 126), INK, 1)
                    if frames == 0:
                        cv2.imwrite(str(out / "first.png"), frame)
                    video.write(frame)
                    frames += 1
                print(i + 1, title, frames, flush=True)
        finally:
            video.release()
    (out / "timeline.json").write_text(json.dumps(timeline, indent=2))


if __name__ == "__main__":
    draw(Path(sys.argv[1]))

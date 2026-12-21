"""Clocked, paired conversations at a fixed perch. Times in the simulator are 50 Hz ticks."""

from __future__ import annotations

import json
from dataclasses import astuple
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action, json_action
from .controller import Writer, pack
from .conversation_contract import AXES, FACTOR, FIELD, IDLE, PACKET, RATE
from .conversation_sources import phrases
from .scene import ROOMS, Scene

PERSONAS = (
    "You are Loopy. Be playful and a little shy. Notice with one antenna first, then gently lean in. Let uncertainty linger.",
    "You are Loopy. Be outgoing and expressive. Investigate unfamiliar things promptly and settle after each gesture.",
)


def specification(group, variant):
    if not 0 <= group < 192 or not 0 <= variant < 4:
        raise ValueError("unknown conversational situation")
    rng = np.random.default_rng(90403 + group)
    split = ("train",) * 6 + ("validation", "test")
    split = split[group % 8]
    family = (
        "speech"
        if group < 96
        else "environment"
        if group < 144
        else "explore"
        if group < 168
        else "instruction"
    )
    return dict(
        group=group,
        variant=variant,
        split=split,
        family=family,
        room=str(rng.choice(ROOMS[split])),
        perch=str(rng.choice(["room", "room-offset"])),
        duration=int(
            rng.integers(55, 66) if family == "explore" else rng.integers(23, 37)
        ),
        phase=int(rng.integers(0, 54)),
        side=int(rng.choice([-1, 1])),
        yaw=int(rng.integers(-4, 5)),
        valence=round(float(rng.uniform(-0.6, 0.9)), 2),
        arousal=round(float(rng.uniform(0.35, 0.85)), 2),
        preview=int(rng.choice([0, 7, 15])),
        personality=(variant // 2 if family == "explore" else int(rng.integers(2))),
    )


def sound_window(data, end):
    window = np.zeros(2 * RATE, np.float32)
    end = max(0, min(len(data), end))
    part = data[max(0, end - len(window)) : end]
    if len(part):
        window[-len(part) :] = part
    return window


@lru_cache(maxsize=4)
def alignment_index(voices):
    return json.loads((voices / "alignments.json").read_bytes())


class Conversation:
    def __init__(self, spec, bakes, voices):
        self.spec = s = spec
        g, v, family = s["group"], s["variant"], s["family"]
        self.ticks = s["duration"] * 50
        self.room = np.zeros(self.ticks * PACKET, np.float32)
        self.own = np.zeros_like(self.room)
        self.events, self.beats, self.directives = [], {}, []
        self.scene = Scene(
            bakes, s["room"], s["perch"], np.random.default_rng(g), "listen"
        )
        self.voices = Path(voices)
        self.writer = Writer(
            dict(yaw=s["yaw"], body=s["yaw"], right=-10, left=10),
            goal_type=ConversationalGoals,
        )
        self.exposures, self.coverage, self.last_seen = [], [], np.full(5, -10000)
        self.pose_history = []
        self.notes = []
        self.personality = PERSONAS[s["personality"]]
        self.explore = s.get("exploration", 0.2 if not s["personality"] else 0.9)
        first, main = 74 + s["phase"], 303 + s["phase"]
        side = s["side"]
        self.original_playback = None
        self.interrupt_at = None
        if family not in ("live", "recorded_emotion"):
            self.utter("talk", "room", first, side, 1)
        if family == "recorded_emotion":
            self.directive(s["request_tick"], s["request"], "performance")
        elif family == "live":
            self.live_clip(first, side)
        elif family == "speech":
            acts = ("yes", "no", "unsure", "quote")
            index = g // 8 if s["split"] != "train" else (g // 8 * 6 + g % 8)
            self.utter(acts[index % 4], "self" if not v % 2 else "room", main, side, 0)
            self.utter(
                acts[(index + 1) % 4],
                "self" if not v % 2 else "room",
                main + 360,
                -side,
                1,
            )
            if v >= 2 and g // 8 % 3 != 2:
                self.directive(
                    main - 45,
                    "Keep your head still. Express yourself with your antennas.",
                    "hold",
                )
        elif family == "environment":
            self.utter("talk", "room", main, side if v % 2 else -side, 0)
            self.utter("talk", "room", main + 380, -side if v % 2 else side, 1)
            for t in (main + 205, main + 272):
                noise = (
                    np.random.default_rng(g + 3)
                    .normal(0, 0.18, PACKET * 5)
                    .astype(np.float32)
                )
                own = v >= 2
                self.add_audio(noise, "self" if own else "room", t, "sound", side, "")
                if not own:
                    self.beat(t + 4, "startle" if t == main + 205 else "ear", side)
                    if t == main + 272:
                        self.beat(t + 80, "recover", side)
        elif family == "explore":
            self.directive(
                first + 200,
                "Inspect the left side." if v % 2 else "Inspect the right side.",
                "scan",
                1 if v % 2 else -1,
            )
            self.directive(first + 370, "Face forward.", "center")
            self.directive(first + 570, IDLE, "release")
            for t in range(main + 580, self.ticks - 200, self.scan_interval()):
                self.beat(t, "explore", side)
        else:
            self.utter("ask", "room", main, side, 0)
            if v % 2:
                self.directive(main + 130, "Nod twice.", "double")
            self.utter("again", "room", main + 345, side, 0)
            if v % 2 and v < 2:
                self.directive(main + 480, "Nod twice again.", "double")
            if v >= 2:
                self.directive(main + 153, "Hold your head still.", "hold")
        self.events.sort(key=lambda x: x["at"])
        self.directives.sort(key=lambda x: x["at"])
        for t in list(self.beats):
            if t >= self.ticks:
                del self.beats[t]
        # Mic echo uses only samples actually played.
        self.room[2 * PACKET :] += 0.085 * self.own[: -2 * PACKET]
        self.room += (
            np.random.default_rng(g + 12345)
            .normal(
                0,
                0.002 if family == "speech" and g // 8 % 3 == 2 and v >= 2 else 0.001,
                len(self.room),
            )
            .astype(np.float32)
        )
        np.clip(self.room, -1, 1, out=self.room)

    def live_clip(self, tick, side):
        spec = self.spec
        source = spec["clip"]
        alignment = alignment_index(self.voices)[source]
        rate, pcm = wavfile.read(self.voices / source)
        if rate != RATE or pcm.ndim != 1 or pcm.dtype != np.int16:
            raise ValueError("invalid live clip")
        pcm = pcm.astype(np.float32) / 32768
        act = alignment["act"]
        condition = spec["condition"]
        timed = alignment["word_end"] is not None
        # Semantic-only examples may demonstrate a gesture after speech finishes.
        landmark = int(np.ceil((alignment["word_end"] or len(pcm) / RATE) * 50))
        if condition in ("before", "after"):
            if not timed:
                raise ValueError("playback cut needs a verified word")
            offset = max(1, landmark + (-5 if condition == "before" else 5))
            self.interrupt_at = tick + offset
            self.original_playback = (tick, pcm)
            pcm = pcm[: offset * PACKET]
        role = "room" if condition == "room" else "self"
        self.add_audio(pcm, role, tick, act, side, alignment["text"])
        self.events[-1].update(
            word_end=tick + landmark if timed else None,
            canceled=condition == "before",
            clip=source,
        )
        kind = {"yes": "nod", "no": "shake", "unsure": "uncertain"}.get(act)
        if condition == "room":
            self.beat(tick + 12, "listen", side)
        elif kind and condition != "before":
            self.beat(tick + landmark, kind, side)
        if condition == "held":
            self.directive(tick - 24, "Keep your head still.", "hold")
        elif condition == "interrupt":
            self.directive(tick + landmark + 24, "Hold your head still.", "hold")
        if self.interrupt_at is not None:
            # A real room onset marks the playback cut. Allow a played gesture to finish.
            _, interruption = wavfile.read(self.voices / spec["split"] / "talk-0.wav")
            self.add_audio(
                interruption.astype(np.float32) / 32768,
                "room",
                self.interrupt_at,
                "talk",
                -side,
                "",
            )
            self.beat(
                self.interrupt_at + (110 if condition == "after" else 14),
                "listen",
                -side,
            )

    def own_window(self, tick):
        end = (tick + self.spec["preview"]) * PACKET
        if self.original_playback is None or tick >= self.interrupt_at:
            return sound_window(self.own, end)
        start, pcm = self.original_playback
        # The device has queued this prefix; the future interruption is unknown.
        right = end - start * PACKET
        out = np.zeros(2 * RATE, np.float32)
        lo, hi = max(0, right - len(out)), min(len(pcm), right)
        if hi > lo:
            out[lo - right + len(out) : hi - right + len(out)] = pcm[lo:hi]
        return out

    def scan_interval(self):
        return 280 if self.explore > 0.5 else 525

    def add_audio(self, samples, role, tick, act, side, text):
        stream = self.own if role == "self" else self.room
        a = tick * PACKET
        stream[a : a + len(samples)] += samples
        end = tick + int(np.ceil(len(samples) / PACKET))
        self.events.append(
            dict(
                at=tick,
                received=tick - (self.spec["preview"] if role == "self" else 0),
                end=end,
                role=role,
                act=act,
                side=side,
                text=text,
            )
        )
        return end

    def utter(self, act, role, tick, side, take):
        lines = phrases(self.spec["split"], act)
        index = (self.spec["group"] // 4 + take) % len(lines)
        rate, pcm = wavfile.read(
            self.voices / self.spec["split"] / f"{act}-{index}.wav"
        )
        if rate != RATE or pcm.ndim != 1 or pcm.dtype != np.int16:
            raise ValueError("invalid synthetic voice bank")
        end = self.add_audio(
            pcm.astype(np.float32) / 32768, role, tick, act, side, lines[index]
        )
        mark = None
        if self.spec.get("aligned"):
            alignment = alignment_index(self.voices)[
                f"{self.spec['split']}/{act}-{index}.wav"
            ]
            if alignment["word_end"] is not None:
                mark = tick + int(np.ceil(50 * alignment["word_end"]))
            self.events[-1]["word_end"] = mark
        if role == "room":
            self.beat(tick + 15, "listen", side)
        elif act != "quote":
            # Only the available acoustic prefix can justify the semantic action.
            name = {"yes": "nod", "no": "shake", "unsure": "uncertain"}[act]
            onset = (
                (mark or end)
                if self.spec.get("aligned")
                else max(tick + 10, end - 8 - self.spec["preview"])
            )
            self.beat(onset, name, side)
            if name == "uncertain":
                self.beat(end + 130, "recover", side)

    def beat(self, t, kind, side):
        self.beats[((t + 11) // 12) * 12] = (kind, side)

    def directive(self, t, text, kind, side=1):
        self.directives.append(dict(at=t, text=text, kind=kind))
        self.beat(t, kind, side)

    def state(self, t):
        prior = [x for x in self.directives if x["at"] <= t]
        return prior[-1] if prior else dict(at=0, text=IDLE, kind="idle")

    def active_speaker(self, t):
        return next(
            (
                e
                for e in self.events
                if e["role"] == "room"
                and e["act"] != "sound"
                and e["at"] <= t < e["end"]
            ),
            None,
        )

    def frame(self, t):
        scene = self.scene
        cam = self.writer.matrix @ scene.mount
        rot = cam[:3, :3].T @ scene.mount[:3, :3]
        img = cv2.warpPerspective(scene.bg, scene.K @ rot @ scene.inv_wide, (320, 180))
        speaker = self.active_speaker(t)
        if self.spec["family"] == "environment":
            for side in (-1, 1):
                # Independent animated portrait markers anchored in the room.
                center = np.array(
                    [1.1, side * 0.38, 0.04 + 0.02 * np.sin(t / 31 + side)]
                )
                xyz = cam[:3, :3].T @ (center - cam[:3, 3])
                if xyz[2] <= 0:
                    continue
                uv = scene.K @ xyz
                x, y = (uv[:2] / uv[2]).astype(int)
                cv2.ellipse(img, (x, y), (12, 17), 0, 0, 360, (178, 133, 105), -1)
                for dx in (-5, 5):
                    cv2.circle(img, (x + dx, y - 4), 2, (45, 40, 35), -1)
                voiced = speaker is not None and speaker["side"] == side
                cv2.ellipse(
                    img,
                    (x, y + 7),
                    (4, 1 + int(voiced) * (1 + int((1 + np.sin(t / 2)) * 2))),
                    0,
                    0,
                    360,
                    (70, 40, 40),
                    -1,
                )
        return img

    def expose(self, t):
        self.exposures.append((t, self.frame(t), list(astuple(self.writer.measured))))
        self.last_seen[np.digitize(self.writer.measured.yaw, [-14, -5, 5, 14])] = t

    def observe(self, t):
        from loopy.contracts.camera_history import six_exposures

        latest = self.exposures[-1][0]
        rows = six_exposures([row for row in self.exposures[-21:] if row[0] >= latest - 250])
        n = 6 - len(rows)
        history = [rows[0]] * n + rows
        state = self.state(t)
        end = t * PACKET
        # Each speaker packet is available only after its last sample arrives.
        ahead = self.spec["preview"]
        speaker = self.active_speaker(t)
        source = self.spec["side"] if speaker is None else speaker["side"]
        lat = np.sin(np.radians(source * 19 - self.writer.measured.yaw))
        return dict(
            system=self.personality,
            instruction=state["text"],
            affect="calm",
            modes=[self.spec["valence"], self.spec["arousal"], self.explore],
            coverage=np.minimum(1, (t - self.last_seen) / 1500).tolist(),
            time=[t / 50],
            issued=[state["at"] / 50],
            state=list(astuple(self.writer.measured)),
            poses=[r[2] for r in history],
            rgb=np.stack([r[1] for r in history]),
            exposure=[-1.0] * n + [r[0] / 50 for r in rows],
            audio=sound_window(self.room, end),
            own_audio=self.own_window(t),
            preview=ahead / 50,
            system2_directed=bool(self.directives and self.directives[0]["at"] <= t),
            playback_cut_age=(t - self.interrupt_at) / 50
            if self.interrupt_at is not None and 0 <= t - self.interrupt_at <= 100
            else -1.0,
            plan=json_action(self.writer.plan),
            remaining=[self.writer.remaining / 50],
            sound_direction=(
                [1.0, 1.0, float(lat), 0.0] if speaker else [1.0, 0.0, 0.0, 0.0]
            ),
        )

    def goals(self, kind, side):
        p = self.writer.measured
        magnitude = (
            0.68
            + 0.3 * self.spec["arousal"]
            + 0.16 * self.spec["valence"]
            + 0.18 * self.spec["personality"]
        )
        ear = (
            {"left_antenna_deg": 10 + 19 * magnitude}
            if side > 0
            else {"right_antenna_deg": -10 - 19 * magnitude}
        )
        level = {"right_antenna_deg": -10, "left_antenna_deg": 10}
        if kind == "hold":
            axes = {
                key: float(val)
                for key, val in zip(
                    AXES, np.array(astuple(p))[FIELD] * FACTOR, strict=True
                )
            }
            return [(axes, 0.12, 0.04)]
        if self.state(self.now)["kind"] == "hold":
            return [(ear, 0.28, 0.12), (level, 0.32, 0)]
        if kind in ("nod", "double", "shake"):
            field = "yaw_deg" if kind == "shake" else "pitch_deg"
            base = p.yaw if kind == "shake" else p.pitch
            size = 6 * magnitude
            offsets = (
                (-size, size, 0)
                if kind == "shake"
                else ((size, 0) * 2 if kind == "double" else (size, 0))
            )
            return [({field: base + d}, 0.36, 0.04) for d in offsets]
        if kind in ("listen", "scan", "explore", "center"):
            if kind == "explore":
                side = 1 if self.last_seen[3:].max() < self.last_seen[:2].max() else -1
            angle = 0 if kind == "center" else side * (12 if kind == "listen" else 19)
            return [(dict(yaw_deg=angle, body_yaw_deg=angle * 0.65, **ear), 0.64, 0.12)]
        if kind in ("uncertain", "startle"):
            return [
                (
                    dict(
                        forward_mm=-4 * magnitude,
                        lateral_mm=side * magnitude,
                        roll_deg=side * 4 * magnitude,
                        height_mm=2 * magnitude,
                        **ear,
                    ),
                    0.36,
                    0.24,
                )
            ]
        if kind in ("recover", "release"):
            return [
                (
                    dict(forward_mm=0, lateral_mm=0, roll_deg=0, height_mm=0, **level),
                    0.56,
                    0.12,
                )
            ]
        return [(ear, 0.24, 0.08), (level, 0.36, 0)]

    def target(self, t):
        self.now = t
        if t not in self.beats:
            return empty_action(9)
        if self.spec["family"] == "recorded_emotion":
            packet = self.spec["request_action"]
            action = empty_action(9)
            action["count"] = packet["count"]
            for key in ("axes", "target", "seconds"):
                action[key][:] = packet[key]
            return action
        return pack(self.goals(*self.beats[t]), ConversationalGoals)


def metadata(obs):
    return {k: v for k, v in obs.items() if k not in ("rgb", "audio", "own_audio")}


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")))

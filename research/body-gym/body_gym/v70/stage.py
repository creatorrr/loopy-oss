"""What the moving head camera sees of a Situation: pictures at 15 fps, true boxes and realistic tracks.

An actor's path gives the bearing (positive left), elevation (positive up) and distance of its head
centre, or of its middle for pets and objects, measured from the camera when Loopy looks straight
ahead. ``trace`` is always measured head poses at 50 Hz (``arena.Trace.poses``), one row per tick, or
one pose to hold. Never pass commands: the head settles about 22% beyond a commanded pitch.

People mostly do what somebody was filmed doing. The actions in ``MOVES`` are not filmed: the filmed head is
turned, and the body leaned, by known amounts, so mirroring can be measured against the truth. One of them,
``follow``, copies what Loopy's head did a moment earlier. Whoever is on a ``chair`` glides where others walk, and may spin.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from loopy.motion.mirror import Look
from loopy.perception.fusion import MEASURED_FOCAL_720P

from ..scene import FLIP
from .contract import DELAYS, HZ, MAX_TRACKS, TRACK_FPS, Situation
from .people import HEAD_M, Library, moved_centre, posed
from .situation import MOVES

HOME = Path.home() / "loopy-gym"
BAKES = Path(os.environ.get("LOOPY_V70_BAKES", HOME / "loopy-room-expansion-v54/bakes"))
SPRITES = Path(os.environ.get("LOOPY_V70_SPRITES", HOME / "scene/sprites"))
EXPOSURE_S = 0.02
SINKS = 0.0006  # metres that the eyes put a head lower for each degree of chin, beside what it falls
# Focal lengths as shares of the picture's width and height. The baked cameras carry the SDK's
# calibration, whose view is wider than the robot's and squashed.
FOCAL = MEASURED_FOCAL_720P[0] / 1280, MEASURED_FOCAL_720P[1] / 720
HALF_VIEW = math.degrees(math.atan(0.5 / FOCAL[0]))
PER_DEG, FOLD, SIDE, TALL = 7, 58, 150, 75  # panorama resolution, mirror line and half extents in degrees
LOOPS = frozenset({"listen", "talk", "sing", "laugh", "dance", "clap", "conduct", "away", "walk", "sit"})
FADE = 0.2  # seconds to blend between two clips of one person
STILL = 0.0, 0.0, 0.0, 0.0, 0.0

# Read off the wide backdrops by eye. Row where the far edge of the table ends, then the people baked
# into the picture: head box in wide pixels for each perch, and whether the face is visible.
ROOMS = {
    "home-office": (590, dict(room=[(860, 312, 990, 442, 1)], offset=[(755, 315, 865, 442, 1)])),
    "community-kitchen": (497, dict(room=[(590, 388, 630, 440, 1)], offset=[(510, 385, 555, 437, 1)])),
    "music-room": (612, dict(room=[(655, 365, 775, 490, 1)], offset=[(530, 360, 660, 490, 1)])),
    "coworking-lounge": (522, dict(room=[(727, 300, 825, 432, 1)], offset=[(622, 300, 730, 432, 1)])),
    "sewing-room": (490, dict(room=[(950, 378, 985, 420, 0)], offset=[(873, 378, 910, 420, 0)])),
    "plant-shop": (505, dict(room=[(370, 352, 395, 385, 0)], offset=[(285, 345, 310, 380, 0)])),
    "hotel-lobby": (530, dict(room=[(765, 415, 790, 440, 0)], offset=[(702, 415, 728, 440, 0)])),
    "apartment-dining": (535, dict(room=[], offset=[])),
    "museum-workroom": (480, dict(room=[(392, 378, 455, 432, 0)], offset=[(290, 370, 355, 432, 0)])),
    "pottery-studio": (560, dict(room=[(785, 452, 845, 515, 1)], offset=[(720, 450, 780, 515, 1)])),
    "rehearsal-breakroom": (482, dict(room=[(588, 343, 665, 412, 0), (900, 400, 930, 426, 1)], offset=[(505, 337, 590, 410, 0), (843, 400, 870, 426, 1)])),
    "library": (545, dict(room=[(785, 440, 830, 497, 1)], offset=[(727, 440, 770, 497, 1)])),
    "optician-lounge": (525, dict(room=[(897, 393, 950, 442, 0)], offset=[(822, 395, 875, 445, 0)])),
    "evening-study": (535, dict(room=[], offset=[])),
}


@dataclass(frozen=True)
class Seen:
    """One thing that is truly there. Boxes are fractions of the picture and may leave it."""

    id: str
    kind: str
    name: str
    box: tuple[float, float, float, float]
    head: tuple[float, float, float, float] | None
    hands: tuple  # two boxes or None, picture left to right order not guaranteed
    bearing: float
    elevation: float
    distance: float
    roll: float = 0.0  # NaN for all three angles when nobody could read them off this face
    visible: float = 1.0  # share of the box in the picture and not behind something nearer
    facing: bool = True  # neither turned far aside nor bent over something
    pitch: float = 0.0  # as roll, from how the person rests: positive down
    yaw: float = 0.0  # positive toward Loopy's left
    broad: float = 1.0  # the shoulders, as a share of their usual breadth: less than nothing from behind


@dataclass(frozen=True)
class Track:
    """What the detector reports. Bearings are in the room, computed with the pose at exposure."""

    id: str
    kind: str
    name: str
    box: tuple[float, float, float, float]
    head: tuple[float, float, float, float] | None  # a person's may leave the picture
    hands: tuple
    bearing: float
    elevation: float
    distance: float  # rough, from apparent size
    roll: float | None  # None for all three angles when the face could not be read
    facing: bool | None  # None when it cannot be told
    sure: float
    seen_at: float  # exposure time; it could be used DELAYS.sight later
    born: float
    pitch: float | None = 0.0  # like roll, in the room and from an unknown zero
    yaw: float | None = 0.0
    side: float = 0.0  # metres to the left of where the camera is when Loopy looks straight ahead
    height: float = 0.0  # and above it
    spin: float = 0.0  # degrees a second at which Loopy's own head turned then
    broad: float | None = None  # as in ``Seen``, or None when the picture does not show the shoulders


def dice(*parts):
    """A generator tied to a name and a moment, so nothing later in a scene can change earlier noise."""
    return np.random.default_rng(zlib.crc32(repr(parts).encode()))


def pose_at(trace, t):
    trace = np.atleast_2d(np.asarray(trace, float))
    at = min(max(t * HZ, 0), len(trace) - 1)
    low = int(at)
    return trace[low] + (trace[min(low + 1, len(trace) - 1)] - trace[low]) * (at - low)


@lru_cache(maxsize=8)
def panorama(bakes, room, perch):
    """The wide backdrop as longitude and latitude, mirrored past its edge so far turns still show a room."""
    path = Path(bakes) / room / perch
    data = json.loads(path.with_suffix(".json").read_text())
    wide = cv2.cvtColor(cv2.imread(str(path.with_suffix(".png"))), cv2.COLOR_BGR2RGB)
    lon = np.radians(SIDE - (np.arange(2 * SIDE * PER_DEG) + 0.5) / PER_DEG)
    lat = np.radians(TALL - (np.arange(2 * TALL * PER_DEG) + 0.5) / PER_DEG)
    fold = np.radians(FOLD)
    inside = fold - np.abs((lon + fold) % (4 * fold) - 2 * fold)
    K = np.array(data["wide_K"])
    u = K[0, 2] - K[0, 0] * np.tan(inside)
    v = K[1, 2] - K[1, 1] * np.tan(lat)[:, None] / np.cos(inside)
    u = np.broadcast_to(u, v.shape)
    picture = cv2.remap(wide, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return data, picture


class Stage:
    def __init__(self, situation: Situation, library: Library | None = None, bakes=BAKES, size=(320, 180)):
        self.s, self.size = situation, size
        self.library = library or shared_library(size[1])
        data, self.room = panorama(str(bakes), situation.room, situation.perch)
        cam = data["camera"]
        self.K = np.diag([size[0] / cam["width"], size[1] / cam["height"], 1]) @ cam["K"]
        self.K[0, 0], self.K[1, 1] = FOCAL[0] * size[0], FOCAL[1] * size[1]
        self.mount = np.asarray(cam["head_from_optical_rub"]) @ FLIP
        self.eye = self.mount[:3, 3].copy()
        self.table = data["table_y"]
        row, people = ROOMS[situation.room]
        self.edge = self.table * 400 / (row - 449.5)  # metres ahead at which the table ends
        self.residents = [r for b in people["offset" if situation.perch.endswith("offset") else "room"] for r in self._resident(b)]
        self._grid(size)
        self._light()

    # Geometry ------------------------------------------------------------------------------

    def _grid(self, size):
        """Coarse view rays and the matrices that spread them over every pixel."""
        w, h = size
        x, y = np.linspace(0, w - 1, 21), np.linspace(0, h - 1, 13)
        rays = np.stack(np.broadcast_arrays((x - self.K[0, 2]) / self.K[0, 0], ((y - self.K[1, 2]) / self.K[1, 1])[:, None], 1.0), -1)
        self.rays = rays @ self.mount[:3, :3].T
        def spread(n, knots):
            return np.stack([np.interp(np.arange(n), knots, row) for row in np.eye(len(knots))], 1).astype(np.float32)
        self.down, self.across = spread(h, y), spread(w, x).T

    def camera(self, pose):
        turn = Rotation.from_euler("xyz", pose[:3], degrees=True).as_matrix()
        return turn @ self.mount[:3, :3], np.asarray(pose[6:9]) + turn @ self.mount[:3, 3]

    def project(self, points, pose):
        """Room points (forward, left, up, from the neutral camera) to picture pixels and depth."""
        turn, eye = self.camera(pose)
        p = (np.asarray(points, float) + self.eye - eye) @ turn
        with np.errstate(divide="ignore", invalid="ignore"):
            return p[..., 0] / p[..., 2] * self.K[0, 0] + self.K[0, 2], p[..., 1] / p[..., 2] * self.K[1, 1] + self.K[1, 2], p[..., 2]

    def bearing_of(self, u, v, pose):
        ray = self.camera(pose)[0] @ [(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], 1.0]
        return math.degrees(math.atan2(ray[1], ray[0])), math.degrees(math.atan2(ray[2], math.hypot(ray[0], ray[1])))

    def _resident(self, box):
        """Someone baked into the backdrop, and the mirror image that shows on a far turn."""
        x0, y0, x1, y1, facing = box
        bearing = math.degrees(math.atan2(719.5 - (x0 + x1) / 2, 400))
        flat = math.hypot(1, (719.5 - (x0 + x1) / 2) / 400)
        elevation = math.degrees(math.atan2((449.5 - (y0 + y1) / 2) / 400, flat))
        distance = HEAD_M / ((y1 - y0) / 400) * flat
        mirrored = math.copysign(2 * FOLD, bearing) - bearing
        return [(b, elevation, distance, bool(facing)) for b in (bearing, mirrored)]

    def cut(self, forward):
        """Height, from the camera, below which the table hides whatever stands this far ahead."""
        return -self.table * max(1.0, forward / self.edge)

    # Actors --------------------------------------------------------------------------------

    def moving(self, actor, t, trace):
        """Roll, pitch and yaw in degrees, then metres to Loopy's left and nearer, that the actions in ``MOVES`` add at ``t``."""
        out = np.zeros(5)
        for start, end, name in actor.actions:
            if name in MOVES and start <= t:
                out += self._move(name, t - start, end - start, dice(self.s.seed, actor.id, round(start, 3), name), t, trace)
        return tuple(out.tolist())

    def _move(self, name, u, lasts, rng, t, trace):
        a, b, c = rng.uniform(size=3)
        if name in ("nod", "shake"):
            pace = 0.9 + 0.6 * a if name == "nod" else 0.75 + 0.5 * a
            k = int(u * pace)
            if k >= max(1, round(lasts * pace)):
                return STILL
            size = (11 + 9 * b) * (1 - 0.3 * dice(self.s.seed, "beat", round(t - u, 2), k).random())
            u = 2 * math.pi * (u * pace - k)
            return (0, size * (1 - math.cos(u)) / 2, 0, 0, 0) if name == "nod" else (0, 0, size * math.copysign(1, c - 0.5) * math.sin(u), 0, 0)
        if name == "follow":  # late, a little small, and only what is not looking about
            trace, late = np.atleast_2d(trace), 0.5 + 0.3 * a
            at = int((t - late) * HZ)
            if at < HZ or len(trace) < 2:
                return STILL
            now, usual = trace[at - 3 : at + 4, :2].mean(0), trace[max(0, at - 4 * HZ) : at + 1, :2].mean(0)
            return *((0.85 + 0.2 * b, 0.8 + 0.25 * c) * (now - usual) * min(1, u) * _smooth(1 - (u - lasts))), 0, 0, 0
        if name.startswith("spin"):  # the face stays with Loopy for as long as it can and is back before the shoulders are
            way, round_ = (1 if name == "spin_left" else -1), math.radians(self._spun(u, lasts))
            yaw = math.degrees(round_ - 0.75 * math.sin(round_))
            return 0, 0, way * (yaw if yaw <= 180 else yaw - 360), way * 0.05 * math.sin(round_), -0.05 * (1 - math.cos(round_))
        if name == "chair":
            return STILL
        rise = 0.35 + 0.3 * a
        held = _smooth(u / rise) * _smooth(1 - (u - lasts) / rise)
        if name.startswith("tilt"):
            return (11 + 9 * b) * held * (1 if name == "tilt_right" else -1), 0, 0, 0, 0
        if name == "sway":
            side = (0.05 + 0.05 * b) * math.sin(2 * math.pi * (0.22 + 0.2 * c) * u) * _smooth(u) * _smooth(1 - (u - lasts))
            return -(60 + 60 * a) * side, 0, 0, side, 0
        return 0, 0, 0, 0, (0.14 + 0.1 * b if name == "lean_in" else -0.12 - 0.08 * b) * held

    @staticmethod
    def _spun(u, lasts):
        """Degrees that a chair has turned this long after it was pushed off. It takes a quarter of the time to get going, and as long to stop."""
        u = min(1.0, max(0.0, u / lasts))
        return 360 * (u * u / 0.375 if u < 0.25 else (u - 0.125) / 0.75 if u < 0.75 else 1 - (1 - u) ** 2 / 0.375)

    def spinning(self, actor, t):
        """Degrees that somebody's chair has turned, 0 for nobody who spins."""
        return next((self._spun(t - a, b - a) for a, b, name in actor.actions if name.startswith("spin") and a <= t < b), 0.0)

    def where(self, actor, t, trace=None):
        """Position of an actor's head or middle, or None when it is not there. Swaying is left to ``carriage``."""
        path = np.asarray(actor.path, float)
        if not actor.asset or not path[0, 0] <= t <= path[-1, 0]:
            return None
        bearing, elevation, distance = (np.interp(t, path[:, 0], path[:, k]) for k in (1, 2, 3))
        if actor.kind == "person":
            distance -= self.moving(actor, t, trace)[4]
        b, e = math.radians(bearing), math.radians(elevation)
        point = distance * np.array([math.cos(e) * math.cos(b), math.cos(e) * math.sin(b), math.sin(e)])
        if actor.kind == "person" and not any(a <= t < b and name == "chair" for a, b, name in actor.actions):  # the bob of a walking person
            pace = abs(np.interp(t, path[:, 0], path[:, 1]) - np.interp(t - 0.2, path[:, 0], path[:, 1])) / 0.2 * math.radians(1) * distance
            point[2] += 0.02 * min(1, pace / 0.6) * math.sin(2 * math.pi * 1.8 * t)
        return point, bearing, elevation, distance

    def playing(self, actor, t):
        """[(action, frame, weight)] of the clips to blend at this moment."""
        ident = actor.asset.split(":", 1)[1]
        have = self.library.meta[ident]
        if actor.kind == "object":  # shows another side only while it travels
            path = np.asarray(actor.path, float)
            gone = np.concatenate([[0], np.cumsum(np.abs(np.diff(np.radians(path[:, 1]) * path[:, 3])))])
            side = zlib.crc32(f"{self.s.seed}{actor.id}".encode()) % 3 - 1 + int(np.interp(t, path[:, 0], gone) / 0.03)
            return [("still", side % have["still"]["frames"], 1.0)]
        rest = next((a for a in ("listen", "sit") if a in have), max(have, key=lambda a: have[a]["onset"]))
        calm = have[rest]
        # Without a filmed calm clip, the still start of another one rocks back and forth.
        first, last = calm["calm"] if rest in ("listen", "sit") else (0, max(6, int(calm["onset"] * calm["fps"] * 0.8)))
        offset = zlib.crc32(f"{self.s.seed}{actor.id}".encode()) % 997 / 50
        idle = rest, first + _rock((t + offset) * calm["fps"], last - first)
        now = max((a for a in actor.actions if a[0] <= t and a[2] in have), default=None)
        if now is None:
            return [(*idle, 1.0)]
        start, end, action = now
        clip, u = have[action], t - start
        seconds = clip["frames"] / clip["fps"]
        if action in LOOPS:
            left, frame = end + FADE - t, _rock(u * clip["fps"], clip["frames"])  # fades after its end, so nobody sees the end coming
        else:
            stop = min(end - start, seconds)
            # An action cut short is undone: the hand goes back the way it came.
            back = stop < clip["end"] - 0.05
            left = (stop + stop / 1.4 if back else stop) - u
            frame = (stop - (u - stop) * 1.4 if back and u > stop else u) * clip["fps"]
        weight = min(1.0, (u + 1e-6) / FADE if u < left else left / FADE)
        if left <= 0:
            return [(*idle, 1.0)]
        frame = int(np.clip(frame, 0, clip["frames"] - 1))
        return [(action, frame, 1.0)] if weight >= 1 else [(*idle, 1 - weight), (action, frame, weight)]

    def flipped(self, actor, t):
        ident = actor.asset.split(":", 1)[1]
        way = next((m["faces"] for m in self.library.meta[ident].values() if "faces" in m), None)
        if actor.kind == "object":
            return False
        if way is None:
            return bool(zlib.crc32(f"flip{self.s.seed}{actor.id}".encode()) % 2)
        path = np.asarray(actor.path, float)
        travel = np.interp(t, path[:, 0], path[:, 1]) - np.interp(t - 0.3, path[:, 0], path[:, 1])
        return travel * way > 0  # bearing grows to the left

    def present(self, t, trace):
        out = []
        for actor in self.s.actors:
            spot = self.where(actor, t, trace)
            if spot is not None:
                out.append((actor, *spot))
        return sorted(out, key=lambda row: -row[4])

    # Truth ---------------------------------------------------------------------------------

    def _place(self, point, right, rest, metre, pose, box):
        """A box on a clip as fractions of the picture, or None behind the camera."""
        if box is None:
            return None
        corners = [point + right * (x - rest[0]) * metre + [0, 0, (rest[1] - y) * metre] for x in box[::2] for y in box[1::2]]
        (u, v, deep), (w, h) = self.project(corners, pose), self.size
        return (u.min() / w, v.min() / h, u.max() / w, v.max() / h) if deep.min() > 0.03 else None

    def truth(self, t, trace) -> list[Seen]:
        pose, (w, h) = pose_at(trace, t), self.size
        rows = []
        for actor, point, bearing, elevation, distance in self.present(t, trace):
            ident = actor.asset.split(":", 1)[1]
            action, frame, _ = self.playing(actor, t)[-1]
            meta, flip = self.library.meta[ident][action], self.flipped(actor, t)
            rest = np.array(meta["rest"])
            right = np.array([math.sin(math.radians(bearing)), -math.cos(math.radians(bearing)), 0]) * (-1 if flip else 1)

            place = partial(self._place, point, right, rest, meta["metre"], pose)
            face, side = meta["head"][frame], 0.0
            if actor.kind == "person":
                *angles, side, _ = self.moving(actor, t, trace)
                x0, y0, x1, y1 = face or meta["head"][0]
                if any((*angles, side)):
                    # In the clip's own pixels, which a flip turns round.
                    shift = moved_centre(((x1 - x0) / 2, (y1 - y0) / 2), angles) * (-1 if flip else 1, 1) - [side / meta["metre"] * (-1 if flip else 1), 0]
                    x0, y0, x1, y1 = np.array([x0, y0, x1, y1]) + np.tile(shift, 2)
                    face = face and (x0, y0, x1, y1)
            head = place(face)
            if actor.kind == "person":
                wide = 0.27 / meta["metre"]
                floor = rest[1] + (point[2] - self.cut(point[0])) / meta["metre"]
                box = place([(x0 + x1) / 2 - wide, y0, (x0 + x1) / 2 + wide, max(y1, min(floor, meta["size"][1] * 1.6))])
            else:
                box = head
            if box is None:
                continue
            hands = [x if x and (x[1] + x[3]) / 2 < rest[1] + (point[2] - self.cut(point[0])) / meta["metre"] else None for x in meta["hands"][frame]]
            way = -1 if flip else 1
            seen = Seen(actor.id, actor.kind, ident.split("-")[0].replace("_", " ") if actor.kind != "person" else "person", box, head,
                        tuple(map(place, hands)), bearing, elevation, distance, float(meta["roll"][frame]) * way, 1.0)
            if actor.kind == "person":
                roll, pitch, yaw = angles
                pitch, yaw = meta["pitch"][frame] + pitch, meta["yaw"][frame] * way + yaw
                # As the live eyes have it. Unread faces count as turned away.
                facing = abs(meta["aside"] * way + yaw) < 40 and meta["chin"] + pitch < 4
                hidden = math.nan if abs(yaw) > 95 else 0.0  # the back of a head
                seen = replace(seen, bearing=bearing + math.degrees(math.atan2(side, distance)), roll=seen.roll + roll + hidden, pitch=pitch, yaw=yaw, facing=facing,
                               broad=math.cos(math.radians(self.spinning(actor, t))))
            rows.append(seen)
        for i, (bearing, elevation, distance, facing) in enumerate(self.residents):
            b, e = math.radians(bearing), math.radians(elevation)
            middle = distance * np.array([math.cos(e) * math.cos(b), math.cos(e) * math.sin(b), math.sin(e)])
            u, v, deep = self.project(middle, pose)
            if deep > 0.1:
                s = HEAD_M / deep * self.K[1, 1] / 2
                tall, broad = s / h, s * self.K[0, 0] / self.K[1, 1] / w
                u, v = u / w, v / h
                head = (u - 0.72 * broad, v - tall, u + 0.72 * broad, v + tall)
                rows.append(Seen(f"resident{i}", "person", "person", (u - 2.2 * broad, v - tall, u + 2.2 * broad, v + 4 * tall), head, (None, None),
                                 bearing, elevation, distance, 0.0 if facing else math.nan, 1.0, facing))
        # People in the backdrop are painted first, so everyone else stands in front of them.
        def depth(r):
            return r.distance + 100 * r.id.startswith("resident")
        rows.sort(key=depth)
        out = []
        for i, row in enumerate(rows):
            shown = _inside(row.box)
            hidden = max((_overlap(row.box, near.box) for near in rows[:i] if depth(near) < depth(row) - 0.05), default=0)
            out.append(replace(row, visible=max(0.0, shown - hidden)))
        return [r for r in out if r.visible > 0]

    # Pictures ------------------------------------------------------------------------------

    def _light(self):
        """How this room and this day's camera settings colour a person filmed under neutral light."""
        middle = self.room[(TALL - 20) * PER_DEG : (TALL + 15) * PER_DEG : 4, (SIDE - 45) * PER_DEG : (SIDE + 45) * PER_DEG : 4].reshape(-1, 3).astype(float)
        bright = np.percentile(middle.mean(1), 80)
        cast = middle.mean(0) / middle.mean()
        rng = dice("light", self.s.seed)
        self.day = 2 ** rng.uniform(-0.25, 0.25) * np.array([1, 1, 1] + rng.uniform(-0.04, 0.04) * np.array([1, 0, -1]))
        gain = np.clip((bright / 190) ** 0.7, 0.5, 1.08) * cast**0.6
        def table(g):
            return np.uint8(np.clip(np.arange(256)[:, None] * g, 0, 255))[:, None]
        self.lit, self.exposed = table(gain * self.day), table(self.day)
        grain = np.clip(3.4 - bright / 90, 1.0, 2.8)
        self.noise = np.int16(np.round(dice("grain", self.s.seed).normal(0, grain, (self.size[1] + 64, self.size[0] + 64, 3))))

    def picture(self, t, trace) -> np.ndarray:
        """RGB as exposed at ``t``. A controller may see it ``contract.CAMERA_LAG_S`` later."""
        pose, (w, h) = pose_at(trace, t), self.size
        ray = self.rays @ Rotation.from_euler("xyz", pose[:3], degrees=True).as_matrix().T
        lon = SIDE - np.degrees(np.arctan2(ray[..., 1], ray[..., 0]))
        lat = TALL - np.degrees(np.arctan2(ray[..., 2], np.hypot(ray[..., 0], ray[..., 1])))
        def spread(m):
            return self.down @ (m * PER_DEG - 0.5).astype(np.float32) @ self.across
        out = cv2.LUT(cv2.remap(self.room, spread(lon), spread(lat), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101), self.exposed)
        for actor, point, bearing, _, _distance in self.present(t, trace):
            self._paint(out, actor, point, bearing, pose, t, trace)
        out = self._smear(out, t, trace)
        tick = round(t * TRACK_FPS)
        dy, dx = tick * 23 % 64, tick * 41 % 64
        return cv2.add(out.astype(np.int16), self.noise[dy : dy + h, dx : dx + w], dtype=cv2.CV_8U)

    def pictures(self, trace, fps=TRACK_FPS):
        """(exposure time, picture) for the whole scene."""
        for k in range(int(self.s.seconds * fps)):
            yield k / fps, self.picture(k / fps, trace)

    def _paint(self, out, actor, point, bearing, pose, t, trace):
        ident, flip = actor.asset.split(":", 1)[1], self.flipped(actor, t)
        b = math.radians(bearing)
        right = np.array([math.sin(b), -math.cos(b), 0])
        floor = self.cut(point[0])
        if actor.kind != "person":
            self._shadow(out, point, floor, pose, 0.6 * self.library.meta[ident][self.playing(actor, t)[-1][0]]["metre"] * 60)
        *angles, side, _ = self.moving(actor, t, trace) if actor.kind == "person" else STILL
        layers = []
        for action, frame, weight in self.playing(actor, t):
            clip = self.library.clip(ident, action)
            metre, rest = clip.meta["metre"] / clip.scale, np.array(clip.meta["rest"]) * clip.scale
            rgb, alpha = clip.rgb[frame], clip.alpha[frame]
            if flip:
                rgb, alpha, rest = rgb[:, ::-1], alpha[:, ::-1], np.array([rgb.shape[1] - rest[0], rest[1]])
            if (round_ := self.spinning(actor, t)) and actor.kind == "person":
                rgb, alpha = _seen_round(rgb, alpha, rest, 0.12 / metre, round_)
                angles[2] = 0.0
            keep = int(round(rest[1] + (point[2] - floor) / metre))  # the table hides the rest
            head = clip.meta["head"][frame]
            if head and any((*angles, side)):
                head = np.array(head) * clip.scale
                head = [rgb.shape[1] - head[2], head[1], rgb.shape[1] - head[0], head[3]] if flip else head
                rgb, alpha = posed(np.ascontiguousarray(rgb), np.ascontiguousarray(alpha), head, angles, -side / metre, keep)
            if keep <= 2:
                return
            if keep > len(rgb) and actor.kind == "person":
                rgb, alpha = _legs(rgb, alpha, min(keep, len(rgb) * 3), actor.id)
            rgb, alpha = rgb[:keep], alpha[:keep]
            tall, wide = alpha.shape
            corners = np.array([[0, 0], [wide, 0], [wide, tall], [0, tall]], np.float32)
            u, v, deep = self.project([point + right * (x - rest[0]) * metre + [0, 0, (rest[1] - y) * metre] for x, y in corners], pose)
            if deep.min() < 0.05 or u.max() < 0 or v.max() < 0 or u.min() > self.size[0] or v.min() > self.size[1]:
                continue
            layers.append((rgb, alpha, corners, np.stack([u, v], 1).astype(np.float32), weight))
        if not layers:
            return
        all_uv = np.concatenate([layer[3] for layer in layers])
        x0, y0 = np.maximum(np.floor(all_uv.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(all_uv.max(0)).astype(int) + 1, self.size)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return
        colour, cover = np.zeros((y1 - y0, x1 - x0, 3), np.float32), np.zeros((y1 - y0, x1 - x0), np.float32)
        for rgb, alpha, corners, uv, weight in layers:
            shrink = (uv[:, 1].max() - uv[:, 1].min()) / len(rgb)
            if shrink < 0.75:
                size = max(2, round(rgb.shape[1] * shrink)), max(2, round(len(rgb) * shrink))
                rgb, alpha = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
                corners = corners * (np.array(size) / corners.max(0)).astype(np.float32)
            warp = cv2.getPerspectiveTransform(corners, uv - np.float32([x0, y0]))
            a = cv2.warpPerspective(np.ascontiguousarray(alpha), warp, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR).astype(np.float32) * (weight / 255)
            c = cv2.warpPerspective(np.ascontiguousarray(rgb), warp, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            colour += cv2.LUT(c, self.lit) * a[..., None]
            cover += a
        patch = out[y0:y1, x0:x1]
        patch[:] = np.clip(patch * (1 - cover[..., None]) + colour + 0.5, 0, 255)

    def _shadow(self, out, point, floor, pose, radius):
        """A soft dark patch where something rests on the table."""
        if point[0] > self.edge or point[2] - floor > 0.5:
            return
        corners = [[point[0] + a * radius, point[1] + b * radius, floor] for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        u, v, deep = self.project(corners, pose)
        x0, y0 = max(0, int(u.min())), max(0, int(v.min()))
        x1, y1 = min(self.size[0], int(u.max()) + 1), min(self.size[1], int(v.max()) + 1)
        if deep.min() < 0.05 or x1 <= x0 or y1 <= y0:
            return
        uv = np.stack([u - x0, v - y0], 1).astype(np.float32)
        dark = cv2.warpPerspective(BLOB, cv2.getPerspectiveTransform(np.float32([[0, 0], [32, 0], [32, 32], [0, 32]]), uv), (x1 - x0, y1 - y0))
        patch = out[y0:y1, x0:x1]
        patch[:] = patch * (1 - dark[..., None])

    def _smear(self, out, t, trace):
        """Blur along the path the picture travelled while the shutter was open."""
        before, after = pose_at(trace, t - EXPOSURE_S / 2), pose_at(trace, t + EXPOSURE_S / 2)
        if np.abs(after[:3] - before[:3]).max() < 0.15:
            return out
        far = self.camera(pose_at(trace, t))[0] @ np.array([0, 0, 50.0])
        (u, v, _) = np.array([self.project(far, p) for p in (before, after)]).T
        dx, dy = u[1] - u[0], v[1] - v[0]
        n = int(math.hypot(dx, dy)) | 1
        if n < 3:
            return out
        kernel, r = np.zeros((n, n), np.float32), n // 2
        for s in np.linspace(-0.5, 0.5, 4 * n):
            kernel[int(np.clip(round(r + s * dy), 0, n - 1)), int(np.clip(round(r + s * dx), 0, n - 1))] += 1
        return cv2.filter2D(out, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)


BLOB = np.float32(0.5 * np.clip(1.15 - np.hypot(*np.mgrid[-1:1:32j, -1:1:32j]), 0, 1) ** 1.5)


@lru_cache(maxsize=2)
def shared_library(height):
    """One loaded library per process and size. Small pictures need only half-height sprites."""
    return Library(SPRITES, 180 if height <= 180 else 360)


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _rock(x, n):
    """Play a clip forwards then backwards for ever."""
    k = int(x) % max(1, 2 * n - 2)
    return k if k < n else 2 * n - 2 - k


def _seen_round(rgb, alpha, rest, half, degrees):
    """Nobody was filmed from behind. So somebody on a chair that turns gets narrow about their middle, and then shows the back of it."""
    wide, front = max(0.4, abs(math.cos(math.radians(degrees)))), math.cos(math.radians(degrees)) > 0
    turn = np.float32([[wide, 0, rest[0] * (1 - wide)], [0, 1, 0]])
    size = alpha.shape[::-1]
    rgb, alpha = cv2.warpAffine(rgb, turn, size, borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(alpha, turn, size)
    if not front:
        rgb = np.ascontiguousarray(rgb // 3)  # hair, and what the light does not reach
        left, right, top = (int(v) for v in (rest[0] - 1.9 * half * wide, rest[0] + 1.9 * half * wide, rest[1] + 0.6 * half))
        cv2.rectangle(rgb, (left, top), (right, len(rgb)), (168, 176, 186), -1)
        alpha = np.ascontiguousarray(alpha)
        cv2.rectangle(alpha, (left, top), (right, len(rgb)), 255, -1)
    return rgb, alpha


def _legs(rgb, alpha, tall, name):
    """People are filmed from the waist up. Continue a plain dark shape below, for those standing far off."""
    more = tall - len(rgb)
    solid = np.flatnonzero(alpha[-1] > 128)
    rows = np.zeros((more, alpha.shape[1]), np.uint8)
    if len(solid):
        middle, half = (solid[0] + solid[-1]) / 2, (solid[-1] - solid[0]) / 2
        x = np.abs(np.arange(alpha.shape[1]) - middle) / max(half, 1)
        width = np.interp(np.arange(more), [0, 0.15 * len(rgb), len(rgb)], [1.0, 0.86, 0.66])[:, None]
        rows = np.uint8(255 * np.clip((width - x) * half + 0.5, 0, 1))
        shade = np.interp(x, [0, 0.08, 0.45, 1], [0.35, 0.8, 1.0, 0.45])  # two legs, lit from the front
    else:
        shade = np.ones(alpha.shape[1])
    cloth = np.array([(38, 46, 70), (48, 45, 44), (28, 28, 33), (70, 62, 50)][zlib.crc32(name.encode()) % 4], float)
    return np.concatenate([rgb, np.uint8(np.broadcast_to((shade[:, None] * cloth)[None], (more, rgb.shape[1], 3)))]), np.concatenate([alpha, rows])


def _inside(box):
    x0, y0, x1, y1 = box
    return max(0.0, min(x1, 1) - max(x0, 0)) * max(0.0, min(y1, 1) - max(y0, 0)) / max((x1 - x0) * (y1 - y0), 1e-9)


def _overlap(box, other):
    """Share of ``box`` covered by ``other``."""
    x = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    y = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    return x * y / max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)


# Tracks -------------------------------------------------------------------------------------


class Tracker:
    """Turns truth into what a detector and tracker report: late, sometimes wrong for a while, and now and then about who is who.

    Steps through exposures in order. All chance comes from ``dice`` on the scene seed, the actor and
    the exposure number, so two scenes that agree up to a moment give the same tracks up to it.
    """

    LETTER = dict(person="P", pet="A", object="O")

    def __init__(self, stage: Stage):
        self.stage, self.k, self.count = stage, 0, 0
        self.live = {}  # actor id -> dict(id, born, last, hits)
        self.latest = {}  # actor id -> Track
        self.current = []

    def step(self, trace) -> list[Track]:
        """Process the next exposure. Returns the tracks alive after it, best known first."""
        t, seed, self.trace = self.k / TRACK_FPS, self.stage.s.seed, trace
        pose = pose_at(trace, t)
        spin = float(np.abs(pose_at(trace, t + 0.02)[:3] - pose_at(trace, t - 0.02)[:3]).max() / 0.04) if self.k else 0.0
        seen = self.stage.truth(t, trace)
        for row in seen:
            rng = dice(seed, "see", row.id, self.k)
            if self._noticed(row, rng, spin):
                state = self.live.setdefault(row.id, dict(id=None, born=t, last=t, hits=0))
                if t - state["last"] > 5.0:  # and the same face is a new person
                    state.update(id=None, born=t, hits=0)
                state.update(last=t, hits=state["hits"] + 1)
                if state["hits"] >= 2:
                    if state["id"] is None:
                        self.count += 1
                        state.update(id=f"{self.LETTER[row.kind]}{self.count}", born=t)
                    self.latest[row.id] = self._report(row, state, rng, pose, spin, t)
        self._confuse(seen, t)
        self._ghost(t, pose)
        for key in [k for k, track in self.latest.items() if t - track.seen_at > 0.4]:
            del self.latest[key]
        self.k += 1
        rank = dict(person=0, pet=1, object=2)
        self.current = sorted(self.latest.values(), key=lambda r: (rank[r.kind], r.distance))[:MAX_TRACKS]
        return self.current

    def _noticed(self, row, rng, spin):
        box = row.head or row.box
        pixels = (box[3] - box[1]) * 240  # the detector's own picture is 320x240
        chance = 1 / (1 + math.exp(-(pixels - (11 if row.kind == "person" else 14)) / 2.5))
        chance *= min(1.0, max(0.0, (row.visible - 0.12) / 0.4)) * (0.45 if math.isnan(row.roll) else 1.0) * math.exp(-spin / 300)
        if row.head and row.kind == "person":
            chance *= min(1.0, max(0.0, (_inside(row.head) - 0.2) / 0.4))
        # Misses come in runs: part of the draw lasts a third of a second.
        slow = dice(self.stage.s.seed, "run", row.id, self.k // 5).random()
        return 0.6 * slow + 0.4 * rng.random() < chance * 0.9

    def _report(self, row, state, rng, pose, spin, t):
        """What was read off one picture. Bearings are taken with the pose Loopy thinks it had, a few milliseconds wrong."""
        seed, person = self.stage.s.seed, row.kind == "person"
        w, h = self.stage.size
        box, head = self._rough(row.box, row, rng) or (0.0, 0.0, 0.01, 0.01), self._rough(row.head, row, rng)
        aim = self._steady(row.head or row.box, row, rng) if person else head or box
        pose_then = pose_at(self.trace, t + dice(seed, "clock").normal(0, 0.012) + rng.normal(0, 0.003))
        bearing, elevation = self.stage.bearing_of((aim[0] + aim[2]) / 2 * w, (aim[1] + aim[3]) / 2 * h, pose_then)
        usual = row.distance * dice(seed, "face", row.id).uniform(0.87, 0.96)  # everybody's face is a little smaller than the mean one, or larger
        if person:
            cut = 1 - _inside(row.head) if row.head else 1.0
            distance = usual * math.exp(self._wander("far", row.id, 0.012 + 0.06 * cut) + rng.normal(0, 0.002))
            if not math.isnan(row.pitch):  # landmarks that follow a nod only part of the way put the middle of the head lower
                elevation -= math.degrees(SINKS * row.pitch / row.distance)
            head = head and aim
            roll, pitch, yaw = self._angles(row, spin, pose)
            low = row.head is None or row.head[3] + 0.8 * (row.head[3] - row.head[1]) >= 1  # the shoulders are below the picture
            broad = None if low else row.broad + self._wander("broad", row.id, 0.02) + dice(seed, "shoulders", row.id, self.k).normal(0, 0.015)
        else:
            tall = (aim[3] - aim[1]) * h / self.stage.K[1, 1]
            # Off the middle of the picture everything is farther than it is deep.
            aside = math.hypot(1, ((aim[0] + aim[2]) / 2 - 0.5) / FOCAL[0], ((aim[1] + aim[3]) / 2 - 0.5) / FOCAL[1])
            distance, roll, pitch, yaw, broad = dict(pet=0.35, object=0.12)[row.kind] / max(tall, 1e-3) * aside, 0.0, 0.0, 0.0, None
        name = row.name
        if not person and dice(seed, "name", state["id"]).random() < 0.15:
            name = "animal" if row.kind == "pet" else "object"
        # A hidden face says nothing. One in profile is still seen to be turned away, though its angles are too unsure to use.
        facing = None if roll is None and not abs(row.yaw) >= 40 else row.facing if rng.random() < 0.98 else not row.facing
        eye = self.stage.camera(pose)[1] - self.stage.eye  # the camera swings with the head, which must not pass for somebody swaying
        side = eye[1] + distance * math.cos(math.radians(elevation)) * math.sin(math.radians(bearing))
        return Track(state["id"], row.kind, name, box, head, self._hands(row, rng) if person else row.hands, round(bearing, 2), round(elevation, 2), round(distance, 3),
                     roll, facing, round(float(np.clip(0.45 + 0.5 * row.visible + rng.normal(0, 0.05), 0.3, 0.99)), 2), round(t, 4), round(state["born"], 4),
                     pitch, yaw, round(float(side), 3), round(float(eye[2] + usual * math.sin(math.radians(elevation))), 4), round(spin, 1), broad)

    def _wander(self, what, ident, size):
        """An error that changes slowly: the real ones last about half a second."""
        now, soon = (dice(self.stage.s.seed, what, ident, self.k // 8 + i).normal(0, size) for i in (0, 1))
        return now + (soon - now) * (self.k % 8 / 8)

    def _steady(self, box, row, rng):
        """The box of a face, which hardly shakes. It may leave the picture, and what is cut off is guessed."""
        w, h, cut = box[2] - box[0], box[3] - box[1], 1 - _inside(box)
        dx, dy = (self._wander(k, row.id, 0.006 + 0.1 * cut) + rng.normal(0, size) for k, size in (("across", 0.005), ("down", 0.003)))
        b = np.array(box) + np.array([dx * w, dy * h] * 2) + np.array([-w, -h, w, h]) / 2 * (self._wander("tall", row.id, 0.01) + rng.normal(0, 0.002))
        return tuple(b.round(4).tolist())

    def _rough(self, box, row, rng):
        """Boxes of hands, bodies and things are never still, and end where the picture does."""
        if box is None or _inside(box) < 0.15:
            return None
        w, h = box[2] - box[0], box[3] - box[1]
        drift = dice(self.stage.s.seed, "drift", row.id, self.k // 8).normal(0, 0.03, 4)
        b = np.array(box) + (rng.normal(0, 0.02, 4) + drift) * [w, h, w, h]
        return tuple(np.clip(b, 0, 1).round(4).tolist())

    def _hands(self, row, rng):
        """The person's right hand first. The eyes also find hands at rest, for a second or two at a time."""
        out = [self._rough(x, row, rng) if x is not None and rng.random() < 0.93 else None for x in row.hands]
        luck = dice(self.stage.s.seed, "at rest", row.id, self.k // 18)
        both, each, place = luck.random() < (0.45 if any(row.hands) else 0.16), luck.random(2) < 0.19, luck.uniform((0.35, 1.45), (0.8, 1.8), (2, 2))
        fidget = luck.random() < 0.002 and not any(row.hands)
        for i, x in enumerate(row.hands):
            if x is None and row.head and (both or each[i] or fidget):
                (x0, y0, x1, y1), (aside, below) = row.head, place[i]
                x, y, half = (x0 + x1) / 2 + (2 * i - 1) * aside * (y1 - y0) * FOCAL[0] / FOCAL[1], (y0 + y1) / 2 + below * (y1 - y0), (y1 - y0) * 0.38
                if fidget:  # a hand that points or rubs a face now and then passes for a wave
                    x, y = x + 0.3 * (y1 - y0) * math.sin(2 * math.pi * self.k / 8), (y0 + y1) / 2 + 0.6 * (y1 - y0)
                out[i] = self._rough((x - half * FOCAL[0] / FOCAL[1], y - half, x + half * FOCAL[0] / FOCAL[1], y + half), row, rng)
        return tuple(out)

    def _angles(self, row, spin, pose):
        """Roll, pitch and yaw as the live eyes read them, or None. Sizes are for a metre, from the owner, filmed people and a
        person on a display before the real robot, whose nods and tilts were known.

        What goes wrong goes wrong for a while: a mug or a hand before the face, a head cut off by the edge. Then there is mostly
        nothing to read, and now and then something false, which may look like a nod. While Loopy turns its head, a picture now
        and then is blurred, and the chin is read far too low. Of a nod four fifths are read, of a tilt all. A camera that pans
        sees the same face, so only a little of Loopy's own movement is left in the angles.
        """
        seed = self.stage.s.seed
        now, own, spell = dice(seed, "turned", row.id, self.k), dice(seed, "face", row.id, "turns"), dice(seed, "wrong", row.id, self.k // 9)
        # Most gaps last a picture or two. The few that last a second or longer hold most of the time that is lost.
        lost = dice(seed, "gap", row.id, self.k // 2).random() < 0.025 or dice(seed, "long gap", row.id, self.k // 15).random() < 0.07
        luck = spell.random()
        clear = math.exp(-spin / 120) * min(1.0, max(0.0, (_inside(row.head) - 0.4) / 0.4)) if row.head else 0.0
        if math.isnan(row.roll) or lost or clear * min(1.0, 1 - (abs(row.yaw) - 35) / 30) < 0.3:
            return None, None, None
        far = max(0.8, row.distance) * (1 + spin / 60)
        wrong = np.array([self._wander(k, row.id, size) for k, size in (("roll", 0.5), ("pitch", 1.0), ("yaw", 0.8))]) + now.normal(0, (0.3, 0.7, 0.6))
        if luck > 0.985:
            wrong += spell.normal(0, (3, 6, 6))
        elif luck > 0.982:  # head back for the mug and down again
            wrong[1] += spell.uniform(11, 15) * math.sin(math.pi * (self.k % 9) / 8)
        blurred = np.array([now.normal(0, 4), now.uniform(12, 28), now.normal(0, 4)]) * (now.random() < 0.0008 * spin)
        gain, zero = own.uniform((0.95, 0.72, 0.9), (1.05, 0.92, 1.1)), own.normal(0, (1.0, 4.0, 3.0))
        leak = own.uniform((0.0, 0.0, 0.0), (0.06, 0.05, 0.05)) * pose[:3]
        return tuple((gain * [row.roll, row.pitch, row.yaw] + zero + leak + far * wrong + blurred).round(1).tolist())

    def _confuse(self, seen, t):
        """When two people cross, their ids sometimes swap."""
        people = [r for r in seen if r.kind == "person" and r.id in self.latest and self.latest[r.id].seen_at == round(t, 4)]
        for i, a in enumerate(people):
            for b in people[i + 1 :]:
                if a.head and b.head and _overlap(a.head, b.head) > 0.3 and dice(self.stage.s.seed, "swap", *sorted((a.id, b.id)), self.k).random() < 0.03:
                    one, two = self.live[a.id], self.live[b.id]
                    one["id"], two["id"], one["born"], two["born"] = two["id"], one["id"], two["born"], one["born"]
                    self.latest[a.id], self.latest[b.id] = (replace(self.latest[x], id=s["id"], born=s["born"]) for x, s in ((a.id, one), (b.id, two)))

    def _ghost(self, t, pose):
        """A face that is not there, for a few frames, about once in two minutes."""
        spell = self.k // 6
        rng = dice(self.stage.s.seed, "ghost", spell)
        if rng.random() < 0.0035 and self.k % 6 >= 2:
            x, y, s = rng.uniform(0.1, 0.9), rng.uniform(0.2, 0.7), rng.uniform(0.05, 0.1)
            b, e = self.stage.bearing_of(x * self.stage.size[0], y * self.stage.size[1], pose)
            box = (x - s / 2, y - s, x + s / 2, y + s)
            self.latest["ghost"] = Track(f"P{900 + spell}", "person", "person", box, box, (None, None), round(b, 2), round(e, 2), 2.0, None, None, 0.4, round(t, 4), round(t, 4))


def tracks_at(tracker: Tracker, t, trace) -> list[Track]:
    """Advance to everything that has arrived by ``t`` and return the newest tracks."""
    while tracker.k / TRACK_FPS + DELAYS.sight <= t + 1e-9:
        tracker.step(trace)
    return tracker.current


def look(r):
    """A person's track as ``loopy.motion.mirror`` takes it, or None when the face could not be read."""
    if r.roll is None:
        return None
    whole = r.head and r.head[0] > 0 and r.head[1] > 0 and r.head[2] < 1 and r.head[3] < 1
    return Look(r.seen_at, r.roll, r.pitch, r.yaw, *((r.side, r.distance) if whole else (math.nan, math.nan)), math.nan if r.broad is None else r.broad)


def motion_tracks(tracks) -> dict[str, tuple[float, float, float]]:
    """The form motion_stream.refresh takes: id -> (seen_at, yaw, pitch), pitch positive down."""
    return {r.id: (r.seen_at, r.bearing, -r.elevation) for r in tracks}


# Contact sheet ------------------------------------------------------------------------------


def wandering(situation, reach=48):
    """A stand-in head that turns toward whatever happened last. For looking at scenes, not for training."""
    trace, yaw, speed = np.zeros((int(situation.seconds * HZ) + 1, 9)), 0.0, 0.0
    news = sorted((e.evident + 0.4, e.bearing) for e in situation.events if e.bearing is not None)
    for i in range(len(trace)):
        goal = next((b for at, b in reversed(news) if at <= i / HZ), 0.0)
        speed += np.clip(np.clip(np.clip(goal, -reach, reach) - yaw, -20, 20) * 4 - speed, -5, 5)
        yaw += speed / HZ
        trace[i, :3] = 0, 2, yaw
    return trace


def sheet(situations, path, shots=4, size=(320, 180)):
    """One row per scene: pictures just after things become clear, with tracks drawn in."""
    rows = []
    for s in situations:
        stage, trace = Stage(s, size=size), wandering(s)
        moments = sorted({round(min(e.evident + 0.25, s.seconds - 0.1), 1) for e in s.events if e.salience >= 0.2})
        spare = [t for t in np.linspace(0.8, s.seconds - 0.3, 2 * shots).round(1) if all(abs(t - m) > 0.8 for m in moments)]
        moments = sorted(moments + spare[: max(0, shots - len(moments))])
        moments = [moments[i] for i in np.linspace(0, len(moments) - 1, shots).astype(int)]
        cells = []
        for t in moments:
            picture = stage.picture(t, trace).copy()
            for r in tracks_at(Tracker(stage), t + DELAYS.sight, trace):
                x0, y0, x1, y1 = (np.array(r.head or r.box) * [*size, *size]).astype(int).tolist()
                cv2.rectangle(picture, (x0, y0), (x1, y1), (250, 220, 60), 1)
                cv2.putText(picture, r.id, (x0, max(9, y0 - 2)), 0, 0.33, (250, 220, 60), 1, 16)
            now = max((e for e in s.events if e.evident <= t and e.salience >= 0.2), key=lambda e: e.evident, default=None)
            for y, line in ((0, f"{s.room} {t:.1f}s yaw {trace[int(t * HZ), 2]:.0f}"), (size[1] - 13, f"{now.kind} {now.about} {now.text}"[:46] if now else "")):
                picture[y : y + 13] //= 3
                cv2.putText(picture, line, (4, y + 10), 0, 0.36, (255, 255, 255), 1, 16)
            cells.append(picture)
        rows.append(np.hstack(cells))
    cv2.imwrite(str(path), np.vstack(rows)[..., ::-1])


def main():
    from .situation import generate, load_catalog

    parser = argparse.ArgumentParser(description="Draw a contact sheet of varied scenes and time the renderer.")
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--split", default="train")
    a = parser.parse_args()
    catalog, scenes, seed = load_catalog(), {}, a.first
    rooms = -(-12 // len(catalog.rooms[a.split]))
    while len(scenes) < 12:  # varied families, and rooms as evenly as the split allows
        s = generate(a.split, seed, catalog)[0]
        key = s.family.split("/")[0]
        if sum(x.family.split("/")[0] == key for x in scenes.values()) < 2 and sum(x.room == s.room for x in scenes.values()) < rooms:
            scenes[seed] = s
        seed += 1
    sheet(scenes.values(), a.out)
    for size in ((320, 180), (640, 360)):
        s = max(scenes.values(), key=lambda s: len(s.actors))
        stage, trace = Stage(s, size=size), wandering(s)
        for _ in stage.pictures(trace):
            pass
        begin = time.perf_counter()
        count = sum(1 for _ in stage.pictures(trace))
        print(f"{size[0]}x{size[1]}: {count / (time.perf_counter() - begin):.0f} pictures/s in one process, {len(s.actors)} actors")


if __name__ == "__main__":
    main()

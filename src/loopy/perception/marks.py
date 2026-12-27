"""Draw only on the voice's copy of one exposure. Angles in the body's own signs."""
import math
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from loopy.paths import CHECKOUT_ROOT
from loopy.perception.hud_tracks import overlap
from loopy.perception.keepsake import ago
from loopy.perception.views import words_of

WHITE, MINT, GOLD, INK = (251, 251, 251), (226, 236, 125), (84, 194, 255), (36, 25, 11)
PINK = (180, 72, 255)  # for whoever looks into her eyes. As far from the mint as a colour gets, and from skin, wood and lamplight
FONT = CHECKOUT_ROOT / "assets/font/DejaVuSans.ttf"  # OpenCV's own letters change width with its version
MAYBE, FADED = .4, .1  # less sure than this is a maybe, and than that is left out unless the talk is about it
PLACES = (0, .95), (0, .11), (1, .11)  # left or right end and height of the posture line. It leaves the first only for a face or hand


@dataclass(frozen=True, slots=True)
class Mark:
    name: str
    kind: str
    aside: float  # from the direction of view, in the tilted picture
    up: float
    x: float | None
    y: float | None
    age: float
    sure: float
    box: tuple | None = None
    turn: float = 0.  # how far the head has to turn for it, and how high it is in the room
    height: float = 0.
    met: bool = False  # whether this person looks into her eyes


def bearing(a):
    return f"{abs(round(a))}°" + ("L" if round(a) > 0 else "R" if round(a) < 0 else "")


def ear(out):
    return "up" if abs(out) < 12 else "down" if abs(out) > 150 else f"{abs(out)}° {'out' if out > 0 else 'in'}"


def posture(pose):
    r, p, y, b, right, left = map(round, pose[:6])
    chin = "↑" if p < 0 else "↓" if p > 0 else ""
    return f"Tilt {bearing(-r)}   Chin {abs(p)}°{chin}   Head {bearing(y)}   Body {bearing(b)}   Ears L {ear(left)}  R {ear(-right)}"


def project(camera, pose, thing, now):
    yaw, pitch = map(math.radians, (thing.yaw, thing.pitch))
    ray = (math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch))
    rotation = Rotation.from_euler("xyz", pose[:3], degrees=True).as_matrix() @ camera.T_head_cam[:3, :3]
    a, b, c = rotation.T @ ray
    x = y = None
    if c > 0:
        u, v = cv2.projectPoints(np.array([a, b, c]), np.zeros(3), np.zeros(3), camera.K, camera.D)[0].ravel()
        if 0 <= u < camera.width and 0 <= v < camera.height:
            x, y = u / camera.width, v / camera.height
    age = max(0., now - thing.at)
    return Mark(thing.name, "thing", math.degrees(math.atan2(-a, c)), math.degrees(math.asin(np.clip(-b, -1, 1))), x, y, age, .5 ** (age / 3600))


def in_the_room(camera, pose, aside, up):
    """How far the head has to turn for that direction, and how high it is, however the head is tilted or nods now."""
    a, u = math.radians(aside), math.radians(up)
    ray = camera.T_head_cam[:3, :3] @ (-math.sin(a) * math.cos(u), -math.sin(u), math.cos(a) * math.cos(u))
    x, y, z = Rotation.from_euler("xyz", pose[:3], degrees=True).apply(ray)
    return (math.degrees(math.atan2(y, x)) - pose[2] + 180) % 360 - 180, math.degrees(math.asin(np.clip(z, -1, 1)))


def things(store, at, pose, camera):
    """What the keepsake knows the place of, for a picture taken at ``at``."""
    if store is None or camera is None:
        return ()
    # Search owns invalidation and correction when its place list is available.
    found = store.marks(at, pose, camera) if hasattr(store, "marks") else [
        project(camera, pose, t, at) for t in store.things if t.yaw is not None]
    return tuple(Mark(m.name, m.kind, m.aside, m.up, m.x, m.y, m.age, m.sure, m.box, *in_the_room(camera, pose, m.aside, m.up))
                 for m in found if m.kind == "thing" and math.isfinite(m.aside + m.up))


def safe(name):
    """A name as the font can write it, cut at a word. A whole sentence is no name."""
    name = unicodedata.normalize("NFC", " ".join(name.split()))
    if len(name.split()) > 6 or not all(c in " '’.,&-" or unicodedata.name(c, "").startswith(("LATIN", "GREEK", "CYRILLIC", "DIGIT")) for c in name):
        return ""
    return name if len(name) <= 24 else name[:24].rsplit(" ", 1)[0] + "…"


def chosen(marks, speech):
    topic = words_of(speech)
    def about(m):
        return len(words_of(m.name) & topic)
    valid = [m for m in marks if (m.kind == "follow" or m.met or safe(m.name)) and (m.sure >= FADED or m.sure > 0 and about(m))]
    ranked = sorted(valid, key=lambda m: (m.kind == "follow", about(m), -m.age, m.sure), reverse=True)
    return ranked[:3 + bool(ranked and ranked[0].kind == "follow")]


@lru_cache(maxsize=64)
def lettering(words, size, edge=0):
    """How much of each pixel these words cover, 0 to 1."""
    font = ImageFont.truetype(FONT, size, layout_engine=ImageFont.Layout.BASIC)
    half = round(.62 * size) + edge
    mask = Image.new("L", (math.ceil(font.getlength(words)) + 2 * edge, 2 * half))
    ImageDraw.Draw(mask).text((edge, half), words, 255, font, anchor="lm", stroke_width=edge)
    return np.asarray(mask, np.float32)[..., None] / 255


def text(image, words, left, y, size, colour, edge=0):
    for ink, wide in ((INK, edge), (colour, 0)) if edge else ((colour, 0),):
        cover = lettering(words, size, wide)
        part = image[y - len(cover) // 2:y + len(cover) // 2, left - wide:left - wide + cover.shape[1]]
        part[:] = np.rint(part * (1 - cover) + np.float32(ink) * cover)


def busy(image):
    """Small print, contours or texture in an otherwise unlabelled part of the picture."""
    if image.size == 0:
        return True
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 115)
    tiles = cv2.resize(edges, (max(1, gray.shape[1] // 48), max(1, gray.shape[0] // 48)), interpolation=cv2.INTER_AREA)
    return tiles.max() > 15 or cv2.countNonZero(edges) > .018 * edges.size


def ruler(image, camera):
    h, w = image.shape[:2]
    angles = np.arange(-75, 76, 5)
    rays = np.column_stack((-np.tan(np.radians(angles)), np.zeros(len(angles)), np.ones(len(angles))))
    pts = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), camera.K, camera.D)[0]
    for deg, point in zip(angles, pts, strict=True):
        x = round(point[0, 0] * w / camera.width)
        if 0 < x < w:
            col = WHITE if deg else MINT
            y = round(h * (.01 if deg % 10 else .02))
            cv2.line(image, (x, 0), (x, y), INK, 5)
            cv2.line(image, (x, 0), (x, y), col, 2)
            if not deg % 10 and .04 * w < x < .96 * w:
                size = round(h * .026)
                text(image, bearing(deg), x - lettering(bearing(deg), size).shape[1] // 2, round(h * .044), size, col, max(1, round(h / 360)))


class Picture:
    def __init__(self, frame, protected=()):
        self.image = frame.copy()
        self.h, self.w = frame.shape[:2]
        self.scale = self.h / 720
        self.boxes = []
        self.protect(protected)

    def px(self, v):
        return round(v * self.scale)

    def protect(self, boxes):
        self.boxes.extend(tuple(round(v * s) for v, s in zip(box, (self.w, self.h) * 2, strict=True)) for box in boxes if np.isfinite(box).all())

    def free(self, box):
        return not any(overlap(box, b) for b in self.boxes)

    def badge(self, x, y, words, colour, *, end=.5, size=21, tip=None, ground=INK):
        """Words on a ground of their own, with their left end (0), middle or right end (1) at x. Not where something matters more."""
        size, high = self.px(size), self.px(18)
        lead = self.px(15) + (self.px(30) if tip else 0)
        wide = max(lead + lettering(words, size).shape[1] + self.px(15), self.px(50))
        if wide + 12 >= self.w:
            return False
        left, y = min(max(round(x - end * wide), 6), self.w - wide - 6), min(max(round(y), high + 5), self.h - high - 5)
        box = left, y - high, left + wide, y + high
        if not self.free(box):
            return False
        patch = self.image[y - high:y + high, left:left + wide]
        pill = patch.copy()
        cv2.rectangle(pill, (high, 0), (wide - high, 2 * high), ground, -1)
        for u in (high, wide - high):
            cv2.circle(pill, (u, high), high, ground, -1, cv2.LINE_AA)
        cv2.addWeighted(pill, .82, patch, .18, 0, patch)
        if tip:
            dx, dy = round(tip[0] * high * .62), round(tip[1] * high * .62)
            u = self.px(24)
            cv2.arrowedLine(patch, (u - dx, high - dy), (u + dx, high + dy), colour, max(2, size // 6), cv2.LINE_AA, tipLength=.48)
        text(patch, words, lead, high, size, colour)
        self.boxes.append(box)
        return True

    def line(self, pose, place=0):
        """The posture, at this one of ``PLACES`` if nothing is in the way. Returns where it is, or None."""
        for i in dict.fromkeys((place, *range(len(PLACES)))):
            end, y = PLACES[i]
            if self.badge(self.px(24) + end * (self.w - self.px(48)), y * self.h, posture(pose), WHITE, end=end):
                return i
        return None

    def mark(self, m):
        if m.kind != "thing":  # under the chin, where nobody else can be meant
            own = PINK if m.met else MINT
            colours = dict(colour=INK, ground=own) if m.kind == "follow" else dict(colour=own)
            return any(self.badge((m.box[0] + m.box[2]) / 2 * self.w, m.box[3] * self.h + self.px(d), safe(m.name), size=23, **colours) for d in (34, 76))
        words = f"{'maybe ' if m.sure < MAYBE else ''}“{safe(m.name)}”"
        if m.x is None:
            return self.arrow(m, words)
        x = round(m.x * self.w)
        for way in (-1, 1):  # above it, or below
            y = round((m.box[2 + way] if m.box else m.y) * self.h)
            v = y + way * self.px(43 if m.box else 100)
            if .08 * self.h < v < .96 * self.h and self.badge(x, v, words, WHITE):
                cv2.line(self.image, (x, y), (x, v - way * self.px(18)), WHITE, 2, cv2.LINE_AA)
                cv2.circle(self.image, (x, y), self.px(5), WHITE, -1, cv2.LINE_AA)
                return True
        return False

    def arrow(self, m, words):
        """Out of view: words for the turn, and an arrow for where that is in the picture."""
        behind, far = abs(m.turn) >= 150, math.hypot(m.aside, m.up)
        turn = f"{abs(round(m.turn))}° {'left' if m.turn > 0 else 'right'}"
        height = f"{abs(round(m.height))}° {'up' if m.height > 0 else 'down'}"
        where = "behind you" if behind else ", ".join([turn] * (abs(m.turn) >= 5) + [height] * (abs(m.height) > 10)) or turn
        end = int(m.turn < 0 and not behind)
        x, y = (self.w - self.px(24), .47) if end else (self.px(24), .885)  # above the figure's corner, or above the line
        return any(self.badge(x, (y - .06 * k) * self.h, f"{words}  {where}  {ago(m.age)}", GOLD, end=end,
                              tip=(0., 1.) if behind else (-m.aside / far, -m.up / far)) for k in range(4))

    def corner(self):
        size = self.px(320)
        left, t = self.w - size, self.h - size - self.px(30)
        if not self.free((left + size // 5, t, self.w - size // 8, t + size)):
            return None
        patch = self.image[t:t + size, left + size // 5:]
        return None if busy(patch) else patch

    def figure(self, layer):
        pixels, alpha = layer
        image = self.image.copy()
        size = self.px(320)
        t = self.h - size - self.px(30)
        part = image[t:t + size, -size:]
        if size != len(pixels):
            pixels, alpha = (cv2.resize(a, (size, size)) for a in layer)
        a = np.float32(alpha)
        cv2.blendLinear(pixels, part, a, 1 - a, dst=part)
        return image

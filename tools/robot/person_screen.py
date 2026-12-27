"""A person on the MacBook's display, for the real Loopy to look at: what they do, how they are drawn, and the window that shows them.

The display is a window. Whoever sits behind it is drawn as large as they would look from where Loopy stands, so the
distance from Loopy's camera to the display has to be known (``geometry``). They are the gym's filmed people, who are
generated and not real, and a script is one of the gym's own scenes. So whatever can be measured there can be measured here.

    draw(script("company", 101), folder, distance=.5)   screen.mp4 for the display, person.mp4 for viewers, screen.json
    async with screen(folder) as display:                the window, in a process of its own. Only on the Mac
        await display.show(film)                         its first picture, or a still one
        await display.play()

Two marks in the lower corners carry the number of each picture. Whoever sees the display can tell from them which picture
it was, and where in the view the display stands. ``shown.jsonl`` says when each one was there and how the heads were held.

When a picture is really on the display: macOS tells, before each refresh, when that refresh will be (``CADisplayLink``,
``targetTimestamp``, the clock of ``time.monotonic``), and the picture is handed over before it. The window server may need
one refresh more, 8 ms, and nobody is told. The light itself is seen only in Loopy's own pictures, by the marks.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np

FPS = 30
SIZE = 1008, 654  # pixels drawn. Loopy sees the display about 300 of its own pixels wide
VIEWERS = 752, 488
DISPLAY_MM = 301.2, 195.6  # the built-in display of a 14-inch MacBook Pro
HEAD_M = .235
MARKS = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
CARD = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
MARK, EDGE = .125, .02  # side of a mark and the white around it, as shares of the display's height
ACROSS, DOWN = 6, 4  # marks on the card
BEAT_S = 1.8  # from side to side and back
IN_TIME = "sway_in_time"

# Who does what, for how many seconds, and how long they then sit still. Lasting less than nothing means a filmed action's own length.
COMPANY = ((1, "still", 0, 4.5), (1, "nod", 2.2, 2.), (1, "tilt_right", 2.2, 2.), (1, "nod", 2.2, 2.), (1, "tilt_left", 2.2, 2.), (1, "tilt_right", 2., 1.8),
           (1, "tilt_left", 2., 1.8), (1, "nod", 2.4, 2.2), (1, IN_TIME, 9., 2.8), (1, "wave", -1, 2.), (1, "lean_in", 3., 2.5), (1, "away", 3.5, 2.8),
           (1, "nod", 2.2, 2.), (1, "tilt_left", 2.2, 2.), (1, "leaves", 2.4, 3.5), (1, "returns", 2.4, 2.8), (1, "nod", 2., 2.), (1, "tilt_right", 2.2, 2.),
           (2, "comes", 2.4, 2.8), (1, "tilt_left", 2.2, 2.), (2, "nod", 2.2, 2.), (1, "nod", 2.2, 2.), (2, "leaves", 2.4, 1.5))
EYES = ((1, "still", 0, 3.), *((1, what, 2., 1.7) for what in ("nod", "tilt_right", "nod", "tilt_left", "shake", "nod", "tilt_left", "nod", "tilt_right", "shake") * 2),
        (1, "wave", -1, 1.5), (1, "away", 3., 2.5), (1, "leaves", 2.4, 2.), (1, "returns", 2.4, 2.5))
SHORT = ((1, "still", 0, 4.), (1, "nod", 2.2, 1.8), (1, "tilt_right", 2.2, 1.8), (1, "nod", 2.2, 1.8), (1, "tilt_left", 2.2, 2.), (1, "wave", -1, 1.))
SCRIPTS = dict(company=COMPANY, eyes=EYES, short=SHORT)


# What they do -------------------------------------------------------------------------------------


def half_view(distance):
    """Degrees from the middle of the display to its side."""
    return math.degrees(math.atan(DISPLAY_MM[0] / 2000 / distance))


def sits(distance):
    """How far away, in metres, somebody has to sit for their head to fill two fifths of the display's height."""
    return max(.8, HEAD_M * distance / (.42 * DISPLAY_MM[1] / 1000))


def script(name="company", seed=101, *, distance=.5):
    """One of ``SCRIPTS`` as a scene of the gym, done by somebody from its dev people. ``seed`` chooses who, and how large each movement is."""
    from body_gym.v70.situation import Builder, finish, load_catalog

    b = Builder("dev", seed, load_catalog())
    b.s.room = "apartment-dining"  # nobody lives there. On the display it is a plain wall
    b.s.perch, b.s.persona, b.s.modes, b.seconds, b.floor = "room", "at_home", (.4, .5, .5), 1e4, 0.
    wide, far, t = half_view(distance), sits(distance), 0.
    seats = {1: (0., 1.5, far), 2: (-.62 * wide, 1.5, far * 1.3)}
    aside = .42 * wide  # where the first sits once there are two
    people = {}

    def walk(who, start, seconds, to):
        path = who.path
        path.append((round(start, 3), *path[-1][1:]))
        path.append((round(start + seconds, 3), *to))

    for number, what, lasts, rest in SCRIPTS[name]:
        lasts *= b.rng.uniform(.92, 1.12)
        if number not in people:
            who = people[number] = b.person(need=["wave", "away", "listen"])
            who.path, who.voice = [(-2. if what != "comes" else round(t, 3), *seats[number])], ""
            if what == "comes":
                who.path = [(round(t, 3), -75., 1.5, 2.), (round(t + lasts, 3), *seats[number])]
                walk(people[1], t + .3, 1.6, (aside, *seats[1][1:]))
        who, end = people[number], round(t + lasts, 3)
        here, begin = who.path[-1], round(t, 3)
        if what in ("wave", "away"):
            clip = b.act(who, what, begin, None if lasts < 0 else lasts)
            b.event(clip.onset, "wave" if what == "wave" else "look_away", who.id, here[1], .6, clip.end, evident=clip.evident)
            end = max(clip.end, end)
        elif what == "comes":
            b.event(begin, "arrive", who.id, seats[number][0], .6, end, evident=t + .7 * lasts)
        elif what in ("leaves", "returns"):
            walk(who, begin, lasts, (80. if number == 1 else -80., 1.5, 2.) if what == "leaves" else seats[number])
            b.event(begin, dict(leaves="leave", returns="arrive")[what], who.id, here[1], .5, end, evident=t + .6 * lasts)
        elif what != "still":
            who.actions.append((begin, end, what))
            b.busy.append((begin, end + 1.3))
            if what.startswith("tilt"):
                b.event(begin, "tilt_head", who.id, here[1], .5, end, "in company", begin + .45)
        t = end + rest
    for who in people.values():
        who.path.append((t + 5, *who.path[-1][1:]))
        who.actions.sort()
    b.seconds = b.s.seconds = round(math.ceil(t * 10) / 10, 1)
    return finish(b, f"screen-{name}-{seed}", "visit/on the screen", f"screen-{name}-{seed}", 0.)


def _teach_the_stage():
    """The gym knows a slow sway of one's own. This one keeps time, as to a song that only they can hear."""
    from body_gym.v70 import stage

    if IN_TIME in stage.MOVES:
        return
    others = stage.Stage._move

    def move(self, name, u, lasts, rng, t, trace):
        if name != IN_TIME:
            return others(self, name, u, lasts, rng, t, trace)
        side = .045 * math.sin(2 * math.pi * u / BEAT_S) * stage._smooth(u) * stage._smooth(1 - (u - lasts))
        return -90. * side, 0., 0., side, 0.
    stage.Stage._move, stage.MOVES = move, stage.MOVES | {IN_TIME}


# How they are drawn -------------------------------------------------------------------------------


def _window(situation, distance, centre):
    """The gym's stage, seen through the display from ``distance`` metres in front of it, before a plain wall."""
    from body_gym.v70.stage import PER_DEG, SIDE, TALL, Stage

    _teach_the_stage()
    stage = Stage(situation, size=SIZE)
    (w, h), focal = SIZE, SIZE[0] / 2 / math.tan(math.radians(half_view(distance)))
    stage.K = np.array([[focal, 0, centre[0] * w], [0, focal, centre[1] * h], [0, 0, 1.]])
    up = np.linspace(TALL, -TALL, 2 * TALL * PER_DEG)[:, None]
    aside = np.linspace(-SIDE, SIDE, 2 * SIDE * PER_DEG)[None]
    light = 1 - .12 * np.clip(-up / 40, 0, 1) - .1 * np.abs(aside / 60).clip(0, 1) + .05 * np.exp(-((up - 14) / 16)**2 - ((aside + 14) / 22)**2)
    table = up < -math.degrees(math.atan2(stage.table, stage.edge))
    stage.room = np.uint8(np.clip(light[..., None] * np.where(table[..., None], (150, 118, 88), (203, 198, 188)), 0, 255))
    stage.residents = []
    stage._grid(SIZE)
    stage._light()
    return stage


def _paint(job):
    """Some consecutive pictures, and who was in each."""
    situation, distance, centre, first, stop = job
    stage, pose, out = _window(situation, distance, centre), np.zeros((1, 9)), []
    actors = {actor.id: actor for actor in situation.actors}
    for k in range(first, stop):
        people = {}
        for r in stage.truth(k / FPS, pose):
            if r.head:
                actor = actors[r.id]
                clip = stage.library.meta[actor.asset.split(":")[1]][stage.playing(actor, k / FPS)[-1][0]]
                rest = clip["chin"], clip["aside"] * (-1 if stage.flipped(actor, k / FPS) else 1)
                people[r.id] = dict(angles=[round(v, 2) for v in (r.roll, r.pitch, r.yaw)], rest=[round(v, 1) for v in rest], head=[round(v, 4) for v in r.head],
                                    bearing=round(r.bearing, 2), distance=round(r.distance, 3))
        out.append((stage.picture(k / FPS, pose)[..., ::-1], people))
    return out


def _mark(dictionary, number, side):
    white = max(2, round(side * EDGE / MARK))
    return cv2.copyMakeBorder(cv2.aruco.generateImageMarker(dictionary, number, side), *[white] * 4, cv2.BORDER_CONSTANT, value=255)


def number(picture, k):
    """Write the number of a picture into its two lower corners."""
    h, w = picture.shape[:2]
    mark = _mark(MARKS, k % 1000, round(MARK * h))[..., None]
    n = len(mark)
    picture[h - n:, :n] = picture[h - n:, w - n:] = mark
    return picture


def _corners(size, n):
    """Where the corners of the left and of the right mark are, as shares of the display."""
    (w, h), side = size, round(MARK * size[1])
    white = (n - side) // 2
    box = np.array([(0, 0), (side, 0), (side, side), (0, side)], float) + (white, h - n + white)
    return [box / (w, h), (box + (w - n, 0)) / (w, h)]


def read(picture, near=None):
    """(number modulo 1000, matrix from shares of the display to pixels of the picture) of a display in view, or None.

    One mark is enough for the number, but the matrix needs both and is None without them. ``near`` refuses a number that is
    far from the expected one, and a single mark counts only with it.
    """
    grey = picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    options = cv2.aruco.DetectorParameters()
    options.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    found, numbers, _ = cv2.aruco.ArucoDetector(MARKS, options).detectMarkers(grey)
    seen = {}
    for corners, k in zip(found, () if numbers is None else numbers.ravel().tolist(), strict=True):
        if near is None or abs((k - near + 500) % 1000 - 500) <= 45:
            seen.setdefault(k, []).append(corners.reshape(4, 2))
    k, boxes = max(seen.items(), key=lambda kv: len(kv[1]), default=(None, ()))
    if len(boxes) == 1 and near is not None:
        return k, None
    if len(boxes) != 2:
        return None
    boxes.sort(key=lambda b: b[:, 0].mean())
    places = _corners(SIZE, len(_mark(MARKS, 0, round(MARK * SIZE[1]))))
    return k, cv2.findHomography(np.concatenate(places), np.concatenate(boxes))[0]


def card():
    """A still picture full of marks, to find out where the display stands. Any few of them are enough."""
    w, h = SIZE
    out, side = np.full((h, w), 255, np.uint8), round(.17 * h)
    for i, (x, y) in enumerate(_card_places()):
        x, y = round(x * w - side / 2), round(y * h - side / 2)
        out[y:y + side, x:x + side] = cv2.aruco.generateImageMarker(CARD, i, side)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def _card_places():
    return [((i + .5) / ACROSS, (j + .5) / DOWN) for j in range(DOWN) for i in range(ACROSS)]


def geometry(picture, focal, middle, mount=None):
    """Where the display with the card stands: metres from the camera, degrees to its left and up, and how far it is turned
    away from facing it. None when fewer than four marks can be read. ``mount`` turns camera axes into the room's."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    found, numbers, _ = cv2.aruco.ArucoDetector(CARD).detectMarkers(grey)
    if numbers is None or len(numbers) < 4:
        return None
    (w, h), half, places = SIZE, round(.17 * SIZE[1]) / 2, _card_places()
    flat = [np.array(places[i]) * (w, h) + (x, y) for i in numbers.ravel() for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))]
    metres = np.column_stack(((np.array(flat) / (w, h) - .5) * DISPLAY_MM / 1000, np.zeros(len(flat))))
    K = np.array([[focal[0], 0, middle[0]], [0, focal[1], middle[1]], [0, 0, 1.]])
    good, turn, shift = cv2.solvePnP(metres, np.concatenate(found).reshape(-1, 2), K, None)
    if not good:
        return None
    shift, facing = shift.ravel(), cv2.Rodrigues(turn)[0][:, 2]
    ray = shift if mount is None else np.asarray(mount) @ shift
    down = np.linspace(0, 1, 21)
    line = np.column_stack((0 * down, (down - .5) * DISPLAY_MM[1] / 1000, 0 * down))
    height = cv2.projectPoints(line, turn, shift, K, None)[0][:, 0, 1]
    rows = down[(height > 0) & (height < picture.shape[0])]
    away = float(np.linalg.norm(shift))
    return dict(distance=round(away, 3), left=round(math.degrees(math.atan2(ray[1], ray[0])), 1), up=round(math.degrees(math.asin(ray[2] / away)), 1),
                turned=round(math.degrees(math.acos(min(1., abs(facing @ shift) / away))), 1), marks=len(numbers),
                in_view=[round(float(rows.min()), 2), round(float(rows.max()), 2)] if len(rows) else None)


def _writer(path, size):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def draw(situation, folder, *, distance=.5, centre=(.5, .5), workers=2):
    """Every picture of a script, with and without the numbers, and ``screen.json`` with the truth about each.

    ``angles`` are roll, pitch and yaw from how the person holds their head in the clip that plays, as the gym has them, and
    ``rest`` is how far below and beside Loopy they look there. Somebody who reads a telephone looks 13 degrees down at rest.
    """
    folder.mkdir(parents=True, exist_ok=True)
    frames, step = int(situation.seconds * FPS), 60
    jobs = [(situation, distance, centre, k, min(k + step, frames)) for k in range(0, frames, step)]
    outs, people, k = [_writer(folder / "screen.mp4", SIZE), _writer(folder / "person.mp4", VIEWERS)], [], 0
    with ProcessPoolExecutor(workers) as pool:
        for part in pool.map(_paint, jobs):
            for picture, seen in part:
                outs[1].stdin.write(cv2.resize(picture, VIEWERS, interpolation=cv2.INTER_AREA).tobytes())
                outs[0].stdin.write(number(np.ascontiguousarray(picture), k).tobytes())
                people.append(seen)
                k += 1
    for out in outs:
        out.stdin.close()
        if out.wait():
            raise RuntimeError("ffmpeg could not write the film for the display")
    (folder / "screen.json").write_text(json.dumps(dict(fps=FPS, frames=frames, size=SIZE, display_mm=DISPLAY_MM, distance=distance, centre=centre,
                                                         sits=[round(sits(distance), 2)], situation=situation.json(), people=people)))
    return folder


class Film:
    """A drawn script: ``frame(k)`` in rising order, and the truth about it."""

    def __init__(self, folder, name="screen.mp4"):
        for key, value in json.loads((Path(folder) / "screen.json").read_text()).items():
            setattr(self, key, value)
        self.path, self.video, self.at, self.last = Path(folder) / name, None, -1, None

    def frame(self, k):
        if self.video is None or k < self.at:
            self.video, self.at = cv2.VideoCapture(str(self.path)), -1
        while self.at < k:
            good, picture = self.video.read()
            if not good:
                raise RuntimeError(f"{self.path.name} ends at picture {self.at}")
            self.at, self.last = self.at + 1, picture
        return self.last


def due(elapsed, frames, fps=FPS):
    """The picture that should be there so long after the first, or None when it is over."""
    k = int(elapsed * fps + 1e-6)
    return k if k < frames else None


# The window ---------------------------------------------------------------------------------------


class Display:
    """The other end of ``window``."""

    def __init__(self, process):
        self.process = process

    async def _ask(self, words, within):
        self.process.stdin.write((words + "\n").encode())
        await self.process.stdin.drain()
        line = await asyncio.wait_for(self.process.stdout.readline(), within)
        if not line:
            raise RuntimeError("The window on the built-in display is gone")
        return json.loads(line)

    async def show(self, path):
        """The first picture of a folder that ``draw`` made, or one still picture."""
        return await self._ask(f"show {path}", 15)

    async def play(self, log, seconds):
        """Show the film from now on and return when it is over, with when its first picture was there."""
        return await self._ask(f"play {log}", seconds + 15)


@asynccontextmanager
async def screen(unseen=False):
    """A window over all of the built-in display. It closes with this, and by itself if whoever opened it is gone.
    ``unseen`` does everything but put it on the display, for tests."""
    process = await asyncio.create_subprocess_exec(sys.executable, "-m", "tools.robot.person_screen", str(os.getpid()), *["unseen"] * unseen,
                                                   stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        yield Display(process)
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 3)
        except TimeoutError:
            process.kill()
            await process.wait()


def picture_for_a_layer(picture):
    """A BGR array as a CGImage."""
    import Quartz as q

    h, w = picture.shape[:2]
    pixels = cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA).tobytes()
    source = q.CGDataProviderCreateWithCFData(pixels)
    return q.CGImageCreate(w, h, 8, 32, 4 * w, q.CGColorSpaceCreateWithName(q.kCGColorSpaceSRGB), q.kCGImageAlphaNoneSkipFirst | q.kCGBitmapByteOrder32Little,
                           source, None, False, q.kCGRenderingIntentDefault)


class Reel:
    """Has the next pictures ready before their time, and says which one to show at each refresh."""

    AHEAD = 12

    def __init__(self, folder):
        self.film, self.ready, self.next, self.now, self.began = Film(folder), deque(), 0, None, None

    def fill(self):
        """Call it often. It decodes one picture at most."""
        if len(self.ready) < self.AHEAD and self.next < self.film.frames:
            self.ready.append((self.next, picture_for_a_layer(self.film.frame(self.next))))
            self.next += 1

    def take(self, at):
        """(number, picture) if a new one is due at ``at``, None if not, and False when the film is over."""
        self.began = at if self.began is None else self.began
        k = due(at - self.began, self.film.frames)
        if k is None:
            return False
        found = None
        while self.ready and self.ready[0][0] <= k:
            found = self.ready.popleft()
        return found


def window(parent, unseen=False):
    """Runs alone in a process: AppKit wants the main thread. Reads ``show PATH`` and ``play LOG`` and answers each with a line."""
    import select

    import AppKit as ui
    import Quartz as q

    app = ui.NSApplication.sharedApplication()
    app.setActivationPolicy_(ui.NSApplicationActivationPolicyAccessory)
    place, = [s for s in ui.NSScreen.screens() if q.CGDisplayIsBuiltin(int(s.deviceDescription()["NSScreenNumber"]))]
    awake = ui.NSProcessInfo.processInfo().beginActivityWithOptions_reason_(ui.NSActivityUserInitiated | ui.NSActivityIdleDisplaySleepDisabled, "A film for Loopy")
    panel = ui.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(place.frame(), ui.NSWindowStyleMaskNonactivatingPanel, ui.NSBackingStoreBuffered, False)
    panel.setLevel_(ui.NSScreenSaverWindowLevel)  # over the menu bar as well
    panel.setHidesOnDeactivate_(False)
    panel.setIgnoresMouseEvents_(True)
    view = panel.contentView()
    view.setWantsLayer_(True)
    layer = view.layer()
    layer.setBackgroundColor_(ui.NSColor.blackColor().CGColor())
    layer.setContentsGravity_(q.kCAGravityResize)
    state = dict(reel=None, log=None, over=None)

    def put(image):
        q.CATransaction.begin()
        q.CATransaction.setDisableActions_(True)
        layer.setContents_(image)
        q.CATransaction.commit()
        q.CATransaction.flush()

    class Refresh(ui.NSObject):
        def tick_(self, link):
            reel, log = state["reel"], state["log"]
            if log is None or state["over"]:
                return
            at = link.targetTimestamp()
            new = reel.take(at)
            if new is False:
                state["over"] = True
            elif new:
                put(new[1])
                late = max(0, math.ceil((time.monotonic() - at) / link.duration()))  # refreshes missed, and a later one shows it
                log.write(json.dumps(shown(reel.film, new[0], at + late * link.duration(), late=late)) + "\n")

    refresh = Refresh.alloc().init()
    link = place.displayLinkWithTarget_selector_(refresh, "tick:")
    link.addToRunLoop_forMode_(ui.NSRunLoop.mainRunLoop(), ui.NSRunLoopCommonModes)
    until = time.monotonic() + 1500
    try:
        while time.monotonic() < until:
            os.kill(parent, 0)
            event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(ui.NSEventMaskAny, ui.NSDate.dateWithTimeIntervalSinceNow_(.002), ui.NSDefaultRunLoopMode, True)
            if event:
                app.sendEvent_(event)
            if state["reel"]:
                state["reel"].fill()
            if state["over"]:
                state["log"].close()
                print(json.dumps(dict(began=state["reel"].began, over=time.monotonic())), flush=True)
                state.update(log=None, over=None)
            if not select.select([sys.stdin], [], [], 0)[0]:
                continue
            what, _, path = sys.stdin.readline().strip().partition(" ")
            if what == "show":
                still = cv2.imread(path) if Path(path).is_file() else None
                state["reel"] = Reel(path) if still is None else None
                put(picture_for_a_layer(Film(path).frame(0) if still is None else still))
                if not unseen:
                    panel.orderFrontRegardless()
                size = place.frame().size
                print(json.dumps(dict(showing=path, points=[size.width, size.height], mm=list(q.CGDisplayScreenSize(int(place.deviceDescription()["NSScreenNumber"]))),
                                      refresh_hz=place.maximumFramesPerSecond())), flush=True)
            elif what == "play":
                state["log"] = open(path, "x", buffering=1)
            else:  # whoever opened it has closed the pipe
                break
    finally:
        link.invalidate()
        panel.orderOut_(None)
        ui.NSProcessInfo.processInfo().endActivity_(awake)


def shown(film, k, at, **more):
    """One row of ``shown.jsonl``: a picture, when it was on the display, and how the heads in it were held."""
    return dict(t=round(at, 5), frame=k, s=round(k / film.fps, 4), people={name: row["angles"] for name, row in film.people[k].items()}, **more)


if __name__ == "__main__":
    window(int(sys.argv[1]), "unseen" in sys.argv)

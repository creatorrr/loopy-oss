"""Whether Loopy still stands where it stood: ``Balance`` feels that somebody turns or lifts it, and ``Landmarks`` sees by how much it was turned.

Every direction that Loopy remembers is measured from its own foot. When somebody turns the foot, all of them are wrong by the same angle. What stands
about in the room shows by how much. Matching distinctive points (SIFT) vote for a shared rotation. Repeated vertical edges
are harder to distinguish. The tracker waits for agreement before updating the remembered directions.

    landmarks.see(now, points(frame, pose, calibration), yaw)   a picture taken with the head at rest. Returns news, or None:
        (degrees, since)   Loopy was turned by so many to its left, before ``since``. 0 is that it stands as it did, told only after ``doubt``
        (None, since)      nothing is where it was for a long while. It was put somewhere else, or into another room
    landmarks.doubt()           ``Balance`` has felt something, or Loopy wakes and nobody knows
    landmarks.sure              whether the last look has recognised the room where it should be. No news can also be a dark picture

No picture is kept here, only where points are and what they look like, in memory, over a sleep as well. ``room`` puts them on the disk.
"""

from __future__ import annotations

import copy
import math

import numpy as np

POINTS = 700  # of a picture 640 wide
ALIKE = .75  # a point is recognised when no other in that look is nearly as like it
CELL_DEG = 9.  # of the head's turn: one look is kept for each
REACH_DEG = 50.  # looks from no farther apart than this show some of the same things
STAYS_DEG = 3.  # no turn at all, since nobody knows to a degree where the head was and close things shift
HEIGHT_DEG = 6.  # nothing goes up or down by more
ENOUGH, SHARE = 14, .4  # so many points have to agree, and so much of all that were recognised
FEW = 60  # points in a look. With less it is dark, or somebody stands before the camera
AGAIN_DEG = 2.5  # two looks that tell of the same turn
STRANGE, PLACES = 14, 3  # looks in a row that show nothing known where something should be, from so many angles, and it stands somewhere else


def points(frame, pose, calibration):
    """(n, 2) azimuth and elevation in the room, in degrees, of what stands out in a picture, and (n, 128) what it looks like."""
    import cv2

    wide, high = 640, round(640 * frame.shape[0] / frame.shape[1])
    grey = cv2.resize(frame, (wide, high), interpolation=cv2.INTER_AREA)
    grey = cv2.createCLAHE(3., (8, 8)).apply(grey if grey.ndim == 2 else cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY))
    found, looks = cv2.SIFT_create(POINTS).detectAndCompute(grey, None)
    if looks is None or not found:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    spots = np.array([p.pt for p in found]) * (calibration.width / wide, calibration.height / high)
    rays = np.column_stack(((spots - calibration.K[:2, 2]) / calibration.K[[0, 1], [0, 1]], np.ones(len(spots)))) @ calibration.turn(pose).T
    return np.degrees(np.column_stack((np.arctan2(rays[:, 1], rays[:, 0]), np.arctan2(rays[:, 2], np.hypot(rays[:, 0], rays[:, 1]))))), looks


def apart(a, b):
    return (a - b + 180.) % 360. - 180.


def drift(new, old):
    """(degrees to the left that things have drifted from one look to another, how many agree on that, what share that is of all recognised)"""
    import cv2

    if len(new[0]) < 2 or len(old[0]) < 2:
        return 0., 0, 0.
    pairs = [(a.queryIdx, a.trainIdx) for a, b in cv2.BFMatcher().knnMatch(new[1], old[1], k=2) if a.distance < ALIKE * b.distance]
    if len(pairs) < ENOUGH:
        return 0., 0, 0.
    i, j = np.array(pairs).T
    gaps = apart(new[0][i, 0], old[0][j, 0])[abs(new[0][i, 1] - old[0][j, 1]) < HEIGHT_DEG]
    if not len(gaps):
        return 0., 0, 0.
    agree = abs(apart(gaps[:, None], gaps[None, :])) < STAYS_DEG
    near = agree[int(agree.sum(1).argmax())]
    middle = gaps[near][0]
    return float(apart(middle + np.median(apart(gaps[near], middle)), 0.)), int(near.sum()), float(near.sum() / len(pairs))


def fits(new, old):
    """Whether two looks show the same things in the same directions."""
    by, many, share = drift(new, old)
    return many >= ENOUGH and share >= SHARE and abs(by) <= STAYS_DEG


class Landmarks:
    sure = False

    def __init__(self):
        self.forget()

    def copy(self):
        """One to look with in another thread, while somebody may raise a doubt about this one."""
        other = copy.copy(self)
        other.looks, other.odd, other.strange = dict(self.looks), list(self.odd), list(self.strange)
        return other

    def forget(self):
        self.looks = {}  # cell of the head's turn: (yaw, points, group)
        self.groups = 0  # the room as it is known is group 0. A look far from all of that begins another: Loopy may have been turned before it
        self.odd, self.strange, self.doubtful, self.moves = [], [], False, 0  # looks that tell of a turn, (when, degrees), and those that show nothing known, (when, yaw)

    def doubt(self):
        """Loopy may have been moved. Nothing is learnt until that is known."""
        self.doubtful, self.odd, self.strange = bool(self.looks), [], []

    def see(self, now, new, yaw):
        self.sure = False
        if len(new[0]) < FEW:
            return None
        near = sorted((look for look in self.looks.values() if abs(look[0] - yaw) < REACH_DEG), key=lambda look: abs(np.median(look[1][0][:, 0]) - yaw))
        known = [look for look in near if look[2] == 0]
        if any(fits(new, old) for _, old, _ in known[:4]):
            news = (0., now) if self.doubtful else None
            self.doubtful, self.odd, self.strange, self.sure = False, [], [], True
            self._join(new, near)
            self._learn(new, yaw)
            return news
        if self.looks:  # nothing is where it should be. Is it anywhere?
            by, many, share = max((drift(new, old) for _, old, group in self.looks.values() if group == 0), key=lambda row: row[1], default=(0., 0, 0.))
            if many >= ENOUGH and share >= SHARE and abs(by) > STAYS_DEG:
                self.odd = [row for row in self.odd if abs(apart(row[1], by)) < AGAIN_DEG] + [(now, by)]
                return self._settle(now, new, yaw, by + float(np.median([apart(row[1], by) for row in self.odd]))) if len(self.odd) > 1 else None
            if known:
                self.strange.append((now, yaw))
                cells = {round(at / CELL_DEG) for _, at in self.strange}
                return self._settle(now, new, yaw, None) if len(self.strange) >= STRANGE and len(cells) >= PLACES else None
            if self.doubtful:
                return None  # it looks where it never has, and that tells nothing
        if not self.odd:
            if self.looks:
                self.groups += 1
                self._join(new, near, self.groups)
            self.sure = not self.looks  # this is where it stands from now on
            self._learn(new, yaw, self.groups if self.looks else 0)
        return None

    def _join(self, new, near, to=0):
        """The groups that a look belongs to as well are one with its own from now on."""
        same = {group for _, old, group in near if group not in (0, to) and fits(new, old)}
        self.looks = {cell: (at, old, to if group in same else group) for cell, (at, old, group) in self.looks.items()}

    def _settle(self, now, new, yaw, by):
        since = (self.odd or self.strange)[0][0]
        self._join(new, [look for look in self.looks.values() if look[2]], -1)  # these were seen after it was turned
        old, self.looks = list(self.looks.values()), {}
        for at, (spots, looks), group in old:
            if group == 0 and by is not None:
                self._learn((np.column_stack((apart(spots[:, 0] + by, 0.), spots[:, 1])), looks), float(apart(at + by, 0.)))
            elif group == -1:
                self._learn((spots, looks), at)
        self.odd, self.strange, self.doubtful, self.moves, self.sure = [], [], False, self.moves + 1, True
        self._learn(new, yaw)
        return None if by is None else float(apart(-by, 0.)), since

    def _learn(self, new, yaw, group=0):
        self.looks[round(yaw / CELL_DEG)] = yaw, new, group


class Balance:
    """What the motion sensor in the head feels beyond the head's own movement (``reachy_mini.imu``, fifty times a second on the wireless robot).

    It sits on the board in the head and turns with it. ``up`` is found from its own orientation, whichever way round that is told, so nothing here
    depends on how the chip is mounted. Its drift is small and slow and is taken off, and so is what the chip pulls by itself: a hundredth of
    gravity, as its data sheet allows, adds up to a lift of six centimetres, and false alarms by the dozen. It only raises
    a doubt, which the next pictures settle, and none while her own body swings round on its foot or has only just done so.
    """

    TURN_DEG, LIFT_M = 9., .06
    WINDOW_S, AFTER_S = 3., .6  # a turn by hand takes no longer, and a push at the desk is over and back before that
    DRIFT_S, DRIFT_DPS, KNOWN_S = 15., 3., 8.  # and nobody can tell a lift before that has been learnt for so long
    OWN_DPS, OWN_S, MOST_S = 15., 1., 8.  # her body turns by itself, and has only just done so, and what was done to her longer ago than this is forgotten
    LEAK_S = .8  # a lift is over in a second, and what adds up for longer is an error

    def __init__(self):
        self.last, self.turned, self.drift = None, 0., 0.
        self.speed = self.height = 0.
        self.pulls, self.known, self.own_at = np.zeros(3), 0., -math.inf  # by itself, on each of its axes, for how long that has been learnt, and when her body last turned
        self.turns = False
        self.trail, self.felt = [], -math.inf

    def feel(self, now, reading, yaw, z, body=0.):
        """Take one reading and where the encoders have the head, its yaw in degrees and its height in metres, and the yaw of the body under it.
        True when somebody has moved Loopy."""
        try:
            w, i, j, k = (float(v) for v in reading["quaternion"])
            spin, pull = (np.array([float(v) for v in reading[key]]) for key in ("gyroscope", "accelerometer"))
        except (KeyError, TypeError, ValueError):
            return False
        before, self.last = self.last, (now, yaw, z, body)
        ways = (np.array([2 * (i * k + s * w * j), 2 * (j * k - s * w * i), 1 - 2 * (i * i + j * j)]) for s in (1, -1))
        up = max(ways, key=lambda v: float(v @ pull))
        if before is None or not 0 < now - before[0] < .3 or float(up @ pull) < 6.:
            self.trail = []
            return False
        dt = now - before[0]
        self.own_at = now if abs(apart(body, before[3])) > self.OWN_DPS * dt else self.own_at
        off = math.degrees(float(spin @ up)) - float(apart(yaw, before[1])) / dt
        if abs(off - self.drift) < self.DRIFT_DPS:
            self.drift += dt / self.DRIFT_S * (off - self.drift)
        self.turned += (off - self.drift) * dt
        self.known = min(self.known + dt, self.DRIFT_S)
        self.pulls += dt / self.known * (pull - 9.81 * up - self.pulls)  # whatever moves comes to rest again, so nothing else is left in the long run
        pull = pull - self.pulls
        leak = 1 - dt / self.LEAK_S
        self.speed = self.speed * leak + (float(up @ pull) - 9.81) * dt
        self.height = self.height * leak + self.speed * dt - (z - before[2])
        turns, just = now - self.own_at < self.OWN_S, self.turns
        self.turns = turns  # what somebody did meanwhile is told as soon as her body rests
        self.trail = [row for row in self.trail if now - row[0] <= (self.MOST_S if turns or just else self.WINDOW_S)] + [(now, self.turned)]
        settled = [t for at, t in self.trail if now - at <= self.AFTER_S]
        lifted = self.known > self.KNOWN_S and abs(self.height) > self.LIFT_M
        moved = lifted or (abs(np.median(settled) - self.trail[0][1]) > self.TURN_DEG and max(settled) - min(settled) < self.TURN_DEG / 3)
        if turns or not moved or now - self.felt < self.WINDOW_S:
            return False
        self.felt, self.trail = now, []
        return True

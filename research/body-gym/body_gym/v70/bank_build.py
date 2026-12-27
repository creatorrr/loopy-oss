"""Turn downloaded Reachy Mini recordings into the motion bank that bank.py reads. Offline only.

    python -m body_gym.v70.bank_build audio MOVES AUDIO.json     (needs librosa)
    python -m body_gym.v70.bank_build build MOVES AUDIO.json OUT_DIR --workers 40
    python -m body_gym.v70.bank_build add BANK SKILL             (only that skill, drawn anew)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks, savgol_filter
from scipy.spatial.transform import Rotation

from body_gym.v70.bank import HZ, STEP
from body_gym.v70.contract import CLAMP, FIELDS, MUSICAL, SKILLS, SLEW, split_of
from body_gym.v70.score import AXES, Reading, accents
from loopy.motion.bank import SEEN
from loopy.motion.body import AWAKE, Pose
from loopy.motion.generated import TORSO_TICKS
from loopy.motion.motion_stream import ACCEL, CLIP, MARGIN_MM, MOODS, SCRIPTS, Shell
from loopy.motion.reach import CLEARANCE_MM, PITCH_DOWN_MAX

LIMIT = np.array([CLAMP[f] for f in FIELDS])
SPEED = np.array([SLEW[f] for f in FIELDS])
REST = np.array([getattr(AWAKE, f) for f in FIELDS])
SMOOTH = 11  # ticks of cubic smoothing: least error against known motion, keeps peak speed within 5%
# Yaw, pitch and torso as the writer's own torso assist would place them.
GAZES = {"front": (0, 0, 0), "up": (0, -6, 0), "down": (0, 6, 0), "left": (25, -2, 14), "right": (-25, -2, -14),
         "far_left": (42, -2, 32), "far_right": (-42, -2, -32), "face": (0, -8, 0), "face_left": (16, -8, 9), "face_right": (-16, -8, -9)}

# ----- the takes' own audio ----------------------------------------------------------------------


def bar_path(score, meter, slip=.02):
    """Most likely place in the bar for every beat, and how well it fits. A lost beat is possible but costly."""
    emit = np.full((len(score), meter), -1 / meter) * score[:, None]
    emit[:, 0] = score * (meter - 1) / meter
    step = np.full((meter, meter), math.log(slip / (meter - 1)))
    step[np.arange(meter), (np.arange(meter) + 1) % meter] = math.log(1 - slip)
    best, back = emit[0], []
    for row in emit[1:]:
        move = best[:, None] + step
        back.append(move.argmax(0))
        best = move.max(0) + row
    path = [int(best.argmax())]
    for row in reversed(back):
        path.append(int(row[path[-1]]))
    return np.array(path[::-1]), float(best.max() / len(score))


def hear(path):
    """Beats, bar starts and tempo of one recording, in seconds from its start."""
    import librosa

    sr, hop = 22050, 256
    y, _ = librosa.load(path, sr=sr, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop, start_bpm=112, tightness=120,
                                       trim=False)
    if len(beats) < 6:
        return None
    if np.median(np.diff(beats)) * hop / sr < .37:  # above 162 a minute people move at half time
        beats = beats[int(env[beats[1::2]].sum() > env[beats[::2]].sum())::2]
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_mels=64)[:4]).mean(0)
    chroma = librosa.util.sync(librosa.feature.chroma_cens(y=y, sr=sr, hop_length=2 * hop), beats // 2)
    chroma /= np.linalg.norm(chroma, axis=0) + 1e-9
    change = np.zeros(len(beats))
    turn = 1 - (chroma[:, 1:] * chroma[:, :-1]).sum(0)
    change[len(beats) - len(turn):] = turn[:len(beats)]

    def peak(e):
        v = np.array([e[max(0, b - 3):b + 4].max() for b in beats])
        return (v - v.mean()) / (v.std() + 1e-9)

    score = peak(np.maximum(0, np.diff(mel, prepend=mel[0]))) + .5 * peak(env) + (change - change.mean()) / (change.std() + 1e-9)
    four, three = (bar_path(np.clip(score, -3, 3), m) for m in (4, 3))
    meter, bars = (3, three) if three[1] > max(.15, 1.4 * four[1]) else (4, four)
    gap = np.diff(beats)
    return dict(beats=(beats * hop / sr).round(4).tolist(), down=np.flatnonzero(bars[0] == 0).tolist(), meter=meter,
                bar_fit=round(bars[1], 3), steady=float(np.mean(abs(gap / np.median(gap) - 1) < .06)))


def audio(moves, out):
    files = [f for f in sorted(moves.rglob("*")) if f.suffix in (".ogg", ".wav")]
    with ProcessPoolExecutor(3) as pool:
        heard = dict(zip((str(f.relative_to(moves).with_suffix("")) for f in files), pool.map(hear, files), strict=True))
    out.write_text(json.dumps(heard))
    print(f"{sum(bool(v) for v in heard.values())} of {len(files)} recordings have beats")


# ----- takes -------------------------------------------------------------------------------------

# Different recordings of one song or one scene. They must share a split.
SAME = ("eminem", "feel-the-magic", "las-ketchup", "paint-it-black", "spice-girls", "thriller", "we-will-rock-you",
        "lion-king", "of-the-caribbean|of-caribbean", "birthday|anniversaire", "pirates-song", "attention-?\\d?$",
        "wake-m", "looking-", "etourdi", "pirate-arr", "breathing", "head-down", "toc-toc", "-nod", "happyandyouknowit")
MUSIC = ("anne-charlotte-moves", "comptines-fr", "--music", "pollen-dance", "reachy-songs", "digital-love-dance",
         "happy-dance", "marionette-moves", "dances-library")
SONGS = "pirates-song|freezedance|happyandyouknowit"  # danced to music, in a library of other things
DANCE_BPM = 114  # the dances library is drawn on this grid and has no audio
MADE_BY_A_MODEL = ("motion-synth", "massive-motion", "generated-moves")


@dataclass
class Take:
    library: str
    name: str
    description: str
    licence: str
    x: np.ndarray  # (T, 9) at 50 Hz in FIELDS order, absolute
    holes: list  # (start, end, visible jump) where movement was lost
    heard: dict | None = None
    offset: float = 0.  # seconds from the audio file's clock to the movement's
    offset_z: float = 0.  # strength of the evidence for that offset, about standard deviations

    @property
    def id(self):
        return f"{self.library.replace('--', '/')}/{self.name}"

    @property
    def short(self):
        return f"{self.library.split('--')[1]}/{self.name[:32]}"

    @property
    def musical(self):
        return self.meaning is None and (any(m in self.library for m in MUSIC) or bool(re.search(SONGS, self.name)))

    @property
    def meaning(self):
        """What CUTS takes from it: (skill, moods, its first sign, gain, spans)."""
        return next((v for k, v in WANTED.items() if f"/{self.id}".endswith("/" + k)), None)

    @property
    def split(self):
        for pattern in SAME:
            if re.search(pattern, self.name):
                return split_of("motion:" + pattern)
        return split_of("motion:" + self.id)

    @cached_property
    def path(self):
        return PchipInterpolator(np.arange(len(self.x)) / HZ, self.x)

    @cached_property
    def grid(self):
        """Beat times on the audio clock, with the tracker's 12 ms steps averaged away."""
        b, i = np.array(self.heard["beats"]), np.arange(len(self.heard["beats"]))
        near = [slice(max(0, j - 4), j + 5) for j in i]
        fit = np.array([np.polyval(np.polyfit(i[s] - j, b[s], 1), 0) for j, s in zip(i, near, strict=True)])
        return np.where(abs(fit - b) < .03, fit, b)


def steady(t, v):
    """Even 50 Hz rows from uneven browser timestamps, and the stretches where movement was lost.

    The timestamps are honest but bunch up: a stalled page sends several rows at once, and a pose
    that has not refreshed is sent again. Keep the newest row of a bunch and the first of a repeat.
    """
    newest = np.r_[np.diff(t) > .005, True]
    t, v = t[newest], v[newest]
    fresh = np.r_[True, abs(np.diff(v, axis=0)).max(1) > 1e-9]
    since = t - np.maximum.accumulate(np.where(fresh, t, -1.))
    held = (since > .1) & np.r_[fresh[1:], True]  # the last row of a real hold
    t, v = t[fresh | held], v[fresh | held]
    jump = (abs(np.diff(v, axis=0)) * SEEN).max(1)
    lost = np.flatnonzero((np.diff(t) > .15) & (jump > 8) & ~held[fresh | held][1:])
    grid = np.arange(int((t[-1] - t[0]) * HZ) + 1) / HZ
    x = PchipInterpolator(t - t[0], v)(grid)
    return savgol_filter(x, SMOOTH, 3, axis=0, mode="nearest"), [(t[i] - t[0], t[i + 1] - t[0], jump[i]) for i in lost]


def read(path, licence):
    """One recording, or the reason it cannot be used."""
    data = json.loads(path.read_text())
    frames = data.get("set_target_data") or []
    if len(frames) < 40 or len(frames) != len(data["time"]):
        return "no movement recorded"
    head = np.array([f["head"] for f in frames], float)
    turn = head[:, :3, :3]
    if not np.isfinite(head).all() or abs(np.linalg.det(turn) - 1).max() > .01:
        return "broken head pose"
    angles = np.unwrap(Rotation.from_matrix(turn).as_euler("xyz"), axis=0)
    joints = np.array([[f["body_yaw"], *f["antennas"]] for f in frames], float)
    x, holes = steady(np.array(data["time"], float), np.c_[np.degrees(np.c_[angles, joints]), head[:, :3, 3]])
    # The folded, sleeping pose belongs to the writer's own trajectories, so treat it as missing.
    asleep = (x[:, 1] > 15) & (x[:, 8] < -.033)
    if (~asleep).sum() < HZ:
        return "asleep throughout"
    edges = np.flatnonzero(np.diff(np.r_[0, asleep, 0])) / HZ
    return Take(path.parts[-2 if path.parts[-2] != "data" else -3], path.stem, data.get("description") or "", licence,
                x, [*holes, *((a, b, math.inf) for a, b in zip(edges[::2], edges[1::2], strict=True))])


def load(moves, heard):
    """Every take that CUTS names or that is danced to a beat, once, and why the others were dropped."""
    takes, seen, dropped = [], defaultdict(list), []
    for path in sorted(moves.rglob("*.json"), key=lambda p: ("pollen-robotics" not in str(p), str(p))):
        key = str(path.relative_to(moves).with_suffix(""))
        library = key.split("/")[0]
        if any(part.startswith(".") for part in path.relative_to(moves).parts):
            continue
        card = (moves / library / "README.md").read_text()
        licence = re.search(r"^license:\s*(\S+)", card, re.M)
        if not licence or any(m in library for m in MADE_BY_A_MODEL):
            dropped.append((key, "made by a model" if licence else "no licence"))
            continue
        take = read(path, {"apache-2.0": "Apache-2.0"}.get(licence[1], licence[1]))
        if isinstance(take, str):
            dropped.append((key, take))
            continue
        if twin := next((t for t in seen[take.name] if same(t, take)), None):
            dropped.append((key, f"same recording as {twin.id}"))
            continue
        seen[take.name].append(take)
        if "dances-library" in library and take.meaning is None:
            n = int(len(take.x) / HZ * DANCE_BPM / 60) + 1
            take.heard = dict(beats=(np.arange(n) * 60 / DANCE_BPM).tolist(), down=list(range(0, n, 2)), meter=4, steady=1.)
        elif take.musical and (h := heard.get(key)) and h["steady"] >= .75:
            take.heard = h
        if take.heard or take.meaning:
            takes.append(take)
        else:
            dropped.append((key, "no beat" if take.musical else "no use for it"))
    return takes, dropped


def same(a, b):
    """Whether two takes of one name are one recording, uploaded again or smoothed."""
    n = min(len(a.x), len(b.x))
    return abs(len(a.x) - len(b.x)) < .3 * HZ and np.median(abs(a.x[:n] - b.x[:n]) * SEEN) < 1.5


# ----- strokes and the audio clock ---------------------------------------------------------------


def strokes(x):
    """(row, size) where a visible stroke lands: the speed dips after a peak."""
    speed = gaussian_filter1d(np.sqrt(((np.gradient(x, axis=0) * HZ * SEEN) ** 2).sum(1)), 1.5)
    low, _ = find_peaks(-speed, distance=6)
    high, _ = find_peaks(np.r_[0, speed], distance=6)
    high -= 1
    out = [(i, speed[high[high < i][-1]] - speed[i]) for i in low if (high < i).any()]
    return np.array(out).reshape(-1, 2), speed


def on_beat(y, seconds, tempo, first):
    """(how plainly a repeated phrase marks the beat, how many seconds after it the strokes land, their axis).

    The dancer's clock is known to about 50 ms and everyone leads or drags. One shift for the whole
    phrase puts its strokes on the beat and leaves the dance itself alone.
    """
    rounds = math.ceil(8 / seconds) + 1
    t = np.arange(int(rounds * seconds * HZ)) / HZ
    rows = np.stack([np.interp(t % seconds, np.arange(len(y)) / HZ, x) for x in y.T], 1)
    axis, hits = accents(Reading(rows + REST), int(seconds * HZ), len(rows))
    beats = (hits - first) * tempo / 60
    if len(hits) < 4:
        return 0., 0., ""
    turn = np.exp(2j * np.pi * beats).mean()
    often = len(hits) / ((rounds - 1) * seconds * tempo / 60)  # a stroke every second beat is still plain
    clear = abs(turn) * min(1., 2 * often)
    return float(clear), float(np.angle(turn) / (2 * np.pi) * 60 / tempo) if clear > .5 else 0., AXES[axis]


LAGS = np.arange(-.15, .5, .01)  # seconds the movement may trail its audio file


def align(takes):
    """Set each take's audio-to-motion offset, sharing evidence between takes of one recording session.

    One song cannot tell an offset from the same offset plus half a beat. Songs of different tempo
    recorded with the same set-up can. When one take still differs from its session, half of that is
    taken as delay and half as the dancer leading or trailing. Within a take nothing is moved.
    """
    sessions = defaultdict(list)
    for take in takes:
        if not take.heard or take.licence == "original" or "dances-library" in take.library:
            continue
        hits, _ = strokes(take.x)
        t = hits[:, 0] / HZ
        w = np.minimum(hits[:, 1], np.percentile(hits[:, 1], 80))
        beat = [np.interp(t - lag, take.grid, np.arange(len(take.grid)), np.nan, np.nan) for lag in LAGS]
        pull = sum(k * np.nansum(w * np.cos(2 * np.pi * h * np.array(beat)), 1) for h, k in ((1, .5), (2, 1.), (4, .3)))
        z = pull / math.sqrt((w**2).sum() * (.25 + 1 + .09) / 2)
        day = re.search(r"20\d\d-?\d\d-?\d\d", take.description)
        sessions[take.library, day and day[0].replace("-", "")].append((take, z))
    prior = -((LAGS - .17) / .12) ** 2 / 2  # speaker and network delay, before any evidence
    for members in sessions.values():
        # Neighbouring strokes repeat each other, so count about one in three as independent.
        belief = [np.maximum(z, 0) ** 2 / 6 for _, z in members]
        centre = LAGS[(prior + sum(gaussian_filter1d(b, 3) for b in belief)).argmax()]
        for (take, z), b in zip(members, belief, strict=True):
            best = int((b - ((LAGS - centre) / .04) ** 2 / 2).argmax())
            take.offset = float(centre + LAGS[best]) / 2
            take.offset_z = float(z[best])


# ----- which part of which recording shows what --------------------------------------------------

# The axes that make each gesture. They are the last to give way when the body runs out of room. Those drawn with the whole
# body give way as a whole.
OWN = {skill: axes for axes, skills in {
    "roll pitch yaw body x y z": "startle flinch laugh giggle greet perk_up proud shy peek forgive grumble sneeze take_bow farewell lean_back think double_take relief",
    "pitch z": "nod agree_big",
    "pitch": "bow sulk doze yawn awe headbang",
    "yaw body": "shake side_eye",
    "roll": "tilt copy_head daydream sway",
    "roll pitch": "droop",
    "roll yaw body": "wiggle",
    "roll yaw pitch": "doubt",
    "right left": "look glance follow scan ear_perk ear_flick copy_rhythm antenna_dance check_in wait_turn applaud",
    "roll x": "inspect",
    "x z roll": "lean_in",
    "roll pitch right left": "wake_start listen caught",
    "z pitch": "recover",
    "z pitch roll": "bounce",
    "z right left": "hiccup shiver",
}.items() for skill in skills.split()}
# In these a recording ends in the pose that is the point of it. All others come back to where they began.
HELD = frozenset("tilt inspect lean_in side_eye perk_up droop sulk shy think proud awe look bounce copy_head".split())

# Every recording means one thing and serves one skill, however many cuts it gives. Seconds are the recording's own, and
# without any the cut runs from the first stir until it settles. ^ measures from the awake pose, for a take whose ears
# or chin are already down. + takes on the posture of its first mood, for a take in which the ears had no part. *1.8 makes
# small strokes that much larger, so that they outlive the servo's friction. Slow songs are cut by phrase.
# Left out because nothing of them outlives it: yes1 understanding2 laughing1 no_excited1 grateful1 success2 rage1 loving1
# marvel-jesus voldemort no1 no-way. Left out because from the front they show something else: contempt1 jump4 relief1
# uncomfortable1. Left out because after the servo a machine reader took them for something else: confused1 enthusiastic2 fly3
# hello impatient1 impatient2 indifferent1 irritated1 looking-left looking-right no surprised1 thoughtful1 welcoming2
# whistling. Left out because blind viewers read something else in what our reach leaves of them (the hands that made them
# moved the head up to 38 mm, ours moves 24): sad in scared1 irritated2 yes_sad1 boredom2 exhausted1 tired1, sleep in lost1,
# tender in fear1 start-2, curious in welcoming1 bohemian-rhapsody titanic, suspicious in shy1, attention in proud2 ohoh
# frustrated1, nothing at all in sneezing. Their gestures are drawn, and other takes of them left out as well.
CUTS = """
nod | calm curious: nod-yes .35-1.55 1.5-2.75 2.6-3.85 3.85-5.05 5-6.25 6.2-7.45, slow-nod 0-1.35, nodding .2-.95
agree_big | delighted calm: double-nod*1.3 .45-1.5, helpful1, understanding1, pirate-quote
tilt | curious calm: incomprehensible2 .65-2, inquiring3 .62-2, take-20261129-212449 .45-1.25, take-20260325-214151 .05-2.3, take-20260325-214233 0-2.1, reacheese-2 .45-1.3
look | curious calm: raven
inspect | curious calm: discovering .35-3.6
scan | curious calm: curious1 .5-5.9
side_eye | suspicious playful: +side-eye 2.5-4.1
check_in | playful curious: inquiring1 .65-1.9, come1, calling-for-attention
lean_in | curious: inquiring2
listen | calm curious: attentive1 .1-4.2, attentive2
think | curious calm: thoughtful2, head-down-antennae-slow, head-down-antennae-think, head-down-antennae-wiggle
doubt | curious suspicious: displeased1, uncertain1
ear_flick | calm curious playful: cdeplanne/photobooth/move-1 .1-.9 1.15-1.9 2.2-2.95 3.3-3.98, cdeplanne/photobooth/move-2 .2-.7 .9-1.35 1.6-2.1 2.4-2.95
recover | playful calm: oops2 1.4-2.3, stumble_and_recover
bounce | delighted playful: enthusiastic1 .55-1.55
wiggle | delighted playful: shake7 .4-2.4, cheerful1, dance3
giggle | playful delighted: laughing2
laugh | delighted playful: pirate-laughter
proud | proud playful: looking-above .75-1.6
droop | sad: ^downcast1 .8-2.6, ^sad2 1.35-4.4, ^sad1 1.3-3.4, ^reachy-songs/yesterday 0-1.35 54-55.4
droop | tender sleepy: ^no_sad1 .5-1.9, ^lonely1 5.2-7.6
bow | tender sad: helpful2 .45-2.6
take_bow | proud playful: simon-says/bow
sulk | sulky sad: ^resigned1 1-3.2, go_away1
relief | calm tender: relief2
settle | tender calm: calming1, serenity1, chill
still | calm: breathing, steady-breathing
awe | delighted curious: ^amazed1 0-2.4
hiccup | playful startled shy: hiccup-full*1.5 2.05-6.9
doze | sleepy: boredom1, sleep1
daydream | tender: reachy-songs/the-lion-king 18.8-22.3 22.3-24.9 39.8-43 45.2-50.3
daydream | calm: pirate-wooden-ship-ambience 98.4-104 132.8-138.5
caught | shy playful: oops1 1-1.85
applaud | delighted playful proud: applause3 .8-6.9, applause2 .7-4.05
sway | tender calm: reachy-songs/pirate-of-caribbean 1.1-7.4 7.4-14.5 14.5-19.3 19.3-22.8 22.8-25.6, reachy-songs/harry-potter 6.1-9.95 22.3-26 29.6-33.8
copy_rhythm | playful delighted: happyandyouknowit0802-5 3 6.3 12.9 21.4 24.8 31.3, happyandyouknowit0802-6 3 6.3 12.9 21.4 24.8 31.3
"""
# A recorded song or dance likewise gives one kind of dancing, and is a groove unless it stands here.
DANCES = {name: skill for skill, names in dict(
    headbang="test-4 eagles-hotel-california paint-it-black michael-jackson-thriller-official-video-shortene simple_nod polyrhythm_combo",
    sway="happyandyouknowit re-veille-toi-on-danse-la-bande-shadi the-fratellis-whistle-for-the-choir freezedance4-1 "
         "mon-beau-sapin-roi-des-fore-ts head_tilt_roll uh_huh_tilt groovy_sway_and_roll pendulum_swing",
    antenna_dance="las-ketchup pirates-song side_to_side_sway chicken_peck side_peekaboo jackson_square yeah_nod",
).items() for name in names.split()}


def wanted():
    """{end of a recording's id: (skill, moods, its first sign, gain, [(from, to) or a single second])}"""
    out = {}
    for line in CUTS.strip().splitlines():
        head, _, takes = line.partition(":")
        skill, _, moods = head.partition("|")
        for take in takes.split(","):
            name, *spans = take.split()
            name, _, gain = name.lstrip("^+").partition("*")
            if name in out:
                raise ValueError(f"{name} would mean two things")
            out[name] = skill.strip(), tuple(moods.split()), take.strip()[0], float(gain or 1), [tuple(map(float, s.split("-"))) for s in spans]
    return out


WANTED = wanted()


def owned(skill):
    return np.isin(FIELDS, OWN.get(skill, "roll pitch").split())


def shares(x):
    """Part of the visible movement carried by each field."""
    seen = np.abs(np.diff(x, axis=0)).sum(0) * SEEN
    return dict(zip(FIELDS, seen / max(seen.sum(), 1e-9), strict=True))


def dancing(x, beats, strokes_per_beat):
    """The kinds of dancing a phrase plainly shows. Anything can be a groove."""
    s = shares(x)
    return {"groove"} | {name for name, fits in dict(
        antenna_dance=s["right"] + s["left"] > .5,
        headbang=s["pitch"] + s["z"] > .36 and s["pitch"] == max(s.values()) and strokes_per_beat >= .8,
        sway=s["roll"] + s["y"] + s["yaw"] + s["body"] > .55 and beats >= 2 and strokes_per_beat < 1.6).items() if fits}


# ----- clips -------------------------------------------------------------------------------------


HASTE = .88  # share of the engine's pace used at a middling tempo, which leaves something for a quick one


def strain(y):
    """(n, 9): how near each row is to the speed and the acceleration that the engine plays without making it smaller."""
    push = np.gradient(np.gradient(y, axis=0), axis=0) * HZ**2
    return np.maximum(abs(np.gradient(y, axis=0)) * HZ / (.9 * SPEED), np.sqrt(abs(push) / (CLIP * ACCEL)))


def within(x, timed):
    """The rows inside the writer's travel and speed. Music keeps its time and gives up size. Anything else keeps
    its size and takes longer over the moments that are too quick, and over no others."""
    y = x * np.minimum(1, .95 * (LIMIT - abs(REST)) / np.maximum(abs(x).max(0), 1e-9))
    if not timed:
        busy = strain(y).max(1) / HASTE
        slowest = 3 if (busy > 1).sum() < .9 * HZ else 1.7  # a snap may take its time, a whole passage would become another gesture
        slow = np.clip(gaussian_filter1d(maximum_filter1d(busy, 7), 3), 1, slowest)
        at = np.r_[0, np.cumsum((slow[1:] + slow[:-1]) / 2)]
        y = PchipInterpolator(np.arange(len(y)), y)(np.interp(np.r_[np.arange(int(at[-1]) + 1), at[-1]], at, np.arange(len(y))))
    return y * np.minimum(1, .95 * SPEED / HZ / np.maximum(abs(np.diff(y, axis=0)).max(0), 1e-9))


@dataclass
class Draft:
    id: str
    skill: str
    moods: tuple
    source: str
    licence: str
    split: str
    x: np.ndarray  # raw offsets at 50 Hz
    beats: int = 0
    tempo: float = 0.
    first_beat: float = 0.

    @property
    def seam(self):
        """The jump from its end back to its beginning, as a share of its size."""
        return (abs(self.y[-1] - self.y[0]) * SEEN).max() / max((np.ptp(self.y, axis=0) * SEEN).max(), 1)

    def store(self, rows):
        """Take the fitted rows as whole counts and measure everything from them."""
        self.counts = np.round(rows / STEP).astype(np.int32)
        self.y = self.counts * STEP
        self.seconds = self.beats * 60 / self.tempo if self.beats else (len(rows) - 1) / HZ
        self.stays = self.skill not in MUSICAL and ends_away(self.y)
        hits, speed = strokes(self.y)
        self.energy = float(np.sqrt((speed**2).mean()))
        self.slew = float((abs(np.diff(self.y, axis=0)).max(0) * HZ / SPEED).max())
        top = hits[:, 1].max(initial=1e-9)
        self.accents = [(round(i / HZ, 3), round(w / top, 2)) for i, w in hits if w > .25 * top and i / HZ <= self.seconds]
        return self

    def json(self, fit):
        size = np.ptp(self.y, axis=0) * SEEN
        slow = .7 if self.beats else .6
        top = max(.8 * self.slew, .5) if self.beats else strain(self.y).max() / 1.1  # any quicker and the engine would play it much smaller
        clear, late, lead = on_beat(self.y, self.seconds, self.tempo, self.first_beat) if self.beats else (0., 0., "")
        late = 0. if self.licence == "original" else late  # drawn on its beats
        return dict(id=self.id, skills=(self.skill,), moods=self.moods, source=self.source, licence=self.licence,
                    split=self.split, seconds=round(self.seconds, 4), beats=self.beats, tempo=round(self.tempo, 2),
                    first_beat=round(self.first_beat + late, 4), clear=round(clear, 2), lead=lead,
                    rate=(slow, round(min(1.6, max(1., 1 / top)), 2)), accents=self.accents,
                    axes=[f for f, s in zip(FIELDS, size, strict=True) if s > .3 * size.max(initial=0) > 0],
                    energy=round(self.energy, 1), slew=round(self.slew, 3), fit=fit, **dict(stays=True) if self.stays else {})


def lost(take, a, b, jump=0.):
    return any(p < b and q > a and size > jump for p, q, size in take.holes)


def bars(take):
    """Phrases of 1, 2, 4 and 8 beats (1, 3 and 6 in triple time) that start in the bar and can repeat.

    The cut slides up to a quarter beat to where the movement is slowest at both ends. The clip
    remembers where its beat falls, so the slide does not move the phrase against the music.
    """
    at = take.grid + take.offset
    skill = DANCES.get(take.name, "groove")
    moods = ("calm", "tender", "delighted") if skill == "sway" else ("delighted", "playful")
    down = set(take.heard["down"])
    _, speed = strokes(take.x)
    clock = np.arange(len(at))
    end = (len(take.x) - 1) / HZ
    out = []
    for beats in (1, 2, 4, 8) if take.heard["meter"] == 4 else (1, 3, 6):
        found = []
        for i in range(len(at) - beats):
            if beats > 2 and i not in down or beats == 2 and i not in down and i - 2 not in down:
                continue
            span = np.diff(at[i:i + beats + 1])
            if abs(span / span.mean() - 1).max() > .08:
                continue
            slides = np.arange(-.25, .26, .05)
            a, b = (np.interp(i + slides + k, clock, at) for k in (0, beats))
            cut = np.interp(a, np.arange(len(speed)) / HZ, speed) + np.interp(b, np.arange(len(speed)) / HZ, speed)
            fits = (i + slides >= 0) & (i + beats + slides <= clock[-1]) & (a >= 0) & (b <= end)
            j = int(np.where(fits, cut + 20 * abs(slides), np.inf).argmin())
            if not fits[j] or lost(take, a[j], b[j]):
                continue
            seconds = b[j] - a[j]
            rows = np.arange(math.ceil(seconds * HZ) + 1) / HZ
            beat = i + slides[j] + rows * beats / seconds
            x = take.path(np.interp(beat, clock, at))
            x = x - (x.max(0) + x.min(0)) / 2  # the gaze layer decides where Loopy faces
            draft = Draft(f"{take.short}@{i}/{beats}", skill, moods, take.id, take.licence, take.split, x,
                          beats, 60 * beats / seconds, float(-slides[j] * seconds / beats)).store(within(x, True))
            seam = draft.seam
            if beats < 3 and seam > .6 or skill not in dancing(draft.y, beats, len(draft.accents) / beats):
                continue  # half a swing cannot repeat
            kept = (np.ptp(draft.y, axis=0) * SEEN).sum() / max((np.ptp(x, axis=0) * SEEN).sum(), 1e-9)
            worth = draft.energy * kept**.5 * (1 - .5 * min(seam, 1)) / (1 + cut[j] / (2 * draft.energy + 1))
            found.append((i, worth, draft))
        keep = {1: 4, 2: 6, 3: 6, 4: 8, 6: 6, 8: 6}[beats] // (1 if take.offset_z >= 1 or not take.offset else 2)
        taken = []
        for i, _, d in sorted(found, key=lambda r: -r[1]):
            if len(taken) < keep and d.energy > 12 and all(abs(i - k) >= beats for k in taken):
                taken.append(i)
                out.append(d)
    return out


RISE_FIRST, SINK = .011, .015  # metres the neck comes up before a nod, and goes down again with the chin
RISE_S, LEAD_S = .3, .26  # the chin starts down just before the neck is all the way up


def nodding(x):
    """From the front a degree of chin moves the eyes by one pixel and a millimetre of neck by 1.2, and a chin alone hardly
    shows. So the neck comes up first, and height and chin go down together, as often as the chin does."""
    y = np.r_[np.repeat(x[:1], round(LEAD_S * HZ), axis=0), x]
    t = np.arange(len(y)) / HZ
    up, down = np.clip(t / RISE_S, 0, 1), np.clip((t[-1] - t) / .4, 0, 1)
    y[:, 8] = RISE_FIRST * up**2 * (3 - 2 * up) * down**2 * (3 - 2 * down) - SINK * np.maximum(y[:, 1], 0) / y[:, 1].max()
    return y


DRIFT = .3  # to a slow song the hand carried the head up to 9 cm about, and what is left of that would cost the tilt its room


def run_out(y):
    """Let the last movement run out over 0.3 s."""
    v = y[-1] - y[-2]
    if (abs(v) * HZ * SEEN).max() <= 3:
        return y
    u = np.arange(1, 16)[:, None] / 15
    return np.r_[y, y[-1] + v * 5 * (1 - (1 - u) ** 3)]


def ends_away(y):
    return bool((abs(y[-1]) * SEEN).max() > 3)


def gestures(take):
    """The cuts of a recording that show its one meaning, as offsets from the pose Loopy will be in."""
    skill, moods, sign, gain, spans = take.meaning
    if skill == "copy_rhythm":
        return [claps(take, k, at, moods) for k, (at,) in enumerate(spans)]
    if not spans:
        _, speed = strokes(take.x)
        moving = np.flatnonzero(speed > max(5, .1 * speed.max())) / HZ
        spans = [(max(0., moving[0] - .1), min(moving[-1] + .16, moving[0] + 7))]
    out = []
    for k, (start, stop) in enumerate(spans):
        rows = take.x[round(start * HZ):round(stop * HZ) + 1]
        if skill == "applaud":  # the ears rested between claps, which made it far too slow
            quick = maximum_filter1d(abs(np.gradient(rows[:, 4])) + abs(np.gradient(rows[:, 5])), 5) > .8
            rows = gaussian_filter1d(rows[quick], 1.5, axis=0)
        y = rows - rows[0]
        if sign == "^":  # where it faces and stands does not matter, how it holds its head and ears does
            y[:, [0, 1, 4, 5, 8]] = (rows - REST)[:, [0, 1, 4, 5, 8]]
        if "reachy-songs" in take.library:
            y[:, 6:] *= DRIFT
        if skill in SCRIPTS:
            y[:, 1:4] = 0  # the gaze owns these
        if skill == "shake":  # to both sides alike, whichever way the head was turned
            y[:, 2:4] -= (y[:, 2:4].max(0) + y[:, 2:4].min(0)) / 2
        y = run_out(y) if skill in HELD else y - np.linspace(0, 1, len(y))[:, None] * y[-1]
        if skill == "sway":  # round and round, about the middle
            y -= (y.max(0) + y.min(0)) / 2
        elif sign != "^":
            y *= np.clip(np.arange(len(y)) / 8, 0, 1)[:, None] ** 2
        y = y * np.where(owned(skill), gain, 1)
        y = nodding(y) if skill in NODS else y
        out.append(Draft(f"{take.short}={k}", skill, moods, take.id, take.licence, take.split, tinted(y, moods[0]) if sign == "+" else y))
    return out


def claps(take, k, at, moods):
    """Two claps of the ears and the two beats of rest after them, with the first clap on the beat."""
    near = np.arange(round((at - .5) * HZ), round((at + 1.3) * HZ))
    apart = take.x[near, 5] - take.x[near, 4]
    hits, _ = find_peaks(-gaussian_filter1d(apart, 1.5), distance=12, prominence=15)
    first, second = near[np.sort(hits[np.argsort(apart[hits])[:2]])] / HZ
    beat, lead = second - first, .5
    x = take.path(first + beat * np.arange(-lead, 4 - lead + 1e-6, 1 / (beat * HZ)))
    x = (x - x[0] - np.linspace(0, 1, len(x))[:, None] * (x[-1] - x[0])) * np.isin(FIELDS, ("pitch", "right", "left"))
    return Draft(f"{take.short}={k}", "copy_rhythm", moods, take.id, take.licence, take.split, x, 4, 60 / beat, lead * beat)


# ----- authored clips ----------------------------------------------------------------------------

def shiver(begin, end, rest, by=7, gap=.12):
    """Keys of an ear that trembles where it is held, and is still in the end."""
    return *(v for i in range(round((end - begin) / gap)) for v in (begin + gap * i, rest - by * (i % 2))), end, rest, end + .1, rest


# Seconds and values in turn, from zero at zero. ``ears`` moves both; ``right`` and ``left`` move one. An ear
# stands at 10 degrees when awake: 80 more lay it flat and 100 more let it hang. Millimetres for x, y, z.
# Musical ones are written in beats. The engine plays a gesture to either side. One that ends away from zero stays there.
# Everything is drawn large and with its defining stroke first: a size is that stroke made smaller, never another one.
# At the height of a face the chin has room to drop but hardly any to rise, so what goes up goes up with the neck and ears.
# A start is a duck: the chin goes in, the head sinks between the shoulders, the ears fly out and snap up again. Then it does
# not move, but for the tips of its ears, which shiver. Upwards it was proud, with the ears left out it was sad, and slower
# shivers were laughter. The reflex has the same shape and plays the beginning of it.
START = dict(pitch=(.05, 0, .3, 9), z=(.12, 0, .44, -8), ears=(.26, 66, *shiver(.66, 2.0, -12)))
AUTHORED = {
    # The gaze owns yaw, pitch and torso in these, so ears, neck and cocked head must tell them apart.
    "look": [dict(ears=(.16, 34, .46, -10, 1.1, -10, 1.5, 0), z=(.36, 8, 1.1, 8, 1.6, 0))],
    "glance": [dict(right=(.2, 52, .32, 52, .6, 0), roll=(.3, 9, .8, 9, 1.2, 0))],
    "follow": [dict(ears=(.4, 46, 1.8, 40, 2.3, 0), x=(.45, 10, 1.8, 10, 2.3, 0))],
    "scan": [dict(right=(.35, 0, .7, 52, 1.2, 46, 1.7, 0), left=(1.4, 0, 1.8, 52, 2.6, 46, 3.1, 0), roll=(.2, 0, .8, 9, 1.2, 9, 2.0, -9, 2.6, -9, 3.3, 0), x=(.6, 8, 2.6, 8, 3.3, 0))],
    # The gaze looks, looks away and looks again. That second time everything stands up, and the head goes over.
    "double_take": [dict(ears=(1.25, 0, 1.5, 56, 1.75, 56, 2.2, -4), z=(1.25, 0, 1.55, 12), roll=(1.7, 0, 2.3, 17), pitch=(1.7, 0, 2.3, 3), x=(1.7, 0, 2.3, 4))],
    "check_in": [dict(ears=(.22, 48, .46, 0, .7, 48, .96, 0, 1.6, 0), z=(.4, 9, 1.2, 9, 1.7, 0), x=(.4, 11, 1.2, 11, 1.7, 0))],
    "inspect": [dict(left=(.34, 54, .9, 54, 1.2, 0), right=(.9, 0, 1.25, 54), roll=(.05, 0, .5, 13, .9, 13, 1.5, -13), x=(.1, 0, .55, 10, 1.8, 10))],

    # One plain nod and one plain shake: what somebody who counts them expects to see. The first nod is short enough to be done
    # twice, and by itself it is a curt one.
    "nod": [dict(pitch=(.4, 19, .8, -2.5), z=(.4, -5, .8, 4), x=(.4, -9, .8, 0), ears=(.4, 14, .8, -4), moods="sulky"),
            dict(pitch=(.14, -4, .6, 18, 1.04, -2, 1.3, 0), ears=(.28, 14, .7, -8, 1.2, 0)),
            dict(pitch=(.12, -3, .62, 20, .76, 20, 1.3, 0), ears=(.3, 18, .75, -8, 1.3, 0))],
    "shake": [dict(yaw=(.38, 18, 1.0, -20, 1.6, 18, 2.05, 0), body=(.42, 7, 1.05, -8, 1.65, 7, 2.15, 0), ears=(.3, -10, 1.6, -10, 2.05, 0)),
              dict(yaw=(.38, 17, .98, -19, 1.56, 18, 2.1, -12, 2.5, 0), body=(.42, 7, 1.05, -8, 1.65, 7, 2.5, 0))],
    "agree_big": [dict(pitch=(.14, -5, .6, 17, 1.06, -5, 1.52, 17, 2.0, 0), ears=(.28, 40, .66, 0, 1.06, 40, 1.5, 0, 1.9, 0))],
    "tilt": [dict(left=(.34, 50), right=(.2, 0, .6, -8), roll=(.05, 0, .52, 17), x=(.1, 0, .6, 5, 1.2, 5)),
            dict(left=(.4, 0, .75, 48), roll=(.05, 0, .5, 18, .8, 14, 1.1, 16, 1.3, 16))],
    "lean_in": [dict(x=(.05, 0, .55, 12), z=(.1, 0, .55, 8), left=(.34, 46), right=(.1, 0, .44, 46), roll=(.3, 0, .8, 6, 1.4, 6)),
               # Sorry, what was that? One ear is turned to whoever trailed off, and cupped twice. It waits there.
               dict(x=(.05, 0, .6, 12), z=(.1, 0, .6, 7), yaw=(.05, 0, .7, 19), body=(.1, 0, .8, 5), roll=(.1, 0, .75, -11), right=(.4, 72, .75, 46, 1.1, 76, 1.8, 76), left=(.3, -6, 1.8, -6), moods="calm"),
               # Concern comes closer and stays up, with the head on one side. Only sadness of its own sinks.
               dict(x=(.1, 0, .9, 12), z=(.1, 0, .8, 9), roll=(.1, 0, 1.0, 16, 1.7, 16), left=(.7, 28), right=(.3, 0, 1.0, 50), moods="tender sad")],
    # Back it goes with the chin in and the shoulder turned, and one ear lies flat while the other stands: I do not know about you.
    "lean_back": [dict(pitch=(.05, 0, .8, 17), yaw=(.05, 0, 1.0, 16), body=(.05, 0, .9, 20), right=(.1, 0, .6, 84), left=(.5, 0, .9, -12))],
    # One ear stays with the voice, the other comes and goes with what is said, and the head changes sides once.
    "listen": [dict(right=(.35, 40, 4.6, 40), left=(.4, 10, 1.3, 10, 1.6, 46, 2.5, 46, 2.8, 8, 4.0, 8, 4.3, 40, 4.6, 40), roll=(.1, 0, .7, 11, 2.3, 11, 3.0, -8, 4.6, -8), pitch=(1.3, 0, 1.65, 8, 2.0, 0, 3.5, 0, 3.85, 8, 4.2, 0), z=(.1, 0, .5, 6, 4.6, 6)),
              # To somebody sad it lays its head over, stays with the face, and nods very softly now and then.
              dict(ears=(.1, 0, .9, 42), roll=(.05, 0, .9, 13), z=(.1, 0, 1.0, 7), pitch=(.1, 0, .9, 5, 1.4, 5, 1.8, 12, 2.3, 4, 2.9, 4, 3.3, 11, 3.8, 4), moods="tender sad")],
    # Far away: the head drifts from one side to the other, so slowly that nothing seems to move it. Quicker it was a dance, and
    # to one side and back it was a question.
    "daydream": [dict(roll=(.2, 0, 2.0, 10, 4.9, -10, 6.8, 0), z=(.2, 0, 2.2, 4, 6.8, 0), ears=(.4, 0, 2.4, 16, 5.0, 10, 6.8, 0))],
    # Thinking looks up into one corner and drifts across to the other. An ear that goes round and round is a wave to whoever sees it.
    "think": [dict(yaw=(.05, 0, .9, 26, 1.7, 26, 3.4, -20, 4.2, -20), body=(.1, 0, 1.0, 24, 1.7, 24, 3.5, -20), z=(.05, 0, .8, 12), pitch=(.05, 0, .8, -5), roll=(.4, 0, 1.4, 5, 1.9, 5, 3.4, -7), ears=(.1, 0, .9, 16))],
    # Doubt weighs it up from side to side, chin low, and does not come down on either.
    "doubt": [dict(roll=(.05, 0, .5, 13, .8, 13, 1.4, -10, 1.7, -10, 2.2, 0), yaw=(.05, 0, .6, 6, 1.5, 6, 2.1, 15), body=(.1, 0, 2.0, 9), pitch=(.1, 0, .5, 10), x=(.1, 0, .6, -9), right=(.05, 0, .5, 88), left=(.3, 0, .7, -8))],

    # Ears only: something was heard, and the head is not told yet.
    "ear_perk": [dict(left=(.2, 54, .34, 38, .5, 56, 1.3, 56), right=(.3, 0, .6, -10, 1.3, -10), x=(.35, 0, .8, 8, 1.3, 8)),
                 # Both lift with the neck: go on, I am here. It shows best from ``listen``, which holds them out.
                 dict(ears=(.2, 30, .52, -20, 1.4, -20), z=(.1, 0, .5, 9, 1.4, 9), roll=(.2, 0, .7, 7, 1.4, 7), moods="calm tender"),
                 dict(ears=(.32, 66, .62, -14, 1.2, -14), z=(.08, 0, .38, 12, 1.2, 12), moods="startled")],
    # It is cold, or something is coming. The head goes in between the shoulders and the ears stand stiff and close: with ears that hang it was
    # sad. That they shiver there is left to the engine, which does so quicker than a clip may be.
    "shiver": [dict(z=(.05, 0, .36, -9, 2.2, -9), pitch=(.05, 0, .36, 8, 2.2, 8), ears=(.2, 58, .42, -16, 2.2, -16)),
               dict(z=(.05, 0, .4, -5, 2.2, -5), x=(.05, 0, .4, -8, 2.2, -8), roll=(.1, 0, .5, 7, 2.2, 7), ears=(.34, -16, 2.2, -16), moods="suspicious curious")],
    "startle": [START],
    "flinch": [START],  # the rules ask for a smaller one. Drawn smaller or to one side it was listening
    "recover": [dict(roll=(.24, 12, .7, -9, 1.0, 6, 1.25, 0), ears=(.16, -14, .5, 34, .9, 0), pitch=(.36, 10, .9, -4, 1.4, 0), z=(.5, 0, .95, 9, 1.5, 0))],
    # Down behind its own shell with the ears flat, and up again on one side.
    "peek": [dict(pitch=(.05, 0, .4, 22, 1.0, 22, 1.5, 3), z=(.05, 0, .4, -4, 1.0, -4, 1.5, 4), ears=(.05, 0, .4, 82, 1.0, 82, 1.45, 0), y=(1.0, 0, 1.5, 11), roll=(1.0, 0, 1.5, -13))],

    # Delight ducks, shoots up twice with the ears flapping, and stays up there with its head on one side.
    "perk_up": [dict(z=(.2, -6, .5, 12, .9, 4, 1.25, 12), pitch=(.2, 9, .5, -4, .9, 5, 1.25, -4), ears=(.2, 40, .5, -10, .75, 48, 1.0, -8, 1.25, 48, 1.5, 6), roll=(1.0, 0, 1.6, 10), moods="delighted curious playful"),
                dict(z=(.2, -7, .52, 12, .92, 0, 1.3, 12), pitch=(.2, 10, .52, 0, .92, 9, 1.3, 1), ears=(.2, 44, .52, -10, .78, 54, 1.04, -8, 1.3, 54, 1.6, 8), yaw=(.52, 0, .92, -10, 1.3, 0, 1.8, 9), body=(.52, 0, .95, -9, 1.35, 0, 1.8, 9),
                     roll=(1.1, 0, 1.7, 12), y=(1.1, 0, 1.7, 7), moods="delighted curious playful"),
                # In other moods it only comes to attention.
                dict(pitch=(.24, 9, .6, -7), z=(.24, 0, .58, 12), x=(.2, 0, .6, 10), ears=(.24, 38, .6, -14, 1.2, -14))],
    # Hopping to one side and the other, the ears out at the top of every spring. With the chin going down each time they were nods.
    "bounce": [dict(z=(.14, 5, .4, -4, .78, 12, 1.16, -4, 1.54, 12, 1.92, -4, 2.3, 11), pitch=(.14, -2, .4, 7, .78, -4, 1.16, 7, 1.54, -4, 1.92, 7, 2.3, -4), roll=(.4, 0, .78, 8, 1.16, 0, 1.54, -8, 1.92, 0, 2.3, 8),
                    ears=(.4, -8, .78, 52, 1.16, -8, 1.54, 52, 1.92, -8, 2.3, 48, 2.6, 20)),
               dict(z=(.14, 5, .4, -5, .8, 12, 1.2, -5, 1.6, 12, 2.0, -5, 2.4, 12), pitch=(.14, 0, .4, 9, .8, 2, 1.2, 9, 1.6, 2, 2.0, 9, 2.4, 2), roll=(.4, 0, .8, 9, 1.2, 0, 1.6, -9, 2.0, 0, 2.4, 9), y=(.4, 0, .8, 9, 1.2, 0, 1.6, -9, 2.0, 0, 2.4, 7),
                    yaw=(.4, 0, .8, 10, 1.2, 0, 1.6, -10, 2.0, 0, 2.4, 8), body=(.4, 0, .85, 9, 1.25, 0, 1.65, -9, 2.05, 0, 2.45, 8), ears=(.4, -8, .8, 54, 1.2, -8, 1.6, 54, 2.0, -8, 2.4, 50, 2.7, 22))],
    # Amusement held in: a fit of small quick hops, a breath, and it starts again. The second one hides its face.
    "giggle": [dict(z=(.05, 0, .3, 9, .5, 1, .7, 9, .9, 1, 1.1, 7, 1.3, 1, 1.75, 1, 1.95, 8, 2.15, 1, 2.35, 6, 2.55, 1), pitch=(.05, 0, .3, -3, .5, 5, .7, -3, .9, 5, 1.1, -2, 1.3, 5, 1.75, 6, 1.95, -2, 2.15, 5, 2.35, 0, 2.55, 5),
                    ears=(.05, 0, .3, 44, .5, 12, .7, 44, .9, 14, 1.1, 36, 1.3, 14, 1.75, 14, 1.95, 42, 2.15, 14, 2.35, 34, 2.55, 20)),
               dict(roll=(.05, 0, .4, 7), z=(.05, 0, .3, 6, .5, -2, .7, 6, .9, -2, 1.1, 5, 1.3, -2, 1.75, -2, 1.95, 6, 2.15, -2, 2.35, 4, 2.55, -2), pitch=(.05, 0, .3, 4, .5, 11, .7, 4, .9, 11, 1.1, 5, 1.3, 11, 1.75, 12, 1.95, 4, 2.15, 11, 2.35, 6, 2.55, 10),
                    ears=(.05, 0, .3, 50, .5, 16, .7, 50, .9, 18, 1.1, 42, 1.3, 18, 1.75, 18, 1.95, 48, 2.15, 18, 2.35, 38, 2.55, 26))],
    # Two fits of it, each hop smaller than the one before. An even beat would be a dance, and rolling from side to side as well.
    "laugh": [dict(z=(.05, 0, .3, 12, .54, 2, .78, 12, 1.02, 2, 1.26, 10, 1.5, 2, 1.74, 7, 1.98, 1, 2.3, 1, 2.6, 11, 2.84, 2, 3.08, 8, 3.3, 2), pitch=(.05, 0, .3, -6, .54, 5, .78, -6, 1.02, 5, 1.26, -4, 1.5, 4, 1.98, 4, 2.3, 4, 2.6, -6, 2.84, 4, 3.08, -2, 3.3, 3),
                   ears=(.05, 0, .3, 56, .54, 12, .78, 56, 1.02, 14, 1.26, 48, 1.5, 16, 1.74, 38, 1.98, 18, 2.3, 18, 2.6, 56, 2.84, 16, 3.08, 42, 3.3, 24))],
    # The whole of it swings: head, neck and body to one side and the other, with an ear up on each.
    "wiggle": [dict(roll=(.3, 11, .75, -11, 1.2, 11, 1.65, -11, 2.1, 10, 2.5, 5), yaw=(.3, -10, .75, 10, 1.2, -10, 1.65, 10, 2.1, -8, 2.5, 0), body=(.35, -9, .8, 9, 1.25, -9, 1.7, 9, 2.15, -7, 2.5, 0), y=(.3, 9, .75, -9, 1.2, 9, 1.65, -9, 2.1, 6, 2.5, 0),
                    pitch=(.3, 4, 2.1, 4, 2.5, 2), z=(.3, 8, .52, 11, .75, 7, .97, 11, 1.2, 7, 1.42, 11, 1.65, 7, 1.87, 11, 2.1, 7, 2.5, 9),
                    left=(.3, 56, .75, -6, 1.2, 56, 1.65, -6, 2.1, 50, 2.5, 24), right=(.3, -6, .75, 56, 1.2, -6, 1.65, 56, 2.1, 0, 2.5, 24))],
    # Chin up, chest out, ears wide like a pair of flags, and round it turns so that everybody can see. Ears that stand up listen.
    "proud": [dict(z=(.05, 0, .55, 12), pitch=(.1, 0, .6, -9), ears=(.15, 0, .7, 54), yaw=(.9, 0, 1.8, 22), body=(.9, 0, 1.9, 22)),
              dict(z=(.18, -4, .6, 12), pitch=(.18, 7, .65, -9), ears=(.18, -10, .7, 46), yaw=(.9, 0, 1.5, 16, 1.9, 16, 2.9, -18), body=(.9, 0, 1.6, 16, 1.9, 16, 3.0, -18))],

    # Sympathy sinks: the chin goes down slowly, one ear folds after the other, and there it stays.
    "droop": [dict(pitch=(.05, 0, .85, 20), roll=(.1, 0, 1.1, 13), left=(.05, 0, .65, 98), right=(.2, 0, .9, 94), moods="sad"),
              dict(pitch=(.1, 0, 1.0, 15), roll=(.05, 0, .95, 18), right=(.05, 0, .7, 94), left=(.3, 0, 1.0, 74), moods="tender sleepy")],
    # A bow goes down with both ears sweeping forward, waits, and comes up again.
    "bow": [dict(pitch=(.05, 0, .72, 22, 2.3, 22, 3.0, 0), ears=(.6, 66, 2.3, 66, 3.0, 0))],
    # From wherever they are the ears fall, the chin follows, and there it sits. The rules turn it away from whoever it was. After
    # a while one ear comes up to hear whether anybody noticed.
    "sulk": [dict(ears=(.05, 0, .55, 95, 1.6, 95), pitch=(.1, 0, .8, 18), z=(.1, 0, .8, -4)),
             dict(pitch=(.1, 0, .8, 17, 3.0, 17, 3.4, 11, 4.0, 11, 4.4, 17), z=(.1, 0, .8, -3), left=(.05, 0, .55, 95, 2.8, 95, 3.15, 36, 4.0, 36, 4.4, 95), right=(.05, 0, .6, 92))],
    # It leans over to them with soft ears and rocks a little there. Going far over to one side would be a question.
    "forgive": [dict(pitch=(.05, 0, .8, 8, 2.0, 5), roll=(.05, 0, 1.0, 8), ears=(.05, 0, .8, 40), z=(.05, 0, .9, 4), y=(.05, 0, .9, 8, 1.8, -7, 2.7, 8, 3.6, -4))],
    # A long breath in, and all of it out again until the head rests on one side. A quick one is a sneeze.
    "relief": [dict(z=(.05, 0, .8, 12, 1.2, 12, 2.6, -4, 3.4, 0), pitch=(.05, 0, .8, -5, 1.2, -5, 2.6, 13, 3.4, 5), ears=(.05, 0, .8, -10, 1.2, -10, 2.4, 52, 3.4, 40), roll=(1.6, 0, 2.7, 9, 3.6, 9))],
    # It turns its face away with the chin in and the ears drawn together, steals a look back, and hides again. Without the look
    # back it was sad, and one ear that flutters by itself is listening.
    "shy": [dict(pitch=(.05, 0, .9, 18, 1.9, 18, 2.35, 7, 2.9, 7, 3.2, 18), x=(.05, 0, .9, -8, 1.9, -8, 2.35, -3, 2.9, -3, 3.2, -8), yaw=(.05, 0, 1.1, 30, 1.9, 30, 2.4, 16, 2.9, 16, 3.3, 30),
                 body=(.05, 0, 1.2, 28), ears=(.1, 0, .9, -20, 1.9, -20, 2.3, 4, 2.9, 4, 3.2, -20))],
    # A gasp with the ears wide, and then up on its toes with the head on one side to see more of it.
    "awe": [dict(ears=(.05, 0, .35, 60, .9, 60, 1.7, -4), z=(.05, 0, .35, 12), x=(.9, 0, 1.8, 4), roll=(.9, 0, 1.8, 15), pitch=(.9, 0, 1.8, 2))],
    # Suspicion leans back and to one side for a long look, with one ear dropped and the other up like an eyebrow.
    "side_eye": [dict(roll=(.05, 0, .7, -14), pitch=(.05, 0, .7, 14), yaw=(.1, 0, .9, 12), body=(.1, 0, 1.0, 14), right=(.1, 0, .5, 92), left=(.5, 0, .9, -14))],

    # Hmph: nose in the air and away, ears flat, a word with every twitch of them. One look over the shoulder, and away again.
    "grumble": [dict(yaw=(.05, 0, .6, 36, 2.1, 36, 2.4, 20, 2.7, 20, 3.0, 37), body=(.05, 0, .95, 31), z=(.05, 0, .4, 9, 1.05, 2, 1.3, 9, 1.55, 2, 1.8, 9, 2.05, 2), pitch=(.05, 0, .4, -5, 1.05, 3, 1.3, -4, 1.55, 3, 1.8, -4, 2.05, 3),
                     ears=(.05, 0, .42, 94, .85, 94, 1.05, 74, 1.3, 94, 1.55, 74, 1.8, 94, 2.05, 80, 3.0, 94))],

    # Ah, aah, and the head goes all at once with the ears flying. Then it is shaken clear.
    "sneeze": [dict(z=(.22, 5, .36, 3, .6, 9, .74, 7, 1.0, 12, 1.2, 12, 1.5, -3, 1.9, 6, 2.4, 0), pitch=(.22, -3, .36, -1, .6, -6, .74, -4, 1.0, -9, 1.2, -9, 1.55, 20, 1.9, 0, 2.5, 0),
                    ears=(.22, 20, .36, 10, .6, 34, .74, 22, 1.0, 44, 1.2, 44, 1.52, 96, 1.9, -8, 2.3, 0), roll=(1.8, 0, 2.05, 9, 2.4, -8, 2.7, 0))],
    # Hic: the neck shoots up, the ears snap together, and it sinks back. Once more, and then it is ashamed of it.
    "hiccup": [dict(z=(.1, 0, .36, 10, .5, 10, .85, 0, 1.05, 0, 1.31, 10, 1.44, 10, 1.8, 0), ears=(.1, 22, .36, -26, .55, -26, .9, 28, 1.05, 28, 1.32, -26, 1.5, -26, 1.95, 72, 2.7, 72, 3.2, 0),
                    pitch=(.1, 4, .36, -4, .5, -4, .85, 6, 1.05, 6, 1.31, -4, 1.44, -4, 1.95, 16, 2.7, 16, 3.2, 0))],
    "caught": [dict(yaw=(.3, -13, .5, -13, .95, 4, 1.7, 4, 2.2, 0), ears=(.45, 0, .82, 70, 1.6, 66, 2.2, 0), z=(.45, 0, .8, 11, 1.5, 10, 2.0, 0), pitch=(1.3, 0, 1.7, 9, 2.3, 0))],
    # A long stretch that quivers at the top, and then everything goes slack to one side. The second one nods off for a moment.
    "yawn": [dict(z=(.1, 0, 1.3, 12, 2.1, 12, 2.7, 0), pitch=(.1, 0, 1.3, -10, 2.1, -10, 2.8, 17, 3.6, 17, 4.0, 8), ears=(.1, 0, 1.3, 70, 1.5, 62, 1.7, 72, 1.9, 62, 2.1, 72, 2.7, 60), roll=(2.4, 0, 3.0, 14, 3.6, 14, 4.0, 7)),
             dict(z=(.1, 0, .9, 12, 1.9, 12, 2.6, 0, 3.3, 0, 3.55, 9, 3.8, 9, 5.0, 0), pitch=(.1, 0, 1.4, -10, 1.9, -10, 2.7, 16, 3.2, 16, 3.5, -2, 3.7, -2, 5.0, 16), ears=(.1, 0, 1.4, 84, 1.9, 88, 2.4, 20, 3.2, 40, 3.5, 0, 3.8, 0, 5.0, 60),
                  roll=(2.3, 0, 2.9, 14, 3.2, 14, 3.5, 0, 3.7, 0, 5.0, 15))],
    "doze": [dict(pitch=(.1, 0, 1.3, 18, 1.9, 19, 2.3, -3, 2.7, -3, 4.2, 19), ears=(.1, 0, 1.3, 94, 1.9, 94, 2.25, -8, 2.7, -4, 4.2, 96), roll=(.3, 0, 1.4, 16, 1.9, 17, 2.3, 0, 2.8, 0, 4.2, 16))],
    # It plays from a sunken pose: up with a jolt, ears first, and then where am I?
    "wake_start": [dict(ears=(.36, 62, .7, -12, 1.8, -12, 2.4, 0), z=(.34, 12, 1.8, 11, 2.4, 0), pitch=(.3, -6, 1.8, -5, 2.3, 0), yaw=(.5, 0, .95, 21, 1.6, 21, 2.2, 0))],
    # Without anybody to copy it is the game itself: a cocked head shown to them, and once more.
    "copy_head": [dict(roll=(.05, 0, .5, 17, .75, 17, 1.2, 0, 1.4, 0, 1.85, 17, 2.1, 17, 2.6, 0), ears=(.5, 0, .7, 30, 1.2, 0, 1.85, 0, 2.05, 30, 2.6, 0))],
    # The tips meet above the head at 32 degrees in, and all of it hops along with every clap.
    "applaud": [dict(ears=(.28, 42, .64, -34, 1.0, 44, 1.36, -34, 1.72, 44, 2.08, -34, 2.5, 20), z=(.28, 0, .64, 12, 1.0, -3, 1.36, 12, 1.72, -3, 2.08, 12, 2.5, 5), pitch=(.28, 6, .64, -4, 1.0, 6, 1.36, -4, 1.72, 6, 2.08, -4, 2.5, 0),
                     roll=(.28, 0, 1.0, 9, 1.72, -9, 2.4, 6), body=(.28, 0, 1.0, 8, 1.72, -8, 2.5, 0), yaw=(.28, 0, 1.0, 8, 1.72, -8, 2.5, 0))],
    "wait_turn": [dict(x=(.05, 0, .45, 10, 2.4, 10, 3.0, 0), right=(.3, 40, .6, 4, 1.4, 4, 1.7, 40, 2.0, 4, 3.0, 0), left=(.65, 0, .95, 40, 1.25, 4, 2.0, 4, 2.3, 40, 2.6, 4, 3.0, 0))],
    # Up, a deep bow, up again, and a wave to the gallery. Without the wave it is a nod.
    "take_bow": [dict(z=(.05, 0, .4, 12, .6, 12, 1.1, -3, 1.6, -3, 2.1, 12), pitch=(.05, 0, .4, -7, .6, -7, 1.2, 23, 1.6, 23, 2.2, -8),
                      right=(.4, -12, .6, -12, 1.2, 74, 1.6, 74, 2.1, 10, 2.45, 66, 2.8, 10, 3.15, 66, 3.5, 40), left=(.4, -12, .6, -12, 1.2, 74, 1.6, 74, 2.1, 10, 3.15, 10, 3.5, 40))],
    # Up, the head a little to one side, and one ear waves three times. A shy one ducks first, and then waves twice from down there.
    "greet": [dict(z=(.05, 0, .4, 11), roll=(.05, 0, .6, 8), right=(.35, 66, .72, 4, 1.09, 66, 1.46, 4, 1.83, 66, 2.25, 6), left=(.3, -10)),
              dict(z=(.05, 0, .35, 11, .72, 3, 1.09, 11, 1.46, 3, 1.83, 11), roll=(.05, 0, .6, 11), left=(.35, 70, .72, 0, 1.09, 70, 1.46, 0, 1.83, 70, 2.25, 4), right=(.3, -10), pitch=(1.8, 0, 2.15, 9, 2.5, 0)),
              dict(pitch=(.05, 0, .6, 20, 1.0, 20, 1.5, 11, 2.9, 11, 3.4, 17), roll=(.05, 0, .7, 9), yaw=(.05, 0, .7, 15), body=(.05, 0, .8, 15), left=(.1, 0, .6, 58, 1.0, 58, 1.4, 27),
                   right=(.1, 0, .6, 72, 1.0, 72, 1.4, 27, 1.75, 83, 2.1, 27, 2.45, 83, 2.8, 31, 3.3, 62), moods="shy")],
    # A slow wave with one ear, and a small bow at the end of it.
    "farewell": [dict(z=(.05, 0, .5, 10), right=(.45, 66, .9, 6, 1.35, 66, 1.8, 6, 2.25, 66, 2.8, 10), left=(.4, -8), roll=(.1, 0, .8, 8), pitch=(2.4, 0, 2.9, 12, 3.4, 4))],
    "hold": [dict(ears=(1.0, 0))],
    "settle": [dict(z=(.8, 2, 1.8, 0), pitch=(.7, -2, 1.7, 0), ears=(.6, 5, 1.8, 0))],
    "still": [dict(z=(1.6, 1.2, 3.6, 0), ears=(1.8, 2.5, 3.8, 0), pitch=(1.7, -.6, 3.7, 0))],
}
NODS = frozenset({"nod", "agree_big"})
REPOSE = frozenset({"hold", "settle", "still"})
# (beats, beats a minute, beat on which the first beat falls, keys in beats)
AUTHORED_BEATS = {
    # A conductor's four: down, across, out, up. Each stroke lands on its beat.
    "conducted": [(4, 92, 0, dict(pitch=(0, 9, .5, 0, 1, 5, 1.5, 0, 2, 5, 2.5, -2, 3, -7, 3.5, -2, 4, 9), yaw=(0, 0, 1, -9, 2, 10, 3, 0, 4, 0),
                                  ears=(0, -14, .5, 6, 1, -6, 1.5, 6, 2, -6, 2.5, 10, 3, 24, 4, -14))),
                  (2, 92, 0, dict(pitch=(0, 9, .5, 0, 1, -7, 1.5, -2, 2, 9), ears=(0, -14, 1, 24, 2, -14), roll=(0, 0, 2, 0)))],
    "copy_rhythm": [(1, 96, .35, dict(ears=(0, 0, .35, -26, .7, 4, 1, 0))), (1, 96, .35, dict(pitch=(0, 0, .35, 7, .8, 0, 1, 0))),
                    (1, 96, .35, dict(right=(0, 0, .35, -28, .7, 0, 1, 0), roll=(0, 0, .35, 4, .8, 0, 1, 0)))],
    "headbang": [(2, 100, 0, dict(pitch=(0, 9, .5, -5, 1, 9, 1.5, -5, 2, 9), ears=(0, -20, .5, 24, 1, -20, 1.5, 24, 2, -20), z=(0, -4, .5, 3, 1, -4, 1.5, 3, 2, -4)))],
    "antenna_dance": [(2, 100, 0, dict(right=(0, 30, .5, -10, 1, 30, 1.5, -10, 2, 30), left=(0, -10, .5, 30, 1, -10, 1.5, 30, 2, -10))),
                      (4, 100, 0, dict(right=(0, 30, 1, -10, 1.5, 30, 2, -10, 3, 30, 3.5, -10, 4, 30), left=(0, -10, 1, 30, 1.5, -10, 2, 30, 3, -10, 3.5, 30, 4, -10), roll=(0, 5, 1, -5, 2, 5, 3, -5, 4, 5)))],
}
AUTHORED_MOODS = dict(double_take="startled playful", laugh="delighted playful", side_eye="suspicious playful", doubt="suspicious curious", flinch="startled suspicious",
                      startle="startled", peek="playful shy curious", perk_up="calm", bounce="delighted playful", wiggle="delighted playful", giggle="playful delighted",
                      check_in="playful curious calm", glance="curious calm shy", shake="calm curious", daydream="calm",
                      proud="proud playful", bow="tender sad", forgive="tender calm", awe="delighted curious", sneeze="playful startled", shiver="startled shy sad calm", hiccup="playful startled shy", applaud="delighted playful proud", ear_perk="curious", lean_in="curious", caught="shy playful", yawn="sleepy", wake_start="sleepy startled",
                      take_bow="proud playful", grumble="sulky suspicious playful", greet="delighted playful", farewell="tender", still="calm sleepy", settle="calm", conducted="playful proud", doze="sleepy", sulk="sulky sad",
                      headbang="delighted playful", antenna_dance="delighted playful", tilt="curious calm", inspect="curious calm", shy="shy tender", relief="calm tender",
                      agree_big="delighted calm", wait_turn="playful curious", lean_back="suspicious shy", copy_head="playful curious")
# A gesture that ends in a pose brings its own mood with it, so the ones used in many moods are drawn in each of them.
COLOURED = dict(tilt="delighted playful suspicious tender sad", inspect="suspicious delighted tender sad", lean_in="delighted suspicious", look="startled delighted shy",
                perk_up="tender sad suspicious", listen="suspicious", ear_perk="playful delighted", think="suspicious sad", peek="suspicious")
TAKES = 3  # of everything drawn, in each of its moods
TINT = .7  # share of the engine's mood posture that a gesture takes on


def drawn(keys, seconds, scale=1.):
    """Offsets through the keys. Each leg speeds up over a quarter and slows over a quarter."""
    t = np.arange(math.ceil(seconds * HZ) + 1) / HZ
    x = np.zeros((len(t), 9))
    for name, flat in keys.items():
        times, values = np.array(flat[::2], float) * scale, np.array(flat[1::2], float)
        if times[0] > 0:
            times, values = np.r_[0, times], np.r_[0, values]
        i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
        u = np.clip((t - times[i]) / (times[i + 1] - times[i]), 0, 1)
        m = np.minimum(u, 1 - u)
        w = np.where(m < .25, 8 / 3 * m**2, 4 / 3 * m - 1 / 6)
        y = values[i] + (values[i + 1] - values[i]) * np.where(u > .5, 1 - w, w)
        for f, sign in {"ears": (("right", -1), ("left", 1)), "right": (("right", -1),)}.get(name, ((name, 1),)):
            x[:, FIELDS.index(f)] += sign * y * (.001 if f in "xyz" else 1)
    return x


def tinted(x, mood):
    """The same movement while the body takes up the posture of a mood."""
    rise = np.clip(np.arange(len(x)) / (.6 * HZ), 0, 1)[:, None]
    return x + TINT * rise**2 * (3 - 2 * rise) * (MOODS[mood] - REST)


def again(keys, rng):
    """The same gesture once more. One person's claps came out 12% larger or smaller and 48 ms early or late."""
    size, pace = np.clip(rng.normal(1, .12), .8, 1.2), np.clip(rng.normal(1, .06), .9, 1.1)
    out = {}
    for name, flat in keys.items():
        times, values = np.array(flat[::2], float) * pace, np.array(flat[1::2], float) * size * rng.normal(1, .06)
        gaps = np.diff(times, prepend=0.)
        gaps *= 1 + np.clip(rng.normal(0, .034, len(gaps)) / np.maximum(gaps, .15), -.15, .3)
        out[name] = np.c_[np.cumsum(gaps), values].ravel().tolist()
    return out


def authored():
    out = []

    def add(skill, name, x, moods="", **kw):
        moods = tuple((moods or AUTHORED_MOODS.get(skill, "calm curious")).split())
        out.append(Draft(f"{skill}.{name}", skill, moods, f"authored/{skill}", "original", "train", x, **kw))

    for skill, versions in AUTHORED.items():
        for n, version in enumerate(versions):
            keys, moods = {k: v for k, v in version.items() if k != "moods"}, version.get("moods", "")
            rng = np.random.default_rng([*skill.encode(), n])
            tints = COLOURED.get(skill, "").split() if not moods else []
            repeats = range(1, 1 if skill in REPOSE else TAKES)
            for name, tint in [(n, ""), *((f"{n}+{r}", "") for r in repeats), *((f"{n}~{m}{r}", m) for m in tints for r in range(TAKES))]:
                mine = keys if name == n else again(keys, rng)
                x = drawn(mine, max(flat[-2] for flat in mine.values()))
                x = nodding(x) if skill in NODS and "z" not in mine else x
                add(skill, name, tinted(x, tint) if tint else x, tint or moods)
    for skill, versions in AUTHORED_BEATS.items():
        for n, (beats, tempo, lead, keys) in enumerate(versions):
            beat = 60 / tempo
            add(skill, n, drawn(keys, beats * beat, beat), beats=beats, tempo=tempo, first_beat=lead * beat)
    return out


# ----- the writer --------------------------------------------------------------------------------


def passes(offsets, gaze, size):
    """Whether the production writer would play these offsets at this size from this gaze."""
    from loopy.motion.generated import validate_path
    from loopy.motion.reach import WriterCheck

    poses = [Pose(*r) for r in placed(offsets, gaze, size).tolist()]
    try:
        validate_path(poses, poses[0], WriterCheck("refined"), {})
    except ValueError:
        return False
    return True


@lru_cache(maxsize=1)
def shell():
    """The engine's copy of the writer's check, which reads a whole clip at once and comes to the same answer."""
    from loopy.motion.reach import WriterCheck

    return Shell(WriterCheck("refined"))


def placed(offsets, gaze, size=1.):
    yaw, pitch, body = gaze
    return REST + [0, pitch, yaw, body, 0, 0, 0, 0, 0] + size * offsets


def roomy(offsets, gaze, sizes=(1.,)):
    """For each size, whether every pose stays as far from the shell as the engine wants it. Each is judged as if held."""
    rows = np.concatenate([placed(offsets, gaze, size) for size in sizes])
    inside = (abs(rows) <= LIMIT + 1e-9).all(1) & (rows[:, 1] <= PITCH_DOWN_MAX)
    return ((shell().still(rows, rows[:, 3]) >= CLEARANCE_MM + MARGIN_MM) & inside).reshape(len(sizes), -1).all(1)


def largest(offsets, gaze, steps=32):
    """The largest size, in 32nds, that clears the shell from this gaze as the writer would play it."""
    sizes = np.arange(steps + 1) / steps
    for size in sizes[1:int(np.cumprod(roomy(offsets, gaze, sizes)).sum())][::-1]:
        rows = placed(offsets, gaze, size)
        torso = rows[np.maximum(np.arange(len(rows)) - TORSO_TICKS, 0), 3]
        if (shell().rehearse(rows, torso, 0.) >= CLEARANCE_MM).all():
            return float(size)
    return 0.


# Ways to make room at the shell, mildest first: (share left of what only goes along with the gesture, share left of
# looking up, whether the head may no longer sink, mm it draws back for each degree the chin drops, and mm it comes forward
# for each degree the chin rises).
YIELDS = ((1, 1, 0, 0, 0), (1, 1, 0, .5, .5), (1, 1, 1, .5, .5), (1, .6, 1, .5, .5), (1, .3, 1, .5, .5), (.6, .3, 1, .5, .5), (.6, 0, 1, .5, .5), (.3, 0, 1, .5, .5), (0, 0, 1, .5, .5))
CRANE = ((1, 1, 0, .5, 1.25), (1, 1, 1, .5, 1.25))  # what a gesture tries before it looks up any less. Dances were tuned without it
RISE = .0005  # metres the neck comes up for a degree the head may not look up: thrown back becomes drawn up


def yielding(raw, own, timed, keep, rest, up, dry, back, forward):
    """The gesture made smaller where it can best spare it. The part that defines it shrinks only by ``keep``."""
    y = raw * np.where(np.isin(FIELDS, ("right", "left")), 1, np.where(own, keep, keep * rest))
    if not timed:
        y[:, 8] = np.maximum(raw[:, 8], y[:, 8])  # the shell is below, so a head that rises needs no room
    above = np.minimum(y[:, 1], 0) * (1 - up)
    y[:, 6] -= .001 * np.where(y[:, 1] > 0, back, forward) * y[:, 1]
    y[:, 1] -= above
    if dry:  # the whole movement a little higher, so that its lowest point is where the head already was
        t = np.arange(len(y)) / HZ
        out = np.ones(len(y)) if ends_away(raw) else (t[-1] - t) / .3
        y[:, 8] -= min(y[:, 8].min(), 0) * np.clip(np.minimum(t / .3, out), 0, 1)
    y[:, 8] -= RISE * above
    return y


def made(raw, own, timed, keep, way):
    return np.round(within(yielding(raw, own, timed, keep, *way), timed) / STEP) * STEP


def fitted(job):
    """(share kept of the gesture, way it yields, sizes per gaze), or None when even a third of it would touch."""
    def fits(y):  # toward a face ahead, and one to the side, where the engine picks the way round with more room
        return roomy(y, GAZES["face"])[0] and (roomy(y, GAZES["face_left"])[0] or roomy(y, GAZES["face_right"])[0])

    ways = YIELDS if job[2] else (*YIELDS[:3], *CRANE, *YIELDS[3:])
    for keep in range(20, 6, -1):
        for way in ways:
            y = made(*job, keep / 20, way)
            if fits(y) and passes(y, GAZES["face"], 1.):
                return keep / 20, way, [largest(y, g) for g in GAZES.values()]
    return None


# ----- build -------------------------------------------------------------------------------------


def write(path, drafts, fits, takes):
    counts = np.concatenate([d.counts for d in drafts])
    np.savez_compressed(path.with_suffix(".npz"), delta=np.diff(counts, axis=0, prepend=np.zeros((1, 9), np.int32)).astype(np.int16),
                        starts=np.cumsum([0, *(len(d.counts) for d in drafts)]))
    danced = {d.source for d in drafts if "@" in d.id}
    offsets = {t.id: (round(t.offset, 3), round(t.offset_z, 1)) for t in takes if t.offset and t.id in danced}
    meta = dict(fields=FIELDS, hz=HZ, gazes=GAZES, audio_offsets=offsets, clips=[d.json(f) for d, f in zip(drafts, fits, strict=True)])
    path.with_suffix(".json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    print(f"{path.name}: {len(drafts)} clips, {sum(d.seconds for d in drafts):.0f} s, "
          f"{sum(path.with_suffix(s).stat().st_size for s in ('.npz', '.json')) / 1e6:.2f} MB")


def add(path, skill):
    """Draw the clips of one skill anew into a bank that is there already, where its recordings are not at hand. All others stay as they are."""
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as data:
        counts, starts = np.cumsum(data["delta"], axis=0, dtype=np.int32), data["starts"]
    clips = [(c, counts[a:b]) for c, a, b in zip(meta["clips"], starts[:-1], starts[1:], strict=True) if c["source"] != f"authored/{skill}"]
    for d in (d for d in authored() if d.skill == skill):
        job = d.x, owned(skill), bool(d.beats)
        if fit := fitted(job):
            d.store(made(*job, *fit[:2]))
            clips.append((d.json(fit[2]), d.counts))
        else:
            print(f"  dropped {d.id}: no room at the shell")
    rows = np.concatenate([r for _, r in clips])
    np.savez_compressed(path.with_suffix(".npz"), delta=np.diff(rows, axis=0, prepend=np.zeros((1, 9), np.int32)).astype(np.int16), starts=np.cumsum([0, *(len(r) for _, r in clips)]))
    path.with_suffix(".json").write_text(json.dumps({**meta, "clips": [c for c, _ in clips]}, separators=(",", ":")) + "\n")
    print(f"{path.name}: {len(clips)} clips, {sum(c['skills'] == (skill,) for c, _ in clips)} of them drawn anew")


def coverage(drafts):
    print(f"{'skill':14s} human train/dev/sealed  authored")
    for skill in SKILLS:
        mine = [d for d in drafts if skill == d.skill]
        n = Counter(d.split for d in mine if d.licence != "original")
        print(f"{skill:14s} {n['train']:5d} {n['dev']:4d} {n['sealed']:4d}        {sum(d.licence == 'original' for d in mine):3d}")


def build(moves, heard, out, workers):
    takes, dropped = load(moves, json.loads(heard.read_text()))
    align(takes)
    print(f"{len(takes)} takes, {sum(len(t.x) for t in takes) / HZ:.0f} s")
    for key, why in dropped:
        print(f"  dropped {key}: {why}")
    for t in takes:
        if t.heard and t.offset_z:
            print(f"  offset {t.offset:+.2f} s z={t.offset_z:4.1f} {60 / np.median(np.diff(t.grid)):5.1f} bpm {t.split:6s} {t.id}")
    drafts = [d for t in takes for d in (bars(t) if t.heard else gestures(t))] + authored()
    jobs = [(d.x, owned(d.skill), bool(d.beats)) for d in drafts]
    cache_path = out / "fits.json"  # keyed by content: a rebuild only checks what changed
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    keys = [hashlib.sha256(made(*j, 1, YIELDS[0]).tobytes() + repr((j[1], YIELDS, CRANE, RISE, GAZES)).encode()).hexdigest()[:24] for j in jobs]
    todo = {k: j for k, j in zip(keys, jobs, strict=True) if k not in cache}
    print(f"{len(drafts)} drafts, {len(todo)} to fit", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for n, (k, fit) in enumerate(zip(todo, pool.map(fitted, todo.values(), chunksize=2), strict=True), 1):
            cache[k] = fit
            if n % 50 == 0 or n == len(todo):
                cache_path.write_text(json.dumps(cache))
                print(f"  {n} fitted", flush=True)
    kept = []
    for d, j, k in zip(drafts, jobs, keys, strict=True):
        if not cache[k]:
            print(f"  dropped {d.id}: no room at the shell")
        elif d.store(made(*j, *cache[k][:2])).beats in (1, 2) and d.seam > .8:
            print(f"  dropped {d.id}: made to fit, it no longer repeats")
        else:
            kept.append((d, cache[k][2]))
    write(out / "bank", *zip(*kept, strict=True), takes)
    starter = [r for r in kept if r[0].split == "train" and r[0].licence in ("Apache-2.0", "original")]
    write(out / "starter_bank", *zip(*starter, strict=True), takes)
    coverage([d for d, _ in kept])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("audio", "build", "add"))
    p.add_argument("moves", type=Path, help="to add a skill, the bank it is for")
    p.add_argument("audio", type=Path, help="and the skill")
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    add(args.moves, args.audio.name) if args.step == "add" else audio(args.moves, args.audio) if args.step == "audio" else build(args.moves, args.audio, args.out, args.workers)


if __name__ == "__main__":
    main()

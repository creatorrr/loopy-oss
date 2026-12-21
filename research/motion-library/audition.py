"""Attended audition of motion-library clips on Loopy: one clip per expressive family.

The library's own ``family`` field is a scenario topic ("conversation/turn_management"), not a
motion, so clips are grouped here by what they physically do *and* what their prompt says: a clip
joins a family only when both its trajectory (the prototype's shape predicates in ``quality.py``) and
its prompt's gist (first sentence) agree. Families are ranked by how many usable clips they hold, and each gets a
primary and an alternate clip, preferring the hand-written sources, little slowing, a tight fit and
no ear retarget.

    python research/motion-library/audition.py plan [--families 15]     # selection + offline writer check
    python research/motion-library/audition.py run  [--apply] [--gap 4] [--interactive] [--alternates]
    python research/motion-library/audition.py rate SESSION 3=keep 5=drop:too fast 7=maybe

``run`` without ``--apply`` prints the plan and touches nothing. With ``--apply`` it needs the Loopy
app STOPPED (it takes the shared owner lock), motors already enabled, and the user beside the robot.
It connects with ``media_backend="no_media"``, lifts through the app's own body lifecycle
(``Motion.wake_body``), plays each clip through the one ``Motion.run`` writer (``_play_spec`` ->
``MoveTake``: clamp/slew/fades as in the app; no goto_target, play_move or second writer), then tucks
with ``Motion.wind_down``. Ctrl-C or SIGTERM tucks before exiting. Everything is logged under
``~/loopy-data/sessions/<UTC stamp>-motion-audition/``: plan, per-clip events, every set_target and
10 Hz daemon telemetry.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import motion_library as ml  # noqa: E402
import quality as q  # noqa: E402

HAND_WRITTEN = {"claude", "claude_events", "seed"}
SESSIONS = Path.home() / "loopy-data" / "sessions"
EXPECTED_ID = "configure-your-reachy"


@dataclass(frozen=True)
class Family:
    name: str
    use: str            # what Loopy would use it for
    words: str          # regex over prompt + idea
    shape: object       # quality.py predicate over feats(rel)


def _any(*preds):
    return lambda f: any(p(f) for p in preds)


FAMILIES = (
    Family("yes_nod", "agreeing, saying yes", r"\b(yes|agree|affirm|nod|approv|of course|sure)\w*", q.nod),
    Family("ack_micro_nod", "listening, 'mm-hm', got it", r"\b(listen|acknowledg|mm-?hm|uh-?huh|got it|understood|noted|i see)\w*",
           q.micro_nod),
    Family("no_shake", "no, disagree, decline", r"\b(no\b|disagree|refus|declin|deny|nope|not really)\w*", q.shake),
    Family("curious_tilt", "curiosity, interest", r"\b(curious|intrigu|wonder|interest|hmm)\w*",
           _any(q.tilt_left, q.tilt_right)),
    Family("confused_tilt", "confusion, 'what?'", r"\b(confus|puzzl|baffl|unsure|uncertain|perplex|what\?)\w*",
           _any(q.tilt_left, q.tilt_right, q.wiggle)),
    Family("thinking_up", "thinking, recalling", r"\b(think|ponder|recall|consider|calculat|remember|contemplat)\w*", q.look_up),
    Family("look_down_table", "looking at something on the desk", r"\b(table|desk|below|down at|look down|object|floor)\w*",
           q.look_down),
    Family("glance_aside", "noticing something to the side", r"\b(glanc|side|notic|over there|peek|aside)\w*",
           _any(q.look_left, q.look_right)),
    Family("startled", "surprise, a sudden noise", r"\b(startl|surpris|sudden|loud|door slam|gasp|shock|spook|flinch|jolt)\w*",
           lambda f: f["head_speed"] >= 60),
    Family("happy_bounce", "happiness, delight", r"\b(happy|joy|delight|cheer|glad|giggl|laugh)\w*", q.bounce),
    Family("excited_ears", "excitement, eagerness", r"\b(excit|thrill|eager|can't wait|yay|hooray)\w*", q.ear_flurry),
    Family("sad_droop", "sadness, sympathy", r"\b(sad|disappoint|sorry|sympath|gloomy|sigh|dejected|glum)\w*", q.droop),
    Family("sleepy_yawn", "tiredness, winding down", r"\b(sleep|tired|yawn|drows|sleepy|nap|exhaust)\w*", q.sleepy),
    Family("relieved_exhale", "relief, 'phew'", r"\b(relie|phew|exhal|unwind|relax)\w*",
           lambda f: f["prange"] >= 4 and f["head_speed"] <= 120),
    Family("shy_duck", "shyness, bashful", r"\b(shy|embarrass|bashful|blush|sheepish)\w*", q.look_down),
    Family("proud_perk", "pride, success", r"\b(proud|triumph|success|did it|victor|nailed)\w*", q.look_up),
    Family("greeting", "hello, welcome", r"\b(hello|greet|welcom|hi there|wave)\w*",
           lambda f: f["prange"] >= 5 or f["rrange"] >= 6),
    Family("dance_groove", "playful rhythm", r"\b(danc|groov|rhythm|beat|bop|sway)\w*", q.wiggle),
)

# The hand-written sources above almost never turn the base (2% reach 15 deg), so the first audition
# had no body motion. These families require a real body turn and draw mostly from the generated sets.
BODY_FAMILIES = (
    Family("turn_to_look", "turning toward something", r"\b(turn|look|notic|glanc|over there|behind|someone|door|sound|call)\w*",
           lambda f: f["brange"] >= 20 and f["bswings"] <= 1),
    Family("scan_room", "looking around, searching", r"\b(scan|search|look around|explor|survey|patrol|lookout|seek|hunt)\w*",
           lambda f: f["brange"] >= 20 and f["bswings"] >= 2),
    Family("body_dance", "dancing with the whole body", r"\b(danc|groov|wiggl|shimmy|twist|celebrat|party|bop)\w*",
           lambda f: f["brange"] >= 15 and f["bswings"] >= 2),
    Family("turn_away", "huffy, shy or dismissive turn", r"\b(shy|huff|sulk|ignor|annoy|pout|turn away|dismiss|snub|offend)\w*",
           lambda f: f["brange"] >= 15),
    Family("excited_body", "excitement with the body", r"\b(excit|thrill|yay|hooray|delight|joy|happy|eager)\w*",
           lambda f: f["brange"] >= 15),
    Family("greet_turn", "turning to greet", r"\b(hello|greet|welcom|hi there|wave)\w*", lambda f: f["brange"] >= 15),
    Family("follow_track", "following something moving", r"\b(follow|track|watch|chase|tennis|ball|fly|bird)\w*",
           lambda f: f["brange"] >= 20),
    Family("stretch_twist", "stretching, limbering up", r"\b(stretch|limber|warm up|wake up|morning|twist)\w*",
           lambda f: f["brange"] >= 15),
)
SETS = {"main": FAMILIES, "body-families": BODY_FAMILIES}


def load():
    import index
    lib = ml.load_library()
    prof = index.load_profiles(lib)
    return lib, prof


def classify(lib, prof, families=FAMILIES) -> dict[str, list[int]]:
    members: dict[str, list[int]] = {f.name: [] for f in families}
    words = [(f, re.compile(f.words, re.I)) for f in families]
    for ep in range(len(lib)):
        if not prof["usable"][ep]:
            continue
        row = lib.rows[ep]
        # The prompt's first sentence is its gist ("perplexed.", "disagreeing politely."); the rest is
        # scene-setting whose incidental words ("down", "side", "sudden") mislabel clips.
        gist = str(row.get("prompt", "")).split(".")[0]
        hits = [f for f, rx in words if rx.search(gist)]
        if not hits:
            continue
        rel = ml.relative_offsets(lib.episode(ep))
        feats = q.feats(rel)
        body = rel[:, ml.IDX["body"]]
        feats["brange"], feats["bswings"] = float(np.ptp(body)), ml.swings(body, 8.0)
        for f in hits:
            if f.shape(feats):
                members[f.name].append(ep)
    return members


def score(lib, prof, ep: int) -> float:
    """Higher is better: hand-written, not slowed, tight fit, no ear retarget, 2-6 s, little fade loss."""
    row = lib.rows[ep]
    s = 2.0 if row.get("source") in HAND_WRITTEN else 0.0
    s -= 4.0 * max(0.0, 1.0 - float(prof["speed"][ep]))            # slowing dulls the motion
    s -= 0.15 * float(np.mean(prof["fit_err"][ep][:4]))            # head/body path error after fitting (deg)
    s -= 0.5 * bool(prof["ears_retargeted"][ep])
    s -= 0.02 * float(prof["fade_loss"][ep])
    d = float(prof["duration"][ep])
    s -= 0.4 * max(0.0, 2.0 - d) + 0.3 * max(0.0, d - 6.0)
    return s


def select(lib, prof, n_families: int = 15, min_members: int = 3, families=FAMILIES) -> list[dict]:
    members = classify(lib, prof, families)
    ranked = sorted((f for f in families if len(members[f.name]) >= min_members),
                    key=lambda f: len(members[f.name]), reverse=True)[:n_families]
    plan = []
    for f in ranked:
        eps = sorted(members[f.name], key=lambda e: score(lib, prof, e), reverse=True)
        primary = eps[0]
        alternate = next((e for e in eps[1:] if lib.rows[e]["prompt"] != lib.rows[primary]["prompt"]), None)
        entry = {"family": f.name, "use": f.use, "members": len(members[f.name]), "clips": []}
        for role, ep in (("primary", primary), ("alternate", alternate)):
            if ep is not None:
                entry["clips"].append(_clip(lib, prof, role, ep))
        plan.append(entry)
    return plan


def _clip(lib, prof, role: str, ep: int) -> dict:
    return {"role": role, "episode": int(ep), "source": lib.rows[ep].get("source"),
            "duration_s": round(float(prof["duration"][ep]), 2),
            "scale": round(float(prof["scale"][ep]), 3),
            "speed": round(float(prof["speed"][ep]), 3),
            "fit_err_head_deg": round(float(np.mean(prof["fit_err"][ep][:3])), 2),
            "ears_retargeted": bool(prof["ears_retargeted"][ep]),
            "score": round(score(lib, prof, ep), 2)}


# Hand-picked 2026-09-27 from the 569 usable clips whose body turns >= 15 deg, one or two per body
# shape (single turn, turn-and-return, sweep, wiggle, head countering body). Shape-first, because the
# generated sets' prompts are scenarios ("flying fish launch") that the gist words above do not match.
BODY_PICKS = (
    ("huff_turn", "storms off in a huff", 6795),
    ("cold_shoulder", "turns away, ignoring", 6748),
    ("startled_turn", "startled toward a sound", 3356),
    ("confident_turn", "turn and return, owning it", 4709),
    ("lighthouse_sweep", "slow scan side to side", 4072),
    ("tail_chase", "turns after something moving", 7380),
    ("sneaky_wiggle", "sneaking past, wiggly", 2693),
    ("over_shoulder", "body turns, head counters", 6276),
    ("disco", "dancing, big body", 641),
)


# Second body batch, 2026-09-27: nearest neighbours (standardised body/yaw range, body-yaw coupling,
# swings, speed, ears, duration) of the user's two "superb" clips, tail chase (7380: body and head
# turn together, busy ears) and over the shoulder (6276: body turns, head counters). Unslowed or
# nearly (speed >= 0.8), and head pitch-down <= 18 deg after scaling: the head met the body at
# 23-29 deg down in the first audition.
BODY_PICKS_2 = (
    ("remembered_tone", "turns with it, like the tail chase", 5123),
    ("quiet_correction", "turns aside to ask quietly", 3775),
    ("gibbon_swing", "swings toward the next hold", 3970),
    ("rope_bridge", "sways across a swinging bridge", 10024),
    ("tamper_sense", "turns to an unexpected touch", 10137),
    ("making_room", "hears a no and makes room", 344),
    ("tether_pull", "moves freely until a tether pulls", 10206),
    ("felting_counter", "body turns, head counters, like over the shoulder", 2869),
    ("slalom_counter", "rounds two gates, head counters", 3144),
    ("motorcycle_bank", "spots an exit and banks", 9259),
)
PICKS = {"body": BODY_PICKS, "body2": BODY_PICKS_2}


def picks(lib, prof, table=BODY_PICKS) -> list[dict]:
    return [{"family": name, "use": use, "members": 1, "clips": [_clip(lib, prof, "primary", ep)]}
            for name, use, ep in table if prof["usable"][ep]]


def with_prompts(lib, plan: list[dict]) -> list[dict]:
    """Prompt/idea text is dataset content: shown and logged locally, never committed."""
    out = json.loads(json.dumps(plan))
    for entry in out:
        for clip in entry["clips"]:
            row = lib.rows[clip["episode"]]
            clip["prompt"], clip["idea"] = row.get("prompt"), row.get("idea")
    return out


def offline_check(lib, plan: list[dict]) -> list[dict]:
    """Each chosen clip through the real Motion writer on a simulated clock (playback_sim)."""
    import playback_sim as ps
    rows = []
    for entry in plan:
        for clip in entry["clips"]:
            r = ps.play_stepped(lib, clip["episode"], fitted=True)
            rows.append({"family": entry["family"], "role": clip["role"], "episode": clip["episode"],
                         "real_vs_ideal": r["real_vs_ideal"], "peak_commanded": r["peak_commanded"]})
    return rows


# ----- attended run -------------------------------------------------------------------------------

class Announcer:
    """Speaks clip announcements on the host speaker (Windows SAPI from WSL; espeak elsewhere).

    One long-lived PowerShell reads a line per announcement and answers "done" when it has spoken,
    so an announcement costs only its speech (a fresh PowerShell takes ~3 s to start). Called
    through ``asyncio.to_thread`` so the 50 Hz writer on the event loop never waits for it.
    """

    SAPI = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 1; while (($l = [Console]::In.ReadLine()) -ne $null) "
            "{ $s.Speak($l); [Console]::Out.WriteLine('done'); [Console]::Out.Flush() }")

    def __init__(self):
        self.proc = None
        if shutil.which("powershell.exe"):
            self.proc = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", self.SAPI],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.espeak = shutil.which("espeak-ng") or shutil.which("espeak")

    def say(self, text: str) -> None:
        text = " ".join(str(text).split())
        if self.proc is not None and self.proc.poll() is None:
            self.proc.stdin.write(text + "\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()
        elif self.espeak:
            subprocess.run([self.espeak, text], check=False, timeout=30)

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Poller(threading.Thread):
    def __init__(self, host: str, out: Path, hz: float = 10.0):
        super().__init__(daemon=True)
        self.host, self.out, self.period, self.stop = host, out, 1 / hz, threading.Event()

    def run(self):
        with self.out.open("a", encoding="utf-8") as handle:
            while not self.stop.is_set():
                t = time.monotonic()
                row = {"t": t}
                try:
                    with urllib.request.urlopen(f"http://{self.host}:8000/api/state/full", timeout=2) as r:
                        row["value"] = json.loads(r.read())
                except Exception as exc:  # noqa: BLE001 - a failed read is data
                    row["error"] = type(exc).__name__
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                self.stop.wait(max(0.0, self.period - (time.monotonic() - t)))


async def attended(args, lib, plan: list[dict]) -> Path:
    from reachy_mini import ReachyMini

    from loopy.runtime.app import health_snapshot
    from loopy.devices.devices import owner_lock_path, robot_owner
    from loopy.motion.body import BodyState
    from loopy.motion.expression import Offsets, PoseSpec
    from loopy.devices.health import RobotHealth
    from loopy.motion.motion import Motion, initial_pose
    from loopy.motion.moves import MoveSpec

    out = SESSIONS / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-motion-audition"
    out.mkdir(parents=True)
    (out / "plan.json").write_text(json.dumps(with_prompts(lib, plan), indent=1, ensure_ascii=False) + "\n")
    events = (out / "events.jsonl").open("a", encoding="utf-8")

    def event(kind, **values):
        events.write(json.dumps({"t": time.monotonic(), "wall": time.time(), "kind": kind, **values},
                                ensure_ascii=False) + "\n")
        events.flush()

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    class HeldPolicyMini(ReachyMini):
        def set_automatic_body_yaw(self, enabled):
            return None  # never change the daemon's body-yaw policy

    targets = (out / "targets.jsonl").open("a", encoding="utf-8")
    poller = Poller(args.host, out / "robot_state.jsonl")
    announcer = Announcer() if args.announce else None
    with robot_owner(owner_lock_path(HERE.parents[1], EXPECTED_ID)), RobotHealth(args.host) as health:
        state = await asyncio.to_thread(health_snapshot, health, EXPECTED_ID)
        if state.get("control_mode") != "enabled":
            raise SystemExit("motors are not enabled; enable them (with the user's confirmation) first")
        with HeldPolicyMini(host=args.host, connection_mode="network", spawn_daemon=False,
                            media_backend="no_media", log_level="WARNING") as mini:
            state = await asyncio.to_thread(health_snapshot, health, EXPECTED_ID)
            original = mini.set_target

            def logged(**kw):
                original(**kw)
                targets.write(json.dumps({"t": time.monotonic(), **{k: np.asarray(v).tolist() if v is not None
                                                                    and not isinstance(v, float) else v
                                                                    for k, v in kw.items()}}) + "\n")

            mini.set_target = logged
            motion = Motion(initial_pose(mini, state), enabled=True, track=False, sway=False,
                            libraries={ml.LIBRARY_NAME: lib})
            poller.start()
            writer = asyncio.create_task(motion.run(mini))
            try:
                event("wake_body", changed=motion.wake_body())
                deadline = time.monotonic() + 15
                while motion.body.state != BodyState.AWAKE and time.monotonic() < deadline and not stop.is_set():
                    await asyncio.sleep(0.1)
                event("awake", state=str(motion.body.state))
                if announcer:
                    await asyncio.to_thread(announcer.say, args.intro or "Starting.")
                await asyncio.sleep(1.0)
                queue = [(i, entry, clip) for i, entry in enumerate(plan, 1) for clip in entry["clips"]
                         if (clip["role"] == "primary" or args.alternates) and (not args.only or i in args.only)]
                for n, (i, entry, clip) in enumerate(queue, 1):
                    if stop.is_set() or motion.body.state != BodyState.AWAKE:
                        break
                    label = f"#{i}{'' if clip['role'] == 'primary' else 'b'} {entry['family']}"
                    print(f"\n[{n}/{len(queue)}] {label}  ({entry['use']}; ep {clip['episode']}, "
                          f"{clip['duration_s']} s at x{clip['speed']})", flush=True)
                    if args.interactive:
                        reply = (await asyncio.to_thread(input, "  Enter to play, s to skip, q to quit: ")).strip()
                        if reply == "q":
                            break
                        if reply == "s":
                            continue
                    elif announcer:
                        words = entry["family"].replace("_", " ")
                        await asyncio.to_thread(announcer.say, f"Clip {i}{', alternate' if clip['role'] != 'primary' else ''}: "
                                                               f"{words}. {entry['use']}.")
                        event("announced", label=label)
                        await asyncio.sleep(1.0)
                    else:
                        await asyncio.sleep(args.gap)
                    spec = MoveSpec(ml.LIBRARY_NAME, str(clip["episode"]), scale=clip["scale"],
                                    speed=clip["speed"], keep_gaze=True, auto=False)
                    started = time.monotonic()
                    result = motion._play_spec(spec, 1.0, motion.now)
                    event("clip_start", label=label, family=entry["family"], role=clip["role"],
                          episode=clip["episode"], result=result)
                    limit = started + clip["duration_s"] / max(clip["speed"], .1) + 4
                    while motion.take is not None and time.monotonic() < limit and not stop.is_set():
                        await asyncio.sleep(0.05)
                    event("clip_end", label=label, seconds=round(time.monotonic() - started, 2),
                          finished=motion.take is None)
                    # Clips end displaced (a tilt ends at roll -20, a glance at yaw -36) and the writer holds
                    # that end pose; the next clip is anchored to it. Without this the offsets summed into the
                    # clamp and clips 5-15 of the first audition played flat. Re-centre head, body and ears.
                    motion.expression.player.goto(PoseSpec("audition-neutral", Offsets(), 0.8, True), motion.now)
                    event("recentre")
                    await asyncio.sleep(2.0)  # settle before the next one
            finally:
                event("wind_down", changed=motion.wind_down())
                if announcer:
                    await asyncio.to_thread(announcer.say, "Done. Tucking in.")
                    announcer.close()
                deadline = time.monotonic() + 15
                while motion.body.state != BodyState.ASLEEP and time.monotonic() < deadline:
                    await asyncio.sleep(0.1)
                event("asleep", state=str(motion.body.state))
                await asyncio.sleep(0.5)
                writer.cancel()
                poller.stop.set()
                targets.close()
                events.close()
    print(f"\nlogged to {out}\nrate with: python research/motion-library/audition.py rate {out} 1=keep 2=drop:note ...")
    return out


def rate(session: Path, items: list[str]) -> None:
    plan = json.loads((session / "plan.json").read_text())
    with (session / "ratings.jsonl").open("a", encoding="utf-8") as handle:
        for item in items:
            key, _, rest = item.partition("=")
            verdict, _, note = rest.partition(":")
            i = int(key.rstrip("b"))
            role = "alternate" if key.endswith("b") else "primary"
            clip = next(c for c in plan[i - 1]["clips"] if c["role"] == role)
            handle.write(json.dumps({"wall": time.time(), "item": key, "family": plan[i - 1]["family"],
                                     "episode": clip["episode"], "verdict": verdict, "note": note},
                                    ensure_ascii=False) + "\n")
    print((session / "ratings.jsonl").read_text())


def _indices(text: str) -> set[int]:
    out: set[int] = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--families", type=int, default=15)
    pl.add_argument("--no-sim", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--apply", action="store_true")
    r.add_argument("--families", type=int, default=15)
    r.add_argument("--gap", type=float, default=4.0, help="seconds between clips in automatic mode")
    r.add_argument("--announce", action="store_true", help="speak each clip's number and meaning on the host speaker first")
    r.add_argument("--intro", default="", help="spoken once after waking, with --announce")
    r.add_argument("--interactive", action="store_true", help="wait for Enter before each clip")
    r.add_argument("--alternates", action="store_true", help="also play each family's alternate")
    r.add_argument("--host", default="reachy-mini.local")
    r.add_argument("--only", type=_indices, default=None, help="play only these plan indices, e.g. 5-15 or 1,4,7")
    for sp in (pl, r):
        sp.add_argument("--set", choices=sorted({**SETS, **PICKS}), default="main", help="family set: main or body")
    rt = sub.add_parser("rate")
    rt.add_argument("session", type=Path)
    rt.add_argument("items", nargs="+", help="N=keep|maybe|drop[:note]; Nb for an alternate")
    args = p.parse_args(argv)
    if args.cmd == "rate":
        rate(args.session, args.items)
        return 0
    lib, prof = load()
    plan = picks(lib, prof, PICKS[args.set]) if args.set in PICKS else select(lib, prof, args.families, families=SETS[args.set])
    shown = with_prompts(lib, plan)
    for i, entry in enumerate(shown, 1):
        c = entry["clips"][0]
        print(f"#{i:2} {entry['family']:16} {entry['members']:4} usable | ep {c['episode']:5} {c['source']:13} "
              f"{c['duration_s']:4}s x{c['speed']:.2f} head-err {c['fit_err_head_deg']:4} | {str(c['prompt'])[:60]}")
    if args.cmd == "plan":
        (SESSIONS.parent / "external" / "motion-audition-plan.json").write_text(
            json.dumps(shown, indent=1, ensure_ascii=False) + "\n")
        if not args.no_sim:
            for row in offline_check(lib, plan):
                d = row["real_vs_ideal"]
                print(f"  sim {row['family']:16} {row['role']:9} ep {row['episode']:5} writer vs ideal max: "
                      f"head {d['head_deg']:.2f} deg, ears {d['ears_deg']:.2f} deg, body {d['body_deg']:.2f} deg")
        return 0
    if not args.apply:
        print("\npreview only: nothing touched. Stop the Loopy app first, then add --apply with the user present.")
        return 0
    asyncio.run(attended(args, lib, plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

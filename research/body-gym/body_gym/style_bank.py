"""A train-split library of verified performances, indexed by style, affect and pose."""

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action
from .conversation_contract import FACTOR, FIELD, IDLE
from .event_rewards import gestures

LIMIT = np.array(list(ConversationalGoals.limits.values()), np.float32)
SEMANTIC = {"nod": "nod", "shake": "shake", "uncertain": "retreat"}


def origin(state):
    return np.asarray(state, np.float32)[FIELD] * FACTOR / LIMIT


def action_key(action):
    n = int(action["count"])
    return (
        n,
        np.asarray(action["axes"][:n], np.int8).tobytes(),
        np.round(np.asarray(action["target"][:n], np.float32), 5).tobytes(),
        np.round(np.asarray(action["seconds"][:n], np.float32), 5).tobytes(),
    )


@lru_cache(maxsize=512)
def words(text):
    return frozenset(re.findall(r"[a-z]+", text.lower()))


def similarity(a, b):
    return len(words(a) & words(b)) / max(1, len(words(a) | words(b)))


def build(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    samples = []
    labels = defaultdict(Counter)
    requests = {IDLE: "release"}
    for corpus in args.corpora:
        for path in sorted((corpus / "train").glob("*/teacher.json")):
            source = json.loads(path.read_bytes())
            requests.update((r["text"], r["kind"]) for r in source["requests"])
            ep = json.loads((path.parent / "episode.json").read_bytes())
            steps = {r["tick"]: r for r in ep["steps"]}
            trace = np.load(path.parent / "measured.npy", mmap_mode="r")
            for d in source["decisions"]:
                t = d["tick"]
                a = steps[t]["action"]
                obs = steps[t]["observation"]
                if not d.get("admitted") or not a["count"]:
                    continue
                kind = d["kind"]
                if kind in SEMANTIC and requests.get(obs["instruction"]) == "hold":
                    kind = "held-ears"
                labels[action_key(a)][kind] += 1
                if kind in SEMANTIC:
                    stop = min(t + round(50 * np.sum(a["seconds"])) + 26, len(trace))
                    found = [k for k, _ in gestures(trace[max(0, t - 1) : stop])]
                    if found != [SEMANTIC[kind]]:
                        continue
                samples.append(
                    dict(
                        kind=kind,
                        system=obs["system"],
                        modes=obs["modes"],
                        direction=obs["sound_direction"][2],
                        origin=origin(obs["state"]).tolist(),
                        action=a,
                    )
                )
    kinds = sorted({s["kind"] for s in samples})
    if not set(SEMANTIC).issubset(kinds):
        raise ValueError("missing clean speech demonstrations")
    proto = torch.load(
        args.base / "trajectory-policy.pt", map_location="cpu", weights_only=True
    )["weights"]
    prototype_kinds = []
    for i, count in enumerate(proto["counts"].tolist()):
        key = action_key(
            dict(
                count=count,
                axes=proto["masks"][i],
                target=proto["targets"][i],
                seconds=proto["seconds"][i],
            )
        )
        seen = labels.get(key)
        prototype_kinds.append(seen.most_common(1)[0][0] if seen else "other")
    shutil.copytree(args.base, args.output)
    (args.output / "style-bank.json").write_text(
        json.dumps(
            dict(requests=requests, prototype_kinds=prototype_kinds, samples=samples),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    shutil.copyfile(args.cue, args.output / "speech-cue.pt")
    conf = json.loads((args.base / "backbone.json").read_bytes())
    conf["style_bank"] = True
    (args.output / "backbone.json").write_text(json.dumps(conf, indent=2))
    print(
        "training performances",
        dict(Counter(s["kind"] for s in samples)),
        "prototype labels",
        dict(Counter(prototype_kinds)),
    )


class StyleBank:
    def __init__(self, path):
        data = json.loads((path / "style-bank.json").read_bytes())
        self.language = None
        if (path / "style-language.json").is_file():
            from .style_language import StyleLanguage

            self.language = StyleLanguage(path / "style-language.json")
        self.requests = data["requests"]
        self.visual_interest = None
        if (path / "visual-interest.pt").is_file():
            from .visual_interest import VisualInterest

            self.visual_interest = VisualInterest(path / "visual-interest.pt")
        self.curiosity = None
        curiosity_path = path / "curiosity-movement.npz"
        if curiosity_path.is_file():
            from .curiosity_movement import CuriosityMovement

            self.curiosity = CuriosityMovement(curiosity_path)
        self.scan_timing = None
        if (path / "quiet-scans.json").is_file():
            from .quiet_scan import ScanTiming

            scans = json.loads((path / "quiet-scans.json").read_bytes())
            self.scan_timing = ScanTiming(
                scans["schedules"], resting=scans.get("resting", False)
            )
            data["samples"].extend(scans["samples"])
        self.ambient = (path / "ambient.json").is_file()
        if self.ambient:
            from .quiet_scan import ScanTiming

            ambient = json.loads((path / "ambient.json").read_bytes())
            self.ambient_timing = ScanTiming(ambient["schedules"], resting=True)
            data["samples"].extend(ambient["samples"])
            data["samples"].extend(ambient.get("corrections", []))
        self.room_sound = None
        if (path / "room-sound.npz").is_file():
            from .room_sound import RoomSound

            self.room_sound = RoomSound(path / "room-sound.npz")
        self.listener_tone = None
        if (path / "listener-tone.pt").is_file():
            from .listener_tone import ListenerTone

            self.listener_tone = ListenerTone(path)
        self.social_startle = None
        if (path / "impact-temporal.pt").is_file():
            from .social_startle import TemporalImpact

            self.social_startle = TemporalImpact(path)
        self.listening = None
        self.speaker_overlap = None
        listening = path / "speaker-attention.json"
        if listening.is_file():
            self.listening = json.loads(listening.read_bytes())
            if (path / "speaker-overlap.npz").is_file():
                from .speaker_overlap import SpeakerOverlap

                self.speaker_overlap = SpeakerOverlap(path / "speaker-overlap.npz")
            assist = self.listening.get("torso_assist")
            if assist is not None:
                edges = np.asarray(assist["edges_deg"], dtype=float)
                fractions = np.asarray(assist["fractions"], dtype=float)
                if (
                    edges.ndim != 1
                    or fractions.shape != (edges.size + 1,)
                    or not np.isfinite(edges).all()
                    or not np.isfinite(fractions).all()
                    or (np.diff(edges) <= 0).any()
                    or (fractions < 0).any()
                ):
                    raise ValueError("Invalid speaker turn calibration")
                assist.update(edges_deg=edges, fractions=fractions)
            for recovery in self.listening.get("turn_recovery", []):
                if not (
                    0 <= recovery["neck_fraction"] <= 1
                    and 0 <= recovery["turn_lead"] <= 1
                    and 0 <= recovery["height_mm"] <= ConversationalGoals.limits["height_mm"]
                ):
                    raise ValueError("Invalid listening posture calibration")
            data["samples"].extend(self.listening.pop("samples"))
        performances = path / "delivery-performances.json"
        self.delivery_plans = set()
        if performances.is_file():
            demonstrations = json.loads(performances.read_bytes())
            data["samples"].extend(demonstrations)
            self.delivery_plans = {
                action_key(row["action"])
                for row in demonstrations
                if row["kind"].startswith(("delivery-", "state-delivery-"))
            }
        self.directed = {}
        if (path / "directed-styles.json").is_file():
            directed = json.loads((path / "directed-styles.json").read_bytes())
            self.directed = directed["requests"]
            data["samples"].extend(directed["samples"])
        self.types = data["prototype_kinds"]
        self.groups = {}
        retrieval_path = path / "state-retrieval.json"
        retrieval = (
            json.loads(retrieval_path.read_bytes()) if retrieval_path.is_file() else None
        )
        for kind in {s["kind"] for s in data["samples"]}:
            rows = [s for s in data["samples"] if s["kind"] == kind]
            systems = sorted({r["system"] for r in rows})
            self.groups[kind] = dict(
                rows=rows,
                systems=systems,
                system_index=np.array([systems.index(r["system"]) for r in rows]),
                modes=np.array([r["modes"] for r in rows]),
                origins=np.array([r["origin"] for r in rows]),
                directions=np.array([r["direction"] for r in rows]),
            )
            if retrieval is not None and kind.startswith("state-delivery-"):
                from .state_retrieval import StateRetrieval

                group = self.groups[kind]
                group["retrieval"] = StateRetrieval(
                    group, retrieval["weights"], retrieval.get("rehearsal_candidates", 0)
                )

    def request(self, text):
        if text in self.requests:
            return self.requests[text]
        candidate = max(self.requests, key=lambda s: similarity(s, text))
        return (
            self.requests[candidate] if similarity(candidate, text) >= 0.63 else "other"
        )

    def directed_action(self, kind, obs):
        if not self.directed or kind not in self.directed.values():
            return None
        text = obs["instruction"]
        examples = [t for t, k in self.directed.items() if k == kind]
        source = max(examples, key=lambda t: similarity(t, text))
        # The same directive remains visible after its performance has finished.
        if obs.get("system2_directed") and "system2_first_observation" in obs:
            if not obs["system2_first_observation"]:
                return empty_action(9)
        elif obs["time"][0] - obs["issued"][0] > 0.8:
            return empty_action(9)
        action = self.action("request/" + source, obs)
        previous = obs["plan"]
        if (
            action["count"] == previous["count"]
            and np.array_equal(action["axes"], previous["axes"])
            and np.allclose(action["target"], previous["target"], atol=1e-5)
        ):
            return empty_action(9)
        return action

    def sample(self, kind, obs):
        group = self.groups[kind]
        if kind.startswith("request/"):
            kind = self.directed[kind.removeprefix("request/")]
        pose = origin(obs["state"])
        modes = np.asarray(obs.get("modes", [0, 0.5, 0.5]))
        style = np.array(
            [
                1 - similarity(obs.get("performance_style", obs["system"]), s)
                for s in group["systems"]
            ]
        )[group["system_index"]]
        mood = (np.abs(group["modes"] - modes) * [1.3, 2.8, 0.35]).sum(1)
        direction = obs.get("sound_direction", [0, 0, 0, 0])[2]
        side = (
            abs(group["directions"] - direction) * 3
            if kind in ("listen", "startle", "ear", "scan", "explore")
            else 0
        )
        posture = np.mean(np.abs(group["origins"] - pose), axis=1)
        if kind == "spoken-uncertain" or kind.startswith(("phrase-", "level-", "reply-")):
            # These demonstrations start in the pose left by the previous
            # sentence. Match the head pose first, then the performance style.
            distance = np.abs(group["origins"] - pose)
            i = int(
                np.argmin(
                    4 * distance[:, :5].sum(1)
                    + distance[:, 7:].sum(1)
                    + style
                    + 0.2 * mood
                )
            )
        elif kind.startswith("trained-"):
            distance = np.abs(group["origins"] - pose)
            posture = 6 * distance[:, 0] + 5 * distance[:, 3] + 3 * distance.mean(1)
            i = int(np.argmin(30 * style + posture + 0.15 * mood))
        else:
            i = int(np.argmin(12 * style + mood + side + 1.5 * posture))
            if "retrieval" in group:
                i = group["retrieval"].select(group, pose, modes, i, obs["state"])
        return group["rows"][i]

    def style_index(self, obs):
        if self.language is None:
            return None
        system = obs.get("performance_style", obs["system"])
        return next(
            (i for i, choice in enumerate(self.language.choices) if choice["system"] == system),
            None,
        )

    def action(self, kind, obs):
        if kind not in self.groups:
            return empty_action(9)
        if (
            self.curiosity is not None
            and self.language is not None
            and kind
            in (
                "state-delivery-curiosity",
                "delivery-curiosity",
                "reply-delivery-curiosity",
                "phrase-delivery-curiosity",
            )
        ):
            style = self.style_index(obs)
            if style is not None:
                learned = self.curiosity.action(obs, style)
                if learned is not None:
                    return learned
        r = self.sample(kind, obs)
        a = r["action"]
        result = empty_action(9)
        result["count"] = a["count"]
        result["axes"][:] = a["axes"]
        result["seconds"][:] = a["seconds"]
        target = np.array(a["target"])
        semantic_kind = self.directed.get(kind.removeprefix("request/"), kind)
        if semantic_kind in (*SEMANTIC, "hold", "double") or kind.startswith("phrase-"):
            target = target + origin(obs["state"]) - r["origin"]
        elif kind == "level-shake":
            target[:, 0] += origin(obs["state"])[0] - r["origin"][0]
        result["target"][:] = np.clip(target, -1, 1) * result["axes"]
        return result

    def phrase_action(self, kind, obs):
        from loopy.motion.reach import pose_clear

        action = self.action("phrase-" + kind, obs)
        if "level-" + kind not in self.groups:
            return action
        pose = np.array(obs["state"], dtype=float)
        for axes, target in zip(
            action["axes"][: action["count"]], action["target"], strict=False
        ):
            pose[FIELD] = np.where(axes, target * LIMIT / FACTOR, pose[FIELD])
            roll, pitch, yaw, body, _, _, x, y, z = pose
            if not pose_clear(roll, pitch, yaw, body, x, y, z):
                return self.action("level-" + kind, obs)
        return action


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "cue", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--corpora", type=Path, nargs="+", required=True)
    build(p.parse_args())

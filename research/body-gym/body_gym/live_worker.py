"""Private stdin/stdout inference worker used by the local Loopy simulator."""

import io
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

script = Path(__file__).resolve()
sys.path[:0] = [str(script.parents[1]), str(script.parents[3] / "src")]
if sdk_packages := os.environ.get("LOOPY_SDK_PACKAGES"):
    sys.path.append(sdk_packages)


def reply(request_id, result):
    if request_id is not None:
        result = {"body_request_id": request_id, "result": result}
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    from body_gym.actions import empty_action, json_action
    from body_gym.policy import Policy, predict

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    policy = Policy(device, Path(sys.argv[1])).eval()
    if director_path := os.environ.get("LOOPY_SPEECH_DIRECTOR"):
        from body_gym.interaction.acting.director import Director
        if getattr(policy, "speech_motor", None) is None:
            raise ValueError("A speech director requires the speech motor adapter")
        policy.speech_motor.director = Director(director_path).to(device)
    spoken = None
    spoken_path = Path(sys.argv[1]) / "spoken-control.npz"
    if spoken_path.is_file():
        from body_gym.spoken_control import SpokenControl

        spoken = SpokenControl(spoken_path)
        spoken.classify(policy, "Good morning.")
    if policy.conversation_head is not None:
        # Materialize the two audio inputs and first inference before
        # live's one-second action freshness deadline starts.
        pcm = (0.01 * np.sin(np.arange(32000, dtype=np.float32) * 0.1)).astype(
            np.float32
        )
        probe = dict(
            system=os.environ.get("LOOPY_BODY_PERSONALITY") or "You are Loopy.",
            instruction="Attend to the conversation and the room.",
            affect="calm",
            modes=[0.0, 0.5, 0.5],
            coverage=[1.0] * 5,
            sound_direction=[0.0] * 4,
            system2_directed=False,
            rgb=np.zeros((6, 180, 320, 3), np.uint8),
            audio=pcm,
            own_audio=pcm,
            state=[0.0] * 9,
            poses=[[0.0] * 9] * 6,
            exposure=[0.0] * 6,
            time=[0.0],
            issued=[0.0],
            remaining=[0.0],
            plan=empty_action(9),
        )
        predict(policy, [probe])
        if policy.style_bank is not None:
            predict(policy, [dict(probe, own_audio=np.zeros_like(pcm))])
        if (Path(sys.argv[1]) / "state-retrieval.json").is_file():
            # Load the posture rehearsal before the first live System 2 request.
            predict(
                policy,
                [
                    dict(
                        probe,
                        own_audio=np.zeros_like(pcm),
                        affect="joyful",
                        system2_directed=True,
                    )
                ],
            )
        if getattr(policy, "playback_words", None) is not None:
            predict(
                policy,
                [
                    dict(
                        probe,
                        playback_turn="warmup",
                        playback_turn_age=0.5,
                        playback_words="Yes, I agree.",
                    )
                ],
            )
    performance = None
    social_gestures = None
    gesture_path = Path(sys.argv[1]) / "social-gestures.npz"
    if gesture_path.is_file():
        from body_gym.social_gestures import SocialGestures

        student_path = gesture_path.with_name("wave-student.npz")
        social_gestures = SocialGestures(gesture_path, student_path=student_path if student_path.is_file() else None)
    visual = getattr(policy.style_bank, "visual_interest", None)
    impact = getattr(policy.style_bank, "social_startle", None)
    room_sound = getattr(policy.style_bank, "room_sound", None)
    tone = getattr(policy.style_bank, "listener_tone", None)
    if visual is not None or impact is not None or tone is not None:
        from body_gym.style_bank import action_key
    performance_path = Path(sys.argv[1]) / "speech-celebration.npz"
    if performance_path.is_file():
        from body_gym.celebration_performance import CelebrationPerformance

        performance = CelebrationPerformance(performance_path)
    profile = os.environ.get("LOOPY_GYM_WORKER_PROFILE")
    resident_peak = 0
    print("READY", flush=True)
    inp = sys.stdin.buffer
    while header := inp.read(4):
        (size,) = struct.unpack(">I", header)
        if not 0 < size <= 6_500_000:
            raise ValueError("invalid observation length")
        with np.load(io.BytesIO(inp.read(size)), allow_pickle=False) as data:
            obs = json.loads(str(data["metadata"]))
            request_id = obs.pop("body_request_id", None)
            if "microphone_transcript" in obs:
                result = spoken.classify(policy, obs["microphone_transcript"]) if spoken else "none"
                reply(request_id, {"spoken_control": result})
                continue
            obs.update(rgb=data["rgb"], audio=data["audio"])
            if "own_audio" in data:
                obs["own_audio"] = data["own_audio"]
            if "hud_jpeg" in data:
                with Image.open(io.BytesIO(data["hud_jpeg"].tobytes())) as dashboard:
                    obs["hud"] = np.asarray(dashboard.convert("RGB"))
        if visual is not None:
            visual.proposed = None
        if impact is not None:
            impact.proposed = None
        if room_sound is not None:
            room_sound.proposed = None
        if tone is not None:
            tone.proposed = None
        if social_gestures is not None:
            wave = social_gestures.fresh_directed_wave(policy, obs)
            if wave is not None:
                reply(request_id, json_action(wave))
                continue
        action = (
            performance.speech_action(policy, obs, predict)
            if performance is not None
            else predict(policy, [obs])[0]
        )
        if visual is not None and visual.proposed is not None:
            stamp, signature = visual.proposed
            if action_key(action) == signature:
                action["visual_exposure"] = stamp
        if visual is not None and visual.expression is not None:
            action = visual.expression.resume_scan(action, obs)
        if impact is not None and any(c is not None and c.proposed is not None and action_key(action) == c.proposed
                                      for c in (impact, room_sound)):
            action["room_impact"] = True
        if tone is not None and tone.proposed is not None:
            signature, label = tone.proposed
            if action_key(action) == signature:
                action["listener_tone"] = label
        if social_gestures is not None:
            action = social_gestures.replace(policy, obs, action)
        if profile and device == "mps":
            resident_peak = max(resident_peak, torch.mps.driver_allocated_memory())
        reply(request_id, json_action(action))
    if profile:
        Path(profile).write_text(json.dumps({"metal_allocated_bytes": resident_peak}))


if __name__ == "__main__":
    main()

"""Private JSON-lines worker. Model dependencies live in their own environment."""
import argparse
import contextlib
import json
import os
import sys
import time


def reply(value):
    print(json.dumps(value, allow_nan=False), file=sys.__stdout__, flush=True)


def pose_generator(device):
    import numpy as np
    import torch
    from common.plan import frames
    from generator.conditioned import load_generator, plan_native, sample_batch
    from inference.defaults import default_config, generator_checkpoint

    config = default_config()
    net, stats, _ = load_generator(generator_checkpoint(config), device)
    settings = config["generator_settings"]

    def generate(request):
        plan = request["plan"]
        sampled = sample_batch(net, stats, [plan], [request["pose"]], [123], steps=settings["steps"],
                               cfg=settings["cfg"], lowpass_hz=settings["lowpass_hz"])[0]
        reference = plan_native(torch.as_tensor(frames(plan))).numpy()
        # Retain learned detail on moving axes. Fade it to zero at each required
        # arrival, and play the reference exactly through an explicit dwell.
        trajectory = reference.copy()
        for start, arrival, _ in request["segments"]:
            u = np.arange(arrival - start) / (arrival - start)
            moving = np.abs(reference[arrival] - reference[start]) > 1e-9
            section = slice(start, arrival)
            weight = np.sin(np.pi * u)[:, None] ** 2
            trajectory[section] += (sampled[section] - reference[section]) * moving * weight
        return trajectory, reference, {"gesture": "pose_goals", "goal_count": len(request["segments"])}

    return generate, {"generator": config["generator"]["revision"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-goals", action="store_true")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from common.motion import to_move

        started = time.monotonic()
        device = os.environ.get("LOOPY_GESTURE_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
        neutral = dict.fromkeys(("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z"), 0.)
        if args.pose_goals:
            generate, revisions = pose_generator(device)
            generate({"plan": {"duration": 1.04, "keys": [{"t": 0}, {"t": 1, "pitch": 2}]},
                      "segments": [(0, 25, 25)], "pose": neutral})
            models = "pose-goals-residual-500"
        else:
            from inference.pipeline import MotionPipeline

            pipeline = MotionPipeline(device=device)
            pipeline.generate("Nod once and return to the starting pose.", current_pose=neutral)
            revisions = {key: pipeline.config[key]["revision"] for key in ("base", "adapter", "generator")}
            models = pipeline.config["id"]
        reply({"ready": True, "models": models, "revisions": revisions,
               "device": device, "warmup_s": time.monotonic() - started})
        for line in sys.stdin:
            try:
                request = json.loads(line)
                started = time.monotonic()
                if args.pose_goals:
                    trajectory, reference, intent = generate(request)
                    details = {"reference_move": to_move(reference)}
                else:
                    result = pipeline.generate(request["instruction"], current_pose=request["pose"])
                    trajectory, intent = result.trajectory, result.receipt["intent"]
                    details = {"recipe": result.receipt["recipe"]}
                reply({"move": to_move(trajectory), "intent": intent, **details,
                       "generation_s": time.monotonic() - started})
            except ValueError:
                reply({"error": "unsupported_or_infeasible"})
            except Exception:
                reply({"error": "generation_failed"})


if __name__ == "__main__":
    main()

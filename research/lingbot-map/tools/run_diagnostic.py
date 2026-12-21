"""Bounded native-MPS inference; save geometry and measurements without a viewer."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
from types import SimpleNamespace

os.umask(0o077)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import numpy as np
import torch
import torch.nn.functional as functional
import demo
from lingbot_map.utils.geometry import unproject_depth_map_to_point_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--scene", default="loop")
    parser.add_argument("--image-folder", default=None)
    parser.add_argument("--source-kind", choices=["public_example", "browser_camera"], default="public_example")
    parser.add_argument("--mode", choices=["streaming", "windowed"], default="streaming")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--name", default="loop-16")
    parser.add_argument("--kv-window", type=int, default=4)
    parser.add_argument("--scale-frames", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--keyframe-interval", type=int, default=1)
    parser.add_argument("--clear-mps-cache", action="store_true")
    parser.add_argument("--bucket-sdpa", action="store_true")
    args = parser.parse_args()
    if args.bucket_sdpa:
        original_sdpa = functional.scaled_dot_product_attention
        def bucket_sdpa(q, k, v, *a, **kw):
            # Keep MPS attention graph shapes bounded as trajectory tokens grow.
            # Masked padding contributes zero probability; no context is dropped.
            if q.device.type == "mps" and k.shape[-2] != q.shape[-2] and not a and kw.get("attn_mask") is None and not kw.get("is_causal", False):
                count = k.shape[-2]
                capacity = ((count + 2047) // 2048) * 2048
                if capacity != count:
                    k = functional.pad(k, (0, 0, 0, capacity-count))
                    v = functional.pad(v, (0, 0, 0, capacity-count))
                    kw["attn_mask"] = (torch.arange(capacity, device=q.device) < count)[None, None, None, :]
            return original_sdpa(q, k, v, *a, **kw)
        functional.scaled_dot_product_attention = bucket_sdpa
    if not torch.backends.mps.is_available():
        raise RuntimeError("This trial requires native macOS MPS; CPU fallback is disabled.")
    out = ROOT / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    device = torch.device("mps")
    torch.mps.set_per_process_memory_fraction(0.65)
    peak = {"driver_bytes": 0, "tensor_bytes": 0}
    stop = threading.Event()

    def sample_memory():
        while not stop.is_set():
            peak["driver_bytes"] = max(peak["driver_bytes"], torch.mps.driver_allocated_memory())
            peak["tensor_bytes"] = max(peak["tensor_bytes"], torch.mps.current_allocated_memory())
            stop.wait(0.1)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    metadata = {
        "device": str(device), "torch": torch.__version__, "precision": "float32",
        "mps_cpu_fallback": False, "mps_memory_fraction": 0.65,
        "mps_recommended_bytes": torch.mps.recommended_max_memory(),
        "settings": vars(args), "scale_frames": args.scale_frames, "kv_window": args.kv_window,
        "upstream_commit": "7ae07810ddac6f449f856ca0f6260ab3e1dcaa84",
        "mps_patch_commit": "df5e5f02969b558cad7d7adfbc7dce55e7484713",
        "checkpoint": "lingbot-map-long.pt",
        "checkpoint_sha256": "832bc82cbae0bc9bbe946ef5ee1f7226abd8c0e183ccf8beddbb3d133576f409",
    }
    print(json.dumps(metadata, indent=2), flush=True)
    try:
        images, paths, _ = demo.load_images(
            image_folder=args.image_folder or str(ROOT / "app" / "example" / args.scene),
            first_k=args.frames * args.stride, stride=args.stride,
            image_size=args.image_size, patch_size=14,
        )
        metadata["input_shape"] = list(images.shape)
        metadata["source_frames"] = [os.path.relpath(p, ROOT) for p in paths]
        metadata["source_kind"] = args.source_kind
        config = SimpleNamespace(
            # Keep the checkpoint's learned 37x37 positional embedding shape;
            # DINO interpolates it to the actual preprocessed input resolution.
            mode=args.mode, image_size=518, patch_size=14, enable_3d_rope=True,
            max_frame_num=1024, kv_cache_sliding_window=args.kv_window, num_scale_frames=args.scale_frames,
            use_sdpa=True, camera_num_iterations=4,
            model_path=str(ROOT / "checkpoints" / "lingbot-map-long.pt"),
        )
        t = time.perf_counter()
        model = demo.load_model(config, device)
        if args.clear_mps_cache:
            original_forward = model.forward
            def bounded_forward(*a, **kw):
                result = original_forward(*a, **kw)
                torch.mps.synchronize()
                torch.mps.empty_cache()
                return result
            model.forward = bounded_forward
        torch.mps.synchronize()
        metadata["model_load_seconds"] = time.perf_counter() - t
        # Windowed inference moves only the active window to MPS itself.
        # Keep long recordings on CPU instead of pinning every image on MPS.
        # Both patched inference paths accept CPU input and stage each active slice.
        torch.mps.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            if args.mode == "streaming":
                predictions = model.inference_streaming(
                    images, num_scale_frames=args.scale_frames, keyframe_interval=args.keyframe_interval,
                    output_device=torch.device("cpu"),
                )
            else:
                predictions = model.inference_windowed(
                    images, window_size=args.window, overlap_size=4,
                    overlap_keyframes=None, num_scale_frames=args.scale_frames,
                    keyframe_interval=args.keyframe_interval, output_device=torch.device("cpu"),
                )
        torch.mps.synchronize()
        metadata["inference_seconds"] = time.perf_counter() - t
        metadata["inference_fps"] = len(paths) / metadata["inference_seconds"]
        model.clean_kv_cache()
        del model
        torch.mps.empty_cache()
        predictions, images_cpu = demo.postprocess(predictions, images)
        arrays = demo.prepare_for_visualization(predictions, images_cpu)
        arrays = {k: v for k, v in arrays.items() if isinstance(v, np.ndarray)}
        for key in ["depth", "depth_conf", "extrinsic", "intrinsic"]:
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f"Non-finite values in {key}")
        metadata["finite_geometry"] = True
        metadata["positive_depth_fraction"] = float((arrays["depth"] > 0).mean())
        np.savez_compressed(out / "predictions.npz", **arrays)
        points = unproject_depth_map_to_point_map(
            arrays["depth"], arrays["extrinsic"], arrays["intrinsic"]
        )
        colors = np.clip(arrays["images"].transpose(0, 2, 3, 1) * 255, 0, 255).astype(np.uint8)
        confidence = arrays["depth_conf"]
        threshold = float(np.percentile(confidence, 50))
        valid = np.isfinite(points).all(axis=-1) & (confidence >= threshold)
        selected = np.flatnonzero(valid.ravel())[::8]
        xyz = points.reshape(-1, 3)[selected].astype(np.float32)
        rgb = colors.reshape(-1, 3)[selected]
        np.savez_compressed(out / "cloud.npz", points=xyz, colors=rgb)
        import trimesh
        trimesh.points.PointCloud(xyz, colors=rgb).export(out / "cloud.ply")
        metadata["export_points"] = len(xyz)
        metadata["confidence_percentile"] = 50
        metadata["confidence_threshold"] = threshold
        metadata["status"] = "passed_numerical_smoke"
        metadata["quality_scope"] = (
            "Browser camera reconstruction; no metric ground truth or Loopy registration."
            if args.source_kind == "browser_camera" else
            "Public example only; no metric ground truth or room validation."
        )
    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = repr(error)
        raise
    finally:
        stop.set()
        sampler.join(timeout=2)
        metadata["sampled_peak_mps"] = peak
        metadata["max_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        metadata["total_seconds"] = time.perf_counter() - start
        (out / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

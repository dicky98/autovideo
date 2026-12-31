#!/usr/bin/env python3
"""End-to-end acceptance and benchmark script for AutoVideo (Wan 2.2 A14B on H100).

Validates:
  1. GET /api/v1/health (asserts CUDA GPU unless --allow-mock is passed)
  2. Real Text-to-Video generation + SSE/polling + MP4 download + frame motion check
  3. Real Image-to-Video generation + SSE/polling + MP4 download + frame motion check
  4. Prints structured JSON + Markdown benchmark summary (latency, s/step, peak VRAM).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import httpx
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


def make_test_image(path: Path, width: int = 1280, height: int = 720) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yy /= max(1, height - 1)
    xx /= max(1, width - 1)
    r = np.clip(26.0 + 185.0 * (1.0 - yy) * (0.4 + 0.6 * np.sin(xx * 3.14)), 0, 255)
    g = np.clip(32.0 + 125.0 * np.exp(-((xx - 0.52) ** 2 + (yy - 0.42) ** 2) * 8.0) + 45.0 * (1.0 - yy), 0, 255)
    b = np.clip(44.0 + 100.0 * yy, 0, 255)
    img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    draw.ellipse((width // 2 - 140, height // 2 - 140, width // 2 + 140, height // 2 + 140), fill=(235, 165, 68))
    draw.rectangle((width // 2 - 220, height // 2 + 120, width // 2 + 220, height // 2 + 148), fill=(22, 24, 30))
    img.save(path, format="PNG")
    return path


def poll_until_done(client: httpx.Client, base_url: str, job_id: str, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_step = -1
    last_stage = ""
    while time.monotonic() < deadline:
        resp = client.get(f"{base_url}/api/v1/jobs/{job_id}")
        resp.raise_for_status()
        job = resp.json()
        prog = job.get("progress") or {}
        step = int(prog.get("step") or 0)
        total = int(prog.get("total_steps") or 0)
        stage = str(prog.get("stage") or job["status"])
        if step != last_step or stage != last_stage:
            print(
                f"  [{job['mode'].upper()} {job_id}] status={job['status']} "
                f"stage={stage} step={step}/{total} elapsed={prog.get('elapsed_seconds', 0)}s",
                flush=True,
            )
            last_step = step
            last_stage = stage
        if job["status"] == "completed":
            return job
        if job["status"] in {"failed", "cancelled"}:
            raise RuntimeError(f"Job {job_id} ended with {job['status']}: {job.get('error')}")
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for job {job_id} after {timeout_s}s")


def inspect_mp4(path: Path) -> dict[str, Any]:
    reader = imageio.get_reader(str(path), format="FFMPEG")
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps") or 0.0)
        frames: list[np.ndarray] = []
        for idx, frame in enumerate(reader):
            frames.append(np.asarray(frame, dtype=np.float32))
            if idx >= 180:
                break
    finally:
        reader.close()

    if not frames:
        raise RuntimeError(f"MP4 has zero readable frames: {path}")

    h, w = frames[0].shape[:2]
    first_std = float(np.std(frames[0]))
    first_mean = float(np.mean(frames[0]))
    motion_diff = float(np.mean(np.abs(frames[-1] - frames[0]))) if len(frames) > 1 else 0.0

    if first_mean < 1.0 or first_std < 1.0:
        raise RuntimeError(f"MP4 frame 0 looks blank/black (mean={first_mean:.2f}, std={first_std:.2f}): {path}")
    if len(frames) > 1 and motion_diff < 0.25:
        raise RuntimeError(f"MP4 appears static (first/last mean abs diff={motion_diff:.3f}): {path}")

    return {
        "path": str(path),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
        "width": w,
        "height": h,
        "frame_count": len(frames),
        "fps": fps,
        "duration_s": round(len(frames) / fps, 3) if fps > 0 else None,
        "frame0_mean": round(first_mean, 2),
        "frame0_std": round(first_std, 2),
        "motion_diff_first_last": round(motion_diff, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate AutoVideo Wan 2.2 A14B T2V & I2V service")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/validation"))
    parser.add_argument("--image", type=Path, default=None, help="Optional input image for I2V test")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--allow-mock", action="store_true", help="Allow running validation against CPU mock engine")
    parser.add_argument("--json-report", type=Path, default=None)
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    input_img_path = args.image or make_test_image(args.out_dir / "i2v_test_input.png", args.width, args.height)

    results: dict[str, Any] = {"base_url": base_url}

    with httpx.Client(timeout=60.0) as client:
        print("1) Checking /api/v1/health ...")
        h_resp = client.get(f"{base_url}/api/v1/health")
        h_resp.raise_for_status()
        health = h_resp.json()
        results["health"] = health
        print(
            f"   status={health['status']} backend={health['engine_backend']} "
            f"memory_mode={health['memory_mode']} gpu={health['gpu'].get('device_name')}"
        )
        if not args.allow_mock and (health["engine_backend"] != "wan22" or not health["gpu"].get("available")):
            print("ERROR: Expected real CUDA wan22 backend (pass --allow-mock for CPU dry-run).", file=sys.stderr)
            return 1

        print("\n2) Running Text-to-Video test...")
        t2v_payload = {
            "prompt": (
                "Cinematic slow push-in shot of a golden sunrise over misty alpine peaks, "
                "pine trees swaying gently in crisp morning wind, dramatic volumetric sunlight, 35mm film."
            ),
            "width": args.width,
            "height": args.height,
            "num_frames": args.num_frames,
            "num_inference_steps": args.steps,
            "guidance_scale": 4.0,
            "guidance_scale_2": 3.0,
            "seed": 42,
        }
        r = client.post(f"{base_url}/api/v1/videos/text-to-video", json=t2v_payload)
        r.raise_for_status()
        t2v_job = poll_until_done(client, base_url, r.json()["job_id"], args.timeout)
        t2v_mp4 = args.out_dir / f"t2v_{t2v_job['job_id']}.mp4"
        with client.stream("GET", f"{base_url}{t2v_job['video_url']}") as vr:
            vr.raise_for_status()
            t2v_mp4.write_bytes(vr.read())
        t2v_stats = inspect_mp4(t2v_mp4)
        results["t2v"] = {"job": t2v_job["metrics"], "video": t2v_stats}

        print("\n3) Running Image-to-Video test...")
        with input_img_path.open("rb") as f:
            r2 = client.post(
                f"{base_url}/api/v1/videos/image-to-video",
                data={
                    "prompt": "Gentle camera push-in, warm sunlight rippling across the scene, subtle atmospheric motion.",
                    "num_frames": str(args.num_frames),
                    "num_inference_steps": str(args.steps),
                    "guidance_scale": "3.5",
                    "seed": "42",
                },
                files={"image": (input_img_path.name, f, "image/png")},
            )
        r2.raise_for_status()
        i2v_job = poll_until_done(client, base_url, r2.json()["job_id"], args.timeout)
        i2v_mp4 = args.out_dir / f"i2v_{i2v_job['job_id']}.mp4"
        with client.stream("GET", f"{base_url}{i2v_job['video_url']}") as vr:
            vr.raise_for_status()
            i2v_mp4.write_bytes(vr.read())
        i2v_stats = inspect_mp4(i2v_mp4)
        results["i2v"] = {"job": i2v_job["metrics"], "video": i2v_stats}

    print("\n=== AutoVideo Validation Benchmark Report ===")
    print("| Mode | Resolution | Frames | Duration | Latency (s) | s/step | Peak VRAM (GB) | File (MB) | Motion Diff |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for mode in ("t2v", "i2v"):
        jm = results[mode]["job"]
        vs = results[mode]["video"]
        vram = f"{jm['peak_vram_gb']:.2f}" if jm.get("peak_vram_gb") is not None else "N/A (CPU)"
        print(
            f"| {mode.upper()} | {vs['width']}x{vs['height']} | {vs['frame_count']} | "
            f"{vs['duration_s']}s | {jm['inference_seconds']} | {jm['seconds_per_step']} | "
            f"{vram} | {vs['file_size_mb']} | {vs['motion_diff_first_last']} |"
        )

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_report}")

    print("\nVALIDATION PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

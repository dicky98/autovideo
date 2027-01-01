#!/usr/bin/env python3
"""CLI to render Buddhist cultural stories shot-by-shot using Wan 2.2 T2V-A14B or Mock engine."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autovideo.story_renderer import _build_engine, render_story_pipeline  # noqa: E402
from autovideo.storyboard import parse_storyboard_markdown  # noqa: E402


def _parse_story_ids(single: int | None, multi: str | None) -> list[int]:
    if multi:
        ids: list[int] = []
        for token in multi.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                lo, hi = token.split("-", 1)
                ids.extend(range(int(lo), int(hi) + 1))
            else:
                ids.append(int(token))
        return ids
    return [single if single is not None else 1]


_SIGNED_RATE_RE = re.compile(r"[+-]?\d+(?:\.\d+)?%?")


def _normalize_cli_argv(argv: list[str] | None = None) -> list[str]:
    raw = list(sys.argv[1:] if argv is None else argv)
    normalized: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok == "--tts-rate" and i + 1 < len(raw) and _SIGNED_RATE_RE.fullmatch(raw[i + 1]):
            normalized.append(f"{tok}={raw[i + 1]}")
            i += 2
            continue
        normalized.append(tok)
        i += 1
    return normalized


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Render storyboard stories shot-by-shot (vertical 9:16).")
    parser.add_argument(
        "--storyboard",
        type=Path,
        default=REPO_ROOT / "storyboards" / "batch2_buddhist_stories.md",
        help="Path to storyboard Markdown file.",
    )
    parser.add_argument(
        "--model-variant",
        choices=["t2v-a14b", "ti2v-5b"],
        default="t2v-a14b",
        help="Wan 2.2 model variant: t2v-a14b (A100/H100) or ti2v-5b (L4 24GB native 720p@24fps).",
    )
    parser.add_argument("--story", type=int, default=None, help="Single story ID to render (default: 1).")
    parser.add_argument("--stories", type=str, default=None, help="Comma/range list of story IDs (e.g. '1,5,9').")
    parser.add_argument("--variant", choices=["60s", "3min"], default="60s", help="Story duration variant.")
    parser.add_argument("--engine", choices=["auto", "wan22", "mock"], default="auto", help="Generation backend.")
    parser.add_argument(
        "--memory-mode",
        choices=["auto", "model_cpu_offload", "gpu_resident", "dynamic_swap", "group_offload"],
        default="auto",
        help="Wan 2.2 memory mode (auto-selects optimal mode for model & VRAM).",
    )
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models", help="Local models directory.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "stories", help="Output directory.")
    parser.add_argument("--width", type=int, default=None, help="Output video width (auto by model variant).")
    parser.add_argument("--height", type=int, default=None, help="Output video height (auto by model variant).")
    parser.add_argument("--steps", type=int, default=40, help="Inference steps per shot.")
    parser.add_argument("--fps", type=int, default=None, help="Output video FPS (16 for A14B, 24 for TI2V-5B).")
    parser.add_argument("--max-frames", type=int, default=None, help="Max Wan 2.2 frames per shot (81 A14B, 121 TI2V-5B).")
    parser.add_argument("--guidance-scale", type=float, default=None, help="CFG scale (4.0 A14B, 5.0 TI2V-5B).")
    parser.add_argument("--guidance-scale-2", type=float, default=None, help="Low-noise CFG (A14B MoE only).")
    parser.add_argument("--flow-shift", type=float, default=None, help="UniPC flow_shift override.")
    parser.add_argument("--seed", type=int, default=202601, help="Base seed.")
    parser.add_argument("--no-tts", action="store_true", help="Disable edge-tts narration synthesis.")
    parser.add_argument("--tts-voice", type=str, default="zh-CN-YunxiNeural", help="edge-tts Chinese voice name.")
    parser.add_argument("--tts-rate", type=str, default="-12%", help="edge-tts speaking rate.")
    parser.add_argument("--bgm", type=Path, default=None, help="Optional instrumental BGM audio file (mixed at -18dB).")
    parser.add_argument("--max-shots", type=int, default=None, help="Limit number of shots (for smoke tests).")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate shots even if cached files exist.")
    args = parser.parse_args(_normalize_cli_argv(argv))

    if args.model_variant == "ti2v-5b":
        t2v_model_subdir = "Wan2.2-TI2V-5B-Diffusers"
        width = args.width if args.width is not None else 704
        height = args.height if args.height is not None else 1280
        fps = args.fps if args.fps is not None else 24
        max_frames = args.max_frames if args.max_frames is not None else 121
        guidance_scale = args.guidance_scale if args.guidance_scale is not None else 5.0
        guidance_scale_2 = None
        flow_shift = args.flow_shift if args.flow_shift is not None else 5.0
        if width % 32 != 0:
            snapped = max(32, (width // 32) * 32)
            logging.warning("TI2V-5B requires width divisible by 32; snapping %d -> %d", width, snapped)
            width = snapped
        if height % 32 != 0:
            snapped = max(32, (height // 32) * 32)
            logging.warning("TI2V-5B requires height divisible by 32; snapping %d -> %d", height, snapped)
            height = snapped
    else:
        t2v_model_subdir = "Wan2.2-T2V-A14B-Diffusers"
        width = args.width if args.width is not None else 720
        height = args.height if args.height is not None else 1280
        fps = args.fps if args.fps is not None else 16
        max_frames = args.max_frames if args.max_frames is not None else 81
        guidance_scale = args.guidance_scale if args.guidance_scale is not None else 4.0
        guidance_scale_2 = args.guidance_scale_2 if args.guidance_scale_2 is not None else 3.0
        flow_shift = args.flow_shift

    batch = parse_storyboard_markdown(args.storyboard)
    story_ids = _parse_story_ids(args.story, args.stories)

    engine = _build_engine(
        engine_mode=args.engine,
        memory_mode=args.memory_mode,
        models_dir=args.models_dir,
        outputs_dir=args.output_dir,
        fps=fps,
        t2v_model_subdir=t2v_model_subdir,
        mock_step_delay_s=0.0,
    )

    try:
        manifests = []
        for sid in story_ids:
            story = batch.get_story(sid)
            manifest = render_story_pipeline(
                story,
                variant=args.variant,
                output_dir=args.output_dir,
                engine=engine,
                models_dir=args.models_dir,
                t2v_model_subdir=t2v_model_subdir,
                width=width,
                height=height,
                steps=args.steps,
                fps=fps,
                max_frames=max_frames,
                guidance_scale=guidance_scale,
                guidance_scale_2=guidance_scale_2,
                flow_shift=flow_shift,
                base_seed=args.seed,
                enable_tts=not args.no_tts,
                tts_voice=args.tts_voice,
                tts_rate=args.tts_rate,
                bgm_path=args.bgm,
                max_shots=args.max_shots,
                overwrite=args.overwrite,
            )
            manifests.append(manifest)
            print(
                f"DONE Story {sid:02d} ({args.variant}, {args.model_variant}): {manifest['shot_count']} shots, "
                f"{manifest['total_duration_s']:.2f}s, TTS={manifest['tts_segments_synthesized']}/{manifest['shot_count']} "
                f"-> {manifest['final_video_path']}"
            )
    finally:
        engine.unload()

    summary_path = args.output_dir / "last_render_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(manifests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

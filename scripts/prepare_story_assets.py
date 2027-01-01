#!/usr/bin/env python3
"""Pre-generate Chinese TTS narration, full audition MP3s, and ASS/SRT subtitles, with idempotent Drive upload."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autovideo.story_renderer import (  # noqa: E402
    SubtitleEntry,
    build_ass_subtitles,
    build_subtitle_entries_for_shot,
    compute_wan_num_frames,
    distribute_narration_across_shots,
    ffprobe_duration,
    synthesize_tts_segment,
)
from autovideo.storyboard import StorySpec, parse_storyboard_markdown  # noqa: E402

logger = logging.getLogger(__name__)

_FOLDER_ID_RE = re.compile(r"\(ID:\s*([A-Za-z0-9_-]+)\)")


def parse_story_selection(raw: str, available_ids: list[int]) -> list[int]:
    """Parse 'all', '1-4', or '1,3,4' into ordered unique story IDs."""
    text = raw.strip().lower()
    if text == "all":
        return sorted(available_ids)
    out: list[int] = []
    seen: set[int] = set()
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            for sid in range(int(lo_s), int(hi_s) + 1):
                if sid not in seen:
                    out.append(sid)
                    seen.add(sid)
        else:
            sid = int(token)
            if sid not in seen:
                out.append(sid)
                seen.add(sid)
    return out


def extract_drive_id(output: str) -> str:
    """Extract Drive file/folder ID from JSON or plain-text gdrive CLI output."""
    text = output.strip()
    m = _FOLDER_ID_RE.search(text)
    if m:
        return m.group(1)
    try:
        data = json.loads(text)
        if isinstance(data, dict) and data.get("id"):
            return str(data["id"])
    except json.JSONDecodeError:
        pass
    raise RuntimeError(f"Could not extract Drive ID from gdrive output: {text!r}")


def run_gdrive(args: list[str], *, max_attempts: int = 5) -> str:
    """Execute gdrive CLI with exponential backoff on transient/quota errors."""
    backoffs = (3, 6, 12, 24)
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        proc = subprocess.run(
            ["gdrive", *args],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return proc.stdout
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        last_err = combined
        is_transient = any(
            k in combined.lower()
            for k in ("403", "429", "quota", "ratelimit", "timeout", "temporarily", "connection", "500", "502", "503")
        )
        if attempt < max_attempts and is_transient:
            delay = backoffs[min(attempt - 1, len(backoffs) - 1)]
            logger.warning("Transient gdrive error on %s (attempt %d/%d), sleeping %ds: %s", args, attempt, max_attempts, delay, combined[:220])
            time.sleep(delay)
            continue
        break
    raise RuntimeError(f"gdrive failed ({' '.join(args)}): {last_err}")


def list_drive_children(folder_id: str) -> dict[str, dict[str, Any]]:
    """List direct children of a Drive folder mapped by name -> item dict."""
    raw = run_gdrive(["readonly", "ls", folder_id, "--max", "200", "--json"])
    items = json.loads(raw) if raw.strip() else []
    result: dict[str, dict[str, Any]] = {}
    for item in items:
        name = item.get("name")
        if name:
            result[str(name)] = item
    return result


def ensure_drive_folder(parent_id: str, name: str, children_cache: dict[str, dict[str, Any]] | None = None) -> str:
    """Find or create a Drive subfolder under parent_id (never uses search API)."""
    existing = children_cache if children_cache is not None else list_drive_children(parent_id)
    if name in existing and existing[name].get("mimeType") == "application/vnd.google-apps.folder":
        return str(existing[name]["id"])
    out = run_gdrive(["mutate", "mkdir", name, "--parent", parent_id, "--json"])
    folder_id = extract_drive_id(out)
    if children_cache is not None:
        children_cache[name] = {
            "id": folder_id,
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
        }
    time.sleep(0.15)
    return folder_id


def upload_file_if_missing(
    local_path: Path,
    parent_id: str,
    existing_map: dict[str, dict[str, Any]],
) -> tuple[str, bool]:
    """Upload local_path to parent_id if missing or size differs; returns (file_id, skipped)."""
    local_size = local_path.stat().st_size
    item = existing_map.get(local_path.name)
    if item is not None:
        remote_size = int(item.get("size") or -1)
        if remote_size == local_size:
            return str(item["id"]), True
        # Remove mismatched/old version only for non-folder files we own inside renders/
        run_gdrive(["mutate", "update", str(item["id"]), str(local_path)])
        existing_map[local_path.name]["size"] = str(local_size)
        time.sleep(0.15)
        return str(item["id"]), False

    out = run_gdrive(["mutate", "upload", str(local_path), "--parent", parent_id, "--json"])
    file_id = extract_drive_id(out)
    existing_map[local_path.name] = {"id": file_id, "name": local_path.name, "size": str(local_size)}
    time.sleep(0.15)
    return file_id, False


def _synthesize_with_retries(
    text: str,
    out_mp3: Path,
    *,
    voice: str,
    rate: str,
    overwrite: bool,
    max_attempts: int = 3,
) -> tuple[float, bool]:
    """Reuse existing valid MP3 or synthesize via edge-tts with backoff retries."""
    if not overwrite and out_mp3.is_file() and out_mp3.stat().st_size >= 256:
        try:
            dur = ffprobe_duration(out_mp3)
            if dur > 0.1:
                return dur, True
        except Exception:
            pass

    backoffs = (2, 5)
    for attempt in range(1, max_attempts + 1):
        dur = synthesize_tts_segment(text, out_mp3, voice=voice, rate=rate)
        if dur is not None and dur > 0.1:
            time.sleep(0.15)
            return dur, False
        if attempt < max_attempts:
            delay = backoffs[min(attempt - 1, len(backoffs) - 1)]
            logger.warning("TTS retry %d/%d in %ds for %s", attempt, max_attempts, delay, out_mp3.name)
            time.sleep(delay)

    raise RuntimeError(f"TTS synthesis failed after {max_attempts} attempts for {out_mp3}")


def concat_narration_with_pauses(
    segment_paths: list[Path],
    segment_durs: list[float],
    out_mp3: Path,
    *,
    pause_s: float = 0.35,
) -> float:
    """Concatenate shot MP3 segments with exact inter-shot silence into a full audition MP3."""
    if not segment_paths:
        raise ValueError("Cannot concatenate zero narration segments.")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_mp3.parent / "_audio_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    list_lines: list[str] = []
    padded_files: list[Path] = []
    try:
        for idx, (seg_path, seg_dur) in enumerate(zip(segment_paths, segment_durs), start=1):
            padded = tmp_dir / f"pad_{idx:02d}.wav"
            target_dur = round(seg_dur + pause_s, 3)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(seg_path),
                    "-af",
                    f"apad=whole_dur={target_dur:.3f}",
                    "-t",
                    f"{target_dur:.3f}",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(padded),
                ],
                check=True,
                capture_output=True,
            )
            padded_files.append(padded)
            esc = str(padded.resolve()).replace("'", "'\\''")
            list_lines.append(f"file '{esc}'\n")

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text("".join(list_lines), encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c:a",
                "libmp3lame",
                "-q:a",
                "2",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(out_mp3),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        for p in padded_files:
            if p.exists():
                p.unlink()
        ct = tmp_dir / "concat.txt"
        if ct.exists():
            ct.unlink()
        if tmp_dir.exists():
            try:
                tmp_dir.rmdir()
            except OSError:
                pass

    return ffprobe_duration(out_mp3)


def prepare_story_variant_assets(
    story: StorySpec,
    *,
    variant: str,
    output_dir: Path,
    tts_voice: str = "zh-CN-YunxiNeural",
    tts_rate: str = "-12%",
    pause_s: float = 0.35,
    width: int = 720,
    height: int = 1280,
    fps: int = 16,
    max_frames: int = 81,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate TTS MP3s, full audition MP3, ASS/SRT subtitles, and assets_manifest.json for one story/variant."""
    selected_shots = story.shots_60s if variant == "60s" else list(story.shots)
    if not selected_shots:
        raise ValueError(f"Story {story.story_id} has no shots for variant {variant!r}")

    narration_source = story.narration_60s if variant == "60s" else story.narration_3min
    chunks = distribute_narration_across_shots(narration_source, selected_shots, variant=variant)

    story_dir = output_dir / f"story_{story.story_id:02d}_{variant}"
    tts_dir = story_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)

    shot_records: list[dict[str, Any]] = []
    segment_paths: list[Path] = []
    segment_durs: list[float] = []
    all_subs: list[SubtitleEntry] = []
    cursor_s = 0.0
    reused_count = 0

    for shot, text in zip(selected_shots, chunks):
        out_mp3 = tts_dir / f"shot_{shot.shot_id:02d}.mp3"
        tts_dur, reused = _synthesize_with_retries(
            text,
            out_mp3,
            voice=tts_voice,
            rate=tts_rate,
            overwrite=overwrite,
        )
        if reused:
            reused_count += 1
        target_dur = round(tts_dur + pause_s, 3)
        wan_frames = compute_wan_num_frames(target_dur, fps=fps, max_frames=max_frames)

        all_subs.extend(
            build_subtitle_entries_for_shot(
                narration=text,
                subtitle_lines=shot.subtitle_lines,
                start_s=cursor_s,
                speech_dur_s=tts_dur,
                max_chars=14,
            )
        )
        cursor_s += target_dur
        segment_paths.append(out_mp3)
        segment_durs.append(tts_dur)
        shot_records.append(
            {
                "shot_id": shot.shot_id,
                "timestamp": shot.timestamp,
                "narration": text,
                "tts_path": str(out_mp3),
                "tts_duration_s": round(tts_dur, 3),
                "target_duration_s": target_dur,
                "wan_frames": wan_frames,
                "reused_cache": reused,
                "subtitle_lines": shot.subtitle_lines,
            }
        )

    ass_path = story_dir / "subtitles.ass"
    srt_path = story_dir / "subtitles.srt"
    build_ass_subtitles(all_subs, width=width, height=height, out_ass=ass_path, out_srt=srt_path)

    full_mp3 = story_dir / f"story_{story.story_id:02d}_{variant}_narration.mp3"
    full_dur = concat_narration_with_pauses(segment_paths, segment_durs, full_mp3, pause_s=pause_s)

    manifest: dict[str, Any] = {
        "story_id": story.story_id,
        "title": story.title,
        "variant": variant,
        "shot_count": len(shot_records),
        "tts_segments_synthesized": len(shot_records),
        "tts_segments_reused": reused_count,
        "tts_voice": tts_voice,
        "tts_rate": tts_rate,
        "pause_s": pause_s,
        "width": width,
        "height": height,
        "total_duration_s": round(full_dur, 3),
        "narration_mp3_path": str(full_mp3),
        "ass_subtitles_path": str(ass_path),
        "srt_subtitles_path": str(srt_path),
        "tts_pronunciation_notes": story.tts_pronunciation_notes,
        "music_notes": story.music_notes,
        "titles": story.titles,
        "tags": story.tags,
        "comment_hook": story.comment_hook,
        "publishing_note": "发布时请勾选平台「AI 生成内容」声明；画面不含可读文字或佛像特写。",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shots": shot_records,
    }
    manifest_path = story_dir / "assets_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def upload_story_assets_to_drive(
    manifest: dict[str, Any],
    renders_folder_id: str,
    renders_children: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Upload one story/variant asset pack idempotently under autovideo/renders/."""
    story_dir_name = f"story_{manifest['story_id']:02d}_{manifest['variant']}"
    story_folder_id = ensure_drive_folder(renders_folder_id, story_dir_name, renders_children)
    story_children = list_drive_children(story_folder_id)
    tts_folder_id = ensure_drive_folder(story_folder_id, "tts", story_children)
    tts_children = list_drive_children(tts_folder_id)

    uploaded = 0
    skipped = 0
    for shot in manifest["shots"]:
        mp3_path = Path(shot["tts_path"])
        _, was_skipped = upload_file_if_missing(mp3_path, tts_folder_id, tts_children)
        if was_skipped:
            skipped += 1
        else:
            uploaded += 1

    story_dir = Path(manifest["narration_mp3_path"]).parent
    for fname in (
        f"story_{manifest['story_id']:02d}_{manifest['variant']}_narration.mp3",
        "subtitles.ass",
        "subtitles.srt",
        "assets_manifest.json",
    ):
        _, was_skipped = upload_file_if_missing(story_dir / fname, story_folder_id, story_children)
        if was_skipped:
            skipped += 1
        else:
            uploaded += 1

    return {
        "drive_story_folder_id": story_folder_id,
        "drive_story_folder_url": f"https://drive.google.com/drive/folders/{story_folder_id}",
        "drive_uploaded": uploaded,
        "drive_skipped": skipped,
    }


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
    parser = argparse.ArgumentParser(description="Pre-generate Chinese TTS & ASS/SRT subtitles and upload to Drive.")
    parser.add_argument(
        "--storyboard",
        type=Path,
        default=REPO_ROOT / "storyboards" / "batch2_buddhist_stories.md",
    )
    parser.add_argument("--stories", type=str, default="all", help="Story IDs: 'all', '1-4', or '1,3'.")
    parser.add_argument("--variants", type=str, default="60s,3min", help="Comma-separated variants.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "pregenerated_renders")
    parser.add_argument("--tts-voice", type=str, default="zh-CN-YunxiNeural")
    parser.add_argument("--tts-rate", type=str, default="-12%")
    parser.add_argument("--pause-s", type=float, default=0.35)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--upload-drive", action="store_true")
    parser.add_argument("--drive-root-id", type=str, default="1PCcu-gwGM6KR9Tf2jS26MwfDXro26TEL")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(_normalize_cli_argv(argv))

    batch = parse_storyboard_markdown(args.storyboard)
    available = [s.story_id for s in batch.stories]
    story_ids = parse_story_selection(args.stories, available)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in {"60s", "3min"}:
            raise ValueError(f"Unsupported variant: {v!r}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    renders_folder_id: str | None = None
    renders_children: dict[str, dict[str, Any]] | None = None
    if args.upload_drive:
        root_children = list_drive_children(args.drive_root_id)
        renders_folder_id = ensure_drive_folder(args.drive_root_id, "renders", root_children)
        renders_children = list_drive_children(renders_folder_id)
        logger.info("Drive renders folder ready: %s (id=%s)", f"https://drive.google.com/drive/folders/{renders_folder_id}", renders_folder_id)

    results: list[dict[str, Any]] = []
    # Outer loop variants -> ensures story_01_60s completes and uploads FIRST for Colab A100 reuse!
    for variant in variants:
        for sid in story_ids:
            story = batch.get_story(sid)
            logger.info("=== Preparing Story %02d (%s) · %s ===", sid, variant, story.title)
            manifest = prepare_story_variant_assets(
                story,
                variant=variant,
                output_dir=args.output_dir,
                tts_voice=args.tts_voice,
                tts_rate=args.tts_rate,
                pause_s=args.pause_s,
                width=args.width,
                height=args.height,
                overwrite=args.overwrite,
            )
            if args.upload_drive and renders_folder_id is not None and renders_children is not None:
                drive_info = upload_story_assets_to_drive(manifest, renders_folder_id, renders_children)
                manifest.update(drive_info)
                logger.info(
                    "Uploaded Story %02d (%s) -> Drive %s (uploaded=%d, skipped=%d)",
                    sid,
                    variant,
                    drive_info["drive_story_folder_id"],
                    drive_info["drive_uploaded"],
                    drive_info["drive_skipped"],
                )
            results.append(manifest)
            print(
                f"READY Story {sid:02d} ({variant}): {manifest['shot_count']} shots, "
                f"{manifest['total_duration_s']:.2f}s, TTS={manifest['tts_segments_synthesized']}/{manifest['shot_count']} "
                f"(reused={manifest['tts_segments_reused']})"
            )

    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tts_voice": args.tts_voice,
        "tts_rate": args.tts_rate,
        "pause_s": args.pause_s,
        "renders_folder_id": renders_folder_id,
        "renders_folder_url": f"https://drive.google.com/drive/folders/{renders_folder_id}" if renders_folder_id else None,
        "total_packs": len(results),
        "total_shot_segments": sum(r["shot_count"] for r in results),
        "packs": [
            {
                "story_id": r["story_id"],
                "title": r["title"],
                "variant": r["variant"],
                "shot_count": r["shot_count"],
                "total_duration_s": r["total_duration_s"],
                "tts_segments_synthesized": r["tts_segments_synthesized"],
                "drive_story_folder_id": r.get("drive_story_folder_id"),
                "drive_story_folder_url": r.get("drive_story_folder_url"),
                "drive_uploaded": r.get("drive_uploaded"),
                "drive_skipped": r.get("drive_skipped"),
            }
            for r in results
        ],
    }
    summary_path = args.output_dir / "pregenerated_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.upload_drive and renders_folder_id is not None and renders_children is not None:
        upload_file_if_missing(summary_path, renders_folder_id, renders_children)
        logger.info("Uploaded pregenerated_summary.json to Drive renders folder %s", renders_folder_id)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shot-by-shot vertical 9:16 story renderer for Wan 2.2 T2V-A14B and Mock engines."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any

from .config import EngineMode, MemoryMode, Settings
from .engine import BaseVideoEngine, GenerationInput, MockVideoEngine, Wan22Engine
from .schemas import resolve_flow_shift
from .storyboard import ShotSpec, StorySpec

logger = logging.getLogger(__name__)

_PUNCT_SPLIT_RE = re.compile(r"([，。！？；：、—…]+)")


@dataclass(slots=True)
class SubtitleEntry:
    start_s: float
    end_s: float
    text: str


@dataclass(slots=True)
class RenderedShotRecord:
    shot_id: int
    timestamp: str
    is_60s: bool
    narration: str
    t2v_prompt: str
    seed: int
    raw_num_frames: int
    raw_duration_s: float
    target_duration_s: float
    tts_duration_s: float | None
    tts_path: str | None
    shot_video_path: str
    fitted_video_path: str
    resumed: bool
    inference_seconds: float | None = None
    peak_vram_gb: float | None = None


def compute_wan_num_frames(
    duration_s: float,
    fps: int = 16,
    min_frames: int = 49,
    max_frames: int = 81,
) -> int:
    """Return a Wan 2.2 valid frame count ((n - 1) % 4 == 0) matching duration_s at fps."""
    min_valid = max(5, 4 * round((min_frames - 1) / 4) + 1)
    max_valid = max(min_valid, 4 * round((max_frames - 1) / 4) + 1)
    target = max(1.0, float(duration_s) * float(fps))
    snapped = 4 * round((target - 1.0) / 4.0) + 1
    return int(min(max_valid, max(min_valid, snapped)))


def ffprobe_duration(media_path: Path) -> float:
    """Query exact media duration in seconds using ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip())


def ffprobe_video_stream(media_path: Path) -> dict[str, Any]:
    """Return basic video stream metadata from ffprobe for verification."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _count_chars(text: str) -> int:
    return len(re.sub(r"[\s，。！？；：、“”‘’（）()—…《》·,.;:!?\"'`\-/\\]+", "", text))


def distribute_narration_across_shots(
    narration_text: str,
    shots: list[ShotSpec],
    variant: str,
) -> list[str]:
    """Map narration text cleanly onto the selected shots without dropping or duplicating words."""
    if not shots:
        return []
    if variant == "3min" or not narration_text.strip():
        return [s.narration.strip() for s in shots]

    # For 60s mode, split the official concise narration script across the retained ★ shots.
    lines = [ln.strip() for ln in narration_text.splitlines() if ln.strip()]
    if len(lines) < len(shots):
        # Expand on major sentence punctuation to fill every shot cleanly.
        expanded: list[str] = []
        for ln in lines:
            parts = [p.strip() for p in re.split(r"(?<=[。！？；])", ln) if p.strip()]
            expanded.extend(parts or [ln])
        lines = expanded
    if len(lines) < len(shots):
        expanded = []
        for ln in lines:
            parts = [p.strip() for p in re.split(r"(?<=[，、])", ln) if p.strip()]
            expanded.extend(parts or [ln])
        lines = expanded

    n_shots = len(shots)
    if len(lines) <= n_shots:
        return lines + [""] * (n_shots - len(lines))

    weights = [_count_chars(ln) or 1 for ln in lines]
    total_w = sum(weights)
    chunks: list[str] = []
    idx = 0
    cum_w = 0
    for s_idx in range(n_shots):
        remaining_shots = n_shots - s_idx - 1
        if remaining_shots == 0:
            chunks.append("".join(lines[idx:]))
            break
        target_cum = total_w * (s_idx + 1) / n_shots
        part: list[str] = []
        while idx < len(lines) - remaining_shots:
            part.append(lines[idx])
            cum_w += weights[idx]
            idx += 1
            if cum_w >= target_cum:
                break
        chunks.append("".join(part))
    return chunks


def _wrap_single_chunk(text: str, max_chars: int = 14) -> list[str]:
    clean = re.sub(r"\s+", "", text).strip("，、；：")
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    pieces = _PUNCT_SPLIT_RE.split(clean)
    clauses: list[str] = []
    buf = ""
    for p in pieces:
        if not p:
            continue
        if _PUNCT_SPLIT_RE.fullmatch(p):
            buf += p
            clauses.append(buf)
            buf = ""
        else:
            if buf:
                clauses.append(buf)
            buf = p
    if buf:
        clauses.append(buf)

    out: list[str] = []
    cur = ""
    for cl in clauses:
        cl_stripped = cl.strip("，、；：")
        if not cl_stripped:
            continue
        if len(cl_stripped) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            for i in range(0, len(cl_stripped), max_chars):
                out.append(cl_stripped[i : i + max_chars])
        elif not cur:
            cur = cl_stripped
        elif len(cur) + len(cl_stripped) <= max_chars:
            cur += cl_stripped
        else:
            out.append(cur)
            cur = cl_stripped
    if cur:
        out.append(cur)
    return out


def build_subtitle_entries_for_shot(
    narration: str,
    subtitle_lines: list[str],
    start_s: float,
    speech_dur_s: float,
    max_chars: int = 14,
) -> list[SubtitleEntry]:
    """Generate timed subtitle entries for a single shot capped at <= max_chars per display line."""
    source_text = narration.strip()
    lines: list[str] = []
    if source_text:
        lines = _wrap_single_chunk(source_text, max_chars=max_chars)
    elif subtitle_lines:
        for sl in subtitle_lines:
            lines.extend(_wrap_single_chunk(sl, max_chars=max_chars))
    if not lines or speech_dur_s <= 0.1:
        return []

    weights = [max(1, len(ln)) for ln in lines]
    total_w = float(sum(weights))
    entries: list[SubtitleEntry] = []
    cursor = start_s
    for i, (ln, w) in enumerate(zip(lines, weights)):
        seg_dur = speech_dur_s * (w / total_w)
        seg_end = (start_s + speech_dur_s) if i == len(lines) - 1 else (cursor + seg_dur)
        entries.append(SubtitleEntry(start_s=cursor, end_s=max(cursor + 0.2, seg_end), text=ln))
        cursor = seg_end
    return entries


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_ass_subtitles(
    entries: list[SubtitleEntry],
    width: int,
    height: int,
    out_ass: Path,
    out_srt: Path,
    font_name: str = "Noto Sans CJK SC",
) -> None:
    """Write large elderly-friendly vertical ASS and SRT subtitle files."""
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_srt.parent.mkdir(parents=True, exist_ok=True)

    font_size = max(16, int(round(height * 0.044)))
    outline = max(2, int(round(height * 0.0028)))
    margin_v = int(round(height * 0.12))
    margin_lr = max(16, int(round(width * 0.06)))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,1,0,1,{outline},1,2,{margin_lr},{margin_lr},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    ass_lines = [header]
    srt_blocks: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        safe_txt = entry.text.replace("{", "(").replace("}", ")").replace("\n", "\\N")
        ass_lines.append(
            f"Dialogue: 0,{_fmt_ass_time(entry.start_s)},{_fmt_ass_time(entry.end_s)},Default,,0,0,0,,{safe_txt}\n"
        )
        srt_blocks.append(
            f"{idx}\n{_fmt_srt_time(entry.start_s)} --> {_fmt_srt_time(entry.end_s)}\n{entry.text}\n"
        )

    out_ass.write_text("".join(ass_lines), encoding="utf-8")
    out_srt.write_text("\n".join(srt_blocks), encoding="utf-8")


async def _edge_tts_save(text: str, out_mp3: Path, voice: str, rate: str) -> None:
    import edge_tts  # type: ignore[import-not-found]

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_mp3))


def synthesize_tts_segment(
    text: str,
    out_mp3: Path,
    voice: str = "zh-CN-YunxiNeural",
    rate: str = "-12%",
) -> float | None:
    """Synthesize Chinese narration MP3 via edge-tts and return duration in seconds, or None on failure."""
    clean = text.strip()
    if not clean:
        return None
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_mp3.with_suffix(".tmp.mp3")
    if tmp_mp3.exists():
        tmp_mp3.unlink()
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(_edge_tts_save(clean, tmp_mp3, voice=voice, rate=rate))
        else:
            # Running inside an active loop (unlikely in CLI, safe in tests/notebooks)
            err: list[BaseException] = []

            def _runner() -> None:
                try:
                    asyncio.run(_edge_tts_save(clean, tmp_mp3, voice=voice, rate=rate))
                except BaseException as exc:  # pragma: no cover - defensive
                    err.append(exc)

            t = threading.Thread(target=_runner, daemon=True)
            t.start()
            t.join()
            if err:
                raise err[0]

        if not tmp_mp3.is_file() or tmp_mp3.stat().st_size < 256:
            logger.warning("TTS output empty for text snippet: %s", clean[:24])
            if tmp_mp3.exists():
                tmp_mp3.unlink()
            return None
        dur = ffprobe_duration(tmp_mp3)
        tmp_mp3.replace(out_mp3)
        return dur
    except Exception as exc:
        logger.warning("TTS unavailable or failed (%s); falling back to silent timing.", exc)
        if tmp_mp3.exists():
            tmp_mp3.unlink()
        return None


def _build_engine(
    engine_mode: EngineMode,
    memory_mode: MemoryMode,
    models_dir: Path,
    outputs_dir: Path,
    fps: int,
    t2v_model_subdir: str = "Wan2.2-T2V-A14B-Diffusers",
    mock_step_delay_s: float = 0.0,
) -> BaseVideoEngine:
    settings = Settings(
        engine_mode=engine_mode,
        memory_mode=memory_mode,
        models_dir=models_dir,
        t2v_model_subdir=t2v_model_subdir,
        outputs_dir=outputs_dir,
        default_fps=fps,
        mock_step_delay_s=mock_step_delay_s,
    )
    if engine_mode == "mock":
        eng: BaseVideoEngine = MockVideoEngine(settings)
        eng.load()
        return eng
    if engine_mode == "wan22":
        eng = Wan22Engine(settings)
        eng.load()
        return eng
    # auto: prefer Wan22 when CUDA and T2V model exist, else mock
    has_t2v = (settings.t2v_model_path / "model_index.json").is_file()
    cuda_ok = False
    try:
        import torch  # type: ignore[import-not-found]

        cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        cuda_ok = False
    if cuda_ok and has_t2v:
        eng = Wan22Engine(settings)
        eng.load()
        return eng
    logger.warning("CUDA or Wan 2.2 T2V weights missing; falling back to MockVideoEngine.")
    eng = MockVideoEngine(settings)
    eng.load()
    return eng


def _time_fit_and_mux_shot(
    raw_video: Path,
    tts_mp3: Path | None,
    out_video: Path,
    width: int,
    height: int,
    fps: int,
    target_dur: float,
) -> float:
    """Time-fit generated shot video to target_dur (capped setpts + optional tpad) and mux TTS/silence."""
    out_video.parent.mkdir(parents=True, exist_ok=True)
    raw_dur = ffprobe_duration(raw_video)
    raw_dur = max(raw_dur, 0.2)
    pts_factor = min(max(target_dur / raw_dur, 0.65), 1.80)
    stretched_dur = raw_dur * pts_factor
    pad_dur = max(0.0, target_dur - stretched_dur + 0.05)

    vf_parts = [
        f"setpts={pts_factor:.5f}*PTS",
        f"scale={width}:{height}:force_original_aspect_ratio=decrease",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        f"fps={fps}",
    ]
    if pad_dur > 0.02:
        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_dur:.3f}")
    vf_parts.append("format=yuv420p")
    vf = ",".join(vf_parts)

    cmd = ["ffmpeg", "-y", "-i", str(raw_video)]
    if tts_mp3 is not None and tts_mp3.is_file():
        cmd.extend(["-i", str(tts_mp3)])
        af = f"apad=whole_dur={target_dur:.3f}"
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-af", af])
    else:
        cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])

    cmd.extend(
        [
            "-vf",
            vf,
            "-t",
            f"{target_dur:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(out_video),
        ]
    )
    subprocess.run(cmd, check=True, capture_output=True)
    return ffprobe_duration(out_video)


def _concat_and_mix_bgm(
    fitted_clips: list[Path],
    out_clean_mp4: Path,
    work_dir: Path,
    bgm_path: Path | None,
) -> float:
    concat_file = work_dir / "concat.txt"
    lines = []
    for clip in fitted_clips:
        escaped = str(clip.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'\n")
    concat_file.write_text("".join(lines), encoding="utf-8")

    merged_no_bgm = work_dir / "merged_no_bgm.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(merged_no_bgm),
        ],
        check=True,
        capture_output=True,
    )

    if bgm_path is not None and bgm_path.is_file():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(merged_no_bgm),
                "-stream_loop",
                "-1",
                "-i",
                str(bgm_path),
                "-filter_complex",
                "[1:a]volume=-18dB[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(out_clean_mp4),
            ],
            check=True,
            capture_output=True,
        )
    else:
        shutil.copy2(merged_no_bgm, out_clean_mp4)
    return ffprobe_duration(out_clean_mp4)


def _burn_ass_subtitles(clean_mp4: Path, ass_path: Path, final_mp4: Path) -> None:
    """Burn ASS subtitles into clean MP4 using libass with cwd-relative filename."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            clean_mp4.name,
            "-vf",
            f"ass={ass_path.name}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            final_mp4.name,
        ],
        cwd=str(clean_mp4.parent),
        check=True,
        capture_output=True,
    )


def render_story_pipeline(
    story: StorySpec,
    *,
    variant: str = "60s",
    output_dir: Path,
    engine: BaseVideoEngine | None = None,
    engine_mode: EngineMode = "auto",
    memory_mode: MemoryMode = "model_cpu_offload",
    models_dir: Path = Path("models"),
    t2v_model_subdir: str = "Wan2.2-T2V-A14B-Diffusers",
    width: int = 720,
    height: int = 1280,
    steps: int = 40,
    fps: int = 16,
    max_frames: int = 81,
    guidance_scale: float = 4.0,
    guidance_scale_2: float | None = 3.0,
    flow_shift: float | None = None,
    base_seed: int = 202601,
    enable_tts: bool = True,
    tts_voice: str = "zh-CN-YunxiNeural",
    tts_rate: str = "-12%",
    pause_s: float = 0.35,
    bgm_path: Path | None = None,
    max_shots: int | None = None,
    overwrite: bool = False,
    font_name: str = "Noto Sans CJK SC",
) -> dict[str, Any]:
    """Render a full story shot-by-shot with TTS timing, auto-resume, BGM mix, and ASS subtitles."""
    if variant not in {"60s", "3min"}:
        raise ValueError(f"Unsupported variant: {variant!r} (expected '60s' or '3min')")

    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"Width and height must be divisible by 16 (got {width}x{height})")

    selected_shots = story.shots_60s if variant == "60s" else list(story.shots)
    if not selected_shots:
        raise ValueError(f"Story {story.story_id} has no shots for variant '{variant}'")

    narration_source = story.narration_60s if variant == "60s" else story.narration_3min
    narration_chunks = distribute_narration_across_shots(narration_source, selected_shots, variant=variant)

    if max_shots is not None:
        selected_shots = selected_shots[:max_shots]
        narration_chunks = narration_chunks[:max_shots]

    story_dir = output_dir / f"story_{story.story_id:02d}_{variant}"
    shots_dir = story_dir / "shots"
    tts_dir = story_dir / "tts"
    work_dir = story_dir / "work"
    for d in (story_dir, shots_dir, tts_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    owns_engine = engine is None
    if engine is None:
        engine = _build_engine(
            engine_mode=engine_mode,
            memory_mode=memory_mode,
            models_dir=models_dir,
            outputs_dir=output_dir,
            fps=fps,
            t2v_model_subdir=t2v_model_subdir,
            mock_step_delay_s=0.0,
        )

    resolved_flow_shift = resolve_flow_shift(width, height, flow_shift)
    cancel_event = threading.Event()
    records: list[RenderedShotRecord] = []
    fitted_clips: list[Path] = []
    all_subs: list[SubtitleEntry] = []
    cursor_s = 0.0
    tts_success_count = 0

    try:
        for shot, shot_narration in zip(selected_shots, narration_chunks):
            # Step A: TTS & target duration
            tts_mp3 = tts_dir / f"shot_{shot.shot_id:02d}.mp3"
            tts_dur: float | None = None
            if enable_tts and shot_narration:
                if tts_mp3.is_file() and tts_mp3.stat().st_size >= 256 and not overwrite:
                    try:
                        tts_dur = ffprobe_duration(tts_mp3)
                    except Exception:
                        tts_dur = synthesize_tts_segment(shot_narration, tts_mp3, voice=tts_voice, rate=tts_rate)
                else:
                    tts_dur = synthesize_tts_segment(shot_narration, tts_mp3, voice=tts_voice, rate=tts_rate)

            if tts_dur is not None:
                tts_success_count += 1
                target_dur = round(tts_dur + pause_s, 3)
            else:
                tts_mp3 = None  # type: ignore[assignment]
                if variant == "60s":
                    est = max(4.2, min(7.5, _count_chars(shot_narration) / 4.2))
                else:
                    est = max(4.0, shot.duration_s)
                target_dur = round(est, 3)

            wan_frames = compute_wan_num_frames(target_dur, fps=fps, max_frames=max_frames)

            # Step B: Generate shot clip (auto-resume if valid clip + json exist)
            shot_mp4 = shots_dir / f"shot_{shot.shot_id:02d}.mp4"
            shot_jpg = shots_dir / f"shot_{shot.shot_id:02d}.jpg"
            shot_meta = shots_dir / f"shot_{shot.shot_id:02d}.json"
            seed = base_seed + story.story_id * 100 + shot.shot_id

            resumed = False
            infer_s: float | None = None
            peak_vram: float | None = None
            if not overwrite and shot_mp4.is_file() and shot_meta.is_file() and shot_mp4.stat().st_size > 1000:
                resumed = True
                try:
                    prev_meta = json.loads(shot_meta.read_text(encoding="utf-8"))
                    infer_s = prev_meta.get("inference_seconds")
                    peak_vram = prev_meta.get("peak_vram_gb")
                except Exception:
                    pass
                logger.info("[Story %02d Shot %02d] RESUME existing %s", story.story_id, shot.shot_id, shot_mp4.name)
            else:
                logger.info(
                    "[Story %02d Shot %02d] Generating %dx%d %df @ %d steps (seed=%d, backend=%s, model=%s)...",
                    story.story_id,
                    shot.shot_id,
                    width,
                    height,
                    wan_frames,
                    steps,
                    seed,
                    engine.backend_name,
                    engine.model_id_for_mode("t2v"),
                )
                req = GenerationInput(
                    job_id=f"s{story.story_id:02d}_{variant}_shot{shot.shot_id:02d}",
                    mode="t2v",
                    prompt=shot.t2v_prompt,
                    negative_prompt=shot.negative_prompt,
                    width=width,
                    height=height,
                    num_frames=wan_frames,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    guidance_scale_2=guidance_scale_2,
                    flow_shift=resolved_flow_shift,
                    fps=fps,
                    seed=seed,
                    output_video_path=shot_mp4,
                    output_thumbnail_path=shot_jpg,
                )

                def _cb(step: int, total: int, stage: str, _ts: float | None, sid: int = shot.shot_id) -> None:
                    if step in (1, total) or step % max(1, total // 4) == 0:
                        logger.info("  shot %02d: %d/%d (%s)", sid, step, total, stage)

                out = engine.generate(req, _cb, cancel_event)
                infer_s = round(out.inference_seconds, 3)
                peak_vram = out.peak_vram_gb
                shot_meta.write_text(
                    json.dumps(
                        {
                            "story_id": story.story_id,
                            "variant": variant,
                            "shot_id": shot.shot_id,
                            "engine": engine.backend_name,
                            "model_id": engine.model_id_for_mode("t2v"),
                            "prompt": shot.t2v_prompt,
                            "negative_prompt": shot.negative_prompt,
                            "width": width,
                            "height": height,
                            "num_frames": wan_frames,
                            "fps": fps,
                            "steps": steps,
                            "guidance_scale": guidance_scale,
                            "guidance_scale_2": guidance_scale_2,
                            "flow_shift": resolved_flow_shift,
                            "seed": seed,
                            "inference_seconds": infer_s,
                            "peak_vram_gb": peak_vram,
                            "duration_seconds": out.duration_seconds,
                            "file_size_bytes": out.file_size_bytes,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

            raw_dur = ffprobe_duration(shot_mp4)
            fitted_mp4 = work_dir / f"fitted_{shot.shot_id:02d}.mp4"
            fitted_dur = _time_fit_and_mux_shot(
                raw_video=shot_mp4,
                tts_mp3=tts_mp3 if tts_dur is not None else None,
                out_video=fitted_mp4,
                width=width,
                height=height,
                fps=fps,
                target_dur=target_dur,
            )
            fitted_clips.append(fitted_mp4)

            speech_dur = tts_dur if tts_dur is not None else max(0.5, fitted_dur - pause_s)
            all_subs.extend(
                build_subtitle_entries_for_shot(
                    narration=shot_narration,
                    subtitle_lines=shot.subtitle_lines,
                    start_s=cursor_s,
                    speech_dur_s=min(speech_dur, fitted_dur),
                    max_chars=14,
                )
            )
            cursor_s += fitted_dur

            records.append(
                RenderedShotRecord(
                    shot_id=shot.shot_id,
                    timestamp=shot.timestamp,
                    is_60s=shot.is_60s,
                    narration=shot_narration,
                    t2v_prompt=shot.t2v_prompt,
                    seed=seed,
                    raw_num_frames=wan_frames,
                    raw_duration_s=round(raw_dur, 3),
                    target_duration_s=round(fitted_dur, 3),
                    tts_duration_s=round(tts_dur, 3) if tts_dur is not None else None,
                    tts_path=str(tts_mp3) if tts_dur is not None else None,
                    shot_video_path=str(shot_mp4),
                    fitted_video_path=str(fitted_mp4),
                    resumed=resumed,
                    inference_seconds=infer_s,
                    peak_vram_gb=peak_vram,
                )
            )

        clean_mp4 = story_dir / f"story_{story.story_id:02d}_{variant}_clean.mp4"
        final_mp4 = story_dir / f"story_{story.story_id:02d}_{variant}_final.mp4"
        ass_path = story_dir / "subtitles.ass"
        srt_path = story_dir / "subtitles.srt"

        total_dur = _concat_and_mix_bgm(fitted_clips, clean_mp4, work_dir, bgm_path=bgm_path)
        build_ass_subtitles(all_subs, width=width, height=height, out_ass=ass_path, out_srt=srt_path, font_name=font_name)
        _burn_ass_subtitles(clean_mp4, ass_path, final_mp4)

        manifest = {
            "story_id": story.story_id,
            "title": story.title,
            "variant": variant,
            "engine_backend": engine.backend_name,
            "model_id": engine.model_id_for_mode("t2v"),
            "width": width,
            "height": height,
            "fps": fps,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "guidance_scale_2": guidance_scale_2,
            "flow_shift": resolved_flow_shift,
            "shot_count": len(records),
            "tts_enabled": enable_tts,
            "tts_voice": tts_voice,
            "tts_segments_synthesized": tts_success_count,
            "bgm_path": str(bgm_path) if bgm_path else None,
            "total_duration_s": round(total_dur, 3),
            "clean_video_path": str(clean_mp4),
            "final_video_path": str(final_mp4),
            "ass_subtitles_path": str(ass_path),
            "srt_subtitles_path": str(srt_path),
            "titles": story.titles,
            "tags": story.tags,
            "comment_hook": story.comment_hook,
            "publishing_note": "发布时请勾选平台「AI 生成内容」声明；画面不含可读文字或佛像特写。",
            "rendered_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shots": [asdict(r) for r in records],
        }
        manifest_path = story_dir / "render_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return manifest
    finally:
        if owns_engine and engine is not None:
            engine.unload()

"""Unit and end-to-end API tests for AutoVideo (Wan 2.2 A14B service)."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import imageio.v2 as imageio
import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest

from autovideo.app import create_app
from autovideo.config import Settings
from autovideo.image_utils import compute_aspect_ratio_dimensions, load_and_prepare_image
from autovideo.schemas import ImageToVideoRequest, TextToVideoRequest, resolve_flow_shift


def _make_png_bytes(width: int = 800, height: int = 500) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(20, 230, width, dtype=np.uint8)
    arr[:, :, 1] = np.linspace(30, 170, height, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 95
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_schema_validation_rules() -> None:
    req = TextToVideoRequest(prompt="test scene")
    assert req.width == 1280 and req.height == 720
    assert req.num_frames == 81
    assert req.guidance_scale == 4.0 and req.guidance_scale_2 == 3.0

    with pytest.raises(ValidationError):
        TextToVideoRequest(prompt="bad width", width=1281, height=720)
    with pytest.raises(ValidationError):
        TextToVideoRequest(prompt="bad height", width=1280, height=722)
    with pytest.raises(ValidationError):
        TextToVideoRequest(prompt="bad frames", num_frames=80)

    with pytest.raises(ValidationError):
        ImageToVideoRequest(prompt="missing image")
    with pytest.raises(ValidationError):
        ImageToVideoRequest(prompt="half dims", image_base64="AAAA", width=1280)

    assert resolve_flow_shift(1280, 720, None) == 5.0
    assert resolve_flow_shift(832, 480, None) == 3.0
    assert resolve_flow_shift(832, 480, 7.5) == 7.5


def test_image_aspect_ratio_resizing() -> None:
    w, h = compute_aspect_ratio_dimensions(1920, 1080, max_area=1280 * 720, mod_value=16)
    assert w % 16 == 0 and h % 16 == 0
    assert abs((w / h) - (1920 / 1080)) < 0.05

    wp, hp = compute_aspect_ratio_dimensions(1000, 1800, max_area=1280 * 720, mod_value=16)
    assert wp % 16 == 0 and hp % 16 == 0
    assert hp > wp

    raw = _make_png_bytes(1024, 600)
    prepared, out_w, out_h, orig = load_and_prepare_image(raw, max_area=640 * 368)
    assert orig == (1024, 600)
    assert prepared.size == (out_w, out_h)
    assert out_w % 16 == 0 and out_h % 16 == 0


def test_pull_script_hardlink_dedup_and_verify(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "pull_models_from_gdrive",
        Path(__file__).resolve().parents[1] / "scripts" / "pull_models_from_gdrive.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    models_dir = tmp_path / "models"
    t2v_file = models_dir / "Wan2.2-T2V-A14B-Diffusers" / "text_encoder" / "shard.safetensors"
    t2v_file.parent.mkdir(parents=True, exist_ok=True)
    payload = b"shared-wan22-weights-bytes"
    t2v_file.write_bytes(payload)
    sha = mod.sha256_file(t2v_file)

    manifest = {
        "models": {
            "Wan2.2-T2V-A14B-Diffusers": {
                "files": [{"path": "text_encoder/shard.safetensors", "size": len(payload), "sha256": sha, "drive_file_id": "id1"}]
            },
            "Wan2.2-I2V-A14B-Diffusers": {
                "files": [{"path": "text_encoder/shard.safetensors", "size": len(payload), "sha256": sha, "drive_file_id": "id2"}]
            },
        }
    }

    linked = mod.deduplicate_local_models(manifest, models_dir)
    assert linked == 1
    i2v_file = models_dir / "Wan2.2-I2V-A14B-Diffusers" / "text_encoder" / "shard.safetensors"
    assert i2v_file.is_file()
    assert i2v_file.stat().st_ino == t2v_file.stat().st_ino
    assert mod.verify_models(manifest, models_dir, quick=False) == []


def test_pull_pending_manifest_entries_and_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "pull_models_from_gdrive",
        Path(__file__).resolve().parents[1] / "scripts" / "pull_models_from_gdrive.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    manifest = {
        "models": {
            "Wan2.2-T2V-A14B-Diffusers": {
                "repo_id": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "files": [
                    {
                        "path": "text_encoder/model-00001.safetensors",
                        "drive_file_id": None,
                        "parent_folder_id": "folder_t2v_te",
                        "size": 123,
                        "sha256": "abc123",
                        "synced": False,
                    }
                ],
            },
            "Wan2.2-I2V-A14B-Diffusers": {
                "repo_id": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                "files": [
                    {
                        "path": "text_encoder/model-00001.safetensors",
                        "drive_file_id": None,
                        "parent_folder_id": "folder_i2v_te",
                        "size": 123,
                        "sha256": "abc123",
                        "synced": False,
                    }
                ],
            },
        }
    }

    # Planning deduplicates both pending drive_file_id=None entries into 1 unique download + 1 alias
    unique, aliases = mod._plan_unique_pending(manifest, tmp_path / "models")
    assert len(unique) == 1
    assert len(aliases["abc123"]) == 1

    # Dynamic resolution populates newly synced Drive IDs from parent folder listings
    monkeypatch.setattr(
        mod,
        "_list_drive_folder_files",
        lambda _client, folder_id, _token: {"model-00001.safetensors": ("new_fid_1", 123)}
        if folder_id == "folder_t2v_te"
        else {},
    )
    resolved = mod.resolve_pending_drive_ids(manifest, object(), "fake-token")
    assert resolved == 1
    t2v_entry = manifest["models"]["Wan2.2-T2V-A14B-Diffusers"]["files"][0]
    i2v_entry = manifest["models"]["Wan2.2-I2V-A14B-Diffusers"]["files"][0]
    assert t2v_entry["drive_file_id"] == "new_fid_1" and t2v_entry["synced"] is True
    assert i2v_entry["drive_file_id"] is None and i2v_entry["synced"] is False


def test_e2e_api_t2v_i2v_sse_and_mp4(tmp_path: Path) -> None:
    settings = Settings(
        engine_mode="mock",
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        mock_step_delay_s=0.01,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        # 1) Health & UI
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        health = r.json()
        assert health["status"] == "ok"
        assert health["engine_backend"] == "mock"
        assert client.get("/").status_code == 200

        # 2) Text-to-Video submit + poll + Range video download
        r = client.post(
            "/api/v1/videos/text-to-video",
            json={
                "prompt": "Golden sunset over misty mountains, slow drone push-in",
                "width": 512,
                "height": 288,
                "num_frames": 17,
                "num_inference_steps": 6,
                "fps": 16,
                "seed": 123,
            },
        )
        assert r.status_code == 202
        t2v_id = r.json()["job_id"]

        deadline = time.monotonic() + 30
        job = None
        while time.monotonic() < deadline:
            job = client.get(f"/api/v1/jobs/{t2v_id}").json()
            if job["status"] == "completed":
                break
            time.sleep(0.05)
        assert job is not None and job["status"] == "completed"
        assert job["metrics"]["file_size_bytes"] > 1000

        # SSE stream on terminal job yields final event cleanly
        sse = client.get(f"/api/v1/jobs/{t2v_id}/events")
        assert sse.status_code == 200
        assert "data:" in sse.text and '"completed"' in sse.text

        # HTTP Range support & valid MP4 frames
        vr = client.get(f"/api/v1/jobs/{t2v_id}/video", headers={"Range": "bytes=0-1023"})
        assert vr.status_code in (200, 206)

        full_mp4 = tmp_path / "t2v.mp4"
        full_mp4.write_bytes(client.get(f"/api/v1/jobs/{t2v_id}/video").content)
        reader = imageio.get_reader(str(full_mp4), format="FFMPEG")
        frames = [np.asarray(f) for f in reader]
        reader.close()
        assert len(frames) == 17
        assert frames[0].shape[1] == 512 and frames[0].shape[0] == 288
        assert float(np.mean(np.abs(frames[-1].astype(np.float32) - frames[0].astype(np.float32)))) > 0.5

        assert client.get(f"/api/v1/jobs/{t2v_id}/thumbnail").status_code == 200

        # 3) Image-to-Video multipart with optional last_image
        img_bytes = _make_png_bytes(640, 360)
        r2 = client.post(
            "/api/v1/videos/image-to-video",
            data={
                "prompt": "Slow push in with cinematic light drift",
                "num_frames": "17",
                "num_inference_steps": "6",
                "width": "512",
                "height": "288",
            },
            files={
                "image": ("first.png", img_bytes, "image/png"),
                "last_image": ("last.png", img_bytes, "image/png"),
            },
        )
        assert r2.status_code == 202
        i2v_id = r2.json()["job_id"]
        assert r2.json()["has_last_image"] is True

        while time.monotonic() < deadline:
            job2 = client.get(f"/api/v1/jobs/{i2v_id}").json()
            if job2["status"] == "completed":
                break
            time.sleep(0.05)
        assert job2["status"] == "completed"
        assert job2["metrics"]["input_image_size"] == [640, 360]

        # 4) Image-to-Video JSON base64 endpoint
        b64 = base64.b64encode(img_bytes).decode("ascii")
        r3 = client.post(
            "/api/v1/videos/image-to-video/json",
            json={
                "prompt": "Camera pans gently right",
                "image_base64": f"data:image/png;base64,{b64}",
                "max_area": 512 * 288,
                "num_frames": 17,
                "num_inference_steps": 4,
            },
        )
        assert r3.status_code == 202
        j3_id = r3.json()["job_id"]
        assert r3.json()["width"] % 16 == 0 and r3.json()["height"] % 16 == 0

        # Wait briefly and verify delete works
        while time.monotonic() < deadline:
            if client.get(f"/api/v1/jobs/{j3_id}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        dr = client.delete(f"/api/v1/jobs/{t2v_id}")
        assert dr.status_code == 200 and dr.json()["action"] == "deleted"
        assert client.get(f"/api/v1/jobs/{t2v_id}").status_code == 404

        listed = client.get("/api/v1/jobs").json()
        assert listed["total"] == 2


def test_storyboard_parser_dialects_and_compliance(tmp_path: Path) -> None:
    import re
    from autovideo.storyboard import UNIFIED_STYLE_STRING, parse_storyboard_markdown

    repo_md = Path(__file__).resolve().parents[1] / "storyboards" / "batch2_buddhist_stories.md"
    batch = parse_storyboard_markdown(repo_md)
    assert len(batch.stories) >= 4
    by_id = {s.story_id: s for s in batch.stories}
    for sid in (1, 2, 3, 4):
        st = by_id[sid]
        assert st.narration_60s.strip()
        assert st.narration_3min.strip()
        assert len(st.shots) >= 14
        assert len(st.shots_60s) >= 9
        for sh in st.shots:
            assert "+STYLE" not in sh.prompt_en
            assert "+STYLE" not in sh.t2v_prompt
            assert sh.t2v_prompt.endswith(UNIFIED_STYLE_STRING)
            assert "Buddha statue close-up" in sh.negative_prompt
            forbidden_re = "light" + "ricks|" + r"\blt" + r"x\b|lt" + "x-"
            assert not re.search(forbidden_re, sh.t2v_prompt, flags=re.IGNORECASE)

    # Verify Dialects 5-8 and 9-12 parsing via synthetic fixture
    fixture = tmp_path / "dialects.md"
    fixture.write_text(
        "## 5. 白马寺测试\n\n"
        "#### 60 秒版\n"
        "这是白马寺的六十秒旁白。\n"
        "第二行。\n\n"
        "#### 3 分钟版\n"
        "这是白马寺的三分钟旁白。\n\n"
        "> 保留镜 1、3\n"
        "| 时间戳 | 旁白 | 画面描述 | 图像提示词 | 镜头运动 | 动态词 | 字幕 |\n"
        "|---|---|---|---|---|---|---|\n"
        "| 0:00–0:08 | 第一镜 | 寺门 | 古寺山门 / ancient temple gate, warm light | 推近 | slow push-in | 白马寺／千年古刹 |\n"
        "| 0:08–0:16 | 第二镜 | 庭院 | 古寺庭院 / temple courtyard, soft light | 横移 | slow pan | 庭院深深 |\n"
        "| 0:16–0:24 | 第三镜 | 夕阳 | 古寺夕阳 / temple at sunset, silhouettes | 拉远 | slow pull-back | 夕阳西下 |\n\n"
        "## 9. 寒山寺测试\n\n"
        "**60 秒版（约 250 字）**\n"
        "月落乌啼霜满天。\n\n"
        "**3 分钟版（约 750 字）**\n"
        "江枫渔火对愁眠。\n\n"
        "| 时间戳 | 旁白 | 画面描述 | 图像提示词 | 镜头运动 | 动态词 | 字幕 |\n"
        "|---|---|---|---|---|---|---|\n"
        "| 0:00–0:10 ★ | 钟声 | 姑苏 | 枫桥夜泊；river bridge at dusk, lanterns, no text | 推近 | mist drifting | 寒山寺钟声 |\n",
        encoding="utf-8",
    )
    syn = parse_storyboard_markdown(fixture)
    assert [s.story_id for s in syn.stories] == [5, 9]
    s5 = syn.get_story(5)
    assert s5.dialect == "stories_5_8"
    assert [sh.shot_id for sh in s5.shots_60s] == [1, 3]
    s9 = syn.get_story(9)
    assert s9.dialect == "stories_9_12"
    assert [sh.shot_id for sh in s9.shots_60s] == [1]
    assert s9.shots[0].prompt_en.startswith("river bridge at dusk")
    assert s9.shots[0].t2v_prompt.endswith(UNIFIED_STYLE_STRING)


def test_story_renderer_helpers_and_mock_pipeline(tmp_path: Path) -> None:
    from autovideo.story_renderer import (
        build_subtitle_entries_for_shot,
        compute_wan_num_frames,
        distribute_narration_across_shots,
        ffprobe_video_stream,
        render_story_pipeline,
    )
    from autovideo.storyboard import parse_storyboard_markdown

    for dur in (2.0, 4.0, 5.0, 6.5, 10.0):
        nf = compute_wan_num_frames(dur, fps=16)
        assert 49 <= nf <= 81
        assert (nf - 1) % 4 == 0

    repo_md = Path(__file__).resolve().parents[1] / "storyboards" / "batch2_buddhist_stories.md"
    story1 = parse_storyboard_markdown(repo_md).get_story(1)
    chunks = distribute_narration_across_shots(story1.narration_60s, story1.shots_60s, variant="60s")
    assert len(chunks) == len(story1.shots_60s)
    assert all(c.strip() for c in chunks)

    subs = build_subtitle_entries_for_shot("一片树叶能存住几百年的字，您信吗？在云南西双版纳，傣族人把书写在贝叶上。", [], 0.0, 6.0, max_chars=14)
    assert subs and all(len(e.text) <= 14 for e in subs)

    out_dir = tmp_path / "renders"
    manifest = render_story_pipeline(
        story1,
        variant="60s",
        output_dir=out_dir,
        engine_mode="mock",
        width=192,
        height=320,
        steps=2,
        fps=16,
        enable_tts=False,
        max_shots=2,
    )
    assert manifest["shot_count"] == 2
    assert Path(manifest["clean_video_path"]).is_file()
    assert Path(manifest["final_video_path"]).is_file()
    assert Path(manifest["ass_subtitles_path"]).is_file()
    assert Path(manifest["srt_subtitles_path"]).is_file()

    probe = ffprobe_video_stream(Path(manifest["final_video_path"]))
    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert vstream["width"] == 192 and vstream["height"] == 320
    assert vstream["codec_name"] == "h264"

    # Re-run without overwrite should resume both generated shots
    manifest2 = render_story_pipeline(
        story1,
        variant="60s",
        output_dir=out_dir,
        engine_mode="mock",
        width=192,
        height=320,
        steps=2,
        fps=16,
        enable_tts=False,
        max_shots=2,
    )
    assert all(s["resumed"] for s in manifest2["shots"])


def test_wan22_memory_mode_a100_40gb_auto_switch() -> None:
    from autovideo.engine import Wan22Engine

    # A100-40GB (< 52 GB VRAM) auto-upgrades auto/model_cpu_offload/dynamic_swap to group_offload
    assert Wan22Engine._resolve_memory_mode("auto", total_vram_gb=40.0, avail_ram_gb=83.0) == "group_offload"
    assert Wan22Engine._resolve_memory_mode("model_cpu_offload", total_vram_gb=40.0, avail_ram_gb=83.0) == "group_offload"
    assert Wan22Engine._resolve_memory_mode("dynamic_swap", total_vram_gb=40.0, avail_ram_gb=83.0) == "group_offload"
    assert Wan22Engine._resolve_memory_mode("group_offload", total_vram_gb=80.0, avail_ram_gb=200.0) == "group_offload"

    # H100-80GB keeps host-RAM-aware selection
    assert Wan22Engine._resolve_memory_mode("auto", total_vram_gb=80.0, avail_ram_gb=200.0) == "model_cpu_offload"
    assert Wan22Engine._resolve_memory_mode("auto", total_vram_gb=80.0, avail_ram_gb=83.0) == "dynamic_swap"
    assert Wan22Engine._resolve_memory_mode("model_cpu_offload", total_vram_gb=80.0, avail_ram_gb=83.0) == "model_cpu_offload"


def test_prepare_story_assets_helpers_and_assembly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from autovideo.storyboard import parse_storyboard_markdown

    spec = importlib.util.spec_from_file_location(
        "prepare_story_assets",
        Path(__file__).resolve().parents[1] / "scripts" / "prepare_story_assets.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.parse_story_selection("all", [1, 2, 3, 4]) == [1, 2, 3, 4]
    assert mod.parse_story_selection("1-3,2,4", [1, 2, 3, 4]) == [1, 2, 3, 4]
    assert mod.extract_drive_id("Created folder: renders (ID: 1abcXYZ_99-0)") == "1abcXYZ_99-0"
    assert mod.extract_drive_id('{"id": "1jsonId_42"}') == "1jsonId_42"

    # Generate a tiny silent MP3 once and reuse it as mocked TTS output
    tone_mp3 = tmp_path / "tone.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            "1.0",
            "-c:a",
            "libmp3lame",
            "-q:a",
            "4",
            str(tone_mp3),
        ],
        check=True,
        capture_output=True,
    )

    def _fake_tts(_text: str, out_mp3: Path, voice: str = "", rate: str = "") -> float:
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(tone_mp3.read_bytes())
        return 1.0

    monkeypatch.setattr(mod, "synthesize_tts_segment", _fake_tts)

    repo_md = Path(__file__).resolve().parents[1] / "storyboards" / "batch2_buddhist_stories.md"
    story1 = parse_storyboard_markdown(repo_md).get_story(1)
    story1.shots = story1.shots_60s[:2]

    out_dir = tmp_path / "pregen"
    manifest = mod.prepare_story_variant_assets(
        story1,
        variant="60s",
        output_dir=out_dir,
        pause_s=0.35,
    )
    assert manifest["shot_count"] == 2
    assert manifest["tts_segments_synthesized"] == 2
    assert Path(manifest["narration_mp3_path"]).is_file()
    assert Path(manifest["ass_subtitles_path"]).is_file()
    assert Path(manifest["srt_subtitles_path"]).is_file()
    assert (out_dir / "story_01_60s" / "assets_manifest.json").is_file()
    assert manifest["total_duration_s"] >= 2.5


def test_wan22_ti2v5b_l4_memory_mode_and_mock_pipeline(tmp_path: Path) -> None:
    from autovideo.engine import Wan22Engine, _is_dual_moe_model_dir
    from autovideo.story_renderer import render_story_pipeline
    from autovideo.storyboard import parse_storyboard_markdown

    # Dense 5B model dir (transformer_2: [null, null]) vs dual MoE A14B
    dense_dir = tmp_path / "Wan2.2-TI2V-5B-Diffusers"
    dense_dir.mkdir()
    (dense_dir / "model_index.json").write_text(json.dumps({"transformer_2": [None, None]}), encoding="utf-8")
    assert _is_dual_moe_model_dir(dense_dir) is False

    moe_dir = tmp_path / "Wan2.2-T2V-A14B-Diffusers"
    moe_dir.mkdir()
    (moe_dir / "model_index.json").write_text(json.dumps({"transformer_2": ["diffusers", "WanTransformer3DModel"]}), encoding="utf-8")
    assert _is_dual_moe_model_dir(moe_dir) is True

    # L4 24GB (22.5 GB usable) stays fast on model_cpu_offload for dense 5B; T4 15GB uses group_offload
    assert Wan22Engine._resolve_memory_mode("auto", total_vram_gb=22.5, avail_ram_gb=53.0, is_dual_moe=False) == "model_cpu_offload"
    assert Wan22Engine._resolve_memory_mode("auto", total_vram_gb=15.0, avail_ram_gb=53.0, is_dual_moe=False) == "group_offload"

    repo_md = Path(__file__).resolve().parents[1] / "storyboards" / "batch2_buddhist_stories.md"
    story1 = parse_storyboard_markdown(repo_md).get_story(1)
    manifest = render_story_pipeline(
        story1,
        variant="60s",
        output_dir=tmp_path / "l4_renders",
        engine_mode="mock",
        t2v_model_subdir="Wan2.2-TI2V-5B-Diffusers",
        width=224,
        height=384,
        steps=2,
        fps=24,
        max_frames=49,
        guidance_scale=5.0,
        guidance_scale_2=None,
        flow_shift=5.0,
        enable_tts=False,
        max_shots=1,
    )
    assert manifest["model_id"] == "Wan-AI/Wan2.2-TI2V-5B-Diffusers (mock)"
    assert manifest["fps"] == 24
    assert manifest["guidance_scale"] == 5.0
    assert manifest["guidance_scale_2"] is None
    assert Path(manifest["final_video_path"]).is_file()


def test_cli_negative_percent_tts_rate_and_colab_notebooks(tmp_path: Path) -> None:
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    for script_name in ("render_story.py", "prepare_story_assets.py"):
        spec = importlib.util.spec_from_file_location(
            script_name.removesuffix(".py"),
            repo_root / "scripts" / script_name,
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod._normalize_cli_argv(["--tts-rate", "-12%"]) == ["--tts-rate=-12%"]
        assert mod._normalize_cli_argv(["--tts-rate", "+5%", "--variant", "60s"]) == [
            "--tts-rate=+5%",
            "--variant",
            "60s",
        ]
        assert mod._normalize_cli_argv(["--tts-rate", "--help"]) == ["--tts-rate", "--help"]

    out_dir = tmp_path / "cli_rate_test"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "render_story.py"),
            "--model-variant",
            "ti2v-5b",
            "--story",
            "1",
            "--variant",
            "60s",
            "--engine",
            "mock",
            "--no-tts",
            "--tts-rate",
            "-12%",
            "--max-shots",
            "1",
            "--width",
            "224",
            "--height",
            "384",
            "--steps",
            "2",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "story_01_60s" / "story_01_60s_final.mp4").is_file()

    for nb_name in ("colab_l4_wan22_ti2v5b.ipynb", "colab_h100_wan22_t2v.ipynb"):
        nb_path = repo_root / "notebooks" / nb_name
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        all_source = "".join(
            "".join(cell.get("source", []))
            for cell in nb_data.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        assert "f'--tts-rate={TTS_RATE}'" in all_source, f"Missing safe --tts-rate= form in {nb_name}"
        assert "'--tts-rate', TTS_RATE" not in all_source, f"Unsafe --tts-rate form still present in {nb_name}"
        for cell in nb_data.get("cells", []):
            if cell.get("cell_type") == "code":
                assert cell.get("outputs") == []
                assert cell.get("execution_count") is None

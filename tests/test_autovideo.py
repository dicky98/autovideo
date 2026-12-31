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

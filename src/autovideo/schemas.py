"""Request and response schemas for Wan 2.2 A14B T2V / I2V endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
    "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

JobMode = Literal["t2v", "i2v"]
JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


def resolve_flow_shift(width: int, height: int, explicit_shift: float | None) -> float:
    """Resolve flow shift matching Wan 2.2 recommendations (5.0 for 720p, 3.0 for 480p)."""
    if explicit_shift is not None:
        return float(explicit_shift)
    return 5.0 if (width * height) >= int(1280 * 720 * 0.75) else 3.0


class _BaseGenerationParams(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000, description="Text prompt describing scene, subject, motion, and lighting.")
    negative_prompt: str | None = Field(
        default=DEFAULT_NEGATIVE_PROMPT,
        max_length=4000,
        description="Negative prompt suppressing artifacts and static output.",
    )
    num_frames: int = Field(default=81, ge=17, le=161, description="Frame count satisfying (num_frames - 1) % 4 == 0 (e.g. 49, 81, 121).")
    num_inference_steps: int = Field(default=40, ge=4, le=100, description="Denoising steps across high-noise and low-noise MoE experts.")
    flow_shift: float | None = Field(default=None, ge=0.5, le=20.0, description="Scheduler flow shift (auto: 5.0 for 720p, 3.0 for 480p).")
    fps: int = Field(default=16, ge=8, le=60, description="Output MP4 frame rate.")
    seed: int | None = Field(default=None, ge=0, le=(1 << 63) - 1, description="Deterministic RNG seed; random if omitted.")

    @model_validator(mode="after")
    def validate_frames(self) -> _BaseGenerationParams:
        if (self.num_frames - 1) % 4 != 0:
            raise ValueError(f"num_frames must satisfy (num_frames - 1) % 4 == 0 (got {self.num_frames}; valid examples: 17, 33, 49, 65, 81, 97, 121, 161).")
        return self


class TextToVideoRequest(_BaseGenerationParams):
    width: int = Field(default=1280, ge=256, le=1920, description="Output width in pixels (multiple of 16).")
    height: int = Field(default=720, ge=256, le=1920, description="Output height in pixels (multiple of 16).")
    guidance_scale: float = Field(default=4.0, ge=1.0, le=15.0, description="High-noise MoE expert CFG scale (official T2V A14B default: 4.0).")
    guidance_scale_2: float | None = Field(default=3.0, ge=1.0, le=15.0, description="Low-noise MoE expert CFG scale (official T2V A14B default: 3.0).")

    @model_validator(mode="after")
    def validate_dimensions(self) -> TextToVideoRequest:
        if self.width % 16 != 0:
            raise ValueError(f"width must be divisible by 16 (got {self.width}).")
        if self.height % 16 != 0:
            raise ValueError(f"height must be divisible by 16 (got {self.height}).")
        return self


class ImageToVideoRequest(_BaseGenerationParams):
    image_base64: str | None = Field(default=None, description="Base64-encoded conditioning first frame (or data URI).")
    image_url: str | None = Field(default=None, description="HTTP(S) URL of conditioning first frame.")
    last_image_base64: str | None = Field(default=None, description="Optional base64-encoded last frame for interpolation.")
    last_image_url: str | None = Field(default=None, description="Optional HTTP(S) URL of last frame for interpolation.")
    width: int | None = Field(default=None, ge=256, le=1920, description="Explicit output width (multiple of 16). Omit to auto-preserve input aspect ratio.")
    height: int | None = Field(default=None, ge=256, le=1920, description="Explicit output height (multiple of 16). Omit to auto-preserve input aspect ratio.")
    max_area: int = Field(default=1280 * 720, ge=256 * 256, le=1920 * 1088, description="Target pixel area when auto-computing aspect-ratio-preserving dimensions.")
    guidance_scale: float = Field(default=3.5, ge=1.0, le=15.0, description="High-noise MoE expert CFG scale (official I2V A14B default: 3.5).")
    guidance_scale_2: float | None = Field(default=None, ge=1.0, le=15.0, description="Low-noise MoE expert CFG scale (defaults to guidance_scale when omitted).")

    @model_validator(mode="after")
    def validate_i2v(self) -> ImageToVideoRequest:
        if (self.width is None) != (self.height is None):
            raise ValueError("Provide both width and height together, or omit both to auto-preserve aspect ratio.")
        if self.width is not None and self.width % 16 != 0:
            raise ValueError(f"width must be divisible by 16 (got {self.width}).")
        if self.height is not None and self.height % 16 != 0:
            raise ValueError(f"height must be divisible by 16 (got {self.height}).")
        if not self.image_base64 and not self.image_url:
            raise ValueError("Either image_base64 or image_url must be provided for JSON I2V requests.")
        return self


class JobProgress(BaseModel):
    step: int = 0
    total_steps: int = 0
    fraction: float = 0.0
    stage: str = "queued"
    timestep: float | None = None
    elapsed_seconds: float = 0.0


class JobMetrics(BaseModel):
    inference_seconds: float | None = None
    seconds_per_step: float | None = None
    peak_vram_gb: float | None = None
    file_size_bytes: int | None = None
    duration_seconds: float | None = None
    input_image_size: list[int] | None = None


class JobResponse(BaseModel):
    job_id: str
    mode: JobMode
    status: JobStatus
    engine: str
    model_id: str
    prompt: str
    negative_prompt: str | None = None
    width: int
    height: int
    num_frames: int
    num_inference_steps: int
    guidance_scale: float
    guidance_scale_2: float | None = None
    flow_shift: float
    fps: int
    seed: int
    has_last_image: bool = False
    progress: JobProgress = Field(default_factory=JobProgress)
    metrics: JobMetrics = Field(default_factory=JobMetrics)
    video_url: str | None = None
    thumbnail_url: str | None = None
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class JobListResponse(BaseModel):
    jobs: list[JobResponse]
    total: int


class GpuInfo(BaseModel):
    available: bool = False
    device_name: str | None = None
    cuda_version: str | None = None
    torch_version: str | None = None
    total_vram_gb: float | None = None
    allocated_vram_gb: float | None = None
    free_vram_gb: float | None = None


class ModelDiskStatus(BaseModel):
    name: str
    path: str
    exists: bool
    has_model_index: bool
    safetensors_count: int
    total_size_gb: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    engine_backend: str
    memory_mode: str
    host_ram_total_gb: float
    host_ram_available_gb: float
    gpu: GpuInfo
    loaded_pipelines: list[str] = Field(default_factory=list)
    models: list[ModelDiskStatus] = Field(default_factory=list)
    queue_depth: int = 0
    running_job_id: str | None = None
    total_jobs: int = 0
    details: dict[str, Any] = Field(default_factory=dict)

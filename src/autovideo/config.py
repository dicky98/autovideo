"""Runtime configuration for the AutoVideo Wan 2.2 A14B service."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

EngineMode = Literal["auto", "wan22", "mock"]
MemoryMode = Literal["auto", "model_cpu_offload", "gpu_resident", "dynamic_swap", "group_offload"]


class Settings(BaseSettings):
    """Settings loaded from environment variables prefixed with ``AUTOVIDEO_``."""

    model_config = SettingsConfigDict(
        env_prefix="AUTOVIDEO_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000

    engine_mode: EngineMode = "auto"
    memory_mode: MemoryMode = "auto"

    models_dir: Path = Field(default=Path("models"))
    t2v_model_subdir: str = "Wan2.2-T2V-A14B-Diffusers"
    i2v_model_subdir: str = "Wan2.2-I2V-A14B-Diffusers"

    outputs_dir: Path = Field(default=Path("outputs"))

    enable_tf32: bool = True
    compile_transformer: bool = False
    default_fps: int = 16
    max_queue_size: int = 32
    max_upload_bytes: int = 25 * 1024 * 1024  # 25 MiB per input image
    mock_step_delay_s: float = 0.04

    @property
    def t2v_model_path(self) -> Path:
        return self.models_dir / self.t2v_model_subdir

    @property
    def i2v_model_path(self) -> Path:
        return self.models_dir / self.i2v_model_subdir

    @property
    def videos_dir(self) -> Path:
        return self.outputs_dir / "videos"

    @property
    def jobs_dir(self) -> Path:
        return self.outputs_dir / "jobs"

    @property
    def uploads_dir(self) -> Path:
        return self.outputs_dir / "uploads"

    def ensure_runtime_dirs(self) -> None:
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

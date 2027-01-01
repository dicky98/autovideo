"""Video generation engines: Wan 2.2 A14B (H100 GPU) and Mock CPU preview engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
import gc
import inspect
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import psutil

from .config import Settings
from .schemas import GpuInfo, JobMode, ModelDiskStatus

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str, float | None], None]


class GenerationCancelledError(RuntimeError):
    """Raised when an active generation job is cancelled."""


@dataclass(slots=True)
class GenerationInput:
    job_id: str
    mode: JobMode
    prompt: str
    negative_prompt: str | None
    width: int
    height: int
    num_frames: int
    num_inference_steps: int
    guidance_scale: float
    guidance_scale_2: float | None
    flow_shift: float
    fps: int
    seed: int
    output_video_path: Path
    output_thumbnail_path: Path
    input_image: Image.Image | None = None
    last_image: Image.Image | None = None


@dataclass(slots=True)
class GenerationOutput:
    inference_seconds: float
    seconds_per_step: float
    peak_vram_gb: float | None
    file_size_bytes: int
    duration_seconds: float


def inspect_model_dir(name: str, path: Path) -> ModelDiskStatus:
    exists = path.is_dir()
    has_index = (path / "model_index.json").is_file()
    safetensors = list(path.rglob("*.safetensors")) if exists else []
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if exists else 0
    return ModelDiskStatus(
        name=name,
        path=str(path),
        exists=exists,
        has_model_index=has_index,
        safetensors_count=len(safetensors),
        total_size_gb=round(total_bytes / (1024**3), 2),
    )


def probe_gpu_info() -> GpuInfo:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return GpuInfo(available=False)

    if not torch.cuda.is_available():
        return GpuInfo(
            available=False,
            torch_version=getattr(torch, "__version__", None),
            cuda_version=getattr(torch.version, "cuda", None),
        )

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    free_b, total_b = torch.cuda.mem_get_info(idx)
    alloc_b = torch.cuda.memory_allocated(idx)
    return GpuInfo(
        available=True,
        device_name=props.name,
        cuda_version=getattr(torch.version, "cuda", None),
        torch_version=getattr(torch, "__version__", None),
        total_vram_gb=round(total_b / (1024**3), 2),
        allocated_vram_gb=round(alloc_b / (1024**3), 2),
        free_vram_gb=round(free_b / (1024**3), 2),
    )


def _frame_to_uint8(frame: Any) -> np.ndarray:
    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0)
        return (arr * 255.0).round().astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def write_mp4_h264(
    frames: list[Any] | np.ndarray,
    video_path: Path,
    thumbnail_path: Path,
    fps: int,
) -> tuple[int, float]:
    """Encode frames into browser-compatible H.264 (yuv420p, +faststart) MP4 and save poster frame."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    thumbnail_path.parent.mkdir(parents=True, exist_ok=True)

    frame_list = [_frame_to_uint8(f) for f in frames]
    if not frame_list:
        raise RuntimeError("Generation produced zero frames.")

    Image.fromarray(frame_list[0]).save(thumbnail_path, format="JPEG", quality=90)

    tmp_video = video_path.with_suffix(".tmp.mp4")
    if tmp_video.exists():
        tmp_video.unlink()

    writer = imageio.get_writer(
        str(tmp_video),
        format="FFMPEG",
        mode="I",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        quality=None,
        output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    try:
        for arr in frame_list:
            writer.append_data(arr)
    finally:
        writer.close()

    tmp_video.replace(video_path)
    return video_path.stat().st_size, round(len(frame_list) / float(fps), 3)


class BaseVideoEngine(ABC):
    backend_name: str
    memory_mode: str

    @abstractmethod
    def load(self) -> None:
        """Prepare model weights or runtime state."""

    @abstractmethod
    def model_id_for_mode(self, mode: JobMode) -> str:
        """Return the model identifier for T2V or I2V."""

    @abstractmethod
    def loaded_pipelines(self) -> list[str]:
        """List currently loaded pipeline names."""

    @abstractmethod
    def generate(
        self,
        req: GenerationInput,
        progress_callback: ProgressCallback,
        cancel_event: threading.Event,
    ) -> GenerationOutput:
        """Execute blocking video generation and persist MP4 + thumbnail."""

    def unload(self) -> None:
        """Optional cleanup hook."""


def _apply_component_group_offload(
    module: Any,
    *,
    onload_device: Any,
    offload_device: Any,
    offload_type: str,
    num_blocks_per_group: int,
    use_stream: bool,
) -> None:
    """Apply Diffusers block-level group offloading with signature-checked optional flags."""
    from diffusers.hooks.group_offloading import apply_group_offloading  # type: ignore[import-not-found]

    sig_params = inspect.signature(apply_group_offloading).parameters
    extra: dict[str, Any] = {}
    if "low_cpu_mem_usage" in sig_params:
        extra["low_cpu_mem_usage"] = True
    if use_stream and "record_stream" in sig_params:
        extra["record_stream"] = True

    apply_group_offloading(
        module,
        onload_device=onload_device,
        offload_device=offload_device,
        offload_type=offload_type,
        num_blocks_per_group=num_blocks_per_group,
        use_stream=use_stream,
        **extra,
    )


def _is_dual_moe_model_dir(model_dir: Path) -> bool:
    """Return True if model_index.json declares a dual-transformer MoE pipeline (A14B), False for dense 5B."""
    index_path = model_dir / "model_index.json"
    if not index_path.is_file():
        return True
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        t2 = data.get("transformer_2")
        return t2 not in (None, [None, None])
    except Exception:
        return True


class Wan22Engine(BaseVideoEngine):
    """Production Alibaba Wan 2.2 A14B MoE / TI2V-5B engine powered by Diffusers on H100/A100/L4."""

    backend_name = "wan22"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.memory_mode = self._resolve_memory_mode(settings.memory_mode)
        self._torch: Any = None
        self._tokenizer: Any = None
        self._text_encoder: Any = None
        self._vae: Any = None
        self._t2v_pipe: Any = None
        self._i2v_pipe: Any = None
        self._base_t2v_scheduler_config: dict[str, Any] | None = None
        self._base_i2v_scheduler_config: dict[str, Any] | None = None
        self._active_gpu_mode: JobMode | None = None
        self._text_encoder_group_offloaded: bool = False

    @staticmethod
    def _resolve_memory_mode(
        requested: str,
        total_vram_gb: float | None = None,
        avail_ram_gb: float | None = None,
        is_dual_moe: bool = True,
    ) -> str:
        if requested == "group_offload":
            return "group_offload"
        if is_dual_moe:
            if total_vram_gb is not None and total_vram_gb < 52.0 and requested in (
                "auto",
                "model_cpu_offload",
                "dynamic_swap",
            ):
                return "group_offload"
            if requested != "auto":
                return requested
            avail = avail_ram_gb if avail_ram_gb is not None else (psutil.virtual_memory().available / (1024**3))
            # Both A14B MoE pipelines total ~106.5 GB of DiT weights + 10.6 GB shared UMT5 text encoder.
            # Keep both in host RAM with model_cpu_offload when >= 140 GB host RAM is available.
            return "model_cpu_offload" if avail >= 140.0 else "dynamic_swap"
        # Dense 5B model (e.g. Wan2.2-TI2V-5B-Diffusers): ~9.3 GiB BF16 transformer + 10.6 GiB text_encoder + 2.6 GiB VAE
        if total_vram_gb is not None and total_vram_gb < 18.0 and requested in (
            "auto",
            "model_cpu_offload",
            "dynamic_swap",
        ):
            return "group_offload"
        if requested != "auto":
            return requested
        return "model_cpu_offload"

    def model_id_for_mode(self, mode: JobMode) -> str:
        return (
            f"Wan-AI/{self.settings.t2v_model_subdir}"
            if mode == "t2v"
            else f"Wan-AI/{self.settings.i2v_model_subdir}"
        )

    def loaded_pipelines(self) -> list[str]:
        loaded: list[str] = []
        if self._t2v_pipe is not None:
            loaded.append("t2v")
        if self._i2v_pipe is not None:
            loaded.append("i2v")
        return loaded

    def load(self) -> None:
        import torch  # type: ignore[import-not-found]
        from diffusers import AutoencoderKLWan  # type: ignore[import-not-found]
        from transformers import AutoTokenizer, UMT5EncoderModel  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is not available, but engine_mode='wan22' was requested. "
                "Set AUTOVIDEO_ENGINE_MODE=mock for CPU preview."
            )

        t2v_dir = self.settings.t2v_model_path
        i2v_dir = self.settings.i2v_model_path
        has_t2v = (t2v_dir / "model_index.json").is_file()
        has_i2v = (i2v_dir / "model_index.json").is_file()
        if not has_t2v and not has_i2v:
            raise RuntimeError(
                f"No Wan 2.2 Diffusers models found in {self.settings.models_dir}. "
                "Run `python scripts/pull_models_from_gdrive.py` first."
            )

        primary_dir = t2v_dir if has_t2v else i2v_dir
        is_dual_moe = _is_dual_moe_model_dir(primary_dir)
        total_vram_gb = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3)
        resolved_mode = self._resolve_memory_mode(
            self.settings.memory_mode,
            total_vram_gb=total_vram_gb,
            is_dual_moe=is_dual_moe,
        )
        if resolved_mode != self.memory_mode:
            logger.warning(
                "Detected %.1f GB VRAM (is_dual_moe=%s); auto-switching memory_mode from '%s' to '%s' "
                "to fit VRAM cleanly.",
                total_vram_gb,
                is_dual_moe,
                self.memory_mode,
                resolved_mode,
            )
            self.memory_mode = resolved_mode

        self._torch = torch
        if self.settings.enable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        shared_root = t2v_dir if has_t2v else i2v_dir
        logger.info("Loading shared Wan 2.2 tokenizer, UMT5 text_encoder (BF16), and VAE (FP32) from %s", shared_root)
        self._tokenizer = AutoTokenizer.from_pretrained(str(shared_root), subfolder="tokenizer")
        self._text_encoder = UMT5EncoderModel.from_pretrained(
            str(shared_root),
            subfolder="text_encoder",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        self._vae = AutoencoderKLWan.from_pretrained(
            str(shared_root),
            subfolder="vae",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        if hasattr(self._vae, "enable_tiling"):
            self._vae.enable_tiling()
        if hasattr(self._vae, "enable_slicing"):
            self._vae.enable_slicing()
        gc.collect()

        if self.memory_mode == "model_cpu_offload":
            if has_t2v:
                self._t2v_pipe = self._build_pipeline("t2v")
                self._t2v_pipe.enable_model_cpu_offload()
            if has_i2v:
                self._i2v_pipe = self._build_pipeline("i2v")
                self._i2v_pipe.enable_model_cpu_offload()
        elif self.memory_mode == "gpu_resident":
            default_mode: JobMode = "t2v" if has_t2v else "i2v"
            self._activate_pipeline(default_mode)
        elif self.memory_mode == "group_offload":
            # Keep DiT loading lazy so block-level group offloading activates on demand
            logger.info("Memory mode 'group_offload': block-level group offloading will activate on demand.")
        else:
            # dynamic_swap loads active pipeline lazily on demand to conserve host RAM
            logger.info("Memory mode 'dynamic_swap': DiT weights will load on demand per task mode.")

        logger.info(
            "Wan22Engine ready (memory_mode=%s, loaded=%s, tf32=%s, compile=%s)",
            self.memory_mode,
            self.loaded_pipelines(),
            self.settings.enable_tf32,
            self.settings.compile_transformer,
        )

    def _build_pipeline(self, mode: JobMode) -> Any:
        from diffusers import WanImageToVideoPipeline, WanPipeline  # type: ignore[import-not-found]

        torch = self._torch
        model_dir = self.settings.t2v_model_path if mode == "t2v" else self.settings.i2v_model_path
        if not (model_dir / "model_index.json").is_file():
            raise RuntimeError(
                f"Model directory for mode='{mode}' is missing or incomplete: {model_dir}. "
                "Pull it via `python scripts/pull_models_from_gdrive.py`."
            )

        cls = WanPipeline if mode == "t2v" else WanImageToVideoPipeline
        logger.info("Loading %s from %s (sharing text_encoder/tokenizer/vae)...", cls.__name__, model_dir)
        pipe = cls.from_pretrained(
            str(model_dir),
            tokenizer=self._tokenizer,
            text_encoder=self._text_encoder,
            vae=self._vae,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        if self.settings.compile_transformer:
            pipe.transformer = torch.compile(pipe.transformer, mode="max-autotune-no-cudagraphs")
            if getattr(pipe, "transformer_2", None) is not None:
                pipe.transformer_2 = torch.compile(pipe.transformer_2, mode="max-autotune-no-cudagraphs")

        cfg = dict(pipe.scheduler.config)
        if mode == "t2v":
            self._base_t2v_scheduler_config = cfg
        else:
            self._base_i2v_scheduler_config = cfg
        gc.collect()
        return pipe

    def _activate_pipeline(self, mode: JobMode) -> Any:
        torch = self._torch
        if self.memory_mode == "model_cpu_offload":
            pipe = self._t2v_pipe if mode == "t2v" else self._i2v_pipe
            if pipe is None:
                pipe = self._build_pipeline(mode)
                pipe.enable_model_cpu_offload()
                if mode == "t2v":
                    self._t2v_pipe = pipe
                else:
                    self._i2v_pipe = pipe
            return pipe

        if self.memory_mode == "gpu_resident":
            other: JobMode = "i2v" if mode == "t2v" else "t2v"
            other_pipe = self._t2v_pipe if other == "t2v" else self._i2v_pipe
            if other_pipe is not None and self._active_gpu_mode == other:
                logger.info("Moving %s pipeline to CPU to free GPU VRAM for %s", other, mode)
                other_pipe.to("cpu")
                torch.cuda.empty_cache()
            pipe = self._t2v_pipe if mode == "t2v" else self._i2v_pipe
            if pipe is None:
                pipe = self._build_pipeline(mode)
                if mode == "t2v":
                    self._t2v_pipe = pipe
                else:
                    self._i2v_pipe = pipe
            if self._active_gpu_mode != mode:
                pipe.to("cuda")
                self._active_gpu_mode = mode
            return pipe

        if self.memory_mode == "group_offload":
            other = "i2v" if mode == "t2v" else "t2v"
            if other == "t2v" and self._t2v_pipe is not None:
                del self._t2v_pipe
                self._t2v_pipe = None
                gc.collect()
                torch.cuda.empty_cache()
            elif other == "i2v" and self._i2v_pipe is not None:
                del self._i2v_pipe
                self._i2v_pipe = None
                gc.collect()
                torch.cuda.empty_cache()

            pipe = self._t2v_pipe if mode == "t2v" else self._i2v_pipe
            if pipe is None:
                pipe = self._build_pipeline(mode)
                try:
                    cuda = torch.device("cuda")
                    cpu = torch.device("cpu")
                    if not self._text_encoder_group_offloaded:
                        # Never enable use_stream=True on UMT5EncoderModel (Diffusers #11041/#11086)
                        _apply_component_group_offload(
                            self._text_encoder,
                            onload_device=cuda,
                            offload_device=cpu,
                            offload_type="block_level",
                            num_blocks_per_group=4,
                            use_stream=False,
                        )
                        self._text_encoder_group_offloaded = True
                    _apply_component_group_offload(
                        pipe.transformer,
                        onload_device=cuda,
                        offload_device=cpu,
                        offload_type="block_level",
                        num_blocks_per_group=2,
                        use_stream=True,
                    )
                    if getattr(pipe, "transformer_2", None) is not None:
                        _apply_component_group_offload(
                            pipe.transformer_2,
                            onload_device=cuda,
                            offload_device=cpu,
                            offload_type="block_level",
                            num_blocks_per_group=2,
                            use_stream=True,
                        )
                    self._vae.to(cuda)
                    logger.info(
                        "Applied block-level group_offload for %s (text_encoder=4/sync, DiT=2/stream, vae=cuda).",
                        mode,
                    )
                except Exception as exc:
                    logger.warning(
                        "group_offload setup failed (%s); falling back to sequential CPU offload.",
                        exc,
                    )
                    pipe.enable_sequential_cpu_offload()
                if mode == "t2v":
                    self._t2v_pipe = pipe
                else:
                    self._i2v_pipe = pipe
            return pipe

        # dynamic_swap
        other = "i2v" if mode == "t2v" else "t2v"
        if other == "t2v" and self._t2v_pipe is not None:
            del self._t2v_pipe
            self._t2v_pipe = None
            gc.collect()
            torch.cuda.empty_cache()
        elif other == "i2v" and self._i2v_pipe is not None:
            del self._i2v_pipe
            self._i2v_pipe = None
            gc.collect()
            torch.cuda.empty_cache()

        pipe = self._t2v_pipe if mode == "t2v" else self._i2v_pipe
        if pipe is None:
            pipe = self._build_pipeline(mode)
            pipe.enable_model_cpu_offload()
            if mode == "t2v":
                self._t2v_pipe = pipe
            else:
                self._i2v_pipe = pipe
        return pipe

    def generate(
        self,
        req: GenerationInput,
        progress_callback: ProgressCallback,
        cancel_event: threading.Event,
    ) -> GenerationOutput:
        from diffusers import UniPCMultistepScheduler  # type: ignore[import-not-found]

        torch = self._torch
        if cancel_event.is_set():
            raise GenerationCancelledError("Cancelled before model execution.")

        progress_callback(0, req.num_inference_steps, "loading_pipeline", None)
        pipe = self._activate_pipeline(req.mode)

        base_cfg = (
            self._base_t2v_scheduler_config if req.mode == "t2v" else self._base_i2v_scheduler_config
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(base_cfg, flow_shift=req.flow_shift)

        boundary_ratio = getattr(pipe.config, "boundary_ratio", None)
        num_train_steps = int(getattr(pipe.scheduler.config, "num_train_timesteps", 1000))
        boundary_ts = float(boundary_ratio) * num_train_steps if boundary_ratio is not None else None

        def on_step_end(_pipe: Any, step_index: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
            if cancel_event.is_set():
                raise GenerationCancelledError("Generation cancelled by client.")
            ts_val = float(timestep.item() if hasattr(timestep, "item") else timestep)
            if boundary_ts is not None:
                stage = "high_noise_moe" if ts_val >= boundary_ts else "low_noise_moe"
            else:
                stage = "denoising"
            progress_callback(step_index + 1, req.num_inference_steps, stage, round(ts_val, 2))
            return callback_kwargs

        generator = torch.Generator(device="cuda").manual_seed(req.seed)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()

        spatial_mod = int(getattr(pipe, "vae_scale_factor_spatial", 8)) * int(pipe.transformer.config.patch_size[1])
        gen_width = req.width
        gen_height = req.height
        if gen_width % spatial_mod != 0:
            gen_width = max(spatial_mod, (gen_width // spatial_mod) * spatial_mod)
            logger.warning("Snapping width %d -> %d (multiple of %d)", req.width, gen_width, spatial_mod)
        if gen_height % spatial_mod != 0:
            gen_height = max(spatial_mod, (gen_height // spatial_mod) * spatial_mod)
            logger.warning("Snapping height %d -> %d (multiple of %d)", req.height, gen_height, spatial_mod)

        kwargs: dict[str, Any] = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt or "",
            "height": gen_height,
            "width": gen_width,
            "num_frames": req.num_frames,
            "num_inference_steps": req.num_inference_steps,
            "guidance_scale": req.guidance_scale,
            "generator": generator,
            "callback_on_step_end": on_step_end,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }
        # Diffusers raises ValueError if guidance_scale_2 is supplied when boundary_ratio is None (e.g. TI2V-5B)
        if boundary_ratio is not None and req.guidance_scale_2 is not None:
            kwargs["guidance_scale_2"] = req.guidance_scale_2

        if req.mode == "i2v":
            if req.input_image is None:
                raise ValueError("Image-to-Video request requires input_image.")
            kwargs["image"] = req.input_image
            if req.last_image is not None:
                kwargs["last_image"] = req.last_image

        progress_callback(0, req.num_inference_steps, "high_noise_moe", None)
        with torch.inference_mode():
            result = pipe(**kwargs)
        frames = result.frames[0]
        del result
        gc.collect()
        torch.cuda.empty_cache()

        if cancel_event.is_set():
            raise GenerationCancelledError("Generation cancelled before encoding.")

        progress_callback(req.num_inference_steps, req.num_inference_steps, "encoding_mp4", None)
        file_size, duration_s = write_mp4_h264(
            frames,
            req.output_video_path,
            req.output_thumbnail_path,
            req.fps,
        )

        elapsed = time.monotonic() - t0
        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        return GenerationOutput(
            inference_seconds=round(elapsed, 3),
            seconds_per_step=round(elapsed / max(1, req.num_inference_steps), 4),
            peak_vram_gb=round(peak_vram, 2),
            file_size_bytes=file_size,
            duration_seconds=duration_s,
        )

    def unload(self) -> None:
        self._t2v_pipe = None
        self._i2v_pipe = None
        self._text_encoder = None
        self._vae = None
        if self._torch is not None and self._torch.cuda.is_available():
            gc.collect()
            self._torch.cuda.empty_cache()


class MockVideoEngine(BaseVideoEngine):
    """Deterministic CPU engine producing valid animated H.264 MP4s for local CI & UI verification."""

    backend_name = "mock"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.memory_mode = "cpu_mock"

    def load(self) -> None:
        logger.warning("Running in MOCK CPU engine mode (valid H.264 preview videos, no GPU required).")

    def model_id_for_mode(self, mode: JobMode) -> str:
        return (
            f"Wan-AI/{self.settings.t2v_model_subdir} (mock)"
            if mode == "t2v"
            else f"Wan-AI/{self.settings.i2v_model_subdir} (mock)"
        )

    def loaded_pipelines(self) -> list[str]:
        return ["t2v", "i2v"]

    def _render_t2v_frame(self, idx: int, total: int, req: GenerationInput, yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        phase = idx / max(1, total - 1)
        hue_shift = (req.seed % 100) * 0.01
        wave_a = 0.5 + 0.5 * np.sin((xx * 3.14 * 1.4) + phase * math.pi * 2.0 + hue_shift * 6.28)
        wave_b = 0.5 + 0.5 * np.cos((yy * 3.14 * 1.1) - phase * math.pi * 1.5)

        # Warm amber + obsidian cinema palette
        cx = 0.25 + 0.5 * phase
        cy = 0.5 + 0.16 * math.sin(phase * math.pi * 2.0)
        dist2 = (xx - cx) ** 2 + ((yy - cy) * (req.height / req.width)) ** 2
        glow = np.exp(-dist2 * 14.0)

        r = np.clip(18.0 + 38.0 * wave_a + 185.0 * glow, 0, 255)
        g = np.clip(20.0 + 28.0 * wave_b + 128.0 * glow, 0, 255)
        b = np.clip(26.0 + 26.0 * (1.0 - wave_a) + 46.0 * glow, 0, 255)
        frame = np.stack([r, g, b], axis=-1).astype(np.uint8)

        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        draw.text((28, 24), "AUTOVIDEO MOCK PREVIEW  |  WAN 2.2 T2V A14B", fill=(245, 200, 120))
        draw.text(
            (28, 50),
            f"{req.width}x{req.height}  |  frame {idx + 1}/{total}  |  {req.fps} fps  |  seed {req.seed}",
            fill=(225, 225, 230),
        )
        ascii_prompt = req.prompt.encode("ascii", errors="ignore").decode("ascii").strip()
        footer = f"prompt_len={len(req.prompt)} chars  |  {ascii_prompt[:64]}" if ascii_prompt else f"prompt_len={len(req.prompt)} chars  |  flow_shift={req.flow_shift}"
        draw.text((28, req.height - 46), footer, fill=(210, 210, 215))
        return np.asarray(img, dtype=np.uint8)

    def _render_i2v_frame(
        self,
        idx: int,
        total: int,
        req: GenerationInput,
        base_img: Image.Image,
        last_img: Image.Image | None,
    ) -> np.ndarray:
        t = idx / max(1, total - 1)
        # Subtle Ken Burns zoom & pan so every frame differs measurably
        zoom = 1.0 + 0.14 * t
        w, h = req.width, req.height
        crop_w = int(round(w / zoom))
        crop_h = int(round(h / zoom))
        max_dx = max(0, w - crop_w)
        max_dy = max(0, h - crop_h)
        left = int(round(max_dx * (0.2 + 0.6 * t)))
        top = int(round(max_dy * (0.5 + 0.25 * math.sin(t * math.pi))))
        cropped = base_img.crop((left, top, left + crop_w, top + crop_h)).resize((w, h), Image.Resampling.BILINEAR)

        if last_img is not None:
            cropped = Image.blend(cropped, last_img, alpha=t)

        arr = np.asarray(cropped, dtype=np.float32)
        # Gentle cinematic brightness breathing
        arr *= 0.94 + 0.08 * math.sin(t * math.pi)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(img)
        draw.rectangle((18, 18, min(w - 18, 560), 74), fill=(15, 16, 20))
        draw.text((28, 25), "AUTOVIDEO MOCK PREVIEW  |  WAN 2.2 I2V A14B", fill=(245, 200, 120))
        draw.text((28, 48), f"{w}x{h}  |  frame {idx + 1}/{total}  |  seed {req.seed}", fill=(225, 225, 230))
        return np.asarray(img, dtype=np.uint8)

    def generate(
        self,
        req: GenerationInput,
        progress_callback: ProgressCallback,
        cancel_event: threading.Event,
    ) -> GenerationOutput:
        t0 = time.monotonic()
        boundary_step = int(req.num_inference_steps * 0.55)
        for step in range(req.num_inference_steps):
            if cancel_event.is_set():
                raise GenerationCancelledError("Generation cancelled by client.")
            stage = "high_noise_moe" if step < boundary_step else "low_noise_moe"
            ts_val = round(1000.0 * (1.0 - (step + 1) / req.num_inference_steps), 1)
            progress_callback(step + 1, req.num_inference_steps, stage, ts_val)
            time.sleep(self.settings.mock_step_delay_s)

        if cancel_event.is_set():
            raise GenerationCancelledError("Generation cancelled before encoding.")

        progress_callback(req.num_inference_steps, req.num_inference_steps, "encoding_mp4", 0.0)
        # Render up to native frame count (keep mock encoding crisp and fast)
        frames: list[np.ndarray] = []
        if req.mode == "i2v" and req.input_image is not None:
            base_img = req.input_image.resize((req.width, req.height), Image.Resampling.LANCZOS)
            end_img = (
                req.last_image.resize((req.width, req.height), Image.Resampling.LANCZOS)
                if req.last_image is not None
                else None
            )
            for idx in range(req.num_frames):
                frames.append(self._render_i2v_frame(idx, req.num_frames, req, base_img, end_img))
        else:
            yy, xx = np.mgrid[0 : req.height, 0 : req.width].astype(np.float32)
            yy /= max(1, req.height - 1)
            xx /= max(1, req.width - 1)
            for idx in range(req.num_frames):
                frames.append(self._render_t2v_frame(idx, req.num_frames, req, yy, xx))

        file_size, duration_s = write_mp4_h264(
            frames,
            req.output_video_path,
            req.output_thumbnail_path,
            req.fps,
        )
        elapsed = time.monotonic() - t0
        return GenerationOutput(
            inference_seconds=round(elapsed, 3),
            seconds_per_step=round(elapsed / max(1, req.num_inference_steps), 4),
            peak_vram_gb=None,
            file_size_bytes=file_size,
            duration_seconds=duration_s,
        )


def create_engine(settings: Settings) -> BaseVideoEngine:
    if settings.engine_mode == "mock":
        return MockVideoEngine(settings)
    if settings.engine_mode == "wan22":
        return Wan22Engine(settings)

    # auto mode: require real CUDA GPU + downloaded Wan 2.2 weights rather than silently mocking
    gpu = probe_gpu_info()
    t2v_ready = (settings.t2v_model_path / "model_index.json").is_file()
    i2v_ready = (settings.i2v_model_path / "model_index.json").is_file()
    if gpu.available and (t2v_ready or i2v_ready):
        return Wan22Engine(settings)
    raise RuntimeError(
        "AUTOVIDEO_ENGINE_MODE=auto requires a CUDA GPU and downloaded Wan 2.2 A14B models "
        f"(gpu_available={gpu.available}, t2v_ready={t2v_ready}, i2v_ready={i2v_ready}, "
        f"models_dir={settings.models_dir}). "
        "On H100, run `python scripts/pull_models_from_gdrive.py` first. "
        "For CPU preview/CI, set `AUTOVIDEO_ENGINE_MODE=mock`."
    )

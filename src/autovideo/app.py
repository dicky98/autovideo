"""FastAPI application for Wan 2.2 A14B Text-to-Video & Image-to-Video service."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import psutil

from . import __version__
from .config import Settings
from .engine import BaseVideoEngine, create_engine, inspect_model_dir, probe_gpu_info
from .image_utils import load_and_prepare_image
from .schemas import (
    DEFAULT_NEGATIVE_PROMPT,
    HealthResponse,
    ImageToVideoRequest,
    JobListResponse,
    JobResponse,
    TextToVideoRequest,
    resolve_flow_shift,
)
from .task_manager import TERMINAL_STATUSES, TaskManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None, engine: BaseVideoEngine | None = None) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        cfg.ensure_runtime_dirs()
        eng = engine or create_engine(cfg)
        eng.load()
        manager = TaskManager(cfg, eng)
        manager.start()
        app.state.settings = cfg
        app.state.engine = eng
        app.state.manager = manager
        try:
            yield
        finally:
            await manager.stop()
            eng.unload()

    app = FastAPI(
        title="AutoVideo — Wan 2.2 A14B Video Generation Service",
        description=(
            "Production FastAPI service wrapping Alibaba Tongyi Lab's Apache 2.0 "
            "Wan2.2-T2V-A14B and Wan2.2-I2V-A14B MoE Diffusers pipelines for NVIDIA H100."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _manager(request: Request) -> TaskManager:
        return request.app.state.manager

    def _engine(request: Request) -> BaseVideoEngine:
        return request.app.state.engine

    def _settings(request: Request) -> Settings:
        return request.app.state.settings

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Studio UI not found.")
        return FileResponse(index_path)

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        s = _settings(request)
        eng = _engine(request)
        mgr = _manager(request)
        vm = psutil.virtual_memory()
        gpu = probe_gpu_info()
        models = [
            inspect_model_dir(s.t2v_model_subdir, s.t2v_model_path),
            inspect_model_dir(s.i2v_model_subdir, s.i2v_model_path),
        ]
        degraded = eng.backend_name == "wan22" and (not gpu.available or not any(m.has_model_index for m in models))
        return HealthResponse(
            status="degraded" if degraded else "ok",
            engine_backend=eng.backend_name,
            memory_mode=eng.memory_mode,
            host_ram_total_gb=round(vm.total / (1024**3), 2),
            host_ram_available_gb=round(vm.available / (1024**3), 2),
            gpu=gpu,
            loaded_pipelines=eng.loaded_pipelines(),
            models=models,
            queue_depth=mgr.queue_depth,
            running_job_id=mgr.running_job_id,
            total_jobs=mgr.total_jobs,
            details={
                "version": __version__,
                "enable_tf32": s.enable_tf32,
                "compile_transformer": s.compile_transformer,
            },
        )

    @app.post("/api/v1/videos/text-to-video", response_model=JobResponse, status_code=202, tags=["generation"])
    async def create_t2v_job(payload: TextToVideoRequest, request: Request) -> JobResponse:
        mgr = _manager(request)
        flow_shift = resolve_flow_shift(payload.width, payload.height, payload.flow_shift)
        try:
            return await mgr.submit(
                mode="t2v",
                prompt=payload.prompt,
                negative_prompt=payload.negative_prompt,
                width=payload.width,
                height=payload.height,
                num_frames=payload.num_frames,
                num_inference_steps=payload.num_inference_steps,
                guidance_scale=payload.guidance_scale,
                guidance_scale_2=payload.guidance_scale_2,
                flow_shift=flow_shift,
                fps=payload.fps,
                seed=payload.seed,
            )
        except OverflowError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @app.post("/api/v1/videos/image-to-video", response_model=JobResponse, status_code=202, tags=["generation"])
    async def create_i2v_multipart_job(
        request: Request,
        prompt: str = Form(..., min_length=1, max_length=4000),
        image: UploadFile = File(...),
        last_image: UploadFile | None = File(default=None),
        negative_prompt: str | None = Form(default=DEFAULT_NEGATIVE_PROMPT),
        width: int | None = Form(default=None),
        height: int | None = Form(default=None),
        max_area: int = Form(default=1280 * 720),
        num_frames: int = Form(default=81),
        num_inference_steps: int = Form(default=40),
        guidance_scale: float = Form(default=3.5),
        guidance_scale_2: float | None = Form(default=None),
        flow_shift: float | None = Form(default=None),
        fps: int = Form(default=16),
        seed: int | None = Form(default=None),
    ) -> JobResponse:
        s = _settings(request)
        mgr = _manager(request)

        # Reuse schema validators for numeric fields
        if (width is None) != (height is None):
            raise HTTPException(status_code=422, detail="Provide both width and height together, or omit both.")
        if (num_frames - 1) % 4 != 0 or not (17 <= num_frames <= 161):
            raise HTTPException(status_code=422, detail="num_frames must be in [17, 161] and satisfy (num_frames - 1) % 4 == 0.")
        if not (4 <= num_inference_steps <= 100):
            raise HTTPException(status_code=422, detail="num_inference_steps must be in [4, 100].")
        if width is not None and (width % 16 != 0 or not (256 <= width <= 1920)):
            raise HTTPException(status_code=422, detail="width must be in [256, 1920] and divisible by 16.")
        if height is not None and (height % 16 != 0 or not (256 <= height <= 1920)):
            raise HTTPException(status_code=422, detail="height must be in [256, 1920] and divisible by 16.")
        if not (8 <= fps <= 60):
            raise HTTPException(status_code=422, detail="fps must be in [8, 60].")

        raw_first = await image.read()
        try:
            first_img, out_w, out_h, orig_size = load_and_prepare_image(
                raw_first,
                target_width=width,
                target_height=height,
                max_area=max_area,
                max_bytes=s.max_upload_bytes,
            )
            end_img = None
            if last_image is not None:
                raw_last = await last_image.read()
                if raw_last:
                    end_img, _, _, _ = load_and_prepare_image(
                        raw_last,
                        target_width=out_w,
                        target_height=out_h,
                        max_bytes=s.max_upload_bytes,
                    )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_shift = resolve_flow_shift(out_w, out_h, flow_shift)
        try:
            return await mgr.submit(
                mode="i2v",
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=out_w,
                height=out_h,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                guidance_scale_2=guidance_scale_2,
                flow_shift=resolved_shift,
                fps=fps,
                seed=seed,
                input_image=first_img,
                last_image=end_img,
                input_image_size=orig_size,
            )
        except OverflowError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @app.post("/api/v1/videos/image-to-video/json", response_model=JobResponse, status_code=202, tags=["generation"])
    async def create_i2v_json_job(payload: ImageToVideoRequest, request: Request) -> JobResponse:
        s = _settings(request)
        mgr = _manager(request)
        src = payload.image_base64 or payload.image_url
        try:
            first_img, out_w, out_h, orig_size = load_and_prepare_image(
                src,  # type: ignore[arg-type]
                target_width=payload.width,
                target_height=payload.height,
                max_area=payload.max_area,
                max_bytes=s.max_upload_bytes,
            )
            end_img = None
            last_src = payload.last_image_base64 or payload.last_image_url
            if last_src:
                end_img, _, _, _ = load_and_prepare_image(
                    last_src,
                    target_width=out_w,
                    target_height=out_h,
                    max_bytes=s.max_upload_bytes,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_shift = resolve_flow_shift(out_w, out_h, payload.flow_shift)
        try:
            return await mgr.submit(
                mode="i2v",
                prompt=payload.prompt,
                negative_prompt=payload.negative_prompt,
                width=out_w,
                height=out_h,
                num_frames=payload.num_frames,
                num_inference_steps=payload.num_inference_steps,
                guidance_scale=payload.guidance_scale,
                guidance_scale_2=payload.guidance_scale_2,
                flow_shift=resolved_shift,
                fps=payload.fps,
                seed=payload.seed,
                input_image=first_img,
                last_image=end_img,
                input_image_size=orig_size,
            )
        except OverflowError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @app.get("/api/v1/jobs", response_model=JobListResponse, tags=["jobs"])
    async def list_jobs(request: Request, limit: int = Query(default=50, ge=1, le=200)) -> JobListResponse:
        mgr = _manager(request)
        jobs = mgr.list_jobs(limit=limit)
        return JobListResponse(jobs=jobs, total=mgr.total_jobs)

    @app.get("/api/v1/jobs/{job_id}", response_model=JobResponse, tags=["jobs"])
    async def get_job(job_id: str, request: Request) -> JobResponse:
        job = _manager(request).get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    @app.get("/api/v1/jobs/{job_id}/events", tags=["jobs"])
    async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
        mgr = _manager(request)
        initial = mgr.get_job(job_id)
        if initial is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        async def event_stream() -> AsyncGenerator[str, None]:
            yield f"data: {initial.model_dump_json()}\n\n"
            if initial.status in TERMINAL_STATUSES:
                return
            q = mgr.subscribe(job_id)
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        update = await asyncio.wait_for(q.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield f"data: {update.model_dump_json()}\n\n"
                    if update.status in TERMINAL_STATUSES:
                        break
            finally:
                mgr.unsubscribe(job_id, q)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/v1/jobs/{job_id}/video", tags=["jobs"])
    async def get_job_video(job_id: str, request: Request, download: bool = Query(default=False)) -> FileResponse:
        s = _settings(request)
        job = _manager(request).get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        video_path = s.videos_dir / f"{job_id}.mp4"
        if job.status != "completed" or not video_path.is_file():
            raise HTTPException(status_code=409, detail=f"Video not ready (status={job.status}).")
        filename = f"wan22_{job.mode}_{job_id}.mp4" if download else None
        return FileResponse(
            path=str(video_path),
            media_type="video/mp4",
            filename=filename,
        )

    @app.get("/api/v1/jobs/{job_id}/thumbnail", tags=["jobs"])
    async def get_job_thumbnail(job_id: str, request: Request) -> FileResponse:
        s = _settings(request)
        thumb_path = s.videos_dir / f"{job_id}.jpg"
        if not thumb_path.is_file():
            raise HTTPException(status_code=404, detail="Thumbnail not found.")
        return FileResponse(path=str(thumb_path), media_type="image/jpeg")

    @app.delete("/api/v1/jobs/{job_id}", tags=["jobs"])
    async def delete_or_cancel_job(job_id: str, request: Request) -> dict[str, str]:
        ok, action = await _manager(request).cancel_or_delete(job_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {"job_id": job_id, "action": action}

    return app


app = create_app()

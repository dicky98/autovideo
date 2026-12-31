"""Single-GPU async task queue, SSE event fan-out, and JSON job persistence."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import random
import threading
import time
import uuid

from .config import Settings
from .engine import BaseVideoEngine, GenerationCancelledError, GenerationInput
from .schemas import JobMetrics, JobProgress, JobResponse

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


@dataclass
class _QueueItem:
    job_id: str
    gen_input: GenerationInput
    cancel_event: threading.Event = field(default_factory=threading.Event)


class TaskManager:
    """Serializes GPU inference on a single dedicated worker thread while keeping FastAPI non-blocking."""

    def __init__(self, settings: Settings, engine: BaseVideoEngine) -> None:
        self.settings = settings
        self.engine = engine
        self._jobs: dict[str, JobResponse] = {}
        self._items: dict[str, _QueueItem] = {}
        self._subscribers: dict[str, list[asyncio.Queue[JobResponse]]] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=settings.max_queue_size)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wan22-gpu")
        self._worker_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running_job_id: str | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self.settings.ensure_runtime_dirs()
        self._load_persisted_jobs()
        self._loop = asyncio.get_running_loop()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="autovideo-queue-worker")

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _job_json_path(self, job_id: str) -> Path:
        return self.settings.jobs_dir / f"{job_id}.json"

    def _persist_job(self, job: JobResponse) -> None:
        path = self._job_json_path(job.job_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def _load_persisted_jobs(self) -> None:
        loaded = 0
        for p in sorted(self.settings.jobs_dir.glob("*.json")):
            try:
                job = JobResponse.model_validate_json(p.read_text(encoding="utf-8"))
                if job.status in {"queued", "running"}:
                    job.status = "failed"
                    job.error = "Service restarted before job completed."
                    job.progress.stage = "failed"
                    job.completed_at = datetime.now(timezone.utc)
                    self._persist_job(job)
                self._jobs[job.job_id] = job
                loaded += 1
            except Exception as exc:
                logger.warning("Skipping corrupt job metadata %s: %s", p, exc)
        if loaded:
            logger.info("Restored %d persisted job records from %s", loaded, self.settings.jobs_dir)

    def _publish(self, job: JobResponse) -> None:
        snapshot = job.model_copy(deep=True)
        for q in list(self._subscribers.get(job.job_id, [])):
            try:
                q.put_nowait(snapshot)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(snapshot)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass

    def subscribe(self, job_id: str) -> asyncio.Queue[JobResponse]:
        q: asyncio.Queue[JobResponse] = asyncio.Queue(maxsize=64)
        self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[JobResponse]) -> None:
        subs = self._subscribers.get(job_id)
        if subs and q in subs:
            subs.remove(q)
            if not subs:
                self._subscribers.pop(job_id, None)

    def get_job(self, job_id: str) -> JobResponse | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def list_jobs(self, *, limit: int = 50) -> list[JobResponse]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.model_copy(deep=True) for j in ordered[:limit]]

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def running_job_id(self) -> str | None:
        return self._running_job_id

    @property
    def total_jobs(self) -> int:
        return len(self._jobs)

    async def submit(
        self,
        *,
        mode: str,
        prompt: str,
        negative_prompt: str | None,
        width: int,
        height: int,
        num_frames: int,
        num_inference_steps: int,
        guidance_scale: float,
        guidance_scale_2: float | None,
        flow_shift: float,
        fps: int,
        seed: int | None,
        input_image=None,
        last_image=None,
        input_image_size: tuple[int, int] | None = None,
    ) -> JobResponse:
        if self._queue.full():
            raise OverflowError(f"Generation queue is full (max_queue_size={self.settings.max_queue_size}).")

        job_id = uuid.uuid4().hex[:16]
        resolved_seed = seed if seed is not None else random.SystemRandom().randint(0, (1 << 32) - 1)
        video_path = self.settings.videos_dir / f"{job_id}.mp4"
        thumb_path = self.settings.videos_dir / f"{job_id}.jpg"
        model_id = self.engine.model_id_for_mode(mode)  # type: ignore[arg-type]

        job = JobResponse(
            job_id=job_id,
            mode=mode,  # type: ignore[arg-type]
            status="queued",
            engine=self.engine.backend_name,
            model_id=model_id,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            guidance_scale_2=guidance_scale_2,
            flow_shift=flow_shift,
            fps=fps,
            seed=resolved_seed,
            has_last_image=last_image is not None,
            progress=JobProgress(step=0, total_steps=num_inference_steps, fraction=0.0, stage="queued"),
            metrics=JobMetrics(
                input_image_size=list(input_image_size) if input_image_size else None,
            ),
            created_at=datetime.now(timezone.utc),
        )

        gen_input = GenerationInput(
            job_id=job_id,
            mode=mode,  # type: ignore[arg-type]
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            guidance_scale_2=guidance_scale_2,
            flow_shift=flow_shift,
            fps=fps,
            seed=resolved_seed,
            output_video_path=video_path,
            output_thumbnail_path=thumb_path,
            input_image=input_image,
            last_image=last_image,
        )

        with self._lock:
            self._jobs[job_id] = job
            self._items[job_id] = _QueueItem(job_id=job_id, gen_input=gen_input)
            self._persist_job(job)

        await self._queue.put(job_id)
        self._publish(job)
        return job.model_copy(deep=True)

    async def cancel_or_delete(self, job_id: str) -> tuple[bool, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, "not_found"
            item = self._items.get(job_id)
            if job.status in {"queued", "running"}:
                if item is not None:
                    item.cancel_event.set()
                if job.status == "queued":
                    job.status = "cancelled"
                    job.progress.stage = "cancelled"
                    job.completed_at = datetime.now(timezone.utc)
                    self._persist_job(job)
                    self._items.pop(job_id, None)
                    self._publish(job)
                    return True, "cancelled"
                job.progress.stage = "cancelling"
                self._persist_job(job)
                self._publish(job)
                return True, "cancelling"

            # Delete terminal job metadata + media files
            self._jobs.pop(job_id, None)
            self._items.pop(job_id, None)
            for p in (
                self._job_json_path(job_id),
                self.settings.videos_dir / f"{job_id}.mp4",
                self.settings.videos_dir / f"{job_id}.jpg",
            ):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            return True, "deleted"

    async def _worker_loop(self) -> None:
        assert self._loop is not None
        while True:
            job_id = await self._queue.get()
            try:
                with self._lock:
                    item = self._items.get(job_id)
                    job = self._jobs.get(job_id)
                    if job is None or item is None or job.status == "cancelled" or item.cancel_event.is_set():
                        continue
                    job.status = "running"
                    job.started_at = datetime.now(timezone.utc)
                    job.progress.stage = "starting"
                    self._running_job_id = job_id
                    self._persist_job(job)
                    self._publish(job)

                t_start = time.monotonic()

                def on_progress(step: int, total: int, stage: str, timestep: float | None) -> None:
                    elapsed = round(time.monotonic() - t_start, 2)
                    frac = round(min(1.0, step / max(1, total)), 4)

                    def _apply() -> None:
                        with self._lock:
                            j = self._jobs.get(job_id)
                            if j is None or j.status != "running":
                                return
                            j.progress = JobProgress(
                                step=step,
                                total_steps=total,
                                fraction=frac,
                                stage=stage,
                                timestep=timestep,
                                elapsed_seconds=elapsed,
                            )
                            self._publish(j)

                    if self._loop and not self._loop.is_closed():
                        self._loop.call_soon_threadsafe(_apply)

                try:
                    output = await self._loop.run_in_executor(
                        self._executor,
                        self.engine.generate,
                        item.gen_input,
                        on_progress,
                        item.cancel_event,
                    )
                    with self._lock:
                        j = self._jobs[job_id]
                        j.status = "completed"
                        j.completed_at = datetime.now(timezone.utc)
                        j.progress = JobProgress(
                            step=j.num_inference_steps,
                            total_steps=j.num_inference_steps,
                            fraction=1.0,
                            stage="completed",
                            timestep=0.0,
                            elapsed_seconds=output.inference_seconds,
                        )
                        j.metrics.inference_seconds = output.inference_seconds
                        j.metrics.seconds_per_step = output.seconds_per_step
                        j.metrics.peak_vram_gb = output.peak_vram_gb
                        j.metrics.file_size_bytes = output.file_size_bytes
                        j.metrics.duration_seconds = output.duration_seconds
                        j.video_url = f"/api/v1/jobs/{job_id}/video"
                        j.thumbnail_url = f"/api/v1/jobs/{job_id}/thumbnail"
                        self._persist_job(j)
                        self._publish(j)
                except GenerationCancelledError:
                    with self._lock:
                        j = self._jobs[job_id]
                        j.status = "cancelled"
                        j.completed_at = datetime.now(timezone.utc)
                        j.progress.stage = "cancelled"
                        j.progress.elapsed_seconds = round(time.monotonic() - t_start, 2)
                        self._persist_job(j)
                        self._publish(j)
                except Exception as exc:
                    logger.exception("Job %s failed", job_id)
                    with self._lock:
                        j = self._jobs[job_id]
                        j.status = "failed"
                        j.error = str(exc)
                        j.completed_at = datetime.now(timezone.utc)
                        j.progress.stage = "failed"
                        j.progress.elapsed_seconds = round(time.monotonic() - t_start, 2)
                        self._persist_job(j)
                        self._publish(j)
                finally:
                    with self._lock:
                        self._items.pop(job_id, None)
                        self._running_job_id = None
            finally:
                self._queue.task_done()

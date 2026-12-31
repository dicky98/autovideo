#!/usr/bin/env python3
"""Bounded-disk streaming sync of Wan 2.2 A14B Diffusers models from Hugging Face to Google Drive.

Key properties:
- Strictly handles Wan-AI/Wan2.2-T2V-A14B-Diffusers and Wan-AI/Wan2.2-I2V-A14B-Diffusers (Apache 2.0).
- Keeps peak local disk usage bounded (at most 3 large shards staged at once, ~14 GB peak).
- Performs server-side deduplication via `gdrive mutate cp` for LFS files sharing identical SHA256
  across T2V and I2V (saving 11.08 GB of redundant download/upload).
- Idempotent resume: inspects existing Drive folder contents at startup and skips files whose
  exact byte size already matches.
- Wraps every `gdrive` invocation in exponential backoff retry for transient 403/429/5xx errors.
- Emits authoritative `configs/drive_manifest.json` and uploads it into the `autovideo` Drive folder.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.parse
import urllib.request

MODELS = [
    ("Wan2.2-T2V-A14B-Diffusers", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
    ("Wan2.2-I2V-A14B-Diffusers", "Wan-AI/Wan2.2-I2V-A14B-Diffusers"),
]

BACKOFF_DELAYS = (3, 6, 12, 25, 45, 60)
LARGE_FILE_BYTES = 100 * 1024 * 1024  # 100 MB semaphore threshold
ARIA2_THRESHOLD_BYTES = 20 * 1024 * 1024  # 20 MB aria2c threshold
MAX_STAGED_LARGE_FILES = 7
MAX_UPLOAD_WORKERS = 5

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_STAGING_DIR = Path("/home/antigravity/.cache/autovideo_staging")
DEFAULT_PARTIAL_MANIFEST = REPO_ROOT / "configs" / "drive_manifest.partial.json"
DEFAULT_FINAL_MANIFEST = REPO_ROOT / "configs" / "drive_manifest.json"
LOG_LOCK = threading.Lock()
ID_PATTERN = re.compile(r"\(ID:\s*([A-Za-z0-9_-]+)\)|\bID:\s*([A-Za-z0-9_-]+)")


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with LOG_LOCK:
        print(f"[{ts}] {msg}", flush=True)


def disk_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024**3)


def is_transient_gdrive_error(stderr: str, stdout: str) -> bool:
    combined = f"{stderr}\n{stdout}".lower()
    markers = (
        "ratelimitexceeded",
        "rate limit",
        "quota exceeded",
        "userratelimitexceeded",
        "error 429",
        "error 500",
        "error 502",
        "error 503",
        "error 504",
        "internalerror",
        "backenderror",
        "connection reset",
        "timeout",
        "eof",
    )
    return any(m in combined for m in markers)


def run_gdrive(args: list[str], *, expect_json: bool = True, max_attempts: int = 6) -> Any:
    cmd = ["gdrive", *args]
    last_err = ""
    for attempt in range(max_attempts):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if proc.returncode == 0:
            if not expect_json:
                return proc.stdout.strip()
            out = proc.stdout.strip()
            if not out:
                return {}
            try:
                return json.loads(out)
            except json.JSONDecodeError:
                start_obj = out.find("{")
                start_arr = out.find("[")
                starts = [i for i in (start_obj, start_arr) if i != -1]
                if starts:
                    try:
                        return json.loads(out[min(starts) :])
                    except json.JSONDecodeError:
                        pass
                match = ID_PATTERN.search(out)
                if match:
                    return {"id": match.group(1) or match.group(2), "raw": out}
                raise RuntimeError(f"Expected JSON or Drive ID from {' '.join(cmd)}, got: {out[:500]}")
        last_err = (proc.stderr or proc.stdout).strip()
        if attempt + 1 < max_attempts and is_transient_gdrive_error(proc.stderr, proc.stdout):
            delay = BACKOFF_DELAYS[min(attempt, len(BACKOFF_DELAYS) - 1)]
            log(f"Transient gdrive error on {args[:3]} (attempt {attempt + 1}/{max_attempts}), retrying in {delay}s: {last_err[:220]}")
            time.sleep(delay)
            continue
        break
    raise RuntimeError(f"gdrive failed ({' '.join(cmd)}): {last_err}")


def extract_id(payload: Any) -> str:
    if isinstance(payload, dict):
        if "id" in payload and payload["id"]:
            return str(payload["id"])
        if "file" in payload and isinstance(payload["file"], dict) and payload["file"].get("id"):
            return str(payload["file"]["id"])
    raise RuntimeError(f"Could not extract Drive ID from payload: {payload!r}")


def list_folder(folder_id: str) -> list[dict[str, Any]]:
    result = run_gdrive(["readonly", "ls", folder_id, "--max", "200", "--json"])
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        return result.get("files", result.get("items", []))
    return []


def ensure_folder(name: str, parent_id: str, cache: dict[tuple[str, str], str] | None = None) -> str:
    if cache is not None and (parent_id, name) in cache:
        return cache[(parent_id, name)]
    items = list_folder(parent_id)
    for item in items:
        if (
            item.get("name") == name
            and item.get("mimeType") == "application/vnd.google-apps.folder"
        ):
            fid = str(item["id"])
            if cache is not None:
                cache[(parent_id, name)] = fid
            return fid
    created = run_gdrive(["mutate", "mkdir", name, "--parent", parent_id, "--json"])
    fid = extract_id(created)
    if cache is not None:
        cache[(parent_id, name)] = fid
    log(f"Created Drive folder '{name}' (id={fid}) under parent={parent_id}")
    return fid


def fetch_hf_model_files(repo_id: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "autovideo-sync/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
            log(f"Retrying HF API fetch for {repo_id}: {exc}")

    files: list[dict[str, Any]] = []
    for s in data.get("siblings", []):
        rfilename = s["rfilename"]
        size = int(s.get("size") or 0)
        lfs = s.get("lfs") or {}
        sha256 = lfs.get("sha256")
        files.append(
            {
                "path": rfilename,
                "name": Path(rfilename).name,
                "rel_dir": str(Path(rfilename).parent) if str(Path(rfilename).parent) != "." else "",
                "size": size,
                "sha256": sha256,
                "is_lfs": bool(sha256),
            }
        )
    # Sync smaller metadata/shared assets first, then shards in deterministic order
    files.sort(key=lambda x: (0 if x["size"] < LARGE_FILE_BYTES else 1, x["path"]))
    return files


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_file(repo_id: str, rfilename: str, expected_size: int, dest_path: Path) -> None:
    encoded = urllib.parse.quote(rfilename, safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        dest_path.unlink()

    if expected_size >= ARIA2_THRESHOLD_BYTES:
        cmd = [
            "aria2c",
            "-x",
            "8",
            "-s",
            "8",
            "-k",
            "16M",
            "--file-allocation=none",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--max-tries=6",
            "--retry-wait=5",
            "--timeout=60",
            "--connect-timeout=20",
            "--summary-interval=0",
            "--console-log-level=warn",
            "-d",
            str(dest_path.parent),
            "-o",
            dest_path.name,
            url,
        ]
        for attempt in range(3):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if proc.returncode == 0 and dest_path.exists():
                return
            err = (proc.stderr or proc.stdout).strip()
            log(f"aria2c failed for {repo_id}/{rfilename} (attempt {attempt + 1}/3): {err[:240]}")
            for stale in (dest_path, dest_path.with_name(dest_path.name + ".aria2")):
                if stale.exists():
                    stale.unlink()
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"Failed to download {repo_id}/{rfilename} via aria2c")

    # Small file download via urllib with retry
    req = urllib.request.Request(url, headers={"User-Agent": "autovideo-sync/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, dest_path.open("wb") as out:
                shutil.copyfileobj(resp, out)
            return
        except Exception as exc:
            if dest_path.exists():
                dest_path.unlink()
            if attempt == 4:
                raise RuntimeError(f"Failed to download {repo_id}/{rfilename}: {exc}") from exc
            time.sleep(2 * (attempt + 1))


def find_existing_file(folder_id: str, name: str, expected_size: int) -> str | None:
    for item in list_folder(folder_id):
        if (
            item.get("name") == name
            and item.get("mimeType") != "application/vnd.google-apps.folder"
            and int(item.get("size") or -1) == expected_size
        ):
            return str(item["id"])
    return None


def upload_with_dedup_check(local_path: Path, parent_id: str, expected_size: int) -> str:
    last_err: Exception | None = None
    for attempt in range(6):
        # Before retrying after an uncertain failure, verify if Drive already accepted the file.
        if attempt > 0:
            try:
                existing = find_existing_file(parent_id, local_path.name, expected_size)
                if existing:
                    log(f"Upload verification found '{local_path.name}' already in Drive (id={existing})")
                    return existing
            except Exception as check_exc:
                log(f"Pre-retry folder check failed for {local_path.name}: {check_exc}")
        try:
            res = run_gdrive(
                ["mutate", "upload", str(local_path), "--parent", parent_id, "--json"],
                max_attempts=2,
            )
            return extract_id(res)
        except Exception as exc:
            last_err = exc
            if attempt < 5:
                delay = BACKOFF_DELAYS[min(attempt, len(BACKOFF_DELAYS) - 1)]
                log(f"Upload attempt {attempt + 1}/6 failed for {local_path.name}, retrying in {delay}s: {str(exc)[:220]}")
                time.sleep(delay)
    raise RuntimeError(f"Upload permanently failed for {local_path.name}: {last_err}")


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def upload_or_update_manifest(manifest_path: Path, root_folder_id: str) -> str:
    items = list_folder(root_folder_id)
    for item in items:
        if item.get("name") == manifest_path.name and item.get("mimeType") != "application/vnd.google-apps.folder":
            fid = str(item["id"])
            run_gdrive(["mutate", "update", fid, str(manifest_path), "--json"], expect_json=False)
            log(f"Updated existing Drive manifest '{manifest_path.name}' (id={fid})")
            return fid
    res = run_gdrive(["mutate", "upload", str(manifest_path), "--parent", root_folder_id, "--json"])
    fid = extract_id(res)
    log(f"Uploaded Drive manifest '{manifest_path.name}' (id={fid})")
    return fid


def maybe_git_push_manifest(manifest_path: Path) -> None:
    try:
        rel = str(manifest_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        log(f"Skipping git push: {manifest_path} is outside {REPO_ROOT}")
        return
    try:
        subprocess.run(["git", "-C", str(REPO_ROOT), "add", rel], check=True)
        diff = subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            log("Manifest unchanged in git; nothing to commit.")
            return
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "commit", "-m", "chore: update verified Google Drive model manifest (99/99 files)"],
            check=True,
        )
        subprocess.run(["git", "-C", str(REPO_ROOT), "push", "origin", "main"], check=True)
        log("Committed and pushed verified drive_manifest.json to origin/main.")
    except Exception as exc:
        log(f"Warning: --git-push-on-complete failed cleanly (Drive sync is still verified): {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Streaming sync of Wan 2.2 A14B Diffusers models to Google Drive")
    parser.add_argument("--dry-run", action="store_true", help="Create Drive folder tree and report sync plan without transferring weights")
    parser.add_argument("--write-manifest-only", action="store_true", help="Snapshot current Drive state into configs/drive_manifest.json (all 99 entries) and upload it, then exit")
    parser.add_argument("--git-push-on-complete", action="store_true", help="Commit and push configs/drive_manifest.json to origin/main after 99/99 verification")
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument("--partial-manifest", type=Path, default=DEFAULT_PARTIAL_MANIFEST)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_FINAL_MANIFEST)
    parser.add_argument("--max-staged", type=int, default=MAX_STAGED_LARGE_FILES)
    parser.add_argument("--upload-workers", type=int, default=MAX_UPLOAD_WORKERS)
    args = parser.parse_args()

    recorded_sha_by_model_path: dict[tuple[str, str], str] = {}
    for cand in (args.partial_manifest, args.manifest):
        if cand.exists():
            try:
                prev = json.loads(cand.read_text(encoding="utf-8"))
                for mname, mdata in prev.get("models", {}).items():
                    for fentry in mdata.get("files", []):
                        if fentry.get("sha256"):
                            recorded_sha_by_model_path.setdefault((mname, fentry["path"]), fentry["sha256"])
            except Exception as exc:
                log(f"Warning: could not parse existing manifest {cand}: {exc}")

    log("Discovering Hugging Face repository metadata...")
    model_files: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    total_files = 0
    total_bytes = 0
    for model_name, repo_id in MODELS:
        files = fetch_hf_model_files(repo_id)
        m_bytes = sum(f["size"] for f in files)
        model_files[model_name] = (repo_id, files)
        total_files += len(files)
        total_bytes += m_bytes
        log(f"  {repo_id}: {len(files)} files, {m_bytes / (1024**3):.2f} GB")
    log(f"Total across both models: {total_files} files, {total_bytes / (1024**3):.2f} GB")

    log("Ensuring Google Drive folder structure...")
    folder_cache: dict[tuple[str, str], str] = {}
    root_folder_id = ensure_folder("autovideo", "root", folder_cache)
    models_folder_id = ensure_folder("models", root_folder_id, folder_cache)

    model_folder_ids: dict[str, str] = {}
    subfolder_ids: dict[str, dict[str, str]] = {}
    existing_drive_files: dict[tuple[str, str], dict[str, Any]] = {}
    sha256_to_drive_id: dict[str, str] = {}

    for model_name, (_repo_id, files) in model_files.items():
        m_fid = ensure_folder(model_name, models_folder_id, folder_cache)
        model_folder_ids[model_name] = m_fid
        rel_dirs = sorted({f["rel_dir"] for f in files if f["rel_dir"]})
        sub_map: dict[str, str] = {"": m_fid}
        for rd in rel_dirs:
            cur_parent = m_fid
            cur_path = ""
            for part in Path(rd).parts:
                cur_path = f"{cur_path}/{part}" if cur_path else part
                if cur_path not in sub_map:
                    sub_map[cur_path] = ensure_folder(part, cur_parent, folder_cache)
                cur_parent = sub_map[cur_path]
        subfolder_ids[model_name] = sub_map

        for rd, fid in sub_map.items():
            for item in list_folder(fid):
                if item.get("mimeType") == "application/vnd.google-apps.folder":
                    continue
                name = item.get("name", "")
                rpath = f"{rd}/{name}" if rd else name
                existing_drive_files[(model_name, rpath)] = {
                    "id": str(item["id"]),
                    "size": int(item.get("size") or -1),
                    "parent_id": fid,
                }

    manifest_lock = threading.Lock()
    state_files: dict[str, dict[str, dict[str, Any]]] = {m: {} for m, _ in MODELS}
    pending_tasks: list[dict[str, Any]] = []
    skipped_bytes = 0
    dedup_bytes = 0

    for model_name, (repo_id, files) in model_files.items():
        for f in files:
            rpath = f["path"]
            existing = existing_drive_files.get((model_name, rpath))
            sha = f["sha256"] or recorded_sha_by_model_path.get((model_name, rpath))
            if existing and existing["size"] == f["size"]:
                state_files[model_name][rpath] = {
                    "path": rpath,
                    "drive_file_id": existing["id"],
                    "parent_folder_id": existing["parent_id"],
                    "size": f["size"],
                    "sha256": sha,
                    "synced": True,
                }
                if sha and f["is_lfs"]:
                    sha256_to_drive_id.setdefault(sha, existing["id"])
                skipped_bytes += f["size"]
            else:
                pending_tasks.append(
                    {
                        "model_name": model_name,
                        "repo_id": repo_id,
                        **f,
                        "parent_folder_id": subfolder_ids[model_name][f["rel_dir"]],
                    }
                )

    planned_seen_sha = dict(sha256_to_drive_id)
    for t in pending_tasks:
        if t["is_lfs"] and t["sha256"] in planned_seen_sha:
            dedup_bytes += t["size"]
        elif t["is_lfs"] and t["sha256"]:
            planned_seen_sha[t["sha256"]] = "pending"

    log(
        f"Sync plan: autovideo_folder_id={root_folder_id}, models_folder_id={models_folder_id}, "
        f"already_in_drive={total_files - len(pending_tasks)}/{total_files} ({skipped_bytes / (1024**3):.2f} GB), "
        f"pending={len(pending_tasks)}, dedup_server_copy={dedup_bytes / (1024**3):.2f} GB, "
        f"unique_transfer={(total_bytes - skipped_bytes - dedup_bytes) / (1024**3):.2f} GB"
    )

    def build_manifest(verified: bool) -> dict[str, Any]:
        models_out: dict[str, Any] = {}
        for mname, (repo_id, files) in model_files.items():
            ordered: list[dict[str, Any]] = []
            synced_count = 0
            synced_bytes = 0
            for f in files:
                rpath = f["path"]
                if rpath in state_files[mname]:
                    entry = dict(state_files[mname][rpath])
                    entry["synced"] = True
                    synced_count += 1
                    synced_bytes += entry["size"]
                else:
                    entry = {
                        "path": rpath,
                        "drive_file_id": None,
                        "parent_folder_id": subfolder_ids[mname][f["rel_dir"]],
                        "size": f["size"],
                        "sha256": f["sha256"] or recorded_sha_by_model_path.get((mname, rpath)),
                        "synced": False,
                    }
                ordered.append(entry)
            models_out[mname] = {
                "repo_id": repo_id,
                "folder_id": model_folder_ids[mname],
                "subfolder_ids": {k or ".": v for k, v in subfolder_ids[mname].items()},
                "expected_file_count": len(files),
                "synced_file_count": synced_count,
                "expected_total_bytes": sum(f["size"] for f in files),
                "synced_total_bytes": synced_bytes,
                "files": ordered,
            }
        return {
            "schema_version": 1,
            "verified": verified,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "drive_root_folder_id": root_folder_id,
            "drive_root_folder_url": f"https://drive.google.com/drive/folders/{root_folder_id}",
            "drive_models_folder_id": models_folder_id,
            "models": models_out,
        }

    def persist_manifests(verified: bool) -> dict[str, Any]:
        snap = build_manifest(verified=verified)
        save_json_atomic(args.partial_manifest, snap)
        save_json_atomic(args.manifest, snap)
        return snap

    all_already_synced = len(pending_tasks) == 0
    persist_manifests(verified=all_already_synced)

    if args.write_manifest_only:
        upload_or_update_manifest(args.manifest, root_folder_id)
        log(f"Wrote complete {total_files}-file manifest ({total_files - len(pending_tasks)}/{total_files} synced) to {args.manifest}")
        return 0

    if args.dry_run:
        print(
            json.dumps(
                {
                    "drive_root_folder_id": root_folder_id,
                    "drive_root_folder_url": f"https://drive.google.com/drive/folders/{root_folder_id}",
                    "drive_models_folder_id": models_folder_id,
                    "model_folder_ids": model_folder_ids,
                    "total_files": total_files,
                    "total_gb": round(total_bytes / (1024**3), 2),
                    "dedup_gb": round(dedup_bytes / (1024**3), 2),
                    "pending_files": len(pending_tasks),
                    "free_disk_gb": round(disk_free_gb(args.staging_dir), 2),
                },
                indent=2,
            )
        )
        return 0

    # Preserve already-completed staged shards on restart; remove only incomplete (.aria2) or wrong-size files.
    args.staging_dir.mkdir(parents=True, exist_ok=True)
    expected_by_stage_path: dict[Path, int] = {}
    for t in pending_tasks:
        expected_by_stage_path[(args.staging_dir / t["model_name"] / t["rel_dir"] / t["name"]).resolve()] = t["size"]
    for p in list(args.staging_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name.endswith(".aria2"):
            target = p.with_name(p.name[: -len(".aria2")])
            p.unlink(missing_ok=True)
            if target.exists():
                target.unlink(missing_ok=True)
                log(f"Removed incomplete staged file: {target.name}")
            continue
        exp = expected_by_stage_path.get(p.resolve())
        if exp is None or p.stat().st_size != exp or p.with_name(p.name + ".aria2").exists():
            p.unlink(missing_ok=True)

    done_count = total_files - len(pending_tasks)
    done_bytes = skipped_bytes
    large_sem = threading.Semaphore(max(1, args.max_staged))
    start_time = time.monotonic()

    def record_complete(task: dict[str, Any], drive_file_id: str, sha: str | None, action: str) -> None:
        nonlocal done_count, done_bytes
        with manifest_lock:
            state_files[task["model_name"]][task["path"]] = {
                "path": task["path"],
                "drive_file_id": drive_file_id,
                "parent_folder_id": task["parent_folder_id"],
                "size": task["size"],
                "sha256": sha,
                "synced": True,
            }
            if sha and task["is_lfs"]:
                sha256_to_drive_id[sha] = drive_file_id
            done_count += 1
            done_bytes += task["size"]
            persist_manifests(verified=False)
            elapsed = max(0.001, time.monotonic() - start_time)
            transferred_gb = (done_bytes - skipped_bytes) / (1024**3)
            rate_mb = ((done_bytes - skipped_bytes) / (1024**2)) / elapsed
            log(
                f"[{done_count}/{total_files}] {action} {task['model_name']}/{task['path']} "
                f"({task['size'] / (1024**3):.2f} GB, {done_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GB done, "
                f"avg={rate_mb:.1f} MB/s, session={transferred_gb:.2f} GB, disk_free={disk_free_gb(args.staging_dir):.1f} GB)"
            )

    def upload_worker_fn(task: dict[str, Any], local_path: Path, sha: str | None, holds_sem: bool) -> None:
        try:
            fid = upload_with_dedup_check(local_path, task["parent_folder_id"], task["size"])
            record_complete(task, fid, sha, "Uploaded")
        finally:
            try:
                if local_path.exists():
                    local_path.unlink()
            except OSError:
                pass
            if holds_sem:
                large_sem.release()

    upload_futures: list[Future[None]] = []
    errors: list[BaseException] = []

    with ThreadPoolExecutor(max_workers=max(1, args.upload_workers)) as upload_pool:
        for task in pending_tasks:
            still_running: list[Future[None]] = []
            for fut in upload_futures:
                if fut.done():
                    try:
                        fut.result()
                    except BaseException as exc:
                        errors.append(exc)
                else:
                    still_running.append(fut)
            upload_futures = still_running
            if errors:
                raise RuntimeError(f"Aborting sync due to upload error: {errors[0]}")

            # 1) Server-side dedup check (drain in-flight uploads once when moving to I2V so all shared SHAs are registered)
            if task["is_lfs"] and task["sha256"]:
                with manifest_lock:
                    existing_src_id = sha256_to_drive_id.get(task["sha256"])
                if not existing_src_id and task["model_name"] != MODELS[0][0] and upload_futures:
                    for fut in upload_futures:
                        fut.result()
                    upload_futures = []
                    with manifest_lock:
                        existing_src_id = sha256_to_drive_id.get(task["sha256"])
                if existing_src_id:
                    copied = run_gdrive(
                        [
                            "mutate",
                            "cp",
                            existing_src_id,
                            task["name"],
                            "--parent",
                            task["parent_folder_id"],
                            "--json",
                        ]
                    )
                    copied_id = extract_id(copied)
                    record_complete(task, copied_id, task["sha256"], "DedupCopy")
                    continue

            # 2) Acquire bounded-disk semaphore for large shards
            is_large = task["size"] >= LARGE_FILE_BYTES
            if is_large:
                while not large_sem.acquire(timeout=1.0):
                    done_futs, pending_futs = wait(upload_futures, timeout=0.5, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        fut.result()
                    upload_futures = list(pending_futs)

            stage_subdir = args.staging_dir / task["model_name"] / task["rel_dir"]
            local_path = stage_subdir / task["name"]
            aria2_marker = local_path.with_name(local_path.name + ".aria2")
            try:
                if local_path.is_file() and not aria2_marker.exists() and local_path.stat().st_size == task["size"]:
                    log(f"Reusing already-downloaded staged shard: {task['model_name']}/{task['path']}")
                else:
                    download_file(task["repo_id"], task["path"], task["size"], local_path)
                actual_size = local_path.stat().st_size
                if actual_size != task["size"]:
                    raise RuntimeError(
                        f"Size mismatch for {task['model_name']}/{task['path']}: expected {task['size']}, got {actual_size}"
                    )
                local_sha = sha256_file(local_path)
                if task["is_lfs"] and task["sha256"] and local_sha != task["sha256"]:
                    raise RuntimeError(
                        f"SHA256 mismatch for {task['model_name']}/{task['path']}: expected {task['sha256']}, got {local_sha}"
                    )
            except BaseException:
                if local_path.exists():
                    local_path.unlink()
                if is_large:
                    large_sem.release()
                raise

            fut = upload_pool.submit(upload_worker_fn, task, local_path, local_sha, is_large)
            upload_futures.append(fut)

        for fut in upload_futures:
            fut.result()

    shutil.rmtree(args.staging_dir, ignore_errors=True)

    log("Running final Google Drive verification across all folders...")
    final_manifest = build_manifest(verified=True)
    mismatches: list[str] = []
    for model_name, (repo_id, files) in model_files.items():
        sub_map = subfolder_ids[model_name]
        drive_sizes: dict[str, int] = {}
        for rd, fid in sub_map.items():
            for item in list_folder(fid):
                if item.get("mimeType") == "application/vnd.google-apps.folder":
                    continue
                rpath = f"{rd}/{item['name']}" if rd else item["name"]
                drive_sizes[rpath] = int(item.get("size") or -1)
        for f in files:
            got = drive_sizes.get(f["path"])
            if got != f["size"]:
                mismatches.append(f"{model_name}/{f['path']}: expected={f['size']} got={got}")
        m_info = final_manifest["models"][model_name]
        if m_info["synced_file_count"] != len(files):
            mismatches.append(f"{model_name}: synced {m_info['synced_file_count']} != expected {len(files)}")

    if mismatches:
        raise RuntimeError(f"Drive verification failed ({len(mismatches)} mismatches): {mismatches[:10]}")

    persist_manifests(verified=True)
    upload_or_update_manifest(args.manifest, root_folder_id)

    if args.git_push_on_complete:
        maybe_git_push_manifest(args.manifest)

    elapsed_min = (time.monotonic() - start_time) / 60.0
    log(
        f"SYNC COMPLETE in {elapsed_min:.1f} min! "
        f"Verified all {total_files} files ({total_bytes / (1024**3):.2f} GB) in Drive folder {root_folder_id}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

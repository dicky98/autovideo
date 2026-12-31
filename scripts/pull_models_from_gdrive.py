#!/usr/bin/env python3
"""Pull and verify Wan 2.2 A14B Diffusers weights on an H100 host from Google Drive (with HF fallback).

Supported methods:
  - rclone      : High-speed pull via rclone (`--transfers 8 --checkers 16 --drive-chunk-size 128M`),
                  with optional Hugging Face fallback for any file not yet synced to Drive.
  - api         : Direct Google Drive v3 API streaming using GDRIVE_ACCESS_TOKEN or
                  GOOGLE_APPLICATION_CREDENTIALS, dynamic folder ID lookup for pending manifest entries,
                  HTTP Range resume, local hardlink dedup, and optional HF fallback.
  - hf          : Direct pull from Hugging Face (aria2c -x 8 -s 8 when installed, else streaming httpx)
                  with local hardlink dedup and manifest size/SHA256 verification.
  - verify-only : Validate an existing local models directory against configs/drive_manifest.json.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from typing import Any
import urllib.parse

import httpx

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_MANIFEST = REPO_ROOT / "configs" / "drive_manifest.json"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    with LOG_LOCK:
        print(msg, flush=True)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def deduplicate_local_models(manifest: dict[str, Any], models_dir: Path) -> int:
    """Hardlink identical SHA256 shards already present under one model folder into the other."""
    seen: dict[str, Path] = {}
    linked = 0
    for model_name, mdata in manifest.get("models", {}).items():
        for entry in mdata.get("files", []):
            sha = entry.get("sha256")
            if not sha:
                continue
            target = models_dir / model_name / entry["path"]
            if target.is_file() and target.stat().st_size == entry["size"]:
                seen.setdefault(sha, target)
    for model_name, mdata in manifest.get("models", {}).items():
        for entry in mdata.get("files", []):
            sha = entry.get("sha256")
            if not sha or sha not in seen:
                continue
            target = models_dir / model_name / entry["path"]
            src = seen[sha]
            if target.resolve() == src.resolve():
                continue
            if not target.is_file() or target.stat().st_size != entry["size"]:
                link_or_copy(src, target)
                linked += 1
    return linked


def verify_models(manifest: dict[str, Any], models_dir: Path, *, quick: bool = False) -> list[str]:
    errors: list[str] = []
    total_files = 0
    verified_bytes = 0
    for model_name, mdata in manifest.get("models", {}).items():
        for entry in mdata.get("files", []):
            total_files += 1
            path = models_dir / model_name / entry["path"]
            if not path.is_file():
                errors.append(f"MISSING: {model_name}/{entry['path']}")
                continue
            actual_size = path.stat().st_size
            if actual_size != entry["size"]:
                errors.append(
                    f"SIZE_MISMATCH: {model_name}/{entry['path']} expected={entry['size']} actual={actual_size}"
                )
                continue
            if not quick and entry.get("sha256"):
                actual_sha = sha256_file(path)
                if actual_sha != entry["sha256"]:
                    errors.append(
                        f"SHA256_MISMATCH: {model_name}/{entry['path']} expected={entry['sha256']} actual={actual_sha}"
                    )
                    continue
            verified_bytes += actual_size
    log(
        f"Verification summary: {total_files - len(errors)}/{total_files} files valid "
        f"({verified_bytes / (1024**3):.2f} GB, mode={'quick-size' if quick else 'full-sha256'})"
    )
    return errors


def _get_api_access_token() -> str:
    env_token = os.environ.get("GDRIVE_ACCESS_TOKEN", "").strip()
    if env_token:
        return env_token
    cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if cred_path and Path(cred_path).is_file():
        try:
            from google.auth.transport.requests import Request  # type: ignore[import-not-found]
            from google.oauth2 import service_account  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Service-account auth requires google-auth (`pip install google-auth requests`)."
            ) from exc
        creds = service_account.Credentials.from_service_account_file(
            cred_path,
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
        )
        creds.refresh(Request())
        return str(creds.token)
    raise RuntimeError(
        "Missing Google Drive credentials for --method api. "
        "Export GDRIVE_ACCESS_TOKEN or set GOOGLE_APPLICATION_CREDENTIALS, "
        "or use `--method rclone` / `--method hf`."
    )


def _list_drive_folder_files(
    client: httpx.Client,
    parent_folder_id: str,
    token: str,
) -> dict[str, tuple[str, int]]:
    """List files inside a Drive folder via v3 API, returning ``name -> (id, size)``."""
    headers = {"Authorization": f"Bearer {token}"}
    q = f"'{parent_folder_id}' in parents and trashed = false"
    found: dict[str, tuple[str, int]] = {}
    page_token: str | None = None
    while True:
        params: dict[str, Any] = {
            "q": q,
            "fields": "nextPageToken,files(id,name,size,mimeType)",
            "pageSize": 200,
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if page_token:
            params["pageToken"] = page_token
        resp = client.get("https://www.googleapis.com/drive/v3/files", headers=headers, params=params, timeout=60.0)
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("files", []):
            if item.get("mimeType") == "application/vnd.google-apps.folder":
                continue
            name = item.get("name")
            if name and item.get("id"):
                found[str(name)] = (str(item["id"]), int(item.get("size") or -1))
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return found


def resolve_pending_drive_ids(
    manifest: dict[str, Any],
    client: httpx.Client,
    token: str,
) -> int:
    """Dynamically resolve ``drive_file_id: None`` entries by listing each Drive parent folder once."""
    folder_cache: dict[str, dict[str, tuple[str, int]]] = {}
    resolved = 0
    for model_name, mdata in manifest.get("models", {}).items():
        for entry in mdata.get("files", []):
            if entry.get("drive_file_id"):
                continue
            parent_id = entry.get("parent_folder_id")
            if not parent_id:
                continue
            if parent_id not in folder_cache:
                try:
                    folder_cache[parent_id] = _list_drive_folder_files(client, parent_id, token)
                except Exception as exc:
                    log(f"Warning: could not list Drive folder {parent_id} ({model_name}): {exc}")
                    folder_cache[parent_id] = {}
            fname = Path(entry["path"]).name
            match = folder_cache[parent_id].get(fname)
            if match and match[1] == entry["size"]:
                entry["drive_file_id"] = match[0]
                entry["synced"] = True
                resolved += 1
    return resolved


def _download_url_range(
    client: httpx.Client,
    url: str,
    dest: Path,
    expected_size: int,
    *,
    headers: dict[str, str] | None = None,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    resume_from = part.stat().st_size if part.is_file() else 0
    if resume_from > expected_size:
        part.unlink()
        resume_from = 0

    req_headers = dict(headers or {})
    if resume_from > 0:
        req_headers["Range"] = f"bytes={resume_from}-"

    with client.stream("GET", url, headers=req_headers, timeout=300.0) as resp:
        if resp.status_code == 416 and resume_from == expected_size:
            part.replace(dest)
            return
        resp.raise_for_status()
        mode = "ab" if resp.status_code == 206 else "wb"
        with part.open(mode) as f:
            for chunk in resp.iter_bytes(chunk_size=4 * 1024 * 1024):
                f.write(chunk)

    if part.stat().st_size != expected_size:
        raise RuntimeError(
            f"Incomplete download for {dest.name}: got {part.stat().st_size}, expected {expected_size}"
        )
    part.replace(dest)


def _download_hf_file(client: httpx.Client, repo_id: str, rpath: str, dest: Path, expected_size: int) -> None:
    encoded = urllib.parse.quote(rpath, safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected_size >= 20 * 1024 * 1024 and shutil.which("aria2c"):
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
            "--summary-interval=0",
            "--console-log-level=warn",
            "-d",
            str(dest.parent),
            "-o",
            dest.name,
            url,
        ]
        proc = subprocess.run(cmd)
        if proc.returncode == 0 and dest.is_file() and dest.stat().st_size == expected_size:
            return
        log(f"aria2c fallback to httpx streaming for {repo_id}/{rpath}")
    _download_url_range(client, url, dest, expected_size, headers={"User-Agent": "autovideo-pull/1.0"})


def _plan_unique_pending(
    manifest: dict[str, Any],
    models_dir: Path,
) -> tuple[list[tuple[str, str, str, dict[str, Any]]], dict[str, list[Path]]]:
    """Return deduplicated pending files ``(model_name, repo_id, rpath, entry)`` and SHA256 alias targets."""
    seen_sha: dict[str, Path] = {}
    aliases: dict[str, list[Path]] = {}
    scheduled_sha: dict[str, Path] = {}
    unique: list[tuple[str, str, str, dict[str, Any]]] = []

    for model_name, mdata in manifest.get("models", {}).items():
        repo_id = mdata.get("repo_id") or f"Wan-AI/{model_name}"
        for entry in mdata.get("files", []):
            dst = models_dir / model_name / entry["path"]
            sha = entry.get("sha256")
            if dst.is_file() and dst.stat().st_size == entry["size"]:
                if sha:
                    seen_sha.setdefault(sha, dst)
                continue
            if sha and sha in seen_sha:
                link_or_copy(seen_sha[sha], dst)
                continue
            if sha and sha in scheduled_sha:
                aliases.setdefault(sha, []).append(dst)
                continue
            if sha:
                scheduled_sha[sha] = dst
                aliases.setdefault(sha, [])
            unique.append((model_name, repo_id, entry["path"], entry))
    return unique, aliases


def pull_via_hf(
    manifest: dict[str, Any],
    models_dir: Path,
    *,
    workers: int = 4,
    verify_sha: bool = True,
    only_missing: bool = False,
) -> None:
    linked = deduplicate_local_models(manifest, models_dir)
    if linked:
        log(f"Hardlinked {linked} already-present duplicate shard(s) locally.")
    unique, aliases = _plan_unique_pending(manifest, models_dir)
    total = len(unique)
    if total == 0:
        return
    label = "missing files via Hugging Face fallback" if only_missing else "unique files directly from Hugging Face"
    log(f"Downloading {total} {label} (workers={workers})...")

    with httpx.Client(follow_redirects=True) as client:
        def worker(item: tuple[str, str, str, dict[str, Any]]) -> str:
            model_name, repo_id, rpath, entry = item
            dst = models_dir / model_name / rpath
            _download_hf_file(client, repo_id, rpath, dst, entry["size"])
            if verify_sha and entry.get("sha256"):
                got = sha256_file(dst)
                if got != entry["sha256"]:
                    dst.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA256 mismatch for {model_name}/{rpath}")
            for alias_dst in aliases.get(entry.get("sha256") or "", []):
                link_or_copy(dst, alias_dst)
            return f"{model_name}/{rpath} ({entry['size'] / (1024**3):.2f} GB)"

        # When aria2c is present, keep concurrency modest so 8-stream downloads don't thrash
        eff_workers = min(workers, 2) if shutil.which("aria2c") else max(1, workers)
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(worker, item) for item in unique]
            done = 0
            for fut in as_completed(futs):
                done += 1
                log(f"[{done}/{total}] HF Pulled {fut.result()}")


def pull_via_api(
    manifest: dict[str, Any],
    models_dir: Path,
    *,
    workers: int = 4,
    verify_sha: bool = True,
    fallback_hf: bool = True,
) -> None:
    token = _get_api_access_token()
    linked = deduplicate_local_models(manifest, models_dir)
    if linked:
        log(f"Hardlinked {linked} already-present duplicate shard(s) locally.")

    with httpx.Client(follow_redirects=True) as client:
        resolved = resolve_pending_drive_ids(manifest, client, token)
        if resolved:
            log(f"Dynamically resolved {resolved} newly synced Drive file ID(s).")

        unique, aliases = _plan_unique_pending(manifest, models_dir)
        total = len(unique)
        if total == 0:
            return
        log(f"Downloading {total} unique files via Google Drive API (workers={workers}, fallback_hf={fallback_hf})...")

        def worker(item: tuple[str, str, str, dict[str, Any]]) -> str:
            model_name, repo_id, rpath, entry = item
            dst = models_dir / model_name / rpath
            fid = entry.get("drive_file_id")
            source = "Drive"
            if fid:
                url = f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media&supportsAllDrives=true"
                _download_url_range(
                    client,
                    url,
                    dst,
                    entry["size"],
                    headers={"Authorization": f"Bearer {token}"},
                )
            elif fallback_hf:
                source = "HF-fallback"
                _download_hf_file(client, repo_id, rpath, dst, entry["size"])
            else:
                raise RuntimeError(
                    f"File {model_name}/{rpath} is not yet synced to Drive (drive_file_id is null). "
                    "Enable --fallback-hf or wait for sync completion."
                )

            if verify_sha and entry.get("sha256"):
                got = sha256_file(dst)
                if got != entry["sha256"]:
                    dst.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA256 mismatch for {model_name}/{rpath}")
            for alias_dst in aliases.get(entry.get("sha256") or "", []):
                link_or_copy(dst, alias_dst)
            return f"[{source}] {model_name}/{rpath} ({entry['size'] / (1024**3):.2f} GB)"

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(worker, item) for item in unique]
            done = 0
            for fut in as_completed(futs):
                done += 1
                log(f"[{done}/{total}] Pulled {fut.result()}")


def pull_via_rclone(
    manifest: dict[str, Any],
    models_dir: Path,
    *,
    remote: str,
    remote_path: str | None,
    transfers: int = 8,
    checkers: int = 16,
    chunk_size: str = "128M",
    fallback_hf: bool = True,
    hf_workers: int = 2,
    verify_sha: bool = True,
) -> None:
    if not shutil.which("rclone"):
        raise RuntimeError(
            "rclone is not installed. Install it via `curl https://rclone.org/install.sh | sudo bash` "
            "or use `--method api` / `--method hf`."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    folder_id = manifest.get("drive_models_folder_id")
    base_remote = f"{remote.rstrip(':')}:"
    src = f"{base_remote}{remote_path}" if remote_path else base_remote

    cmd = [
        "rclone",
        "copy",
        src,
        str(models_dir),
        "--transfers",
        str(transfers),
        "--checkers",
        str(checkers),
        "--drive-chunk-size",
        chunk_size,
        "--fast-list",
        "--progress",
    ]
    if not remote_path and folder_id:
        cmd.extend(["--drive-root-folder-id", folder_id])

    log(f"Running rclone: {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"rclone copy failed with exit code {proc.returncode}")

    linked = deduplicate_local_models(manifest, models_dir)
    if linked:
        log(f"Hardlinked {linked} shared shard(s) locally.")

    if fallback_hf:
        pull_via_hf(manifest, models_dir, workers=hf_workers, verify_sha=verify_sha, only_missing=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pull Wan 2.2 A14B Diffusers models from Google Drive (or HF fallback)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--method", choices=("rclone", "api", "hf", "verify-only"), default="rclone")
    parser.add_argument("--rclone-remote", default="gdrive", help="Configured rclone remote name (default: gdrive)")
    parser.add_argument("--rclone-path", default=None, help="Optional remote path override (e.g. autovideo/models)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent downloads for --method api / --method hf")
    parser.add_argument("--fallback-hf", dest="fallback_hf", action="store_true", default=True, help="Download any files missing from Drive directly from Hugging Face (default: enabled)")
    parser.add_argument("--no-fallback-hf", dest="fallback_hf", action="store_false", help="Disable Hugging Face fallback")
    parser.add_argument("--quick", action="store_true", help="Skip SHA256 hashing during verify-only")
    parser.add_argument("--verify-sha256", action="store_true", help="Run full SHA256 verification after pull")
    args = parser.parse_args()

    if not args.manifest.is_file():
        print(f"ERROR: Manifest not found at {args.manifest}", file=sys.stderr)
        return 1

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    if args.method == "rclone":
        pull_via_rclone(
            manifest,
            args.models_dir,
            remote=args.rclone_remote,
            remote_path=args.rclone_path,
            fallback_hf=args.fallback_hf,
            hf_workers=args.workers,
            verify_sha=args.verify_sha256,
        )
    elif args.method == "api":
        pull_via_api(
            manifest,
            args.models_dir,
            workers=args.workers,
            verify_sha=args.verify_sha256,
            fallback_hf=args.fallback_hf,
        )
    elif args.method == "hf":
        pull_via_hf(
            manifest,
            args.models_dir,
            workers=args.workers,
            verify_sha=args.verify_sha256,
            only_missing=False,
        )

    errors = verify_models(
        manifest,
        args.models_dir,
        quick=(not args.verify_sha256 and args.quick) or (args.method != "verify-only" and not args.verify_sha256),
    )
    if errors:
        for err in errors[:30]:
            print(f"  {err}", file=sys.stderr)
        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more errors", file=sys.stderr)
        return 2

    log("All Wan 2.2 A14B model files verified successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

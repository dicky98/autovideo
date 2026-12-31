"""Image loading, validation, and Wan 2.2 modulo-16 aspect-ratio resizing helpers."""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Union
from urllib.parse import urlparse

import httpx
from PIL import Image, ImageOps

ImageSource = Union[bytes, Path, str]

MOD_VALUE_DEFAULT = 16


def compute_aspect_ratio_dimensions(
    orig_width: int,
    orig_height: int,
    *,
    max_area: int = 1280 * 720,
    mod_value: int = MOD_VALUE_DEFAULT,
    min_dim: int = 256,
    max_dim: int = 1920,
) -> tuple[int, int]:
    """Compute Wan 2.2 modulo-``mod_value`` dimensions preserving input aspect ratio."""
    if orig_width <= 0 or orig_height <= 0:
        raise ValueError(f"Invalid source image dimensions: {orig_width}x{orig_height}")
    aspect_ratio = orig_height / orig_width
    height = round(math.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
    width = round(math.sqrt(max_area / aspect_ratio)) // mod_value * mod_value
    height = max(min_dim, min(max_dim, int(height)))
    width = max(min_dim, min(max_dim, int(width)))
    height = max(mod_value, (height // mod_value) * mod_value)
    width = max(mod_value, (width // mod_value) * mod_value)
    return width, height


def center_crop_and_resize(img: Image.Image, target_width: int, target_height: int) -> Image.Image:
    """Scale and center-crop without distortion to exact ``(target_width, target_height)``."""
    return ImageOps.fit(
        img,
        (target_width, target_height),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )


def decode_image_bytes(source: ImageSource, *, max_bytes: int = 25 * 1024 * 1024) -> bytes:
    """Load raw image bytes from bytes, local Path, base64 data URI, or HTTP(S) URL."""
    if isinstance(source, bytes):
        raw = source
    elif isinstance(source, Path):
        raw = source.read_bytes()
    elif isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith(("http://", "https://")):
            parsed = urlparse(stripped)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("Invalid image URL.")
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                with client.stream("GET", stripped) as resp:
                    resp.raise_for_status()
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"Remote image exceeds maximum allowed size ({max_bytes} bytes).")
                        chunks.append(chunk)
                    raw = b"".join(chunks)
        elif stripped.startswith("data:image/"):
            comma = stripped.find(",")
            if comma == -1:
                raise ValueError("Malformed image data URI.")
            raw = base64.b64decode(stripped[comma + 1 :], validate=False)
        else:
            # Treat as raw base64 string unless it points to an existing local file
            candidate = Path(stripped)
            if len(stripped) < 512 and candidate.is_file():
                raw = candidate.read_bytes()
            else:
                try:
                    raw = base64.b64decode(stripped, validate=True)
                except Exception as exc:
                    raise ValueError("String image input must be a valid HTTP(S) URL, data URI, or base64 payload.") from exc
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    if not raw:
        raise ValueError("Image payload is empty.")
    if len(raw) > max_bytes:
        raise ValueError(f"Image payload exceeds maximum allowed size ({max_bytes} bytes).")
    return raw


def load_and_prepare_image(
    source: ImageSource,
    *,
    target_width: int | None = None,
    target_height: int | None = None,
    max_area: int = 1280 * 720,
    mod_value: int = MOD_VALUE_DEFAULT,
    max_bytes: int = 25 * 1024 * 1024,
) -> tuple[Image.Image, int, int, tuple[int, int]]:
    """Decode, EXIF-orient, convert to RGB, and resize image for Wan 2.2 I2V.

    Returns ``(prepared_image, width, height, original_size)``.
    """
    raw = decode_image_bytes(source, max_bytes=max_bytes)
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            img = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Could not decode image: {exc}") from exc

    orig_size = img.size
    if target_width is not None and target_height is not None:
        if target_width % mod_value != 0 or target_height % mod_value != 0:
            raise ValueError(f"Target size {target_width}x{target_height} must be divisible by {mod_value}.")
        width, height = target_width, target_height
    else:
        width, height = compute_aspect_ratio_dimensions(
            orig_size[0],
            orig_size[1],
            max_area=max_area,
            mod_value=mod_value,
        )

    prepared = center_crop_and_resize(img, width, height)
    return prepared, width, height, orig_size

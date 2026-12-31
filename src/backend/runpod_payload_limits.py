"""Keep RunPod job submissions under the serverless API request-size limit.

RunPod rejects a ``POST /run`` (or ``/runsync``) body above 10 MiB with HTTP 400
``exceeded max body size of 10MiB``. Cloud generation adapters send input images
as base64 in the job ``input`` alongside the ComfyUI workflow, and one large
input image can exceed that limit on its own.

This module measures the serialized payload and, when necessary, downscales and
re-encodes base64 input images as JPEG until the body fits. Media that cannot be
shrunk here (videos, audio) raises a clear :class:`PayloadTooLargeError` instead
of a generic 500.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

#: RunPod's serverless API rejects request bodies above this size (HTTP 400).
DEFAULT_MAX_REQUEST_BYTES = 10 * 1024 * 1024
#: Environment override for tests/ops (bytes). Non-positive/invalid values are ignored.
MAX_REQUEST_ENV = "RUNPOD_MAX_REQUEST_BYTES"

#: Transport/encoder headroom kept below the hard limit.
_MAX_HEADROOM_BYTES = 64 * 1024

#: Largest pixel count decoded for recompression; guards against decompression bombs.
MAX_DECODE_PIXELS = 50_000_000

#: (longest edge, JPEG quality) candidates tried in order: highest fidelity first.
_IMAGE_LADDER: Tuple[Tuple[int, int], ...] = (
    (1536, 85),
    (1536, 75),
    (1280, 85),
    (1280, 75),
    (1024, 85),
    (1024, 75),
    (768, 85),
    (768, 75),
    (512, 85),
    (512, 70),
)


class PayloadTooLargeError(ValueError):
    """The RunPod job body cannot be brought under the request-size limit."""


class InvalidMediaError(ValueError):
    """An input image could not be decoded for payload recompression."""


def parse_limit(limit_bytes: Optional[int] = None) -> int:
    """Return the effective body limit in bytes (argument > env > 10 MiB)."""
    if limit_bytes is not None:
        if limit_bytes <= 0:
            raise ValueError("limit_bytes must be positive")
        return int(limit_bytes)
    raw = os.getenv(MAX_REQUEST_ENV, "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            logger.warning("⚠️ Ignoring non-numeric %s=%r", MAX_REQUEST_ENV, raw)
        else:
            if value > 0:
                return value
            logger.warning("⚠️ Ignoring non-positive %s=%r", MAX_REQUEST_ENV, raw)
    return DEFAULT_MAX_REQUEST_BYTES


def _target_bytes(limit: int) -> int:
    headroom = min(_MAX_HEADROOM_BYTES, max(1024, limit // 100))
    return max(1, limit - headroom)


def payload_json_bytes(payload: Dict[str, Any]) -> int:
    """Serialized body size in bytes, measured conservatively.

    ``json.dumps`` keeps its default separators (spaces) and ``ensure_ascii``
    escaping, so the result is never smaller than httpx's compact body.
    """
    return len(json.dumps(payload).encode("utf-8"))


def _decode_base64_payload(value: str) -> str:
    """Return the base64 part of a data URL or a bare base64 string."""
    if value.startswith("data:"):
        _, sep, rest = value.partition(",")
        if not sep:
            raise ValueError("malformed data URL (no comma separator)")
        return rest
    return value


def _decode_media(value: str) -> bytes:
    b64 = "".join(_decode_base64_payload(value).split())
    b64 += "=" * (-len(b64) % 4)
    return base64.b64decode(b64, validate=True)


def _flatten_to_rgb(img: Image.Image) -> Image.Image:
    """Return an RGB image, compositing transparency on white."""
    if img.mode == "RGB":
        return img
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return img.convert("RGB")


def _load_rgb_image(raw: bytes) -> Image.Image:
    """Decode image bytes once, apply EXIF orientation and flatten transparency."""
    with Image.open(io.BytesIO(raw)) as opened:
        pixels = opened.width * opened.height
        if pixels > MAX_DECODE_PIXELS:
            raise ValueError(
                f"image is {opened.width}x{opened.height}px ({pixels / 1_000_000:.1f} MP), "
                f"above the {MAX_DECODE_PIXELS // 1_000_000} megapixel decode budget"
            )
        img = _flatten_to_rgb(ImageOps.exif_transpose(opened))
        img.load()
    return img


def _encode_jpeg_from_image(source: Image.Image, max_edge: int, quality: int) -> str:
    """Downscale a decoded RGB image to ``max_edge`` and encode a JPEG data URL."""
    img = source.copy()
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _oversize_summary(payload: Dict[str, Any]) -> str:
    """Name the largest media entries so the operator knows what to shrink."""
    input_data = payload.get("input")
    if not isinstance(input_data, dict):
        return "no input media fields"
    parts = []
    for key in ("images", "videos", "audios"):
        mapping = input_data.get(key)
        if not isinstance(mapping, dict) or not mapping:
            continue
        named = [
            (name, value) for name, value in mapping.items() if isinstance(value, str)
        ]
        if not named:
            continue
        name, value = max(named, key=lambda item: len(item[1]))
        parts.append(f"{key}: {name} ({len(value) / 1_048_576:.1f} MiB base64)")
    workflow = input_data.get("workflow")
    if workflow is not None:
        workflow_bytes = len(json.dumps(workflow).encode("utf-8"))
        parts.append(f"workflow {workflow_bytes / 1024:.1f} KiB")
    return "; ".join(parts) or "no media fields"


def _too_large_message(
    payload: Dict[str, Any], total_bytes: int, limit: int, *, downscaled: bool = False
) -> str:
    input_data = payload.get("input")
    has_other_media = isinstance(input_data, dict) and any(
        isinstance(input_data.get(key), dict) and input_data.get(key)
        for key in ("videos", "audios")
    )
    if downscaled:
        prefix = (
            f"RunPod rejects request bodies above {limit / 1_048_576:.1f} MiB; even after "
            f"downscaling the input image(s) the job body is "
            f"{total_bytes / 1_048_576:.1f} MiB "
        )
        if has_other_media:
            advice = "Shorten or remove oversized reference videos/audio and retry."
        else:
            advice = "Remove or reduce the number of input images and retry."
    else:
        prefix = (
            f"RunPod rejects request bodies above {limit / 1_048_576:.1f} MiB; "
            f"this job body is {total_bytes / 1_048_576:.1f} MiB "
        )
        if has_other_media:
            advice = (
                "Input images are downscaled automatically; shorten or remove oversized "
                "reference videos/audio and retry."
            )
        else:
            advice = (
                "Input images are downscaled automatically; reduce the number or size of "
                "input images and retry."
            )
    return f"{prefix}({_oversize_summary(payload)}). {advice}"


def _replace_images(payload: Dict[str, Any], images: Dict[str, str]) -> Dict[str, Any]:
    input_data = payload.get("input")
    if not isinstance(input_data, dict):
        raise PayloadTooLargeError("payload has no input object to shrink")
    return {**payload, "input": {**input_data, "images": images}}


def enforce_runpod_payload_limit(
    payload: Dict[str, Any], limit_bytes: Optional[int] = None
) -> Dict[str, Any]:
    """Return ``payload`` fitting RunPod's body limit, or raise ``PayloadTooLargeError``.

    A payload already under the budget is returned untouched. Only base64
    ``input.images`` entries are recompressed; every other field stays verbatim.
    """
    limit = parse_limit(limit_bytes)
    target = _target_bytes(limit)
    total = payload_json_bytes(payload)
    if total <= target:
        return payload

    input_data = payload.get("input")
    images = input_data.get("images") if isinstance(input_data, dict) else None
    if not isinstance(images, dict) or not images:
        raise PayloadTooLargeError(_too_large_message(payload, total, limit))

    image_values = {
        name: value for name, value in images.items() if isinstance(value, str)
    }
    for name, value in images.items():
        if not isinstance(value, str):
            raise InvalidMediaError(
                f"input.images[{name!r}] is not a base64 string and cannot be downscaled."
            )

    fixed_chars = total - sum(len(value) for value in image_values.values())
    if fixed_chars > target:
        raise PayloadTooLargeError(_too_large_message(payload, total, limit))

    # Leave small images untouched: re-encoding a mask or icon that is nowhere near
    # the budget only loses alpha/quality.
    skip_below = max(target // 20, min(64 * 1024, target))
    small_images = {
        name: value for name, value in image_values.items() if len(value) <= skip_below
    }
    # Leaving small images untouched only works when the rest of the body still
    # fits; otherwise shrink every image.
    floor = fixed_chars + sum(len(value) for value in small_images.values())
    if floor > target:
        small_images = {}
    if len(small_images) == len(image_values):
        raise PayloadTooLargeError(_too_large_message(payload, total, limit))

    loaded: Dict[str, Image.Image] = {}
    for name, value in image_values.items():
        if name in small_images:
            continue
        try:
            loaded[name] = _load_rgb_image(_decode_media(value))
        except Exception as exc:
            raise InvalidMediaError(
                f"input.images[{name!r}] cannot be decoded as an image: {exc}. "
                "Use a smaller or valid PNG/JPEG/WebP input image."
            ) from exc

    best_payload: Optional[Dict[str, Any]] = None
    best_total = total
    for max_edge, quality in _IMAGE_LADDER:
        candidate: Dict[str, str] = {}
        for name, value in image_values.items():
            if name in small_images:
                candidate[name] = value
            else:
                candidate[name] = _encode_jpeg_from_image(
                    loaded[name], max_edge, quality
                )
        candidate_payload = _replace_images(payload, candidate)
        candidate_total = payload_json_bytes(candidate_payload)
        if candidate_total < best_total:
            best_payload, best_total = candidate_payload, candidate_total
        if candidate_total <= target:
            logger.info(
                "🖼️ RunPod payload recompressed: %.2f MiB → %.2f MiB (limit %.2f MiB); "
                "%d image(s) resized to max edge %dpx, JPEG q%d (%d left untouched)",
                total / 1_048_576,
                candidate_total / 1_048_576,
                limit / 1_048_576,
                len(loaded),
                max_edge,
                quality,
                len(small_images),
            )
            return candidate_payload

    if best_payload is not None:
        raise PayloadTooLargeError(
            _too_large_message(best_payload, best_total, limit, downscaled=True)
        )
    raise PayloadTooLargeError(_too_large_message(payload, total, limit))

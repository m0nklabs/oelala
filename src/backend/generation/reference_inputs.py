"""Shared MiniMax-H3 reference-input limits and validation.

The H3 Reference-to-Video node accepts up to 9 pictures, 3 videos and 3
standalone audio clips, with a combined maximum of 12 reference files. Audio
only makes sense alongside a visual reference (image or video). Both the local
and cloud R2V adapters use these helpers so the two routes accept exactly the
same requests.
"""

from __future__ import annotations

import os

from .types import GenerationRequest

MINIMAX_H3_MAX_REF_IMAGES = 9
MINIMAX_H3_MAX_REF_VIDEOS = 3
MINIMAX_H3_MAX_REF_AUDIOS = 3
MINIMAX_H3_MAX_REF_TOTAL = 12
DEFAULT_MAX_TOTAL_ENCODED_BYTES = 256 * 1024 * 1024

_MIME_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "image/gif": ".gif",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-msvideo": ".avi",
    "video/x-matroska": ".mkv",
    "video/m4v": ".m4v",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/webm": ".webm",
}


def data_url_extension(value: str, default: str) -> str:
    """Return a safe file extension for a base64 data URL, else *default*."""
    if not value.startswith("data:"):
        return default
    header = value[5:].split(",", 1)[0]
    mime = header.split(";", 1)[0].strip().lower()
    return _MIME_EXTENSIONS.get(mime, default)


def max_reference_total_bytes() -> int:
    """Encoded-size cap for all shared reference data URLs (env-overridable)."""
    raw = os.getenv("H3_REFERENCE_MAX_TOTAL_BYTES", "").strip()
    if raw:
        try:
            value = int(raw)
              if value > 0:
                  return value
          except ValueError:
              # Invalid override falls through to the default below.
              pass
    return DEFAULT_MAX_TOTAL_ENCODED_BYTES


def normalize_minimax_h3_references(
    req: GenerationRequest,
) -> tuple[list[str], list[str], list[str]]:
    """Merge legacy single fields with the list fields and enforce H3 limits.

    Returns ``(images, videos, audios)`` in prompt-reference order. Raises
    ``ValueError`` with an actionable message when a limit is exceeded or no
    visual reference is supplied.
    """
    images = [value for value in (req.input_images or []) if value]
    videos = [value for value in (req.input_videos or []) if value]
    audios = [value for value in (req.input_audios or []) if value]

    if req.input_video and req.input_video not in videos:
        videos.insert(0, req.input_video)
    if req.input_audio and req.input_audio not in audios:
        audios.insert(0, req.input_audio)

    if len(images) > MINIMAX_H3_MAX_REF_IMAGES:
        raise ValueError(
            f"MiniMax-H3 reference-to-video accepts at most "
            f"{MINIMAX_H3_MAX_REF_IMAGES} reference images (got {len(images)})"
        )
    if len(videos) > MINIMAX_H3_MAX_REF_VIDEOS:
        raise ValueError(
            f"MiniMax-H3 reference-to-video accepts at most "
            f"{MINIMAX_H3_MAX_REF_VIDEOS} reference videos (got {len(videos)})"
        )
    if len(audios) > MINIMAX_H3_MAX_REF_AUDIOS:
        raise ValueError(
            f"MiniMax-H3 reference-to-video accepts at most "
            f"{MINIMAX_H3_MAX_REF_AUDIOS} reference audio clips (got {len(audios)})"
        )
    total = len(images) + len(videos) + len(audios)
    if total > MINIMAX_H3_MAX_REF_TOTAL:
        raise ValueError(
            f"MiniMax-H3 reference-to-video accepts at most "
            f"{MINIMAX_H3_MAX_REF_TOTAL} reference files in total (got {total})"
        )
    if not images and not videos:
        raise ValueError(
            "MiniMax-H3 reference-to-video requires at least one reference "
            "image or video (audio cannot be used on its own)"
        )
    encoded_bytes = sum(len(value) for value in images + videos + audios)
    max_bytes = max_reference_total_bytes()
    if encoded_bytes > max_bytes:
        raise ValueError(
            "MiniMax-H3 reference media is too large: "
            f"{encoded_bytes / (1024 * 1024):.1f} MB of encoded data exceeds "
            f"the {max_bytes / (1024 * 1024):.0f} MB limit"
        )
    return images, videos, audios

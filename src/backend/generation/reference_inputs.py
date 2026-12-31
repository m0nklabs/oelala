"""Shared MiniMax-H3 reference-input limits and validation.

The H3 Reference-to-Video node accepts up to 9 pictures, 3 videos and 3
standalone audio clips, with a combined maximum of 12 reference files. Audio
only makes sense alongside a visual reference (image or video). Both the local
and cloud R2V adapters use these helpers so the two routes accept exactly the
same requests.
"""

from __future__ import annotations

from .h3_config import get_h3_config
from .types import GenerationRequest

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
    comma = value.find(",", 5)
    if comma == -1:
        return default
    header = value[5:comma]
    mime = header.split(";", 1)[0].strip().lower()
    return _MIME_EXTENSIONS.get(mime, default)


def max_reference_total_bytes() -> int:
    """Encoded-size cap for all shared reference data URLs."""
    return get_h3_config().max_reference_total_bytes


def normalize_minimax_h3_references(
    req: GenerationRequest,
    *,
    require_visual: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Merge legacy single fields with the list fields and enforce H3 limits.

    Returns ``(images, videos, audios)`` in prompt-reference order. Raises
    ``ValueError`` with an actionable message when a limit is exceeded or no
    visual reference is supplied (unless ``require_visual`` is False, for a
    shared sequence set whose visual requirement is checked per scene).
    """
    images = [value for value in (req.input_images or []) if value]
    videos = [value for value in (req.input_videos or []) if value]
    audios = [value for value in (req.input_audios or []) if value]

    if req.input_video and req.input_video not in videos:
        videos.insert(0, req.input_video)
    if req.input_audio and req.input_audio not in audios:
        audios.insert(0, req.input_audio)

    cfg = get_h3_config()
    if len(images) > cfg.max_reference_images:
        raise ValueError(
            f"MiniMax-H3 reference-to-video accepts at most "
            f"{cfg.max_reference_images} reference images (got {len(images)})"
        )
    if len(videos) > cfg.max_reference_videos:
        raise ValueError(
            f"MiniMax-H3 reference-to-video accepts at most "
            f"{cfg.max_reference_videos} reference videos (got {len(videos)})"
        )
    if len(audios) > cfg.max_reference_audios:
        raise ValueError(
            f"MiniMax-H3 reference-to-video accepts at most "
            f"{cfg.max_reference_audios} reference audio clips (got {len(audios)})"
        )
    total = len(images) + len(videos) + len(audios)
    if total > cfg.max_reference_total:
        raise ValueError(
            f"MiniMax-H3 reference-to-video accepts at most "
            f"{cfg.max_reference_total} reference files in total (got {total})"
        )
    if require_visual and not images and not videos:
        raise ValueError(
            "MiniMax-H3 reference-to-video requires at least one reference "
            "image or video (audio cannot be used on its own)"
        )
    encoded_bytes = sum(len(value) for value in images + videos + audios)
    max_bytes = cfg.max_reference_total_bytes
    if encoded_bytes > max_bytes:
        raise ValueError(
            "MiniMax-H3 reference media is too large: "
            f"{encoded_bytes / (1024 * 1024):.1f} MB of encoded data exceeds "
            f"the {max_bytes / (1024 * 1024):.0f} MB limit"
        )
    return images, videos, audios

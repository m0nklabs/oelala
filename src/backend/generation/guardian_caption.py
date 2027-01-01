"""Guardian vision caption client for the caption adapters.

The ``local-caption-image`` and ``local-caption-video`` adapters receive a
``guardian_client_fn`` callable returning an object with async ``caption_image`` and
``caption_video`` methods. This module provides that client: a minimal wrapper around
Guardian's OpenAI-compatible multimodal ``/v1/chat/completions`` endpoint.

Deployment configuration is resolved from the shared helpers and never hardcoded:

* ``GUARDIAN_BASE_URL`` (fallback ``GUARDIAN_BASE``) and ``GUARDIAN_API_KEY``.
  The API key is sent only as a server-side ``Authorization`` header and is never logged.
* The vision model comes from the admin AI settings / ``VISION_MODEL`` env var via
  ``ai_settings``, the same resolution the backend's vision helpers use.
* ComfyUI VRAM is released before the call through ``guardian_client``'s helpers, so a
  caption request follows the existing Guardian vision request pattern.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

try:  # normal path: ``src/backend`` is on sys.path (the app imports siblings directly)
    import ai_settings
    import guardian_client as guardian
    import project_paths as paths
except ImportError:  # package import: ``src.backend.generation.guardian_caption``
    from .. import ai_settings, guardian_client as guardian, project_paths as paths

logger = logging.getLogger(__name__)

MISSING_GUARDIAN_BASE_MESSAGE = (
    "Guardian is not configured. Set GUARDIAN_BASE_URL (or GUARDIAN_BASE) "
    "to the Guardian base URL."
)
MISSING_VISION_MODEL_MESSAGE = (
    "No Guardian vision model is configured. Set VISION_MODEL or choose a model "
    "in Admin AI settings."
)

#: Sane upper bound so a bad ``max_frames`` cannot build an unbounded request.
MAX_VIDEO_CAPTION_FRAMES = 16
#: ffmpeg's fps filter timebase (1/fps) must stay below the signed 32-bit limit.
MAX_VIDEO_CAPTION_FRAME_INTERVAL = 1_000_000_000.0
_VIDEO_FRAME_EXTRACTION_TIMEOUT = 120.0

# Detail-level modifiers, matching the /caption-image vision prompts.
_DETAIL_LEVEL_PREFIXES: dict[int, str] = {
    1: "Be very brief (1-2 sentences max). ",
    2: "Keep it concise (2-3 sentences). ",
    3: "",
    4: (
        "Be thorough and detailed. Include subtle details about expression, texture, "
        "fabric, background elements, lighting direction, and compositional style. "
    ),
    5: (
        "Be EXHAUSTIVELY detailed. Describe EVERYTHING: exact pose and body language, "
        "every clothing item and accessory, hair style/color/texture, facial expression "
        "and micro-expressions, skin details, background elements and their positions, "
        "lighting setup (direction, color temperature, shadows), color palette, camera "
        "angle, depth of field, mood, atmosphere, art style, and any text or symbols "
        "visible. Leave nothing out. "
    ),
}

# Image caption modes, matching the /caption-image vision prompts. The adapter does
# not carry an NSFW intensity, so prompt_nsfw uses the endpoint's default (level 3).
_IMAGE_CAPTION_PROMPTS: dict[str, str] = {
    "brief": "In one sentence, describe the main subject of this image.",
    "detailed": (
        "Describe this image in rich detail: the main subject, their appearance, "
        "clothing, pose, expression, the background, lighting, colors, and overall mood."
    ),
    "tags": (
        "List comma-separated keywords that describe this image (subjects, style, "
        "colors, mood, technical details). Output only the comma-separated list."
    ),
    "structured": (
        "Describe this image using this exact format — Subject: ..., Style: ..., "
        "Mood: ..., Setting: ..., Colors: ..."
    ),
    "prompt_i2v": (
        "You are a prompt engineer for AI video generation (image-to-video). "
        "Describe the activity, motion, and action happening in this image as a video "
        "generation prompt. Focus on: what the subject is DOING, the movement/gesture, "
        "camera angle, and how the scene would continue as a video. Write in present "
        "tense, comma-separated cinematic style. Example format: 'woman walking through "
        "rain, slow motion, hair flowing, puddle reflections, cinematic tracking shot, "
        "moody blue lighting'. Output ONLY the prompt text, no explanations."
    ),
    "prompt_t2i": (
        "You are a prompt engineer for AI image generation (Stable Diffusion / SDXL / "
        "Flux). Describe this image as a detailed text-to-image prompt. Include: subject "
        "description, pose, clothing/appearance, setting, lighting, art style, camera "
        "angle, quality tags. Write in comma-separated tag style with quality boosters. "
        "Example format: 'beautiful woman, red dress, standing in garden, golden hour, "
        "bokeh, soft lighting, masterpiece, 8k, photorealistic'. Output ONLY the prompt "
        "text, no explanations."
    ),
    "prompt_nsfw": (
        "You are an uncensored prompt engineer for AI image/video generation. Write in "
        "comma-separated cinematic prompt style. Output ONLY the prompt text, no "
        "explanations. Describe this image with full nudity detail. Include: complete "
        "body description, anatomical details, nude poses, skin textures, body "
        "proportions, explicit body parts visible. Be anatomically specific and "
        "uncensored."
    ),
}

# Video caption modes documented by VideoCaptionAdapter (brief/detailed/timeline/prompt).
_VIDEO_CAPTION_PROMPTS: dict[str, str] = {
    "brief": "In one sentence, describe the main subject and action in this video.",
    "detailed": (
        "Describe this video in rich detail: the main subject(s), their appearance, "
        "clothing, actions over time, the setting, lighting, colors, camera motion "
        "and overall mood."
    ),
    "timeline": (
        "Describe what happens over time in this video, in order, with the "
        "approximate timestamp of each key event."
    ),
    "prompt": (
        "You are a prompt engineer for AI video generation. Describe the subject, "
        "action, motion, camera movement and setting in this video as a single "
        "video-generation prompt. Write in present tense, comma-separated cinematic "
        "style. Output ONLY the prompt text, no explanations."
    ),
}


def _strip_think_tags(text: str) -> str:
    """Strip <think> reasoning blocks from LLM output."""
    if not text or not text.strip():
        return text
    stripped = re.sub(r"<think>[\s\S]*?</think>", "", text)
    stripped = re.sub(r"<think>[\s\S]*$", "", stripped)
    stripped = stripped.strip()
    if not stripped and len(text) > 20:
        inner = re.sub(r"</?think>", "", text).strip()
        if inner:
            return inner
    return stripped


def _content_text(value: Any) -> str:
    """Extract plain text from a chat-message content string or content-parts list."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                if part:
                    parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "".join(parts)
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            return text
    return ""


def _message_text(message: dict[str, Any]) -> str:
    """Read a chat-completion message's text content, falling back to reasoning."""
    text = _content_text(message.get("content"))
    if not text:
        text = _content_text(message.get("reasoning_content"))
    return text


def _resolve_guardian_base_url(base_url: str | None) -> str:
    return (
        (base_url or "").strip()
        or (os.getenv("GUARDIAN_BASE_URL") or "").strip()
        or (os.getenv("GUARDIAN_BASE") or "").strip()
    ).rstrip("/")


def _encode_base64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _decode_media_payload(value: str | bytes, *, kind: str) -> bytes:
    """Decode base64 (optionally a ``data:`` URL) or pass raw bytes through."""
    if isinstance(value, (bytes, bytearray)):
        data = bytes(value)
    else:
        text = (value or "").strip()
        if text.startswith("data:"):
            _, _, text = text.partition(",")
        compact = "".join(text.split())
        if not compact:
            raise ValueError(f"{kind} captioning requires base64-encoded {kind} data")
        try:
            data = base64.b64decode(compact, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError(f"{kind} caption data is not valid base64") from error
    if not data:
        raise ValueError(f"{kind} captioning requires non-empty {kind} data")
    return data


def _detect_image_mime(data: bytes) -> str:
    """Detect common image MIME types from magic bytes (defaults to JPEG)."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] == b"GIF8":
        return "image/gif"
    return "image/jpeg"


def _image_caption_prompt(mode: str | None, detail_level: Any) -> str:
    normalized = (mode or "brief").strip().lower()
    prompt = _IMAGE_CAPTION_PROMPTS.get(normalized, _IMAGE_CAPTION_PROMPTS["detailed"])
    try:
        level = int(detail_level) if detail_level is not None else 3
    except (TypeError, ValueError):
        level = 3
    prefix = _DETAIL_LEVEL_PREFIXES.get(max(1, min(5, level)), "")
    return prefix + prompt


def _video_caption_prompt(
    mode: str | None, frame_count: int, frame_interval: float
) -> str:
    normalized = (mode or "brief").strip().lower()
    prompt = _VIDEO_CAPTION_PROMPTS.get(normalized, _VIDEO_CAPTION_PROMPTS["detailed"])
    timestamps = ", ".join(
        f"{index * frame_interval:.1f}s" for index in range(frame_count)
    )
    return (
        f"{prompt} The video is supplied as {frame_count} chronological frames "
        f"sampled about every {frame_interval:g}s "
        f"(approximate timestamps: {timestamps})."
    )


def _normalize_frame_interval(value: Any) -> float:
    try:
        interval = float(value)
    except (TypeError, ValueError):
        logger.warning("⚠️ Invalid video caption frame_interval=%r; using 1.0s", value)
        return 1.0
    if not math.isfinite(interval) or interval <= 0:
        logger.warning("⚠️ Invalid video caption frame_interval=%r; using 1.0s", value)
        return 1.0
    if interval > MAX_VIDEO_CAPTION_FRAME_INTERVAL:
        logger.warning(
            "⚠️ Video caption frame_interval=%r exceeds %s; clamping to %s",
            value,
            MAX_VIDEO_CAPTION_FRAME_INTERVAL,
            MAX_VIDEO_CAPTION_FRAME_INTERVAL,
        )
        interval = MAX_VIDEO_CAPTION_FRAME_INTERVAL
    return interval


def _normalize_max_frames(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        logger.warning("⚠️ Invalid video caption max_frames=%r; using 8", value)
        limit = 8
    if limit < 1:
        logger.warning("⚠️ Video caption max_frames=%r; using 1", value)
        limit = 1
    if limit > MAX_VIDEO_CAPTION_FRAMES:
        logger.warning(
            f"⚠️ Video caption max_frames={limit} exceeds "
            f"{MAX_VIDEO_CAPTION_FRAMES}; clamping to {MAX_VIDEO_CAPTION_FRAMES}"
        )
        limit = MAX_VIDEO_CAPTION_FRAMES
    return limit


def _extract_video_frames_jpeg(
    video_bytes: bytes,
    *,
    frame_interval: float,
    max_frames: int,
) -> list[bytes]:
    """Sample chronological JPEG frames from video bytes using ffmpeg."""
    from .prompt_writer.media import find_ffmpeg_binary

    try:
        ffmpeg = find_ffmpeg_binary()
    except Exception as error:  # noqa: BLE001 - surface an actionable caption error
        raise RuntimeError(f"Video captioning needs ffmpeg: {error}") from error

    frame_rate = 1.0 / frame_interval
    with tempfile.TemporaryDirectory(prefix="oelala-caption-video-") as temp_dir:
        temp = Path(temp_dir)
        source = temp / "input_video"
        source.write_bytes(video_bytes)
        pattern = temp / "frame_%04d.jpg"
        try:
            completed = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source),
                    "-vf",
                    (
                        f"fps={frame_rate:.12g}:eof_action=pass,"
                        "scale='min(768,iw)':-2,format=yuvj420p"
                    ),
                    "-frames:v",
                    str(max_frames),
                    "-q:v",
                    "3",
                    str(pattern),
                ],
                capture_output=True,
                text=True,
                timeout=_VIDEO_FRAME_EXTRACTION_TIMEOUT,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Video frame extraction timed out") from error
        except OSError as error:
            raise RuntimeError(f"Video frame extraction failed: {error}") from error
        if completed.returncode != 0:
            excerpt = " ".join((completed.stderr or "").split())[:300]
            raise RuntimeError(
                f"Video frame extraction failed (ffmpeg exit {completed.returncode})"
                + (f": {excerpt}" if excerpt else "")
            )
        frames = [path.read_bytes() for path in sorted(temp.glob("frame_*.jpg"))]
    if not frames:
        raise RuntimeError("No video frames could be extracted")
    return frames


class GuardianCaptionClient:
    """Minimal async Guardian vision client for the caption adapters."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        vision_model: str | None = None,
        settings_path: str | Path | None = None,
        timeout: float = 480.0,
        max_retries: int = 3,
        retry_delay: float = 15.0,
    ) -> None:
        self.base_url = _resolve_guardian_base_url(base_url)
        self.api_key = (
            api_key if api_key is not None else os.getenv("GUARDIAN_API_KEY", "")
        )
        self.vision_model = (vision_model or "").strip()
        self.settings_path = (
            Path(settings_path)
            if settings_path is not None
            else paths.data_dir() / "ai_settings.json"
        )
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.retry_delay = max(0.0, float(retry_delay))

    @property
    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    def _require_base_url(self) -> str:
        if not self.base_url:
            raise RuntimeError(MISSING_GUARDIAN_BASE_MESSAGE)
        return self.base_url

    def _resolve_vision_model(self) -> str:
        if self.vision_model:
            return self.vision_model
        settings = ai_settings.merged_settings(
            self.settings_path, prompt_system_default=""
        )
        model = (settings.get("vision_model") or "").strip()
        if not model:
            model = ai_settings.env_vision_model()
        if not model:
            raise RuntimeError(MISSING_VISION_MODEL_MESSAGE)
        return model

    async def caption_image(
        self,
        image_data: str | bytes,
        mode: str = "brief",
        detail_level: int | None = None,
    ) -> str:
        """Caption one image (base64 string or raw bytes) through Guardian vision."""
        base_url = self._require_base_url()
        vision_model = self._resolve_vision_model()
        raw = _decode_media_payload(image_data, kind="image")
        image_mime = _detect_image_mime(raw)
        content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:{image_mime};base64,{_encode_base64(raw)}"},
            },
            {"type": "text", "text": _image_caption_prompt(mode, detail_level)},
        ]
        return await self._vision_completion(
            content, base_url=base_url, vision_model=vision_model
        )

    async def caption_video(
        self,
        video_data: str | bytes,
        mode: str = "brief",
        frame_interval: float = 1.0,
        max_frames: int = 8,
    ) -> str:
        """Caption a video (base64 string or raw bytes) from sampled frames."""
        base_url = self._require_base_url()
        vision_model = self._resolve_vision_model()
        raw = _decode_media_payload(video_data, kind="video")
        interval = _normalize_frame_interval(frame_interval)
        limit = _normalize_max_frames(max_frames)
        frames = await asyncio.to_thread(
            _extract_video_frames_jpeg,
            raw,
            frame_interval=interval,
            max_frames=limit,
        )
        content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{_encode_base64(frame)}"},
            }
            for frame in frames
        ]
        content.append(
            {
                "type": "text",
                "text": _video_caption_prompt(mode, len(frames), interval),
            }
        )
        return await self._vision_completion(
            content, base_url=base_url, vision_model=vision_model
        )

    async def _vision_completion(
        self,
        content: list[dict[str, Any]],
        *,
        base_url: str | None = None,
        vision_model: str | None = None,
    ) -> str:
        base_url = base_url or self._require_base_url()
        vision_model = vision_model or self._resolve_vision_model()
        await guardian.wait_for_comfyui_idle()
        await guardian.free_comfyui_vram()

        body: dict[str, Any] = {
            "model": vision_model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.3,
        }
        endpoint = f"{base_url}/v1/chat/completions"
        headers = self._headers
        for attempt in range(self.max_retries):
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, headers=headers
                ) as client:
                    response = await client.post(endpoint, json=body)
            except httpx.ConnectError as error:
                logger.warning("⚠️ Guardian not reachable for vision captioning")
                raise RuntimeError("Guardian is not reachable") from error
            except httpx.TimeoutException as error:
                raise RuntimeError("Guardian vision request timed out") from error
            except httpx.HTTPError as error:
                logger.warning(
                    "⚠️ Guardian vision request failed: %s", type(error).__name__
                )
                raise RuntimeError("Guardian vision request failed") from error

            if response.status_code in (502, 503, 504) and attempt < (
                self.max_retries - 1
            ):
                logger.info(
                    f"⏳ Guardian {response.status_code} (vision model loading), "
                    f"retry {attempt + 1}/{self.max_retries} in "
                    f"{self.retry_delay:.0f}s..."
                )
                await asyncio.sleep(self.retry_delay)
                continue

            if response.status_code >= 400:
                logger.error(
                    f"❌ Guardian vision request failed with HTTP "
                    f"{response.status_code}"
                )
                raise RuntimeError(
                    f"Guardian vision request failed with HTTP "
                    f"{response.status_code}"
                )

            try:
                result = response.json()
            except ValueError as error:
                raise RuntimeError("Guardian returned invalid JSON") from error
            if not isinstance(result, dict):
                raise RuntimeError("Guardian returned an invalid response")
            choices = result.get("choices") or []
            if not isinstance(choices, list) or not choices:
                raise RuntimeError("Guardian response has no choices")
            choice = choices[0] if isinstance(choices[0], dict) else {}
            message = choice.get("message") or {}
            if not isinstance(message, dict):
                message = {}
            raw = _message_text(message)
            caption = _strip_think_tags(raw).strip()
            if not caption:
                raise RuntimeError("Guardian returned an empty caption")
            return caption

        raise RuntimeError("Guardian vision request failed after retries")

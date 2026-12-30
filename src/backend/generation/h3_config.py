"""Runtime configuration for MiniMax-H3 reference inputs and sequences.

Every policy value introduced for H3 reference-to-video is an environment
override with a validated default: reference limits, frame grid, scene bounds,
timeouts, store cap and credit tiers. Values are read on demand so env changes
apply without re-importing the application.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Optional

DEFAULT_H3_FPS = 24
DEFAULT_H3_FRAME_STEP = 17
DEFAULT_H3_FRAME_OFFSET = 5
DEFAULT_H3_MIN_FRAMES = 124
DEFAULT_H3_MAX_FRAMES = 362
DEFAULT_H3_MIN_SCENE_SECONDS = 5.0
DEFAULT_H3_MAX_SCENE_SECONDS = 15.0
DEFAULT_H3_MIN_SCENES = 2
DEFAULT_H3_MAX_SCENES = 8
DEFAULT_H3_MAX_JOBS = 50
DEFAULT_H3_POLL_INTERVAL = 2.0
DEFAULT_H3_STATUS_POLL_SECONDS = 3.0
DEFAULT_H3_SCENE_TIMEOUT_SECONDS = 3600
DEFAULT_H3_MISSING_GRACE_SECONDS = 60
DEFAULT_H3_FINALIZE_ATTEMPTS = 3
DEFAULT_H3_FINALIZE_RETRY_SECONDS = 2.0
DEFAULT_H3_MAX_REF_IMAGES = 9
DEFAULT_H3_MAX_REF_VIDEOS = 3
DEFAULT_H3_MAX_REF_AUDIOS = 3
DEFAULT_H3_MAX_REF_TOTAL = 12
DEFAULT_H3_MAX_REF_TOTAL_BYTES = 256 * 1024 * 1024
DEFAULT_H3_DEFAULT_PROMPT = (
    "Use the provided reference media to generate the target video; keep "
    "identities, motion, camera and sound coherent."
)

DEFAULT_H3_CLOUD_R2V_CREDIT_TIERS = (
    {"max_frames": 124, "credits": 5},
    {"max_frames": 210, "credits": 8},
    {"max_frames": None, "credits": 15},
)
DEFAULT_H3_LOCAL_R2V_CREDIT_TIERS = ({"max_frames": None, "credits": 0},)


@dataclass(frozen=True)
class H3CreditTier:
    """One frame-bounded credit price; the final tier is a catch-all."""

    max_frames: Optional[int]
    credits: int

    def to_public_dict(self) -> dict[str, Any]:
        return {"max_frames": self.max_frames, "credits": self.credits}


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer (got {raw!r})") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {value})")
    return value


def _env_float(name: str, default: float, *, minimum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number (got {raw!r})") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {raw!r})")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {value})")
    return value


def _parse_credit_tiers(
    name: str, default: tuple[dict[str, Any], ...]
) -> tuple[H3CreditTier, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        parsed: Any = list(default)
    else:
        text = raw.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{name} must be a JSON credit-tier list or a non-negative integer "
                f"(got {raw!r})"
            ) from exc
        if isinstance(parsed, int) and not isinstance(parsed, bool):
            parsed = [{"max_frames": None, "credits": parsed}]
    if not isinstance(parsed, list) or not parsed:
        raise ValueError(f"{name} must define at least one credit tier")

    tiers: list[H3CreditTier] = []
    previous_max = 0
    for index, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValueError(f"{name}[{index}] must be an object")
        credits = item.get("credits")
        if not isinstance(credits, int) or isinstance(credits, bool) or credits < 0:
            raise ValueError(f"{name}[{index}].credits must be an integer >= 0")
        max_frames = item.get("max_frames")
        if max_frames is not None:
            if (
                not isinstance(max_frames, int)
                or isinstance(max_frames, bool)
                or max_frames < 1
            ):
                raise ValueError(
                    f"{name}[{index}].max_frames must be null or an integer >= 1"
                )
            if max_frames <= previous_max:
                raise ValueError(f"{name} max_frames values must strictly increase")
            previous_max = max_frames
        elif index != len(parsed) - 1:
            raise ValueError(f"{name}: only the final tier may have max_frames: null")
        tiers.append(H3CreditTier(max_frames=max_frames, credits=credits))

    if tiers[-1].max_frames is not None:
        raise ValueError(f"{name}: the final tier must omit max_frames (catch-all)")
    return tuple(tiers)


@dataclass(frozen=True)
class H3Config:
    fps: int
    frame_step: int
    frame_offset: int
    min_frames: int
    max_frames: int
    min_scene_seconds: float
    max_scene_seconds: float
    default_scene_seconds: float
    min_scenes: int
    max_scenes: int
    sequence_max_jobs: int
    sequence_poll_interval_seconds: float
    sequence_status_poll_seconds: float
    sequence_scene_timeout_seconds: int
    sequence_missing_grace_seconds: int
    sequence_finalize_attempts: int
    sequence_finalize_retry_seconds: float
    max_reference_images: int
    max_reference_videos: int
    max_reference_audios: int
    max_reference_total: int
    max_reference_total_bytes: int
    max_reference_raw_bytes: int
    default_prompt: str
    cloud_credit_tiers: tuple[H3CreditTier, ...]
    local_credit_tiers: tuple[H3CreditTier, ...]

    def credit_tiers_for(self, mode: str) -> tuple[H3CreditTier, ...]:
        if mode == "local":
            return self.local_credit_tiers
        if mode == "cloud":
            return self.cloud_credit_tiers
        raise ValueError(f"Unknown H3 mode: {mode!r}")

    def credits_for_frames(self, mode: str, frames: int) -> int:
        for tier in self.credit_tiers_for(mode):
            if tier.max_frames is None or frames <= tier.max_frames:
                return tier.credits
        raise RuntimeError(f"No H3 credit tier matched {frames} frames")

    @property
    def min_grid_frames(self) -> int:
        """Lowest frame count at or above min_frames on the configured grid."""
        return self.min_frames + (
            (self.frame_offset - self.min_frames) % self.frame_step
        )

    @property
    def max_grid_frames(self) -> int:
        """Highest frame count at or below max_frames on the configured grid."""
        return self.max_frames - (
            (self.max_frames - self.frame_offset) % self.frame_step
        )

    def snap_frames(self, frames: int | float) -> int:
        """Align a frame count up to the configured grid and clamp to it."""
        value = max(1, math.ceil(float(frames)))
        while (value - self.frame_offset) % self.frame_step != 0:
            value += 1
        return min(self.max_grid_frames, max(self.min_grid_frames, value))

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "fps": self.fps,
            "frame_step": self.frame_step,
            "frame_offset": self.frame_offset,
            "min_frames": self.min_frames,
            "max_frames": self.max_frames,
            "min_grid_frames": self.min_grid_frames,
            "max_grid_frames": self.max_grid_frames,
            "min_scene_seconds": self.min_scene_seconds,
            "max_scene_seconds": self.max_scene_seconds,
            "default_scene_seconds": self.default_scene_seconds,
            "default_prompt": self.default_prompt,
            "min_scenes": self.min_scenes,
            "max_scenes": self.max_scenes,
            "sequence_max_jobs": self.sequence_max_jobs,
            "sequence_poll_interval_seconds": self.sequence_poll_interval_seconds,
            "sequence_status_poll_seconds": self.sequence_status_poll_seconds,
            "sequence_scene_timeout_seconds": self.sequence_scene_timeout_seconds,
            "sequence_missing_grace_seconds": self.sequence_missing_grace_seconds,
            "sequence_finalize_attempts": self.sequence_finalize_attempts,
            "sequence_finalize_retry_seconds": self.sequence_finalize_retry_seconds,
            "max_reference_images": self.max_reference_images,
            "max_reference_videos": self.max_reference_videos,
            "max_reference_audios": self.max_reference_audios,
            "max_reference_total": self.max_reference_total,
            "max_reference_total_bytes": self.max_reference_total_bytes,
            "max_reference_raw_bytes": self.max_reference_raw_bytes,
            "credit_tiers": {
                "local": [tier.to_public_dict() for tier in self.local_credit_tiers],
                "cloud": [tier.to_public_dict() for tier in self.cloud_credit_tiers],
            },
        }


def get_h3_config() -> H3Config:
    """Read and validate the effective H3 configuration from the environment."""
    fps = _env_int("H3_FPS", DEFAULT_H3_FPS, minimum=1)
    frame_step = _env_int("H3_FRAME_STEP", DEFAULT_H3_FRAME_STEP, minimum=1)
    frame_offset = _env_int("H3_FRAME_OFFSET", DEFAULT_H3_FRAME_OFFSET, minimum=0)
    min_frames = _env_int("H3_MIN_FRAMES", DEFAULT_H3_MIN_FRAMES, minimum=1)
    max_frames = _env_int("H3_MAX_FRAMES", DEFAULT_H3_MAX_FRAMES, minimum=1)
    min_scene_seconds = _env_float(
        "H3_SCENE_MIN_SECONDS", DEFAULT_H3_MIN_SCENE_SECONDS, minimum=0.001
    )
    max_scene_seconds = _env_float(
        "H3_SCENE_MAX_SECONDS", DEFAULT_H3_MAX_SCENE_SECONDS, minimum=0.001
    )
    default_scene_seconds = _env_float(
        "H3_SCENE_DEFAULT_SECONDS", min_scene_seconds, minimum=0.001
    )
    min_scenes = _env_int("H3_SEQUENCE_MIN_SCENES", DEFAULT_H3_MIN_SCENES, minimum=2)
    max_scenes = _env_int("H3_SEQUENCE_MAX_SCENES", DEFAULT_H3_MAX_SCENES, minimum=1)
    sequence_max_jobs = _env_int("H3_SEQUENCE_MAX_JOBS", DEFAULT_H3_MAX_JOBS, minimum=1)
    poll_interval = _env_float(
        "H3_SEQUENCE_POLL_INTERVAL", DEFAULT_H3_POLL_INTERVAL, minimum=0.1
    )
    status_poll = _env_float(
        "H3_SEQUENCE_STATUS_POLL_SECONDS",
        DEFAULT_H3_STATUS_POLL_SECONDS,
        minimum=0.1,
    )
    scene_timeout = _env_int(
        "H3_SEQUENCE_SCENE_TIMEOUT_SECONDS",
        DEFAULT_H3_SCENE_TIMEOUT_SECONDS,
        minimum=1,
    )
    missing_grace = _env_int(
        "H3_SEQUENCE_MISSING_GRACE_SECONDS",
        DEFAULT_H3_MISSING_GRACE_SECONDS,
        minimum=1,
    )
    finalize_attempts = _env_int(
        "H3_SEQUENCE_FINALIZE_ATTEMPTS",
        DEFAULT_H3_FINALIZE_ATTEMPTS,
        minimum=1,
    )
    finalize_retry_seconds = _env_float(
        "H3_SEQUENCE_FINALIZE_RETRY_SECONDS",
        DEFAULT_H3_FINALIZE_RETRY_SECONDS,
        minimum=0.0,
    )
    max_ref_images = _env_int(
        "H3_REFERENCE_MAX_IMAGES", DEFAULT_H3_MAX_REF_IMAGES, minimum=0
    )
    max_ref_videos = _env_int(
        "H3_REFERENCE_MAX_VIDEOS", DEFAULT_H3_MAX_REF_VIDEOS, minimum=0
    )
    max_ref_audios = _env_int(
        "H3_REFERENCE_MAX_AUDIOS", DEFAULT_H3_MAX_REF_AUDIOS, minimum=0
    )
    max_ref_total = _env_int(
        "H3_REFERENCE_MAX_TOTAL", DEFAULT_H3_MAX_REF_TOTAL, minimum=1
    )
    max_ref_total_bytes = _env_int(
        "H3_REFERENCE_MAX_TOTAL_BYTES",
        DEFAULT_H3_MAX_REF_TOTAL_BYTES,
        minimum=1,
    )
    raw_default = max(1, int(max_ref_total_bytes * 3 / 4) - 2 * 1024 * 1024)
    max_ref_raw_bytes = _env_int("H3_REFERENCE_MAX_RAW_BYTES", raw_default, minimum=1)
    cloud_tiers = _parse_credit_tiers(
        "H3_CLOUD_R2V_CREDITS", DEFAULT_H3_CLOUD_R2V_CREDIT_TIERS
    )
    local_tiers = _parse_credit_tiers(
        "H3_LOCAL_R2V_CREDITS", DEFAULT_H3_LOCAL_R2V_CREDIT_TIERS
    )
    default_prompt = (
        os.getenv("H3_DEFAULT_PROMPT", "").strip() or DEFAULT_H3_DEFAULT_PROMPT
    )

    if frame_offset >= frame_step:
        raise ValueError("H3_FRAME_OFFSET must be smaller than H3_FRAME_STEP")
    if max_frames < min_frames:
        raise ValueError("H3_MAX_FRAMES must be >= H3_MIN_FRAMES")
    min_grid = min_frames + ((frame_offset - min_frames) % frame_step)
    max_grid = max_frames - ((max_frames - frame_offset) % frame_step)
    if min_grid > max_grid:
        raise ValueError(
            "H3_MIN_FRAMES/H3_MAX_FRAMES must include at least one frame "
            "on the H3 frame grid"
        )
    if max_scene_seconds < min_scene_seconds:
        raise ValueError("H3_SCENE_MAX_SECONDS must be >= H3_SCENE_MIN_SECONDS")
    if not min_scene_seconds <= default_scene_seconds <= max_scene_seconds:
        raise ValueError(
            "H3_SCENE_DEFAULT_SECONDS must be between H3_SCENE_MIN_SECONDS and "
            "H3_SCENE_MAX_SECONDS"
        )
    if max_scenes < min_scenes:
        raise ValueError("H3_SEQUENCE_MAX_SCENES must be >= H3_SEQUENCE_MIN_SCENES")
    if max_ref_images == 0 and max_ref_videos == 0:
        raise ValueError(
            "H3 reference configuration must allow at least one image or video"
        )

    return H3Config(
        fps=fps,
        frame_step=frame_step,
        frame_offset=frame_offset,
        min_frames=min_frames,
        max_frames=max_frames,
        min_scene_seconds=min_scene_seconds,
        max_scene_seconds=max_scene_seconds,
        default_scene_seconds=default_scene_seconds,
        min_scenes=min_scenes,
        max_scenes=max_scenes,
        sequence_max_jobs=sequence_max_jobs,
        sequence_poll_interval_seconds=poll_interval,
        sequence_status_poll_seconds=status_poll,
        sequence_scene_timeout_seconds=scene_timeout,
        sequence_missing_grace_seconds=missing_grace,
        sequence_finalize_attempts=finalize_attempts,
        sequence_finalize_retry_seconds=finalize_retry_seconds,
        max_reference_images=max_ref_images,
        max_reference_videos=max_ref_videos,
        max_reference_audios=max_ref_audios,
        max_reference_total=max_ref_total,
        max_reference_total_bytes=max_ref_total_bytes,
        max_reference_raw_bytes=max_ref_raw_bytes,
        default_prompt=default_prompt,
        cloud_credit_tiers=cloud_tiers,
        local_credit_tiers=local_tiers,
    )

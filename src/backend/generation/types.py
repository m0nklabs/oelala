"""
Core data types for the Unified Generation system.

All enums, Pydantic models, and data structures used across
adapters, the registry, and the router.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict


class MediaType(str, Enum):
    """Type of media being generated or consumed."""

    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    TEXT = "text"


class Operation(str, Enum):
    """What the adapter does to the input."""

    GENERATE = "generate"  # T2I, T2V — from scratch
    TRANSFORM = "transform"  # I2I denoise, V2V style transfer
    EDIT = "edit"  # I2I instruction-based editing
    UPSCALE = "upscale"
    INTERPOLATE = "interpolate"  # Frame interpolation
    SWAP = "swap"  # Face swap
    CAPTION = "caption"  # Image/Video → text
    LIPSYNC = "lipsync"
    INPAINT = "inpaint"


class ComputeTarget(str, Enum):
    """Where the adapter runs."""

    LOCAL = "local"
    CLOUD = "cloud"
    AUTO = "auto"


class LoraFormat(str, Enum):
    """LoRA weight format expected by the adapter."""

    NONE = "none"
    SINGLE_STAGE = "single"  # {name, strength}
    DUAL_STAGE = "dual"  # {high, low, strength} — Wan-family dual-noise pairs;
    # kept so parked Wan LoRAs stay representable (no active adapter uses it)


class AdapterConstraints(BaseModel):
    """Declares what an adapter supports — used by router AND frontend."""

    max_width: int = 2048
    max_height: int = 2048
    min_width: int = 256
    min_height: int = 256
    max_frames: Optional[int] = None
    resolution_step: int = 16
    resolution_presets: list[str] = Field(default_factory=list)
    aspect_ratios: list[str] = Field(default_factory=list)
    min_steps: int = 1
    max_steps: int = 100
    default_steps: int = 20
    default_cfg: float = 7.0
    supported_samplers: list[str] = Field(default_factory=list)
    supported_schedulers: list[str] = Field(default_factory=list)
    max_loras: int = 5
    supports_lightning: bool = False
    supports_negative_prompt: bool = True
    max_input_images: int = 1
    max_input_videos: int = 0
    max_input_audios: int = 0
    max_total_inputs: Optional[int] = None
    max_total_input_bytes: Optional[int] = None
    supports_reference_lists: bool = False
    requires_visual_reference: bool = False
    allowed_fps: list[int] = Field(default_factory=list)
    max_duration_seconds: Optional[float] = None


class LoraStackItem(BaseModel):
    """A single LoRA in the request stack."""

    name: str = ""
    strength: float = 1.0
    # Dual-stage fields (Wan-family high/low noise pairs; no active adapter
    # consumes them — kept for parked Wan LoRA compatibility)
    high: Optional[str] = None
    low: Optional[str] = None


class GenerationRequest(BaseModel):
    """Unified request body for all generation operations."""

    model_config = ConfigDict(extra="allow")

    operation: Operation
    target_type: MediaType
    prompt: str = ""
    negative_prompt: str = ""
    seed: int = -1
    steps: Optional[int] = None
    cfg: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    frames: Optional[int] = None
    fps: Optional[int] = None
    resolution: Optional[str] = None
    aspect_ratio: Optional[str] = None
    megapixels: Optional[float] = None  # MiniMax-H3: target output size in MP (0.2–2.0)
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    loras: list[LoraStackItem] = Field(default_factory=list)
    lightning: bool = False
    quality_mode: Optional[str] = (
        None  # MiniMax-H3: "draft" | "standard" | "full" (turbo LoRA presets)
    )
    model_variant: Optional[str] = (
        None  # MiniMax-H3: key in comfyui_client.MINIMAX_H3_VARIANTS
    )
    denoise: Optional[float] = None
    strength: Optional[float] = None  # I2V conditioning strength
    # Input media
    input_images: list[str] = Field(default_factory=list)  # base64 encoded
    input_video: Optional[str] = None  # base64 encoded
    input_videos: list[str] = Field(default_factory=list)  # base64 encoded
    input_audio: Optional[str] = None  # base64 or URL
    input_audios: list[str] = Field(default_factory=list)  # base64 encoded
    # Optional guide frame (data URL/base64) anchored at frame 0 by the R2V
    # adapters. Not a reference image: excluded from counts, limits, credits
    # and persisted sequence state.
    guide_image: Optional[str] = None
    # Adapter hint
    adapter_hint: Optional[str] = None  # Force specific adapter
    # Operation-specific
    instruction: Optional[str] = None  # Operation.EDIT
    checkpoint: Optional[str] = None  # Local T2I
    edit_model: Optional[str] = None  # Qwen edit model variant
    audio_prompt: Optional[str] = None  # Audio/music generation
    # I2I face features
    face_id: bool = False
    face_detailer: bool = False
    face_restore: bool = False
    face_id_weight: float = 0.8
    # Inpainting
    input_mask: Optional[str] = None  # base64-encoded mask (white=regen)
    feathering: int = 16
    # Face swap
    face_indices: str = "0"  # "0", "0,1", or "-1" for all
    # Audio / TTS / Music
    audio_mode: Optional[str] = None  # "tts", "music", "sfx"
    voice: Optional[str] = None  # TTS voice name
    audio_style: Optional[str] = None  # Music style
    duration: Optional[float] = None  # Audio duration seconds
    speed: Optional[float] = None  # TTS speed
    pitch: Optional[float] = None  # TTS pitch
    # Voice clone
    voice_sample_path: Optional[str] = None
    # Lip sync
    lips_expression: float = 1.5
    inference_steps: Optional[int] = None
    # V2V
    v2v_mode: Optional[str] = None  # "style_transfer", "anime", "enhance"
    preserve_motion: bool = True
    # Upscale
    upscale_model: Optional[str] = None
    upscale_scale: float = 4.0
    face_enhance: bool = False
    upscale_preset: Optional[str] = None  # "fast", "balanced", "quality"
    # Interpolation
    interpolation_mode: Optional[str] = None  # "fps", "slowmo"
    target_fps: Optional[int] = None
    multiplier: Optional[float] = None
    # Captioning
    caption_mode: Optional[str] = None  # "brief", "detailed", "tags", etc.
    detail_level: int = 3
    include_negative: bool = False
    include_motion: bool = False
    frame_interval: Optional[float] = None  # Video caption frame interval
    max_frames: Optional[int] = None  # Video caption max frames
    # User context (set by router.dispatch, used by adapters for media storage)
    user_id: Optional[str] = None  # Supabase user ID for result storage


class GenerationResult(BaseModel):
    """Returned by the router after dispatching to an adapter."""

    prompt_id: str
    status: str  # "queued_local", "queued_cloud"
    compute_target: ComputeTarget
    credits_used: int
    runpod_job_id: Optional[str] = None
    adapter_name: str
    meta: dict = Field(default_factory=dict)

"""Data models for the Oelala SDK."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Literal, Optional


@dataclass
class GenerateRequest:
    """Request to generate an image or video.

    Args:
        type: Generation type - "text-to-image", "text-to-video", or "image-to-video".
        prompt: Text prompt describing the desired output.
        negative_prompt: What to avoid in the output.
        width: Output width in pixels (256-2048, default 1024).
        height: Output height in pixels (256-2048, default 1024).
        steps: Number of diffusion steps (1-100, default 20).
        cfg: Classifier-free guidance scale (1.0-20.0, default 7.5).
        seed: Random seed (-1 for random).
        duration_seconds: Video duration in seconds (1-30, video types only).
        image_url: Source image URL (required for image-to-video).
    """

    type: Literal["text-to-image", "text-to-video", "image-to-video"]
    prompt: str
    negative_prompt: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    cfg: Optional[float] = None
    seed: Optional[int] = None
    duration_seconds: Optional[int] = None
    image_url: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to API request payload, omitting None values."""
        d: Dict[str, Any] = {"type": self.type, "prompt": self.prompt}
        if self.negative_prompt is not None:
            d["negative_prompt"] = self.negative_prompt
        if self.width is not None:
            d["width"] = self.width
        if self.height is not None:
            d["height"] = self.height
        if self.steps is not None:
            d["steps"] = self.steps
        if self.cfg is not None:
            d["cfg"] = self.cfg
        if self.seed is not None:
            d["seed"] = self.seed
        if self.duration_seconds is not None:
            d["duration_seconds"] = self.duration_seconds
        if self.image_url is not None:
            d["image_url"] = self.image_url
        return d


@dataclass
class GenerateResponse:
    """Response from the generate endpoint."""

    job_id: str
    status: str
    credits_used: int
    estimated_time_seconds: Optional[int] = None


@dataclass
class JobStatus:
    """Status of a generation job."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: Optional[int] = None
    created_at: str = ""
    completed_at: Optional[str] = None
    error: Optional[str] = None
    result_url: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    @property
    def is_done(self) -> bool:
        """Whether the job has reached a terminal state."""
        return self.status in ("completed", "failed")

    @property
    def succeeded(self) -> bool:
        """Whether the job completed successfully."""
        return self.status == "completed"


@dataclass
class CreditsResponse:
    """User credit balance."""

    balance: int
    lifetime_purchased: int
    lifetime_used: int


@dataclass
class WebhookEvent:
    """Parsed webhook event payload."""

    event: str
    event_id: str
    timestamp: str
    data: Dict[str, Any] = field(default_factory=dict)

    @property
    def job_id(self) -> Optional[str]:
        """Job ID from event data."""
        return self.data.get("job_id")

    @property
    def is_completed(self) -> bool:
        """Whether this is a job.completed event."""
        return self.event == "job.completed"

    @property
    def is_failed(self) -> bool:
        """Whether this is a job.failed event."""
        return self.event == "job.failed"

    @property
    def output_url(self) -> Optional[str]:
        """Output URL (only for job.completed events)."""
        return self.data.get("output_url")

    @property
    def error(self) -> Optional[str]:
        """Error message (only for job.failed events)."""
        return self.data.get("error")


@dataclass
class HealthResponse:
    """API health check response."""

    status: str
    version: str
    timestamp: str


@dataclass
class DeepHealthResponse:
    """Deep health check response with service statuses."""

    status: str
    services: Dict[str, Any] = field(default_factory=dict)
    disk: Optional[Dict[str, Any]] = None
    timestamp: str = ""


# ── V2 Generation API types ──────────────────────────────────────────

V2Operation = Literal[
    "generate",
    "transform",
    "edit",
    "upscale",
    "interpolate",
    "swap",
    "caption",
    "lipsync",
    "inpaint",
]
V2MediaType = Literal["image", "video", "audio", "text"]
V2ComputeTarget = Literal["local", "cloud", "auto"]
V2LoraFormat = Literal["none", "single", "dual"]


@dataclass
class V2LoraStackItem:
    """A single LoRA in a V2 generation request stack.

    Args:
        name: LoRA name understood by the adapter.
        strength: LoRA weight (default 1.0).
        high: High-noise variant name for dual-stage stacks.
        low: Low-noise variant name for dual-stage stacks.
    """

    name: str = ""
    strength: float = 1.0
    high: Optional[str] = None
    low: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to the API JSON shape, omitting unset fields."""
        d: Dict[str, Any] = {"name": self.name, "strength": self.strength}
        if self.high is not None:
            d["high"] = self.high
        if self.low is not None:
            d["low"] = self.low
        return d


@dataclass
class V2GenerationRequest:
    """Request body for ``POST /v2/generate`` and ``POST /v2/estimate``.

    Mirrors the runtime ``GenerationRequest`` model: only ``operation`` and
    ``target_type`` are required, and every other field keeps the same default
    as the backend. :meth:`to_dict` omits fields left at their defaults, so the
    JSON body stays minimal while meaning the same thing as sending them.

    Fields are grouped like the runtime model: core generation settings,
    output sizing, LoRA/quality controls, input media (base64 or data-URI
    strings), and operation-specific options (edit, audio/TTS, upscale,
    interpolation, captioning, face swap/inpaint). ``user_id`` is deliberately
    absent: the backend sets it from the authenticated bearer token.
    """

    operation: V2Operation
    target_type: V2MediaType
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
    megapixels: Optional[float] = None
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    loras: List[V2LoraStackItem] = field(default_factory=list)
    lightning: bool = False
    quality_mode: Optional[str] = None
    model_variant: Optional[str] = None
    denoise: Optional[float] = None
    strength: Optional[float] = None
    input_images: List[str] = field(default_factory=list)
    input_video: Optional[str] = None
    input_videos: List[str] = field(default_factory=list)
    input_audio: Optional[str] = None
    input_audios: List[str] = field(default_factory=list)
    guide_image: Optional[str] = None
    adapter_hint: Optional[str] = None
    instruction: Optional[str] = None
    checkpoint: Optional[str] = None
    edit_model: Optional[str] = None
    audio_prompt: Optional[str] = None
    face_id: bool = False
    face_detailer: bool = False
    face_restore: bool = False
    face_id_weight: float = 0.8
    input_mask: Optional[str] = None
    feathering: int = 16
    face_indices: str = "0"
    audio_mode: Optional[str] = None
    voice: Optional[str] = None
    audio_style: Optional[str] = None
    duration: Optional[float] = None
    speed: Optional[float] = None
    pitch: Optional[float] = None
    voice_sample_path: Optional[str] = None
    lips_expression: float = 1.5
    inference_steps: Optional[int] = None
    v2v_mode: Optional[str] = None
    preserve_motion: bool = True
    upscale_model: Optional[str] = None
    upscale_scale: float = 4.0
    face_enhance: bool = False
    upscale_preset: Optional[str] = None
    interpolation_mode: Optional[str] = None
    target_fps: Optional[int] = None
    multiplier: Optional[float] = None
    caption_mode: Optional[str] = None
    detail_level: int = 3
    include_negative: bool = False
    include_motion: bool = False
    frame_interval: Optional[float] = None
    max_frames: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to the API request payload, omitting default-valued fields."""
        d: Dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, list):
                if value:
                    d[f.name] = [
                        item.to_dict() if isinstance(item, V2LoraStackItem) else item
                        for item in value
                    ]
            elif value is not None and value != f.default:
                d[f.name] = value
        return d


@dataclass
class V2GenerationResult:
    """Result of ``POST /v2/generate`` (mirrors runtime ``GenerationResult``)."""

    prompt_id: str
    status: str
    compute_target: V2ComputeTarget
    credits_used: int
    adapter_name: str
    runpod_job_id: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2GenerationResult":
        """Build from the API JSON, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class V2AdapterConstraints:
    """Constraints advertised by a V2 adapter (runtime ``AdapterConstraints``)."""

    max_width: int = 2048
    max_height: int = 2048
    min_width: int = 256
    min_height: int = 256
    max_frames: Optional[int] = None
    resolution_step: int = 16
    resolution_presets: List[str] = field(default_factory=list)
    aspect_ratios: List[str] = field(default_factory=list)
    min_steps: int = 1
    max_steps: int = 100
    default_steps: int = 20
    default_cfg: float = 7.0
    supported_samplers: List[str] = field(default_factory=list)
    supported_schedulers: List[str] = field(default_factory=list)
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
    allowed_fps: List[int] = field(default_factory=list)
    max_duration_seconds: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "V2AdapterConstraints":
        """Build from the API JSON, ignoring unknown keys and filling defaults."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


@dataclass
class V2AdapterInfo:
    """Metadata for one registered V2 adapter."""

    name: str
    model_family: str
    supported_ops: List[V2Operation]
    input_types: List[V2MediaType]
    output_type: V2MediaType
    compute: V2ComputeTarget
    lora_format: V2LoraFormat
    constraints: V2AdapterConstraints = field(default_factory=V2AdapterConstraints)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2AdapterInfo":
        """Build from one adapter entry of ``GET /v2/adapters``."""
        return cls(
            name=data["name"],
            model_family=data.get("model_family", ""),
            supported_ops=list(data.get("supported_ops", [])),
            input_types=list(data.get("input_types", [])),
            output_type=data.get("output_type", "image"),
            compute=data.get("compute", "local"),
            lora_format=data.get("lora_format", "none"),
            constraints=V2AdapterConstraints.from_dict(data.get("constraints")),
        )


@dataclass
class V2AdaptersResponse:
    """Response from ``GET /v2/adapters``."""

    adapters: List[V2AdapterInfo] = field(default_factory=list)
    count: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2AdaptersResponse":
        """Build from the API JSON."""
        adapters = [V2AdapterInfo.from_dict(a) for a in data.get("adapters", [])]
        return cls(adapters=adapters, count=int(data.get("count", len(adapters))))


@dataclass
class V2EstimateResponse:
    """Response from ``POST /v2/estimate``."""

    adapter: str
    credits_required: int
    constraints: V2AdapterConstraints = field(default_factory=V2AdapterConstraints)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2EstimateResponse":
        """Build from the API JSON."""
        return cls(
            adapter=data["adapter"],
            credits_required=int(data["credits_required"]),
            constraints=V2AdapterConstraints.from_dict(data.get("constraints")),
        )


# ── V2 Catalog API types ─────────────────────────────────────────────


@dataclass
class V2CatalogModelVariant:
    """One model-family variant advertised in ``GET /v2/catalog``."""

    key: str
    checkpoint: str
    turbo: bool = False
    min_steps: Optional[int] = None
    supports_r2v: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogModelVariant":
        """Build from the API JSON, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class V2CatalogAdapter:
    """Catalog metadata for one V2 adapter (``GET /v2/catalog``)."""

    name: str
    model_family: str
    supported_ops: List[V2Operation]
    input_types: List[V2MediaType]
    output_type: V2MediaType
    compute: V2ComputeTarget
    lora_format: V2LoraFormat
    constraints: V2AdapterConstraints = field(default_factory=V2AdapterConstraints)
    parameters: Dict[str, Any] = field(default_factory=dict)
    credit_cost_hint: Optional[int] = None
    deprecated: bool = False
    model_variants: List[V2CatalogModelVariant] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogAdapter":
        """Build from one adapter entry of ``GET /v2/catalog``."""
        return cls(
            name=data["name"],
            model_family=data.get("model_family", ""),
            supported_ops=list(data.get("supported_ops") or []),
            input_types=list(data.get("input_types") or []),
            output_type=data.get("output_type", "image"),
            compute=data.get("compute", "local"),
            lora_format=data.get("lora_format", "none"),
            constraints=V2AdapterConstraints.from_dict(data.get("constraints")),
            parameters=dict(data.get("parameters") or {}),
            credit_cost_hint=data.get("credit_cost_hint"),
            deprecated=bool(data.get("deprecated", False)),
            model_variants=[
                V2CatalogModelVariant.from_dict(v)
                for v in (data.get("model_variants") or [])
            ],
        )


@dataclass
class V2CatalogLora:
    """LoRA planning metadata from ``GET /v2/catalog``.

    ``nsfw`` is tri-state: ``True`` when public metadata carries an explicit
    NSFW marker, ``None`` when it does not (not detected is not a safety
    guarantee). ``license`` is ``None`` when the registry records none.
    """

    path: str
    filename: str
    display_name: str
    base_model: str = ""
    deprecated: bool = False
    has_registry: bool = False
    installed: bool = False
    modes: List[str] = field(default_factory=list)
    trigger_words: List[str] = field(default_factory=list)
    trigger_mode: str = "none"
    trigger_format: str = ""
    trigger_examples: List[str] = field(default_factory=list)
    recommended_strength: float = 1.0
    strength_range: List[float] = field(default_factory=lambda: [0.5, 1.2])
    source_url: Optional[str] = None
    civitai_model_id: Optional[int] = None
    creator: str = ""
    version: str = ""
    noise_type: str = ""
    paired_with: Optional[str] = None
    usage_notes: str = ""
    last_checked: str = ""
    nsfw: Optional[bool] = None
    license: Optional[str] = None
    category: str = ""
    size_mb: Optional[float] = None
    quantization: Optional[str] = None
    size_gb: Optional[float] = None
    available_on: Dict[str, Any] = field(default_factory=dict)
    sources: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogLora":
        """Build from one LoRA entry of ``GET /v2/catalog``, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class V2CatalogInventoryEntry:
    """One model component from the catalog inventory."""

    filename: str
    role: str
    target_dir: str
    family: str
    base_model: str
    quantization: Optional[str] = None
    size_gb: Optional[float] = None
    sources: Dict[str, Any] = field(default_factory=dict)
    available_on: Dict[str, Any] = field(default_factory=dict)
    used_by: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    curated: Optional[Dict[str, Any]] = None
    deprecated: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogInventoryEntry":
        """Build from one inventory entry, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class V2CatalogInventory:
    """Inventory section of ``GET /v2/catalog``."""

    source: str = "docs/model_catalog.yaml"
    available: bool = False
    source_counts: Dict[str, Any] = field(default_factory=dict)
    entries: List[V2CatalogInventoryEntry] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogInventory":
        """Build from the API JSON."""
        return cls(
            source=data.get("source", "docs/model_catalog.yaml"),
            available=bool(data.get("available", False)),
            source_counts=dict(data.get("source_counts") or {}),
            entries=[
                V2CatalogInventoryEntry.from_dict(entry)
                for entry in (data.get("entries") or [])
            ],
        )


@dataclass
class V2CatalogFilters:
    """Filters actually applied to a catalog response."""

    family: Optional[str] = None
    role: str = "all"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogFilters":
        """Build from the API JSON."""
        return cls(family=data.get("family"), role=data.get("role", "all"))


@dataclass
class V2CatalogEnums:
    """Request vocabulary accepted by ``POST /v2/generate`` and ``/v2/estimate``."""

    operation: List[str] = field(default_factory=list)
    media_type: List[str] = field(default_factory=list)
    compute_target: List[str] = field(default_factory=list)
    lora_format: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogEnums":
        """Build from the API JSON."""
        return cls(
            operation=list(data.get("operation") or []),
            media_type=list(data.get("media_type") or []),
            compute_target=list(data.get("compute_target") or []),
            lora_format=list(data.get("lora_format") or []),
        )


@dataclass
class V2CatalogCounts:
    """Section counts in a ``GET /v2/catalog`` response."""

    adapters: int = 0
    loras: int = 0
    inventory: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogCounts":
        """Build from the API JSON."""
        return cls(
            adapters=int(data.get("adapters", 0)),
            loras=int(data.get("loras", 0)),
            inventory=int(data.get("inventory", 0)),
        )


@dataclass
class V2CatalogResponse:
    """Response from ``GET /v2/catalog``."""

    schema_version: str = "1.0"
    filters: V2CatalogFilters = field(default_factory=V2CatalogFilters)
    enums: V2CatalogEnums = field(default_factory=V2CatalogEnums)
    request_schema: Dict[str, Any] = field(default_factory=dict)
    retired_model_families: Dict[str, str] = field(default_factory=dict)
    adapters: List[V2CatalogAdapter] = field(default_factory=list)
    loras: List[V2CatalogLora] = field(default_factory=list)
    inventory: V2CatalogInventory = field(default_factory=V2CatalogInventory)
    counts: V2CatalogCounts = field(default_factory=V2CatalogCounts)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "V2CatalogResponse":
        """Build from the API JSON, ignoring unknown keys."""
        adapters = [V2CatalogAdapter.from_dict(a) for a in (data.get("adapters") or [])]
        loras = [V2CatalogLora.from_dict(lora) for lora in (data.get("loras") or [])]
        inventory = V2CatalogInventory.from_dict(data.get("inventory") or {})
        counts_data = data.get("counts") or {}
        counts = V2CatalogCounts(
            adapters=int(counts_data.get("adapters", len(adapters))),
            loras=int(counts_data.get("loras", len(loras))),
            inventory=int(counts_data.get("inventory", len(inventory.entries))),
        )
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            filters=V2CatalogFilters.from_dict(data.get("filters") or {}),
            enums=V2CatalogEnums.from_dict(data.get("enums") or {}),
            request_schema=dict(data.get("request_schema") or {}),
            retired_model_families=dict(data.get("retired_model_families") or {}),
            adapters=adapters,
            loras=loras,
            inventory=inventory,
            counts=counts,
        )

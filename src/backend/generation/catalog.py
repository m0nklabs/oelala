"""Agent-facing model/workflow catalog for ``GET /v2/catalog``.

Everything in the response is derived from the runtime's existing sources of
truth; nothing is hand-duplicated:

* adapter metadata, constraints and credit hints come from the registered
  :class:`~.adapter.GenerationAdapter` objects (the same source ``/v2/adapters``
  and ``/v2/estimate`` use),
* MiniMax-H3 model variants come from
  :data:`src.backend.comfyui_client.MINIMAX_H3_VARIANTS`,
* LoRA metadata comes from ``docs/lora_registry.yaml`` (through the runtime
  scanner's own loader) merged with the scanner's TTL-cached installed files,
* inventory availability/quantization/size fields come from the committed
  ``docs/model_catalog.yaml``.

The module never contacts ComfyUI, RunPod or any other network service. File
reads are cached by modification time and the LoRA scan shares the scanner's
existing cache. Only relative paths, model names and public metadata are
exposed: no filesystem roots, hostnames, ports or secrets.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import yaml
from pydantic import BaseModel, Field

from .registry import AdapterRegistry
from .router import RETIRED_MODEL_FAMILIES
from .types import (
    AdapterConstraints,
    ComputeTarget,
    GenerationRequest,
    LoraFormat,
    MediaType,
    Operation,
)

try:  # normal path: ``src/backend`` is on sys.path (the app imports siblings)
    import lora_scanner
except ImportError:  # package import: ``src.backend.generation.catalog``
    from .. import lora_scanner

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"

# Query-role values selecting which catalog section(s) to return.
CATALOG_ROLES = ("all", "adapters", "loras", "inventory")
CatalogRole = Literal["all", "adapters", "loras", "inventory"]

# Source label for the committed inventory file, relative to the checkout.
MODEL_CATALOG_RELATIVE_PATH = "docs/model_catalog.yaml"

# Conservative NSFW metadata heuristic. Mirrors the name/path keyword check used
# by the public LoRA listing (``GET /loras``) and additionally looks at curated
# trigger words/examples/usage notes, which are public metadata as well.
_NSFW_MARKERS = (
    "nsfw",
    "nude",
    "naked",
    "sex",
    "porn",
    "xxx",
    "adult",
    "erotic",
    "cumshot",
    "cum",
    "anal",
    "blowjob",
    "bj",
    "fuck",
    "cock",
    "dick",
    "pussy",
    "boob",
    "tit",
    "nipple",
    "ass",
    "butt",
    "penis",
    "vagina",
    "masturbat",
    "orgasm",
    "penetrat",
    "bbc",
    "creampie",
    "gangbang",
    "threesome",
    "foursome",
    "orgy",
    "handjob",
    "footjob",
    "titjob",
    "lesbian",
    "gay",
    "milf",
    "teen",
    "hentai",
    "ahegao",
    "ecchi",
    "bounce",
    "ride",
    "cowgirl",
    "doggy",
    "missionary",
    "facial",
    "deepthroat",
    "swallow",
    "squirt",
    "fetish",
    "bdsm",
    "bondage",
    "dominat",
    "submiss",
    "slave",
    "whip",
    "spank",
    "choke",
)
_MODEL_NAME_STRIPS = ("ltxxx", "ltx-xxx")
_NSFW_PATH_PREFIXES = ("krea2/",)

# Family labels differ slightly between adapters, LoRAs and the generated
# inventory (e.g. adapter ``ltx`` vs inventory ``ltx23``). Canonicalizing both
# sides keeps ``?family=ltx`` useful across all sections.
_FAMILY_ALIASES = {
    "ltx23": "ltx",
    "ltx_23": "ltx",
    "ltx2.3": "ltx",
    "ltx2_3": "ltx",
    "ltx_2_3": "ltx",
    "minimaxh3": "minimax_h3",
    "wan2.2": "wan22",
    "wan2_2": "wan22",
    "wan_2_2": "wan22",
}

# ── Response models ─────────────────────────────────────────────────────────


class CatalogModelVariant(BaseModel):
    """One key of a model family's variant map (e.g. ``MINIMAX_H3_VARIANTS``)."""

    key: str
    checkpoint: str
    turbo: bool = False
    min_steps: Optional[int] = None
    supports_r2v: bool = True


class CatalogAdapter(BaseModel):
    """Adapter metadata plus planning hints derived from runtime sources."""

    name: str
    model_family: str
    supported_ops: list[str]
    input_types: list[str]
    output_type: str
    compute: str
    lora_format: str
    constraints: AdapterConstraints
    parameters: dict[str, Any] = Field(default_factory=dict)
    credit_cost_hint: Optional[int] = None
    deprecated: bool = False
    model_variants: list[CatalogModelVariant] = Field(default_factory=list)


class CatalogLora(BaseModel):
    """LoRA planning metadata derived from the registry/scanner/inventory.

    ``nsfw`` is tri-state: ``True`` when public metadata carries an explicit
    NSFW marker, ``None`` when it does not (the registry has no explicit flag,
    so "not detected" is not a safety guarantee). ``license`` is ``None`` when
    the registry does not record one.
    """

    path: str
    filename: str
    display_name: str
    base_model: str = ""
    deprecated: bool = False
    has_registry: bool = False
    installed: bool = False
    modes: list[str] = Field(default_factory=list)
    trigger_words: list[str] = Field(default_factory=list)
    trigger_mode: str = "none"
    trigger_format: str = ""
    trigger_examples: list[str] = Field(default_factory=list)
    recommended_strength: float = 1.0
    strength_range: list[float] = Field(default_factory=lambda: [0.5, 1.2])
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
    available_on: dict[str, Any] = Field(default_factory=dict)
    sources: dict[str, Any] = Field(default_factory=dict)


class CatalogInventoryEntry(BaseModel):
    """One model component from ``docs/model_catalog.yaml``."""

    filename: str
    role: str
    target_dir: str
    family: str
    base_model: str
    quantization: Optional[str] = None
    size_gb: Optional[float] = None
    sources: dict[str, Any] = Field(default_factory=dict)
    available_on: dict[str, Any] = Field(default_factory=dict)
    used_by: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    curated: Optional[dict[str, Any]] = None
    deprecated: bool = False


class CatalogInventory(BaseModel):
    """Inventory section backed by ``docs/model_catalog.yaml``."""

    source: str = MODEL_CATALOG_RELATIVE_PATH
    available: bool = False
    source_counts: dict[str, Any] = Field(default_factory=dict)
    entries: list[CatalogInventoryEntry] = Field(default_factory=list)


class CatalogFilters(BaseModel):
    """Filters actually applied to the response."""

    family: Optional[str] = None
    role: str = "all"


class CatalogEnums(BaseModel):
    """Request vocabulary accepted by ``POST /v2/generate`` and ``/v2/estimate``."""

    operation: list[str]
    media_type: list[str]
    compute_target: list[str]
    lora_format: list[str]


class CatalogCounts(BaseModel):
    adapters: int
    loras: int
    inventory: int


class CatalogResponse(BaseModel):
    """Response from ``GET /v2/catalog``."""

    schema_version: str = SCHEMA_VERSION
    filters: CatalogFilters
    enums: CatalogEnums
    request_schema: dict[str, Any]
    retired_model_families: dict[str, str]
    adapters: list[CatalogAdapter]
    loras: list[CatalogLora]
    inventory: CatalogInventory
    counts: CatalogCounts


# ── Source loading with mtime caching ───────────────────────────────────────

# path key -> (mtime, parsed mapping or None)
_MODEL_CATALOG_CACHE: dict[str, tuple[float, Optional[dict[str, Any]]]] = {}
# registry path key -> (mtime, parsed LoRARegistry mapping)
_LORA_REGISTRY_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def model_catalog_path() -> Path:
    """``OELALA_MODEL_CATALOG_PATH`` if set, else the checkout's docs file."""
    configured = os.getenv("OELALA_MODEL_CATALOG_PATH", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[3] / MODEL_CATALOG_RELATIVE_PATH


def _load_model_catalog() -> Optional[dict[str, Any]]:
    """Parse ``docs/model_catalog.yaml``, cached per (path, mtime)."""
    path = model_catalog_path()
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        _MODEL_CATALOG_CACHE.pop(key, None)
        return None
    cached = _MODEL_CATALOG_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    data: Optional[dict[str, Any]] = None
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
        else:
            logger.warning(f"⚠️ Model catalog has unexpected shape: {path}")
    except Exception as exc:
        logger.warning(f"⚠️ Model catalog unreadable ({path}): {exc}")
    _MODEL_CATALOG_CACHE[key] = (mtime, data)
    return data


def _load_lora_registry() -> dict[str, Any]:
    """Load the curated LoRA registry via the runtime's own loader, cached by mtime."""
    path = Path(lora_scanner.REGISTRY_PATH)
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        _LORA_REGISTRY_CACHE.pop(key, None)
        return {}
    cached = _LORA_REGISTRY_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    registry: dict[str, Any] = {}
    try:
        loaded = lora_scanner._load_registry()
        if isinstance(loaded, dict):
            registry = loaded
    except Exception as exc:
        logger.warning(f"⚠️ LoRA registry unavailable: {exc}")
    _LORA_REGISTRY_CACHE[key] = (mtime, registry)
    return registry


def _scanned_loras() -> list[Any]:
    """Installed LoRAs from the scanner's TTL cache (scans on first use only)."""
    try:
        return list(lora_scanner.lora_cache.get_all())
    except Exception as exc:
        logger.warning(f"⚠️ LoRA scanner unavailable: {exc}")
        return []


def _minimax_h3_variants() -> list[CatalogModelVariant]:
    """MiniMax-H3 variant map, read from the client module that owns it."""
    try:
        try:
            from comfyui_client import MINIMAX_H3_VARIANTS
        except ImportError:
            from src.backend.comfyui_client import MINIMAX_H3_VARIANTS
    except Exception as exc:
        logger.warning(f"⚠️ MINIMAX_H3_VARIANTS unavailable: {exc}")
        return []
    variants: list[CatalogModelVariant] = []
    for key, spec in MINIMAX_H3_VARIANTS.items():
        if not isinstance(spec, dict):
            continue
        variants.append(
            CatalogModelVariant(
                key=str(key),
                checkpoint=str(spec.get("checkpoint", "")),
                turbo=bool(spec.get("turbo", False)),
                min_steps=spec.get("min_steps"),
                supports_r2v=bool(spec.get("supports_r2v", True)),
            )
        )
    return variants


# ── Helpers ─────────────────────────────────────────────────────────────────


def _canonical_family(value: Optional[str]) -> str:
    """Normalize a family label across adapter/LoRA/inventory spellings."""
    normalized = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    return _FAMILY_ALIASES.get(normalized, normalized)


def _families_conflict(first: Optional[str], second: Optional[str]) -> bool:
    """True when both sides name a known, different model family."""
    canonical_first = _canonical_family(first)
    canonical_second = _canonical_family(second)
    if canonical_first in ("", "unknown") or canonical_second in ("", "unknown"):
        return False
    return canonical_first != canonical_second


def _inventory_families(entry: dict[str, Any]) -> set[str]:
    """Canonical known families named by an inventory entry."""
    families = {
        _canonical_family(entry.get(key))
        for key in ("base_model", "family")
        if entry.get(key)
    }
    families.discard("")
    families.discard("unknown")
    return families


def _select_inventory_entry(
    entries: list[dict[str, Any]], base_model: Optional[str]
) -> Optional[dict[str, Any]]:
    """Pick the inventory candidate compatible with the known LoRA family."""
    if not entries:
        return None
    canonical_base = _canonical_family(base_model)
    if not canonical_base or canonical_base == "unknown":
        return entries[0]
    unknown_family: Optional[dict[str, Any]] = None
    for entry in entries:
        families = _inventory_families(entry)
        if not families:
            if unknown_family is None:
                unknown_family = entry
            continue
        if canonical_base in families:
            return entry
    return unknown_family


def _retired_family_keys() -> set[str]:
    return {_canonical_family(key) for key in RETIRED_MODEL_FAMILIES}


def _is_deprecated_family(family: Optional[str], retired: set[str]) -> bool:
    canonical = _canonical_family(family)
    return bool(canonical) and canonical in retired


def _derive_nsfw(
    path: str,
    display_name: str,
    usage_notes: str,
    trigger_words: Iterable[str] = (),
    trigger_examples: Iterable[str] = (),
) -> Optional[bool]:
    """True when public metadata carries an NSFW marker, else None (unknown)."""
    normalized_path = (path or "").replace("\\", "/").lower()
    if normalized_path.startswith(_NSFW_PATH_PREFIXES):
        return True
    text = " ".join(
        [
            normalized_path,
            (display_name or "").lower(),
            (usage_notes or "").lower(),
            *(str(word).lower() for word in trigger_words if word),
            *(str(example).lower() for example in trigger_examples if example),
        ]
    )
    for strip in _MODEL_NAME_STRIPS:
        text = text.replace(strip, "ltx")
    if any(marker in text for marker in _NSFW_MARKERS):
        return True
    return None


def _bounded_int(
    *,
    default: Optional[int] = None,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    **extra: Any,
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "integer"}
    if default is not None:
        schema["default"] = default
    if minimum is not None:
        schema["minimum"] = minimum
    if maximum is not None:
        schema["maximum"] = maximum
    schema.update(extra)
    return schema


def _adapter_parameters(
    adapter: Any,
    constraints: AdapterConstraints,
    variants: list[CatalogModelVariant],
) -> dict[str, Any]:
    """Constraint-driven parameter schema: types, defaults and bounds."""
    parameters: dict[str, Any] = {
        "seed": {"type": "integer", "default": -1},
        "steps": _bounded_int(
            default=constraints.default_steps,
            minimum=constraints.min_steps,
            maximum=constraints.max_steps,
        ),
        "cfg": {"type": "number", "default": constraints.default_cfg},
        "width": _bounded_int(
            minimum=constraints.min_width,
            maximum=constraints.max_width,
            multiple_of=constraints.resolution_step,
        ),
        "height": _bounded_int(
            minimum=constraints.min_height,
            maximum=constraints.max_height,
            multiple_of=constraints.resolution_step,
        ),
        "frames": _bounded_int(minimum=1, maximum=constraints.max_frames),
        "fps": {"type": "integer"},
        "loras": {
            "type": "array",
            "max_items": constraints.max_loras,
            "format": adapter.lora_format.value,
        },
        "input_images": {"type": "array", "max_items": constraints.max_input_images},
        "input_videos": {"type": "array", "max_items": constraints.max_input_videos},
        "input_audios": {"type": "array", "max_items": constraints.max_input_audios},
        "reference_inputs": {
            "supports_reference_lists": constraints.supports_reference_lists,
            "requires_visual_reference": constraints.requires_visual_reference,
            "max_total_inputs": constraints.max_total_inputs,
            "max_total_input_bytes": constraints.max_total_input_bytes,
        },
        "sampler": {"type": "string"},
        "scheduler": {"type": "string"},
        "negative_prompt": {
            "type": "string",
            "default": "",
            "supported": constraints.supports_negative_prompt,
        },
        "lightning": {
            "type": "boolean",
            "default": False,
            "supported": constraints.supports_lightning,
        },
    }
    if constraints.allowed_fps:
        parameters["fps"]["allowed"] = list(constraints.allowed_fps)
    if constraints.max_duration_seconds is not None:
        parameters["frames"]["max_duration_seconds"] = constraints.max_duration_seconds
    if constraints.aspect_ratios:
        parameters["aspect_ratio"] = {
            "type": "string",
            "allowed": list(constraints.aspect_ratios),
        }
    if constraints.resolution_presets:
        parameters["resolution"] = {
            "type": "string",
            "allowed": list(constraints.resolution_presets),
        }
    if constraints.supported_samplers:
        parameters["sampler"]["allowed"] = list(constraints.supported_samplers)
    if constraints.supported_schedulers:
        parameters["scheduler"]["allowed"] = list(constraints.supported_schedulers)
    if variants:
        parameters["model_variant"] = {
            "type": "string",
            "allowed": [variant.key for variant in variants],
        }
    return parameters


def _credit_cost_hint(router: Any, adapter: Any) -> Optional[int]:
    """Cost for a default request, using the router/estimate code path.

    Adapters that require input media (e.g. reference-to-video) reject the
    zero-input default at ``validate_controls``; for those the cost still comes
    from the same ``adapter.cost`` with the constraint defaults applied.
    """
    if not adapter.supported_ops:
        return None
    operation = sorted(adapter.supported_ops, key=lambda op: op.value)[0]
    request = GenerationRequest(
        operation=operation,
        target_type=adapter.output_type,
        adapter_hint=adapter.name,
    )
    constraints = adapter.constraints()
    validated = None
    if router is not None:
        try:
            validated = router.validate_controls(request, adapter)
        except Exception:
            validated = None
    if validated is None:
        validated = request.model_copy(
            update={"steps": constraints.default_steps, "cfg": constraints.default_cfg}
        )
    try:
        return int(adapter.cost(validated))
    except Exception as exc:
        logger.warning(f"⚠️ Catalog credit hint failed for {adapter.name}: {exc}")
        return None


def _build_adapters(
    registry: AdapterRegistry,
    router: Any,
    retired: set[str],
) -> list[CatalogAdapter]:
    variants: Optional[list[CatalogModelVariant]] = None
    adapters: list[CatalogAdapter] = []
    for adapter in sorted(registry.list_all(), key=lambda item: item.name):
        constraints = adapter.constraints()
        adapter_variants: list[CatalogModelVariant] = []
        if _canonical_family(adapter.model_family) == "minimax_h3":
            if variants is None:
                variants = _minimax_h3_variants()
            adapter_variants = list(variants)
        adapters.append(
            CatalogAdapter(
                name=adapter.name,
                model_family=adapter.model_family,
                supported_ops=sorted(op.value for op in adapter.supported_ops),
                input_types=sorted(media.value for media in adapter.input_types),
                output_type=adapter.output_type.value,
                compute=adapter.compute.value,
                lora_format=adapter.lora_format.value,
                constraints=constraints,
                parameters=_adapter_parameters(adapter, constraints, adapter_variants),
                credit_cost_hint=_credit_cost_hint(router, adapter),
                deprecated=_is_deprecated_family(adapter.model_family, retired),
                model_variants=adapter_variants,
            )
        )
    return adapters


def _inventory_entry_model(
    entry: dict[str, Any], retired: set[str]
) -> CatalogInventoryEntry:
    curated = entry.get("curated")
    return CatalogInventoryEntry(
        filename=str(entry.get("filename") or ""),
        role=str(entry.get("role") or ""),
        target_dir=str(entry.get("target_dir") or ""),
        family=str(entry.get("family") or ""),
        base_model=str(entry.get("base_model") or ""),
        quantization=(
            str(entry["quantization"])
            if entry.get("quantization") is not None
            else None
        ),
        size_gb=float(entry["size_gb"]) if entry.get("size_gb") is not None else None,
        sources=dict(entry.get("sources") or {}),
        available_on=dict(entry.get("available_on") or {}),
        used_by=[str(item) for item in (entry.get("used_by") or [])],
        notes=[str(item) for item in (entry.get("notes") or [])],
        curated=curated if isinstance(curated, dict) else None,
        deprecated=_is_deprecated_family(entry.get("family"), retired),
    )


def _build_inventory(
    family: Optional[str],
    include_entries: bool,
    retired: set[str],
) -> CatalogInventory:
    data = _load_model_catalog()
    if data is None:
        return CatalogInventory(available=False)
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    counts = meta.get("counts") if isinstance(meta.get("counts"), dict) else {}
    entries: list[CatalogInventoryEntry] = []
    if include_entries:
        raw_entries = data.get("entries")
        if isinstance(raw_entries, list):
            models = [
                _inventory_entry_model(entry, retired)
                for entry in raw_entries
                if isinstance(entry, dict)
            ]
            if family is not None:
                models = [
                    model
                    for model in models
                    if _canonical_family(model.family) == family
                ]
            models.sort(key=lambda model: (model.filename.casefold(), model.filename))
            entries = models
    return CatalogInventory(
        available=True,
        source_counts=counts,
        entries=entries,
    )


def _registry_lora_fields(registry_entry: Any) -> dict[str, Any]:
    return {
        "display_name": registry_entry.display_name or "",
        "base_model": registry_entry.base_model or "",
        "modes": list(registry_entry.modes or []),
        "trigger_words": list(registry_entry.trigger_words or []),
        "trigger_mode": registry_entry.trigger_mode or "none",
        "trigger_format": registry_entry.trigger_format or "",
        "trigger_examples": list(registry_entry.trigger_examples or []),
        "recommended_strength": float(registry_entry.recommended_strength),
        "strength_range": [
            float(value) for value in (registry_entry.strength_range or [])
        ],
        "source_url": registry_entry.source_url,
        "civitai_model_id": registry_entry.civitai_model_id,
        "creator": registry_entry.creator or "",
        "version": registry_entry.version or "",
        "noise_type": registry_entry.noise_type or "",
        "paired_with": registry_entry.paired_with,
        "usage_notes": (registry_entry.usage_notes or "").strip(),
        "last_checked": registry_entry.last_checked or "",
    }


def _build_loras(
    family: Optional[str],
    deprecated: set[str],
) -> list[CatalogLora]:
    registry = _load_lora_registry()
    scanned = []
    seen_paths: set[str] = set()
    for lora in sorted(_scanned_loras(), key=lambda item: item.path):
        if lora.path in seen_paths:
            continue
        seen_paths.add(lora.path)
        scanned.append(lora)
    data = _load_model_catalog()
    inventory_by_basename: dict[str, list[dict[str, Any]]] = {}
    if isinstance(data, dict) and isinstance(data.get("entries"), list):
        for entry in data["entries"]:
            if (
                isinstance(entry, dict)
                and entry.get("role") == "lora"
                and isinstance(entry.get("filename"), str)
            ):
                inventory_by_basename.setdefault(entry["filename"], []).append(entry)

    # Match scanned files to registry keys by relative path first, then basename
    # (the scanner can flatten nested LoRA directories on a mount).
    scanned_by_path = {lora.path: lora for lora in scanned}
    scanned_by_basename: dict[str, list[Any]] = {}
    for lora in scanned:
        scanned_by_basename.setdefault(lora.filename, []).append(lora)
    for candidates in scanned_by_basename.values():
        candidates.sort(key=lambda lora: lora.path)

    matched_scan_ids: set[int] = set()
    entries: list[CatalogLora] = []

    def _entry(
        *,
        registry_key: Optional[str],
        registry_entry: Any,
        scanned_lora: Any,
    ) -> Optional[CatalogLora]:
        if registry_entry is not None:
            fields = _registry_lora_fields(registry_entry)
            path = scanned_lora.path if scanned_lora is not None else registry_key
            filename = path.rsplit("/", 1)[-1]
            if not path:
                return None
            base_model = fields["base_model"]
            display_name = fields["display_name"]
            usage_notes = fields["usage_notes"]
            trigger_words = fields["trigger_words"]
            trigger_examples = fields["trigger_examples"]
            has_registry = True
        else:
            path = scanned_lora.path
            filename = scanned_lora.filename
            fields = {}
            base_model = scanned_lora.base_model or ""
            display_name = scanned_lora.name or ""
            usage_notes = ""
            trigger_words = []
            trigger_examples = []
            has_registry = False

        inventory_entries = inventory_by_basename.get(filename, [])
        if not inventory_entries and registry_key:
            inventory_entries = inventory_by_basename.get(
                registry_key.rsplit("/", 1)[-1], []
            )
        if not base_model and scanned_lora is not None:
            base_model = scanned_lora.base_model or ""
        # A matching filename is not enough: the inventory may hold entries
        # for several model families. Select a compatible one (unknown
        # families stay compatible); never attach another family's metadata.
        inventory_entry = _select_inventory_entry(inventory_entries, base_model)
        if not base_model and inventory_entry is not None:
            inventory_base = str(
                inventory_entry.get("base_model") or inventory_entry.get("family") or ""
            )
            if inventory_base and _canonical_family(inventory_base) != "unknown":
                base_model = inventory_base
        if not display_name and scanned_lora is not None:
            display_name = scanned_lora.name or ""
        if not display_name:
            display_name = Path(filename).stem.replace("_", " ").replace("-", " ")

        category = ""
        if scanned_lora is not None:
            category = scanned_lora.category or ""
        if not category:
            category = path.rsplit("/", 1)[0] if "/" in path else "root"

        quantization = None
        size_gb = None
        available_on: dict[str, Any] = {}
        sources: dict[str, Any] = {}
        if inventory_entry is not None:
            raw_quant = inventory_entry.get("quantization")
            quantization = str(raw_quant) if raw_quant is not None else None
            raw_size = inventory_entry.get("size_gb")
            size_gb = float(raw_size) if raw_size is not None else None
            available_on = dict(inventory_entry.get("available_on") or {})
            sources = dict(inventory_entry.get("sources") or {})

        model_kwargs: dict[str, Any] = {
            "path": path,
            "filename": filename,
            "display_name": display_name,
            "base_model": base_model,
            "deprecated": _is_deprecated_family(base_model, deprecated),
            "has_registry": has_registry,
            "installed": scanned_lora is not None,
            "nsfw": _derive_nsfw(
                path,
                display_name,
                usage_notes,
                trigger_words,
                trigger_examples,
            ),
            "license": None,
            "category": category,
            "size_mb": float(scanned_lora.size_mb)
            if scanned_lora is not None
            else None,
            "quantization": quantization,
            "size_gb": size_gb,
            "available_on": available_on,
            "sources": sources,
        }
        model_kwargs.update(fields)
        # The inventory/scanner can enrich empty registry fields; keep them.
        model_kwargs["base_model"] = base_model
        model_kwargs["display_name"] = display_name
        if family is not None and _canonical_family(base_model) != family:
            return None
        return CatalogLora(**model_kwargs)

    # Reserve exact path matches first so basename fallback (for flattened
    # scanner paths) can never steal a file from its own registry key.
    exact_matches: dict[str, Any] = {}
    for registry_key in registry:
        candidate = scanned_by_path.get(registry_key)
        if candidate is not None and id(candidate) not in matched_scan_ids:
            exact_matches[registry_key] = candidate
            matched_scan_ids.add(id(candidate))

    for registry_key in sorted(registry):
        registry_entry = registry[registry_key]
        basename = registry_key.rsplit("/", 1)[-1]
        candidate = exact_matches.get(registry_key)
        if candidate is None:
            registry_family = getattr(registry_entry, "base_model", "") or ""
            for maybe in scanned_by_basename.get(basename, []):
                if id(maybe) in matched_scan_ids or maybe.path in registry:
                    continue
                # A flattened scanner path may lose its directory, but it must
                # still describe the same model family as the registry entry.
                if _families_conflict(
                    registry_family, getattr(maybe, "base_model", "") or ""
                ):
                    continue
                matched_scan_ids.add(id(maybe))
                candidate = maybe
                break
        lora = _entry(
            registry_key=registry_key,
            registry_entry=registry_entry,
            scanned_lora=candidate,
        )
        if lora is not None:
            entries.append(lora)

    for scanned_lora in sorted(scanned, key=lambda lora: lora.path):
        if id(scanned_lora) in matched_scan_ids:
            continue
        lora = _entry(
            registry_key=None,
            registry_entry=None,
            scanned_lora=scanned_lora,
        )
        if lora is not None:
            entries.append(lora)

    entries.sort(key=lambda lora: (lora.path.casefold(), lora.path))
    return entries


# ── Public builder ──────────────────────────────────────────────────────────


def build_catalog(
    registry: AdapterRegistry,
    *,
    router: Any = None,
    family: Optional[str] = None,
    role: Optional[str] = None,
) -> CatalogResponse:
    """Build the read-only catalog response for the given filters.

    ``family`` is matched case-insensitively after canonicalizing common
    spellings (e.g. ``ltx``/``ltx23``, ``wan2.2``/``wan22``) across adapters,
    LoRAs and inventory entries. ``role`` selects which section(s) to include:
    ``all`` (default), ``adapters``, ``loras`` or ``inventory``.
    """
    selected_role = (role or "all").strip().lower()
    if selected_role not in CATALOG_ROLES:
        raise ValueError(
            f"role must be one of {', '.join(CATALOG_ROLES)} (got {role!r})"
        )
    family_filter = _canonical_family(family) if family is not None else None
    if family_filter == "":
        family_filter = None

    retired = _retired_family_keys()
    include_adapters = selected_role in ("all", "adapters")
    include_loras = selected_role in ("all", "loras")
    include_inventory = selected_role in ("all", "inventory")

    adapters: list[CatalogAdapter] = []
    if include_adapters:
        adapters = _build_adapters(registry, router, retired)
        if family_filter is not None:
            adapters = [
                adapter
                for adapter in adapters
                if _canonical_family(adapter.model_family) == family_filter
            ]

    loras: list[CatalogLora] = []
    if include_loras:
        loras = _build_loras(family_filter, retired)

    inventory = _build_inventory(family_filter, include_inventory, retired)

    return CatalogResponse(
        schema_version=SCHEMA_VERSION,
        filters=CatalogFilters(family=family_filter, role=selected_role),
        enums=CatalogEnums(
            operation=[operation.value for operation in Operation],
            media_type=[media.value for media in MediaType],
            compute_target=[target.value for target in ComputeTarget],
            lora_format=[lora_format.value for lora_format in LoraFormat],
        ),
        request_schema=GenerationRequest.model_json_schema(),
        retired_model_families=dict(RETIRED_MODEL_FAMILIES),
        adapters=adapters,
        loras=loras,
        inventory=inventory,
        counts=CatalogCounts(
            adapters=len(adapters),
            loras=len(loras),
            inventory=len(inventory.entries),
        ),
    )

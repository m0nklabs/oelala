"""
GenerationRouter — dispatches GenerationRequests to the correct adapter.

Handles:
1. Adapter resolution (by hint or auto-match), incl. clear errors for
   retired model families
2. Resolution string → pixel mapping
3. ComfyUI image pre-upload for local adapters
4. Control validation against adapter.constraints()
5. LoRA filtering by model compatibility
6. Credit check + deduction
7. Adapter execution
8. Job tracking
"""

from __future__ import annotations

import inspect
import logging
import random
from typing import Any, Callable, Optional

from .adapter import GenerationAdapter, ProgressCallback
from .registry import AdapterRegistry
from .types import (
    ComputeTarget,
    GenerationRequest,
    GenerationResult,
    LoraFormat,
    MediaType,
)
from . import lora_utils

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standalone resolution helpers (no ComfyUI client dependency)
# ---------------------------------------------------------------------------

# Base heights for named resolution presets
_RESOLUTION_HEIGHTS = {"480p": 480, "576p": 576, "720p": 720, "1080p": 1080}

# Aspect ratio numeric pairs
_ASPECT_RATIOS = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "21:9": (21, 9),
    "auto": (1, 1),
}

# Model families retired from the product. Requests naming them fail clearly
# instead of silently falling back to another model.
RETIRED_MODEL_FAMILIES = {
    "wan22": "Wan 2.2",
    "wan2.2": "Wan 2.2",
    "wan2_2": "Wan 2.2",
    "wan-2-2": "Wan 2.2",
}


def retired_family_error(requested: str, family: str) -> ValueError:
    """Build the clear error raised for a retired model family."""
    return ValueError(
        f"Model family '{family}' has been retired and is no longer available "
        f"(requested: '{requested}'). Leading video model: MiniMax-H3; "
        f"alternative: LTX-2.3."
    )


def resolve_resolution(
    resolution: Optional[str],
    aspect_ratio: Optional[str],
    step: int = 8,
) -> tuple[int, int] | None:
    """
    Convert a named resolution + aspect ratio to (width, height) in pixels.

    Returns *None* if *resolution* is not provided (caller should keep
    whatever width/height is already on the request).
    """
    if not resolution:
        return None

    height = _RESOLUTION_HEIGHTS.get(resolution, 480)
    ar_w, ar_h = _ASPECT_RATIOS.get(aspect_ratio or "1:1", (1, 1))

    if ar_w >= ar_h:
        width = int(height * ar_w / ar_h)
    else:
        width = height
        height = int(width * ar_h / ar_w)

    # Snap to VAE-friendly multiples
    width = (width // step) * step
    height = (height // step) * step
    return width, height


def _is_base64_image(data: str) -> bool:
    """Heuristic: is *data* a base64-encoded image (not a ComfyUI filename)?"""
    if len(data) > 260:
        return True
    if data.startswith(("data:image/", "/9j/", "iVBOR")):
        return True
    return False


class GenerationRouter:
    """
    Central dispatch point for all generation requests.

    The router is stateless — all state lives in the registry,
    the credit system, and the job queue.
    """

    def __init__(
        self,
        registry: AdapterRegistry,
        *,
        comfyui_upload_fn: Optional[Callable] = None,
        track_local_job_fn: Optional[Callable[..., None]] = None,
        track_cloud_credits_fn: Optional[Callable[[str, int], Any]] = None,
    ) -> None:
        self.registry = registry
        # Callable: async (b64_data: str, filename: str) -> str (ComfyUI filename)
        self._comfyui_upload_fn = comfyui_upload_fn
        self._track_local_job_fn = track_local_job_fn
        # Callable: (prompt_id: str, credits: int) -> None, sync or async. Lets
        # the host persist the deducted credit cost on a tracked cloud job so
        # failure, cancellation, timeout and expiry paths can refund it.
        self._track_cloud_credits_fn = track_cloud_credits_fn

    def _register_local_job(
        self,
        req: GenerationRequest,
        result: GenerationResult,
        adapter: GenerationAdapter,
    ) -> None:
        """Register queued local V2 jobs for auto-upload into user media."""
        if (
            result.compute_target != ComputeTarget.LOCAL
            or result.status != "queued_local"
            or not req.user_id
            or not result.prompt_id
        ):
            return

        try:
            # Register job metadata on the ComfyUI client that actually ran the
            # job. Local adapters expose their own client (e.g. the Windows-PC
            # MiniMax-H3 client via _get_comfyui), which differs from the default
            # ai-kvm2 client. register_job metadata must live on that same client
            # so completion polling (on_job_complete_async) can find the user_id.
            client = None
            adapter_get = getattr(adapter, "_get_comfyui", None)
            if callable(adapter_get):
                try:
                    client = adapter_get()
                except Exception:
                    client = None
            if client is None:
                try:
                    from src.backend.comfyui_client import get_comfyui_client
                except ImportError:
                    from comfyui_client import get_comfyui_client
                client = get_comfyui_client()
            model_name = (
                req.checkpoint
                or getattr(req, "model_type", None)
                or req.edit_model
                or result.meta.get("checkpoint")
                or adapter.model_family
            )
            settings = {
                "job_type": f"{req.operation.value}_{req.target_type.value}",
                "model_name": model_name,
                "model_type": getattr(req, "model_type", None)
                or req.edit_model
                or adapter.model_family,
                "resolution": (
                    req.resolution
                    or (
                        f"{req.width}x{req.height}"
                        if req.width is not None and req.height is not None
                        else None
                    )
                ),
                "aspect_ratio": req.aspect_ratio,
                "num_frames": req.frames,
                "fps": req.fps,
                "seed": req.seed,
                "steps": req.steps,
                "cfg": req.cfg,
                "sampler": req.sampler,
                "scheduler": req.scheduler,
                "adapter_name": adapter.name,
                "backend_id": getattr(
                    getattr(adapter, "_get_comfyui", None), "backend_id", None
                ),
                "source": "v2",
            }
            client.register_job(
                prompt_id=result.prompt_id,
                user_id=req.user_id,
                prompt=req.prompt or "",
                settings={k: v for k, v in settings.items() if v is not None},
            )
            if self._track_local_job_fn is not None:
                self._track_local_job_fn(
                    result.prompt_id,
                    {
                        "user_id": req.user_id,
                        "prompt": req.prompt or "",
                        "compute_target": "local",
                        **{k: v for k, v in settings.items() if v is not None},
                    },
                )
        except Exception as exc:
            logger.warning(
                f"⚠️ Failed to register local V2 job {result.prompt_id}: {exc}"
            )

    def resolve_adapter(self, req: GenerationRequest) -> GenerationAdapter:
        """
        Find the best adapter for a request.

        Priority:
        1. adapter_hint (exact name match)
        2. Auto-match by (operation, input_types, target_type)
        """
        # 1. Explicit adapter hint
        if req.adapter_hint:
            hint_key = (
                req.adapter_hint.strip()
                .lower()
                .replace("_", "")
                .replace("-", "")
                .replace(".", "")
            )
            # Match retired families on the squashed hint so every wan22
            # spelling ('wan22-local-i2v-q6', 'wan2.2', 'Wan22-Cloud-T2V', …)
            # gets the explicit retirement error.
            for key, family in RETIRED_MODEL_FAMILIES.items():
                squashed = key.replace("_", "").replace("-", "").replace(".", "")
                if squashed in hint_key:
                    raise retired_family_error(req.adapter_hint, family)

            adapter = self.registry.get(req.adapter_hint)
            if adapter is None:
                raise ValueError(
                    f"Requested adapter '{req.adapter_hint}' not found. "
                    f"Available: {[a.name for a in self.registry.list_all()]}"
                )
            return adapter

        # 2. Auto-match
        # Determine input type from request content
        if req.input_images:
            input_type = MediaType.IMAGE
        elif req.input_video:
            input_type = MediaType.VIDEO
        elif req.input_audio:
            input_type = MediaType.AUDIO
        else:
            input_type = MediaType.TEXT

        candidates = self.registry.find(
            operation=req.operation,
            input_type=input_type,
            target_type=req.target_type,
        )

        if not candidates:
            raise ValueError(
                f"No adapter found for operation={req.operation.value}, "
                f"input={input_type.value if input_type else 'none'}, "
                f"target={req.target_type.value}"
            )

        # If multiple candidates, prefer local over cloud (unless cloud requested)
        # Sort by name for deterministic behaviour regardless of registration order.
        # NOTE: local adapters are never silently dropped for cloud — a local
        # workflow whose ComfyUI backend is unavailable fails explicitly instead
        # of being re-routed to (paid) cloud compute.
        if len(candidates) > 1:
            local = sorted(
                [a for a in candidates if a.compute == ComputeTarget.LOCAL],
                key=lambda a: a.name,
            )
            cloud = sorted(
                [a for a in candidates if a.compute == ComputeTarget.CLOUD],
                key=lambda a: a.name,
            )
            return local[0] if local else cloud[0]

        return candidates[0]

    def resolve_resolution_fields(self, req: GenerationRequest) -> GenerationRequest:
        """
        If *resolution* and/or *aspect_ratio* are set but width/height are
        not, compute pixel dimensions from the named preset.
        """
        if req.width is not None and req.height is not None:
            return req  # already explicit

        result = resolve_resolution(req.resolution, req.aspect_ratio)
        if result is None:
            return req  # no resolution string to resolve

        w, h = result
        updates: dict[str, Any] = {}
        if req.width is None:
            updates["width"] = w
        if req.height is None:
            updates["height"] = h
        return req.model_copy(update=updates) if updates else req

    async def upload_local_images(
        self, req: GenerationRequest, adapter: GenerationAdapter
    ) -> GenerationRequest:
        """
        For local adapters, if input_images contain base64 data,
        upload them to ComfyUI and replace with the returned filename.
        """
        if adapter.compute != ComputeTarget.LOCAL:
            return req
        # Adapters that upload their own input images (e.g. to a different
        # ComfyUI server) skip the router pre-upload here.
        if getattr(adapter, "handles_own_image_upload", False):
            return req
        if not req.input_images:
            return req
        if self._comfyui_upload_fn is None:
            return req

        new_images: list[str] = []
        for idx, img in enumerate(req.input_images):
            if _is_base64_image(img):
                # Strip data-URI prefix if present
                raw = img
                if raw.startswith("data:"):
                    raw = raw.split(",", 1)[-1]
                try:
                    filename = f"v2_input_{random.randint(10000, 99999)}_{idx}.png"
                    result_name = await self._comfyui_upload_fn(raw, filename)
                    new_images.append(result_name)
                    logger.debug(f"📤 Uploaded image {idx} → {result_name}")
                except Exception:
                    logger.exception(f"❌ Failed to upload image {idx} to ComfyUI")
                    new_images.append(img)  # fall through with original
            else:
                new_images.append(img)  # already a ComfyUI filename

        return req.model_copy(update={"input_images": new_images})

    def validate_controls(
        self, req: GenerationRequest, adapter: GenerationAdapter
    ) -> GenerationRequest:
        """
        Validate and clamp request controls against adapter constraints.

        Returns a (possibly modified) request with defaults applied.
        """
        c = adapter.constraints()
        updates: dict[str, Any] = {}

        # Enforce reference media limits declared by the adapter. Legacy
        # singular input_video/input_audio fields are counted only when the
        # adapter advertises list capacity; adapters that still use the
        # singular fields exclusively keep their historical behaviour.
        image_values = [value for value in req.input_images if value]
        video_values = [value for value in req.input_videos if value]
        audio_values = [value for value in req.input_audios if value]
        count_legacy_videos = c.max_input_videos > 0 or c.supports_reference_lists
        count_legacy_audios = c.max_input_audios > 0 or c.supports_reference_lists
        video_count = len(video_values)
        if (
            count_legacy_videos
            and req.input_video
            and req.input_video not in video_values
        ):
            video_count += 1
        audio_count = len(audio_values)
        if (
            count_legacy_audios
            and req.input_audio
            and req.input_audio not in audio_values
        ):
            audio_count += 1
        image_count = len(image_values)

        total_inputs = image_count + video_count + audio_count
        if c.supports_reference_lists:
            if image_count > c.max_input_images:
                raise ValueError(
                    f"{adapter.name} accepts at most {c.max_input_images} "
                    f"reference image(s) (got {image_count})"
                )
            if video_count > c.max_input_videos:
                raise ValueError(
                    f"{adapter.name} accepts at most {c.max_input_videos} "
                    f"reference video(s) (got {video_count})"
                )
            if audio_count > c.max_input_audios:
                raise ValueError(
                    f"{adapter.name} accepts at most {c.max_input_audios} "
                    f"reference audio clip(s) (got {audio_count})"
                )
            if c.max_total_inputs is not None and total_inputs > c.max_total_inputs:
                raise ValueError(
                    f"{adapter.name} accepts at most {c.max_total_inputs} "
                    f"reference files in total (got {total_inputs})"
                )
        if c.max_total_input_bytes is not None:
            reference_values = (
                list(image_values) + list(video_values) + list(audio_values)
            )
            if (
                count_legacy_videos
                and req.input_video
                and req.input_video not in video_values
            ):
                reference_values.append(req.input_video)
            if (
                count_legacy_audios
                and req.input_audio
                and req.input_audio not in audio_values
            ):
                reference_values.append(req.input_audio)
            total_bytes = sum(len(value) for value in reference_values)
            if total_bytes > c.max_total_input_bytes:
                raise ValueError(
                    f"{adapter.name} reference media is too large: "
                    f"{total_bytes / (1024 * 1024):.1f} MB of encoded data exceeds "
                    f"the {c.max_total_input_bytes / (1024 * 1024):.0f} MB limit"
                )
        if c.requires_visual_reference and not (image_count or video_count):
            raise ValueError(
                f"{adapter.name} requires at least one reference image or video"
            )

        # Apply default steps/cfg if not specified
        if req.steps is None:
            updates["steps"] = c.default_steps
        if req.cfg is None:
            updates["cfg"] = c.default_cfg

        # Clamp resolution to adapter limits and step
        if req.width is not None:
            w = max(c.min_width, min(c.max_width, req.width))
            updates["width"] = (w // c.resolution_step) * c.resolution_step
        if req.height is not None:
            h = max(c.min_height, min(c.max_height, req.height))
            updates["height"] = (h // c.resolution_step) * c.resolution_step

        if req.fps is not None and c.allowed_fps:
            updates["fps"] = min(
                c.allowed_fps, key=lambda allowed: abs(allowed - req.fps)
            )

        if req.frames is not None:
            frames = max(1, req.frames)
            if c.max_frames is not None:
                frames = min(frames, c.max_frames)

            fps = updates.get("fps", req.fps)
            if c.max_duration_seconds is not None and fps:
                frames = min(frames, int(c.max_duration_seconds * fps))

            updates["frames"] = frames

        # Clamp steps (use the default we just applied if steps was None)
        steps = updates.get("steps", req.steps)
        if steps is not None:
            updates["steps"] = max(c.min_steps, min(c.max_steps, steps))

        # Generate random seed if -1
        if req.seed == -1:
            updates["seed"] = random.randint(0, 2**32 - 1)

        return req.model_copy(update=updates) if updates else req

    def filter_loras(
        self, req: GenerationRequest, adapter: GenerationAdapter
    ) -> GenerationRequest:
        """
        Filter LoRAs for model compatibility and enforce max count.

        Delegates to lora_utils for the actual filtering logic.
        """
        if not req.loras:
            return req

        # Convert LoraStackItem models to dicts for existing helper functions
        lora_dicts = [lr.model_dump(exclude_none=True) for lr in req.loras]

        # For single-stage adapters, sanitize dual-stage configs
        if adapter.lora_format == LoraFormat.SINGLE_STAGE:
            lora_dicts = lora_utils.sanitize_lora_configs_for_single_stage(lora_dicts)

        # Filter by model compatibility
        lora_dicts = lora_utils.filter_loras_by_model_compat(
            lora_dicts, adapter.model_family
        )

        # Enforce max LoRAs
        c = adapter.constraints()
        if len(lora_dicts) > c.max_loras:
            logger.warning(
                f"⚠️ Trimming LoRA stack from {len(lora_dicts)} to {c.max_loras}"
            )
            lora_dicts = lora_dicts[: c.max_loras]

        # Convert back to LoraStackItem
        from .types import LoraStackItem

        filtered_loras = [LoraStackItem(**d) for d in lora_dicts]
        return req.model_copy(update={"loras": filtered_loras})

    async def dispatch(
        self,
        req: GenerationRequest,
        user: Any,
        *,
        check_credits_fn: Any = None,
        deduct_credits_fn: Any = None,
        progress_callback: ProgressCallback = None,
    ) -> GenerationResult:
        """
        Full dispatch pipeline:
        1. Resolve adapter
        2. Validate controls
        3. Filter LoRAs
        4. Calculate + check credits
        5. Execute adapter
        6. Deduct credits
        7. Return result

        Args:
            req: The generation request
            user: Authenticated user object (from auth.User)
            check_credits_fn: async fn(user, amount) — raises on insufficient
            deduct_credits_fn: async fn(user, amount, job_id, description) -> bool
            progress_callback: Optional WebSocket progress callback
        """
        # Set user_id on request for adapter to use in storage paths
        req = req.model_copy(update={"user_id": user.id})

        # 1. Resolve adapter
        adapter = self.resolve_adapter(req)
        logger.info(f"🎯 Resolved adapter: {adapter.name}")

        # 2. Resolve resolution string → width/height
        req = self.resolve_resolution_fields(req)

        # 3. Validate controls (clamp, defaults)
        req = self.validate_controls(req, adapter)

        # 4. Filter LoRAs
        req = self.filter_loras(req, adapter)

        # 5. Upload images to ComfyUI for local adapters
        req = await self.upload_local_images(req, adapter)

        # 6. Calculate + check credits
        credits_required = adapter.cost(req)
        if check_credits_fn:
            await check_credits_fn(user, credits_required)

        # 7. Execute
        result = await adapter.execute(req, progress_callback=progress_callback)
        result = result.model_copy(
            update={"credits_used": credits_required, "adapter_name": adapter.name}
        )

        # 7b. Register queued local ComfyUI jobs for auto-upload into user media.
        self._register_local_job(req, result, adapter)

        # 8. Deduct credits
        if deduct_credits_fn:
            deducted = await deduct_credits_fn(
                user, credits_required, result.prompt_id, adapter.name
            )
            # Cloud jobs are tracked (and persisted) before dispatch returns;
            # record the amount actually deducted so every refund path sees it.
            if (
                deducted
                and result.compute_target == ComputeTarget.CLOUD
                and self._track_cloud_credits_fn is not None
            ):
                try:
                    tracked = self._track_cloud_credits_fn(
                        result.prompt_id, credits_required
                    )
                    if inspect.isawaitable(tracked):
                        await tracked
                except Exception as exc:
                    logger.error(
                        f"⚠️ Failed to track cloud credits for {result.prompt_id}: {exc}"
                    )

        logger.info(
            f"✅ Dispatched via {adapter.name}: prompt_id={result.prompt_id}, "
            f"credits={credits_required}"
        )

        return result

"""
Video Upscale adapter — Lanczos, RealESRGAN, or SeedVR2 via ComfyUI.

Multiple preset modes: fast (lanczos fallback), balanced (RealESRGAN),
quality (SeedVR2 — graph not wired to the core SeedVR2 nodes yet, see #490).
"""

from __future__ import annotations
import asyncio

import logging
import uuid
from typing import Any

from ...adapter import GenerationAdapter, ProgressCallback
from ...types import (
    AdapterConstraints,
    ComputeTarget,
    GenerationRequest,
    GenerationResult,
    LoraFormat,
    MediaType,
    Operation,
)

logger = logging.getLogger(__name__)

# Credit costs by upscale model
UPSCALE_CREDITS = {
    "seedvr2": 10,
    "realesrgan": 5,
    "lanczos": 2,
    "bicubic": 2,
}

# Model file mapping for UpscaleModelLoader. These names must match files in
# ComfyUI/models/upscale_models on the local server.
UPSCALE_MODELS = {
    "realesrgan": "RealESRGAN_x4plus.pth",
    "seedvr2": "seedvr2.pth",
}
DEFAULT_UPSCALE_MODEL = "RealESRGAN_x4plus.pth"

# SeedVR2 has its own core graph (comfy_extras/nodes_seedvr.py); the quality
# preset is not wired to it yet, so fail fast instead of queueing a prompt that
# ComfyUI would reject (tracked in issue #490).
SEEDVR2_UNAVAILABLE_MESSAGE = (
    "The quality/SeedVR2 video upscale preset is not available yet; "
    "use the fast or balanced preset."
)


class VideoUpscaleAdapter(GenerationAdapter):
    """
    Local video upscale via ComfyUI.

    Presets override model selection:
    - fast: Lanczos (2 credits)
    - balanced: RealESRGAN (5 credits)
    - quality: SeedVR2 (10 credits) — not wired yet, fails before queueing
    """

    name = "local-upscale-video"
    model_family = ""
    supported_ops = {Operation.UPSCALE}
    input_types = {MediaType.VIDEO}
    output_type = MediaType.VIDEO
    compute = ComputeTarget.LOCAL
    lora_format = LoraFormat.NONE

    def __init__(self, comfyui_client_fn: Any = None) -> None:
        self._get_comfyui = comfyui_client_fn

    def constraints(self) -> AdapterConstraints:
        return AdapterConstraints(
            max_width=3840,
            max_height=2160,
            min_width=64,
            min_height=64,
        )

    def _resolve_model(self, req: GenerationRequest) -> str:
        """Resolve actual upscale model from preset or explicit model."""
        preset = req.upscale_preset
        if preset == "fast":
            return "lanczos"
        elif preset == "quality":
            return "seedvr2"
        elif preset == "balanced":
            return "realesrgan"
        return req.upscale_model or "lanczos"

    def build_workflow(self, req: GenerationRequest) -> dict:
        """
        Build a ComfyUI video upscale workflow from core nodes only.

        Pipeline:
        LoadVideo → GetVideoComponents → ImageUpscaleWithModel
        (after UpscaleModelLoader) → CreateVideo → SaveVideo.

        Local ComfyUI 0.47 has no VideoHelperSuite custom nodes, so the graph
        must not use VHS_LoadVideo/VHS_VideoCombine. GetVideoComponents output
        2 (fps) and output 1 (audio) are wired into CreateVideo so the output
        keeps the source pacing and soundtrack; SaveVideo re-encodes the mp4
        as h264 at CRF 19 (ComfyUI V3 dotted dynamic-input keys), preserving
        the old mp4/h264 semantics.
        """
        model = self._resolve_model(req)
        model_file = UPSCALE_MODELS.get(model, DEFAULT_UPSCALE_MODEL)

        # video_name should already be a ComfyUI filename (uploaded by router)
        video_name = req.input_video or ""

        prefix = f"upscaled_{uuid.uuid4().hex[:8]}"

        return {
            "1": {
                "inputs": {"file": video_name},
                "class_type": "LoadVideo",
            },
            "2": {
                "inputs": {"video": ["1", 0]},
                "class_type": "GetVideoComponents",
            },
            "3": {
                "inputs": {"model_name": model_file},
                "class_type": "UpscaleModelLoader",
            },
            "4": {
                "inputs": {
                    "upscale_model": ["3", 0],
                    "image": ["2", 0],
                },
                "class_type": "ImageUpscaleWithModel",
            },
            "5": {
                "inputs": {
                    "images": ["4", 0],
                    "fps": ["2", 2],
                    "audio": ["2", 1],
                },
                "class_type": "CreateVideo",
            },
            "6": {
                "inputs": {
                    "video": ["5", 0],
                    "filename_prefix": prefix,
                    "format": "mp4",
                    "format.codec": "h264",
                    "format.codec.encoding": "re-encode",
                    "format.codec.encoding.crf": 19,
                },
                "class_type": "SaveVideo",
            },
        }

    def cost(self, req: GenerationRequest) -> int:
        model = self._resolve_model(req)
        return UPSCALE_CREDITS.get(model, 5)

    async def execute(
        self,
        req: GenerationRequest,
        progress_callback: ProgressCallback = None,
    ) -> GenerationResult:
        if self._get_comfyui is None:
            raise RuntimeError("ComfyUI client not available")

        if not req.input_video:
            raise ValueError("Video upscale requires an input video")

        client = self._get_comfyui()
        model = self._resolve_model(req)
        if model == "seedvr2":
            raise ValueError(SEEDVR2_UNAVAILABLE_MESSAGE)

        workflow = self.build_workflow(req)
        try:
            prompt_id = await asyncio.to_thread(
                client.queue_prompt, workflow, raise_on_error=True
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"Failed to queue video upscale workflow: {exc}"
            ) from exc
        if not prompt_id:
            raise RuntimeError("Failed to queue video upscale workflow")

        return GenerationResult(
            prompt_id=prompt_id,
            status="queued_local",
            compute_target=ComputeTarget.LOCAL,
            credits_used=0,  # Router fills this in
            adapter_name=self.name,
            meta={"model": model, "scale": req.upscale_scale},
        )

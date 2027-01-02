"""
Krea 2 Local T2I adapter — text-to-image via local ComfyUI.

Krea 2 is an image generation model from Krea AI (trained from scratch),
focused on creative/stylistic exploration. The adapter serves the INT8
ConvRot checkpoints listed in KREA2_MODELS:
  - Krea 2 Turbo: 8-step distilled checkpoint (euler/simple, CFG 1.0).
  - Muse by Stable Yogi Krea 2 V4.5: 10-step finetune (euler/beta, CFG 1.0).

Pipeline (flat workflow, verified pattern):
  UNETLoader(selected checkpoint) + CLIPLoader(type=krea2,
  qwen3vl_4b) + VAELoader(qwen_image_vae) -> KSampler (per-model steps, CFG
  1.0, euler + model scheduler) -> VAEDecode -> SaveImage.

Notes:
- Uses Qwen3-VL-4B as text encoder (NOT CLIP/T5). CLIPLoader type must be "krea2".
- Requires the qwen_image_vae VAE (shared with Qwen Image).
- Both checkpoints are CFG-1.0 models: higher CFG degrades output.
- ComfyUI >= v0.27 for the INT8 ConvRot fix (v0.33.x recommended).
- LoRA: single slot via the core LoraLoaderModelOnly node (UNet weights only).
  The available Krea 2 LoRAs carry only `diffusion_model` keys (no text
  encoder weights), and routing CLIP through the full LoraLoader materialises
  the patched CLIP and blew the VRAM budget on text encode (VRAM grow failed).
  LoRA files live under the configured LoRA mount (LORA_SSD_DIR)/krea2, exposed to ComfyUI through
  extra_model_paths.yaml); names are resolved server-side so the workflow
  always references the full relative path (e.g. "krea2/foo.safetensors").
"""

from __future__ import annotations
import asyncio

import logging
import random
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

try:  # Canonical package path (running as src.backend.app) …
    from src.backend.generation.lora_utils import resolve_lora_path
except ImportError:  # … or src/backend on sys.path (tests, service layout).
    from generation.lora_utils import resolve_lora_path

logger = logging.getLogger(__name__)

# Krea 2 checkpoints keyed by the exact ComfyUI diffusion-model filename that
# the request sends as `checkpoint`. Per-model defaults mirror the model
# publishers' recommended settings: Turbo is the 8-step distilled model
# (euler/simple), Muse V4.5 is published as Euler · Beta · 10 steps · CFG 1.
KREA2_DEFAULT_MODEL = "krea2_turbo_int8_convrot.safetensors"

KREA2_MODELS: dict[str, dict[str, Any]] = {
    "krea2_turbo_int8_convrot.safetensors": {
        "label": "Krea 2 Turbo",
        "steps": 8,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
    },
    "Muse by Stable Yogi Krea2 V4.5 Civ INT8-ConvRot C98.safetensors": {
        "label": "Muse by Stable Yogi Krea 2 V4.5",
        "steps": 10,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "beta",
    },
}


def _model_spec(checkpoint: str | None) -> tuple[str, dict[str, Any]]:
    """Return the registry key and spec, falling back to the Turbo default."""
    if checkpoint and checkpoint in KREA2_MODELS:
        return checkpoint, KREA2_MODELS[checkpoint]
    return KREA2_DEFAULT_MODEL, KREA2_MODELS[KREA2_DEFAULT_MODEL]


def resolve_krea2_model(checkpoint: str | None) -> tuple[str, dict[str, Any]]:
    """Resolve a requested Krea 2 checkpoint filename to its registry entry.

    Empty checkpoints (legacy requests without a checkpoint) and unknown
    checkpoints both fall back to the Turbo default with a warning, so legacy
    clients keep their historical workflow and a stale client never queues a
    missing model.
    """
    if checkpoint and checkpoint not in KREA2_MODELS:
        logger.warning(
            "Unknown Krea 2 checkpoint %r; falling back to %s",
            checkpoint,
            KREA2_DEFAULT_MODEL,
        )
    elif not checkpoint:
        logger.warning(
            "No Krea 2 checkpoint requested; using default %s",
            KREA2_DEFAULT_MODEL,
        )
    return _model_spec(checkpoint)


# Krea 2 native resolutions (1K–2K, 16:9/9:16 supported)
KREA2_RESOLUTIONS = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
    "2:3": (832, 1216),
    "3:2": (1216, 832),
}


class Krea2LocalT2IAdapter(GenerationAdapter):
    """
    Krea 2 text-to-image on local ComfyUI (Turbo and Muse V4.5, INT8 ConvRot).

    Supports one optional LoRA via the core LoraLoader node.
    """

    name = "krea2-local-t2i"
    model_family = "krea2"
    supported_ops = {Operation.GENERATE}
    input_types = {MediaType.TEXT}
    output_type = MediaType.IMAGE
    compute = ComputeTarget.LOCAL
    lora_format = LoraFormat.SINGLE_STAGE

    def __init__(self, comfyui_client_fn: Any = None) -> None:
        self._get_comfyui = comfyui_client_fn

    def constraints(self) -> AdapterConstraints:
        return AdapterConstraints(
            max_width=2048,
            max_height=2048,
            min_width=512,
            min_height=512,
            resolution_step=64,
            aspect_ratios=list(KREA2_RESOLUTIONS.keys()),
            min_steps=4,
            max_steps=20,
            default_steps=8,
            default_cfg=1.0,
            supported_samplers=["euler"],
            supported_schedulers=["simple", "beta"],
            max_loras=1,
            supports_negative_prompt=False,
        )

    def build_workflow(self, req: GenerationRequest) -> dict:
        unet_name, model_spec = resolve_krea2_model(req.checkpoint)
        # Sampler/scheduler are pinned per checkpoint (the T2I UI exposes no
        # choice). Surface an explicit conflicting request instead of silently
        # dropping it: the registry pair still governs the queued graph.
        if req.sampler and req.sampler != model_spec["sampler"]:
            logger.warning(
                "Krea 2 checkpoint %s is pinned to sampler %r; ignoring requested %r",
                unet_name,
                model_spec["sampler"],
                req.sampler,
            )
        if req.scheduler and req.scheduler != model_spec["scheduler"]:
            logger.warning(
                "Krea 2 checkpoint %s is pinned to scheduler %r; ignoring requested %r",
                unet_name,
                model_spec["scheduler"],
                req.scheduler,
            )
        seed = req.seed if req.seed >= 0 else random.randint(0, 2**63 - 1)
        width = (
            req.width
            or KREA2_RESOLUTIONS.get(req.aspect_ratio or "1:1", (1024, 1024))[0]
        )
        height = (
            req.height
            or KREA2_RESOLUTIONS.get(req.aspect_ratio or "1:1", (1024, 1024))[1]
        )
        steps = req.steps or model_spec["steps"]
        cfg = req.cfg if req.cfg is not None else model_spec["cfg"]

        # LoRA wiring: route the model through LoraLoaderModelOnly when a LoRA
        # is selected. The available Krea 2 LoRAs only carry diffusion_model
        # weights, so CLIP is left untouched (a full LoraLoader CLIP patch
        # caused VRAM exhaustion during text encode). Without a LoRA the graph
        # stays identical to the plain flow.
        loras = [
            lora for lora in (req.loras or [])[:1] if lora.name and lora.name != "None"
        ]
        model_source = ["1", 0]
        clip_source = ["2", 0]
        workflow: dict = {}

        if loras:
            lora = loras[0]
            # Resolve the user-facing (stem) name to the full relative path
            # ComfyUI lists (e.g. "krea2/KNP_000003000.safetensors").
            _, resolved_name = resolve_lora_path(lora.name)
            workflow["9"] = {
                "inputs": {
                    "lora_name": resolved_name or lora.name,
                    "strength_model": lora.strength,
                    "model": model_source,
                },
                "class_type": "LoraLoaderModelOnly",
            }
            model_source = ["9", 0]

        workflow.update(
            {
                "1": {
                    "inputs": {
                        "unet_name": unet_name,
                        "weight_dtype": "default",
                    },
                    "class_type": "UNETLoader",
                },
                "2": {
                    "inputs": {
                        "clip_name": "qwen3vl_4b_bf16.safetensors",
                        "type": "krea2",
                    },
                    "class_type": "CLIPLoader",
                },
                "3": {
                    "inputs": {"text": req.prompt, "clip": clip_source},
                    "class_type": "CLIPTextEncode",
                },
                "4": {
                    "inputs": {"width": width, "height": height, "batch_size": 1},
                    "class_type": "EmptyLatentImage",
                },
                "5": {
                    "inputs": {
                        "seed": seed,
                        "steps": steps,
                        "cfg": cfg,
                        "sampler_name": model_spec["sampler"],
                        "scheduler": model_spec["scheduler"],
                        "denoise": 1.0,
                        "model": model_source,
                        "positive": ["3", 0],
                        "negative": ["3", 0],  # Krea 2: distilled, no negative prompt
                        "latent_image": ["4", 0],
                    },
                    "class_type": "KSampler",
                },
                "6": {
                    "inputs": {"vae_name": "qwen_image_vae.safetensors"},
                    "class_type": "VAELoader",
                },
                "7": {
                    "inputs": {"samples": ["5", 0], "vae": ["6", 0]},
                    "class_type": "VAEDecode",
                },
                "8": {
                    "inputs": {"filename_prefix": "oelala_krea2", "images": ["7", 0]},
                    "class_type": "SaveImage",
                },
            }
        )

        return workflow

    def cost(self, req: GenerationRequest) -> int:
        width = req.width or 1024
        height = req.height or 1024
        if width * height > 1024 * 1024:
            return 2  # HD
        return 1

    async def execute(
        self,
        req: GenerationRequest,
        progress_callback: ProgressCallback = None,
    ) -> GenerationResult:
        if self._get_comfyui is None:
            raise RuntimeError("ComfyUI client not available")
        client = self._get_comfyui()

        workflow = self.build_workflow(req)
        prompt_id = await asyncio.to_thread(client.queue_prompt, workflow)

        if not prompt_id:
            raise RuntimeError("Failed to queue Krea 2 workflow to ComfyUI")

        unet_name, model_spec = _model_spec(req.checkpoint)
        return GenerationResult(
            prompt_id=prompt_id,
            status="queued_local",
            compute_target=ComputeTarget.LOCAL,
            credits_used=0,  # Router fills this in
            adapter_name=self.name,
            meta={
                "width": width if (width := req.width) else 1024,
                "height": req.height or 1024,
                "steps": req.steps or model_spec["steps"],
                "checkpoint": unet_name,
                "sampler": model_spec["sampler"],
                "scheduler": model_spec["scheduler"],
            },
        )

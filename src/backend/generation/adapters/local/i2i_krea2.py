"""
Krea 2 Turbo Local I2I adapter — image-to-image (edit mode) via local ComfyUI.

Krea 2 is a reference-guided edit model: the source image is encoded BOTH as
a vision conditioning (Qwen3-VL) and as a reference latent (VAE), and the
sampler runs a full denoise guided by those references. This is the official
ComfyUI template structure (image_krea2_turbo_int8_image_style_reference),
verified live on ai-kvm2 (2026-10-25, 86-89s cold at 1024x1024).

Pipeline (flat API workflow):
  UNETLoader(krea2_turbo_int8_convrot) -> [LoraLoaderModelOnly]
  -> ModelSamplingFlux(1.15, 0.5)
  CLIPLoader(type=krea2, qwen3vl_4b) + VAELoader(qwen_image_vae)
  -> TextEncodeQwenImageEditPlus(prompt, vae, image1..3)
  -> FluxKontextMultiReferenceLatentMethod(index_timestep_zero)
  -> SamplerCustomAdvanced (CFGGuider cfg 1.0, euler/simple, 8 steps)
  -> VAEDecode -> SaveImage.

Notes:
- NOT classic low-denoise img2img: the latent is re-generated from noise;
  composition guidance comes from the reference latents. "Replace/remove X"
  phrasing works; the source palette bleeds through strongly, so ask
  explicitly for palette/lighting changes when they are wanted.
- Up to 3 reference images (image1..image3 inputs of the encode node).
- Distilled model: CFG must stay ~1.0 (higher degrades output).
- LLM VRAM arbitrage is handled by ComfyUIClient.queue_prompt
  (guardian unload before queueing; the LLM auto-reloads on next use).
- LoRA: single slot via the core LoraLoaderModelOnly node, wired between
  the UNet loader and ModelSamplingFlux (model weights only).
"""

from __future__ import annotations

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
    LoraStackItem,
    MediaType,
    Operation,
)

try:  # Canonical package path (running as src.backend.app) …
    from src.backend.generation.lora_utils import resolve_lora_path
except ImportError:  # … or src/backend on sys.path (tests, service layout).
    from generation.lora_utils import resolve_lora_path

logger = logging.getLogger(__name__)

# Krea 2 native resolutions (1K–2K, 16:9/9:16 supported)
KREA2_I2I_RESOLUTIONS = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
    "2:3": (832, 1216),
    "3:2": (1216, 832),
}


# The official ComfyUI template ships this LoRA at strength 1.0 in the
# reference workflow: without it the reference latents produce blocky
# mosaic-style color patches; with it output is clean and prompt-adherent
# (verified live 2026-10-25). Auto-attached unless the user picks a LoRA.
DEFAULT_STYLE_LORA = "krea2/krea2_style_reference.safetensors"
DEFAULT_STYLE_LORA_STRENGTH = 1.0


class Krea2LocalI2IAdapter(GenerationAdapter):
    """
    Krea 2 Turbo image-to-image on local ComfyUI (reference-latent edit mode).

    Up to 3 reference images, one optional LoRA.
    """

    name = "krea2-local-i2i"
    model_family = "krea2"
    supported_ops = {Operation.TRANSFORM}
    input_types = {MediaType.IMAGE}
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
            aspect_ratios=list(KREA2_I2I_RESOLUTIONS.keys()),
            min_steps=4,
            max_steps=20,
            default_steps=8,
            default_cfg=1.0,
            supported_samplers=["euler"],
            supported_schedulers=["simple"],
            max_loras=1,
            supports_negative_prompt=False,
            max_input_images=3,
        )

    def build_workflow(self, req: GenerationRequest) -> dict:
        seed = req.seed if req.seed >= 0 else random.randint(0, 2**63 - 1)
        width = (
            req.width
            or KREA2_I2I_RESOLUTIONS.get(req.aspect_ratio or "1:1", (1024, 1024))[0]
        )
        height = (
            req.height
            or KREA2_I2I_RESOLUTIONS.get(req.aspect_ratio or "1:1", (1024, 1024))[1]
        )
        steps = req.steps or 8
        cfg = req.cfg or 1.0

        workflow: dict = {
            "1": {
                "inputs": {
                    "unet_name": "krea2_turbo_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "class_type": "UNETLoader",
            },
            "2": {
                "inputs": {
                    "max_shift": 1.15,
                    "base_shift": 0.5,
                    "width": width,
                    "height": height,
                    "model": ["1", 0],
                },
                "class_type": "ModelSamplingFlux",
            },
            "3": {
                "inputs": {
                    "clip_name": "qwen3vl_4b_bf16.safetensors",
                    "type": "krea2",
                    "device": "default",
                },
                "class_type": "CLIPLoader",
            },
            "4": {
                "inputs": {"vae_name": "qwen_image_vae.safetensors"},
                "class_type": "VAELoader",
            },
        }
        model_source = ["1", 0]

        # Single LoRA slot: the official style-reference LoRA is auto-attached
        # by default (clean reference adherence); an explicit user selection
        # replaces it. "None" from the UI = genuinely no LoRA.
        loras = [
            lora
            for lora in (req.loras or [])[:1]
            if lora.name and lora.name != "None"
        ]
        if not loras and not (req.loras or []):
            _, resolved_default = resolve_lora_path(DEFAULT_STYLE_LORA)
            if resolved_default:
                loras = [
                    LoraStackItem(
                        name=DEFAULT_STYLE_LORA,
                        strength=DEFAULT_STYLE_LORA_STRENGTH,
                    )
                ]
            else:
                logger.warning(
                    "⚠️ krea2 style-reference LoRA not found on disk — running without it "
                    "(mosaic-style artifacts likely)"
                )
        if loras:
            _, resolved_name = resolve_lora_path(loras[0].name)
            workflow["9"] = {
                "inputs": {
                    "lora_name": resolved_name or loras[0].name,
                    "strength_model": loras[0].strength,
                    "model": model_source,
                },
                "class_type": "LoraLoaderModelOnly",
            }
            model_source = ["9", 0]
            workflow["2"]["inputs"]["model"] = model_source

        # TextEncodeQwenImageEditPlus accepts up to 3 reference images; only
        # the supplied ones get a LoadImage node, the rest stay omitted.
        images = [img for img in req.input_images[:3] if img]
        encode_inputs: dict = {
            "clip": ["3", 0],
            "prompt": req.prompt,
            "vae": ["4", 0],
        }
        for idx, image in enumerate(images, start=1):
            node_id = str(5 + idx)
            workflow[node_id] = {
                "inputs": {"image": image, "upload": "image"},
                "class_type": "LoadImage",
            }
            encode_inputs[f"image{idx}"] = [node_id, 0]
        workflow["5"] = {
            "inputs": encode_inputs,
            "class_type": "TextEncodeQwenImageEditPlus",
        }

        workflow.update(
            {
                "10": {
                    "inputs": {
                        "conditioning": ["5", 0],
                        "reference_latents_method": "index_timestep_zero",
                    },
                    "class_type": "FluxKontextMultiReferenceLatentMethod",
                },
                "11": {
                    "inputs": {"conditioning": ["10", 0]},
                    "class_type": "ConditioningZeroOut",
                },
                "12": {
                    "inputs": {"noise_seed": seed},
                    "class_type": "RandomNoise",
                },
                "13": {
                    "inputs": {"sampler_name": "euler"},
                    "class_type": "KSamplerSelect",
                },
                "14": {
                    "inputs": {
                        "model": ["2", 0],
                        "scheduler": "simple",
                        "steps": steps,
                        "denoise": 1.0,
                    },
                    "class_type": "BasicScheduler",
                },
                "15": {
                    "inputs": {"width": width, "height": height, "batch_size": 1},
                    "class_type": "EmptyLatentImage",
                },
                "16": {
                    "inputs": {
                        "model": ["2", 0],
                        "positive": ["10", 0],
                        "negative": ["11", 0],
                        "cfg": cfg,
                    },
                    "class_type": "CFGGuider",
                },
                "17": {
                    "inputs": {
                        "noise": ["12", 0],
                        "guider": ["16", 0],
                        "sampler": ["13", 0],
                        "sigmas": ["14", 0],
                        "latent_image": ["15", 0],
                    },
                    "class_type": "SamplerCustomAdvanced",
                },
                "18": {
                    "inputs": {"samples": ["17", 0], "vae": ["4", 0]},
                    "class_type": "VAEDecode",
                },
                "19": {
                    "inputs": {
                        "filename_prefix": "oelala_krea2_i2i",
                        "images": ["18", 0],
                    },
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
        if not req.input_images:
            raise ValueError("Krea 2 i2i requires at least one input image")
        if self._get_comfyui is None:
            raise RuntimeError("ComfyUI client not available")
        client = self._get_comfyui()

        workflow = self.build_workflow(req)
        prompt_id = client.queue_prompt(workflow)

        if not prompt_id:
            raise RuntimeError("Failed to queue Krea 2 i2i workflow to ComfyUI")

        return GenerationResult(
            prompt_id=prompt_id,
            status="queued_local",
            compute_target=ComputeTarget.LOCAL,
            credits_used=0,  # Router fills this in
            adapter_name=self.name,
            meta={
                "width": req.width or 1024,
                "height": req.height or 1024,
                "steps": req.steps or 8,
                "num_reference_images": len([i for i in req.input_images[:3] if i]),
            },
        )

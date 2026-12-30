"""
MiniMax-H3 Cloud R2V adapter — reference-to-video (+audio) via RunPod.

Delegates workflow building to ComfyUIClient.build_cloud_minimax_h3_r2v_workflow().
Up to 3 reference videos (each with its soundtrack), 9 reference images and
3 standalone audio clips are sent as base64 to the worker; the REF2VA
checkpoint and the ref2v turbo LoRA are fetched on demand from the Comfy-Org
repack. Requires 80GB+ GPU.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

from ...adapter import GenerationAdapter, ProgressCallback
from ...h3_config import get_h3_config
from ...reference_inputs import (
    data_url_extension,
    normalize_minimax_h3_references,
)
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

REF_IMAGE_KEY_PREFIX = "r2v_ref_"
REF_VIDEO_KEY_PREFIX = "r2v_video_"
REF_AUDIO_KEY_PREFIX = "r2v_audio_"
GUIDE_IMAGE_KEY_PREFIX = "r2v_guide_first_frame"


def _guide_image_name(guide_image: str) -> str:
    """Deterministic workflow placeholder for an optional guide frame."""
    return f"{GUIDE_IMAGE_KEY_PREFIX}{data_url_extension(guide_image, '.png')}"


def _reference_filenames(
    images: list[str], videos: list[str], audios: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """Build unique workflow placeholders that keep the right file extension."""
    image_names = [
        f"{REF_IMAGE_KEY_PREFIX}{i}{data_url_extension(value, '.png')}"
        for i, value in enumerate(images)
    ]
    video_names = [
        f"{REF_VIDEO_KEY_PREFIX}{i}{data_url_extension(value, '.mp4')}"
        for i, value in enumerate(videos)
    ]
    audio_names = [
        f"{REF_AUDIO_KEY_PREFIX}{i}{data_url_extension(value, '.wav')}"
        for i, value in enumerate(audios)
    ]
    return image_names, video_names, audio_names


class MiniMaxH3CloudR2VAdapter(GenerationAdapter):
    """
    MiniMax-H3 REF2VA (full DiT ~33B; we run the ~21B pruned int8)
    Reference-to-Video on RunPod (80GB+ GPU).

    The source video conditions motion/camera/timing via its frames AND
    soundtrack; reference images and audio provide additional conditioning.
    Audio is generated conditioned on the reference soundtracks/audio.
    """

    name = "minimax-h3-cloud-r2v"
    model_family = "minimax_h3"
    supported_ops = {Operation.GENERATE}
    input_types = {MediaType.VIDEO}
    output_type = MediaType.VIDEO
    compute = ComputeTarget.CLOUD
    lora_format = LoraFormat.SINGLE_STAGE

    def __init__(
        self,
        submit_to_runpod_fn: Any = None,
        comfyui_client_fn: Any = None,
    ) -> None:
        self._submit_to_runpod = submit_to_runpod_fn
        self._get_comfyui = comfyui_client_fn

    def constraints(self) -> AdapterConstraints:
        cfg = get_h3_config()
        return AdapterConstraints(
            max_width=1920,  # 2K via the official MP selector (2.0 MP @16:9 → 1920×1088)
            max_height=1920,
            min_width=256,
            min_height=256,
            max_frames=cfg.max_grid_frames,
            resolution_step=32,
            resolution_presets=[],  # H3 sizes are set via megapixels, not named presets
            aspect_ratios=[
                "9:16",
                "16:9",
                "1:1",
                "4:3",
                "3:4",
                "3:2",
                "2:3",
                "21:9",
                "9:21",
            ],
            min_steps=8,
            max_steps=50,
            default_steps=20,
            default_cfg=1.0,
            max_loras=5,
            supports_lightning=False,
            supports_negative_prompt=False,  # MiniMax-H3 has no negative prompt
            max_input_images=cfg.max_reference_images,
            max_input_videos=cfg.max_reference_videos,
            max_input_audios=cfg.max_reference_audios,
            max_total_inputs=cfg.max_reference_total,
            max_total_input_bytes=cfg.max_reference_total_bytes,
            supports_reference_lists=True,
            requires_visual_reference=True,
            allowed_fps=[cfg.fps],
        )

    def build_workflow(self, req: GenerationRequest) -> dict:
        if self._get_comfyui is None:
            raise RuntimeError("ComfyUI client not available")
        comfyui = self._get_comfyui()
        cfg = get_h3_config()

        lora_dicts = (
            [lr.model_dump(exclude_none=True) for lr in req.loras]
            if req.loras
            else None
        )

        images, videos, audios = normalize_minimax_h3_references(req)
        ref_image_names, video_names, audio_names = _reference_filenames(
            images, videos, audios
        )
        guide_image_name = (
            _guide_image_name(req.guide_image) if req.guide_image else ""
        )

        return comfyui.build_cloud_minimax_h3_r2v_workflow(
            prompt=req.prompt,
            ref_image_names=ref_image_names,
            width=req.width or 1344,
            height=req.height or 768,
            num_frames=cfg.snap_frames(req.frames or cfg.min_frames),
            fps=req.fps or cfg.fps,
            seed=req.seed,
            steps=req.steps or 20,
            aspect_ratio=req.aspect_ratio or "16:9",
            megapixels=req.megapixels,
            lora_configs=lora_dicts,
            quality_mode=req.quality_mode or "full",
            model_variant=req.model_variant or "official",
            video_names=video_names,
            audio_names=audio_names,
            frame_step=cfg.frame_step,
            frame_offset=cfg.frame_offset,
            guide_image_name=guide_image_name,
        )

    def cost(self, req: GenerationRequest) -> int:
        """MiniMax-H3 R2V cost — same credit formula as H3 I2V."""
        cfg = get_h3_config()
        return cfg.credits_for_frames("cloud", req.frames or cfg.min_frames)

    async def execute(
        self,
        req: GenerationRequest,
        progress_callback: ProgressCallback = None,
    ) -> GenerationResult:
        prompt_id = str(uuid.uuid4())
        endpoint_id = os.getenv("RUNPOD_MINIMAX_H3_ENDPOINT_ID")
        cfg = get_h3_config()

        if not endpoint_id:
            raise RuntimeError(
                "MiniMax-H3 R2V requires RUNPOD_MINIMAX_H3_ENDPOINT_ID to be configured"
            )

        submit_fn = self._submit_to_runpod
        if submit_fn is None:
            try:
                from app import _submit_to_runpod

                submit_fn = _submit_to_runpod
            except ImportError:
                raise RuntimeError(
                    "_submit_to_runpod not available — pass it via constructor"
                )

        images, videos, audios = normalize_minimax_h3_references(req)
        ref_image_names, video_names, audio_names = _reference_filenames(
            images, videos, audios
        )
        guide_image_name = (
            _guide_image_name(req.guide_image) if req.guide_image else ""
        )

        workflow = self.build_workflow(req)
        if not workflow:
            raise RuntimeError("Failed to build MiniMax-H3 R2V cloud workflow")

        # The worker saves these under the exact keys they are sent with and
        # string-replaces the placeholder names in the workflow JSON.
        input_images_b64 = dict(zip(ref_image_names, images, strict=True))
        input_videos_b64 = dict(zip(video_names, videos, strict=True))
        input_audios_b64 = dict(zip(audio_names, audios, strict=True))
        if req.guide_image:
            # The worker saves every images entry under its exact key, so the
            # guide is passed alongside the references without counting as one.
            input_images_b64[guide_image_name] = req.guide_image

        lora_dicts = (
            [lr.model_dump(exclude_none=True) for lr in req.loras] if req.loras else []
        )

        from ... import lora_utils
        from ...lora_utils import sanitize_lora_configs_for_single_stage

        lora_dicts = sanitize_lora_configs_for_single_stage(lora_dicts)
        cloud_lora_downloads = (
            lora_utils.build_lora_download_list(lora_dicts) if lora_dicts else []
        )

        job_info = {
            "user_id": req.user_id or "adapter",
            "prompt": req.prompt[:100],
            "job_type": "minimax_h3_r2v",
            "model": "minimax_h3",
            "num_frames": cfg.snap_frames(req.frames or cfg.min_frames),
            "steps": req.steps or 20,
            "cfg": req.cfg or 1.0,
            "fps": req.fps or cfg.fps,
            "seed": req.seed,
            "compute_target": "cloud",
        }

        result = await submit_fn(
            workflow=workflow,
            user_id=req.user_id or "adapter",
            prompt_id=prompt_id,
            job_info=job_info,
            images=input_images_b64 or None,
            videos=input_videos_b64 or None,
            audios=input_audios_b64 or None,
            lora_downloads=cloud_lora_downloads if cloud_lora_downloads else None,
            prompt_full=req.prompt,
            endpoint_id=endpoint_id,
        )

        return GenerationResult(
            prompt_id=result.get("prompt_id", prompt_id),
            status="queued_cloud",
            compute_target=ComputeTarget.CLOUD,
            credits_used=0,  # Router fills this in
            runpod_job_id=result.get("runpod_job_id"),
            adapter_name=self.name,
            meta=result,
        )

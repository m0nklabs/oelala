"""
MiniMax-H3 Local R2V adapter — reference-to-video (+audio) via a remote ComfyUI node.

Runs the MiniMax-H3 REF2VA workflow on the enabled 'comfyui' compute backend
that declares the minimax_h3 model family (e.g. the Windows PC), separate from
the default ai-kvm2 ComfyUI. Up to 3 reference videos (frames + soundtracks),
9 reference images and 3 standalone audio clips condition generation; the
prompt describes how to combine them — the canonical use is character swap
("Subject 1 from the video is replaced by the person in Picture 1") while
camera, framing and timing are preserved. Because it targets a different
server, this adapter uploads all reference media itself
(handles_own_image_upload=True) and the router skips its default pre-upload.
"""

from __future__ import annotations
import asyncio

import base64
import logging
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


class MiniMaxH3LocalR2VAdapter(GenerationAdapter):
    """
    MiniMax-H3 REF2VA (~21B pruned int8) Reference-to-Video on the Windows PC ComfyUI.

    Separate checkpoint from FL2VA (minimax_h3_ref2va_pruned_int8_convrot):
    reference videos condition motion/camera/timing, reference images carry the
    identities to insert, and standalone audio supplies extra sound
    conditioning. 24 fps, 17k+5 frame grid.
    """

    name = "minimax-h3-local-r2v"
    model_family = "minimax_h3"
    supported_ops = {Operation.GENERATE}
    input_types = {MediaType.VIDEO}
    output_type = MediaType.VIDEO
    compute = ComputeTarget.LOCAL
    lora_format = LoraFormat.SINGLE_STAGE
    handles_own_image_upload = True

    def __init__(self, comfyui_client_fn: Any = None) -> None:
        self._get_comfyui = comfyui_client_fn

    def constraints(self) -> AdapterConstraints:
        cfg = get_h3_config()
        return AdapterConstraints(
            max_width=1920,
            max_height=1920,
            min_width=256,
            min_height=256,
            max_frames=cfg.max_grid_frames,
            resolution_step=32,
            resolution_presets=[],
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
            supports_negative_prompt=False,
            max_input_images=cfg.max_reference_images,
            max_input_videos=cfg.max_reference_videos,
            max_input_audios=cfg.max_reference_audios,
            max_total_inputs=cfg.max_reference_total,
            max_total_input_bytes=cfg.max_reference_total_bytes,
            supports_reference_lists=True,
            requires_visual_reference=True,
            allowed_fps=[cfg.fps],
        )

    @staticmethod
    def _decode_b64(value: str) -> bytes:
        """Decode a base64 (or data-URI) media string into raw bytes."""
        raw = value
        if raw.startswith("data:"):
            raw = raw.split(",", 1)[-1]
        raw = "".join(raw.split())
        missing = (-len(raw)) % 4
        if missing:
            raw = raw + ("=" * missing)
        return base64.b64decode(raw)

    def build_workflow(
        self,
        req: GenerationRequest,
        video_names: list[str] | None = None,
        ref_image_names: list[str] | None = None,
        audio_names: list[str] | None = None,
        guide_image_name: str = "",
    ) -> dict:
        """Build the local MiniMax-H3 R2V ComfyUI workflow.

        The name lists are the filenames the reference media was uploaded as on
        the target server. Placeholders keep workflow-only callers working.
        """
        if self._get_comfyui is None:
            raise RuntimeError("ComfyUI client not available")
        comfyui = self._get_comfyui()
        cfg = get_h3_config()
        lora_configs = (
            [lr.model_dump(exclude_none=True) for lr in req.loras]
            if req.loras
            else None
        )
        if req.guide_image and not guide_image_name:
            guide_image_name = (
                "r2v_guide_first_frame"
                f"{data_url_extension(req.guide_image, '.png')}"
            )
        return comfyui.build_local_minimax_h3_r2v_workflow(
            prompt=req.prompt,
            video_names=video_names or [],
            ref_image_names=ref_image_names or [],
            audio_names=audio_names or [],
            num_frames=cfg.snap_frames(req.frames or cfg.min_frames),
            fps=req.fps or cfg.fps,
            seed=req.seed,
            steps=req.steps or 20,
            aspect_ratio=req.aspect_ratio or "16:9",
            megapixels=req.megapixels,
            lora_configs=lora_configs,
            quality_mode=req.quality_mode or "full",
            frame_step=cfg.frame_step,
            frame_offset=cfg.frame_offset,
            guide_image_name=guide_image_name,
        )

    def cost(self, req: GenerationRequest) -> int:
        cfg = get_h3_config()
        return cfg.credits_for_frames("local", req.frames or cfg.min_frames)

    async def execute(
        self,
        req: GenerationRequest,
        progress_callback: ProgressCallback = None,
    ) -> GenerationResult:
        if self._get_comfyui is None:
            raise RuntimeError("ComfyUI client not available")
        client = self._get_comfyui()
        if client is None:
            raise RuntimeError("No enabled local ComfyUI backend for minimax_h3")
        cfg = get_h3_config()

        images, videos, audios = normalize_minimax_h3_references(req)

        # Windows ComfyUI is lazy-started behind the caretaker wake proxy: the
        # first request may wait ~2 minutes for the cold boot, so give the
        # preflight a generous timeout (connection-refused still fails fast).
        # All blocking client calls run in a thread: they must not freeze the
        # backend's async event loop while the wake proxy cold-starts ComfyUI.
        if not await asyncio.to_thread(client.is_available, timeout=300):
            raise RuntimeError(
                f"ComfyUI backend at {client.host}:{client.port} is not reachable — "
                "is the configured compute backend running on that machine?"
            )

        # Upload all reference media to the resolved server (router pre-upload
        # skipped via handles_own_image_upload).
        #
        # The filenames carry a per-request id: ComfyUI's /upload/image is
        # called with overwrite=true, so fixed names let a second request
        # replace the media of a workflow that is still queued — that job then
        # renders somebody else's video. One id per request keeps them apart.
        upload_id = uuid.uuid4().hex[:12]
        video_names: list[str] = []
        for idx, video_b64 in enumerate(videos):
            ext = data_url_extension(video_b64, ".mp4")
            try:
                video_bytes = self._decode_b64(video_b64)
                uploaded = await asyncio.to_thread(
                    client.upload_video_from_bytes,
                    video_bytes,
                    filename=f"v2_minimax_r2v_video_{upload_id}_{idx}{ext}",
                )
            except Exception as e:
                logger.exception(f"❌ Failed to upload R2V reference video {idx}")
                raise RuntimeError(f"Failed to upload R2V reference video {idx}: {e}")
            if not uploaded:
                raise RuntimeError(f"ComfyUI video upload failed for ref {idx}")
            video_names.append(uploaded)

        ref_image_names: list[str] = []
        for idx, img_b64 in enumerate(images):
            ext = data_url_extension(img_b64, ".png")
            try:
                img_bytes = self._decode_b64(img_b64)
                uploaded = await asyncio.to_thread(
                    client.upload_image_from_bytes,
                    img_bytes,
                    filename=f"v2_minimax_r2v_image_{upload_id}_{idx}{ext}",
                )
            except Exception as e:
                logger.exception(f"❌ Failed to upload R2V reference image {idx}")
                raise RuntimeError(f"Failed to upload R2V reference image {idx}: {e}")
            if not uploaded:
                raise RuntimeError(f"ComfyUI image upload failed for ref {idx}")
            ref_image_names.append(uploaded)

        audio_names: list[str] = []
        for idx, audio_b64 in enumerate(audios):
            ext = data_url_extension(audio_b64, ".wav")
            try:
                audio_bytes = self._decode_b64(audio_b64)
                uploaded = await asyncio.to_thread(
                    client.upload_audio_from_bytes,
                    audio_bytes,
                    filename=f"v2_minimax_r2v_audio_{upload_id}_{idx}{ext}",
                )
            except Exception as e:
                logger.exception(f"❌ Failed to upload R2V reference audio {idx}")
                raise RuntimeError(f"Failed to upload R2V reference audio {idx}: {e}")
            if not uploaded:
                raise RuntimeError(f"ComfyUI audio upload failed for ref {idx}")
            audio_names.append(uploaded)

        guide_image_name = ""
        if req.guide_image:
            ext = data_url_extension(req.guide_image, ".png")
            try:
                guide_bytes = self._decode_b64(req.guide_image)
                uploaded = await asyncio.to_thread(
                    client.upload_image_from_bytes,
                    guide_bytes,
                    filename=f"v2_minimax_r2v_guide_{upload_id}{ext}",
                )
            except Exception as e:
                logger.exception("❌ Failed to upload R2V guide image")
                raise RuntimeError(f"Failed to upload R2V guide image: {e}")
            if not uploaded:
                raise RuntimeError("ComfyUI image upload failed for R2V guide image")
            guide_image_name = uploaded

        workflow = self.build_workflow(
            req,
            video_names=video_names,
            ref_image_names=ref_image_names,
            audio_names=audio_names,
            guide_image_name=guide_image_name,
        )
        if not workflow:
            raise RuntimeError("Failed to build MiniMax-H3 local R2V workflow")

        prompt_id = await asyncio.to_thread(client.queue_prompt, workflow)
        if not prompt_id:
            raise RuntimeError("Failed to queue MiniMax-H3 local R2V to ComfyUI")

        return GenerationResult(
            prompt_id=prompt_id,
            status="queued_local",
            compute_target=ComputeTarget.LOCAL,
            credits_used=0,
            adapter_name=self.name,
            meta={
                "frames": cfg.snap_frames(req.frames or cfg.min_frames),
                "fps": req.fps or cfg.fps,
                "videos": video_names,
                "video": video_names[0] if video_names else None,
                "ref_images": ref_image_names,
                "audios": audio_names,
                "guide_image": guide_image_name or None,
                "server": f"{client.host}:{client.port}",
            },
        )

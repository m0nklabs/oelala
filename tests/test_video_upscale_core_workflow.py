"""Regression tests for issue #486: local video upscale uses core ComfyUI nodes.

The adapter previously queued a VideoHelperSuite workflow (VHS_LoadVideo /
VHS_VideoCombine), which local ComfyUI 0.47 (git 237920dc) does not install,
so the default /v2/generate video-upscale path failed at prompt validation.
The graph is now built from core nodes only:
LoadVideo -> GetVideoComponents -> ImageUpscaleWithModel (after
UpscaleModelLoader) -> CreateVideo -> SaveVideo.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

from generation.adapters.local.upscale_video import (  # noqa: E402
    DEFAULT_UPSCALE_MODEL,
    UPSCALE_CREDITS,
    UPSCALE_MODELS,
    VideoUpscaleAdapter,
)
from generation.types import GenerationRequest, MediaType, Operation  # noqa: E402

CORE_NODE_TYPES = {
    "LoadVideo",
    "GetVideoComponents",
    "UpscaleModelLoader",
    "ImageUpscaleWithModel",
    "CreateVideo",
    "SaveVideo",
}


def _req(**kwargs) -> GenerationRequest:
    defaults = {
        "operation": Operation.UPSCALE,
        "target_type": MediaType.VIDEO,
        "input_video": "clip.mp4",
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _nodes_by_type(workflow: dict) -> dict:
    return {node["class_type"]: node for node in workflow.values()}


def test_workflow_uses_only_core_video_nodes():
    workflow = VideoUpscaleAdapter().build_workflow(_req(upscale_preset="balanced"))

    assert set(workflow) == {"1", "2", "3", "4", "5", "6"}
    assert all(node_id.isdigit() for node_id in workflow)

    class_types = {node["class_type"] for node in workflow.values()}
    assert class_types == CORE_NODE_TYPES
    assert not any("VHS" in class_type for class_type in class_types)


def test_workflow_wires_upscale_fps_and_audio():
    workflow = VideoUpscaleAdapter().build_workflow(_req(upscale_preset="balanced"))
    nodes = _nodes_by_type(workflow)

    assert nodes["LoadVideo"]["inputs"] == {"file": "clip.mp4"}
    assert nodes["GetVideoComponents"]["inputs"] == {"video": ["1", 0]}
    assert nodes["UpscaleModelLoader"]["inputs"] == {
        "model_name": "RealESRGAN_x4plus.pth"
    }
    assert nodes["ImageUpscaleWithModel"]["inputs"] == {
        "upscale_model": ["3", 0],
        "image": ["2", 0],
    }
    # GetVideoComponents outputs: 0 images, 1 audio, 2 fps.
    assert nodes["CreateVideo"]["inputs"] == {
        "images": ["4", 0],
        "fps": ["2", 2],
        "audio": ["2", 1],
    }

    save_inputs = nodes["SaveVideo"]["inputs"]
    assert save_inputs["video"] == ["5", 0]
    assert save_inputs["format"] == "mp4"
    # ComfyUI V3 dynamic combo inputs are addressed by dotted keys in API
    # prompts; together they expand to {"format": "mp4", "codec":
    # {"codec": "h264", "encoding": {"encoding": "re-encode", "crf": 19}}}.
    assert save_inputs["format.codec"] == "h264"
    assert save_inputs["format.codec.encoding"] == "re-encode"
    assert save_inputs["format.codec.encoding.crf"] == 19
    assert re.fullmatch(r"upscaled_[0-9a-f]{8}", save_inputs["filename_prefix"])


def test_savevideo_prefix_is_unique_per_request():
    adapter = VideoUpscaleAdapter()
    prefix_a = _nodes_by_type(adapter.build_workflow(_req()))["SaveVideo"]["inputs"][
        "filename_prefix"
    ]
    prefix_b = _nodes_by_type(adapter.build_workflow(_req()))["SaveVideo"]["inputs"][
        "filename_prefix"
    ]

    assert prefix_a != prefix_b


def test_presets_keep_credits_and_use_installed_model_filename():
    adapter = VideoUpscaleAdapter()

    # Local ComfyUI/models/upscale_models has RealESRGAN_x4plus.pth (not the
    # old lowercase/hyphen typo that made UpscaleModelLoader fail validation).
    assert UPSCALE_MODELS["realesrgan"] == "RealESRGAN_x4plus.pth"
    assert DEFAULT_UPSCALE_MODEL == "RealESRGAN_x4plus.pth"
    # The quality/SeedVR2 preset was removed in issue #490, so no SeedVR2
    # model or credit mapping may remain.
    assert "seedvr2" not in UPSCALE_MODELS
    assert "seedvr2" not in UPSCALE_CREDITS

    balanced = adapter.build_workflow(_req(upscale_preset="balanced"))
    assert (
        _nodes_by_type(balanced)["UpscaleModelLoader"]["inputs"]["model_name"]
        == "RealESRGAN_x4plus.pth"
    )
    # fast/lanczos has no Lanczos core node and falls back to RealESRGAN, as
    # the old VHS workflow did.
    fast = adapter.build_workflow(_req(upscale_preset="fast"))
    assert (
        _nodes_by_type(fast)["UpscaleModelLoader"]["inputs"]["model_name"]
        == "RealESRGAN_x4plus.pth"
    )

    assert adapter.cost(_req(upscale_preset="fast")) == 2
    assert adapter.cost(_req(upscale_preset="balanced")) == 5


def test_removed_quality_preset_falls_back_to_default_pipeline():
    adapter = VideoUpscaleAdapter()
    req = _req(upscale_preset="quality")

    assert adapter._resolve_model(req) == "lanczos"
    assert adapter.cost(req) == 2
    workflow = adapter.build_workflow(req)
    assert {node["class_type"] for node in workflow.values()} == CORE_NODE_TYPES
    assert (
        _nodes_by_type(workflow)["UpscaleModelLoader"]["inputs"]["model_name"]
        == "RealESRGAN_x4plus.pth"
    )


def test_upscale_models_endpoint_does_not_advertise_quality():
    from fastapi.testclient import TestClient

    from app import app

    response = TestClient(app).get("/upscale/models")

    assert response.status_code == 200
    assert set(response.json()["presets"]) == {"fast", "balanced"}


@pytest.mark.asyncio
async def test_execute_queues_workflow_and_keeps_meta():
    client = MagicMock()
    client.queue_prompt.return_value = "prompt-486"
    adapter = VideoUpscaleAdapter(comfyui_client_fn=lambda: client)

    result = await adapter.execute(_req(upscale_preset="balanced", upscale_scale=2.0))

    assert result.prompt_id == "prompt-486"
    assert result.status == "queued_local"
    assert result.adapter_name == "local-upscale-video"
    assert result.meta == {"model": "realesrgan", "scale": 2.0}
    client.queue_prompt.assert_called_once()
    workflow_arg = client.queue_prompt.call_args.args[0]
    assert {node["class_type"] for node in workflow_arg.values()} == CORE_NODE_TYPES
    assert client.queue_prompt.call_args.kwargs == {"raise_on_error": True}


@pytest.mark.asyncio
async def test_execute_surfaces_queue_rejection_details():
    client = MagicMock()
    client.queue_prompt.side_effect = RuntimeError(
        "ComfyUI rejected the workflow: HTTP 400: "
        "prompt_outputs_failed_validation: Prompt outputs failed validation; "
        "node #1 (VHS_LoadVideo): missing_node_type: Node 'VHS_LoadVideo' not "
        "found. [Node ID '#1']"
    )
    adapter = VideoUpscaleAdapter(comfyui_client_fn=lambda: client)

    with pytest.raises(RuntimeError) as exc_info:
        await adapter.execute(_req(upscale_preset="balanced"))

    message = str(exc_info.value)
    assert message.startswith("Failed to queue video upscale workflow:")
    assert "missing_node_type" in message
    assert "VHS_LoadVideo" in message


@pytest.mark.asyncio
async def test_execute_raises_when_client_returns_no_prompt_id():
    client = MagicMock()
    client.queue_prompt.return_value = None
    adapter = VideoUpscaleAdapter(comfyui_client_fn=lambda: client)

    with pytest.raises(RuntimeError, match="Failed to queue video upscale workflow"):
        await adapter.execute(_req(upscale_preset="balanced"))


@pytest.mark.asyncio
async def test_execute_stale_quality_preset_queues_core_workflow():
    client = MagicMock()
    client.queue_prompt.return_value = "prompt-490"
    adapter = VideoUpscaleAdapter(comfyui_client_fn=lambda: client)

    result = await adapter.execute(_req(upscale_preset="quality"))

    assert result.prompt_id == "prompt-490"
    assert result.meta == {"model": "lanczos", "scale": 4.0}
    client.queue_prompt.assert_called_once()
    workflow_arg = client.queue_prompt.call_args.args[0]
    assert {node["class_type"] for node in workflow_arg.values()} == CORE_NODE_TYPES


@pytest.mark.asyncio
async def test_execute_requires_input_video():
    adapter = VideoUpscaleAdapter(comfyui_client_fn=MagicMock)

    with pytest.raises(ValueError, match="requires an input video"):
        await adapter.execute(_req(input_video=None))

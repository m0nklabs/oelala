"""MiniMax-H3 reference-to-video inputs: limits, workflow wiring and adapters."""

import os
import sys
import base64
from types import SimpleNamespace

import pytest
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))

from comfyui_client import ComfyUIClient  # noqa: E402
from generation.adapters.cloud.minimax_h3_r2v import (  # noqa: E402
    MiniMaxH3CloudR2VAdapter,
)
from generation.adapters.local.minimax_h3_r2v import (  # noqa: E402
    MiniMaxH3LocalR2VAdapter,
)
from generation.reference_inputs import (  # noqa: E402
    data_url_extension,
    normalize_minimax_h3_references,
)
from generation.registry import AdapterRegistry  # noqa: E402
from generation.router import GenerationRouter  # noqa: E402
from generation.types import (  # noqa: E402
    GenerationRequest,
    MediaType,
    Operation,
)


def _req(**kwargs) -> GenerationRequest:
    values = {
        "operation": Operation.GENERATE,
        "target_type": MediaType.VIDEO,
        "prompt": "Use <Picture 1> and <Video 1>",
        "frames": 124,
    }
    values.update(kwargs)
    return GenerationRequest(**values)


def _image(index: int) -> str:
    payload = base64.b64encode(f"image-{index}".encode()).decode()
    return f"data:image/png;base64,{payload}"


def _video(index: int, mime: str = "video/mp4") -> str:
    payload = base64.b64encode(f"video-{index}".encode()).decode()
    return f"data:{mime};base64,{payload}"


def _audio(index: int, mime: str = "audio/wav") -> str:
    payload = base64.b64encode(f"audio-{index}".encode()).decode()
    return f"data:{mime};base64,{payload}"


def _conditioning_node(workflow: dict) -> dict:
    return next(
        node
        for node in workflow.values()
        if node["class_type"] == "MiniMaxH3ReferenceToVideo"
    )


def test_reference_limits_enforce_per_type_and_total():
    images = [_image(i) for i in range(9)]
    videos = [_video(i) for i in range(3)]
    audios = [_audio(i) for i in range(3)]

    # Each category maximum fits, but all three maxima together (15) exceed
    # the combined maximum of 12 files.
    with pytest.raises(ValueError, match="12 reference files in total"):
        normalize_minimax_h3_references(
            _req(
                input_images=images,
                input_videos=videos,
                input_audios=audios,
            )
        )

    # 9 images + 3 videos = 12 is allowed.
    ok_images, ok_videos, ok_audios = normalize_minimax_h3_references(
        _req(input_images=images, input_videos=videos)
    )
    assert (len(ok_images), len(ok_videos), len(ok_audios)) == (9, 3, 0)

    # Maximum combined selection: 6 images + 3 videos + 3 audio = 12.
    ok_images, ok_videos, ok_audios = normalize_minimax_h3_references(
        _req(
            input_images=images[:6],
            input_videos=videos,
            input_audios=audios,
        )
    )
    assert (len(ok_images), len(ok_videos), len(ok_audios)) == (6, 3, 3)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (
            {"input_images": [_image(i) for i in range(10)]},
            "at most 9 reference images",
        ),
        (
            {
                "input_images": [_image(0)],
                "input_videos": [_video(i) for i in range(4)],
            },
            "at most 3 reference videos",
        ),
        (
            {
                "input_images": [_image(0)],
                "input_audios": [_audio(i) for i in range(4)],
            },
            "at most 3 reference audio",
        ),
        ({"input_audios": [_audio(0)]}, "at least one reference image or video"),
        ({}, "at least one reference image or video"),
    ],
)
def test_reference_limits_reject_invalid_sets(kwargs, message):
    with pytest.raises(ValueError, match=message):
        normalize_minimax_h3_references(_req(**kwargs))


def test_legacy_single_fields_merge_without_duplicating():
    video = _video(0)
    audio = _audio(0)
    images, videos, audios = normalize_minimax_h3_references(
        _req(
            input_video=video,
            input_videos=[video],
            input_audio=audio,
            input_audios=[audio],
            input_images=[_image(0)],
        )
    )
    assert videos == [video]
    assert audios == [audio]


def test_data_url_extension_uses_mime_and_fallback():
    assert data_url_extension("data:image/jpeg;base64,abc", ".png") == ".jpg"
    assert data_url_extension("data:video/quicktime;base64,abc", ".mp4") == ".mov"
    assert data_url_extension("data:audio/mpeg;base64,abc", ".wav") == ".mp3"
    assert data_url_extension("rawbase64", ".wav") == ".wav"
    assert data_url_extension("data:image/png", ".png") == ".png"


def test_builder_wires_all_reference_types():
    client = ComfyUIClient()
    workflow = client.build_cloud_minimax_h3_r2v_workflow(
        prompt="Combine <Picture 1>, <Video 1>, <Video 2> and <Audio 1>",
        video_names=["v0.mp4", "v1.webm"],
        ref_image_names=["i0.png", "i1.jpg"],
        audio_names=["a0.wav", "a1.mp3"],
    )
    conditioning = _conditioning_node(workflow)
    inputs = conditioning["inputs"]
    assert inputs["ref_videos.ref_video_0"] == ["41", 0]
    assert inputs["ref_videos.ref_video_1"] == ["43", 0]
    assert inputs["ref_video_audios.ref_video_audio_0"] == ["41", 1]
    assert inputs["ref_video_audios.ref_video_audio_1"] == ["43", 1]
    assert inputs["ref_images.ref_image_0"] == ["44", 0]
    assert inputs["ref_images.ref_image_1"] == ["45", 0]
    assert inputs["ref_audios.ref_audio_0"] == ["46", 0]
    assert inputs["ref_audios.ref_audio_1"] == ["47", 0]
    assert workflow["40"] == {"class_type": "LoadVideo", "inputs": {"file": "v0.mp4"}}
    assert workflow["42"] == {"class_type": "LoadVideo", "inputs": {"file": "v1.webm"}}
    assert workflow["41"]["class_type"] == "GetVideoComponents"
    assert workflow["43"]["class_type"] == "GetVideoComponents"
    assert workflow["44"] == {"class_type": "LoadImage", "inputs": {"image": "i0.png"}}
    assert workflow["46"] == {"class_type": "LoadAudio", "inputs": {"audio": "a0.wav"}}
    # Every node in the loader range must be one of the expected reference
    # loaders; a core node spilling into >= 40 would fail this check.
    loader_ids = {int(node_id) for node_id in workflow if int(node_id) >= 40}
    assert loader_ids == set(range(40, 48))


def test_builder_guide_image_adds_add_guide_and_keeps_references():
    client = ComfyUIClient()
    workflow = client.build_cloud_minimax_h3_r2v_workflow(
        prompt="Continue from the previous frame",
        ref_image_names=["i0.png", "i1.jpg"],
        audio_names=["a0.wav"],
        lora_configs=[{"name": "turbo.safetensors", "strength": 1.0}],
        quality_mode="draft",
        guide_image_name="r2v_guide_first_frame.png",
    )
    guide_loaders = [
        (node_id, node)
        for node_id, node in workflow.items()
        if node["class_type"] == "LoadImage"
        and node["inputs"].get("image") == "r2v_guide_first_frame.png"
    ]
    assert len(guide_loaders) == 1
    guide_loader_id, _guide_loader = guide_loaders[0]
    assert int(guide_loader_id) >= 40

    add_guides = [
        (node_id, node)
        for node_id, node in workflow.items()
        if node["class_type"] == "MiniMaxH3AddGuide"
    ]
    assert len(add_guides) == 1
    add_guide_id, add_guide = add_guides[0]
    assert int(add_guide_id) == max(int(key) for key in workflow)
    assert add_guide["inputs"] == {
        "positive": ["5", 0],
        "vae": ["3", 0],
        "latent": ["5", 1],
        "image": [guide_loader_id, 0],
        "frame_idx": 0,
    }
    assert workflow["6"]["inputs"]["conditioning"] == [add_guide_id, 0]
    # Sampler keeps sampling from the original AV latent.
    assert workflow["10"]["inputs"]["latent_image"] == ["5", 1]

    # Reference conditioning stays wired into the R2V node.
    conditioning = _conditioning_node(workflow)
    assert conditioning["inputs"]["ref_images.ref_image_0"] == ["40", 0]
    assert conditioning["inputs"]["ref_images.ref_image_1"] == ["41", 0]
    assert conditioning["inputs"]["ref_audios.ref_audio_0"] == ["42", 0]
    # Every node id is unique by construction, and the guide loader occupies
    # the next free slot after the reference loaders.
    assert int(guide_loader_id) == 43


def test_builder_without_guide_leaves_conditioning_unchanged():
    client = ComfyUIClient()
    workflow = client.build_cloud_minimax_h3_r2v_workflow(
        prompt="No guide",
        ref_image_names=["i0.png"],
    )
    assert not any(
        node["class_type"] == "MiniMaxH3AddGuide" for node in workflow.values()
    )
    assert workflow["6"]["inputs"]["conditioning"] == ["5", 0]
    assert workflow["10"]["inputs"]["latent_image"] == ["5", 1]


def test_local_r2v_builder_forwards_guide_image_name(monkeypatch):
    client = ComfyUIClient()
    captured = {}

    def fake_build(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(client, "build_cloud_minimax_h3_r2v_workflow", fake_build)
    assert client.build_local_minimax_h3_r2v_workflow(
        prompt="guide",
        ref_image_names=["i0.png"],
        guide_image_name="r2v_guide_first_frame.png",
    ) == {"ok": True}
    assert captured["guide_image_name"] == "r2v_guide_first_frame.png"


def test_local_r2v_builder_with_guide_wires_add_guide_node():
    client = ComfyUIClient()
    workflow = client.build_local_minimax_h3_r2v_workflow(
        prompt="guide",
        ref_image_names=["i0.png"],
        guide_image_name="r2v_guide_first_frame.png",
    )
    assert any(
        node["class_type"] == "MiniMaxH3AddGuide" for node in workflow.values()
    )
    assert workflow["6"]["inputs"]["conditioning"][0] != "5"
    assert workflow["10"]["inputs"]["latent_image"] == ["5", 1]


def test_builder_allows_images_only_and_legacy_video_name():
    client = ComfyUIClient()
    workflow = client.build_cloud_minimax_h3_r2v_workflow(
        prompt="image references only",
        ref_image_names=["one.png", "two.png"],
    )
    conditioning = _conditioning_node(workflow)
    inputs = conditioning["inputs"]
    assert "ref_videos.ref_video_0" not in inputs
    assert "ref_audios.ref_audio_0" not in inputs
    assert inputs["ref_images.ref_image_0"] == ["40", 0]
    assert inputs["ref_images.ref_image_1"] == ["41", 0]

    legacy = client.build_cloud_minimax_h3_r2v_workflow(
        prompt="legacy", video_name="legacy.mp4", ref_image_names=["one.png"]
    )
    assert _conditioning_node(legacy)["inputs"]["ref_videos.ref_video_0"] == ["41", 0]
    assert legacy["40"]["inputs"]["file"] == "legacy.mp4"


def test_cloud_adapter_metadata_and_constraints():
    adapter = MiniMaxH3CloudR2VAdapter()
    constraints = adapter.constraints()
    assert constraints.max_input_images == 9
    assert constraints.max_input_videos == 3
    assert constraints.max_input_audios == 3
    assert constraints.max_total_inputs == 12
    assert constraints.max_total_input_bytes == 256 * 1024 * 1024
    assert constraints.supports_reference_lists is True


def test_local_adapter_is_free_while_cloud_adapter_bills():
    local = MiniMaxH3LocalR2VAdapter(comfyui_client_fn=lambda: None)
    cloud = MiniMaxH3CloudR2VAdapter()
    for frames in (124, 210, 362):
        assert local.cost(_req(frames=frames, input_images=[_image(0)])) == 0
    for frames, expected in ((124, 5), (210, 8), (362, 15)):
        assert cloud.cost(_req(frames=frames, input_images=[_image(0)])) == expected


def test_cloud_adapter_build_workflow_uses_full_reference_set():
    mock_comfyui = MagicMock()
    mock_comfyui.build_cloud_minimax_h3_r2v_workflow.return_value = {"ok": True}
    adapter = MiniMaxH3CloudR2VAdapter(comfyui_client_fn=lambda: mock_comfyui)
    req = _req(
        input_images=[_image(0), _image(1)],
        input_video=_video(0, "video/webm"),
        input_videos=[_video(1)],
        input_audio=_audio(0, "audio/mpeg"),
        input_audios=[_audio(1)],
    )
    assert adapter.build_workflow(req) == {"ok": True}
    kwargs = mock_comfyui.build_cloud_minimax_h3_r2v_workflow.call_args.kwargs
    assert kwargs["video_names"] == ["r2v_video_0.webm", "r2v_video_1.mp4"]
    assert kwargs["ref_image_names"] == ["r2v_ref_0.png", "r2v_ref_1.png"]
    assert kwargs["audio_names"] == ["r2v_audio_0.mp3", "r2v_audio_1.wav"]


def test_cloud_adapter_build_workflow_passes_guide_name():
    mock_comfyui = MagicMock()
    mock_comfyui.build_cloud_minimax_h3_r2v_workflow.return_value = {"ok": True}
    adapter = MiniMaxH3CloudR2VAdapter(comfyui_client_fn=lambda: mock_comfyui)
    req = _req(
        input_images=[_image(0)],
        guide_image="data:image/jpeg;base64," + base64.b64encode(b"guide").decode(),
    )
    assert adapter.build_workflow(req) == {"ok": True}
    kwargs = mock_comfyui.build_cloud_minimax_h3_r2v_workflow.call_args.kwargs
    assert kwargs["guide_image_name"] == "r2v_guide_first_frame.jpg"
    # The guide is not a reference image.
    assert kwargs["ref_image_names"] == ["r2v_ref_0.png"]


def test_cloud_adapter_build_workflow_without_guide_passes_empty_name():
    mock_comfyui = MagicMock()
    mock_comfyui.build_cloud_minimax_h3_r2v_workflow.return_value = {"ok": True}
    adapter = MiniMaxH3CloudR2VAdapter(comfyui_client_fn=lambda: mock_comfyui)
    adapter.build_workflow(_req(input_images=[_image(0)]))
    kwargs = mock_comfyui.build_cloud_minimax_h3_r2v_workflow.call_args.kwargs
    assert kwargs["guide_image_name"] == ""


@pytest.mark.asyncio
async def test_cloud_adapter_submits_all_media(monkeypatch):
    monkeypatch.setenv("RUNPOD_MINIMAX_H3_ENDPOINT_ID", "endpoint-test")
    submit_fn = AsyncMock(return_value={"prompt_id": "pid-1", "runpod_job_id": "job-1"})
    adapter = MiniMaxH3CloudR2VAdapter(
        submit_to_runpod_fn=submit_fn,
        comfyui_client_fn=ComfyUIClient,
    )
    req = _req(
        input_images=[_image(0)],
        input_videos=[_video(0), _video(1, "video/webm")],
        input_audios=[_audio(0, "audio/mpeg")],
    )
    result = await adapter.execute(req)
    assert result.status == "queued_cloud"
    kwargs = submit_fn.call_args.kwargs
    assert set(kwargs["images"]) == {"r2v_ref_0.png"}
    assert set(kwargs["videos"]) == {"r2v_video_0.mp4", "r2v_video_1.webm"}
    assert set(kwargs["audios"]) == {"r2v_audio_0.mp3"}
    assert kwargs["workflow"]["40"]["inputs"]["file"] == "r2v_video_0.mp4"


@pytest.mark.asyncio
async def test_cloud_adapter_submits_guide_image_without_counting_as_reference(
    monkeypatch,
):
    monkeypatch.setenv("RUNPOD_MINIMAX_H3_ENDPOINT_ID", "endpoint-test")
    submit_fn = AsyncMock(return_value={"prompt_id": "pid-guide", "runpod_job_id": "j"})
    adapter = MiniMaxH3CloudR2VAdapter(
        submit_to_runpod_fn=submit_fn,
        comfyui_client_fn=ComfyUIClient,
    )
    guide = _image(9)
    req = _req(input_images=[_image(0)], guide_image=guide)
    result = await adapter.execute(req)
    assert result.status == "queued_cloud"
    kwargs = submit_fn.call_args.kwargs
    assert set(kwargs["images"]) == {
        "r2v_ref_0.png",
        "r2v_guide_first_frame.png",
    }
    assert kwargs["images"]["r2v_guide_first_frame.png"] == guide
    assert kwargs["workflow"]["6"]["inputs"]["conditioning"][0] not in {"5", "6"}
    assert any(
        node["class_type"] == "MiniMaxH3AddGuide"
        for node in kwargs["workflow"].values()
    )


def test_cloud_adapter_rejects_audio_only_before_submit():
    adapter = MiniMaxH3CloudR2VAdapter(comfyui_client_fn=MagicMock)
    with pytest.raises(ValueError, match="at least one reference image or video"):
        adapter.build_workflow(_req(input_audios=[_audio(0)]))


def _fake_local_client():
    client = MagicMock()
    client.host = "comfyui.test.internal"
    client.port = 8188
    client.is_available.return_value = True
    client.upload_video_from_bytes.side_effect = [
        "up_video_0.mp4",
        "up_video_1.webm",
    ]
    client.upload_image_from_bytes.side_effect = ["up_image_0.png"]
    client.upload_audio_from_bytes.side_effect = [
        "up_audio_0.wav",
        "up_audio_1.mp3",
    ]
    client.build_local_minimax_h3_r2v_workflow.return_value = {"workflow": "ok"}
    client.queue_prompt.return_value = "local-pid"
    return client


@pytest.mark.asyncio
async def test_local_adapter_uploads_all_media_and_builds_workflow():
    client = _fake_local_client()
    adapter = MiniMaxH3LocalR2VAdapter(comfyui_client_fn=lambda: client)
    req = _req(
        input_images=[_image(0)],
        input_videos=[_video(0), _video(1, "video/webm")],
        input_audios=[_audio(0), _audio(1, "audio/mpeg")],
    )
    result = await adapter.execute(req)
    assert result.status == "queued_local"
    assert client.upload_video_from_bytes.call_count == 2
    assert client.upload_image_from_bytes.call_count == 1
    assert client.upload_audio_from_bytes.call_count == 2
    kwargs = client.build_local_minimax_h3_r2v_workflow.call_args.kwargs
    assert kwargs["video_names"] == ["up_video_0.mp4", "up_video_1.webm"]
    assert kwargs["ref_image_names"] == ["up_image_0.png"]
    assert kwargs["audio_names"] == ["up_audio_0.wav", "up_audio_1.mp3"]
    assert result.meta["videos"] == ["up_video_0.mp4", "up_video_1.webm"]
    assert result.meta["audios"] == ["up_audio_0.wav", "up_audio_1.mp3"]


@pytest.mark.asyncio
async def test_local_adapter_accepts_image_only_references():
    client = _fake_local_client()
    adapter = MiniMaxH3LocalR2VAdapter(comfyui_client_fn=lambda: client)
    req = _req(input_images=[_image(0)])
    result = await adapter.execute(req)
    assert result.status == "queued_local"
    assert client.upload_video_from_bytes.call_count == 0
    assert client.upload_image_from_bytes.call_count == 1
    assert client.upload_audio_from_bytes.call_count == 0
    assert (
        client.build_local_minimax_h3_r2v_workflow.call_args.kwargs["video_names"] == []
    )


def test_reference_size_limit_rejects_oversized_payload(monkeypatch):
    monkeypatch.setenv("H3_REFERENCE_MAX_TOTAL_BYTES", "1024")
    oversized = "data:image/png;base64," + ("A" * 2048)
    with pytest.raises(ValueError, match="too large"):
        normalize_minimax_h3_references(_req(input_images=[oversized]))


def test_r2v_workflow_builder_uses_configured_grid():
    client = ComfyUIClient()
    workflow = client.build_cloud_minimax_h3_r2v_workflow(
        prompt="grid test",
        ref_image_names=["i0.png"],
        num_frames=100,
        frame_step=10,
        frame_offset=3,
    )
    assert _conditioning_node(workflow)["inputs"]["length"] == 103


def test_cloud_adapter_passes_configured_grid_to_workflow(monkeypatch):
    monkeypatch.setenv("H3_FRAME_STEP", "10")
    monkeypatch.setenv("H3_FRAME_OFFSET", "3")
    monkeypatch.setenv("H3_MIN_FRAMES", "50")
    monkeypatch.setenv("H3_MAX_FRAMES", "100")
    monkeypatch.setenv("H3_FPS", "24")
    mock_comfyui = MagicMock()
    mock_comfyui.build_cloud_minimax_h3_r2v_workflow.return_value = {"ok": True}
    adapter = MiniMaxH3CloudR2VAdapter(comfyui_client_fn=lambda: mock_comfyui)
    assert adapter.constraints().max_frames == 93

    assert adapter.build_workflow(_req(frames=240, input_images=[_image(0)])) == {
        "ok": True
    }
    kwargs = mock_comfyui.build_cloud_minimax_h3_r2v_workflow.call_args.kwargs
    assert kwargs["num_frames"] == 93
    assert kwargs["frame_step"] == 10
    assert kwargs["frame_offset"] == 3


def test_router_validate_controls_enforces_h3_reference_limits():
    router = GenerationRouter(AdapterRegistry())
    adapter = MiniMaxH3CloudR2VAdapter()
    valid = _req(
        input_images=[_image(0)],
        input_videos=[_video(0)],
        input_audios=[_audio(0)],
    )
    assert router.validate_controls(valid, adapter).frames == 124

    cases = [
        (
            {"input_images": [_image(i) for i in range(10)]},
            "at most 9 reference image",
        ),
        (
            {
                "input_images": [_image(0)],
                "input_videos": [_video(i) for i in range(4)],
            },
            "at most 3 reference video",
        ),
        (
            {
                "input_images": [_image(0)],
                "input_audios": [_audio(i) for i in range(4)],
            },
            "at most 3 reference audio",
        ),
        (
            {
                "input_images": [_image(i) for i in range(9)],
                "input_videos": [_video(i) for i in range(3)],
                "input_audios": [_audio(0)],
            },
            "at most 12 reference files",
        ),
        (
            {"input_audios": [_audio(0)]},
            "requires at least one reference image or video",
        ),
    ]
    for kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            router.validate_controls(_req(**kwargs), adapter)


def test_router_validate_controls_counts_legacy_refs_when_type_cap_is_zero(
    monkeypatch,
):
    router = GenerationRouter(AdapterRegistry())
    adapter = MiniMaxH3CloudR2VAdapter()

    monkeypatch.setenv("H3_REFERENCE_MAX_VIDEOS", "0")
    with pytest.raises(ValueError, match="at most 0 reference video"):
        router.validate_controls(
            _req(input_images=[_image(0)], input_video=_video(0)), adapter
        )

    monkeypatch.delenv("H3_REFERENCE_MAX_VIDEOS")
    monkeypatch.setenv("H3_REFERENCE_MAX_AUDIOS", "0")
    with pytest.raises(ValueError, match="at most 0 reference audio"):
        router.validate_controls(
            _req(input_images=[_image(0)], input_audio=_audio(0)), adapter
        )


def test_router_validate_controls_counts_legacy_ref_bytes(monkeypatch):
    monkeypatch.setenv("H3_REFERENCE_MAX_TOTAL_BYTES", "100")
    router = GenerationRouter(AdapterRegistry())
    adapter = MiniMaxH3CloudR2VAdapter()
    oversized = "data:video/mp4;base64," + ("A" * 200)
    with pytest.raises(ValueError, match="reference media is too large"):
        router.validate_controls(
            _req(input_images=[_image(0)], input_video=oversized), adapter
        )


def test_router_validate_controls_enforces_reference_byte_limit(monkeypatch):
    monkeypatch.setenv("H3_REFERENCE_MAX_TOTAL_BYTES", "100")
    router = GenerationRouter(AdapterRegistry())
    adapter = MiniMaxH3CloudR2VAdapter()
    oversized = "data:image/png;base64," + ("A" * 200)

    with pytest.raises(ValueError, match="reference media is too large"):
        router.validate_controls(_req(input_images=[oversized]), adapter)


@pytest.mark.asyncio
async def test_router_dispatch_with_real_h3_adapter_accepts_audio_reference():
    client = _fake_local_client()
    adapter = MiniMaxH3LocalR2VAdapter(comfyui_client_fn=lambda: client)
    registry = AdapterRegistry()
    registry.register(adapter)
    router = GenerationRouter(registry)
    req = _req(
        adapter_hint="minimax-h3-local-r2v",
        input_images=[_image(0)],
        input_audios=[_audio(0, "audio/mpeg")],
    )

    result = await router.dispatch(req, SimpleNamespace(id="user-1"))

    assert result.prompt_id == "local-pid"
    assert result.status == "queued_local"
    assert client.upload_audio_from_bytes.call_count == 1


@pytest.mark.asyncio
async def test_router_dispatch_rejects_oversized_references_before_credits(
    monkeypatch,
):
    monkeypatch.setenv("H3_REFERENCE_MAX_TOTAL_BYTES", "100")
    calls = []

    class RecordingAdapter(MiniMaxH3CloudR2VAdapter):
        def __init__(self):
            super().__init__()
            self.executed = False

        async def execute(self, req, progress_callback=None):
            self.executed = True
            raise AssertionError("oversized references must not execute")

    adapter = RecordingAdapter()
    registry = AdapterRegistry()
    registry.register(adapter)
    router = GenerationRouter(registry)

    async def check_credits(user, credits):
        calls.append(("check", credits))

    async def deduct_credits(user, amount, job_id, description):
        calls.append(("deduct", amount))
        return True

    req = _req(
        adapter_hint="minimax-h3-cloud-r2v",
        input_images=["data:image/png;base64," + ("A" * 200)],
    )
    with pytest.raises(ValueError, match="reference media is too large"):
        await router.dispatch(
            req,
            SimpleNamespace(id="user-1"),
            check_credits_fn=check_credits,
            deduct_credits_fn=deduct_credits,
        )
    assert calls == []
    assert adapter.executed is False


@pytest.mark.asyncio
async def test_router_dispatch_rejects_invalid_references_before_execute():
    class RecordingAdapter(MiniMaxH3CloudR2VAdapter):
        def __init__(self):
            super().__init__()
            self.executed = False

        async def execute(self, req, progress_callback=None):
            self.executed = True
            raise AssertionError("invalid references must not execute")

    adapter = RecordingAdapter()
    registry = AdapterRegistry()
    registry.register(adapter)
    router = GenerationRouter(registry)
    calls = []

    async def check_credits(user, credits):
        calls.append(("check", credits))

    async def deduct_credits(user, amount, job_id, description):
        calls.append(("deduct", amount))
        return True

    req = _req(
        adapter_hint="minimax-h3-cloud-r2v",
        input_images=[_image(0)],
        input_videos=[_video(i) for i in range(4)],
    )
    with pytest.raises(ValueError, match="at most 3 reference video"):
        await router.dispatch(
            req,
            SimpleNamespace(id="user-1"),
            check_credits_fn=check_credits,
            deduct_credits_fn=deduct_credits,
        )
    assert calls == []
    assert adapter.executed is False


def test_comfyui_upload_bytes_methods_accept_explicit_filenames(monkeypatch):
    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"name": "uploaded.bin"}

    def fake_post(url, files=None, data=None, timeout=None):
        calls.append(
            {
                "url": url,
                "filename": files["image"][0],
                "content_type": files["image"][2],
                "timeout": timeout,
            }
        )
        return FakeResponse()

    monkeypatch.setattr("comfyui_client.requests.post", fake_post)
    client = ComfyUIClient(host="comfyui.test.internal", port=8188)
    assert client.upload_image_from_bytes(b"img", filename="ref.webp") == "uploaded.bin"
    assert client.upload_audio_from_bytes(b"aud", filename="ref.aac") == "uploaded.bin"
    assert calls[0]["filename"] == "ref.webp"
    assert calls[0]["url"].endswith("/upload/image")
    assert calls[1]["filename"] == "ref.aac"
    assert calls[1]["content_type"] == "audio/aac"

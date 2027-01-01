"""On-demand model resolution for the MiniMax-H3 RunPod worker handler.

The worker no longer downloads every checkpoint at startup: it fetches only the
files a job's workflow references. These tests cover the workflow scan and the
registry matching without touching the network or the real ComfyUI tree.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

HANDLER_PATH = (
    Path(__file__).resolve().parents[1] / "deploy" / "runpod-minimax-h3" / "handler.py"
)


@pytest.fixture(scope="module")
def handler_module(tmp_path_factory):
    """Import the worker handler with a stubbed runpod package and fake ComfyUI root."""
    comfy_root = tmp_path_factory.mktemp("comfyui")
    (comfy_root / "models").mkdir()

    stub = types.ModuleType("runpod")
    stub.serverless = types.SimpleNamespace(start=lambda *a, **k: None)
    sys.modules.setdefault("runpod", stub)

    spec = importlib.util.spec_from_file_location("h3_worker_handler", HANDLER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.COMFYUI_PATH = str(comfy_root)
    return module


def test_workflow_model_names_maps_loader_inputs(handler_module):
    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "a.safetensors"}},
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": "b.safetensors"},
        },
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "c.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "d.safetensors"}},
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "not-a-model.safetensors"},
        },
        "6": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0]}},
    }
    names = handler_module._workflow_model_names(workflow)
    assert names == {
        "a.safetensors": "diffusion_models",
        "b.safetensors": "loras",
        "c.safetensors": "text_encoders",
        "d.safetensors": "vae",
    }


def test_startup_models_are_only_the_shared_core(handler_module):
    """Checkpoints and turbo LoRAs must not be downloaded at startup."""
    startup = {
        m["filename"]
        for m in handler_module.MINIMAX_H3_MODELS
        if m.get("startup_required")
    }
    assert startup == {
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "minimax_h3_video_vae_fp16.safetensors",
        "minimax_h3_audio_vae_fp32.safetensors",
    }
    assert "minimax_h3_fl2va_pruned_int8_convrot.safetensors" not in startup
    assert "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors" not in startup
    assert "s3.safetensors" not in startup
    assert "s3_w4a8.safetensors" not in startup


def test_worker_saves_reference_images_videos_and_audio(
    handler_module, tmp_path, monkeypatch
):
    import base64

    monkeypatch.setattr(handler_module, "COMFYUI_PATH", str(tmp_path))
    media = {
        "image.png": base64.b64encode(b"\x89PNG\r\n\x1a\npayload").decode(),
        "image.jpg": "data:image/jpeg;base64,"
        + base64.b64encode(b"\xff\xd8\xff\xe0payload").decode(),
        "video.webm": "data:video/webm;base64,"
        + base64.b64encode(b"\x1a\x45\xdf\xa3payload").decode(),
        "video.mp4": base64.b64encode(b"\x00\x00\x00\x18ftypisom").decode(),
        "audio.wav": base64.b64encode(b"RIFF\x24\x00\x00\x00WAVE").decode(),
        "audio.mp3": "data:audio/mpeg;base64,"
        + base64.b64encode(b"ID3payload").decode(),
        "audio.aac": "data:audio/aac;base64,"
        + base64.b64encode(b"\xff\xf1\x50\x80payload").decode(),
        "video.mkv": "data:video/x-matroska;base64,"
        + base64.b64encode(b"\x1a\x45\xdf\xa3matroskapayload").decode(),
    }
    saved = handler_module.save_input_media(media, "references")
    assert set(saved) == set(media)
    for name, saved_name in saved.items():
        assert (tmp_path / "input" / saved_name).is_file(), name
    assert saved["image.png"].endswith(".png")
    assert saved["image.jpg"].endswith(".jpg")
    assert saved["video.webm"].endswith(".webm")
    assert saved["video.mp4"].endswith(".mp4")
    assert saved["audio.wav"].endswith(".wav")
    assert saved["audio.mp3"].endswith(".mp3")
    assert saved["audio.aac"].endswith(".aac")
    assert saved["video.mkv"].endswith(".mkv")


def test_worker_replaces_all_media_placeholders(handler_module, tmp_path, monkeypatch):
    import base64

    monkeypatch.setattr(handler_module, "COMFYUI_PATH", str(tmp_path))
    workflow = {
        "40": {"class_type": "LoadVideo", "inputs": {"file": "v0.mp4"}},
        "41": {"class_type": "LoadImage", "inputs": {"image": "i0.png"}},
        "42": {"class_type": "LoadAudio", "inputs": {"audio": "a0.wav"}},
        "43": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "prompt": "Use <Picture 1>, <Video 1> and <Audio 1>",
                "ref_images.ref_image_0": ["41", 0],
            },
        },
    }
    media_inputs = {
        "images": {"i0.png": base64.b64encode(b"\x89PNG\r\n\x1a\nx").decode()},
        "videos": {"v0.mp4": base64.b64encode(b"\x00\x00\x00\x18ftypisomx").decode()},
        "audios": {"a0.wav": base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEx").decode()},
    }
    rewritten, counts, saved_media = handler_module.replace_input_media_placeholders(
        workflow, media_inputs
    )
    assert counts == {"images": 1, "videos": 1, "audios": 1}
    assert len(saved_media) == 3
    for saved_name in saved_media.values():
        assert (tmp_path / "input" / saved_name).is_file()
    assert rewritten["40"]["inputs"]["file"] != "v0.mp4"
    assert rewritten["41"]["inputs"]["image"] != "i0.png"
    assert rewritten["42"]["inputs"]["audio"] != "a0.wav"
    assert rewritten["43"]["inputs"]["prompt"] == (
        "Use <Picture 1>, <Video 1> and <Audio 1>"
    )
    # The original workflow object is not mutated.
    assert workflow["40"]["inputs"]["file"] == "v0.mp4"
    handler_module.cleanup_input_media(saved_media)
    for saved_name in saved_media.values():
        assert not (tmp_path / "input" / saved_name).exists()


def test_worker_rejects_media_group_that_is_not_a_mapping(
    handler_module, tmp_path, monkeypatch
):
    monkeypatch.setattr(handler_module, "COMFYUI_PATH", str(tmp_path))
    with pytest.raises(ValueError, match="must map names to base64 strings"):
        handler_module.replace_input_media_placeholders(
            {"1": {"class_type": "LoadImage", "inputs": {}}},
            {"images": ["not-a-mapping"]},
        )


def test_worker_fails_when_media_cannot_be_saved(handler_module, monkeypatch):
    monkeypatch.setattr(handler_module, "save_input_media", lambda media, kind: {})
    with pytest.raises(RuntimeError, match="1 of 1 file"):
        handler_module.replace_input_media_placeholders(
            {"1": {"class_type": "LoadImage", "inputs": {}}},
            {"images": {"broken.png": "not-base64"}},
        )


def test_worker_cleans_partially_saved_media_on_failure(
    handler_module, tmp_path, monkeypatch
):
    monkeypatch.setattr(handler_module, "COMFYUI_PATH", str(tmp_path))
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    def fake_save(media, kind):
        (input_dir / "partial.png").write_bytes(b"partial")
        return {"first.png": "partial.png"}

    monkeypatch.setattr(handler_module, "save_input_media", fake_save)
    with pytest.raises(RuntimeError, match="1 of 2 file"):
        handler_module.replace_input_media_placeholders(
            {"1": {"class_type": "LoadImage", "inputs": {}}},
            {"images": {"first.png": "a", "second.png": "b"}},
        )
    assert not (input_dir / "partial.png").exists()


def test_worker_sniffs_audio_mp4_and_plural_kind_fallbacks(handler_module):
    ftyp_audio = b"\x00\x00\x00\x18ftypisom"
    assert (
        handler_module._sniff_media_extension(ftyp_audio, "audio.m4a", "audios")
        == ".m4a"
    )
    assert (
        handler_module._sniff_media_extension(ftyp_audio, "video.mp4", "videos")
        == ".mp4"
    )
    assert handler_module._sniff_media_extension(b"unknown", "blob", "images") == ".png"
    assert handler_module._sniff_media_extension(b"unknown", "blob", "videos") == ".mp4"
    assert handler_module._sniff_media_extension(b"unknown", "blob", "audios") == ".wav"


def test_ensure_workflow_models_downloads_only_referenced_entries(
    handler_module, monkeypatch
):
    """Only registry files the workflow names are fetched; unregistered names are ignored."""
    requested = []

    def fake_download(model):
        requested.append(model["filename"])
        return True

    monkeypatch.setattr(handler_module, "download_model", fake_download)
    workflow = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"
            },
        },
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": "user/own.safetensors"},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
        },
    }
    downloaded, missing = handler_module.ensure_workflow_models(workflow)

    assert downloaded == [
        "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    ]
    assert missing == []
    assert requested == downloaded  # official DiT and turbo LoRAs untouched


def test_ensure_workflow_models_reports_failures(handler_module, monkeypatch):
    monkeypatch.setattr(handler_module, "download_model", lambda model: False)
    workflow = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"
            },
        }
    }
    downloaded, missing = handler_module.ensure_workflow_models(workflow)
    assert downloaded == []
    assert missing == ["10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"]


def test_ensure_models_skips_on_demand_entries(handler_module, monkeypatch):
    requested = []

    def fake_download(model):
        requested.append(model["filename"])
        return True

    monkeypatch.setattr(handler_module, "download_model", fake_download)
    monkeypatch.setattr(handler_module, "ensure_model_directories", lambda: None)
    monkeypatch.setattr(handler_module, "setup_model_links", lambda: None)

    result = handler_module.ensure_models()

    assert result.models_ready is True
    assert set(requested) == {
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "minimax_h3_video_vae_fp16.safetensors",
        "minimax_h3_audio_vae_fp32.safetensors",
    }


def test_sulphur_models_are_registered_on_demand(handler_module):
    models = {m["filename"]: m for m in handler_module.MINIMAX_H3_MODELS}
    assert models["s3.safetensors"]["repo"] == "SulphurAI/Sulphur-3"
    assert models["s3.safetensors"]["hf_path"] == "s3.safetensors"
    assert models["s3.safetensors"]["target_dir"] == "diffusion_models"
    assert models["s3.safetensors"]["size_gb"] == 40.23
    assert models["s3.safetensors"]["startup_required"] is False
    assert models["s3_w4a8.safetensors"]["repo"] == "SulphurAI/Sulphur-3"
    assert (
        models["s3_w4a8.safetensors"]["hf_path"] == "quantized/s3_w4a8.safetensors"
    )
    assert models["s3_w4a8.safetensors"]["target_dir"] == "diffusion_models"
    assert models["s3_w4a8.safetensors"]["size_gb"] == 11.43
    assert models["s3_w4a8.safetensors"]["startup_required"] is False
    assert "s3_ref2va.safetensors" not in models


def test_ensure_workflow_models_fetches_sulphur_quant_only(
    handler_module, monkeypatch
):
    requested = []

    def fake_download(model):
        requested.append(model["filename"])
        return True

    monkeypatch.setattr(handler_module, "download_model", fake_download)
    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "s3_w4a8.safetensors"}}
    }
    downloaded, missing = handler_module.ensure_workflow_models(workflow)
    assert downloaded == ["s3_w4a8.safetensors"]
    assert missing == []
    assert requested == ["s3_w4a8.safetensors"]


def test_hf_local_dir_lands_registry_downloads_without_nesting(
    handler_module, tmp_path
):
    """hf_hub_download lands directly under the models root (no extra nesting)."""
    handler_module.COMFYUI_PATH = str(tmp_path)
    for model in handler_module.MINIMAX_H3_MODELS:
        target = tmp_path / "models" / model["target_dir"] / model["filename"]
        local_dir = handler_module._hf_local_dir(model["hf_path"], target)
        expected = target
        if (
            "/" in model["hf_path"]
            and model["hf_path"].split("/", 1)[0] != model["target_dir"]
        ):
            # An upstream subfolder that differs from the ComfyUI target dir
            # (e.g. quantized/) downloads under models/ and is moved on arrival.
            expected = tmp_path / "models" / model["hf_path"]
        assert local_dir / model["hf_path"] == expected, (
            f"{model['filename']}: hf_hub_download would land under {local_dir}"
        )


def test_hf_local_dir_without_repo_folder_uses_target_parent(handler_module, tmp_path):
    handler_module.COMFYUI_PATH = str(tmp_path)
    target = tmp_path / "models" / "loras" / "flat.safetensors"
    assert handler_module._hf_local_dir("flat.safetensors", target) == target.parent


def test_download_model_uses_current_huggingface_hub_signature(
    handler_module, tmp_path, monkeypatch
):
    """huggingface_hub 2.x no longer accepts local_dir_use_symlinks."""
    handler_module.COMFYUI_PATH = str(tmp_path)
    model = next(
        m
        for m in handler_module.MINIMAX_H3_MODELS
        if m["filename"] == "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"
    )
    calls = []
    fake_hf = types.ModuleType("huggingface_hub")

    def fake_hf_hub_download(
        repo_id,
        filename,
        subfolder=None,
        repo_type=None,
        revision=None,
        library_name=None,
        library_version=None,
        cache_dir=None,
        local_dir=None,
        user_agent=None,
        force_download=False,
        etag_timeout=10,
        token=None,
        local_files_only=False,
        headers=None,
        endpoint=None,
        tqdm_class=None,
        dry_run=False,
    ):
        calls.append(
            {
                "repo_id": repo_id,
                "filename": filename,
                "local_dir": local_dir,
                "token": token,
            }
        )
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * 1_100_000)
        return str(path)

    fake_hf.hf_hub_download = fake_hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setattr(handler_module, "HF_TOKEN", None)
    monkeypatch.setattr(
        handler_module, "_check_download_capacity", lambda size_gb: True
    )
    monkeypatch.setattr(handler_module, "_find_cached_model", lambda filename: None)
    monkeypatch.setattr(
        handler_module,
        "_download_from_url",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("HF fallback used")),
    )

    assert handler_module.download_model(model) is True
    assert calls == [
        {
            "repo_id": "TenStrip/10Eros-Max",
            "filename": model["filename"],
            "local_dir": str(tmp_path / "models" / "diffusion_models"),
            "token": None,
        }
    ]
    assert (tmp_path / "models" / "diffusion_models" / model["filename"]).is_file()


def test_download_model_moves_quantized_subfolder_to_target(
    handler_module, tmp_path, monkeypatch
):
    """Sulphur's quantized/ hf_path downloads under models/ and is moved into diffusion_models/."""
    handler_module.COMFYUI_PATH = str(tmp_path)
    model = next(
        m
        for m in handler_module.MINIMAX_H3_MODELS
        if m["filename"] == "s3_w4a8.safetensors"
    )
    fake_hf = types.ModuleType("huggingface_hub")

    def fake_hf_hub_download(repo_id, filename, local_dir=None, **kwargs):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * 1_100_000)
        return str(path)

    fake_hf.hf_hub_download = fake_hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setattr(handler_module, "HF_TOKEN", None)
    monkeypatch.setattr(
        handler_module, "_check_download_capacity", lambda size_gb: True
    )
    monkeypatch.setattr(handler_module, "_find_cached_model", lambda filename: None)

    assert handler_module.download_model(model) is True
    target = tmp_path / "models" / "diffusion_models" / "s3_w4a8.safetensors"
    assert target.is_file()
    assert not (tmp_path / "models" / "quantized").exists()


def test_prune_empty_parents_stops_at_the_models_root(handler_module, tmp_path):
    """Real sequence: the file was moved into the target dir, the nesting is empty."""
    models_root = tmp_path / "models"
    target_dir = models_root / "diffusion_models"
    nested = target_dir / "diffusion_models"
    nested.mkdir(parents=True)
    (target_dir / "moved.safetensors").write_bytes(b"x")  # the completed move

    handler_module._prune_empty_parents(nested, models_root)

    assert not nested.exists(), "the empty nesting should be removed"
    assert (target_dir / "moved.safetensors").exists(), "the moved file must survive"
    assert target_dir.exists(), "the target folder must survive"
    assert models_root.exists()


def test_prune_empty_parents_keeps_directories_with_content(handler_module, tmp_path):
    models_root = tmp_path / "models"
    nested = models_root / "vae" / "vae"
    nested.mkdir(parents=True)
    (nested / "keep.safetensors").write_bytes(b"x")
    handler_module._prune_empty_parents(nested, models_root)
    assert nested.exists() and (nested / "keep.safetensors").exists()

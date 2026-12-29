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


def test_hf_local_dir_lands_every_registry_entry_on_target(handler_module, tmp_path):
    """The download must land on the target, so no move (and no nesting) is needed."""
    handler_module.COMFYUI_PATH = str(tmp_path)
    for model in handler_module.MINIMAX_H3_MODELS:
        target = tmp_path / "models" / model["target_dir"] / model["filename"]
        local_dir = handler_module._hf_local_dir(model["hf_path"], target)
        assert local_dir / model["hf_path"] == target, (
            f"{model['filename']}: hf_hub_download would nest it under {local_dir}"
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

"""Download-path layout for the Qwen I2I RunPod worker handler.

hf_hub_download writes to ``local_dir/<hf_path>``. Three of the four HF entries
in ``CLOUD_I2I_MODELS`` carry a ``split_files/...`` repo path, so passing the
target's own directory nested the file one level too deep
(``models/<target_dir>/split_files/<target_dir>/x``) and forced a move on every
cold start. These tests cover the local_dir choice and the empty-dir pruning
without touching the network or the real ComfyUI tree. They also pin the
``ckpt_name`` detection that makes cloud-transform checkpoints (Pony V6 XL,
Juggernaut XL Ragnarok) download on demand from a ``CheckpointLoaderSimple``
workflow.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

HANDLER_PATH = (
    Path(__file__).resolve().parents[1] / "deploy" / "runpod-i2i" / "handler.py"
)


@pytest.fixture(scope="module")
def handler_module(tmp_path_factory):
    """Import the worker handler with a stubbed runpod package and fake ComfyUI root."""
    comfy_root = tmp_path_factory.mktemp("comfyui")
    (comfy_root / "models").mkdir()

    stub = types.ModuleType("runpod")
    stub.serverless = types.SimpleNamespace(start=lambda *a, **k: None)
    sys.modules.setdefault("runpod", stub)

    spec = importlib.util.spec_from_file_location("i2i_worker_handler", HANDLER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.COMFYUI_PATH = str(comfy_root)
    return module


def test_flat_repo_paths_download_into_the_target_dir(handler_module, tmp_path, monkeypatch):
    """Entries whose hf_path carries no folder download into the target dir."""
    monkeypatch.setattr(handler_module, "COMFYUI_PATH", str(tmp_path))
    models_root = tmp_path / "models"
    checked = 0
    for model in handler_module.CLOUD_I2I_MODELS:
        if "hf_path" not in model or "/" in model["hf_path"]:
            continue
        target = models_root / model["target_dir"] / model["filename"]
        local_dir = handler_module._hf_local_dir(model["hf_path"], target)
        landed = local_dir / model["hf_path"]
        assert local_dir == target.parent, (
            f"{model['filename']}: a flat repo path must download into the target dir"
        )
        assert landed.parent == target.parent
        if model["hf_path"] == model["filename"]:
            assert landed == target  # the Lightning LoRA lands with no move
        checked += 1
    assert checked >= 1  # the Lightning LoRA lives at the repo root


def test_split_files_repo_paths_never_nest_inside_the_target_dir(
    handler_module, tmp_path, monkeypatch
):
    """The defect: local_dir=target.parent put the file under target_dir/split_files/..."""
    monkeypatch.setattr(handler_module, "COMFYUI_PATH", str(tmp_path))
    models_root = tmp_path / "models"
    checked = 0
    for model in handler_module.CLOUD_I2I_MODELS:
        if "hf_path" not in model or "/" not in model["hf_path"]:
            continue
        target = models_root / model["target_dir"] / model["filename"]
        local_dir = handler_module._hf_local_dir(model["hf_path"], target)
        landed = local_dir / model["hf_path"]
        # A folder-carrying repo path downloads into the models root ...
        assert local_dir == models_root
        assert landed == models_root / model["hf_path"]
        # ... never one level deep inside the target's own folder.
        assert target.parent not in landed.parents
        checked += 1
    assert checked >= 3  # diffusion_models, text_encoders and vae entries


def test_prune_empty_parents_removes_the_split_files_nesting(handler_module, tmp_path):
    """Real sequence: the file was moved onto its target, split_files/ is empty."""
    models_root = tmp_path / "models"
    target_dir = models_root / "diffusion_models"
    nested = models_root / "split_files" / "diffusion_models"
    nested.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    (target_dir / "qwen_image_edit_2511_fp8mixed.safetensors").write_bytes(b"x")

    handler_module._prune_empty_parents(nested, models_root)

    assert not nested.exists()
    assert not (models_root / "split_files").exists()
    assert (target_dir / "qwen_image_edit_2511_fp8mixed.safetensors").exists()
    assert target_dir.exists() and models_root.exists()


def test_prune_empty_parents_keeps_directories_with_content(handler_module, tmp_path):
    models_root = tmp_path / "models"
    nested = models_root / "text_encoders" / "split_files" / "text_encoders"
    nested.mkdir(parents=True)
    (nested / "keep.safetensors").write_bytes(b"x")
    handler_module._prune_empty_parents(nested, models_root)
    assert nested.exists() and (nested / "keep.safetensors").exists()


def test_collect_required_model_filenames_detects_ckpt_name(handler_module):
    """CheckpointLoaderSimple stores its checkpoint in ``ckpt_name``."""
    pony = "ponyDiffusionV6XL_v6StartWithThisOne.safetensors"
    juggernaut = "juggernautXL_ragnarok.safetensors"

    pony_workflow = {
        "10": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": pony},
        },
        "11": {"class_type": "LoadImage", "inputs": {"image": "input.png"}},
    }
    assert handler_module.collect_required_model_filenames(pony_workflow) == {pony}

    juggernaut_workflow = {
        "10": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": juggernaut},
        },
    }
    assert handler_module.collect_required_model_filenames(juggernaut_workflow) == {
        juggernaut
    }

    # Unknown checkpoints are ignored; UNETLoader's unet_name still works.
    mixed_workflow = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "qwen_image_edit_2511_fp8mixed.safetensors"},
        },
        "10": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "not-a-worker-model.safetensors"},
        },
    }
    assert handler_module.collect_required_model_filenames(mixed_workflow) == {
        "qwen_image_edit_2511_fp8mixed.safetensors"
    }


def test_ensure_models_downloads_only_referenced_optional_checkpoint(
    handler_module, tmp_path, monkeypatch
):
    """A cloud transform CheckpointLoaderSimple pulls its checkpoint on demand."""
    monkeypatch.setattr(handler_module, "COMFYUI_PATH", str(tmp_path))
    monkeypatch.setattr(handler_module, "MODEL_VOLUME", str(tmp_path / "volume"))
    downloaded = []
    monkeypatch.setattr(
        handler_module,
        "download_model",
        lambda model: downloaded.append(model["filename"]) or True,
    )
    workflow = {
        "10": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "juggernautXL_ragnarok.safetensors"},
        },
    }

    result = handler_module.ensure_models(workflow)

    assert result.models_ready is True
    assert "juggernautXL_ragnarok.safetensors" in downloaded
    # Startup-required models are still fetched; the unreferenced other
    # optional checkpoint is not.
    assert "qwen_image_edit_2511_fp8mixed.safetensors" in downloaded
    assert "ponyDiffusionV6XL_v6StartWithThisOne.safetensors" not in downloaded

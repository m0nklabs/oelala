"""Model catalog integrity.

`docs/model_catalog.yaml` is generated from the live registries and the local
ComfyUI tree. These tests keep it from drifting silently: every model the worker
registry or the H3 variant map can reference must appear in the catalog.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = PROJECT_ROOT / "docs" / "model_catalog.yaml"
HANDLER_PATH = PROJECT_ROOT / "deploy" / "runpod-minimax-h3" / "handler.py"


@pytest.fixture(scope="module")
def catalog():
    assert CATALOG_PATH.exists(), "docs/model_catalog.yaml is missing"
    data = yaml.safe_load(CATALOG_PATH.read_text())
    assert data["entries"], "catalog has no entries"
    return data


@pytest.fixture(scope="module")
def by_filename(catalog):
    return {entry["filename"]: entry for entry in catalog["entries"]}


@pytest.fixture(scope="module")
def handler_module():
    stub = types.ModuleType("runpod")
    stub.serverless = types.SimpleNamespace(start=lambda *a, **k: None)
    sys.modules.setdefault("runpod", stub)
    spec = importlib.util.spec_from_file_location(
        "h3_worker_handler_catalog", HANDLER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_entries_are_well_formed(catalog):
    required = {"filename", "role", "target_dir", "family", "sources", "available_on"}
    for entry in catalog["entries"]:
        missing = required - set(entry)
        assert not missing, f"{entry.get('filename')}: missing {sorted(missing)}"
        assert entry["filename"], "entry without filename"
        assert entry["available_on"], f"{entry['filename']}: no availability recorded"


def test_catalog_counts_match_entries(catalog):
    counts = catalog["meta"]["counts"]
    assert counts["entries"] == len(catalog["entries"])
    assert sum(counts["by_role"].values()) == len(catalog["entries"])


def test_worker_registry_models_are_cataloged(by_filename, handler_module):
    for model in handler_module.MINIMAX_H3_MODELS:
        entry = by_filename.get(model["filename"])
        assert entry, f"worker model not in catalog: {model['filename']}"
        assert entry["target_dir"] == model["target_dir"]
        assert entry["available_on"].get("runpod_h3_worker") is not None


def test_h3_r2v_workflow_models_are_registered_and_cataloged(
    by_filename, handler_module
):
    """Every cloud R2V variant workflow must be fully downloadable by the worker."""
    from comfyui_client import ComfyUIClient, MINIMAX_H3_VARIANTS

    client = ComfyUIClient()
    registry = {m["filename"]: m["target_dir"] for m in handler_module.MINIMAX_H3_MODELS}
    loader_dirs = {
        "unet_name": "diffusion_models",
        "lora_name": "loras",
        "clip_name": "text_encoders",
        "vae_name": "vae",
    }
    official_r2v_checkpoint = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    for variant, spec in MINIMAX_H3_VARIANTS.items():
        if not spec.get("supports_r2v", True):
            continue
        expected_checkpoint = (
            official_r2v_checkpoint if variant == "official" else spec["checkpoint"]
        )
        for quality_mode in ("full", "draft"):
            workflow = client.build_cloud_minimax_h3_r2v_workflow(
                prompt="Use <Picture 1>",
                ref_image_names=["r2v_ref_0.png"],
                num_frames=124,
                seed=42,
                quality_mode=quality_mode,
                model_variant=variant,
            )
            assert workflow
            assert workflow["1"]["inputs"]["unet_name"] == expected_checkpoint, (
                f"R2V variant '{variant}' selects the wrong checkpoint"
            )
            for node in workflow.values():
                inputs = node.get("inputs") or {}
                for key, target_dir in loader_dirs.items():
                    filename = inputs.get(key)
                    if not filename:
                        continue
                    assert filename in registry, (
                        f"R2V {quality_mode}/{variant} workflow model not in worker "
                        f"registry: {filename}"
                    )
                    assert registry[filename] == target_dir, (
                        f"R2V model {filename} registered under {registry[filename]}, "
                        f"workflow loads it from {target_dir}"
                    )
                    assert filename in by_filename, (
                        f"R2V model not in catalog: {filename}"
                    )


def test_h3_fl2va_workflow_models_are_registered_and_cataloged(
    by_filename, handler_module
):
    """Every cloud T2V/I2V variant must load a file the worker registry and catalog know."""
    from comfyui_client import ComfyUIClient, MINIMAX_H3_VARIANTS

    client = ComfyUIClient()
    registry = {m["filename"]: m["target_dir"] for m in handler_module.MINIMAX_H3_MODELS}
    for variant, spec in MINIMAX_H3_VARIANTS.items():
        workflow = client.build_cloud_minimax_h3_t2v_workflow(
            prompt="test",
            aspect_ratio="16:9",
            megapixels=0.4,
            num_frames=124,
            seed=42,
            quality_mode="full",
            model_variant=variant,
        )
        filename = workflow["1"]["inputs"]["unet_name"]
        assert filename == spec["checkpoint"], f"variant '{variant}' checkpoint mismatch"
        assert registry.get(filename) == "diffusion_models", (
            f"T2V variant '{variant}' checkpoint not in worker registry: {filename}"
        )
        assert filename in by_filename, f"T2V model not in catalog: {filename}"

        i2v = client.build_cloud_minimax_h3_i2v_workflow(
            image_name="input.png",
            prompt="test",
            aspect_ratio="16:9",
            megapixels=0.4,
            num_frames=124,
            seed=42,
            quality_mode="full",
            model_variant=variant,
        )
        assert i2v["1"]["inputs"]["unet_name"] == spec["checkpoint"]


def test_h3_variant_checkpoints_are_cataloged(by_filename):
    from comfyui_client import MINIMAX_H3_VARIANTS

    for variant, spec in MINIMAX_H3_VARIANTS.items():
        filename = spec["checkpoint"]
        entry = by_filename.get(filename)
        assert entry, f"variant '{variant}' checkpoint not in catalog: {filename}"
        assert any(variant in str(usage) for usage in entry["used_by"]), (
            f"{filename}: variant '{variant}' not recorded in used_by"
        )


def test_eros_checkpoints_keep_upstream_names(by_filename):
    """Eros v1.0 checkpoints keep the upstream TenStrip names and Civitai source."""
    for filename in (
        "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
        "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors",
        "10Eros_Max_raw_v1.0_ref2va_int8.safetensors",
    ):
        entry = by_filename.get(filename)
        assert entry, f"{filename} missing from catalog"
        sources = entry["sources"]
        assert any(
            "civitai" in str(key).lower() or "civitai" in str(value).lower()
            for key, value in sources.items()
        ), f"{filename}: no Civitai source recorded"


def test_sulphur_checkpoints_are_cataloged_with_upstream_source(by_filename):
    for filename, hf_path, size_gb, quantization in (
        ("s3.safetensors", "s3.safetensors", 40.23, "unknown"),
        (
            "s3_w4a8.safetensors",
            "quantized/s3_w4a8.safetensors",
            11.43,
            "w4a8",
        ),
    ):
        entry = by_filename.get(filename)
        assert entry, f"{filename} missing from catalog"
        assert entry["family"] == "minimax_h3"
        assert entry["size_gb"] == size_gb
        assert entry["quantization"] == quantization
        assert entry["sources"]["hf_upstream"] == {
            "repo": "SulphurAI/Sulphur-3",
            "path": hf_path,
        }
        assert entry["available_on"]["runpod_h3_worker"] == "on_demand_download"

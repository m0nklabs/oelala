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
CATALOG_MD_PATH = PROJECT_ROOT / "docs" / "MODEL_CATALOG.md"
LORA_REGISTRY_PATH = PROJECT_ROOT / "docs" / "lora_registry.yaml"
GENERATOR_PATH = PROJECT_ROOT / "scripts" / "build_model_catalog.py"
HANDLER_PATH = PROJECT_ROOT / "deploy" / "runpod-minimax-h3" / "handler.py"
CURATED_KEYS = [
    "recommended_strength",
    "strength_range",
    "trigger_words",
    "trigger_mode",
    "trigger_examples",
    "usage_notes",
]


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


@pytest.fixture(scope="module")
def catalog_module():
    spec = importlib.util.spec_from_file_location(
        "build_model_catalog_generator", GENERATOR_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def lora_registry():
    assert LORA_REGISTRY_PATH.exists(), "docs/lora_registry.yaml is missing"
    entries = yaml.safe_load(LORA_REGISTRY_PATH.read_text())
    assert entries, "lora registry has no entries"
    return {entry["filename"]: entry for entry in entries}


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


def test_flat_private_mirror_loras_merge_by_basename(
    catalog_module, monkeypatch, tmp_path
):
    """Root-level files in the private LoRA mirror must not crash classify().

    The mirror has flat '.safetensors' files without a target subdirectory;
    they merge into the matching local LoRA entry by basename and unmatched
    files are skipped, while nested mirror-only files keep their own entry.
    """
    monkeypatch.setattr(catalog_module, "resolve_local_comfy_root", lambda: tmp_path)
    monkeypatch.setattr(catalog_module, "load_env_token", lambda: None)
    monkeypatch.setattr(catalog_module, "load_backends", lambda: [])
    monkeypatch.setattr(
        catalog_module,
        "scan_local_models",
        lambda comfy_root: {
            "loras/Cumtube-000020.safetensors": {"size": 114436620},
        },
    )
    monkeypatch.setattr(catalog_module, "scan_extra_model_roots", lambda root: {})
    monkeypatch.setattr(catalog_module, "load_lora_usage_registry", lambda: {})

    def fake_list_hf_repo(repo, token):
        if repo == catalog_module.HF_PRIVATE_LORAS_REPO:
            return {
                "Cumtube-000020.safetensors": 114436620,
                "mirror_only_flat.safetensors": 4096,
                "ltx/DR34ML4Y_LTXXX_PREVIEW_RC1.safetensors": 1233512760,
                ".gitattributes": 1519,
            }
        return {}

    monkeypatch.setattr(
        catalog_module,
        "list_hf_repo",
        fake_list_hf_repo,
    )

    catalog = catalog_module.build_catalog()
    by_filename = {entry["filename"]: entry for entry in catalog["entries"]}

    cumtube = by_filename["Cumtube-000020.safetensors"]
    assert cumtube["role"] == "lora"
    assert cumtube["sources"]["private_mirror"] == {
        "repo": catalog_module.HF_PRIVATE_LORAS_REPO,
        "path": "Cumtube-000020.safetensors",
    }
    assert "mirror_only_flat.safetensors" not in by_filename
    nested = by_filename["DR34ML4Y_LTXXX_PREVIEW_RC1.safetensors"]
    assert nested["target_dir"] == "ltx"
    assert nested["sources"]["private_mirror"]["path"].startswith("ltx/")


def test_curated_lora_facts_use_stable_defaults(catalog_module):
    facts = catalog_module.curated_lora_facts(
        {"trigger_mode": " required ", "usage_notes": "  do the thing \n"}
    )
    assert list(facts) == CURATED_KEYS
    assert facts["recommended_strength"] == 1.0
    assert facts["strength_range"] == [0.5, 1.2]
    assert facts["trigger_words"] == []
    assert facts["trigger_mode"] == "required"
    assert facts["trigger_examples"] == []
    assert facts["usage_notes"] == "do the thing"


def test_registry_index_matches_path_and_basename(catalog_module):
    registry = catalog_module.load_lora_usage_registry()
    path_key = "minimax-h3/PLORA_H3_V2-step00006300.safetensors"
    assert registry[path_key]["trigger_words"] == ["PENISLORA"]
    assert registry["PLORA_H3_V2-step00006300.safetensors"] is registry[path_key]


def test_build_catalog_propagates_curated_facts_to_markdown(
    catalog_module, monkeypatch, tmp_path
):
    """The generator itself (not only committed artifacts) carries curated facts."""
    curated_entry = {
        "filename": "minimax-h3/test_curated.safetensors",
        "base_model": "minimax_h3",
        "trigger_words": ["TRIGGER_A", "TRIGGER_B"],
        "trigger_mode": "required",
        "trigger_examples": ["TRIGGER_A, a test prompt"],
        "recommended_strength": 0.8,
        "strength_range": [0.4, 1.0],
        "usage_notes": "  curated test note \n",
        "source_url": "https://civitai.com/models/12345",
        "civitai_model_id": 12345,
    }
    monkeypatch.setattr(catalog_module, "resolve_local_comfy_root", lambda: tmp_path)
    monkeypatch.setattr(catalog_module, "load_env_token", lambda: None)
    monkeypatch.setattr(catalog_module, "load_backends", lambda: [])
    monkeypatch.setattr(
        catalog_module,
        "scan_local_models",
        lambda comfy_root: {"loras/test_curated.safetensors": {"size": 123456789}},
    )
    monkeypatch.setattr(catalog_module, "scan_extra_model_roots", lambda root: {})
    monkeypatch.setattr(
        catalog_module,
        "load_lora_usage_registry",
        lambda: {
            "minimax-h3/test_curated.safetensors": curated_entry,
            "test_curated.safetensors": curated_entry,
        },
    )
    monkeypatch.setattr(catalog_module, "list_hf_repo", lambda repo, token: {})

    catalog = catalog_module.build_catalog()
    entries = [
        e for e in catalog["entries"] if e["filename"] == "test_curated.safetensors"
    ]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["family"] == "minimax_h3"
    assert entry["sources"]["civitai"] == {"model_id": "12345"}
    assert entry["sources"]["civitai_page"] == {
        "url": "https://civitai.com/models/12345"
    }
    assert entry["curated"] == {
        "recommended_strength": 0.8,
        "strength_range": [0.4, 1.0],
        "trigger_words": ["TRIGGER_A", "TRIGGER_B"],
        "trigger_mode": "required",
        "trigger_examples": ["TRIGGER_A, a test prompt"],
        "usage_notes": "curated test note",
    }
    assert "curated usage metadata in docs/lora_registry.yaml" in entry["used_by"]

    markdown = catalog_module.render_marketing(catalog)
    assert "## Curated LoRA settings" in markdown
    assert (
        "| test_curated.safetensors | minimax_h3 | TRIGGER_A, TRIGGER_B | required | 0.80 | 0.40-1.00 |"
        in markdown
    )


def test_issue_495_registry_entries(lora_registry):
    detailed = lora_registry["minimax-h3/detailed_penis_H3_v1.safetensors"]
    assert detailed["base_model"] == "minimax_h3"
    assert detailed["creator"] == "jesse_i666"
    assert detailed["version"] == "v1.0"
    assert detailed["source_url"] == "https://civitai.com/models/3054540"
    assert detailed["civitai_model_id"] == 3054540
    assert detailed["trigger_words"] == []
    assert detailed["trigger_mode"] == "none"
    assert detailed["recommended_strength"] == 1.0
    assert detailed["strength_range"] == [0.6, 1.0]
    assert detailed["noise_type"] == "single"
    assert detailed["paired_with"] is None
    assert detailed["modes"] == ["t2v", "i2v"]
    assert detailed["last_checked"] == "2027-01-01"
    assert "T2V" in detailed["usage_notes"]
    assert "0.60" in detailed["usage_notes"] and "0.90-1.00" in detailed["usage_notes"]

    penis = lora_registry["minimax-h3/PLORA_H3_V2-step00006300.safetensors"]
    assert penis["base_model"] == "minimax_h3"
    assert penis["creator"] == "misterxrex"
    assert penis["version"] == "v1.1"
    assert penis["source_url"] == "https://civitai.com/models/2895526"
    assert penis["civitai_model_id"] == 2895526
    assert penis["trigger_words"] == ["PENISLORA"]
    assert penis["trigger_mode"] == "required"
    assert len(penis["trigger_examples"]) == 3
    assert all("PENISLORA" in ex for ex in penis["trigger_examples"])
    assert penis["recommended_strength"] == 1.0
    assert penis["strength_range"] == [0.5, 1.2]
    assert penis["noise_type"] == "single"
    assert penis["paired_with"] is None
    assert penis["modes"] == ["t2v", "i2v"]
    assert penis["last_checked"] == "2027-01-01"
    notes = penis["usage_notes"]
    assert "POV" in notes and "no audio" in notes
    assert "153 images" in notes and "198 video clips" in notes
    assert "no strength guidance" in notes


def test_catalog_carries_curated_lora_settings(by_filename):
    curated_entries = [e for e in by_filename.values() if e.get("curated")]
    assert curated_entries, "no LoRA entry carries curated registry metadata"
    for entry in curated_entries:
        assert entry["role"] == "lora"
        assert list(entry["curated"]) == CURATED_KEYS

    detailed = by_filename["detailed_penis_H3_v1.safetensors"]
    assert detailed["family"] == "minimax_h3"
    assert detailed["sources"]["civitai"] == {"model_id": "3054540"}
    assert detailed["curated"]["recommended_strength"] == 1.0
    assert detailed["curated"]["strength_range"] == [0.6, 1.0]
    assert detailed["curated"]["trigger_words"] == []
    assert detailed["curated"]["trigger_mode"] == "none"

    penis = by_filename["PLORA_H3_V2-step00006300.safetensors"]
    assert penis["family"] == "minimax_h3"
    assert penis["sources"]["civitai"] == {"model_id": "2895526"}
    assert penis["curated"]["trigger_words"] == ["PENISLORA"]
    assert penis["curated"]["trigger_mode"] == "required"
    assert len(penis["curated"]["trigger_examples"]) == 3
    assert penis["curated"]["recommended_strength"] == 1.0
    assert penis["curated"]["strength_range"] == [0.5, 1.2]

    all_in_one = by_filename["MMH3_AllInOne-000004.comfy.safetensors"]
    assert all_in_one["curated"]["trigger_mode"] == "natural_language"
    assert all_in_one["curated"]["trigger_examples"]


def test_markdown_surfaces_curated_lora_settings():
    markdown = CATALOG_MD_PATH.read_text()
    assert "## Curated LoRA settings" in markdown
    assert (
        "| detailed_penis_H3_v1.safetensors | minimax_h3 | — | none | 1.00 | 0.60-1.00 |"
        in markdown
    )
    assert (
        "| PLORA_H3_V2-step00006300.safetensors | minimax_h3 | PENISLORA | required | 1.00 | 0.50-1.20 |"
        in markdown
    )

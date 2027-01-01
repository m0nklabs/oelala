"""Contract tests for the public read-only ``GET /v2/catalog`` endpoint.

Pins the response shape, known entries (adapters, MiniMax-H3 variants, LoRAs,
inventory), filters, no-auth behaviour and deterministic output. No network,
database, ComfyUI or GPU is used: the adapter registry is built with dummy
callables and the LoRA scanner is stubbed unless a test opts into fake scanned
records.
"""

import inspect
import json
import os
import re
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

backend_dir = Path(__file__).parent.parent / "src" / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LORA_REGISTRY_PATH = PROJECT_ROOT / "docs" / "lora_registry.yaml"
MODEL_CATALOG_PATH = PROJECT_ROOT / "docs" / "model_catalog.yaml"

PRIVATE_IP_RE = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r")\b"
)


async def _forbidden_current_user(*args, **kwargs):
    raise AssertionError("the public catalog must not resolve a user")


async def _fake_submit(*args, **kwargs):
    return None


@pytest.fixture
def catalog_env(monkeypatch):
    """Isolated catalog app: deterministic compute inventory and empty scanner."""
    import generation.catalog as catalog
    import generation.compute_backends as compute_backends
    import generation.v2_api as v2_api
    from generation.factory import create_registry
    from generation.router import GenerationRouter

    monkeypatch.delenv("OELALA_MODEL_CATALOG_PATH", raising=False)
    for name in list(os.environ):
        if name.startswith(("COMPUTE_NODE_", "COMFYUI_WINDOWS_")):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        compute_backends,
        "_json_path",
        Path("/nonexistent/catalog-test/backends.json"),
    )
    compute_backends._loaded = False
    compute_backends._backends = []

    registry = create_registry(
        comfyui_client_fn=object,
        submit_to_runpod_fn=_fake_submit,
        face_service_mod=object(),
    )
    # Registry entries only: never depend on LoRA files present on the host.
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [])

    gen_router = GenerationRouter(registry)
    v2_api.init_v2_api(
        registry=registry,
        gen_router=gen_router,
        get_current_user=_forbidden_current_user,
    )
    app = FastAPI()
    app.include_router(v2_api.router)
    client = TestClient(app)
    yield client, registry, catalog
    compute_backends._loaded = False
    compute_backends._backends = []


def _catalog(client, **params):
    response = client.get("/v2/catalog", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _serialized(payload):
    return json.dumps(payload, sort_keys=True)


# ---------------------------------------------------------------------------
# Shape, known entries and source-of-truth parity
# ---------------------------------------------------------------------------


def test_catalog_top_level_contract(catalog_env):
    client, _registry, _catalog_module = catalog_env
    response = client.get("/v2/catalog")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {
        "schema_version",
        "filters",
        "enums",
        "request_schema",
        "retired_model_families",
        "adapters",
        "loras",
        "inventory",
        "counts",
    }
    assert data["schema_version"] == "1.0"
    assert data["filters"] == {"family": None, "role": "all"}
    assert data["counts"] == {
        "adapters": len(data["adapters"]),
        "loras": len(data["loras"]),
        "inventory": len(data["inventory"]["entries"]),
    }
    assert data["counts"]["adapters"] == 22
    assert data["counts"]["loras"] == 78
    assert data["counts"]["inventory"] == 230

    enums = data["enums"]
    assert enums["operation"] == [
        "generate",
        "transform",
        "edit",
        "upscale",
        "interpolate",
        "swap",
        "caption",
        "lipsync",
        "inpaint",
    ]
    assert enums["media_type"] == ["image", "video", "audio", "text"]
    assert enums["compute_target"] == ["local", "cloud", "auto"]
    assert enums["lora_format"] == ["none", "single", "dual"]
    assert data["retired_model_families"]["wan22"] == "Wan 2.2"

    schema = data["request_schema"]
    assert set(schema["required"]) == {"operation", "target_type"}
    for field_name in (
        "operation",
        "target_type",
        "prompt",
        "negative_prompt",
        "seed",
        "steps",
        "cfg",
        "width",
        "height",
        "frames",
        "loras",
        "model_variant",
        "quality_mode",
    ):
        assert field_name in schema["properties"]
    assert schema["properties"]["seed"]["default"] == -1
    assert schema["properties"]["prompt"]["default"] == ""


def test_catalog_adapter_entry_contract(catalog_env):
    client, _registry, _catalog_module = catalog_env
    data = _catalog(client)
    adapters = {adapter["name"]: adapter for adapter in data["adapters"]}
    assert [adapter["name"] for adapter in data["adapters"]] == sorted(adapters)
    assert set(adapters) == {
        "cloud-i2i-edit",
        "flux-local-t2i",
        "flux2-local-t2i",
        "krea2-local-t2i",
        "local-caption-image",
        "local-caption-video",
        "local-faceswap",
        "local-faceswap-video",
        "local-i2i-transform",
        "local-inpaint",
        "local-interpolate",
        "local-lipsync",
        "local-mmaudio",
        "local-upscale-image",
        "local-upscale-video",
        "local-voice-clone",
        "ltx23-cloud-i2v",
        "ltx23-cloud-t2v",
        "minimax-h3-cloud-i2v",
        "minimax-h3-cloud-r2v",
        "minimax-h3-cloud-t2v",
        "sdxl-local-t2i",
    }
    expected_keys = {
        "name",
        "model_family",
        "supported_ops",
        "input_types",
        "output_type",
        "compute",
        "lora_format",
        "constraints",
        "parameters",
        "credit_cost_hint",
        "deprecated",
        "model_variants",
    }
    for adapter in data["adapters"]:
        assert set(adapter) == expected_keys

    sdxl = adapters["sdxl-local-t2i"]
    assert sdxl["model_family"] == "sdxl"
    assert sdxl["supported_ops"] == ["generate"]
    assert sdxl["input_types"] == ["text"]
    assert sdxl["output_type"] == "image"
    assert sdxl["compute"] == "local"
    assert sdxl["lora_format"] == "single"
    assert sdxl["credit_cost_hint"] == 1
    assert sdxl["deprecated"] is False
    assert sdxl["model_variants"] == []
    assert sdxl["parameters"]["steps"] == {
        "type": "integer",
        "default": 30,
        "minimum": 10,
        "maximum": 100,
    }
    assert sdxl["parameters"]["cfg"] == {"type": "number", "default": 7.5}
    assert sdxl["parameters"]["width"]["minimum"] == 512
    assert sdxl["parameters"]["width"]["maximum"] == 2048
    assert sdxl["parameters"]["width"]["multiple_of"] == 64
    assert sdxl["parameters"]["loras"] == {
        "type": "array",
        "max_items": 3,
        "format": "single",
    }

    minimax = adapters["minimax-h3-cloud-t2v"]
    assert minimax["model_family"] == "minimax_h3"
    assert minimax["supported_ops"] == ["generate"]
    assert minimax["input_types"] == ["text"]
    assert minimax["output_type"] == "video"
    assert minimax["compute"] == "cloud"
    assert minimax["credit_cost_hint"] == 8
    assert minimax["parameters"]["steps"] == {
        "type": "integer",
        "default": 20,
        "minimum": 8,
        "maximum": 50,
    }
    assert minimax["parameters"]["fps"]["allowed"] == [24]
    assert minimax["parameters"]["model_variant"] == {
        "type": "string",
        "allowed": [
            "official",
            "eros",
            "eros_int8_turbo",
            "eros_int8",
            "dasiwa_turbo",
            "dasiwa",
            "sulphur",
            "sulphur_w4a8",
        ],
    }

    ltx = adapters["ltx23-cloud-t2v"]
    assert ltx["credit_cost_hint"] == 8
    assert ltx["parameters"]["fps"]["allowed"] == [25]
    assert ltx["parameters"]["aspect_ratio"]["allowed"][0] == "9:16"

    r2v = adapters["minimax-h3-cloud-r2v"]
    assert r2v["parameters"]["reference_inputs"] == {
        "supports_reference_lists": True,
        "requires_visual_reference": True,
        "max_total_inputs": 12,
        "max_total_input_bytes": 256 * 1024 * 1024,
    }
    assert r2v["parameters"]["input_images"]["max_items"] == 9
    assert r2v["parameters"]["input_videos"]["max_items"] == 3
    assert r2v["parameters"]["input_audios"]["max_items"] == 3
    assert r2v["credit_cost_hint"] == 5


def test_minimax_variants_match_source_of_truth(catalog_env):
    client, _registry, _catalog_module = catalog_env
    from comfyui_client import MINIMAX_H3_VARIANTS

    data = _catalog(client, family="minimax_h3")
    minimax_adapters = [
        a for a in data["adapters"] if a["model_family"] == "minimax_h3"
    ]
    assert minimax_adapters
    expected_keys = list(MINIMAX_H3_VARIANTS)
    for adapter in minimax_adapters:
        variants = {variant["key"]: variant for variant in adapter["model_variants"]}
        assert list(variants) == expected_keys
        assert {"sulphur", "sulphur_w4a8"} <= set(variants)
        assert variants["sulphur"]["checkpoint"] == "s3.safetensors"
        assert variants["sulphur"]["supports_r2v"] is False
        assert variants["sulphur"]["min_steps"] == 20
        assert variants["official"]["supports_r2v"] is True
        for key, spec in MINIMAX_H3_VARIANTS.items():
            assert variants[key]["checkpoint"] == spec["checkpoint"]
            assert variants[key]["turbo"] == bool(spec.get("turbo", False))
            assert variants[key]["supports_r2v"] == bool(spec.get("supports_r2v", True))


def test_credit_cost_hints_come_from_the_estimate_source(catalog_env):
    client, _registry, _catalog_module = catalog_env
    data = _catalog(client)
    adapters = [
        adapter
        for adapter in data["adapters"]
        if not adapter["parameters"]["reference_inputs"]["requires_visual_reference"]
    ]
    checked = 0
    for adapter in adapters:
        assert isinstance(adapter["credit_cost_hint"], int)
        response = client.post(
            "/v2/estimate",
            json={
                "operation": adapter["supported_ops"][0],
                "target_type": adapter["output_type"],
                "adapter_hint": adapter["name"],
            },
        )
        assert response.status_code == 200, (adapter["name"], response.text)
        assert response.json()["credits_required"] == adapter["credit_cost_hint"]
        checked += 1
    assert checked == 21  # every adapter except the reference-requiring R2V one

    r2v = next(a for a in data["adapters"] if a["name"] == "minimax-h3-cloud-r2v")
    assert r2v["credit_cost_hint"] == 5
    response = client.post(
        "/v2/estimate",
        json={
            "operation": "generate",
            "target_type": "video",
            "adapter_hint": "minimax-h3-cloud-r2v",
        },
    )
    assert response.status_code == 400


def test_catalog_lora_entry_contract(catalog_env):
    client, _registry, _catalog_module = catalog_env
    data = _catalog(client, role="loras")
    assert data["counts"] == {"adapters": 0, "loras": 78, "inventory": 0}
    loras = {lora["path"]: lora for lora in data["loras"]}
    assert [lora["path"] for lora in data["loras"]] == sorted(
        loras, key=lambda value: (value.casefold(), value)
    )
    expected_keys = {
        "path",
        "filename",
        "display_name",
        "base_model",
        "deprecated",
        "has_registry",
        "installed",
        "modes",
        "trigger_words",
        "trigger_mode",
        "trigger_format",
        "trigger_examples",
        "recommended_strength",
        "strength_range",
        "source_url",
        "civitai_model_id",
        "creator",
        "version",
        "noise_type",
        "paired_with",
        "usage_notes",
        "last_checked",
        "nsfw",
        "license",
        "category",
        "size_mb",
        "quantization",
        "size_gb",
        "available_on",
        "sources",
    }
    for lora in data["loras"]:
        assert set(lora) == expected_keys
        assert "full_path" not in lora

    ltx = loras["ltx/DR34ML4Y_LTXXX_PREVIEW_RC1.safetensors"]
    assert ltx["filename"] == "DR34ML4Y_LTXXX_PREVIEW_RC1.safetensors"
    assert ltx["display_name"] == "DR34ML4Y All-In-One NSFW (LTX 2.3)"
    assert ltx["base_model"] == "ltx"
    assert ltx["has_registry"] is True
    assert ltx["installed"] is False
    assert ltx["deprecated"] is False
    assert ltx["modes"] == ["i2v", "t2v"]
    assert ltx["trigger_mode"] == "required"
    assert ltx["trigger_words"] == [
        "m15510n4ry",
        "bl0wj0b",
        "d0ubl3_bj",
        "d0gg1e",
        "c0wg1rl",
    ]
    assert len(ltx["trigger_examples"]) == 5
    assert ltx["recommended_strength"] == 1.0
    assert ltx["strength_range"] == [0.8, 1.2]
    assert ltx["source_url"] == "https://civitai.com/models/1811313"
    assert ltx["civitai_model_id"] == 1811313
    assert ltx["nsfw"] is True
    assert ltx["license"] is None
    assert ltx["quantization"] == "unknown"
    assert ltx["size_gb"] == pytest.approx(1.23)
    assert ltx["available_on"]["local_comfyui_ai_kvm2"] is True
    assert ltx["sources"]["civitai"]["model_id"] == "1811313"

    required = loras["minimax-h3/PLORA_H3_V2-step00006300.safetensors"]
    assert required["base_model"] == "minimax_h3"
    assert required["trigger_words"] == ["PENISLORA"]
    assert required["trigger_mode"] == "required"
    assert required["modes"] == ["t2v", "i2v"]

    legacy = loras["23High noise-Cumshot Aesthetics.safetensors"]
    assert legacy["base_model"] == "wan2.2"
    assert legacy["deprecated"] is True
    assert legacy["noise_type"] == "high"
    assert legacy["paired_with"] == "56Low noise-Cumshot Aesthetics.safetensors"

    assert loras["krea2/KNP_000003000.safetensors"]["nsfw"] is True
    assert loras["ltx/head_swap_v3_rank_adaptive_fro_098.safetensors"]["nsfw"] is None
    assert loras["Add_Details_v1.2(1).safetensors"]["license"] is None


def test_registry_entries_match_lora_registry_yaml(catalog_env):
    client, _registry, _catalog_module = catalog_env
    import yaml

    raw_registry = yaml.safe_load(LORA_REGISTRY_PATH.read_text(encoding="utf-8"))
    catalog_paths = {lora["path"] for lora in _catalog(client, role="loras")["loras"]}
    assert {entry["filename"] for entry in raw_registry} <= catalog_paths


def test_scanned_lora_merges_with_registry_and_adds_unregistered(
    catalog_env, monkeypatch
):
    client, _registry, catalog = catalog_env
    import lora_scanner

    registry_meta = lora_scanner._load_registry()[
        "minimax-h3/PLORA_H3_V2-step00006300.safetensors"
    ]
    installed = lora_scanner.LoRAInfo(
        id="installed-id",
        filename="PLORA_H3_V2-step00006300.safetensors",
        name="Penis Lora V2 (MiniMax-H3)",
        path="minimax-h3/PLORA_H3_V2-step00006300.safetensors",
        full_path="/secret/host/loras/minimax-h3/PLORA_H3_V2-step00006300.safetensors",
        size_bytes=123456789,
        size_mb=117.7,
        modified=1700000000.0,
        category="minimax-h3",
        tags=["minimax_h3"],
        base_model="minimax_h3",
        noise_level="",
        format="",
        rank="",
        registry=registry_meta,
    )
    unregistered = lora_scanner.LoRAInfo(
        id="custom-id",
        filename="custom_lora.safetensors",
        name="Custom Lora",
        path="custom/custom_lora.safetensors",
        full_path="/secret/host/loras/custom/custom_lora.safetensors",
        size_bytes=12582912,
        size_mb=12.0,
        modified=1700000001.0,
        category="custom",
        tags=[],
        base_model="sdxl",
        noise_level="",
        format="",
        rank="",
        registry=None,
    )
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [installed, unregistered])

    data = _catalog(client, role="loras")
    loras = {lora["path"]: lora for lora in data["loras"]}
    assert data["counts"]["loras"] == 79  # 78 registry + 1 unregistered file
    merged = loras["minimax-h3/PLORA_H3_V2-step00006300.safetensors"]
    assert merged["installed"] is True
    assert merged["has_registry"] is True
    assert merged["size_mb"] == pytest.approx(117.7)
    assert merged["trigger_words"] == ["PENISLORA"]

    custom = loras["custom/custom_lora.safetensors"]
    assert custom["installed"] is True
    assert custom["has_registry"] is False
    assert custom["display_name"] == "Custom Lora"
    assert custom["base_model"] == "sdxl"
    assert custom["category"] == "custom"
    assert custom["size_mb"] == pytest.approx(12.0)
    assert custom["nsfw"] is None
    payload = _serialized(data)
    assert "/secret/host" not in payload
    assert "full_path" not in payload


def _make_scanned_lora(**overrides):
    import lora_scanner

    values = {
        "id": "fake-id",
        "filename": "foo.safetensors",
        "name": "Foo",
        "path": "foo.safetensors",
        "full_path": "/secret/host/loras/foo.safetensors",
        "size_bytes": 1048576,
        "size_mb": 1.0,
        "modified": 1700000000.0,
        "category": "root",
        "tags": [],
        "base_model": "",
        "noise_level": "",
        "format": "",
        "rank": "",
        "registry": None,
    }
    values.update(overrides)
    return lora_scanner.LoRAInfo(**values)


def _make_registry_meta(display_name, base_model="sdxl"):
    import lora_scanner

    meta = lora_scanner.LoRARegistry()
    meta.display_name = display_name
    meta.base_model = base_model
    return meta


def test_lora_merge_reserves_exact_matches_before_basename_fallback(
    catalog_env, monkeypatch
):
    client, _registry, catalog = catalog_env
    registry = {
        "a/foo.safetensors": _make_registry_meta("A Foo"),
        "b/foo.safetensors": _make_registry_meta("B Foo"),
    }
    installed = _make_scanned_lora(
        path="b/foo.safetensors",
        name="B Foo",
        base_model="sdxl",
        category="b",
        registry=registry["b/foo.safetensors"],
    )
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [installed])

    data = _catalog(client, role="loras")
    assert data["counts"]["loras"] == 2
    loras = {lora["path"]: lora for lora in data["loras"]}
    assert set(loras) == {"a/foo.safetensors", "b/foo.safetensors"}
    assert loras["a/foo.safetensors"]["installed"] is False
    assert loras["a/foo.safetensors"]["has_registry"] is True
    assert loras["a/foo.safetensors"]["display_name"] == "A Foo"
    assert loras["b/foo.safetensors"]["installed"] is True
    assert loras["b/foo.safetensors"]["display_name"] == "B Foo"
    assert [lora["path"] for lora in data["loras"] if lora["installed"]] == [
        "b/foo.safetensors"
    ]


def test_lora_empty_registry_base_model_keeps_inventory_family(
    catalog_env, monkeypatch
):
    client, _registry, catalog = catalog_env
    registry = {
        "custom/foo.safetensors": _make_registry_meta(
            "Inventory Family LoRA", base_model=""
        )
    }
    inventory = {
        "meta": {"counts": {"entries": 1}},
        "entries": [
            {
                "filename": "foo.safetensors",
                "role": "lora",
                "target_dir": "loras",
                "family": "sdxl",
                "base_model": "sdxl",
                "quantization": "fp16",
                "size_gb": 0.25,
                "sources": {},
                "available_on": {"local_comfyui_ai_kvm2": True},
                "used_by": [],
                "notes": [],
            }
        ],
    }
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_load_model_catalog", lambda: inventory)

    data = _catalog(client, role="loras", family="sdxl")
    assert data["counts"] == {"adapters": 0, "loras": 1, "inventory": 0}
    lora = data["loras"][0]
    assert lora["path"] == "custom/foo.safetensors"
    assert lora["display_name"] == "Inventory Family LoRA"
    assert lora["base_model"] == "sdxl"
    assert lora["quantization"] == "fp16"
    assert lora["size_gb"] == pytest.approx(0.25)
    assert lora["deprecated"] is False


def test_lora_scanner_family_kept_without_inventory(catalog_env, monkeypatch):
    client, _registry, catalog = catalog_env
    meta = _make_registry_meta("Scan Family LoRA", base_model="")
    registry = {"custom/scan_only.safetensors": meta}
    installed = _make_scanned_lora(
        filename="scan_only.safetensors",
        path="custom/scan_only.safetensors",
        name="Scan Family LoRA",
        base_model="sdxl",
        category="custom",
        registry=meta,
    )
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [installed])

    data = _catalog(client, role="loras", family="sdxl")
    assert data["counts"] == {"adapters": 0, "loras": 1, "inventory": 0}
    lora = data["loras"][0]
    assert lora["path"] == "custom/scan_only.safetensors"
    assert lora["base_model"] == "sdxl"
    assert lora["installed"] is True
    assert lora["has_registry"] is True


def test_lora_empty_registry_display_name_keeps_fallback(catalog_env, monkeypatch):
    client, _registry, catalog = catalog_env
    registry = {
        "custom/pretty_name.safetensors": _make_registry_meta("", base_model="sdxl"),
        "custom/scan_named.safetensors": _make_registry_meta("", base_model="sdxl"),
    }
    installed = _make_scanned_lora(
        filename="scan_named.safetensors",
        path="custom/scan_named.safetensors",
        name="Scanner Name",
        base_model="sdxl",
        category="custom",
        registry=registry["custom/scan_named.safetensors"],
    )
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [installed])

    data = _catalog(client, role="loras")
    loras = {lora["path"]: lora for lora in data["loras"]}
    assert loras["custom/pretty_name.safetensors"]["display_name"] == "pretty name"
    assert loras["custom/scan_named.safetensors"]["display_name"] == "Scanner Name"


def test_catalog_inventory_contract(catalog_env):
    client, _registry, _catalog_module = catalog_env
    import yaml

    raw = yaml.safe_load(MODEL_CATALOG_PATH.read_text(encoding="utf-8"))
    data = _catalog(client, role="inventory")
    inventory = data["inventory"]
    assert inventory["source"] == "docs/model_catalog.yaml"
    assert inventory["available"] is True
    assert inventory["source_counts"]["entries"] == len(raw["entries"]) == 230
    assert inventory["source_counts"]["by_role"]["lora"] == 151
    assert data["counts"] == {"adapters": 0, "loras": 0, "inventory": 230}
    assert len(inventory["entries"]) == 230
    assert [entry["filename"] for entry in inventory["entries"]] == sorted(
        (entry["filename"] for entry in inventory["entries"]),
        key=lambda value: (value.casefold(), value),
    )
    expected_keys = {
        "filename",
        "role",
        "target_dir",
        "family",
        "base_model",
        "quantization",
        "size_gb",
        "sources",
        "available_on",
        "used_by",
        "notes",
        "curated",
        "deprecated",
    }
    for entry in inventory["entries"]:
        assert set(entry) == expected_keys
    assert "local_comfyui_root_resolved" not in inventory
    assert "windows_pc_probe" not in inventory

    eros = next(
        entry
        for entry in inventory["entries"]
        if entry["filename"] == "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"
    )
    assert eros["role"] == "diffusion_model"
    assert eros["target_dir"] == "diffusion_models"
    assert eros["family"] == "minimax_h3"
    assert eros["quantization"] == "int8"
    assert eros["size_gb"] == pytest.approx(22.89)
    assert eros["available_on"]["runpod_h3_worker"] == "on_demand_download"
    assert "hf_upstream" in eros["sources"]
    assert eros["deprecated"] is False

    legacy = next(
        entry
        for entry in inventory["entries"]
        if entry["family"] in ("wan22", "wan2_2")
    )
    assert legacy["deprecated"] is True


def test_catalog_missing_inventory_file_degrades(catalog_env, tmp_path, monkeypatch):
    client, _registry, _catalog_module = catalog_env
    monkeypatch.setenv(
        "OELALA_MODEL_CATALOG_PATH", str(tmp_path / "does-not-exist.yaml")
    )
    data = _catalog(client)
    assert data["inventory"]["available"] is False
    assert data["inventory"]["entries"] == []
    assert data["inventory"]["source_counts"] == {}
    assert data["counts"]["inventory"] == 0
    assert data["counts"]["adapters"] == 22
    assert data["counts"]["loras"] == 78


# ---------------------------------------------------------------------------
# Filters, auth, determinism and safe data
# ---------------------------------------------------------------------------


def test_family_filter_applies_across_sections(catalog_env):
    client, _registry, _catalog_module = catalog_env
    minimax = _catalog(client, family="MINIMAX_H3")
    assert minimax["filters"] == {"family": "minimax_h3", "role": "all"}
    assert {a["model_family"] for a in minimax["adapters"]} == {"minimax_h3"}
    assert {l["base_model"] for l in minimax["loras"]} == {"minimax_h3"}
    assert {e["family"] for e in minimax["inventory"]["entries"]} == {"minimax_h3"}
    assert minimax["counts"] == {"adapters": 3, "loras": 7, "inventory": 29}

    ltx = _catalog(client, family="ltx")
    assert ltx["filters"]["family"] == "ltx"
    assert {a["model_family"] for a in ltx["adapters"]} == {"ltx"}
    assert {l["base_model"] for l in ltx["loras"]} == {"ltx"}
    assert {e["family"] for e in ltx["inventory"]["entries"]} == {"ltx", "ltx23"}
    assert ltx["counts"] == {"adapters": 2, "loras": 8, "inventory": 21}
    assert _catalog(client, family="ltx23")["counts"] == ltx["counts"]

    wan = _catalog(client, family="wan2.2")
    assert wan["filters"]["family"] == "wan22"
    assert wan["adapters"] == []
    assert {l["base_model"] for l in wan["loras"]} == {"wan2.2"}
    assert all(lora["deprecated"] is True for lora in wan["loras"])
    assert {e["family"] for e in wan["inventory"]["entries"]} == {
        "wan22",
        "wan2_2",
    }
    assert all(entry["deprecated"] is True for entry in wan["inventory"]["entries"])
    assert wan["counts"] == {"adapters": 0, "loras": 33, "inventory": 42}

    unknown = _catalog(client, family="no_such_family")
    assert unknown["filters"]["family"] == "no_such_family"
    assert unknown["counts"] == {"adapters": 0, "loras": 0, "inventory": 0}
    assert unknown["adapters"] == []
    assert unknown["loras"] == []
    assert unknown["inventory"]["entries"] == []


def test_role_filter_selects_sections(catalog_env):
    client, _registry, _catalog_module = catalog_env
    adapters = _catalog(client, role="adapters")
    assert adapters["counts"] == {"adapters": 22, "loras": 0, "inventory": 0}
    assert adapters["loras"] == []
    assert adapters["inventory"]["entries"] == []
    assert adapters["inventory"]["available"] is True

    loras = _catalog(client, role="loras")
    assert loras["counts"] == {"adapters": 0, "loras": 78, "inventory": 0}
    assert loras["inventory"]["entries"] == []

    inventory = _catalog(client, role="inventory")
    assert inventory["counts"] == {"adapters": 0, "loras": 0, "inventory": 230}

    combined = _catalog(client, family="minimax_h3", role="loras")
    assert combined["counts"] == {"adapters": 0, "loras": 7, "inventory": 0}
    assert combined["filters"] == {"family": "minimax_h3", "role": "loras"}

    assert _catalog(client, role="all") == _catalog(client)
    assert client.get("/v2/catalog", params={"role": "bogus"}).status_code == 422


def test_catalog_is_public_and_has_no_auth_dependency(catalog_env):
    client, _registry, _catalog_module = catalog_env
    # The injected current-user stub raises if called; a plain GET (no
    # Authorization header) must still succeed and never resolve a user.
    response = client.get("/v2/catalog")
    assert response.status_code == 200
    operation = client.app.openapi()["paths"]["/v2/catalog"]["get"]
    assert not operation.get("security")
    parameters = {parameter["name"]: parameter for parameter in operation["parameters"]}
    assert set(parameters) == {"family", "role"}
    assert set(parameters["role"]["schema"]["anyOf"][0]["enum"]) == {
        "all",
        "adapters",
        "loras",
        "inventory",
    }


def test_catalog_route_is_sync_for_threadpool_dispatch():
    import generation.v2_api as v2_api

    # Sync route handlers run in FastAPI's thread pool, so cold YAML parsing
    # and the scanner's first-use scan cannot block the event loop.
    assert not inspect.iscoroutinefunction(v2_api.v2_catalog)


def test_catalog_uninitialized_returns_503(catalog_env, monkeypatch):
    client, _registry, _catalog_module = catalog_env
    import generation.v2_api as v2_api

    monkeypatch.setattr(v2_api, "_registry", None)
    response = client.get("/v2/catalog")
    assert response.status_code == 503
    assert response.json()["detail"] == "V2 API not initialized"


def test_catalog_output_is_deterministic(catalog_env):
    client, _registry, _catalog_module = catalog_env
    first = client.get("/v2/catalog").json()
    second = client.get("/v2/catalog").json()
    assert first == second
    assert _serialized(first) == _serialized(second)
    assert all(key not in first for key in ("generated_at", "timestamp", "updated_at"))
    filtered_first = client.get("/v2/catalog", params={"family": "ltx"}).json()
    filtered_second = client.get("/v2/catalog", params={"family": "ltx"}).json()
    assert filtered_first == filtered_second


def test_model_catalog_yaml_reads_are_cached_by_mtime(tmp_path, monkeypatch):
    import generation.catalog as catalog

    path = tmp_path / "model_catalog.yaml"
    path.write_text(MODEL_CATALOG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("OELALA_MODEL_CATALOG_PATH", str(path))
    calls = {"n": 0}
    real_safe_load = catalog.yaml.safe_load

    def counting_safe_load(stream):
        calls["n"] += 1
        return real_safe_load(stream)

    monkeypatch.setattr(catalog.yaml, "safe_load", counting_safe_load)
    first = catalog._load_model_catalog()
    second = catalog._load_model_catalog()
    assert first is second
    assert calls["n"] == 1
    assert first["meta"]["counts"]["entries"] == 230

    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 5))
    third = catalog._load_model_catalog()
    assert third is not first
    assert calls["n"] == 2


def test_lora_registry_reads_are_cached_by_mtime(tmp_path, monkeypatch):
    import generation.catalog as catalog

    path = tmp_path / "lora_registry.yaml"
    path.write_text(LORA_REGISTRY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(catalog.lora_scanner, "REGISTRY_PATH", path)
    monkeypatch.setattr(catalog, "_LORA_REGISTRY_CACHE", {})
    original_loader = catalog.lora_scanner._load_registry
    calls = {"n": 0}

    def counting_loader():
        calls["n"] += 1
        return original_loader()

    monkeypatch.setattr(catalog.lora_scanner, "_load_registry", counting_loader)
    first = catalog._load_lora_registry()
    second = catalog._load_lora_registry()
    assert first is second
    assert "ltx/DR34ML4Y_LTXXX_PREVIEW_RC1.safetensors" in first
    assert calls["n"] == 1

    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 5))
    third = catalog._load_lora_registry()
    assert third is not first
    assert calls["n"] == 2


def test_catalog_exposes_no_private_addresses_or_host_paths(catalog_env):
    client, _registry, _catalog_module = catalog_env
    payload = _serialized(client.get("/v2/catalog").json())
    assert not PRIVATE_IP_RE.search(payload)
    for forbidden in (
        "localhost",
        "127.0.0.1",
        "/home/",
        "/tmp/",
        "full_path",
        "http://",
        ".invalid",
    ):
        assert forbidden not in payload, f"catalog payload contains {forbidden!r}"

    urls = set(re.findall(r"https?://[^\s\"'\\]+", payload))
    assert urls, "expected public source URLs in curated LoRA metadata"
    for url in urls:
        host = url.split("/", 3)[2]
        assert host in {"civitai.com", "huggingface.co"}, host


def test_private_ip_regex_covers_all_private_ranges():
    for address in (
        "10.0.0.1",
        "10.255.255.255",
        "192.168.1.2",
        "172.16.1.2",
        "172.31.255.255",
    ):
        assert PRIVATE_IP_RE.search(address), address
    for address in (
        "192.168.1",
        "172.15.0.1",
        "172.32.0.1",
        "8.8.8.8",
        "11.0.0.1",
    ):
        assert not PRIVATE_IP_RE.search(address), address


def test_lora_inventory_enrichment_rejects_cross_family_filename_collision(
    catalog_env, monkeypatch
):
    client, _registry, catalog = catalog_env
    meta = _make_registry_meta("SDXL Foo", base_model="sdxl")
    registry = {"sdxl/foo.safetensors": meta}
    installed = _make_scanned_lora(
        filename="foo.safetensors",
        path="sdxl/foo.safetensors",
        name="SDXL Foo",
        base_model="sdxl",
        category="sdxl",
        registry=meta,
    )
    inventory = {
        "meta": {"counts": {"entries": 1}},
        "entries": [
            {
                "filename": "foo.safetensors",
                "role": "lora",
                "target_dir": "loras",
                "family": "minimax_h3",
                "base_model": "minimax_h3",
                "quantization": "int8",
                "size_gb": 22.89,
                "sources": {"hf_upstream": "https://example.invalid/model"},
                "available_on": {"runpod_h3_worker": "on_demand_download"},
                "used_by": [],
                "notes": [],
            }
        ],
    }
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [installed])
    monkeypatch.setattr(catalog, "_load_model_catalog", lambda: inventory)

    data = _catalog(client, role="loras", family="sdxl")
    assert data["counts"] == {"adapters": 0, "loras": 1, "inventory": 0}
    lora = data["loras"][0]
    assert lora["path"] == "sdxl/foo.safetensors"
    assert lora["base_model"] == "sdxl"
    assert lora["installed"] is True
    assert lora["quantization"] is None
    assert lora["size_gb"] is None
    assert lora["available_on"] == {}
    assert lora["sources"] == {}


def test_lora_inventory_enrichment_uses_scanner_family_for_compatibility(
    catalog_env, monkeypatch
):
    client, _registry, catalog = catalog_env
    registry = {
        "custom/mismatch.safetensors": _make_registry_meta(
            "Scanner Family Mismatch", base_model=""
        ),
        "custom/match.safetensors": _make_registry_meta(
            "Scanner Family Match", base_model=""
        ),
    }
    mismatch = _make_scanned_lora(
        filename="mismatch.safetensors",
        path="custom/mismatch.safetensors",
        name="Scanner Family Mismatch",
        base_model="sdxl",
        category="custom",
        registry=registry["custom/mismatch.safetensors"],
    )
    match = _make_scanned_lora(
        id="match-id",
        filename="match.safetensors",
        path="custom/match.safetensors",
        name="Scanner Family Match",
        base_model="sdxl",
        category="custom",
        registry=registry["custom/match.safetensors"],
    )
    inventory = {
        "meta": {"counts": {"entries": 2}},
        "entries": [
            {
                "filename": "mismatch.safetensors",
                "role": "lora",
                "target_dir": "loras",
                "family": "minimax_h3",
                "base_model": "minimax_h3",
                "quantization": "int8",
                "size_gb": 22.89,
                "sources": {"hf_upstream": "https://example.invalid/mismatch"},
                "available_on": {"runpod_h3_worker": "on_demand_download"},
                "used_by": [],
                "notes": [],
            },
            {
                "filename": "match.safetensors",
                "role": "lora",
                "target_dir": "loras",
                "family": "SDXL",
                "base_model": "SDXL",
                "quantization": "fp16",
                "size_gb": 0.25,
                "sources": {"hf_upstream": "https://example.invalid/match"},
                "available_on": {"local_comfyui_ai_kvm2": True},
                "used_by": [],
                "notes": [],
            },
        ],
    }
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [mismatch, match])
    monkeypatch.setattr(catalog, "_load_model_catalog", lambda: inventory)

    data = _catalog(client, role="loras", family="sdxl")
    loras = {lora["path"]: lora for lora in data["loras"]}
    assert set(loras) == {
        "custom/mismatch.safetensors",
        "custom/match.safetensors",
    }
    rejected = loras["custom/mismatch.safetensors"]
    assert rejected["base_model"] == "sdxl"
    assert rejected["quantization"] is None
    assert rejected["size_gb"] is None
    assert rejected["available_on"] == {}
    assert rejected["sources"] == {}
    enriched = loras["custom/match.safetensors"]
    assert enriched["base_model"] == "sdxl"
    assert enriched["quantization"] == "fp16"
    assert enriched["size_gb"] == pytest.approx(0.25)
    assert enriched["available_on"] == {"local_comfyui_ai_kvm2": True}


def test_lora_basename_fallback_rejects_cross_family_collision(
    catalog_env, monkeypatch
):
    client, _registry, catalog = catalog_env
    registry = {
        "sdxl/foo.safetensors": _make_registry_meta("SDXL Foo", base_model="sdxl"),
    }
    installed = _make_scanned_lora(
        filename="foo.safetensors",
        path="minimax-h3/foo.safetensors",
        name="MiniMax Foo",
        base_model="minimax_h3",
        category="minimax-h3",
        registry=None,
    )
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [installed])

    data = _catalog(client, role="loras")
    assert data["counts"]["loras"] == 2
    loras = {lora["path"]: lora for lora in data["loras"]}
    assert set(loras) == {"sdxl/foo.safetensors", "minimax-h3/foo.safetensors"}
    registry_lora = loras["sdxl/foo.safetensors"]
    assert registry_lora["installed"] is False
    assert registry_lora["has_registry"] is True
    assert registry_lora["base_model"] == "sdxl"
    assert registry_lora["display_name"] == "SDXL Foo"
    scanned_lora = loras["minimax-h3/foo.safetensors"]
    assert scanned_lora["installed"] is True
    assert scanned_lora["has_registry"] is False
    assert scanned_lora["base_model"] == "minimax_h3"
    assert scanned_lora["display_name"] == "MiniMax Foo"


def test_lora_basename_fallback_still_matches_compatible_family(
    catalog_env, monkeypatch
):
    client, _registry, catalog = catalog_env
    registry = {
        "sdxl/flat.safetensors": _make_registry_meta("Flat SDXL", base_model="sdxl"),
    }
    installed = _make_scanned_lora(
        filename="flat.safetensors",
        path="flattened/flat.safetensors",
        name="Flat SDXL",
        base_model="SDXL",
        category="flattened",
        registry=None,
    )
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [installed])

    data = _catalog(client, role="loras")
    assert data["counts"]["loras"] == 1
    lora = data["loras"][0]
    assert lora["path"] == "flattened/flat.safetensors"
    assert lora["installed"] is True
    assert lora["has_registry"] is True
    assert lora["display_name"] == "Flat SDXL"
    assert lora["base_model"] == "sdxl"


@pytest.mark.parametrize("reverse", [False, True])
def test_lora_inventory_enrichment_selects_compatible_family_candidate(
    catalog_env, monkeypatch, reverse
):
    client, _registry, catalog = catalog_env
    registry = {
        "sdxl/foo.safetensors": _make_registry_meta("SDXL Foo", base_model="sdxl"),
    }
    installed = _make_scanned_lora(
        filename="foo.safetensors",
        path="sdxl/foo.safetensors",
        name="SDXL Foo",
        base_model="sdxl",
        category="sdxl",
        registry=registry["sdxl/foo.safetensors"],
    )
    sdxl_entry = {
        "filename": "foo.safetensors",
        "role": "lora",
        "target_dir": "loras",
        "family": "sdxl",
        "base_model": "sdxl",
        "quantization": "fp16",
        "size_gb": 0.25,
        "sources": {"hf_upstream": "https://example.invalid/sdxl"},
        "available_on": {"local_comfyui_ai_kvm2": True},
        "used_by": [],
        "notes": [],
    }
    minimax_entry = {
        "filename": "foo.safetensors",
        "role": "lora",
        "target_dir": "loras",
        "family": "minimax_h3",
        "base_model": "minimax_h3",
        "quantization": "int8",
        "size_gb": 22.89,
        "sources": {"hf_upstream": "https://example.invalid/minimax"},
        "available_on": {"runpod_h3_worker": "on_demand_download"},
        "used_by": [],
        "notes": [],
    }
    inventory_entries = [sdxl_entry, minimax_entry]
    if reverse:
        inventory_entries.reverse()
    inventory = {
        "meta": {"counts": {"entries": 2}},
        "entries": inventory_entries,
    }
    monkeypatch.setattr(catalog, "_load_lora_registry", lambda: registry)
    monkeypatch.setattr(catalog, "_scanned_loras", lambda: [installed])
    monkeypatch.setattr(catalog, "_load_model_catalog", lambda: inventory)

    data = _catalog(client, role="loras", family="sdxl")
    assert data["counts"] == {"adapters": 0, "loras": 1, "inventory": 0}
    lora = data["loras"][0]
    assert lora["path"] == "sdxl/foo.safetensors"
    assert lora["base_model"] == "sdxl"
    assert lora["quantization"] == "fp16"
    assert lora["size_gb"] == pytest.approx(0.25)
    assert lora["available_on"] == {"local_comfyui_ai_kvm2": True}
    assert lora["sources"] == {"hf_upstream": "https://example.invalid/sdxl"}

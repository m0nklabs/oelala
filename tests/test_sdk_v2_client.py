"""Unit tests for the SDK V2 surface (Python sync + async clients).

All HTTP traffic goes through ``httpx.MockTransport`` — no network is used.
Covers the real V2 endpoints (``POST /v2/generate``, ``POST /v2/estimate``,
``GET /v2/adapters``, ``GET /v2/catalog``), bearer-token vs ``X-API-Key``
header usage, request serialization, response parsing and error mapping.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import httpx
import pytest

SDK_PYTHON = Path(__file__).resolve().parent.parent / "sdk" / "python"
if str(SDK_PYTHON) not in sys.path:
    sys.path.insert(0, str(SDK_PYTHON))

from oelala import (  # noqa: E402
    AsyncOelalaClient,
    OelalaClient,
    V2AdapterConstraints,
    V2AdaptersResponse,
    V2CatalogAdapter,
    V2CatalogCounts,
    V2CatalogEnums,
    V2CatalogFilters,
    V2CatalogInventory,
    V2CatalogInventoryEntry,
    V2CatalogLora,
    V2CatalogModelVariant,
    V2CatalogResponse,
    V2EstimateResponse,
    V2GenerationRequest,
    V2GenerationResult,
    V2LoraStackItem,
)
from oelala.exceptions import (  # noqa: E402
    AuthenticationError,
    InsufficientCreditsError,
    NotFoundError,
    OelalaError,
    RateLimitError,
    ServerError,
    ValidationError,
)

BASE_URL = "https://api.test.invalid"
ACCESS_TOKEN = "test-bearer-token"
API_KEY = "oelala_test_key"

GENERATE_RESULT = {
    "prompt_id": "prompt-123",
    "status": "queued_local",
    "compute_target": "local",
    "credits_used": 5,
    "runpod_job_id": None,
    "adapter_name": "t2i_flux",
    "meta": {"seed": 42},
}

ADAPTERS_RESPONSE = {
    "adapters": [
        {
            "name": "t2i_flux",
            "model_family": "flux",
            "supported_ops": ["generate"],
            "input_types": ["text"],
            "output_type": "image",
            "compute": "local",
            "lora_format": "single",
            "constraints": {"max_width": 1024, "max_height": 1024, "default_steps": 30},
        },
        {
            "name": "cloud-edit",
            "model_family": "qwen_image_edit",
            "supported_ops": ["edit"],
            "input_types": ["image"],
            "output_type": "image",
            "compute": "cloud",
            "lora_format": "none",
            "constraints": {"supports_lightning": True},
        },
    ],
    "count": 2,
}

ESTIMATE_RESPONSE = {
    "adapter": "t2i_flux",
    "credits_required": 7,
    "constraints": {
        "max_width": 1024,
        "default_steps": 30,
        "supports_lightning": True,
        # Unknown keys must be ignored so additive backend fields stay safe.
        "future_field": "ignored",
    },
}

CATALOG_RESPONSE = {
    "schema_version": "1.0",
    "filters": {"family": None, "role": "all"},
    "enums": {
        "operation": ["generate", "edit"],
        "media_type": ["image", "video"],
        "compute_target": ["local", "cloud", "auto"],
        "lora_format": ["none", "single", "dual"],
    },
    "request_schema": {
        "type": "object",
        "properties": {"operation": {"type": "string"}},
    },
    "retired_model_families": {"wan_2_2": "wan22"},
    "adapters": [
        {
            "name": "t2i_flux",
            "model_family": "flux",
            "supported_ops": ["generate"],
            "input_types": ["text"],
            "output_type": "image",
            "compute": "local",
            "lora_format": "single",
            "constraints": {"max_width": 1024, "default_steps": 30},
            "parameters": {"prompt": {"type": "string", "max_length": 2000}},
            "credit_cost_hint": 5,
            "deprecated": False,
            "model_variants": [
                {
                    "key": "base",
                    "checkpoint": "flux-dev.safetensors",
                    "turbo": False,
                    "min_steps": 20,
                    "supports_r2v": True,
                }
            ],
            # Unknown keys must be ignored so additive backend fields stay safe.
            "future_field": "ignored",
        }
    ],
    "loras": [
        {
            "path": "loras/style.safetensors",
            "filename": "style.safetensors",
            "display_name": "Style LoRA",
            "base_model": "flux",
            "deprecated": False,
            "has_registry": True,
            "installed": True,
            "modes": ["single"],
            "trigger_words": ["style"],
            "trigger_mode": "auto",
            "trigger_format": "{trigger_words}",
            "trigger_examples": ["style, a cat"],
            "recommended_strength": 0.8,
            "strength_range": [0.5, 1.2],
            "source_url": None,
            "civitai_model_id": 12345,
            "creator": "someone",
            "version": "1.0",
            "noise_type": "",
            "paired_with": None,
            "usage_notes": "Adds style",
            "last_checked": "2027-01-01",
            "nsfw": None,
            "license": None,
            "category": "style",
            "size_mb": 120.5,
            "quantization": None,
            "size_gb": 0.12,
            "available_on": {"local": True},
            "sources": {"registry": True},
            "future_field": "ignored",
        }
    ],
    "inventory": {
        "source": "docs/model_catalog.yaml",
        "available": True,
        "source_counts": {"total": 1},
        "entries": [
            {
                "filename": "flux-dev.safetensors",
                "role": "checkpoint",
                "target_dir": "ComfyUI/models/checkpoints",
                "family": "flux",
                "base_model": "flux",
                "quantization": "fp8",
                "size_gb": 11.9,
                "sources": {"hf": "https://example.invalid/flux"},
                "available_on": {"local": True},
                "used_by": ["t2i_flux"],
                "notes": ["test note"],
                "curated": None,
                "deprecated": False,
                "future_field": "ignored",
            }
        ],
    },
    "counts": {"adapters": 1, "loras": 1, "inventory": 1},
}


def _attach_sync_transport(
    client: OelalaClient, handler: Callable[[httpx.Request], httpx.Response]
) -> OelalaClient:
    """Replace the client's HTTP client with a MockTransport-backed one.

    Rebuilding the httpx client (instead of swapping only ``_transport``)
    drops any proxy mounts httpx derives from environment variables, and
    ``trust_env=False`` keeps env proxies/netrc out of these offline tests.
    """
    old_client = client._client
    client._client = httpx.Client(
        base_url=client._base_url,
        headers=old_client.headers,
        timeout=old_client.timeout,
        transport=httpx.MockTransport(handler),
        trust_env=False,
    )
    old_client.close()
    return client


async def _attach_async_transport(
    client: AsyncOelalaClient, handler: Callable[[httpx.Request], Any]
) -> AsyncOelalaClient:
    old_client = client._client
    client._client = httpx.AsyncClient(
        base_url=client._base_url,
        headers=old_client.headers,
        timeout=old_client.timeout,
        transport=httpx.MockTransport(handler),
        trust_env=False,
    )
    await old_client.aclose()
    return client


def _json_handler(
    payload: Any, status: int = 200, headers: Dict[str, str] | None = None
) -> tuple:
    """Build a request recorder + handler returning one JSON response."""
    calls: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, json=payload, headers=headers or {})

    return calls, handler


def _error_handler(
    detail: str = "boom", status: int = 500, headers: Dict[str, str] | None = None
) -> tuple:
    calls: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, json={"detail": detail}, headers=headers or {})

    return calls, handler


def _sync_client(handler: Callable[[httpx.Request], httpx.Response], **credentials: Any) -> OelalaClient:
    client = OelalaClient(base_url=BASE_URL, **credentials)
    return _attach_sync_transport(client, handler)


async def _async_client(
    handler: Callable[[httpx.Request], Any], **credentials: Any
) -> AsyncOelalaClient:
    client = AsyncOelalaClient(base_url=BASE_URL, **credentials)
    return await _attach_async_transport(client, handler)


def _text_request() -> V2GenerationRequest:
    return V2GenerationRequest(
        operation="generate",
        target_type="image",
        prompt="a cat riding a unicorn through space",
        negative_prompt="blurry",
        seed=0,
        steps=25,
        cfg=7.5,
        width=1024,
        height=1024,
        loras=[V2LoraStackItem(name="style-lora", strength=0.75)],
        lightning=True,
        adapter_hint="t2i_flux",
    )


def _json_body(request: httpx.Request) -> Dict[str, Any]:
    return json.loads(request.content.decode("utf-8"))


# ── Synchronous client ────────────────────────────────────────────────


class TestSyncV2Generate:
    def test_posts_typed_request_with_bearer_token(self):
        calls, handler = _json_handler(GENERATE_RESULT)
        # Both credentials configured: V2 must still send only the bearer token.
        client = _sync_client(
            handler, api_key=API_KEY, access_token=ACCESS_TOKEN
        )

        result = client.v2_generate(_text_request())

        assert len(calls) == 1
        request = calls[0]
        assert request.method == "POST"
        assert request.url.host == "api.test.invalid"
        assert request.url.path == "/v2/generate"
        assert request.headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
        assert "x-api-key" not in request.headers
        assert request.headers["user-agent"].startswith("oelala-python/")

        # Defaults are omitted; explicitly set values are sent as-is.
        assert _json_body(request) == {
            "operation": "generate",
            "target_type": "image",
            "prompt": "a cat riding a unicorn through space",
            "negative_prompt": "blurry",
            "seed": 0,
            "steps": 25,
            "cfg": 7.5,
            "width": 1024,
            "height": 1024,
            "loras": [{"name": "style-lora", "strength": 0.75}],
            "lightning": True,
            "adapter_hint": "t2i_flux",
        }

        assert isinstance(result, V2GenerationResult)
        assert result.prompt_id == "prompt-123"
        assert result.status == "queued_local"
        assert result.compute_target == "local"
        assert result.credits_used == 5
        assert result.adapter_name == "t2i_flux"
        assert result.runpod_job_id is None
        assert result.meta == {"seed": 42}

    def test_works_with_access_token_only(self):
        calls, handler = _json_handler(GENERATE_RESULT)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        client.v2_generate(
            V2GenerationRequest(operation="edit", target_type="image", instruction="remove bg")
        )

        body = _json_body(calls[0])
        assert body == {
            "operation": "edit",
            "target_type": "image",
            "instruction": "remove bg",
        }


class TestSyncV2EstimateAndAdapters:
    def test_estimate_posts_request_and_parses_constraints(self):
        calls, handler = _json_handler(ESTIMATE_RESPONSE)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        estimate = client.v2_estimate(_text_request())

        assert len(calls) == 1
        request = calls[0]
        assert request.method == "POST"
        assert request.url.path == "/v2/estimate"
        assert request.headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
        assert "x-api-key" not in request.headers
        assert _json_body(request)["operation"] == "generate"
        assert _json_body(request)["target_type"] == "image"

        assert isinstance(estimate, V2EstimateResponse)
        assert estimate.adapter == "t2i_flux"
        assert estimate.credits_required == 7
        assert isinstance(estimate.constraints, V2AdapterConstraints)
        assert estimate.constraints.max_width == 1024
        assert estimate.constraints.default_steps == 30
        assert estimate.constraints.supports_lightning is True
        # Missing fields fall back to the runtime model defaults.
        assert estimate.constraints.min_width == 256
        assert estimate.constraints.max_loras == 5
        assert estimate.constraints.max_frames is None

    def test_adapters_get_with_bearer_and_parses_list(self):
        calls, handler = _json_handler(ADAPTERS_RESPONSE)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        adapters = client.v2_adapters()

        assert len(calls) == 1
        request = calls[0]
        assert request.method == "GET"
        assert request.url.path == "/v2/adapters"
        assert request.headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
        assert request.content == b""

        assert isinstance(adapters, V2AdaptersResponse)
        assert adapters.count == 2
        assert [a.name for a in adapters.adapters] == ["t2i_flux", "cloud-edit"]
        first = adapters.adapters[0]
        assert first.supported_ops == ["generate"]
        assert first.input_types == ["text"]
        assert first.output_type == "image"
        assert first.compute == "local"
        assert first.lora_format == "single"
        assert first.constraints.max_width == 1024
        assert first.constraints.default_steps == 30
        second = adapters.adapters[1]
        assert second.compute == "cloud"
        assert second.constraints.supports_lightning is True
        assert second.constraints.max_width == 2048  # backend default


class TestSyncV2Catalog:
    def test_catalog_get_with_bearer_and_parses_response(self):
        calls, handler = _json_handler(CATALOG_RESPONSE)
        # Both credentials configured: V2 must still send only the bearer token.
        client = _sync_client(handler, api_key=API_KEY, access_token=ACCESS_TOKEN)

        catalog = client.v2_catalog()

        assert len(calls) == 1
        request = calls[0]
        assert request.method == "GET"
        assert request.url.path == "/v2/catalog"
        assert request.url.params == httpx.QueryParams()
        assert request.headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
        assert "x-api-key" not in request.headers
        assert request.headers["user-agent"].startswith("oelala-python/")
        assert request.content == b""

        assert isinstance(catalog, V2CatalogResponse)
        assert catalog.schema_version == "1.0"
        assert isinstance(catalog.filters, V2CatalogFilters)
        assert catalog.filters.family is None
        assert catalog.filters.role == "all"
        assert isinstance(catalog.enums, V2CatalogEnums)
        assert catalog.enums.operation == ["generate", "edit"]
        assert catalog.enums.media_type == ["image", "video"]
        assert catalog.enums.compute_target == ["local", "cloud", "auto"]
        assert catalog.enums.lora_format == ["none", "single", "dual"]
        assert catalog.request_schema == CATALOG_RESPONSE["request_schema"]
        assert catalog.retired_model_families == {"wan_2_2": "wan22"}

        assert isinstance(catalog.counts, V2CatalogCounts)
        assert catalog.counts.adapters == 1
        assert catalog.counts.loras == 1
        assert catalog.counts.inventory == 1

        assert len(catalog.adapters) == 1
        adapter = catalog.adapters[0]
        assert isinstance(adapter, V2CatalogAdapter)
        assert adapter.name == "t2i_flux"
        assert adapter.model_family == "flux"
        assert adapter.supported_ops == ["generate"]
        assert adapter.input_types == ["text"]
        assert adapter.output_type == "image"
        assert adapter.compute == "local"
        assert adapter.lora_format == "single"
        assert adapter.constraints.max_width == 1024
        assert adapter.constraints.default_steps == 30
        assert adapter.parameters == {"prompt": {"type": "string", "max_length": 2000}}
        assert adapter.credit_cost_hint == 5
        assert adapter.deprecated is False
        assert len(adapter.model_variants) == 1
        variant = adapter.model_variants[0]
        assert isinstance(variant, V2CatalogModelVariant)
        assert variant.key == "base"
        assert variant.checkpoint == "flux-dev.safetensors"
        assert variant.min_steps == 20
        assert variant.supports_r2v is True

        assert len(catalog.loras) == 1
        lora = catalog.loras[0]
        assert isinstance(lora, V2CatalogLora)
        assert lora.path == "loras/style.safetensors"
        assert lora.filename == "style.safetensors"
        assert lora.display_name == "Style LoRA"
        assert lora.base_model == "flux"
        assert lora.has_registry is True
        assert lora.installed is True
        assert lora.trigger_words == ["style"]
        assert lora.trigger_examples == ["style, a cat"]
        assert lora.recommended_strength == 0.8
        assert lora.strength_range == [0.5, 1.2]
        assert lora.civitai_model_id == 12345
        assert lora.nsfw is None
        assert lora.license is None
        assert lora.available_on == {"local": True}
        assert lora.sources == {"registry": True}

        assert isinstance(catalog.inventory, V2CatalogInventory)
        assert catalog.inventory.source == "docs/model_catalog.yaml"
        assert catalog.inventory.available is True
        assert catalog.inventory.source_counts == {"total": 1}
        assert len(catalog.inventory.entries) == 1
        entry = catalog.inventory.entries[0]
        assert isinstance(entry, V2CatalogInventoryEntry)
        assert entry.filename == "flux-dev.safetensors"
        assert entry.role == "checkpoint"
        assert entry.target_dir == "ComfyUI/models/checkpoints"
        assert entry.family == "flux"
        assert entry.quantization == "fp8"
        assert entry.size_gb == 11.9
        assert entry.used_by == ["t2i_flux"]
        assert entry.notes == ["test note"]
        assert entry.curated is None

    def test_catalog_sends_optional_filters(self):
        calls, handler = _json_handler(CATALOG_RESPONSE)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        client.v2_catalog(family="ltx23", role="loras")
        client.v2_catalog(family="flux")
        client.v2_catalog(role="inventory")

        assert len(calls) == 3
        first, second, third = calls
        assert first.method == "GET"
        assert first.url.path == "/v2/catalog"
        assert first.url.params["family"] == "ltx23"
        assert first.url.params["role"] == "loras"
        assert second.url.params["family"] == "flux"
        assert "role" not in second.url.params
        assert "family" not in third.url.params
        assert third.url.params["role"] == "inventory"
        for request in calls:
            assert request.headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
            assert "x-api-key" not in request.headers

    def test_catalog_parses_minimal_payload_with_defaults(self):
        payload = {
            "adapters": CATALOG_RESPONSE["adapters"],
            "loras": [],
            "inventory": {},
        }
        calls, handler = _json_handler(payload)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        catalog = client.v2_catalog()

        assert catalog.schema_version == "1.0"
        assert catalog.filters.family is None
        assert catalog.filters.role == "all"
        assert catalog.enums.operation == []
        assert catalog.counts.adapters == 1
        assert catalog.counts.loras == 0
        assert catalog.counts.inventory == 0
        assert catalog.inventory.entries == []
        assert len(calls) == 1

    def test_catalog_tolerates_null_list_fields(self):
        payload = {
            "enums": {
                "operation": None,
                "media_type": None,
                "compute_target": None,
                "lora_format": None,
            },
            "adapters": [
                {
                    "name": "t2i_flux",
                    "supported_ops": None,
                    "input_types": None,
                    "model_variants": None,
                }
            ],
            "loras": None,
            "inventory": {"entries": None},
        }
        calls, handler = _json_handler(payload)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        catalog = client.v2_catalog()

        assert catalog.enums.operation == []
        assert catalog.adapters[0].supported_ops == []
        assert catalog.adapters[0].input_types == []
        assert catalog.adapters[0].model_variants == []
        assert catalog.loras == []
        assert catalog.inventory.entries == []
        assert catalog.counts.adapters == 1
        assert catalog.counts.loras == 0
        assert catalog.counts.inventory == 0
        assert len(calls) == 1


class TestSyncAuthSeparation:
    def test_v2_generate_requires_bearer_token(self):
        calls, handler = _json_handler(GENERATE_RESULT)
        client = _sync_client(handler, api_key=API_KEY)

        with pytest.raises(AuthenticationError) as excinfo:
            client.v2_generate(_text_request())

        assert "access_token" in str(excinfo.value)
        assert calls == []

    def test_estimate_and_adapters_work_without_bearer_token(self):
        calls: List[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if request.url.path == "/v2/estimate":
                return httpx.Response(200, json=ESTIMATE_RESPONSE)
            return httpx.Response(200, json=ADAPTERS_RESPONSE)

        # API key only: the public V2 calls must work without a bearer token
        # and must not leak the API key.
        client = _sync_client(handler, api_key=API_KEY)

        estimate = client.v2_estimate(_text_request())
        adapters = client.v2_adapters()

        assert estimate.credits_required == 7
        assert adapters.count == 2
        assert [r.url.path for r in calls] == ["/v2/estimate", "/v2/adapters"]
        for request in calls:
            assert "authorization" not in request.headers
            assert "x-api-key" not in request.headers

    def test_catalog_works_without_bearer_token(self):
        calls, handler = _json_handler(CATALOG_RESPONSE)
        # API key only: the public catalog must work without a bearer token
        # and must not leak the API key.
        client = _sync_client(handler, api_key=API_KEY)

        catalog = client.v2_catalog(family="flux", role="adapters")

        assert catalog.counts.adapters == 1
        request = calls[0]
        assert request.method == "GET"
        assert request.url.path == "/v2/catalog"
        assert request.url.params["family"] == "flux"
        assert request.url.params["role"] == "adapters"
        assert "authorization" not in request.headers
        assert "x-api-key" not in request.headers

    def test_credits_uses_api_key_and_not_bearer(self):
        calls, handler = _json_handler(
            {"balance": 10, "lifetime_purchased": 20, "lifetime_used": 10}
        )
        client = _sync_client(handler, api_key=API_KEY, access_token=ACCESS_TOKEN)

        credits = client.get_credits()

        assert credits.balance == 10
        request = calls[0]
        assert request.method == "GET"
        assert request.url.path == "/api/v1/credits"
        assert request.headers["x-api-key"] == API_KEY
        assert "authorization" not in request.headers

    def test_v1_methods_require_api_key(self):
        calls, handler = _json_handler(GENERATE_RESULT)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        with pytest.raises(AuthenticationError) as excinfo:
            client.get_credits()

        assert "api_key" in str(excinfo.value)
        assert calls == []

    def test_v1_generate_stub_sends_api_key_and_maps_501(self):
        calls, handler = _error_handler(
            "API v1 generation is not implemented yet.", status=501
        )
        client = _sync_client(handler, api_key=API_KEY, access_token=ACCESS_TOKEN)

        with pytest.raises(ServerError) as excinfo:
            client.generate(type="text-to-image", prompt="hello")

        assert excinfo.value.status_code == 501
        assert "not implemented" in str(excinfo.value)
        request = calls[0]
        assert request.method == "POST"
        assert request.url.path == "/api/v1/generate"
        assert request.headers["x-api-key"] == API_KEY
        assert "authorization" not in request.headers

    def test_health_sends_no_credentials(self):
        calls, handler = _json_handler(
            {"status": "ok", "version": "1.0.0", "timestamp": "2027-01-01T00:00:00Z"}
        )
        client = _sync_client(handler, api_key=API_KEY, access_token=ACCESS_TOKEN)

        health = client.health()

        assert health.status == "ok"
        request = calls[0]
        assert request.url.path == "/api/v1/health"
        assert "authorization" not in request.headers
        assert "x-api-key" not in request.headers


class TestSyncErrorsAndConstruction:
    def test_mock_transport_ignores_environment_proxies(self, monkeypatch):
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.setenv("HTTP_PROXY", "http://proxy.test.invalid:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test.invalid:9")
        monkeypatch.setenv("ALL_PROXY", "http://proxy.test.invalid:9")
        calls, handler = _json_handler(GENERATE_RESULT)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        result = client.v2_generate(_text_request())

        assert result.prompt_id == "prompt-123"
        assert len(calls) == 1
        assert calls[0].url.host == "api.test.invalid"

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (400, OelalaError),
            (401, AuthenticationError),
            (402, InsufficientCreditsError),
            (404, NotFoundError),
            (422, ValidationError),
            (500, ServerError),
            (503, ServerError),
        ],
    )
    def test_v2_error_mapping(self, status, expected):
        calls, handler = _error_handler("failure detail", status=status)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        with pytest.raises(expected) as excinfo:
            client.v2_generate(_text_request())

        assert excinfo.value.status_code == status
        assert "failure detail" in str(excinfo.value)
        assert len(calls) == 1

    def test_rate_limit_maps_retry_after(self):
        calls, handler = _error_handler(
            "slow down", status=429, headers={"Retry-After": "7"}
        )
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        with pytest.raises(RateLimitError) as excinfo:
            client.v2_adapters()

        assert excinfo.value.status_code == 429
        assert excinfo.value.retry_after == 7.0

    @pytest.mark.parametrize(
        ("status", "expected"),
        [(422, ValidationError), (503, ServerError)],
    )
    def test_catalog_error_mapping(self, status, expected):
        calls, handler = _error_handler("bad role", status=status)
        client = _sync_client(handler, access_token=ACCESS_TOKEN)

        with pytest.raises(expected) as excinfo:
            client.v2_catalog(role="bogus")

        assert excinfo.value.status_code == status
        assert "bad role" in str(excinfo.value)
        assert len(calls) == 1
        assert calls[0].url.path == "/v2/catalog"
        assert calls[0].url.params["role"] == "bogus"

    def test_bad_api_key_prefix_rejected(self):
        with pytest.raises(ValueError, match="oelala_"):
            OelalaClient(api_key="not_an_oelala_key")

    def test_empty_access_token_rejected(self):
        with pytest.raises(ValueError, match="access_token"):
            OelalaClient(api_key=API_KEY, access_token="   ")

    def test_requires_at_least_one_credential(self):
        with pytest.raises(ValueError, match="api_key"):
            OelalaClient()


# ── Asynchronous client ───────────────────────────────────────────────


class TestAsyncV2:
    @pytest.mark.asyncio
    async def test_generate_estimate_adapters_use_bearer_and_parse(self):
        calls: List[httpx.Request] = []
        responses = {
            "/v2/generate": GENERATE_RESULT,
            "/v2/estimate": ESTIMATE_RESPONSE,
            "/v2/adapters": ADAPTERS_RESPONSE,
        }

        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(200, json=responses[request.url.path])

        client = await _async_client(
            handler, api_key=API_KEY, access_token=ACCESS_TOKEN
        )
        async with client:
            result = await client.v2_generate(_text_request())
            estimate = await client.v2_estimate(_text_request())
            adapters = await client.v2_adapters()

        assert [r.method for r in calls] == ["POST", "POST", "GET"]
        assert [r.url.path for r in calls] == ["/v2/generate", "/v2/estimate", "/v2/adapters"]
        for request in calls:
            assert request.headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
            assert "x-api-key" not in request.headers
        assert _json_body(calls[0])["operation"] == "generate"
        assert _json_body(calls[0])["target_type"] == "image"
        assert _json_body(calls[1])["adapter_hint"] == "t2i_flux"

        assert isinstance(result, V2GenerationResult)
        assert result.prompt_id == "prompt-123"
        assert result.compute_target == "local"
        assert result.meta == {"seed": 42}

        assert isinstance(estimate, V2EstimateResponse)
        assert estimate.adapter == "t2i_flux"
        assert estimate.credits_required == 7
        assert estimate.constraints.max_width == 1024
        assert estimate.constraints.default_steps == 30

        assert isinstance(adapters, V2AdaptersResponse)
        assert adapters.count == 2
        assert [a.name for a in adapters.adapters] == ["t2i_flux", "cloud-edit"]

    @pytest.mark.asyncio
    async def test_works_with_access_token_only(self):
        calls, handler = _json_handler(GENERATE_RESULT)
        client = await _async_client(handler, access_token=ACCESS_TOKEN)

        async with client:
            result = await client.v2_generate(
                V2GenerationRequest(operation="generate", target_type="video")
            )

        assert result.prompt_id == "prompt-123"
        assert calls[0].headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
        assert "x-api-key" not in calls[0].headers

    @pytest.mark.asyncio
    async def test_mock_transport_ignores_environment_proxies(self, monkeypatch):
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.setenv("HTTP_PROXY", "http://proxy.test.invalid:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test.invalid:9")
        monkeypatch.setenv("ALL_PROXY", "http://proxy.test.invalid:9")
        calls, handler = _json_handler(GENERATE_RESULT)
        client = await _async_client(handler, access_token=ACCESS_TOKEN)

        async with client:
            result = await client.v2_generate(_text_request())

        assert result.prompt_id == "prompt-123"
        assert len(calls) == 1
        assert calls[0].url.host == "api.test.invalid"

    @pytest.mark.asyncio
    async def test_v2_generate_requires_bearer_token(self):
        calls, handler = _json_handler(GENERATE_RESULT)
        client = await _async_client(handler, api_key=API_KEY)

        async with client:
            with pytest.raises(AuthenticationError) as excinfo:
                await client.v2_generate(_text_request())

        assert "access_token" in str(excinfo.value)
        assert calls == []

    @pytest.mark.asyncio
    async def test_estimate_and_adapters_work_without_bearer_token(self):
        calls: List[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if request.url.path == "/v2/estimate":
                return httpx.Response(200, json=ESTIMATE_RESPONSE)
            return httpx.Response(200, json=ADAPTERS_RESPONSE)

        client = await _async_client(handler, api_key=API_KEY)

        async with client:
            estimate = await client.v2_estimate(_text_request())
            adapters = await client.v2_adapters()

        assert estimate.credits_required == 7
        assert adapters.count == 2
        assert [r.url.path for r in calls] == ["/v2/estimate", "/v2/adapters"]
        for request in calls:
            assert "authorization" not in request.headers
            assert "x-api-key" not in request.headers

    @pytest.mark.asyncio
    async def test_credits_uses_api_key_and_not_bearer(self):
        calls, handler = _json_handler(
            {"balance": 10, "lifetime_purchased": 20, "lifetime_used": 10}
        )
        client = await _async_client(handler, api_key=API_KEY, access_token=ACCESS_TOKEN)

        async with client:
            credits = await client.get_credits()

        assert credits.balance == 10
        request = calls[0]
        assert request.url.path == "/api/v1/credits"
        assert request.headers["x-api-key"] == API_KEY
        assert "authorization" not in request.headers

    @pytest.mark.asyncio
    async def test_v1_methods_require_api_key(self):
        calls, handler = _json_handler(GENERATE_RESULT)
        client = await _async_client(handler, access_token=ACCESS_TOKEN)

        async with client:
            with pytest.raises(AuthenticationError) as excinfo:
                await client.get_credits()

        assert "api_key" in str(excinfo.value)
        assert calls == []

    @pytest.mark.asyncio
    async def test_v2_error_mapping(self):
        calls: List[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(422, json={"detail": "bad operation"})

        client = await _async_client(handler, access_token=ACCESS_TOKEN)

        async with client:
            with pytest.raises(ValidationError) as excinfo:
                await client.v2_generate(_text_request())

        assert excinfo.value.status_code == 422
        assert "bad operation" in str(excinfo.value)
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_401_and_500_mapping(self):
        for status, expected in ((401, AuthenticationError), (500, ServerError)):
            calls: List[httpx.Request] = []

            async def handler(
                request: httpx.Request, _status: int = status
            ) -> httpx.Response:
                calls.append(request)
                return httpx.Response(_status, json={"detail": "nope"})

            client = await _async_client(handler, access_token=ACCESS_TOKEN)
            async with client:
                with pytest.raises(expected) as excinfo:
                    await client.v2_adapters()
            assert excinfo.value.status_code == status
            assert len(calls) == 1

    def test_constructor_validation(self):
        with pytest.raises(ValueError, match="oelala_"):
            AsyncOelalaClient(api_key="bad")
        with pytest.raises(ValueError, match="access_token"):
            AsyncOelalaClient(access_token="")
        with pytest.raises(ValueError, match="api_key"):
            AsyncOelalaClient()


class TestAsyncV2Catalog:
    @pytest.mark.asyncio
    async def test_catalog_uses_bearer_and_parses(self):
        calls, handler = _json_handler(CATALOG_RESPONSE)
        client = await _async_client(
            handler, api_key=API_KEY, access_token=ACCESS_TOKEN
        )

        async with client:
            catalog = await client.v2_catalog()

        assert len(calls) == 1
        request = calls[0]
        assert request.method == "GET"
        assert request.url.path == "/v2/catalog"
        assert request.url.params == httpx.QueryParams()
        assert request.headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
        assert "x-api-key" not in request.headers

        assert isinstance(catalog, V2CatalogResponse)
        assert catalog.schema_version == "1.0"
        assert catalog.filters.family is None
        assert catalog.filters.role == "all"
        assert catalog.enums.media_type == ["image", "video"]
        assert catalog.counts.adapters == 1
        assert catalog.counts.loras == 1
        assert catalog.counts.inventory == 1
        assert isinstance(catalog.adapters[0], V2CatalogAdapter)
        assert catalog.adapters[0].model_variants[0].key == "base"
        assert isinstance(catalog.loras[0], V2CatalogLora)
        assert catalog.loras[0].display_name == "Style LoRA"
        assert isinstance(catalog.inventory, V2CatalogInventory)
        assert isinstance(catalog.inventory.entries[0], V2CatalogInventoryEntry)
        assert catalog.inventory.entries[0].filename == "flux-dev.safetensors"

    @pytest.mark.asyncio
    async def test_catalog_filters_are_optional_and_public(self):
        calls, handler = _json_handler(CATALOG_RESPONSE)
        # API key only: the public catalog must work without a bearer token
        # and must not leak the API key.
        client = await _async_client(handler, api_key=API_KEY)

        async with client:
            filtered = await client.v2_catalog(family="ltx23", role="loras")
            unfiltered = await client.v2_catalog()

        assert filtered.counts.loras == 1
        assert unfiltered.counts.adapters == 1
        assert len(calls) == 2
        assert calls[0].method == "GET"
        assert calls[0].url.path == "/v2/catalog"
        assert calls[0].url.params["family"] == "ltx23"
        assert calls[0].url.params["role"] == "loras"
        assert calls[1].url.params == httpx.QueryParams()
        for request in calls:
            assert "authorization" not in request.headers
            assert "x-api-key" not in request.headers

    @pytest.mark.asyncio
    async def test_catalog_error_mapping(self):
        for status, expected in ((422, ValidationError), (503, ServerError)):
            calls: List[httpx.Request] = []

            async def handler(
                request: httpx.Request, _status: int = status
            ) -> httpx.Response:
                calls.append(request)
                return httpx.Response(_status, json={"detail": "catalog failed"})

            client = await _async_client(handler, access_token=ACCESS_TOKEN)
            async with client:
                with pytest.raises(expected) as excinfo:
                    await client.v2_catalog(role="bogus")
            assert excinfo.value.status_code == status
            assert "catalog failed" in str(excinfo.value)
            assert len(calls) == 1
            assert calls[0].url.path == "/v2/catalog"

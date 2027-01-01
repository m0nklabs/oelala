"""Contract-parity tests for the published OpenAPI 3.1 spec and GET /llms.txt.

CI-safe: no network, database, ComfyUI or GPU. The FastAPI app is imported the
same way the existing API tests import it. Runtime route truth comes from
FastAPI's generated OpenAPI document (``app.openapi()["paths"]``), which is
public API and flattens included routers across FastAPI versions.

Why ``app.openapi()`` and not ``app.routes``: newer FastAPI keeps included
routers lazily nested as ``_IncludedRouter`` entries in ``app.routes``, so a
direct scan misses routes from included routers (including /v2/* and /webhooks/*).
"""

import json
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

backend_dir = Path(__file__).parent.parent / "src" / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

SPEC_PATH = Path(__file__).parent.parent / "sdk" / "openapi.json"
HTTP_METHODS = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}

# Agent-facing surface that must stay documented in sdk/openapi.json.
REQUIRED_OPERATIONS = [
    ("post", "/v2/generate"),
    ("get", "/v2/adapters"),
    ("get", "/v2/catalog"),
    ("post", "/v2/estimate"),
    ("get", "/webhooks"),
    ("post", "/webhooks"),
    ("get", "/webhooks/{webhook_id}"),
    ("patch", "/webhooks/{webhook_id}"),
    ("delete", "/webhooks/{webhook_id}"),
    ("get", "/webhooks/{webhook_id}/deliveries"),
    ("post", "/webhooks/{webhook_id}/test"),
    ("get", "/webhooks/events/types"),
    ("post", "/api/v1/generate"),
    ("get", "/api/v1/jobs/{job_id}"),
    ("get", "/api/v1/jobs/{job_id}/download"),
    ("get", "/api/v1/credits"),
    ("get", "/api/v1/health"),
    ("get", "/health"),
]

V1_API_KEY_OPERATIONS = [
    ("post", "/api/v1/generate"),
    ("get", "/api/v1/jobs/{job_id}"),
    ("get", "/api/v1/jobs/{job_id}/download"),
    ("get", "/api/v1/credits"),
]

V1_STUB_OPERATIONS = [
    ("post", "/api/v1/generate"),
    ("get", "/api/v1/jobs/{job_id}"),
    ("get", "/api/v1/jobs/{job_id}/download"),
]

V2_OPERATIONS = [
    ("post", "/v2/generate"),
    ("get", "/v2/adapters"),
    ("get", "/v2/catalog"),
    ("post", "/v2/estimate"),
]

WEBHOOK_OPERATIONS = [
    ("get", "/webhooks"),
    ("post", "/webhooks"),
    ("get", "/webhooks/{webhook_id}"),
    ("patch", "/webhooks/{webhook_id}"),
    ("delete", "/webhooks/{webhook_id}"),
    ("get", "/webhooks/{webhook_id}/deliveries"),
    ("post", "/webhooks/{webhook_id}/test"),
    ("get", "/webhooks/events/types"),
]

PUBLIC_OPERATIONS = [
    ("get", "/v2/adapters"),
    ("get", "/v2/catalog"),
    ("post", "/v2/estimate"),
    ("get", "/api/v1/health"),
    ("get", "/health"),
    ("get", "/health/deep"),
    ("get", "/llms.txt"),
]


@pytest.fixture(scope="module")
def spec():
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runtime_paths():
    """Effective FastAPI routes as OpenAPI paths (flattens included routers)."""
    import app as backend

    return backend.app.openapi()["paths"]


@pytest.fixture(scope="module")
def client():
    import app as backend

    return TestClient(backend.app)


def _iter_operations(spec):
    """Yield (method, path, operation) for every operation in the spec."""
    for path, path_item in spec["paths"].items():
        for method, operation in path_item.items():
            if str(method).lower() in HTTP_METHODS and isinstance(operation, dict):
                yield method.lower(), path, operation


def _security_scheme_names(operation):
    names = set()
    for requirement in operation.get("security", []):
        names.update(requirement.keys())
    return names


def _collect_refs(node, refs):
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            refs.append(ref)
        for value in node.values():
            _collect_refs(value, refs)
    elif isinstance(node, list):
        for item in node:
            _collect_refs(item, refs)


def _normalize_schema(node):
    """Drop documentation-only keys and map Pydantic $defs refs to components."""
    if isinstance(node, dict):
        return {
            key: _normalize_schema(value)
            for key, value in node.items()
            if key not in {"title", "description", "default"}
        }
    if isinstance(node, list):
        return [_normalize_schema(value) for value in node]
    if isinstance(node, str):
        return node.replace("#/$defs/", "#/components/schemas/")
    return node


# ---------------------------------------------------------------------------
# Spec structure and runtime parity
# ---------------------------------------------------------------------------


def test_spec_is_openapi_31(spec):
    assert spec["openapi"].startswith("3.1")


def test_every_documented_operation_resolves_to_a_runtime_route(spec, runtime_paths):
    """Every spec path+method must exist on the real FastAPI app."""
    for method, path, _operation in _iter_operations(spec):
        assert path in runtime_paths, (
            f"OpenAPI path {path!r} (documented for {method.upper()}) does not "
            "resolve to a FastAPI route"
        )
        assert method in runtime_paths[path], (
            f"OpenAPI operation {method.upper()} {path} does not resolve to a "
            f"FastAPI route; runtime methods: {sorted(runtime_paths[path])}"
        )


@pytest.mark.parametrize("method,path", REQUIRED_OPERATIONS)
def test_required_agent_surface_is_in_spec_and_runtime(
    spec, runtime_paths, method, path
):
    path_item = spec["paths"].get(path)
    assert path_item is not None, f"Required path missing from sdk/openapi.json: {path}"
    assert method in path_item, (
        f"Required operation missing from sdk/openapi.json: {method.upper()} {path}"
    )
    assert path in runtime_paths and method in runtime_paths[path], (
        f"Required operation does not resolve to a FastAPI route: "
        f"{method.upper()} {path}"
    )


def test_every_operation_has_unique_operation_id_and_responses(spec):
    seen = {}
    for method, path, operation in _iter_operations(spec):
        operation_id = operation.get("operationId")
        assert isinstance(operation_id, str) and operation_id.strip(), (
            f"Operation missing operationId: {method.upper()} {path}"
        )
        assert operation_id not in seen, (
            f"Duplicate operationId {operation_id!r} on {method.upper()} {path} "
            f"and {seen[operation_id]}"
        )
        seen[operation_id] = f"{method.upper()} {path}"

        responses = operation.get("responses")
        assert isinstance(responses, dict) and responses, (
            f"Operation has no responses: {method.upper()} {path}"
        )
        for status, response in responses.items():
            assert str(status).isdigit() or status == "default", (
                f"Invalid response status {status!r} on {method.upper()} {path}"
            )
            assert isinstance(response, dict) and response.get("description"), (
                f"Response {status} lacks a description on {method.upper()} {path}"
            )


def test_all_local_refs_resolve(spec):
    """Every JSON pointer in the spec must resolve inside the spec."""
    refs = []
    _collect_refs(spec, refs)
    assert refs, "Spec should reference its component schemas"

    for ref in refs:
        target = spec
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            assert isinstance(target, dict) and part in target, (
                f"Unresolved $ref: {ref}"
            )
            target = target[part]


# ---------------------------------------------------------------------------
# Security truth
# ---------------------------------------------------------------------------


def test_security_schemes_define_jwt_bearer_and_api_key_header(spec):
    schemes = spec["components"].get("securitySchemes", {})
    assert "HTTPBearer" in schemes, "components.securitySchemes missing HTTPBearer"
    bearer = schemes["HTTPBearer"]
    assert bearer["type"] == "http"
    assert bearer["scheme"] == "bearer"
    assert bearer.get("bearerFormat", "").upper() == "JWT"

    assert "APIKeyHeader" in schemes, "components.securitySchemes missing APIKeyHeader"
    api_key = schemes["APIKeyHeader"]
    assert api_key["type"] == "apiKey"
    assert api_key["in"] == "header"
    assert api_key["name"] == "X-API-Key"


def test_every_referenced_security_scheme_is_defined(spec):
    defined = set(spec["components"].get("securitySchemes", {}))
    for method, path, operation in _iter_operations(spec):
        for name in _security_scheme_names(operation):
            assert name in defined, (
                f"{method.upper()} {path} references undefined security scheme {name!r}"
            )


def test_v2_never_claims_api_key_access(spec):
    """V2 routes use JWT (or no auth), never X-API-Key."""
    for method, path, operation in _iter_operations(spec):
        if not path.startswith("/v2/"):
            continue
        names = _security_scheme_names(operation)
        assert "APIKeyHeader" not in names, (
            f"{method.upper()} {path} must not claim API-key authentication"
        )

    generate = spec["paths"]["/v2/generate"]["post"]
    assert _security_scheme_names(generate) == {"HTTPBearer"}, (
        "POST /v2/generate must require the HTTPBearer JWT scheme"
    )


def test_per_operation_security_matches_runtime_auth(spec):
    for method, path in V1_API_KEY_OPERATIONS:
        names = _security_scheme_names(spec["paths"][path][method])
        assert "APIKeyHeader" in names, (
            f"{method.upper()} {path} must require APIKeyHeader"
        )
        assert "HTTPBearer" not in names, (
            f"{method.upper()} {path} must not claim JWT bearer authentication"
        )

    for method, path in WEBHOOK_OPERATIONS:
        names = _security_scheme_names(spec["paths"][path][method])
        assert "HTTPBearer" in names, (
            f"{method.upper()} {path} must require the HTTPBearer JWT scheme"
        )
        assert "APIKeyHeader" not in names, (
            f"{method.upper()} {path} must not claim API-key authentication"
        )

    for method, path in PUBLIC_OPERATIONS:
        names = _security_scheme_names(spec["paths"][path][method])
        assert not names, (
            f"{method.upper()} {path} is public at runtime and must not declare "
            f"a security requirement, got {sorted(names)}"
        )


# ---------------------------------------------------------------------------
# V2 schemas and truthful errors
# ---------------------------------------------------------------------------


def test_generation_schemas_match_runtime_pydantic_models(spec):
    """The spec's V2 schemas must track src/backend/generation/types.py."""
    from generation.types import (
        AdapterConstraints,
        ComputeTarget,
        GenerationRequest,
        GenerationResult,
        LoraFormat,
        LoraStackItem,
        MediaType,
        Operation,
    )

    components = spec["components"]["schemas"]

    for model in (
        GenerationRequest,
        GenerationResult,
        AdapterConstraints,
        LoraStackItem,
    ):
        runtime_schema = model.model_json_schema()
        documented = components[model.__name__]
        assert set(documented.get("properties", {})) == set(
            runtime_schema["properties"]
        ), f"Spec schema {model.__name__} drifted from the Pydantic model properties"
        assert set(documented.get("required", [])) == set(
            runtime_schema.get("required", [])
        ), (
            f"Spec schema {model.__name__} drifted from the Pydantic model required fields"
        )
        assert _normalize_schema(documented.get("properties", {})) == _normalize_schema(
            runtime_schema["properties"]
        ), (
            f"Spec schema {model.__name__} drifted from the Pydantic model property "
            "schemas (types, nullability or constraints)"
        )

    for enum_cls in (Operation, MediaType, ComputeTarget, LoraFormat):
        documented = components[enum_cls.__name__]
        assert documented["enum"] == [member.value for member in enum_cls], (
            f"Spec enum {enum_cls.__name__} drifted from the runtime enum"
        )

    adapter_info = components["AdapterInfo"]
    assert set(adapter_info["properties"]) == {
        "name",
        "model_family",
        "supported_ops",
        "input_types",
        "output_type",
        "compute",
        "lora_format",
        "constraints",
    }, "AdapterInfo must document every field returned by GenerationAdapter.to_dict()"


def test_v2_generate_documents_truthful_error_responses(spec):
    responses = spec["paths"]["/v2/generate"]["post"]["responses"]
    for status in ("200", "400", "401", "402", "413", "422", "500", "503"):
        assert status in responses, (
            f"POST /v2/generate is missing documented response {status}"
        )

    assert "200" in spec["paths"]["/v2/adapters"]["get"]["responses"]
    assert "503" in spec["paths"]["/v2/adapters"]["get"]["responses"]
    catalog_responses = spec["paths"]["/v2/catalog"]["get"]["responses"]
    for status in ("200", "422", "503"):
        assert status in catalog_responses, (
            f"GET /v2/catalog is missing documented response {status}"
        )
    estimate_responses = spec["paths"]["/v2/estimate"]["post"]["responses"]
    for status in ("200", "400", "422", "503"):
        assert status in estimate_responses, (
            f"POST /v2/estimate is missing documented response {status}"
        )


def test_v2_operations_document_request_id_header_and_error_envelopes(spec):
    """V2 operations document X-Request-ID and the request_id/code envelope."""
    components = spec["components"]["schemas"]
    for method, path in V2_OPERATIONS:
        operation = spec["paths"][path][method]
        header_params = [
            parameter
            for parameter in operation.get("parameters", [])
            if parameter.get("in") == "header"
            and parameter.get("name") == "X-Request-ID"
        ]
        assert len(header_params) == 1, (
            f"{method.upper()} {path} must declare one optional X-Request-ID header"
        )
        assert header_params[0].get("required") is False
        assert header_params[0]["schema"]["pattern"] == "^[A-Za-z0-9._:-]{1,128}$"

        for status, response in operation["responses"].items():
            assert "X-Request-ID" in response.get("headers", {}), (
                f"{method.upper()} {path} response {status} must document the "
                "X-Request-ID response header"
            )
            if str(status).startswith("2"):
                continue
            ref = response["content"]["application/json"]["schema"]["$ref"]
            schema_name = ref.rsplit("/", 1)[-1]
            schema = components[schema_name]
            properties = schema["properties"]
            assert {"detail", "request_id", "code"} <= set(properties), (
                f"{method.upper()} {path} response {status} schema {schema_name} "
                "must include detail, request_id and code"
            )
            assert {"detail", "request_id", "code"} <= set(
                schema.get("required", [])
            ), (
                f"{status} response schema {schema_name} must require the envelope fields"
            )


def test_v2_error_envelopes_match_documented_runtime_schemas(client, monkeypatch):
    """Runtime V2 error bodies match the documented envelope component schemas."""
    import src.backend.generation.v2_api as v2_api

    components = json.loads(SPEC_PATH.read_text(encoding="utf-8"))["components"][
        "schemas"
    ]

    monkeypatch.setattr(v2_api, "_registry", None)
    not_initialized = client.get("/v2/adapters")
    assert not_initialized.status_code == 503
    v2_error = components["V2Error"]
    assert set(not_initialized.json()) == set(v2_error["required"])
    assert (
        not_initialized.json()["request_id"] == not_initialized.headers["X-Request-ID"]
    )
    assert not_initialized.json()["code"] in v2_error["properties"]["code"]["examples"]

    validation = client.post(
        "/v2/generate", json={"operation": "invalid_op", "target_type": "image"}
    )
    assert validation.status_code == 422
    v2_validation = components["V2ValidationError"]
    assert set(validation.json()) == set(v2_validation["required"])
    assert validation.json()["code"] == v2_validation["properties"]["code"]["const"]
    assert validation.json()["request_id"] == validation.headers["X-Request-ID"]
    assert isinstance(validation.json()["detail"], list)
    assert set(validation.json()["detail"][0]) >= {"loc", "msg", "type"}


def test_webhook_and_v1_error_responses_are_truthful(spec):
    webhook_401 = spec["paths"]["/webhooks"]["get"]["responses"]
    assert "401" in webhook_401
    assert "503" in webhook_401
    assert "404" in spec["paths"]["/webhooks/{webhook_id}"]["get"]["responses"]
    assert "400" in spec["paths"]["/webhooks/{webhook_id}/test"]["post"]["responses"]

    credits = spec["paths"]["/api/v1/credits"]["get"]["responses"]
    assert "200" in credits
    assert "401" in credits
    assert "500" in credits
    assert "503" in credits


@pytest.mark.parametrize("method,path", V1_STUB_OPERATIONS)
def test_v1_stubs_stay_truthful(spec, method, path):
    operation = spec["paths"][path][method]
    assert "501" in operation["responses"]
    assert "200" not in operation["responses"]
    assert "401" in operation["responses"]
    assert operation.get("deprecated") is True
    assert operation.get("x-not-implemented") is True


# ---------------------------------------------------------------------------
# GET /llms.txt
# ---------------------------------------------------------------------------


def test_llms_txt_returns_markdown_agent_index(client):
    response = client.get("/llms.txt")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")

    text = response.text
    assert text.startswith("# Oelala")
    # Real V2 surface and its JWT-only auth.
    for needle in (
        "POST /v2/generate",
        "GET /v2/adapters",
        "GET /v2/catalog",
        "POST /v2/estimate",
        "GET /webhooks",
        "/webhooks/events/types",
        "GET /health",
        "GET /health/deep",
        "JWT",
    ):
        assert needle in text, f"/llms.txt is missing {needle!r}"

    # Truthful statements for the current runtime (line-wrap tolerant).
    normalized = " ".join(text.split())
    assert "API keys (`X-API-Key`) are not accepted" in normalized
    assert "no `/v2/jobs` endpoint" in normalized
    assert "HTTP 501" in normalized
    assert "X-API-Key" in normalized

    # Links to the machine-readable contract and docs.
    assert "sdk/openapi.json" in text
    assert "docs/API_v1.md" in text


def test_llms_txt_is_public_and_documented(spec, runtime_paths):
    assert "/llms.txt" in runtime_paths and "get" in runtime_paths["/llms.txt"]
    operation = spec["paths"]["/llms.txt"]["get"]
    assert not operation.get("security"), "/llms.txt must be public"


def test_llms_txt_makes_no_private_address_claims():
    text = (backend_dir / "llms_api.py").read_text(encoding="utf-8")
    assert not re.search(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b",
        text,
    ), "/llms.txt module contains a private IPv4 address"

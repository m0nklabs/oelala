"""Tests for request IDs and the structured V2 error envelope (issue #480).

CI-safe: no network, database, ComfyUI or GPU. The real FastAPI app is exercised
for the public `/health`, `/v2/*` and `/api/v1/*` surfaces; a minimal app is used
for 500/unhandled-exception cases so error handling is tested in isolation.
"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import app as backend  # noqa: E402

# The included V2 router's endpoint functions live in this module instance
# (``app.py`` imports ``src.backend.generation.v2_api``). Patching ``_router``
# or ``_registry`` here is what the real app's routes read.
import src.backend.generation.v2_api as v2_api  # noqa: E402
from request_ids import (  # noqa: E402
    REQUEST_ID_HEADER,
    REQUEST_ID_PATTERN,
    install_request_id_support,
    resolve_request_id,
)
from runpod_payload_limits import PayloadTooLargeError  # noqa: E402

HEX32 = re.compile(r"^[0-9a-f]{32}$")
SAFE_REQUEST_IDS = [
    "abc-123.Z_x:y",
    "00000000-0000-4000-8000-000000000000",
    "a" * 128,
]
UNSAFE_REQUEST_IDS = [
    "",
    "bad id",
    "id/with/slash",
    "<script>alert(1)</script>",
    "semi;colon,equals=sign",
    "a" * 129,
]


class _StubRouter:
    """Minimal GenerationRouter stand-in for V2 error-path tests."""

    def __init__(self, *, dispatch_error=None, resolve_error=None):
        self.dispatch_error = dispatch_error
        self.resolve_error = resolve_error

    async def dispatch(self, req, user, **kwargs):
        if self.dispatch_error is not None:
            raise self.dispatch_error
        raise AssertionError("dispatch should not succeed in this test")

    def resolve_adapter(self, req):
        if self.resolve_error is not None:
            raise self.resolve_error
        raise AssertionError("resolve_adapter should not succeed in this test")


class _BrokenRegistry:
    def list_all(self):
        raise RuntimeError("secret registry failure detail")


@pytest.fixture
def minimal_app():
    """Small app with only the request-id support installed."""
    test_app = FastAPI()
    install_request_id_support(test_app)

    @test_app.get("/ok")
    async def ok(request: Request):
        return {"request_id": request.state.request_id}

    @test_app.get("/boom")
    async def boom():
        raise RuntimeError("top secret exception text")

    @test_app.get("/v2/boom")
    async def v2_boom():
        raise RuntimeError("top secret v2 exception text")

    return test_app


@pytest.fixture
def minimal_client(minimal_app):
    return TestClient(minimal_app, raise_server_exceptions=False)


@pytest.fixture
def client():
    return TestClient(backend.app)


@pytest.fixture
def silent_health(monkeypatch):
    """Keep /health away from real ComfyUI/RunPod probes."""
    monkeypatch.setattr(backend, "_comfyui_probe_once", lambda: False)
    monkeypatch.setattr(backend, "_runpod_probe_once", lambda: False)


def _assert_envelope(response, *, status, code, detail=None):
    assert response.status_code == status, response.text
    header = response.headers.get(REQUEST_ID_HEADER)
    assert header, "X-Request-ID response header missing"
    body = response.json()
    assert set(body) == {"detail", "request_id", "code"}, body
    assert body["request_id"] == header
    assert body["code"] == code
    if detail is not None:
        assert body["detail"] == detail
    return body


# ---------------------------------------------------------------------------
# Request-ID middleware
# ---------------------------------------------------------------------------


def test_generated_request_id_on_200_404_and_500(minimal_client):
    """A generated id is present on success, not-found and unhandled errors."""
    ok = minimal_client.get("/ok")
    assert ok.status_code == 200
    ok_id = ok.headers[REQUEST_ID_HEADER]
    assert HEX32.fullmatch(ok_id)
    assert ok.json()["request_id"] == ok_id

    missing = minimal_client.get("/missing")
    assert missing.status_code == 404
    missing_id = missing.headers[REQUEST_ID_HEADER]
    assert HEX32.fullmatch(missing_id)
    assert missing.json() == {"detail": "Not Found"}  # non-V2 body unchanged

    failed = minimal_client.get("/boom")
    assert failed.status_code == 500
    failed_id = failed.headers[REQUEST_ID_HEADER]
    assert HEX32.fullmatch(failed_id)
    # Non-V2 unhandled 500 keeps Starlette's default plain-text body.
    assert failed.text == "Internal Server Error"


@pytest.mark.parametrize("inbound", SAFE_REQUEST_IDS)
def test_safe_inbound_request_id_is_echoed(minimal_client, inbound):
    assert REQUEST_ID_PATTERN.fullmatch(inbound)
    response = minimal_client.get("/ok", headers={REQUEST_ID_HEADER: inbound})
    assert response.status_code == 200
    assert response.headers[REQUEST_ID_HEADER] == inbound
    assert response.json()["request_id"] == inbound


@pytest.mark.parametrize("inbound", UNSAFE_REQUEST_IDS)
def test_unsafe_inbound_request_id_is_replaced(minimal_client, inbound):
    response = minimal_client.get("/ok", headers={REQUEST_ID_HEADER: inbound})
    assert response.status_code == 200
    replacement = response.headers[REQUEST_ID_HEADER]
    assert replacement != inbound
    assert HEX32.fullmatch(replacement)
    assert response.json()["request_id"] == replacement


def test_resolve_request_id_accepts_safe_tokens_and_generates_otherwise():
    assert resolve_request_id("safe.id:123-ABC_x") == "safe.id:123-ABC_x"
    for unsafe in (None, "", "bad id", "a" * 129, "id;drop"):
        generated = resolve_request_id(unsafe)
        assert HEX32.fullmatch(generated)


def test_header_present_on_health_and_v2(client, silent_health, monkeypatch):
    health = client.get("/health")
    assert health.status_code == 200
    assert REQUEST_ID_HEADER in health.headers

    monkeypatch.setattr(v2_api, "_registry", None)
    adapters = client.get(
        "/v2/adapters", headers={REQUEST_ID_HEADER: "health-and-v2-id"}
    )
    assert adapters.status_code == 503
    assert adapters.headers[REQUEST_ID_HEADER] == "health-and-v2-id"


# ---------------------------------------------------------------------------
# V2 structured error envelope
# ---------------------------------------------------------------------------


def test_v2_generate_503_not_initialized_envelope(client, monkeypatch):
    monkeypatch.setattr(v2_api, "_router", None)
    response = client.post(
        "/v2/generate",
        headers={REQUEST_ID_HEADER: "not-initialized-id"},
        json={"operation": "generate", "target_type": "image", "prompt": "x"},
    )
    body = _assert_envelope(
        response,
        status=503,
        code="v2_not_initialized",
        detail="V2 API not initialized",
    )
    assert body["request_id"] == "not-initialized-id"


def test_v2_adapters_503_not_initialized_envelope(client, monkeypatch):
    monkeypatch.setattr(v2_api, "_registry", None)
    response = client.get("/v2/adapters")
    _assert_envelope(
        response,
        status=503,
        code="v2_not_initialized",
        detail="V2 API not initialized",
    )


def test_v2_estimate_503_not_initialized_envelope(client, monkeypatch):
    monkeypatch.setattr(v2_api, "_router", None)
    response = client.post(
        "/v2/estimate",
        json={"operation": "generate", "target_type": "image", "prompt": "x"},
    )
    _assert_envelope(
        response,
        status=503,
        code="v2_not_initialized",
        detail="V2 API not initialized",
    )


def test_v2_generate_400_invalid_request_envelope(client, monkeypatch):
    monkeypatch.setattr(
        v2_api,
        "_router",
        _StubRouter(dispatch_error=ValueError("No adapter found")),
    )
    response = client.post(
        "/v2/generate",
        json={"operation": "generate", "target_type": "image", "prompt": "x"},
    )
    _assert_envelope(
        response,
        status=400,
        code="invalid_request",
        detail="No adapter found",
    )


def test_v2_estimate_400_invalid_request_envelope(client, monkeypatch):
    monkeypatch.setattr(
        v2_api,
        "_router",
        _StubRouter(resolve_error=ValueError("No adapter found")),
    )
    response = client.post(
        "/v2/estimate",
        json={"operation": "upscale", "target_type": "video"},
    )
    _assert_envelope(
        response,
        status=400,
        code="invalid_request",
        detail="No adapter found",
    )


def test_v2_generate_413_payload_too_large_envelope(client, monkeypatch):
    monkeypatch.setattr(
        v2_api,
        "_router",
        _StubRouter(dispatch_error=PayloadTooLargeError("payload is too large")),
    )
    response = client.post(
        "/v2/generate",
        json={"operation": "generate", "target_type": "image", "prompt": "x"},
    )
    _assert_envelope(
        response,
        status=413,
        code="payload_too_large",
        detail="payload is too large",
    )


def test_v2_generate_runpod_size_rejection_maps_to_413_envelope(client, monkeypatch):
    monkeypatch.setattr(
        v2_api,
        "_router",
        _StubRouter(
            dispatch_error=RuntimeError("RunPod rejects request bodies above 10 MiB")
        ),
    )
    response = client.post(
        "/v2/generate",
        json={"operation": "generate", "target_type": "image", "prompt": "x"},
    )
    body = _assert_envelope(response, status=413, code="payload_too_large")
    assert "too large for the cloud worker" in body["detail"]
    assert "RunPod rejects request bodies above" not in response.text


def test_v2_generate_422_validation_error_envelope(client):
    response = client.post(
        "/v2/generate",
        headers={REQUEST_ID_HEADER: "validation-id"},
        json={"operation": "invalid_op", "target_type": "image"},
    )
    body = _assert_envelope(response, status=422, code="validation_error")
    assert body["request_id"] == "validation-id"
    # `detail` keeps FastAPI's validation error list unchanged.
    assert isinstance(body["detail"], list)
    assert body["detail"]
    assert body["detail"][0]["loc"] == ["body", "operation"]
    assert body["detail"][0]["type"] == "enum"


def test_v2_estimate_422_validation_error_envelope(client):
    response = client.post("/v2/estimate", json={})
    body = _assert_envelope(response, status=422, code="validation_error")
    assert isinstance(body["detail"], list)
    assert body["detail"]


def test_v2_generate_500_generation_failed_envelope_without_leaking_text(
    client, monkeypatch
):
    monkeypatch.setattr(
        v2_api,
        "_router",
        _StubRouter(dispatch_error=RuntimeError("secret database password")),
    )
    response = client.post(
        "/v2/generate",
        json={"operation": "generate", "target_type": "image", "prompt": "x"},
    )
    body = _assert_envelope(
        response,
        status=500,
        code="generation_failed",
        detail="Internal generation error",
    )
    assert body["request_id"] == response.headers[REQUEST_ID_HEADER]
    assert "secret database password" not in response.text


def test_v2_unhandled_exception_500_envelope_with_request_id():
    """An unhandled /v2 exception returns the envelope and leaks no exception text."""
    test_app = FastAPI()
    install_request_id_support(test_app)

    @test_app.get("/v2/explode")
    async def explode():
        raise RuntimeError("secret v2 exception text")

    test_client = TestClient(test_app, raise_server_exceptions=False)
    response = test_client.get(
        "/v2/explode", headers={REQUEST_ID_HEADER: "unhandled-v2-id"}
    )
    body = _assert_envelope(
        response,
        status=500,
        code="internal_error",
        detail="Internal server error",
    )
    assert body["request_id"] == "unhandled-v2-id"
    assert "secret v2 exception text" not in response.text


def test_real_v2_unhandled_exception_envelope(client, monkeypatch):
    """An unhandled exception inside a real /v2 route gets the 500 envelope."""
    monkeypatch.setattr(v2_api, "_registry", _BrokenRegistry())
    server_client = TestClient(backend.app, raise_server_exceptions=False)
    response = server_client.get(
        "/v2/adapters", headers={REQUEST_ID_HEADER: "real-unhandled-id"}
    )
    body = _assert_envelope(
        response,
        status=500,
        code="internal_error",
        detail="Internal server error",
    )
    assert body["request_id"] == "real-unhandled-id"
    assert "secret registry failure detail" not in response.text


def test_v2_http_503_other_than_not_initialized_gets_service_unavailable(
    client, monkeypatch
):
    monkeypatch.setattr(
        v2_api,
        "_router",
        _StubRouter(
            dispatch_error=HTTPException(
                status_code=503, detail="configuration missing: SUPABASE_URL"
            )
        ),
    )
    response = client.post(
        "/v2/generate",
        json={"operation": "generate", "target_type": "image", "prompt": "x"},
    )
    _assert_envelope(
        response,
        status=503,
        code="service_unavailable",
        detail="configuration missing: SUPABASE_URL",
    )


def test_v2_402_insufficient_credits_envelope_preserves_detail_object(
    client, monkeypatch
):
    detail = {
        "error": "insufficient_credits",
        "required": 5,
        "available": 0,
        "packages": [],
    }
    monkeypatch.setattr(
        v2_api,
        "_router",
        _StubRouter(dispatch_error=HTTPException(status_code=402, detail=detail)),
    )
    response = client.post(
        "/v2/generate",
        json={"operation": "generate", "target_type": "image", "prompt": "x"},
    )
    body = _assert_envelope(response, status=402, code="insufficient_credits")
    assert body["detail"] == detail
    assert body["request_id"] == response.headers[REQUEST_ID_HEADER]


def test_v2_unknown_route_and_method_envelopes(client):
    missing = client.get("/v2/does-not-exist")
    _assert_envelope(missing, status=404, code="not_found", detail="Not Found")

    wrong_method = client.get("/v2/generate")
    _assert_envelope(
        wrong_method, status=405, code="method_not_allowed", detail="Method Not Allowed"
    )


# ---------------------------------------------------------------------------
# Non-V2 isolation
# ---------------------------------------------------------------------------


def test_non_v2_api_v1_501_body_unchanged_and_header_present(client):
    """API v1 501 stubs keep their existing {"detail": ...} body."""
    from api_key_auth import get_api_key_user

    backend.app.dependency_overrides[get_api_key_user] = lambda: SimpleNamespace(
        id="test-user-480"
    )
    try:
        response = client.post(
            "/api/v1/generate",
            headers={REQUEST_ID_HEADER: "v1-not-implemented-id"},
            json={"type": "text-to-image", "prompt": "a landscape"},
        )
    finally:
        backend.app.dependency_overrides.pop(get_api_key_user, None)

    assert response.status_code == 501
    assert response.headers[REQUEST_ID_HEADER] == "v1-not-implemented-id"
    body = response.json()
    assert set(body) == {"detail"}, body
    assert "not implemented" in body["detail"].lower()


def test_non_v2_validation_error_body_unchanged_and_header_present(client):
    """Non-V2 422 bodies stay FastAPI's {"detail": [...]} shape."""
    from api_key_auth import get_api_key_user

    backend.app.dependency_overrides[get_api_key_user] = lambda: SimpleNamespace(
        id="test-user-480"
    )
    try:
        response = client.post(
            "/api/v1/generate",
            headers={REQUEST_ID_HEADER: "v1-validation-id"},
            json={},
        )
    finally:
        backend.app.dependency_overrides.pop(get_api_key_user, None)
    assert response.status_code == 422
    assert response.headers[REQUEST_ID_HEADER] == "v1-validation-id"
    body = response.json()
    assert set(body) == {"detail"}, body
    assert isinstance(body["detail"], list)


def test_non_v2_unhandled_500_keeps_plain_text_body(minimal_client):
    response = minimal_client.get(
        "/boom", headers={REQUEST_ID_HEADER: "non-v2-boom-id"}
    )
    assert response.status_code == 500
    assert response.headers[REQUEST_ID_HEADER] == "non-v2-boom-id"
    assert response.text == "Internal Server Error"

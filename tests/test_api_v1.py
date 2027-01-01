"""
Tests for API v1 REST endpoints.

Generation, job-status and download are not implemented and must return HTTP 501
without checking or deducting credits. API-key authentication, health and
credits coverage is preserved.
"""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient

# Add src/backend to path
backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

VALID_API_KEY = "oelala_test_valid_key"
AUTH_HEADERS = {"X-API-Key": VALID_API_KEY}
STUB_OPERATIONS = [
    ("post", "/api/v1/generate"),
    ("get", "/api/v1/jobs/{job_id}"),
    ("get", "/api/v1/jobs/{job_id}/download"),
]


@pytest.fixture
def mock_supabase():
    """Mock Supabase client."""
    with patch("credits.get_credit_manager") as mock:
        # Create a mock manager
        manager = Mock()

        # Create a mock supabase client
        supabase = Mock()
        manager.supabase = supabase
        manager.service_key = "test-service-key"

        # Mock RPC call for API key validation
        def mock_rpc(func_name, params):
            result = Mock()
            if func_name == "validate_api_key":
                # Simulate valid key
                if (
                    params.get("p_key_hash")
                    == hashlib.sha256(VALID_API_KEY.encode()).hexdigest()
                ):
                    result.data = [
                        {
                            "valid": True,
                            "user_id": "test-user-123",
                            "key_id": "test-key-456",
                            "error": None,
                        }
                    ]
                else:
                    result.data = [
                        {
                            "valid": False,
                            "user_id": None,
                            "key_id": None,
                            "error": "Invalid API key",
                        }
                    ]
            result.execute = lambda: result
            return result

        supabase.rpc = mock_rpc

        # Balance lookup used by GET /api/v1/credits
        manager.get_balance = AsyncMock(
            return_value=Mock(balance=100, lifetime_purchased=200, lifetime_used=100)
        )

        mock.return_value = manager

        # ``api_v1`` binds this name at import time (``from credits import ...``), so
        # patching ``credits`` alone does not reach it once the module has already been
        # imported by an earlier test module — this test then talks to the real manager
        # and fails with a 500. Patch the binding where it is actually used.
        with patch("api_v1.get_credit_manager", return_value=manager):
            yield manager


@pytest.fixture
def mock_credits():
    """Spy on credit operations: the 501 stubs must never bill the user.

    Both the source module (catches calls routed through ``credits_api``) and the
    ``api_v1`` bindings (catches direct imports) are patched, so a regression that
    reintroduces billing fails regardless of the import style.
    """
    with (
        patch("credits_api.check_credits", new_callable=AsyncMock) as check_source,
        patch("credits_api.deduct_credits", new_callable=AsyncMock) as deduct_source,
        patch(
            "api_v1.check_credits", new_callable=AsyncMock, create=True
        ) as check_bound,
        patch(
            "api_v1.deduct_credits", new_callable=AsyncMock, create=True
        ) as deduct_bound,
    ):
        yield {
            "check": check_source,
            "deduct": deduct_source,
            "bound_check": check_bound,
            "bound_deduct": deduct_bound,
        }


def assert_no_billing(mock_credits):
    """Fail if any credit check or deduction was attempted."""
    assert not mock_credits["check"].called, "check_credits was called"
    assert not mock_credits["deduct"].called, "deduct_credits was called"
    assert not mock_credits["bound_check"].called, "api_v1.check_credits was called"
    assert not mock_credits["bound_deduct"].called, "api_v1.deduct_credits was called"


@pytest.fixture
def client(mock_supabase, mock_credits):
    """Test client with mocked dependencies."""
    # Set environment variable for service key
    import os

    os.environ["SUPABASE_SERVICE_KEY"] = "test-service-key"
    os.environ["SUPABASE_URL"] = "https://test.supabase.co"

    # Import app after mocks are set up
    from app import app

    return TestClient(app)


def test_health_check(client):
    """Test API v1 health check endpoint (no auth required)."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "timestamp" in data


def test_health_check_logging(client):
    """Test API v1 health check logs timestamp and client IP when DEBUG is enabled."""
    with patch("api_v1.DEBUG", True), patch("api_v1.logger.info") as mock_logger_info:
        response = client.get("/api/v1/health")
        assert response.status_code == 200

        # Verify logger.info was called via debug_log when DEBUG is enabled
        assert mock_logger_info.called, (
            "logger.info should have been called when DEBUG=True"
        )

        # Get the log message that was passed to logger.info
        call_args = mock_logger_info.call_args
        log_message = call_args[0][0] if call_args else ""

        # Verify log contains required info
        assert "🌐 API-v1:" in log_message
        assert "Health check:" in log_message
        assert "timestamp=" in log_message
        assert "client_ip=" in log_message


def test_generate_without_api_key(client):
    """Test generation endpoint requires API key."""
    response = client.post(
        "/api/v1/generate",
        json={
            "type": "text-to-image",
            "prompt": "a beautiful landscape",
        },
    )
    assert response.status_code == 401
    assert "API key required" in response.json()["detail"]


def test_generate_with_invalid_api_key(client):
    """Test generation with invalid API key."""
    response = client.post(
        "/api/v1/generate",
        headers={"X-API-Key": "oelala_invalid_key"},
        json={
            "type": "text-to-image",
            "prompt": "a beautiful landscape",
        },
    )
    assert response.status_code == 401
    assert "Invalid or expired API key" in response.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [
        {
            "type": "text-to-image",
            "prompt": "a beautiful landscape",
            "width": 1024,
            "height": 1024,
            "steps": 20,
        },
        {
            "type": "text-to-video",
            "prompt": "a flowing river",
            "duration_seconds": 3,
        },
        {
            "type": "image-to-video",
            "prompt": "camera pans slowly",
            "image_url": "https://example.com/image.jpg",
            "duration_seconds": 5,
        },
    ],
    ids=["text-to-image", "text-to-video", "image-to-video"],
)
def test_generate_returns_501_without_billing(client, mock_credits, payload):
    """Authenticated generation requests return 501 and never touch credits."""
    response = client.post("/api/v1/generate", headers=AUTH_HEADERS, json=payload)

    assert response.status_code == 501
    detail = response.json()["detail"]
    assert "not implemented" in detail.lower()
    assert "no credits were charged" in detail.lower()
    assert_no_billing(mock_credits)


def test_generate_image_to_video_missing_url_returns_501(client, mock_credits):
    """The stub short-circuits before any request semantics or billing logic."""
    response = client.post(
        "/api/v1/generate",
        headers=AUTH_HEADERS,
        json={
            "type": "image-to-video",
            "prompt": "camera pans slowly",
            "duration_seconds": 5,
        },
    )

    assert response.status_code == 501
    assert_no_billing(mock_credits)


def test_generate_invalid_type(client):
    """Test generation with unsupported type."""
    response = client.post(
        "/api/v1/generate",
        headers=AUTH_HEADERS,
        json={
            "type": "invalid-type",
            "prompt": "test",
        },
    )

    # Should fail validation
    assert response.status_code == 422


def test_get_job_status_returns_501(client, mock_credits):
    """Job status returns 501 (not implemented) and never touches credits."""
    response = client.get(
        "/api/v1/jobs/test-job-123",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 501
    detail = response.json()["detail"]
    assert "not implemented" in detail.lower()
    assert "no status to report" in detail.lower()
    assert_no_billing(mock_credits)


def test_get_job_status_without_api_key(client):
    """Test job status requires authentication."""
    response = client.get("/api/v1/jobs/test-job-123")
    assert response.status_code == 401


def test_get_job_status_with_invalid_api_key(client):
    """Test job status rejects an invalid API key."""
    response = client.get(
        "/api/v1/jobs/test-job-123",
        headers={"X-API-Key": "oelala_invalid_key"},
    )
    assert response.status_code == 401


def test_download_job_result_returns_501(client, mock_credits):
    """Download returns 501 (not implemented) and never touches credits."""
    response = client.get(
        "/api/v1/jobs/test-job-123/download",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 501
    detail = response.json()["detail"]
    assert "not implemented" in detail.lower()
    assert "no result to download" in detail.lower()
    assert_no_billing(mock_credits)


def test_download_job_result_without_api_key(client):
    """Test download requires authentication."""
    response = client.get("/api/v1/jobs/test-job-123/download")
    assert response.status_code == 401


def test_download_job_result_with_invalid_api_key(client):
    """Test download rejects an invalid API key."""
    response = client.get(
        "/api/v1/jobs/test-job-123/download",
        headers={"X-API-Key": "oelala_invalid_key"},
    )
    assert response.status_code == 401


def test_get_credits(client):
    """Test credits balance endpoint."""
    response = client.get(
        "/api/v1/credits",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    data = response.json()
    assert "balance" in data
    assert "lifetime_purchased" in data
    assert "lifetime_used" in data
    assert isinstance(data["balance"], int)


def test_get_credits_without_api_key(client):
    """Test credits endpoint requires authentication."""
    response = client.get("/api/v1/credits")
    assert response.status_code == 401


def test_get_credits_with_invalid_api_key(client):
    """Test credits endpoint rejects an invalid API key."""
    response = client.get(
        "/api/v1/credits",
        headers={"X-API-Key": "oelala_invalid_key"},
    )
    assert response.status_code == 401


def test_api_key_format_validation(client):
    """Test API key format validation."""
    # Test with key that doesn't start with "oelala_"
    response = client.post(
        "/api/v1/generate",
        headers={"X-API-Key": "invalid_prefix_key"},
        json={
            "type": "text-to-image",
            "prompt": "test",
        },
    )

    assert response.status_code == 401
    assert "Invalid API key format" in response.json()["detail"]


@pytest.mark.parametrize(
    "prompt,expected_status",
    [
        ("valid prompt", 501),
        ("", 422),  # Empty prompt should fail validation
    ],
)
def test_generate_prompt_validation(client, prompt, expected_status):
    """Test prompt validation."""
    response = client.post(
        "/api/v1/generate",
        headers=AUTH_HEADERS,
        json={
            "type": "text-to-image",
            "prompt": prompt,
        },
    )

    assert response.status_code == expected_status


def test_generate_dimension_validation(client):
    """Test dimension constraints."""
    # Test with invalid dimensions
    response = client.post(
        "/api/v1/generate",
        headers=AUTH_HEADERS,
        json={
            "type": "text-to-image",
            "prompt": "test",
            "width": 100,  # Too small (min 256)
            "height": 5000,  # Too large (max 2048)
        },
    )

    assert response.status_code == 422  # Validation error


def test_get_credits_missing_supabase_url_is_503_configuration_error(
    client, monkeypatch
):
    import credits

    monkeypatch.setattr(credits, "SUPABASE_URL", "")
    monkeypatch.setattr(credits, "CREDITS_ENABLED", True)
    manager = credits.CreditManager(supabase_url="", service_key="service")
    with patch("api_v1.get_credit_manager", return_value=manager):
        response = client.get("/api/v1/credits", headers=AUTH_HEADERS)
    assert response.status_code == 503
    assert response.json()["detail"] == "configuration missing: SUPABASE_URL"


# ---------------------------------------------------------------------------
# OpenAPI contract checks
# ---------------------------------------------------------------------------


def _load_sdk_openapi():
    spec_path = Path(__file__).parent.parent / "sdk" / "openapi.json"
    return json.loads(spec_path.read_text(encoding="utf-8"))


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


def test_sdk_openapi_is_valid_and_matches_fastapi_routes(client):
    """The published OpenAPI spec is OpenAPI 3.1 and documents real routes only."""
    spec = _load_sdk_openapi()
    assert spec["openapi"].startswith("3.1")

    app_paths = client.app.openapi()["paths"]
    http_methods = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
    documented = []
    for path, path_item in spec["paths"].items():
        assert path in app_paths, f"Documented path not in FastAPI routes: {path}"
        for method in path_item:
            if method.lower() not in http_methods:
                continue
            assert method in app_paths[path], (
                f"Documented operation not in FastAPI routes: {method.upper()} {path}"
            )
            documented.append((method, path))

    assert ("post", "/api/v1/generate") in documented

    refs = []
    _collect_refs(spec, refs)
    for ref in refs:
        target = spec
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            assert isinstance(target, dict) and part in target, (
                f"Unresolved $ref: {ref}"
            )
            target = target[part]


@pytest.mark.parametrize("method,path", STUB_OPERATIONS)
def test_sdk_openapi_marks_stub_operations_501(method, path):
    """The three v1 stubs are documented as not implemented, returning 501."""
    spec = _load_sdk_openapi()
    operation = spec["paths"][path][method]

    assert "501" in operation["responses"]
    assert "200" not in operation["responses"]
    assert operation.get("x-not-implemented") is True
    assert "not implemented" in operation["description"].lower()


@pytest.mark.parametrize("method,path", STUB_OPERATIONS)
def test_fastapi_openapi_documents_501_for_stubs(client, method, path):
    """The app's generated OpenAPI also exposes the 501 stub contract."""
    operation = client.app.openapi()["paths"][path][method]

    assert "501" in operation["responses"]
    assert "200" not in operation["responses"]

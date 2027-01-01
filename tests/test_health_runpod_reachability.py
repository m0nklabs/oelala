"""Regression: /health's runpod_available reflects real RunPod reachability.

``RunPodClient.is_available()`` only checks configuration (the API key), so a
configured RunPod that is unreachable or has rejected credentials used to make
/health report ``runpod_available: true`` and ``degraded: false`` while
ComfyUI was offline.  ``runpod_available`` now requires the configured
RunPod endpoint to answer an authenticated health request within the bounded
probe timeout, and every failure is reported as unavailable.
"""

import sys
import time
from pathlib import Path

import httpx
import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import app as app_module  # noqa: E402
from runpod_client import RUNPOD_API_BASE  # noqa: E402

backend_app = app_module.app


class _FakeComfy:
    def is_available(self, timeout: float = 5) -> bool:
        return False


class _FakeRunpod:
    def __init__(
        self,
        *,
        available: bool = True,
        has_endpoint: bool = True,
        endpoint_id: str | None = "ep-test",
        endpoint_ids: list[str] | None = None,
        api_key: str | None = "test-key",
    ):
        self._available = available
        self._has_endpoint = has_endpoint
        self.default_endpoint_id = endpoint_id
        self.endpoint_ids = list(endpoint_ids or [])
        self.api_key = api_key

    def is_available(self) -> bool:
        return self._available

    def has_endpoint(self) -> bool:
        return self._has_endpoint


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload=None, json_error=None):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class _FakeAvailableComfy:
    def is_available(self, timeout: float = 5) -> bool:
        return True


async def _get_health(monkeypatch, runpod, *, comfyui_available=False):
    comfy = _FakeAvailableComfy() if comfyui_available else _FakeComfy()
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: comfy)
    monkeypatch.setattr(app_module, "_runpod", runpod)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        return await client.get("/health")


@pytest.mark.asyncio
async def test_health_reports_runpod_available_when_endpoint_answers(monkeypatch):
    seen = {}

    def _fake_get(url, *, headers, timeout):
        seen["url"] = url
        seen["headers"] = headers
        seen["timeout"] = timeout
        return _FakeResponse(200, {"status": "healthy", "workers": {"ready": 0}})

    monkeypatch.setattr(app_module.httpx, "get", _fake_get)

    response = await _get_health(monkeypatch, _FakeRunpod())

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["version"] == backend_app.version
    assert body["comfyui_available"] is False
    assert body["runpod_available"] is True
    assert body["degraded"] is False
    assert seen["url"] == f"{RUNPOD_API_BASE}/ep-test/health"
    assert seen["headers"] == {"Authorization": "Bearer test-key"}
    assert seen["timeout"] == app_module.HEALTH_RUNPOD_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_health_reports_runpod_unavailable_when_unreachable(monkeypatch):
    def _fake_get(url, *, headers, timeout):
        raise httpx.ConnectTimeout("RunPod unreachable")

    monkeypatch.setattr(app_module.httpx, "get", _fake_get)

    response = await _get_health(monkeypatch, _FakeRunpod())

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["version"] == backend_app.version
    assert body["comfyui_available"] is False
    assert body["runpod_available"] is False
    assert body["degraded"] is True


@pytest.mark.asyncio
async def test_health_reports_runpod_unavailable_when_credentials_rejected(
    monkeypatch,
):
    monkeypatch.setattr(
        app_module.httpx,
        "get",
        lambda url, *, headers, timeout: _FakeResponse(401, {"error": "unauthorized"}),
    )

    response = await _get_health(monkeypatch, _FakeRunpod())

    assert response.status_code == 200
    body = response.json()
    assert body["comfyui_available"] is False
    assert body["runpod_available"] is False
    assert body["degraded"] is True


@pytest.mark.asyncio
async def test_health_reports_runpod_unavailable_for_error_payload(monkeypatch):
    monkeypatch.setattr(
        app_module.httpx,
        "get",
        lambda url, *, headers, timeout: _FakeResponse(
            200, {"status": "error", "error": "worker unavailable"}
        ),
    )

    response = await _get_health(monkeypatch, _FakeRunpod())

    assert response.status_code == 200
    body = response.json()
    assert body["runpod_available"] is False
    assert body["degraded"] is True


@pytest.mark.asyncio
async def test_health_keeps_not_degraded_when_comfyui_available_and_runpod_down(
    monkeypatch,
):
    def _fake_get(url, *, headers, timeout):
        raise httpx.ConnectError("RunPod unreachable")

    monkeypatch.setattr(app_module.httpx, "get", _fake_get)

    response = await _get_health(monkeypatch, _FakeRunpod(), comfyui_available=True)

    assert response.status_code == 200
    body = response.json()
    assert body["comfyui_available"] is True
    assert body["runpod_available"] is False
    assert body["degraded"] is False


@pytest.mark.asyncio
async def test_health_reports_runpod_unavailable_without_endpoint(monkeypatch):
    calls = []

    def _spy_get(url, **kwargs):
        calls.append(url)
        return _FakeResponse(200, {"status": "healthy"})

    monkeypatch.setattr(app_module.httpx, "get", _spy_get)

    response = await _get_health(
        monkeypatch, _FakeRunpod(has_endpoint=False, endpoint_id=None)
    )

    assert response.status_code == 200
    body = response.json()
    assert body["runpod_available"] is False
    assert body["degraded"] is True
    assert calls == []


@pytest.mark.asyncio
async def test_health_reports_runpod_unavailable_without_api_key(monkeypatch):
    calls = []

    def _spy_get(url, **kwargs):
        calls.append(url)
        return _FakeResponse(200, {"status": "healthy"})

    monkeypatch.setattr(app_module.httpx, "get", _spy_get)

    response = await _get_health(monkeypatch, _FakeRunpod(api_key=""))

    assert response.status_code == 200
    body = response.json()
    assert body["runpod_available"] is False
    assert body["degraded"] is True
    assert calls == []


def test_runpod_reachable_does_not_probe_unconfigured_client(monkeypatch):
    def _never_request(*args, **kwargs):
        raise AssertionError("probe request must not run for an unconfigured client")

    monkeypatch.setattr(app_module, "_runpod_health_request", _never_request)

    assert app_module._runpod_reachable(None, 1.0) is False
    assert app_module._runpod_reachable(_FakeRunpod(available=False), 1.0) is False
    assert app_module._runpod_reachable(_FakeRunpod(has_endpoint=False), 1.0) is False
    assert app_module._runpod_reachable(_FakeRunpod(endpoint_id=None), 1.0) is False
    assert app_module._runpod_reachable(_FakeRunpod(api_key=""), 1.0) is False


def test_runpod_reachable_uses_configured_endpoint_and_timeout(monkeypatch):
    seen = {}

    def _fake_request(url, api_key, timeout):
        seen["url"] = url
        seen["api_key"] = api_key
        seen["timeout"] = timeout
        return True

    monkeypatch.setattr(app_module, "_runpod_health_request", _fake_request)

    assert app_module._runpod_reachable(_FakeRunpod(), 0.25) is True
    assert seen["url"] == f"{RUNPOD_API_BASE}/ep-test/health"
    assert seen["api_key"] == "test-key"
    assert seen["timeout"] == 0.25


def test_runpod_reachable_uses_configured_endpoint_list_without_default(monkeypatch):
    seen = {}

    def _fake_request(url, api_key, timeout):
        seen["url"] = url
        return True

    monkeypatch.setattr(app_module, "_runpod_health_request", _fake_request)

    client = _FakeRunpod(
        endpoint_id=None,
        endpoint_ids=["ep-fallback", "ep-second"],
        has_endpoint=True,
    )
    assert app_module._runpod_reachable(client, 0.25) is True
    assert seen["url"] == f"{RUNPOD_API_BASE}/ep-fallback/health"


@pytest.mark.asyncio
async def test_runpod_reachable_matches_real_client_health_route(monkeypatch):
    from runpod_client import RunPodClient

    monkeypatch.setenv("RUNPOD_API_KEY", "test-key-long-enough")
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-test")
    monkeypatch.delenv("RUNPOD_ENDPOINT_IDS", raising=False)
    client = RunPodClient(api_key="test-key-long-enough")

    seen = {}

    def _fake_request(url, api_key, timeout):
        seen["url"] = url
        seen["api_key"] = api_key
        return True

    monkeypatch.setattr(app_module, "_runpod_health_request", _fake_request)
    assert app_module._runpod_reachable(client, 0.5) is True

    requested = {}

    def _handler(request):
        requested["url"] = str(request.url)
        requested["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"status": "healthy"})

    real_async_client = httpx.AsyncClient

    def _client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _client_factory)
    async_http = client.http
    health = await client.get_endpoint_health()
    await async_http.aclose()

    assert health == {"status": "healthy"}
    assert requested["url"] == seen["url"]
    assert seen["api_key"] == client.api_key
    assert requested["authorization"] == f"Bearer {client.api_key}"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (_FakeResponse(200, {"status": "healthy"}), True),
        (_FakeResponse(200, {"workers": {"ready": 0, "idle": 0}}), True),
        (_FakeResponse(200, {"status": "error"}), False),
        (_FakeResponse(200, {"status": "no_endpoint"}), False),
        (_FakeResponse(200, {"status": "unavailable"}), False),
        (_FakeResponse(200, {"error": "bad credentials"}), False),
        (_FakeResponse(200, {"status": ["healthy"]}), False),
        (_FakeResponse(200, {"status": {"state": "healthy"}}), False),
        (_FakeResponse(200, {"status": 1}), False),
        (_FakeResponse(200, ["not", "a", "dict"]), False),
        (_FakeResponse(200, None), False),
        (_FakeResponse(200, json_error=ValueError("not json")), False),
        (_FakeResponse(401, {"error": "unauthorized"}), False),
        (_FakeResponse(403, {"error": "forbidden"}), False),
        (_FakeResponse(500, {"error": "server error"}), False),
    ],
)
def test_runpod_health_request_handles_responses(monkeypatch, response, expected):
    monkeypatch.setattr(
        app_module.httpx, "get", lambda url, *, headers, timeout: response
    )

    assert (
        app_module._runpod_health_request(
            f"{RUNPOD_API_BASE}/ep-test/health", "test-key", 1.0
        )
        is expected
    )


def test_runpod_health_request_treats_transport_errors_as_unreachable(monkeypatch):
    def _raising_get(url, *, headers, timeout):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(app_module.httpx, "get", _raising_get)

    assert (
        app_module._runpod_health_request(
            f"{RUNPOD_API_BASE}/ep-test/health", "test-key", 1.0
        )
        is False
    )


@pytest.mark.asyncio
async def test_health_reuses_cached_runpod_reachability_result(monkeypatch):
    calls = []

    def _fake_get(url, *, headers, timeout):
        calls.append(url)
        return _FakeResponse(200, {"status": "healthy"})

    monkeypatch.setattr(app_module.httpx, "get", _fake_get)
    runpod = _FakeRunpod()

    first = await _get_health(monkeypatch, runpod)
    second = await _get_health(monkeypatch, runpod)

    assert first.json()["runpod_available"] is True
    assert second.json()["runpod_available"] is True
    assert len(calls) == 1


def test_runpod_probe_cache_can_be_disabled(monkeypatch):
    calls = []

    def _fake_request(url, api_key, timeout):
        calls.append(url)
        return True

    monkeypatch.setattr(app_module, "_runpod_health_request", _fake_request)
    monkeypatch.setattr(app_module, "HEALTH_RUNPOD_CACHE_SECONDS", 0.0)
    monkeypatch.setattr(app_module, "_runpod", _FakeRunpod())

    assert app_module._runpod_probe_once() is True
    assert app_module._runpod_probe_once() is True
    assert len(calls) == 2


def test_runpod_probe_cache_expires(monkeypatch):
    calls = []

    def _fake_request(url, api_key, timeout):
        calls.append(url)
        return True

    monkeypatch.setattr(app_module, "_runpod_health_request", _fake_request)
    monkeypatch.setattr(app_module, "HEALTH_RUNPOD_CACHE_SECONDS", 0.05)
    monkeypatch.setattr(app_module, "_runpod", _FakeRunpod())

    assert app_module._runpod_probe_once() is True
    assert app_module._runpod_probe_once() is True
    assert len(calls) == 1

    time.sleep(0.1)
    assert app_module._runpod_probe_once() is True
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_health_probe_cache_does_not_leak_across_clients(monkeypatch):
    monkeypatch.setattr(
        app_module.httpx,
        "get",
        lambda url, *, headers, timeout: _FakeResponse(200, {"status": "healthy"}),
    )
    first = await _get_health(monkeypatch, _FakeRunpod())
    assert first.json()["runpod_available"] is True

    monkeypatch.setattr(
        app_module.httpx,
        "get",
        lambda url, *, headers, timeout: _FakeResponse(401, {"error": "unauthorized"}),
    )
    second = await _get_health(monkeypatch, _FakeRunpod())
    assert second.json()["runpod_available"] is False


def test_runpod_probe_clears_state_after_probe_exception(monkeypatch):
    class _BrokenRunpod:
        def is_available(self) -> bool:
            raise RuntimeError("RunPod probe exploded")

    monkeypatch.setattr(app_module, "_runpod", _BrokenRunpod())

    assert app_module._runpod_probe_once() is False
    assert app_module._runpod_probe_state.inflight is False
    assert app_module._runpod_probe_state.workers == 0


@pytest.mark.asyncio
async def test_health_bounds_hanging_runpod_reachability_request(monkeypatch):
    import threading
    import time

    release = threading.Event()

    def _hanging_request(url, api_key, timeout):
        release.wait(timeout=2.0)
        return True

    monkeypatch.setattr(app_module, "HEALTH_RUNPOD_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(app_module, "_runpod_health_request", _hanging_request)

    started = time.monotonic()
    try:
        response = await _get_health(monkeypatch, _FakeRunpod())
    finally:
        release.set()

    elapsed = time.monotonic() - started
    assert response.status_code == 200
    body = response.json()
    assert body["runpod_available"] is False
    assert body["degraded"] is True
    assert elapsed < 0.6

    with app_module._runpod_probe_state.cond:
        assert app_module._runpod_probe_state.cond.wait_for(
            lambda: not app_module._runpod_probe_state.inflight, timeout=1.0
        )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 15.0),
        ("", 15.0),
        ("0", 0.0),
        ("-1", 15.0),
        ("bad", 15.0),
        ("2.5", 2.5),
        ("inf", 15.0),
        ("nan", 15.0),
        ("1e999", 15.0),
    ],
)
def test_health_cache_env_parsing_accepts_zero(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("HEALTH_RUNPOD_CACHE", raising=False)
    else:
        monkeypatch.setenv("HEALTH_RUNPOD_CACHE", raw)
    assert app_module._non_negative_float_env("HEALTH_RUNPOD_CACHE", 15.0) == expected

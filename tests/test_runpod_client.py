"""Unit tests for RunPod endpoint selection and failover."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

from runpod_client import RunPodClient


def test_init_uses_endpoint_list_when_default_missing(monkeypatch):
    """Client should derive its default endpoint from the configured endpoint list."""
    monkeypatch.delenv("RUNPOD_ENDPOINT_ID", raising=False)
    monkeypatch.setenv("RUNPOD_ENDPOINT_IDS", "ep-primary, ep-eu, ep-primary")

    client = RunPodClient(api_key="test-key")

    assert client.default_endpoint_id == "ep-primary"
    assert client.endpoint_ids == ["ep-primary", "ep-eu"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("health_map", "expected_endpoint"),
    [
        (
            {
                "ep-primary": {"workers": {"ready": 0, "throttled": 1, "unhealthy": 0}},
                "ep-eu": {"workers": {"ready": 1, "throttled": 0, "unhealthy": 0}},
            },
            "ep-eu",
        ),
        (
            {
                "ep-primary": {"workers": {"ready": 0, "throttled": 1, "unhealthy": 0}},
                "ep-eu": {"workers": {"ready": 0, "throttled": 0, "unhealthy": 1}},
            },
            "ep-primary",
        ),
    ],
)
async def test_select_submit_endpoint_handles_health_failover(
    monkeypatch,
    health_map,
    expected_endpoint,
):
    """Client should prefer healthy endpoints and otherwise fall back to the first candidate."""
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-primary")
    monkeypatch.setenv("RUNPOD_ENDPOINT_IDS", "ep-primary,ep-eu")

    client = RunPodClient(api_key="test-key")
    client.get_endpoint_health = AsyncMock(side_effect=lambda endpoint_id: health_map[endpoint_id])

    selected = await client.select_submit_endpoint()

    assert selected == expected_endpoint
    if expected_endpoint == "ep-eu":
        assert client.default_endpoint_id == "ep-eu"
    else:
        assert client.default_endpoint_id == "ep-primary"


@pytest.mark.asyncio
async def test_select_submit_endpoint_keeps_explicit_endpoint(monkeypatch):
    """Explicit endpoint selections should bypass automatic failover."""
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-primary")
    monkeypatch.setenv("RUNPOD_ENDPOINT_IDS", "ep-primary,ep-eu")

    client = RunPodClient(api_key="test-key")
    client.get_endpoint_health = AsyncMock()

    selected = await client.select_submit_endpoint("ep-explicit")

    assert selected == "ep-explicit"
    client.get_endpoint_health.assert_not_called()


class _FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = ""
        self.reason_phrase = "Conflict"
        self.is_error = status_code >= 400

    def json(self):
        return self._payload


class _FakeHttp:
    is_closed = False

    def __init__(self, response):
        self._response = response

    async def post(self, url, json=None):
        return self._response


@pytest.mark.asyncio
async def test_submit_workflow_surfaces_paused_endpoint_detail(monkeypatch):
    """A paused-endpoint 409 should raise with the RunPod detail, not a bare status line."""
    client = RunPodClient(api_key="test-key")
    client.select_submit_endpoint = AsyncMock(return_value="ep-paused")
    client._http = _FakeHttp(
        _FakeResponse(
            409,
            {
                "status": 409,
                "title": "Conflict",
                "code": "ENDPOINT_PAUSED",
                "detail": "Endpoint is paused (max_workers=0). Set max_workers > 0 to accept work.",
            },
        )
    )

    with pytest.raises(RuntimeError, match="Endpoint is paused"):
        await client.submit_workflow({"1": {"class_type": "UNETLoader"}})


@pytest.mark.asyncio
async def test_submit_workflow_succeeds_on_accepted_run(monkeypatch):
    """A 200 run response should produce a queued RunPodJob."""
    client = RunPodClient(api_key="test-key")
    client.select_submit_endpoint = AsyncMock(return_value="ep-ok")
    client._http = _FakeHttp(_FakeResponse(200, {"id": "job-1", "status": "IN_QUEUE"}))

    job = await client.submit_workflow({"1": {"class_type": "UNETLoader"}})

    assert job.id == "job-1"
    assert job.endpoint_id == "ep-ok"
    assert job.status.value == "IN_QUEUE"

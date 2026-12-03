"""Unit tests for RunPod endpoint selection and failover."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

from runpod_client import EndpointRejected, RunPodClient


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
    client.get_endpoint_health = AsyncMock(
        side_effect=lambda endpoint_id: health_map[endpoint_id]
    )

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


# ---------------------------------------------------------------------------
# Rejection detail: a paused or misconfigured endpoint answers with its reason in
# the body. Raising a bare raise_for_status() throws that away.
# ---------------------------------------------------------------------------


def _response(status_code, *, json_body=None, text="", reason_phrase="Error"):
    """Minimal httpx.Response stand-in for the submit paths."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.is_error = status_code >= 400
    resp.reason_phrase = reason_phrase
    resp.text = text
    if json_body is None:
        resp.json = MagicMock(side_effect=ValueError("not json"))
    else:
        resp.json = MagicMock(return_value=json_body)
    return resp


@pytest.mark.asyncio
async def test_submit_workflow_surfaces_the_endpoint_detail(monkeypatch):
    """A paused endpoint's JSON detail must reach the operator, not die in a status line."""
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-test")
    monkeypatch.delenv("RUNPOD_ENDPOINT_IDS", raising=False)
    client = RunPodClient(api_key="test-key")
    paused = _response(
        409,
        json_body={
            "detail": "Endpoint is paused (max_workers=0). Set max_workers > 0 to accept work."
        },
        reason_phrase="Conflict",
    )
    client._http = MagicMock()
    client._http.is_closed = False
    client._http.post = AsyncMock(return_value=paused)

    with pytest.raises(EndpointRejected) as excinfo:
        await client.submit_workflow({"1": {"class_type": "KSampler"}})

    message = str(excinfo.value)
    assert "ep-test" in message
    assert "HTTP 409" in message
    assert "max_workers=0" in message


@pytest.mark.asyncio
async def test_submit_workflow_falls_back_to_the_body_text(monkeypatch):
    """Not every rejection is JSON; the raw text must still be surfaced."""
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-test")
    monkeypatch.delenv("RUNPOD_ENDPOINT_IDS", raising=False)
    client = RunPodClient(api_key="test-key")
    client._http = MagicMock()
    client._http.is_closed = False
    client._http.post = AsyncMock(
        return_value=_response(
            502, text="  upstream connect error  ", reason_phrase="Bad Gateway"
        )
    )

    with pytest.raises(EndpointRejected) as excinfo:
        await client.submit_workflow({"1": {"class_type": "KSampler"}})

    assert "upstream connect error" in str(excinfo.value)


@pytest.mark.asyncio
async def test_submit_workflow_sync_surfaces_the_endpoint_detail(monkeypatch):
    """The /runsync path needs the same detail as /run."""
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-test")
    monkeypatch.delenv("RUNPOD_ENDPOINT_IDS", raising=False)
    client = RunPodClient(api_key="test-key")
    client._http = MagicMock()
    client._http.is_closed = False
    client._http.post = AsyncMock(
        return_value=_response(
            409,
            json_body={"detail": "Endpoint is paused (max_workers=0)"},
            reason_phrase="Conflict",
        )
    )

    with pytest.raises(EndpointRejected) as excinfo:
        await client.submit_workflow_sync({"1": {"class_type": "KSampler"}})

    assert "max_workers=0" in str(excinfo.value)


@pytest.mark.asyncio
async def test_rejection_uses_a_json_error_body_when_detail_is_absent(monkeypatch):
    """A proxy in front of RunPod answers {"error": ...}; the reason phrase is not enough."""
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-test")
    monkeypatch.delenv("RUNPOD_ENDPOINT_IDS", raising=False)
    client = RunPodClient(api_key="test-key")
    client._http = MagicMock()
    client._http.is_closed = False
    client._http.post = AsyncMock(
        return_value=_response(
            502, json_body={"error": "upstream timeout"}, reason_phrase="Bad Gateway"
        )
    )

    with pytest.raises(EndpointRejected) as excinfo:
        await client.submit_workflow_sync({"1": {"class_type": "KSampler"}})

    message = str(excinfo.value)
    assert "upstream timeout" in message, message
    assert "Bad Gateway" not in message, "the body must win over the reason phrase"


@pytest.mark.asyncio
async def test_rejection_falls_back_to_the_raw_body_text(monkeypatch):
    """A JSON body with none of the known keys must still surface its own text."""
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep-test")
    monkeypatch.delenv("RUNPOD_ENDPOINT_IDS", raising=False)
    client = RunPodClient(api_key="test-key")
    client._http = MagicMock()
    client._http.is_closed = False
    client._http.post = AsyncMock(
        return_value=_response(
            429,
            json_body={"retry_after_seconds": 30},
            text='{"retry_after_seconds": 30}',  # a real response carries its raw body too
            reason_phrase="Too Many Requests",
        )
    )

    with pytest.raises(EndpointRejected) as excinfo:
        await client.submit_workflow_sync({"1": {"class_type": "KSampler"}})

    assert "retry_after_seconds" in str(excinfo.value)

"""Regression: a slow ComfyUI/caretaker must not stall unrelated API requests.

The backend runs as one uvicorn worker.  ComfyUI is polled over HTTP from
``/health`` and ``/comfyui/queue`` (the latter every 3 s by the dashboard), and
those routes run as ``async def``.  A synchronous, multi-second ``requests``
call inside them blocked the event loop, so a stuck ComfyUI wake proxy made
storage/media endpoints time out too.  The blocking calls must be offloaded.
"""

import asyncio
import logging
import sys
import threading
from pathlib import Path

import httpx
import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import app as app_module  # noqa: E402

backend_app = app_module.app
from auth import User, get_optional_user  # noqa: E402


USER_ID = "00000000-0000-4000-8000-000000000000"
OTHER_USER_ID = "00000000-0000-4000-8000-000000000001"


class _Response:
    def __init__(self, status_code: int = 200, payload=None, json_error=None):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class _BlockingComfy:
    def __init__(self, entered: threading.Event, release: threading.Event):
        self.base_url = "http://127.0.0.1:9"
        self._entered = entered
        self._release = release

    def is_available(self, timeout: float = 5) -> bool:
        self._entered.set()
        self._release.wait(5)
        return False


@pytest.fixture
def auth_user(monkeypatch):
    monkeypatch.setitem(
        backend_app.dependency_overrides,
        get_optional_user,
        lambda: User(id=USER_ID, email="test@example.invalid"),
    )


@pytest.fixture
def isolated_queue_state(monkeypatch):
    monkeypatch.setattr(app_module, "active_jobs", {})
    monkeypatch.setattr(app_module, "face_train_service", None)
    monkeypatch.setattr(app_module, "_local_comfyui_queue_available", None)

    class _Comfy:
        base_url = "http://127.0.0.1:9"

        def is_available(self, timeout: float = 5) -> bool:
            return False

    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _Comfy())


@pytest.mark.asyncio
async def test_health_does_not_block_other_routes(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(
        app_module, "get_comfyui_client", lambda: _BlockingComfy(entered, release)
    )
    monkeypatch.setattr(app_module, "_runpod", None)

    transport = httpx.ASGITransport(app=backend_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        slow = asyncio.create_task(client.get("/health"))
        assert await asyncio.to_thread(entered.wait, 2), "health never reached ComfyUI"
        try:
            fast = await asyncio.wait_for(client.get("/api/v1/health"), timeout=1.0)
            assert not slow.done(), (
                "the slow health route finished before the fast route: "
                "its blocking call held the event loop"
            )
        finally:
            release.set()
        assert fast.status_code == 200
        assert (await slow).status_code == 200


@pytest.mark.asyncio
async def test_comfyui_queue_does_not_block_other_routes(
    monkeypatch, auth_user, isolated_queue_state
):
    import requests

    entered = threading.Event()
    release = threading.Event()

    def slow_get(*_args, **_kwargs):
        entered.set()
        release.wait(5)
        return _Response(status_code=502)

    monkeypatch.setattr(requests, "get", slow_get)
    transport = httpx.ASGITransport(app=backend_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        slow = asyncio.create_task(client.get("/comfyui/queue"))
        assert await asyncio.to_thread(entered.wait, 2), (
            "queue route never reached ComfyUI"
        )
        try:
            fast = await asyncio.wait_for(client.get("/api/v1/health"), timeout=1.0)
            assert not slow.done(), (
                "the slow queue route finished before the fast route: "
                "its blocking call held the event loop"
            )
        finally:
            release.set()
        assert fast.status_code == 200
        slow_response = await slow
        assert slow_response.status_code == 200
        body = slow_response.json()
        assert body["total_running"] == 0
        assert body["total_pending"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cloud_status", ["IN_QUEUE", "IN_PROGRESS"])
@pytest.mark.parametrize(
    "local_failure", ["502", "503", "request_exception", "malformed_json"]
)
async def test_queue_keeps_cloud_jobs_when_local_comfyui_unavailable(
    monkeypatch,
    auth_user,
    isolated_queue_state,
    cloud_status,
    local_failure,
):
    import requests

    user_prompt_id = "cloud-job-for-user"
    other_prompt_id = "cloud-job-for-other-user"
    local_prompt_id = "local-job-for-user"
    monkeypatch.setattr(
        app_module,
        "active_jobs",
        {
            user_prompt_id: {
                "user_id": USER_ID,
                "compute_target": "cloud",
                "_cloud_status": cloud_status,
                "runpod_job_id": "rp-user",
                "model": "minimax_h3",
                "prompt": "a test prompt",
            },
            other_prompt_id: {
                "user_id": OTHER_USER_ID,
                "compute_target": "cloud",
                "_cloud_status": "IN_PROGRESS",
                "runpod_job_id": "rp-other",
                "model": "minimax_h3",
                "prompt": "someone else's prompt",
            },
            local_prompt_id: {
                "user_id": USER_ID,
                "compute_target": "local",
                "model": "minimax_h3",
            },
        },
    )

    def fake_get(*_args, **_kwargs):
        if local_failure == "request_exception":
            raise requests.exceptions.ConnectionError("ComfyUI is asleep")
        if local_failure == "malformed_json":
            return _Response(status_code=200, json_error=ValueError("bad JSON"))
        return _Response(status_code=int(local_failure))

    monkeypatch.setattr(requests, "get", fake_get)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/comfyui/queue")

    assert response.status_code == 200
    body = response.json()
    if cloud_status == "IN_PROGRESS":
        jobs = body["running"]
        assert body["total_running"] == 1
        assert body["pending"] == []
        assert body["total_pending"] == 0
    else:
        jobs = body["pending"]
        assert body["total_pending"] == 1
        assert body["running"] == []
        assert body["total_running"] == 0

    assert [job["prompt_id"] for job in jobs] == [user_prompt_id]
    job = jobs[0]
    assert job["compute_target"] == "cloud"
    assert job["status"] == ("running" if cloud_status == "IN_PROGRESS" else "pending")

    returned_ids = {
        entry["prompt_id"]
        for section in ("running", "pending", "failed", "training")
        for entry in body[section]
    }
    assert other_prompt_id not in returned_ids
    assert local_prompt_id not in returned_ids
    assert body["failed"] == []
    assert body["training"] == []
    assert body["total_failed"] == 0
    assert body["total_training"] == 0


@pytest.mark.asyncio
async def test_queue_includes_local_and_cloud_jobs_when_comfyui_available(
    monkeypatch, auth_user, isolated_queue_state
):
    import requests

    local_prompt_id = "local-running-job"
    cloud_prompt_id = "cloud-pending-job"
    monkeypatch.setattr(
        app_module,
        "active_jobs",
        {
            local_prompt_id: {
                "user_id": USER_ID,
                "compute_target": "local",
                "model": "minimax_h3",
            },
            cloud_prompt_id: {
                "user_id": USER_ID,
                "compute_target": "cloud",
                "_cloud_status": "IN_QUEUE",
                "runpod_job_id": "rp-cloud",
                "model": "minimax_h3",
            },
        },
    )

    def fake_get(*_args, **_kwargs):
        return _Response(
            status_code=200,
            payload={
                "queue_running": [[0, local_prompt_id, {}, {}, {}]],
                "queue_pending": [],
            },
        )

    monkeypatch.setattr(requests, "get", fake_get)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/comfyui/queue")

    assert response.status_code == 200
    body = response.json()
    assert [job["prompt_id"] for job in body["running"]] == [local_prompt_id]
    assert body["running"][0]["status"] == "running"
    assert body["running"][0]["compute_target"] == "local"
    assert [job["prompt_id"] for job in body["pending"]] == [cloud_prompt_id]
    assert body["pending"][0]["compute_target"] == "cloud"
    assert body["pending"][0]["status"] == "pending"
    assert body["total_running"] == 1
    assert body["total_pending"] == 1


@pytest.mark.asyncio
async def test_queue_throttles_local_unavailable_logs_until_recovery(
    monkeypatch, caplog, auth_user, isolated_queue_state
):
    import requests

    responses = [
        _Response(status_code=503),
        _Response(status_code=503),
        _Response(status_code=200, payload={"queue_running": [], "queue_pending": []}),
        _Response(status_code=200, payload={"queue_running": [], "queue_pending": []}),
    ]

    def fake_get(*_args, **_kwargs):
        return responses.pop(0)

    monkeypatch.setattr(requests, "get", fake_get)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        with caplog.at_level(logging.INFO, logger=app_module.__name__):
            for _ in range(2):
                response = await client.get("/comfyui/queue")
                assert response.status_code == 200
            warning_messages = [
                record.getMessage()
                for record in caplog.records
                if record.levelno == logging.WARNING
                and "Local ComfyUI queue unavailable" in record.getMessage()
            ]
            assert len(warning_messages) == 1
            assert "HTTP 503" in warning_messages[0]

            caplog.clear()
            for _ in range(2):
                response = await client.get("/comfyui/queue")
                assert response.status_code == 200
            warning_messages = [
                record.getMessage()
                for record in caplog.records
                if record.levelno == logging.WARNING
                and "Local ComfyUI queue unavailable" in record.getMessage()
            ]
            info_messages = [
                record.getMessage()
                for record in caplog.records
                if record.levelno == logging.INFO
                and "Local ComfyUI queue reachable again" in record.getMessage()
            ]
            assert warning_messages == []
            assert len(info_messages) == 1

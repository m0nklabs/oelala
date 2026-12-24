"""Regression: a slow ComfyUI/caretaker must not stall unrelated API requests.

The backend runs as one uvicorn worker.  ComfyUI is polled over HTTP from
``/health`` and ``/comfyui/queue`` (the latter every 3 s by the dashboard), and
those routes run as ``async def``.  A synchronous, multi-second ``requests``
call inside them blocked the event loop, so a stuck ComfyUI wake proxy made
storage/media endpoints time out too.  The blocking calls must be offloaded.
"""

import asyncio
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


class _BlockingComfy:
    def __init__(self, entered: threading.Event, release: threading.Event):
        self.base_url = "http://127.0.0.1:9"
        self._entered = entered
        self._release = release

    def is_available(self, timeout: float = 5) -> bool:
        self._entered.set()
        self._release.wait(5)
        return False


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
async def test_comfyui_queue_does_not_block_other_routes(monkeypatch):
    import requests

    entered = threading.Event()
    release = threading.Event()

    class _Response:
        status_code = 502

    def slow_get(*_args, **_kwargs):
        entered.set()
        release.wait(5)
        return _Response()

    monkeypatch.setattr(requests, "get", slow_get)
    backend_app.dependency_overrides[get_optional_user] = lambda: User(
        id="00000000-0000-4000-8000-000000000000", email="test@example.invalid"
    )
    try:
        transport = httpx.ASGITransport(app=backend_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            slow = asyncio.create_task(client.get("/comfyui/queue"))
            assert await asyncio.to_thread(
                entered.wait, 2
            ), "queue route never reached ComfyUI"
            try:
                fast = await asyncio.wait_for(client.get("/api/v1/health"), timeout=1.0)
                assert not slow.done(), (
                    "the slow queue route finished before the fast route: "
                    "its blocking call held the event loop"
                )
            finally:
                release.set()
            assert fast.status_code == 200
            assert (await slow).status_code == 502
    finally:
        backend_app.dependency_overrides.pop(get_optional_user, None)

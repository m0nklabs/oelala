"""Regression: /health reports backend liveness, not ComfyUI availability.

A wedged caretaker wake proxy made ``comfyui_available`` false and the whole
dashboard showed "Disconnected", even though the backend and storage-backed
media API were fine.  The backend must stay healthy and answer quickly, with
ComfyUI exposed as a separate component flag.
"""

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import app as app_module  # noqa: E402

backend_app = app_module.app


class _FakeComfy:
    def __init__(self, available: bool, seen_timeouts: list[float] | None = None):
        self.available = available
        self.seen_timeouts = seen_timeouts if seen_timeouts is not None else []

    def is_available(self, timeout: float = 5) -> bool:
        self.seen_timeouts.append(timeout)
        return self.available


@pytest.mark.asyncio
async def test_health_reports_backend_healthy_when_comfyui_is_offline(monkeypatch):
    seen: list[float] = []
    monkeypatch.setattr(
        app_module, "get_comfyui_client", lambda: _FakeComfy(False, seen)
    )
    monkeypatch.setattr(app_module, "_runpod", None)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["comfyui_available"] is False
    assert body["degraded"] is True
    assert body["version"] == backend_app.version
    assert seen == [app_module.HEALTH_COMFYUI_TIMEOUT_SECONDS]


@pytest.mark.asyncio
async def test_health_keeps_comfyui_available_separate(monkeypatch):
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FakeComfy(True))
    monkeypatch.setattr(app_module, "_runpod", None)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["comfyui_available"] is True
    assert body["degraded"] is False


@pytest.mark.asyncio
async def test_health_not_degraded_when_only_cloud_is_available(monkeypatch):
    class _FakeRunpod:
        def is_available(self) -> bool:
            return True

    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FakeComfy(False))
    monkeypatch.setattr(app_module, "_runpod", _FakeRunpod())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["comfyui_available"] is False
    assert body["runpod_available"] is True
    assert body["degraded"] is False


@pytest.mark.asyncio
async def test_health_survives_failing_runpod_probe(monkeypatch):
    class _BrokenRunpod:
        def is_available(self) -> bool:
            raise RuntimeError("RunPod probe exploded")

    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FakeComfy(True))
    monkeypatch.setattr(app_module, "_runpod", _BrokenRunpod())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["runpod_available"] is False
    assert body["degraded"] is False


@pytest.mark.asyncio
async def test_health_bounds_hanging_runpod_probe(monkeypatch):
    import threading
    import time

    release = threading.Event()

    class _HangingRunpod:
        def is_available(self) -> bool:
            release.wait(timeout=1.0)
            return True

    # Lowering HEALTH_COMFYUI_TIMEOUT must not shrink the RunPod probe bound.
    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(app_module, "HEALTH_RUNPOD_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FakeComfy(False))
    monkeypatch.setattr(app_module, "_runpod", _HangingRunpod())

    started = time.monotonic()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
    elapsed = time.monotonic() - started

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["runpod_available"] is False
    assert body["degraded"] is True
    assert elapsed < 0.6

    release.set()
    deadline = time.monotonic() + 1.0
    while app_module._runpod_probe_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not app_module._runpod_probe_lock.locked()


@pytest.mark.asyncio
async def test_health_limits_inflight_runpod_probes(monkeypatch):
    import threading
    import time

    release = threading.Event()
    calls = []

    class _HangingRunpod:
        def is_available(self) -> bool:
            calls.append(1)
            release.wait(timeout=1.0)
            return True

    monkeypatch.setattr(app_module, "HEALTH_RUNPOD_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FakeComfy(False))
    monkeypatch.setattr(app_module, "_runpod", _HangingRunpod())

    first, second = await asyncio.gather(
        app_module.health_check(), app_module.health_check()
    )

    assert len(calls) == 1
    assert first["runpod_available"] is False
    assert second["runpod_available"] is False

    release.set()
    deadline = time.monotonic() + 1.0
    while app_module._runpod_probe_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not app_module._runpod_probe_lock.locked()


@pytest.mark.asyncio
async def test_health_bounds_both_probes_concurrently(monkeypatch):
    import time

    class _SlowComfy:
        def is_available(self, timeout: float = 5) -> bool:
            time.sleep(0.6)
            return True

    class _SlowRunpod:
        def is_available(self) -> bool:
            time.sleep(0.6)
            return True

    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(app_module, "HEALTH_RUNPOD_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _SlowComfy())
    monkeypatch.setattr(app_module, "_runpod", _SlowRunpod())

    started = time.monotonic()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
    elapsed = time.monotonic() - started

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["comfyui_available"] is False
    assert body["runpod_available"] is False
    assert body["degraded"] is True
    # Sequential probes would take ~2 * timeout (0.6s); concurrent ~0.3s.
    assert elapsed < app_module.HEALTH_COMFYUI_TIMEOUT_SECONDS * 1.7

    deadline = time.monotonic() + 1.0
    while app_module._runpod_probe_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not app_module._runpod_probe_lock.locked()
    with app_module._comfyui_probe_cond:
        assert app_module._comfyui_probe_cond.wait_for(
            lambda: not app_module._comfyui_probe_inflight, timeout=1.0
        )


@pytest.mark.asyncio
async def test_health_concurrent_fast_runpod_probes_both_report_available(monkeypatch):
    import time

    class _FastRunpod:
        def is_available(self) -> bool:
            time.sleep(0.01)
            return True

    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FakeComfy(False))
    monkeypatch.setattr(app_module, "_runpod", _FastRunpod())

    first, second = await asyncio.gather(
        app_module.health_check(), app_module.health_check()
    )

    assert first["runpod_available"] is True
    assert second["runpod_available"] is True
    assert first["degraded"] is False
    assert second["degraded"] is False


@pytest.mark.asyncio
async def test_health_limits_inflight_comfyui_probes(monkeypatch):
    import threading

    release = threading.Event()
    calls = []

    class _HangingComfy:
        def is_available(self, timeout: float = 5) -> bool:
            calls.append(timeout)
            release.wait(timeout=5.0)
            return True

    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _HangingComfy())
    monkeypatch.setattr(app_module, "_runpod", None)

    first, second = await asyncio.gather(
        app_module.health_check(), app_module.health_check()
    )

    assert len(calls) == 1
    assert first["comfyui_available"] is False
    assert second["comfyui_available"] is False
    assert first["degraded"] is True
    assert second["degraded"] is True

    release.set()
    with app_module._comfyui_probe_cond:
        assert app_module._comfyui_probe_cond.wait_for(
            lambda: not app_module._comfyui_probe_inflight, timeout=1.0
        )


@pytest.mark.asyncio
async def test_health_stuck_comfyui_probe_does_not_pile_up_threads(monkeypatch):
    import threading
    import time

    release = threading.Event()
    calls = []

    class _HangingComfy:
        def is_available(self, timeout: float = 5) -> bool:
            calls.append(timeout)
            release.wait(timeout=5.0)
            return True

    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _HangingComfy())
    monkeypatch.setattr(app_module, "_runpod", None)

    started = time.monotonic()
    bodies = [await app_module.health_check() for _ in range(3)]
    elapsed = time.monotonic() - started

    # The first poll starts the probe; the next two skip it while it is stuck.
    assert len(calls) == 1
    assert all(body["comfyui_available"] is False for body in bodies)
    assert all(body["degraded"] is True for body in bodies)
    assert elapsed < 2.0

    release.set()
    with app_module._comfyui_probe_cond:
        assert app_module._comfyui_probe_cond.wait_for(
            lambda: not app_module._comfyui_probe_inflight, timeout=1.0
        )

    recovered = await app_module.health_check()
    assert recovered["comfyui_available"] is True
    assert recovered["degraded"] is False


@pytest.mark.asyncio
async def test_health_concurrent_fast_comfyui_probes_both_report_available(
    monkeypatch,
):
    import time

    calls = []

    class _FastComfy:
        def is_available(self, timeout: float = 5) -> bool:
            calls.append(timeout)
            time.sleep(0.01)
            return True

    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FastComfy())
    monkeypatch.setattr(app_module, "_runpod", None)

    first, second = await asyncio.gather(
        app_module.health_check(), app_module.health_check()
    )

    assert first["comfyui_available"] is True
    assert second["comfyui_available"] is True
    assert first["degraded"] is False
    assert second["degraded"] is False
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_health_concurrent_slow_healthy_comfyui_probe_reports_available(
    monkeypatch,
):
    import time

    calls = []

    class _SlowHealthyComfy:
        def is_available(self, timeout: float = 5) -> bool:
            calls.append(timeout)
            time.sleep(0.2)
            return True

    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _SlowHealthyComfy())
    monkeypatch.setattr(app_module, "_runpod", None)

    started = time.monotonic()
    first, second = await asyncio.gather(
        app_module.health_check(), app_module.health_check()
    )
    elapsed = time.monotonic() - started

    assert len(calls) == 1
    assert first["comfyui_available"] is True
    assert second["comfyui_available"] is True
    assert first["degraded"] is False
    assert second["degraded"] is False
    assert elapsed < 1.0 + app_module.HEALTH_PROBE_GRACE_SECONDS


@pytest.mark.asyncio
async def test_health_comfyui_probe_grace_keeps_near_limit_result(monkeypatch):
    class _NearLimitComfy:
        def is_available(self, timeout: float = 5) -> bool:
            # The probe completes just after its configured round-trip budget;
            # the outer wait_for grace must not discard that completed result.
            import time

            time.sleep(timeout + 0.02)
            return True

    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _NearLimitComfy())
    monkeypatch.setattr(app_module, "_runpod", None)

    body = await app_module.health_check()

    assert body["comfyui_available"] is True
    assert body["degraded"] is False


def test_comfyui_probe_resets_state_after_base_exception(monkeypatch):
    class _ExitingComfy:
        def is_available(self, timeout: float = 5) -> bool:
            raise SystemExit("probe aborted")

    calls = []

    class _HealthyComfy:
        def is_available(self, timeout: float = 5) -> bool:
            calls.append(timeout)
            return True

    clients = iter([_ExitingComfy(), _HealthyComfy()])
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: next(clients))

    with pytest.raises(SystemExit):
        app_module._comfyui_probe_once()
    assert not app_module._comfyui_probe_inflight
    assert app_module._comfyui_probe_once() is True
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 1.0),
        ("", 1.0),
        ("1s", 1.0),
        ("0", 1.0),
        ("-2", 1.0),
        ("2", 2.0),
        ("0.5", 0.5),
        ("inf", 1.0),
        ("-inf", 1.0),
        ("nan", 1.0),
        ("1e999", 1.0),
    ],
)
def test_health_timeout_env_parsing_never_crashes(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("HEALTH_COMFYUI_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("HEALTH_COMFYUI_TIMEOUT", raw)
    assert app_module._positive_float_env("HEALTH_COMFYUI_TIMEOUT", 1.0) == expected

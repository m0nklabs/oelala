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


async def _concurrent_health_checks_with_gated_comfyui(
    monkeypatch, timeout: float, delay: float
):
    """Run two concurrent /health probes against a held-open ComfyUI probe.

    The first worker is held on an event until the second poll has reached the
    shared probe, so the result-sharing assertion does not depend on timing.
    """
    import threading
    import time

    release = threading.Event()
    started = threading.Event()
    calls = []
    entries = 0

    class _GatedComfy:
        def is_available(self, timeout: float = 5) -> bool:
            calls.append(timeout)
            started.set()
            release.wait(timeout=5.0)
            if delay:
                time.sleep(delay)
            return True

    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", timeout)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _GatedComfy())
    monkeypatch.setattr(app_module, "_runpod", None)

    original_probe = app_module._comfyui_probe_once

    def _counting_probe():
        nonlocal entries
        entries += 1
        return original_probe()

    monkeypatch.setattr(app_module, "_comfyui_probe_once", _counting_probe)

    async def _wait_for(predicate, message):
        deadline = time.monotonic() + 2.0
        while not predicate() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert predicate(), message

    first_task = asyncio.create_task(app_module.health_check())
    second_task = None
    try:
        await _wait_for(started.is_set, "first ComfyUI probe never started")
        second_task = asyncio.create_task(app_module.health_check())
        await _wait_for(lambda: entries >= 2, "second poll never reached the probe")
        # Give the second worker time to park on the in-flight probe.
        await asyncio.sleep(0.05)
    finally:
        release.set()
    first, second = await asyncio.gather(first_task, second_task)
    return first, second, calls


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
        api_key = "test-key"
        default_endpoint_id = "ep-test"

        def is_available(self) -> bool:
            return True

        def has_endpoint(self) -> bool:
            return True

    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FakeComfy(False))
    monkeypatch.setattr(app_module, "_runpod", _FakeRunpod())
    monkeypatch.setattr(app_module, "_runpod_health_request", lambda *a, **k: True)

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
    with app_module._runpod_probe_state.cond:
        assert app_module._runpod_probe_state.cond.wait_for(
            lambda: not app_module._runpod_probe_state.inflight, timeout=1.0
        )


@pytest.mark.asyncio
async def test_health_limits_inflight_runpod_probes(monkeypatch):
    import threading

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
    with app_module._runpod_probe_state.cond:
        assert app_module._runpod_probe_state.cond.wait_for(
            lambda: not app_module._runpod_probe_state.inflight, timeout=1.0
        )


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

    with app_module._runpod_probe_state.cond:
        assert app_module._runpod_probe_state.cond.wait_for(
            lambda: not app_module._runpod_probe_state.inflight, timeout=1.0
        )
    with app_module._comfyui_probe_state.cond:
        assert app_module._comfyui_probe_state.cond.wait_for(
            lambda: not app_module._comfyui_probe_state.inflight, timeout=1.0
        )


@pytest.mark.asyncio
async def test_health_concurrent_fast_runpod_probes_both_report_available(monkeypatch):
    import time

    class _FastRunpod:
        api_key = "test-key"
        default_endpoint_id = "ep-test"

        def is_available(self) -> bool:
            time.sleep(0.01)
            return True

        def has_endpoint(self) -> bool:
            return True

    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _FakeComfy(False))
    monkeypatch.setattr(app_module, "_runpod", _FastRunpod())
    monkeypatch.setattr(app_module, "_runpod_health_request", lambda *a, **k: True)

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
    with app_module._comfyui_probe_state.cond:
        assert app_module._comfyui_probe_state.cond.wait_for(
            lambda: not app_module._comfyui_probe_state.inflight, timeout=1.0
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
    with app_module._comfyui_probe_state.cond:
        assert app_module._comfyui_probe_state.cond.wait_for(
            lambda: not app_module._comfyui_probe_state.inflight, timeout=1.0
        )

    recovered = await app_module.health_check()
    assert recovered["comfyui_available"] is True
    assert recovered["degraded"] is False


@pytest.mark.asyncio
async def test_health_concurrent_fast_comfyui_probes_both_report_available(
    monkeypatch,
):
    first, second, calls = await _concurrent_health_checks_with_gated_comfyui(
        monkeypatch, timeout=1.0, delay=0.0
    )

    assert len(calls) == 1
    assert first["comfyui_available"] is True
    assert second["comfyui_available"] is True
    assert first["degraded"] is False
    assert second["degraded"] is False


@pytest.mark.asyncio
async def test_health_concurrent_slow_healthy_comfyui_probe_reports_available(
    monkeypatch,
):
    first, second, calls = await _concurrent_health_checks_with_gated_comfyui(
        monkeypatch, timeout=1.0, delay=0.2
    )

    assert len(calls) == 1
    assert first["comfyui_available"] is True
    assert second["comfyui_available"] is True
    assert first["degraded"] is False
    assert second["degraded"] is False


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
    assert not app_module._comfyui_probe_state.inflight
    assert app_module._comfyui_probe_once() is True
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_health_stale_comfyui_probe_can_be_replaced(monkeypatch):
    import threading
    import time

    release = threading.Event()
    calls = []

    class _StuckThenHealthyComfy:
        def is_available(self, timeout: float = 5) -> bool:
            calls.append(1)
            if len(calls) == 1:
                release.wait(timeout=5.0)
                return False
            return True

    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(app_module, "HEALTH_PROBE_STALE_SECONDS", 0.15)
    monkeypatch.setattr(
        app_module, "get_comfyui_client", lambda: _StuckThenHealthyComfy()
    )
    monkeypatch.setattr(app_module, "_runpod", None)

    try:
        first = await app_module.health_check()
        assert first["comfyui_available"] is False
        assert len(calls) == 1

        # Wait past the stale cap while the first worker is still blocked.
        time.sleep(0.25)

        second = await app_module.health_check()
        assert len(calls) == 2
        assert second["comfyui_available"] is True
        assert second["degraded"] is False
    finally:
        release.set()

    with app_module._comfyui_probe_state.cond:
        assert app_module._comfyui_probe_state.cond.wait_for(
            lambda: not app_module._comfyui_probe_state.inflight, timeout=1.0
        )
    # The wedged worker's finally must not have cleared the fresh probe's state.
    third = await app_module.health_check()
    assert third["comfyui_available"] is True


def test_probe_state_caps_stuck_workers():
    import threading
    import time

    state = app_module._ProbeState()
    cap = app_module.HEALTH_PROBE_MAX_WORKERS
    releases = [threading.Event() for _ in range(cap)]
    started = [threading.Event() for _ in range(cap)]
    calls = []
    results = []

    def _probe():
        index = len(calls)
        calls.append(1)
        started[index].set()
        releases[index].wait(timeout=5.0)
        return True

    threads = []

    def _start_worker():
        thread = threading.Thread(
            target=lambda: results.append(
                state.run(_probe, wait_budget=0.05, stale_after=0.05)
            )
        )
        threads.append(thread)
        thread.start()

    try:
        for index in range(cap):
            _start_worker()
            assert started[index].wait(1.0), "probe worker never started"
            if index + 1 < cap:
                # Let the running probe become stale so the next poll would
                # normally replace it.
                time.sleep(0.1)
        # All worker slots are wedged: a stale poll must refuse to replace
        # instead of spawning another permanently blocked worker.
        time.sleep(0.1)
        assert state.run(_probe, wait_budget=0.05, stale_after=0.05) is False
        assert len(calls) == cap
    finally:
        for release in releases:
            release.set()
        for thread in threads:
            if thread.is_alive():
                thread.join(1.0)

    assert results == [True] * cap
    assert state.workers == 0
    assert state.inflight is False
    # Once the stuck workers return, a fresh probe can run again.
    assert state.run(lambda: True, wait_budget=0.05, stale_after=0.05) is True
    assert state.workers == 0


def _observe_replacement_allowed_after_wedged_worker(
    state, wedged_workers: int, **run_kwargs
) -> bool:
    """Report whether one more probe starts after *wedged_workers* stuck probes.

    Each stuck probe blocks on a shared release event, so the workers stay
    occupied past ``stale_after``. The final ``state.run`` returns immediately:
    True when a replacement slot was free (its fresh probe ran), False when
    the worker cap refused it.
    """
    import threading
    import time

    release = threading.Event()
    started = []
    threads = []

    def _probe_for(index):
        def _probe():
            started[index].set()
            release.wait(timeout=5.0)
            return True

        return _probe

    try:
        for index in range(wedged_workers):
            started.append(threading.Event())
            thread = threading.Thread(
                target=lambda idx=index: state.run(
                    _probe_for(idx),
                    wait_budget=0.05,
                    stale_after=0.05,
                    **run_kwargs,
                )
            )
            threads.append(thread)
            thread.start()
            assert started[index].wait(1.0), "probe worker never started"
            # Let the running probe become stale so the next poll would
            # normally replace it.
            time.sleep(0.1)
        return state.run(
            lambda: True,
            wait_budget=0.05,
            stale_after=0.05,
            **run_kwargs,
        )
    finally:
        release.set()
        for thread in threads:
            if thread.is_alive():
                thread.join(1.0)


def test_probe_state_reads_max_workers_at_call_time(monkeypatch):
    """Monkeypatching HEALTH_PROBE_MAX_WORKERS must affect existing states."""
    monkeypatch.delenv("HEALTH_PROBE_MAX_WORKERS", raising=False)
    monkeypatch.setattr(app_module, "HEALTH_PROBE_MAX_WORKERS", 1)

    state = app_module._ProbeState()
    assert _observe_replacement_allowed_after_wedged_worker(state, 1) is False
    assert state.workers == 0
    assert state.inflight is False

    monkeypatch.setattr(app_module, "HEALTH_PROBE_MAX_WORKERS", 3)
    state = app_module._ProbeState()
    assert _observe_replacement_allowed_after_wedged_worker(state, 2) is True
    assert state.workers == 0


def test_probe_state_reads_max_workers_env_after_import(monkeypatch):
    """HEALTH_PROBE_MAX_WORKERS set after import applies on the next poll."""
    monkeypatch.setenv("HEALTH_PROBE_MAX_WORKERS", "3")
    state = app_module._ProbeState()
    assert _observe_replacement_allowed_after_wedged_worker(state, 2) is True
    assert state.workers == 0

    # Lowering the env var between calls takes effect immediately too.
    monkeypatch.setenv("HEALTH_PROBE_MAX_WORKERS", "1")
    state = app_module._ProbeState()
    assert _observe_replacement_allowed_after_wedged_worker(state, 1) is False
    assert state.workers == 0

    assert app_module._health_probe_max_workers() == 1


def test_probe_state_max_workers_env_validation(monkeypatch):
    """Invalid env values fall back; large values are clamped."""
    monkeypatch.delenv("HEALTH_PROBE_MAX_WORKERS", raising=False)
    assert app_module.HEALTH_PROBE_MAX_WORKERS == 2
    assert app_module._health_probe_max_workers() == 2

    for invalid in ("", "   ", "not-a-number", "0", "-3"):
        monkeypatch.setenv("HEALTH_PROBE_MAX_WORKERS", invalid)
        assert app_module._health_probe_max_workers() == 2

    monkeypatch.setenv("HEALTH_PROBE_MAX_WORKERS", "4")
    assert app_module._health_probe_max_workers() == 4

    monkeypatch.setenv("HEALTH_PROBE_MAX_WORKERS", "999999")
    assert (
        app_module._health_probe_max_workers()
        == app_module.HEALTH_PROBE_MAX_WORKERS_LIMIT
    )

    # A bad value must not break probing: the default cap still applies.
    monkeypatch.setenv("HEALTH_PROBE_MAX_WORKERS", "not-a-number")
    state = app_module._ProbeState()
    assert _observe_replacement_allowed_after_wedged_worker(state, 1) is True
    assert state.workers == 0


def test_probe_state_explicit_max_workers_overrides_env(monkeypatch):
    """An explicit max_workers argument still wins over the env setting."""
    monkeypatch.setenv("HEALTH_PROBE_MAX_WORKERS", "5")
    state = app_module._ProbeState()
    assert (
        _observe_replacement_allowed_after_wedged_worker(state, 1, max_workers=1)
        is False
    )
    assert state.workers == 0

    monkeypatch.setenv("HEALTH_PROBE_MAX_WORKERS", "1")
    state = app_module._ProbeState()
    assert (
        _observe_replacement_allowed_after_wedged_worker(state, 2, max_workers=3)
        is True
    )
    assert state.workers == 0


@pytest.mark.asyncio
async def test_health_stuck_probe_worker_cap_bounds_polls(monkeypatch):
    import threading
    import time

    release = threading.Event()
    calls = []

    class _HangingComfy:
        def is_available(self, timeout: float = 5) -> bool:
            calls.append(timeout)
            release.wait(timeout=5.0)
            return True

    monkeypatch.setattr(app_module, "HEALTH_COMFYUI_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(app_module, "HEALTH_PROBE_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(app_module, "HEALTH_PROBE_STALE_SECONDS", 0.02)
    monkeypatch.setattr(app_module, "get_comfyui_client", lambda: _HangingComfy())
    monkeypatch.setattr(app_module, "_runpod", None)

    try:
        first = await app_module.health_check()
        assert first["comfyui_available"] is False
        assert len(calls) == 1

        # Wait past the stale cap after each poll so every poll below would
        # start a replacement probe if the worker cap were missing.
        for _ in range(app_module.HEALTH_PROBE_MAX_WORKERS - 1):
            time.sleep(0.1)
            await app_module.health_check()
        assert len(calls) == app_module.HEALTH_PROBE_MAX_WORKERS

        for _ in range(3):
            time.sleep(0.1)
            started = time.monotonic()
            body = await app_module.health_check()
            elapsed = time.monotonic() - started
            assert body["comfyui_available"] is False
            assert body["degraded"] is True
            assert len(calls) == app_module.HEALTH_PROBE_MAX_WORKERS
            assert elapsed < 0.5
    finally:
        release.set()

    deadline = time.monotonic() + 2.0
    while app_module._comfyui_probe_state.workers and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert app_module._comfyui_probe_state.workers == 0
    with app_module._comfyui_probe_state.cond:
        assert app_module._comfyui_probe_state.cond.wait_for(
            lambda: not app_module._comfyui_probe_state.inflight, timeout=1.0
        )

    recovered = await app_module.health_check()
    assert recovered["comfyui_available"] is True
    assert recovered["degraded"] is False


def test_probe_state_generation_guard_preserves_inflight_replacement():
    import threading
    import time

    state = app_module._ProbeState()
    first_started = threading.Event()
    first_release = threading.Event()
    second_started = threading.Event()
    second_release = threading.Event()
    waiter_probe_calls = []
    calls = []

    def _probe():
        calls.append(1)
        if len(calls) == 1:
            first_started.set()
            first_release.wait(timeout=5.0)
            return False
        second_started.set()
        second_release.wait(timeout=5.0)
        return True

    def _waiter_probe():
        waiter_probe_calls.append(1)
        return False

    first_results = []
    second_results = []
    waiter_results = []
    first_thread = threading.Thread(
        target=lambda: first_results.append(
            state.run(_probe, wait_budget=0.05, stale_after=0.05)
        )
    )
    second_thread = threading.Thread(
        target=lambda: second_results.append(
            state.run(_probe, wait_budget=0.05, stale_after=0.05)
        )
    )
    waiter_thread = threading.Thread(
        target=lambda: waiter_results.append(
            state.run(_waiter_probe, wait_budget=2.0, stale_after=2.0)
        )
    )
    try:
        first_thread.start()
        assert first_started.wait(1.0)
        # Let the first probe age past stale_after while its worker is wedged.
        time.sleep(0.1)
        second_thread.start()
        assert second_started.wait(1.0)
        waiter_thread.start()
        # Give the waiter time to park on the in-flight replacement probe.
        time.sleep(0.1)
        assert len(calls) == 2
        assert state.inflight is True

        # Release the wedged worker while the replacement probe is in flight.
        first_release.set()
        first_thread.join(1.0)
        assert not first_thread.is_alive()
        assert first_results == [False]

        # The stale worker's finally must not clear or overwrite the fresh
        # probe state, nor wake the waiter with the old result.
        time.sleep(0.1)
        assert state.inflight is True
        assert state.workers == 1
        assert waiter_thread.is_alive()
        assert waiter_results == []

        second_release.set()
        second_thread.join(1.0)
        waiter_thread.join(1.0)
    finally:
        first_release.set()
        second_release.set()
        for thread in (first_thread, second_thread, waiter_thread):
            if thread.is_alive():
                thread.join(1.0)

    assert second_results == [True]
    assert waiter_results == [True]
    assert waiter_probe_calls == []
    assert len(calls) == 2
    assert state.result is True
    assert state.inflight is False
    assert state.workers == 0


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

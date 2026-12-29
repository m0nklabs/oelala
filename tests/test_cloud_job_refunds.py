"""Regression tests for cloud job credit refunds (issue #375).

Cloud jobs are tracked in ``active_jobs`` and persisted to ``cloud_jobs.json``
before the generation router deducts credits. The deducted amount must be
persisted on that record so the refund helper sees it on every failure,
cancellation, timeout or expiry path, including jobs restored after a backend
restart. These tests pin the helper path, persistence/restore round trip and the
end-to-end status-handling path without RunPod, Supabase or a GPU.
"""

import asyncio
import importlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))


def _import_app_without_startup_recovery():
    """Import the backend app without letting startup recovery touch live state."""
    try:
        import face_train_service
    except ImportError:
        return importlib.import_module("app")

    with patch.object(face_train_service, "recover_stuck_jobs", return_value=0):
        return importlib.import_module("app")


backend = _import_app_without_startup_recovery()

USER_ID = "11111111-2222-3333-4444-555555555555"


@pytest.fixture
def credit_manager(monkeypatch):
    manager = MagicMock()
    manager.refund = AsyncMock()
    manager.has_refund_transaction = AsyncMock(return_value=False)
    monkeypatch.setattr(backend, "get_credit_manager", lambda: manager)
    return manager


def _cloud_job_info(prompt_id):
    return {
        "user_id": USER_ID,
        "credits_required": 15,
        "compute_target": "cloud",
        "runpod_job_id": "rp-refund-test",
    }


async def test_track_cloud_credits_persists_and_restores(tmp_path, monkeypatch):
    prompt_id = "cloud-persist-1"
    job_info = {
        "user_id": USER_ID,
        "compute_target": "cloud",
        "runpod_job_id": "rp-persist-test",
        "created_at": "20261229_012915",
    }
    active_jobs = {prompt_id: job_info}
    cloud_jobs_file = tmp_path / "cloud_jobs.json"
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "CLOUD_JOBS_FILE", cloud_jobs_file)

    await backend.track_v2_cloud_credits(prompt_id, 15)

    assert active_jobs[prompt_id]["credits_required"] == 15
    saved = json.loads(cloud_jobs_file.read_text())
    assert saved[prompt_id]["credits_required"] == 15

    monkeypatch.setattr(backend, "active_jobs", {})
    assert backend._restore_cloud_jobs() == 1
    assert backend.active_jobs[prompt_id]["credits_required"] == 15


async def test_track_cloud_credits_leaves_local_jobs_untouched(tmp_path, monkeypatch):
    prompt_id = "local-job-1"
    active_jobs = {prompt_id: {"user_id": USER_ID, "compute_target": "local"}}
    cloud_jobs_file = tmp_path / "cloud_jobs.json"
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "CLOUD_JOBS_FILE", cloud_jobs_file)

    await backend.track_v2_cloud_credits(prompt_id, 15)

    assert "credits_required" not in active_jobs[prompt_id]
    assert not cloud_jobs_file.exists()


async def test_production_deduct_credits_returns_bool_contract(monkeypatch):
    """The router's truthiness check matches production credits_api behavior."""
    from credits_api import deduct_credits

    manager = MagicMock()
    manager.deduct = AsyncMock()
    monkeypatch.setattr("credits_api.get_credit_manager", lambda: manager)
    user = SimpleNamespace(id=USER_ID)

    assert await deduct_credits(user, 15, "cloud-job", "ltx23") is True

    manager.deduct = AsyncMock(side_effect=RuntimeError("credit backend down"))
    assert await deduct_credits(user, 15, "cloud-job", "ltx23") is False


@pytest.mark.parametrize("status", ["FAILED", "CANCELLED", "TIMED_OUT", "EXPIRED"])
async def test_track_cloud_credits_catches_up_early_failure_refund(
    monkeypatch, credit_manager, status
):
    prompt_id = f"cloud-early-{status.lower()}"
    job_info = {
        "user_id": USER_ID,
        "compute_target": "cloud",
        "runpod_job_id": "rp-early-failure",
        "_cloud_completed": True,
        "_cloud_status": status,
        "_cloud_error": f"RunPod job {status}",
    }
    active_jobs = {prompt_id: job_info}
    persist_calls = []
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(
        backend,
        "_persist_cloud_jobs",
        lambda: persist_calls.append(job_info.get("_credit_refunded")),
    )

    await backend.track_v2_cloud_credits(prompt_id, 15)

    assert job_info["credits_required"] == 15
    assert job_info["_credit_refunded"] is True
    credit_manager.refund.assert_awaited_once()
    kwargs = credit_manager.refund.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["amount"] == 15
    assert kwargs["reference_id"] == prompt_id
    assert kwargs["reason"] == f"RunPod job {status}"
    assert persist_calls == [None, True]

    # A repeated tracking call must not refund a second time.
    await backend.track_v2_cloud_credits(prompt_id, 15)
    credit_manager.refund.assert_awaited_once()
    assert persist_calls == [None, True, True]


async def test_track_cloud_credits_skips_catch_up_when_already_refunded(
    monkeypatch, credit_manager
):
    prompt_id = "cloud-early-already-refunded"
    job_info = {
        "user_id": USER_ID,
        "compute_target": "cloud",
        "runpod_job_id": "rp-early-refunded",
        "_cloud_completed": True,
        "_cloud_status": "CANCELLED",
        "_cloud_error": "RunPod job CANCELLED",
        "_credit_refunded": True,
    }
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "_persist_cloud_jobs", MagicMock())

    await backend.track_v2_cloud_credits(prompt_id, 15)

    assert job_info["credits_required"] == 15
    credit_manager.refund.assert_not_awaited()


async def test_track_cloud_credits_persists_before_refund_and_survives_raise(
    monkeypatch, caplog
):
    prompt_id = "cloud-catch-up-raise"
    job_info = {
        "user_id": USER_ID,
        "compute_target": "cloud",
        "runpod_job_id": "rp-catch-up-raise",
        "_cloud_completed": True,
        "_cloud_status": "CANCELLED",
        "_cloud_error": "RunPod job CANCELLED",
    }
    active_jobs = {prompt_id: job_info}
    events = []
    snapshots = []

    def fake_persist():
        events.append("persist")
        snapshots.append(
            (
                job_info.get("credits_required"),
                bool(job_info.get("_credit_refunded")),
            )
        )

    async def raising_refund(target_prompt_id, job, reason):
        events.append("refund")
        assert target_prompt_id == prompt_id
        assert snapshots[-1] == (15, False)
        raise RuntimeError("refund exploded")

    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "_persist_cloud_jobs", fake_persist)
    monkeypatch.setattr(backend, "_refund_cloud_job_credits", raising_refund)

    with caplog.at_level("ERROR"):
        await backend.track_v2_cloud_credits(prompt_id, 15)

    assert events == ["persist", "refund", "persist"]
    assert snapshots == [(15, False), (15, False)]
    assert job_info["credits_required"] == 15
    assert job_info.get("_credit_refunded", False) is False
    assert "Cloud credit catch-up failed" in caplog.text


async def test_refund_cloud_job_uses_persisted_credits(monkeypatch, credit_manager):
    prompt_id = "cloud-refund-helper"
    job_info = _cloud_job_info(prompt_id)
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)

    refunded = await backend._refund_cloud_job_credits(prompt_id, job_info)

    assert refunded is True
    credit_manager.refund.assert_awaited_once()
    kwargs = credit_manager.refund.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["amount"] == 15
    assert kwargs["reference_id"] == prompt_id
    assert active_jobs[prompt_id]["_credit_refunded"] is True


async def test_refund_cloud_job_does_not_double_refund(monkeypatch, credit_manager):
    prompt_id = "cloud-refund-idempotent"
    job_info = _cloud_job_info(prompt_id)
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)

    assert await backend._refund_cloud_job_credits(prompt_id, job_info) is True
    assert await backend._refund_cloud_job_credits(prompt_id, job_info) is False

    credit_manager.refund.assert_awaited_once()
    credit_manager.has_refund_transaction.assert_awaited_once()


async def test_refund_cloud_job_retries_after_transient_failure(
    monkeypatch, credit_manager
):
    prompt_id = "cloud-refund-transient"
    job_info = _cloud_job_info(prompt_id)
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    credit_manager.refund = AsyncMock(side_effect=[RuntimeError("db down"), None])

    assert await backend._refund_cloud_job_credits(prompt_id, job_info) is False
    assert not job_info.get("_credit_refunded")
    assert not active_jobs[prompt_id].get("_credit_refunded")
    assert credit_manager.refund.await_count == 1

    assert await backend._refund_cloud_job_credits(prompt_id, job_info) is True
    assert job_info["_credit_refunded"] is True
    assert active_jobs[prompt_id]["_credit_refunded"] is True
    assert credit_manager.refund.await_count == 2
    assert credit_manager.has_refund_transaction.await_count == 2


async def test_existing_refund_transaction_prevents_second_refund(
    monkeypatch, credit_manager
):
    prompt_id = "cloud-refund-existing-transaction"
    job_info = _cloud_job_info(prompt_id)
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    credit_manager.has_refund_transaction = AsyncMock(return_value=True)

    assert await backend._refund_cloud_job_credits(prompt_id, job_info) is False

    credit_manager.refund.assert_not_awaited()
    assert active_jobs[prompt_id]["_credit_refunded"] is True
    assert credit_manager.has_refund_transaction.await_args.kwargs == {
        "user_id": USER_ID,
        "reference_id": prompt_id,
    }


async def test_refund_skips_when_idempotency_lookup_fails(monkeypatch, credit_manager):
    prompt_id = "cloud-refund-lookup-failure"
    job_info = _cloud_job_info(prompt_id)
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    credit_manager.has_refund_transaction = AsyncMock(
        side_effect=RuntimeError("transaction lookup unavailable")
    )

    assert await backend._refund_cloud_job_credits(prompt_id, job_info) is False

    credit_manager.refund.assert_not_awaited()
    assert not job_info.get("_credit_refunded")
    assert not active_jobs[prompt_id].get("_credit_refunded")


def _pending_refund_job():
    return {
        "user_id": USER_ID,
        "credits_required": 15,
        "compute_target": "cloud",
        "runpod_job_id": "rp-reconcile-test",
        "_cloud_completed": True,
        "_cloud_status": "CANCELLED",
        "_cloud_error": "RunPod job CANCELLED",
    }


async def test_reconcile_retries_unrefunded_failed_cloud_job(
    monkeypatch, credit_manager
):
    prompt_id = "cloud-reconcile-pending"
    job_info = _pending_refund_job()
    active_jobs = {prompt_id: job_info}
    persist_calls = []
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(
        backend, "_persist_cloud_jobs", lambda: persist_calls.append(True)
    )
    monkeypatch.setattr(backend, "CLOUD_REFUND_RETRY_BASE_SECONDS", 0)
    monkeypatch.setattr(backend, "CLOUD_REFUND_RETRY_MAX_SECONDS", 0)
    credit_manager.refund = AsyncMock(side_effect=[RuntimeError("transient"), None])

    assert await backend._reconcile_pending_cloud_refunds() == 0
    assert not job_info.get("_credit_refunded")
    assert job_info["_refund_attempts"] == 1
    assert credit_manager.refund.await_count == 1

    assert await backend._reconcile_pending_cloud_refunds() == 1
    assert job_info["_credit_refunded"] is True
    assert credit_manager.refund.await_count == 2
    assert credit_manager.refund.await_args.kwargs == {
        "user_id": USER_ID,
        "amount": 15,
        "reference_id": prompt_id,
        "reason": "RunPod job CANCELLED",
    }
    assert persist_calls


async def test_reconcile_does_not_double_refund_across_polls(
    monkeypatch, credit_manager
):
    prompt_id = "cloud-reconcile-no-double"
    job_info = _pending_refund_job()
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "_persist_cloud_jobs", lambda: None)
    monkeypatch.setattr(backend, "CLOUD_REFUND_RETRY_BASE_SECONDS", 0)
    monkeypatch.setattr(backend, "CLOUD_REFUND_RETRY_MAX_SECONDS", 0)

    assert await backend._reconcile_pending_cloud_refunds() == 1
    assert await backend._reconcile_pending_cloud_refunds() == 0
    assert await backend._reconcile_pending_cloud_refunds() == 0
    assert await backend._refund_cloud_job_credits(prompt_id, job_info) is False

    credit_manager.refund.assert_awaited_once()
    credit_manager.has_refund_transaction.assert_awaited_once()
    assert job_info["_credit_refunded"] is True


async def test_pending_refund_survives_persist_and_restore_then_reconciles(
    tmp_path, monkeypatch, credit_manager
):
    prompt_id = "cloud-pending-refund-restore"
    job_info = _pending_refund_job()
    job_info["created_at"] = "20261229_012915"
    cloud_jobs_file = tmp_path / "cloud_jobs.json"
    monkeypatch.setattr(backend, "CLOUD_JOBS_FILE", cloud_jobs_file)
    monkeypatch.setattr(backend, "active_jobs", {prompt_id: job_info})

    backend._persist_cloud_jobs()

    saved = json.loads(cloud_jobs_file.read_text())
    assert saved[prompt_id]["credits_required"] == 15
    assert saved[prompt_id]["_cloud_completed"] is True
    assert saved[prompt_id]["_cloud_status"] == "CANCELLED"
    assert saved[prompt_id]["_cloud_error"] == "RunPod job CANCELLED"

    monkeypatch.setattr(backend, "active_jobs", {})
    assert backend._restore_cloud_jobs() == 1
    restored = backend.active_jobs[prompt_id]
    assert restored["credits_required"] == 15
    assert restored["_cloud_completed"] is True
    assert restored["_cloud_status"] == "CANCELLED"
    assert restored["_cloud_error"] == "RunPod job CANCELLED"

    assert await backend._reconcile_pending_cloud_refunds() == 1

    assert restored["_credit_refunded"] is True
    credit_manager.refund.assert_awaited_once()
    kwargs = credit_manager.refund.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["amount"] == 15
    assert kwargs["reference_id"] == prompt_id
    assert kwargs["reason"] == "RunPod job CANCELLED"
    assert not cloud_jobs_file.exists()


async def test_dismiss_keeps_pending_refund_job_until_refund_succeeds(
    monkeypatch, credit_manager
):
    prompt_id = "cloud-dismiss-pending-refund"
    job_info = _pending_refund_job()
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "_persist_cloud_jobs", lambda: None)
    credit_manager.refund = AsyncMock(side_effect=RuntimeError("db down"))

    result = await backend.cancel_job(prompt_id)

    assert result == {"success": True, "prompt_id": prompt_id}
    assert prompt_id in active_jobs
    assert not job_info.get("_credit_refunded")

    credit_manager.refund = AsyncMock()
    result = await backend.cancel_job(prompt_id)

    assert result == {"success": True, "prompt_id": prompt_id}
    assert prompt_id not in active_jobs
    credit_manager.refund.assert_awaited_once()


@pytest.mark.parametrize(
    "job_info",
    [
        {"user_id": USER_ID, "credits_required": 0},
        {"user_id": None, "credits_required": 15},
        {"credits_required": 15},
        {"user_id": USER_ID},
    ],
)
async def test_refund_cloud_job_skips_zero_cost_or_missing_user(
    monkeypatch, credit_manager, job_info
):
    prompt_id = "cloud-refund-skip"
    job_info = dict(job_info)
    active_jobs = {prompt_id: job_info}
    monkeypatch.setattr(backend, "active_jobs", active_jobs)

    refunded = await backend._refund_cloud_job_credits(prompt_id, job_info)

    assert refunded is False
    credit_manager.refund.assert_not_awaited()
    assert "_credit_refunded" not in active_jobs[prompt_id]


@pytest.fixture
def cloud_status_env(monkeypatch):
    prompt_id = "cloud-status-cancelled"
    job_info = _cloud_job_info(prompt_id)
    active_jobs = {prompt_id: job_info}
    runpod = MagicMock()
    ws_manager = MagicMock()
    ws_manager.broadcast_to_user = AsyncMock()
    manager = MagicMock()
    manager.refund = AsyncMock()
    manager.has_refund_transaction = AsyncMock(return_value=False)

    monkeypatch.setattr(backend, "_runpod", runpod)
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "_persist_cloud_jobs", lambda: None)
    monkeypatch.setattr(backend, "record_generation_complete", lambda *a, **k: None)
    monkeypatch.setattr(backend, "_save_cloud_logs", lambda *a, **k: None)
    monkeypatch.setattr(backend, "_cloud_completed_cache", {})
    monkeypatch.setattr(backend, "ws_manager", ws_manager)
    monkeypatch.setattr(backend, "get_credit_manager", lambda: manager)

    return SimpleNamespace(
        prompt_id=prompt_id,
        job_info=job_info,
        active_jobs=active_jobs,
        runpod=runpod,
        ws_manager=ws_manager,
        manager=manager,
    )


@pytest.mark.parametrize("status", ["FAILED", "CANCELLED", "TIMED_OUT"])
async def test_failed_cancelled_cloud_job_status_refunds_once(cloud_status_env, status):
    cloud_status_env.runpod.get_job_status = AsyncMock(
        return_value=SimpleNamespace(
            status=status,
            error=f"RunPod job {status}",
            output=None,
        )
    )

    result = await backend._handle_cloud_job_status(
        cloud_status_env.prompt_id, cloud_status_env.job_info
    )

    assert result["status"] == "failed"
    assert result["error"] == f"RunPod job {status}"
    assert (
        cloud_status_env.active_jobs[cloud_status_env.prompt_id]["_credit_refunded"]
        is True
    )
    tracked = cloud_status_env.active_jobs[cloud_status_env.prompt_id]
    assert tracked["_cloud_completed"] is True
    assert tracked["_cloud_status"] == status
    assert tracked["_cloud_error"] == f"RunPod job {status}"
    cloud_status_env.manager.refund.assert_awaited_once()
    kwargs = cloud_status_env.manager.refund.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["amount"] == 15
    assert kwargs["reference_id"] == cloud_status_env.prompt_id
    assert kwargs["reason"] == f"RunPod job {status} — credits refunded"

    # A duplicate status poll hits the completed cache and never refunds twice.
    again = await backend._handle_cloud_job_status(
        cloud_status_env.prompt_id, cloud_status_env.job_info
    )
    assert again["status"] == "failed"
    cloud_status_env.manager.refund.assert_awaited_once()


@pytest.mark.parametrize("status", ["FAILED", "CANCELLED", "TIMED_OUT"])
async def test_handler_early_failure_then_tracking_catches_up_refund(
    cloud_status_env, status
):
    """The handler-produced race state must be exactly what catch-up refunds."""
    prompt_id = cloud_status_env.prompt_id
    cloud_status_env.job_info.pop("credits_required", None)
    cloud_status_env.runpod.get_job_status = AsyncMock(
        return_value=SimpleNamespace(
            status=status,
            error=f"RunPod job {status}",
            output=None,
        )
    )

    result = await backend._handle_cloud_job_status(
        prompt_id, cloud_status_env.job_info
    )

    assert result["status"] == "failed"
    assert prompt_id in backend._cloud_completed_cache
    tracked = cloud_status_env.active_jobs[prompt_id]
    assert tracked["_cloud_completed"] is True
    assert tracked["_cloud_status"] == status
    assert tracked["_cloud_error"] == f"RunPod job {status}"
    assert "_credit_refunded" not in tracked
    cloud_status_env.manager.refund.assert_not_awaited()

    await backend.track_v2_cloud_credits(prompt_id, 15)

    assert tracked["credits_required"] == 15
    assert tracked["_credit_refunded"] is True
    cloud_status_env.manager.refund.assert_awaited_once()
    kwargs = cloud_status_env.manager.refund.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["amount"] == 15
    assert kwargs["reference_id"] == prompt_id
    assert kwargs["reason"] == f"RunPod job {status}"

    # Duplicate status polling and duplicate tracking stay idempotent.
    again = await backend._handle_cloud_job_status(prompt_id, tracked)
    assert again["status"] == "failed"
    await backend.track_v2_cloud_credits(prompt_id, 15)
    cloud_status_env.manager.refund.assert_awaited_once()


async def test_handler_purged_404_then_tracking_catches_up_refund(cloud_status_env):
    prompt_id = cloud_status_env.prompt_id
    cloud_status_env.job_info.pop("credits_required", None)
    cloud_status_env.runpod.get_job_status = AsyncMock(
        side_effect=RuntimeError("404 Not Found")
    )

    result = await backend._handle_cloud_job_status(
        prompt_id, cloud_status_env.job_info
    )

    error_msg = (
        f"RunPod job expired/purged (404): {cloud_status_env.job_info['runpod_job_id']}"
    )
    assert result["status"] == "failed"
    assert result["error"] == error_msg
    tracked = cloud_status_env.active_jobs[prompt_id]
    assert tracked["_cloud_completed"] is True
    assert tracked["_cloud_status"] == "EXPIRED"
    assert tracked["_cloud_error"] == error_msg
    assert "_credit_refunded" not in tracked
    cloud_status_env.manager.refund.assert_not_awaited()

    await backend.track_v2_cloud_credits(prompt_id, 15)

    assert tracked["_credit_refunded"] is True
    cloud_status_env.manager.refund.assert_awaited_once()
    kwargs = cloud_status_env.manager.refund.await_args.kwargs
    assert kwargs["amount"] == 15
    assert kwargs["reason"] == error_msg


async def test_handler_queue_timeout_then_tracking_catches_up_refund(
    cloud_status_env, monkeypatch
):
    prompt_id = cloud_status_env.prompt_id
    cloud_status_env.job_info.pop("credits_required", None)
    cloud_status_env.job_info["_start_time"] = time.time() - 1000
    monkeypatch.setattr(backend, "CLOUD_QUEUE_TIMEOUT_SECONDS", 10)
    cloud_status_env.runpod.get_job_status = AsyncMock(
        return_value=SimpleNamespace(status="IN_QUEUE", error=None, output=None)
    )

    result = await backend._handle_cloud_job_status(
        prompt_id, cloud_status_env.job_info
    )

    assert result["status"] == "failed"
    assert result["error"].startswith("RunPod job stuck in queue for ")
    tracked = cloud_status_env.active_jobs[prompt_id]
    assert tracked["_cloud_completed"] is True
    assert tracked["_cloud_status"] == "TIMED_OUT"
    assert tracked["_cloud_error"] == result["error"]
    assert "_credit_refunded" not in tracked
    cloud_status_env.manager.refund.assert_not_awaited()

    await backend.track_v2_cloud_credits(prompt_id, 15)

    assert tracked["_credit_refunded"] is True
    cloud_status_env.manager.refund.assert_awaited_once()
    kwargs = cloud_status_env.manager.refund.await_args.kwargs
    assert kwargs["amount"] == 15
    assert kwargs["reason"] == tracked["_cloud_error"]


async def test_restored_cloud_job_can_still_refund(tmp_path, monkeypatch):
    prompt_id = "cloud-restored-refund"
    saved = {
        prompt_id: {
            "user_id": USER_ID,
            "compute_target": "cloud",
            "runpod_job_id": "rp-restored-test",
            "credits_required": 15,
            "created_at": "20261229_012915",
        }
    }
    cloud_jobs_file = tmp_path / "cloud_jobs.json"
    cloud_jobs_file.write_text(json.dumps(saved))
    monkeypatch.setattr(backend, "CLOUD_JOBS_FILE", cloud_jobs_file)
    monkeypatch.setattr(backend, "active_jobs", {})
    assert backend._restore_cloud_jobs() == 1
    restored = backend.active_jobs[prompt_id]
    assert restored["credits_required"] == 15

    runpod = MagicMock()
    runpod.get_job_status = AsyncMock(
        return_value=SimpleNamespace(
            status="CANCELLED",
            error="RunPod job CANCELLED",
            output=None,
        )
    )
    manager = MagicMock()
    manager.refund = AsyncMock()
    manager.has_refund_transaction = AsyncMock(return_value=False)
    ws_manager = MagicMock()
    ws_manager.broadcast_to_user = AsyncMock()
    monkeypatch.setattr(backend, "_runpod", runpod)
    monkeypatch.setattr(backend, "_persist_cloud_jobs", lambda: None)
    monkeypatch.setattr(backend, "record_generation_complete", lambda *a, **k: None)
    monkeypatch.setattr(backend, "_save_cloud_logs", lambda *a, **k: None)
    monkeypatch.setattr(backend, "_cloud_completed_cache", {})
    monkeypatch.setattr(backend, "ws_manager", ws_manager)
    monkeypatch.setattr(backend, "get_credit_manager", lambda: manager)

    result = await backend._handle_cloud_job_status(prompt_id, restored)

    assert result["status"] == "failed"
    manager.refund.assert_awaited_once()
    kwargs = manager.refund.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["amount"] == 15
    assert kwargs["reference_id"] == prompt_id
    assert backend.active_jobs[prompt_id]["_credit_refunded"] is True


async def test_submit_to_runpod_stamps_cloud_target_and_hook_persists_credits(
    monkeypatch, tmp_path
):
    prompt_id = "cloud-submit-hook"
    active_jobs = {}
    cloud_jobs_file = tmp_path / "cloud_jobs.json"
    fake_job = SimpleNamespace(id="rp-submit-test", endpoint_id="ep-submit-test")
    runpod = MagicMock()
    runpod.submit_workflow = AsyncMock(return_value=fake_job)
    monkeypatch.setattr(backend, "_runpod", runpod)
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "CLOUD_JOBS_FILE", cloud_jobs_file)
    monkeypatch.setattr(backend, "save_gen_start_artifacts", MagicMock())

    await backend._submit_to_runpod(
        workflow={"1": {"class_type": "KSamplerAdvanced", "inputs": {}}},
        user_id=USER_ID,
        prompt_id=prompt_id,
        job_info={"user_id": USER_ID, "prompt": "test", "job_type": "cloud_i2i"},
        endpoint_id="ep-submit-test",
    )

    assert active_jobs[prompt_id]["compute_target"] == "cloud"
    saved = json.loads(cloud_jobs_file.read_text())
    assert saved[prompt_id]["compute_target"] == "cloud"

    await backend.track_v2_cloud_credits(prompt_id, 15)

    assert active_jobs[prompt_id]["credits_required"] == 15
    saved = json.loads(cloud_jobs_file.read_text())
    assert saved[prompt_id]["credits_required"] == 15


async def test_router_cloud_dispatch_tracks_credits_through_real_hook(
    monkeypatch, tmp_path
):
    from generation.adapters.cloud.ltx23_t2v import LTX23CloudT2VAdapter
    from generation.registry import AdapterRegistry
    from generation.router import GenerationRouter
    from generation.types import GenerationRequest, MediaType, Operation

    active_jobs = {}
    cloud_jobs_file = tmp_path / "cloud_jobs.json"
    fake_job = SimpleNamespace(id="rp-ltx-test", endpoint_id="ep-ltx-test")
    runpod = MagicMock()
    runpod.submit_workflow = AsyncMock(return_value=fake_job)
    fake_comfyui = MagicMock()
    fake_comfyui.build_cloud_ltx23_t2v_workflow.return_value = {
        "1": {"class_type": "KSamplerAdvanced", "inputs": {"steps": 8}}
    }
    monkeypatch.setenv("RUNPOD_LTX23_ENDPOINT_ID", "ep-ltx-test")
    monkeypatch.setattr(backend, "_runpod", runpod)
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "CLOUD_JOBS_FILE", cloud_jobs_file)
    monkeypatch.setattr(backend, "save_gen_start_artifacts", MagicMock())

    adapter = LTX23CloudT2VAdapter(
        submit_to_runpod_fn=backend._submit_to_runpod,
        comfyui_client_fn=lambda: fake_comfyui,
    )
    registry = AdapterRegistry()
    registry.register(adapter)
    router = GenerationRouter(
        registry,
        track_cloud_credits_fn=backend.track_v2_cloud_credits,
    )
    req = GenerationRequest(
        operation=Operation.GENERATE,
        target_type=MediaType.VIDEO,
        prompt="a test clip",
        width=768,
        height=512,
        frames=97,
        adapter_hint=adapter.name,
    )
    deduct = AsyncMock(return_value=True)

    result = await router.dispatch(
        req,
        SimpleNamespace(id=USER_ID),
        check_credits_fn=AsyncMock(),
        deduct_credits_fn=deduct,
    )

    prompt_id = result.prompt_id
    stored = active_jobs[prompt_id]
    assert stored["compute_target"] == "cloud"
    assert stored["credits_required"] == 8
    saved = json.loads(cloud_jobs_file.read_text())
    assert saved[prompt_id]["credits_required"] == 8
    deduct.assert_awaited_once()
    assert deduct.await_args.args[1] == 8


def test_startup_wires_cloud_credit_tracking_into_router(monkeypatch):
    router_cls = MagicMock(name="GenerationRouter")
    init_v2_api = MagicMock()
    init_v1_compat = MagicMock()
    backfill = AsyncMock(return_value=0)
    comfyui_client = MagicMock(is_available=lambda: False)

    with (
        patch.object(backend, "face_train_service", None),
        patch.object(
            backend,
            "get_comfyui_client",
            MagicMock(return_value=comfyui_client),
        ),
        patch.object(backend, "ws_manager", None),
        patch.object(backend, "job_queue_manager", None),
        patch.object(backend, "progress_monitor", None),
        patch.object(backend, "llm_queue_manager", None),
        patch.object(
            backend, "webhook_service", MagicMock(start_retry_worker=AsyncMock())
        ),
        patch.object(backend, "_runpod", None),
        patch.object(backend, "_cloud_job_poller", AsyncMock()),
        patch.object(backend, "_local_job_poller", AsyncMock()),
        patch("websocket_handler.backfill_generation_times_from_comfyui", backfill),
        patch(
            "src.backend.generation.factory.create_registry",
            return_value=MagicMock(),
        ),
        patch("src.backend.generation.router.GenerationRouter", router_cls),
        patch("src.backend.generation.v2_api.init_v2_api", init_v2_api),
        patch("src.backend.generation.v1_compat.init_v1_compat", init_v1_compat),
    ):
        asyncio.run(backend.startup_event())

    router_cls.assert_called_once()
    kwargs = router_cls.call_args.kwargs
    assert kwargs["track_cloud_credits_fn"] is backend.track_v2_cloud_credits
    assert kwargs["track_local_job_fn"] is backend.track_v2_local_job

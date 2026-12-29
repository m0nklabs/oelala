"""Regression tests for cloud job credit refunds (issue #375).

Cloud jobs are tracked in ``active_jobs`` and persisted to ``cloud_jobs.json``
before the generation router deducts credits. The deducted amount must be
persisted on that record so the refund helper sees it on every failure,
cancellation, timeout or expiry path, including jobs restored after a backend
restart. These tests pin the helper path, persistence/restore round trip and the
end-to-end status-handling path without RunPod, Supabase or a GPU.
"""

import importlib
import json
import sys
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
    monkeypatch.setattr(backend, "get_credit_manager", lambda: manager)
    return manager


def _cloud_job_info(prompt_id):
    return {
        "user_id": USER_ID,
        "credits_required": 15,
        "compute_target": "cloud",
        "runpod_job_id": "rp-refund-test",
    }


def test_track_cloud_credits_persists_and_restores(tmp_path, monkeypatch):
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

    backend.track_v2_cloud_credits(prompt_id, 15)

    assert active_jobs[prompt_id]["credits_required"] == 15
    saved = json.loads(cloud_jobs_file.read_text())
    assert saved[prompt_id]["credits_required"] == 15

    monkeypatch.setattr(backend, "active_jobs", {})
    assert backend._restore_cloud_jobs() == 1
    assert backend.active_jobs[prompt_id]["credits_required"] == 15


def test_track_cloud_credits_leaves_local_jobs_untouched(tmp_path, monkeypatch):
    prompt_id = "local-job-1"
    active_jobs = {prompt_id: {"user_id": USER_ID, "compute_target": "local"}}
    cloud_jobs_file = tmp_path / "cloud_jobs.json"
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "CLOUD_JOBS_FILE", cloud_jobs_file)

    backend.track_v2_cloud_credits(prompt_id, 15)

    assert "credits_required" not in active_jobs[prompt_id]
    assert not cloud_jobs_file.exists()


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

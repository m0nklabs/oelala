"""Tests for V2 webhook lifecycle emission (issues #462 and #466).

The V2 generation core tracks local jobs via ``track_v2_local_job`` /
``_resolve_local_job_result`` and cloud/RunPod jobs via ``_submit_to_runpod`` /
``_handle_cloud_job_status``. These tests pin that queued/completed/failed
events fire once for V2 local and cloud jobs, never for legacy non-V2 jobs or
failed dispatches, and that existing webhook helpers still build and sign
payloads. Delivery is mocked; no Supabase, ComfyUI, RunPod or GPU is needed.
"""

import asyncio
import base64
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import requests
from fastapi import HTTPException

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import app as backend  # noqa: E402
import webhook_service  # noqa: E402
from generation import v2_api  # noqa: E402
from generation.types import (  # noqa: E402
    ComputeTarget,
    GenerationRequest,
    GenerationResult,
    MediaType,
    Operation,
)

USER_ID = "11111111-2222-3333-4444-555555555555"


@pytest.fixture(autouse=True)
def _fresh_event_claims(monkeypatch):
    """Each test starts with an empty process-local webhook claim map."""
    monkeypatch.setattr(webhook_service, "_claimed_job_events", {})


@pytest.fixture
def webhook_calls(monkeypatch):
    """Patch the existing webhook trigger helpers at the webhook_service module."""
    queued = AsyncMock()
    completed = AsyncMock()
    failed = AsyncMock()
    monkeypatch.setattr(webhook_service, "trigger_job_queued", queued)
    monkeypatch.setattr(webhook_service, "trigger_job_completed", completed)
    monkeypatch.setattr(webhook_service, "trigger_job_failed", failed)
    return SimpleNamespace(queued=queued, completed=completed, failed=failed)


class _StubRouter:
    """Minimal GenerationRouter stand-in for v2_generate emission tests."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    async def dispatch(self, req, user, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def _image_request(prompt="a test image"):
    return GenerationRequest(
        operation=Operation.GENERATE,
        target_type=MediaType.IMAGE,
        prompt=prompt,
    )


def _local_result(prompt_id):
    return GenerationResult(
        prompt_id=prompt_id,
        status="queued_local",
        compute_target=ComputeTarget.LOCAL,
        credits_used=0,
        adapter_name="fake-local-t2i",
    )


def _cloud_result(prompt_id):
    return GenerationResult(
        prompt_id=prompt_id,
        status="queued_cloud",
        compute_target=ComputeTarget.CLOUD,
        credits_used=0,
        runpod_job_id="rp-cloud-queued-1",
        adapter_name="fake-cloud-t2v",
    )


def _cloud_job_info(prompt_id, *, source="v2", runpod_job_id="rp-cloud-1"):
    info = {
        "prompt_id": prompt_id,
        "user_id": USER_ID,
        "prompt": "a cloud clip",
        "job_type": "ltx23_t2v",
        "model": "ltx23",
        "compute_target": "cloud",
        "runpod_job_id": runpod_job_id,
        "runpod_endpoint_id": "ep-cloud-test",
        "credits_required": 0,
        "_start_time": time.time() - 5.0,
    }
    if source is not None:
        info["source"] = source
    return info


def _completed_cloud_rp_job():
    video_bytes = b"\x00\x00\x00\x18ftypmp42" + b"x" * 32
    return SimpleNamespace(
        status="COMPLETED",
        output={
            "files": [
                {
                    "data": base64.b64encode(video_bytes).decode(),
                    "filename": "cloud_out.mp4",
                    "type": "video/mp4",
                }
            ],
            "logs": "worker finished",
        },
        error=None,
        execution_time_s=12.5,
    )


def _patch_cloud_status_env(monkeypatch, prompt_id, *, source="v2"):
    """Isolate _handle_cloud_job_status from RunPod, storage and WS pushes."""
    job_info = _cloud_job_info(prompt_id, source=source)
    active_jobs = {prompt_id: job_info}
    runpod = SimpleNamespace(get_job_status=AsyncMock())
    ws_manager = SimpleNamespace(broadcast_to_user=AsyncMock())
    storage = SimpleNamespace(put=MagicMock(), delete=MagicMock())
    comfyui = SimpleNamespace(
        register_job=MagicMock(),
        on_job_complete_async=AsyncMock(
            return_value=f"users/{USER_ID}/videos/cloud_out.mp4"
        ),
    )
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "_runpod", runpod)
    monkeypatch.setattr(backend, "_cloud_completed_cache", {})
    monkeypatch.setattr(backend, "ws_manager", ws_manager)
    monkeypatch.setattr(backend, "_persist_cloud_jobs", lambda: None)
    monkeypatch.setattr(backend, "record_generation_complete", lambda *a, **k: None)
    monkeypatch.setattr(backend, "_save_cloud_logs", lambda *a, **k: None)
    monkeypatch.setattr(
        backend, "_refund_cloud_job_credits", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(backend, "get_storage_client", lambda: storage)
    monkeypatch.setattr(backend, "get_comfyui_client", lambda: comfyui)
    monkeypatch.setattr(
        backend,
        "get_signed_media_url",
        lambda path, expires_in=0: f"https://signed.test/{path}",
    )
    return SimpleNamespace(
        prompt_id=prompt_id,
        job_info=job_info,
        active_jobs=active_jobs,
        runpod=runpod,
        ws_manager=ws_manager,
        storage=storage,
        comfyui=comfyui,
    )


def _patch_resolver(monkeypatch, tmp_path, history):
    """Isolate _resolve_local_job_result from ComfyUI, files and completions."""
    monkeypatch.setattr(backend, "_local_completed_cache", {})
    monkeypatch.setattr(backend, "COMFYUI_OUTPUT_DIR", Path(tmp_path))
    monkeypatch.setattr(
        backend,
        "get_comfyui_client",
        lambda: SimpleNamespace(base_url="http://comfy.invalid"),
    )
    monkeypatch.setattr(backend, "record_generation_complete", lambda *a, **k: None)
    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(status_code=200, json=lambda: history),
    )


def _v2_job_info(prompt_id, *, source="v2"):
    info = {
        "prompt_id": prompt_id,
        "user_id": USER_ID,
        "job_type": "generate_image",
        "_job_type": "generate_image",
        "adapter_name": "fake-local-t2i",
        "compute_target": "local",
        "_start_time": time.time() - 1.25,
    }
    if source is not None:
        info["source"] = source
    return info


def _history(prompt_id, *, success=True):
    if success:
        return {
            prompt_id: {
                "outputs": {
                    "9": {"images": [{"filename": "result.png", "type": "output"}]}
                },
                "status": {
                    "status_str": "success",
                    "messages": [],
                },
            }
        }
    return {
        prompt_id: {
            "outputs": {},
            "status": {
                "status_str": "error",
                "messages": [
                    [
                        "execution_error",
                        {"exception_message": "CUDA out of memory"},
                    ]
                ],
            },
        }
    }


# ── Queued emission from v2_generate ────────────────────────────────


@pytest.mark.asyncio
async def test_v2_generate_emits_job_queued_after_local_dispatch(
    monkeypatch, webhook_calls
):
    result = _local_result("v2-webhook-queued-ok-1")
    router = _StubRouter(result=result)
    monkeypatch.setattr(v2_api, "_router", router)

    returned = await v2_api.v2_generate(
        _image_request(), user=SimpleNamespace(id=USER_ID)
    )

    assert returned is result
    assert router.calls == 1
    webhook_calls.queued.assert_awaited_once()
    kwargs = webhook_calls.queued.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["job_id"] == "v2-webhook-queued-ok-1"
    assert kwargs["job_type"] == "generate_image"
    assert kwargs["queue_position"] == 1
    assert kwargs["total_pending"] == 1
    webhook_calls.completed.assert_not_awaited()
    webhook_calls.failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_v2_generate_queued_event_is_at_most_once_per_job(
    monkeypatch, webhook_calls
):
    result = _local_result("v2-webhook-queued-dedupe-1")
    monkeypatch.setattr(v2_api, "_router", _StubRouter(result=result))
    user = SimpleNamespace(id=USER_ID)

    await v2_api.v2_generate(_image_request(), user=user)
    await v2_api.v2_generate(_image_request(), user=user)

    webhook_calls.queued.assert_awaited_once()


@pytest.mark.asyncio
async def test_v2_generate_failed_dispatch_emits_no_queued_event(
    monkeypatch, webhook_calls
):
    monkeypatch.setattr(
        v2_api, "_router", _StubRouter(error=RuntimeError("queue rejected"))
    )

    with pytest.raises(HTTPException) as exc_info:
        await v2_api.v2_generate(
            _image_request("v2-webhook-failed-dispatch-1"),
            user=SimpleNamespace(id=USER_ID),
        )

    assert exc_info.value.status_code == 500
    webhook_calls.queued.assert_not_awaited()
    webhook_calls.completed.assert_not_awaited()
    webhook_calls.failed.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "target"),
    [
        ("completed", ComputeTarget.LOCAL),
        ("completed", ComputeTarget.CLOUD),
        ("running", ComputeTarget.CLOUD),
    ],
)
async def test_v2_generate_skips_non_queued_results(
    monkeypatch, webhook_calls, status, target
):
    prompt_id = f"v2-webhook-skip-{status}-{target.value}"
    result = GenerationResult(
        prompt_id=prompt_id,
        status=status,
        compute_target=target,
        credits_used=0,
        adapter_name="fake-adapter",
    )
    monkeypatch.setattr(v2_api, "_router", _StubRouter(result=result))

    returned = await v2_api.v2_generate(
        _image_request("v2-webhook-skip"), user=SimpleNamespace(id=USER_ID)
    )

    assert returned is result
    webhook_calls.queued.assert_not_awaited()


@pytest.mark.asyncio
async def test_v2_generate_emits_job_queued_after_cloud_dispatch(
    monkeypatch, webhook_calls
):
    result = _cloud_result("v2-webhook-cloud-queued-ok-1")
    router = _StubRouter(result=result)
    monkeypatch.setattr(v2_api, "_router", router)

    returned = await v2_api.v2_generate(
        _image_request(), user=SimpleNamespace(id=USER_ID)
    )

    assert returned is result
    assert router.calls == 1
    webhook_calls.queued.assert_awaited_once()
    kwargs = webhook_calls.queued.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["job_id"] == "v2-webhook-cloud-queued-ok-1"
    assert kwargs["job_type"] == "generate_image"
    assert kwargs["queue_position"] == 1
    assert kwargs["total_pending"] == 1
    webhook_calls.completed.assert_not_awaited()
    webhook_calls.failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_v2_generate_cloud_queued_event_is_at_most_once_per_job(
    monkeypatch, webhook_calls
):
    result = _cloud_result("v2-webhook-cloud-queued-dedupe-1")
    monkeypatch.setattr(v2_api, "_router", _StubRouter(result=result))
    user = SimpleNamespace(id=USER_ID)

    await v2_api.v2_generate(_image_request(), user=user)
    await v2_api.v2_generate(_image_request(), user=user)

    webhook_calls.queued.assert_awaited_once()


# ── Terminal emission from _resolve_local_job_result ────────────────


@pytest.mark.asyncio
async def test_resolve_local_job_emits_completed_once(
    monkeypatch, webhook_calls, tmp_path
):
    prompt_id = "v2-webhook-completed-1"
    _patch_resolver(monkeypatch, tmp_path, _history(prompt_id, success=True))
    job_info = _v2_job_info(prompt_id)

    result = await backend._resolve_local_job_result(prompt_id, job_info)

    assert result["status"] == "completed"
    assert result["url"] == "/comfyui/output/result.png"
    webhook_calls.completed.assert_awaited_once()
    kwargs = webhook_calls.completed.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["job_id"] == prompt_id
    assert kwargs["job_type"] == "generate_image"
    assert kwargs["output_url"] == "/comfyui/output/result.png"
    assert kwargs["processing_time_seconds"] >= 0
    assert kwargs["metadata"]["compute_target"] == "local"
    assert kwargs["metadata"]["adapter_name"] == "fake-local-t2i"
    webhook_calls.failed.assert_not_awaited()

    # A repeated poll hits the result cache and must not re-emit.
    again = await backend._resolve_local_job_result(prompt_id, job_info)
    assert again["status"] == "completed"
    webhook_calls.completed.assert_awaited_once()

    # Even after the cache is evicted the per-job claim prevents a duplicate.
    backend._local_completed_cache.clear()
    await backend._resolve_local_job_result(prompt_id, job_info)
    webhook_calls.completed.assert_awaited_once()


@pytest.mark.asyncio
async def test_resolve_local_job_emits_failed_once(
    monkeypatch, webhook_calls, tmp_path
):
    prompt_id = "v2-webhook-failed-1"
    _patch_resolver(monkeypatch, tmp_path, _history(prompt_id, success=False))
    job_info = _v2_job_info(prompt_id)

    result = await backend._resolve_local_job_result(prompt_id, job_info)

    assert result["status"] == "failed"
    assert result["error"] == "CUDA out of memory"
    webhook_calls.failed.assert_awaited_once()
    kwargs = webhook_calls.failed.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["job_id"] == prompt_id
    assert kwargs["job_type"] == "generate_image"
    assert kwargs["error"] == "CUDA out of memory"
    webhook_calls.completed.assert_not_awaited()

    await backend._resolve_local_job_result(prompt_id, job_info)
    webhook_calls.failed.assert_awaited_once()

    backend._local_completed_cache.clear()
    await backend._resolve_local_job_result(prompt_id, job_info)
    webhook_calls.failed.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["completed", "failed"])
async def test_legacy_non_v2_local_job_emits_nothing(
    monkeypatch, webhook_calls, tmp_path, terminal
):
    prompt_id = f"v2-webhook-legacy-{terminal}-1"
    _patch_resolver(
        monkeypatch, tmp_path, _history(prompt_id, success=terminal == "completed")
    )
    job_info = _v2_job_info(prompt_id, source=None)

    result = await backend._resolve_local_job_result(prompt_id, job_info)

    assert result["status"] == terminal
    webhook_calls.completed.assert_not_awaited()
    webhook_calls.failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_webhook_trigger_failure_does_not_break_terminal_resolution(
    monkeypatch, tmp_path
):
    prompt_id = "v2-webhook-trigger-failure-1"
    completed = AsyncMock(side_effect=RuntimeError("delivery exploded"))
    monkeypatch.setattr(webhook_service, "trigger_job_completed", completed)
    _patch_resolver(monkeypatch, tmp_path, _history(prompt_id, success=True))

    result = await backend._resolve_local_job_result(prompt_id, _v2_job_info(prompt_id))

    assert result["status"] == "completed"
    completed.assert_awaited_once()


@pytest.mark.asyncio
async def test_claim_guard_survives_many_unrelated_claims(
    monkeypatch, webhook_calls, tmp_path
):
    """A terminal claim must not be evicted by unrelated jobs (old 10k bound)."""
    prompt_id = "v2-webhook-capacity-boundary-1"
    _patch_resolver(monkeypatch, tmp_path, _history(prompt_id, success=True))
    job_info = _v2_job_info(prompt_id)

    await backend._resolve_local_job_result(prompt_id, job_info)
    webhook_calls.completed.assert_awaited_once()

    for index in range(10050):
        assert webhook_service.claim_job_event(
            f"capacity-filler-{index}", webhook_service.WebhookEvent.JOB_FAILED
        )

    backend._local_completed_cache.clear()
    await backend._resolve_local_job_result(prompt_id, job_info)

    webhook_calls.completed.assert_awaited_once()


def test_release_job_event_claims_releases_only_the_finished_job():
    assert webhook_service.claim_job_event("job-release-1", "job.completed") is True
    assert webhook_service.claim_job_event("job-release-1", "job.completed") is False
    assert webhook_service.claim_job_event("job-release-2", "job.completed") is True

    webhook_service.release_job_event_claims("job-release-1")

    assert webhook_service.claim_job_event("job-release-1", "job.completed") is True
    assert webhook_service.claim_job_event("job-release-2", "job.completed") is False


# ── Cloud/RunPod terminal emission (#466) ───────────────────────────


@pytest.mark.asyncio
async def test_cloud_job_completed_emits_once_and_keeps_claim(
    monkeypatch, webhook_calls
):
    prompt_id = "v2-webhook-cloud-completed-1"
    env = _patch_cloud_status_env(monkeypatch, prompt_id)
    env.runpod.get_job_status = AsyncMock(return_value=_completed_cloud_rp_job())

    result = await backend._handle_cloud_job_status(prompt_id, env.job_info)

    assert result["status"] == "completed"
    assert result["url"] == "/user/media/videos/cloud_out.mp4"
    webhook_calls.completed.assert_awaited_once()
    kwargs = webhook_calls.completed.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["job_id"] == prompt_id
    assert kwargs["job_type"] == "ltx23_t2v"
    assert kwargs["output_url"] == "/user/media/videos/cloud_out.mp4"
    assert kwargs["processing_time_seconds"] >= 0
    assert kwargs["metadata"] == {"compute_target": "cloud"}
    webhook_calls.failed.assert_not_awaited()

    # A cached status poll must not re-emit.
    again = await backend._handle_cloud_job_status(prompt_id, env.job_info)
    assert again["status"] == "completed"
    webhook_calls.completed.assert_awaited_once()
    assert (
        webhook_service.WebhookEvent.JOB_COMPLETED
        in webhook_service._claimed_job_events[prompt_id]
    )

    # Even after the completed cache is cleared the job-keyed claim holds.
    backend._cloud_completed_cache.clear()
    await backend._handle_cloud_job_status(prompt_id, env.job_info)
    webhook_calls.completed.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "missing_runpod_id",
        "status_failed",
        "status_cancelled",
        "status_timed_out",
        "purged_404",
        "queue_timeout",
        "empty_output",
        "handler_error",
        "no_files",
    ],
)
async def test_cloud_job_failed_emits_once_and_keeps_claim(
    monkeypatch, webhook_calls, case
):
    prompt_id = f"v2-webhook-cloud-failed-{case}"
    env = _patch_cloud_status_env(monkeypatch, prompt_id)
    if case == "missing_runpod_id":
        env.job_info.pop("runpod_job_id")
        expected_error = "Missing runpod_job_id"
    elif case == "purged_404":
        env.runpod.get_job_status = AsyncMock(side_effect=RuntimeError("404 Not Found"))
        expected_error = (
            f"RunPod job expired/purged (404): {env.job_info['runpod_job_id']}"
        )
    elif case == "queue_timeout":
        env.job_info["_start_time"] = time.time() - 1000
        monkeypatch.setattr(backend, "CLOUD_QUEUE_TIMEOUT_SECONDS", 10)
        env.runpod.get_job_status = AsyncMock(
            return_value=SimpleNamespace(status="IN_QUEUE", error=None, output=None)
        )
        expected_error = None
    elif case == "empty_output":
        env.runpod.get_job_status = AsyncMock(
            return_value=SimpleNamespace(status="COMPLETED", error=None, output={})
        )
        expected_error = "RunPod returned empty output"
    elif case == "handler_error":
        env.runpod.get_job_status = AsyncMock(
            return_value=SimpleNamespace(
                status="COMPLETED", error=None, output={"error": "bad thing"}
            )
        )
        expected_error = "bad thing"
    elif case == "no_files":
        env.runpod.get_job_status = AsyncMock(
            return_value=SimpleNamespace(
                status="COMPLETED", error=None, output={"logs": "x"}
            )
        )
        expected_error = "No output files in RunPod response"
    else:
        rp_status = case.split("_", 1)[1].upper()
        env.runpod.get_job_status = AsyncMock(
            return_value=SimpleNamespace(
                status=rp_status, error=f"RunPod job {rp_status}", output=None
            )
        )
        expected_error = f"RunPod job {rp_status}"

    result = await backend._handle_cloud_job_status(prompt_id, env.job_info)

    assert result["status"] == "failed"
    if expected_error is None:
        assert result["error"].startswith("RunPod job stuck in queue for ")
    else:
        assert result["error"] == expected_error
    webhook_calls.failed.assert_awaited_once()
    kwargs = webhook_calls.failed.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["job_id"] == prompt_id
    assert kwargs["job_type"] == "ltx23_t2v"
    assert kwargs["error"] == result["error"]
    webhook_calls.completed.assert_not_awaited()

    # Cached poll must not re-emit, and the claim survives cache eviction.
    await backend._handle_cloud_job_status(prompt_id, env.job_info)
    webhook_calls.failed.assert_awaited_once()
    assert (
        webhook_service.WebhookEvent.JOB_FAILED
        in webhook_service._claimed_job_events[prompt_id]
    )
    backend._cloud_completed_cache.clear()
    await backend._handle_cloud_job_status(prompt_id, env.job_info)
    webhook_calls.failed.assert_awaited_once()


@pytest.mark.asyncio
async def test_cloud_job_running_retry_emits_no_terminal_event(
    monkeypatch, webhook_calls
):
    prompt_id = "v2-webhook-cloud-running-retry-1"
    env = _patch_cloud_status_env(monkeypatch, prompt_id)
    env.runpod.get_job_status = AsyncMock(return_value=_completed_cloud_rp_job())
    env.comfyui.on_job_complete_async = AsyncMock(return_value=None)

    result = await backend._handle_cloud_job_status(prompt_id, env.job_info)

    assert result["status"] == "running"
    webhook_calls.completed.assert_not_awaited()
    webhook_calls.failed.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["completed", "failed"])
async def test_legacy_non_v2_cloud_job_emits_nothing(
    monkeypatch, webhook_calls, terminal
):
    prompt_id = f"v2-webhook-cloud-legacy-{terminal}-1"
    env = _patch_cloud_status_env(monkeypatch, prompt_id, source=None)
    if terminal == "completed":
        env.runpod.get_job_status = AsyncMock(return_value=_completed_cloud_rp_job())
    else:
        env.runpod.get_job_status = AsyncMock(
            return_value=SimpleNamespace(
                status="FAILED", error="worker crashed", output=None
            )
        )

    result = await backend._handle_cloud_job_status(prompt_id, env.job_info)

    assert result["status"] == terminal
    webhook_calls.completed.assert_not_awaited()
    webhook_calls.failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_cloud_webhook_trigger_failure_does_not_break_resolution(
    monkeypatch,
):
    prompt_id = "v2-webhook-cloud-trigger-failure-1"
    failed = AsyncMock(side_effect=RuntimeError("delivery exploded"))
    monkeypatch.setattr(webhook_service, "trigger_job_failed", failed)
    env = _patch_cloud_status_env(monkeypatch, prompt_id)
    env.runpod.get_job_status = AsyncMock(
        return_value=SimpleNamespace(
            status="FAILED", error="worker crashed", output=None
        )
    )

    result = await backend._handle_cloud_job_status(prompt_id, env.job_info)

    assert result["status"] == "failed"
    assert result["error"] == "worker crashed"
    failed.assert_awaited_once()


@pytest.mark.asyncio
async def test_cloud_poller_expiry_emits_failed_once(monkeypatch, webhook_calls):
    prompt_id = "v2-webhook-cloud-expiry-1"
    env = _patch_cloud_status_env(monkeypatch, prompt_id)
    env.job_info["_start_time"] = time.time() - 10000
    monkeypatch.setattr(backend, "CLOUD_JOB_MAX_AGE", 10)
    monkeypatch.setattr(
        backend, "_reconcile_pending_cloud_refunds", AsyncMock(return_value=0)
    )

    sleeps = 0

    async def _stop_after_first_cycle(_delay):
        nonlocal sleeps
        sleeps += 1
        if sleeps > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(backend.asyncio, "sleep", _stop_after_first_cycle)

    await backend._cloud_job_poller()

    webhook_calls.failed.assert_awaited_once()
    kwargs = webhook_calls.failed.await_args.kwargs
    assert kwargs["job_id"] == prompt_id
    assert kwargs["job_type"] == "ltx23_t2v"
    assert kwargs["error"].startswith("Cloud job expired (age ")
    assert (
        webhook_service.WebhookEvent.JOB_FAILED
        in webhook_service._claimed_job_events[prompt_id]
    )


@pytest.mark.asyncio
async def test_cancel_cloud_job_releases_claims_only_when_not_cached(monkeypatch):
    for cached in (False, True):
        prompt_id = f"v2-webhook-cloud-dismiss-{int(cached)}"
        monkeypatch.setattr(
            backend, "active_jobs", {prompt_id: _cloud_job_info(prompt_id)}
        )
        monkeypatch.setattr(
            backend,
            "_cloud_completed_cache",
            {prompt_id: {"status": "failed"}} if cached else {},
        )
        monkeypatch.setattr(backend, "_persist_cloud_jobs", lambda: None)
        assert webhook_service.claim_job_event(
            prompt_id, webhook_service.WebhookEvent.JOB_QUEUED
        )

        result = await backend.cancel_job(prompt_id)

        assert result["success"] is True
        assert prompt_id not in backend.active_jobs
        if cached:
            assert prompt_id in webhook_service._claimed_job_events
        else:
            assert prompt_id not in webhook_service._claimed_job_events


@pytest.mark.asyncio
async def test_submit_to_runpod_marks_job_source_v2(monkeypatch, tmp_path):
    prompt_id = "v2-webhook-cloud-submit-source-1"
    active_jobs = {}
    fake_job = SimpleNamespace(id="rp-submit-1", endpoint_id="ep-submit-1")
    runpod = MagicMock()
    runpod.submit_workflow = AsyncMock(return_value=fake_job)
    monkeypatch.setattr(backend, "_runpod", runpod)
    monkeypatch.setattr(backend, "active_jobs", active_jobs)
    monkeypatch.setattr(backend, "CLOUD_JOBS_FILE", tmp_path / "cloud_jobs.json")
    monkeypatch.setattr(backend, "save_gen_start_artifacts", MagicMock())

    await backend._submit_to_runpod(
        workflow={"1": {"class_type": "KSamplerAdvanced", "inputs": {}}},
        user_id=USER_ID,
        prompt_id=prompt_id,
        job_info={"user_id": USER_ID, "prompt": "test", "job_type": "ltx23_t2v"},
        endpoint_id="ep-submit-1",
    )

    assert active_jobs[prompt_id]["compute_target"] == "cloud"
    assert active_jobs[prompt_id]["source"] == "v2"


# ── Existing helpers build the payload and signing contract ─────────


@pytest.mark.asyncio
async def test_v2_queued_emission_uses_existing_dispatch_event(monkeypatch, tmp_path):
    dispatch = AsyncMock()
    monkeypatch.setattr(webhook_service.webhook_service, "dispatch_event", dispatch)
    result = _local_result("v2-webhook-dispatch-queued-1")
    monkeypatch.setattr(v2_api, "_router", _StubRouter(result=result))

    await v2_api.v2_generate(_image_request(), user=SimpleNamespace(id=USER_ID))

    dispatch.assert_awaited_once()
    kwargs = dispatch.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["event_type"] == webhook_service.WebhookEvent.JOB_QUEUED
    assert kwargs["data"] == {
        "job_id": "v2-webhook-dispatch-queued-1",
        "job_type": "generate_image",
        "queue_position": 1,
        "total_pending": 1,
    }


@pytest.mark.asyncio
async def test_v2_terminal_emission_uses_existing_dispatch_event(monkeypatch, tmp_path):
    prompt_id = "v2-webhook-dispatch-completed-1"
    dispatch = AsyncMock()
    monkeypatch.setattr(webhook_service.webhook_service, "dispatch_event", dispatch)
    _patch_resolver(monkeypatch, tmp_path, _history(prompt_id, success=True))

    await backend._resolve_local_job_result(prompt_id, _v2_job_info(prompt_id))

    dispatch.assert_awaited_once()
    kwargs = dispatch.await_args.kwargs
    assert kwargs["user_id"] == USER_ID
    assert kwargs["event_type"] == webhook_service.WebhookEvent.JOB_COMPLETED
    data = kwargs["data"]
    assert data["job_id"] == prompt_id
    assert data["job_type"] == "generate_image"
    assert data["output_url"] == "/comfyui/output/result.png"
    assert "secret" not in data


def test_webhook_payload_signing_round_trip():
    payload = webhook_service.WebhookPayload(
        event_type=webhook_service.WebhookEvent.JOB_COMPLETED,
        data={
            "job_id": "v2-webhook-signing-1",
            "job_type": "generate_image",
            "output_url": "/comfyui/output/result.png",
        },
    ).to_json()
    secret = "test-webhook-secret"
    signature = webhook_service.WebhookService.generate_signature(payload, secret)

    assert signature.startswith("sha256=")
    assert webhook_service.WebhookService.verify_signature(payload, signature, secret)
    assert not webhook_service.WebhookService.verify_signature(
        payload, signature, "different-secret"
    )
    assert "test-webhook-secret" not in payload


@pytest.mark.asyncio
async def test_resolve_local_job_result_picks_up_savevideo_mp4(
    monkeypatch, webhook_calls, tmp_path
):
    """Core SaveVideo writes its mp4 under images[]; resolve it as a video."""
    prompt_id = "v2-savevideo-upscale-1"
    filename = "upscaled_ab12cd34_00001_.mp4"
    history = {
        prompt_id: {
            "outputs": {
                "6": {
                    "images": [
                        {"filename": filename, "subfolder": "", "type": "output"}
                    ]
                }
            },
            "status": {"status_str": "success", "messages": []},
        }
    }
    monkeypatch.setattr(backend, "_local_completed_cache", {})
    monkeypatch.setattr(backend, "COMFYUI_OUTPUT_DIR", Path(tmp_path))
    comfyui = SimpleNamespace(
        base_url="http://comfy.invalid",
        on_job_complete_async=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(backend, "get_comfyui_client", lambda: comfyui)
    monkeypatch.setattr(backend, "record_generation_complete", lambda *a, **k: None)

    def fake_get(url, *args, **kwargs):
        if url.endswith("/view"):
            return SimpleNamespace(status_code=200, content=b"mp4-bytes")
        return SimpleNamespace(status_code=200, json=lambda: history)

    monkeypatch.setattr(requests, "get", fake_get)
    job_info = _v2_job_info(prompt_id)
    job_info["adapter_name"] = "local-upscale-video"
    job_info["job_type"] = "upscale_video"

    result = await backend._resolve_local_job_result(prompt_id, job_info)

    assert result["status"] == "completed"
    assert result["output_video"] == f"/comfyui/output/{filename}"
    assert result["url"] == f"/comfyui/output/{filename}"
    assert (Path(tmp_path) / filename).read_bytes() == b"mp4-bytes"
    webhook_calls.completed.assert_awaited_once()

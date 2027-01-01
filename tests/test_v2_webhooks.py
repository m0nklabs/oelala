"""Tests for local V2 webhook lifecycle emission (issue #462).

The V2 generation core already tracks local jobs via ``track_v2_local_job``
and resolves them through ``_resolve_local_job_result``. These tests pin that
queued/completed/failed events fire once for V2 local jobs, never for legacy
non-V2 jobs or failed dispatches, and that existing webhook helpers still build
and sign payloads. Delivery is mocked; no Supabase, ComfyUI or GPU is needed.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
        ("queued_cloud", ComputeTarget.CLOUD),
        ("completed", ComputeTarget.LOCAL),
    ],
)
async def test_v2_generate_skips_non_local_queued_results(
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

"""
V2 Generation API — unified endpoints for all generation tools.

Endpoints:
  POST /v2/generate   — dispatch a GenerationRequest to the correct adapter
  GET  /v2/adapters   — list all registered adapters with constraints
  GET  /v2/catalog    — public model/workflow catalog for agent planning
  POST /v2/estimate   — estimate credit cost for a request (without executing)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from runpod_payload_limits import PayloadTooLargeError

from .catalog import CatalogResponse, CatalogRole, build_catalog
from .types import ComputeTarget, GenerationRequest, GenerationResult
from .registry import AdapterRegistry
from .router import GenerationRouter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v2", tags=["v2-generation"])

# ── Module-level state (set by init_v2_api) ─────────────────────────
_registry: AdapterRegistry | None = None
_router: GenerationRouter | None = None
_check_credits_fn: Any = None
_deduct_credits_fn: Any = None
_get_current_user_fn: Any = None
_security = HTTPBearer(auto_error=False)

_RUNPOD_BODY_LIMIT_DETAIL = (
    "The generation request is too large for the cloud worker "
    "(RunPod rejects request bodies over 10 MiB). Use a smaller input image "
    "or shorter reference media."
)


def _is_runpod_body_size_rejection(message: str) -> bool:
    """True when a rejection message reports RunPod's request-body size limit."""
    text = (message or "").lower()
    return (
        "max body size" in text
        or "request entity too large" in text
        or "rejects request bodies above" in text
    )


def init_v2_api(
    registry: AdapterRegistry,
    gen_router: GenerationRouter,
    get_current_user: Any,
    check_credits: Any = None,
    deduct_credits: Any = None,
) -> None:
    """
    Initialize the v2 API with dependencies from app.py.

    Called once at startup after all adapters are registered.
    """
    global \
        _registry, \
        _router, \
        _check_credits_fn, \
        _deduct_credits_fn, \
        _get_current_user_fn
    _registry = registry
    _router = gen_router
    _check_credits_fn = check_credits
    _deduct_credits_fn = deduct_credits
    _get_current_user_fn = get_current_user
    logger.info(f"🚀 V2 Generation API initialized ({len(registry)} adapters)")


async def _resolve_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_security),
):
    """Resolve the current user via the injected auth dependency.

    Manually resolves the HTTPBearer sub-dependency and delegates
    to the stored get_current_user function from auth.py.
    Auth errors propagate as-is (→ 401).
    """
    if _get_current_user_fn is not None:
        return await _get_current_user_fn(request, credentials)
    return None


# Queued V2 dispatch results that emit ``job.queued``: local jobs queued in
# ComfyUI and cloud jobs accepted by RunPod.
_QUEUED_V2_RESULTS = {
    (ComputeTarget.LOCAL, "queued_local"),
    (ComputeTarget.CLOUD, "queued_cloud"),
}


async def _emit_v2_job_queued(
    req: GenerationRequest,
    result: GenerationResult,
    user: Any,
) -> None:
    """Emit ``job.queued`` once after a successful local or cloud V2 dispatch.

    Cloud decision (issue #466): cloud dispatch is covered here as well.
    Cloud adapters return ``queued_cloud`` only after RunPod accepted the job;
    failed submissions raise before a result exists, so they emit nothing.
    Direct dispatch does not poll ComfyUI's or RunPod's queue, so a queued job
    reports itself as position 1 of 1 pending work item on both targets.
    Immediate non-queued results (e.g. synchronous captions) are skipped.
    Delivery failures are logged and never fail the generation response.
    """
    if (result.compute_target, result.status) not in _QUEUED_V2_RESULTS:
        return
    user_id = getattr(user, "id", None)
    if not user_id or not result.prompt_id:
        return
    try:
        from webhook_service import (
            WebhookEvent,
            claim_job_event,
            trigger_job_queued,
        )
    except ImportError as exc:  # pragma: no cover - deployment without webhooks
        logger.warning(f"⚠️ Webhook service unavailable: {exc}")
        return
    if not claim_job_event(result.prompt_id, WebhookEvent.JOB_QUEUED):
        return
    job_type = f"{req.operation.value}_{req.target_type.value}"
    try:
        # Direct V2 dispatch does not poll ComfyUI's or RunPod's queue; report
        # the newly dispatched job as position 1 of 1 pending work item.
        await trigger_job_queued(
            user_id=str(user_id),
            job_id=result.prompt_id,
            job_type=job_type,
            queue_position=1,
            total_pending=1,
        )
    except Exception as exc:
        logger.warning(
            f"⚠️ Failed to trigger job.queued webhook for {result.prompt_id}: {exc}"
        )


@router.post("/generate", response_model=GenerationResult)
async def v2_generate(
    req: GenerationRequest,
    user: Any = Depends(_resolve_user),
):
    """
    Unified generation endpoint.

    Accepts a GenerationRequest JSON body, resolves the adapter,
    validates controls, checks credits, and dispatches.
    """
    if _router is None:
        raise HTTPException(status_code=503, detail="V2 API not initialized")

    try:
        result = await _router.dispatch(
            req,
            user,
            check_credits_fn=_check_credits_fn,
            deduct_credits_fn=_deduct_credits_fn,
        )
        await _emit_v2_job_queued(req, result, user)
        return result
    except PayloadTooLargeError as e:
        logger.warning(f"⚠️ V2 generate request too large: {e}")
        raise HTTPException(status_code=413, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        if _is_runpod_body_size_rejection(str(e)):
            logger.warning(f"⚠️ Cloud submission rejected as oversized: {e}")
            raise HTTPException(status_code=413, detail=_RUNPOD_BODY_LIMIT_DETAIL)
        logger.error(f"❌ V2 generate error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal generation error")


@router.get("/adapters")
async def v2_list_adapters():
    """
    List all registered adapters with their constraints.

    Returns metadata about each adapter including supported operations,
    input/output types, compute target, LoRA format, and constraints.
    Used by the frontend for dynamic UI rendering.
    """
    if _registry is None:
        raise HTTPException(status_code=503, detail="V2 API not initialized")

    adapters = _registry.list_all()
    return {
        "adapters": [a.to_dict() for a in adapters],
        "count": len(adapters),
    }


@router.get("/catalog", response_model=CatalogResponse)
def v2_catalog(
    family: Optional[str] = Query(
        None,
        description=(
            "Optional model-family filter (case-insensitive; common spelling "
            "aliases such as ltx/ltx23 are matched). Applies to adapters, LoRAs "
            "and inventory entries."
        ),
    ),
    role: Optional[CatalogRole] = Query(
        None,
        description=(
            "Optional section selector: all (default), adapters, loras or "
            "inventory. Other sections are returned empty and counts reflect "
            "the filtered response."
        ),
    ),
):
    """
    Read-only public model/workflow catalog for agent planning.

    Derived from the registered adapters (ops, constraints, parameter
    bounds/defaults, model variants, credit cost hints), the curated LoRA
    registry + scanner (trigger words, strengths, modes, sources, NSFW/license
    flags where known) and the committed model inventory (availability,
    quantization, size). No authentication is required, no credits are charged
    and no live ComfyUI/RunPod call is made.

    Declared synchronous so FastAPI runs the file reads and first-use LoRA
    scan in its worker thread pool instead of blocking the event loop.
    """
    if _registry is None:
        raise HTTPException(status_code=503, detail="V2 API not initialized")
    try:
        return build_catalog(
            _registry,
            router=_router,
            family=family,
            role=role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/estimate")
async def v2_estimate(req: GenerationRequest):
    """
    Estimate credit cost for a request without executing it.

    Returns the resolved adapter and credit cost.
    """
    if _router is None:
        raise HTTPException(status_code=503, detail="V2 API not initialized")

    try:
        adapter = _router.resolve_adapter(req)
        validated_req = _router.validate_controls(req, adapter)
        cost = adapter.cost(validated_req)
        return {
            "adapter": adapter.name,
            "credits_required": cost,
            "constraints": adapter.constraints().model_dump(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

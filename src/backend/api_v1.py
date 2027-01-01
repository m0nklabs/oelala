"""
Oelala REST API v1
Public programmatic API for external integrations.

Only ``GET /api/v1/health`` and ``GET /api/v1/credits`` are implemented. The
generation, job-status and download endpoints are placeholders that always
return HTTP 501: they do not queue work, and they never check or deduct
credits.
"""

import os
import logging
from typing import Optional, Literal
from datetime import datetime
from fastapi import APIRouter, HTTPException, Depends, Request
from pydantic import BaseModel, Field

from api_key_auth import get_api_key_user
from auth import User
from credits import get_credit_manager, CreditConfigurationError

logger = logging.getLogger(__name__)

# Create v1 API router
router = APIRouter(prefix="/api/v1", tags=["API v1"])

# Debug flag
DEBUG = os.getenv("OELALA_DEBUG", "0") == "1"


def debug_log(msg: str):
    if DEBUG:
        logger.info(f"🌐 API-v1: {msg}")


NOT_IMPLEMENTED_DETAILS = {
    "generate": (
        "API v1 generation is not implemented yet. The request was not queued "
        "and no credits were charged."
    ),
    "job_status": (
        "API v1 job status is not implemented yet. API v1 generation does not "
        "create jobs, so there is no status to report."
    ),
    "download": (
        "API v1 result download is not implemented yet. API v1 generation does "
        "not create jobs, so there is no result to download."
    ),
}

# =============================================================================
# Pydantic Models
# =============================================================================


class GenerateRequest(BaseModel):
    """Request body for generation endpoint."""

    type: Literal["text-to-image", "text-to-video", "image-to-video"] = Field(
        ..., description="Type of generation"
    )
    prompt: str = Field(..., min_length=1, description="Text prompt for generation")
    negative_prompt: Optional[str] = Field(
        None, description="Negative prompt (what to avoid)"
    )
    width: Optional[int] = Field(1024, ge=256, le=2048, description="Output width")
    height: Optional[int] = Field(1024, ge=256, le=2048, description="Output height")
    steps: Optional[int] = Field(20, ge=1, le=100, description="Inference steps")
    cfg: Optional[float] = Field(7.5, ge=1.0, le=20.0, description="CFG scale")
    seed: Optional[int] = Field(-1, description="Random seed (-1 for random)")
    duration_seconds: Optional[int] = Field(
        None,
        ge=1,
        le=30,
        description="Video duration in seconds (for video generation)",
    )
    # For image-to-video
    image_url: Optional[str] = Field(None, description="URL of source image (for I2V)")


class CreditsResponse(BaseModel):
    """Credits balance response."""

    balance: int = Field(..., description="Current available credits")
    lifetime_purchased: int = Field(..., description="Total credits ever purchased")
    lifetime_used: int = Field(..., description="Total credits ever used")


# =============================================================================
# Endpoints
# =============================================================================


@router.post(
    "/generate",
    status_code=501,
    responses={501: {"description": "Endpoint not implemented"}},
)
async def generate(
    request: GenerateRequest,
    user: User = Depends(get_api_key_user),
):
    """
    Generate image or video using AI (not implemented).

    **Status:** Not implemented. Returns HTTP 501 after authentication and
    request validation. No job is created and no credits are checked or
    deducted.

    **Authentication:** Requires API key via `X-API-Key` header. Missing or
    invalid keys still return 401.

    **Request body:** Validated against `GenerateRequest` before the 501 is
    returned, so malformed bodies still produce 422.
    """
    debug_log(
        f"Generate request rejected (not implemented): "
        f"type={request.type}, user={user.id}"
    )
    raise HTTPException(status_code=501, detail=NOT_IMPLEMENTED_DETAILS["generate"])


@router.get(
    "/jobs/{job_id}",
    status_code=501,
    responses={501: {"description": "Endpoint not implemented"}},
)
async def get_job_status(
    job_id: str,
    user: User = Depends(get_api_key_user),
):
    """
    Get status of a generation job (not implemented).

    **Status:** Not implemented. Returns HTTP 501 after authentication. API v1
    generation does not create jobs, so there is no job to look up.

    **Authentication:** Requires API key via `X-API-Key` header. Missing or
    invalid keys still return 401.
    """
    debug_log(
        f"Job status request rejected (not implemented): "
        f"job_id={job_id}, user={user.id}"
    )
    raise HTTPException(status_code=501, detail=NOT_IMPLEMENTED_DETAILS["job_status"])


@router.get(
    "/jobs/{job_id}/download",
    status_code=501,
    responses={501: {"description": "Endpoint not implemented"}},
)
async def download_job_result(
    job_id: str,
    user: User = Depends(get_api_key_user),
):
    """
    Download the result of a completed job (not implemented).

    **Status:** Not implemented. Returns HTTP 501 after authentication. API v1
    generation does not create jobs, so there is no result to download.

    **Authentication:** Requires API key via `X-API-Key` header. Missing or
    invalid keys still return 401.
    """
    debug_log(
        f"Download request rejected (not implemented): job_id={job_id}, user={user.id}"
    )
    raise HTTPException(status_code=501, detail=NOT_IMPLEMENTED_DETAILS["download"])


@router.get("/credits", response_model=CreditsResponse)
async def get_credits(
    user: User = Depends(get_api_key_user),
):
    """
    Get current credit balance.

    **Authentication:** Requires API key via `X-API-Key` header.

    **Example:**
    ```bash
    curl https://api.oelala.xyz/api/v1/credits \\
      -H "X-API-Key: oelala_your_key_here"
    ```
    """
    debug_log(f"Credits request: user={user.id}")

    manager = get_credit_manager()

    if not manager.service_key:
        logger.warning(
            "SUPABASE_SERVICE_KEY not configured - returning default balance"
        )
        return CreditsResponse(
            balance=25,
            lifetime_purchased=0,
            lifetime_used=0,
        )

    try:
        balance = await manager.get_balance(user.id)
        return CreditsResponse(
            balance=balance.balance,
            lifetime_purchased=balance.lifetime_purchased,
            lifetime_used=balance.lifetime_used,
        )
    except CreditConfigurationError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting balance: {e}")
        raise HTTPException(status_code=500, detail="Failed to get credit balance")


# Health check for API v1
@router.get("/health")
async def health_check(request: Request):
    """
    Health check endpoint (no authentication required).

    Returns API version and status.
    """
    client_ip = request.client.host if request.client else "unknown"
    timestamp = datetime.utcnow().isoformat() + "Z"
    debug_log(f"Health check: timestamp={timestamp}, client_ip={client_ip}")

    return {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": timestamp,
    }

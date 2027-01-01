"""Request-ID middleware and structured error envelopes for the V2 API.

Issue #480: every HTTP response carries an ``X-Request-ID`` header. A safe
inbound value is echoed; anything else (missing, oversized, whitespace or
control characters) is replaced with a generated id. Error responses under
``/v2/*`` use a JSON envelope ``{"detail": ..., "request_id": ..., "code": ...}``
while non-V2 routes keep their existing error body shapes and only gain the
response header.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.utils import is_body_allowed_for_status_code
from starlette.exceptions import HTTPException as StarletteHTTPException

REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
V2_PATH_PREFIX = "/v2"

# Stable machine-readable codes for /v2/* errors. The mapping is part of the
# public API contract documented in docs/API_CONTRACT.md and sdk/openapi.json.
_STATUS_CODES: dict[int, str] = {
    400: "invalid_request",
    401: "unauthorized",
    402: "insufficient_credits",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    502: "bad_gateway",
    503: "service_unavailable",
}


def is_v2_path(path: str) -> bool:
    """True for the V2 API surface (``/v2`` and ``/v2/*``)."""
    return path == V2_PATH_PREFIX or path.startswith(f"{V2_PATH_PREFIX}/")


def generate_request_id() -> str:
    """Return a fresh request id (32 lowercase hex characters)."""
    return uuid.uuid4().hex


def resolve_request_id(candidate: Optional[str]) -> str:
    """Echo a safe inbound request id, otherwise generate a new one."""
    if isinstance(candidate, str) and REQUEST_ID_PATTERN.fullmatch(candidate):
        return candidate
    return generate_request_id()


def get_request_id(request: Request) -> str:
    """Return the request's id, creating and storing one when absent."""
    existing = getattr(request.state, "request_id", None)
    if isinstance(existing, str) and existing:
        return existing
    request_id = generate_request_id()
    request.state.request_id = request_id
    return request_id


async def request_id_middleware(request: Request, call_next):
    """Resolve the request id, store it on ``request.state`` and echo it."""
    request.state.request_id = resolve_request_id(
        request.headers.get(REQUEST_ID_HEADER)
    )
    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request.state.request_id
    return response


def v2_error_code(status_code: int, detail: Any = None) -> str:
    """Return the stable machine-readable code for a /v2/* error."""
    if status_code == 422:
        return "validation_error"
    if status_code == 503 and detail == "V2 API not initialized":
        return "v2_not_initialized"
    if status_code == 500 and detail == "Internal generation error":
        return "generation_failed"
    if status_code in _STATUS_CODES:
        return _STATUS_CODES[status_code]
    return "internal_error" if status_code >= 500 else "http_error"


def _v2_error_response(
    request: Request,
    *,
    status_code: int,
    detail: Any,
    code: str,
    headers: Optional[dict[str, str]] = None,
) -> JSONResponse:
    request_id = get_request_id(request)
    response_headers = dict(headers or {})
    response_headers[REQUEST_ID_HEADER] = request_id
    return JSONResponse(
        status_code=status_code,
        content={
            "detail": detail,
            "request_id": request_id,
            "code": code,
        },
        headers=response_headers,
    )


async def _http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> Response:
    # Non-V2 routes keep the exact default FastAPI body shape.
    if not is_v2_path(request.url.path):
        return await http_exception_handler(request, exc)
    if not is_body_allowed_for_status_code(exc.status_code):
        headers = dict(exc.headers or {})
        headers[REQUEST_ID_HEADER] = get_request_id(request)
        return Response(status_code=exc.status_code, headers=headers)
    return _v2_error_response(
        request,
        status_code=exc.status_code,
        detail=exc.detail,
        code=v2_error_code(exc.status_code, exc.detail),
        headers=exc.headers,
    )


async def _validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> Response:
    # Non-V2 routes keep the exact default FastAPI validation error body.
    if not is_v2_path(request.url.path):
        return await request_validation_exception_handler(request, exc)
    return _v2_error_response(
        request,
        status_code=422,
        detail=jsonable_encoder(exc.errors()),
        code="validation_error",
    )


async def _unhandled_exception_handler(request: Request, exc: Exception) -> Response:
    if is_v2_path(request.url.path):
        # Never leak exception text on the wire.
        return _v2_error_response(
            request,
            status_code=500,
            detail="Internal server error",
            code="internal_error",
        )
    # Preserve Starlette's default plain-text 500 body; the ServerErrorMiddleware
    # runs outside the user middleware stack, so attach the header here.
    return PlainTextResponse(
        "Internal Server Error",
        status_code=500,
        headers={REQUEST_ID_HEADER: get_request_id(request)},
    )


def install_request_id_support(app: FastAPI) -> None:
    """Install the request-id middleware and the V2-aware exception handlers."""
    app.middleware("http")(request_id_middleware)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
    app.add_exception_handler(Exception, _unhandled_exception_handler)

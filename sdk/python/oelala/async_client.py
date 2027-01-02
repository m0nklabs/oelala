"""Async Oelala API client."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Union

import httpx

from oelala.client import DEFAULT_BASE_URL, DEFAULT_TIMEOUT, SDK_VERSION
from oelala.exceptions import (
    AuthenticationError,
    InsufficientCreditsError,
    NotFoundError,
    OelalaError,
    RateLimitError,
    ServerError,
    TimeoutError,
    ValidationError,
)
from oelala.models import (
    CreditsResponse,
    DeepHealthResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    JobStatus,
    V2AdaptersResponse,
    V2CatalogResponse,
    V2EstimateResponse,
    V2GenerationRequest,
    V2GenerationResult,
)


class AsyncOelalaClient:
    """Async client for the Oelala AI generation API.

    Usage::

        import asyncio
        import os
        from oelala import AsyncOelalaClient, V2GenerationRequest

        async def main():
            async with AsyncOelalaClient(
                access_token=os.environ["OELALA_ACCESS_TOKEN"]
            ) as client:
                result = await client.v2_generate(
                    V2GenerationRequest(
                        operation="generate",
                        target_type="video",
                        prompt="a timelapse of flowers blooming",
                        duration=10,
                    )
                )
                print(result.prompt_id, result.status)

        asyncio.run(main())

    The legacy v1 methods (``generate``, ``get_job``, ``wait_for_job``,
    ``download``) target endpoints that currently return HTTP 501; only
    ``get_credits`` and ``health`` are implemented on the v1 surface, using an
    ``oelala_`` API key via ``X-API-Key``. API keys do not authenticate
    ``POST /v2/generate``.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        access_token: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        if api_key is not None and not api_key.startswith("oelala_"):
            raise ValueError("API key must start with 'oelala_'")
        if access_token is not None and not access_token.strip():
            raise ValueError("access_token must not be empty")
        if not api_key and not access_token:
            raise ValueError("Provide an api_key and/or access_token")

        self._api_key = api_key
        self._access_token = access_token
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "User-Agent": f"oelala-python/{SDK_VERSION}",
                "Accept": "application/json",
            },
            timeout=timeout,
        )

    async def __aenter__(self) -> "AsyncOelalaClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the HTTP client and release resources."""
        await self._client.aclose()

    # ── API Methods ──────────────────────────────────────────────

    async def generate(
        self,
        type: str,
        prompt: str,
        *,
        negative_prompt: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        seed: Optional[int] = None,
        duration_seconds: Optional[int] = None,
        image_url: Optional[str] = None,
    ) -> GenerateResponse:
        """Submit a generation job to the legacy v1 stub endpoint.

        **Not implemented server-side:** ``POST /api/v1/generate`` currently
        returns HTTP 501 for authenticated requests and never charges credits.
        Use :meth:`v2_generate` for the real V2 generation endpoint.
        """
        req = GenerateRequest(
            type=type,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            duration_seconds=duration_seconds,
            image_url=image_url,
        )
        data = await self._post(
            "/api/v1/generate", json=req.to_dict(), headers=self._api_key_headers()
        )
        return GenerateResponse(**data)

    async def get_job(self, job_id: str) -> JobStatus:
        """Get the status of a v1 generation job (stub endpoint).

        **Not implemented server-side:** ``GET /api/v1/jobs/{job_id}`` returns
        HTTP 501. There is no ``/v2/jobs`` resource either; V2 dispatch returns
        a ``prompt_id`` and has no polling or download endpoint.
        """
        data = await self._get(f"/api/v1/jobs/{job_id}", headers=self._api_key_headers())
        return JobStatus(**data)

    async def wait_for_job(
        self,
        job_id: str,
        *,
        poll_interval: float = 5.0,
        timeout: float = 600.0,
        on_progress: Optional[Any] = None,
    ) -> JobStatus:
        """Poll a v1 job until it reaches a terminal state (stub endpoint).

        This polls ``GET /api/v1/jobs/{job_id}``, which currently returns
        HTTP 501, so it raises :class:`ServerError` immediately. It is kept for
        parity with the v1 stub surface and is not a working V2 workflow.

        Args:
            job_id: The job ID to monitor.
            poll_interval: Seconds between status checks (default 5).
            timeout: Maximum wait time in seconds (default 600).
            on_progress: Optional async callback ``async fn(JobStatus)``.

        Returns:
            Final :class:`JobStatus` when job is completed or failed.

        Raises:
            TimeoutError: If the job doesn't finish within *timeout* seconds.
        """
        elapsed = 0.0
        while True:
            status = await self.get_job(job_id)
            if on_progress:
                result = on_progress(status)
                if asyncio.iscoroutine(result):
                    await result
            if status.is_done:
                return status
            if elapsed + poll_interval > timeout:
                raise TimeoutError(
                    f"Job {job_id} did not complete within {timeout}s (last status: {status.status})"
                )
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

    async def download(self, job_id: str, dest: Union[str, Path, BinaryIO]) -> Path:
        """Download the result of a completed v1 job (stub endpoint).

        **Not implemented server-side:** ``GET /api/v1/jobs/{job_id}/download``
        returns HTTP 501.
        """
        response = await self._client.get(
            f"/api/v1/jobs/{job_id}/download", headers=self._api_key_headers()
        )
        self._raise_for_status(response)

        if isinstance(dest, (str, Path)):
            path = Path(dest)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            return path
        else:
            dest.write(response.content)
            return Path("<stream>")

    async def get_credits(self) -> CreditsResponse:
        """Get current credit balance.

        Implemented on v1 and authenticated with the ``oelala_`` API key via
        ``X-API-Key`` (not the V2 bearer token).
        """
        data = await self._get("/api/v1/credits", headers=self._api_key_headers())
        return CreditsResponse(**data)

    async def health(self) -> HealthResponse:
        """Check API health (async, no auth required)."""
        resp = await self._client.get("/api/v1/health")
        self._raise_for_status(resp)
        return HealthResponse(**resp.json())

    async def health_deep(self) -> DeepHealthResponse:
        """Deep health check (async, no auth required)."""
        resp = await self._client.get("/health/deep")
        self._raise_for_status(resp)
        return DeepHealthResponse(**resp.json())

    # ── V2 Generation API Methods ────────────────────────────────

    async def v2_generate(self, request: V2GenerationRequest) -> V2GenerationResult:
        """Dispatch a generation request to the V2 core.

        Calls ``POST /v2/generate`` with ``Authorization: Bearer <access_token>``.
        ``POST /v2/generate`` is the V2 endpoint that requires a bearer token
        today; the SDK refuses to call it without ``access_token``.
        The response is a dispatch ack (``prompt_id``, ``status``,
        ``compute_target``, ``credits_used``) — there is no ``/v2/jobs`` resource
        for polling or downloading the result.

        Args:
            request: The typed V2 generation request.

        Returns:
            :class:`V2GenerationResult` describing the dispatched job.

        Raises:
            AuthenticationError: No bearer token configured, or HTTP 401.
            ValidationError: Invalid request parameters (HTTP 422).
            OelalaError: Other API errors (e.g. HTTP 400 no adapter found).
        """
        data = await self._post(
            "/v2/generate",
            json=request.to_dict(),
            headers=self._bearer_headers(required=True),
        )
        return V2GenerationResult.from_dict(data)

    async def v2_estimate(self, request: V2GenerationRequest) -> V2EstimateResponse:
        """Estimate the credit cost of a V2 request without executing it.

        Calls ``POST /v2/estimate``, which is public today: it works without a
        bearer token, and the configured bearer token (if any) is sent along.

        Args:
            request: The typed V2 generation request to price.

        Returns:
            :class:`V2EstimateResponse` with the resolved adapter, credit cost
            and adapter constraints.

        Raises:
            ValidationError: Invalid request parameters (HTTP 422).
            OelalaError: Other API errors (e.g. HTTP 400 no adapter found).
        """
        data = await self._post(
            "/v2/estimate",
            json=request.to_dict(),
            headers=self._bearer_headers(),
        )
        return V2EstimateResponse.from_dict(data)

    async def v2_adapters(self) -> V2AdaptersResponse:
        """List the registered V2 adapters and their constraints.

        Calls ``GET /v2/adapters``, which is public today: it works without a
        bearer token, and the configured bearer token (if any) is sent along.

        Returns:
            :class:`V2AdaptersResponse` with every adapter's metadata and
            constraints.

        Raises:
            OelalaError: API errors (e.g. HTTP 5xx when V2 is uninitialized).
        """
        data = await self._get("/v2/adapters", headers=self._bearer_headers())
        return V2AdaptersResponse.from_dict(data)

    async def v2_catalog(
        self,
        family: Optional[str] = None,
        role: Optional[str] = None,
    ) -> V2CatalogResponse:
        """Read the public V2 model and workflow catalog.

        Calls ``GET /v2/catalog``, which is public today: it works without a
        bearer token, and the configured bearer token (if any) is sent along.
        No credits are charged and no generation backend is called.

        Args:
            family: Optional model-family filter, matched case-insensitively
                with common spelling aliases (e.g. ``ltx``/``ltx23``). Applies
                to adapters, LoRAs and inventory entries.
            role: Optional section selector: ``"all"`` (default),
                ``"adapters"``, ``"loras"`` or ``"inventory"``.

        Returns:
            :class:`V2CatalogResponse` with adapters, LoRAs, inventory, enums
            and counts.

        Raises:
            ValidationError: Invalid ``role`` (HTTP 422).
            OelalaError: API errors (e.g. HTTP 503 when V2 is uninitialized).
        """
        params: Dict[str, str] = {}
        if family:
            params["family"] = family
        if role:
            params["role"] = role
        data = await self._get(
            "/v2/catalog",
            headers=self._bearer_headers(),
            params=params or None,
        )
        return V2CatalogResponse.from_dict(data)

    # ── Convenience Methods ──────────────────────────────────────

    async def text_to_image(self, prompt: str, **kwargs: Any) -> GenerateResponse:
        """Shortcut for the v1 ``/api/v1/generate`` stub (returns HTTP 501)."""
        return await self.generate(type="text-to-image", prompt=prompt, **kwargs)

    async def text_to_video(self, prompt: str, **kwargs: Any) -> GenerateResponse:
        """Shortcut for the v1 ``/api/v1/generate`` stub (returns HTTP 501)."""
        return await self.generate(type="text-to-video", prompt=prompt, **kwargs)

    async def image_to_video(self, prompt: str, *, image_url: str, **kwargs: Any) -> GenerateResponse:
        """Shortcut for the v1 ``/api/v1/generate`` stub (returns HTTP 501)."""
        return await self.generate(type="image-to-video", prompt=prompt, image_url=image_url, **kwargs)

    # ── Internal ─────────────────────────────────────────────────

    def _api_key_headers(self) -> Dict[str, str]:
        if not self._api_key:
            raise AuthenticationError(
                "This v1 API request requires an API key. "
                "Pass api_key='oelala_...' to AsyncOelalaClient."
            )
        return {"X-API-Key": self._api_key}

    def _bearer_headers(self, *, required: bool = False) -> Dict[str, str]:
        if self._access_token:
            return {"Authorization": f"Bearer {self._access_token}"}
        if required:
            raise AuthenticationError(
                "V2 generation (POST /v2/generate) requires a Supabase JWT bearer token. "
                "Pass access_token='<jwt>' to AsyncOelalaClient; oelala_ API keys "
                "only authenticate /api/v1/credits and /api/v1/health. "
                "GET /v2/adapters, GET /v2/catalog and POST /v2/estimate are public."
            )
        return {}

    async def _get(
        self,
        path: str,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        resp = await self._client.get(path, headers=headers, params=params)
        self._raise_for_status(resp)
        return resp.json()

    async def _post(
        self,
        path: str,
        json: Any = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        resp = await self._client.post(path, json=json, headers=headers)
        self._raise_for_status(resp)
        return resp.json()

    @staticmethod
    def _raise_for_status(resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        body = None
        try:
            body = resp.json()
        except Exception:
            pass
        detail = (body or {}).get("detail", resp.text)
        msg = f"HTTP {resp.status_code}: {detail}"

        if resp.status_code == 401:
            raise AuthenticationError(msg, status_code=401, body=body)
        elif resp.status_code == 402:
            raise InsufficientCreditsError(msg, status_code=402, body=body)
        elif resp.status_code == 404:
            raise NotFoundError(msg, status_code=404, body=body)
        elif resp.status_code == 422:
            raise ValidationError(msg, status_code=422, body=body)
        elif resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            raise RateLimitError(
                msg,
                status_code=429,
                body=body,
                retry_after=float(retry_after) if retry_after else None,
            )
        elif resp.status_code >= 500:
            raise ServerError(msg, status_code=resp.status_code, body=body)
        else:
            raise OelalaError(msg, status_code=resp.status_code, body=body)

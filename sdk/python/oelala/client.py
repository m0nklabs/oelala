"""Synchronous Oelala API client."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Union

import httpx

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

DEFAULT_BASE_URL = "https://api.oelala.xyz"
DEFAULT_TIMEOUT = 30.0
SDK_VERSION = "0.1.0"


class OelalaClient:
    """Synchronous client for the Oelala AI generation API.

    Usage::

        import os
        from oelala import OelalaClient, V2GenerationRequest

        # V2 generation authenticates with a Supabase JWT bearer token.
        client = OelalaClient(access_token=os.environ["OELALA_ACCESS_TOKEN"])

        estimate = client.v2_estimate(
            V2GenerationRequest(operation="generate", target_type="image", prompt="a cat in space")
        )
        print(f"{estimate.adapter}: {estimate.credits_required} credits")

        result = client.v2_generate(
            V2GenerationRequest(operation="generate", target_type="image", prompt="a cat in space")
        )
        print(result.prompt_id, result.status)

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
        """Initialize the Oelala client.

        Args:
            api_key: Oelala API key (starts with ``oelala_``). Authenticates the
                implemented v1 endpoint ``GET /api/v1/credits`` (and the v1
                generation stubs, which return HTTP 501). API keys do not
                authenticate ``POST /v2/generate``.
            access_token: Supabase JWT bearer token, sent as
                ``Authorization: Bearer <token>``. Required for
                ``v2_generate``; sent on the public V2 calls too when set.
            base_url: API base URL. Defaults to ``https://api.oelala.xyz``.
            timeout: HTTP request timeout in seconds. Defaults to 30.

        Provide at least one credential; both may be supplied together.
        """
        if api_key is not None and not api_key.startswith("oelala_"):
            raise ValueError("API key must start with 'oelala_'")
        if access_token is not None and not access_token.strip():
            raise ValueError("access_token must not be empty")
        if not api_key and not access_token:
            raise ValueError("Provide an api_key and/or access_token")

        self._api_key = api_key
        self._access_token = access_token
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self._base_url,
            headers={
                "User-Agent": f"oelala-python/{SDK_VERSION}",
                "Accept": "application/json",
            },
            timeout=timeout,
        )

    def __enter__(self) -> "OelalaClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the HTTP client and release resources."""
        self._client.close()

    # ── API Methods ──────────────────────────────────────────────

    def generate(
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

        Args:
            type: One of ``"text-to-image"``, ``"text-to-video"``, ``"image-to-video"``.
            prompt: Text description of the desired output.
            negative_prompt: What to avoid.
            width: Output width (256-2048).
            height: Output height (256-2048).
            steps: Diffusion steps (1-100).
            cfg: Guidance scale (1.0-20.0).
            seed: Random seed (-1 for random).
            duration_seconds: Video duration (1-30).
            image_url: Source image URL (required for image-to-video).

        Returns:
            :class:`GenerateResponse` with the job ID and status.

        Raises:
            InsufficientCreditsError: Not enough credits.
            ValidationError: Invalid parameters.
            ServerError: The v1 stub currently answers HTTP 501.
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
        data = self._post(
            "/api/v1/generate", json=req.to_dict(), headers=self._api_key_headers()
        )
        return GenerateResponse(**data)

    def get_job(self, job_id: str) -> JobStatus:
        """Get the status of a v1 generation job (stub endpoint).

        **Not implemented server-side:** ``GET /api/v1/jobs/{job_id}`` returns
        HTTP 501. There is no ``/v2/jobs`` resource either; V2 dispatch returns
        a ``prompt_id`` and has no polling or download endpoint.

        Args:
            job_id: The job ID returned from :meth:`generate`.

        Returns:
            :class:`JobStatus` with current progress and result info.

        Raises:
            ServerError: The v1 stub currently answers HTTP 501.
        """
        data = self._get(f"/api/v1/jobs/{job_id}", headers=self._api_key_headers())
        return JobStatus(**data)

    def wait_for_job(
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
            on_progress: Optional callback ``fn(JobStatus)`` called on each poll.

        Returns:
            Final :class:`JobStatus` when job is completed or failed.

        Raises:
            TimeoutError: If the job doesn't finish within *timeout* seconds.
        """
        start = time.monotonic()
        while True:
            status = self.get_job(job_id)
            if on_progress:
                on_progress(status)
            if status.is_done:
                return status
            elapsed = time.monotonic() - start
            if elapsed + poll_interval > timeout:
                raise TimeoutError(
                    f"Job {job_id} did not complete within {timeout}s (last status: {status.status})"
                )
            time.sleep(poll_interval)

    def download(self, job_id: str, dest: Union[str, Path, BinaryIO]) -> Path:
        """Download the result of a completed v1 job (stub endpoint).

        **Not implemented server-side:** ``GET /api/v1/jobs/{job_id}/download``
        returns HTTP 501.

        Args:
            job_id: The completed job ID.
            dest: File path or writable binary stream to save to.

        Returns:
            :class:`Path` to the saved file (if *dest* was a string/Path).

        Raises:
            NotFoundError: If the job or result doesn't exist.
            ServerError: The v1 stub currently answers HTTP 501.
        """
        response = self._client.get(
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

    def get_credits(self) -> CreditsResponse:
        """Get current credit balance.

        Implemented on v1 and authenticated with the ``oelala_`` API key via
        ``X-API-Key`` (not the V2 bearer token).

        Returns:
            :class:`CreditsResponse` with balance and usage stats.
        """
        data = self._get("/api/v1/credits", headers=self._api_key_headers())
        return CreditsResponse(**data)

    def health(self) -> HealthResponse:
        """Check API health (no auth required).

        Returns:
            :class:`HealthResponse` with status and version.
        """
        resp = self._client.get("/api/v1/health")
        self._raise_for_status(resp)
        return HealthResponse(**resp.json())

    def health_deep(self) -> DeepHealthResponse:
        """Deep health check with service connectivity (no auth required).

        Returns:
            :class:`DeepHealthResponse` with per-service status.
        """
        resp = self._client.get("/health/deep")
        self._raise_for_status(resp)
        return DeepHealthResponse(**resp.json())

    # ── V2 Generation API Methods ────────────────────────────────

    def v2_generate(self, request: V2GenerationRequest) -> V2GenerationResult:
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
        data = self._post(
            "/v2/generate",
            json=request.to_dict(),
            headers=self._bearer_headers(required=True),
        )
        return V2GenerationResult.from_dict(data)

    def v2_estimate(self, request: V2GenerationRequest) -> V2EstimateResponse:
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
        data = self._post(
            "/v2/estimate",
            json=request.to_dict(),
            headers=self._bearer_headers(),
        )
        return V2EstimateResponse.from_dict(data)

    def v2_adapters(self) -> V2AdaptersResponse:
        """List the registered V2 adapters and their constraints.

        Calls ``GET /v2/adapters``, which is public today: it works without a
        bearer token, and the configured bearer token (if any) is sent along.

        Returns:
            :class:`V2AdaptersResponse` with every adapter's metadata and
            constraints.

        Raises:
            OelalaError: API errors (e.g. HTTP 5xx when V2 is uninitialized).
        """
        data = self._get("/v2/adapters", headers=self._bearer_headers())
        return V2AdaptersResponse.from_dict(data)

    def v2_catalog(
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
        data = self._get(
            "/v2/catalog",
            headers=self._bearer_headers(),
            params=params or None,
        )
        return V2CatalogResponse.from_dict(data)

    # ── Convenience Methods ──────────────────────────────────────

    def text_to_image(self, prompt: str, **kwargs: Any) -> GenerateResponse:
        """Shortcut for the v1 ``/api/v1/generate`` stub (returns HTTP 501)."""
        return self.generate(type="text-to-image", prompt=prompt, **kwargs)

    def text_to_video(self, prompt: str, **kwargs: Any) -> GenerateResponse:
        """Shortcut for the v1 ``/api/v1/generate`` stub (returns HTTP 501)."""
        return self.generate(type="text-to-video", prompt=prompt, **kwargs)

    def image_to_video(self, prompt: str, *, image_url: str, **kwargs: Any) -> GenerateResponse:
        """Shortcut for the v1 ``/api/v1/generate`` stub (returns HTTP 501)."""
        return self.generate(type="image-to-video", prompt=prompt, image_url=image_url, **kwargs)

    # ── Internal ─────────────────────────────────────────────────

    def _api_key_headers(self) -> Dict[str, str]:
        if not self._api_key:
            raise AuthenticationError(
                "This v1 API request requires an API key. "
                "Pass api_key='oelala_...' to OelalaClient."
            )
        return {"X-API-Key": self._api_key}

    def _bearer_headers(self, *, required: bool = False) -> Dict[str, str]:
        if self._access_token:
            return {"Authorization": f"Bearer {self._access_token}"}
        if required:
            raise AuthenticationError(
                "V2 generation (POST /v2/generate) requires a Supabase JWT bearer token. "
                "Pass access_token='<jwt>' to OelalaClient; oelala_ API keys "
                "only authenticate /api/v1/credits and /api/v1/health. "
                "GET /v2/adapters, GET /v2/catalog and POST /v2/estimate are public."
            )
        return {}

    def _get(
        self,
        path: str,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        resp = self._client.get(path, headers=headers, params=params)
        self._raise_for_status(resp)
        return resp.json()

    def _post(
        self,
        path: str,
        json: Any = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        resp = self._client.post(path, json=json, headers=headers)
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

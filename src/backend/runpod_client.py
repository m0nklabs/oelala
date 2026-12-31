#!/usr/bin/env python3
"""
RunPod Serverless Client for Oelala Backend

Routes heavy ComfyUI jobs to RunPod cloud GPUs when local VRAM is insufficient
or when burst capacity is needed.

Usage:
    from runpod_client import RunPodClient, get_runpod_client

    client = get_runpod_client()
    if client.is_available():
        job = await client.submit_workflow(workflow_json, webhook_url="...")
        status = await client.get_job_status(job["id"])
"""

import os
import asyncio
import logging
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum

import httpx

from runpod_defaults import default_endpoint_id, get_runpod_job_policy
from runpod_payload_limits import enforce_runpod_payload_limit

logger = logging.getLogger(__name__)

# Debug flag — controlled by env var
DEBUG = os.getenv("RUNPOD_DEBUG", "false").lower() in ("true", "1", "yes")


def _parse_endpoint_ids(raw_value: str) -> List[str]:
    """Parse a comma-separated RunPod endpoint list into unique IDs."""
    endpoint_ids: List[str] = []
    for endpoint_id in (part.strip() for part in raw_value.split(",")):
        if endpoint_id and endpoint_id not in endpoint_ids:
            endpoint_ids.append(endpoint_id)
    return endpoint_ids


def debug_log(msg: str):
    if DEBUG:
        logger.info(f"🐛 [RunPod] {msg}")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RUNPOD_API_BASE = "https://api.runpod.ai/v2"
RUNPOD_GRAPHQL = "https://api.runpod.io/graphql"


# Job status mapping from RunPod → internal
class EndpointRejected(RuntimeError):
    """A RunPod endpoint refused a submission.

    A named type so callers can distinguish "the endpoint said no" (paused, throttled,
    misconfigured) from a transport failure — including when the old behaviour was an
    ``httpx.HTTPStatusError`` from ``raise_for_status()``.
    """


def _rejection_hint(resp: httpx.Response) -> str:
    """RunPod's own words, in order of usefulness.

    ``detail`` is what a paused or throttled endpoint returns, but a proxy in front of it may
    answer with ``{"error": ...}`` instead, and a non-JSON body still has text worth showing.
    Only when none of that yields anything does the caller fall back to the reason phrase.
    """
    try:
        payload = resp.json()
    except Exception:  # noqa: BLE001 - the body may be empty or not JSON at all
        return (resp.text or "").strip()[:300]
    if isinstance(payload, dict):
        for key in ("detail", "error", "message"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:300]
    return (resp.text or "").strip()[:300]


def _endpoint_rejection(
    resp: httpx.Response, endpoint_id: str, action: str
) -> EndpointRejected:
    """Build a RuntimeError that carries RunPod's own words.

    RunPod answers a rejection in the body, not in the status line — a paused endpoint
    returns 409 with ``{"detail": "Endpoint is paused (max_workers=0)..."}``. Raising a
    bare ``raise_for_status()`` hides exactly the part an operator needs, which is how a
    paused endpoint first looked like a generic 500.
    """
    return EndpointRejected(
        f"RunPod endpoint {endpoint_id} rejected the {action} "
        f"(HTTP {resp.status_code}): {_rejection_hint(resp) or resp.reason_phrase}"
    )


class RunPodJobStatus(str, Enum):
    IN_QUEUE = "IN_QUEUE"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


@dataclass
class RunPodEndpoint:
    """Represents a deployed RunPod serverless endpoint."""

    id: str
    name: str
    gpu_type: str = "UNKNOWN"
    workers_min: int = 0
    workers_max: int = 1
    idle_timeout: int = 5


@dataclass
class RunPodJob:
    """Represents a submitted RunPod job."""

    id: str
    endpoint_id: str
    status: RunPodJobStatus = RunPodJobStatus.IN_QUEUE
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    execution_time_ms: Optional[int] = None


# ---------------------------------------------------------------------------
# RunPod Client
# ---------------------------------------------------------------------------


class RunPodClient:
    """
    Async client for RunPod Serverless API.

    Manages endpoints, submits ComfyUI workflows, and polls for results.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("RUNPOD_API_KEY", "")
        self._http: Optional[httpx.AsyncClient] = None
        # Endpoint cache — endpoint_id -> RunPodEndpoint
        self._endpoints: Dict[str, RunPodEndpoint] = {}
        # Active jobs — job_id -> RunPodJob
        self._active_jobs: Dict[str, RunPodJob] = {}
        # Explicitly listed endpoints (RUNPOD_ENDPOINT_IDS) are the failover
        # set, in priority order. Family endpoints are deliberately NOT added
        # here: a MiniMax-H3 job must never fail over to the LTX-2.3 worker.
        configured_endpoints = _parse_endpoint_ids(os.getenv("RUNPOD_ENDPOINT_IDS", ""))
        explicit_default = os.getenv("RUNPOD_ENDPOINT_ID", "").strip()
        if explicit_default and explicit_default not in configured_endpoints:
            configured_endpoints.insert(0, explicit_default)

        self.endpoint_ids: List[str] = configured_endpoints
        # Default endpoint: explicit env var, else the first explicitly listed
        # endpoint, else the platform preference order (H3 -> LTX-2.3 -> i2i).
        # The family variables live in their own env vars, so a missing generic
        # RUNPOD_ENDPOINT_ID used to make has_endpoint() report "no cloud
        # compute" while three endpoints were configured, and every cloud
        # submission died with a 503.
        self.default_endpoint_id: Optional[str] = (
            explicit_default
            or (configured_endpoints[0] if configured_endpoints else None)
            or default_endpoint_id()
        )

    @property
    def http(self) -> httpx.AsyncClient:
        """Lazy-init async HTTP client."""
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(60.0, connect=10.0),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._http

    def is_available(self) -> bool:
        """Check if RunPod is configured (API key present)."""
        return bool(self.api_key and len(self.api_key) > 10)

    def has_endpoint(self) -> bool:
        """Check if at least one endpoint is configured."""
        return bool(self.default_endpoint_id or self.endpoint_ids or self._endpoints)

    def _candidate_endpoint_ids(
        self,
        endpoint_id: Optional[str] = None,
    ) -> List[str]:
        """Return endpoint candidates ordered by preference with duplicates removed."""
        if endpoint_id:
            return [endpoint_id]

        candidates: List[str] = []
        for candidate in [
            self.default_endpoint_id,
            *self.endpoint_ids,
            *self._endpoints.keys(),
        ]:
            if candidate and candidate not in candidates:
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _health_count(health: Dict[str, Any], key: str) -> int:
        """Read a health counter from either the top-level or nested workers payload."""
        workers = (
            health.get("workers") if isinstance(health.get("workers"), dict) else {}
        )
        value = workers.get(key, health.get(key, 0))
        return int(value or 0)

    @staticmethod
    def _is_endpoint_healthy(health: Dict[str, Any]) -> bool:
        """Check whether an endpoint is suitable for new submissions."""
        if not health or health.get("status") in {
            "error",
            "no_endpoint",
            "unavailable",
        }:
            return False
        if health.get("error"):
            return False
        if RunPodClient._health_count(health, "unhealthy") > 0:
            return False
        if RunPodClient._health_count(health, "throttled") > 0:
            return False
        return any(
            RunPodClient._health_count(health, key) > 0
            for key in ("ready", "idle", "running", "initializing")
        )

    async def select_submit_endpoint(
        self,
        endpoint_id: Optional[str] = None,
    ) -> str:
        """Select the best endpoint for a new submission, preferring healthy candidates."""
        candidates = self._candidate_endpoint_ids(endpoint_id)
        if not candidates:
            raise RuntimeError("No RunPod endpoint configured. Deploy one first.")

        if endpoint_id or len(candidates) == 1:
            return candidates[0]

        fallback_endpoint = candidates[0]
        failed_health_checks: Dict[str, Dict[str, Any]] = {}

        for candidate in candidates:
            health = await self.get_endpoint_health(candidate)
            if self._is_endpoint_healthy(health):
                if candidate != self.default_endpoint_id:
                    logger.warning(
                        "☁️ Switching RunPod default endpoint from %s to healthy endpoint %s",
                        self.default_endpoint_id,
                        candidate,
                    )
                    self.default_endpoint_id = candidate
                    if candidate not in self.endpoint_ids:
                        self.endpoint_ids.append(candidate)
                return candidate
            failed_health_checks[candidate] = health

        logger.warning(
            "☁️ No healthy RunPod endpoint found among %s; falling back to %s (health=%s)",
            candidates,
            fallback_endpoint,
            failed_health_checks,
        )
        return fallback_endpoint

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    async def get_account_info(self) -> Dict[str, Any]:
        """Get RunPod account info (balance, spend, etc.)."""
        query = "{ myself { id email clientBalance spendLimit currentSpendPerHr } }"
        resp = await self.http.post(RUNPOD_GRAPHQL, json={"query": query})
        resp.raise_for_status()
        data = resp.json()
        if "errors" in data:
            raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
        return data.get("data", {}).get("myself", {})

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    async def list_endpoints(self) -> List[Dict[str, Any]]:
        """List all serverless endpoints on the account."""
        query = """
        {
            myself {
                endpoints {
                    id
                    name
                    gpuIds
                    idleTimeout
                    workersMin
                    workersMax
                    templateId
                }
            }
        }
        """
        resp = await self.http.post(RUNPOD_GRAPHQL, json={"query": query})
        resp.raise_for_status()
        data = resp.json()
        if "errors" in data:
            raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
        endpoints = data.get("data", {}).get("myself", {}).get("endpoints", [])

        # Cache endpoints
        for ep in endpoints:
            self._endpoints[ep["id"]] = RunPodEndpoint(
                id=ep["id"],
                name=ep.get("name", ""),
                gpu_type=ep.get("gpuIds", "UNKNOWN"),
                workers_min=ep.get("workersMin", 0),
                workers_max=ep.get("workersMax", 1),
                idle_timeout=ep.get("idleTimeout", 5),
            )

        # Auto-set default if not set
        if not self.default_endpoint_id and endpoints:
            self.default_endpoint_id = endpoints[0]["id"]
            debug_log(f"Auto-selected default endpoint: {self.default_endpoint_id}")

        for ep in endpoints:
            endpoint_id = ep["id"]
            if endpoint_id not in self.endpoint_ids:
                self.endpoint_ids.append(endpoint_id)

        return endpoints

    # ------------------------------------------------------------------
    # Job Submission
    # ------------------------------------------------------------------

    async def submit_workflow(
        self,
        workflow: Dict[str, Any],
        endpoint_id: Optional[str] = None,
        webhook_url: Optional[str] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        policy: Optional[Dict[str, Any]] = None,
    ) -> RunPodJob:
        """
        Submit a ComfyUI workflow to RunPod serverless.

        Args:
            workflow: ComfyUI API-format workflow JSON
            endpoint_id: Specific endpoint (or uses default)
            webhook_url: Optional webhook for completion callback
            extra_input: Additional input fields (e.g. images as base64)
            policy: Optional RunPod job policy override.

        Returns:
            RunPodJob with the job ID
        """
        ep_id = await self.select_submit_endpoint(endpoint_id)

        payload: Dict[str, Any] = {
            "input": {
                "workflow": workflow,
                **(extra_input or {}),
            }
        }
        if webhook_url:
            payload["webhook"] = webhook_url
        resolved_policy = policy if policy is not None else get_runpod_job_policy(ep_id)
        if resolved_policy:
            payload["policy"] = resolved_policy
            debug_log(f"Using RunPod policy for {ep_id}: {resolved_policy}")

        payload = await asyncio.to_thread(enforce_runpod_payload_limit, payload)

        url = f"{RUNPOD_API_BASE}/{ep_id}/run"
        debug_log(f"Submitting workflow to {url}")

        resp = await self.http.post(url, json=payload)
        if resp.is_error:
            raise _endpoint_rejection(resp, ep_id, "submission")
        data = resp.json()

        job = RunPodJob(
            id=data.get("id", ""),
            endpoint_id=ep_id,
            status=RunPodJobStatus(data.get("status", "IN_QUEUE")),
        )
        self._active_jobs[job.id] = job
        debug_log(f"Job submitted: {job.id} status={job.status}")
        return job

    async def submit_workflow_sync(
        self,
        workflow: Dict[str, Any],
        endpoint_id: Optional[str] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        policy: Optional[Dict[str, Any]] = None,
        timeout: int = 600,
    ) -> RunPodJob:
        """
        Submit workflow and wait for completion (blocking).
        Use /runsync endpoint for shorter jobs (< 30s expected).
        Falls back to polling for longer jobs.

        Args:
            workflow: ComfyUI API-format workflow
            endpoint_id: Specific endpoint
            extra_input: Additional input
            policy: Optional RunPod job policy override.
            timeout: Max wait time in seconds

        Returns:
            RunPodJob with output
        """
        ep_id = await self.select_submit_endpoint(endpoint_id)

        payload: Dict[str, Any] = {
            "input": {
                "workflow": workflow,
                **(extra_input or {}),
            }
        }
        resolved_policy = policy if policy is not None else get_runpod_job_policy(ep_id)
        if resolved_policy:
            payload["policy"] = resolved_policy

        payload = await asyncio.to_thread(enforce_runpod_payload_limit, payload)

        url = f"{RUNPOD_API_BASE}/{ep_id}/runsync"
        debug_log(f"Submitting sync workflow to {url} (timeout={timeout}s)")

        resp = await self.http.post(url, json=payload, timeout=timeout)
        if resp.is_error:
            raise _endpoint_rejection(resp, ep_id, "sync submission")
        data = resp.json()

        status = data.get("status", "IN_QUEUE")
        job = RunPodJob(
            id=data.get("id", ""),
            endpoint_id=ep_id,
            status=RunPodJobStatus(status),
            output=data.get("output"),
            execution_time_ms=data.get("executionTime"),
        )

        # If still in queue/progress, fall back to polling
        if status not in ("COMPLETED", "FAILED"):
            debug_log(f"Sync request returned {status}, switching to polling")
            return await self.poll_job(job.id, ep_id, timeout=timeout)

        self._active_jobs[job.id] = job
        return job

    # ------------------------------------------------------------------
    # Job Status & Polling
    # ------------------------------------------------------------------

    async def get_job_status(
        self,
        job_id: str,
        endpoint_id: Optional[str] = None,
    ) -> RunPodJob:
        """Get current status of a RunPod job."""
        ep_id = endpoint_id or self.default_endpoint_id
        if not ep_id:
            raise RuntimeError("No endpoint configured.")

        url = f"{RUNPOD_API_BASE}/{ep_id}/status/{job_id}"
        resp = await self.http.get(url)
        resp.raise_for_status()
        data = resp.json()

        raw_status = data.get("status") or "IN_QUEUE"
        try:
            status = RunPodJobStatus(raw_status)
        except ValueError:
            debug_log(
                f"Unknown RunPod status '{raw_status}' for {job_id}, treating as FAILED"
            )
            status = RunPodJobStatus.FAILED
        job = self._active_jobs.get(job_id, RunPodJob(id=job_id, endpoint_id=ep_id))
        job.status = status
        job.output = data.get("output")
        job.execution_time_ms = data.get("executionTime")

        if status == RunPodJobStatus.FAILED:
            job.error = data.get("error", "Unknown error")
        if status in (RunPodJobStatus.COMPLETED, RunPodJobStatus.FAILED):
            job.completed_at = time.time()

        self._active_jobs[job_id] = job
        return job

    async def poll_job(
        self,
        job_id: str,
        endpoint_id: Optional[str] = None,
        interval: float = 3.0,
        timeout: int = 600,
    ) -> RunPodJob:
        """
        Poll a job until completion or timeout.

        Args:
            job_id: RunPod job ID
            endpoint_id: Endpoint that owns the job
            interval: Seconds between polls
            timeout: Max wait time

        Returns:
            RunPodJob with final status
        """
        start = time.time()
        while (time.time() - start) < timeout:
            job = await self.get_job_status(job_id, endpoint_id)
            debug_log(
                f"Poll {job_id}: status={job.status} elapsed={time.time() - start:.0f}s"
            )

            if job.status in (
                RunPodJobStatus.COMPLETED,
                RunPodJobStatus.FAILED,
                RunPodJobStatus.CANCELLED,
                RunPodJobStatus.TIMED_OUT,
            ):
                return job

            await asyncio.sleep(interval)

        # Timeout
        job = self._active_jobs.get(
            job_id, RunPodJob(id=job_id, endpoint_id=endpoint_id or "")
        )
        job.status = RunPodJobStatus.TIMED_OUT
        job.error = f"Polling timed out after {timeout}s"
        return job

    async def cancel_job(
        self,
        job_id: str,
        endpoint_id: Optional[str] = None,
    ) -> bool:
        """Cancel a running/queued job."""
        ep_id = endpoint_id or self.default_endpoint_id
        if not ep_id:
            return False

        url = f"{RUNPOD_API_BASE}/{ep_id}/cancel/{job_id}"
        try:
            resp = await self.http.post(url)
            resp.raise_for_status()
            debug_log(f"Cancelled job {job_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to cancel job {job_id}: {e}")
            return False

    # ------------------------------------------------------------------
    # Health & Metrics
    # ------------------------------------------------------------------

    async def get_endpoint_health(
        self,
        endpoint_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get health/worker status of an endpoint."""
        ep_id = endpoint_id or self.default_endpoint_id
        if not ep_id:
            return {"status": "no_endpoint"}

        url = f"{RUNPOD_API_BASE}/{ep_id}/health"
        try:
            resp = await self.http.get(url)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    async def close(self):
        """Close the HTTP client."""
        if self._http and not self._http.is_closed:
            await self._http.aclose()
            self._http = None

    def get_active_jobs(self) -> List[RunPodJob]:
        """Get all tracked active jobs."""
        return [
            j
            for j in self._active_jobs.values()
            if j.status in (RunPodJobStatus.IN_QUEUE, RunPodJobStatus.IN_PROGRESS)
        ]

    def get_job_stats(self) -> Dict[str, int]:
        """Get job count by status."""
        stats: Dict[str, int] = {}
        for job in self._active_jobs.values():
            stats[job.status.value] = stats.get(job.status.value, 0) + 1
        return stats


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_client: Optional[RunPodClient] = None


def get_runpod_client() -> RunPodClient:
    """Get or create the global RunPod client singleton."""
    global _client
    if _client is None:
        _client = RunPodClient()
        if _client.is_available():
            logger.info("✅ RunPod client initialized (API key found)")
        else:
            logger.info("⚠️ RunPod client: no API key configured (RUNPOD_API_KEY)")
    return _client

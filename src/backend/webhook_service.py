#!/usr/bin/env python3
"""
Webhook Delivery Service - Async notifications with HMAC signing and retry logic.

Handles:
- Webhook event delivery with HMAC-SHA256 signing
- Exponential backoff retry logic (5 attempts)
- Delivery logging to Supabase
- Integration with job queue events
"""

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

DEBUG_ENABLED = os.getenv("WEBHOOK_DEBUG", "false").lower() == "true"


def debug_log(message: str):
    """Emit debug logs when DEBUG_ENABLED is true."""
    if DEBUG_ENABLED:
        logger.info(f"🐛 [Webhook] {message}")


# Webhook event types
class WebhookEvent:
    """Webhook event type constants."""

    JOB_QUEUED = "job.queued"
    JOB_STARTED = "job.started"
    JOB_COMPLETED = "job.completed"
    JOB_FAILED = "job.failed"

    ALL_EVENTS = [JOB_QUEUED, JOB_STARTED, JOB_COMPLETED, JOB_FAILED]


# Retry configuration (exponential backoff)
RETRY_DELAYS = [
    10,  # Retry 1: 10 seconds
    60,  # Retry 2: 1 minute
    300,  # Retry 3: 5 minutes
    1800,  # Retry 4: 30 minutes
    3600,  # Retry 5: 1 hour
]
MAX_ATTEMPTS = len(RETRY_DELAYS) + 1  # Initial attempt + retries

# HTTP timeout for webhook delivery
DELIVERY_TIMEOUT = 10.0  # seconds

# Webhook target safety rules (issue #472).
WEBHOOK_ALLOWED_SCHEMES = frozenset({"http", "https"})
# Well-known local/mDNS names rejected before DNS; subdomains of *.localhost
# and *.local are rejected by suffix, including trailing-dot FQDNs.
WEBHOOK_LOCAL_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "local",
    }
)
WEBHOOK_LOCAL_HOSTNAME_SUFFIXES = (".localhost", ".local")
WEBHOOK_DNS_TIMEOUT = 5.0  # seconds


def _has_unsafe_url_chars(value: str) -> bool:
    """Return True when a URL contains whitespace or control characters."""
    return any(
        ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value
    )


def _is_public_ip(
    ip: Union[ipaddress.IPv4Address, ipaddress.IPv6Address],
) -> bool:
    """Return True only for globally routable unicast IP addresses.

    Rejects private, loopback, link-local, multicast, unspecified, reserved and
    non-global (shared, documentation, benchmarking, ...) addresses for IPv4
    and IPv6. IPv6 site-local (fec0::/10) and IPv4-mapped IPv6
    (::ffff:a.b.c.d) are also rejected; the mapped address is classified by
    its embedded IPv4 address. ``ipaddress.is_global`` alone is not enough:
    multicast (e.g. 224.0.0.1, ff02::1) reports ``is_global == True`` and is
    rejected explicitly.
    """
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_ip(ip.ipv4_mapped)
        if ip.is_site_local:
            return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
        or not ip.is_global
    )


def validate_webhook_url(url: str) -> str:
    """Validate a webhook target URL without performing DNS resolution.

    Rejects non-http(s) schemes, missing hostnames, whitespace/control
    characters, invalid ports (including explicit empty ports and port 0),
    local hostnames (``localhost``, ``*.localhost``, ``*.local``,
    ``localhost.localdomain``, ``ip6-localhost``, ``ip6-loopback``, ``local``)
    and literal non-public IP addresses (see ``_is_public_ip``), including
    bracketed IPv6 and IPv4-mapped IPv6 literals.

    Hostnames that pass this syntax/IP check are resolved again at delivery
    time by ``check_webhook_delivery_target`` because they can resolve to a
    non-public address or be rebound between creation and delivery.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("Webhook URL must be a non-empty string")
    if _has_unsafe_url_chars(url):
        raise ValueError(
            "Webhook URL must not contain whitespace or control characters"
        )
    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ValueError("Webhook URL is malformed") from None
    if scheme not in WEBHOOK_ALLOWED_SCHEMES:
        raise ValueError("Webhook URL must use http:// or https://")
    if not hostname:
        raise ValueError("Webhook URL must include a hostname")
    authority = parsed.netloc.rsplit("@", 1)[-1]
    if (port is None and authority.endswith(":")) or (
        port is not None and not (1 <= port <= 65535)
    ):
        raise ValueError("Webhook URL has an invalid port")
    host = hostname.rstrip(".").lower()
    if not host:
        raise ValueError("Webhook URL must include a hostname")
    if host in WEBHOOK_LOCAL_HOSTNAMES or host.endswith(
        WEBHOOK_LOCAL_HOSTNAME_SUFFIXES
    ):
        raise ValueError(f"Webhook URL host {host!r} is local and not allowed")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and not _is_public_ip(ip):
        raise ValueError(f"Webhook URL host {host!r} is not a public address")
    return url


def redact_webhook_url_for_log(url: Any) -> str:
    """Return scheme://host[:port] for logs, dropping userinfo/path/query."""
    try:
        parsed = urlsplit(str(url or ""))
        host = parsed.hostname
        if not host:
            return "<invalid-url>"
        if ":" in host:
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        return f"{parsed.scheme or '?'}://{host}" + (f":{port}" if port else "")
    except Exception:
        return "<invalid-url>"


def _redact_exception_text(exc: Exception, url: str) -> str:
    """Remove a full webhook URL (which may carry tokens) from error text."""
    text = str(exc)
    if url:
        text = text.replace(url, redact_webhook_url_for_log(url))
    return text


async def check_webhook_delivery_target(url: str) -> Optional[str]:
    """Return None when a webhook URL is safe to POST to, else a block reason.

    Re-runs the syntax/literal-IP checks and resolves the hostname with
    ``socket.getaddrinfo`` in a worker thread. If ANY resolved address is not
    globally routable, DNS resolution fails, times out, or returns no usable
    address, the target is blocked (fail closed). This helper never raises for
    invalid targets or DNS failures; callers must treat a non-None reason as a
    failed delivery.

    Residual DNS-rebinding window: this check runs immediately before the HTTP
    request, but httpx resolves the hostname again when connecting. Pinning the
    connection to the checked address is intentionally out of scope (#472).
    """
    try:
        validate_webhook_url(url)
        parsed = urlsplit(url)
        host = (parsed.hostname or "").rstrip(".").lower()
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        return str(exc)

    try:
        infos = await asyncio.wait_for(
            asyncio.to_thread(socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM),
            timeout=WEBHOOK_DNS_TIMEOUT,
        )
    except Exception as exc:
        return f"DNS resolution failed for host {host!r}: {exc}"
    if not infos:
        return f"DNS resolution returned no addresses for host {host!r}"

    try:
        for info in infos:
            address = info[4][0]
            if "%" in address:
                address = address.split("%", 1)[0]
            ip = ipaddress.ip_address(address)
            if not _is_public_ip(ip):
                return f"host {host!r} resolves to non-public address {ip}"
    except Exception:
        return f"DNS resolution returned an invalid address for host {host!r}"
    return None


class WebhookPayload:
    """Represents a webhook payload to be delivered."""

    def __init__(
        self,
        event_type: str,
        data: Dict[str, Any],
        event_id: Optional[str] = None,
    ):
        self.event_type = event_type
        self.event_id = event_id or str(uuid.uuid4())
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.data = data

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "event": self.event_type,
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"))


class WebhookService:
    """
    Manages webhook delivery with HMAC signing and retry logic.

    Features:
    - HMAC-SHA256 signature verification
    - Exponential backoff retry (5 attempts)
    - Async delivery with logging
    - Supabase integration for persistence
    """

    def __init__(
        self,
        supabase_url: Optional[str] = None,
        supabase_key: Optional[str] = None,
    ):
        """
        Initialize webhook service.

        Args:
            supabase_url: Supabase project URL
            supabase_key: Supabase service key
        """
        self.supabase_url = (supabase_url or os.getenv("SUPABASE_URL", "")).rstrip("/")
        self.supabase_key = supabase_key or os.getenv("SUPABASE_SERVICE_KEY")

        # Background retry task
        self._retry_task: Optional[asyncio.Task] = None
        self._running = False

        # In-memory cache of active webhooks (refreshed periodically)
        self._webhook_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._cache_expires_at: float = 0

        logger.info("🪝 WebhookService initialized")

    def _supabase_headers(self) -> Dict[str, str]:
        """Headers for Supabase requests."""
        if not self.supabase_key:
            return {}
        return {
            "apikey": self.supabase_key,
            "Authorization": f"Bearer {self.supabase_key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }

    @staticmethod
    def generate_signature(payload: str, secret: str) -> str:
        """
        Generate HMAC-SHA256 signature for webhook payload.

        Args:
            payload: JSON string payload
            secret: Webhook secret key

        Returns:
            Hex-encoded signature prefixed with 'sha256='
        """
        signature = hmac.new(
            secret.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"sha256={signature}"

    @staticmethod
    def verify_signature(payload: str, signature: str, secret: str) -> bool:
        """
        Verify HMAC-SHA256 signature.

        Args:
            payload: JSON string payload
            signature: Received signature (with 'sha256=' prefix)
            secret: Webhook secret key

        Returns:
            True if signature is valid
        """
        expected = WebhookService.generate_signature(payload, secret)
        return hmac.compare_digest(expected, signature)

    async def get_webhooks_for_user(
        self, user_id: str, event_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get enabled webhooks for a user, optionally filtered by event type.

        Args:
            user_id: User UUID
            event_type: Optional event type to filter by

        Returns:
            List of webhook configurations
        """
        if not self.supabase_url or not self.supabase_key:
            debug_log("Supabase not configured, returning empty webhooks")
            return []

        try:
            async with httpx.AsyncClient() as client:
                # Query enabled webhooks for user
                url = f"{self.supabase_url}/rest/v1/webhooks"
                params = {
                    "user_id": f"eq.{user_id}",
                    "enabled": "eq.true",
                    "select": "id,name,url,secret,events,headers",
                }

                resp = await client.get(
                    url,
                    headers=self._supabase_headers(),
                    params=params,
                    timeout=5.0,
                )

                if resp.status_code != 200:
                    logger.warning(f"Failed to fetch webhooks: {resp.status_code}")
                    return []

                webhooks = resp.json()

                # Filter by event type if specified
                if event_type:
                    webhooks = [
                        w for w in webhooks if event_type in (w.get("events") or [])
                    ]

                debug_log(f"Found {len(webhooks)} webhooks for user {user_id}")
                return webhooks

        except Exception as e:
            logger.error(f"Error fetching webhooks: {e}")
            return []

    async def deliver_webhook(
        self,
        webhook: Dict[str, Any],
        payload: WebhookPayload,
        delivery_id: Optional[str] = None,
        attempt: int = 1,
    ) -> Dict[str, Any]:
        """
        Deliver a webhook with HMAC signing.

        The target URL is SSRF-checked (syntax, literal IP, local names) and its
        hostname resolved before every attempt; non-public resolutions and DNS
        failures return a failed delivery result without sending a request.
        Redirects are not followed, so a validated target cannot bounce to an
        internal address. Failures are logged and returned (never raised) so
        triggers and retries stay non-fatal.

        Args:
            webhook: Webhook configuration
            payload: Payload to deliver
            delivery_id: Optional existing delivery ID (for retries)
            attempt: Current attempt number (1-based)

        Returns:
            Delivery result dict with status, response_status, etc.
        """
        webhook_id = webhook["id"]
        url = webhook["url"]
        secret = webhook["secret"]
        custom_headers = webhook.get("headers") or {}
        log_url = redact_webhook_url_for_log(url)

        result = {
            "webhook_id": webhook_id,
            "event_type": payload.event_type,
            "event_id": payload.event_id,
            "attempt": attempt,
            "status": "pending",
            "response_status": None,
            "response_body": None,
            "response_time_ms": None,
            "error_message": None,
        }

        start_time = time.time()

        # Validate before signing/sending: covers pre-existing rows, retries
        # and test_webhook because they all deliver through this method. A
        # blocked target or DNS failure is a logged failed delivery, never an
        # exception to the trigger caller.
        block_reason = await check_webhook_delivery_target(url)
        if block_reason is not None:
            result["response_time_ms"] = int((time.time() - start_time) * 1000)
            result["status"] = "failed"
            result["error_message"] = f"Blocked webhook delivery: {block_reason}"
            logger.warning(
                f"🚫 Webhook delivery blocked: {webhook_id} -> {log_url}: {block_reason}"
            )
            await self._log_delivery(
                webhook_id=webhook_id,
                delivery_id=delivery_id,
                payload=payload,
                result=result,
                attempt=attempt,
            )
            return result

        # Generate JSON payload
        payload_json = payload.to_json()
        signature = self.generate_signature(payload_json, secret)

        # Prepare headers
        headers = {
            "Content-Type": "application/json",
            "X-Webhook-Signature": signature,
            "X-Webhook-Event": payload.event_type,
            "X-Webhook-Id": payload.event_id,
            "X-Webhook-Timestamp": payload.timestamp,
            "User-Agent": "Oelala-Webhook/1.0",
            **custom_headers,
        }

        try:
            # httpx defaults to follow_redirects=False; pin it explicitly so a
            # redirect can never retarget the validated URL to an internal host.
            async with httpx.AsyncClient(follow_redirects=False) as client:
                resp = await client.post(
                    url,
                    content=payload_json,
                    headers=headers,
                    timeout=DELIVERY_TIMEOUT,
                )

                result["response_time_ms"] = int((time.time() - start_time) * 1000)
                result["response_status"] = resp.status_code

                # Truncate response body
                body = resp.text[:1000] if resp.text else None
                result["response_body"] = body

                # Check success (2xx status codes)
                if 200 <= resp.status_code < 300:
                    result["status"] = "success"
                    logger.info(
                        f"✅ Webhook delivered: {webhook_id} -> {log_url} "
                        f"(status={resp.status_code}, time={result['response_time_ms']}ms)"
                    )
                else:
                    result["status"] = "failed"
                    result["error_message"] = f"HTTP {resp.status_code}: {body}"
                    logger.warning(
                        f"⚠️ Webhook delivery failed: {webhook_id} -> {log_url} "
                        f"(status={resp.status_code})"
                    )

        except httpx.TimeoutException:
            result["response_time_ms"] = int((time.time() - start_time) * 1000)
            result["status"] = "failed"
            result["error_message"] = f"Timeout after {DELIVERY_TIMEOUT}s"
            logger.warning(f"⏱️ Webhook timeout: {webhook_id} -> {log_url}")

        except httpx.RequestError as e:
            result["response_time_ms"] = int((time.time() - start_time) * 1000)
            result["status"] = "failed"
            error_text = _redact_exception_text(e, url)
            result["error_message"] = f"Connection error: {error_text}"
            logger.warning(
                f"🔌 Webhook connection error: {webhook_id} -> {log_url}: {error_text}"
            )

        except Exception as e:
            result["response_time_ms"] = int((time.time() - start_time) * 1000)
            result["status"] = "failed"
            error_text = _redact_exception_text(e, url)
            result["error_message"] = f"Unexpected error: {error_text}"
            logger.error(f"❌ Webhook error: {webhook_id} -> {log_url}: {error_text}")

        # Log delivery to database
        await self._log_delivery(
            webhook_id=webhook_id,
            delivery_id=delivery_id,
            payload=payload,
            result=result,
            attempt=attempt,
        )

        return result

    async def _log_delivery(
        self,
        webhook_id: str,
        delivery_id: Optional[str],
        payload: WebhookPayload,
        result: Dict[str, Any],
        attempt: int,
    ):
        """Log delivery attempt to database."""
        if not self.supabase_url or not self.supabase_key:
            debug_log("Supabase not configured, skipping delivery log")
            return

        try:
            async with httpx.AsyncClient() as client:
                if delivery_id:
                    # Update existing delivery record
                    url = f"{self.supabase_url}/rest/v1/webhook_deliveries"
                    params = {"id": f"eq.{delivery_id}"}

                    update_data = {
                        "status": result["status"],
                        "attempt_count": attempt,
                        "response_status": result["response_status"],
                        "response_body": result["response_body"],
                        "response_time_ms": result["response_time_ms"],
                        "error_message": result["error_message"],
                    }

                    if result["status"] == "success":
                        update_data["delivered_at"] = datetime.now(
                            timezone.utc
                        ).isoformat()
                        update_data["next_retry_at"] = None
                    elif result["status"] == "failed" and attempt < MAX_ATTEMPTS:
                        # Schedule retry
                        delay = RETRY_DELAYS[attempt - 1]
                        next_retry = datetime.now(timezone.utc) + timedelta(
                            seconds=delay
                        )
                        update_data["status"] = "retrying"
                        update_data["next_retry_at"] = next_retry.isoformat()

                    resp = await client.patch(
                        url,
                        headers=self._supabase_headers(),
                        params=params,
                        json=update_data,
                        timeout=5.0,
                    )

                    if resp.status_code != 200:
                        logger.warning(f"Failed to update delivery: {resp.status_code}")

                else:
                    # Create new delivery record
                    url = f"{self.supabase_url}/rest/v1/webhook_deliveries"

                    insert_data = {
                        "webhook_id": webhook_id,
                        "event_type": payload.event_type,
                        "event_id": payload.event_id,
                        "payload": payload.to_dict(),
                        "status": result["status"],
                        "attempt_count": attempt,
                        "max_attempts": MAX_ATTEMPTS,
                        "response_status": result["response_status"],
                        "response_body": result["response_body"],
                        "response_time_ms": result["response_time_ms"],
                        "error_message": result["error_message"],
                    }

                    if result["status"] == "success":
                        insert_data["delivered_at"] = datetime.now(
                            timezone.utc
                        ).isoformat()
                    elif result["status"] == "failed" and attempt < MAX_ATTEMPTS:
                        # Schedule retry
                        delay = RETRY_DELAYS[attempt - 1]
                        next_retry = datetime.now(timezone.utc) + timedelta(
                            seconds=delay
                        )
                        insert_data["status"] = "retrying"
                        insert_data["next_retry_at"] = next_retry.isoformat()

                    resp = await client.post(
                        url,
                        headers=self._supabase_headers(),
                        json=insert_data,
                        timeout=5.0,
                    )

                    if resp.status_code not in (200, 201):
                        logger.warning(f"Failed to create delivery: {resp.status_code}")

        except Exception as e:
            logger.error(f"Error logging delivery: {e}")

    async def dispatch_event(
        self,
        user_id: str,
        event_type: str,
        data: Dict[str, Any],
    ):
        """
        Dispatch an event to all relevant webhooks for a user.

        This is the main entry point for triggering webhooks.

        Args:
            user_id: User UUID
            event_type: Event type (job.queued, job.completed, etc.)
            data: Event data payload
        """
        debug_log(f"Dispatching {event_type} for user {user_id}")

        # Get webhooks for this user and event type
        webhooks = await self.get_webhooks_for_user(user_id, event_type)

        if not webhooks:
            debug_log(f"No webhooks configured for {event_type}")
            return

        # Create payload
        payload = WebhookPayload(event_type=event_type, data=data)

        # Deliver to all webhooks concurrently
        tasks = [self.deliver_webhook(webhook, payload) for webhook in webhooks]

        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            success_count = sum(
                1
                for r in results
                if isinstance(r, dict) and r.get("status") == "success"
            )
            logger.info(
                f"🪝 Dispatched {event_type} to {len(webhooks)} webhooks "
                f"({success_count} successful)"
            )

    async def process_pending_retries(self):
        """
        Process pending webhook retries.
        Called periodically by the background task.
        """
        if not self.supabase_url or not self.supabase_key:
            return

        try:
            async with httpx.AsyncClient() as client:
                # Get deliveries ready for retry
                now = datetime.now(timezone.utc).isoformat()
                url = f"{self.supabase_url}/rest/v1/webhook_deliveries"
                params = {
                    "status": "eq.retrying",
                    "next_retry_at": f"lte.{now}",
                    "select": "id,webhook_id,event_type,payload,attempt_count",
                    "limit": "10",
                }

                resp = await client.get(
                    url,
                    headers=self._supabase_headers(),
                    params=params,
                    timeout=5.0,
                )

                if resp.status_code != 200:
                    logger.warning(
                        f"Failed to fetch pending retries: {resp.status_code}"
                    )
                    return

                deliveries = resp.json()

                if not deliveries:
                    debug_log("No pending retries")
                    return

                logger.info(f"🔄 Processing {len(deliveries)} pending retries")

                for delivery in deliveries:
                    await self._process_single_retry(client, delivery)

        except Exception as e:
            logger.error(f"Error processing retries: {e}")

    async def _process_single_retry(
        self,
        client: httpx.AsyncClient,
        delivery: Dict[str, Any],
    ):
        """Process a single retry delivery."""
        try:
            delivery_id = delivery["id"]
            webhook_id = delivery["webhook_id"]
            attempt = delivery["attempt_count"] + 1

            # Fetch webhook config
            url = f"{self.supabase_url}/rest/v1/webhooks"
            params = {
                "id": f"eq.{webhook_id}",
                "enabled": "eq.true",
                "select": "id,url,secret,headers",
            }

            resp = await client.get(
                url,
                headers=self._supabase_headers(),
                params=params,
                timeout=5.0,
            )

            if resp.status_code != 200:
                logger.warning(f"Failed to fetch webhook for retry: {resp.status_code}")
                return

            webhooks = resp.json()
            if not webhooks:
                # Webhook was disabled or deleted, mark as failed
                await self._mark_delivery_failed(
                    client, delivery_id, "Webhook disabled"
                )
                return

            webhook = webhooks[0]

            # Recreate payload from stored data
            stored_payload = delivery["payload"]
            payload = WebhookPayload(
                event_type=stored_payload["event"],
                data=stored_payload["data"],
                event_id=stored_payload["event_id"],
            )

            # Attempt delivery; deliver_webhook re-validates the target so a
            # retry of a pre-existing row cannot bypass the SSRF/DNS check.
            await self.deliver_webhook(
                webhook=webhook,
                payload=payload,
                delivery_id=delivery_id,
                attempt=attempt,
            )

        except Exception as e:
            logger.error(f"Error processing retry {delivery.get('id')}: {e}")

    async def _mark_delivery_failed(
        self,
        client: httpx.AsyncClient,
        delivery_id: str,
        error: str,
    ):
        """Mark a delivery as permanently failed."""
        try:
            url = f"{self.supabase_url}/rest/v1/webhook_deliveries"
            params = {"id": f"eq.{delivery_id}"}

            await client.patch(
                url,
                headers=self._supabase_headers(),
                params=params,
                json={
                    "status": "failed",
                    "error_message": error,
                    "next_retry_at": None,
                },
                timeout=5.0,
            )

        except Exception as e:
            logger.error(f"Error marking delivery failed: {e}")

    async def start_retry_worker(self, interval: float = 30.0):
        """
        Start background worker for processing retries.

        Args:
            interval: Check interval in seconds (default 30s)
        """
        if self._running:
            logger.warning("Retry worker already running")
            return

        self._running = True
        logger.info(f"🔄 Starting webhook retry worker (interval: {interval}s)")

        async def worker_loop():
            while self._running:
                try:
                    await self.process_pending_retries()
                except Exception as e:
                    logger.error(f"Error in retry worker: {e}")
                await asyncio.sleep(interval)

        self._retry_task = asyncio.create_task(worker_loop())

    async def stop_retry_worker(self):
        """Stop background retry worker."""
        self._running = False
        if self._retry_task:
            self._retry_task.cancel()
            try:
                await self._retry_task
            except asyncio.CancelledError:
                debug_log("Retry worker cancellation acknowledged")
            self._retry_task = None
        logger.info("🛑 Stopped webhook retry worker")


# Global webhook service instance
webhook_service = WebhookService()


# ==============================================================================
# Helper functions for job event integration
# ==============================================================================


async def trigger_job_queued(
    user_id: str,
    job_id: str,
    job_type: str,
    queue_position: int,
    total_pending: int,
    eta_seconds: Optional[int] = None,
):
    """Trigger job.queued webhook event."""
    data = {
        "job_id": job_id,
        "job_type": job_type,
        "queue_position": queue_position,
        "total_pending": total_pending,
    }
    if eta_seconds is not None:
        data["eta_seconds"] = eta_seconds

    await webhook_service.dispatch_event(
        user_id=user_id,
        event_type=WebhookEvent.JOB_QUEUED,
        data=data,
    )


async def trigger_job_started(
    user_id: str,
    job_id: str,
    job_type: str,
):
    """Trigger job.started webhook event."""
    await webhook_service.dispatch_event(
        user_id=user_id,
        event_type=WebhookEvent.JOB_STARTED,
        data={
            "job_id": job_id,
            "job_type": job_type,
        },
    )


async def trigger_job_completed(
    user_id: str,
    job_id: str,
    job_type: str,
    output_url: Optional[str] = None,
    processing_time_seconds: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
):
    """Trigger job.completed webhook event."""
    data = {
        "job_id": job_id,
        "job_type": job_type,
    }
    if output_url:
        data["output_url"] = output_url
    if processing_time_seconds is not None:
        data["processing_time_seconds"] = processing_time_seconds
    if metadata:
        data["metadata"] = metadata

    await webhook_service.dispatch_event(
        user_id=user_id,
        event_type=WebhookEvent.JOB_COMPLETED,
        data=data,
    )


async def trigger_job_failed(
    user_id: str,
    job_id: str,
    job_type: str,
    error: str,
):
    """Trigger job.failed webhook event."""
    await webhook_service.dispatch_event(
        user_id=user_id,
        event_type=WebhookEvent.JOB_FAILED,
        data={
            "job_id": job_id,
            "job_type": job_type,
            "error": error,
        },
    )


# Process-local at-most-once guard for job lifecycle webhook emissions.
# Claims are keyed by job and retained while the job stays resolvable; the host
# releases them when its job record/result cache is discarded.
_claimed_job_events: Dict[str, set[str]] = {}


def claim_job_event(job_id: str, event_type: str) -> bool:
    """Claim a ``(job_id, event_type)`` emission slot at most once per process.

    Callers that emit lifecycle events directly (local and cloud/RunPod V2
    jobs) claim first; repeated polls/resolutions or duplicate callers get
    ``False`` and must skip the trigger. Claims are never evicted by count:
    only ``release_job_event_claims`` removes a job's claims once the job is
    no longer resolvable.

    Durability gap: the claim map lives in process memory, so a backend
    restart forgets it. A restored cloud job re-resolved after restart can
    emit its terminal event a second time; durable claims/persisted event
    state are out of scope for issue #466 (separate persistence/migration
    decision).
    """
    job_key = str(job_id)
    event = str(event_type)
    events = _claimed_job_events.setdefault(job_key, set())
    if event in events:
        return False
    events.add(event)
    return True


def release_job_event_claims(job_id: str) -> None:
    """Drop every claimed event for a job that is no longer resolvable."""
    _claimed_job_events.pop(str(job_id), None)

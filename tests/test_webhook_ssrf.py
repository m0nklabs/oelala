"""Tests for SSRF-safe webhook URL validation and delivery checks (issue #472).

No real network or DNS is used: an autouse fixture blocks ``socket.getaddrinfo``
and ``httpx.AsyncClient``; delivery tests install deterministic fakes.
"""

import logging
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import webhook_service  # noqa: E402
from webhooks_api import WebhookCreate, WebhookUpdate  # noqa: E402

# Globally-routable dummy addresses used only as test vectors; DNS and HTTP are mocked.
PUBLIC_IPV4 = "93.184.216.34"
PUBLIC_IPV6 = "2606:4700:4700::1111"
TOKEN = "topsecret-token"
SECRET = "whsec_test_secret_do_not_log"


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Fail loudly if any test reaches real DNS or creates a real HTTP client."""

    def _forbidden_getaddrinfo(*args, **kwargs):
        raise AssertionError(f"unexpected real DNS lookup: {args!r}")

    class _ForbiddenAsyncClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("unexpected real HTTP client creation")

    monkeypatch.setattr(socket, "getaddrinfo", _forbidden_getaddrinfo)
    monkeypatch.setattr(webhook_service.httpx, "AsyncClient", _ForbiddenAsyncClient)


@pytest.fixture
def service(monkeypatch):
    """A WebhookService with no Supabase config and delivery logging mocked."""
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_KEY", raising=False)
    svc = webhook_service.WebhookService(supabase_url="", supabase_key="")
    svc.supabase_url = ""
    svc.supabase_key = None
    svc._log_delivery = AsyncMock()
    return svc


@pytest.fixture
def fake_http(monkeypatch):
    """Patch httpx.AsyncClient with a recording async-context fake."""
    state = SimpleNamespace(
        instances=[], response=SimpleNamespace(status_code=200, text="ok")
    )

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.calls = []
            state.instances.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            return False

        async def post(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return state.response

    monkeypatch.setattr(webhook_service.httpx, "AsyncClient", FakeAsyncClient)
    return state


def _fake_getaddrinfo(monkeypatch, *, answers=(), exc=None):
    """Patch socket.getaddrinfo with fixed answers or a raised exception."""
    calls = []

    def fake(host, port, *args, **kwargs):
        calls.append((host, port, args, kwargs))
        if exc is not None:
            raise exc
        infos = []
        for answer in answers:
            if ":" in answer:
                sockaddr = (answer, port, 0, 0)
                family = socket.AF_INET6
            else:
                sockaddr = (answer, port)
                family = socket.AF_INET
            infos.append((family, socket.SOCK_STREAM, 6, "", sockaddr))
        return infos

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    return calls


def _webhook(url=f"https://webhooks.example.invalid/hook?token={TOKEN}"):
    return {
        "id": "wh_test_1",
        "url": url,
        "secret": SECRET,
        "headers": {},
    }


def _payload():
    return webhook_service.WebhookPayload(
        event_type=webhook_service.WebhookEvent.JOB_COMPLETED,
        data={"job_id": "job-1"},
        event_id="event-1",
    )


# ── Validator unit tests ────────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "https://hooks.example.invalid/webhook",
        "http://hooks.example.invalid/webhook",
        "https://hooks.example.invalid:8443/webhook?token=abc",
        "HTTP://Hooks.Example.Invalid/Webhook",
        f"https://{PUBLIC_IPV4}/webhook",
        f"https://[{PUBLIC_IPV6}]/webhook",
        f"https://[::ffff:{PUBLIC_IPV4}]/webhook",
    ],
)
def test_validate_webhook_url_accepts_public_targets(url):
    assert webhook_service.validate_webhook_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        # localhost and well-known local names (case-insensitive, trailing dot)
        "http://localhost/hook",
        "https://localhost:8443/hook",
        "https://LOCALHOST./hook",
        "http://hooks.localhost/hook",
        "http://hooks.local/hook",
        "http://localhost.localdomain/hook",
        "http://ip6-localhost/hook",
        "http://ip6-loopback/hook",
        "http://local/hook",
        # literal IPv4: loopback, private, link-local, unspecified, multicast, reserved
        "http://127.0.0.1/hook",
        "http://127.0.0.1./hook",
        "http://127.1.2.3/hook",
        "http://10.0.0.1/hook",
        "http://10.255.255.255/hook",
        "http://172.16.0.1/hook",
        "http://172.31.255.255/hook",
        "http://192.168.0.1/hook",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0/hook",
        "http://224.0.0.1/hook",
        "http://240.0.0.1/hook",
        "http://255.255.255.255/hook",
        "http://192.0.2.1/hook",
        "http://198.18.0.1/hook",
        # literal IPv6: loopback, unspecified, ULA, link-local, multicast,
        # documentation, site-local and IPv4-mapped IPv6
        "https://[::1]/hook",
        "https://[::]/hook",
        "https://[fc00::1]/hook",
        "https://[fd12:3456:789a::1]/hook",
        "https://[fe80::1]/hook",
        "https://[ff02::1]/hook",
        "https://[2001:db8::1]/hook",
        "https://[fec0::1]/hook",
        "https://[::ffff:127.0.0.1]/hook",
        "https://[::ffff:10.0.0.1]/hook",
        "https://[::ffff:192.168.1.1]/hook",
        "https://[::ffff:169.254.169.254]/hook",
        # non-http schemes
        "ftp://hooks.example.invalid/hook",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ws://hooks.example.invalid/hook",
        "http+unix://hooks.example.invalid/hook",
        "mailto:user@example.invalid",
        # malformed URLs, bad ports, whitespace and control characters
        "",
        "not-a-url",
        "http://",
        "https:///hook",
        "https://hooks.example.invalid:abc/hook",
        "https://hooks.example.invalid:65536/hook",
        "https://hooks.example.invalid:0/hook",
        "https://hooks.example.invalid:/hook",
        "http://[::1/hook",
        " https://hooks.example.invalid/hook",
        "https://hooks.example.invalid/hook\n",
        "https://hooks.example.invalid/ho ok",
        "https://hooks.example.invalid/\t",
        "https://hooks.example.invalid/\x00",
        "https://hooks.example.invalid/\x7f",
    ],
)
def test_validate_webhook_url_rejects_unsafe_targets(url):
    with pytest.raises(ValueError):
        webhook_service.validate_webhook_url(url)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            f"https://user:pass@hooks.example.invalid:8443/path?token={TOKEN}#frag",
            "https://hooks.example.invalid:8443",
        ),
        ("http://[::1]:7998/x", "http://[::1]:7998"),
        (
            f"https://hooks.example.invalid/hook?token={TOKEN}",
            "https://hooks.example.invalid",
        ),
        ("not a url", "<invalid-url>"),
        ("http://", "<invalid-url>"),
    ],
)
def test_redact_webhook_url_for_log_drops_userinfo_and_path(url, expected):
    assert webhook_service.redact_webhook_url_for_log(url) == expected


# ── Create/update model validation ──────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/hook",
        "http://127.0.0.1/hook",
        "https://10.0.0.1/hook",
        "https://[::1]/hook",
        "https://[::ffff:127.0.0.1]/hook",
        "ftp://hooks.example.invalid/hook",
        "https://hooks.example.invalid:99999/hook",
        "https://hooks.example.invalid:abc/hook",
    ],
)
def test_webhook_create_rejects_unsafe_targets(url):
    with pytest.raises(ValidationError) as exc_info:
        WebhookCreate(name="test", url=url, events=["job.completed"])
    assert "Webhook URL" in str(exc_info.value)


def test_webhook_create_accepts_public_https_and_does_not_resolve_dns():
    url = "https://hooks.example.invalid/hook"
    model = WebhookCreate(name="test", url=url, events=["job.completed"])
    assert model.url == url


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/hook",
        "http://127.0.0.1/hook",
        "https://10.0.0.1/hook",
        "https://[::1]/hook",
        "https://[::ffff:127.0.0.1]/hook",
        "ftp://hooks.example.invalid/hook",
        "https://hooks.example.invalid:99999/hook",
    ],
)
def test_webhook_update_rejects_unsafe_targets(url):
    with pytest.raises(ValidationError) as exc_info:
        WebhookUpdate(url=url)
    assert "Webhook URL" in str(exc_info.value)


def test_webhook_update_accepts_public_https_and_omitted_url():
    url = "https://hooks.example.invalid/hook"
    assert WebhookUpdate(url=None).url is None
    assert WebhookUpdate(url=url).url == url
    assert WebhookUpdate(name="renamed").url is None


def test_non_https_warning_redacts_path_query_and_credentials(caplog):
    caplog.set_level(logging.WARNING, logger="webhooks_api")
    url = f"http://user:pass@hooks.example.invalid/internal-path?token={TOKEN}#frag"
    WebhookCreate(name="test", url=url, events=["job.completed"])

    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "webhooks_api"
    ]
    assert warning_messages == [
        "⚠️ Non-HTTPS webhook URL configured: http://hooks.example.invalid"
    ]
    assert TOKEN not in caplog.text
    assert "user:pass" not in caplog.text
    assert "internal-path" not in caplog.text
    assert "#frag" not in caplog.text


# ── Delivery-time DNS checks ────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answers",
    [
        ["10.1.2.3"],
        ["172.16.9.9"],
        ["192.168.1.20"],
        ["127.0.0.1"],
        ["169.254.169.254"],
        ["0.0.0.0"],
        ["224.0.0.1"],
        [PUBLIC_IPV4, "10.0.0.5"],  # ANY resolved address non-public blocks
        ["::1"],
        ["fe80::1"],
        ["fc00::1"],
        ["::ffff:127.0.0.1"],
        ["::ffff:10.0.0.1"],
    ],
)
async def test_deliver_webhook_blocks_non_public_dns_resolution(
    service, fake_http, monkeypatch, caplog, answers
):
    caplog.set_level(logging.WARNING, logger="webhook_service")
    _fake_getaddrinfo(monkeypatch, answers=answers)
    webhook = _webhook()
    result = await service.deliver_webhook(webhook, _payload())

    assert result["status"] == "failed"
    assert "Blocked webhook delivery" in result["error_message"]
    assert fake_http.instances == []
    service._log_delivery.assert_awaited_once()
    kwargs = service._log_delivery.await_args.kwargs
    assert kwargs["attempt"] == 1
    assert kwargs["result"]["status"] == "failed"
    assert "🚫 Webhook delivery blocked" in caplog.text
    assert TOKEN not in caplog.text
    assert TOKEN not in result["error_message"]
    assert SECRET not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"exc": socket.gaierror("Name or service not known")},
        {"answers": []},
    ],
    ids=["dns-error", "no-addresses"],
)
async def test_deliver_webhook_blocks_dns_failure_and_empty_resolution(
    service, fake_http, monkeypatch, caplog, kwargs
):
    caplog.set_level(logging.WARNING, logger="webhook_service")
    _fake_getaddrinfo(monkeypatch, **kwargs)
    result = await service.deliver_webhook(_webhook(), _payload())

    assert result["status"] == "failed"
    assert "DNS resolution" in result["error_message"]
    assert fake_http.instances == []
    service._log_delivery.assert_awaited_once()
    assert "🚫 Webhook delivery blocked" in caplog.text
    assert TOKEN not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("public_ip", [PUBLIC_IPV4, PUBLIC_IPV6])
async def test_deliver_webhook_delivers_public_resolution(
    service, fake_http, monkeypatch, caplog, public_ip
):
    caplog.set_level(logging.INFO, logger="webhook_service")
    calls = _fake_getaddrinfo(monkeypatch, answers=[public_ip])
    webhook = _webhook()
    payload = _payload()
    result = await service.deliver_webhook(webhook, payload)

    assert result["status"] == "success"
    assert result["response_status"] == 200
    assert calls == [("webhooks.example.invalid", 443, (0, socket.SOCK_STREAM), {})]
    assert len(fake_http.instances) == 1
    client = fake_http.instances[0]
    assert client.kwargs == {"follow_redirects": False}
    assert len(client.calls) == 1
    called_url, post_kwargs = client.calls[0]
    assert called_url == webhook["url"]
    assert post_kwargs["timeout"] == webhook_service.DELIVERY_TIMEOUT
    assert post_kwargs["headers"]["X-Webhook-Event"] == payload.event_type
    assert post_kwargs["headers"]["X-Webhook-Signature"].startswith("sha256=")
    service._log_delivery.assert_awaited_once()
    assert service._log_delivery.await_args.kwargs["result"]["status"] == "success"
    delivered = [
        record.getMessage()
        for record in caplog.records
        if record.name == "webhook_service"
        and record.getMessage().startswith("✅ Webhook delivered:")
    ]
    assert len(delivered) == 1
    prefix, _, rest = delivered[0].partition(" -> ")
    assert prefix == "✅ Webhook delivered: wh_test_1"
    logged_url, _, _ = rest.partition(" ")
    assert logged_url == "https://webhooks.example.invalid"
    assert TOKEN not in caplog.text
    assert "/hook" not in caplog.text
    assert SECRET not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        f"http://localhost:7998/internal?token={TOKEN}",
        f"http://127.0.0.1:7998/internal?token={TOKEN}",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:7998/internal",
    ],
)
async def test_deliver_webhook_blocks_preexisting_local_row(
    service, fake_http, monkeypatch, caplog, url
):
    caplog.set_level(logging.WARNING, logger="webhook_service")
    calls = _fake_getaddrinfo(monkeypatch, answers=["127.0.0.1"])
    result = await service.deliver_webhook(_webhook(url=url), _payload())

    assert result["status"] == "failed"
    assert "Blocked webhook delivery" in result["error_message"]
    assert calls == []  # local-name/literal-IP rejection runs before DNS
    assert fake_http.instances == []
    service._log_delivery.assert_awaited_once()
    assert "🚫 Webhook delivery blocked" in caplog.text
    assert TOKEN not in caplog.text


@pytest.mark.asyncio
async def test_process_pending_retry_blocks_private_target(
    service, fake_http, monkeypatch, caplog
):
    """The retry path delivers through deliver_webhook and is blocked too."""
    caplog.set_level(logging.WARNING, logger="webhook_service")
    calls = _fake_getaddrinfo(monkeypatch, answers=["10.9.8.7"])
    webhook_row = {
        "id": "wh_retry_1",
        "url": f"https://retry.example.invalid/hook?token={TOKEN}",
        "secret": SECRET,
        "headers": {},
    }

    class FakeSupabaseClient:
        async def get(self, url, **kwargs):
            return SimpleNamespace(status_code=200, json=lambda: [webhook_row])

    delivery = {
        "id": "delivery-1",
        "webhook_id": "wh_retry_1",
        "attempt_count": 1,
        "payload": {
            "event": webhook_service.WebhookEvent.JOB_COMPLETED,
            "event_id": "event-retry-1",
            "data": {"job_id": "job-retry-1"},
        },
    }

    await service._process_single_retry(FakeSupabaseClient(), delivery)

    assert calls == [("retry.example.invalid", 443, (0, socket.SOCK_STREAM), {})]
    assert fake_http.instances == []
    service._log_delivery.assert_awaited_once()
    kwargs = service._log_delivery.await_args.kwargs
    assert kwargs["delivery_id"] == "delivery-1"
    assert kwargs["attempt"] == 2
    assert kwargs["result"]["status"] == "failed"
    assert "Blocked webhook delivery" in kwargs["result"]["error_message"]
    assert TOKEN not in caplog.text
    assert SECRET not in caplog.text

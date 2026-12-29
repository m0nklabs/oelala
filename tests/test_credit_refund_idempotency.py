"""Tests for the CreditManager refund idempotency lookup."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

from credits import CreditManager


def _manager_with_response(response):
    manager = CreditManager(
        supabase_url="https://_.test.invalid", service_key="test-key"
    )
    client = SimpleNamespace(get=AsyncMock(return_value=response))
    manager.get_client = AsyncMock(return_value=client)
    return manager, client


async def test_has_refund_transaction_queries_filtered_transactions():
    response = SimpleNamespace(
        status_code=200,
        json=lambda: [{"id": "refund-transaction-id"}],
    )
    manager, client = _manager_with_response(response)

    assert await manager.has_refund_transaction("user-1", "job-1") is True

    args, kwargs = client.get.await_args
    assert args == ("/credit_transactions",)
    assert kwargs["params"] == {
        "user_id": "eq.user-1",
        "type": "eq.refund",
        "reference_id": "eq.job-1",
        "select": "id",
        "limit": 1,
    }


async def test_has_refund_transaction_raises_when_lookup_fails():
    response = SimpleNamespace(status_code=503, text="unavailable")
    manager, _ = _manager_with_response(response)

    with pytest.raises(RuntimeError, match="Failed to check refund transaction"):
        await manager.has_refund_transaction("user-1", "job-1")

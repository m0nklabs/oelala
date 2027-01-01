"""Regression tests for surfacing ComfyUI /prompt validation errors (#486).

``ComfyUIClient.queue_prompt`` used to log a 400 body and return None, so
callers raised a generic error with no hint that a custom node was missing.
``raise_on_error=True`` now raises RuntimeError carrying the validation
details, while other callers keep the historical None return.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import comfyui_client  # noqa: E402


class _Response:
    def __init__(self, status_code=400, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


MISSING_NODE_BODY = {
    "error": {
        "type": "prompt_outputs_failed_validation",
        "message": "Prompt outputs failed validation",
    },
    "node_errors": {
        "1": {
            "class_type": "VHS_LoadVideo",
            "errors": [
                {
                    "type": "missing_node_type",
                    "message": (
                        "Node 'VHS_LoadVideo' not found. "
                        "The custom node may not be installed."
                    ),
                    "details": "Node ID '#1'",
                }
            ],
        }
    },
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        comfyui_client,
        "get_guardian",
        lambda: SimpleNamespace(unload_sync=lambda: None),
    )
    return comfyui_client.ComfyUIClient(host="comfy.test.invalid")


def test_queue_prompt_returns_none_on_rejection_without_flag(monkeypatch, client):
    monkeypatch.setattr(
        comfyui_client.requests,
        "post",
        lambda *args, **kwargs: _Response(400, MISSING_NODE_BODY, text="bad"),
    )

    assert client.queue_prompt({"1": {"class_type": "Test", "inputs": {}}}) is None


def test_queue_prompt_raise_on_error_includes_missing_node_details(monkeypatch, client):
    monkeypatch.setattr(
        comfyui_client.requests,
        "post",
        lambda *args, **kwargs: _Response(400, MISSING_NODE_BODY, text="bad"),
    )

    with pytest.raises(RuntimeError) as exc_info:
        client.queue_prompt(
            {"1": {"class_type": "Test", "inputs": {}}}, raise_on_error=True
        )

    message = str(exc_info.value)
    assert "HTTP 400" in message
    assert "prompt_outputs_failed_validation" in message
    assert "node #1 (VHS_LoadVideo)" in message
    assert "missing_node_type" in message
    assert "Node 'VHS_LoadVideo' not found" in message


def test_queue_prompt_raise_on_error_includes_node_value_errors(monkeypatch, client):
    body = {
        "error": {
            "type": "prompt_outputs_failed_validation",
            "message": "Prompt outputs failed validation",
        },
        "node_errors": {
            "3": {
                "class_type": "UpscaleModelLoader",
                "errors": [
                    {
                        "type": "value_not_in_list",
                        "message": "Value not in list",
                        "details": "model_name: 'missing-model.pth' not in []",
                    }
                ],
            }
        },
    }
    monkeypatch.setattr(
        comfyui_client.requests,
        "post",
        lambda *args, **kwargs: _Response(400, body, text="bad"),
    )

    with pytest.raises(RuntimeError) as exc_info:
        client.queue_prompt(
            {"3": {"class_type": "UpscaleModelLoader", "inputs": {}}},
            raise_on_error=True,
        )

    message = str(exc_info.value)
    assert "node #3 (UpscaleModelLoader)" in message
    assert "value_not_in_list" in message
    assert "missing-model.pth" in message


def test_queue_prompt_raise_on_error_falls_back_to_response_text(monkeypatch, client):
    monkeypatch.setattr(
        comfyui_client.requests,
        "post",
        lambda *args, **kwargs: _Response(
            502, ValueError("not json"), text="<html>upstream timeout</html>"
        ),
    )

    with pytest.raises(RuntimeError) as exc_info:
        client.queue_prompt(
            {"1": {"class_type": "Test", "inputs": {}}}, raise_on_error=True
        )

    message = str(exc_info.value)
    assert "HTTP 502" in message
    assert "upstream timeout" in message


def test_queue_prompt_connection_error_raises_only_with_flag(monkeypatch, client):
    def _boom(*args, **kwargs):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(comfyui_client.requests, "post", _boom)

    assert client.queue_prompt({"1": {"class_type": "Test", "inputs": {}}}) is None
    with pytest.raises(
        RuntimeError, match="ComfyUI queue request failed: connection refused"
    ):
        client.queue_prompt(
            {"1": {"class_type": "Test", "inputs": {}}}, raise_on_error=True
        )


def test_queue_prompt_success_returns_prompt_id(monkeypatch, client):
    monkeypatch.setattr(
        comfyui_client.requests,
        "post",
        lambda *args, **kwargs: _Response(200, {"prompt_id": "prompt-486"}),
    )

    assert (
        client.queue_prompt(
            {"1": {"class_type": "Test", "inputs": {}}}, raise_on_error=True
        )
        == "prompt-486"
    )

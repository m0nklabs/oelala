"""Admin AI-settings tests: per-purpose Guardian models and env compatibility."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).parent.parent / "src" / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import admin_api  # noqa: E402
import ai_settings  # noqa: E402
import app as app_module  # noqa: E402


ADMIN = SimpleNamespace(id="admin-1", email="admin@example.invalid", is_admin=True)


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


class _FakeAsyncClient:
    models = [
        "gpu2-local/qwen/qwen4-35b-a3b",
        "gpu2-local/qwen/qwen4-35b-a3b@basalt",
        "gpu2-local/qwen/qwen4-35b-a3b-abliterated@basalt",
        "gpu2-local/qwen/qwen3.5-9b-abliterated",
        "gpu2-local/nomic/nomic-embed-text",
        "gpu2-local/tts/voice",
        "openrouter/paid/model",
    ]

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, **kwargs):
        return _FakeResponse({"data": [{"id": model_id} for model_id in self.models]})


@pytest.fixture
def admin_client(monkeypatch, tmp_path):
    settings_file = tmp_path / "ai_settings.json"
    monkeypatch.setattr(admin_api, "AI_SETTINGS_FILE", settings_file)
    monkeypatch.setattr(admin_api.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(app_module, "AI_SETTINGS_FILE", settings_file)
    monkeypatch.delenv("H3_PROMPT_MODEL", raising=False)
    monkeypatch.delenv("VISION_MODEL", raising=False)
    monkeypatch.delenv("GUARDIAN_MODEL", raising=False)
    monkeypatch.setenv("GUARDIAN_LOCAL_MODEL_PREFIX", "gpu2-local/")
    test_app = FastAPI()
    test_app.include_router(admin_api.router)
    test_app.dependency_overrides[admin_api.get_current_user] = lambda: ADMIN
    yield TestClient(test_app, raise_server_exceptions=False), settings_file
    test_app.dependency_overrides.clear()


def test_admin_ai_settings_exposes_per_purpose_defaults_and_models(admin_client):
    client, _settings_file = admin_client
    response = client.get("/api/admin/ai-settings")
    assert response.status_code == 200
    data = response.json()
    assert data["h3_prompt_model"] == ""
    assert data["vision_model"] == ""
    assert data["default_h3_prompt_model"] == ""
    assert data["default_vision_model"] == ""
    assert data["default_llm_model"] == ""
    assert data["llm_model"] == ""
    assert "available_models" in data
    assert data["models_error"] is None
    assert "available_llm_models" in data
    assert "gpu2-local/qwen/qwen4-35b-a3b" in data["available_llm_models"]
    assert "openrouter/paid/model" in data["available_llm_models"]
    assert "gpu2-local/nomic/nomic-embed-text" not in data["available_llm_models"]
    assert "gpu2-local/tts/voice" not in data["available_llm_models"]
    assert "gpu2-local/qwen/qwen4-35b-a3b" in data["available_prompt_models"]
    assert "openrouter/paid/model" not in data["available_prompt_models"]
    assert "gpu2-local/qwen/qwen3.5-9b-abliterated" in data["available_vision_models"]
    assert "openrouter/paid/model" not in data["available_vision_models"]


def test_admin_ai_settings_requires_a_configured_guardian_base(
    admin_client, monkeypatch
):
    client, _settings_file = admin_client
    monkeypatch.delenv("GUARDIAN_BASE_URL", raising=False)
    monkeypatch.delenv("GUARDIAN_BASE", raising=False)
    response = client.get("/api/admin/ai-settings")
    assert response.status_code == 503
    assert "GUARDIAN_BASE_URL" in response.json()["detail"]


def test_admin_ai_settings_reports_model_listing_http_failure(
    admin_client, monkeypatch
):
    client, _settings_file = admin_client

    class _FailingListingClient(_FakeAsyncClient):
        async def get(self, url, **kwargs):
            return _FakeResponse({}, status_code=502)

    monkeypatch.setattr(admin_api.httpx, "AsyncClient", _FailingListingClient)
    data = client.get("/api/admin/ai-settings").json()
    assert data["available_prompt_models"] == []
    assert data["available_vision_models"] == []
    assert data["models_error"] == "Guardian model listing failed (HTTP 502)."


def test_admin_ai_settings_reports_unavailable_model_listing(admin_client, monkeypatch):
    client, _settings_file = admin_client

    class _UnavailableListingClient(_FakeAsyncClient):
        async def get(self, url, **kwargs):
            raise admin_api.httpx.ConnectError("guardian down")

    monkeypatch.setattr(admin_api.httpx, "AsyncClient", _UnavailableListingClient)
    data = client.get("/api/admin/ai-settings").json()
    assert data["models_error"] == "Guardian model listing is unavailable."


def test_admin_ai_settings_reports_invalid_model_listing(admin_client, monkeypatch):
    client, _settings_file = admin_client

    class _InvalidListingClient(_FakeAsyncClient):
        async def get(self, url, **kwargs):
            return _FakeResponse({"data": "not-a-list"})

    monkeypatch.setattr(admin_api.httpx, "AsyncClient", _InvalidListingClient)
    data = client.get("/api/admin/ai-settings").json()
    assert data["models_error"] == "Guardian returned an invalid model list."


def test_admin_ai_settings_saves_non_default_per_purpose_models(admin_client):
    client, settings_file = admin_client
    response = client.post(
        "/api/admin/ai-settings",
        json={
            "prompt_system": "Custom system",
            "llm_model": "dummy.test/enhance",
            "h3_prompt_model": "dummy.test/h3-prompt",
            "vision_model": "dummy.test/vision",
        },
    )
    assert response.status_code == 200
    saved = response.json()["settings"]
    assert saved["h3_prompt_model"] == "dummy.test/h3-prompt"
    assert saved["vision_model"] == "dummy.test/vision"
    assert saved["llm_model"] == "dummy.test/enhance"
    assert saved["prompt_system"] == "Custom system"
    on_disk = json.loads(settings_file.read_text(encoding="utf-8"))
    assert on_disk["h3_prompt_model"] == "dummy.test/h3-prompt"
    assert on_disk["vision_model"] == "dummy.test/vision"
    assert "ollama_model" not in on_disk
    assert "dummy.test/h3-prompt" not in on_disk.get("available_models", [])

    again = client.get("/api/admin/ai-settings").json()
    assert again["h3_prompt_model"] == "dummy.test/h3-prompt"
    assert again["vision_model"] == "dummy.test/vision"
    assert again["llm_model"] == "dummy.test/enhance"
    assert again["prompt_system"] == "Custom system"


def test_admin_ai_settings_reset_restores_env_defaults(admin_client):
    client, _settings_file = admin_client
    client.post(
        "/api/admin/ai-settings",
        json={
            "h3_prompt_model": "dummy.test/other",
            "vision_model": "dummy.test/other-vision",
        },
    )
    reset = client.post("/api/admin/ai-settings/reset")
    assert reset.status_code == 200
    settings = reset.json()["settings"]
    assert settings["h3_prompt_model"] == ""
    assert settings["vision_model"] == ""
    assert settings["prompt_system"] == admin_api.DEFAULT_PROMPT_SYSTEM


def test_admin_ai_settings_requires_admin(admin_client, monkeypatch):
    client, _settings_file = admin_client
    monkeypatch.setattr(admin_api, "ADMIN_BYPASS", False)
    test_app = client.app
    test_app.dependency_overrides[admin_api.get_current_user] = lambda: SimpleNamespace(
        id="user-1", email="u@example.invalid", is_admin=False
    )
    assert client.get("/api/admin/ai-settings").status_code == 403
    assert (
        client.post("/api/admin/ai-settings", json={"vision_model": "x"}).status_code
        == 403
    )


def test_app_effective_models_follow_saved_settings(monkeypatch, tmp_path):
    settings_file = tmp_path / "ai_settings.json"
    monkeypatch.setattr(app_module, "AI_SETTINGS_FILE", settings_file)
    monkeypatch.delenv("H3_PROMPT_MODEL", raising=False)
    monkeypatch.delenv("VISION_MODEL", raising=False)
    monkeypatch.delenv("GUARDIAN_MODEL", raising=False)

    defaults = app_module.load_ai_settings()
    assert defaults["h3_prompt_model"] == ""
    assert app_module._effective_h3_prompt_model() == ""
    assert app_module._effective_vision_model() == ""

    assert app_module.save_ai_settings(
        {
            "prompt_system": "Saved system",
            "llm_model": "dummy.test/llm-saved",
            "h3_prompt_model": "dummy.test/h3-saved",
            "vision_model": "dummy.test/vision-saved",
        }
    )
    loaded = app_module.load_ai_settings()
    assert loaded["prompt_system"] == "Saved system"
    assert app_module._effective_llm_model(loaded) == "dummy.test/llm-saved"
    assert app_module._effective_h3_prompt_model(loaded) == "dummy.test/h3-saved"
    assert app_module._effective_vision_model(loaded) == "dummy.test/vision-saved"

    monkeypatch.setenv("H3_PROMPT_MODEL", "env.test/h3-env")
    monkeypatch.setenv("VISION_MODEL", "env.test/vision-env")
    monkeypatch.setenv("GUARDIAN_MODEL", "env.test/llm-env")
    env_defaults = app_module.load_ai_settings()
    # Saved overrides win over the environment defaults.
    assert env_defaults["h3_prompt_model"] == "dummy.test/h3-saved"


def test_env_fallbacks_apply_when_no_settings_file_exists(monkeypatch, tmp_path):
    settings_file = tmp_path / "missing.json"
    monkeypatch.setattr(app_module, "AI_SETTINGS_FILE", settings_file)
    monkeypatch.setattr(admin_api, "AI_SETTINGS_FILE", settings_file)
    monkeypatch.setenv("H3_PROMPT_MODEL", "env.test/h3-env")
    monkeypatch.setenv("VISION_MODEL", "env.test/vision-env")
    monkeypatch.setenv("GUARDIAN_MODEL", "env.test/llm-env")
    loaded = app_module.load_ai_settings()
    assert loaded["h3_prompt_model"] == "env.test/h3-env"
    assert loaded["vision_model"] == "env.test/vision-env"
    assert loaded["llm_model"] == "env.test/llm-env"
    assert app_module._effective_h3_prompt_model(loaded) == "env.test/h3-env"
    assert app_module._effective_vision_model(loaded) == "env.test/vision-env"


def test_legacy_ollama_model_key_is_migrated_in_memory(tmp_path):
    settings_file = tmp_path / "ai_settings.json"
    settings_file.write_text(
        json.dumps({"prompt_system": "Legacy", "ollama_model": "legacy/model"}),
        encoding="utf-8",
    )
    merged = ai_settings.merged_settings(
        settings_file, prompt_system_default="Default system"
    )
    assert merged["llm_model"] == "legacy/model"
    assert "ollama_model" not in merged
    assert merged["prompt_system"] == "Legacy"


def test_admin_save_only_persists_the_fields_that_were_set(admin_client, monkeypatch):
    client, settings_file = admin_client
    response = client.post(
        "/api/admin/ai-settings", json={"prompt_system": "Custom system"}
    )
    assert response.status_code == 200
    on_disk = json.loads(settings_file.read_text(encoding="utf-8"))
    assert on_disk == {"prompt_system": "Custom system"}
    monkeypatch.setenv("H3_PROMPT_MODEL", "env.test/h3-later")
    again = client.get("/api/admin/ai-settings").json()
    assert again["h3_prompt_model"] == "env.test/h3-later"


def test_admin_selecting_the_env_default_clears_the_saved_override(
    admin_client, monkeypatch
):
    client, settings_file = admin_client
    monkeypatch.setenv("VISION_MODEL", "env.test/vision-default")
    client.post(
        "/api/admin/ai-settings", json={"vision_model": "dummy.test/vision-other"}
    )
    assert (
        json.loads(settings_file.read_text(encoding="utf-8"))["vision_model"]
        == "dummy.test/vision-other"
    )
    client.post(
        "/api/admin/ai-settings", json={"vision_model": "env.test/vision-default"}
    )
    assert "vision_model" not in json.loads(settings_file.read_text(encoding="utf-8"))
    monkeypatch.setenv("VISION_MODEL", "env.test/vision-next")
    assert client.get("/api/admin/ai-settings").json()["vision_model"] == (
        "env.test/vision-next"
    )


def test_admin_ai_settings_handler_works_in_package_import_mode(tmp_path):
    root = Path(__file__).parent.parent
    settings_file = tmp_path / "ai_settings.json"
    script = f"""
import asyncio, json, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, {str(root)!r})
from src.backend import admin_api

admin_api.AI_SETTINGS_FILE = Path({str(settings_file)!r})

class _Response:
    status_code = 500

    def json(self):
        return {{}}

    def raise_for_status(self):
        pass


class _Client:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, *args, **kwargs):
        return _Response()


admin_api.httpx.AsyncClient = _Client
user = SimpleNamespace(id="admin-1", email="admin@example.invalid", is_admin=True)
data = asyncio.run(admin_api.get_ai_settings(user=user))
print(json.dumps({{
    "has_models": "available_prompt_models" in data,
    "has_vision": "available_vision_models" in data,
    "models_error": data.get("models_error"),
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload == {
        "has_models": True,
        "has_vision": True,
        "models_error": "Guardian model listing failed (HTTP 500).",
    }

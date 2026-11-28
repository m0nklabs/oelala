"""
Tests for the system prompt library (src/backend/prompt_library.py) and the
/api/admin/prompts admin CRUD endpoints.

Covers:
- BUILTIN_PROMPTS merge/override semantics (file wins, built-ins kept)
- Missing and corrupt overrides file fall back to the built-ins
- get_prompt() text lookup and unknown-key ValueError
- save_prompt_entry upsert (parent-dir creation, name/description defaults)
- delete_prompt_entry fallback-to-builtin and False when no override exists
- Admin endpoints GET/PUT/DELETE /api/admin/prompts (200 admin, 403 non-admin)
- Unknown prompt_key on the H3 prompt path → HTTP 400
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import prompt_library as pl  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_library_file(tmp_path, monkeypatch):
    """Point the overrides file at a throwaway path for every test."""
    monkeypatch.setattr(pl, "PROMPT_LIBRARY_DIR", tmp_path)
    monkeypatch.setattr(pl, "PROMPT_LIBRARY_FILE", tmp_path / "system_prompts.json")
    yield


class TestPromptLibraryMerge:
    def test_builtins_present(self):
        expected = {
            "prompt_system",
            "h3_prompt",
            "h3_nsfw_addendum",
            "h3_temporal_segments",
            "h3_ref2video",
            "nsfw_prompt_system",
            "refine_system",
            "i2v_scene_system",
            "i2v_nsfw_scene_system",
            "settings_optimizer",
            "refine_instruction",
            "scene_picker",
            "motion_system",
        }
        assert expected <= set(pl.BUILTIN_PROMPTS)
        for key, entry in pl.BUILTIN_PROMPTS.items():
            assert set(entry) == {"name", "description", "text"}, key
            assert entry["name"] and entry["description"] and entry["text"], key

    def test_h3_community_presets_target_backend_json_contract(self):
        """The community presets must keep the JSON output contract: the H3
        response parser only accepts objects with a "prompt" key."""
        for key in ("h3_temporal_segments", "h3_ref2video"):
            text = pl.BUILTIN_PROMPTS[key]["text"]
            assert '"prompt"' in text, key
            assert "OUTPUT — return strict JSON only" in text, key
            # No raw-text output instruction may survive from the source post.
            assert "Output ONLY the prompt" not in text, key

    def test_h3_temporal_segments_uses_timecode_format(self):
        text = pl.BUILTIN_PROMPTS["h3_temporal_segments"]["text"]
        assert "[0s-2s]" in text
        assert "[Xs-Ys]" in text

    def test_h3_ref2video_uses_reference_conditioning(self):
        text = pl.BUILTIN_PROMPTS["h3_ref2video"]["text"]
        for marker in (
            "subject_definitions:",
            "retention_analysis:",
            "<Picture N>",
            "fully_preserved",
            "<d>[English]",
        ):
            assert marker in text

    def test_file_overrides_builtin_and_new_keys_merge(self, tmp_path):
        overrides = {
            "prompts": {
                "refine_system": {
                    "name": "Custom refine",
                    "description": "Custom description",
                    "text": "You are a custom refine prompt.",
                },
                "brand_new_key": {
                    "name": "New entry",
                    "description": "A new custom prompt",
                    "text": "You are brand new.",
                },
            }
        }
        (tmp_path / "system_prompts.json").write_text(json.dumps(overrides))

        library = pl.load_prompt_library()
        # File wins for the overridden built-in
        assert library["refine_system"]["text"] == "You are a custom refine prompt."
        assert library["refine_system"]["name"] == "Custom refine"
        # Untouched built-ins survive the merge
        assert (
            library["h3_prompt"]["text"] == pl.BUILTIN_PROMPTS["h3_prompt"]["text"]
        )
        # New custom keys are included
        assert library["brand_new_key"]["text"] == "You are brand new."

    def test_override_without_name_inherits_builtin_meta(self, tmp_path):
        overrides = {
            "prompts": {"prompt_system": {"text": "You are overridden."}}
        }
        (tmp_path / "system_prompts.json").write_text(json.dumps(overrides))
        library = pl.load_prompt_library()
        assert library["prompt_system"]["text"] == "You are overridden."
        assert (
            library["prompt_system"]["name"]
            == pl.BUILTIN_PROMPTS["prompt_system"]["name"]
        )

    def test_missing_file_returns_builtins(self):
        assert not pl.PROMPT_LIBRARY_FILE.exists()
        library = pl.load_prompt_library()
        assert set(library) == set(pl.BUILTIN_PROMPTS)
        assert library == pl.BUILTIN_PROMPTS

    def test_corrupt_file_returns_builtins(self, tmp_path, caplog):
        (tmp_path / "system_prompts.json").write_text("{not valid json !!")
        with caplog.at_level("WARNING"):
            library = pl.load_prompt_library()
        assert library == pl.BUILTIN_PROMPTS
        assert any("Failed to load system prompt library" in m for m in caplog.messages)

    def test_malformed_structure_returns_builtins(self, tmp_path):
        (tmp_path / "system_prompts.json").write_text(json.dumps({"nope": True}))
        assert pl.load_prompt_library() == pl.BUILTIN_PROMPTS


class TestGetPrompt:
    def test_known_key_returns_text(self):
        assert pl.get_prompt("h3_prompt") == pl.BUILTIN_PROMPTS["h3_prompt"]["text"]

    def test_unknown_key_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown system prompt key"):
            pl.get_prompt("no_such_prompt_key")

    def test_get_prompt_uses_override(self, tmp_path):
        (tmp_path / "system_prompts.json").write_text(
            json.dumps({"prompts": {"refine_system": {"text": "Overridden text."}}})
        )
        assert pl.get_prompt("refine_system") == "Overridden text."


class TestSavePromptEntry:
    def test_upsert_creates_file_and_parent_dir(self, tmp_path, monkeypatch):
        deep = tmp_path / "sub" / "dir"
        monkeypatch.setattr(pl, "PROMPT_LIBRARY_DIR", deep)
        monkeypatch.setattr(pl, "PROMPT_LIBRARY_FILE", deep / "system_prompts.json")
        entry = pl.save_prompt_entry("custom_key", text="You are custom.")
        assert entry == {
            "name": "custom_key",
            "description": "",
            "text": "You are custom.",
        }
        assert (deep / "system_prompts.json").exists()
        data = json.loads((deep / "system_prompts.json").read_text())
        assert data["prompts"]["custom_key"]["text"] == "You are custom."

    def test_upsert_builtin_keeps_meta_by_default(self, tmp_path):
        entry = pl.save_prompt_entry("refine_system", text="Overridden.")
        assert entry["name"] == pl.BUILTIN_PROMPTS["refine_system"]["name"]
        assert entry["description"] == pl.BUILTIN_PROMPTS["refine_system"]["description"]
        assert pl.get_prompt("refine_system") == "Overridden."

    def test_second_upsert_updates_entry(self, tmp_path):
        pl.save_prompt_entry("k1", text="first", name="First")
        pl.save_prompt_entry("k1", text="second", name="Second")
        entry = pl.get_prompt("k1")
        assert entry == "second"
        data = json.loads(pl.PROMPT_LIBRARY_FILE.read_text())
        assert data["prompts"]["k1"]["name"] == "Second"

    def test_empty_text_rejected(self):
        with pytest.raises(ValueError, match="non-empty"):
            pl.save_prompt_entry("k1", text="")
        with pytest.raises(ValueError, match="non-empty"):
            pl.save_prompt_entry("k1", text="   \n  ")
        assert not pl.PROMPT_LIBRARY_FILE.exists()


class TestDeletePromptEntry:
    def test_delete_falls_back_to_builtin(self, tmp_path):
        original = pl.BUILTIN_PROMPTS["nsfw_prompt_system"]["text"]
        pl.save_prompt_entry("nsfw_prompt_system", text="Custom NSFW prompt.")
        assert pl.get_prompt("nsfw_prompt_system") == "Custom NSFW prompt."
        assert pl.delete_prompt_entry("nsfw_prompt_system") is True
        assert pl.get_prompt("nsfw_prompt_system") == original

    def test_delete_without_override_returns_false(self):
        assert pl.delete_prompt_entry("never_saved_key") is False
        assert pl.delete_prompt_entry("h3_prompt") is False

    def test_delete_custom_key_removes_it(self):
        pl.save_prompt_entry("temp_key", text="temp")
        assert pl.delete_prompt_entry("temp_key") is True
        assert "temp_key" not in pl.load_prompt_library()
        assert pl.delete_prompt_entry("temp_key") is False


# =============================================================================
# Admin endpoint tests (real app.py routes, auth stubbed out)
# =============================================================================


class FakeUser:
    """Minimal stand-in for auth.User (only .id is read on these paths)."""

    id = "test-user-prompt-library"


@pytest.fixture
def app_module():
    """Import the real app module (heavy; mirrors test_wan22_route_cleanup)."""
    import app as app_module

    return app_module


@pytest.fixture
def admin_client(app_module, monkeypatch):
    """TestClient for the real app with an admin user wired in."""
    from fastapi.testclient import TestClient

    async def _always_admin(user):
        return True

    monkeypatch.setattr(app_module, "check_admin", _always_admin)
    app_module.app.dependency_overrides[app_module.get_current_user] = (
        lambda: FakeUser()
    )
    try:
        yield TestClient(app_module.app)
    finally:
        app_module.app.dependency_overrides.clear()


@pytest.fixture
def non_admin_client(app_module, monkeypatch):
    """TestClient where check_admin denies the user."""
    from fastapi.testclient import TestClient

    async def _never_admin(user):
        return False

    monkeypatch.setattr(app_module, "check_admin", _never_admin)
    app_module.app.dependency_overrides[app_module.get_current_user] = (
        lambda: FakeUser()
    )
    try:
        yield TestClient(app_module.app)
    finally:
        app_module.app.dependency_overrides.clear()


class TestAdminPromptsEndpoints:
    def test_list_includes_builtins_not_customized(self, admin_client):
        resp = admin_client.get("/api/admin/prompts")
        assert resp.status_code == 200
        prompts = resp.json()["prompts"]
        assert set(pl.BUILTIN_PROMPTS) <= set(prompts)
        for key in pl.BUILTIN_PROMPTS:
            entry = prompts[key]
            assert set(entry) == {"name", "description", "text", "customized"}
            assert entry["text"] == pl.BUILTIN_PROMPTS[key]["text"]
            assert entry["customized"] is False

    def test_put_overrides_builtin_and_marks_customized(self, admin_client):
        resp = admin_client.put(
            "/api/admin/prompts/refine_system",
            json={"text": "You are an admin-refined prompt.", "name": "Admin refine"},
        )
        assert resp.status_code == 200
        entry = resp.json()
        assert entry["text"] == "You are an admin-refined prompt."
        assert entry["name"] == "Admin refine"

        listing = admin_client.get("/api/admin/prompts").json()["prompts"]
        assert listing["refine_system"]["customized"] is True
        assert listing["refine_system"]["text"] == "You are an admin-refined prompt."
        assert pl.get_prompt("refine_system") == "You are an admin-refined prompt."

    def test_put_creates_new_custom_key(self, admin_client):
        resp = admin_client.put(
            "/api/admin/prompts/my_custom_prompt",
            json={"text": "You are custom.", "name": "Custom", "description": "d"},
        )
        assert resp.status_code == 200
        assert resp.json() == {
            "name": "Custom",
            "description": "d",
            "text": "You are custom.",
        }
        assert pl.get_prompt("my_custom_prompt") == "You are custom."

    def test_put_empty_text_rejected(self, admin_client):
        resp = admin_client.put("/api/admin/prompts/h3_prompt", json={"text": "   "})
        assert resp.status_code == 400
        assert "non-empty" in resp.json()["detail"]

    def test_delete_removes_override_and_falls_back(self, admin_client):
        builtin_text = pl.BUILTIN_PROMPTS["h3_prompt"]["text"]
        assert (
            admin_client.put(
                "/api/admin/prompts/h3_prompt", json={"text": "Admin H3 text."}
            ).status_code
            == 200
        )
        resp = admin_client.delete("/api/admin/prompts/h3_prompt")
        assert resp.status_code == 200
        assert resp.json() == {"deleted": "h3_prompt"}
        assert pl.get_prompt("h3_prompt") == builtin_text
        listing = admin_client.get("/api/admin/prompts").json()["prompts"]
        assert listing["h3_prompt"]["customized"] is False

    def test_delete_without_override_404(self, admin_client):
        resp = admin_client.delete("/api/admin/prompts/never_saved_key")
        assert resp.status_code == 404
        assert "never_saved_key" in resp.json()["detail"]

    def test_non_admin_gets_403(self, non_admin_client):
        assert non_admin_client.get("/api/admin/prompts").status_code == 403
        assert (
            non_admin_client.put(
                "/api/admin/prompts/h3_prompt", json={"text": "x"}
            ).status_code
            == 403
        )
        assert (
            non_admin_client.delete("/api/admin/prompts/h3_prompt").status_code == 403
        )


class TestH3PromptKeyPath:
    async def test_unknown_prompt_key_returns_400(self, app_module):
        """An unknown prompt_key fails fast with HTTP 400 before any LLM call."""
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            await app_module.generate_prompt_with_llm(
                "a cat",
                None,
                "expand",
                False,
                target_model=app_module.TARGET_MINIMAX_H3,
                prompt_key="no_such_prompt_key",
            )
        assert exc_info.value.status_code == 400
        assert "no_such_prompt_key" in str(exc_info.value.detail)

    def test_request_model_accepts_prompt_key(self, app_module):
        req = app_module.PromptGenerateRequest(
            input="a cat", target_model=app_module.TARGET_MINIMAX_H3,
            prompt_key="h3_prompt",
        )
        assert req.prompt_key == "h3_prompt"
        assert app_module.PromptGenerateRequest(input="a cat").prompt_key is None

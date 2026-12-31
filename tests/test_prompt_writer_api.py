"""API tests for the v2 Prompt Writer endpoints and Guardian wiring."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND = Path(__file__).parent.parent / "src" / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import app as app_module  # noqa: E402
import guardian_client  # noqa: E402
from generation.prompt_writer import pipeline  # noqa: E402


class _User:
    id = "user-1"
    email = "writer@example.invalid"
    is_admin = False


OTHER_USER = SimpleNamespace(id="user-2", email="other@example.invalid", is_admin=False)


def _png_bytes(color=(255, 0, 0), size=(24, 24)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _jpeg_bytes(color=(0, 128, 255), size=(64, 36)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", color=color, size=size).save(buffer, format="JPEG")
    return buffer.getvalue()


VALID_T2VA = (
    "integrated_multimodal_description:\n"
    "[Shot 1] A baker opens the shop at sunrise.\n\n"
    "overall_soundscape:\nWooden shutters scrape open.\n\n"
    "non_diegetic_music:\nN/A"
)
VALID_REFERENCE = (
    "subject_definitions:\n"
    "<Subject 1> comes from <Picture 1>.\n"
    "<Subject 2> comes from <Video 1>.\n\n"
    "summary:\n"
    "[reference generation] A restrained shot.\n\n"
    "retention_analysis:\n"
    "<Subject 1>: fully_preserved.\n\n"
    "detailed_description:\n"
    "[Shot 1] A subject from <Picture 1> rests in a quiet room while a motion from <Video 1> plays.\n\n"
    "overall_soundscape:\n"
    "Quiet room tone.\n\n"
    "non_diegetic_music:\n"
    "N/A"
)


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "AI_SETTINGS_FILE", tmp_path / "ai_settings.json")
    monkeypatch.delenv("GUARDIAN_LOCAL_MODEL_PREFIX", raising=False)
    monkeypatch.setenv("H3_PROMPT_MODEL", "dummy.test/h3-model")
    monkeypatch.setenv("VISION_MODEL", "dummy.test/vision-model")
    monkeypatch.setenv("GUARDIAN_MODEL", "dummy.test/llm-model")
    monkeypatch.setattr(
        guardian_client, "wait_for_comfyui_idle", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        guardian_client, "free_comfyui_vram", AsyncMock(return_value=True)
    )
    app_module.app.dependency_overrides[app_module.get_current_user] = _User
    yield TestClient(app_module.app, raise_server_exceptions=False)
    app_module.app.dependency_overrides.pop(app_module.get_current_user, None)


class _FakeQueue:
    def __init__(self):
        self.calls = []

    def submit(self, request_data, user_id=None):
        self.calls.append((request_data, user_id))
        return SimpleNamespace(job_id="llm_testjob", queue_position=0)


# ── /v2/prompt-writer/modes ──────────────────────────────────────────────────


def test_modes_endpoint_returns_the_contract(client, monkeypatch):
    monkeypatch.setattr(
        app_module,
        "_available_guardian_model_ids",
        AsyncMock(
            return_value=[
                "dummy.test/qwen/qwen4-35b-a3b",
                "dummy.test/qwen/qwen4-35b-a3b-abliterated@basalt",
                "openrouter/paid/model",
            ]
        ),
    )
    response = client.get("/v2/prompt-writer/modes")
    assert response.status_code == 200
    data = response.json()
    assert data["default_model"] == "dummy.test/h3-model"
    assert data["models"][0]["id"] == "dummy.test/h3-model"
    assert "dummy.test/qwen/qwen4-35b-a3b" in [m["id"] for m in data["models"]]
    assert "openrouter/paid/model" not in [m["id"] for m in data["models"]]
    assert data["default_duration_s"] == 5
    assert data["max_duration_s"] == 15
    assert "16:9" in data["aspect_ratios"]
    ids = [mode["id"] for mode in data["modes"]]
    assert ids == [
        "h3_video_t2va",
        "h3_video_i2va",
        "h3_video_fl2va",
        "h3_video_l2va",
        "h3_video_reference",
        "h3_image",
        "h3_image_edit",
        "sequence",
        "music3",
        "music3_lyrics",
    ]
    for mode in data["modes"]:
        assert set(mode) >= {
            "id",
            "label",
            "family",
            "requires_images",
            "max_images",
            "max_videos",
            "max_audios",
            "max_total",
            "supports_duration",
            "supports_aspect",
        }
    reference = next(m for m in data["modes"] if m["id"] == "h3_video_reference")
    assert (
        reference["max_images"],
        reference["max_videos"],
        reference["max_audios"],
        reference["max_total"],
    ) == (9, 3, 3, 12)


def test_modes_endpoint_falls_back_when_no_guardian_models_are_listed(
    client, monkeypatch
):
    monkeypatch.setattr(
        app_module,
        "_available_guardian_model_ids",
        AsyncMock(return_value=[]),
    )
    response = client.get("/v2/prompt-writer/modes")
    assert response.status_code == 200
    data = response.json()
    assert data["models"] == [
        {"id": "dummy.test/h3-model", "label": "H3 Model (default)"}
    ]


def test_modes_endpoint_without_configured_default_lists_guardian_candidates(
    client, monkeypatch
):
    monkeypatch.delenv("H3_PROMPT_MODEL", raising=False)
    monkeypatch.setattr(
        app_module,
        "_available_guardian_model_ids",
        AsyncMock(
            return_value=[
                "dummy.test/qwen/qwen4-35b-a3b",
                "openrouter/paid/model",
            ]
        ),
    )
    response = client.get("/v2/prompt-writer/modes")
    assert response.status_code == 200
    data = response.json()
    assert data["default_model"] == ""
    ids = [m["id"] for m in data["models"]]
    assert "dummy.test/qwen/qwen4-35b-a3b" in ids
    assert "openrouter/paid/model" not in ids


def test_guardian_models_endpoint_lists_configured_defaults_and_choices(
    client, monkeypatch
):
    monkeypatch.setattr(
        app_module,
        "_available_guardian_model_ids",
        AsyncMock(
            return_value=[
                "dummy.test/qwen/qwen4-35b-a3b",
                "dummy.test/nomic/nomic-embed-text",
                "dummy.test/tts/voice",
                "dummy.test/glm/chat",
            ]
        ),
    )
    response = client.get("/guardian/models")
    assert response.status_code == 200
    data = response.json()
    assert data["prompt"]["default"] == "dummy.test/h3-model"
    assert [m["id"] for m in data["prompt"]["models"]][0] == "dummy.test/h3-model"
    assert "dummy.test/qwen/qwen4-35b-a3b" in [
        m["id"] for m in data["prompt"]["models"]
    ]
    assert data["vision"]["default"] == "dummy.test/vision-model"
    assert [m["id"] for m in data["vision"]["models"]][0] == "dummy.test/vision-model"
    assert data["llm"]["default"] == "dummy.test/llm-model"
    llm_ids = [m["id"] for m in data["llm"]["models"]]
    assert llm_ids[0] == "dummy.test/llm-model"
    assert "dummy.test/qwen/qwen4-35b-a3b" in llm_ids
    assert "dummy.test/glm/chat" in llm_ids
    assert "dummy.test/nomic/nomic-embed-text" not in llm_ids
    assert "dummy.test/tts/voice" not in llm_ids


# ── /v2/prompt-writer/generate ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "body, fragment",
    [
        ({"mode": "nope", "brief": "x"}, "mode"),
        ({"mode": "h3_video_t2va"}, "brief"),
        ({"mode": "h3_video_t2va", "brief": " "}, "brief"),
        (
            {"mode": "h3_video_t2va", "brief": "x", "output_format": "compact"},
            "sequence",
        ),
        ({"mode": "h3_video_t2va", "brief": "x", "duration_s": 30}, "duration_s"),
        (
            {"mode": "h3_video_t2va", "brief": "x", "aspect_ratio": "5:4"},
            "aspect ratio",
        ),
        ({"mode": "h3_video_i2va", "brief": "x", "references": []}, "image"),
        (
            {
                "mode": "h3_video_reference",
                "brief": "x",
                "references": [{"kind": "image", "url": "/user/media/videos/a.png"}],
            },
            "images",
        ),
        (
            {
                "mode": "h3_video_reference",
                "brief": "x",
                "references": [{"kind": "audio", "url": "/user/media/audio/a.wav"}] * 4,
            },
            "audio",
        ),
        (
            {"mode": "h3_video_t2va", "brief": "x", "refine_instruction": "slower"},
            "base_prompt",
        ),
        (
            {
                "mode": "h3_video_t2va",
                "brief": "x",
                "references": [{"kind": "smell", "url": "/user/media/audio/a.wav"}],
            },
            "kind",
        ),
        ({"mode": "music3", "brief": "x" * 2001}, "2,000"),
        (
            {
                "mode": "h3_video_reference",
                "brief": "x",
                "references": [],
            },
            "at least one",
        ),
        (
            {
                "mode": "h3_video_t2va",
                "brief": "x",
                "base_prompt": "An existing prompt.",
            },
            "base_prompt",
        ),
        ({"mode": "h3_video_t2va", "brief": "x" * 20001}, "20,000"),
        (
            {
                "mode": "sequence",
                "brief": "x",
                "chunks": [{"duration": 5, "prompt": "old prompt"}],
            },
            "chunk prompts",
        ),
        ({"mode": "sequence", "brief": "x", "chunks": [20]}, "whole number"),
    ],
)
def test_generate_validates_the_contract(client, monkeypatch, body, fragment):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    response = client.post("/v2/prompt-writer/generate", json=body)
    assert response.status_code == 400
    assert fragment.lower() in response.json()["detail"].lower()
    assert fake_queue.calls == []


def test_generate_submits_the_job_with_user_scope(client, monkeypatch):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    monkeypatch.setattr(
        app_module,
        "_available_guardian_model_ids",
        AsyncMock(return_value=["dummy.test/qwen4-override", "openrouter/paid/model"]),
    )
    response = client.post(
        "/v2/prompt-writer/generate",
        json={
            "mode": "h3_video_i2va",
            "brief": "  Continue from the photo.  ",
            "duration_s": 6,
            "aspect_ratio": "9:16",
            "references": [
                {
                    "kind": "image",
                    "url": "/user/media/images/a.png",
                    "role": "first frame",
                }
            ],
            "model": "dummy.test/qwen4-override",
            "refine_instruction": None,
            "base_prompt": None,
        },
    )
    assert response.status_code == 200
    assert response.json() == {"job_id": "llm_testjob", "queue_position": 0}
    request_data, user_id = fake_queue.calls[0]
    assert user_id == "user-1"
    assert request_data["task"] == "prompt_writer"
    assert request_data["mode"] == "h3_video_i2va"
    assert request_data["brief"] == "Continue from the photo."
    assert request_data["duration_s"] == 6.0
    assert request_data["aspect_ratio"] == "9:16"
    assert request_data["model"] == "dummy.test/qwen4-override"
    assert request_data["references"][0] == {
        "kind": "image",
        "url": "/user/media/images/a.png",
        "folder": "images",
        "filename": "a.png",
        "role": "first frame",
        "name": None,
    }
    assert request_data["user_id"] == "user-1"


def test_generate_accepts_image_edit_text_only_refine(client, monkeypatch):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    response = client.post(
        "/v2/prompt-writer/generate",
        json={
            "mode": "h3_image_edit",
            "brief": "",
            "base_prompt": "Edit <Picture 1> to add a blue scarf.",
            "refine_instruction": "Make the scarf green.",
        },
    )
    assert response.status_code == 200
    request_data, _user_id = fake_queue.calls[0]
    assert request_data["references"] == []
    assert request_data["base_prompt"] == "Edit <Picture 1> to add a blue scarf."
    assert request_data["refine_instruction"] == "Make the scarf green."


def test_generate_accepts_sequence_null_chunk_prompt(client, monkeypatch):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    response = client.post(
        "/v2/prompt-writer/generate",
        json={
            "mode": "sequence",
            "brief": "x",
            "chunks": [{"duration": 5, "prompt": None}],
        },
    )
    assert response.status_code == 200
    request_data, _user_id = fake_queue.calls[0]
    assert request_data["mode"] == "sequence"


def test_generate_accepts_missing_brief_for_lyrics_instruction(client, monkeypatch):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    response = client.post(
        "/v2/prompt-writer/generate",
        json={
            "mode": "music3_lyrics",
            "refine_instruction": "Write a cheerful song about sunrise.",
        },
    )
    assert response.status_code == 200
    request_data, _user_id = fake_queue.calls[0]
    assert request_data["brief"] == ""
    assert request_data["mode"] == "music3_lyrics"


def test_generate_rejects_an_unlisted_model_override(client, monkeypatch):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    monkeypatch.setattr(
        app_module,
        "_available_guardian_model_ids",
        AsyncMock(return_value=["dummy.test/qwen4-override", "openrouter/paid/model"]),
    )
    response = client.post(
        "/v2/prompt-writer/generate",
        json={
            "mode": "h3_video_t2va",
            "brief": "A baker opens his shop.",
            "model": "openrouter/paid/model",
        },
    )
    assert response.status_code == 400
    assert "model" in response.json()["detail"].lower()
    assert fake_queue.calls == []


def test_generate_rejects_an_explicit_model_missing_from_a_successful_listing(
    client, monkeypatch
):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    monkeypatch.setattr(
        app_module, "_available_guardian_model_ids", AsyncMock(return_value=[])
    )
    response = client.post(
        "/v2/prompt-writer/generate",
        json={
            "mode": "h3_video_t2va",
            "brief": "A baker opens his shop.",
            "model": "dummy.test/qwen4-override",
        },
    )
    assert response.status_code == 400
    assert "not available" in response.json()["detail"].lower()
    assert fake_queue.calls == []


def test_generate_allows_an_explicit_model_when_guardian_listing_fails(
    client, monkeypatch
):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    monkeypatch.setattr(
        app_module, "_available_guardian_model_ids", AsyncMock(return_value=None)
    )
    response = client.post(
        "/v2/prompt-writer/generate",
        json={
            "mode": "h3_video_t2va",
            "brief": "A baker opens his shop.",
            "model": "dummy.test/qwen4-override",
        },
    )
    assert response.status_code == 200
    request_data, _user_id = fake_queue.calls[0]
    assert request_data["model"] == "dummy.test/qwen4-override"


def test_generate_requires_a_configured_prompt_model_when_none_requested(
    client, monkeypatch
):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    monkeypatch.delenv("H3_PROMPT_MODEL", raising=False)
    response = client.post(
        "/v2/prompt-writer/generate",
        json={"mode": "h3_video_t2va", "brief": "A baker opens his shop."},
    )
    assert response.status_code == 503
    assert "no prompt model" in response.json()["detail"].lower()
    assert fake_queue.calls == []


def test_generate_pins_the_configured_default_model_in_the_job(client, monkeypatch):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    response = client.post(
        "/v2/prompt-writer/generate",
        json={"mode": "h3_video_t2va", "brief": "A baker opens his shop."},
    )
    assert response.status_code == 200
    request_data, _user_id = fake_queue.calls[0]
    assert request_data["model"] == "dummy.test/h3-model"


def test_generate_requires_the_queue(client, monkeypatch):
    monkeypatch.setattr(app_module, "llm_queue_manager", None)
    response = client.post(
        "/v2/prompt-writer/generate", json={"mode": "h3_video_t2va", "brief": "x"}
    )
    assert response.status_code == 503


def test_generate_prompt_writer_rejects_huge_chunk_duration(client, monkeypatch):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    response = client.post(
        "/v2/prompt-writer/generate",
        json={"mode": "sequence", "brief": "x", "chunks": [10**400]},
    )
    assert response.status_code == 400
    assert "duration" in response.json()["detail"].lower()


def test_generate_prompt_writer_normalizes_lone_surrogate_reference_name(
    client, monkeypatch
):
    fake_queue = _FakeQueue()
    monkeypatch.setattr(app_module, "llm_queue_manager", fake_queue)
    payload = json.dumps(
        {
            "mode": "h3_video_reference",
            "brief": "A red square on a table.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [
                {
                    "kind": "image",
                    "url": "/user/media/images/a.png",
                    "name": "Bad \ud800 name",
                }
            ],
        },
        ensure_ascii=True,
    ).encode("ascii")
    response = client.post(
        "/v2/prompt-writer/generate",
        content=payload,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 200
    request_data, _user_id = fake_queue.calls[0]
    assert request_data["references"][0]["name"] == "Bad \ufffd name"


def test_real_queue_accepts_prompt_writer_payload_without_input(client, monkeypatch):
    from llm_queue import LLMQueueManager

    manager = LLMQueueManager()
    monkeypatch.setattr(app_module, "llm_queue_manager", manager)
    response = client.post(
        "/v2/prompt-writer/generate",
        json={"mode": "h3_video_t2va", "brief": "A baker opens his shop."},
    )
    assert response.status_code == 200
    job = manager.get_job(response.json()["job_id"])
    assert job is not None
    assert job.request_data["task"] == "prompt_writer"
    assert "input" not in job.request_data
    assert job.status == "queued"


def test_llm_job_endpoint_scopes_jobs_to_their_owner(client, monkeypatch):
    from llm_queue import LLMQueueManager

    manager = LLMQueueManager()
    monkeypatch.setattr(app_module, "llm_queue_manager", manager)
    job = manager.submit({"input": "x"}, user_id="user-1")
    assert client.get(f"/llm-job/{job.job_id}").status_code == 200
    app_module.app.dependency_overrides[app_module.get_current_user] = (
        lambda: OTHER_USER
    )
    assert client.get(f"/llm-job/{job.job_id}").status_code == 404


def test_llm_queue_marks_a_failing_prompt_writer_job_failed():
    from llm_queue import LLMQueueManager

    async def processor(_request):
        raise RuntimeError("MEDIA_NOT_FOUND: uploaded reference is missing")

    manager = LLMQueueManager()
    job = manager.submit({"task": "prompt_writer", "input": "x"}, user_id="user-1")
    asyncio.run(manager.process_next(processor))
    assert job.status == "failed"
    assert "MEDIA_NOT_FOUND" in (job.error or "")


def test_effective_vision_model_reads_the_current_env_after_import(monkeypatch):
    monkeypatch.setenv("VISION_MODEL", "env.test/late-vision")
    assert app_module._effective_vision_model({}) == "env.test/late-vision"


def test_effective_llm_and_h3_models_read_the_current_env_after_import(monkeypatch):
    monkeypatch.setenv("GUARDIAN_MODEL", "env.test/late-llm")
    monkeypatch.setenv("H3_PROMPT_MODEL", "env.test/late-h3")
    assert app_module._effective_llm_model({}) == "env.test/late-llm"
    assert app_module._effective_h3_prompt_model({}) == "env.test/late-h3"
    assert (
        app_module._effective_llm_model({"llm_model": "saved.test/llm"})
        == "saved.test/llm"
    )
    assert (
        app_module._effective_h3_prompt_model({"h3_prompt_model": "saved.test/h3"})
        == "saved.test/h3"
    )


@pytest.mark.parametrize("duration", [20, 0, float("inf"), float("nan"), True, 10**400])
def test_legacy_h3_prompt_rejects_invalid_duration(client, caplog, duration):
    caplog.set_level(logging.WARNING)
    result = asyncio.run(
        app_module.generate_prompt_with_llm(
            "A baker opens his shop.",
            None,
            "expand",
            False,
            target_model=app_module.TARGET_MINIMAX_H3,
            duration_s=duration,
        )
    )
    assert result is None
    assert "Invalid H3 prompt duration_s" in caplog.text


def test_legacy_generate_job_with_invalid_duration_falls_back_to_template(
    client, caplog
):
    caplog.set_level(logging.WARNING)
    result = asyncio.run(
        app_module._process_llm_job(
            {
                "input": "A baker opens his shop at sunrise.",
                "style": None,
                "mode": "expand",
                "include_negative": True,
                "include_motion": False,
                "use_llm": True,
                "model": None,
                "refine_instruction": None,
                "nsfw_intensity": None,
                "target_model": app_module.TARGET_MINIMAX_H3,
                "target_i2v": False,
                "randomize": False,
                "scene_seed": None,
                "duration": 0,
                "scene_mode": None,
                "temperature": None,
                "llm_seed": None,
            }
        )
    )
    assert result is not None
    assert "A baker opens his shop at sunrise." in result["prompt"]
    assert "Invalid H3 prompt duration_s" in caplog.text


def test_ollama_status_alias_is_gone():
    paths = {getattr(route, "path", "") for route in app_module.app.routes}
    assert "/ollama/status" not in paths
    assert "/guardian/status" in paths


# ── Worker integration (mocked Guardian + storage) ────────────────────────────


def _normalized_request(**overrides):
    from generation.prompt_writer.modes import validate_writer_request

    body = {
        "mode": "h3_video_t2va",
        "brief": "A baker opens his shop.",
        "duration_s": 5,
        "aspect_ratio": "16:9",
        "references": [],
    }
    body.update(overrides)
    return validate_writer_request(body)


def test_worker_runs_t2va_through_guardian(client, monkeypatch):
    complete = AsyncMock(
        return_value={"content": VALID_T2VA, "finish_reason": "stop", "usage": {}}
    )
    monkeypatch.setattr(app_module, "_guardian_chat_completion", complete)
    request_data = {
        "task": "prompt_writer",
        **_normalized_request(),
        "user_id": "user-1",
    }
    result = asyncio.run(app_module._process_prompt_writer_job(request_data))
    assert result["prompt"] == VALID_T2VA
    assert result["mode"] == "h3_video_t2va"
    assert result["model"] == "dummy.test/h3-model"
    assert result["llm_used"] is True
    assert result["negative_prompt"] == ""
    assert result["motion_prompt"] == ""
    assert result["references_analyzed"] == 0
    assert result["reference_analyses"] == []
    messages = complete.call_args.args[0]
    assert messages[0]["role"] == "system"
    assert "integrated_multimodal_description" in messages[0]["content"]
    assert "A baker opens his shop." in messages[1]["content"]
    assert complete.call_args.args[1] == "dummy.test/h3-model"
    assert complete.call_args.kwargs["temperature"] == 1.0
    assert complete.call_args.kwargs["top_p"] == 0.95


def test_worker_analyzes_image_video_and_never_audio(client, monkeypatch):
    storage_calls = []
    exists_calls = []

    class _FakeStorage:
        def get_user_media(self, user_id, media_type, filename):
            storage_calls.append((user_id, media_type, filename))
            if media_type == "images":
                return _png_bytes()
            if media_type == "videos":
                return b"video-bytes"
            return b"audio-bytes"

        def user_media_exists(self, user_id, media_type, filename):
            exists_calls.append((user_id, media_type, filename))
            return True

    monkeypatch.setattr(app_module, "get_storage_client", lambda: _FakeStorage())
    analyze = AsyncMock(side_effect=["A red square.", "A dancer turns left to right."])
    monkeypatch.setattr(app_module, "analyze_image_with_vision", analyze)

    def fake_extract(data, **kwargs):
        return {
            "duration": 3.0,
            "frames": [{"timestamp": 0.0}, {"timestamp": 1.5}, {"timestamp": 2.9}],
            "contact_sheet_bytes": _jpeg_bytes(),
            "contact_sheet_width": 384,
            "contact_sheet_height": 512,
        }

    monkeypatch.setattr(pipeline, "extract_video_frames", fake_extract)
    complete = AsyncMock(
        return_value={"content": VALID_REFERENCE, "finish_reason": "stop", "usage": {}}
    )
    monkeypatch.setattr(app_module, "_guardian_chat_completion", complete)
    request_data = {
        "task": "prompt_writer",
        **_normalized_request(
            mode="h3_video_reference",
            brief="A red square on a table with a dancer's motion.",
            references=[
                {
                    "kind": "image",
                    "url": "/user/media/images/square.png",
                    "name": "Square",
                },
                {
                    "kind": "video",
                    "url": "/user/media/videos/dance.mp4",
                    "role": "motion only",
                },
                {"kind": "audio", "url": "/user/media/audio/wind.wav", "role": "wind"},
            ],
        ),
        "user_id": "user-1",
    }
    result = asyncio.run(app_module._process_prompt_writer_job(request_data))
    assert result["prompt"] == VALID_REFERENCE
    assert result["mode"] == "h3_video_reference"
    assert result["references_analyzed"] == 2
    by_reference = {item["reference"]: item for item in result["reference_analyses"]}
    assert by_reference["<Picture 1>"]["analyzed"] is True
    assert by_reference["<Picture 1>"]["analysis"] == "A red square."
    assert by_reference["<Video 1>"]["analyzed"] is True
    assert by_reference["<Video 1>"]["frames"] == [0.0, 1.5, 2.9]
    assert by_reference["<Audio 1>"]["analyzed"] is False
    assert by_reference["<Audio 1>"]["declared_only"] is True
    assert storage_calls == [
        ("user-1", "images", "square.png"),
        ("user-1", "videos", "dance.mp4"),
    ]
    assert exists_calls == [
        ("user-1", "audio", "wind.wav"),
    ]
    assert analyze.await_count == 2
    first_prompt = analyze.await_args_list[0].args[1]
    assert "<Picture 1>" in first_prompt
    second_prompt = analyze.await_args_list[1].args[1]
    assert "<Video 1>" in second_prompt
    assert "cell 1 = 0.00s" in second_prompt
    assert "motion only" in second_prompt
    # Both analyses reach the Writer prompt manifest.
    writer_user = complete.call_args.args[0][1]["content"]
    assert "A red square." in writer_user
    assert "A dancer turns left to right." in writer_user
    assert "not analyzed by the local model" in writer_user


# ── Legacy /generate-prompt H3 reroute ────────────────────────────────────────


def test_generate_prompt_minimax_h3_routes_through_vendored_writer(client, monkeypatch):
    complete = AsyncMock(
        return_value={"content": VALID_T2VA, "finish_reason": "stop", "usage": {}}
    )
    monkeypatch.setattr(app_module, "_guardian_chat_completion", complete)
    result = asyncio.run(
        app_module.generate_prompt_with_llm(
            "A baker opens his shop.",
            "cinematic",
            "expand",
            False,
            target_model="minimax_h3",
            duration_s=5.0,
        )
    )
    assert result["prompt"] == VALID_T2VA
    assert result["negative_prompt"] == ""
    assert result["motion_prompt"] == ""
    assert result["llm_model"] == "dummy.test/h3-model"
    assert result["llm_used"] is True
    messages = complete.call_args.args[0]
    system = messages[0]["content"]
    assert "MiniMax H3" in system
    assert (
        "official_minimax_h3_guide" not in system
    )  # collapsed into one system message
    assert "Creative brief:" in messages[1]["content"]
    assert "A baker opens his shop." in messages[1]["content"]


def test_generate_prompt_minimax_h3_refine_uses_current_prompt(client, monkeypatch):
    complete = AsyncMock(
        return_value={"content": VALID_T2VA, "finish_reason": "stop", "usage": {}}
    )
    monkeypatch.setattr(app_module, "_guardian_chat_completion", complete)
    current = "integrated_multimodal_description: [Shot 1] A baker opens his shop."
    result = asyncio.run(
        app_module.generate_prompt_with_llm(
            current,
            None,
            "refine",
            False,
            refine_instruction="Make it slower.",
            target_model="minimax_h3",
            duration_s=5.0,
        )
    )
    assert result["prompt"] == VALID_T2VA
    user = complete.call_args.args[0][1]["content"]
    assert "Current prompt:" in user
    assert current in user
    assert user.count(current) == 1
    assert "Make it slower." in user


def test_generate_prompt_minimax_h3_reports_fallback_on_guardian_failure(
    client, monkeypatch
):
    monkeypatch.setattr(
        app_module,
        "_guardian_chat_completion",
        AsyncMock(side_effect=RuntimeError("Guardian is not reachable")),
    )
    result = asyncio.run(
        app_module._process_llm_job(
            {
                "input": "A baker opens his shop.",
                "style": None,
                "mode": "expand",
                "include_negative": False,
                "include_motion": False,
                "use_llm": True,
                "target_model": "minimax_h3",
            }
        )
    )
    assert result["llm_used"] is False
    assert result["prompt"] == "A baker opens his shop."
    assert result["negative_prompt"] == ""


def test_generate_prompt_minimax_h3_forwards_style_and_motion(client, monkeypatch):
    complete = AsyncMock(
        return_value={"content": VALID_T2VA, "finish_reason": "stop", "usage": {}}
    )
    monkeypatch.setattr(app_module, "_guardian_chat_completion", complete)
    asyncio.run(
        app_module.generate_prompt_with_llm(
            "A baker opens his shop.",
            "cinematic",
            "expand",
            True,
            target_model="minimax_h3",
            duration_s=5.0,
        )
    )
    user = complete.call_args.args[0][-1]["content"]
    assert "Style requested: cinematic" in user
    assert "Include camera motion/animation descriptions." in user

    complete.reset_mock()
    current = "integrated_multimodal_description: [Shot 1] A baker opens his shop."
    asyncio.run(
        app_module.generate_prompt_with_llm(
            current,
            "anime",
            "refine",
            True,
            refine_instruction="Make it slower.",
            target_model="minimax_h3",
            duration_s=5.0,
        )
    )
    refined_user = complete.call_args.args[0][-1]["content"]
    assert "Style requested: anime" in refined_user
    assert "Include camera motion/animation descriptions." in refined_user
    assert current in refined_user


def test_generate_prompt_minimax_h3_refine_near_limit_instruction_reaches_llm(
    client, monkeypatch
):
    complete = AsyncMock(
        return_value={"content": VALID_T2VA, "finish_reason": "stop", "usage": {}}
    )
    monkeypatch.setattr(app_module, "_guardian_chat_completion", complete)
    refined = asyncio.run(
        app_module.generate_prompt_with_llm(
            "A baker opens his shop.",
            "cinematic",
            "refine",
            False,
            refine_instruction="x" * 1_995,
            target_model="minimax_h3",
            duration_s=5.0,
        )
    )
    assert refined is not None
    assert refined["prompt"] == VALID_T2VA
    assert complete.await_count == 1
    user = complete.call_args.args[0][-1]["content"]
    brief_part, revision_part = user.split("Revision instruction:\n", 1)
    assert "Style requested: cinematic" in brief_part
    assert revision_part.startswith("x" * 1_995)

    current_overflow = asyncio.run(
        app_module.generate_prompt_with_llm(
            "x" * 20_001,
            None,
            "refine",
            False,
            refine_instruction="Make it slower.",
            target_model="minimax_h3",
            duration_s=5.0,
        )
    )
    assert current_overflow is None
    assert complete.await_count == 1


def test_generate_prompt_minimax_h3_validates_and_repairs_output(client, monkeypatch):
    alignment = (
        "For the target video, at 0.00 seconds into the target video, "
        "<Picture 1> (from [Shot 1]) is fully referenced."
    )
    valid = (
        f"{alignment}\n"
        "integrated_multimodal_description:\n"
        "[Shot 1] A baker opens the shop at sunrise.\n\n"
        "overall_soundscape:\nWooden shutters scrape open.\n\n"
        "non_diegetic_music:\nN/A"
    )
    broken = valid.replace(alignment, "A bakery at sunrise.")
    complete = AsyncMock(
        side_effect=[
            {"content": broken, "finish_reason": "stop", "usage": {}},
            {"content": valid, "finish_reason": "stop", "usage": {}},
        ]
    )
    monkeypatch.setattr(app_module, "_guardian_chat_completion", complete)
    result = asyncio.run(
        app_module.generate_prompt_with_llm(
            "A baker opens his shop.",
            None,
            "expand",
            False,
            target_model="minimax_h3",
            target_i2v=True,
            duration_s=5.0,
        )
    )
    assert result["prompt"] == valid
    assert result["llm_model"] == "dummy.test/h3-model"
    assert result["llm_used"] is True
    assert complete.await_count == 2
    assert complete.await_args_list[0].kwargs["temperature"] == 1.0
    assert complete.await_args_list[1].kwargs["temperature"] == 0.2
    repair_messages = complete.await_args_list[1].args[0]
    assert "frame-alignment instruction" in repair_messages[-1]["content"]


# ── Vision helper (multi-image + configured model) ────────────────────────────


class _FakeResponse:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_vision_helpers_use_multimodal_blocks_and_the_configured_model(
    client, monkeypatch
):
    saved = app_module.AI_SETTINGS_FILE
    app_module.save_ai_settings({"vision_model": "dummy.test/vision-config"})
    monkeypatch.setattr(
        guardian_client, "wait_for_comfyui_idle", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        guardian_client, "free_comfyui_vram", AsyncMock(return_value=True)
    )
    calls = []

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            calls.append({"url": url, "json": json})
            return _FakeResponse(
                {
                    "choices": [
                        {"message": {"content": "A red square and a blue circle."}}
                    ]
                }
            )

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _FakeAsyncClient)
    assert saved.exists()
    image = base64.b64encode(_png_bytes()).decode("ascii")
    result = asyncio.run(
        app_module.analyze_images_with_vision(
            [image, image], custom_prompt="Describe both images in order."
        )
    )
    assert result == "A red square and a blue circle."
    body = calls[0]["json"]
    assert body["model"] == "dummy.test/vision-config"
    content = body["messages"][-1]["content"]
    image_blocks = [block for block in content if block["type"] == "image_url"]
    assert len(image_blocks) == 2
    assert image_blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[-1] == {"type": "text", "text": "Describe both images in order."}

    single = asyncio.run(
        app_module.analyze_image_with_vision(image, "What colour is it?")
    )
    assert single == "A red square and a blue circle."
    assert calls[1]["json"]["model"] == "dummy.test/vision-config"
    assert (
        calls[1]["json"]["messages"][-1]["content"][-1]["text"] == "What colour is it?"
    )


def test_vision_helpers_map_exhausted_503_to_retryable_503(client, monkeypatch):
    monkeypatch.setattr(
        guardian_client, "wait_for_comfyui_idle", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        guardian_client, "free_comfyui_vram", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(app_module.asyncio, "sleep", AsyncMock(return_value=None))

    class _Unavailable:
        status_code = 503
        text = "model loading"

        def raise_for_status(self):
            request = app_module.httpx.Request(
                "POST", "http://guardian.test.invalid/v1/chat/completions"
            )
            raise app_module.httpx.HTTPStatusError(
                "Service Unavailable", request=request, response=self
            )

    class _UnavailableClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            return _Unavailable()

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _UnavailableClient)
    with pytest.raises(app_module.HTTPException) as raised:
        asyncio.run(
            app_module.analyze_image_with_vision(
                base64.b64encode(_png_bytes()).decode("ascii"), "What colour is it?"
            )
        )
    assert raised.value.status_code == 503
    assert "still loading" in raised.value.detail


def test_caption_image_requires_a_configured_vision_model(client, monkeypatch):
    monkeypatch.delenv("VISION_MODEL", raising=False)
    response = client.post(
        "/caption-image",
        files={"file": ("image.png", _png_bytes(), "image/png")},
        data={"mode": "brief"},
    )
    assert response.status_code == 503
    assert "No Guardian vision model is configured" in response.json()["detail"]


def test_vision_model_defaults_fall_back_to_env_when_settings_absent(client):
    settings = app_module.load_ai_settings()
    assert settings["h3_prompt_model"] == "dummy.test/h3-model"
    assert settings["vision_model"] == "dummy.test/vision-model"
    assert app_module._effective_h3_prompt_model() == "dummy.test/h3-model"
    assert app_module._effective_vision_model() == "dummy.test/vision-model"


def test_guardian_status_reports_the_saved_llm_model(client, monkeypatch):
    app_module.save_ai_settings({"llm_model": "dummy.test/enhance-saved"})

    class _StatusAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            return _FakeResponse(
                {
                    "data": [
                        {"id": "dummy.test/enhance-saved"},
                        {"id": "dummy.test/vision-model"},
                        {"id": "dummy.test/h3-model"},
                    ]
                }
            )

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _StatusAsyncClient)
    data = client.get("/guardian/status").json()
    assert data["configured_model"] == "dummy.test/enhance-saved"
    assert data["model_available"] is True


def test_generate_prompt_legacy_refine_uses_settings(client, monkeypatch):
    class _RefineResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"prompt": "A refined prompt.", "negative_prompt": "", "motion_prompt": ""}'
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {},
            }

    class _RefineClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            return _RefineResponse()

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _RefineClient)
    result = asyncio.run(
        app_module.generate_prompt_with_llm(
            "A baker opens his shop.",
            None,
            "refine",
            False,
            refine_instruction="Make it slower.",
            duration_s=5.0,
        )
    )
    assert result is not None
    assert result["prompt"] == "A refined prompt."
    assert result["llm_used"] is True


def test_guardian_chat_completion_includes_guardian_error_body(monkeypatch):
    class _ErrorResponse:
        status_code = 404
        text = '{"error": {"message": "model route missing"}}'

        def raise_for_status(self):
            request = app_module.httpx.Request(
                "POST", "http://guardian.test.invalid/v1/chat/completions"
            )
            raise app_module.httpx.HTTPStatusError(
                "Not Found", request=request, response=self
            )

    class _ErrorClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            return _ErrorResponse()

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _ErrorClient)
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(
            app_module._guardian_chat_completion(
                [{"role": "user", "content": "hi"}], "dummy.test/model"
            )
        )
    message = str(raised.value)
    assert "HTTP 404" in message
    assert "model route missing" in message


def test_guardian_chat_completion_includes_body_on_response_error(monkeypatch):
    class _BadResponse:
        status_code = 200
        text = "<html>upstream gateway error</html>"

        def raise_for_status(self):
            return None

        def json(self):
            raise ValueError("not JSON")

    class _BadClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            return _BadResponse()

    monkeypatch.setattr(app_module.httpx, "AsyncClient", _BadClient)
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(
            app_module._guardian_chat_completion(
                [{"role": "user", "content": "hi"}], "dummy.test/model"
            )
        )
    assert "upstream gateway error" in str(raised.value)


def test_guardian_chat_completion_requires_a_configured_base(monkeypatch):
    monkeypatch.setattr(app_module, "GUARDIAN_BASE", "")
    with pytest.raises(app_module.GuardianConfigurationError) as raised:
        asyncio.run(
            app_module._guardian_chat_completion(
                [{"role": "user", "content": "hi"}], "dummy.test/model"
            )
        )
    assert "GUARDIAN_BASE_URL" in str(raised.value)


def test_legacy_h3_generation_surfaces_missing_guardian_base(client, monkeypatch):
    monkeypatch.setattr(app_module, "GUARDIAN_BASE", "")
    monkeypatch.setattr(
        app_module, "_prepare_guardian_inference", AsyncMock(return_value=None)
    )
    with pytest.raises(app_module.GuardianConfigurationError) as raised:
        asyncio.run(
            app_module.generate_prompt_with_llm(
                "A baker opens his shop.",
                None,
                "expand",
                False,
                target_model="minimax_h3",
                duration_s=5.0,
            )
        )
    assert "GUARDIAN_BASE_URL" in str(raised.value)


def test_guardian_status_reports_missing_base_url(client, monkeypatch):
    monkeypatch.setattr(app_module, "GUARDIAN_BASE", "")
    data = client.get("/guardian/status").json()
    assert data["available"] is False
    assert "GUARDIAN_BASE_URL" in data["error"]


def test_guardian_client_disables_vram_calls_without_configured_base(monkeypatch):
    monkeypatch.delenv("GUARDIAN_BASE_URL", raising=False)
    monkeypatch.delenv("GUARDIAN_BASE", raising=False)
    client = guardian_client.GuardianVRAMClient(admin_token="test-token")
    assert client.base_url == ""
    assert client._enabled is False


def test_factory_registers_caption_adapters_without_guardian_base(monkeypatch):
    monkeypatch.delenv("GUARDIAN_BASE_URL", raising=False)
    monkeypatch.delenv("GUARDIAN_BASE", raising=False)
    from src.backend.generation.factory import create_registry

    registry = create_registry()
    assert "local-caption-image" in registry
    adapter = registry.get("local-caption-image")
    with pytest.raises(RuntimeError) as raised:
        adapter._get_guardian()
    assert "GUARDIAN_BASE_URL" in str(raised.value)


def test_factory_caption_adapter_is_callable_when_guardian_configured(monkeypatch):
    monkeypatch.setenv("GUARDIAN_BASE_URL", "http://guardian.test.invalid:11434")
    monkeypatch.delenv("GUARDIAN_BASE", raising=False)
    from src.backend.generation.factory import create_registry
    from src.backend.generation.guardian_caption import GuardianCaptionClient

    registry = create_registry()
    adapter = registry.get("local-caption-image")
    assert callable(adapter._get_guardian)
    client = adapter._get_guardian()
    assert isinstance(client, GuardianCaptionClient)
    assert client.base_url == "http://guardian.test.invalid:11434"
    assert callable(client.caption_image)
    assert callable(client.caption_video)


def test_media_loader_matches_the_real_storage_client_contract():
    from storage_client import StorageClient

    client = object.__new__(StorageClient)
    client.get = lambda bucket, key: f"{bucket}/{key}".encode()
    assert client.get_user_media("user-1", "images", "a.png") == (
        b"users/user-1/images/a.png"
    )
    assert client.get_user_media("user-2", "videos", "clip.mp4") == (
        b"users/user-2/videos/clip.mp4"
    )

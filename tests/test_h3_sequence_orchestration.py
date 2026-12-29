"""Endpoint and orchestration tests for MiniMax-H3 multi-scene sequences."""

import base64
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_module
from auth import User
from generation.h3_sequence import (
    H3SequenceRequest,
    H3SequenceSceneInput,
    H3SequenceStore,
    new_sequence_state,
    validate_h3_sequence_request,
)


def _image(index: int = 0) -> str:
    return (
        "data:image/png;base64," + base64.b64encode(f"image-{index}".encode()).decode()
    )


def _make_user(user_id: str = "user-1") -> User:
    return User(id=user_id, email="u@_.test.invalid", role="user")


@pytest.fixture()
def endpoint_env(monkeypatch, tmp_path):
    store = H3SequenceStore(tmp_path / "h3_sequence_jobs.json")
    check_calls = []

    async def fake_runner(*args, **kwargs):
        return None

    async def fake_check(user, credits):
        check_calls.append((user.id, credits))

    monkeypatch.setattr(app_module, "_h3_sequence_store", store)
    monkeypatch.setattr(app_module, "_v2_gen_router", SimpleNamespace())
    monkeypatch.setattr(app_module, "_run_h3_sequence", fake_runner)
    monkeypatch.setattr(app_module, "_h3_sequence_estimate_credits", lambda *a, **k: 10)
    monkeypatch.setattr(app_module, "check_credits", fake_check)
    monkeypatch.setattr(app_module, "_h3_sequence_tasks", {})

    user = _make_user()
    app_module.app.dependency_overrides[app_module.get_current_user] = lambda: user
    yield TestClient(app_module.app), store, check_calls
    app_module.app.dependency_overrides.pop(app_module.get_current_user, None)


def test_create_and_get_sequence(endpoint_env):
    client, store, check_calls = endpoint_env
    payload = {
        "scenes": [
            {"prompt": "Scene one", "duration_seconds": 5},
            {"prompt": "Scene two", "duration_seconds": 9},
        ],
        "input_images": [_image()],
    }
    response = client.post("/v2/h3/sequence", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["sequence_id"].startswith("h3seq-")
    assert body["status"] == "queued"
    assert body["scene_count"] == 2
    assert body["estimated_credits"] == 10
    assert [scene["frames"] for scene in body["scenes"]] == [124, 226]
    assert check_calls == [("user-1", 10)]

    sequence_id = body["sequence_id"]
    stored = store.get(sequence_id, "user-1")
    assert stored["status"] == "queued"
    assert stored["estimated_credits"] == 10

    fetched = client.get(f"/v2/h3/sequence/{sequence_id}")
    assert fetched.status_code == 200
    assert fetched.json()["sequence_id"] == sequence_id

    # A second active sequence for the same user is rejected.
    again = client.post("/v2/h3/sequence", json=payload)
    assert again.status_code == 409
    assert sequence_id in again.json()["detail"]


def test_sequence_requires_visual_reference_and_owner(endpoint_env):
    client, _store, _check_calls = endpoint_env

    audio_only = client.post(
        "/v2/h3/sequence",
        json={
            "scenes": [
                {"prompt": "One", "duration_seconds": 5},
                {"prompt": "Two", "duration_seconds": 5},
            ],
            "input_audios": [
                "data:audio/wav;base64," + base64.b64encode(b"audio").decode()
            ],
        },
    )
    assert audio_only.status_code == 400
    assert "image or video" in audio_only.json()["detail"].lower()

    created = client.post(
        "/v2/h3/sequence",
        json={
            "scenes": [
                {"prompt": "One", "duration_seconds": 5},
                {"prompt": "Two", "duration_seconds": 5},
            ],
            "input_images": [_image()],
        },
    )
    sequence_id = created.json()["sequence_id"]

    other = _make_user("user-2")
    app_module.app.dependency_overrides[app_module.get_current_user] = lambda: other
    missing = client.get(f"/v2/h3/sequence/{sequence_id}")
    assert missing.status_code == 404


@pytest.fixture()
def runner_env(monkeypatch, tmp_path):
    store = H3SequenceStore(tmp_path / "h3_sequence_jobs.json")
    monkeypatch.setattr(app_module, "_h3_sequence_store", store)
    monkeypatch.setattr(app_module, "_cloud_completed_cache", {})
    monkeypatch.setattr(app_module, "_local_completed_cache", {})
    monkeypatch.setattr(app_module, "active_jobs", {})
    monkeypatch.setattr(app_module, "_h3_sequence_tasks", {})
    return store


def _sequence_request(scenes) -> H3SequenceRequest:
    return H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt=prompt, duration_seconds=duration)
            for prompt, duration in scenes
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
    )


def _seed_state(store: H3SequenceStore, req: H3SequenceRequest) -> str:
    images, videos, audios, scenes = validate_h3_sequence_request(req)
    sequence_id = "h3seq-test-run"
    store.create(
        new_sequence_state(
            sequence_id=sequence_id,
            user_id="user-1",
            req=req,
            scenes=scenes,
        )
    )
    return sequence_id


@pytest.mark.asyncio
async def test_runner_generates_scenes_in_order_and_stitches(runner_env, monkeypatch):
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    req = _sequence_request([("Scene one", 5), ("Scene two", 10)])
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            index = len(calls) + 1
            calls.append(scene_req)
            prompt_id = f"pid-{index}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{index}.mp4",
                "url": f"/user/media/videos/scene{index}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    assert len(calls) == 2
    assert [call.prompt for call in calls] == ["Scene one", "Scene two"]
    assert [call.frames for call in calls] == [124, 243]
    assert all(call.input_images == images for call in calls)

    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert state["credits_used"] == 10
    assert state["progress"]["completed_scenes"] == 2
    assert state["progress"]["completed_duration_seconds"] == 15.0
    assert [scene["status"] for scene in state["scenes"]] == ["completed", "completed"]
    assert state["result"]["storage_path"] == "users/user-1/videos/h3seq-test-run.mp4"


async def _fake_finalize(sequence_id, user):
    return {
        "storage_path": f"users/{user.id}/videos/{sequence_id}.mp4",
        "url": f"/user/media/videos/{sequence_id}.mp4",
        "signed_url": None,
        "filename": f"{sequence_id}.mp4",
        "scene_count": 2,
        "duration_seconds": 15.0,
        "size_bytes": 2048,
    }


@pytest.mark.asyncio
async def test_runner_marks_failed_scene_and_cancels_the_rest(runner_env, monkeypatch):
    req = _sequence_request([("Scene one", 5), ("Scene two", 5), ("Scene three", 5)])
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()

    class FailingRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            index = len(calls) + 1
            calls.append(scene_req)
            if index == 2:
                raise RuntimeError("scenic boom")
            prompt_id = f"pid-{index}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{index}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    monkeypatch.setattr(app_module, "_v2_gen_router", FailingRouter())
    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    state = runner_env.get(sequence_id)
    assert state["status"] == "failed"
    assert "scenic boom" in state["error"]
    assert [scene["status"] for scene in state["scenes"]] == [
        "completed",
        "failed",
        "cancelled",
    ]
    assert state["scenes"][1]["error"] == "scenic boom"
    assert state["credits_used"] == 5
    assert state["result"] is None
    assert len(calls) == 2

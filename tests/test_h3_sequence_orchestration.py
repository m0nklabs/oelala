"""Endpoint and orchestration tests for MiniMax-H3 multi-scene sequences."""

import asyncio
import base64
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import requests
from fastapi.testclient import TestClient

import app as app_module
from auth import User
from generation.adapter import GenerationAdapter
from generation.h3_sequence import (
    H3SequenceRequest,
    H3SequenceSceneInput,
    H3SequenceStore,
    new_sequence_state,
    validate_h3_sequence_request,
)
from generation.registry import AdapterRegistry
from generation.router import GenerationRouter
from generation.types import (
    AdapterConstraints,
    ComputeTarget,
    GenerationResult,
    LoraFormat,
    LoraStackItem,
    MediaType,
    Operation,
)
from media_service import MediaService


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

    async def fake_regenerate(*args, **kwargs):
        return None

    async def fake_check(user, credits):
        check_calls.append((user.id, credits))

    class FakeCostAdapter:
        def cost(self, _req):
            return 7

    router = SimpleNamespace(
        resolve_adapter=lambda _req: FakeCostAdapter(),
        validate_controls=lambda req, _adapter: req,
    )
    monkeypatch.setattr(app_module, "_h3_sequence_store", store)
    monkeypatch.setattr(app_module, "_v2_gen_router", router)
    monkeypatch.setattr(app_module, "_run_h3_sequence", fake_runner)
    monkeypatch.setattr(app_module, "_regenerate_h3_sequence_scene", fake_regenerate)
    monkeypatch.setattr(app_module, "_h3_sequence_estimate_credits", lambda *a, **k: 10)
    monkeypatch.setattr(app_module, "find_ffmpeg_binary", lambda: "/usr/bin/ffmpeg")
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


def test_create_sequence_maps_control_validation_errors_to_400(
    endpoint_env, monkeypatch
):
    client, _store, _check_calls = endpoint_env

    def invalid_controls(*args, **kwargs):
        raise ValueError("adapter rejects these controls")

    monkeypatch.setattr(app_module, "_h3_sequence_estimate_credits", invalid_controls)
    response = client.post(
        "/v2/h3/sequence",
        json={
            "scenes": [
                {"prompt": "One", "duration_seconds": 5},
                {"prompt": "Two", "duration_seconds": 5},
            ],
            "input_images": [_image()],
        },
    )
    assert response.status_code == 400
    assert "adapter rejects these controls" in response.json()["detail"]


def test_create_sequence_requires_ffmpeg(endpoint_env, monkeypatch):
    client, store, check_calls = endpoint_env

    def missing_ffmpeg():
        raise RuntimeError("ffmpeg is not available")

    monkeypatch.setattr(app_module, "find_ffmpeg_binary", missing_ffmpeg)
    response = client.post(
        "/v2/h3/sequence",
        json={
            "scenes": [
                {"prompt": "One", "duration_seconds": 5},
                {"prompt": "Two", "duration_seconds": 5},
            ],
            "input_images": [_image()],
        },
    )
    assert response.status_code == 503
    assert "ffmpeg" in response.json()["detail"].lower()
    assert check_calls == []
    assert store.active_for_user("user-1") is None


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


def test_get_sequence_refreshes_signed_url(endpoint_env, monkeypatch):
    client, store, _check_calls = endpoint_env
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(store, req)

    def mark_completed(job):
        job["status"] = "completed"
        job["result"] = {
            "storage_path": "users/user-1/videos/h3seq-test-run.mp4",
            "url": "/user/media/videos/h3seq-test-run.mp4",
            "signed_url": "https://storage.example.invalid/expired.mp4?sig=old",
            "filename": "h3seq-test-run.mp4",
            "scene_count": 2,
            "duration_seconds": 10.0,
            "size_bytes": 2048,
        }

    store.update(sequence_id, mutator=mark_completed)
    monkeypatch.setattr(
        app_module,
        "get_signed_media_url",
        lambda storage_path, expires_in=3600: (
            f"https://storage.example.invalid/fresh.mp4?expires={expires_in}"
        ),
    )

    response = client.get(f"/v2/h3/sequence/{sequence_id}")
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["signed_url"].endswith("expires=86400")
    assert result["url"] == "/user/media/videos/h3seq-test-run.mp4"
    assert result["storage_path"] == "users/user-1/videos/h3seq-test-run.mp4"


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


def _complete_seeded_scenes(
    store: H3SequenceStore,
    sequence_id: str,
    statuses: tuple[str, ...],
    *,
    sequence_result: dict | None = None,
) -> None:
    def mutate(job):
        job["status"] = "completed"
        for index, status in enumerate(statuses):
            scene = job["scenes"][index]
            scene["status"] = status
            if status == "completed":
                scene["result"] = {
                    "storage_path": f"users/user-1/videos/scene{index}.mp4",
                    "url": f"/user/media/videos/scene{index}.mp4",
                }
        if sequence_result is not None:
            job["result"] = sequence_result

    store.update(sequence_id, mutator=mutate)


def test_sequence_scene_request_uses_configured_fps(monkeypatch):
    monkeypatch.setenv("H3_FPS", "16")
    monkeypatch.setenv("H3_MIN_FRAMES", "50")
    monkeypatch.setenv("H3_MAX_FRAMES", "100")
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    images, videos, audios, scenes = validate_h3_sequence_request(req)

    scene_req = app_module._h3_sequence_scene_request(
        req, scenes[0], images, videos, audios
    )

    assert scene_req.fps == 16
    assert scene_req.frames == scenes[0]["frames"] == 90


def test_sequence_scene_request_forwards_model_variant():
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        model_variant="eros",
    )
    images, videos, audios, scenes = validate_h3_sequence_request(req)

    scene_req = app_module._h3_sequence_scene_request(
        req, scenes[0], images, videos, audios
    )

    assert scene_req.model_variant == "eros"


def test_sequence_scene_request_applies_scene_lora_override_and_inheritance():
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(
                prompt="Scene one",
                duration_seconds=5,
                loras=[LoraStackItem(name="lora-a", strength=0.7)],
            ),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene three", duration_seconds=5, loras=[]),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        loras=[LoraStackItem(name="lora-b", strength=0.5)],
    )
    images, videos, audios, scenes = validate_h3_sequence_request(req)
    resolved = [
        app_module._h3_sequence_scene_request(req, scene, images, videos, audios).loras
        for scene in scenes
    ]

    assert [[lora.name for lora in stack] for stack in resolved] == [
        ["lora-a"],
        ["lora-b"],
        [],
    ]
    assert resolved[0][0].strength == 0.7
    assert resolved[1][0].strength == 0.5

    # A legacy scene dict without the new key inherits the sequence default.
    legacy_scene = {key: value for key, value in scenes[1].items() if key != "loras"}
    legacy_req = app_module._h3_sequence_scene_request(
        req, legacy_scene, images, videos, audios
    )
    assert [lora.name for lora in legacy_req.loras] == ["lora-b"]


def test_sequence_estimate_uses_per_scene_media_overrides(monkeypatch):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(
                prompt="Scene two",
                duration_seconds=5,
                input_images=[_image(7)],
                input_videos=[],
                input_audios=[],
            ),
        ],
        input_images=[_image(0)],
        input_videos=["data:video/mp4;base64,AAAA"],
        adapter_hint="minimax-h3-cloud-r2v",
    )
    images, videos, audios, scenes = validate_h3_sequence_request(req)
    seen = []

    class FakeAdapter:
        def cost(self, scene_req):
            seen.append(scene_req)
            return 3

    router = SimpleNamespace(
        resolve_adapter=lambda _scene_req: FakeAdapter(),
        validate_controls=lambda scene_req, _adapter: scene_req,
    )
    monkeypatch.setattr(app_module, "_v2_gen_router", router)

    total = app_module._h3_sequence_estimate_credits(
        req, scenes, images, videos, audios
    )

    assert total == 6
    assert seen[0].input_images == images
    assert seen[0].input_videos == videos
    assert seen[0].input_audios == audios
    assert seen[1].input_images == [_image(7)]
    assert seen[1].input_videos == []
    assert seen[1].input_audios == []


def test_sequence_endpoint_accepts_model_variant(endpoint_env):
    client, _store, _check_calls = endpoint_env
    response = client.post(
        "/v2/h3/sequence",
        json={
            "scenes": [
                {"prompt": "Scene one", "duration_seconds": 5},
                {"prompt": "Scene two", "duration_seconds": 5},
            ],
            "input_images": [_image()],
            "model_variant": "eros",
        },
    )
    assert response.status_code == 200, response.text


def test_sequence_endpoint_accepts_per_scene_loras(endpoint_env):
    client, store, _check_calls = endpoint_env
    payload = {
        "scenes": [
            {
                "prompt": "Scene one",
                "duration_seconds": 5,
                "loras": [{"name": "lora-a", "strength": 0.7}],
            },
            {"prompt": "Scene two", "duration_seconds": 5, "loras": None},
            {"prompt": "Scene three", "duration_seconds": 5, "loras": []},
        ],
        "input_images": [_image()],
        "loras": [{"name": "lora-b", "strength": 0.5}],
    }

    response = client.post("/v2/h3/sequence", json=payload)
    assert response.status_code == 200, response.text
    sequence_id = response.json()["sequence_id"]
    fetched = client.get(f"/v2/h3/sequence/{sequence_id}")
    assert fetched.status_code == 200

    for state in (store.get(sequence_id, "user-1"), fetched.json()):
        assert state["loras"] == [{"name": "lora-b", "strength": 0.5}]
        assert [scene["loras"] for scene in state["scenes"]] == [
            [{"name": "lora-a", "strength": 0.7}],
            None,
            [],
        ]


def test_sequence_endpoint_accepts_per_scene_media_overrides(endpoint_env):
    client, store, _check_calls = endpoint_env
    payload = {
        "scenes": [
            {"prompt": "Scene one", "duration_seconds": 5},
            {
                "prompt": "Scene two",
                "duration_seconds": 5,
                "input_images": [_image(3)],
                "input_videos": [],
                "input_audios": [],
            },
        ],
        "input_images": [_image(0)],
        "input_videos": ["data:video/mp4;base64,AAAA"],
    }

    response = client.post("/v2/h3/sequence", json=payload)
    assert response.status_code == 200, response.text
    sequence_id = response.json()["sequence_id"]
    fetched = client.get(f"/v2/h3/sequence/{sequence_id}")
    assert fetched.status_code == 200

    state = store.get(sequence_id, "user-1")
    raw = json.dumps(state)
    assert "input_images" not in raw
    assert "data:image" not in raw
    for scene in state["scenes"]:
        assert "input_images" not in scene
        assert "input_videos" not in scene
        assert "input_audios" not in scene


@pytest.mark.asyncio
async def test_create_sequence_endpoint_runs_all_override_payload(
    runner_env, monkeypatch
):
    user = _make_user()
    calls = []

    class FakeCostAdapter:
        def cost(self, _req):
            return 7

    class FakeRouter:
        def resolve_adapter(self, _req):
            return FakeCostAdapter()

        def validate_controls(self, req, _adapter):
            return req

        async def dispatch(self, scene_req, _user, **kwargs):
            index = len(calls) + 1
            calls.append(scene_req)
            prompt_id = f"pid-all-override-{index}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{index}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    async def fake_check_credits(_user, _credits):
        return None

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    monkeypatch.setattr(app_module, "find_ffmpeg_binary", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(app_module, "check_credits", fake_check_credits)
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    app_module.app.dependency_overrides[app_module.get_current_user] = lambda: user

    payload = {
        "scenes": [
            {
                "prompt": "Scene one",
                "duration_seconds": 5,
                "input_images": [_image(1)],
                "input_videos": [],
                "input_audios": [],
            },
            {
                "prompt": "Scene two",
                "duration_seconds": 5,
                "input_images": [_image(2)],
                "input_videos": [],
                "input_audios": [],
            },
        ],
        "input_images": [],
        "input_videos": [],
        "input_audios": [],
    }

    transport = httpx.ASGITransport(app=app_module.app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response = await client.post("/v2/h3/sequence", json=payload)
            assert response.status_code == 200, response.text
            sequence_id = response.json()["sequence_id"]
            for task in list(app_module._h3_sequence_tasks.values()):
                await task
    finally:
        app_module.app.dependency_overrides.pop(app_module.get_current_user, None)

    assert len(calls) == 2
    assert calls[0].input_images == [_image(1)]
    assert calls[0].input_videos == []
    assert calls[0].input_audios == []
    assert calls[1].input_images == [_image(2)]
    assert calls[1].input_videos == []
    assert calls[1].input_audios == []
    state = runner_env.get(sequence_id, "user-1")
    assert state["status"] == "completed"
    assert "data:image" not in json.dumps(state)


def test_sequence_endpoint_maps_per_scene_reference_errors_to_400(endpoint_env):
    client, _store, _check_calls = endpoint_env
    response = client.post(
        "/v2/h3/sequence",
        json={
            "scenes": [
                {"prompt": "Scene one", "duration_seconds": 5},
                {
                    "prompt": "Scene two",
                    "duration_seconds": 5,
                    "input_images": [_image(i) for i in range(10)],
                },
            ],
            "input_images": [_image(0)],
        },
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail.startswith("Scene 2: ")
    assert "at most 9 reference images" in detail


def test_sequence_endpoints_expose_continue_flag_and_eta(endpoint_env):
    client, _store, _check_calls = endpoint_env
    payload = {
        "scenes": [
            {"prompt": "Scene one", "duration_seconds": 5},
            {"prompt": "Scene two", "duration_seconds": 5},
        ],
        "input_images": [_image()],
        "continue_from_previous_frame": True,
    }
    created = client.post("/v2/h3/sequence", json=payload)
    assert created.status_code == 200, created.text
    body = created.json()
    assert body["continue_from_previous_frame"] is True
    assert body["eta"]["available"] is False
    assert body["eta"]["phase"] == "waiting"
    assert body["eta"]["scenes_remaining"] == 2

    fetched = client.get(f"/v2/h3/sequence/{body['sequence_id']}")
    assert fetched.status_code == 200
    job = fetched.json()
    assert job["continue_from_previous_frame"] is True
    assert job["eta"]["available"] is False
    assert job["eta"]["phase"] == "waiting"
    assert job["eta"]["scenes_remaining"] == 2
    assert "eta" not in _store.get(body["sequence_id"], "user-1")

    # Old payloads without the flag still work and default to disabled.
    app_module.app.dependency_overrides[app_module.get_current_user] = lambda: (
        _make_user("user-2")
    )
    legacy = client.post(
        "/v2/h3/sequence",
        json={
            "scenes": [
                {"prompt": "Scene one", "duration_seconds": 5},
                {"prompt": "Scene two", "duration_seconds": 5},
            ],
            "input_images": [_image()],
        },
    )
    assert legacy.status_code == 200, legacy.text
    assert legacy.json()["continue_from_previous_frame"] is False
    legacy_id = legacy.json()["sequence_id"]
    legacy_job = client.get(f"/v2/h3/sequence/{legacy_id}").json()
    assert legacy_job["continue_from_previous_frame"] is False


def test_sequence_endpoint_persists_and_echoes_per_scene_continue_flags(endpoint_env):
    client, store, _check_calls = endpoint_env
    payload = {
        "scenes": [
            {
                "prompt": "Scene one",
                "duration_seconds": 5,
                "continue_from_previous_frame": True,
            },
            {
                "prompt": "Scene two",
                "duration_seconds": 5,
                "continue_from_previous_frame": True,
            },
            {
                "prompt": "Scene three",
                "duration_seconds": 5,
                "continue_from_previous_frame": False,
            },
        ],
        "input_images": [_image()],
    }

    created = client.post("/v2/h3/sequence", json=payload)
    assert created.status_code == 200, created.text
    sequence_id = created.json()["sequence_id"]

    fetched = client.get(f"/v2/h3/sequence/{sequence_id}")
    assert fetched.status_code == 200
    expected = [None, True, False]
    for state in (store.get(sequence_id, "user-1"), fetched.json()):
        assert state["continue_from_previous_frame"] is False
        assert [
            scene["continue_from_previous_frame"] for scene in state["scenes"]
        ] == expected


def test_regenerate_scene_endpoint_rejects_unknown_sequence_and_owner(endpoint_env):
    client, store, _check_calls = endpoint_env
    payload = {"prompt": "New prompt", "input_images": [_image()]}

    missing = client.post(
        "/v2/h3/sequence/h3seq-missing000000/scenes/0/regenerate", json=payload
    )
    assert missing.status_code == 404

    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(store, req)
    _complete_seeded_scenes(store, sequence_id, ("completed", "completed"))

    other = _make_user("user-2")
    app_module.app.dependency_overrides[app_module.get_current_user] = lambda: other
    foreign = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/0/regenerate", json=payload
    )
    assert foreign.status_code == 404


def test_regenerate_scene_endpoint_validates_scene_index_and_references(endpoint_env):
    client, store, _check_calls = endpoint_env
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(store, req)
    _complete_seeded_scenes(store, sequence_id, ("completed", "completed"))

    out_of_range = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/5/regenerate",
        json={"prompt": "New prompt", "input_images": [_image()]},
    )
    assert out_of_range.status_code == 400

    audio_only = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/0/regenerate",
        json={
            "prompt": "New prompt",
            "input_audios": [
                "data:audio/wav;base64," + base64.b64encode(b"audio").decode()
            ],
        },
    )
    assert audio_only.status_code == 400
    assert "image or video" in audio_only.json()["detail"].lower()


def test_regenerate_scene_endpoint_requires_initialized_services(
    endpoint_env, monkeypatch
):
    client, store, _check_calls = endpoint_env
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(store, req)
    _complete_seeded_scenes(store, sequence_id, ("completed", "completed"))
    payload = {"prompt": "New prompt", "input_images": [_image()]}

    monkeypatch.setattr(app_module, "_h3_sequence_store", None)
    no_store = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/0/regenerate", json=payload
    )
    assert no_store.status_code == 503

    monkeypatch.setattr(app_module, "_h3_sequence_store", store)
    monkeypatch.setattr(app_module, "_v2_gen_router", None)
    no_router = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/0/regenerate", json=payload
    )
    assert no_router.status_code == 503


def test_regenerate_scene_endpoint_conflicts_while_active(endpoint_env):
    client, store, _check_calls = endpoint_env
    payload = {"prompt": "New prompt", "input_images": [_image()]}
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(store, req)

    # Seeded state is still queued, so every scene regeneration is rejected.
    active = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/0/regenerate", json=payload
    )
    assert active.status_code == 409

    _complete_seeded_scenes(store, sequence_id, ("completed", "completed"))
    # An in-flight task registered for the sequence also blocks regeneration.
    app_module._h3_sequence_tasks[sequence_id] = object()
    in_flight = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/0/regenerate", json=payload
    )
    assert in_flight.status_code == 409


def test_regenerate_scene_endpoint_requires_other_scenes_completed(endpoint_env):
    client, store, _check_calls = endpoint_env
    payload = {"prompt": "New prompt", "input_images": [_image()]}
    req = _sequence_request([("Scene one", 5), ("Scene two", 5), ("Scene three", 5)])
    sequence_id = _seed_state(store, req)
    _complete_seeded_scenes(store, sequence_id, ("completed", "failed", "completed"))

    # Target scene 2 (index 1) is failed and allowed, but regenerating scene 3
    # is blocked while scene 2 is not completed.
    blocked = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/2/regenerate", json=payload
    )
    assert blocked.status_code == 409
    assert "not completed" in blocked.json()["detail"]

    allowed = client.post(
        f"/v2/h3/sequence/{sequence_id}/scenes/1/regenerate", json=payload
    )
    assert allowed.status_code == 200, allowed.text


@pytest.mark.asyncio
async def test_regenerate_scene_endpoint_updates_state_and_spawns_task(
    endpoint_env, monkeypatch
):
    _client, store, check_calls = endpoint_env
    spawned = []

    async def fake_regenerate(sequence_id, user, scene_index, images, videos, audios):
        spawned.append((sequence_id, user.id, scene_index, images, videos, audios))

    monkeypatch.setattr(app_module, "_regenerate_h3_sequence_scene", fake_regenerate)
    req = _sequence_request([("Scene one", 5), ("Scene two", 10), ("Scene three", 5)])
    sequence_id = _seed_state(store, req)
    _complete_seeded_scenes(
        store,
        sequence_id,
        ("completed", "completed", "completed"),
        sequence_result={
            "storage_path": "users/user-1/videos/h3seq-test-run.mp4",
            "url": "/user/media/videos/h3seq-test-run.mp4",
        },
    )
    old_scene_result = store.get(sequence_id, "user-1")["scenes"][1]["result"]

    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            f"/v2/h3/sequence/{sequence_id}/scenes/1/regenerate",
            json={"prompt": "  New scene two  ", "input_images": [_image(9)]},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        for _ in range(10):
            if spawned:
                break
            await asyncio.sleep(0)

    assert body["sequence_id"] == sequence_id
    assert body["status"] == "running"
    assert body["scene_index"] == 1
    assert body["prompt"] == "New scene two"
    assert body["estimated_credits"] == 7
    assert body["eta"]["available"] is False
    assert body["eta"]["phase"] == "waiting"
    assert body["eta"]["scenes_remaining"] == 1
    assert check_calls == [("user-1", 7)]

    assert len(spawned) == 1
    sid, uid, index, images, videos, audios = spawned[0]
    assert (sid, uid, index) == (sequence_id, "user-1", 1)
    assert images == [_image(9)]
    assert videos == []
    assert audios == []

    state = store.get(sequence_id, "user-1")
    assert state["status"] == "running"
    assert state["current_scene"] == 1
    assert state["error"] is None
    target = state["scenes"][1]
    assert target["prompt"] == "New scene two"
    assert target["status"] == "queued"
    assert target["error"] is None
    assert target["started_at"] is None
    assert target["completed_at"] is None
    assert target["generation_seconds"] is None
    assert target["result"] == old_scene_result
    assert state["progress"]["completed_scenes"] == 2
    assert state["progress"]["completed_duration_seconds"] == 10.0
    assert state["result"]["storage_path"] == ("users/user-1/videos/h3seq-test-run.mp4")


@pytest.mark.asyncio
async def test_regenerate_scene_endpoint_rechecks_state_after_credit_check(
    endpoint_env, monkeypatch
):
    """check_credits awaits I/O: a sequence that turns active during the await
    must be rejected with 409 instead of spawning a second regeneration task."""
    _client, store, _check_calls = endpoint_env
    spawned = []

    async def fake_regenerate(*args, **kwargs):
        spawned.append(args)

    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(store, req)
    _complete_seeded_scenes(store, sequence_id, ("completed", "completed"))

    async def racing_check(_user, _credits):
        def mark_running(job):
            job["status"] = "running"

        store.update(sequence_id, mutator=mark_running)

    monkeypatch.setattr(app_module, "_regenerate_h3_sequence_scene", fake_regenerate)
    monkeypatch.setattr(app_module, "check_credits", racing_check)

    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            f"/v2/h3/sequence/{sequence_id}/scenes/0/regenerate",
            json={"prompt": "New scene one", "input_images": [_image(9)]},
        )

    assert response.status_code == 409, response.text
    assert spawned == []
    assert store.get(sequence_id, "user-1")["scenes"][0]["prompt"] == "Scene one"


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
            if index == 2:
                app_module._cloud_completed_cache[prompt_id] = {
                    "status": "completed",
                    "user_id": user.id,
                    "url": "/user/media/videos/scene2.mp4",
                }
            else:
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


@pytest.mark.asyncio
async def test_runner_dispatches_resolved_per_scene_loras(runner_env, monkeypatch):
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(
                prompt="Scene one",
                duration_seconds=5,
                loras=[LoraStackItem(name="lora-a", strength=0.7)],
            ),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene three", duration_seconds=5, loras=[]),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        loras=[LoraStackItem(name="lora-b", strength=0.5)],
    )
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = f"pid-lora-{len(calls)}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{len(calls)}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    assert [[lora.name for lora in call.loras] for call in calls] == [
        ["lora-a"],
        ["lora-b"],
        [],
    ]
    assert calls[0].loras[0].strength == 0.7
    assert calls[1].loras[0].strength == 0.5
    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert state["loras"] == [{"name": "lora-b", "strength": 0.5}]
    assert [scene["loras"] for scene in state["scenes"]] == [
        [{"name": "lora-a", "strength": 0.7}],
        None,
        [],
    ]


@pytest.mark.asyncio
async def test_runner_dispatches_per_scene_media_overrides(runner_env, monkeypatch):
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    shared_video = "data:video/mp4;base64,AAAA"
    shared_audio = "data:audio/wav;base64,AAAA"
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(
                prompt="Scene two",
                duration_seconds=5,
                input_images=[_image(7)],
                input_videos=[],
                input_audios=[],
            ),
            H3SequenceSceneInput(
                prompt="Scene three", duration_seconds=5, input_images=[]
            ),
        ],
        input_images=[_image(0)],
        input_videos=[shared_video],
        input_audios=[shared_audio],
        adapter_hint="minimax-h3-cloud-r2v",
    )
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            index = len(calls) + 1
            calls.append(scene_req)
            prompt_id = f"pid-media-{index}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{index}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    assert len(calls) == 3
    assert calls[0].input_images == images
    assert calls[0].input_videos == videos
    assert calls[0].input_audios == audios
    assert calls[1].input_images == [_image(7)]
    assert calls[1].input_videos == []
    assert calls[1].input_audios == []
    assert calls[2].input_images == []
    assert calls[2].input_videos == videos
    assert calls[2].input_audios == audios
    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert "data:image" not in json.dumps(state)
    assert "input_images" not in json.dumps(state)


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
async def test_runner_retries_finalize_before_completing(runner_env, monkeypatch):
    monkeypatch.setenv("H3_SEQUENCE_FINALIZE_ATTEMPTS", "3")
    monkeypatch.setenv("H3_SEQUENCE_FINALIZE_RETRY_SECONDS", "0")
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    finalize_calls = []
    user = _make_user()

    class CompletedRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = f"pid-retry-{len(calls)}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{len(calls)}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    async def flaky_finalize(_sequence_id, _user):
        finalize_calls.append(1)
        if len(finalize_calls) < 3:
            raise RuntimeError("transient storage timeout")
        return await _fake_finalize(sequence_id, user)

    monkeypatch.setattr(app_module, "_v2_gen_router", CompletedRouter())
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", flaky_finalize)
    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    state = runner_env.get(sequence_id)
    assert len(finalize_calls) == 3
    assert state["status"] == "completed"
    assert (
        state["result"]["storage_path"] == f"users/{user.id}/videos/{sequence_id}.mp4"
    )


@pytest.mark.asyncio
async def test_runner_preloop_failure_cancels_pending_scenes(runner_env, monkeypatch):
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    user = _make_user()
    monkeypatch.setattr(app_module, "_v2_gen_router", None)

    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    state = runner_env.get(sequence_id)
    assert state["status"] == "failed"
    assert [scene["status"] for scene in state["scenes"]] == ["cancelled", "cancelled"]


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


@pytest.mark.asyncio
async def test_runner_counts_dispatched_credits_when_scene_fails(
    runner_env, monkeypatch
):
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()

    class FailingAfterDispatchRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = f"pid-fail-{len(calls)}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "failed",
                "user_id": user.id,
                "error": "failed after dispatch",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    monkeypatch.setattr(app_module, "_v2_gen_router", FailingAfterDispatchRouter())
    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    state = runner_env.get(sequence_id)
    assert state["status"] == "failed"
    assert "failed after dispatch" in state["error"]
    assert state["credits_used"] == 5
    assert len(calls) == 1


def test_sequence_reader_resolves_lowercase_comfyui_output(monkeypatch, tmp_path):
    output_dir = tmp_path / "comfyui-output"
    output_dir.mkdir()
    (output_dir / "scene.mp4").write_bytes(b"local-clip")
    monkeypatch.setattr(app_module, "COMFYUI_OUTPUT_DIR", output_dir)

    assert (
        app_module._h3_sequence_read_scene_bytes(
            {"output_video": "/comfyui/output/scene.mp4"}, "user-1"
        )
        == b"local-clip"
    )
    assert (
        app_module._h3_sequence_read_scene_bytes(
            {"output_video": "/ComfyUI/output/scene.mp4"}, "user-1"
        )
        == b"local-clip"
    )


@pytest.mark.asyncio
async def test_create_sequence_guard_is_atomic_under_concurrent_posts(
    monkeypatch, tmp_path
):
    store = H3SequenceStore(tmp_path / "h3_sequence_jobs.json")
    arrived = 0
    both_checked = asyncio.Event()
    release = asyncio.Event()

    async def slow_check(user, credits):
        nonlocal arrived
        arrived += 1
        if arrived >= 2:
            both_checked.set()
        await release.wait()

    async def fake_runner(*args, **kwargs):
        return None

    monkeypatch.setattr(app_module, "_h3_sequence_store", store)
    monkeypatch.setattr(app_module, "_v2_gen_router", SimpleNamespace())
    monkeypatch.setattr(app_module, "_run_h3_sequence", fake_runner)
    monkeypatch.setattr(app_module, "_h3_sequence_estimate_credits", lambda *a, **k: 10)
    monkeypatch.setattr(app_module, "check_credits", slow_check)
    monkeypatch.setattr(app_module, "_h3_sequence_tasks", {})
    user = _make_user()
    app_module.app.dependency_overrides[app_module.get_current_user] = lambda: user
    payload = {
        "scenes": [
            {"prompt": "Scene one", "duration_seconds": 5},
            {"prompt": "Scene two", "duration_seconds": 5},
        ],
        "input_images": [_image()],
    }
    transport = httpx.ASGITransport(app=app_module.app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            first = asyncio.create_task(client.post("/v2/h3/sequence", json=payload))
            second = asyncio.create_task(client.post("/v2/h3/sequence", json=payload))
            await asyncio.wait_for(both_checked.wait(), timeout=5)
            release.set()
            responses = await asyncio.gather(first, second)
    finally:
        app_module.app.dependency_overrides.pop(app_module.get_current_user, None)

    assert sorted(response.status_code for response in responses) == [200, 409]
    assert len(store.list_for_user("user-1")) == 1


def test_sequence_storage_target_resolves_compound_user_bucket():
    from storage_client import StorageClient

    target = app_module._h3_sequence_storage_target(
        "users/user-1/videos/scene.mp4", "user-1"
    )
    assert target == ("users/user-1", "videos/scene.mp4")
    storage = object.__new__(StorageClient)
    assert storage._resolve(*target) == ("oelala-users", "user-1/videos/scene.mp4")
    with pytest.raises(RuntimeError, match="another user"):
        app_module._h3_sequence_storage_target(
            "users/user-2/videos/scene.mp4", "user-1"
        )


def test_read_scene_bytes_uses_storage_and_falls_back_when_unavailable(
    monkeypatch, tmp_path
):
    calls = []

    class FailingStorage:
        def get(self, bucket, key):
            calls.append((bucket, key))
            raise RuntimeError("storage down")

    monkeypatch.setattr(app_module, "get_storage_client", lambda: FailingStorage())
    local = tmp_path / "scene.mp4"
    local.write_bytes(b"local-video")
    monkeypatch.setattr(
        app_module,
        "_find_existing_media_path",
        lambda reference: (
            str(local) if reference == "/comfyui/output/scene.mp4" else None
        ),
    )
    data = app_module._h3_sequence_read_scene_bytes(
        {
            "storage_path": "users/user-1/videos/scene.mp4",
            "output_video": "/comfyui/output/scene.mp4",
        },
        "user-1",
    )
    assert data == b"local-video"
    assert calls == [("users/user-1", "videos/scene.mp4")]

    class WorkingStorage:
        def get(self, bucket, key):
            assert (bucket, key) == ("users/user-1", "videos/scene.mp4")
            return b"stored-video"

    monkeypatch.setattr(app_module, "get_storage_client", lambda: WorkingStorage())
    assert (
        app_module._h3_sequence_read_scene_bytes(
            {"storage_path": "users/user-1/videos/scene.mp4"}, "user-1"
        )
        == b"stored-video"
    )


@pytest.mark.asyncio
async def test_finalize_reads_scenes_stitches_and_uploads(monkeypatch, tmp_path):
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    _images, _videos, _audios, scenes = validate_h3_sequence_request(req)
    sequence_id = "h3seq-finalize"
    state = new_sequence_state(
        sequence_id=sequence_id,
        user_id="user-1",
        req=req,
        scenes=scenes,
    )
    for index in range(2):
        state["scenes"][index]["status"] = "completed"
        state["scenes"][index]["result"] = {
            "storage_path": f"users/user-1/videos/scene{index}.mp4"
        }
    store = H3SequenceStore(tmp_path / "h3_sequence_jobs.json")
    store.create(state)
    monkeypatch.setattr(app_module, "_h3_sequence_store", store)

    storage_calls = []

    class FakeStorage:
        def get(self, bucket, key):
            storage_calls.append((bucket, key))
            return f"clip-{key}".encode()

    monkeypatch.setattr(app_module, "get_storage_client", lambda: FakeStorage())

    def fake_stitch(input_paths, output_path):
        assert [path.read_bytes() for path in input_paths] == [
            b"clip-videos/scene0.mp4",
            b"clip-videos/scene1.mp4",
        ]
        Path(output_path).write_bytes(b"stitched")
        return Path(output_path)

    monkeypatch.setattr(app_module, "stitch_videos", fake_stitch)
    uploads = []

    class FakeMediaService:
        async def upload(self, **kwargs):
            uploads.append(kwargs)
            return SimpleNamespace(
                storage_path="users/user-1/videos/h3seq-finalize.mp4"
            )

    monkeypatch.setattr(app_module, "get_media_service", lambda: FakeMediaService())
    monkeypatch.setattr(
        app_module,
        "get_signed_media_url",
        lambda *args, **kwargs: "https://storage.example.invalid/seq.mp4?sig=1",
    )

    result = await app_module._h3_sequence_finalize(sequence_id, _make_user())

    assert storage_calls == [
        ("users/user-1", "videos/scene0.mp4"),
        ("users/user-1", "videos/scene1.mp4"),
    ]
    assert uploads[0]["user_id"] == "user-1"
    assert uploads[0]["generation_type"] == "r2v_sequence"
    assert uploads[0]["idempotency_key"] == sequence_id
    assert result["storage_path"] == "users/user-1/videos/h3seq-finalize.mp4"
    assert result["url"] == "/user/media/videos/h3seq-finalize.mp4"
    assert result["signed_url"] == "https://storage.example.invalid/seq.mp4?sig=1"
    assert result["scene_count"] == 2
    assert result["duration_seconds"] == 10.0
    assert result["size_bytes"] == 8


@pytest.mark.asyncio
async def test_finalize_uses_real_media_service_upload_signature(monkeypatch, tmp_path):
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    _images, _videos, _audios, scenes = validate_h3_sequence_request(req)
    sequence_id = "h3seq-real-upload"
    state = new_sequence_state(
        sequence_id=sequence_id,
        user_id="user-1",
        req=req,
        scenes=scenes,
    )
    for index in range(2):
        state["scenes"][index]["status"] = "completed"
        state["scenes"][index]["result"] = {
            "storage_path": f"users/user-1/videos/scene{index}.mp4"
        }
    store = H3SequenceStore(tmp_path / "h3_sequence_jobs.json")
    store.create(state)
    monkeypatch.setattr(app_module, "_h3_sequence_store", store)

    storage_puts = []

    class FakeStorage:
        def get(self, bucket, key):
            return b"clip"

        def put(self, bucket, key, data, content_type):
            storage_puts.append((bucket, key, data, content_type))
            return {"hash": "abc123"}

    storage = FakeStorage()
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)

    def fake_stitch(input_paths, output_path):
        Path(output_path).write_bytes(b"stitched")
        return Path(output_path)

    monkeypatch.setattr(app_module, "stitch_videos", fake_stitch)
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SERVICE_KEY", "")
    service = MediaService(
        storage_url="http://minio.test.invalid",
        supabase_url="",
        supabase_key="",
    )
    service.supabase_url = ""
    service.supabase_key = None
    service._storage_client = storage
    monkeypatch.setattr(app_module, "get_media_service", lambda: service)
    monkeypatch.setattr(
        app_module,
        "get_signed_media_url",
        lambda *args, **kwargs: "https://storage.example.invalid/seq.mp4?sig=1",
    )

    result = await app_module._h3_sequence_finalize(sequence_id, _make_user())

    assert storage_puts == [
        (
            "users/user-1",
            f"videos/{sequence_id}.mp4",
            b"stitched",
            "video/mp4",
        )
    ]
    assert result["storage_path"] == f"users/user-1/videos/{sequence_id}.mp4"


def test_local_history_error_detection_and_scene_status(monkeypatch):
    assert (
        app_module._local_job_history_error(
            {
                "status": {
                    "status_str": "error",
                    "messages": [
                        ["execution_error", {"exception_message": "CUDA OOM"}]
                    ],
                }
            }
        )
        == "CUDA OOM"
    )
    assert (
        app_module._local_job_history_error(
            {"status": {"status_str": "success", "messages": []}}
        )
        is None
    )
    monkeypatch.setattr(app_module, "_local_completed_cache", {})
    monkeypatch.setattr(app_module, "_cloud_completed_cache", {})
    monkeypatch.setattr(
        app_module,
        "active_jobs",
        {
            "pid-local-fail": {
                "user_id": "user-1",
                "compute_target": "local",
                "status": "failed",
                "error": "local boom",
            }
        },
    )
    status, result = app_module._h3_sequence_scene_status("pid-local-fail", "user-1")
    assert status == "failed"
    assert result["error"] == "local boom"


@pytest.mark.asyncio
async def test_resolve_local_job_result_marks_history_error_failed(monkeypatch):
    prompt_id = "pid-local-history-error"
    monkeypatch.setattr(app_module, "_local_completed_cache", {})
    monkeypatch.setattr(
        app_module,
        "get_comfyui_client",
        lambda: SimpleNamespace(base_url="http://comfy.invalid"),
    )
    monkeypatch.setattr(app_module, "record_generation_complete", lambda *a, **k: None)
    history = {
        prompt_id: {
            "outputs": {},
            "status": {
                "status_str": "error",
                "messages": [["execution_error", {"exception_message": "CUDA OOM"}]],
            },
        }
    }
    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(status_code=200, json=lambda: history),
    )
    result = await app_module._resolve_local_job_result(
        prompt_id,
        {
            "user_id": "user-1",
            "compute_target": "local",
            "status": "running",
            "error": "stale error",
        },
    )
    assert result["status"] == "failed"
    assert "CUDA OOM" in result["error"]
    assert result["error"] != "stale error"
    assert app_module._local_completed_cache[prompt_id]["status"] == "failed"


@pytest.mark.asyncio
async def test_runner_uses_real_router_dispatch_contract(runner_env, monkeypatch):
    class FakeCloudR2VAdapter(GenerationAdapter):
        name = "minimax-h3-cloud-r2v"
        model_family = "minimax_h3"
        supported_ops = {Operation.GENERATE}
        input_types = {
            MediaType.TEXT,
            MediaType.IMAGE,
            MediaType.VIDEO,
            MediaType.AUDIO,
        }
        output_type = MediaType.VIDEO
        compute = ComputeTarget.CLOUD
        lora_format = LoraFormat.SINGLE_STAGE

        def constraints(self):
            return AdapterConstraints(
                max_input_images=9,
                max_input_videos=3,
                max_input_audios=3,
                max_total_inputs=12,
                max_frames=362,
            )

        def build_workflow(self, req):
            return {"test": True}

        def cost(self, req):
            return 5 if (req.frames or 0) <= 124 else 8

        async def execute(self, req, progress_callback=None):
            captured_user_ids.append(req.user_id)
            prompt_id = f"pid-real-{req.frames}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": req.user_id,
                "storage_path": f"users/{req.user_id}/videos/scene-{req.frames}.mp4",
            }
            return GenerationResult(
                prompt_id=prompt_id,
                status="queued_cloud",
                compute_target=ComputeTarget.CLOUD,
                credits_used=0,
                adapter_name=self.name,
            )

    registry = AdapterRegistry()
    registry.register(FakeCloudR2VAdapter())
    captured_user_ids = []
    tracked = []

    async def track_cloud_credits(prompt_id, credits):
        tracked.append((prompt_id, credits))

    router = GenerationRouter(registry, track_cloud_credits_fn=track_cloud_credits)
    monkeypatch.setattr(app_module, "_v2_gen_router", router)
    check_calls = []
    deduct_calls = []

    async def fake_check(user, credits):
        check_calls.append(credits)

    async def fake_deduct(user, amount, job_id, description):
        deduct_calls.append((amount, job_id, description))
        return True

    monkeypatch.setattr(app_module, "check_credits", fake_check)
    monkeypatch.setattr(app_module, "deduct_credits", fake_deduct)
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    req = _sequence_request([("Scene one", 5), ("Scene two", 10)])
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, scenes = validate_h3_sequence_request(req)

    assert (
        app_module._h3_sequence_estimate_credits(req, scenes, images, videos, audios)
        == 13
    )
    await app_module._run_h3_sequence(
        sequence_id, _make_user(), req, images, videos, audios
    )

    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert state["credits_used"] == 13
    assert captured_user_ids == ["user-1", "user-1"]
    assert check_calls == [5, 8]
    assert [entry[0] for entry in deduct_calls] == [5, 8]
    assert [entry[1] for entry in tracked] == [5, 8]


@pytest.mark.asyncio
async def test_runner_tracks_local_adapter_jobs_through_real_dispatch(
    runner_env, monkeypatch
):
    registered = []

    class FakeClient:
        def register_job(self, **kwargs):
            registered.append(kwargs)

    fake_client = FakeClient()

    class FakeLocalR2VAdapter(GenerationAdapter):
        name = "minimax-h3-local-r2v"
        model_family = "minimax_h3"
        supported_ops = {Operation.GENERATE}
        input_types = {
            MediaType.TEXT,
            MediaType.IMAGE,
            MediaType.VIDEO,
            MediaType.AUDIO,
        }
        output_type = MediaType.VIDEO
        compute = ComputeTarget.LOCAL
        lora_format = LoraFormat.SINGLE_STAGE

        def __init__(self):
            self._get_comfyui = lambda: fake_client

        def constraints(self):
            return AdapterConstraints(
                max_input_images=9,
                max_input_videos=3,
                max_input_audios=3,
                max_total_inputs=12,
                requires_visual_reference=True,
                max_frames=362,
                allowed_fps=[24],
            )

        def build_workflow(self, req):
            return {"test": True}

        def cost(self, req):
            return 0

        async def execute(self, req, progress_callback=None):
            prompt_id = f"pid-local-{req.frames}"
            app_module._local_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": req.user_id,
                "storage_path": f"users/{req.user_id}/videos/{prompt_id}.mp4",
            }
            return GenerationResult(
                prompt_id=prompt_id,
                status="queued_local",
                compute_target=ComputeTarget.LOCAL,
                credits_used=0,
                adapter_name=self.name,
            )

    registry = AdapterRegistry()
    registry.register(FakeLocalR2VAdapter())
    router = GenerationRouter(
        registry, track_local_job_fn=app_module.track_v2_local_job
    )
    monkeypatch.setattr(app_module, "_v2_gen_router", router)
    check_calls = []

    async def fake_check(user, credits):
        check_calls.append(credits)

    async def fake_deduct(user, amount, job_id, description):
        return True

    monkeypatch.setattr(app_module, "check_credits", fake_check)
    monkeypatch.setattr(app_module, "deduct_credits", fake_deduct)
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=10),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-local-r2v",
    )
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)

    await app_module._run_h3_sequence(
        sequence_id, _make_user(), req, images, videos, audios
    )

    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert state["compute_target"] == "local"
    assert state["credits_used"] == 0
    assert check_calls == [0, 0]
    assert [entry["prompt_id"] for entry in registered] == [
        "pid-local-124",
        "pid-local-243",
    ]
    assert [entry["user_id"] for entry in registered] == ["user-1", "user-1"]
    for prompt_id in ("pid-local-124", "pid-local-243"):
        assert app_module.active_jobs[prompt_id]["compute_target"] == "local"
        assert app_module.active_jobs[prompt_id]["user_id"] == "user-1"


@pytest.mark.asyncio
async def test_runner_continues_from_previous_frame(runner_env, monkeypatch):
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        continue_from_previous_frame=True,
    )
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()
    guide = "data:image/png;base64," + base64.b64encode(b"last-frame").decode()
    read_calls = []
    extract_calls = []

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            index = len(calls) + 1
            calls.append(scene_req)
            prompt_id = f"pid-continue-{index}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{index}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    def fake_read(result, user_id):
        read_calls.append((result, user_id))
        return b"previous-video"

    def fake_extract(video_bytes):
        extract_calls.append(video_bytes)
        return guide

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    monkeypatch.setattr(app_module, "_h3_sequence_read_scene_bytes", fake_read)
    monkeypatch.setattr(app_module, "extract_last_frame_data_url", fake_extract)

    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    assert len(calls) == 2
    assert calls[0].guide_image is None
    assert calls[1].guide_image == guide
    assert len(extract_calls) == 1
    assert extract_calls[0] == b"previous-video"
    assert read_calls[0][1] == user.id
    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert state["continue_from_previous_frame"] is True
    assert [scene["continue_from_previous_frame"] for scene in state["scenes"]] == [
        None,
        None,
    ]
    assert state["scenes"][0]["guide_from_previous_scene"] is False
    assert state["scenes"][1]["guide_from_previous_scene"] is True
    assert "data:image" not in json.dumps(state)


async def _run_continue_scenarios(monkeypatch, store, req, *, drop_scene_key=False):
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    sequence_id = _seed_state(store, req)
    if drop_scene_key:
        store.update(
            sequence_id,
            mutator=lambda job: [
                scene.pop("continue_from_previous_frame", None)
                for scene in job["scenes"]
            ],
        )
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    extract_calls = []
    user = _make_user()
    guide = "data:image/png;base64," + base64.b64encode(b"last-frame").decode()

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = f"pid-continue-{len(calls)}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{len(calls)}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    def fake_read(result, user_id):
        return b"previous-video"

    def fake_extract(video_bytes):
        extract_calls.append(video_bytes)
        return guide

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    monkeypatch.setattr(app_module, "_h3_sequence_read_scene_bytes", fake_read)
    monkeypatch.setattr(app_module, "extract_last_frame_data_url", fake_extract)

    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)
    return sequence_id, store.get(sequence_id), calls, extract_calls, guide


@pytest.mark.asyncio
async def test_runner_resolves_per_scene_continue_overrides(runner_env, monkeypatch):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(
                prompt="Scene two",
                duration_seconds=5,
                continue_from_previous_frame=True,
            ),
            H3SequenceSceneInput(
                prompt="Scene three",
                duration_seconds=5,
                continue_from_previous_frame=False,
            ),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        continue_from_previous_frame=False,
    )

    _sid, state, calls, extract_calls, guide = await _run_continue_scenarios(
        monkeypatch, runner_env, req
    )

    assert [call.guide_image for call in calls] == [None, guide, None]
    assert len(extract_calls) == 1
    assert state["status"] == "completed"
    assert state["continue_from_previous_frame"] is False
    assert [scene["continue_from_previous_frame"] for scene in state["scenes"]] == [
        None,
        True,
        False,
    ]
    assert [scene["guide_from_previous_scene"] for scene in state["scenes"]] == [
        False,
        True,
        False,
    ]


@pytest.mark.asyncio
async def test_runner_global_default_applies_unless_scene_disables(
    runner_env, monkeypatch
):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
            H3SequenceSceneInput(
                prompt="Scene three",
                duration_seconds=5,
                continue_from_previous_frame=False,
            ),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        continue_from_previous_frame=True,
    )

    _sid, state, calls, extract_calls, guide = await _run_continue_scenarios(
        monkeypatch, runner_env, req
    )

    assert [call.guide_image for call in calls] == [None, guide, None]
    assert len(extract_calls) == 1
    assert state["continue_from_previous_frame"] is True
    assert [scene["continue_from_previous_frame"] for scene in state["scenes"]] == [
        None,
        None,
        False,
    ]
    assert [scene["guide_from_previous_scene"] for scene in state["scenes"]] == [
        False,
        True,
        False,
    ]


@pytest.mark.asyncio
async def test_runner_never_guides_first_scene_even_if_posted_true(
    runner_env, monkeypatch
):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(
                prompt="Scene one",
                duration_seconds=5,
                continue_from_previous_frame=True,
            ),
            H3SequenceSceneInput(
                prompt="Scene two",
                duration_seconds=5,
                continue_from_previous_frame=True,
            ),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        continue_from_previous_frame=False,
    )

    _sid, state, calls, extract_calls, guide = await _run_continue_scenarios(
        monkeypatch, runner_env, req
    )

    assert [call.guide_image for call in calls] == [None, guide]
    assert len(extract_calls) == 1
    assert state["scenes"][0]["continue_from_previous_frame"] is None
    assert state["scenes"][1]["continue_from_previous_frame"] is True
    assert [scene["guide_from_previous_scene"] for scene in state["scenes"]] == [
        False,
        True,
    ]


@pytest.mark.asyncio
async def test_runner_legacy_scene_state_inherits_sequence_default(
    runner_env, monkeypatch
):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        continue_from_previous_frame=True,
    )

    _sid, state, calls, extract_calls, guide = await _run_continue_scenarios(
        monkeypatch, runner_env, req, drop_scene_key=True
    )

    assert [call.guide_image for call in calls] == [None, guide]
    assert len(extract_calls) == 1
    assert state["continue_from_previous_frame"] is True
    assert [scene["guide_from_previous_scene"] for scene in state["scenes"]] == [
        False,
        True,
    ]


@pytest.mark.asyncio
async def test_runner_without_continue_flag_never_extracts_guide(
    runner_env, monkeypatch
):
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = f"pid-nocontinue-{len(calls)}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{len(calls)}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    def fail_extract(*args, **kwargs):
        raise AssertionError("guide extraction must not run when disabled")

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    monkeypatch.setattr(app_module, "extract_last_frame_data_url", fail_extract)

    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    assert len(calls) == 2
    assert [call.guide_image for call in calls] == [None, None]
    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert all(scene["guide_from_previous_scene"] is False for scene in state["scenes"])


@pytest.mark.asyncio
async def test_runner_extraction_failure_fails_sequence_and_current_scene(
    runner_env, monkeypatch
):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene three", duration_seconds=5),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        continue_from_previous_frame=True,
    )
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = f"pid-extract-{len(calls)}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{len(calls)}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    def fake_read(result, user_id):
        return b"previous-video"

    def failing_extract(video_bytes):
        raise RuntimeError("ffmpeg last-frame extraction failed: bad frame")

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    monkeypatch.setattr(app_module, "_h3_sequence_read_scene_bytes", fake_read)
    monkeypatch.setattr(app_module, "extract_last_frame_data_url", failing_extract)

    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    state = runner_env.get(sequence_id)
    assert state["status"] == "failed"
    assert "could not continue" in state["error"].lower()
    assert "bad frame" in state["error"]
    assert [scene["status"] for scene in state["scenes"]] == [
        "completed",
        "failed",
        "cancelled",
    ]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_runner_records_scene_timing_fields(runner_env, monkeypatch):
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(runner_env, req)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    calls = []
    user = _make_user()

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = f"pid-timing-{len(calls)}"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/scene{len(calls)}.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    await app_module._run_h3_sequence(sequence_id, user, req, images, videos, audios)

    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    for scene in state["scenes"]:
        assert scene["status"] == "completed"
        started = datetime.fromisoformat(scene["started_at"])
        completed = datetime.fromisoformat(scene["completed_at"])
        assert started.tzinfo is not None
        assert completed.tzinfo is not None
        assert completed >= started
        assert isinstance(scene["generation_seconds"], float)
        assert scene["generation_seconds"] >= 0.0


def test_sequence_settings_from_state_falls_back_for_legacy_state():
    legacy = app_module._h3_sequence_settings_from_state(
        {"adapter_hint": "minimax-h3-local-r2v"}
    )
    assert legacy.adapter_hint == "minimax-h3-local-r2v"
    assert legacy.aspect_ratio == "16:9"
    assert legacy.megapixels == 0.4
    assert legacy.quality_mode == "draft"
    assert legacy.steps is None
    assert legacy.seed == -1
    assert legacy.loras == []
    assert legacy.model_variant is None
    assert legacy.continue_from_previous_frame is False

    explicit = app_module._h3_sequence_settings_from_state(
        {
            "adapter_hint": "minimax-h3-cloud-r2v",
            "aspect_ratio": "9:16",
            "megapixels": 0.6,
            "quality_mode": "high",
            "steps": 30,
            "seed": 42,
            "loras": [{"name": "lora-b", "strength": 0.5}],
            "model_variant": "eros",
            "continue_from_previous_frame": True,
        }
    )
    assert explicit.aspect_ratio == "9:16"
    assert explicit.megapixels == 0.6
    assert explicit.quality_mode == "high"
    assert explicit.steps == 30
    assert explicit.seed == 42
    assert explicit.loras == [{"name": "lora-b", "strength": 0.5}]
    assert explicit.model_variant == "eros"
    assert explicit.continue_from_previous_frame is True


def _seed_completed_three_scenes(runner_env, req, *, old_sequence_result=None):
    sequence_id = _seed_state(runner_env, req)

    def prepare_completed(job):
        job["status"] = "completed"
        for index, scene in enumerate(job["scenes"]):
            scene["status"] = "completed"
            scene["result"] = {
                "storage_path": f"users/user-1/videos/scene{index}.mp4",
                "url": f"/user/media/videos/scene{index}.mp4",
            }
        if old_sequence_result is not None:
            job["result"] = old_sequence_result

    runner_env.update(sequence_id, mutator=prepare_completed)
    return sequence_id


@pytest.mark.asyncio
async def test_regenerate_scene_task_dispatches_only_target_and_stitches(
    runner_env, monkeypatch
):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene three", duration_seconds=5),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        continue_from_previous_frame=True,
        aspect_ratio="9:16",
        megapixels=0.6,
        quality_mode="high",
        steps=30,
        seed=42,
        model_variant="eros",
    )
    sequence_id = _seed_completed_three_scenes(
        runner_env,
        req,
        old_sequence_result={
            "storage_path": "users/user-1/videos/old-sequence.mp4",
            "url": "/user/media/videos/old-sequence.mp4",
        },
    )
    runner_env.update(
        sequence_id,
        mutator=lambda job: job["scenes"][1].__setitem__("prompt", "New scene two"),
    )
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    user = _make_user()
    calls = []
    finalize_calls = []
    guide = "data:image/png;base64," + base64.b64encode(b"last-frame").decode()
    read_calls = []
    extract_calls = []

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = "pid-regen-1"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/regenerated-scene.mp4",
                "url": "/user/media/videos/regenerated-scene.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=6)

    async def fake_finalize(sid, _user):
        finalize_calls.append(sid)
        return {
            "storage_path": f"users/{_user.id}/videos/{sid}.mp4",
            "url": f"/user/media/videos/{sid}.mp4",
            "signed_url": None,
            "filename": f"{sid}.mp4",
            "scene_count": 3,
            "duration_seconds": 15.0,
            "size_bytes": 4096,
        }

    def fake_read(result, user_id):
        read_calls.append((result, user_id))
        return b"previous-video"

    def fake_extract(video_bytes):
        extract_calls.append(video_bytes)
        return guide

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", fake_finalize)
    monkeypatch.setattr(app_module, "_h3_sequence_read_scene_bytes", fake_read)
    monkeypatch.setattr(app_module, "extract_last_frame_data_url", fake_extract)

    await app_module._regenerate_h3_sequence_scene(
        sequence_id, user, 1, images, videos, audios
    )

    assert len(calls) == 1
    assert calls[0].prompt == "New scene two"
    assert calls[0].user_id == "user-1"
    assert calls[0].guide_image == guide
    assert calls[0].aspect_ratio == "9:16"
    assert calls[0].megapixels == 0.6
    assert calls[0].quality_mode == "high"
    assert calls[0].steps == 30
    assert calls[0].seed == 42
    assert calls[0].model_variant == "eros"
    assert read_calls == [
        (
            {
                "storage_path": "users/user-1/videos/scene0.mp4",
                "url": "/user/media/videos/scene0.mp4",
            },
            "user-1",
        )
    ]
    assert extract_calls == [b"previous-video"]
    assert finalize_calls == [sequence_id]

    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert state["error"] is None
    assert state["result"]["storage_path"] == (f"users/user-1/videos/{sequence_id}.mp4")
    assert state["credits_used"] == 6
    assert [scene["status"] for scene in state["scenes"]] == [
        "completed",
        "completed",
        "completed",
    ]
    assert state["scenes"][1]["prompt"] == "New scene two"
    assert state["scenes"][1]["result"]["storage_path"] == (
        "users/user-1/videos/regenerated-scene.mp4"
    )
    assert state["scenes"][1]["guide_from_previous_scene"] is True
    assert state["scenes"][0]["result"]["storage_path"] == (
        "users/user-1/videos/scene0.mp4"
    )
    assert state["scenes"][2]["result"]["storage_path"] == (
        "users/user-1/videos/scene2.mp4"
    )
    assert state["progress"]["completed_scenes"] == 3
    assert state["progress"]["completed_duration_seconds"] == 15.0


@pytest.mark.asyncio
async def test_regenerate_scene_sends_resupplied_effective_references(
    runner_env, monkeypatch
):
    req = _sequence_request([("Scene one", 5), ("Scene two", 5)])
    sequence_id = _seed_state(runner_env, req)
    _complete_seeded_scenes(runner_env, sequence_id, ("completed", "completed"))
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", _fake_finalize)
    calls = []
    user = _make_user()
    override_images = [_image(9)]
    override_audios = ["data:audio/wav;base64,AAAA"]

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = "pid-regen-media-1"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/regenerated-scene.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())

    await app_module._regenerate_h3_sequence_scene(
        sequence_id, user, 1, override_images, [], override_audios
    )

    assert len(calls) == 1
    assert calls[0].prompt == "Scene two"
    assert calls[0].input_images == override_images
    assert calls[0].input_videos == []
    assert calls[0].input_audios == override_audios
    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert "data:image" not in json.dumps(state)
    assert "input_images" not in json.dumps(state)


@pytest.mark.asyncio
async def test_regenerate_first_scene_never_extracts_a_guide(runner_env, monkeypatch):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
        continue_from_previous_frame=True,
    )
    sequence_id = _seed_completed_three_scenes(runner_env, req)

    def set_new_prompt(job):
        job["scenes"][0]["prompt"] = "New scene one"

    runner_env.update(sequence_id, mutator=set_new_prompt)
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    user = _make_user()
    calls = []
    finalize_calls = []

    class FakeRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = "pid-regen-first"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "completed",
                "user_id": user.id,
                "storage_path": f"users/{user.id}/videos/regenerated-first.mp4",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=5)

    async def fake_finalize(sid, _user):
        finalize_calls.append(sid)
        return await _fake_finalize(sid, _user)

    def fail_extract(*args, **kwargs):
        raise AssertionError("first scene must never extract a guide frame")

    monkeypatch.setattr(app_module, "_v2_gen_router", FakeRouter())
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", fake_finalize)
    monkeypatch.setattr(app_module, "extract_last_frame_data_url", fail_extract)

    await app_module._regenerate_h3_sequence_scene(
        sequence_id, user, 0, images, videos, audios
    )

    assert len(calls) == 1
    assert calls[0].prompt == "New scene one"
    assert calls[0].guide_image is None
    assert finalize_calls == [sequence_id]
    state = runner_env.get(sequence_id)
    assert state["status"] == "completed"
    assert state["scenes"][0]["guide_from_previous_scene"] is False


@pytest.mark.asyncio
async def test_regenerate_scene_failure_keeps_other_scenes_and_old_result(
    runner_env, monkeypatch
):
    req = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene three", duration_seconds=5),
        ],
        input_images=[_image()],
        adapter_hint="minimax-h3-cloud-r2v",
    )
    sequence_id = _seed_completed_three_scenes(
        runner_env,
        req,
        old_sequence_result={
            "storage_path": "users/user-1/videos/old-sequence.mp4",
            "url": "/user/media/videos/old-sequence.mp4",
        },
    )
    runner_env.update(
        sequence_id,
        mutator=lambda job: job["scenes"][1].__setitem__("prompt", "Broken prompt"),
    )
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    user = _make_user()
    calls = []

    class FailingRouter:
        async def dispatch(self, scene_req, _user, **kwargs):
            calls.append(scene_req)
            prompt_id = "pid-regen-fail"
            app_module._cloud_completed_cache[prompt_id] = {
                "status": "failed",
                "user_id": user.id,
                "error": "new scene boom",
            }
            return SimpleNamespace(prompt_id=prompt_id, credits_used=6)

    async def fail_finalize(*args, **kwargs):
        raise AssertionError("finalize must not run when regeneration fails")

    monkeypatch.setattr(app_module, "_v2_gen_router", FailingRouter())
    monkeypatch.setattr(app_module, "_h3_sequence_finalize", fail_finalize)

    await app_module._regenerate_h3_sequence_scene(
        sequence_id, user, 1, images, videos, audios
    )

    assert len(calls) == 1
    assert calls[0].prompt == "Broken prompt"
    state = runner_env.get(sequence_id)
    assert state["status"] == "failed"
    assert state["error"] == "new scene boom"
    assert state["result"]["storage_path"] == ("users/user-1/videos/old-sequence.mp4")
    assert [scene["status"] for scene in state["scenes"]] == [
        "completed",
        "failed",
        "completed",
    ]
    assert state["scenes"][1]["error"] == "new scene boom"
    assert state["credits_used"] == 6

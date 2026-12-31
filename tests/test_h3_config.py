"""Runtime H3 configuration: defaults, env overrides, validation and consumers."""

import base64

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app as app_module
from generation.adapters.cloud.minimax_h3_r2v import MiniMaxH3CloudR2VAdapter
from generation.adapters.local.minimax_h3_r2v import MiniMaxH3LocalR2VAdapter
from generation.h3_config import (
    DEFAULT_H3_CLOUD_R2V_CREDIT_TIERS,
    DEFAULT_H3_LOCAL_R2V_CREDIT_TIERS,
    get_h3_config,
)
from generation.h3_sequence import (
    H3SequenceRequest,
    H3SequenceSceneInput,
    snap_h3_frames,
    validate_h3_sequence_request,
)
from generation.reference_inputs import normalize_minimax_h3_references
from generation.types import GenerationRequest, MediaType, Operation


def _image(index: int = 0) -> str:
    payload = base64.b64encode(f"image-{index}".encode()).decode()
    return f"data:image/png;base64,{payload}"


def _request(**kwargs) -> GenerationRequest:
    values = {
        "operation": Operation.GENERATE,
        "target_type": MediaType.VIDEO,
        "prompt": "test",
        "input_images": [_image()],
    }
    values.update(kwargs)
    return GenerationRequest(**values)


def test_h3_config_defaults_and_credit_tiers():
    cfg = get_h3_config()
    assert cfg.fps == 24
    assert cfg.frame_step == 17
    assert cfg.frame_offset == 5
    assert (cfg.min_frames, cfg.max_frames) == (124, 362)
    assert (cfg.min_scene_seconds, cfg.max_scene_seconds) == (5.0, 15.0)
    assert (cfg.min_scenes, cfg.max_scenes) == (2, 8)
    assert cfg.max_reference_images == 9
    assert cfg.max_reference_videos == 3
    assert cfg.max_reference_audios == 3
    assert cfg.max_reference_total == 12
    assert cfg.max_reference_total_bytes == 256 * 1024 * 1024
    assert cfg.max_reference_raw_bytes == 190 * 1024 * 1024
    assert cfg.sequence_finalize_attempts == 3
    assert cfg.sequence_finalize_retry_seconds == 2.0
    assert (cfg.min_grid_frames, cfg.max_grid_frames) == (124, 362)
    assert cfg.credits_for_frames("cloud", 124) == 5
    assert cfg.credits_for_frames("cloud", 210) == 8
    assert cfg.credits_for_frames("cloud", 211) == 15
    assert cfg.credits_for_frames("local", 362) == 0
    assert [tier.to_public_dict() for tier in cfg.cloud_credit_tiers] == list(
        DEFAULT_H3_CLOUD_R2V_CREDIT_TIERS
    )
    assert [tier.to_public_dict() for tier in cfg.local_credit_tiers] == list(
        DEFAULT_H3_LOCAL_R2V_CREDIT_TIERS
    )
    public = cfg.to_public_dict()
    assert public["max_reference_images"] == 9
    assert public["max_reference_total_bytes"] == 256 * 1024 * 1024
    assert (public["min_grid_frames"], public["max_grid_frames"]) == (124, 362)
    assert public["credit_tiers"]["cloud"][-1] == {
        "max_frames": None,
        "credits": 15,
    }


def test_h3_config_env_overrides(monkeypatch):
    overrides = {
        "H3_FPS": "16",
        "H3_FRAME_STEP": "10",
        "H3_FRAME_OFFSET": "3",
        "H3_MIN_FRAMES": "50",
        "H3_MAX_FRAMES": "100",
        "H3_SCENE_MIN_SECONDS": "2",
        "H3_SCENE_MAX_SECONDS": "9",
        "H3_SCENE_DEFAULT_SECONDS": "4",
        "H3_SEQUENCE_MIN_SCENES": "3",
        "H3_SEQUENCE_MAX_SCENES": "5",
        "H3_SEQUENCE_MAX_JOBS": "7",
        "H3_SEQUENCE_POLL_INTERVAL": "0.5",
        "H3_SEQUENCE_STATUS_POLL_SECONDS": "1.5",
        "H3_SEQUENCE_SCENE_TIMEOUT_SECONDS": "120",
        "H3_SEQUENCE_MISSING_GRACE_SECONDS": "5",
        "H3_SEQUENCE_FINALIZE_ATTEMPTS": "5",
        "H3_SEQUENCE_FINALIZE_RETRY_SECONDS": "0.25",
        "H3_REFERENCE_MAX_IMAGES": "2",
        "H3_REFERENCE_MAX_VIDEOS": "1",
        "H3_REFERENCE_MAX_AUDIOS": "1",
        "H3_REFERENCE_MAX_TOTAL": "3",
        "H3_REFERENCE_MAX_TOTAL_BYTES": "1000",
        "H3_REFERENCE_MAX_RAW_BYTES": "700",
        "H3_CLOUD_R2V_CREDITS": (
            '[{"max_frames": 50, "credits": 2}, {"max_frames": null, "credits": 9}]'
        ),
        "H3_LOCAL_R2V_CREDITS": "5",
        "H3_DEFAULT_PROMPT": "custom prompt",
    }
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)

    cfg = get_h3_config()
    assert cfg.fps == 16
    assert (cfg.frame_step, cfg.frame_offset) == (10, 3)
    assert (cfg.min_frames, cfg.max_frames) == (50, 100)
    assert (cfg.min_scene_seconds, cfg.max_scene_seconds) == (2.0, 9.0)
    assert cfg.default_scene_seconds == 4.0
    assert (cfg.min_scenes, cfg.max_scenes) == (3, 5)
    assert cfg.sequence_max_jobs == 7
    assert cfg.sequence_poll_interval_seconds == 0.5
    assert cfg.sequence_status_poll_seconds == 1.5
    assert cfg.sequence_scene_timeout_seconds == 120
    assert cfg.sequence_missing_grace_seconds == 5
    assert cfg.sequence_finalize_attempts == 5
    assert cfg.sequence_finalize_retry_seconds == 0.25
    assert (cfg.max_reference_images, cfg.max_reference_videos) == (2, 1)
    assert (cfg.max_reference_audios, cfg.max_reference_total) == (1, 3)
    assert (cfg.max_reference_total_bytes, cfg.max_reference_raw_bytes) == (1000, 700)
    assert cfg.credits_for_frames("cloud", 50) == 2
    assert cfg.credits_for_frames("cloud", 51) == 9
    assert cfg.credits_for_frames("local", 100) == 5
    assert cfg.default_prompt == "custom prompt"
    assert cfg.to_public_dict()["credit_tiers"]["local"] == [
        {"max_frames": None, "credits": 5}
    ]


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("H3_SEQUENCE_MIN_SCENES", "1", "must be >= 2"),
        ("H3_SEQUENCE_MAX_SCENES", "1", "must be >= H3_SEQUENCE_MIN_SCENES"),
        ("H3_SEQUENCE_FINALIZE_ATTEMPTS", "0", "must be >= 1"),
        ("H3_SEQUENCE_FINALIZE_RETRY_SECONDS", "-1", "must be >= 0.0"),
        ("H3_FPS", "abc", "must be an integer"),
        ("H3_FRAME_OFFSET", "17", "must be smaller than H3_FRAME_STEP"),
        ("H3_SCENE_MAX_SECONDS", "4", "must be >= H3_SCENE_MIN_SECONDS"),
        ("H3_SCENE_DEFAULT_SECONDS", "20", "must be between"),
        ("H3_CLOUD_R2V_CREDITS", "[]", "at least one credit tier"),
        ("H3_CLOUD_R2V_CREDITS", '{"credits": 1}', "at least one credit tier"),
        (
            "H3_CLOUD_R2V_CREDITS",
            '[{"max_frames": 100, "credits": 1}]',
            "must omit max_frames",
        ),
        (
            "H3_CLOUD_R2V_CREDITS",
            '[{"max_frames": 100, "credits": 1}, {"max_frames": 100, "credits": 2}]',
            "strictly increase",
        ),
    ],
)
def test_h3_config_rejects_invalid_overrides(monkeypatch, name, value, match):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        get_h3_config()


def test_h3_config_requires_visual_reference_capacity(monkeypatch):
    monkeypatch.setenv("H3_REFERENCE_MAX_IMAGES", "0")
    monkeypatch.setenv("H3_REFERENCE_MAX_VIDEOS", "0")
    with pytest.raises(ValueError, match="at least one image or video"):
        get_h3_config()


def test_reference_and_scene_limits_follow_env(monkeypatch):
    monkeypatch.setenv("H3_REFERENCE_MAX_IMAGES", "1")
    monkeypatch.setenv("H3_REFERENCE_MAX_TOTAL", "1")
    with pytest.raises(ValueError, match="at most 1 reference images"):
        normalize_minimax_h3_references(_request(input_images=[_image(0), _image(1)]))
    assert normalize_minimax_h3_references(_request(input_images=[_image(0)])) == (
        [_image(0)],
        [],
        [],
    )

    monkeypatch.setenv("H3_SCENE_MIN_SECONDS", "2")
    monkeypatch.setenv("H3_SCENE_MAX_SECONDS", "4")
    monkeypatch.setenv("H3_SCENE_DEFAULT_SECONDS", "3")
    monkeypatch.setenv("H3_SEQUENCE_MIN_SCENES", "3")
    monkeypatch.setenv("H3_SEQUENCE_MAX_SCENES", "3")
    assert H3SequenceSceneInput(prompt="one").duration_seconds == 3.0
    with pytest.raises(ValidationError):
        H3SequenceSceneInput(prompt="one", duration_seconds=5)
    with pytest.raises(ValidationError, match="at least 3 scenes"):
        H3SequenceRequest(
            scenes=[
                H3SequenceSceneInput(prompt="one"),
                H3SequenceSceneInput(prompt="two"),
            ]
        )
    valid = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="one"),
            H3SequenceSceneInput(prompt="two"),
            H3SequenceSceneInput(prompt="three"),
        ],
        input_images=[_image()],
    )
    assert len(validate_h3_sequence_request(valid)[3]) == 3

    monkeypatch.setenv("H3_SEQUENCE_MIN_SCENES", "2")
    monkeypatch.setenv("H3_SEQUENCE_MAX_SCENES", "2")
    too_many = H3SequenceRequest(
        scenes=[
            H3SequenceSceneInput(prompt="one"),
            H3SequenceSceneInput(prompt="two"),
            H3SequenceSceneInput(prompt="three"),
        ],
        input_images=[_image()],
    )
    with pytest.raises(ValueError, match="at most 2 scenes"):
        validate_h3_sequence_request(too_many)

    monkeypatch.setenv("H3_FPS", "10")
    monkeypatch.setenv("H3_FRAME_STEP", "10")
    monkeypatch.setenv("H3_FRAME_OFFSET", "3")
    monkeypatch.setenv("H3_MIN_FRAMES", "50")
    monkeypatch.setenv("H3_MAX_FRAMES", "100")
    assert snap_h3_frames(4) == 53
    assert snap_h3_frames(7) == 73
    assert snap_h3_frames(10) == 93


def test_h3_config_rejects_grid_with_no_valid_frames(monkeypatch):
    monkeypatch.setenv("H3_FRAME_STEP", "10")
    monkeypatch.setenv("H3_FRAME_OFFSET", "3")
    monkeypatch.setenv("H3_MIN_FRAMES", "50")
    monkeypatch.setenv("H3_MAX_FRAMES", "52")
    with pytest.raises(ValueError, match="at least one frame"):
        get_h3_config()


def test_adapters_use_runtime_constraints_and_credits(monkeypatch):
    monkeypatch.setenv("H3_FPS", "16")
    monkeypatch.setenv("H3_MIN_FRAMES", "50")
    monkeypatch.setenv("H3_MAX_FRAMES", "100")
    monkeypatch.setenv("H3_REFERENCE_MAX_IMAGES", "2")
    monkeypatch.setenv("H3_REFERENCE_MAX_VIDEOS", "1")
    monkeypatch.setenv("H3_REFERENCE_MAX_AUDIOS", "1")
    monkeypatch.setenv("H3_REFERENCE_MAX_TOTAL", "3")
    monkeypatch.setenv(
        "H3_CLOUD_R2V_CREDITS",
        '[{"max_frames": 60, "credits": 3}, {"max_frames": null, "credits": 7}]',
    )
    monkeypatch.setenv("H3_LOCAL_R2V_CREDITS", "4")

    cloud = MiniMaxH3CloudR2VAdapter()
    local = MiniMaxH3LocalR2VAdapter(comfyui_client_fn=lambda: None)
    for adapter in (cloud, local):
        constraints = adapter.constraints()
        assert constraints.allowed_fps == [16]
        assert constraints.max_frames == 90
        assert constraints.max_input_images == 2
        assert constraints.max_input_videos == 1
        assert constraints.max_input_audios == 1
        assert constraints.max_total_inputs == 3
    assert cloud.cost(_request(frames=60)) == 3
    assert cloud.cost(_request(frames=61)) == 7
    assert local.cost(_request(frames=61)) == 4


def test_h3_config_endpoint_exposes_effective_values(monkeypatch):
    monkeypatch.setenv("H3_SEQUENCE_MAX_SCENES", "4")
    monkeypatch.setenv("H3_LOCAL_R2V_CREDITS", "6")
    client = TestClient(app_module.app)
    response = client.get("/v2/h3/config")
    assert response.status_code == 200
    payload = response.json()
    assert payload["max_scenes"] == 4
    assert payload["max_reference_total_bytes"] == 256 * 1024 * 1024
    assert payload["credit_tiers"]["local"] == [{"max_frames": None, "credits": 6}]

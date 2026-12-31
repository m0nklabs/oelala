"""H3 sequence helpers: limits, frame grid, state store and ffmpeg stitch."""

import base64
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))

from generation.h3_sequence import (  # noqa: E402
    H3SequenceRequest,
    H3SequenceSceneRegenerateRequest,
    H3SequenceSceneInput,
    H3SequenceStore,
    extract_last_frame_data_url,
    find_ffmpeg_binary,
    max_sequence_scenes,
    new_sequence_state,
    normalize_h3_sequence_scene_references,
    resolve_h3_sequence_scene_references,
    sequence_eta,
    snap_h3_frames,
    stitch_videos,
    validate_h3_sequence_request,
)
from generation.types import LoraStackItem  # noqa: E402


def _image(index: int) -> str:
    return (
        "data:image/png;base64," + base64.b64encode(f"image-{index}".encode()).decode()
    )


def _request(**kwargs) -> H3SequenceRequest:
    values = {
        "scenes": [
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=10),
        ],
        "input_images": [_image(0)],
    }
    values.update(kwargs)
    return H3SequenceRequest(**values)


def test_snap_h3_frames_uses_17k_plus_5_grid_and_trained_range():
    assert snap_h3_frames(5) == 124
    assert snap_h3_frames(10) == 243
    assert snap_h3_frames(15) == 362
    assert snap_h3_frames(5.1) == 124
    assert snap_h3_frames(0) == 124


@pytest.mark.parametrize("duration", [4.9, 15.1])
def test_scene_duration_is_bounded(duration):
    with pytest.raises(ValidationError):
        H3SequenceSceneInput(prompt="test", duration_seconds=duration)


def test_validate_sequence_request_accepts_shared_references():
    images, videos, audios, scenes = validate_h3_sequence_request(
        _request(input_images=[_image(i) for i in range(6)], input_videos=[])
    )
    assert len(images) == 6
    assert videos == []
    assert audios == []
    assert [scene["frames"] for scene in scenes] == [124, 243]
    assert [scene["status"] for scene in scenes] == ["pending", "pending"]


def test_request_continue_flag_defaults_false_and_echoes_true():
    assert _request().continue_from_previous_frame is False
    assert _request(continue_from_previous_frame=True).continue_from_previous_frame


def test_scene_input_continue_flag_defaults_none_and_accepts_overrides():
    inherited = H3SequenceSceneInput(prompt="Scene one", duration_seconds=5)
    assert inherited.continue_from_previous_frame is None

    enabled = H3SequenceSceneInput(
        prompt="Scene one", duration_seconds=5, continue_from_previous_frame=True
    )
    assert enabled.continue_from_previous_frame is True

    disabled = H3SequenceSceneInput(
        prompt="Scene one", duration_seconds=5, continue_from_previous_frame=False
    )
    assert disabled.continue_from_previous_frame is False


def test_validate_sequence_request_persists_scene_continue_overrides():
    req = _request(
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
            H3SequenceSceneInput(
                prompt="Scene three",
                duration_seconds=5,
                continue_from_previous_frame=False,
            ),
            H3SequenceSceneInput(prompt="Scene four", duration_seconds=5),
        ]
    )
    _images, _videos, _audios, scenes = validate_h3_sequence_request(req)

    # The first scene has no previous frame and is always normalized to None.
    assert scenes[0]["continue_from_previous_frame"] is None
    assert scenes[1]["continue_from_previous_frame"] is True
    assert scenes[2]["continue_from_previous_frame"] is False
    assert scenes[3]["continue_from_previous_frame"] is None


def test_scene_input_loras_default_none_and_accept_stack_items():
    inherited = H3SequenceSceneInput(prompt="Scene one", duration_seconds=5)
    assert inherited.loras is None

    overridden = H3SequenceSceneInput(
        prompt="Scene one",
        duration_seconds=5,
        loras=[{"name": "lora-a", "strength": 0.75}],
    )
    assert overridden.loras == [LoraStackItem(name="lora-a", strength=0.75)]

    disabled = H3SequenceSceneInput(prompt="Scene one", duration_seconds=5, loras=[])
    assert disabled.loras == []


def test_scene_input_media_defaults_none_and_accepts_overrides():
    inherited = H3SequenceSceneInput(prompt="Scene one", duration_seconds=5)
    assert inherited.input_images is None
    assert inherited.input_videos is None
    assert inherited.input_audios is None

    overridden = H3SequenceSceneInput(
        prompt="Scene one",
        duration_seconds=5,
        input_images=[_image(0)],
        input_videos=["data:video/mp4;base64,AAAA"],
        input_audios=["data:audio/wav;base64,AAAA"],
    )
    assert overridden.input_images == [_image(0)]
    assert overridden.input_videos == ["data:video/mp4;base64,AAAA"]
    assert overridden.input_audios == ["data:audio/wav;base64,AAAA"]

    disabled = H3SequenceSceneInput(
        prompt="Scene one",
        duration_seconds=5,
        input_images=[],
        input_videos=[],
        input_audios=[],
    )
    assert disabled.input_images == []
    assert disabled.input_videos == []
    assert disabled.input_audios == []


def test_resolve_scene_references_inherits_overrides_and_explicit_empty():
    shared_images = [_image(0)]
    shared_videos = ["data:video/mp4;base64,AAAA"]
    shared_audios = ["data:audio/wav;base64,AAAA"]

    inherited = H3SequenceSceneInput(prompt="Scene one", duration_seconds=5)
    assert resolve_h3_sequence_scene_references(
        inherited, shared_images, shared_videos, shared_audios
    ) == (shared_images, shared_videos, shared_audios)

    # Override images only; videos/audio inherit the sequence-level lists.
    override_images = H3SequenceSceneInput(
        prompt="Scene two", duration_seconds=5, input_images=[_image(1)]
    )
    assert resolve_h3_sequence_scene_references(
        override_images, shared_images, shared_videos, shared_audios
    ) == ([_image(1)], shared_videos, shared_audios)

    # An explicit empty list removes that kind while other kinds inherit.
    drop_images = H3SequenceSceneInput(
        prompt="Scene two", duration_seconds=5, input_images=[]
    )
    assert resolve_h3_sequence_scene_references(
        drop_images, shared_images, shared_videos, shared_audios
    ) == ([], shared_videos, shared_audios)

    # Every kind explicitly empty leaves no visual reference: rejected like R2V.
    no_media = H3SequenceSceneInput(
        prompt="Scene two",
        duration_seconds=5,
        input_images=[],
        input_videos=[],
        input_audios=[],
    )
    with pytest.raises(ValueError, match="image or video"):
        resolve_h3_sequence_scene_references(
            no_media, shared_images, shared_videos, shared_audios
        )

    # Legacy singular aliases merge through the existing normalization.
    singular = H3SequenceSceneInput(
        prompt="Scene two",
        duration_seconds=5,
        input_videos=[],
        input_video="data:video/mp4;base64,BBBB",
    )
    assert resolve_h3_sequence_scene_references(
        singular, shared_images, shared_videos, shared_audios
    ) == (shared_images, ["data:video/mp4;base64,BBBB"], shared_audios)

    # A singular-only alias is a per-scene override for that kind: it replaces
    # the shared list instead of inheriting and appending to it.
    singular_video_only = H3SequenceSceneInput(
        prompt="Scene two",
        duration_seconds=5,
        input_video="data:video/mp4;base64,BBBB",
    )
    assert resolve_h3_sequence_scene_references(
        singular_video_only, shared_images, shared_videos, shared_audios
    ) == (shared_images, ["data:video/mp4;base64,BBBB"], shared_audios)

    singular_audio_only = H3SequenceSceneInput(
        prompt="Scene two",
        duration_seconds=5,
        input_audio="data:audio/wav;base64,BBBB",
    )
    assert resolve_h3_sequence_scene_references(
        singular_audio_only, shared_images, shared_videos, shared_audios
    ) == (shared_images, shared_videos, ["data:audio/wav;base64,BBBB"])

    # An explicit plural list still merges the singular alias first.
    plural_and_singular = H3SequenceSceneInput(
        prompt="Scene two",
        duration_seconds=5,
        input_videos=["data:video/mp4;base64,CCCC"],
        input_video="data:video/mp4;base64,BBBB",
    )
    assert resolve_h3_sequence_scene_references(
        plural_and_singular, shared_images, shared_videos, shared_audios
    ) == (
        shared_images,
        ["data:video/mp4;base64,BBBB", "data:video/mp4;base64,CCCC"],
        shared_audios,
    )


def test_validate_sequence_request_singular_scene_alias_overrides_shared_kind():
    shared_videos = [
        "data:video/mp4;base64,AAAA",
        "data:video/mp4;base64,AAAB",
        "data:video/mp4;base64,AAAC",
    ]
    scene_video = "data:video/mp4;base64,BBBB"
    req = _request(
        input_videos=shared_videos,
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(
                prompt="Scene two", duration_seconds=5, input_video=scene_video
            ),
        ],
    )
    images, videos, audios, _scenes = validate_h3_sequence_request(req)
    assert videos == shared_videos
    assert resolve_h3_sequence_scene_references(
        req.scenes[1], images, videos, audios
    ) == ([_image(0)], [scene_video], [])


def test_validate_sequence_request_accepts_per_scene_reference_media():
    req = _request(
        input_images=[_image(0)],
        input_videos=["data:video/mp4;base64,AAAA"],
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(
                prompt="Scene two",
                duration_seconds=5,
                input_images=[_image(1)],
                input_videos=[],
                input_audios=[],
            ),
            H3SequenceSceneInput(
                prompt="Scene three", duration_seconds=5, input_images=[]
            ),
        ],
    )
    images, videos, audios, scenes = validate_h3_sequence_request(req)

    assert images == [_image(0)]
    assert videos == ["data:video/mp4;base64,AAAA"]
    assert audios == []
    for scene in scenes:
        assert "input_images" not in scene
        assert "input_videos" not in scene
        assert "input_audios" not in scene


def test_validate_sequence_request_accepts_all_overrides_without_shared_media():
    req = _request(
        input_images=[],
        scenes=[
            H3SequenceSceneInput(
                prompt="Scene one", duration_seconds=5, input_images=[_image(1)]
            ),
            H3SequenceSceneInput(
                prompt="Scene two",
                duration_seconds=5,
                input_videos=["data:video/mp4;base64,BBBB"],
            ),
        ],
    )
    images, videos, audios, scenes = validate_h3_sequence_request(req)
    assert images == []
    assert videos == []
    assert audios == []
    assert len(scenes) == 2

    # A scene that inherits the empty shared set still fails with its index.
    with pytest.raises(ValueError, match=r"Scene 1: .*image or video"):
        validate_h3_sequence_request(
            _request(
                input_images=[],
                scenes=[
                    H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
                    H3SequenceSceneInput(
                        prompt="Scene two",
                        duration_seconds=5,
                        input_images=[_image(1)],
                    ),
                ],
            )
        )


def test_validate_sequence_request_caps_aggregate_reference_bytes(monkeypatch):
    monkeypatch.setenv("H3_REFERENCE_MAX_TOTAL_BYTES", "200")
    shared_image = "data:image/png;base64," + "A" * 60
    scene_image = "data:image/png;base64," + "B" * 60

    ok_req = _request(
        input_images=[shared_image],
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(
                prompt="Scene two", duration_seconds=5, input_images=[scene_image]
            ),
        ],
    )
    assert validate_h3_sequence_request(ok_req)[0] == [shared_image]

    too_big_req = _request(
        input_images=[shared_image],
        scenes=[
            H3SequenceSceneInput(
                prompt="Scene one", duration_seconds=5, input_images=[scene_image]
            ),
            H3SequenceSceneInput(
                prompt="Scene two", duration_seconds=5, input_images=[scene_image]
            ),
        ],
    )
    with pytest.raises(
        ValueError,
        match="request limit across the shared and per-scene references",
    ):
        validate_h3_sequence_request(too_big_req)


def test_validate_sequence_request_rejects_invalid_per_scene_references(monkeypatch):
    with pytest.raises(ValueError, match=r"Scene 2: .*at most 9 reference images"):
        validate_h3_sequence_request(
            _request(
                scenes=[
                    H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
                    H3SequenceSceneInput(
                        prompt="Scene two",
                        duration_seconds=5,
                        input_images=[_image(i) for i in range(10)],
                    ),
                ]
            )
        )

    with pytest.raises(ValueError, match=r"Scene 2: .*image or video"):
        validate_h3_sequence_request(
            _request(
                scenes=[
                    H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
                    H3SequenceSceneInput(
                        prompt="Scene two",
                        duration_seconds=5,
                        input_images=[],
                        input_audios=["data:audio/wav;base64,AAAA"],
                    ),
                ]
            )
        )

    with pytest.raises(ValueError, match=r"Scene 2: .*12 reference files in total"):
        validate_h3_sequence_request(
            _request(
                scenes=[
                    H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
                    H3SequenceSceneInput(
                        prompt="Scene two",
                        duration_seconds=5,
                        input_images=[_image(i) for i in range(9)],
                        input_videos=[f"data:video/mp4;base64,{i}" for i in range(3)],
                        input_audios=["data:audio/wav;base64,AAAA"],
                    ),
                ]
            )
        )

    monkeypatch.setenv("H3_REFERENCE_MAX_TOTAL_BYTES", "200")
    with pytest.raises(ValueError, match=r"Scene 2: .*too large"):
        validate_h3_sequence_request(
            _request(
                input_images=["data:image/png;base64,AAAA"],
                scenes=[
                    H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
                    H3SequenceSceneInput(
                        prompt="Scene two",
                        duration_seconds=5,
                        input_images=["data:image/png;base64," + "A" * 300],
                    ),
                ],
            )
        )


def test_validate_sequence_request_persists_scene_lora_overrides():
    req = _request(
        scenes=[
            H3SequenceSceneInput(
                prompt="Scene one",
                duration_seconds=5,
                loras=[LoraStackItem(name="lora-a", strength=0.7)],
            ),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5),
            H3SequenceSceneInput(prompt="Scene three", duration_seconds=5, loras=[]),
        ]
    )
    _images, _videos, _audios, scenes = validate_h3_sequence_request(req)

    assert scenes[0]["loras"] == [{"name": "lora-a", "strength": 0.7}]
    assert scenes[1]["loras"] is None
    assert scenes[2]["loras"] == []


def test_sequence_state_persists_default_and_scene_loras():
    req = _request(
        loras=[LoraStackItem(name="lora-default", strength=0.4, high="h", low="l")],
        scenes=[
            H3SequenceSceneInput(
                prompt="Scene one",
                duration_seconds=5,
                loras=[LoraStackItem(name="lora-a", strength=0.7)],
            ),
            H3SequenceSceneInput(prompt="Scene two", duration_seconds=5, loras=[]),
        ],
    )
    _images, _videos, _audios, scenes = validate_h3_sequence_request(req)
    state = new_sequence_state(
        sequence_id="h3seq-loras",
        user_id="user-1",
        req=req,
        scenes=scenes,
    )

    assert state["loras"] == [
        {"name": "lora-default", "strength": 0.4, "high": "h", "low": "l"}
    ]
    assert state["continue_from_previous_frame"] is False
    assert [scene["loras"] for scene in state["scenes"]] == [
        [{"name": "lora-a", "strength": 0.7}],
        [],
    ]
    assert [scene["continue_from_previous_frame"] for scene in state["scenes"]] == [
        None,
        None,
    ]


def test_sequence_state_persists_continue_flag_and_scene_timing_slots():
    req = _request(continue_from_previous_frame=True)
    _images, _videos, _audios, scenes = validate_h3_sequence_request(req)
    state = new_sequence_state(
        sequence_id="h3seq-continue",
        user_id="user-1",
        req=req,
        scenes=scenes,
    )
    assert state["continue_from_previous_frame"] is True
    for scene in state["scenes"]:
        assert scene["started_at"] is None
        assert scene["completed_at"] is None
        assert scene["generation_seconds"] is None
        assert scene["continue_from_previous_frame"] is None
        assert scene["guide_from_previous_scene"] is False


def test_sequence_state_persists_generation_settings():
    req = _request(
        aspect_ratio="9:16",
        megapixels=0.7,
        quality_mode="high",
        steps=30,
        seed=1234,
        model_variant="eros",
    )
    _images, _videos, _audios, scenes = validate_h3_sequence_request(req)
    state = new_sequence_state(
        sequence_id="h3seq-settings",
        user_id="user-1",
        req=req,
        scenes=scenes,
    )

    assert state["aspect_ratio"] == "9:16"
    assert state["megapixels"] == 0.7
    assert state["quality_mode"] == "high"
    assert state["steps"] == 30
    assert state["seed"] == 1234
    assert state["model_variant"] == "eros"

    defaults = new_sequence_state(
        sequence_id="h3seq-settings-defaults",
        user_id="user-1",
        req=_request(),
        scenes=validate_h3_sequence_request(_request())[3],
    )
    assert defaults["aspect_ratio"] == "16:9"
    assert defaults["megapixels"] == 0.4
    assert defaults["quality_mode"] == "draft"
    assert defaults["steps"] is None
    assert defaults["seed"] == -1
    assert defaults["model_variant"] is None


def test_scene_regenerate_request_validates_prompt_and_references():
    with pytest.raises(ValidationError):
        H3SequenceSceneRegenerateRequest(prompt="")
    with pytest.raises(ValidationError):
        H3SequenceSceneRegenerateRequest(prompt="   ")
    with pytest.raises(ValidationError):
        H3SequenceSceneRegenerateRequest(prompt="x" * 8001)

    minimal = H3SequenceSceneRegenerateRequest(prompt="New prompt")
    assert minimal.input_images == []
    assert minimal.input_videos == []
    assert minimal.input_audios == []
    assert minimal.input_video is None
    assert minimal.input_audio is None

    full = H3SequenceSceneRegenerateRequest(
        prompt="New prompt",
        input_images=[_image(0)],
        input_videos=["data:video/mp4;base64,AAAA"],
        input_audios=["data:audio/wav;base64,AAAA"],
        input_video="data:video/mp4;base64,BBBB",
        input_audio="data:audio/wav;base64,BBBB",
    )
    images, videos, audios = normalize_h3_sequence_scene_references(full)
    assert images == [_image(0)]
    assert len(videos) == 2
    assert len(audios) == 2

    with pytest.raises(ValueError, match="image or video"):
        normalize_h3_sequence_scene_references(
            H3SequenceSceneRegenerateRequest(
                prompt="New prompt",
                input_audios=["data:audio/wav;base64,AAAA"],
            )
        )


def test_validate_sequence_request_enforces_promptgen_limits():
    req = _request(input_images=[_image(i) for i in range(10)])
    with pytest.raises(ValueError, match="at most 9 reference images"):
        validate_h3_sequence_request(req)

    with pytest.raises(
        ValueError, match="requires at least one reference image or video"
    ):
        validate_h3_sequence_request(
            _request(input_images=[], input_audios=["data:audio/wav;base64,AAAA"])
        )


def test_validate_sequence_request_rejects_empty_or_invalid_scenes(monkeypatch):
    monkeypatch.setenv("H3_SEQUENCE_MAX_SCENES", "2")
    assert max_sequence_scenes() == 2

    with pytest.raises(ValueError, match="at most 2 scenes"):
        validate_h3_sequence_request(
            _request(
                scenes=[
                    H3SequenceSceneInput(prompt="one"),
                    H3SequenceSceneInput(prompt="two"),
                    H3SequenceSceneInput(prompt="three"),
                ]
            )
        )

    with pytest.raises(ValueError, match="empty scene"):
        validate_h3_sequence_request(
            _request(
                scenes=[
                    H3SequenceSceneInput(prompt="one"),
                    H3SequenceSceneInput(prompt="   "),
                ]
            )
        )

    with pytest.raises(ValueError, match="adapter_hint"):
        validate_h3_sequence_request(_request(adapter_hint="minimax-h3-cloud-i2v"))


def test_sequence_state_does_not_persist_reference_media(tmp_path):
    req = _request()
    images, videos, audios, scenes = validate_h3_sequence_request(req)
    state = new_sequence_state(
        sequence_id="h3seq-test000001",
        user_id="user-1",
        req=req,
        scenes=scenes,
    )
    state_file = tmp_path / "h3_sequence_jobs.json"
    store = H3SequenceStore(state_file)
    store.create(state)
    raw = state_file.read_text()
    assert "input_images" not in raw
    assert "data:image" not in raw
    assert state["loras"] == []
    assert store.get("h3seq-test000001", "user-1")["status"] == "queued"
    assert store.get("h3seq-test000001", "other-user") is None
    assert store.active_for_user("user-1")["sequence_id"] == "h3seq-test000001"
    assert len(images) == 1 and not videos and not audios


def test_sequence_state_does_not_persist_per_scene_reference_media(tmp_path):
    req = _request(
        scenes=[
            H3SequenceSceneInput(prompt="Scene one", duration_seconds=5),
            H3SequenceSceneInput(
                prompt="Scene two",
                duration_seconds=5,
                input_images=[_image(1)],
                input_videos=[],
                input_audios=[],
            ),
        ]
    )
    _images, _videos, _audios, scenes = validate_h3_sequence_request(req)
    state = new_sequence_state(
        sequence_id="h3seq-scene-media",
        user_id="user-1",
        req=req,
        scenes=scenes,
    )
    state_file = tmp_path / "h3_sequence_jobs.json"
    store = H3SequenceStore(state_file)
    store.create(state)
    raw = state_file.read_text()

    assert "input_images" not in raw
    assert "input_videos" not in raw
    assert "input_audios" not in raw
    assert "data:image" not in raw
    for scene in state["scenes"]:
        assert "input_images" not in scene
        assert "input_videos" not in scene
        assert "input_audios" not in scene


def test_create_if_no_active_guards_per_user_atomically(tmp_path):
    req = _request()
    _, _, _, scenes = validate_h3_sequence_request(req)
    store = H3SequenceStore(tmp_path / "h3_sequence_jobs.json")
    first = new_sequence_state(
        sequence_id="h3seq-a",
        user_id="user-1",
        req=req,
        scenes=scenes,
    )
    second = new_sequence_state(
        sequence_id="h3seq-b",
        user_id="user-1",
        req=req,
        scenes=scenes,
    )
    other_user = new_sequence_state(
        sequence_id="h3seq-c",
        user_id="user-2",
        req=req,
        scenes=scenes,
    )

    assert store.create_if_no_active(first) is None
    existing = store.create_if_no_active(second)
    assert existing["sequence_id"] == "h3seq-a"
    assert store.get("h3seq-b") is None
    assert store.create_if_no_active(other_user) is None


def test_store_marks_interrupted_sequence_failed_on_reload(tmp_path):
    req = _request()
    _, _, _, scenes = validate_h3_sequence_request(req)
    state = new_sequence_state(
        sequence_id="h3seq-test000002",
        user_id="user-1",
        req=req,
        scenes=scenes,
    )
    state_file = tmp_path / "h3_sequence_jobs.json"
    store = H3SequenceStore(state_file)
    store.create(state)
    store.update(
        "h3seq-test000002",
        mutator=lambda job: job["scenes"][0].update(status="running"),
        status="running",
    )

    reloaded = H3SequenceStore(state_file)
    job = reloaded.get("h3seq-test000002", "user-1")
    assert job["status"] == "failed"
    assert "Backend restarted" in job["error"]
    assert job["scenes"][0]["status"] == "failed"
    assert job["scenes"][1]["status"] == "cancelled"
    assert (
        json.loads(state_file.read_text())["jobs"]["h3seq-test000002"]["status"]
        == "failed"
    )


def test_store_prune_drops_finished_jobs_when_active_exceeds_cap(tmp_path):
    req = _request()
    _, _, _, scenes = validate_h3_sequence_request(req)
    store = H3SequenceStore(tmp_path / "h3_sequence_jobs.json", max_jobs=2)
    for index in range(5):
        store.create(
            new_sequence_state(
                sequence_id=f"h3seq-active-{index}",
                user_id=f"user-{index}",
                req=req,
                scenes=scenes,
            )
        )
    for index in range(3):
        store.update(
            f"h3seq-active-{index}",
            mutator=lambda job: job.update(status="completed"),
        )
    store.create(
        new_sequence_state(
            sequence_id="h3seq-active-0",
            user_id="user-new",
            req=req,
            scenes=scenes,
        )
    )

    remaining = {
        job["status"]
        for job in (store.get(f"h3seq-active-{index}") for index in range(5))
        if job is not None
    }
    assert "completed" not in remaining
    assert remaining == {"queued"}
    assert len(store._jobs) < 5


def test_find_ffmpeg_binary_uses_explicit_env_and_rejects_missing(
    monkeypatch, tmp_path
):
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("FFMPEG_BINARY", str(fake))
    assert find_ffmpeg_binary() == str(fake)

    monkeypatch.setenv("FFMPEG_BINARY", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="FFMPEG_BINARY"):
        find_ffmpeg_binary()


def test_find_ffmpeg_binary_rejects_non_executable_override(monkeypatch, tmp_path):
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o644)
    monkeypatch.setenv("FFMPEG_BINARY", str(fake))
    with pytest.raises(RuntimeError, match="executable"):
        find_ffmpeg_binary()


def _skip_without_ffmpeg():
    try:
        return find_ffmpeg_binary()
    except RuntimeError as exc:
        pytest.skip(str(exc))
        raise


def _make_clip(ffmpeg_bin: str, path: Path, color: str):
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=64x64:r=24:d=0.25",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t",
            "0.25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_stitch_videos_concatenates_with_ffmpeg(tmp_path):
    ffmpeg_bin = _skip_without_ffmpeg()
    first = tmp_path / "one.mp4"
    second = tmp_path / "two.mp4"
    _make_clip(ffmpeg_bin, first, "red")
    _make_clip(ffmpeg_bin, second, "blue")
    output = tmp_path / "stitched.mp4"
    result = stitch_videos([first, second], output, ffmpeg_bin=ffmpeg_bin)
    assert result == output
    assert output.exists() and output.stat().st_size > 1000
    decode = subprocess.run(
        [ffmpeg_bin, "-v", "error", "-i", str(output), "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    assert decode.returncode == 0, decode.stderr


def test_stitch_videos_requires_two_clips(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        stitch_videos([tmp_path / "one.mp4"], tmp_path / "out.mp4")


def test_extract_last_frame_data_url_runs_verified_command(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        input_path = command[command.index("-i") + 1]
        captured["input_bytes"] = Path(input_path).read_bytes()
        return subprocess.CompletedProcess(command, 0, b"\x89PNG-frame", b"")

    monkeypatch.setattr("generation.h3_sequence.subprocess.run", fake_run)
    result = extract_last_frame_data_url(b"video-bytes", ffmpeg_bin="/fake/ffmpeg")

    assert result == (
        "data:image/png;base64," + base64.b64encode(b"\x89PNG-frame").decode()
    )
    command = captured["command"]
    assert command[0] == "/fake/ffmpeg"
    assert command[command.index("-sseof") + 1] == "-1"
    assert command[command.index("-vf") + 1] == "reverse"
    assert command[command.index("-frames:v") + 1] == "1"
    assert command[command.index("-f") + 1] == "image2pipe"
    assert command[command.index("-vcodec") + 1] == "png"
    assert command[-1] == "-"
    assert captured["input_bytes"] == b"video-bytes"


def test_extract_last_frame_data_url_reports_stderr_tail(monkeypatch):
    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, b"", b"decoder exploded")

    monkeypatch.setattr("generation.h3_sequence.subprocess.run", fake_run)
    with pytest.raises(RuntimeError, match="decoder exploded"):
        extract_last_frame_data_url(b"video-bytes", ffmpeg_bin="/fake/ffmpeg")


def test_extract_last_frame_data_url_handles_timeout_and_empty_output(monkeypatch):
    def timeout_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr("generation.h3_sequence.subprocess.run", timeout_run)
    with pytest.raises(RuntimeError, match="timed out"):
        extract_last_frame_data_url(b"video-bytes", ffmpeg_bin="/fake/ffmpeg")

    def empty_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr("generation.h3_sequence.subprocess.run", empty_run)
    with pytest.raises(RuntimeError, match="produced no frame"):
        extract_last_frame_data_url(b"video-bytes", ffmpeg_bin="/fake/ffmpeg")


def test_extract_last_frame_data_url_real_ffmpeg(tmp_path):
    ffmpeg_bin = _skip_without_ffmpeg()
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:r=24:d=0.25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data_url = extract_last_frame_data_url(clip.read_bytes(), ffmpeg_bin=ffmpeg_bin)
    assert data_url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(data_url.split(",", 1)[1])
    assert decoded.startswith(b"\x89PNG\r\n\x1a\n")


_ETA_NOW = datetime(2026, 12, 30, 16, 0, 0, tzinfo=timezone.utc)


def _eta_scene(status, *, frames=100, seconds=None, started_at=None):
    return {
        "status": status,
        "frames": frames,
        "generation_seconds": seconds,
        "started_at": started_at,
    }


def test_sequence_eta_waiting_without_samples():
    state = {"status": "running", "scenes": [_eta_scene("pending")]}
    eta = sequence_eta(state, now=_ETA_NOW)
    assert eta == {
        "available": False,
        "phase": "waiting",
        "estimated_remaining_seconds": None,
        "estimated_completion_at": None,
        "completed_scene_samples": 0,
        "scenes_remaining": 1,
    }


def test_sequence_eta_single_sample_estimates_pending_scenes():
    state = {
        "status": "running",
        "scenes": [
            _eta_scene("completed", frames=124, seconds=10.0),
            _eta_scene("pending", frames=124),
        ],
    }
    eta = sequence_eta(state, now=_ETA_NOW)
    assert eta["available"] is True
    assert eta["phase"] == "generating"
    assert eta["completed_scene_samples"] == 1
    assert eta["scenes_remaining"] == 1
    assert eta["estimated_remaining_seconds"] == 10.0
    assert (
        eta["estimated_completion_at"] == (_ETA_NOW + timedelta(seconds=10)).isoformat()
    )


def test_sequence_eta_weights_multiple_completed_samples():
    state = {
        "status": "running",
        "scenes": [
            _eta_scene("completed", frames=100, seconds=10.0),
            _eta_scene("completed", frames=100, seconds=30.0),
            _eta_scene("pending", frames=200),
        ],
    }
    eta = sequence_eta(state, now=_ETA_NOW)
    # (10 + 30) / (100 + 100) = 0.2 s/frame * 200 frames = 40s
    assert eta["completed_scene_samples"] == 2
    assert eta["estimated_remaining_seconds"] == 40.0
    assert (
        eta["estimated_completion_at"] == (_ETA_NOW + timedelta(seconds=40)).isoformat()
    )


def test_sequence_eta_subtracts_running_elapsed_and_clamps():
    started_recent = (_ETA_NOW - timedelta(seconds=5)).isoformat()
    started_long_ago = (_ETA_NOW - timedelta(seconds=1000)).isoformat()
    state = {
        "status": "running",
        "scenes": [
            _eta_scene("completed", frames=100, seconds=20.0),
            _eta_scene("running", frames=100, started_at=started_recent),
            _eta_scene("queued", frames=100, started_at=started_long_ago),
        ],
    }
    eta = sequence_eta(state, now=_ETA_NOW)
    # 0.2 s/frame: running 20 - 5 = 15, queued clamps 20 - 1000 -> 0
    assert eta["scenes_remaining"] == 2
    assert eta["estimated_remaining_seconds"] == 15.0


def test_sequence_eta_parses_z_and_naive_started_at_as_utc():
    z_started = (_ETA_NOW - timedelta(seconds=5)).isoformat().replace("+00:00", "Z")
    naive_started = (_ETA_NOW - timedelta(seconds=5)).replace(tzinfo=None).isoformat()
    state = {
        "status": "running",
        "scenes": [
            _eta_scene("completed", frames=100, seconds=20.0),
            _eta_scene("running", frames=100, started_at=z_started),
            _eta_scene("running", frames=100, started_at=naive_started),
        ],
    }
    eta = sequence_eta(state, now=_ETA_NOW)
    assert eta["estimated_remaining_seconds"] == 30.0


@pytest.mark.parametrize(
    "status,phase",
    [("stitching", "stitching"), ("completed", "completed"), ("failed", "failed")],
)
def test_sequence_eta_non_generating_phases_are_unavailable(status, phase):
    state = {
        "status": status,
        "scenes": [
            _eta_scene("completed", frames=100, seconds=10.0),
            _eta_scene("pending", frames=100),
        ],
    }
    eta = sequence_eta(state, now=_ETA_NOW)
    assert eta["phase"] == phase
    assert eta["available"] is False
    assert eta["estimated_remaining_seconds"] is None
    assert eta["estimated_completion_at"] is None
    assert eta["scenes_remaining"] == 1


def test_sequence_eta_ignores_missing_frames_and_timing_fields():
    state = {
        "status": "running",
        "scenes": [
            _eta_scene("completed", frames=None, seconds=5.0),
            _eta_scene("completed", frames=0, seconds=5.0),
            _eta_scene("completed", frames=100, seconds=None),
            {"status": "pending"},
        ],
    }
    eta = sequence_eta(state, now=_ETA_NOW)
    assert eta["phase"] == "waiting"
    assert eta["available"] is False
    assert eta["completed_scene_samples"] == 0
    assert eta["scenes_remaining"] == 1

    # Old state records without timing keys at all must not crash.
    legacy = sequence_eta({"status": "queued", "scenes": [{"status": "pending"}]})
    assert legacy["available"] is False

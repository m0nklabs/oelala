"""H3 sequence helpers: limits, frame grid, state store and ffmpeg stitch."""

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))

from generation.h3_sequence import (  # noqa: E402
    H3SequenceRequest,
    H3SequenceSceneInput,
    H3SequenceStore,
    find_ffmpeg_binary,
    max_sequence_scenes,
    new_sequence_state,
    snap_h3_frames,
    stitch_videos,
    validate_h3_sequence_request,
)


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
    assert store.get("h3seq-test000001", "user-1")["status"] == "queued"
    assert store.get("h3seq-test000001", "other-user") is None
    assert store.active_for_user("user-1")["sequence_id"] == "h3seq-test000001"
    assert len(images) == 1 and not videos and not audios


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

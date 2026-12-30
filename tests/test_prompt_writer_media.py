"""Media-preparation tests for the H3 Prompt Writer reference pipeline."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

BACKEND = Path(__file__).parent.parent / "src" / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from generation.prompt_writer import media  # noqa: E402
from generation.prompt_writer.errors import PromptWriterError  # noqa: E402


def _jpeg(color, size=(64, 36)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_build_contact_sheet_preserves_frame_order_and_grid_shape():
    frames = [
        {"timestamp": index * 0.5, "jpeg": _jpeg((index * 40, 0, 0))}
        for index in range(6)
    ]
    sheet = media.build_contact_sheet(frames)
    assert sheet["width"] == 384 * 3
    assert sheet["height"] == 2 * (216 + 40)
    with Image.open(io.BytesIO(sheet["bytes"])) as opened:
        assert opened.format == "JPEG"
        assert opened.size == (sheet["width"], sheet["height"])


def test_contact_sheet_columns_follow_frame_count():
    assert media._contact_sheet_columns(2) == 2
    assert media._contact_sheet_columns(4) == 2
    assert media._contact_sheet_columns(6) == 3
    assert media._contact_sheet_columns(8) == 4


def test_prepare_image_normalizes_and_downscales():
    source = Image.new("RGBA", (2000, 1000), (255, 0, 0, 128))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    prepared = media.prepare_image(buffer.getvalue())
    assert prepared["mime"] == "image/jpeg"
    assert (prepared["width"], prepared["height"]) == (1536, 768)
    with Image.open(io.BytesIO(prepared["bytes"])) as opened:
        assert opened.format == "JPEG"
        assert opened.mode == "RGB"


def test_prepare_image_rejects_corrupt_bytes():
    with pytest.raises(PromptWriterError) as raised:
        media.prepare_image(b"not an image")
    assert raised.value.code == "MEDIA_DECODE_FAILED"


def test_sample_timestamps_cover_interval():
    timestamps = media._sample_timestamps(3.0, 6)
    assert timestamps[0] == 0.0
    assert timestamps[-1] == 2.95
    assert timestamps == sorted(timestamps)
    assert len(timestamps) == 6
    assert media._sample_timestamps(0.1, 6) == [0.0]


def _make_test_video(path: Path) -> bool:
    try:
        ffmpeg = media.find_ffmpeg_binary()
    except PromptWriterError:
        return False
    completed = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x64:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return completed.returncode == 0 and path.is_file() and path.stat().st_size > 0


def test_extract_video_frames_uses_ffmpeg_and_builds_a_contact_sheet(tmp_path):
    video = tmp_path / "clip.mp4"
    if not _make_test_video(video):
        pytest.skip("ffmpeg with libx264 is not available in this environment")
    result = media.extract_video_frames(video.read_bytes())
    assert 1.5 <= result["duration"] <= 2.5
    assert len(result["frames"]) == media.DEFAULT_FRAME_COUNT
    timestamps = [frame["timestamp"] for frame in result["frames"]]
    assert timestamps == sorted(timestamps)
    assert timestamps[0] == 0.0
    assert result["contact_sheet_width"] == 384 * 3
    with Image.open(io.BytesIO(result["contact_sheet_bytes"])) as opened:
        assert opened.format == "JPEG"
        assert opened.size == (
            result["contact_sheet_width"],
            result["contact_sheet_height"],
        )


def test_extract_video_frames_rejects_undecodable_bytes():
    with pytest.raises(PromptWriterError) as raised:
        media.extract_video_frames(b"definitely not a video")
    assert raised.value.code in {"MEDIA_DECODE_FAILED", "MEDIA_TOOLS_UNAVAILABLE"}

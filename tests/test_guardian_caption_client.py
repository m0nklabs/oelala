"""Tests for the Guardian vision caption client and caption adapter wiring (#447)."""

from __future__ import annotations

import asyncio
import base64
import logging
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

import guardian_client
from generation import guardian_caption
from generation.guardian_caption import GuardianCaptionClient

_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
_PNG_B64 = base64.b64encode(_PNG_BYTES).decode("ascii")
_SECRET = "dummy-guardian-api-key-447"
_GUARDIAN_BASE = "http://guardian.test.invalid:11434"


class _FakeResponse:
    def __init__(self, status_code=200, payload=None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _GuardianHTTPTransport:
    """Capture Guardian HTTP requests made through ``httpx.AsyncClient``."""

    def __init__(self, caption="A cat sitting on a mat.") -> None:
        self.caption = caption
        self.calls: list[dict] = []
        self.init_kwargs: list[dict] = []
        self.queued: list = []

    def install(self, monkeypatch) -> "_GuardianHTTPTransport":
        monkeypatch.setattr(guardian_caption.httpx, "AsyncClient", self._client())
        return self

    def _client(self):
        transport = self

        class _Client:
            def __init__(self, *args, **kwargs):
                transport.init_kwargs.append({"args": args, "kwargs": kwargs})

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc_info):
                return False

            async def post(self, url, json=None):
                transport.calls.append({"url": url, "json": json})
                if transport.queued:
                    outcome = transport.queued.pop(0)
                    if isinstance(outcome, Exception):
                        raise outcome
                    return outcome
                return _FakeResponse(
                    200, {"choices": [{"message": {"content": transport.caption}}]}
                )

        return _Client


def _configure_guardian_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GUARDIAN_BASE_URL", _GUARDIAN_BASE)
    monkeypatch.delenv("GUARDIAN_BASE", raising=False)
    monkeypatch.setenv("GUARDIAN_API_KEY", _SECRET)
    monkeypatch.setenv("VISION_MODEL", "dummy.test/vision-model")
    monkeypatch.setenv("OELALA_DATA_DIR", str(tmp_path))


def _patch_vram(monkeypatch) -> None:
    monkeypatch.setattr(
        guardian_client, "wait_for_comfyui_idle", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        guardian_client, "free_comfyui_vram", AsyncMock(return_value=True)
    )


def test_factory_image_caption_adapter_uses_guardian_http(monkeypatch, tmp_path):
    _configure_guardian_env(monkeypatch, tmp_path)
    _patch_vram(monkeypatch)
    transport = _GuardianHTTPTransport("A cat sitting on a mat.").install(monkeypatch)

    from generation.factory import create_registry
    from generation.types import GenerationRequest, MediaType, Operation

    adapter = create_registry().get("local-caption-image")
    assert callable(adapter._get_guardian)
    request = GenerationRequest(
        operation=Operation.CAPTION,
        target_type=MediaType.TEXT,
        input_images=[_PNG_B64],
        caption_mode="brief",
        detail_level=1,
    )
    result = asyncio.run(adapter.execute(request))

    assert result.status == "completed"
    assert result.adapter_name == "local-caption-image"
    assert result.meta == {"caption": "A cat sitting on a mat.", "mode": "brief"}

    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["url"] == f"{_GUARDIAN_BASE}/v1/chat/completions"
    assert call["json"]["model"] == "dummy.test/vision-model"
    blocks = call["json"]["messages"][0]["content"]
    assert blocks[0] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{_PNG_B64}"},
    }
    assert blocks[1]["type"] == "text"
    assert "Be very brief" in blocks[1]["text"]
    assert blocks[1]["text"].endswith("describe the main subject of this image.")
    assert transport.init_kwargs[0]["kwargs"]["headers"] == {
        "Authorization": f"Bearer {_SECRET}"
    }


def test_factory_video_caption_adapter_uses_guardian_http(monkeypatch, tmp_path):
    _configure_guardian_env(monkeypatch, tmp_path)
    _patch_vram(monkeypatch)
    transport = _GuardianHTTPTransport("A dog running in a park.").install(monkeypatch)
    extraction_calls = []
    frames = [b"\xff\xd8\xff\xe0frame-1", b"\xff\xd8\xff\xe0frame-2"]

    def fake_extract(data, *, frame_interval, max_frames):
        extraction_calls.append((data, frame_interval, max_frames))
        return frames

    monkeypatch.setattr(guardian_caption, "_extract_video_frames_jpeg", fake_extract)

    from generation.factory import create_registry
    from generation.types import GenerationRequest, MediaType, Operation

    video_bytes = b"dummy-video-bytes"
    adapter = create_registry().get("local-caption-video")
    request = GenerationRequest(
        operation=Operation.CAPTION,
        target_type=MediaType.TEXT,
        input_video=base64.b64encode(video_bytes).decode("ascii"),
        caption_mode="timeline",
        frame_interval=0.5,
        max_frames=2,
    )
    result = asyncio.run(adapter.execute(request))

    assert result.status == "completed"
    assert result.meta["caption"] == "A dog running in a park."
    assert extraction_calls == [(video_bytes, 0.5, 2)]
    call = transport.calls[0]
    blocks = call["json"]["messages"][0]["content"]
    assert blocks[0]["image_url"]["url"] == (
        "data:image/jpeg;base64," + base64.b64encode(frames[0]).decode("ascii")
    )
    assert blocks[1]["image_url"]["url"] == (
        "data:image/jpeg;base64," + base64.b64encode(frames[1]).decode("ascii")
    )
    assert "2 chronological frames" in blocks[2]["text"]
    assert "0.5s" in blocks[2]["text"]


def test_factory_caption_adapters_raise_clear_error_without_guardian_base(monkeypatch):
    monkeypatch.delenv("GUARDIAN_BASE_URL", raising=False)
    monkeypatch.delenv("GUARDIAN_BASE", raising=False)

    from generation.factory import create_registry
    from generation.types import GenerationRequest, MediaType, Operation

    registry = create_registry()
    for adapter_name, media_field in (
        ("local-caption-image", {"input_images": [_PNG_B64]}),
        ("local-caption-video", {"input_video": _PNG_B64}),
    ):
        adapter = registry.get(adapter_name)
        with pytest.raises(RuntimeError) as raised:
            adapter._get_guardian()
        assert "GUARDIAN_BASE_URL" in str(raised.value)

        request = GenerationRequest(
            operation=Operation.CAPTION,
            target_type=MediaType.TEXT,
            **media_field,
        )
        with pytest.raises(RuntimeError) as execute_raised:
            asyncio.run(adapter.execute(request))
        assert "GUARDIAN_BASE_URL" in str(execute_raised.value)
        assert not isinstance(execute_raised.value, TypeError)


def test_caption_client_reports_missing_guardian_base(monkeypatch, tmp_path):
    monkeypatch.delenv("GUARDIAN_BASE_URL", raising=False)
    monkeypatch.delenv("GUARDIAN_BASE", raising=False)
    monkeypatch.setenv("VISION_MODEL", "dummy.test/vision-model")
    monkeypatch.setenv("OELALA_DATA_DIR", str(tmp_path))

    client = GuardianCaptionClient()
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(client.caption_image(image_data=_PNG_B64, mode="brief"))
    assert "GUARDIAN_BASE_URL" in str(raised.value)


def test_caption_client_requires_configured_vision_model(monkeypatch, tmp_path):
    _configure_guardian_env(monkeypatch, tmp_path)
    monkeypatch.delenv("VISION_MODEL", raising=False)
    _patch_vram(monkeypatch)
    transport = _GuardianHTTPTransport("unused").install(monkeypatch)

    client = GuardianCaptionClient(settings_path=tmp_path / "missing_settings.json")
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(client.caption_image(image_data=_PNG_B64, mode="brief"))
    assert "VISION_MODEL" in str(raised.value)
    assert transport.calls == []


def test_caption_never_logs_guardian_api_key(monkeypatch, tmp_path, caplog):
    _configure_guardian_env(monkeypatch, tmp_path)
    _patch_vram(monkeypatch)
    caplog.set_level(logging.DEBUG)
    transport = _GuardianHTTPTransport("A red square.").install(monkeypatch)

    client = GuardianCaptionClient()
    caption = asyncio.run(client.caption_image(image_data=_PNG_B64, mode="brief"))
    assert caption == "A red square."
    assert transport.init_kwargs[0]["kwargs"]["headers"] == {
        "Authorization": f"Bearer {_SECRET}"
    }
    assert _SECRET not in caplog.text

    caplog.clear()
    transport.queued.append(_FakeResponse(500, {"error": "boom"}))
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(client.caption_image(image_data=_PNG_B64, mode="brief"))
    assert "HTTP 500" in str(raised.value)
    assert _SECRET not in str(raised.value)
    assert _SECRET not in caplog.text


def test_caption_client_wraps_other_httpx_transport_errors(monkeypatch, tmp_path, caplog):
    _configure_guardian_env(monkeypatch, tmp_path)
    _patch_vram(monkeypatch)
    caplog.set_level(logging.DEBUG)
    transport = _GuardianHTTPTransport().install(monkeypatch)
    request = httpx.Request("POST", f"{_GUARDIAN_BASE}/v1/chat/completions")
    transport.queued.append(httpx.RemoteProtocolError("connection reset", request=request))

    client = GuardianCaptionClient()
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(client.caption_image(image_data=_PNG_B64, mode="brief"))
    assert "Guardian vision request failed" in str(raised.value)
    assert isinstance(raised.value.__cause__, httpx.HTTPError)
    assert _SECRET not in caplog.text
    assert _SECRET not in str(raised.value)


def test_caption_client_retries_guardian_loading_gateway(monkeypatch, tmp_path):
    _configure_guardian_env(monkeypatch, tmp_path)
    _patch_vram(monkeypatch)
    transport = _GuardianHTTPTransport("A red square.").install(monkeypatch)
    transport.queued.extend(
        [
            _FakeResponse(503, {"error": "loading"}),
            _FakeResponse(200, {"choices": [{"message": {"content": "A red square."}}]}),
        ]
    )

    client = GuardianCaptionClient(retry_delay=0)
    caption = asyncio.run(client.caption_image(image_data=_PNG_B64, mode="brief"))
    assert caption == "A red square."
    assert len(transport.calls) == 2


def test_caption_client_extracts_text_from_multimodal_content_parts(
    monkeypatch, tmp_path
):
    _configure_guardian_env(monkeypatch, tmp_path)
    _patch_vram(monkeypatch)
    transport = _GuardianHTTPTransport().install(monkeypatch)
    transport.queued.append(
        _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "A cat "},
                                {"type": "text", "text": "on a mat."},
                            ]
                        }
                    }
                ]
            },
        )
    )

    client = GuardianCaptionClient()
    assert (
        asyncio.run(client.caption_image(image_data=_PNG_B64, mode="brief"))
        == "A cat on a mat."
    )

    transport.queued.append(
        _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "reasoning_content": [
                                {"type": "text", "text": "<think>noise</think>A dog."}
                            ],
                        }
                    }
                ]
            },
        )
    )
    assert (
        asyncio.run(client.caption_image(image_data=_PNG_B64, mode="brief"))
        == "A dog."
    )


def test_extract_video_frames_jpeg_honours_interval_and_max_frames(tmp_path, monkeypatch):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    monkeypatch.setenv("FFMPEG_BINARY", ffmpeg)
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3:size=64x64:rate=5",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    video_bytes = source.read_bytes()

    sampled = guardian_caption._extract_video_frames_jpeg(
        video_bytes, frame_interval=1.0, max_frames=8
    )
    assert 2 <= len(sampled) <= 4
    assert all(frame[:3] == b"\xff\xd8\xff" for frame in sampled)

    capped = guardian_caption._extract_video_frames_jpeg(
        video_bytes, frame_interval=0.5, max_frames=2
    )
    assert len(capped) == 2


def test_caption_video_keeps_a_frame_for_a_sub_interval_clip(tmp_path, monkeypatch):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    monkeypatch.setenv("FFMPEG_BINARY", ffmpeg)
    _configure_guardian_env(monkeypatch, tmp_path)
    _patch_vram(monkeypatch)
    transport = _GuardianHTTPTransport("A quick flash.").install(monkeypatch)
    source = tmp_path / "short.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.2:size=64x64:rate=5",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    video_b64 = base64.b64encode(source.read_bytes()).decode("ascii")

    client = GuardianCaptionClient()
    caption = asyncio.run(
        client.caption_video(
            video_data=video_b64, mode="brief", frame_interval=1.0, max_frames=8
        )
    )

    assert caption == "A quick flash."
    blocks = transport.calls[0]["json"]["messages"][0]["content"]
    assert [block for block in blocks if block["type"] == "image_url"]
    assert len([block for block in blocks if block["type"] == "image_url"]) == 1


def test_caption_video_accepts_a_large_frame_interval(tmp_path, monkeypatch):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    monkeypatch.setenv("FFMPEG_BINARY", ffmpeg)
    _configure_guardian_env(monkeypatch, tmp_path)
    _patch_vram(monkeypatch)
    transport = _GuardianHTTPTransport("A single frame.").install(monkeypatch)
    source = tmp_path / "short-large-interval.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.2:size=64x64:rate=5",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    video_b64 = base64.b64encode(source.read_bytes()).decode("ascii")

    assert guardian_caption._normalize_frame_interval(3_000_000) == 3_000_000.0
    assert (
        guardian_caption._normalize_frame_interval(10**12)
        == guardian_caption.MAX_VIDEO_CAPTION_FRAME_INTERVAL
    )

    client = GuardianCaptionClient()
    caption = asyncio.run(
        client.caption_video(
            video_data=video_b64, mode="brief", frame_interval=3_000_000, max_frames=8
        )
    )

    assert caption == "A single frame."
    blocks = transport.calls[0]["json"]["messages"][0]["content"]
    assert len([block for block in blocks if block["type"] == "image_url"]) == 1

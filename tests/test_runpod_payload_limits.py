"""Tests for RunPod request-body budget enforcement (issue #436)."""

import base64
import io
import json
import os
import struct
import sys
import zlib
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

backend_dir = Path(__file__).parent.parent / "src" / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from runpod_client import RunPodClient
from runpod_payload_limits import (
    DEFAULT_MAX_REQUEST_BYTES,
    MAX_REQUEST_ENV,
    InvalidMediaError,
    PayloadTooLargeError,
    enforce_runpod_payload_limit,
    parse_limit,
    payload_json_bytes,
)


def _noisy_png_data_url(width, height, mode="RGB", alpha=None):
    raw = os.urandom(width * height * 3)
    img = Image.frombytes("RGB", (width, height), raw)
    if mode == "RGBA":
        img = img.convert("RGBA")
        img.putalpha(0 if alpha is None else alpha)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_data_url(value):
    _, _, b64 = value.partition(",")
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def _payload(image_value):
    return {
        "input": {
            "workflow": {
                "1": {"class_type": "LoadImage", "inputs": {"image": "input.png"}}
            },
            "images": {"input.png": image_value},
        }
    }


def _giant_header_png_data_url(width=12000, height=12000, padding=4096):
    """Tiny PNG whose IHDR claims a huge pixel count, padded past the skip threshold."""
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buf, format="PNG")
    data = bytearray(buf.getvalue())
    struct.pack_into(">II", data, 16, width, height)
    chunk_crc = zlib.crc32(bytes(data[12:29])) & 0xFFFFFFFF
    struct.pack_into(">I", data, 29, chunk_crc)
    data.extend(b"\x00" * padding)
    return "data:image/png;base64," + base64.b64encode(bytes(data)).decode("ascii")


def _v2_request():
    from generation.types import GenerationRequest, MediaType, Operation

    return GenerationRequest(
        operation=Operation.GENERATE, target_type=MediaType.IMAGE, prompt="x"
    )


class _RaisingRouter:
    def __init__(self, exc):
        self._exc = exc

    async def dispatch(self, *args, **kwargs):
        raise self._exc


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.is_error = status_code >= 400
        self.reason_phrase = "OK"
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class _FakeHttp:
    def __init__(self, response):
        self.is_closed = False
        self.post = AsyncMock(return_value=response)


@pytest.fixture(scope="module")
def noisy_1000_data_url():
    return _noisy_png_data_url(1000, 1000)


@pytest.fixture(scope="module")
def noisy_1800_data_url():
    return _noisy_png_data_url(1800, 1800)


def test_parse_limit_argument_env_and_default(monkeypatch):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    assert parse_limit() == DEFAULT_MAX_REQUEST_BYTES == 10 * 1024 * 1024
    assert parse_limit(1234) == 1234

    monkeypatch.setenv(MAX_REQUEST_ENV, "2000000")
    assert parse_limit() == 2_000_000

    monkeypatch.setenv(MAX_REQUEST_ENV, "not-a-number")
    assert parse_limit() == DEFAULT_MAX_REQUEST_BYTES

    monkeypatch.setenv(MAX_REQUEST_ENV, "0")
    assert parse_limit() == DEFAULT_MAX_REQUEST_BYTES

    with pytest.raises(ValueError):
        parse_limit(0)


def test_small_payload_is_returned_untouched(monkeypatch):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    tiny = _noisy_png_data_url(8, 8)
    payload = _payload(tiny)
    before = json.dumps(payload)

    result = enforce_runpod_payload_limit(payload)

    assert result is payload
    assert json.dumps(payload) == before
    assert result["input"]["images"]["input.png"] == tiny


def test_large_data_url_image_is_downscaled_under_default_limit(
    monkeypatch, noisy_1800_data_url
):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    payload = _payload(noisy_1800_data_url)
    assert payload_json_bytes(payload) > DEFAULT_MAX_REQUEST_BYTES
    with _decode_data_url(noisy_1800_data_url) as original:
        original_size = original.size

    result = enforce_runpod_payload_limit(payload)

    assert result is not payload
    assert payload_json_bytes(result) < DEFAULT_MAX_REQUEST_BYTES
    assert payload["input"]["images"]["input.png"] == noisy_1800_data_url
    assert result["input"]["workflow"] == payload["input"]["workflow"]
    value = result["input"]["images"]["input.png"]
    assert value.startswith("data:image/jpeg;base64,")
    with _decode_data_url(value) as image:
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        width, height = image.size
    assert max(width, height) <= 1536
    assert width < original_size[0] and height < original_size[1]
    assert abs(width / height - original_size[0] / original_size[1]) < 0.01


def test_bare_base64_image_is_recompressed(monkeypatch, noisy_1000_data_url):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    bare = noisy_1000_data_url.split(",", 1)[1]
    payload = _payload(bare)
    limit = 1_500_000
    assert payload_json_bytes(payload) > limit

    result = enforce_runpod_payload_limit(payload, limit_bytes=limit)

    assert payload_json_bytes(result) < limit
    assert result["input"]["images"]["input.png"].startswith("data:image/jpeg;base64,")


def test_transparent_image_is_flattened_to_rgb(monkeypatch):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    payload = _payload(_noisy_png_data_url(600, 600, mode="RGBA", alpha=0))
    limit = 500_000
    assert payload_json_bytes(payload) > limit

    result = enforce_runpod_payload_limit(payload, limit_bytes=limit)

    value = result["input"]["images"]["input.png"]
    with _decode_data_url(value) as image:
        assert image.mode == "RGB"
        red, green, blue = image.getpixel((0, 0))
    assert min(red, green, blue) >= 245


def test_oversized_video_raises_actionable_error(monkeypatch):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    video_b64 = base64.b64encode(os.urandom(900_000)).decode("ascii")
    payload = {"input": {"workflow": {"1": {}}, "videos": {"ref.mp4": video_b64}}}

    with pytest.raises(PayloadTooLargeError) as excinfo:
        enforce_runpod_payload_limit(payload, limit_bytes=1_000_000)

    message = str(excinfo.value)
    assert isinstance(excinfo.value, ValueError)
    assert "RunPod rejects request bodies above 1.0 MiB" in message
    assert "videos: ref.mp4" in message
    assert "shorten or remove oversized reference videos/audio" in message


def test_small_image_stays_untouched_when_another_image_overflows(
    monkeypatch, noisy_1000_data_url
):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    mask = _noisy_png_data_url(16, 16, mode="RGBA", alpha=0)
    payload = {
        "input": {
            "workflow": {"1": {}},
            "images": {"input.png": noisy_1000_data_url, "mask.png": mask},
        }
    }
    limit = 1_500_000
    assert payload_json_bytes(payload) > limit

    result = enforce_runpod_payload_limit(payload, limit_bytes=limit)

    assert payload_json_bytes(result) < limit
    assert result["input"]["images"]["mask.png"] == mask
    assert result["input"]["images"]["input.png"].startswith("data:image/jpeg;base64,")


def test_sub_threshold_images_are_shrunk_when_skipping_cannot_fit(monkeypatch):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    images = {f"img{i:02d}.png": _noisy_png_data_url(120, 120) for i in range(18)}
    payload = {"input": {"workflow": {"1": {}}, "images": images}}
    limit = 1_000_000
    assert payload_json_bytes(payload) > limit
    assert all(len(value) <= 65_536 for value in images.values())

    result = enforce_runpod_payload_limit(payload, limit_bytes=limit)

    assert payload_json_bytes(result) < limit
    assert all(
        value.startswith("data:image/jpeg;base64,")
        for value in result["input"]["images"].values()
    )


def test_unshrinkable_images_report_downscaled_size_and_image_advice(monkeypatch):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    payload = _payload(_noisy_png_data_url(600, 600))
    limit = 100_000
    assert payload_json_bytes(payload) > limit

    with pytest.raises(PayloadTooLargeError) as excinfo:
        enforce_runpod_payload_limit(payload, limit_bytes=limit)

    message = str(excinfo.value)
    assert "even after downscaling the input image(s)" in message
    assert "Remove or reduce the number of input images" in message
    assert "videos/audio" not in message


def test_huge_pixel_image_is_rejected_before_decode(monkeypatch):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    data_url = _giant_header_png_data_url()
    payload = _payload(data_url)
    limit = len(data_url)

    with pytest.raises(InvalidMediaError) as excinfo:
        enforce_runpod_payload_limit(payload, limit_bytes=limit)

    message = str(excinfo.value)
    assert "input.png" in message
    assert "50 megapixel decode budget" in message


def test_env_limit_override_lowers_budget(monkeypatch, noisy_1000_data_url):
    monkeypatch.setenv(MAX_REQUEST_ENV, "1500000")
    payload = _payload(noisy_1000_data_url)
    assert payload_json_bytes(payload) > 1_500_000

    result = enforce_runpod_payload_limit(payload)

    assert payload_json_bytes(result) < 1_500_000
    assert result["input"]["images"]["input.png"].startswith("data:image/jpeg;base64,")


def test_undecodable_image_raises_actionable_error(monkeypatch):
    monkeypatch.delenv(MAX_REQUEST_ENV, raising=False)
    not_an_image = base64.b64encode(os.urandom(10_000)).decode("ascii")
    payload = {"input": {"workflow": {"1": {}}, "images": {"input.png": not_an_image}}}

    with pytest.raises(InvalidMediaError) as excinfo:
        enforce_runpod_payload_limit(payload, limit_bytes=5_000)

    message = str(excinfo.value)
    assert "input.png" in message
    assert "cannot be decoded as an image" in message


@pytest.mark.asyncio
async def test_submit_workflow_posts_downscaled_payload(
    monkeypatch, noisy_1000_data_url
):
    monkeypatch.setenv(MAX_REQUEST_ENV, "1500000")
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "")
    monkeypatch.setenv("RUNPOD_ENDPOINT_IDS", "")
    client = RunPodClient(api_key="test-key-0123456789")
    fake_http = _FakeHttp(_FakeResponse({"id": "job-1", "status": "IN_QUEUE"}))
    client._http = fake_http

    job = await client.submit_workflow(
        {"1": {"class_type": "LoadImage", "inputs": {"image": "input.png"}}},
        endpoint_id="ep-test",
        extra_input={"images": {"input.png": noisy_1000_data_url}},
    )

    assert job.id == "job-1"
    assert fake_http.post.call_args.args[0].endswith("/v2/ep-test/run")
    posted = fake_http.post.call_args.kwargs["json"]
    assert payload_json_bytes(posted) < 1_500_000
    assert posted["input"]["images"]["input.png"].startswith("data:image/jpeg;base64,")
    assert posted["input"]["workflow"]["1"]["class_type"] == "LoadImage"


@pytest.mark.asyncio
async def test_submit_workflow_sync_posts_downscaled_payload(
    monkeypatch, noisy_1000_data_url
):
    monkeypatch.setenv(MAX_REQUEST_ENV, "1500000")
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "")
    monkeypatch.setenv("RUNPOD_ENDPOINT_IDS", "")
    client = RunPodClient(api_key="test-key-0123456789")
    fake_http = _FakeHttp(
        _FakeResponse(
            {
                "id": "job-sync",
                "status": "COMPLETED",
                "output": {"ok": True},
                "executionTime": 42,
            }
        )
    )
    client._http = fake_http

    job = await client.submit_workflow_sync(
        {"1": {"class_type": "LoadImage", "inputs": {"image": "input.png"}}},
        endpoint_id="ep-test",
        extra_input={"images": {"input.png": noisy_1000_data_url}},
    )

    assert job.id == "job-sync"
    assert job.status.value == "COMPLETED"
    assert fake_http.post.call_args.args[0].endswith("/v2/ep-test/runsync")
    posted = fake_http.post.call_args.kwargs["json"]
    assert payload_json_bytes(posted) < 1_500_000
    assert posted["input"]["images"]["input.png"].startswith("data:image/jpeg;base64,")


@pytest.mark.asyncio
async def test_v2_generate_maps_payload_too_large_to_413(monkeypatch):
    from fastapi import HTTPException
    from generation import v2_api

    error = PayloadTooLargeError(
        "RunPod rejects request bodies above 10.0 MiB; this job body is 12.0 MiB."
    )
    monkeypatch.setattr(v2_api, "_router", _RaisingRouter(error))

    with pytest.raises(HTTPException) as excinfo:
        await v2_api.v2_generate(_v2_request(), user=None)

    assert excinfo.value.status_code == 413
    assert "12.0 MiB" in excinfo.value.detail


@pytest.mark.asyncio
async def test_v2_generate_maps_invalid_media_to_400(monkeypatch):
    from fastapi import HTTPException
    from generation import v2_api

    error = InvalidMediaError(
        "input.images['input.png'] cannot be decoded as an image: bad data. "
        "Use a smaller or valid PNG/JPEG/WebP input image."
    )
    monkeypatch.setattr(v2_api, "_router", _RaisingRouter(error))

    with pytest.raises(HTTPException) as excinfo:
        await v2_api.v2_generate(_v2_request(), user=None)

    assert excinfo.value.status_code == 400
    assert "cannot be decoded as an image" in excinfo.value.detail


@pytest.mark.asyncio
async def test_v2_generate_maps_runpod_body_size_rejection_to_413(monkeypatch):
    from fastapi import HTTPException
    from generation import v2_api

    error = RuntimeError(
        "RunPod endpoint ep-test rejected the submission (HTTP 400): "
        "bad request: body: exceeded max body size of 10MiB"
    )
    monkeypatch.setattr(v2_api, "_router", _RaisingRouter(error))

    with pytest.raises(HTTPException) as excinfo:
        await v2_api.v2_generate(_v2_request(), user=None)

    assert excinfo.value.status_code == 413
    assert "RunPod rejects request bodies over 10 MiB" in excinfo.value.detail


@pytest.mark.asyncio
async def test_v2_generate_keeps_generic_500_for_other_errors(monkeypatch):
    from fastapi import HTTPException
    from generation import v2_api

    monkeypatch.setattr(v2_api, "_router", _RaisingRouter(RuntimeError("boom")))

    with pytest.raises(HTTPException) as excinfo:
        await v2_api.v2_generate(_v2_request(), user=None)

    assert excinfo.value.status_code == 500
    assert excinfo.value.detail == "Internal generation error"


@pytest.mark.asyncio
async def test_v2_generate_maps_wrapped_payload_phrase_to_413(monkeypatch):
    from fastapi import HTTPException
    from generation import v2_api

    error = RuntimeError(
        "Adapter failed: RunPod rejects request bodies above 10.0 MiB; "
        "this job body is 12.0 MiB."
    )
    monkeypatch.setattr(v2_api, "_router", _RaisingRouter(error))

    with pytest.raises(HTTPException) as excinfo:
        await v2_api.v2_generate(_v2_request(), user=None)

    assert excinfo.value.status_code == 413

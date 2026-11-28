"""
Live GPU test: Krea 2 reference-latent I2I on local ComfyUI.

Runs the production adapter path (Krea2LocalI2IAdapter -> ComfyUIClient)
against the local ComfyUI server. Skipped when ComfyUI or the krea2 model
files are unavailable. Unloads the Guardian LLM via the normal queue path
(queue_prompt handles VRAM arbitrage itself; the LLM auto-reloads after).
"""

import io
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import pytest
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src", "backend"))

from generation.adapters.local.i2i_krea2 import Krea2LocalI2IAdapter
from generation.types import GenerationRequest, MediaType, Operation

COMFYUI_URL = "http://localhost:8188"
COMFY_TIMEOUT_S = 420


def _tiny_png(name: str = "krea2_i2i_gpu_test_src.png") -> str | None:
    """Create a small two-tone PNG in ComfyUI/input; return its comfy filename."""
    width, height = 128, 128
    rows = b""
    for y in range(height):
        row = b"".join(
            bytes((255, 128, 64) if (x // 16 + y // 16) % 2 == 0 else (32, 64, 128))
            for x in range(width)
        )
        rows += b"\x00" + row

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    try:
        resp = requests.post(
            f"{COMFYUI_URL}/upload/image",
            files={"image": (name, io.BytesIO(png), "image/png")},
            data={"overwrite": "true"},
            timeout=15,
        )
        if resp.status_code == 200:
            return resp.json().get("name")
    except requests.RequestException:
        pass
    return None


@pytest.fixture(scope="module")
def comfy_available():
    try:
        resp = requests.get(f"{COMFYUI_URL}/system_stats", timeout=5)
        return resp.status_code == 200
    except requests.RequestException:
        return False


@pytest.mark.gpu
class TestKrea2I2ILive:
    def test_i2i_generation(self, comfy_available):
        if not comfy_available:
            pytest.skip("ComfyUI not reachable")
        source = _tiny_png()
        if not source:
            pytest.skip("Could not upload test source image")

        adapter = Krea2LocalI2IAdapter()
        req = GenerationRequest(
            operation=Operation.TRANSFORM,
            target_type=MediaType.IMAGE,
            prompt="Recolor the checkerboard to pure red and blue, keep the pattern.",
            input_images=[source],
            steps=4,
            cfg=1.0,
            seed=42,
            width=512,
            height=512,
        )
        result = Path(
            "/home/flip/oelala/ComfyUI/output"
        )
        before = set(result.glob("oelala_krea2_i2i_*.png"))

        workflow = adapter.build_workflow(req)
        client = adapter._get_comfyui() if adapter._get_comfyui else None
        if client is None:
            from comfyui_client import ComfyUIClient

            client = ComfyUIClient(host="localhost", port=8188)
        prompt_id = client.queue_prompt(workflow)
        assert prompt_id, "queue_prompt returned no id"

        deadline = time.time() + COMFY_TIMEOUT_S
        completed = False
        while time.time() < deadline:
            history = requests.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=10).json()
            entry = history.get(prompt_id, {})
            if entry.get("status", {}).get("completed"):
                completed = True
                break
            if entry.get("status", {}).get("status_str") == "error":
                pytest.fail("Krea 2 i2i workflow errored on live ComfyUI")
            time.sleep(5)
        assert completed, "Krea 2 i2i timed out"

        after = set(result.glob("oelala_krea2_i2i_*.png"))
        assert after - before, "No new i2i output file appeared"

"""
Live GPU test: MiniMax-H3 R2V (Reference-to-Video / character swap) on the
Windows-PC ComfyUI backend that declares the minimax_h3 model family.

Runs the production adapter path (MiniMaxH3LocalR2VAdapter -> ComfyUIClient)
against the resolved compute backend. Skipped when no minimax_h3 ComfyUI
backend is configured, the server is unreachable, the REF2VA checkpoint or
the ref2v turbo LoRA are not yet downloaded, or ffmpeg is unavailable.

The server address comes from compute_backends.json (gitignored) — no
environment-specific addresses are hardcoded here.
"""

import base64
import json
import subprocess
import time
from pathlib import Path

import pytest
import requests

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src", "backend"))

from comfyui_client import ComfyUIClient
from generation.adapters.local.minimax_h3_r2v import MiniMaxH3LocalR2VAdapter
from generation.types import GenerationRequest, MediaType, Operation

R2V_CHECKPOINT = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
R2V_TURBO_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
COMFY_TIMEOUT_S = 2400


def _backend_base_url() -> str | None:
    """Read the comfyui backend that declares minimax_h3 from the inventory."""
    cfg = Path(__file__).resolve().parents[2] / "src" / "backend" / "generation" / "compute_backends.json"
    if not cfg.exists():
        return None
    data = json.loads(cfg.read_text())
    for backend in data.get("backends", []):
        if (
            backend.get("type") == "comfyui"
            and backend.get("enabled")
            and "minimax_h3" in (backend.get("model_families") or [])
        ):
            return backend.get("base_url")
    return None


def _tiny_png() -> str:
    """A small checkerboard PNG as a data-URL reference image."""
    width, height = 128, 128
    rows = b""
    for y in range(height):
        row = b"".join(
            bytes((255, 128, 64) if (x // 16 + y // 16) % 2 == 0 else (32, 64, 128))
            for x in range(width)
        )
        rows += b"\x00" + row

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            len(payload).to_bytes(4, "big")
            + tag
            + payload
            + (sum(tag + payload) % 256).to_bytes(4, "big")
        )

    ihdr = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", __import__("zlib").compress(rows))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _tiny_video(tmp_path: Path) -> str:
    """A 3s testsrc mp4 (72 frames @ 24fps) as a data-URL."""
    out = tmp_path / "r2v_src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3:size=768x432:rate=24",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
        timeout=60,
    )
    return "data:video/mp4;base64," + base64.b64encode(out.read_bytes()).decode()


def _server_ready(base_url: str) -> tuple[bool, str]:
    """True when ComfyUI answers AND both R2V model files are present."""
    try:
        stats = requests.get(f"{base_url}/system_stats", timeout=5)
        if stats.status_code != 200:
            return False, "system_stats not reachable"
        unet = requests.get(f"{base_url}/object_info/UNETLoader", timeout=10).json()
        names = unet.get("UNETLoader", {}).get("input", {}).get("required", {}).get(
            "unet_name", [[], {}]
        )[0]
        if R2V_CHECKPOINT not in names:
            return False, f"{R2V_CHECKPOINT} not on server"
        loras = requests.get(f"{base_url}/models/loras", timeout=10).json()
        if not any(R2V_TURBO_LORA in (n or "") for n in loras):
            return False, f"{R2V_TURBO_LORA} not on server"
        return True, ""
    except requests.RequestException as exc:
        return False, f"request failed: {exc}"


@pytest.fixture(scope="module")
def r2v_backend():
    base_url = _backend_base_url()
    if not base_url:
        pytest.skip("No enabled comfyui backend declares the minimax_h3 family")
    ready, reason = _server_ready(base_url)
    if not ready:
        pytest.skip(f"R2V backend not ready: {reason}")
    parsed = base_url.replace("http://", "").replace("https://", "")
    host, _, port = parsed.partition(":")
    client = ComfyUIClient(host=host, port=int(port or "8188"))
    return base_url, client


@pytest.mark.gpu
class TestMiniMaxH3R2VLive:
    def test_r2v_character_swap_generation(self, r2v_backend, tmp_path):
        base_url, client = r2v_backend

        adapter = MiniMaxH3LocalR2VAdapter(comfyui_client_fn=lambda: client)
        req = GenerationRequest(
            operation=Operation.GENERATE,
            target_type=MediaType.VIDEO,
            prompt=(
                "subject_definitions:<Subject 1> is the adult woman in <Video 1>. "
                "<Subject 2> is the adult woman in <Picture 1>. "
                "summary:<Subject 2> replaces <Subject 1> in <Video 1>; camera, "
                "framing, environment and timing stay unchanged frame for frame."
            ),
            input_video=_tiny_video(tmp_path),
            input_images=[_tiny_png()],
            frames=39,  # 17k+5 grid, ~1.6s clip
            fps=24,
            seed=42,
            steps=4,
            quality_mode="draft",
            megapixels=0.4,
        )

        out_dir = Path("/home/flip/oelala/ComfyUI/output")
        before = set(out_dir.glob("oelala_minimax_h3_r2v*"))

        result = __import__("asyncio").run(adapter.execute(req))
        assert result.prompt_id, "no prompt_id returned"
        assert result.compute_target.value == "local"

        deadline = time.time() + COMFY_TIMEOUT_S
        completed = False
        history_entry = {}
        while time.time() < deadline:
            history = requests.get(
                f"{base_url}/history/{result.prompt_id}", timeout=15
            ).json()
            history_entry = history.get(result.prompt_id, {})
            if history_entry.get("status", {}).get("completed"):
                completed = True
                break
            if history_entry.get("status", {}).get("status_str") == "error":
                pytest.fail(f"R2V workflow errored: {history_entry.get('status')}")
            time.sleep(10)
        assert completed, "R2V generation did not complete in time"

        # Output lands on the REMOTE ComfyUI (Windows PC), not the local
        # output dir — verify the history outputs and fetch one file via
        # /view to prove the production poller can retrieve it.
        outputs = history_entry.get("outputs", {})
        saved_files = []
        for node_out in outputs.values():
            for key in ("images", "gifs", "videos", "video"):
                for item in node_out.get(key, []) if isinstance(node_out, dict) else []:
                    if item.get("filename"):
                        saved_files.append(item)
        assert saved_files, f"no saved outputs in history: {outputs.keys()}"

        view = requests.get(
            f"{base_url}/view",
            params={
                "filename": saved_files[0]["filename"],
                "subfolder": saved_files[0].get("subfolder", ""),
                "type": saved_files[0].get("type", "output"),
            },
            timeout=30,
        )
        assert view.status_code == 200, f"/view returned {view.status_code}"
        # Synthetic testsrc output compresses extremely well (~27 KB for 39
        # frames @ 0.4MP); assert the MP4 container magic instead of a size
        # guess — a broken/empty render would not carry the ftyp box.
        assert b"ftyp" in view.content[:16], "not an MP4 container"
        assert len(view.content) > 10_000, (
            f"output suspiciously small: {len(view.content)} bytes"
        )
        # The file must NOT appear in the local output dir (remote server).
        assert not (set(out_dir.glob("oelala_minimax_h3_r2v*")) - before), (
            "unexpected local output file"
        )
